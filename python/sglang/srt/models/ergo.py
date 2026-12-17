# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import logging
import re
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm
from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm
from sglang.kernels.ops.moe import ep_moe_kernels as _ep
from sglang.kernels.ops.moe.ergo import finalize_local_routes, pack_shared_routed
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import (
    ModelConfigForExpertLocation,
    get_global_expert_location_metadata,
)
from sglang.srt.layers import linear as _lin
from sglang.srt.layers import vocab_parallel_embedding as _vpe
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ergo_mega_moe import (
    allocate_ergo_mega_moe_buffer,
    check_ergo_mega_moe_parallelism,
    forward_ergo_mega_moe,
    use_ergo_mega_moe,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.host_backed_experts import (
    is_ergo_host_backed_layer,
    resolve_ergo_host_backed_plan,
    validate_host_memory_for_experts,
)
from sglang.srt.layers.moe.mega_moe import MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import (
    filter_moe_weight_param_global_expert,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import (
    Mxfp4Config,
    Mxfp4MoEMethod,
    Mxfp4OnlineMoEMethod,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.utils import LazyValue, is_gfx95_supported

_is_gfx95 = is_gfx95_supported()

logger = logging.getLogger(__name__)


class ErgoModel(nn.Module):
    def __init__(self, c: ErgoConfig, qcfg=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        plan = resolve_ergo_host_backed_plan(c, qcfg, compute_dtype=self.compute_dtype)
        self.gpu_expert_layers = plan.gpu_expert_layers
        if plan.host_expert_layers > 0:
            first_host_layer = c.num_dense_blocks + plan.gpu_expert_layers
            _validate_host_backed_experts(qcfg, layer_id=first_host_layer)
            parallel = get_parallel()
            validate_host_memory_for_experts(plan, rank=parallel.moe_ep_rank)
            if parallel.tp_rank == 0:
                logger.info(
                    "Host-backed Ergo experts: %d/%d routed layers on GPU, "
                    "%d in pinned host memory (min_free=%.2f GiB, "
                    "per_layer=%.2f GiB, reserved=%.2f GiB).",
                    plan.gpu_expert_layers,
                    plan.num_routed_layers,
                    plan.host_expert_layers,
                    plan.min_free_gpu_bytes / (1 << 30),
                    plan.per_layer_weight_bytes / (1 << 30),
                    plan.reserved_gpu_bytes / (1 << 30),
                )
        dp, pfx = is_dp_attention_enabled(), add_prefix("tok_embeddings", prefix)
        kw = {"params_dtype": torch.float32, "use_attn_tp_group": dp, "prefix": pfx}
        self.tok_embeddings = _vpe.VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, **kw
        )
        self.layers = nn.ModuleList(
            ErgoBlock(
                c,
                i,
                qcfg,
                add_prefix(f"layers.{i}", prefix),
                host_backed_experts=is_ergo_host_backed_layer(
                    c, i, self.gpu_expert_layers
                ),
            )
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.aux_capture_layer_ids: tuple[int, ...] = ()
        if use_ergo_mega_moe() and c.num_experts:
            self._derived_weight_cache_error = MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        x = self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        res = x.float()
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        aux = []
        recorder = get_global_expert_distribution_recorder()
        for lid, layer in enumerate(self.layers):
            with recorder.with_current_layer(lid):
                res, hidden = layer(
                    res, hidden, next_norms[lid], positions, forward_batch
                )
            if lid in self.aux_capture_layer_ids:
                aux.append(res.to(self.compute_dtype))
        return hidden, aux or None


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.model = config, ErgoModel(config, quant_config, prefix)
        dp_lm, pfx = get_parallel().enable_dp_lm_head, add_prefix("output", prefix)
        o_kw = {"prefix": pfx, "use_attn_tp_group": dp_lm}
        self.output = _vpe.ParallelLMHead(config.vocab_size, config.hidden_size, **o_kw)
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False
        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                lid: layer.feed_forward.get_moe_weights()
                for lid, layer in enumerate(self.model.layers)
                if isinstance(layer.feed_forward, ErgoMoEFeedForward)
            }
        )

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    @classmethod
    def get_model_config_for_expert_location(cls, config: ErgoConfig):
        if not config.num_experts:
            return None
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        h, aux = self.model(input_ids, positions, forward_batch, input_embeds)
        lp = self.logits_processor
        return lp(input_ids, h, self.output, forward_batch, aux_hidden_states=aux)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected, loaded, local_ex = _checkpoint_weight_names(self), set(), {}
        p = get_parallel()
        for ckpt_name, weight in weights:
            m = re.fullmatch(r"(.+)\[(\d+):\d+\]", ckpt_name)
            name, first_id = (m.group(1), int(m.group(2))) if m else (ckpt_name, 0)
            name = name if name.startswith("output.") else f"model.{name}"
            if name not in expected:
                raise ValueError(f"Unexpected Ergo weight: {ckpt_name} (r={p.tp_rank})")
            mod_name, _, leaf = name.rpartition(".")
            mod = self.get_submodule(mod_name)
            is_ex = isinstance(mod, ErgoMoEFeedForward)
            parent_name, _, sub_leaf = mod_name.rpartition(".")
            ex_norm_parent = (
                self.get_submodule(parent_name)
                if isinstance(mod, ErgoNormScale)
                and sub_leaf == "expert_output_norm"
                and leaf == "scale"
                and parent_name
                else None
            )
            if is_ex and leaf in _expert_stack_params(mod):
                nw = weight.shape[0] if weight.ndim else 0
                matches = _match_local_experts(mod, first_id, nw)
                seen, _ = local_ex.setdefault(
                    name, (set(), mod.experts.num_local_experts)
                )
                slots = [slot for slot, _ in matches]
                dup = () if self._weights_loaded else seen.intersection(slots)
                if dup:
                    raise ValueError(
                        f"Duplicate Ergo experts {name}: {sorted(dup)[:8]}"
                    )
                seen.update(_load_experts(mod, leaf, weight, matches))
            elif isinstance(ex_norm_parent, ErgoMoEFeedForward):
                nw = weight.shape[0] if weight.ndim else 0
                matches = _match_local_experts(ex_norm_parent, first_id, nw)
                seen, _ = local_ex.setdefault(
                    name, (set(), ex_norm_parent.experts.num_local_experts)
                )
                slots = [slot for slot, _ in matches]
                dup = () if self._weights_loaded else seen.intersection(slots)
                if dup:
                    raise ValueError(
                        f"Duplicate Ergo experts {name}: {sorted(dup)[:8]}"
                    )
                seen.update(_load_expert_output_norm(mod, leaf, weight, matches))
            else:
                _load_checkpoint_weight(mod, leaf, weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, (cov, n_loc) in local_ex.items():
                if len(cov) != n_loc:
                    msg = f"Ergo {name}: {len(cov)}/{n_loc} (ep={p.moe_ep_rank})"
                    raise ValueError(msg)
                loaded.add(name)
            if missing := sorted(expected - loaded):
                raise ValueError(
                    f"Missing Ergo weights (r={p.tp_rank}): {missing[:10]}"
                )
        self.post_load_weights()

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
        self._weights_loaded = True

    get_input_embeddings = lambda self: self.model.tok_embeddings
    lm_head = property(lambda self: self.output)
    capture_aux_hidden_states = property(lambda s: bool(s.model.aux_capture_layer_ids))
    get_embed_and_head = lambda s: (s.model.tok_embeddings.weight, s.output.weight)
    get_attention_sliding_window_size = lambda s: s.config.local_attention_window - 1

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= lid < len(self.model.layers) for lid in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)


class ErgoBlock(nn.Module):
    def __init__(
        self,
        c: ErgoConfig,
        lid: int,
        qcfg,
        prefix: str,
        *,
        host_backed_experts: bool = False,
    ) -> None:
        super().__init__()
        h, eps = c.hidden_size, c.rms_norm_eps
        self.attention_norm, self.ffn_norm = ErgoRMSNorm(h, eps), ErgoRMSNorm(h, eps)
        self.attention = ErgoAttention(c, lid, add_prefix("attention", prefix))
        self.post_attention_norm = ErgoRMSNorm(h, eps)
        self.post_attention_residual = ErgoResidual(h)
        pfx = add_prefix("feed_forward", prefix)
        if not c.num_experts or lid < c.num_dense_blocks:
            self.feed_forward = ErgoDenseFeedForward(c, not c.num_experts, pfx)
        else:
            self.feed_forward = ErgoMoEFeedForward(
                c, lid, qcfg, pfx, host_backed_weights=host_backed_experts
            )
        self.post_ffn_norm = ErgoRMSNorm(h, eps)
        self.post_ffn_residual = ErgoResidual(h)

    def forward(self, res, x, next_norm, pos, fb):
        an, ar = self.post_attention_norm, self.post_attention_residual
        res, ffn_in = _blend(self.attention(x, pos, fb), res, an, ar, self.ffn_norm)
        fn, fr = self.post_ffn_norm, self.post_ffn_residual
        return _blend(self.feed_forward(ffn_in, fb), res, fn, fr, next_norm)


class ErgoAttention(nn.Module):
    def __init__(self, c: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        h, hd, eps = c.hidden_size, c.head_dim, c.rms_norm_eps
        nh, nkv, self.head_dim = c.num_attention_heads, c.num_key_value_heads, hd
        is_local = (layer_id + 1) % c.global_attention_every_n_layers != 0
        kw = {"bias": False, "parallel_group": "attn_tp"}
        wp, op = add_prefix("wqkv", prefix), add_prefix("wo", prefix)
        self.wqkv = _lin.QKVParallelLinear(h, hd, nh, nkv, prefix=wp, **kw)
        wo_kw = {"prefix": op, "use_dp_attention_reduce": True, **kw}
        self.wo = _lin.RowParallelLinear(nh * hd, h, **wo_kw)
        self.q_norm, self.k_norm = ErgoRMSNorm(hd, eps), ErgoRMSNorm(hd, eps)
        r_kw = {"rotary_dim": hd, "max_position": c.max_position_embeddings}
        r_kw |= {"base": c.rope_theta, "is_neox_style": False}
        self.rotary_emb = get_rope(hd, **r_kw) if is_local else None
        gs, win = c.global_attention_scale, c.local_attention_window - 1
        g_scale = gs if not is_local and gs is not None else 1.0
        q = self.wqkv
        a_kw = {"num_kv_heads": q.num_kv_heads, "layer_id": layer_id}
        a_kw |= {"sliding_window_size": win if is_local else -1}
        a_kw["prefix"] = add_prefix("attn", prefix)
        self.attn = RadixAttention(q.num_heads, hd, hd**-0.5 * g_scale, **a_kw)

    def forward(self, hidden_states, positions, forward_batch) -> torch.Tensor:
        # Idle DP ranks run empty batches, which RoPE cannot reshape.
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        q, k, v = qkv.split([qs, kvs, kvs], dim=-1)
        q, k = self._norm_heads(q, self.q_norm), self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        return self.wo(self.attn(q, k, v, forward_batch))[0]

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(rows, norm.weight, norm.eps).view(heads.shape)


class ErgoDenseFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, gated: bool, prefix: str) -> None:
        super().__init__()
        h = c.hidden_size
        d = c.intermediate_size if gated else c.first_dense_intermediate_size
        kw = {"bias": False, "parallel_group": "attn_tp"}
        if gated:
            p_ug = add_prefix("up_gate", prefix)
            self.up_gate = _lin.MergedColumnParallelLinear(h, [d, d], prefix=p_ug, **kw)
        else:
            p_up = add_prefix("up", prefix)
            self.up = _lin.ColumnParallelLinear(h, d, prefix=p_up, **kw)
        dn = {"prefix": add_prefix("down", prefix), "use_dp_attention_reduce": True}
        self.down, self._gated = _lin.RowParallelLinear(d, h, **dn, **kw), gated

    def forward(self, hidden_states, forward_batch) -> torch.Tensor:
        if self._gated:
            up, gate = self.up_gate(hidden_states)[0].chunk(2, dim=-1)
            return self.down(up * F.silu(gate))[0]
        return self.down(relu2(self.up(hidden_states)[0], fast_math=False))[0]


class ErgoMoEFeedForward(nn.Module):
    def __init__(
        self,
        c: ErgoConfig,
        lid: int,
        qcfg,
        prefix: str,
        *,
        host_backed_weights: bool = False,
    ) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        h, ne, self.rms_norm_eps = c.hidden_size, c.num_experts, c.rms_norm_eps
        self.layer_id = lid
        self.attn_tp_size, self.attn_tp_rank = p.attn_tp_size, p.attn_tp_rank
        self.allreduce_ep = p.moe_ep_size > 1 and get_moe_a2a_backend().is_none()
        if self.allreduce_ep and self.attn_tp_size != p.moe_ep_size:
            raise ValueError(
                "Ergo all-reduce EP (--moe-a2a-backend none) needs every EP rank "
                "to hold all tokens: use attention TP over the whole EP group "
                "(no attention DP)."
            )
        self.use_mega_moe = use_ergo_mega_moe()
        if host_backed_weights:
            _validate_host_backed_experts(qcfg, layer_id=lid)
        if self.use_mega_moe:
            check_ergo_mega_moe_parallelism()
        num_physical_experts = ne + get_exec().moe.ep_num_redundant_experts
        if num_physical_experts % p.moe_ep_size != 0:
            raise ValueError(
                f"Ergo physical experts ({num_physical_experts}) must be divisible "
                f"by --ep-size ({p.moe_ep_size})"
            )
        n_loc = num_physical_experts // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * n_loc
        self.end_local_expert_id = self.first_local_expert_id + n_loc
        # The AITER runner keeps global expert ids and masks the experts of other
        # ranks, while the per-expert norm indexes this rank's scale table.
        self.keeps_global_expert_ids = get_moe_runner_backend().is_aiter()
        if get_moe_runner_backend().is_flashinfer_mxfp4():
            raise ValueError(
                "Ergo non-gated relu2 experts with per-expert RMSNorm are not "
                "supported with --moe-runner-backend flashinfer_mxfp4; use "
                f"--moe-runner-backend deep_gemm (layer_id={lid}, rank={p.moe_ep_rank})."
            )
        self.gate_kernel = nn.Parameter(torch.empty(ne, h, dtype=torch.bfloat16))
        self.router_bias = nn.Parameter(torch.empty(ne, dtype=torch.float32))
        tk = {"top_k": c.num_experts_per_tok, "layer_id": lid, "renormalize": True}
        tk |= {"scoring_func": "sigmoid", "correction_bias": self.router_bias}
        tk |= {"routed_scaling_factor": c.moe_routed_scaling_factor}
        tk |= {"apply_routed_scaling_factor_on_output": True}
        self.topk_router = TopK(**tk, output_format=TopKOutputFormat.STANDARD)
        is_mxfp8 = isinstance(qcfg, Fp8Config) and qcfg.use_mxfp8
        dg = get_moe_runner_backend().is_deep_gemm()
        q_on_load = is_mxfp8 and not qcfg.is_checkpoint_fp8_serialized and dg
        self.quantize_experts_on_load = q_on_load
        ex_qcfg = copy.copy(qcfg) if q_on_load else qcfg
        if q_on_load:
            ex_qcfg.is_checkpoint_fp8_serialized = True
        pf = lambda n: add_prefix(n, prefix)
        ex = {
            "num_experts": num_physical_experts,
            "top_k": c.num_experts_per_tok,
            "hidden_size": h,
        }
        ex |= {"intermediate_size": c.moe_intermediate_size, "layer_id": lid}
        ex |= {"quant_config": ex_qcfg, "prefix": pf("experts")}
        ex |= {"activation": "relu2", "is_gated": False, "inplace": False}
        self.experts = FusedMoE(
            **ex,
            no_combine=True,
            no_combine_rows=True,
            host_backed_weights=host_backed_weights,
        )
        host_weights = getattr(self.experts, "_host_backed_weights", {})
        self.host_expert_weights: dict[str, torch.Tensor] = (
            {
                "up_proj": host_weights["w13_weight"],
                "down_proj": host_weights["w2_weight"],
            }
            if host_weights
            else {}
        )
        # Keep norm scales in the same local physical slots as the routed weights.
        self.expert_output_norm = ErgoNormScale((n_loc, h))
        sh_tp = (p.shared_experts_tp_size or 1) > 1
        self.shard_shared_expert = sh_tp
        si = c.shared_intermediate_size
        s_kw = {"bias": False, "parallel_group": "attn_tp" if sh_tp else "replicated"}
        self.shared_up_proj = _lin.ColumnParallelLinear(
            h, si, prefix=pf("shared_up_proj"), **s_kw
        )
        d_kw = {"prefix": pf("shared_down_proj"), "use_dp_attention_reduce": sh_tp}
        self.shared_down_proj = _lin.RowParallelLinear(si, h, **d_kw, **s_kw)
        self.shared_expert_output_norm = ErgoNormScale((h,))

    def _should_combine_shared(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> bool:
        if not self.shard_shared_expert or self.use_mega_moe:
            return False
        # Preserve prefill reduction order.
        if not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            return False
        # Oversized packed buffers spill from custom all-reduce to NCCL.
        packed_bytes = 2 * hidden_states.numel() * hidden_states.element_size()
        return packed_bytes <= _packed_allreduce_max_bytes(get_parallel().attn_tp_group)

    def get_moe_weights(self) -> list[torch.Tensor]:
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ] + [self.expert_output_norm.scale.data]

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        combine_shared = self._should_combine_shared(hidden_states, forward_batch)
        shared, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(
            relu2(shared, fast_math=False), skip_all_reduce=combine_shared
        )
        if self.use_mega_moe:
            routed = forward_ergo_mega_moe(
                self, hidden_states, forward_batch=forward_batch
            )
        elif self.allreduce_ep:
            routed = self._routed_experts(hidden_states)
            shared, routed = self._reduce_allreduce_ep(
                shared, routed, combine_shared=combine_shared
            )
        elif self.attn_tp_size == 1:
            routed = self._routed_experts(hidden_states)
        else:
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            routed_slice = self._routed_experts(
                hidden_states.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            )
            shared, routed = self._gather_routed_slices(
                shared,
                routed_slice,
                num_tokens=hidden_states.shape[0],
                combine_shared=combine_shared,
            )
        if (
            _is_gfx95
            and shared.shape[0] > 0
            and shared.dtype == routed.dtype == hidden_states.dtype == torch.bfloat16
            and shared.is_contiguous()
            and routed.is_contiguous()
        ):
            return fused_rmsnorm(
                shared,
                self.shared_expert_output_norm.scale,
                self.rms_norm_eps,
                inplace=True,
                post_add=routed,
            )
        shared_normed = _rms_norm_rows_(
            shared, self.shared_expert_output_norm.scale, self.rms_norm_eps
        )
        return (routed.float() + shared_normed.float()).to(hidden_states.dtype)

    def allocate_mega_moe_buffer(self):
        if getattr(self.experts, "_has_host_backed_weights", False):
            return None
        return allocate_ergo_mega_moe_buffer(self)

    def _allreduce_packed_shared_routed(
        self,
        group,
        shared: torch.Tensor,
        routed: torch.Tensor,
        first_token: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = shared.shape[0]
        with use_symmetric_memory(group):
            combined = shared.new_empty((2 * num_tokens, shared.shape[-1]))
        pack_shared_routed(combined, shared, routed, first_token)
        combined = group.all_reduce(combined)
        return combined[:num_tokens], combined[num_tokens:]

    def _reduce_allreduce_ep(
        self,
        shared: torch.Tensor,
        routed: torch.Tensor,
        *,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if routed.shape[0] == 0:
            return shared, routed
        group = get_parallel().attn_tp_group
        if combine_shared:
            return self._allreduce_packed_shared_routed(group, shared, routed, 0)
        return shared, group.all_reduce(routed)

    def _gather_routed_slices(
        self,
        shared: torch.Tensor,
        routed_slice: torch.Tensor,
        *,
        num_tokens: int,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_tokens == 0:
            return shared, routed_slice
        q, rem = divmod(num_tokens, self.attn_tp_size)
        group = get_parallel().attn_tp_group
        if combine_shared:
            first_token = (
                self.attn_tp_rank * (q + 1)
                if self.attn_tp_rank < rem
                else rem * (q + 1) + (self.attn_tp_rank - rem) * q
            )
            # Keep shared partials separate until after reduction: RMSNorm
            # is nonlinear, while routed token slices have disjoint owners.
            return self._allreduce_packed_shared_routed(
                group, shared, routed_slice, first_token
            )
        if rem == 0:
            return shared, group.all_gather(routed_slice, dim=0)
        slice_size, h = q + 1, routed_slice.shape[-1]
        if routed_slice.shape[0] == slice_size:
            padded = routed_slice
        else:
            padded = routed_slice.new_zeros((slice_size, h))
            padded[: routed_slice.shape[0]] = routed_slice
        g = group.all_gather(padded, dim=0).view(self.attn_tp_size, slice_size, h)
        head = g[:rem].reshape(-1, h)
        routed = head if q == 0 else torch.cat((head, g[rem:, :q].reshape(-1, h)), 0)
        return shared, routed

    def _routed_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # DeepEP v2 reads prefill receive counts on the host between graph segments.
        if (
            is_in_breakable_cuda_graph()
            and is_in_prefill_graph_scope()
            and get_moe_a2a_backend().is_deepep_v2()
        ):
            routed = torch.empty_like(hidden_states)
            self._run_routed_experts_into(hidden_states, routed)
            return routed
        return self._run_routed_experts(hidden_states)

    @eager_on_graph
    def _run_routed_experts_into(
        self, hidden_states: torch.Tensor, routed: torch.Tensor
    ) -> None:
        # Graph capture and warmup clear the extend flag the dispatcher reads.
        with get_forward().scoped(is_extend_in_batch=True):
            routed.copy_(self._run_routed_experts(hidden_states))

    def compute_router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return linear_bf16_fp32(hidden_states, self.gate_kernel)

    def _run_routed_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits = self.compute_router_logits(hidden_states)
        topk_output = self.topk_router(hidden_states, router_logits)
        dispatcher = self.experts.dispatcher
        dispatch_output = dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        routes = self.experts.run_moe_core(dispatch_output=dispatch_output)
        return dispatcher.combine(
            combine_input=self._finalize_routes(dispatch_output, routes)
        )

    def _local_expert_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Expert ids as slots of this rank's experts.

        Ids of other ranks' experts fall outside [0, n_local), which the finalize kernels
        already treat as "not on this rank".
        """
        ids = topk_ids.to(torch.int32)
        return ids - self.first_local_expert_id if self.keeps_global_expert_ids else ids

    def _finalize_routes(
        self, d_out: DispatchOutput, routes: CombineInput
    ) -> CombineInput:
        scales = self.expert_output_norm.scale
        if isinstance(routes, StandardCombineInput):
            local_topk = d_out.topk_output
            rows = routes.hidden_states
            if (
                _is_gfx95
                and self.allreduce_ep
                and routes.route_index is None
                and rows.shape[1:] == (8, 8192)
                and rows.dtype == torch.bfloat16
                and rows.is_contiguous()
                and scales.is_contiguous()
            ):
                # AITER retains global IDs. Already-local IDs (remote = -1)
                # must index this rank's scale slice without another offset.
                first_expert = (
                    self.first_local_expert_id if self.keeps_global_expert_ids else 0
                )
                return StandardCombineInput(
                    hidden_states=finalize_local_routes(
                        rows,
                        local_topk.topk_ids,
                        local_topk.topk_weights,
                        scales,
                        first_expert,
                        self.rms_norm_eps,
                    )
                )
            local_ids = self._local_expert_ids(local_topk.topk_ids)
            if routes.route_index is not None:
                return StandardCombineInput(
                    hidden_states=_ep.expert_rmsnorm_weighted_sum_indexed(
                        routes.hidden_states,
                        routes.route_index,
                        local_ids,
                        local_topk.topk_weights.float(),
                        scales,
                        self.rms_norm_eps,
                    )
                )
            return StandardCombineInput(
                hidden_states=_ep.expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    local_ids,
                    local_topk.topk_weights.float(),
                    scales,
                    self.rms_norm_eps,
                )
            )
        assert isinstance(routes, DeepEPv2CombineInput)
        if routes.routewise_layout == RoutewiseLayout.TOKEN_TOPK:
            return DeepEPv2CombineInput(
                _ep.expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    d_out.topk_ids.to(torch.int32),
                    routes.topk_weights.float(),
                    scales,
                    self.rms_norm_eps,
                ),
                routes.topk_weights,
            )
        _ep.expert_rmsnorm_masked_inplace(
            routes.hidden_states,
            d_out.psum_num_recv_tokens_per_expert,
            scales,
            self.rms_norm_eps,
            alignment=d_out.expert_alignment,
            token_programs=min(32, max(8, -(-d_out.expected_m // 32))),
            route_weights=routes.topk_weights.float(),
        )
        return DeepEPv2CombineInput(routes.hidden_states, None)


class ErgoRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(size, dtype=torch.float32)), eps

    forward = lambda s, x: F.rms_norm(x.float(), s.weight.shape, s.weight, s.eps)


class ErgoNormScale(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    _direct_weight_update_error = (
        "ErgoResidual caches derived coefficients and requires checkpoint-format "
        "weight updates to refresh them; load_format='direct' is not supported."
    )

    def __init__(self, h: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(h, dtype=torch.float32))
        for buf in ("branch_coefficient", "residual_coefficient"):
            self.register_buffer(buf, torch.empty(h, dtype=torch.float32), False)

    forward = lambda s, b, r: s.branch_coefficient * b + s.residual_coefficient * r

    def refresh_coefficients(self) -> None:
        s = self.scale.data
        sig = torch.sigmoid(s)
        # Update in place so captured CUDA graphs keep valid buffer addresses.
        self.branch_coefficient.copy_(sig)
        # Rewritten sqrt(1 - sigmoid^2) avoids cancellation at large positive scales.
        hi = sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s))
        rc = torch.where(s < 1.0, torch.sqrt(1.0 - sig * sig), hi)
        self.residual_coefficient.copy_(rc)


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")
_DEFAULT_PACKED_ALLREDUCE_MAX_BYTES = 16 * 1024 * 1024


def _packed_allreduce_max_bytes(group) -> int:
    # ca_comm varies across v1, v2, aiter, and CPU test doubles.
    ca_comm = getattr(group, "ca_comm", None)
    if ca_comm is not None and not getattr(ca_comm, "disabled", True):
        max_size = getattr(ca_comm, "max_size", None)
        if max_size is not None and max_size > 0:
            return max_size
    return _DEFAULT_PACKED_ALLREDUCE_MAX_BYTES


def _validate_host_backed_experts(quant_config, *, layer_id: int) -> None:
    context = (
        f"Host-backed Ergo experts "
        f"(rank={get_parallel().moe_ep_rank}, layer={layer_id})"
    )
    backend = get_moe_runner_backend()
    if not backend.is_deep_gemm():
        raise ValueError(
            f"{context} require --moe-runner-backend deep_gemm so post-load "
            f"hooks preserve host weight pointers; got {backend.value!r}."
        )
    a2a_backend = get_moe_a2a_backend()
    if a2a_backend.is_megamoe() or a2a_backend.is_flashinfer_megamoe():
        raise ValueError(
            f"{context} do not support --moe-a2a-backend {a2a_backend.value!r}; "
            "use more GPUs so all routed experts fit in GPU memory, or switch to "
            "--moe-a2a-backend deepep_v2 or none."
        )
    if quant_config is None:
        return
    if isinstance(quant_config, Fp8Config) and quant_config.use_mxfp8:
        if Fp8MoEMethod.will_convert_mxfp8_to_block(quant_config):
            raise ValueError(
                f"{context} do not support MXFP8-to-block-FP8 conversion "
                "(SGLANG_FORCE_MXFP8_BLOCK_CONVERT), which replaces "
                "host-backed weight parameters with GPU tensors after loading."
            )
        return
    if isinstance(quant_config, Mxfp4Config):
        if quant_config.is_checkpoint_mxfp4_serialized:
            return
        raise ValueError(
            f"{context} do not support online MXFP4 quantization, which repacks "
            "weights onto GPU after loading; use a static pre-quantized MXFP4 "
            "checkpoint with DeepGEMM instead."
        )
    raise ValueError(
        f"{context} only support BF16, MXFP8, and static MXFP4 checkpoints "
        f"under DeepGEMM; got {type(quant_config).__name__}."
    )


def _blend(br, res, bn: ErgoRMSNorm, blend: ErgoResidual, nn_: ErgoRMSNorm):
    if br.shape[0] == 0:
        res = blend(bn(br), res)
        return res, nn_(res).to(br.dtype)
    bc, rc = blend.branch_coefficient, blend.residual_coefficient
    return ergo_norm_residual_norm(br, res, bn.weight, bc, rc, nn_.weight, eps=bn.eps)


def _rms_norm_rows_(rows: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rows if rows.shape[0] == 0 else fused_rmsnorm(rows, w, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    sfx = _SHARED_EXPERT_WEIGHT_SUFFIXES
    names = {
        n.removesuffix(".weight") if n.endswith(sfx) else n
        for n, _ in model.named_parameters()
        if ".experts." not in n
    }
    for name, mod in model.named_modules():
        if isinstance(mod, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(mod)}
    return names


def _expert_stack_params(mod: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    ex, qm = mod.experts, mod.experts.quant_method
    params = {"up_proj": ex.w13_weight, "down_proj": ex.w2_weight}
    online = mod.quantize_experts_on_load or isinstance(qm, Mxfp4OnlineMoEMethod)
    if not online and ex.w13_weight.element_size() == 1:
        if isinstance(qm, Fp8MoEMethod):
            s1, s2 = ex.w13_weight_scale_inv, ex.w2_weight_scale_inv
        elif isinstance(qm, Mxfp4MoEMethod):
            s1, s2 = ex.w13_weight_scale, ex.w2_weight_scale
        else:
            raise ValueError(f"Unsupported Ergo expert quant: {type(qm).__name__}")
        params |= {"up_proj_scale": s1, "down_proj_scale": s2}
    return params


def _load_checkpoint_weight(mod: nn.Module, leaf: str, weight: torch.Tensor) -> None:
    if isinstance(mod, _lin.QKVParallelLinear):
        hs = mod.head_size
        qs, kvs = mod.total_num_heads * hs, mod.total_num_kv_heads * hs
        for sid, shard in zip(("q", "k", "v"), weight.split([qs, kvs, kvs], dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(mod, _lin.MergedColumnParallelLinear):
        for sid, shard in enumerate(weight.chunk(2, dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(
        mod,
        (
            _lin.ColumnParallelLinear,
            _lin.RowParallelLinear,
            _vpe.VocabParallelEmbedding,
        ),
    ):
        mod.weight_loader(mod.weight, weight)
    elif leaf in ("shared_up_proj", "shared_down_proj"):
        lin = getattr(mod, leaf)
        lin.weight_loader(lin.weight, weight.t())
    elif leaf == "gate_kernel":
        mod.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(mod, leaf)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo {leaf}: {tuple(weight.shape)} != {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _local_physical_to_logical(mod: ErgoMoEFeedForward) -> list[int]:
    meta = get_global_expert_location_metadata()
    if meta is not None and hasattr(mod, "layer_id"):
        return meta.physical_to_logical_map_cpu[
            mod.layer_id, mod.first_local_expert_id : mod.end_local_expert_id
        ].tolist()
    return list(range(mod.first_local_expert_id, mod.end_local_expert_id))


def _match_local_experts(
    mod: ErgoMoEFeedForward, first_id: int, num_weights: int
) -> list[tuple[int, int]]:
    end_id = first_id + num_weights
    return [
        (slot, lid - first_id)
        for slot, lid in enumerate(_local_physical_to_logical(mod))
        if first_id <= lid < end_id
    ]


def _is_contiguous_range(indices: list[int]) -> bool:
    return (
        bool(indices)
        and indices[-1] - indices[0] + 1 == len(indices)
        and all(b == a + 1 for a, b in zip(indices, indices[1:]))
    )


def _gather_rows(tensor: torch.Tensor, src_ids: list[int]) -> torch.Tensor:
    if _is_contiguous_range(src_ids):
        return tensor[src_ids[0] : src_ids[-1] + 1]
    if tensor.element_size() == 1:
        # PyTorch lacks CPU fancy indexing (index_cpu) for 1-byte FP8/UE8M0 dtypes.
        return torch.stack([tensor[i].view(torch.uint8) for i in src_ids], dim=0).view(
            tensor.dtype
        )
    return tensor[src_ids]


def _copy_slots(dst: torch.Tensor, dst_slots: list[int], src: torch.Tensor) -> None:
    if _is_contiguous_range(dst_slots):
        dst[dst_slots[0] : dst_slots[-1] + 1].copy_(src)
    else:
        for i, slot in enumerate(dst_slots):
            dst[slot].copy_(src[i])


def _load_expert_output_norm(
    mod: ErgoNormScale,
    leaf_name: str,
    weight: torch.Tensor,
    matches: list[tuple[int, int]],
) -> list[int]:
    if weight.ndim != 2 or weight.shape[1] != mod.scale.shape[1]:
        raise ValueError(
            f"Ergo {leaf_name}: {tuple(weight.shape)} != (*, {mod.scale.shape[1]})"
        )
    if not matches:
        return []
    dst_slots = [slot for slot, _ in matches]
    src_ids = [src_i for _, src_i in matches]
    if _is_contiguous_range(dst_slots) and _is_contiguous_range(src_ids):
        mod.scale.data[dst_slots[0] : dst_slots[-1] + 1].copy_(
            weight[src_ids[0] : src_ids[-1] + 1]
        )
    else:
        for slot, src_i in matches:
            mod.scale.data[slot].copy_(weight[src_i])
    return dst_slots


def _load_experts(
    mod,
    leaf_name: str,
    experts: torch.Tensor,
    matches: list[tuple[int, int]],
) -> list[int]:
    ex = mod.experts
    qm, param = ex.quant_method, _expert_stack_params(mod)[leaf_name]
    stack = getattr(mod, "host_expert_weights", {}).get(leaf_name, param.data)
    is_mxfp4_online = isinstance(qm, Mxfp4OnlineMoEMethod)
    bad_f = not (experts.is_floating_point() and param.dtype == torch.uint8)
    if is_mxfp4_online and bad_f:
        msg = f"Ergo online MXFP4 {leaf_name}: {experts.dtype}->{param.dtype}"
        raise ValueError(msg)
    if not (is_mxfp4_online or mod.quantize_experts_on_load):
        if experts.dtype != param.dtype:
            msg = f"Ergo expert {leaf_name}: {experts.dtype} != {param.dtype}"
            raise ValueError(msg)
    if not matches:
        return []
    dst_slots = [slot for slot, _ in matches]
    src_ids = [src_i for _, src_i in matches]
    # Packed weights and UE8M0 scales already store the input dim last.
    needs_t = (
        mod.quantize_experts_on_load or is_mxfp4_online or param.element_size() != 1
    )
    up = leaf_name == "up_proj"
    if not (is_mxfp4_online or mod.quantize_experts_on_load):
        if _is_contiguous_range(dst_slots) and _is_contiguous_range(src_ids):
            loc = experts[src_ids[0] : src_ids[-1] + 1]
            stack[dst_slots[0] : dst_slots[-1] + 1].copy_(
                loc.transpose(1, 2) if needs_t else loc
            )
        else:
            for slot, src_i in matches:
                row = experts[src_i]
                stack[slot].copy_(row.transpose(0, 1) if needs_t else row)
        return dst_slots
    loc = _gather_rows(experts, src_ids)
    if needs_t:
        loc = loc.transpose(1, 2)
    if is_mxfp4_online:
        pn = "w13_weight" if up else "w2_weight"
        if _is_contiguous_range(dst_slots):
            qm.load_online_slab(ex, pn, slice(dst_slots[0], dst_slots[-1] + 1), loc)
        else:
            for i, slot in enumerate(dst_slots):
                qm.load_online_slab(ex, pn, slice(slot, slot + 1), loc[i : i + 1])
    else:
        scale = ex.w13_weight_scale_inv if up else ex.w2_weight_scale_inv
        loc = loc.to(param.device, ex.params_dtype).contiguous()
        qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
        _copy_slots(stack, dst_slots, qw.view(loc.shape))
        _copy_slots(
            scale.data, dst_slots, su8.view((len(dst_slots), *scale.data.shape[1:]))
        )
    return dst_slots


EntryClass = ErgoForCausalLM
