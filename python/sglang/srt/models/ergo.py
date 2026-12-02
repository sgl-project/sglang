# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import logging
import re
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    ergo_moe_out_norm_residual_norm,
    ergo_norm_residual_norm,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    fused_qk_rmsnorm_from_qkv,
    fused_qk_rmsnorm_rope_kv_from_qkv,
    fused_rmsnorm,
)
from sglang.kernels.ops.moe import ep_moe_kernels as _ep
from sglang.kernels.ops.moe.ergo import pack_shared_routed
from sglang.kernels.ops.moe.ergo_router_gemv import router_gemv, router_gemv_covered
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers import linear as _lin
from sglang.srt.layers import vocab_parallel_embedding as _vpe
from sglang.srt.layers.aux_hidden_states import AuxHiddenStates, pack_aux_hidden_states
from sglang.srt.layers.communication.ergo_seq_parallel import (
    MultimemPlane,
    get_multimem_plane,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ergo_persistent_experts import (
    ErgoPersistentExpertsWeights,
    ergo_persistent_experts_supported,
    forward_ergo_persistent_experts,
    init_ergo_persistent_experts_runtime,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import (
    Mxfp4Config,
    Mxfp4MoEMethod,
    Mxfp4OnlineMoEMethod,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    precompile_splitk_tactics,
    register_bf16_splitk_tactics,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import get_forward, get_parallel

logger = logging.getLogger(__name__)


def _router_logits(
    hidden_states: torch.Tensor, gate_kernel: torch.Tensor
) -> torch.Tensor:
    if (
        hidden_states.is_cuda
        and not torch.version.hip
        and torch.cuda.get_device_capability(hidden_states.device)
        in ((10, 0), (10, 3), (10, 7))
        and hidden_states.ndim == gate_kernel.ndim == 2
        and hidden_states.shape[1] == gate_kernel.shape[1]
        and gate_kernel.device == hidden_states.device
        and gate_kernel.is_contiguous()
        and hidden_states.dtype == torch.bfloat16
        and gate_kernel.dtype == torch.bfloat16
        and router_gemv_covered(*hidden_states.shape, gate_kernel.shape[0])
        and hidden_states.data_ptr() % 32 == 0
        and gate_kernel.data_ptr() % 32 == 0
    ):
        return router_gemv(hidden_states.contiguous(), gate_kernel)
    return linear_bf16_fp32(hidden_states, gate_kernel)


_VR_SPLITK_CLUSTER = {
    **{
        (m, 1024, 8192): t
        for m, t in [(5, (64, 8, 8, 10)), (10, (64, 8, 4, 11))]
        + [(m, (64, 16, 4, 10)) for m in (15, 20, 25, 30)]
    },
    **{
        (m, 1280, 8192): t
        for m, t in [(4, (64, 8, 8, 10)), (5, (64, 8, 8, 10)), (8, (64, 8, 8, 10))]
        + [(m, (64, 16, 8, 12)) for m in (10, 12)]
        + [(m, (64, 16, 4, 10)) for m in (15, 16, 20, 24, 25, 28, 30, 32)]
    },
    **{
        (m, 4096, 8192): t
        for m, t in [(5, (128, 8, 4, 9)), (10, (128, 16, 4, 8))]
        + [(m, (64, 32, 2, 13)) for m in (15, 20, 25, 30)]
    },
}
_VR_SPLITK_WARP = {
    (5, 8192, 4096): (16, 8, 128, 8, 1),
    (10, 8192, 4096): (16, 16, 128, 6, 1),
}


def _register_vr_gemm_table() -> bool:
    if not (envs.SGLANG_OPT_ERGO_VR_GEMM_TABLE.get() and current_arch().is_sm(10, 7)):
        return False
    register_bf16_splitk_tactics(cluster=_VR_SPLITK_CLUSTER, warp=_VR_SPLITK_WARP)
    return True


class _SeqShard:
    def __init__(
        self,
        num_tokens: int,
        group,
        *,
        hidden_size: int,
        multimem: Optional[MultimemPlane] = None,
    ) -> None:
        self.group = group
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // group.world_size)
        self.padded_tokens = self.rows * group.world_size
        self.first_row = group.rank_in_group * self.rows
        self.num_real_rows = min(max(num_tokens - self.first_row, 0), self.rows)
        self.hidden_size = hidden_size
        self.multimem = (
            multimem
            if multimem is not None and multimem.fits(self.padded_tokens, hidden_size)
            else None
        )

    def shard(self, full: torch.Tensor) -> torch.Tensor:
        return self.pad_rows(full[self.first_row : self.first_row + self.num_real_rows])

    def pad_rows(self, local: torch.Tensor) -> torch.Tensor:
        if local.shape[0] == self.rows:
            return local
        padded = local.new_zeros((self.rows, *local.shape[1:]))
        padded[: local.shape[0]] = local
        return padded

    def pad(self, full: torch.Tensor) -> torch.Tensor:
        if full.shape[0] == self.padded_tokens:
            return full
        padded = full.new_empty((self.padded_tokens, *full.shape[1:]))
        padded[: full.shape[0]] = full
        padded[full.shape[0] :].zero_()
        return padded

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        if (
            self.multimem is not None
            and local.dtype == torch.bfloat16
            and local.shape[-1] == self.hidden_size
        ):
            return self.multimem.all_gather(local)
        return layernorm_sp.all_gather_token_rows(local, group=self.group)

    def row_parallel(
        self, linear: _lin.RowParallelLinear, x: torch.Tensor
    ) -> torch.Tensor:
        if not (
            self.multimem is not None
            and x.dtype == torch.bfloat16
            and linear.output_size == self.hidden_size
            and isinstance(linear.quant_method, UnquantizedLinearMethod)
        ):
            output, _ = linear(self.pad(x), skip_all_reduce=True)
            return self.reduce_scatter(output)
        partial = self.multimem.partial_rows(self.padded_tokens)
        linear(x, skip_all_reduce=True, output_tensor=partial[: x.shape[0]])
        partial[x.shape[0] :].zero_()
        return self.multimem.reduce_scatter(partial)

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        if partial.shape[0] not in (self.num_tokens, self.padded_tokens):
            raise ValueError(
                f"Expected {self.num_tokens} or {self.padded_tokens} partial rows, "
                f"got {partial.shape[0]}"
            )
        return layernorm_sp.reduce_scatter_token_rows(
            self.pad(partial), group=self.group
        )

    def gather_outputs(
        self, hidden_states: torch.Tensor, aux_hidden_states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        hidden_states = layernorm_sp.all_gather_token_rows(
            hidden_states, group=self.group
        )[: self.num_tokens]
        if not aux_hidden_states:
            return hidden_states, None
        packed = layernorm_sp.all_gather_token_rows(
            pack_aux_hidden_states(aux_hidden_states), group=self.group
        )
        return hidden_states, packed[: self.num_tokens]


def _prefill_seq_shard(
    forward_batch: ForwardBatch,
    num_tokens: int,
    hidden_size: int,
    *,
    enabled: Optional[bool] = None,
    min_tokens: Optional[int] = None,
) -> Optional[_SeqShard]:
    if enabled is None:
        enabled = envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()
    if min_tokens is None:
        min_tokens = max(1, envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get())
    if (
        not enabled
        or torch.version.hip
        or not torch.cuda.is_available()
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or num_tokens < min_tokens
        or get_parallel().attn_tp_size == 1
        or is_dp_attention_enabled()
        or torch.cuda.is_current_stream_capturing()
        or is_in_breakable_cuda_graph()
        or is_in_tc_piecewise_cuda_graph()
    ):
        return None
    return _SeqShard(
        num_tokens,
        get_parallel().attn_tp_group,
        hidden_size=hidden_size,
        multimem=get_multimem_plane(hidden_size),
    )


class ErgoModel(nn.Module):
    def __init__(self, c: ErgoConfig, qcfg=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        dp, pfx = is_dp_attention_enabled(), add_prefix("tok_embeddings", prefix)
        kw = {"params_dtype": torch.float32, "use_attn_tp_group": dp, "prefix": pfx}
        self.tok_embeddings = _vpe.VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, **kw
        )
        self.layers = nn.ModuleList(
            ErgoBlock(c, i, qcfg, add_prefix(f"layers.{i}", prefix))
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self._prefill_seq_parallel = envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()
        self._prefill_seq_parallel_min_tokens = max(
            1, envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get()
        )
        self._prefill_seq_parallel_logged = False
        if self._prefill_seq_parallel and not is_dp_attention_enabled():
            get_multimem_plane(c.hidden_size)
        self.aux_capture_layer_ids: tuple[int, ...] = ()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        res = (
            self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        ).float()
        seq_shard = (
            _prefill_seq_shard(
                forward_batch,
                res.shape[0],
                res.shape[1],
                enabled=True,
                min_tokens=self._prefill_seq_parallel_min_tokens,
            )
            if self._prefill_seq_parallel
            else None
        )
        if seq_shard is not None:
            if not self._prefill_seq_parallel_logged:
                self._prefill_seq_parallel_logged = True
                if seq_shard.group.rank_in_group == 0:
                    logger.info(
                        "Ergo prefill sequence parallelism on: %d tokens -> %d rows per "
                        "rank (min %d tokens, multimem collectives %s)",
                        res.shape[0],
                        seq_shard.rows,
                        self._prefill_seq_parallel_min_tokens,
                        seq_shard.multimem is not None,
                    )
            res = seq_shard.shard(res)
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        aux = []
        for lid, layer in enumerate(self.layers):
            res, hidden = layer(
                res,
                hidden,
                next_norms[lid],
                positions,
                forward_batch,
                seq_shard=seq_shard,
            )
            if lid in self.aux_capture_layer_ids:
                aux.append(res.to(self.compute_dtype))
        if seq_shard is not None:
            return seq_shard.gather_outputs(hidden, aux)
        return hidden, aux or None


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.model = config, ErgoModel(config, quant_config, prefix)
        dp_lm, pfx = get_parallel().enable_dp_lm_head, add_prefix("output", prefix)
        o_kw = {"prefix": pfx, "use_attn_tp_group": dp_lm}
        self.output = _vpe.ParallelLMHead(config.vocab_size, config.hidden_size, **o_kw)
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False
        self.vr_gemm_table = _register_vr_gemm_table()

    def precompile_kernels_after_loading(self) -> None:
        if self.vr_gemm_table and precompile_splitk_tactics(
            keys={**_VR_SPLITK_CLUSTER, **_VR_SPLITK_WARP}
        ):
            logger.info(
                "Ergo VR200 BF16 GEMM table on (SGLANG_OPT_ERGO_VR_GEMM_TABLE): "
                "%d split-K tactics precompiled",
                len(_VR_SPLITK_CLUSTER) + len(_VR_SPLITK_WARP),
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
            if is_ex and leaf in _expert_stack_params(mod):
                seen = local_ex.setdefault(name, set())
                nw = weight.shape[0] if weight.ndim else 0
                lo = max(first_id, mod.first_local_expert_id)
                hi = min(first_id + nw, mod.end_local_expert_id)
                dup = () if self._weights_loaded else seen.intersection(range(lo, hi))
                if dup:
                    raise ValueError(
                        f"Duplicate Ergo experts {name}: {sorted(dup)[:8]}"
                    )
                pe = getattr(mod, "persistent_experts", None)
                if pe is not None:
                    pe.load_slab(
                        leaf_name=leaf,
                        experts=weight,
                        first_expert_id=first_id,
                    )
                seen.update(_load_experts(mod, leaf, weight, first_id))
            else:
                _load_checkpoint_weight(mod, leaf, weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, cov in local_ex.items():
                mod_e = self.get_submodule(name.rpartition(".")[0]).experts
                if len(cov) != (n_loc := mod_e.num_local_experts):
                    msg = f"Ergo {name}: {len(cov)}/{n_loc} (ep={p.moe_ep_rank})"
                    raise ValueError(msg)
                loaded.add(name)
            if missing := sorted(expected - loaded):
                raise ValueError(
                    f"Missing Ergo weights (r={p.tp_rank}): {missing[:10]}"
                )
        self.post_load_weights()

    def post_load_weights(self) -> None:
        persistent_layers = []
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoMoEFeedForward):
                if module.persistent_experts is not None:
                    persistent_layers.append(module)
        if persistent_layers:
            for module in persistent_layers:
                module.persistent_experts.finalize(
                    output_norm_scale=module.expert_output_norm.scale.data
                )
            init_ergo_persistent_experts_runtime(
                group=get_parallel().attn_tp_group,
                ep_rank=get_parallel().moe_ep_rank,
            )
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
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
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
            self.feed_forward = ErgoMoEFeedForward(c, lid, qcfg, pfx)
        self.post_ffn_norm = ErgoRMSNorm(h, eps)
        self.post_ffn_residual = ErgoResidual(h)

    def forward(
        self,
        res: torch.Tensor,
        x: torch.Tensor,
        next_norm: ErgoRMSNorm,
        pos: torch.Tensor,
        fb: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.attention(x, pos, fb, seq_shard=seq_shard)
        res, ffn_in = _blend(
            a,
            res,
            self.post_attention_norm,
            self.post_attention_residual,
            self.ffn_norm,
        )
        if (
            ffn_in.is_cuda
            and not torch.version.hip
            and ffn_in.dtype in (torch.bfloat16, torch.float16)
            and seq_shard is None
            and isinstance(self.feed_forward, ErgoMoEFeedForward)
            and ffn_in.shape[0] > 0
        ):
            shared, routed = self.feed_forward.forward_parts(ffn_in, fb)
            if shared.dtype == routed.dtype == ffn_in.dtype:
                return ergo_moe_out_norm_residual_norm(
                    shared,
                    routed,
                    res,
                    shared_norm_weight=self.feed_forward.shared_expert_output_norm.scale,
                    branch_norm_weight=self.post_ffn_norm.weight,
                    branch_coefficient=self.post_ffn_residual.branch_coefficient,
                    residual_coefficient=self.post_ffn_residual.residual_coefficient,
                    next_norm_weight=next_norm.weight,
                    eps=self.post_ffn_norm.eps,
                )
            f = fused_rmsnorm(
                shared,
                self.feed_forward.shared_expert_output_norm.scale,
                self.feed_forward.rms_norm_eps,
                residual=routed,
            ).to(ffn_in.dtype)
        else:
            f = self.feed_forward(ffn_in, fb, seq_shard=seq_shard)
        return _blend(f, res, self.post_ffn_norm, self.post_ffn_residual, next_norm)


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

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            hidden_states = seq_shard.gather(hidden_states)[: seq_shard.num_tokens]
        # Idle DP ranks run empty batches, which RoPE cannot reshape.
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        q_size = self.wqkv.q_proj_shard_size
        kv_size = self.wqkv.kv_proj_shard_size
        if self._can_fuse_qk(qkv):
            q = self._norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                attention_output = self.attn(
                    q, None, None, forward_batch, save_kv_cache=False
                )
                if seq_shard is not None:
                    return seq_shard.row_parallel(self.wo, attention_output)
                output, _ = self.wo(attention_output)
                return output
            q, k = fused_qk_rmsnorm_from_qkv(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.eps,
                q_size=q_size,
                k_size=kv_size,
                head_dim=self.head_dim,
            )
            v = qkv[:, q_size + kv_size :]
        else:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q = self._norm_heads(q, self.q_norm)
            k = self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        attention_output = self.attn(q, k, v, forward_batch)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.wo, attention_output)
        output, _ = self.wo(attention_output)
        return output

    def _can_fuse_qk(self, qkv: torch.Tensor) -> bool:
        return (
            qkv.is_cuda
            and not torch.version.hip
            and qkv.ndim == 2
            and qkv.stride(1) == 1
            and qkv.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim in (64, 128, 256)
            and qkv.shape[1]
            == self.wqkv.q_proj_shard_size + 2 * self.wqkv.kv_proj_shard_size
            and all(
                norm.weight.shape == (self.head_dim,)
                and norm.weight.is_contiguous()
                and norm.weight.device == qkv.device
                for norm in (self.q_norm, self.k_norm)
            )
            and self.q_norm.weight.dtype == self.k_norm.weight.dtype
        )

    def _norm_rope_store_kv(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        if (
            not self._can_fuse_qk(qkv)
            or torch.cuda.get_device_capability(qkv.device)[0] < 9
        ):
            return None
        rope = self.rotary_emb
        if rope is not None and not (
            type(rope) is RotaryEmbedding
            and not rope.is_neox_style
            and not rope.use_fallback_kernel
            and rope.rotary_dim == self.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
            and rope.cos_sin_cache.is_contiguous()
            and rope.cos_sin_cache.shape[1:] == (self.head_dim,)
            and rope.cos_sin_cache.device == qkv.device
            and positions.shape == (qkv.shape[0],)
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and positions.device == qkv.device
            and not rope._force_native
        ):
            return None
        fused_kv_write_target = getattr(
            get_attn_backend(), "fused_kv_write_target", None
        )
        target = (
            fused_kv_write_target(self.attn, forward_batch)
            if fused_kv_write_target is not None
            else None
        )
        if target is None or not (
            target.cache_loc.shape == (qkv.shape[0],)
            and target.cache_loc.is_contiguous()
            and target.cache_loc.dtype in (torch.int32, torch.int64)
            and all(
                t.device == qkv.device
                for t in (
                    target.k_cache,
                    target.v_cache,
                    target.cache_loc,
                    target.k_scale,
                    target.v_scale,
                )
            )
        ):
            return None
        return fused_qk_rmsnorm_rope_kv_from_qkv(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            q_size=self.wqkv.q_proj_shard_size,
            k_size=self.wqkv.kv_proj_shard_size,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            quantize_q=target.quantize_q,
        )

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

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            hidden_states = seq_shard.gather(hidden_states)
        if self._gated:
            up_gate, _ = self.up_gate(hidden_states)
            up, gate = up_gate.chunk(2, dim=-1)
            act = up * F.silu(gate)
        else:
            up, _ = self.up(hidden_states)
            act = relu2(up, fast_math=False)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.down, act)
        output, _ = self.down(act)
        return output


class ErgoMoEFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        h, ne, self.rms_norm_eps = c.hidden_size, c.num_experts, c.rms_norm_eps
        self.attn_tp_size, self.attn_tp_rank = p.attn_tp_size, p.attn_tp_rank
        self.allreduce_ep = p.moe_ep_size > 1 and get_moe_a2a_backend().is_none()
        if self.allreduce_ep and self.attn_tp_size != p.moe_ep_size:
            raise ValueError(
                "Ergo all-reduce EP (--moe-a2a-backend none) needs every EP rank "
                "to hold all tokens: use attention TP over the whole EP group "
                "(no attention DP)."
            )
        n_loc = ne // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * n_loc
        self.end_local_expert_id = self.first_local_expert_id + n_loc
        self.global_topk_ids = (
            get_moe_runner_backend().is_flashinfer_mxfp4() and p.moe_ep_size > 1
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
        ex = {"num_experts": ne, "top_k": c.num_experts_per_tok, "hidden_size": h}
        ex |= {"intermediate_size": c.moe_intermediate_size, "layer_id": lid}
        ex |= {"quant_config": ex_qcfg, "prefix": pf("experts")}
        ex |= {"activation": "relu2", "is_gated": False, "inplace": False}
        self.experts = FusedMoE(**ex, no_combine=True, no_combine_rows=True)
        self.expert_output_norm = ErgoNormScale((ne, h))
        self.routed_scaling_factor = c.moe_routed_scaling_factor
        self.persistent_experts: Optional[ErgoPersistentExpertsWeights] = None
        if (
            self.allreduce_ep
            and isinstance(qcfg, Mxfp4Config)
            and qcfg.is_checkpoint_mxfp4_serialized
            and ergo_persistent_experts_supported(
                hidden_size=h,
                intermediate_size=c.moe_intermediate_size,
                num_experts=ne,
                top_k=c.num_experts_per_tok,
                ep_size=p.moe_ep_size,
            )
        ):
            self.persistent_experts = ErgoPersistentExpertsWeights(
                rank=p.moe_ep_rank,
                windows=envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get(),
            )
        sh_tp = p.enable_shared_experts_attn_tp and self.attn_tp_size > 1
        self.shard_shared_expert = sh_tp
        si = c.shared_intermediate_size
        s_kw = {"bias": False, "parallel_group": "attn_tp" if sh_tp else "replicated"}
        self.shared_up_proj = _lin.ColumnParallelLinear(
            h, si, prefix=pf("shared_up_proj"), **s_kw
        )
        d_kw = {"prefix": pf("shared_down_proj"), "use_dp_attention_reduce": sh_tp}
        self.shared_down_proj = _lin.RowParallelLinear(si, h, **d_kw, **s_kw)
        replicate = (
            sh_tp
            and envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()
            and envs.SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT.get()
        )
        dtype = self.shared_up_proj.weight.dtype
        self.register_buffer(
            "prefill_shared_up",
            torch.empty(si, h, dtype=dtype) if replicate else None,
            persistent=False,
        )
        self.register_buffer(
            "prefill_shared_down",
            torch.empty(h, si, dtype=dtype) if replicate else None,
            persistent=False,
        )
        self.shared_expert_output_norm = ErgoNormScale((h,))

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            return self._seq_parallel_forward(hidden_states, seq_shard)
        shared, routed = self.forward_parts(hidden_states, forward_batch)
        shared_normed = _rms_norm_rows_(
            shared, self.shared_expert_output_norm.scale, self.rms_norm_eps
        )
        return (routed.float() + shared_normed.float()).to(hidden_states.dtype)

    def forward_parts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Preserve prefill reduction order and avoid doubling large messages.
        combine_shared = self.shard_shared_expert and (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        )
        shared, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(
            relu2(shared, fast_math=False), skip_all_reduce=combine_shared
        )
        if self.allreduce_ep and self._use_persistent_experts(
            hidden_states, forward_batch
        ):
            routed, shared_sum = forward_ergo_persistent_experts(
                weights=self.persistent_experts,
                hidden_states=hidden_states,
                router_logits=self.compute_router_logits(hidden_states),
                router_bias=self.router_bias,
                shared_partial=shared if combine_shared else None,
                routed_scaling_factor=self.routed_scaling_factor,
                eps=self.rms_norm_eps,
            )
            if combine_shared:
                shared = shared_sum
        elif self.allreduce_ep:
            routed = self._routed_experts(hidden_states)
            shared, routed = self._reduce_allreduce_ep(
                shared, routed, combine_shared=combine_shared
            )
        elif self.attn_tp_size == 1:
            routed = self._routed_experts(hidden_states)
        else:
            num_tokens = hidden_states.shape[0]
            q, rem = divmod(num_tokens, self.attn_tp_size)
            first_token = (
                self.attn_tp_rank * (q + 1)
                if self.attn_tp_rank < rem
                else rem * (q + 1) + (self.attn_tp_rank - rem) * q
            )
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            routed_slice = self._routed_experts(
                hidden_states.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            )
            shared, routed = self._gather_routed_slices(
                shared,
                routed_slice,
                num_tokens=num_tokens,
                q=q,
                rem=rem,
                first_token=first_token,
                combine_shared=combine_shared,
            )
        return shared, routed

    def _use_persistent_experts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> bool:
        if self.persistent_experts is None or not 1 <= hidden_states.shape[0] <= 8:
            return False
        mode = forward_batch.forward_mode
        return mode.is_decode() or mode.is_target_verify()

    def _seq_parallel_forward(
        self, hidden_states: torch.Tensor, seq_shard: _SeqShard
    ) -> torch.Tensor:
        replicated_shared = self.prefill_shared_up is not None
        all_rows = (
            seq_shard.gather(hidden_states)
            if (self.shard_shared_expert and not replicated_shared) or self.allreduce_ep
            else None
        )
        if replicated_shared:
            shared = F.linear(
                relu2(F.linear(hidden_states, self.prefill_shared_up), fast_math=False),
                self.prefill_shared_down,
            )
        elif self.shard_shared_expert:
            shared, _ = self.shared_up_proj(all_rows)
            shared = seq_shard.row_parallel(
                self.shared_down_proj, relu2(shared, fast_math=False)
            )
        else:
            shared, _ = self.shared_up_proj(hidden_states)
            shared, _ = self.shared_down_proj(relu2(shared, fast_math=False))
        if self.allreduce_ep:
            routed = seq_shard.reduce_scatter(
                self._routed_experts(all_rows[: seq_shard.num_tokens])
            )
        else:
            routed = seq_shard.pad_rows(
                self._routed_experts(hidden_states[: seq_shard.num_real_rows])
            )
        return fused_rmsnorm(
            shared,
            self.shared_expert_output_norm.scale,
            self.rms_norm_eps,
            residual=routed,
        ).to(hidden_states.dtype)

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
        q: int,
        rem: int,
        first_token: int,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_tokens == 0:
            return shared, routed_slice
        group = get_parallel().attn_tp_group
        if combine_shared:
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
        if is_in_breakable_cuda_graph() and get_moe_a2a_backend().is_deepep_v2():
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
        return _router_logits(hidden_states, self.gate_kernel)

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
        if not self.global_topk_ids:
            return topk_ids.to(torch.int32)
        local = topk_ids.to(torch.int32) - self.first_local_expert_id
        num_local = self.end_local_expert_id - self.first_local_expert_id
        return torch.where((local >= 0) & (local < num_local), local, -1)

    def _finalize_routes(
        self, d_out: DispatchOutput, routes: CombineInput
    ) -> CombineInput:
        scales = self.expert_output_norm.scale[
            self.first_local_expert_id : self.end_local_expert_id
        ]
        if isinstance(routes, StandardCombineInput):
            local_topk = d_out.topk_output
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
        replicated = (
            mod.prefill_shared_up
            if leaf == "shared_up_proj"
            else mod.prefill_shared_down
        )
        if replicated is not None:
            replicated.copy_(weight.t())
    elif leaf == "gate_kernel":
        mod.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(mod, leaf)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo {leaf}: {tuple(weight.shape)} != {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _load_experts(mod, leaf_name: str, experts: torch.Tensor, first_id: int):
    ex = mod.experts
    qm, param = ex.quant_method, _expert_stack_params(mod)[leaf_name]
    is_mxfp4_online = isinstance(qm, Mxfp4OnlineMoEMethod)
    bad_f = not (experts.is_floating_point() and param.dtype == torch.uint8)
    if is_mxfp4_online and bad_f:
        msg = f"Ergo online MXFP4 {leaf_name}: {experts.dtype}->{param.dtype}"
        raise ValueError(msg)
    if not (is_mxfp4_online or mod.quantize_experts_on_load):
        if experts.dtype != param.dtype:
            msg = f"Ergo expert {leaf_name}: {experts.dtype} != {param.dtype}"
            raise ValueError(msg)
    lo0 = mod.first_local_expert_id
    lo, hi = max(first_id, lo0), min(first_id + len(experts), mod.end_local_expert_id)
    if lo >= hi:
        return range(0)
    loc_sl, loc = slice(lo - lo0, hi - lo0), experts[lo - first_id : hi - first_id]
    # Packed weights and UE8M0 scales already store the input dim last.
    if mod.quantize_experts_on_load or is_mxfp4_online or param.element_size() != 1:
        loc = loc.transpose(1, 2)
    up = leaf_name == "up_proj"
    if is_mxfp4_online:
        qm.load_online_slab(ex, "w13_weight" if up else "w2_weight", loc_sl, loc)
    elif not mod.quantize_experts_on_load:
        param.data[loc_sl].copy_(loc)
    else:
        scale = ex.w13_weight_scale_inv if up else ex.w2_weight_scale_inv
        loc = loc.to(param.device, ex.params_dtype).contiguous()
        qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
        param.data[loc_sl].copy_(qw.view(loc.shape))
        scale.data[loc_sl].copy_(su8.view(scale.data[loc_sl].shape))
    return range(lo, hi)


EntryClass = ErgoForCausalLM
