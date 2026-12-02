# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import re
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm
from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm
from sglang.kernels.ops.moe.ep_moe_kernels import (
    expert_rmsnorm_masked_inplace,
    expert_rmsnorm_weighted_sum,
)
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.aux_hidden_states import AuxHiddenStates
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_parallel


class ErgoModel(nn.Module):
    def __init__(
        self,
        c: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        self.tok_embeddings = VocabParallelEmbedding(
            c.vocab_size,
            c.hidden_size,
            params_dtype=torch.float32,
            prefix=add_prefix("tok_embeddings", prefix),
            use_attn_tp_group=is_dp_attention_enabled(),
        )
        self.layers = nn.ModuleList(
            ErgoBlock(c, i, quant_config, add_prefix(f"layers.{i}", prefix))
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.aux_capture_layer_ids: tuple[int, ...] = ()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        x = self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        res = x.float()
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        aux = []
        for lid, layer in enumerate(self.layers):
            res, hidden = layer(res, hidden, next_norms[lid], positions, forward_batch)
            if lid in self.aux_capture_layer_ids:
                aux.append(res.to(self.compute_dtype))
        return hidden, aux or None


class ErgoForCausalLM(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = ErgoModel(config, quant_config, prefix)
        self.output = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("output", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        hidden, aux = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden, self.output, forward_batch, aux_hidden_states=aux
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected, loaded, local_ex = _checkpoint_weight_names(self), set(), {}
        p = get_parallel()
        for ckpt_name, weight in weights:
            m = re.fullmatch(r"(.+)\[(\d+):\d+\]", ckpt_name)
            name, first_id = (m.group(1), int(m.group(2))) if m else (ckpt_name, 0)
            name = name if name.startswith("output.") else f"model.{name}"
            if name not in expected:
                raise ValueError(
                    f"Unexpected Ergo checkpoint weight: {ckpt_name} (rank={p.tp_rank})"
                )
            mod_name, _, leaf = name.rpartition(".")
            mod = self.get_submodule(mod_name)
            if isinstance(mod, ErgoMoEFeedForward) and leaf in _expert_stack_params(
                mod
            ):
                ids = _load_experts(mod, leaf, weight, first_id)
                local_ex.setdefault(name, set()).update(ids)
            else:
                _load_checkpoint_weight(mod, leaf, weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, covered in local_ex.items():
                mod_n = name.rpartition(".")[0]
                n_loc = self.get_submodule(mod_n).experts.num_local_experts
                if len(covered) != n_loc:
                    raise ValueError(
                        f"Ergo checkpoint has {len(covered)} of this rank's {n_loc} "
                        f"experts for {name} (ep_rank={p.moe_ep_rank})"
                    )
                loaded.add(name)
            if missing := sorted(expected - loaded):
                raise ValueError(
                    f"Missing Ergo checkpoint weights (rank={p.tp_rank}): {missing[:10]}"
                )
        self.post_load_weights()

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
        self._weights_loaded = True

    def get_input_embeddings(self) -> nn.Module:
        return self.model.tok_embeddings

    @property
    def lm_head(self) -> nn.Module:
        return self.output

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.tok_embeddings.weight, self.output.weight

    def get_attention_sliding_window_size(self) -> int:
        return self.config.local_attention_window - 1

    @property
    def capture_aux_hidden_states(self) -> bool:
        return bool(self.model.aux_capture_layer_ids)

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= lid < len(self.model.layers) for lid in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)


class ErgoBlock(nn.Module):
    def __init__(
        self, c: ErgoConfig, lid: int, qcfg: Optional[QuantizationConfig], prefix: str
    ) -> None:
        super().__init__()
        h, eps = c.hidden_size, c.rms_norm_eps
        self.attention_norm = ErgoRMSNorm(h, eps)
        self.attention = ErgoAttention(c, lid, add_prefix("attention", prefix))
        self.post_attention_norm = ErgoRMSNorm(h, eps)
        self.post_attention_residual = ErgoResidual(h)
        self.ffn_norm = ErgoRMSNorm(h, eps)
        pfx = add_prefix("feed_forward", prefix)
        if not c.num_experts:
            self.feed_forward = ErgoSwiGLUFeedForward(c, prefix=pfx)
        elif lid < c.num_dense_blocks:
            self.feed_forward = ErgoReluSquaredFeedForward(c, prefix=pfx)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        self.wqkv = QKVParallelLinear(
            h, hd, nh, nkv, prefix=add_prefix("wqkv", prefix), **kw
        )
        self.wo = RowParallelLinear(
            nh * hd,
            h,
            prefix=add_prefix("wo", prefix),
            use_dp_attention_reduce=True,
            **kw,
        )
        self.q_norm, self.k_norm = ErgoRMSNorm(hd, eps), ErgoRMSNorm(hd, eps)
        r_kw = dict(
            rotary_dim=hd,
            max_position=c.max_position_embeddings,
            base=c.rope_theta,
            is_neox_style=False,
        )
        self.rotary_emb = get_rope(hd, **r_kw) if is_local else None
        gs = c.global_attention_scale
        g_scale = gs if not is_local and gs is not None else 1.0
        win = c.local_attention_window - 1 if is_local else -1
        q = self.wqkv
        self.attn = RadixAttention(
            q.num_heads,
            hd,
            hd**-0.5 * g_scale,
            num_kv_heads=q.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=win,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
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


class ErgoSwiGLUFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        h, d = c.hidden_size, c.intermediate_size
        kw = {"bias": False, "parallel_group": "attn_tp"}
        self.up_gate = MergedColumnParallelLinear(
            h, [d, d], prefix=add_prefix("up_gate", prefix), **kw
        )
        self.down = RowParallelLinear(
            d, h, prefix=add_prefix("down", prefix), use_dp_attention_reduce=True, **kw
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        up, gate = self.up_gate(hidden_states)[0].chunk(2, dim=-1)
        return self.down(up * F.silu(gate))[0]


class ErgoReluSquaredFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        h, d = c.hidden_size, c.first_dense_intermediate_size
        kw = {"bias": False, "parallel_group": "attn_tp"}
        self.up = ColumnParallelLinear(h, d, prefix=add_prefix("up", prefix), **kw)
        self.down = RowParallelLinear(
            d, h, prefix=add_prefix("down", prefix), use_dp_attention_reduce=True, **kw
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        return self.down(relu2(self.up(hidden_states)[0], fast_math=False))[0]


class ErgoMoEFeedForward(nn.Module):
    def __init__(
        self,
        c: ErgoConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        h, ne, self.rms_norm_eps = c.hidden_size, c.num_experts, c.rms_norm_eps
        self.attn_tp_size, self.attn_tp_rank = p.attn_tp_size, p.attn_tp_rank
        n_loc = ne // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * n_loc
        self.end_local_expert_id = self.first_local_expert_id + n_loc
        self.gate_kernel = nn.Parameter(torch.empty(ne, h, dtype=torch.bfloat16))
        self.router_bias = nn.Parameter(torch.empty(ne, dtype=torch.float32))
        self.topk_router = TopK(
            top_k=c.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=self.router_bias,
            routed_scaling_factor=c.moe_routed_scaling_factor,
            apply_routed_scaling_factor_on_output=True,
            output_format=TopKOutputFormat.STANDARD,
        )
        self.quantize_experts_on_load = (
            isinstance(quant_config, Fp8Config)
            and quant_config.use_mxfp8
            and not quant_config.is_checkpoint_fp8_serialized
            and get_moe_runner_backend().is_deep_gemm()
        )
        ex_qcfg = quant_config
        if self.quantize_experts_on_load:
            ex_qcfg = copy.copy(quant_config)
            ex_qcfg.is_checkpoint_fp8_serialized = True
        self.experts = FusedMoE(
            num_experts=ne,
            top_k=c.num_experts_per_tok,
            hidden_size=h,
            intermediate_size=c.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=ex_qcfg,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            is_gated=False,
            inplace=False,
            no_combine=True,
        )
        self.expert_output_norm = ErgoNormScale((ne, h))
        sh_tp = p.enable_shared_experts_attn_tp and self.attn_tp_size > 1
        s_kw = {"bias": False, "parallel_group": "attn_tp" if sh_tp else "replicated"}
        si = c.shared_intermediate_size
        self.shared_up_proj = ColumnParallelLinear(
            h, si, prefix=add_prefix("shared_up_proj", prefix), **s_kw
        )
        self.shared_down_proj = RowParallelLinear(
            si,
            h,
            prefix=add_prefix("shared_down_proj", prefix),
            use_dp_attention_reduce=sh_tp,
            **s_kw,
        )
        self.shared_expert_output_norm = ErgoNormScale((h,))

    def forward(self, x: torch.Tensor, fb: ForwardBatch) -> torch.Tensor:
        sh, _ = self.shared_up_proj(x)
        sh, _ = self.shared_down_proj(relu2(sh, fast_math=False))
        if self.attn_tp_size == 1:
            routed = self._run_routed_experts(x)
        else:
            n = x.shape[0]
            q, rem = divmod(n, self.attn_tp_size)
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            r_sl = self._run_routed_experts(
                x.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            )
            grp = get_parallel().attn_tp_group
            if n == 0:
                routed = r_sl
            elif rem == 0:
                routed = grp.all_gather(r_sl, dim=0)
            else:
                sz, h = q + 1, r_sl.shape[-1]
                pad = r_sl if r_sl.shape[0] == sz else r_sl.new_zeros((sz, h))
                if pad is not r_sl:
                    pad[: r_sl.shape[0]] = r_sl
                g = grp.all_gather(pad, dim=0).view(self.attn_tp_size, sz, h)
                head = g[:rem].reshape(-1, h)
                routed = (
                    head if q == 0 else torch.cat((head, g[rem:, :q].reshape(-1, h)), 0)
                )
        sn = self.shared_expert_output_norm.scale
        sh_n = _rms_norm_rows_(sh, sn, self.rms_norm_eps)
        return (routed.float() + sh_n.float()).to(x.dtype)

    def _run_routed_experts(self, x: torch.Tensor) -> torch.Tensor:
        topk_out = self.topk_router(x, F.linear(x.float(), self.gate_kernel.float()))
        disp = self.experts.dispatcher
        d_out = disp.dispatch(hidden_states=x, topk_output=topk_out)
        routes = self.experts.run_moe_core(dispatch_output=d_out)
        return disp.combine(combine_input=self._finalize_routes(d_out, routes))

    def _finalize_routes(
        self, d_out: DispatchOutput, routes: CombineInput
    ) -> CombineInput:
        s0, s1 = self.first_local_expert_id, self.end_local_expert_id
        scales = self.expert_output_norm.scale[s0:s1]
        is_std = isinstance(routes, StandardCombineInput)
        if is_std or routes.routewise_layout == RoutewiseLayout.TOKEN_TOPK:
            ids = d_out.topk_output.topk_ids if is_std else d_out.topk_ids
            w = d_out.topk_output.topk_weights if is_std else routes.topk_weights
            out = expert_rmsnorm_weighted_sum(
                routes.hidden_states,
                ids.to(torch.int32),
                w.float(),
                scales,
                self.rms_norm_eps,
            )
            if is_std:
                return StandardCombineInput(out)
            return DeepEPv2CombineInput(out, routes.topk_weights)
        assert isinstance(routes, DeepEPv2CombineInput)
        expert_rmsnorm_masked_inplace(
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.weight.shape, self.weight, self.eps)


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
            self.register_buffer(
                buf, torch.empty(h, dtype=torch.float32), persistent=False
            )

    def forward(self, branch: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        return self.branch_coefficient * branch + self.residual_coefficient * res

    def refresh_coefficients(self) -> None:
        s = self.scale.data
        sig = torch.sigmoid(s)
        # Update in place so captured CUDA graphs keep valid buffer addresses.
        self.branch_coefficient.copy_(sig)
        # Rewritten sqrt(1 - sigmoid^2) avoids cancellation at large positive scales.
        self.residual_coefficient.copy_(
            torch.where(
                s < 1.0,
                torch.sqrt(1.0 - sig * sig),
                sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
            )
        )


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _blend(
    br: torch.Tensor,
    res: torch.Tensor,
    bn: ErgoRMSNorm,
    blend: ErgoResidual,
    nn_: ErgoRMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    if br.shape[0] == 0:
        res = blend(bn(br), res)
        return res, nn_(res).to(br.dtype)
    return ergo_norm_residual_norm(
        br,
        res,
        branch_norm_weight=bn.weight,
        branch_coefficient=blend.branch_coefficient,
        residual_coefficient=blend.residual_coefficient,
        next_norm_weight=nn_.weight,
        eps=bn.eps,
    )


def _rms_norm_rows_(rows: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rows if rows.shape[0] == 0 else fused_rmsnorm(rows, w, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    names = {
        n.removesuffix(".weight") if n.endswith(_SHARED_EXPERT_WEIGHT_SUFFIXES) else n
        for n, _ in model.named_parameters()
        if ".experts." not in n
    }
    for name, mod in model.named_modules():
        if isinstance(mod, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(mod)}
    return names


def _expert_stack_params(mod: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    ex = mod.experts
    params = {"up_proj": ex.w13_weight, "down_proj": ex.w2_weight}
    if not mod.quantize_experts_on_load and ex.w13_weight.element_size() == 1:
        qm = ex.quant_method
        if isinstance(qm, Fp8MoEMethod):
            s1, s2 = ex.w13_weight_scale_inv, ex.w2_weight_scale_inv
        elif isinstance(qm, Mxfp4MoEMethod):
            s1, s2 = ex.w13_weight_scale, ex.w2_weight_scale
        else:
            raise ValueError(
                f"Unsupported Ergo expert quantization: {type(qm).__name__}"
            )
        params |= {"up_proj_scale": s1, "down_proj_scale": s2}
    return params


def _load_checkpoint_weight(mod: nn.Module, leaf: str, weight: torch.Tensor) -> None:
    if isinstance(mod, QKVParallelLinear):
        hs = mod.head_size
        qs, kvs = mod.total_num_heads * hs, mod.total_num_kv_heads * hs
        for sid, shard in zip(("q", "k", "v"), weight.split([qs, kvs, kvs], dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(mod, MergedColumnParallelLinear):
        for sid, shard in enumerate(weight.chunk(2, dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(
        mod, (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding)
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
                f"Ergo weight {leaf}: got {tuple(weight.shape)}, expected {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _load_experts(
    mod: ErgoMoEFeedForward,
    leaf_name: str,
    experts: torch.Tensor,
    first_expert_id: int,
) -> range:
    param = _expert_stack_params(mod)[leaf_name]
    if not mod.quantize_experts_on_load and experts.dtype != param.dtype:
        raise ValueError(
            f"Ergo expert stack {leaf_name} is {experts.dtype}, expected {param.dtype}"
        )
    lo = max(first_expert_id, mod.first_local_expert_id)
    hi = min(first_expert_id + experts.shape[0], mod.end_local_expert_id)
    if lo >= hi:
        return range(0)
    lo0 = mod.first_local_expert_id
    loc_sl = slice(lo - lo0, hi - lo0)
    loc = experts[lo - first_expert_id : hi - first_expert_id]
    # Packed weights and UE8M0 scales already store the input dim last.
    if mod.quantize_experts_on_load or param.element_size() != 1:
        loc = loc.transpose(1, 2)
    if not mod.quantize_experts_on_load:
        param.data[loc_sl].copy_(loc)
        return range(lo, hi)
    ex = mod.experts
    scale = (
        ex.w13_weight_scale_inv if leaf_name == "up_proj" else ex.w2_weight_scale_inv
    )
    loc = loc.to(param.device, ex.params_dtype).contiguous()
    qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
    param.data[loc_sl].copy_(qw.view(loc.shape))
    scale.data[loc_sl].copy_(su8.view(scale.data[loc_sl].shape))
    return range(lo, hi)


EntryClass = ErgoForCausalLM
