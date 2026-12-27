# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 single-token decode of the DM1-Flash VLM layers on SM90.

Each layer is a chain of GEMVs with the small ops folded into them, so consecutive GEMVs overlap through programmatic
dependent launch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import DM1VlmBackbone


def fused_decode_supported(backbone: DM1VlmBackbone) -> bool:
    """Whether every layer has packed BF16 weights in the shapes the SM90 kernels take."""
    weight = backbone.embed_tokens.weight
    if weight.device.type != "cuda" or weight.dtype != torch.bfloat16:
        return False
    from sglang.kernels.ops.gemm.bf16_stream_gemv import bf16_stream_gemv_supported

    widths = {weight.shape[1]}
    for layer in backbone.layers:
        if layer.mlp._packed_gate_up is None:
            return False
        widths.add(layer.mlp.local_inter)
        if layer.layer_type == "full_attention":
            attn = layer.self_attn
            if attn.head_dim != 256 or attn.num_heads not in (
                attn.num_kv_heads,
                2 * attn.num_kv_heads,
                4 * attn.num_kv_heads,
            ):
                return False
            widths.add(attn.num_heads * attn.head_dim)
        else:
            gdn = layer.linear_attn
            if (gdn.head_k_dim, gdn.head_v_dim, gdn.conv_kernel) != (128, 128, 4):
                return False
            widths.add(gdn.value_dim)
    return all(bf16_stream_gemv_supported(k) for k in widths)


@torch.no_grad()
def compile_fused_decode(
    backbone: DM1VlmBackbone,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
) -> bool:
    """Compile every kernel with one step on zeros, or return False without fused kernels.

    Raises when the JIT toolchain is unavailable. The step runs no collective, so a
    rank that fails here blocks no other rank.
    """
    if not fused_decode_supported(backbone):
        return False
    embed = backbone.embed_tokens.weight
    device = embed.device
    states: list[torch.Tensor | None] = []
    tails: list[torch.Tensor | None] = []
    for layer in backbone.layers:
        if layer.layer_type == "full_attention":
            states.append(None)
            tails.append(None)
            continue
        gdn = layer.linear_attn
        states.append(torch.zeros((1, gdn.value_dim // 128, 128, 128), device=device))
        tails.append(
            torch.zeros(
                (1, gdn.conv1d.weight.shape[0], 3), dtype=embed.dtype, device=device
            )
        )
    angles = torch.zeros((1, backbone.inv_freq.shape[0]), device=device)
    hidden = fused_decode_layers(
        backbone,
        torch.zeros((1, embed.shape[1]), device=device),
        angles,
        angles,
        torch.zeros((1,), dtype=torch.long, device=device),
        k_caches,
        v_caches,
        states,
        tails,
        None if backbone.tp_size <= 1 else lambda x: x,
    )
    fused_lm_head(
        hidden,
        backbone.norm.weight,
        backbone.cfg.vlm_rms_norm_eps,
        embed[: backbone.cfg.vlm_vocab_size // backbone.tp_size],
    )
    return True


class _ResidualStream:
    """The FP32 residual row between an output GEMV and the next input GEMV, with its add and RMSNorm.

    On one rank the output GEMV adds its row and starts the norm, and the input GEMV only scales. The all-reduce of
    more ranks sits in between, so there the input GEMV does all of it.
    """

    def __init__(
        self,
        hidden: torch.Tensor,
        eps: float,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> None:
        self.hidden = hidden
        self.eps = eps
        self.all_reduce = all_reduce
        self.row: torch.Tensor | None = None
        self.squares: torch.Tensor | None = None

    def read(self, weight: torch.Tensor, norm_weight: torch.Tensor, **epilogue: Any):
        """rmsnorm(residual) @ weight^T."""
        from sglang.kernels.ops.gemm.bf16_stream_gemv import (
            bf16_stream_gemv,
            residual_rmsnorm_stream_gemv,
        )

        if self.squares is not None:
            return bf16_stream_gemv(
                self.row, weight, squares=self.squares, eps=self.eps, **epilogue
            )
        self.hidden, out = residual_rmsnorm_stream_gemv(
            self.hidden, self.row, norm_weight, self.eps, weight, **epilogue
        )
        return out

    def add(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        next_norm_weight: torch.Tensor,
        **scale: Any,
    ) -> None:
        """residual += x @ weight^T. next_norm_weight is the norm of the next read."""
        from sglang.kernels.ops.gemm.bf16_stream_gemv import (
            bf16_stream_gemv,
            bf16_stream_gemv_residual_norm,
        )

        if self.all_reduce is None:
            self.row, self.squares = bf16_stream_gemv_residual_norm(
                x, weight, self.hidden, next_norm_weight, **scale
            )
        else:
            self.row = self.all_reduce(bf16_stream_gemv(x, weight, **scale))

    def finish(self) -> torch.Tensor:
        if self.squares is not None or self.row is None:
            return self.hidden
        return self.hidden + self.row.float()


def fused_decode_layers(
    backbone: DM1VlmBackbone,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slot: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    recurrent_states: list[torch.Tensor | None],
    conv_tails: list[torch.Tensor | None],
    all_reduce: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    """Run all layers on one FP32 hidden row [1, H] and return the final FP32 row. The caches change in place.

    Without all_reduce, hidden changes in place too and is the returned row.
    """
    from sglang.kernels.ops.attention.gdn_decode_step import gdn_decode_step
    from sglang.kernels.ops.attention.gqa_gated_decode import gqa_gated_decode
    from sglang.kernels.ops.gemm.bf16_stream_gemv import GemvEpilogue

    stream = _ResidualStream(hidden, backbone.cfg.vlm_rms_norm_eps, all_reduce)
    next_norms = [layer.input_layernorm.weight for layer in backbone.layers][1:]
    next_norms.append(backbone.norm.weight)
    for idx, layer in enumerate(backbone.layers):
        in_norm = layer.input_layernorm.weight
        mlp_norm = layer.post_attention_layernorm.weight
        if layer.layer_type == "full_attention":
            attn = layer.self_attn
            kv_slot = backbone.cfg.prefix_layer_indices.index(idx)
            mixed = gqa_gated_decode(
                stream.read(attn._packed_qkv, in_norm),
                attn.q_norm.weight,
                attn.k_norm.weight,
                cos,
                sin,
                k_caches[kv_slot],
                v_caches[kv_slot],
                slot,
                attn.rms_norm_eps,
            )
            stream.add(mixed, attn.o_proj.weight, mlp_norm)
        else:
            gdn = layer.linear_attn
            state, conv_tail = recurrent_states[idx], conv_tails[idx]
            assert state is not None and conv_tail is not None
            proj = stream.read(
                gdn._packed_in_proj,
                in_norm,
                epilogue=GemvEpilogue.CONV1D_SILU,
                conv_tail=conv_tail[0],
                conv_weight=gdn.conv1d.weight.squeeze(1),
            )
            mixed, squares = gdn_decode_step(
                proj, gdn.A_log, gdn.dt_bias, gdn.norm.weight, state, gdn.num_k_heads
            )
            stream.add(
                mixed,
                gdn.out_proj.weight,
                mlp_norm,
                squares=squares,
                eps=gdn.rms_norm_eps,
            )
        act = stream.read(
            layer.mlp._packed_gate_up, mlp_norm, epilogue=GemvEpilogue.SWIGLU
        )
        stream.add(act, layer.mlp.down_proj.weight, next_norms[idx])
    return stream.finish()


def fused_lm_head(
    hidden: torch.Tensor, norm_weight: torch.Tensor, eps: float, weight: torch.Tensor
) -> torch.Tensor:
    """FP32 logits [1, V] of one FP32 hidden row.

    The norm is one separate launch, because every GEMV block would repeat it and the vocabulary has thousands of them.
    """
    from sglang.kernels.ops.elementwise.residual_offset_rmsnorm import (
        residual_offset_rmsnorm,
    )
    from sglang.kernels.ops.gemm.bf16_stream_gemv import bf16_stream_gemv

    # BF16 logits near 20 are 0.125 apart, and the ties change the argmax.
    return bf16_stream_gemv(
        residual_offset_rmsnorm(hidden, None, norm_weight, eps),
        weight,
        out_dtype=torch.float32,
    )
