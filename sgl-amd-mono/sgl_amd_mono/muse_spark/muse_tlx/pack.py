# SPDX-License-Identifier: Apache-2.0
"""One TP8 rank's Muse Spark layer packed for the TLX layer launch.

``pack_layer`` packs SGLang's ROCm Muse Spark modules (``weights.layer_reasons`` checked
them first) into the operands ``LayerWeights.kernel_args`` hands the launch:

* BF16 N16 tiles (``kernels.weights.bf16_tiles``) of q | k | v | gate, o_proj, the rank's
  512 pooler rows and its 1024 unpooler rows (~71 MB a layer, made at the build, before
  SGLang sizes the KV cache: they count against the static fraction);
* the router's columns of the rank's hidden columns (FP32 ``[256, 1024]``), the norm gains
  as FP32 ``bf16(w + gain_center)``, the residual gate coefficients (views of SGLang's
  where it precomputed them, see ``weights._gate_coefficients``);
* the MXFP4 experts: this rank's slices of every expert (``experts.tp_slices``), added at
  the first bind.
"""

from __future__ import annotations

import dataclasses

import torch

from sgl_amd_mono.muse_spark.muse_tlx.kernels.weights import bf16_tiles
from sgl_amd_mono.muse_spark.weights import _effective_norm_weight, _gate_coefficients

WORLD = 8
HIDDEN = 8192
OWNED = HIDDEN // WORLD
POOLED = 4096
POOL_OWNED = POOLED // WORLD


@dataclasses.dataclass(frozen=True)
class LayerWeights:
    """One layer launch's packed operands on one rank."""

    rank: int
    full: bool  # a full-attention (NoPE) layer
    qkvg: torch.Tensor  # BF16 tiles [2304, HIDDEN]
    o: torch.Tensor  # BF16 tiles [HIDDEN, 1024]
    alpha1: torch.Tensor  # FP32 [OWNED]
    beta1: torch.Tensor
    pre_gain: torch.Tensor  # FP32 [OWNED], pre-FFN norm
    router: torch.Tensor  # FP32 [EXPERTS, OWNED]
    router_bias: torch.Tensor  # FP32 [EXPERTS]
    pool: torch.Tensor  # BF16 tiles [POOL_OWNED, HIDDEN]
    pre_exp_gain: torch.Tensor  # FP32 [POOLED]
    pen_gain: torch.Tensor  # FP32 [POOL_OWNED], post-expert norm
    post: torch.Tensor  # BF16 tiles [OWNED, POOLED]
    post_gain: torch.Tensor  # FP32 [HIDDEN], post-FFN norm
    alpha2: torch.Tensor  # FP32 [OWNED]
    beta2: torch.Tensor  # FP32 [HIDDEN]
    in_gain: torch.Tensor  # FP32 [HIDDEN], the next layer's input norm
    cos_sin: torch.Tensor  # FP32 [positions, 64] (any table on a NoPE layer)
    # (w13, w13 scales, w2, w2 scales): experts.prepare's, from the first bind
    experts: tuple | None = None

    def kernel_args(self, *, h, a, seq_len, slot, page_table, table_stride, k_cache, v_cache, h_out, a_out, experts=None):  # fmt: skip
        """The launch's ``(attn_ops, moe_ops)`` (MXFP4 experts).
        ``experts`` overrides ``self.experts`` (the build compiles on stand-ins)."""
        w13, w13s, w2, w2s = experts if experts is not None else self.experts
        attn_ops = (
            self.qkvg, a, seq_len, slot, page_table, table_stride, k_cache, v_cache,
            self.cos_sin, self.o, h, self.alpha1, self.beta1, self.pre_gain,
        )  # fmt: skip
        moe_ops = (
            self.router, self.router_bias, self.pool, w13, w13s, w13.stride(0), *w13s.stride(),
            w2, w2s, w2.stride(0), *w2s.stride(), self.pre_exp_gain, self.pen_gain, self.post,
            self.post_gain, self.alpha2, self.beta2, self.in_gain, h_out, a_out,
        )  # fmt: skip
        return attn_ops, moe_ops

    def tensors(self) -> dict:
        """The copies this pack made (not views of SGLang's tensors), by name."""
        return {
            n: getattr(self, n)
            for n in (
                "qkvg",
                "o",
                "pre_gain",
                "router",
                "pool",
                "pre_exp_gain",
                "pen_gain",
                "post",
                "post_gain",
                "in_gain",
            )  # fmt: skip
        }


def _gain(module, i: int, what: str, copies: dict) -> torch.Tensor:
    """A weighted norm's FP32 multiplier ``bf16(w + gain_center)``."""
    return _effective_norm_weight(module, i, what, copies).float()


def pack_layer(
    layer, next_layer, i: int, rank: int, cos_sin, copies: dict
) -> LayerWeights:
    """Pack decoder layer ``i`` (``layer``; ``next_layer``'s input norm folds into the
    output) for rank ``rank``. ``cos_sin``: a rotary table for a NoPE layer."""
    attn, moe = layer.self_attn, layer.mlp
    own = slice(rank * OWNED, (rank + 1) * OWNED)
    pool_own = slice(rank * POOL_OWNED, (rank + 1) * POOL_OWNED)
    alpha1, beta1 = _gate_coefficients(layer.post_attention_residual_gate, i, "post_attention", copies)  # fmt: skip
    alpha2, beta2 = _gate_coefficients(layer.post_feedforward_residual_gate, i, "post_feedforward", copies)  # fmt: skip
    with torch.no_grad():
        return LayerWeights(
            rank=rank,
            full=attn.attn.sliding_window_size in (None, -1, 0),
            qkvg=bf16_tiles(attn.qkv_proj.weight.data),
            o=bf16_tiles(attn.o_proj.weight.data),
            alpha1=alpha1[own],
            beta1=beta1[own],
            pre_gain=_gain(
                layer.pre_feedforward_layernorm, i, "pre_feedforward_layernorm", copies
            )[own].contiguous(),  # fmt: skip
            router=moe.router.weight.data[own].t().contiguous(),
            router_bias=moe.expert_bias.data.contiguous(),
            pool=bf16_tiles(moe.pre_expert_proj.weight.data[pool_own]),
            pre_exp_gain=_gain(
                moe.pre_expert_norm, i, "pre_expert_norm", copies
            ).contiguous(),  # fmt: skip
            pen_gain=_gain(moe.post_expert_norm, i, "post_expert_norm", copies)[
                pool_own
            ].contiguous(),  # fmt: skip
            post=bf16_tiles(moe.post_expert_proj.weight.data[own]),
            post_gain=_gain(
                layer.post_feedforward_layernorm,
                i,
                "post_feedforward_layernorm",
                copies,
            ).contiguous(),  # fmt: skip
            alpha2=alpha2[own],
            beta2=beta2,
            in_gain=_gain(
                next_layer.self_attn.pre_attn_norm, i, "next pre_attn_norm", copies
            ).contiguous(),  # fmt: skip
            cos_sin=(
                attn.rotary_emb.cos_sin_cache.data
                if attn.rotary_emb is not None
                else cos_sin
            ),  # fmt: skip
        )
