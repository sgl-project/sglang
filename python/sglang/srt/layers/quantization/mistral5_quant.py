# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Quantization config and linear method for Mistral 5 Nano & Flash ("NemoChonk").

Both checkpoints store routed MoE experts as packed OCP MXFP4 (``U8`` E2M1
weights + ``U8`` UE8M0 block-32 scales, non-gated ``clamped_relu2``).

Non-expert linears differ between Nano and Flash:
- **Flash** has no ``quantization`` block: all non-expert linears are BF16.
- **Nano** ships full-scale ``BF16`` weights alongside ``F32`` power-of-2 UE8M0
  ``[out, in // 32]`` ``*.qscale_weight`` tensors on selected linears (dense
  FFN, DSA attention projections, DSA indexer ``wq_b``, shared experts, and
  ``mtp_linear``), while GDP, router, latent projections, embeddings, LM head,
  indexer ``wk``/``weights_proj``, and vision weights are pure BF16.

``Mistral5Mxfp8LinearMethod`` loads the BF16 weight and F32 ``weight_scale_inv``
(preserving standard TP sharding) and packs them into E4M3FN + UE8M0 ``uint8``
once in ``process_weights_after_loading`` for native Blackwell MXFP8 GEMMs.
Setting ``SGLANG_MISTRAL5_NANO_DENSE_BF16=1`` runs Nano's paired linears in
BF16 directly (ignoring ``*.qscale_weight``) for exact A/B parity debugging.
"""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional

import torch
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.srt.layers.parameter import BlockQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

logger = logging.getLogger(__name__)

_FP8_E4M3_MAX = 448.0
_MXFP8_BLOCK_K = 32
# Humming expert activations: FP8 E4M3 with an FP32 scale per 128 values, the
# Hopper counterpart of the Blackwell W4A8 path's MXFP8 activations.
_HUMMING_W4A8_INPUT = {
    "a_dtype": "float8e4m3",
    "input_scale_group_size": 128,
    "input_scale_dtype": "float32",
    "input_quant_mode": "dynamic_group",
}

# Module suffixes that carry ``.qscale_weight`` in Mistral 5 Nano checkpoints
# (covers both SGLang model module names and native checkpoint names).
_ALWAYS_MXFP8_SUFFIXES = (
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".ffn.ffn.w1",
    ".ffn.ffn.w2",
    ".shared_experts.up_proj",
    ".shared_experts.down_proj",
    ".shared_experts.w1",
    ".shared_experts.w2",
    ".eh_proj",
    "eh_proj",
    ".mtp_linear",
    "mtp_linear",
)
_ATTN_MXFP8_SUFFIXES = (
    ".self_attn.qkv_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".attention.wq",
    ".attention.wk",
    ".attention.wv",
    ".attention.wo",
)
_INDEXER_Q_MXFP8_SUFFIXES = (".indexer.wq_b",)
_NEVER_MXFP8_FRAGMENTS = (
    ".mixer.",
    "vision_tower",
    "vision_encoder",
    "multi_modal_projector",
    "patch_merger",
    "vision_language_adapter",
    "embed_tokens",
    "tok_embeddings",
    "lm_head",
    ".indexer.wk",
    ".indexer.weights_proj",
    ".gate",
    "fc1_latent_proj",
    "fc2_latent_proj",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
)


def f32_pow2_to_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    """Convert positive F32 power-of-2 block scales to OCP UE8M0 ``uint8``.

    For normal IEEE-754 float32 powers of two ``2^e`` (``e in [-126, 127]``),
    the exponent bits ``(bits >> 23) & 0xFF`` equal ``e + 127`` exactly. Non-
    positive entries (zero blocks) map to 0.
    """
    scale_f32 = scale.to(torch.float32).contiguous()
    positive = scale_f32 > 0
    # IEEE-754 exponent extraction matches exact powers of 2; round up any
    # non-zero mantissa so the UE8M0 scale never under-scales a block.
    bits = scale_f32.view(torch.int32)
    exp_bits = (bits >> 23) & 0xFF
    has_mantissa = (bits & 0x7FFFFF) != 0
    exp_bits = torch.where(has_mantissa, (exp_bits + 1).clamp(max=254), exp_bits)
    return torch.where(positive, exp_bits, torch.zeros_like(exp_bits)).to(torch.uint8)


class Mistral5Mxfp8LinearMethod(Fp8LinearMethod):
    """MXFP8 linear method accepting Nano's BF16 weights + F32 UE8M0 scales.

    Weights and scales load in their checkpoint dtypes (BF16 + F32) so
    ``ColumnParallelLinear`` / ``RowParallelLinear`` / ``QKVParallelLinear``
    shard them across TP ranks without custom sharding code. Once loaded,
    ``process_weights_after_loading`` quantizes ``weight`` to ``float8_e4m3fn``
    with the checkpoint's ``qscale_weight`` (packed to UE8M0 ``uint8``) and
    hands off to ``Fp8LinearMethod``'s native Blackwell MXFP8 GEMM path.
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        if (
            not skip_block_quant_check
            and input_size_per_partition % _MXFP8_BLOCK_K != 0
        ):
            raise ValueError(
                f"Mistral 5 MXFP8 linear requires input_size_per_partition "
                f"({input_size_per_partition}) divisible by {_MXFP8_BLOCK_K}."
            )
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = [1, _MXFP8_BLOCK_K]

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=params_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        # Initialize to 1.0 (neutral scale) so dummy loads stay finite.
        scale = BlockQuantScaleParameter(
            data=torch.ones(
                output_size_per_partition,
                (input_size_per_partition + _MXFP8_BLOCK_K - 1) // _MXFP8_BLOCK_K,
                dtype=torch.float32,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale_inv", scale)
        layer.register_parameter("input_scale", None)

    def process_weights_after_loading(self, layer: Module) -> None:
        w = layer.weight.data
        s = layer.weight_scale_inv.data
        if w.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8:
            layer.weight_scale_inv.requires_grad_(False)
            layer.weight_scale_inv.format_ue8m0 = True
            self._process_mxfp8_linear_weight_scale(layer)
            return

        n, k = w.shape
        if k % _MXFP8_BLOCK_K != 0:
            raise ValueError(
                f"Mistral 5 MXFP8 weight K={k} is not a multiple of {_MXFP8_BLOCK_K}."
            )
        scale_u8 = f32_pow2_to_ue8m0(s)
        # Reconstruct exact UE8M0 float32 multiplier so quantization matches
        # what the Blackwell MXFP8 tensor core reads from scale_u8.
        scale_pow2 = torch.where(
            scale_u8 > 0,
            (scale_u8.to(torch.int32) << 23).view(torch.float32),
            torch.zeros_like(s, dtype=torch.float32),
        )
        safe_scale = torch.where(
            scale_pow2 > 0, scale_pow2, torch.ones_like(scale_pow2)
        )
        w_blocks = w.to(torch.float32).view(n, k // _MXFP8_BLOCK_K, _MXFP8_BLOCK_K)
        scaled = torch.where(
            scale_pow2.unsqueeze(-1) > 0,
            w_blocks / safe_scale.unsqueeze(-1),
            torch.zeros_like(w_blocks),
        )
        w_fp8 = scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        w_fp8 = w_fp8.view(n, k).contiguous()

        layer.weight = Parameter(w_fp8, requires_grad=False)
        layer.weight_scale_inv = Parameter(scale_u8.contiguous(), requires_grad=False)
        layer.weight_scale_inv.format_ue8m0 = True
        self._process_mxfp8_linear_weight_scale(layer)


class Mistral5QuantConfig(Mxfp4Config):
    """Mixed quantization config for Mistral 5 Nano (MXFP8/BF16 + MXFP4 MoE)
    and Flash (BF16 + MXFP4 MoE)."""

    def __init__(
        self,
        *,
        has_mxfp8_linears: bool = False,
        pack_mxfp4_routed_experts: bool = True,
        activation_scheme: str = "dynamic",
        weight_block_size: Optional[list[int]] = None,
        quantize_attn_projections: bool = True,
        quantize_indexer_q_projection: bool = True,
        use_mxfp8_linears: Optional[bool] = None,
    ):
        super().__init__(is_checkpoint_mxfp4_serialized=True)
        self.has_mxfp8_linears = bool(has_mxfp8_linears)
        self.pack_mxfp4_routed_experts = bool(pack_mxfp4_routed_experts)
        self.activation_scheme = activation_scheme
        self.weight_block_size = weight_block_size or [1, _MXFP8_BLOCK_K]
        self.quantize_attn_projections = bool(quantize_attn_projections)
        self.quantize_indexer_q_projection = bool(quantize_indexer_q_projection)
        if use_mxfp8_linears is None:
            force_bf16 = os.environ.get(
                "SGLANG_MISTRAL5_NANO_DENSE_BF16", ""
            ).lower() in (
                "1",
                "true",
                "yes",
            )
            self.use_mxfp8_linears = self.has_mxfp8_linears and not force_bf16
        else:
            self.use_mxfp8_linears = bool(use_mxfp8_linears) and self.has_mxfp8_linears

        self._mxfp8_fp8_config: Optional[Fp8Config] = (
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme=self.activation_scheme,
                weight_block_size=self.weight_block_size,
                use_mxfp8=True,
            )
            if self.use_mxfp8_linears
            else None
        )

    @classmethod
    def get_name(cls) -> str:
        return "mistral5_mxfp4"

    def get_min_capability(self) -> int:
        return 100 if self.use_mxfp8_linears else 80

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Mistral5QuantConfig:
        return cls(
            has_mxfp8_linears=bool(config.get("has_mxfp8_linears", False)),
            pack_mxfp4_routed_experts=bool(
                config.get("pack_mxfp4_routed_experts", True)
            ),
            activation_scheme=config.get("activation_scheme", "dynamic"),
            weight_block_size=config.get("weight_block_size"),
            quantize_attn_projections=bool(
                config.get("quantize_attn_projections", True)
            ),
            quantize_indexer_q_projection=bool(
                config.get("quantize_indexer_q_projection", True)
            ),
        )

    def is_mxfp8_linear_prefix(self, prefix: str) -> bool:
        """True iff *prefix* is one of Nano's paired ``.qscale_weight`` linears
        and MXFP8 dense execution is active."""
        if not self.use_mxfp8_linears or not prefix:
            return False
        if any(frag in prefix for frag in _NEVER_MXFP8_FRAGMENTS):
            return False
        if prefix.endswith(_ALWAYS_MXFP8_SUFFIXES):
            return True
        if self.quantize_attn_projections and prefix.endswith(_ATTN_MXFP8_SUFFIXES):
            return True
        if self.quantize_indexer_q_projection and prefix.endswith(
            _INDEXER_Q_MXFP8_SUFFIXES
        ):
            return True
        return False

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            return Mxfp4MoEMethod(
                prefix=prefix, humming_input_quant_config=_HUMMING_W4A8_INPUT
            )
        if isinstance(layer, LinearBase):
            if self.is_mxfp8_linear_prefix(prefix):
                assert self._mxfp8_fp8_config is not None
                return Mistral5Mxfp8LinearMethod(self._mxfp8_fp8_config)
            return UnquantizedLinearMethod()
        return None
