# Copyright 2023-2026 SGLang Team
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
# ==============================================================================
"""Formal MoE weight-layout compatibility graph and runner capability table."""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType
from typing import Any, Mapping, Optional

import msgspec

from sglang.srt.layers.moe.planner.facts import (
    MoePlatformFacts,
    ScaleSidecarKind,
    WeightLayoutClass,
)

# Destructive in-place repacks mutate weight bytes so canonical readers produce
# silently corrupted outputs; they can never be paired with another layout.
DESTRUCTIVE_WEIGHT_LAYOUTS: frozenset[WeightLayoutClass] = frozenset(
    {
        WeightLayoutClass.MARLIN_TILE,
        WeightLayoutClass.FLASHINFER_TRTLLM_SHUFFLED,
        WeightLayoutClass.MEGA_MOE_SM90_INTERLEAVED,
        WeightLayoutClass.AITER_SHUFFLED,
    }
)

# Distinct layouts that coexist without duplicating weights by retaining a <1%
# VRAM scale-only sidecar alongside canonical weight bytes.
_SCALE_SIDECAR_EDGES: Mapping[frozenset[WeightLayoutClass], ScaleSidecarKind] = (
    MappingProxyType(
        {
            frozenset(
                {
                    WeightLayoutClass.CANONICAL_FP8_B128_FP32,
                    WeightLayoutClass.DEEPGEMM_FP8_UE8M0,
                }
            ): ScaleSidecarKind.UE8M0_SCALES,
        }
    )
)

_FP8_QUANTS = frozenset({"fp8", "w8a8_fp8", "modelopt_fp8", "mxfp8"})
_MXFP4_QUANTS = frozenset({"mxfp4", "quark_mxfp4"})
_NVFP4_QUANTS = frozenset(
    {"modelopt_fp4", "nvfp4_online", "modelopt_mixed", "minimax_m3_nvfp4"}
)


class MoeCapabilitySpec(msgspec.Struct, frozen=True, kw_only=True):
    """Static hardware, quantization, and layout contract for one MoE runner."""

    runner_variant: str
    device_types: tuple[str, ...]
    min_sm: Optional[int] = None
    max_sm: Optional[int] = None
    supported_quantizations: tuple[Optional[str], ...]
    required_layout: WeightLayoutClass
    scale_sidecar: ScaleSidecarKind = ScaleSidecarKind.NONE
    supports_deferred_finalize: bool = False
    supports_cuda_graph: bool = True
    supports_deterministic: bool = False
    destructive_repack: bool = False


MOE_CAPABILITY_TABLE: Mapping[str, MoeCapabilitySpec] = MappingProxyType(
    {
        "triton": MoeCapabilitySpec(
            runner_variant="triton",
            device_types=("cuda", "hip", "xpu", "cpu"),
            min_sm=80,
            supported_quantizations=(
                None,
                "unquant",
                "fp8",
                "w8a8_fp8",
                "mxfp8",
                "w8a8_int8",
                "mxfp4",
                "compressed-tensors",
                "quark",
            ),
            required_layout=WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            supports_deferred_finalize=True,
            supports_deterministic=True,
        ),
        "triton_splitk_fp8": MoeCapabilitySpec(
            runner_variant="triton_splitk_fp8",
            device_types=("cuda",),
            min_sm=90,
            supported_quantizations=("fp8", "w8a8_fp8"),
            required_layout=WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            supports_deferred_finalize=True,
        ),
        "deep_gemm": MoeCapabilitySpec(
            runner_variant="deep_gemm",
            device_types=("cuda",),
            min_sm=90,
            max_sm=120,
            supported_quantizations=(
                None,
                "unquant",
                "fp8",
                "w8a8_fp8",
                "mxfp8",
                "mxfp4",
            ),
            required_layout=WeightLayoutClass.CANONICAL_FP8_B128_FP32,
            supports_deterministic=True,
        ),
        "cutlass": MoeCapabilitySpec(
            runner_variant="cutlass",
            device_types=("cuda",),
            min_sm=80,
            max_sm=120,
            supported_quantizations=(
                None,
                "unquant",
                "fp8",
                "w8a8_fp8",
                "mxfp8",
                "modelopt_fp4",
                "nvfp4_online",
            ),
            required_layout=WeightLayoutClass.CANONICAL_FP8_B128_FP32,
        ),
        "flashinfer_trtllm": MoeCapabilitySpec(
            runner_variant="flashinfer_trtllm",
            device_types=("cuda",),
            min_sm=100,
            max_sm=107,
            supported_quantizations=(
                None,
                "unquant",
                "fp8",
                "mxfp8",
                "modelopt_fp8",
                "modelopt_fp4",
                "modelopt_mixed",
                "nvfp4_online",
                "compressed-tensors",
                "mxfp4",
            ),
            required_layout=WeightLayoutClass.FLASHINFER_TRTLLM_SHUFFLED,
            supports_deferred_finalize=True,
            supports_deterministic=True,
            destructive_repack=True,
        ),
        "flashinfer_trtllm_routed": MoeCapabilitySpec(
            runner_variant="flashinfer_trtllm_routed",
            device_types=("cuda",),
            min_sm=100,
            max_sm=107,
            supported_quantizations=(
                None,
                "unquant",
                "fp8",
                "mxfp8",
                "modelopt_fp4",
                "modelopt_mixed",
                "nvfp4_online",
                "minimax_m3_nvfp4",
            ),
            required_layout=WeightLayoutClass.FLASHINFER_TRTLLM_SHUFFLED,
            supports_deferred_finalize=True,
            supports_deterministic=True,
            destructive_repack=True,
        ),
        "flashinfer_cutlass": MoeCapabilitySpec(
            runner_variant="flashinfer_cutlass",
            device_types=("cuda",),
            min_sm=90,
            max_sm=120,
            supported_quantizations=(
                None,
                "unquant",
                "modelopt_fp4",
                "modelopt_fp8",
                "modelopt_mixed",
                "fp8",
            ),
            required_layout=WeightLayoutClass.CANONICAL_NVFP4,
            scale_sidecar=ScaleSidecarKind.FP8_SWIZZLED_SCALES,
        ),
        "flashinfer_cutedsl": MoeCapabilitySpec(
            runner_variant="flashinfer_cutedsl",
            device_types=("cuda",),
            min_sm=100,
            max_sm=107,
            supported_quantizations=(
                "modelopt_fp4",
                "modelopt_mixed",
                "nvfp4_online",
                "mxfp8",
                "minimax_m3_nvfp4",
            ),
            required_layout=WeightLayoutClass.CANONICAL_NVFP4,
            scale_sidecar=ScaleSidecarKind.FP8_SWIZZLED_SCALES,
        ),
        "flashinfer_mxfp4": MoeCapabilitySpec(
            runner_variant="flashinfer_mxfp4",
            device_types=("cuda",),
            min_sm=90,
            max_sm=120,
            supported_quantizations=("mxfp4", "quark_mxfp4"),
            required_layout=WeightLayoutClass.CANONICAL_MXFP4,
            scale_sidecar=ScaleSidecarKind.UE8M0_SCALES,
        ),
        "marlin": MoeCapabilitySpec(
            runner_variant="marlin",
            device_types=("cuda",),
            min_sm=80,
            max_sm=120,
            supported_quantizations=(
                "fp8",
                "w8a8_fp8",
                "gptq_marlin",
                "awq_marlin",
                "moe_wna16",
                "mxfp4",
                "modelopt_fp4",
                "mxfp8",
                "compressed-tensors",
            ),
            required_layout=WeightLayoutClass.MARLIN_TILE,
            destructive_repack=True,
        ),
        "aiter": MoeCapabilitySpec(
            runner_variant="aiter",
            device_types=("hip",),
            supported_quantizations=(
                None,
                "unquant",
                "fp8",
                "w8a8_fp8",
                "mxfp8",
                "mxfp4",
                "quark",
                "quark_mxfp4",
                "quark_int4fp8_moe",
            ),
            required_layout=WeightLayoutClass.AITER_SHUFFLED,
            destructive_repack=True,
        ),
        "mega_moe_sm90": MoeCapabilitySpec(
            runner_variant="mega_moe_sm90",
            device_types=("cuda",),
            min_sm=90,
            max_sm=90,
            supported_quantizations=("fp8", "w8a8_fp8"),
            required_layout=WeightLayoutClass.MEGA_MOE_SM90_INTERLEAVED,
            destructive_repack=True,
        ),
        "ascend": MoeCapabilitySpec(
            runner_variant="ascend",
            device_types=("npu",),
            supported_quantizations=(
                None,
                "unquant",
                "w8a8_int8",
                "modelslim",
                "mxfp_w4a8",
                "fp8",
            ),
            required_layout=WeightLayoutClass.CANONICAL_BF16,
            supports_deterministic=True,
        ),
        "intel_xpu": MoeCapabilitySpec(
            runner_variant="intel_xpu",
            device_types=("xpu",),
            supported_quantizations=(None, "unquant", "fp8", "mxfp8", "mxfp4"),
            required_layout=WeightLayoutClass.CANONICAL_BF16,
            supports_cuda_graph=False,
            supports_deterministic=True,
        ),
        "torch": MoeCapabilitySpec(
            runner_variant="torch",
            device_types=("cuda", "hip", "npu", "xpu", "cpu", "mlx"),
            supported_quantizations=(
                None,
                "unquant",
                "fp8",
                "w8a8_fp8",
                "mxfp8",
                "mxfp4",
                "modelopt_fp4",
                "mlx_q4",
                "mlx_q8",
                "modelslim",
            ),
            required_layout=WeightLayoutClass.CANONICAL_BF16,
            supports_cuda_graph=False,
            supports_deterministic=True,
        ),
    }
)


def get_capability_spec(runner_variant: str) -> Optional[MoeCapabilitySpec]:
    """Look up the static capability specification for ``runner_variant``."""
    aliases = {
        "experimental_sgl_trtllm": "flashinfer_trtllm",
        "experimental_sgl_marlin": "marlin",
    }
    return MOE_CAPABILITY_TABLE.get(aliases.get(runner_variant, runner_variant))


def resolve_runner_weight_layout(
    runner_variant: str,
    quantization: Optional[str],
    platform_facts: MoePlatformFacts,
    *,
    fp8_block_shape: Optional[tuple[int, int]] = None,
) -> tuple[WeightLayoutClass, ScaleSidecarKind]:
    """Resolve the physical ``(WeightLayoutClass, ScaleSidecarKind)`` a runner needs."""
    spec = get_capability_spec(runner_variant)
    if spec is None:
        return WeightLayoutClass.OTHER, ScaleSidecarKind.NONE
    if spec.destructive_repack:
        return spec.required_layout, spec.scale_sidecar

    quant = None if quantization in (None, "unquant") else quantization
    if runner_variant == "deep_gemm":
        if quant is None:
            return WeightLayoutClass.CANONICAL_BF16, ScaleSidecarKind.NONE
        if quant in _MXFP4_QUANTS:
            return WeightLayoutClass.CANONICAL_MXFP4, ScaleSidecarKind.UE8M0_SCALES
        uses_ue8m0 = platform_facts.deepgemm_uses_ue8m0 or (
            platform_facts.sm_version is not None and platform_facts.sm_version >= 100
        )
        layout = (
            WeightLayoutClass.DEEPGEMM_FP8_UE8M0
            if (uses_ue8m0 or quant == "mxfp8")
            else WeightLayoutClass.CANONICAL_FP8_B128_FP32
        )
        return layout, ScaleSidecarKind.NONE
    if runner_variant == "triton_splitk_fp8":
        return WeightLayoutClass.CANONICAL_FP8_B128_FP32, ScaleSidecarKind.NONE
    if runner_variant in ("flashinfer_cutlass", "flashinfer_cutedsl"):
        if quant is None:
            return WeightLayoutClass.CANONICAL_BF16, ScaleSidecarKind.NONE
        if quant in _NVFP4_QUANTS:
            return (
                WeightLayoutClass.CANONICAL_NVFP4,
                ScaleSidecarKind.FP8_SWIZZLED_SCALES,
            )
        if quant in _FP8_QUANTS:
            layout = (
                WeightLayoutClass.CANONICAL_FP8_B128_FP32
                if fp8_block_shape == (128, 128)
                else WeightLayoutClass.CANONICAL_FP8_PER_TENSOR
            )
            return (
                layout,
                ScaleSidecarKind.FP8_SWIZZLED_SCALES,
            )
        return spec.required_layout, spec.scale_sidecar
    if runner_variant == "flashinfer_mxfp4":
        return WeightLayoutClass.CANONICAL_MXFP4, ScaleSidecarKind.UE8M0_SCALES
    if quant is None:
        return WeightLayoutClass.CANONICAL_BF16, ScaleSidecarKind.NONE
    if quant == "mxfp8":
        return WeightLayoutClass.OTHER, ScaleSidecarKind.NONE
    if quant in _FP8_QUANTS:
        if fp8_block_shape == (128, 128):
            layout = WeightLayoutClass.CANONICAL_FP8_B128_FP32
        elif fp8_block_shape is None:
            layout = WeightLayoutClass.CANONICAL_FP8_PER_TENSOR
        else:
            layout = WeightLayoutClass.OTHER
        return layout, ScaleSidecarKind.NONE
    if quant in _MXFP4_QUANTS:
        return WeightLayoutClass.CANONICAL_MXFP4, ScaleSidecarKind.NONE
    if quant in _NVFP4_QUANTS:
        return WeightLayoutClass.CANONICAL_NVFP4, ScaleSidecarKind.NONE
    return WeightLayoutClass.OTHER, ScaleSidecarKind.NONE


def can_share_weights_zero_copy(
    layout_a: WeightLayoutClass, layout_b: WeightLayoutClass
) -> bool:
    """Whether two regimes share identical expert weights and scales zero-copy."""
    return layout_a is layout_b


def _extract_layout_and_sidecar(
    regime: Any,
) -> tuple[WeightLayoutClass, ScaleSidecarKind]:
    if isinstance(regime, WeightLayoutClass):
        return regime, ScaleSidecarKind.NONE
    layout = getattr(regime, "weight_layout", None)
    if not isinstance(layout, WeightLayoutClass):
        raise TypeError(
            f"Expected WeightLayoutClass or regime with weight_layout, got {type(regime).__name__}"
        )
    if isinstance(explicit := getattr(regime, "scale_sidecar", None), ScaleSidecarKind):
        return layout, explicit
    if isinstance(runner := getattr(regime, "runner_variant", None), str):
        spec = get_capability_spec(runner)
        if spec is not None and layout is not WeightLayoutClass.CANONICAL_BF16:
            return layout, spec.scale_sidecar
    return layout, ScaleSidecarKind.NONE


def validate_regime_layout_compatibility(
    regimes: Sequence[Any], *, allow_scale_sidecar: bool = True
) -> tuple[bool, ScaleSidecarKind, str]:
    """Validate that a set of MoE execution regimes can safely share one weight store.

    Returns ``(compatible, required_sidecar, reason)``. Guarantees that no
    destructive in-place repack layout is ever mixed with a different layout.
    """
    if not regimes:
        return True, ScaleSidecarKind.NONE, "empty regime set"

    distinct: set[WeightLayoutClass] = set()
    sidecars: set[ScaleSidecarKind] = set()
    for regime in regimes:
        layout, sidecar = _extract_layout_and_sidecar(regime)
        distinct.add(layout)
        if sidecar is not ScaleSidecarKind.NONE:
            sidecars.add(sidecar)

    if len(distinct) == 1:
        only = next(iter(distinct))
        if not sidecars:
            return (
                True,
                ScaleSidecarKind.NONE,
                f"zero-copy shared layout ({only.value})",
            )
        if len(sidecars) == 1:
            sc = next(iter(sidecars))
            if not allow_scale_sidecar:
                return (
                    False,
                    ScaleSidecarKind.NONE,
                    f"layout {only.value} requires disabled sidecar {sc.value}",
                )
            return (
                True,
                sc,
                f"shared canonical weights ({only.value}) with <1% sidecar ({sc.value})",
            )
        names = ", ".join(sorted(s.value for s in sidecars))
        return (
            False,
            ScaleSidecarKind.NONE,
            f"conflicting scale sidecars for {only.value}: {names}",
        )

    destructive = sorted(l.value for l in distinct if l in DESTRUCTIVE_WEIGHT_LAYOUTS)
    all_names = ", ".join(sorted(l.value for l in distinct))
    if destructive:
        return (
            False,
            ScaleSidecarKind.NONE,
            f"incompatible destructive weight repack: {', '.join(destructive)} cannot share with [{all_names}]",
        )

    if (
        len(distinct) == 2
        and (edge := _SCALE_SIDECAR_EDGES.get(frozenset(distinct))) is not None
    ):
        if not allow_scale_sidecar:
            return (
                False,
                ScaleSidecarKind.NONE,
                f"layouts [{all_names}] require disabled sidecar ({edge.value})",
            )
        if sidecars and sidecars != {edge}:
            names = ", ".join(sorted(s.value for s in sidecars | {edge}))
            return False, ScaleSidecarKind.NONE, f"conflicting scale sidecars: {names}"
        return (
            True,
            edge,
            f"compatible via <1% scale sidecar ({edge.value}) bridging [{all_names}]",
        )

    return (
        False,
        ScaleSidecarKind.NONE,
        f"incompatible weight layouts with no sharing edge: [{all_names}]",
    )
