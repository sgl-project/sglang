# SPDX-License-Identifier: Apache-2.0
"""Single-stage MAGI-2 with one shared process group for Ulysses and MoE."""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Literal

import msgspec
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.weak import WeakTensorKeyDictionary

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.dits.magi2 import (
    Magi2BaseArchConfig,
    Magi2BaseConfig,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
    FlashAttentionImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.magi2_sol_attn import (
    Magi2SolRuntimeStats,
    get_magi2_sol_config,
    is_magi2_cuda_sol_selected,
    is_magi2_rocm_sol_selected,
    resolve_magi2_rocm_sol_plan,
    try_magi2_cuda_sol_attend,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
    apply_attention_sink_and_pad,
    build_mha_v4_sol_modality_force_mask,
    build_mha_v4_sol_range_force_mask,
    merge_two_lse,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.ulysses_fp8_exchange import (
    request_wants_fp8_exchange,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    uncached_a2a_staging,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import get_attn_backend
from sglang.multimodal_gen.runtime.layers.lora.magi2_modality import (
    has_active_lora_delta,
    prepare_magi2_lora_adapter,
    validate_magi2_non_expert_lora_layers,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    get_forward_context_or_none,
    request_allows,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits import magi2_npu
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    MAGI2_MODALITY_AUDIO,
    MAGI2_MODALITY_TEXT,
    MAGI2_MODALITY_VIDEO,
    Magi2ModalityLinear,
    Magi2ModalityRMSNorm,
    _bf16_safe_linear,
    apply_partial_rope,
    freq_bands,
    magi2_merge_modality_attn_sink_pad,
    magi2_merge_two_lse_with_sink,
    modality_runs,
    quantize_activation_fp8,
    register_modality_runs,
    slice_modality_ids,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    _NPU_MAX_OWNED_ROWS,
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    Magi2MultiHeadMoE,
    _is_graph_mode,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _normalize_force_dense_ranges(
    ranges: Iterable[tuple[int, int]] | None,
    *,
    limit: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Clamp, sort, and merge non-empty ``[lo, hi)`` anchor token ranges."""
    if not ranges:
        return ()
    cleaned: list[tuple[int, int]] = []
    for item in ranges:
        lo, hi = int(item[0]), int(item[1])
        if limit is not None:
            lo = max(0, min(lo, limit))
            hi = max(0, min(hi, limit))
        else:
            lo = max(0, lo)
        if hi > lo:
            cleaned.append((lo, hi))
    if not cleaned:
        return ()
    cleaned.sort()
    merged: list[tuple[int, int]] = [cleaned[0]]
    for lo, hi in cleaned[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


_MAGI2_ATTN_SUPPORTED_FORMATS = frozenset(
    {
        "bf16",
        "bf16_v3",
        "bf16fp8",
        "i8fp8",
        "fp8",
        "mxfp8",
        "mxfp6",
        "mxfp6_all",
        "f6f4",
        "mxfp4",
    }
)
_MAGI2_ATTN_FALSE_TOKENS = frozenset({"", "0", "false", "off", "no", "none"})
_MAGI2_ATTN_TRUE_TOKENS = frozenset({"1", "true", "on", "yes"})


_NON_VIDEO_MODALITIES: tuple[int, ...] = (
    MAGI2_MODALITY_AUDIO,
    MAGI2_MODALITY_TEXT,
)

# Row thresholds for lossless long-sequence (e.g. 30s) scratch activation
# chunking. Clips at or below 32k local rows stay unchunked with zero overhead.
_LONG_SEQ_DENSE_CHUNK_ROWS = 32768
_LONG_SEQ_FP32_TRIGGER_ROWS = 32768
_LONG_SEQ_FP32_CHUNK_ROWS = 16384


@dataclass(frozen=True)
class Magi2BaseTierSpec:
    """Block-level quantization and kernel-dispatch preset for ``Magi2BaseDiT``."""

    name: str
    expert_fmt: str = "bf16"
    linear_fp8: bool = False
    attn_fmt: str = "bf16"
    prefer_ranked_in_high: bool = True
    unchunked: bool = True
    include_shared_modality: bool = True
    keep_mm_layers_bf16: bool = False
    mm_attn_bf16_layers: tuple[int, ...] | None = None
    keep_bf16_modalities: tuple[int, ...] = ()
    w8a16_bypass_modalities: tuple[int, ...] = ()
    keep_dense_proj_bf16: bool = False
    moe_w8a16_bypass: bool = False
    moe_bf16_nonvideo_bypass: bool = False
    attn_bf16_steps: int = 0
    bf16x3_router: bool = False
    moe_w4a16_bypass: bool = False
    nvfp4_activation: Literal["mixed", "w4a4", "w4a16"] = "mixed"

    @property
    def quantizes_weights(self) -> bool:
        return self.linear_fp8 or self.expert_fmt != "bf16"

    @property
    def is_hopper_fp8(self) -> bool:
        return self.name == "fp8_experts_sm90"

    def validate(self, device: torch.device, ep_size: int, top_k: int) -> None:
        if self.moe_w4a16_bypass and self.expert_fmt != "hip_a8w4":
            raise ValueError(
                f"moe_w4a16_bypass requires expert_fmt 'hip_a8w4', "
                f"got {self.expert_fmt!r}"
            )
        if torch.version.hip is None:
            resolved_attn = resolve_magi2_attn_format(self.attn_fmt)
            if resolved_attn not in ("bf16", "bf16_v3"):
                raise ValueError(
                    f"MAGI-2 Base tier {self.name!r} uses ROCm/HIP-only MHA v4 "
                    f"attention format {resolved_attn!r}, which is unsupported "
                    "outside ROCm/HIP."
                )
        if self.expert_fmt in ("hip_a8w4", "hip_fp8"):
            from sglang.kernels.ops.diffusion.gemm.magi2_moe_triton import (
                _require_gfx950,
            )

            _require_gfx950(device, f"gfx950 MoE backend {self.expert_fmt!r}")
            if (
                self.expert_fmt == "hip_fp8"
                and self.moe_w8a16_bypass
                and not self.moe_bf16_nonvideo_bypass
            ):
                raise ValueError(
                    "hip_fp8 does not support W8A16 non-video bypass without "
                    "moe_bf16_nonvideo_bypass; use expert_fmt='fp8' instead"
                )
            return
        if self.expert_fmt == "gptq_int4":
            from sglang.kernels.ops.diffusion.common.platform import (
                cuda_device_capability,
            )

            cap = cuda_device_capability(None if device.type == "cpu" else device)
            if top_k != 8 or cap not in ((9, 0), (12, 0)):
                raise ValueError(
                    "GPTQ INT4 requires Hopper or SM120 with top-8 routing"
                )
            if envs.SGLANG_MAGI2_SM103_FP8_MOE:
                raise ValueError(
                    "GPTQ INT4 and lazy FP8 experts are mutually exclusive"
                )
            return
        if self.expert_fmt == "nvfp4":
            from sglang.kernels.ops.diffusion.common.platform import is_cuda_cap

            if torch.version.hip or top_k != 8:
                raise ValueError("NVFP4 experts require NVIDIA CUDA and top-8 routing")
            if envs.SGLANG_MAGI2_SM103_FP8_MOE:
                raise ValueError("NVFP4 and lazy FP8 experts are mutually exclusive")
            sm120 = is_cuda_cap(12, 0, None if device.type == "cpu" else device)
            if sm120:
                if ep_size != 1 and not (
                    ep_size == 2 and self.nvfp4_activation in ("w4a4", "mixed")
                ):
                    raise ValueError(
                        "SM120 NVFP4 requires EP1, or EP2 with nvfp4_cost or nvfp4_w4a4"
                    )
                from flashinfer.fused_moe.cute_dsl import B12xMoEWrapper  # noqa: F401

                return
            if device.type != "cuda" or ep_size != 4:
                raise ValueError("Resident NVFP4 experts require CUDA EP4")
            from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_blackwell import (
                magi2_blackwell_fp4_supported,
            )

            if not magi2_blackwell_fp4_supported(device):
                raise ValueError(
                    "NVFP4 experts require SM100/103 and FlashInfer CuTe DSL"
                )
            return
        if self.expert_fmt != "grouped_fp8":
            return
        from sglang.kernels.ops.diffusion.common.platform import (
            is_cuda_cap,
            is_cuda_sm,
        )

        if self.is_hopper_fp8:
            expected_eps, gpu = (4, 8), "Hopper"
            device_ok = device.type == "cuda" and is_cuda_cap(9, 0, device)
        else:
            expected_eps, gpu = (4,), "Blackwell (SM10x, B200/B300)"
            device_ok = device.type == "cuda" and is_cuda_sm(10, device)
        if ep_size not in expected_eps or top_k != 8:
            eps = "/".join(f"EP{e}" for e in expected_eps)
            raise ValueError(f"Grouped FP8 requires {eps} and top-8 routing")
        if not device_ok:
            raise ValueError(f"Grouped FP8 requires MAGI-2 Base on {gpu}")
        if envs.SGLANG_MAGI2_SM103_FP8_MOE:
            raise ValueError("Streaming and lazy FP8 experts are mutually exclusive")
        if self.is_hopper_fp8:
            # Resolve the optional kernel before streaming away BF16 weights.
            try:
                from sglang.kernels.ops.diffusion.gemm.magi2_moe_hopper import (  # noqa: F401
                    up,
                )
            except (ImportError, AttributeError) as exc:
                raise ImportError(
                    "fp8_experts_sm90 requires Triton Gluon with Hopper support"
                ) from exc


def _base_tiers() -> dict[str, Magi2BaseTierSpec]:
    nonvideo = dict(
        keep_mm_layers_bf16=True, keep_bf16_modalities=_NON_VIDEO_MODALITIES
    )
    tier = Magi2BaseTierSpec
    nvfp4 = dict(expert_fmt="nvfp4", bf16x3_router=True, **nonvideo)
    presets = (
        tier("bf16_lossless", prefer_ranked_in_high=False),
        tier("bf16_high", prefer_ranked_in_high=False),
        tier("fp8_experts", expert_fmt="grouped_fp8"),
        tier("fp8_experts_sm90", expert_fmt="grouped_fp8"),
        tier("fp8_experts_fast", expert_fmt="grouped_fp8", bf16x3_router=True),
        tier("gptq_int4", expert_fmt="gptq_int4"),
        tier("nvfp4_cost", **nvfp4),
        tier("nvfp4_w4a4", nvfp4_activation="w4a4", **nvfp4),
        tier("nvfp4_w4a16", nvfp4_activation="w4a16", **nvfp4),
        tier(
            "fp8_mxfp8attn",
            **nonvideo,
            expert_fmt="fp8",
            linear_fp8=True,
            mm_attn_bf16_layers=(0, 39),
            keep_dense_proj_bf16=True,
            attn_bf16_steps=4,
            w8a16_bypass_modalities=_NON_VIDEO_MODALITIES,
            moe_w8a16_bypass=True,
            moe_bf16_nonvideo_bypass=True,
            attn_fmt="mxfp8",
        ),
        tier(
            "mxfp4_fast",
            **nonvideo,
            expert_fmt="hip_a8w4",
            linear_fp8=True,
            moe_w4a16_bypass=True,
            attn_fmt="mxfp8",
        ),
    )
    return {preset.name: preset for preset in presets}


_MAGI2_BASE_TIERS = _base_tiers()
_MAGI2_BASE_TIER_ALIASES: dict[str, str] = {
    "lossless": "bf16_lossless",
    "a8w4_mxfp8": "mxfp4_fast",
}
_MAGI2_BASE_NOOP_TIERS = frozenset(
    {"", "0", "false", "off", "no", "none", "bf16", "bf16_exact", "exact"}
)


def resolve_magi2_base_tier(spec: str | None) -> Magi2BaseTierSpec | None:
    """Resolve an opt-in MAGI-2 Base precision tier name, or ``None`` for default BF16."""
    if spec is None:
        return None
    token = str(spec).strip().lower()
    if token in _MAGI2_BASE_NOOP_TIERS:
        return None
    canonical = _MAGI2_BASE_TIER_ALIASES.get(token, token)
    tier = _MAGI2_BASE_TIERS.get(canonical)
    if tier is None:
        raise ValueError(
            f"Unsupported MAGI-2 Base tier {spec!r}; expected one of "
            f"{sorted(_MAGI2_BASE_TIERS)} or 'bf16'."
        )
    return tier


def _block_linear_targets(
    block: nn.Module,
    *,
    include_shared_modality: bool = True,
    keep_dense_proj_bf16: bool = False,
) -> list[Magi2ModalityLinear]:
    targets: list[Magi2ModalityLinear] = [block.attention.linear_qkv]
    if not (keep_dense_proj_bf16 and isinstance(block.mlp, _MoE)):
        targets.append(block.attention.linear_proj)
    if isinstance(block.mlp, _Dense):
        targets.extend((block.mlp.gate_up_proj, block.mlp.down_proj))
    elif isinstance(block.mlp, _MoE):
        if not keep_dense_proj_bf16:
            targets.extend((block.mlp.split_linear, block.mlp.merge_linear))
        if include_shared_modality:
            if not keep_dense_proj_bf16:
                targets.extend(
                    (block.mlp.shared_gate_up_proj, block.mlp.shared_down_proj)
                )
            targets.extend(
                (block.mlp.modality_gate_up_proj, block.mlp.modality_down_proj)
            )
    return targets


def _quantize_block_linears(
    block: nn.Module,
    *,
    release_bf16: bool = True,
    include_shared_modality: bool = True,
    keep_bf16_modalities: tuple[int, ...] = (),
    w8a16_bypass_modalities: tuple[int, ...] = (),
    keep_dense_proj_bf16: bool = False,
) -> int:
    targets = _block_linear_targets(
        block,
        include_shared_modality=include_shared_modality,
        keep_dense_proj_bf16=keep_dense_proj_bf16,
    )
    count = 0
    for linear in targets:
        if linear is block.attention.linear_qkv:
            block.attention._set_qkv_q_grouped(False)
        if linear.weight.dtype != torch.bfloat16 or linear.weight.numel() == 0:
            continue
        if linear.in_features % 16 != 0 or linear.out_features % 16 != 0:
            continue
        linear.quantize_fp8(
            release_bf16=release_bf16,
            keep_bf16_modalities=keep_bf16_modalities,
            w8a16_bypass_modalities=w8a16_bypass_modalities,
        )
        count += 1
    return count


def resolve_magi2_attn_format(spec: str | None) -> str:
    """Resolve an opt-in MAGI-2 attention format string into a canonical recipe name.

    Returns ``"bf16"`` (gfx950 MHA v4 BF16 in ``quality="high"``) when unset or
    falsy, ``"mxfp8"`` for truthy flags (best speed + outlier accuracy with exact
    LSE), ``"bf16_v3"`` to force fmha v3, or the explicit MHA v4 format name.
    """
    if spec is None:
        return "bf16"
    token = str(spec).strip().lower()
    if token in _MAGI2_ATTN_FALSE_TOKENS:
        return "bf16"
    if token in _MAGI2_ATTN_TRUE_TOKENS:
        return "mxfp8"
    if token == "v3":
        return "bf16_v3"
    if token in _MAGI2_ATTN_SUPPORTED_FORMATS:
        return token
    raise ValueError(
        f"Unsupported MAGI-2 attention format {spec!r}; expected one of "
        f"{sorted(_MAGI2_ATTN_SUPPORTED_FORMATS)} or a boolean flag."
    )


def resolve_magi2_sol_attn_beta(
    spec: str | float | int | bool | None,
) -> float | None:
    """Resolve an opt-in gfx950 Sol-Attn routing threshold ``beta`` or ``None``.

    ``None``, ``False``, or falsy strings (``""``, ``"0"``, ``"false"``,
    ``"off"``, ``"no"``, ``"none"``) disable sparse routing. ``True`` or truthy
    strings (``"true"``, ``"on"``, ``"yes"``) select the balanced default
    ``beta=1.0``. Finite numbers and numeric strings (including ``"0.0"`` or
    float ``0.0``) select that exact ``beta`` in ``mean + beta * std``.
    """
    if spec is None:
        return None
    if isinstance(spec, bool):
        return 1.0 if spec else None
    if isinstance(spec, (int, float)):
        val = float(spec)
        if not math.isfinite(val):
            raise ValueError(f"MAGI-2 Sol-Attn beta must be finite, got {spec!r}")
        return val
    token = str(spec).strip().lower()
    if token in _MAGI2_ATTN_FALSE_TOKENS:
        return None
    if token in _MAGI2_ATTN_TRUE_TOKENS:
        return 1.0
    try:
        val = float(token)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported MAGI-2 Sol-Attn beta {spec!r}; expected a finite "
            f"number, boolean flag, or empty string."
        ) from exc
    if not math.isfinite(val):
        raise ValueError(f"MAGI-2 Sol-Attn beta must be finite, got {spec!r}")
    return val


def _rope(coords, bands):
    # [text position, t,h,w, T,H,W, ref_T,ref_H,ref_W]. Only spatial axes are centered.
    text, grid_coords, size, ref = coords.float().split((1, 3, 3, 3), dim=-1)
    scale = (ref - 1) / (size - 1)
    scale = torch.where((size == 1) & (ref == 1), 1.0, scale)
    center = (size - 1) / 2
    center[:, 0] = 0
    pos = torch.cat((text, (grid_coords - center) * scale), dim=-1)
    phase = (pos.unsqueeze(-1) * bands).flatten(1)
    return phase.cos(), phase.sin()


def _tp_group():
    from sglang.multimodal_gen.runtime.distributed import (
        get_tp_group,
        model_parallel_is_initialized,
    )

    if model_parallel_is_initialized():
        group = get_tp_group()
        if group.world_size > 1:
            return group
    return None


def _linear(in_dim, out_dim, modalities=1):
    return Magi2ModalityLinear(in_dim, out_dim, num_modality=modalities).bfloat16()


def _swiglu(x):
    # Contiguous halves in dense, shared and modality-specific projections.
    if (
        x.is_cuda
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
    ):
        from sglang.kernels.ops.diffusion import magi2_swiglu7_contiguous

        return magi2_swiglu7_contiguous(x, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT)
    if magi2_npu.is_npu_tensor(x) and x.ndim == 2 and x.shape[0] > 4096:
        out = x.new_empty((x.shape[0], x.shape[1] // 2))
        for part, target in zip(x.split(4096), out.split(4096)):
            target.copy_(_swiglu(part))
        return out
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=SWIGLU7_LIMIT)
    return (
        gate
        * torch.sigmoid(SWIGLU7_ALPHA * gate)
        * (up.clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT) + 1)
    ).to(x.dtype)


def _swiglu_linear(
    linear: Magi2ModalityLinear,
    gate_up: torch.Tensor,
    ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply clamped SwiGLU7 followed by ``linear``, fusing SwiGLU7 + FP8
    rowwise quantization whenever ``linear`` runs in FP8."""
    if (
        linear._can_run_fp8(gate_up)
        and not has_active_lora_delta(linear)
        and gate_up.is_cuda
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
    ):
        from sglang.kernels.ops.diffusion import magi2_swiglu7_contiguous_fp8

        if not linear._w_bf16_modalities and not linear._w8a16_bypass_modalities:
            act_q, act_s = magi2_swiglu7_contiguous_fp8(
                gate_up, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT
            )
            return linear.forward_prequant_fp8(act_q, act_s, ids)

        if ids is None:
            return linear(_swiglu(gate_up), ids)

        # Mixed-precision modality linear (e.g. FP8 video + BF16/W8A16 audio/text):
        # fuse SwiGLU7+FP8 on the FP8 runs (~95% of rows) and preserve BF16/W8A16
        # on bypassed modalities without materializing a full BF16 activation.
        runs = modality_runs(ids)
        if len(runs) == 1:
            mod = runs[0][2]
            w_mod = 0 if linear.num_modality == 1 else mod
            w_bf16 = linear._w_bf16_modalities.get(mod)
            if w_bf16 is not None:
                return _bf16_safe_linear(_swiglu(gate_up), w_bf16)
            if mod in linear._w8a16_bypass_modalities:
                return linear._w8a16_block(_swiglu(gate_up), w_mod, torch.bfloat16)
            act_q, act_s = magi2_swiglu7_contiguous_fp8(
                gate_up, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT
            )
            return linear._scaled_mm_block(act_q, act_s, w_mod, torch.bfloat16)

        out = torch.empty(
            (*gate_up.shape[:-1], linear.out_features),
            dtype=torch.bfloat16,
            device=gate_up.device,
        )
        for start, count, mod in runs:
            sl = gate_up.narrow(0, start, count)
            w_mod = 0 if linear.num_modality == 1 else mod
            w_bf16 = linear._w_bf16_modalities.get(mod)
            if w_bf16 is not None:
                _bf16_safe_linear(_swiglu(sl), w_bf16, out=out.narrow(0, start, count))
            elif mod in linear._w8a16_bypass_modalities:
                linear._w8a16_block(
                    _swiglu(sl),
                    w_mod,
                    torch.bfloat16,
                    out=out.narrow(0, start, count),
                )
            else:
                act_q, act_s = magi2_swiglu7_contiguous_fp8(
                    sl, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT
                )
                out[start : start + count] = linear._scaled_mm_block(
                    act_q, act_s, w_mod, torch.bfloat16
                )
        return out
    return linear(_swiglu(gate_up), ids)


def _supports_ordered_cuda(device, *, allow_sm120):
    if torch.version.cuda is None:
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap[0] in (9, 10) or (allow_sm120 and cap == (12, 0))


def _ordered_cuda(x, *, allow_sm120=True):
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.size(0) >= 16
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
        and not request_allows("high")
        and _supports_ordered_cuda(x.device, allow_sm120=allow_sm120)
    )


def _rocm_lossless(x):
    return (
        x.is_cuda
        and torch.version.hip is not None
        and x.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
    )


_FUSED_PRE_NORM: ContextVar[tuple[Magi2ModalityRMSNorm, torch.Tensor] | None] = (
    ContextVar("_FUSED_PRE_NORM", default=None)
)


def _mx_pack(x):
    from sgl_kernel_npu.operators.quant import dynamic_mx_quant

    # Byte transport preserves the E4M3 payload and one E8M0 exponent per 32 channels.
    width = x.size(-1)
    payload, scale = dynamic_mx_quant(
        x.contiguous().view(-1, width), dst_type=torch.float8_e4m3fn
    )
    packed = torch.cat(
        (payload.view(torch.uint8), scale.view(torch.uint8).flatten(1)), -1
    )
    return packed.view(*x.shape[:-1], -1)


def _mx_unpack(received, width):
    values = received[..., :width].contiguous().view(torch.float8_e4m3fn).bfloat16()
    exponent = received[..., width:].float() - 127
    values.unflatten(-1, (-1, 32)).mul_(torch.exp2(exponent).bfloat16().unsqueeze(-1))
    return values


def _mx_exchange(x, exchange):
    return _mx_unpack(exchange(_mx_pack(x), head_dim=2), x.shape[-1])


def _consume_fused_pre_norm(norm: Magi2ModalityRMSNorm, x: torch.Tensor) -> bool:
    fused = _FUSED_PRE_NORM.get()
    if fused is not None and fused[0] is norm and fused[1] is x:
        _FUSED_PRE_NORM.set(None)
        return True
    if _rocm_lossless(x):
        from sglang.kernels.ops.diffusion.norm.magi2_modality_rmsnorm_triton import (
            _consume_prenorm_bypass,
        )

        if _consume_prenorm_bypass(x, norm.weight, norm.eps) is not None:
            return True
    return False


def _pre_norm(norm, x, ids):
    if _consume_fused_pre_norm(norm, x):
        return x
    if (
        x.shape[1] == 6144
        and x.is_contiguous()
        and x.size(0) >= 16
        and (
            norm.num_modality == 1
            or (norm.num_modality == 3 and ids.numel() == x.size(0))
        )
        and (_ordered_cuda(x) or _rocm_lossless(x))
    ):
        from sglang.kernels.ops.diffusion import magi2_base_rmsnorm

        return magi2_base_rmsnorm(
            x,
            norm.weight,
            ids.contiguous() if norm.num_modality > 1 else None,
            norm.eps,
        )
    if _rocm_lossless(x) and x.ndim in (2, 3):
        from sglang.kernels.ops.diffusion import magi2_modality_rmsnorm

        return magi2_modality_rmsnorm(
            x,
            norm.weight,
            ids,
            num_modality=norm.num_modality,
            eps=norm.eps,
            out_dtype=x.dtype,
        )
    if magi2_npu.is_npu_tensor(x) and len(x) > 4096 and not torch.is_grad_enabled():
        # Bound the FP32 square, normalization and modality weight gather.
        out = torch.empty_like(x)
        for start in range(0, len(x), 4096):
            rows = slice(start, start + 4096)
            tags = slice_modality_ids(ids, start, start + 4096)
            out[rows].copy_(norm(x[rows], tags))
        return out
    return norm(x, ids)


def _rms(x):
    if (
        x.shape[1] == 24576
        and x.is_contiguous()
        and x.size(0) >= 16
        and (_ordered_cuda(x) or _rocm_lossless(x))
    ):
        from sglang.kernels.ops.diffusion import magi2_base_rmsnorm

        return magi2_base_rmsnorm(x)
    if (
        x.is_cuda
        and torch.version.cuda is not None
        and x.dtype == torch.bfloat16
        and x.shape[1] == 24576
        and x.size(0) > 2048
        and x.is_contiguous()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    ):
        # The BF16 cast owns fresh FP32 storage. Limit the square temporary
        # to 192 MiB while keeping each row's eager reduction intact.
        out = x.float()
        for rows in out.split(2048):
            rows.mul_(torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6))
        return out
    if (
        magi2_npu.is_npu_tensor(x)
        and x.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
    ):
        # The FP32 cast owns its storage, so the normalized output can reuse it.
        out = x.float()
        return out.mul_(torch.rsqrt(out.square().mean(-1, keepdim=True) + 1e-6))
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def _chunked_rms_proj(
    streams: torch.Tensor,
    proj: Magi2ModalityLinear,
    bias: torch.Tensor,
    ids: torch.Tensor | None,
    *,
    chunk_rows: int = _LONG_SEQ_FP32_TRIGGER_ROWS,
) -> torch.Tensor:
    flat = streams.flatten(1)
    tokens = len(flat)
    if tokens <= chunk_rows:
        return proj(_rms(flat), ids) + bias
    out = bias.new_empty((tokens, bias.numel()))
    for start in range(0, tokens, chunk_rows):
        end = min(start + chunk_rows, tokens)
        out[start:end] = (
            proj(_rms(flat[start:end]), slice_modality_ids(ids, start, end)) + bias
        )
    return out


def _adapter_chunk_rows(x: torch.Tensor, rows: int, can_chunk: bool) -> int:
    if magi2_npu.is_npu_tensor(x) and rows > 2048:
        return 2048
    return (
        _LONG_SEQ_FP32_CHUNK_ROWS
        if can_chunk and rows > _LONG_SEQ_FP32_TRIGGER_ROWS
        else 0
    )


def _project_pre_adapter(
    proj: nn.Linear,
    x_local: torch.Tensor,
    rows: torch.Tensor,
    index: slice | torch.Tensor,
) -> None:
    can_chunk = (
        x_local.is_cuda
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
    )
    if isinstance(index, slice):
        lo, hi, step = index.indices(len(x_local))
        chunk = _adapter_chunk_rows(x_local, hi - lo, can_chunk)
        if step == 1 and chunk:
            for start in range(lo, hi, chunk):
                end = min(start + chunk, hi)
                projected = proj(
                    x_local[start:end, : proj.in_features].contiguous().float()
                )
                rows[start:end].copy_(projected)
                del projected
            return
        projected = proj(x_local[index, : proj.in_features].contiguous().float())
        rows[index].copy_(projected)
        del projected
        return
    if index.dtype == torch.bool:
        projected = proj(x_local[index, : proj.in_features].contiguous().float())
        rows[index] = projected.bfloat16()
        del projected
        return
    if can_chunk and index.numel() > _LONG_SEQ_FP32_TRIGGER_ROWS:
        for sub in index.split(_LONG_SEQ_FP32_CHUNK_ROWS):
            projected = proj(
                x_local[:, : proj.in_features].index_select(0, sub).float()
            )
            rows.index_copy_(0, sub, projected.bfloat16())
            del projected
        return
    projected = proj(x_local[:, : proj.in_features].index_select(0, index).float())
    rows.index_copy_(0, index, projected.bfloat16())
    del projected


def _project_post_adapter(
    proj: nn.Linear,
    flat_hidden: torch.Tensor,
    out: torch.Tensor,
    index: slice | torch.Tensor,
    channels: int,
) -> None:
    can_chunk = (
        flat_hidden.is_cuda
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
    )
    if isinstance(index, slice):
        lo, hi, step = index.indices(len(flat_hidden))
        chunk = _adapter_chunk_rows(flat_hidden, hi - lo, can_chunk)
        if step == 1 and chunk:
            for start in range(lo, hi, chunk):
                end = min(start + chunk, hi)
                out[start:end, : proj.out_features] = proj(_rms(flat_hidden[start:end]))
            return
        out[index, : proj.out_features] = proj(_rms(flat_hidden[index]))
        return
    if index.dtype == torch.bool:
        out[index, : proj.out_features] = proj(_rms(flat_hidden[index]))
        return
    dst = out if proj.out_features == channels else out[:, : proj.out_features]
    if can_chunk and index.numel() > _LONG_SEQ_FP32_TRIGGER_ROWS:
        for sub in index.split(_LONG_SEQ_FP32_CHUNK_ROWS):
            vals = proj(_rms(flat_hidden.index_select(0, sub)))
            dst.index_copy_(0, sub, vals)
            del vals
        return
    vals = proj(_rms(flat_hidden.index_select(0, index)))
    dst.index_copy_(0, index, vals)


@lru_cache(maxsize=1)
def _npu_triton_available():
    from importlib.util import find_spec

    from sglang.srt.hardware_backend.npu.utils import is_ascend_950

    return is_ascend_950() and find_spec("triton") is not None


class _HyperConnection(nn.Module):
    def __init__(self, cfg, modalities):
        super().__init__()
        n = self.streams = cfg.num_stream
        self.proj = Magi2ModalityLinear(
            n * cfg.hidden_size, n * (n + 2), num_modality=modalities
        ).float()
        self.bias = nn.Parameter(torch.empty(n * (n + 2), dtype=torch.float32))

    def forward(self, streams, ids, branch, *args, reuse_streams=False):
        def _run_branch(x_branch):
            if (
                type(branch) is _MoE
                and len(args) <= 2
                and "forward" not in branch.__dict__
                and not branch._forward_hooks
                and not branch._forward_pre_hooks
                and not nn.modules.module._global_forward_hooks
                and not nn.modules.module._global_forward_pre_hooks
            ):
                return branch._forward_parts(
                    x_branch,
                    ids,
                    video_prefix_len=args[0] if len(args) >= 1 else 0,
                    nonvideo_spans=args[1] if len(args) >= 2 else None,
                )
            return branch(x_branch, ids, *args), None, None

        if (
            streams.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
        ):
            from sglang.kernels.ops.diffusion import (
                magi2_mhc_post_mix,
                magi2_mhc_pre_mix,
                magi2_mhc_pre_mix_rmsnorm,
                magi2_mhc_sinkhorn_pre_mix,
                magi2_prenorm_bypass,
            )

            proj_has_lora = has_active_lora_delta(self.proj)
            if _rocm_lossless(streams) and not proj_has_lora:
                if (
                    isinstance(branch, (_Attention, _Dense, _MoE))
                    and streams.shape[1] == 4
                    and streams.shape[2] <= 8192
                    and (branch.pre_norm.num_modality == 1 or ids is not None)
                ):
                    norm = branch.pre_norm
                    x_norm, post_w, mix_w = magi2_mhc_pre_mix_rmsnorm(
                        streams,
                        self.proj.weight,
                        self.bias,
                        norm.weight,
                        (
                            ids
                            if (self.proj.num_modality > 1 or norm.num_modality > 1)
                            else None
                        ),
                        num_modality=self.proj.num_modality,
                        norm_num_modality=norm.num_modality,
                        norm_eps=norm.eps,
                    )
                    with magi2_prenorm_bypass(x_norm, norm.weight, norm.eps):
                        y, add1, add2 = _run_branch(x_norm)
                else:
                    x_in, post_w, mix_w = magi2_mhc_pre_mix(
                        streams,
                        self.proj.weight,
                        self.bias,
                        ids if self.proj.num_modality > 1 else None,
                        num_modality=self.proj.num_modality,
                    )
                    y, add1, add2 = _run_branch(x_in)
                return magi2_mhc_post_mix(
                    streams,
                    y,
                    post_w,
                    mix_w,
                    inplace=reuse_streams,
                    add1=add1,
                    add2=add2,
                )

            pre_norm = getattr(branch, "pre_norm", None)
            fuse_norm = (
                type(pre_norm) is Magi2ModalityRMSNorm
                and streams.shape[1] == 4
                and streams.shape[2] == 6144
                and streams.dtype == torch.bfloat16
                and streams.size(0) >= 16
                and _supports_ordered_cuda(
                    streams.device, allow_sm120=not request_allows("high")
                )
                and (
                    pre_norm.num_modality == 1
                    or (
                        pre_norm.num_modality == 3
                        and ids.numel() in (1, streams.size(0))
                    )
                )
            )
            norm_kw = (
                {
                    "norm_weight": pre_norm.weight,
                    "norm_ids": ids.contiguous() if pre_norm.num_modality > 1 else None,
                    "norm_eps": pre_norm.eps,
                }
                if fuse_norm
                else {}
            )
            if request_allows("high") and not proj_has_lora:
                runs = (
                    modality_runs(ids)
                    if self.proj.num_modality > 1
                    and ids.numel() > 1
                    and streams.dtype != torch.bfloat16
                    else None
                )
                x_in, post_w, mix_w = magi2_mhc_pre_mix(
                    streams,
                    self.proj.weight,
                    self.bias,
                    ids if self.proj.num_modality > 1 else None,
                    num_modality=self.proj.num_modality,
                    modality_runs_list=runs,
                    **norm_kw,
                )
            else:
                # Preserve eager FP32 normalization and projection order,
                # chunking long sequences (>32k local rows) to cap FP32 scratch.
                logits = _chunked_rms_proj(streams, self.proj, self.bias, ids)
                x_in, post_w, mix_w = magi2_mhc_sinkhorn_pre_mix(
                    streams, logits, **norm_kw
                )
            if fuse_norm:
                tok = _FUSED_PRE_NORM.set((pre_norm, x_in))
                try:
                    y, add1, add2 = _run_branch(x_in)
                finally:
                    _FUSED_PRE_NORM.reset(tok)
            else:
                y, add1, add2 = _run_branch(x_in)
            return magi2_mhc_post_mix(
                streams,
                y,
                post_w,
                mix_w,
                inplace=reuse_streams,
                add1=add1,
                add2=add2,
            )

        n = self.streams
        on_npu = magi2_npu.is_npu_tensor(streams)
        npu_mhc = on_npu and n == 4 and len(streams) > 0
        ops = gates = None
        if npu_mhc and request_allows("high"):
            ops = magi2_npu.mhc_ops(streams)
            if ops is not None and not has_active_lora_delta(self.proj):
                gates = magi2_npu.try_mhc_projection(
                    ops, streams, self.proj.weight, self.bias
                )
        if gates is None:
            if on_npu:
                logits = _chunked_rms_proj(
                    streams, self.proj, self.bias, ids, chunk_rows=2048
                )
            else:
                logits = self.proj(_rms(streams.flatten(1)), ids) + self.bias
            pre, post, residual = logits.split((n, n, n * n), dim=-1)
            read = pre.sigmoid().bfloat16()
            post_weight = (2 * post.sigmoid()).bfloat16()
        else:
            read, post_weight, residual = gates
        pre_weight = read.float().unsqueeze(1)
        if ops is not None:
            mix = magi2_npu.mhc_sinkhorn(ops, residual)
            logger.info_once("[magi2] CANN mHC Sinkhorn executed")
        else:
            mix = residual.view(-1, n, n).softmax(-1) + 1e-12
            for _ in range(20):
                mix = mix / (mix.sum(-2, keepdim=True) + 1e-12)
                mix = mix / (mix.sum(-1, keepdim=True) + 1e-12)
        triton_mix = (
            npu_mhc
            and _npu_triton_available()
            and streams.dtype == torch.bfloat16
            and streams.shape[-1] == 6144
            and request_allows("high")
        )
        if triton_mix:
            from sglang.kernels.ops.diffusion.modulate.magi2_mhc_triton import (
                _launch_pre_mix_1d,
                _mhc_pre_mix_rmsnorm_1pass_kernel,
                magi2_mhc_post_mix,
            )

            x = streams.new_empty((len(streams), streams.shape[-1]))
            norm = (
                branch.pre_norm if type(branch) in (_Attention, _Dense, _MoE) else None
            )
            fuse_norm = (
                type(norm) is Magi2ModalityRMSNorm
                and norm.weight.is_contiguous()
                and (
                    norm.num_modality == 1
                    or (ids is not None and ids.numel() in (1, len(streams)))
                )
            )
            if fuse_norm:
                _mhc_pre_mix_rmsnorm_1pass_kernel[(len(streams),)](
                    streams.contiguous(),
                    pre_weight.contiguous(),
                    norm.weight,
                    ids.contiguous() if norm.num_modality > 1 else streams,
                    x,
                    len(streams),
                    float(norm.eps),
                    C=6144,
                    NUM_STREAM=4,
                    BLOCK_C=8192,
                    NUM_MODALITY=norm.num_modality,
                    IDS_SCALAR=ids is not None and ids.numel() == 1,
                    num_warps=8,
                )
                logger.info_once(
                    "[magi2] fused mHC pre-mix and branch RMSNorm executed"
                )
            else:
                _launch_pre_mix_1d(streams.contiguous(), pre_weight.contiguous(), x)
        elif on_npu:
            x = streams.new_empty((len(streams), streams.shape[-1]))
            for rows in range(0, len(streams), 2048):
                part = slice(rows, rows + 2048)
                x[part].copy_(
                    torch.bmm(pre_weight[part], streams[part].float()).squeeze(1)
                )
        else:
            x = torch.bmm(pre_weight, streams.float()).squeeze(1).bfloat16()
        if triton_mix:
            if fuse_norm:
                token = _FUSED_PRE_NORM.set((norm, x))
                try:
                    y, add1, add2 = _run_branch(x)
                finally:
                    _FUSED_PRE_NORM.reset(token)
            else:
                y, add1, add2 = _run_branch(x)
            del x
            result = magi2_mhc_post_mix(
                streams,
                y,
                post_weight,
                mix.bfloat16(),
                add1=add1,
                add2=add2,
                inplace=reuse_streams
                and streams.is_contiguous()
                and not torch.is_grad_enabled(),
            )
            logger.info_once("[magi2] fused Base mHC Triton mixing executed")
            return result
        y = branch(x, ids, *args)
        del x
        if (
            ops is not None
            and not reuse_streams
            and callable(getattr(ops, "npu_mhc_post", None))
            and y.shape == (len(streams), 6144)
            and y.dtype == streams.dtype
        ):
            # CANN consumes source-major residual weights.
            return ops.npu_mhc_post(
                streams,
                mix.bfloat16().float().transpose(1, 2).contiguous(),
                y.contiguous(),
                post_weight.float(),
            )
        if on_npu:
            result = (
                streams
                if reuse_streams
                and streams.is_contiguous()
                and not torch.is_grad_enabled()
                else torch.empty_like(streams)
            )
            for rows in range(0, len(streams), 2048):
                part = slice(rows, rows + 2048)
                mixed = torch.bmm(mix[part].bfloat16().float(), streams[part].float())
                mixed.add_(
                    post_weight[part].float().unsqueeze(-1)
                    * y[part].float().unsqueeze(1)
                )
                result[part].copy_(mixed)
                del mixed
            return result
        spread = post_weight.float().unsqueeze(-1) * y.float().unsqueeze(1)
        return (torch.bmm(mix.bfloat16().float(), streams.float()) + spread).bfloat16()


_SPLIT_KV_CUDA_CAPS = ((9, 0), (10, 0), (10, 3), (11, 0))


@lru_cache(maxsize=32)
def _cuda_device_cap_and_sms(device_index: int) -> tuple[tuple[int, int], int]:
    major, minor = torch.cuda.get_device_capability(device_index)
    num_sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    return (int(major), int(minor)), int(num_sms)


def _auto_split_kv_num_splits(q: torch.Tensor, k: torch.Tensor) -> int:
    """Wave-efficient Split-KV selector for short-Q x long-KV CUDA attention.

    Only engages on NVIDIA Hopper/Blackwell (SM90, SM100, SM103, SM110) where
    FA3/FA4 support ``num_splits > 1`` (explicitly excludes SM120, where FA4
    only supports ``num_splits=1``).
    """
    if not (q.is_cuda and torch.version.hip is None):
        return 1
    cap, num_sms = _cuda_device_cap_and_sms(q.device.index)
    if cap not in _SPLIT_KV_CUDA_CAPS:
        return 1
    batch, s_q, h_q, _ = q.shape
    s_kv = k.size(1)
    h_kv = k.size(2)
    if not (0 < s_q <= 2048 and s_kv >= 8192 and h_kv > 0 and num_sms > 0):
        return 1
    max_splits = min(64, s_kv // 1024)
    if max_splits <= 1:
        return 1
    gqa = h_q // h_kv
    if cap[0] in (10, 11) and gqa > 1:
        # SM100/SM103/SM110 FA4 packs GQA heads along M with tile_m=128, q_stage=2 when packed_q > 128.
        packed_q = s_q * gqa
        q_stage = 2 if packed_q > 128 else 1
        total_mblocks = batch * h_kv * math.ceil(packed_q / (q_stage * 128))
    else:
        total_mblocks = batch * h_q * math.ceil(s_q / 128)
    if total_mblocks <= 0:
        return 1
    s_one_wave = num_sms // total_mblocks
    if s_one_wave >= 1 and s_one_wave * total_mblocks * 100 >= 85 * num_sms:
        return min(s_one_wave, max_splits)
    # Multi-wave search when 1 wave leaves >15% of SMs idle.
    search_cap = min(max_splits, max(16, (3 * num_sms) // total_mblocks))
    best_s = 1
    best_cost = float("inf")
    for s in range(1, search_cap + 1):
        waves = math.ceil((total_mblocks * s) / num_sms)
        cost = (waves / s) * (1.0 + 0.015 * (s - 1))
        if cost < best_cost:
            best_cost = cost
            best_s = s
    return best_s


def _merge_two_lse_with_sink(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 online-softmax merge of two KV partitions plus attention sink.

    Inputs:
        o_a, o_b: ``[1, S_q, H, D]`` attention outputs over disjoint KV ranges.
        lse_a, lse_b: ``[1, H, S_q]`` FP32 log-sum-exp tensors.
        sink: ``[H]`` per-head attention sink logits.
    Returns:
        ``[1, S_q, H, D]`` merged output with ``sigmoid(lse_tot - sink)`` applied.
    """
    return magi2_merge_two_lse_with_sink(o_a, lse_a, o_b, lse_b, sink)


def _cache_get_or_build(cache: dict | None, key: tuple, build):
    if cache is None:
        return build()
    value = cache.get(key)
    if value is None:
        value = build()
        if value is not None:
            cache[key] = value
    return value


def _get_cached_kv(
    cache: dict | None, tag: str, k: torch.Tensor, v: torch.Tensor, *extra, build
):
    if cache is None:
        return build()
    key = (
        tag,
        k.data_ptr(),
        k.shape,
        k.stride(),
        v.data_ptr(),
        v.shape,
        v.stride(),
        *extra,
    )
    return _cache_get_or_build(cache, key, build)


def _get_sol_force_mask(
    cache: dict | None,
    seq_len: int,
    prepared,
    *,
    device: torch.device,
    ranges: tuple[tuple[int, int], ...] = (),
    modality_valid: torch.Tensor | None = None,
    video_only: bool = False,
) -> torch.Tensor | None:
    if modality_valid is None and not ranges:
        return None
    if modality_valid is not None and modality_valid.shape != (seq_len,):
        raise ValueError(
            f"sol_modality_valid must have shape ({seq_len},), "
            f"got {tuple(modality_valid.shape)}"
        )
    tile_m, tile_n = prepared.tile_m, prepared.tile_n
    if video_only:
        key = ("sol_vid_anchor", seq_len, tile_m, tile_n, ranges)
    else:
        ptr = modality_valid.data_ptr() if modality_valid is not None else 0
        key = ("sol_full", ptr, seq_len, tile_m, tile_n, ranges)

    def build():
        if modality_valid is not None:
            return build_mha_v4_sol_modality_force_mask(
                modality_valid,
                tile_m=tile_m,
                tile_n=tile_n,
                video_id=MAGI2_MODALITY_VIDEO,
                force_dense_ranges=ranges,
            )
        return build_mha_v4_sol_range_force_mask(
            seq_len, ranges, tile_m=tile_m, tile_n=tile_n, device=device
        )

    return _cache_get_or_build(cache, key, build)


def _is_exact_quality_request() -> bool:
    fc = get_forward_context_or_none()
    fb = None if fc is None else fc.forward_batch
    sp = getattr(fb, "sampling_params", None)
    return getattr(sp, "quality", None) == "exact"


class _RingSdmaAgreement(msgspec.Struct):
    """Per-Ring-group agreed SDMA buffer capacity and first-sight decisions."""

    ulysses_group: Any = None
    agreed_send_bytes: int = 0
    agreed_recv_bytes: int = 0
    agreed_device: Any = None
    send_scratch_ref: Any = None
    recv_ref: Any = None
    agreed_groups: int | None = None
    all_failed: bool = False
    verified: set = msgspec.field(default_factory=set)
    mismatched: set = msgspec.field(default_factory=set)

    def mark_mismatched(self, sdma, check) -> None:
        sdma.verified.discard(check)
        sdma.mismatched.add(check)
        self.verified.discard(check)
        self.mismatched.add(check)

    def clear_buffers(self) -> None:
        self.agreed_send_bytes = 0
        self.agreed_recv_bytes = 0
        self.agreed_device = None
        self.send_scratch_ref = None
        self.recv_ref = None

    def buffers_cover(
        self, sdma, send_bytes: int, recv_bytes: int, device: torch.device
    ) -> bool:
        if (
            self.all_failed
            or not sdma.inited
            or sdma.failed
            or sdma.group is not self.ulysses_group
            or self.agreed_device != device
            or send_bytes > self.agreed_send_bytes
            or recv_bytes > self.agreed_recv_bytes
        ):
            return False
        if send_bytes > 0:
            scratch = sdma._send_scratch
            if (
                scratch is None
                or self.send_scratch_ref is None
                or self.send_scratch_ref() is not scratch
                or scratch.numel() < send_bytes
                or scratch.device != device
            ):
                return False
        if recv_bytes > 0:
            recv = sdma.recv
            if (
                recv is None
                or self.recv_ref is None
                or self.recv_ref() is not recv
                or sdma.capacity < recv_bytes
            ):
                return False
        return True

    def record_buffers(
        self, sdma, send_bytes: int, recv_bytes: int, device: torch.device
    ) -> None:
        scratch = sdma._send_scratch
        recv = sdma.recv
        if (
            not sdma.inited
            or sdma.failed
            or (send_bytes > 0 and scratch is None)
            or (recv_bytes > 0 and recv is None)
        ):
            self.clear_buffers()
            return
        same_scratch = (
            self.send_scratch_ref is not None
            and self.send_scratch_ref() is scratch
            and self.agreed_device == device
        )
        same_recv = (
            self.recv_ref is not None
            and self.recv_ref() is recv
            and self.agreed_device == device
        )
        self.ulysses_group = sdma.group
        self.agreed_send_bytes = max(
            send_bytes, self.agreed_send_bytes if same_scratch else 0
        )
        self.agreed_recv_bytes = max(
            recv_bytes, self.agreed_recv_bytes if same_recv else 0
        )
        self.agreed_device = device
        self.send_scratch_ref = weakref.ref(scratch) if scratch is not None else None
        self.recv_ref = weakref.ref(recv) if recv is not None else None


class _Attention(nn.Module):
    def __init__(
        self,
        cfg,
        modalities,
        size,
        rank,
        *,
        layer_idx=0,
        ring_group=None,
        ring_size: int = 1,
        ring_rank: int = 0,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.size, self.rank = size, rank
        self.ring_group = ring_group
        self.ring_size = int(ring_size)
        self.ring_rank = int(ring_rank)
        self._warned_ring_sol: bool = False
        self.dim = cfg.head_dim
        self.tp_group = _tp_group()
        self.tp_size = self.tp_group.world_size if self.tp_group is not None else 1
        # Each TP rank owns complete GQA groups before Ulysses exchanges heads.
        if cfg.num_query_groups % (self.tp_size * size):
            raise ValueError("MAGI-2 TP x Ulysses must divide the KV head count")
        self.num_heads = h = cfg.num_attention_heads // self.tp_size
        self.num_kv_heads = g = cfg.num_query_groups // self.tp_size
        c = cfg.hidden_size
        self.widths = (h * self.dim, g * self.dim, g * self.dim)
        self.pre_norm = Magi2ModalityRMSNorm(c, num_modality=modalities).float()
        self.q_norm = Magi2ModalityRMSNorm(self.dim, num_modality=modalities).float()
        self.k_norm = Magi2ModalityRMSNorm(self.dim, num_modality=modalities).float()
        self.linear_g = Magi2ModalityLinear(c, h, num_modality=modalities).float()
        self.linear_qkv = _linear(c, sum(self.widths), modalities)
        self.linear_proj = _linear(self.widths[0], c, modalities)
        self.linear_qkv._pre_weight_mutate = lambda: self._set_qkv_q_grouped(False)
        if self.tp_size > 1:
            tp_rank = self.tp_group.rank_in_group
            self.linear_qkv._tp_shard_spec = (self.tp_size, tp_rank, self.widths)
            self.linear_g._tp_shard_spec = (self.tp_size, tp_rank, (h,))
            self.linear_proj._tp_shard_spec = (self.tp_size, tp_rank, ())
        self.sinks = nn.Parameter(torch.empty(h, dtype=torch.float32))
        self.impl = None
        # Optional explicit MHA v4 format override ("bf16", "mxfp8", "fp8",
        # "bf16fp8", "i8fp8", "mxfp6", "mxfp6_all", "f6f4", "mxfp4"); None reads
        # SGLANG_MAGI2_FP8_ATTN.
        self.attn_quant_format: str | None = None
        # Optional number of early denoising steps (current_timestep < N) to
        # keep in exact BF16 attention before switching to attn_quant_format.
        self.attn_bf16_steps: int = 0
        # Optional explicit gfx950 Sol-Attn sparse threshold override:
        # None reads SGLANG_MAGI2_SOL_ATTN_BETA, False forces dense (ignores
        # env), and float enables Sol-Attn with that beta under quality="high".
        self.sol_attn_beta: float | bool | None = None
        # Zero-VRAM lazy reversed 4-subgroup group-major Q weight layout flag.
        # Unpermuted automatically before state_dict(), exact/RCCL/fallback,
        # and invalidated on load_state_dict().
        self._qkv_q_grouped: bool = False
        # Transient per-step callback attached only by asymmetric video-skip
        # Cache-DiT on computed steps that precede a cached step.
        self._asym_kv_capture = None
        # Optional observable stats handle shared across blocks of Magi2BaseDiT.
        self._sol_stats: Magi2SolRuntimeStats | None = None
        self.linear_qkv.register_state_dict_pre_hook(self._unpermute_qkv_for_state_dict)
        self.linear_qkv._register_load_state_dict_pre_hook(
            self._reset_qkv_grouped_on_load
        )

    def _project_output(self, gated, ids):
        if isinstance(gated, tuple):
            partial = self.linear_proj.forward_prequant_fp8(gated[0], gated[1], ids)
        else:
            partial = self.linear_proj(gated, ids)
        return self.tp_group.all_reduce(partial) if self.tp_size > 1 else partial

    def _eval_gate(
        self,
        x: torch.Tensor,
        ids: torch.Tensor | None,
        *,
        apply_sigmoid: bool = True,
    ) -> torch.Tensor:
        return self.linear_g.forward_bf16x3(x, ids, apply_sigmoid=apply_sigmoid)

    def _can_group_major_qkv(self) -> bool:
        h_q_local = self.num_heads // self.size if self.size > 1 else 0
        if not (
            self.size > 1
            and self.num_heads % self.size == 0
            and self.num_kv_heads % self.size == 0
            and h_q_local >= 4
            and h_q_local % 4 == 0
        ):
            return False
        lin = self.linear_qkv
        if has_active_lora_delta(lin):
            return False
        if lin._w_fp8 is not None:
            sub_width = self.widths[0] // 4
            kv_width = self.widths[1] + self.widths[2]
            return sub_width % 16 == 0 and kv_width % 16 == 0
        return lin.weight.dtype == torch.bfloat16 and lin.weight.numel() > 0

    def _set_qkv_q_grouped(self, grouped: bool) -> None:
        if self._qkv_q_grouped == grouped:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot permute linear_qkv weights in-place during CUDA/HIP graph capture; "
                "ensure SDMA and BCG paths agree between warmup and capture."
            )
        lin = self.linear_qkv
        has_weight = lin.weight.numel() > 0
        has_fp8 = lin._w_fp8 is not None
        if not (has_weight or has_fp8):
            self._qkv_q_grouped = False
            return
        q_width = self.widths[0]
        h_q_local = self.num_heads // self.size
        sub_h = h_q_local // 4
        in_f = lin.in_features

        def _reorder_q(q_mat: torch.Tensor) -> None:
            cols = q_mat.shape[1]
            with torch.inference_mode(q_mat.is_inference()), torch.no_grad():
                if grouped:
                    q_new = (
                        q_mat.view(self.size, 4, sub_h, self.dim, cols)
                        .permute(1, 0, 2, 3, 4)
                        .flip(0)
                        .reshape(q_width, cols)
                        .contiguous()
                    )
                else:
                    q_new = (
                        q_mat.view(4, self.size, sub_h, self.dim, cols)
                        .flip(0)
                        .permute(1, 0, 2, 3, 4)
                        .reshape(q_width, cols)
                        .contiguous()
                    )
                q_mat.copy_(q_new)
                del q_new

        # Reorder Q rows in-place one modality at a time -> 0 persistent extra VRAM.
        # Reversed 4-subgroup layout [Q_sub3, Q_sub2, Q_sub1, Q_sub0, K, V] makes
        # BOTH G=4 ([Q_sub0, K, V]) and G=2 ([Q_sub1, Q_sub0, K, V]) single
        # contiguous tail slices right adjacent to K and V.
        if has_weight:
            w_3d = lin.weight.detach().view(lin.num_modality, lin.out_features, in_f)
            for m in range(lin.num_modality):
                _reorder_q(w_3d[m, :q_width])
        if has_fp8:
            w_q_3d, w_s_3d = lin._w_fp8
            for m in range(lin.num_modality):
                _reorder_q(w_q_3d[m, :q_width])
                _reorder_q(w_s_3d[m].t()[:q_width])
        for w_bf16 in lin._w_bf16_modalities.values():
            _reorder_q(w_bf16[:q_width])
        self._qkv_q_grouped = grouped

    def _unpermute_qkv_for_state_dict(self, module, prefix, keep_vars) -> None:
        del module, prefix, keep_vars
        self._set_qkv_q_grouped(False)

    def _reset_qkv_grouped_on_load(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        if prefix + "weight" in state_dict:
            self._set_qkv_q_grouped(False)
            self.linear_qkv.clear_quant_cache()

    def _ensure_impl(self, q_dtype: torch.dtype, q_heads: int, kv_heads: int):
        if self.impl is None:
            preferred = (
                AttentionBackendEnum.AITER
                if current_platform.is_rocm()
                else AttentionBackendEnum.FA
            )
            backend = get_attn_backend(
                self.dim,
                q_dtype,
                supported_attention_backends=Magi2BaseDiT._supported_attention_backends,
                selected_attention_backend=None
                if current_platform.is_npu()
                else preferred,
            )
            self._backend = backend.get_enum()
            if self._backend is AttentionBackendEnum.ASCEND_SPARSE_ATTN:
                from sglang.multimodal_gen.runtime.server_args import (
                    get_global_server_args,
                )

                self.sparsity = magi2_npu.magi2_mix_sparsity(
                    get_global_server_args().attention_backend_config
                )
            if self._backend is not preferred:
                # Sparse Ascend attention hands back the dense executor's LSE
                # path for everything it does not take over itself.
                backend = get_attn_backend(
                    self.dim,
                    q_dtype,
                    supported_attention_backends={preferred},
                    selected_attention_backend=preferred,
                )
            impl = backend.get_impl_cls()
            is_aiter = backend.get_enum() == AttentionBackendEnum.AITER
            if current_platform.is_npu():
                from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
                    AscendFAImpl,
                )

                # Sinks are applied here from the softmax LSE, exactly as on CUDA.
                supported = issubclass(impl, AscendFAImpl)
            else:
                supported = issubclass(impl, FlashAttentionImpl) or is_aiter
            if not supported:
                raise RuntimeError(
                    "MAGI-2 requires FlashAttention (CUDA or Ascend) or AITer (ROCm) "
                    "with softmax LSE"
                )
            self.impl = impl(
                num_heads=q_heads,
                num_kv_heads=kv_heads,
                head_size=self.dim,
                causal=False,
                softmax_scale=self.dim**-0.5,
            )

    def _resolved_attn_format(self) -> str:
        return resolve_magi2_attn_format(
            self.attn_quant_format
            if self.attn_quant_format is not None
            else envs.SGLANG_MAGI2_FP8_ATTN
        )

    def _effective_attn_format(
        self,
        *,
        video_prefix_len: int = 0,
        valid: int = 0,
        has_nonvideo: bool = False,
        nonvideo_span: tuple[int, int] | None = None,
    ) -> str:
        fmt = self._resolved_attn_format()
        if request_allows("high"):
            if self.attn_bf16_steps > 0 and fmt not in ("bf16", "bf16_v3"):
                try:
                    fc = get_forward_context()
                except Exception:
                    fc = None
                step = getattr(fc, "current_timestep", None) if fc is not None else None
                if step is not None and int(step) < self.attn_bf16_steps:
                    return "bf16"
            eff_nv_span = (
                nonvideo_span
                if nonvideo_span is not None
                else ((video_prefix_len, valid) if video_prefix_len > 0 else None)
            )
            splittable_mxfp8 = (
                eff_nv_span is not None
                and 0 < eff_nv_span[0] < eff_nv_span[1] <= valid
                and (valid - (eff_nv_span[1] - eff_nv_span[0])) >= 256
            )
            if fmt == "mxfp8" and has_nonvideo and not splittable_mxfp8:
                logger.warning_once(
                    "MAGI-2: falling back from MXFP8 to BF16 attention. "
                    "Mixed inputs need at least 256 video tokens and a contiguous "
                    "non-video span after a video prefix. Use [V | A | T] packing."
                )
                return "bf16"
            return fmt
        # Lossless requests never permit quantized attention formats, but may
        # use lossless BF16 MHA v4 (or explicit bf16_v3 fallback).
        return "bf16_v3" if fmt == "bf16_v3" else "bf16"

    def _resolved_sol_attn_beta(self) -> float | None:
        # Explicit --attention-backend sol_attn owns ROCm Sol-Attn selection;
        # ignore legacy SGLANG_MAGI2_SOL_ATTN_BETA when it is active.
        if is_magi2_rocm_sol_selected():
            return None
        if self.sol_attn_beta is False:
            return None
        if self.sol_attn_beta is None:
            return resolve_magi2_sol_attn_beta(envs.SGLANG_MAGI2_SOL_ATTN_BETA)
        return resolve_magi2_sol_attn_beta(self.sol_attn_beta)

    def _effective_sol_attn_beta(self, attn_fmt: str | None = None) -> float | None:
        # Sol-Attn is a lossy sparse approximation: strictly opt-in under
        # quality="high" so exact and lossless requests stay 100% dense, and
        # disabled whenever explicit fmha v3 fallback ("bf16_v3") is selected
        # or during early structure/phoneme-forming BF16 steps (< attn_bf16_steps).
        if not request_allows("high") or self.ring_size > 1:
            return None
        if self.attn_bf16_steps > 0:
            try:
                fc = get_forward_context()
            except Exception:
                fc = None
            step = getattr(fc, "current_timestep", None) if fc is not None else None
            if step is not None and int(step) < self.attn_bf16_steps:
                return None
        resolved_fmt = (
            attn_fmt if attn_fmt is not None else self._effective_attn_format()
        )
        if resolved_fmt == "bf16_v3":
            return None
        return self._resolved_sol_attn_beta()

    def _attend_modality_split_mha_v4(
        self,
        q_valid: torch.Tensor,
        k_valid: torch.Tensor,
        v_valid: torch.Tensor,
        nv_start: int,
        nv_end: int,
        sink: torch.Tensor,
        total_len: int,
        *,
        sol_beta: float | None,
        kv_cache: dict | None,
        fmt: str = "mxfp8",
        dense_fmt: str | None = None,
        block_tile: tuple[int, int] | None = None,
        rocm_sol_version: int | None = None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        sol_force_mask_cache: dict | None = None,
    ) -> torch.Tensor:
        """Run quantized MHA v4 (dense or Sol-Attn) on outlier-free video-to-video
        (excluding contiguous non-video ``[nv_start:nv_end]``) with cached
        PreparedKV across Ulysses head groups, keeping all audio/text queries and
        KV in exact BF16 and fusing ``k_mean`` LSE restoration + sink + pad."""
        from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
            mha_v4_forward_with_lse,
            mha_v4_forward_with_prepared_kv,
            mha_v4_prepare_kv,
            mha_v4_sol_forward_with_prepared_kv,
            mha_v4_sol_gqa_lse_supported,
            mha_v4_sol_prepare_kv,
        )

        scale = self.dim**-0.5
        valid = q_valid.size(1)
        is_suffix_nv = nv_end == valid
        if is_suffix_nv:
            qv_vid = q_valid[:, :nv_start]
            kv_vid = k_valid[:, :nv_start]
            vv_vid = v_valid[:, :nv_start]
            vid_anchor_ranges = force_dense_video_ranges
        else:
            qv_vid = torch.cat((q_valid[:, :nv_start], q_valid[:, nv_end:]), dim=1)
            kv_vid, vv_vid = _get_cached_kv(
                kv_cache,
                "vid_cat",
                k_valid,
                v_valid,
                nv_start,
                nv_end,
                build=lambda: (
                    torch.cat((k_valid[:, :nv_start], k_valid[:, nv_end:]), dim=1),
                    torch.cat((v_valid[:, :nv_start], v_valid[:, nv_end:]), dim=1),
                ),
            )
            if force_dense_video_ranges:
                nv_len = nv_end - nv_start
                remapped: list[tuple[int, int]] = []
                for lo, hi in force_dense_video_ranges:
                    left_hi = min(hi, nv_start)
                    if left_hi > lo:
                        remapped.append((lo, left_hi))
                    right_lo = max(lo, nv_end)
                    if hi > right_lo:
                        remapped.append((right_lo - nv_len, hi - nv_len))
                vid_anchor_ranges = _normalize_force_dense_ranges(
                    remapped, limit=qv_vid.size(1)
                )
            else:
                vid_anchor_ranges = ()

        v_len = qv_vid.size(1)
        o_vv: torch.Tensor | None = None
        lse_vv: torch.Tensor | None = None
        k_mean: torch.Tensor | None = None

        if sol_beta is not None and mha_v4_sol_gqa_lse_supported(
            qv_vid, kv_vid, vv_vid, fmt=fmt, block_tile=block_tile
        ):
            sol_vid_prepared = _get_cached_kv(
                kv_cache,
                "sol_vid",
                kv_vid,
                vv_vid,
                fmt,
                block_tile,
                build=lambda: mha_v4_sol_prepare_kv(
                    kv_vid, vv_vid, fmt=fmt, block_tile=block_tile
                ),
            )
            if sol_vid_prepared is not None:
                vid_force_mask = _get_sol_force_mask(
                    sol_force_mask_cache,
                    v_len,
                    sol_vid_prepared,
                    device=qv_vid.device,
                    ranges=vid_anchor_ranges,
                    video_only=True,
                )
                o_vv, lse_vv, k_mean = mha_v4_sol_forward_with_prepared_kv(
                    qv_vid,
                    sol_vid_prepared,
                    scale,
                    beta=sol_beta,
                    force_block_mask=vid_force_mask,
                    restore_k_mean=False,
                )
                if rocm_sol_version is not None and self._sol_stats is not None:
                    tile_tag = f"{sol_vid_prepared.tile_m}x{sol_vid_prepared.tile_n}"
                    if self._sol_stats.sparse_calls == 0:
                        logger.info(
                            "MAGI-2 ROCm Sol-Attn (v%d) active: recipe=%s, "
                            "beta=%s, block_tile=%s (modality-split BF16 audio/text)",
                            rocm_sol_version,
                            fmt,
                            sol_beta,
                            tile_tag,
                        )
                    self._sol_stats.record_sparse(
                        f"aiter_sol_v{rocm_sol_version}:{fmt}:{tile_tag}"
                    )

        if o_vv is None:
            if rocm_sol_version is not None and self._sol_stats is not None:
                self._sol_stats.record_dense("unsupported_kernel")
            fallback_fmt = dense_fmt or fmt
            vid_prepared = _get_cached_kv(
                kv_cache,
                "dense_vid",
                kv_vid,
                vv_vid,
                fallback_fmt,
                build=lambda: mha_v4_prepare_kv(kv_vid, vv_vid, fmt=fallback_fmt),
            )
            if vid_prepared is not None:
                o_vv, lse_vv, k_mean = mha_v4_forward_with_prepared_kv(
                    qv_vid, vid_prepared, scale, restore_k_mean=False
                )
            else:
                o_vv, lse_vv = mha_v4_forward_with_lse(
                    qv_vid, kv_vid, vv_vid, scale, fmt=fallback_fmt
                )
                k_mean = None

        o_vn, lse_vn = mha_v4_forward_with_lse(
            qv_vid,
            k_valid[:, nv_start:nv_end],
            v_valid[:, nv_start:nv_end],
            scale,
            fmt="bf16",
        )
        o_nv, lse_nv = mha_v4_forward_with_lse(
            q_valid[:, nv_start:nv_end],
            k_valid,
            v_valid,
            scale,
            fmt="bf16",
        )
        merged = magi2_merge_modality_attn_sink_pad(
            o_vv,
            lse_vv,
            o_vn,
            lse_vn,
            o_nv,
            lse_nv,
            sink,
            total_len,
            q_v=qv_vid if k_mean is not None else None,
            k_mean=k_mean,
            softmax_scale=scale,
        )
        if is_suffix_nv:
            return merged
        out = merged.new_zeros(merged.shape)
        out[:, :nv_start].copy_(merged[:, :nv_start])
        out[:, nv_start:nv_end].copy_(merged[:, v_len:valid])
        out[:, nv_end:valid].copy_(merged[:, nv_start:v_len])
        return out

    _attend_modality_split_mxfp8 = _attend_modality_split_mha_v4

    def _attend_group(
        self,
        q,
        k,
        v,
        valid,
        sink,
        *,
        video_prefix_len: int = 0,
        nonvideo_span: tuple[int, int] | None = None,
        kv_cache=None,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
    ):
        q_valid, k_valid, v_valid = q[:, :valid], k[:, :valid], v[:, :valid]
        on_npu = magi2_npu.is_npu_tensor(q)
        if on_npu and self.impl is None:
            self._ensure_impl(q.dtype, q.size(2), k.size(2))
        if (
            on_npu
            and getattr(self, "_backend", None)
            is AttentionBackendEnum.ASCEND_SPARSE_ATTN
            and request_allows("high")
        ):
            out = magi2_npu.full_attention(
                q_valid, k_valid, v_valid, sink, sparsity=self.sparsity
            )
            if out is not None:
                if valid == q.size(1):
                    return out
                return F.pad(out, (0, 0, 0, 0, 0, q.size(1) - valid))
        if (
            q.is_cuda
            and current_platform.is_rocm()
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
            and (self.impl is None or type(self.impl).__name__ == "AITerImpl")
        ):
            fmt = self._effective_attn_format(
                video_prefix_len=video_prefix_len,
                valid=valid,
                has_nonvideo=has_nonvideo,
                nonvideo_span=nonvideo_span,
            )
            if fmt != "bf16_v3":
                from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
                    mha_v4_forward_with_lse,
                    mha_v4_forward_with_prepared_kv,
                    mha_v4_gqa_lse_supported,
                    mha_v4_prepare_kv,
                    mha_v4_sol_forward_with_prepared_kv,
                    mha_v4_sol_gqa_lse_supported,
                    mha_v4_sol_prepare_kv,
                )

                sol_block_tile: tuple[int, int] | None = None
                sol_fmt = fmt
                rocm_sol_cfg: dict | None = None
                if is_magi2_rocm_sol_selected():
                    rocm_sol_plan = resolve_magi2_rocm_sol_plan(
                        layer_idx=self.layer_idx,
                        valid=valid,
                        stats=self._sol_stats,
                    )
                    if rocm_sol_plan is not None:
                        sol_fmt, sol_beta, sol_block_tile, rocm_sol_cfg = rocm_sol_plan
                        sol_ranges = (
                            force_dense_video_ranges
                            if rocm_sol_cfg["protect_anchors"]
                            else ()
                        )
                        sol_protect_nv = rocm_sol_cfg["protect_nonvideo"]
                    else:
                        sol_beta = None
                        sol_ranges = ()
                        sol_protect_nv = True
                else:
                    sol_beta = self._effective_sol_attn_beta(fmt)
                    sol_ranges = force_dense_video_ranges
                    sol_protect_nv = True
                eff_nv_span = (
                    nonvideo_span
                    if nonvideo_span is not None
                    else ((video_prefix_len, valid) if video_prefix_len > 0 else None)
                )
                has_splittable_nv = (
                    eff_nv_span is not None
                    and 0 < eff_nv_span[0] < eff_nv_span[1] <= valid
                    and (valid - (eff_nv_span[1] - eff_nv_span[0])) >= 256
                    and q_valid.shape[0] == 1
                )
                # Always isolate quantized video-to-video Sol-Attn (and MXFP8
                # dense) from exact BF16 audio/text whenever non-video forms a
                # contiguous span inside [:valid], preventing ~35x audio V
                # outliers from crushing video V precision and protecting speech.
                use_mxfp8_modality_split = fmt == "mxfp8" and has_splittable_nv
                use_sol_modality_split = (
                    sol_beta is not None
                    and sol_protect_nv
                    and sol_fmt != "bf16"
                    and has_splittable_nv
                )
                if use_sol_modality_split:
                    vid_len = valid - (eff_nv_span[1] - eff_nv_span[0])
                    if mha_v4_sol_gqa_lse_supported(
                        q_valid[:, :vid_len],
                        k_valid[:, :vid_len],
                        v_valid[:, :vid_len],
                        fmt=sol_fmt,
                        block_tile=sol_block_tile,
                    ):
                        return self._attend_modality_split_mha_v4(
                            q_valid,
                            k_valid,
                            v_valid,
                            eff_nv_span[0],
                            eff_nv_span[1],
                            sink,
                            q.size(1),
                            sol_beta=sol_beta,
                            kv_cache=kv_cache,
                            fmt=sol_fmt,
                            dense_fmt=fmt,
                            block_tile=sol_block_tile,
                            rocm_sol_version=(
                                rocm_sol_cfg["version"]
                                if rocm_sol_cfg is not None
                                else None
                            ),
                            force_dense_video_ranges=sol_ranges,
                            sol_force_mask_cache=sol_force_mask_cache,
                        )
                    if rocm_sol_cfg is not None and self._sol_stats is not None:
                        self._sol_stats.record_dense("unsupported_kernel")
                    sol_beta = None

                if sol_beta is not None:
                    # When non-video tokens exist but cannot be isolated via
                    # modality split, downgrade quantized Sol recipes to exact
                    # BF16 so force_block_mask protects non-video in true BF16.
                    if (
                        sol_protect_nv
                        and has_nonvideo
                        and not has_splittable_nv
                        and sol_fmt != "bf16"
                    ):
                        sol_fmt = "bf16"
                    sol_prepared = (
                        _get_cached_kv(
                            kv_cache,
                            "sol",
                            k_valid,
                            v_valid,
                            sol_fmt,
                            sol_block_tile,
                            build=lambda: mha_v4_sol_prepare_kv(
                                k_valid,
                                v_valid,
                                fmt=sol_fmt,
                                block_tile=sol_block_tile,
                            ),
                        )
                        if mha_v4_sol_gqa_lse_supported(
                            q_valid,
                            k_valid,
                            v_valid,
                            fmt=sol_fmt,
                            block_tile=sol_block_tile,
                        )
                        else None
                    )
                    if sol_prepared is not None:
                        force_mask = _get_sol_force_mask(
                            sol_force_mask_cache,
                            valid,
                            sol_prepared,
                            device=q_valid.device,
                            ranges=sol_ranges,
                            modality_valid=(
                                sol_modality_valid if sol_protect_nv else None
                            ),
                        )
                        scale = self.dim**-0.5
                        out, lse, k_mean = mha_v4_sol_forward_with_prepared_kv(
                            q_valid,
                            sol_prepared,
                            scale,
                            beta=sol_beta,
                            force_block_mask=force_mask,
                            restore_k_mean=False,
                        )
                        if rocm_sol_cfg is not None and self._sol_stats is not None:
                            tile_tag = f"{sol_prepared.tile_m}x{sol_prepared.tile_n}"
                            if self._sol_stats.sparse_calls == 0:
                                logger.info(
                                    "MAGI-2 ROCm Sol-Attn (v%d) active: recipe=%s, "
                                    "beta=%s, block_tile=%s",
                                    rocm_sol_cfg["version"],
                                    sol_fmt,
                                    sol_beta,
                                    tile_tag,
                                )
                            self._sol_stats.record_sparse(
                                f"aiter_sol_v{rocm_sol_cfg['version']}:{sol_fmt}:{tile_tag}"
                            )
                        return apply_attention_sink_and_pad(
                            out,
                            lse,
                            sink,
                            q.size(1),
                            q=q_valid,
                            k_mean=k_mean,
                            softmax_scale=scale,
                        )
                    if rocm_sol_cfg is not None and self._sol_stats is not None:
                        self._sol_stats.record_dense("unsupported_kernel")

                if mha_v4_gqa_lse_supported(q_valid, k_valid, v_valid, fmt=fmt):
                    # Modality-Split MXFP8/BF16 Attention: AITER mha_v4 MXFP8 uses
                    # F32_PER_TENSOR scaling on V, where ~0.2% audio tokens carry
                    # ~35x outliers that crush video V precision and distort speech.
                    # Splitting at the contiguous video prefix runs pure video-to-video
                    # (99.6% of FLOPs) in outlier-free MXFP8 (reusing MhaV4PreparedKV
                    # across Ulysses head groups) and keeps ALL audio/text queries and
                    # audio/text KV (0.4% of FLOPs) in exact BF16, merged via zero-copy
                    # fused online-softmax LSE + k_mean + sink kernel.
                    if use_mxfp8_modality_split:
                        return self._attend_modality_split_mxfp8(
                            q_valid,
                            k_valid,
                            v_valid,
                            eff_nv_span[0],
                            eff_nv_span[1],
                            sink,
                            q.size(1),
                            sol_beta=None,
                            kv_cache=kv_cache,
                        )
                    if fmt != "bf16":
                        prepared = _get_cached_kv(
                            kv_cache,
                            "dense",
                            k_valid,
                            v_valid,
                            fmt,
                            build=lambda: mha_v4_prepare_kv(k_valid, v_valid, fmt=fmt),
                        )
                        if prepared is not None:
                            scale = self.dim**-0.5
                            out, lse, k_mean = mha_v4_forward_with_prepared_kv(
                                q_valid, prepared, scale, restore_k_mean=False
                            )
                            return apply_attention_sink_and_pad(
                                out,
                                lse,
                                sink,
                                q.size(1),
                                q=q_valid,
                                k_mean=k_mean,
                                softmax_scale=scale,
                            )
                    out, lse = mha_v4_forward_with_lse(
                        q_valid, k_valid, v_valid, self.dim**-0.5, fmt=fmt
                    )
                    return apply_attention_sink_and_pad(out, lse, sink, q.size(1))

        if (
            q.is_cuda
            and not current_platform.is_rocm()
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and is_magi2_cuda_sol_selected()
        ):
            sol_out = try_magi2_cuda_sol_attend(
                q_valid,
                k_valid,
                v_valid,
                sink,
                q.size(1),
                layer_idx=self.layer_idx,
                softmax_scale=self.dim**-0.5,
                sol_modality_valid=sol_modality_valid,
                sol_force_mask_cache=sol_force_mask_cache,
                force_dense_video_ranges=force_dense_video_ranges,
                stats=self._sol_stats,
            )
            if sol_out is not None:
                return sol_out

        self._ensure_impl(q.dtype, q.size(2), k.size(2))
        # Exclude the entire padded tail. FA and AITer fixed-length LSE is [1, H, S].
        out, lse = self.impl.forward(q_valid, k_valid, v_valid, return_softmax_lse=True)
        if (
            out.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
        ):
            return apply_attention_sink_and_pad(out, lse, sink, q.size(1))
        scale = (lse.transpose(1, 2).float() - sink).sigmoid()
        out = (out.float() * scale.unsqueeze(-1)).to(q.dtype)
        if valid == q.size(1):
            return out
        return F.pad(out, (0, 0, 0, 0, 0, q.size(1) - valid))

    def _attend_bf16_lse(
        self,
        q_sub: torch.Tensor,
        k_sub: torch.Tensor,
        v_sub: torch.Tensor,
        *,
        use_rocm_v4: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact BF16 attention returning pre-sink ``(out, lse)``."""
        scale = self.dim**-0.5
        if use_rocm_v4:
            from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
                mha_v4_forward_with_lse,
                mha_v4_gqa_lse_supported,
            )

            if mha_v4_gqa_lse_supported(q_sub, k_sub, v_sub, fmt="bf16"):
                return mha_v4_forward_with_lse(q_sub, k_sub, v_sub, scale, fmt="bf16")
        if q_sub.is_cuda:
            self._ensure_impl(q_sub.dtype, q_sub.size(2), k_sub.size(2))
            return self.impl.forward(q_sub, k_sub, v_sub, return_softmax_lse=True)
        if q_sub.device.type != "cpu":
            raise RuntimeError(
                "MAGI-2 Ring Attention requires an LSE-capable GPU attention "
                f"backend; device type {q_sub.device.type!r} is unsupported."
            )
        # Portable CPU exact FP32 attention (for CPU unit tests).
        gqa = q_sub.size(2) // k_sub.size(2)
        qf = q_sub[0].float().transpose(0, 1)
        kf = k_sub[0].float().repeat_interleave(gqa, dim=1).transpose(0, 1)
        vf = v_sub[0].float().repeat_interleave(gqa, dim=1).transpose(0, 1)
        logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        lse = torch.logsumexp(logits, dim=-1).unsqueeze(0)
        out = (
            torch.matmul(torch.softmax(logits, dim=-1), vf)
            .transpose(0, 1)
            .to(q_sub.dtype)
            .unsqueeze(0)
        )
        return out, lse

    def _finish_with_sink(
        self,
        out: torch.Tensor,
        lse: torch.Tensor,
        q_valid: torch.Tensor,
        sink: torch.Tensor,
        total_len: int,
    ) -> torch.Tensor:
        """Apply MAGI-2 learned sink logit and zero-pad to ``total_len``."""
        if (
            out.is_cuda
            and out.dtype == q_valid.dtype
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
        ):
            return apply_attention_sink_and_pad(out, lse, sink, total_len)
        scale = (lse.transpose(1, 2).float() - sink).sigmoid()
        scaled = (out.float() * scale.unsqueeze(-1)).to(q_valid.dtype)
        valid = q_valid.size(1)
        if valid == total_len:
            return scaled
        return F.pad(scaled, (0, 0, 0, 0, 0, total_len - valid))

    def _attend_ring_chunk(
        self,
        q_valid: torch.Tensor,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        *,
        src: int,
        kv_tag: tuple[int, int],
        q_nv: tuple[int, int],
        k_nv: tuple[int, int],
        fmt: str,
        use_rocm_v4: bool,
        use_split_quant: bool,
        kv_cache: dict | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute pre-sink ``(out, lse)`` for one Ring KV chunk ``src``.

        Supports exact BF16 on CUDA/ROCm (FA3/FA4/AITer) and Modality-Split
        quantized video-to-video attention (ROCm MHA v4) while isolating
        audio/text queries and keys in exact BF16.
        """
        if not use_split_quant:
            return self._attend_bf16_lse(
                q_valid, k_chunk, v_chunk, use_rocm_v4=use_rocm_v4
            )

        from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
            mha_v4_forward_with_prepared_kv,
            mha_v4_gqa_lse_supported,
            mha_v4_prepare_kv,
        )

        scale = self.dim**-0.5
        valid_q = q_valid.size(1)
        valid_k = k_chunk.size(1)
        q_nv_lo, q_nv_hi = q_nv
        k_nv_lo, k_nv_hi = k_nv
        q_has_nv = q_nv_lo < q_nv_hi
        k_has_nv = k_nv_lo < k_nv_hi

        if q_has_nv and q_nv_lo == 0 and q_nv_hi == valid_q:
            return self._attend_bf16_lse(
                q_valid, k_chunk, v_chunk, use_rocm_v4=use_rocm_v4
            )

        if not q_has_nv:
            q_vid = q_valid
        elif q_nv_hi == valid_q:
            q_vid = q_valid[:, :q_nv_lo]
        elif q_nv_lo == 0:
            q_vid = q_valid[:, q_nv_hi:]
        else:
            q_vid = torch.cat((q_valid[:, :q_nv_lo], q_valid[:, q_nv_hi:]), dim=1)

        k_all_nv = k_has_nv and k_nv_lo == 0 and k_nv_hi == valid_k
        if k_all_nv:
            o_v, lse_v = self._attend_bf16_lse(
                q_vid, k_chunk, v_chunk, use_rocm_v4=use_rocm_v4
            )
        else:
            if not k_has_nv:
                k_vid, v_vid = k_chunk, v_chunk
            elif k_nv_hi == valid_k:
                k_vid, v_vid = k_chunk[:, :k_nv_lo], v_chunk[:, :k_nv_lo]
            elif k_nv_lo == 0:
                k_vid, v_vid = k_chunk[:, k_nv_hi:], v_chunk[:, k_nv_hi:]
            else:
                k_vid, v_vid = _get_cached_kv(
                    kv_cache,
                    ("ring_vid_cat", kv_tag, src),
                    k_chunk,
                    v_chunk,
                    k_nv_lo,
                    k_nv_hi,
                    build=lambda: (
                        torch.cat((k_chunk[:, :k_nv_lo], k_chunk[:, k_nv_hi:]), dim=1),
                        torch.cat((v_chunk[:, :k_nv_lo], v_chunk[:, k_nv_hi:]), dim=1),
                    ),
                )
            if (
                q_vid.size(1) >= 256
                and k_vid.size(1) >= 256
                and mha_v4_gqa_lse_supported(q_vid, k_vid, v_vid, fmt=fmt)
            ):
                prepared = _get_cached_kv(
                    kv_cache,
                    ("ring_dense_vid", kv_tag, src),
                    k_vid,
                    v_vid,
                    fmt,
                    build=lambda: mha_v4_prepare_kv(k_vid, v_vid, fmt=fmt),
                )
                o_v, lse_v, _ = mha_v4_forward_with_prepared_kv(
                    q_vid, prepared, scale, restore_k_mean=True
                )
            else:
                o_v, lse_v = self._attend_bf16_lse(
                    q_vid, k_vid, v_vid, use_rocm_v4=use_rocm_v4
                )

            if k_has_nv:
                o_vn, lse_vn = self._attend_bf16_lse(
                    q_vid,
                    k_chunk[:, k_nv_lo:k_nv_hi],
                    v_chunk[:, k_nv_lo:k_nv_hi],
                    use_rocm_v4=use_rocm_v4,
                )
                o_v, lse_v = merge_two_lse(o_v, lse_v, o_vn, lse_vn)

        if not q_has_nv:
            return o_v, lse_v

        o_n, lse_n = self._attend_bf16_lse(
            q_valid[:, q_nv_lo:q_nv_hi],
            k_chunk,
            v_chunk,
            use_rocm_v4=use_rocm_v4,
        )
        if q_nv_hi == valid_q:
            return torch.cat((o_v, o_n), dim=1), torch.cat((lse_v, lse_n), dim=2)
        if q_nv_lo == 0:
            return torch.cat((o_n, o_v), dim=1), torch.cat((lse_n, lse_v), dim=2)
        return (
            torch.cat((o_v[:, :q_nv_lo], o_n, o_v[:, q_nv_lo:]), dim=1),
            torch.cat((lse_v[:, :, :q_nv_lo], lse_n, lse_v[:, :, q_nv_lo:]), dim=2),
        )

    def _resolve_ring_attn_mode(
        self,
        q: torch.Tensor,
        *,
        valid: int,
        video_prefix_len: int,
        has_nonvideo: bool,
        nonvideo_span: tuple[int, int] | None,
    ) -> tuple[str, bool, bool, tuple[int, int] | None]:
        """Resolve Ring Attention format, ROCm v4 eligibility, and split-quant mode."""
        if (
            not self._warned_ring_sol
            and self.layer_idx == 0
            and (
                (not current_platform.is_rocm() and is_magi2_cuda_sol_selected())
                or (
                    current_platform.is_rocm()
                    and (
                        is_magi2_rocm_sol_selected()
                        or self._resolved_sol_attn_beta() is not None
                    )
                )
            )
        ):
            self._warned_ring_sol = True
            logger.warning(
                "MAGI-2 Sol-Attn is not supported with ring_degree=%d > 1; "
                "falling back to dense Ring Attention.",
                self.ring_size,
            )

        use_rocm_v4 = (
            q.is_cuda
            and current_platform.is_rocm()
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
            and (self.impl is None or type(self.impl).__name__ == "AITerImpl")
        )
        fmt = "bf16"
        if use_rocm_v4:
            fmt = self._effective_attn_format(
                video_prefix_len=video_prefix_len,
                valid=valid,
                has_nonvideo=has_nonvideo,
                nonvideo_span=nonvideo_span,
            )
            if fmt not in ("bf16", "bf16_v3", "mxfp8"):
                raise ValueError(
                    f"MAGI-2 Ring Attention (ring_degree={self.ring_size}) only supports "
                    f"attention formats ('bf16', 'bf16_v3', 'mxfp8'), got {fmt!r}."
                )
            if fmt == "bf16_v3":
                use_rocm_v4 = False
                fmt = "bf16"
        eff_nv_span = (
            nonvideo_span
            if nonvideo_span is not None
            else ((video_prefix_len, valid) if video_prefix_len > 0 else None)
        )
        use_split_quant = (
            use_rocm_v4
            and fmt == "mxfp8"
            and q.size(0) == 1
            and (
                not has_nonvideo
                or (
                    eff_nv_span is not None
                    and 0 <= eff_nv_span[0] < eff_nv_span[1] <= valid
                )
            )
        )
        return fmt, use_rocm_v4, use_split_quant, eff_nv_span

    def _attend_ring(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid: int,
        sink: torch.Tensor,
        *,
        video_prefix_len: int = 0,
        nonvideo_span: tuple[int, int] | None = None,
        kv_cache: dict | None = None,
        heads: slice | None = None,
        has_nonvideo: bool = False,
    ) -> torch.Tensor:
        """Overlapped Ring Attention across ``self.ring_group`` with exact
        online-softmax LSE merging and a single learned sink logit.

        Each rank exchanges its GQA KV chunk (``H_kv_local`` heads, 8x smaller
        than Q) with its ring neighbor while computing attention on the current
        chunk. Across shared-KV SDMA head groups (``heads is not None``), remote
        KV chunks received on group 0 are reused via ``kv_cache`` so groups
        ``1..G-1`` perform zero additional cross-node Ring P2P communication.
        """
        from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
            _a2a_staging_buffer,
        )

        ring_pg = self.ring_group
        ring_size = self.ring_size
        ring_rank = self.ring_rank
        s_ring = q.size(1)
        q_lo = ring_rank * s_ring
        valid_q = max(0, min(valid - q_lo, s_ring))
        q_valid = q[:, :valid_q]

        fmt, use_rocm_v4, use_split_quant, eff_nv_span = self._resolve_ring_attn_mode(
            q,
            valid=valid,
            video_prefix_len=video_prefix_len,
            has_nonvideo=has_nonvideo,
            nonvideo_span=nonvideo_span,
        )

        def _nv_local(lo_global: int, valid_len: int) -> tuple[int, int]:
            if eff_nv_span is None or valid_len <= 0:
                return (0, 0)
            a = max(0, eff_nv_span[0] - lo_global)
            b = min(valid_len, eff_nv_span[1] - lo_global)
            return (a, b) if a < b else (0, 0)

        q_nv = _nv_local(q_lo, valid_q)

        active_steps = [
            step
            for step in range(ring_size)
            if max(0, min(valid - ((ring_rank - step) % ring_size) * s_ring, s_ring))
            > 0
        ]
        last_active_step = active_steps[-1] if active_steps else -1

        gqa_ratio = self.num_heads // self.num_kv_heads
        kv0 = (0 if heads is None else heads.start) // gqa_ratio
        kvc = k.size(2)
        cache_remote = heads is not None and kv_cache is not None
        cache_key = ("ring_remote_kv", kv0, kvc)
        cached_remote: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = (
            kv_cache.get(cache_key) if cache_remote else None
        )

        acc_o: torch.Tensor | None = None
        acc_lse: torch.Tensor | None = None
        final_out: torch.Tensor | None = None

        def _accum(step: int, src: int, k_src: torch.Tensor, v_src: torch.Tensor):
            nonlocal acc_o, acc_lse, final_out
            if valid_q <= 0:
                return
            k_lo = src * s_ring
            valid_k = max(0, min(valid - k_lo, s_ring))
            if valid_k <= 0:
                return
            o_c, lse_c = self._attend_ring_chunk(
                q_valid,
                k_src[:, :valid_k],
                v_src[:, :valid_k],
                src=src,
                kv_tag=(kv0, kvc),
                q_nv=q_nv,
                k_nv=_nv_local(k_lo, valid_k),
                fmt=fmt,
                use_rocm_v4=use_rocm_v4,
                use_split_quant=use_split_quant,
                kv_cache=kv_cache,
            )
            if acc_o is None:
                acc_o, acc_lse = o_c, lse_c
            elif step == last_active_step:
                final_out = merge_two_lse(
                    acc_o,
                    acc_lse,
                    o_c,
                    lse_c,
                    sinks=sink,
                    total_seqlen=s_ring,
                    out_dtype=q_valid.dtype,
                )
            else:
                acc_o, acc_lse = merge_two_lse(
                    acc_o,
                    acc_lse,
                    o_c,
                    lse_c,
                    out_dtype=torch.float32,
                )

        if cached_remote is not None:
            for step in range(ring_size):
                src = (ring_rank - step) % ring_size
                k_src, v_src = (k, v) if src == ring_rank else cached_remote[src]
                _accum(step, src, k_src, v_src)
        else:
            next_global = dist.get_global_rank(ring_pg, (ring_rank + 1) % ring_size)
            prev_global = dist.get_global_rank(ring_pg, (ring_rank - 1) % ring_size)
            if k.is_cuda:
                kv_bufs = [
                    _a2a_staging_buffer(
                        f"magi2_ring_kv_{i}", (2, *k.shape), k.dtype, k.device
                    )
                    for i in range(2)
                ]
            else:
                kv_bufs = [
                    torch.empty((2, *k.shape), dtype=k.dtype, device=k.device)
                    for _ in range(2)
                ]
            torch.stack((k, v), out=kv_bufs[0])
            cur = 0
            remote_map: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = (
                {} if cache_remote else None
            )
            pending_ops = None
            for step in range(ring_size):
                nxt = 1 - cur
                if step < ring_size - 1:
                    if kv_bufs[cur].is_cuda:
                        pending_ops = dist.batch_isend_irecv(
                            [
                                dist.P2POp(
                                    dist.isend,
                                    kv_bufs[cur],
                                    next_global,
                                    group=ring_pg,
                                ),
                                dist.P2POp(
                                    dist.irecv,
                                    kv_bufs[nxt],
                                    prev_global,
                                    group=ring_pg,
                                ),
                            ]
                        )
                    elif ring_rank % 2 == 0:
                        pending_ops = [
                            dist.isend(kv_bufs[cur], dst=next_global, group=ring_pg),
                            dist.irecv(kv_bufs[nxt], src=prev_global, group=ring_pg),
                        ]
                    else:
                        pending_ops = [
                            dist.irecv(kv_bufs[nxt], src=prev_global, group=ring_pg),
                            dist.isend(kv_bufs[cur], dst=next_global, group=ring_pg),
                        ]

                src = (ring_rank - step) % ring_size
                if step == 0:
                    k_src, v_src = k, v
                elif remote_map is not None and src in remote_map:
                    k_src, v_src = remote_map[src]
                else:
                    k_src, v_src = kv_bufs[cur][0], kv_bufs[cur][1]
                _accum(step, src, k_src, v_src)

                if pending_ops is not None:
                    for op in pending_ops:
                        op.wait()
                    pending_ops = None
                    cur = nxt

                if step < ring_size - 1 and remote_map is not None:
                    next_src = (ring_rank - (step + 1)) % ring_size
                    if ring_size == 2:
                        remote_map[next_src] = (kv_bufs[cur][0], kv_bufs[cur][1])
                    else:
                        remote_map[next_src] = (
                            kv_bufs[cur][0].clone(),
                            kv_bufs[cur][1].clone(),
                        )
            if remote_map is not None and kv_cache is not None:
                kv_cache[cache_key] = remote_map

        if valid_q <= 0:
            return q.new_zeros(q.shape)
        if final_out is not None:
            return final_out
        if acc_o is None:
            return q.new_zeros(q.shape)
        return self._finish_with_sink(acc_o, acc_lse, q_valid, sink, s_ring)

    def _call_attend_group(
        self,
        q,
        k,
        v,
        valid,
        sink,
        video_prefix_len: int,
        heads: slice | None = None,
        kv_cache=None,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
        nonvideo_span: tuple[int, int] | None = None,
    ):
        if self._asym_kv_capture is not None:
            gqa_ratio = self.num_heads // self.num_kv_heads
            kv0 = (0 if heads is None else heads.start) // gqa_ratio
            self._asym_kv_capture(k, v, kv0, k.size(2))
        kwargs: dict = {}
        eff_fmt = self._effective_attn_format(
            video_prefix_len=video_prefix_len,
            valid=valid,
            has_nonvideo=has_nonvideo,
            nonvideo_span=nonvideo_span,
        )
        sol_active = self._effective_sol_attn_beta(eff_fmt) is not None
        rocm_sol_active = is_magi2_rocm_sol_selected()
        cuda_sol_active = is_magi2_cuda_sol_selected()
        if (
            has_nonvideo
            and request_allows("high")
            and (self._resolved_attn_format() == "mxfp8" or rocm_sol_active)
        ):
            kwargs["has_nonvideo"] = True
        if eff_fmt == "mxfp8" or rocm_sol_active or sol_active:
            if nonvideo_span is not None:
                kwargs["nonvideo_span"] = nonvideo_span
            elif video_prefix_len > 0:
                kwargs["video_prefix_len"] = video_prefix_len
        if kv_cache is not None and (
            sol_active or rocm_sol_active or eff_fmt not in ("bf16", "bf16_v3")
        ):
            kwargs["kv_cache"] = kv_cache
        if sol_active or rocm_sol_active or cuda_sol_active:
            if sol_modality_valid is not None:
                kwargs["sol_modality_valid"] = sol_modality_valid
            if sol_force_mask_cache is not None:
                kwargs["sol_force_mask_cache"] = sol_force_mask_cache
            if force_dense_video_ranges:
                kwargs["force_dense_video_ranges"] = force_dense_video_ranges
        if self.ring_size > 1:
            if rocm_sol_active and self._sol_stats is not None:
                self._sol_stats.record_dense("ring_unsupported")
            return self._attend_ring(
                q,
                k,
                v,
                valid,
                sink,
                video_prefix_len=video_prefix_len,
                nonvideo_span=nonvideo_span,
                kv_cache=kv_cache,
                heads=heads,
                has_nonvideo=has_nonvideo,
            )
        return self._attend_group(q, k, v, valid, sink, **kwargs)

    def _attend_nv_with_cached_video_kv(
        self,
        q_nv: torch.Tensor,
        k_vid: torch.Tensor,
        v_vid: torch.Tensor,
        k_nv: torch.Tensor,
        v_nv: torch.Tensor,
        sink: torch.Tensor,
    ) -> torch.Tensor:
        """Exact BF16 cross-attention for non-video queries against cached video KV + fresh non-video KV.

        Computes the two KV partitions separately and merges them via exact FP32
        online-softmax LSE + sink rescaling so zero full-video KV concatenation
        is ever allocated or copied.
        """
        scale = self.dim**-0.5
        if (
            q_nv.is_cuda
            and current_platform.is_rocm()
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
            and (self.impl is None or type(self.impl).__name__ == "AITerImpl")
        ):
            from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
                mha_v4_forward_with_lse,
                mha_v4_gqa_lse_supported,
            )

            if mha_v4_gqa_lse_supported(
                q_nv, k_vid, v_vid, fmt="bf16"
            ) and mha_v4_gqa_lse_supported(q_nv, k_nv, v_nv, fmt="bf16"):
                o_v, lse_v = mha_v4_forward_with_lse(
                    q_nv, k_vid, v_vid, scale, fmt="bf16"
                )
                o_n, lse_n = mha_v4_forward_with_lse(
                    q_nv, k_nv, v_nv, scale, fmt="bf16"
                )
                return _merge_two_lse_with_sink(o_v, lse_v, o_n, lse_n, sink)

        if q_nv.is_cuda:
            self._ensure_impl(q_nv.dtype, q_nv.size(2), k_vid.size(2))
            if isinstance(self.impl, FlashAttentionImpl) and request_allows("lossless"):
                num_splits = _auto_split_kv_num_splits(q_nv, k_vid)
                o_v, lse_v = self.impl.forward(
                    q_nv,
                    k_vid,
                    v_vid,
                    return_softmax_lse=True,
                    num_splits=num_splits,
                )
            else:
                o_v, lse_v = self.impl.forward(
                    q_nv, k_vid, v_vid, return_softmax_lse=True
                )
            o_n, lse_n = self.impl.forward(q_nv, k_nv, v_nv, return_softmax_lse=True)
            return _merge_two_lse_with_sink(o_v, lse_v, o_n, lse_n, sink)

        # Portable CPU exact FP32 attention with sink (for CPU unit tests).
        k_all = torch.cat((k_vid, k_nv), dim=1)
        v_all = torch.cat((v_vid, v_nv), dim=1)
        gqa = q_nv.size(2) // k_all.size(2)
        qf = q_nv[0].float().transpose(0, 1)  # [H, S_q, D]
        kf = k_all[0].float().repeat_interleave(gqa, dim=1).transpose(0, 1)
        vf = v_all[0].float().repeat_interleave(gqa, dim=1).transpose(0, 1)
        logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # [H, S_q, S_kv]
        lse = torch.logsumexp(logits, dim=-1)  # [H, S_q]
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(attn, vf)  # [H, S_q, D]
        s_scale = torch.sigmoid(lse - sink.float().view(-1, 1)).unsqueeze(-1)
        return (out * s_scale).transpose(0, 1).to(q_nv.dtype).unsqueeze(0)

    def forward_nonvideo_cached_kv(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        rope,
        perm,
        inv_perm,
        k_vid: torch.Tensor,
        v_vid: torch.Tensor,
        group=None,
    ) -> torch.Tensor:
        """Run exact non-video attention on replicated ``x`` (``[N_nv, C]``)
        using this rank's cached post-RoPE video KV shard ``(k_vid, v_vid)``."""
        x = _pre_norm(self.pre_norm, x, ids)
        tokens = x.size(0)
        qkv = self.linear_qkv(x, ids)
        q_raw, k_raw, v_raw = qkv.split(self.widths, dim=-1)
        h_q_local = self.num_heads // self.size
        h_kv_local = self.num_kv_heads // self.size
        if self._qkv_q_grouped:
            sub_h = h_q_local // 4
            q_local = (
                q_raw.view(tokens, 4, self.size, sub_h, self.dim)[:, :, self.rank]
                .flip(1)
                .reshape(tokens, h_q_local, self.dim)
            )
        else:
            q_local = q_raw.view(tokens, self.num_heads, self.dim)[
                :, self.rank * h_q_local : (self.rank + 1) * h_q_local
            ]
        k_local = k_raw.view(tokens, self.num_kv_heads, self.dim)[
            :, self.rank * h_kv_local : (self.rank + 1) * h_kv_local
        ]
        v_local = v_raw.view(tokens, self.num_kv_heads, self.dim)[
            :, self.rank * h_kv_local : (self.rank + 1) * h_kv_local
        ]
        q_local = apply_partial_rope(
            self.q_norm(q_local, ids, out_dtype=torch.float32)[inv_perm],
            *rope,
            out_dtype=torch.bfloat16,
        ).unsqueeze(0)
        k_local = apply_partial_rope(
            self.k_norm(k_local, ids, out_dtype=torch.float32)[inv_perm],
            *rope,
            out_dtype=torch.bfloat16,
        ).unsqueeze(0)
        v_local = v_local[inv_perm].unsqueeze(0)
        sink = self.sinks.chunk(self.size)[self.rank]
        out_local = self._attend_nv_with_cached_video_kv(
            q_local, k_vid, v_vid, k_local, v_local, sink
        )[0]
        if self.size > 1:
            gathered = out_local.new_empty((self.size * tokens, h_q_local, self.dim))
            dist.all_gather_into_tensor(gathered, out_local.contiguous(), group=group)
            out_full = (
                gathered.view(self.size, tokens, h_q_local, self.dim)
                .transpose(0, 1)
                .reshape(tokens, self.num_heads, self.dim)
            )
        else:
            out_full = out_local
        gate = self._eval_gate(x, ids, apply_sigmoid=True)
        gated = (out_full[perm].float() * gate.unsqueeze(-1)).bfloat16().flatten(1)
        return self._project_output(gated, ids)

    def _attend(
        self,
        q,
        k,
        v,
        valid,
        *,
        video_prefix_len: int = 0,
        nonvideo_span: tuple[int, int] | None = None,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
    ):
        sink = self.sinks.chunk(self.size)[self.rank]
        return self._call_attend_group(
            q,
            k,
            v,
            valid,
            sink,
            video_prefix_len,
            sol_modality_valid=sol_modality_valid,
            sol_force_mask_cache=sol_force_mask_cache,
            force_dense_video_ranges=force_dense_video_ranges,
            has_nonvideo=has_nonvideo,
            nonvideo_span=nonvideo_span,
        )

    def _ring_all_agree(self, ok: bool, device: torch.device) -> bool:
        vote = torch.tensor([int(ok)], dtype=torch.int32, device=device)
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.ring_group)
        return bool(vote.item())

    def _ring_sdma_agreement(self, sdma) -> _RingSdmaAgreement:
        state = sdma._ring_agreements.get(self.ring_group)
        if state is None:
            state = _RingSdmaAgreement()
            sdma._ring_agreements[self.ring_group] = state
        return state

    @staticmethod
    def _sdma_layout(plan, dtype: torch.dtype):
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            _AttentionLayout,
        )

        esz = torch.empty((), dtype=dtype).element_size()
        return _AttentionLayout(plan, esz, plan.kv_exchange_groups())

    @staticmethod
    def _prepare_sdma_buffers(layout, device: torch.device) -> bool:
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        if SDMA_A2A.failed:
            return False
        return SDMA_A2A._ensure_send_scratch(
            layout.send_bytes, device
        ) and SDMA_A2A._reserve(layout.recv_bytes)

    def _agree_ring_sdma_attempt(
        self,
        *,
        plan,
        dtype: torch.dtype,
        device: torch.device,
        check,
        extra_ok: bool | None = None,
        buffers_ready: bool = False,
    ) -> tuple[bool, bool]:
        """Agree across the Ring on whether an SDMA attempt can run and whether
        its first-sight check is already verified on every node.

        Returns ``(should_run, was_decided)``. Reuses agreed buffer and
        verification state across layers/steps with zero Ring collectives until
        buffers are released/grown or an unagreed check appears.
        """
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        ring_state = self._ring_sdma_agreement(SDMA_A2A)
        if check is not None and check in ring_state.mismatched:
            return False, True

        layout = (
            None if buffers_ready or plan is None else self._sdma_layout(plan, dtype)
        )
        bufs_covered = buffers_ready or (
            layout is not None
            and ring_state.buffers_cover(
                SDMA_A2A, layout.send_bytes, layout.recv_bytes, device
            )
        )
        # Skip the Ring vote only when every condition is already Ring-agreed
        # (never gate skipping a collective on an unagreed local extra_ok).
        if (
            extra_ok is None
            and bufs_covered
            and not SDMA_A2A.failed
            and plan is not None
            and (
                check is None
                or (check in ring_state.verified and check in SDMA_A2A.verified)
            )
        ):
            return True, True

        buf_ok = (
            plan is not None and not SDMA_A2A.failed
            if bufs_covered
            else (layout is not None and self._prepare_sdma_buffers(layout, device))
        )
        check_ok = check is None or check not in SDMA_A2A.mismatched
        eligible = (True if extra_ok is None else extra_ok) and buf_ok and check_ok
        verified = check is None or check in SDMA_A2A.verified
        vote = torch.tensor(
            [int(eligible), int(verified), int(check_ok)],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.ring_group)
        all_eligible, all_verified, all_check_ok = (bool(v) for v in vote.tolist())
        if check is not None and not all_check_ok:
            ring_state.mark_mismatched(SDMA_A2A, check)
        if not all_eligible:
            if not bufs_covered:
                ring_state.clear_buffers()
            return False, True
        if not bufs_covered and layout is not None:
            ring_state.record_buffers(
                SDMA_A2A, layout.send_bytes, layout.recv_bytes, device
            )
        if check is not None:
            if all_verified:
                ring_state.verified.add(check)
            else:
                SDMA_A2A.verified.discard(check)
                ring_state.verified.discard(check)
        return True, all_verified

    def _sync_ring_sdma_check(self, check, device: torch.device) -> None:
        if check is None:
            return
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        ring_state = self._ring_sdma_agreement(SDMA_A2A)
        if self._ring_all_agree(check in SDMA_A2A.verified, device):
            ring_state.verified.add(check)
        else:
            ring_state.mark_mismatched(SDMA_A2A, check)

    def _can_sdma_pipeline(
        self, x: torch.Tensor, tokens: int, *, dtype: torch.dtype | None = None
    ) -> bool:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            is_in_breakable_cuda_graph,
        )

        if not (
            self.size > 1
            and current_platform.is_rocm()
            and x.is_cuda
            and not torch.compiler.is_compiling()
            and not is_in_breakable_cuda_graph()
            and not torch.cuda.is_current_stream_capturing()
        ):
            return False
        from sglang.multimodal_gen import envs

        groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
        local_enabled = (
            groups not in (0, 1) and envs.SGLANG_DIFFUSION_SDMA_A2A is not False
        )
        seq_ok = not (groups < 0 and self.size * tokens < 4096)
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
            sdma_a2a_ready,
        )
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_sp_group,
        )

        if self.ring_size == 1:
            if not (local_enabled and seq_ok):
                return False
            return sdma_a2a_ready(get_sp_group().ulysses_group, opt_in=True)

        ring_state = self._ring_sdma_agreement(SDMA_A2A)
        if ring_state.all_failed:
            return False
        if ring_state.agreed_groups is not None and not seq_ok:
            return False

        ready = (
            sdma_a2a_ready(get_sp_group().ulysses_group, opt_in=True)
            if local_enabled and seq_ok
            else False
        )
        req_dtype = x.dtype if dtype is None else dtype
        plan = self._sdma_pipeline_plan(tokens) if ready else None
        layout = self._sdma_layout(plan, req_dtype) if plan is not None else None
        if (
            ring_state.agreed_groups is not None
            and layout is not None
            and ring_state.buffers_cover(
                SDMA_A2A, layout.send_bytes, layout.recv_bytes, x.device
            )
        ):
            return True

        buf_ok = (
            ready
            and layout is not None
            and self._prepare_sdma_buffers(layout, x.device)
        )
        local_alive = local_enabled and not SDMA_A2A.failed and (not seq_ok or ready)
        groups_key = -1 if groups < 0 else min(int(groups), 1 << 20)
        vote = torch.tensor(
            [int(local_alive), int(buf_ok), groups_key, -groups_key],
            dtype=torch.int32,
            device=x.device,
        )
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.ring_group)
        all_alive_v, all_ready_v, min_g, min_neg_g = vote.tolist()
        all_alive = bool(all_alive_v) and min_g == -min_neg_g
        all_ready = bool(all_ready_v)
        if not all_alive:
            # Keep SDMA_A2A.failed local so a healthy node's intra-node MoE
            # exchanges stay on SDMA when a remote Ring peer opts out or fails.
            ring_state.all_failed = True
            ring_state.clear_buffers()
            return False
        ring_state.agreed_groups = min_g
        if all_ready:
            assert layout is not None
            ring_state.record_buffers(
                SDMA_A2A, layout.send_bytes, layout.recv_bytes, x.device
            )
            return True
        ring_state.clear_buffers()
        return False

    def _sdma_pipeline_plan(self, tokens: int):
        from sglang.multimodal_gen import envs
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        return SDMA_A2A.resolve_fused_gqa_plan(
            s_local=tokens,
            heads=(self.num_heads, self.num_kv_heads, self.num_kv_heads),
            head_dim=self.dim,
            groups=envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS,
        )

    def _packed_rccl_exchange(
        self,
        q,
        k,
        v,
        valid,
        *,
        plan=None,
        video_prefix_len: int = 0,
        nonvideo_span: tuple[int, int] | None = None,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
    ) -> torch.Tensor:
        from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
            _a2a_staging_buffer,
            _usp_all_to_all_single,
        )

        tokens = q.size(1)
        h_q_local = self.num_heads // self.size
        h_kv_local = self.num_kv_heads // self.size
        pack_heads = h_q_local + 2 * h_kv_local
        send_buf = _a2a_staging_buffer(
            "usp_packed_qkv_src",
            (self.size, tokens, pack_heads, self.dim),
            q.dtype,
            q.device,
        )
        send_buf[:, :, :h_q_local, :] = (
            q[0].view(tokens, self.size, h_q_local, self.dim).permute(1, 0, 2, 3)
        )
        send_buf[:, :, h_q_local : h_q_local + h_kv_local, :] = (
            k[0].view(tokens, self.size, h_kv_local, self.dim).permute(1, 0, 2, 3)
        )
        send_buf[:, :, h_q_local + h_kv_local :, :] = (
            v[0].view(tokens, self.size, h_kv_local, self.dim).permute(1, 0, 2, 3)
        )
        recv = _usp_all_to_all_single(send_buf, role="usp_packed_qkv_recv")
        recv = recv.view(1, self.size * tokens, pack_heads, self.dim)
        q_all = recv[:, :, :h_q_local, :]
        k_all = recv[:, :, h_q_local : h_q_local + h_kv_local, :]
        v_all = recv[:, :, h_q_local + h_kv_local :, :]
        if plan is None:
            out = self._attend(
                q_all,
                k_all,
                v_all,
                valid,
                video_prefix_len=video_prefix_len,
                nonvideo_span=nonvideo_span,
                sol_modality_valid=sol_modality_valid,
                sol_force_mask_cache=sol_force_mask_cache,
                force_dense_video_ranges=force_dense_video_ranges,
                has_nonvideo=has_nonvideo,
            )
        else:
            # Attend with the same head groups as the SDMA pipeline so wave-aware
            # MHA v4 tail splitting makes the identical split choice on both paths
            # and `_first_sight` keeps strict 0-ULP transport verification.
            local_sinks = self.sinks.chunk(self.size)[self.rank]
            kv_spans = plan.kv_exchange_groups()
            kv_cache: dict = {}
            parts = []
            for g in range(plan.groups):
                h0 = plan.group_head_offset(0, g)
                gh = plan.group_heads(0, g)
                kv0, kvc, _ = kv_spans[plan.group_kv_slot(g)]
                parts.append(
                    self._call_attend_group(
                        q_all[:, :, h0 : h0 + gh, :],
                        k_all[:, :, kv0 : kv0 + kvc, :],
                        v_all[:, :, kv0 : kv0 + kvc, :],
                        valid,
                        local_sinks[h0 : h0 + gh],
                        video_prefix_len,
                        heads=slice(h0, h0 + gh) if gh < local_sinks.numel() else None,
                        kv_cache=kv_cache,
                        sol_modality_valid=sol_modality_valid,
                        sol_force_mask_cache=sol_force_mask_cache,
                        force_dense_video_ranges=force_dense_video_ranges,
                        has_nonvideo=has_nonvideo,
                        nonvideo_span=nonvideo_span,
                    )
                )
            out = torch.cat(parts, dim=2)
        return _usp_all_to_all_single(
            out.view(self.size, tokens, h_q_local, self.dim),
            role="usp_output",
        )

    def _sdma_attention_settings(
        self, valid, video_prefix_len, has_nonvideo, nonvideo_span
    ):
        attn_fmt = (
            self._effective_attn_format(
                video_prefix_len=video_prefix_len,
                valid=valid,
                has_nonvideo=has_nonvideo,
                nonvideo_span=nonvideo_span,
            )
            if request_allows("lossless")
            else "bf16_v3"
        )
        if is_magi2_rocm_sol_selected() and self.ring_size == 1:
            plan = resolve_magi2_rocm_sol_plan(
                layer_idx=self.layer_idx, valid=valid, stats=None
            )
            sol_sig = (plan[0], plan[1], plan[2]) if plan is not None else None
        else:
            sol_sig = self._effective_sol_attn_beta(attn_fmt)
        nv_sig = (
            (nonvideo_span if nonvideo_span is not None else video_prefix_len)
            if (attn_fmt == "mxfp8" or sol_sig is not None)
            else 0
        )
        skip_exact_check = attn_fmt == "mxfp8" and (self.num_kv_heads // self.size) > 1
        return attn_fmt, sol_sig, nv_sig, skip_exact_check

    def _make_sdma_attend_group(self, valid, video_prefix_len, **attn_kwargs):
        # Each pipeline attempt, including retries with a different QKV layout,
        # needs its own head cursor and prepared KV cache.
        local_sinks = self.sinks.chunk(self.size)[self.rank]
        head_cursor = [0]
        kv_cache: dict = {}

        def attend_group(q_g, k_g, v_g):
            gh = q_g.size(2)
            h0 = head_cursor[0]
            head_cursor[0] = (h0 + gh) % local_sinks.numel()
            return self._call_attend_group(
                q_g,
                k_g,
                v_g,
                valid,
                local_sinks[h0 : h0 + gh],
                video_prefix_len,
                heads=slice(h0, h0 + gh) if gh < local_sinks.numel() else None,
                kv_cache=kv_cache,
                **attn_kwargs,
            )

        return attend_group

    def _try_sdma_pipeline(
        self,
        q,
        k,
        v,
        valid,
        sequential,
        *,
        beside_first=None,
        video_prefix_len: int = 0,
        nonvideo_span: tuple[int, int] | None = None,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
    ):
        from sglang.multimodal_gen import envs
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
        attend_group = self._make_sdma_attend_group(
            valid,
            video_prefix_len,
            sol_modality_valid=sol_modality_valid,
            sol_force_mask_cache=sol_force_mask_cache,
            force_dense_video_ranges=force_dense_video_ranges,
            has_nonvideo=has_nonvideo,
            nonvideo_span=nonvideo_span,
        )
        attn_fmt, sol_beta, nv_sig, skip_exact_check = self._sdma_attention_settings(
            valid, video_prefix_len, has_nonvideo, nonvideo_span
        )
        signature = (
            "magi2_base_sink",
            valid,
            request_allows("lossless"),
            attn_fmt,
            sol_beta,
            sol_modality_valid is not None,
            bool(force_dense_video_ranges),
            nv_sig,
            self.ring_size,
        )
        ring_check = None
        was_decided = True
        if self.ring_size > 1:
            plan = self._sdma_pipeline_plan(q.size(1))
            ring_check = (
                None
                if skip_exact_check or plan is None
                else (("sdma_pipeline", plan, q.dtype), signature)
            )
            stride_ok = all(
                t.stride(-1) == 1 and t.stride(-2) == self.dim for t in (q, k, v)
            )
            should_run, was_decided = self._agree_ring_sdma_attempt(
                plan=plan,
                dtype=q.dtype,
                device=q.device,
                check=ring_check,
                extra_ok=stride_ok,
            )
            if not should_run:
                return None
        out = SDMA_A2A.pipelined_attention(
            q,
            k,
            v,
            attend_group,
            groups,
            sequential=None if skip_exact_check else sequential,
            signature=signature,
            beside_first=beside_first,
        )
        if self.ring_size > 1 and not was_decided and out is not None:
            self._sync_ring_sdma_check(ring_check, q.device)
        return out

    def _linear_qkv_col_slice(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        start: int,
        width: int,
        *,
        prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Zero-copy contiguous column-slice projection of BF16 or FP8 QKV."""
        lin = self.linear_qkv
        if prequant is not None:
            x_q, x_s = prequant
            return lin.forward_prequant_fp8_col_slice(
                x_q,
                x_s,
                start,
                width,
                ids,
                out_dtype=x.dtype,
                x_bf16=x,
            )
        if lin.num_modality == 1:
            return F.linear(x, lin.weight.narrow(0, start, width))
        weight = lin.weight.view(lin.num_modality, lin.out_features, lin.in_features)
        runs = modality_runs(ids)
        if len(runs) == 1:
            return F.linear(x, weight[runs[0][2]].narrow(0, start, width))
        out = x.new_empty(x.shape[:-1] + (width,))
        for r_start, count, modality in runs:
            out[r_start : r_start + count] = F.linear(
                x.narrow(0, r_start, count),
                weight[modality].narrow(0, start, width),
            )
        return out

    def _try_fused_sdma_gqa(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        rope,
        valid: int,
        perm,
        inv_perm,
        *,
        ordered: bool,
        video_prefix_len: int = 0,
        nonvideo_span: tuple[int, int] | None = None,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        global_unsorted: bool | None = None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
    ) -> torch.Tensor | None:
        """Zero-copy KV-first SDMA Ulysses GQA pipeline with direct-to/from-SDMA
        Triton kernels and ``linear_g`` hidden behind ``Q_g0`` + ``O_{G-1}`` SDMA."""
        if (
            ordered
            or self.size <= 1
            or self.num_heads % self.size != 0
            or self.num_kv_heads % self.size != 0
            or has_active_lora_delta(self.linear_qkv)
        ):
            return None
        tokens = x.size(0)
        if tokens == 0:
            return None

        from sglang.kernels.ops.diffusion import magi2_qkv_norm_rope_perm
        from sglang.kernels.ops.diffusion.rope.magi2_qkv_norm_rope_triton import (
            magi2_kv_norm_rope_to_sdma,
            magi2_kv_q0_norm_rope_to_sdma,
            magi2_q_group_grouped_norm_rope_to_sdma,
            magi2_q_group_norm_rope_to_sdma,
            magi2_q_groups_grouped_norm_rope_to_sdma,
            magi2_q_groups_norm_rope_to_sdma,
        )
        from sglang.kernels.ops.diffusion.rope.magi2_unmerge_gate_triton import (
            magi2_unmerge_perm_head_gate_fast,
            magi2_unmerge_perm_head_gate_from_sdma,
            magi2_unmerge_perm_head_gate_from_sdma_fp8,
        )
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
        plan = SDMA_A2A.resolve_fused_gqa_plan(
            s_local=tokens,
            heads=(self.num_heads, self.num_kv_heads, self.num_kv_heads),
            head_dim=self.dim,
            groups=groups,
        )
        if plan is None:
            return None
        attn_fmt, sol_beta, nv_sig, skip_exact_check = self._sdma_attention_settings(
            valid, video_prefix_len, has_nonvideo, nonvideo_span
        )
        sig_unsorted = (
            global_unsorted
            if global_unsorted is not None
            else (inv_perm is not None or perm is not None)
        )
        q_width, k_width, v_width = self.widths
        kv_width = k_width + v_width
        mod_ids = ids if self.q_norm.num_modality > 1 else None
        num_mod = self.q_norm.num_modality
        q_eps = self.q_norm.eps
        k_eps = self.k_norm.eps
        qw = self.q_norm.weight
        kw = self.k_norm.weight
        cos, sin = rope

        is_fp8_qkv = self.linear_qkv._can_run_fp8(x)
        has_w8a16_bypass = bool(self.linear_qkv._w8a16_bypass_modalities)
        can_split_qkv = x.dtype == torch.bfloat16 and (
            is_fp8_qkv
            or (
                self.linear_qkv.num_modality == 1
                and self.linear_qkv.weight.dtype == torch.bfloat16
                and self.linear_qkv.weight.numel() > 0
            )
        )
        can_kv_q0_split = (
            can_split_qkv
            and current_platform.is_rocm()
            and request_allows("lossless")
            and self._can_group_major_qkv()
            and plan.is_uniform
            and plan.groups in (2, 4)
        )

        def _sequential_from_qkv(qkv_ref: torch.Tensor) -> torch.Tensor:
            q_ref, k_ref, v_ref = magi2_qkv_norm_rope_perm(
                qkv_ref,
                qw,
                kw,
                cos,
                sin,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.dim,
                modality_ids=mod_ids,
                inv_perm=inv_perm,
                num_modality=num_mod,
                q_eps=q_eps,
                k_eps=k_eps,
                pack_ulysses_world_size=1,
                cuda_order=False,
            )
            del qkv_ref
            with uncached_a2a_staging():
                recv_ref = self._packed_rccl_exchange(
                    q_ref,
                    k_ref,
                    v_ref,
                    valid,
                    plan=plan,
                    video_prefix_len=video_prefix_len,
                    nonvideo_span=nonvideo_span,
                    sol_modality_valid=sol_modality_valid,
                    sol_force_mask_cache=sol_force_mask_cache,
                    force_dense_video_ranges=force_dense_video_ranges,
                    has_nonvideo=has_nonvideo,
                )
            gate_ref = self._eval_gate(x, ids, apply_sigmoid=True)
            return magi2_unmerge_perm_head_gate_fast(recv_ref, gate_ref, perm)

        def sequential_gated() -> torch.Tensor:
            self._set_qkv_q_grouped(False)
            return _sequential_from_qkv(self.linear_qkv(x, ids))

        def _run_fused(signature, x_f32_box, *, sequential, **callbacks):
            gate_box: list[torch.Tensor | None] = [None]
            attend_group = self._make_sdma_attend_group(
                valid,
                video_prefix_len,
                sol_modality_valid=sol_modality_valid,
                sol_force_mask_cache=sol_force_mask_cache,
                force_dense_video_ranges=force_dense_video_ranges,
                has_nonvideo=has_nonvideo,
                nonvideo_span=nonvideo_span,
            )

            def beside_last_out():
                x_f32 = x_f32_box[0]
                x_f32_box[0] = None
                gate_box[0] = (
                    self._eval_gate(x, ids, apply_sigmoid=True)
                    if x_f32 is None
                    else self.linear_g(x_f32, ids).sigmoid()
                )

            verification_key = (("sdma_fused_gqa", plan, x.dtype), signature)
            unmerge = magi2_unmerge_perm_head_gate_from_sdma
            if (
                self.linear_proj._can_run_fp8(x)
                and not has_active_lora_delta(self.linear_proj)
                and not self.linear_proj._w_bf16_modalities
                and not self.linear_proj._w8a16_bypass_modalities
                and (skip_exact_check or verification_key in SDMA_A2A.verified)
            ):
                unmerge = magi2_unmerge_perm_head_gate_from_sdma_fp8

            def consume_out(recv_groups, own_groups, local_rank):
                gate = gate_box[0]
                if gate is None:
                    gate = self._eval_gate(x, ids, apply_sigmoid=True)
                return unmerge(
                    recv_groups,
                    gate,
                    perm,
                    own_groups=own_groups,
                    local_rank=local_rank,
                )

            ring_check = None
            was_decided = True
            if self.ring_size > 1:
                ring_check = None if skip_exact_check else verification_key
                should_run, was_decided = self._agree_ring_sdma_attempt(
                    plan=plan,
                    dtype=x.dtype,
                    device=x.device,
                    check=ring_check,
                    buffers_ready=True,
                )
                if not should_run:
                    return None

            out = SDMA_A2A.fused_gqa_attention(
                s_local=tokens,
                heads=(self.num_heads, self.num_kv_heads, self.num_kv_heads),
                head_dim=self.dim,
                dtype=x.dtype,
                device=x.device,
                groups=groups,
                attend=lambda g, q, k, v: attend_group(q, k, v),
                consume_out=consume_out,
                beside_last_out=beside_last_out,
                sequential=None if skip_exact_check else sequential,
                signature=signature,
                **callbacks,
            )
            if self.ring_size > 1 and not was_decided and out is not None:
                self._sync_ring_sdma_check(ring_check, x.device)
            return out

        signature_fields = (
            valid,
            request_allows("lossless"),
            attn_fmt,
            self.linear_qkv.num_modality,
            sig_unsorted,
            sig_unsorted,
            is_fp8_qkv,
            has_w8a16_bypass,
            nv_sig,
            sol_beta,
            sol_modality_valid is not None,
            bool(force_dense_video_ranges),
            self.ring_size,
        )

        # Projection and transfer callbacks share the same buffers across
        # layouts. Each retry starts with fresh tensors and a distinct signature.
        rope_args = dict(
            world_size=self.size,
            local_rank=self.rank,
            head_dim=self.dim,
            modality_ids=mod_ids,
            inv_perm=inv_perm,
            num_modality=num_mod,
            cuda_order=False,
        )
        kv_args = dict(**rope_args, num_kv_heads=self.num_kv_heads, k_eps=k_eps)

        def _run_once(split_qkv: bool, *, grouped: bool = False):
            three_slice = grouped and plan.groups == 2
            fused_q0 = grouped and not three_slice
            if grouped:
                sub_h = self.num_heads // self.size // 4
                n_sub_g0 = plan.group_heads(0, 0) // sub_h
                q0_width = n_sub_g0 * (q_width // 4)
                q_args = dict(**rope_args, sub_heads=sub_h)
                fill_rest = magi2_q_groups_grouped_norm_rope_to_sdma
            else:
                self._set_qkv_q_grouped(False)
                q0_width = 0
                q_args = dict(**rope_args, num_heads=self.num_heads)
                fill_rest = magi2_q_groups_norm_rope_to_sdma
            q_args.update(q_eps=q_eps, q_col_offset=0)
            q_rest_width = q_width - q0_width
            x_f32_box = [None]
            x_pq = kv = q = None
            used_fused_q_rest = False

            def project(start, width):
                nonlocal x_pq
                if is_fp8_qkv and x_pq is None:
                    x_pq = quantize_activation_fp8(x)
                return self._linear_qkv_col_slice(x, ids, start, width, prequant=x_pq)

            def sequential_fp8():
                # Match sliced hipBLASLt GEMM shapes exactly. A monolithic
                # projection can differ by 1 ULP even when transport is exact.
                self._set_qkv_q_grouped(grouped)
                pq = quantize_activation_fp8(x)

                def ref(start, width):
                    return self._linear_qkv_col_slice(x, ids, start, width, prequant=pq)

                if fused_q0:
                    kv_q0 = ref(q_rest_width, q0_width + kv_width)
                    q0, kv_ref = kv_q0[:, :q0_width], kv_q0[:, q0_width:]
                else:
                    kv_ref = ref(q_width, kv_width)
                    if grouped:
                        q0 = ref(q_rest_width, q0_width)
                q_ref = ref(0, q_rest_width)
                if grouped:
                    q_ref = (
                        torch.cat((q_ref, q0), dim=-1)
                        .view(tokens, 4, self.size, sub_h, self.dim)
                        .flip(1)
                        .permute(0, 2, 1, 3, 4)
                        .reshape(tokens, q_width)
                    )
                return _sequential_from_qkv(
                    torch.cat((q_ref, kv_ref), dim=-1).contiguous()
                )

            def fill_kv_q0(kv_specs, h0_0, gh0_arg, q0_send, own_q0):
                nonlocal kv
                self._set_qkv_q_grouped(True)
                kv = project(q_rest_width, q0_width + kv_width)
                magi2_kv_q0_norm_rope_to_sdma(
                    kv,
                    qw,
                    kw,
                    cos,
                    sin,
                    q0_send,
                    own_q0,
                    [spec[1:] for spec in kv_specs],
                    sub_heads=sub_h,
                    n_sub_g0=n_sub_g0,
                    q_eps=q_eps,
                    **kv_args,
                )

            def fill_kv(kv_idx, kv0, kvc, k_send, v_send, own_k, own_v):
                nonlocal kv
                if kv_idx == 0:
                    if grouped:
                        self._set_qkv_q_grouped(True)
                    kv = (
                        project(q_width, kv_width)
                        if split_qkv
                        else self.linear_qkv(x, ids)
                    )
                k_col = 0 if split_qkv else q_width
                magi2_kv_norm_rope_to_sdma(
                    kv,
                    kw,
                    cos,
                    sin,
                    k_send,
                    v_send,
                    own_k,
                    own_v,
                    kv_head_offset=kv0,
                    kv_head_count=kvc,
                    k_col_offset=k_col,
                    v_col_offset=k_col + k_width,
                    **kv_args,
                )

            def produce_q0():
                nonlocal kv, q
                kv = None
                q = project(q_rest_width, q0_width)

            def produce_q():
                nonlocal kv, q, x_pq
                # Release KV / Q0 before allocating the remaining projection.
                kv = q = None
                q = project(0, q_rest_width)
                x_pq = None

            def fill_q_group(g, h0, gh, q_send, own_q):
                if grouped:
                    magi2_q_group_grouped_norm_rope_to_sdma(
                        q, qw, cos, sin, q_send, own_q, n_sub=gh // sub_h, **q_args
                    )
                else:
                    magi2_q_group_norm_rope_to_sdma(
                        q if split_qkv else kv,
                        qw,
                        cos,
                        sin,
                        q_send,
                        own_q,
                        q_head_offset=h0,
                        q_head_count=gh,
                        **q_args,
                    )

            def fill_q_rest(rest_specs):
                nonlocal used_fused_q_rest
                used_fused_q_rest = True
                fill_rest(q if split_qkv else kv, qw, cos, sin, rest_specs, **q_args)

            def beside_first_q():
                nonlocal kv, q
                kv = q = None
                # Fused Q_rest fills the transfer window. Defer the gate cast
                # until the final output transfer in that case.
                if not used_fused_q_rest and not self.linear_g._can_run_bf16x3(x):
                    x_f32_box[0] = x.float()

            sequential = (
                sequential_fp8 if split_qkv and is_fp8_qkv else sequential_gated
            )
            if grouped:
                layout = (
                    "magi2_base_fused_gqa_kv_q0_3slice"
                    if three_slice
                    else "magi2_base_fused_gqa_kv_q0_split"
                )
            else:
                layout = (
                    "magi2_base_fused_gqa_split"
                    if split_qkv
                    else "magi2_base_fused_gqa_full"
                )
            signature = (layout, *signature_fields)
            return _run_fused(
                signature,
                x_f32_box,
                fill_kv=None if fused_q0 else fill_kv,
                produce_q=(
                    produce_q0
                    if three_slice
                    else (produce_q if split_qkv and not grouped else None)
                ),
                fill_kv_q0=fill_kv_q0 if fused_q0 else None,
                produce_q_rest=produce_q if grouped else None,
                post_rest_after_g0_wait=grouped,
                fill_q_group=fill_q_group,
                fill_q_rest=fill_q_rest,
                beside_first_q=beside_first_q,
                sequential=sequential,
            )

        if can_kv_q0_split:
            # For G=2 (Q_g0 == Q_g1 == 4096 cols, KV == 2048 cols), 3-slice
            # KV -> Q_g0 -> Q_g1 hides KV behind Q_g0 GEMM and Q_g0 behind Q_g1
            # GEMM (posting KV+Q_g0 together as 6 heads exceeds Q_g1's 4096-col
            # window). For G=4 (KV+Q_g0 == 4096 cols, Q_rest == 6144 cols),
            # 2-slice fused KV+Q_g0 -> Q_rest hides ALL of KV+Q_g0 behind the
            # larger 6144-col Q_rest GEMM with fewer launches.
            out = _run_once(True, grouped=True)
            if out is not None:
                return out
        if can_split_qkv:
            out = _run_once(True)
            if out is not None:
                return out
        return _run_once(False)

    def _exchange_qkv(
        self, q, k, v, valid, *, packed, use_sdma, compute_gate, **attn_kwargs
    ):
        """Run Ulysses attention with the matching sequential verification path."""
        if not packed:
            from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
                _usp_input_all_to_all_gqa,
                _usp_input_all_to_all_qkv,
                _usp_output_all_to_all,
            )

        def sequential(plan=None):
            if packed:
                return self._packed_rccl_exchange(
                    q, k, v, valid, plan=plan, **attn_kwargs
                )
            on_npu = magi2_npu.is_npu_tensor(q)
            if (
                on_npu
                and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and q.shape[-1] % 64 == 0
                and request_allows("high")
                and request_wants_fp8_exchange()
            ):
                from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
                    _usp_input_all_to_all,
                )

                qs, ks, vs = (_mx_exchange(t, _usp_input_all_to_all) for t in (q, k, v))
                attended = self._attend(qs, ks, vs, valid, **attn_kwargs)
                output = _mx_exchange(attended, _usp_output_all_to_all)
                logger.info_once("[magi2] MXFP8 Ulysses executed")
                return output
            packed_gqa = (
                on_npu
                and q.shape[0] == 1
                and q.shape[2] % self.size == 0
                and k.shape[2] % self.size == 0
                and q.dtype == k.dtype == v.dtype == torch.bfloat16
            )
            exchange = (
                _usp_input_all_to_all_gqa if packed_gqa else _usp_input_all_to_all_qkv
            )
            qs, ks, vs = exchange(q, k, v)
            if packed_gqa:
                logger.info_once("[magi2] packed GQA Ulysses executed")
            attended = self._attend(qs, ks, vs, valid, **attn_kwargs)
            return _usp_output_all_to_all(attended, head_dim=2)

        if use_sdma:

            def verify():
                tokens = q.size(1)
                plan = self._sdma_pipeline_plan(tokens) if packed else None
                with uncached_a2a_staging():
                    ref = sequential(plan)
                    if not packed:
                        return ref
                    return ref.permute(1, 0, 2, 3).reshape(
                        1, tokens, self.num_heads, self.dim
                    )

            out = self._try_sdma_pipeline(
                q, k, v, valid, verify, beside_first=compute_gate, **attn_kwargs
            )
            if out is not None:
                return out
        return sequential()

    def forward(
        self,
        x,
        ids,
        rope,
        valid,
        perm,
        inv_perm,
        video_prefix_len: int = 0,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        global_unsorted=None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
        nonvideo_span: tuple[int, int] | None = None,
    ):
        if (
            sol_modality_valid is not None or force_dense_video_ranges
        ) and sol_force_mask_cache is None:
            sol_force_mask_cache = {}
        npu_fuse = (
            magi2_npu.is_npu_tensor(x)
            and self.dim == 128
            and request_allows("high")
            and x.dtype == torch.bfloat16
            and _npu_triton_available()
            and (
                not request_wants_fp8_exchange()
                or (
                    self.size > 1
                    and self.num_heads % self.size == 0
                    and self.num_kv_heads % self.size == 0
                )
            )
        )
        can_fuse = (
            (x.is_cuda or npu_fuse)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        # Fused kernels accept None for identity. Eager indexing needs a slice.
        if can_fuse and isinstance(perm, slice) and request_allows("lossless"):
            perm = None
        ordered = (
            self.dim == 128
            and self.num_heads * self.tp_size == 64
            and self.num_kv_heads * self.tp_size == 8
            and _ordered_cuda(
                x,
                allow_sm120=self.size == 1
                or (self.tp_size == 1 and not torch.is_autocast_enabled("cuda")),
            )
        )
        fuse_qkv = can_fuse and (
            ordered
            or request_allows("high")
            or (current_platform.is_rocm() and request_allows("lossless"))
        )
        fuse_gate = fuse_qkv or (can_fuse and request_allows("lossless"))
        early_sigmoid = fuse_qkv and current_platform.is_rocm()
        x = _pre_norm(self.pre_norm, x, ids)
        tokens = x.size(0)
        use_sdma = self._can_sdma_pipeline(
            x, tokens, dtype=x.dtype if fuse_qkv else torch.bfloat16
        )
        pack_qkv = fuse_qkv and self.size > 1 and not use_sdma
        packed_mx = pack_qkv and npu_fuse and request_wants_fp8_exchange()
        if fuse_qkv:
            if perm is None:
                inv_perm = None
            attn_kwargs = {
                "video_prefix_len": video_prefix_len,
                "nonvideo_span": nonvideo_span,
                "sol_modality_valid": sol_modality_valid,
                "sol_force_mask_cache": sol_force_mask_cache,
                "force_dense_video_ranges": force_dense_video_ranges,
                "has_nonvideo": has_nonvideo,
            }
            if use_sdma:
                gated = self._try_fused_sdma_gqa(
                    x,
                    ids,
                    rope,
                    valid,
                    perm,
                    inv_perm,
                    ordered=ordered,
                    global_unsorted=global_unsorted,
                    **attn_kwargs,
                )
                if gated is not None:
                    return self._project_output(gated, ids)
        else:
            attn_kwargs = {"has_nonvideo": has_nonvideo}

        # The SDMA pipeline overlaps gate evaluation with the first transfer.
        # All other paths must evaluate it before the QKV projection.
        gate = None
        if not use_sdma:
            gate = self._eval_gate(x, ids, apply_sigmoid=early_sigmoid)
        self._set_qkv_q_grouped(False)
        if fuse_qkv:
            from sglang.kernels.ops.diffusion import magi2_qkv_norm_rope_perm

            qkv = self.linear_qkv(x, ids)
            if not use_sdma:
                del x
            send_buf = None
            if pack_qkv:
                from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
                    _a2a_staging_buffer,
                    _usp_all_to_all_single,
                )

                h_q_local = self.num_heads // self.size
                h_kv_local = self.num_kv_heads // self.size
                pack_heads = h_q_local + 2 * h_kv_local
                # Avoid caching a full BF16 staging pair for byte transport.
                send_buf = (
                    None
                    if packed_mx
                    else _a2a_staging_buffer(
                        "usp_packed_qkv_src",
                        (self.size, tokens, pack_heads, self.dim),
                        qkv.dtype,
                        qkv.device,
                    )
                )
            projected = None
            # The packed Ulysses kernel writes directly into the send buffer.
            if (
                npu_fuse
                and not pack_qkv
                and inv_perm is None
                and self.num_heads == 64
                and self.num_kv_heads == 8
            ):
                projected = magi2_npu.try_norm_rope(qkv, self.q_norm, self.k_norm, rope)
            if projected is None:
                projected = magi2_qkv_norm_rope_perm(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    rope[0],
                    rope[1],
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.dim,
                    modality_ids=ids if self.q_norm.num_modality > 1 else None,
                    inv_perm=inv_perm,
                    num_modality=self.q_norm.num_modality,
                    q_eps=self.q_norm.eps,
                    k_eps=self.k_norm.eps,
                    pack_ulysses_world_size=self.size if pack_qkv else 1,
                    pack_out=send_buf,
                    cuda_order=ordered,
                )
            del qkv
            if pack_qkv:
                if packed_mx:
                    wire = _mx_pack(projected)
                    del projected
                    received = _usp_all_to_all_single(wire)
                    del wire
                    recv = _mx_unpack(received, self.dim)
                    del received
                else:
                    recv = _usp_all_to_all_single(projected, role="usp_packed_qkv_recv")
                recv = recv.view(1, self.size * tokens, pack_heads, self.dim)
                q = recv[:, :, :h_q_local, :]
                k = recv[:, :, h_q_local : h_q_local + h_kv_local, :]
                v = recv[:, :, h_q_local + h_kv_local :, :]
            else:
                q, k, v = projected
            del projected
        else:
            q, k, v = (
                t.unflatten(-1, (-1, self.dim))
                for t in self.linear_qkv(x, ids).split(self.widths, dim=-1)
            )
            q = apply_partial_rope(
                self.q_norm(q, ids, out_dtype=torch.float32)[inv_perm], *rope
            ).bfloat16()
            k = apply_partial_rope(
                self.k_norm(k, ids, out_dtype=torch.float32)[inv_perm], *rope
            ).bfloat16()
            q, k, v = q[None], k[None], v[inv_perm][None]

        if (
            self.size == 1
            and self.ring_size == 1
            and fuse_gate
            and not early_sigmoid
            and request_allows("lossless")
            and q.is_cuda
            and not current_platform.is_rocm()
            and not is_magi2_cuda_sol_selected()
        ):
            if self._asym_kv_capture is not None:
                self._asym_kv_capture(k, v, 0, k.size(2))
            q_valid, k_valid, v_valid = q[:, :valid], k[:, :valid], v[:, :valid]
            self._ensure_impl(q.dtype, q.size(2), k.size(2))
            out_valid, lse = self.impl.forward(
                q_valid, k_valid, v_valid, return_softmax_lse=True
            )
            total_seqlen = q.size(1)
            del q, k, v, q_valid, k_valid, v_valid
            from sglang.kernels.ops.diffusion import magi2_sink_perm_head_gate

            gated = magi2_sink_perm_head_gate(
                out_valid,
                lse,
                self.sinks,
                gate,
                perm,
                total_seqlen=total_seqlen,
            )
            del out_valid, lse, gate
            return self._project_output(gated, ids)

        if pack_qkv or self.size == 1:
            out = self._attend(q, k, v, valid, **attn_kwargs)
            if pack_qkv:
                del q, k, v, recv
                out = out.view(self.size, tokens, h_q_local, self.dim)
                if packed_mx:
                    wire = _mx_pack(out)
                    del out
                    received = _usp_all_to_all_single(wire)
                    del wire
                    out = _mx_unpack(received, self.dim)
                    del received
                    logger.info_once("[magi2] packed MXFP8 Ulysses executed")
                else:
                    out = _usp_all_to_all_single(out, role="usp_output")
        else:

            def compute_gate():
                nonlocal gate
                if gate is None:
                    gate = self._eval_gate(x, ids, apply_sigmoid=early_sigmoid)
                return gate

            out = self._exchange_qkv(
                q,
                k,
                v,
                valid,
                packed=fuse_gate,
                use_sdma=use_sdma,
                compute_gate=compute_gate,
                **attn_kwargs,
            )
            gate = compute_gate()

        if early_sigmoid:
            from sglang.kernels.ops.diffusion.rope.magi2_unmerge_gate_triton import (
                magi2_unmerge_perm_head_gate_fast,
            )

            gated = magi2_unmerge_perm_head_gate_fast(out, gate, perm)
        elif fuse_gate:
            from sglang.kernels.ops.diffusion import magi2_unmerge_perm_head_gate

            gated = magi2_unmerge_perm_head_gate(out, gate, perm, apply_sigmoid=True)
        else:
            gated = (
                (out[0, perm].float() * gate.sigmoid().unsqueeze(-1))
                .bfloat16()
                .flatten(1)
            )
        return self._project_output(gated, ids)


class _Dense(nn.Module):
    def __init__(self, cfg, modalities):
        super().__init__()
        self.tp_group = _tp_group()
        self.tp_size = self.tp_group.world_size if self.tp_group is not None else 1
        c, f = cfg.hidden_size, cfg.dense_intermediate_size // self.tp_size
        self.pre_norm = Magi2ModalityRMSNorm(c, num_modality=modalities).float()
        self.gate_up_proj = _linear(c, 2 * f, modalities)
        self.down_proj = _linear(f, c, modalities)
        if self.tp_size > 1:
            tp_rank = self.tp_group.rank_in_group
            self.gate_up_proj._tp_shard_spec = (self.tp_size, tp_rank, (f, f))
            self.down_proj._tp_shard_spec = (self.tp_size, tp_rank, ())
        self.chunk_rows = 0

    def forward(self, x, ids):
        chunk_rows = self.chunk_rows
        if (
            magi2_npu.is_npu_tensor(x)
            and not torch.is_grad_enabled()
            and self.gate_up_proj._npu_quant_scheme is not None
            and self.down_proj._npu_quant_scheme is not None
        ):
            # Bound the 32768-wide gate/up temporary on Ascend.
            chunk_rows = min(chunk_rows or 4096, 4096)
        if (
            not chunk_rows
            and x.is_cuda
            and len(x) > _LONG_SEQ_DENSE_CHUNK_ROWS
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
        ):
            chunk_rows = _LONG_SEQ_DENSE_CHUNK_ROWS
        if not chunk_rows or len(x) <= chunk_rows:
            out = self._forward_dense(x, ids)
        else:
            already_normed = _consume_fused_pre_norm(self.pre_norm, x)
            out = torch.empty_like(x)
            for start in range(0, len(x), chunk_rows):
                end = min(start + chunk_rows, len(x))
                out[start:end] = self._forward_dense(
                    x[start:end],
                    slice_modality_ids(ids, start, end),
                    skip_pre_norm=already_normed,
                )
        return self.tp_group.all_reduce(out) if self.tp_size > 1 else out

    def _forward_dense(self, x, ids, *, skip_pre_norm: bool = False):
        if not skip_pre_norm:
            x = _pre_norm(self.pre_norm, x, ids)
        return _swiglu_linear(self.down_proj, self.gate_up_proj(x, ids), ids)


class _MoE(nn.Module):
    def __init__(self, cfg, group):
        super().__init__()
        self.tp_group = _tp_group()
        self.tp_size = self.tp_group.world_size if self.tp_group is not None else 1
        self.unchunked = False
        c, mid = cfg.hidden_size, cfg.split_merge_intermediate_size
        self.pre_norm = Magi2ModalityRMSNorm(c, num_modality=3).float()
        self.split_linear = _linear(c, mid)
        self.merge_linear = _linear(mid, c)
        self.moe_mlp = Magi2MultiHeadMoE(
            num_heads=cfg.moe_num_heads,
            num_experts=cfg.moe_num_experts,
            hidden_size=mid,
            intermediate_size=cfg.moe_expert_intermediate_size,
            top_k=cfg.moe_top_k,
            route_scale=cfg.moe_route_scale,
            ep_group=group,
            fp32_combine=True,
        )
        self.moe_mlp.experts.bfloat16()
        shared, specific = (
            cfg.moe_shared_expert_intermediate_size,
            cfg.moe_modality_expert_intermediate_size,
        )
        self.shared_gate_up_proj = _linear(c, 2 * shared)
        self.shared_down_proj = _linear(shared, c)
        self.modality_gate_up_proj = _linear(c, 2 * specific, 3)
        self.modality_down_proj = _linear(specific, c, 3)

    def _tp_token_shard(self, x, ids):
        # TP peers hold identical input tokens. EP spans TP x SP and needs
        # each token exactly once, with equal all-to-all counts on all ranks.
        rows = math.ceil(len(x) / self.tp_size)
        lo = self.tp_group.rank_in_group * rows
        hi = lo + rows
        x = x[lo:hi]
        pad = rows - len(x)
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        if ids is None or ids.numel() == 1:
            return x, ids
        local_ids = ids[lo:hi]
        runs = []
        for start, count, tag in modality_runs(ids):
            first, last = max(lo, start), min(hi, start + count)
            if first < last:
                runs.append((first - lo, last - first, tag))
        if pad:
            local_ids = F.pad(local_ids, (0, pad))
            runs.append((rows - pad, pad, 0))
        register_modality_runs(local_ids, runs)
        return x, local_ids

    def _forward_parts(
        self,
        x,
        ids,
        *,
        unchunked: bool = False,
        video_prefix_len: int = 0,
        nonvideo_spans: tuple[tuple[int, int], ...] | None = None,
    ):
        x = _pre_norm(self.pre_norm, x, ids)
        if (
            magi2_npu.is_npu_tensor(x)
            and not torch.is_grad_enabled()
            and self.split_linear._npu_quant_scheme == "mxfp8"
            and ids is not None
            and ids.numel() == len(x)
        ):
            # Align with existing HCCL chunks. Bound split, routed and auxiliary
            # activations together without adding any all-to-all calls.
            chunk = max(1, _NPU_MAX_OWNED_ROWS // self.moe_mlp.ep_size)
            if len(x) > chunk:
                return self._npu_chunked_moe(x, ids, chunk), None, None
        return self._project_parts(x, ids, unchunked, video_prefix_len, nonvideo_spans)

    def _npu_chunked_moe(self, x, ids, chunk):
        result = torch.empty_like(x)
        for start in range(0, len(x), chunk):
            end = min(start + chunk, len(x))
            tags = slice_modality_ids(ids, start, end)
            merged, shared, specific = self._project_parts(
                x[start:end], tags, False, 0, None
            )
            result[start:end].copy_(merged + (shared + specific))
            del merged, shared, specific
        return result

    def _project_parts(self, x, ids, unchunked, video_prefix_len, nonvideo_spans):
        if self.tp_size > 1:
            token_count = len(x)
            x, ids = self._tp_token_shard(x, ids)
        share_fp8 = (
            self.split_linear._can_run_fp8(x)
            and self.shared_gate_up_proj._can_run_fp8(x)
            and self.modality_gate_up_proj._can_run_fp8(x)
        )
        x_in = x if x.dtype == torch.bfloat16 else x.bfloat16()
        if share_fp8:
            x_q, x_s = quantize_activation_fp8(x_in)
            split = self.split_linear.forward_prequant_fp8(x_q, x_s, ids, x_bf16=x_in)
        else:
            split = self.split_linear(x, ids)
        # Preserve the reference expert GEMM shapes and accumulation order.
        # Only the fused path materializes a top-8 expansion for all heads.
        chunk_size = (
            2048
            # NPU routing chunks the expanded tokens locally, after HCCL.
            if (
                not magi2_npu.is_npu_tensor(split)
                and not unchunked
                and not self.unchunked
                and request_allows("high")
                and not self.moe_mlp.use_grouped_base(split)
            )
            else None
        )

        # Finish each branch before allocating the next gate/up activation.
        def gather_fn():
            if share_fp8:
                sh_up = self.shared_gate_up_proj.forward_prequant_fp8(
                    x_q, x_s, ids, x_bf16=x_in
                )
            else:
                sh_up = self.shared_gate_up_proj(x, ids)
            return _swiglu_linear(self.shared_down_proj, sh_up, ids)

        def scatter_fn():
            if share_fp8:
                mod_up = self.modality_gate_up_proj.forward_prequant_fp8(
                    x_q, x_s, ids, x_bf16=x_in
                )
            else:
                mod_up = self.modality_gate_up_proj(x, ids)
            return _swiglu_linear(self.modality_down_proj, mod_up, ids)

        return_fp8_routed = (
            self.merge_linear._can_run_fp8(split)
            and not has_active_lora_delta(self.merge_linear)
            and not self.merge_linear._w_bf16_modalities
            and not self.merge_linear._w8a16_bypass_modalities
        )
        routed, shared, specific = self.moe_mlp.forward_beside(
            split,
            gather_beside=gather_fn,
            scatter_beside=scatter_fn,
            chunk_size=chunk_size,
            w8a16_tail_start=video_prefix_len,
            nonvideo_spans=nonvideo_spans,
            return_fp8_routed=return_fp8_routed,
        )
        del split
        merged = (
            self.merge_linear.forward_prequant_fp8(routed[0], routed[1], ids)
            if isinstance(routed, tuple)
            else self.merge_linear(routed, ids)
        )
        if self.tp_size > 1:
            local = merged + (shared + specific)
            return self.tp_group.all_gather(local, dim=0)[:token_count], None, None
        return merged, shared, specific

    def _forward_with_mode(
        self,
        x,
        ids,
        *,
        unchunked: bool = False,
        video_prefix_len: int = 0,
        nonvideo_spans: tuple[tuple[int, int], ...] | None = None,
    ):
        merged, shared, specific = self._forward_parts(
            x,
            ids,
            unchunked=unchunked,
            video_prefix_len=video_prefix_len,
            nonvideo_spans=nonvideo_spans,
        )
        return merged if shared is None else merged + (shared + specific)

    def forward(
        self,
        x,
        ids,
        video_prefix_len: int = 0,
        nonvideo_spans: tuple[tuple[int, int], ...] | None = None,
    ):
        return self._forward_with_mode(
            x,
            ids,
            unchunked=False,
            video_prefix_len=video_prefix_len,
            nonvideo_spans=nonvideo_spans,
        )

    def forward_replicated_nonvideo(
        self, x: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """Run exact MoE on replicated non-video tokens ``[N_nv, C]``.

        Every EP rank already holds all ``N_nv`` non-video rows, so each rank
        slices its owned MoE heads locally (zero gather all-to-all), runs local
        experts on ``N_nv`` rows, and overlaps the small head ``all_gather``
        with the shared and modality-specific MLP branches.
        """
        x = _pre_norm(self.pre_norm, x, ids)
        split = self.split_linear(x, ids)
        n_tok = len(split)
        moe = self.moe_mlp
        if moe.ep_size == 1:
            owned = split.view(n_tok, moe.local_num_heads, moe.head_dim)
        else:
            owned = split.view(n_tok, moe.ep_size, moe.local_num_heads, moe.head_dim)[
                :, moe.ep_rank
            ].contiguous()
        del split
        nv_tail_start = 0 if moe._nonvideo_bypass_mode() is not None else None
        out_local = moe._run_local_experts(owned, _resolved_tail_start=nv_tail_start)
        del owned

        def _run_aux():
            sh = _swiglu_linear(
                self.shared_down_proj, self.shared_gate_up_proj(x, ids), ids
            )
            sp = _swiglu_linear(
                self.modality_down_proj, self.modality_gate_up_proj(x, ids), ids
            )
            return sh, sp

        if moe.ep_size == 1:
            routed = out_local.reshape(n_tok, moe.hidden_size)
            shared, specific = _run_aux()
        else:
            gathered = out_local.new_empty(
                (moe.ep_size * n_tok, moe.local_num_heads, moe.head_dim)
            )
            work = dist.all_gather_into_tensor(
                gathered, out_local.contiguous(), group=moe.ep_group, async_op=True
            )
            try:
                shared, specific = _run_aux()
            finally:
                work.wait()
            routed = (
                gathered.view(moe.ep_size, n_tok, moe.local_num_heads, moe.head_dim)
                .transpose(0, 1)
                .contiguous()
                .view(n_tok, moe.hidden_size)
            )
        del out_local
        return self.merge_linear(routed, ids) + (shared + specific)


class _Block(nn.Module):
    def __init__(
        self,
        cfg,
        index,
        group,
        size,
        rank,
        *,
        ring_group=None,
        ring_size: int = 1,
        ring_rank: int = 0,
    ):
        super().__init__()
        self.layer_idx = index
        modalities = 3 if index in cfg.mm_layers else 1
        self.mhc_attn = _HyperConnection(cfg, modalities)
        self.mhc_mlp = _HyperConnection(cfg, modalities)
        self.attention = _Attention(
            cfg,
            modalities,
            size,
            rank,
            layer_idx=index,
            ring_group=ring_group,
            ring_size=ring_size,
            ring_rank=ring_rank,
        )
        self.mlp = (
            _MoE(cfg, group) if index in cfg.moe_layers else _Dense(cfg, modalities)
        )

    projection_pipeline = None
    projection_index = 0

    def forward(
        self,
        hidden_states,
        ids,
        rope,
        valid,
        perm,
        inv_perm,
        *,
        reuse=False,
        video_prefix_len=0,
        moe_video_prefix_len: int | None = None,
        sol_modality_valid=None,
        sol_force_mask_cache=None,
        global_unsorted=None,
        force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
        has_nonvideo: bool = False,
        attn_nonvideo_span=None,
        moe_nonvideo_spans=None,
        cached_video_kv=None,
    ):
        projection = self.projection_pipeline
        with projection.bind(self.projection_index) if projection else nullcontext():
            if cached_video_kv is not None:
                k_vid, v_vid, group = cached_video_kv
                return self.forward_nonvideo_cached_kv(
                    hidden_states, ids, rope, perm, inv_perm, k_vid, v_vid, group=group
                )
            hidden_states = self.mhc_attn(
                hidden_states,
                ids,
                self.attention,
                rope,
                valid,
                perm,
                inv_perm,
                video_prefix_len,
                sol_modality_valid,
                sol_force_mask_cache,
                global_unsorted,
                force_dense_video_ranges,
                has_nonvideo,
                attn_nonvideo_span,
                reuse_streams=reuse,
            )
            # Cache-DiT retains the block input, not the private attention result.
            if magi2_npu.is_npu_tensor(hidden_states):
                reuse = True
            if isinstance(self.mlp, _MoE):
                return self.mhc_mlp(
                    hidden_states,
                    ids,
                    self.mlp,
                    video_prefix_len
                    if moe_video_prefix_len is None
                    else moe_video_prefix_len,
                    moe_nonvideo_spans,
                    reuse_streams=reuse,
                )
            return self.mhc_mlp(hidden_states, ids, self.mlp, reuse_streams=reuse)

    def forward_nonvideo_cached_kv(
        self,
        hidden_states: torch.Tensor,
        ids: torch.Tensor,
        rope,
        perm,
        inv_perm,
        k_vid: torch.Tensor,
        v_vid: torch.Tensor,
        *,
        group=None,
    ) -> torch.Tensor:
        hidden_states = self.mhc_attn(
            hidden_states,
            ids,
            self.attention.forward_nonvideo_cached_kv,
            rope,
            perm,
            inv_perm,
            k_vid,
            v_vid,
            group,
            reuse_streams=False,
        )
        if isinstance(self.mlp, _MoE):
            return self.mhc_mlp(
                hidden_states,
                ids,
                self.mlp.forward_replicated_nonvideo,
                reuse_streams=False,
            )
        return self.mhc_mlp(hidden_states, ids, self.mlp, reuse_streams=False)


class _PackedLayout(msgspec.Struct, frozen=True):
    """Shared shard and modality metadata for direct and preplanned requests."""

    count: int
    start: int
    text_offset: int
    local_text: int
    local_video: int
    unsorted: bool
    video_prefix_len: int
    global_unsorted: bool
    has_nonvideo: bool
    attn_nonvideo_span: tuple[int, int] | None
    moe_nonvideo_spans: tuple[tuple[int, int], ...] | None
    moe_video_prefix_len: int = 0


class _Magi2StepPlanMeta(msgspec.Struct, frozen=True):
    """Value-hashable non-tensor layout metadata for ``Magi2BaseDiT``."""

    total: int
    valid: int
    count: int
    start: int
    unsorted: bool
    modality_runs: tuple[tuple[int, int, int], ...]
    video_span: tuple[int, int] | None
    audio_span: tuple[int, int] | None
    text_span: tuple[int, int] | None
    video_prefix_len: int = 0
    moe_video_prefix_len: int = 0
    global_unsorted: bool = False
    has_nonvideo: bool = False
    attn_nonvideo_span: tuple[int, int] | None = None
    moe_nonvideo_spans: tuple[tuple[int, int], ...] | None = None
    sol_anchor_ranges: tuple[tuple[int, int], ...] | None = None
    # Global modality layout identical across every SP/EP rank so distributed
    # BCG capture/replay hits or misses identically on all ranks (no deadlock).
    global_modality_runs: tuple[tuple[int, int, int], ...] = ()


class Magi2StepPlan(msgspec.Struct, frozen=True):
    """Per-request invariant plan precomputed once before the MAGI-2 denoising loop."""

    meta: _Magi2StepPlanMeta
    cos: object
    sin: object
    sorted_ids: object
    text_embed: object
    perm: object = None
    inv_perm: object = None
    video_idx: object = None
    audio_idx: object = None
    text_idx: object = None
    sol_modality_valid: object = None
    coords: object = None
    modality: object = None

    def bcg_kwargs(self) -> dict[str, object]:
        """Unpack plan tensors as top-level kwargs for BCG readonly skipping."""
        return {
            "plan_meta": self.meta,
            "plan_cos": self.cos,
            "plan_sin": self.sin,
            "plan_sorted_ids": self.sorted_ids,
            "plan_text_embed": self.text_embed,
            "plan_perm": self.perm,
            "plan_inv_perm": self.inv_perm,
            "plan_video_idx": self.video_idx,
            "plan_audio_idx": self.audio_idx,
            "plan_text_idx": self.text_idx,
            "plan_sol_modality_valid": self.sol_modality_valid,
        }


class Magi2BaseDiT(CachableDiT, LayerwiseOffloadableModuleMixin):
    """One pre-packed request. Only the narrow velocity rows are gathered."""

    layer_names = ["blocks"]
    param_names_mapping: dict = {r"^block\.layers\.": r"blocks."}
    _bcg_readonly_inputs = (
        "plan_cos",
        "plan_sin",
        "plan_sorted_ids",
        "plan_text_embed",
        "plan_perm",
        "plan_inv_perm",
        "plan_video_idx",
        "plan_audio_idx",
        "plan_text_idx",
        "plan_sol_modality_valid",
    )
    _supported_attention_backends = {
        AttentionBackendEnum.FA,
        AttentionBackendEnum.AITER,
        AttentionBackendEnum.ASCEND_SPARSE_ATTN,
    }

    def __init__(
        self,
        config: Magi2BaseConfig,
        hf_config=None,
        *,
        ep_group=None,
        ring_group=None,
        sp_group=None,
    ):
        super().__init__(config=config, hf_config=hf_config or {})
        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            claim_deferred_component_attn_backend,
        )

        claimed = claim_deferred_component_attn_backend()
        if (
            claimed is not None
            and claimed not in self._supported_attention_backends
            and claimed is not AttentionBackendEnum.SOL_ATTN
        ):
            raise ValueError(
                f"Attention backend '{claimed.name.lower()}' is not supported "
                "for MAGI-2 transformer"
            )
        if claimed is AttentionBackendEnum.SOL_ATTN and current_platform.is_rocm():
            current_platform.get_attn_backend_cls_str(
                claimed, config.arch_config.head_dim, torch.bfloat16
            )
        self._bcg_owned_tensors: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
        cfg: Magi2BaseArchConfig = self.config
        self.hidden_size = cfg.hidden_size
        self.num_attention_heads = cfg.num_attention_heads
        self.num_channels_latents = cfg.num_channels_latents
        self.group = ep_group
        tp_group = _tp_group()
        if tp_group is not None:
            from sglang.multimodal_gen.runtime.distributed import get_sp_group

            self.group = get_sp_group().ulysses_group
        self.size = dist.get_world_size(self.group) if self.group is not None else 1
        self.rank = dist.get_rank(self.group) if self.group is not None else 0
        self.ring_group = ring_group
        self.ring_size = (
            dist.get_world_size(ring_group) if ring_group is not None else 1
        )
        self.ring_rank = dist.get_rank(ring_group) if ring_group is not None else 0
        if tp_group is not None and self.ring_size > 1:
            raise ValueError("MAGI-2 cannot combine TP > 1 with ring_degree > 1")
        if self.ring_size > 1 and current_platform.is_npu():
            raise ValueError("MAGI-2 does not support ring_degree > 1 on Ascend NPU")
        self.sp_size = self.size * self.ring_size
        self.sp_rank = self.ring_rank * self.size + self.rank
        if self.ring_size == 1:
            self.sp_group = self.group if sp_group is None else sp_group
        elif sp_group is not None:
            sp_ws = dist.get_world_size(sp_group)
            sp_rk = dist.get_rank(sp_group)
            if sp_ws != self.sp_size or sp_rk != self.sp_rank:
                raise ValueError(
                    "MAGI-2 sp_group layout must match ulysses-low order "
                    f"(expected size={self.sp_size} rank={self.sp_rank}, "
                    f"got size={sp_ws} rank={sp_rk})"
                )
            self.sp_group = sp_group
        elif self.size == 1:
            self.sp_group = ring_group
        else:
            raise ValueError(
                "MAGI-2 requires sp_group when both ep_group and ring_group have size > 1"
            )
        if cfg.num_query_groups % self.size:
            raise ValueError("MAGI-2 Ulysses size must divide the KV head count")
        width = cfg.hidden_size * cfg.num_stream
        self.pre_adapter = nn.Module()
        self.post_adapter = nn.Module()
        for name, dim in (
            ("video", cfg.num_channels_latents),
            ("audio", cfg.audio_in_channels),
            ("text", cfg.text_in_channels),
        ):
            setattr(
                self.pre_adapter,
                name + "_embedder",
                nn.Linear(dim, width, dtype=torch.float32),
            )
            if name != "text":
                setattr(
                    self.post_adapter,
                    "final_linear_" + name,
                    nn.Linear(width, dim, bias=False, dtype=torch.float32),
                )
        self.blocks = nn.ModuleList(
            _Block(
                cfg,
                i,
                ep_group,
                self.size,
                self.rank,
                ring_group=self.ring_group,
                ring_size=self.ring_size,
                ring_rank=self.ring_rank,
            )
            for i in range(cfg.num_layers)
        )
        self.sol_attn_stats = Magi2SolRuntimeStats()
        for block in self.blocks:
            block.attention._sol_stats = self.sol_attn_stats
            if isinstance(block.mlp, _MoE):
                block.mlp.moe_mlp.npu_shared_overlap = config.npu_shared_expert_overlap
        if (
            self.size in (2, 4, 8)
            and torch.version.cuda is not None
            and torch.version.hip is None
            and cfg.moe_num_heads % self.size == 0
            and (cfg.split_merge_intermediate_size // self.size) % 8 == 0
        ):
            from sglang.kernels.ops.diffusion import Magi2DirectEPExchange

            exchange = Magi2DirectEPExchange(
                ep_group,
                num_heads=cfg.moe_num_heads,
                head_dim=cfg.split_merge_intermediate_size // cfg.moe_num_heads,
            )
            for block in self.blocks:
                if isinstance(block.mlp, _MoE):
                    block.mlp.moe_mlp.direct_ep = exchange
        self.register_buffer("bands", freq_bands(cfg.rope_bands), persistent=False)
        self.__post_init__()

    def post_load_weights(self):
        # to_empty leaves non-persistent tensors uninitialized.
        self.bands = freq_bands(self.config.rope_bands).to(self.bands.device)

    projection_pipeline = None
    _expert_prefetch = None
    _prefetched_cache_step = None

    def configure_projection_prefetch(self):
        self.projection_pipeline = magi2_npu.ProjectionPipeline(
            self.blocks,
            self.group,
            self.rank,
            self.size,
            Magi2ModalityLinear,
        )
        self.projection_tables = self.projection_pipeline.shards

    def layerwise_parameter_filter(self, name):
        return self.projection_pipeline is None or ".moe_mlp.experts." in name

    def validate_weight_update_source(self, *, weights_path):
        if self.projection_pipeline is not None:
            raise ValueError("Restart MAGI-2 to replace packed projection shards")
        super().validate_weight_update_source(weights_path=weights_path)

    def validate_lora_layers(self, layer_names):
        if self.projection_pipeline is not None:
            raise ValueError(
                "Restart MAGI-2 with projection prefetch disabled to apply LoRA"
            )
        validate_magi2_non_expert_lora_layers(layer_names)
        super().validate_lora_layers(layer_names)

    def prepare_lora_adapter(
        self, adapter: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return prepare_magi2_lora_adapter(self, adapter)

    def park_non_layer_weights(self, *, force: bool = False) -> None:
        if self.projection_pipeline is not None:
            self.projection_pipeline.release()
        # Free the adapters before the VAE needs its decode workspace.
        super().park_non_layer_weights(force=force or current_platform.is_npu())

    def refresh_weight_derived_caches(self, *, weights_path: str | None) -> None:
        for module in self.modules():
            if isinstance(module, Magi2MultiHeadMoE):
                module.clear_weight_cache()
                experts = module.experts
                if experts.has_bf16_weights():
                    if experts._blackwell_fp4 is not None:
                        experts.quantize_experts_nvfp4(release_bf16=False)
                    elif experts._mxfp4_hip_weights is not None:
                        experts.quantize_experts_mxfp4(release_bf16=False)
                    elif experts._fp8_hip_weights is not None:
                        experts.quantize_experts_fp8(
                            release_bf16=False, use_hip_asm=True
                        )
                    elif experts._w13_q is not None:
                        experts.quantize_experts_fp8(
                            release_bf16=False, grouped=experts.grouped_fp8
                        )
        for module in self.modules():
            if not isinstance(module, Magi2ModalityLinear):
                continue
            # Refresh or drop lazy BF16x3 splits even when weights are empty or
            # updated in place via param.data.copy_() (preserves captured-graph
            # storage addresses).
            module.refresh_bf16x3_cache()
            if module.weight.numel() == 0:
                continue
            if module._w_fp8 is not None:
                module.quantize_fp8(
                    release_bf16=False,
                    keep_bf16_modalities=tuple(sorted(module._w_bf16_modalities)),
                    w8a16_bypass_modalities=tuple(
                        sorted(module._w8a16_bypass_modalities)
                    ),
                )

    def _can_retain_bf16_experts(
        self,
        experts: nn.Module,
        *,
        min_headroom_gb: float = 48.0,
    ) -> bool:
        """Deterministically decide whether this rank's GPU HBM comfortably
        holds BF16 expert weights alongside FP8 across all MoE layers.

        Uses total device memory minus estimated full-model FP8 + BF16-expert
        footprint so every MoE block makes the identical decision during
        block-by-block loading (e.g. keeps BF16 on 8xMI355X ~206.6/288 GiB peak,
        automatically falls back to zero-VRAM W8A16 on 4xMI355X or <=192 GiB GPUs).
        """
        w13 = getattr(experts, "w13_weight", None)
        w2 = getattr(experts, "w2", None)
        if w13 is None or w2 is None or w13.numel() == 0 or w2.numel() == 0:
            return False
        dev = w13.device
        if dev.type != "cuda":
            return True
        total_bytes = torch.cuda.get_device_properties(dev).total_memory
        num_moe = len(self.config.moe_layers)
        bf16_exp_bytes = num_moe * (
            w13.numel() * w13.element_size() + w2.numel() * w2.element_size()
        )
        # Resident FP8 model footprint (~0.5x BF16 experts + ~42 GiB non-expert
        # DiT weights, BF16 dense projections, TurboVAE/EAR-VAE & SDMA rings).
        fp8_est_bytes = bf16_exp_bytes // 2 + int(42 * (1024**3))
        headroom_bytes = int(min_headroom_gb * (1024**3))
        return (fp8_est_bytes + bf16_exp_bytes + headroom_bytes) <= total_bytes

    @torch.no_grad()
    def apply_tier_to_block(
        self,
        block_idx: int,
        tier: Magi2BaseTierSpec | str,
        *,
        release_bf16: bool = True,
        packed_experts: tuple[torch.Tensor, ...] | None = None,
    ) -> int:
        """Apply a ``Magi2BaseTierSpec`` (or tier name) to a single materialized block in place."""
        if isinstance(tier, str):
            resolved = resolve_magi2_base_tier(tier)
            if resolved is None:
                return 0
            tier = resolved
        block = self.blocks[block_idx]
        # Manual tier changes bypass the loader. Validate before mutating the block.
        if (
            tier.moe_w4a16_bypass
            or tier.quantizes_weights
            or resolve_magi2_attn_format(tier.attn_fmt) != "bf16"
        ):
            owner = (
                block.mlp.moe_mlp.experts
                if tier.expert_fmt != "bf16" and isinstance(block.mlp, _MoE)
                else block.attention.linear_qkv
            )
            tier.validate(
                next(owner.parameters()).device, self.size, self.config.moe_top_k
            )
        keep_bf16 = tier.keep_mm_layers_bf16 and block_idx in self.config.mm_layers
        if (
            not keep_bf16
            and isinstance(block.mlp, _MoE)
            and (tier.expert_fmt == "hip_fp8" or tier.moe_w4a16_bypass)
        ):
            from sglang.kernels.ops.diffusion import can_use_magi2_moe_gfx950

            ex = block.mlp.moe_mlp.experts
            ex_dev = next(ex.parameters()).device
            if not can_use_magi2_moe_gfx950(ex_dev, ex.head_dim, ex.intermediate_size):
                raise ValueError(
                    f"expert_fmt={tier.expert_fmt!r} requires gfx950 with "
                    f"(head_dim=512, intermediate_size=2048), got "
                    f"({ex.head_dim}, {ex.intermediate_size}) on {ex_dev}"
                )
        if tier.mm_attn_bf16_layers is not None:
            keep_attn_bf16 = block_idx in tier.mm_attn_bf16_layers
        else:
            keep_attn_bf16 = keep_bf16
        # Reject impossible transitions back to BF16 after BF16 release before mutating.
        revert_linears = not tier.linear_fp8 or keep_bf16
        revert_experts = isinstance(block.mlp, _MoE) and (
            keep_bf16 or tier.expert_fmt == "bf16"
        )
        all_targets = _block_linear_targets(block) if revert_linears else ()
        for linear in all_targets:
            if linear.weight.numel() == 0 and linear._w_fp8 is not None:
                raise RuntimeError(
                    f"Cannot revert block {block_idx} to BF16 after BF16 weights were released"
                )
        if revert_experts and block.mlp.moe_mlp.experts._has_released_bf16():
            raise RuntimeError(
                f"Cannot revert block {block_idx} experts to BF16 after BF16 weights were released"
            )
        for linear in all_targets:
            linear.clear_quant_cache()
        block.attention.attn_quant_format = (
            "bf16" if keep_attn_bf16 else resolve_magi2_attn_format(tier.attn_fmt)
        )
        block.attention.attn_bf16_steps = int(tier.attn_bf16_steps)
        if isinstance(block.mlp, _Dense):
            # Bound the 98,304-wide activation on each streaming rank.
            stream_dense = (
                tier.expert_fmt in ("nvfp4", "gptq_int4") and self.size == 1
            ) or (tier.expert_fmt == "gptq_int4" and self.layerwise_prefer_mapped)
            block.mlp.chunk_rows = 16384 if stream_dense else 0
        n_lin = 0
        if tier.linear_fp8 and not keep_bf16:
            n_lin = _quantize_block_linears(
                block,
                release_bf16=release_bf16,
                include_shared_modality=tier.include_shared_modality,
                keep_bf16_modalities=tier.keep_bf16_modalities,
                w8a16_bypass_modalities=tier.w8a16_bypass_modalities,
                keep_dense_proj_bf16=tier.keep_dense_proj_bf16,
            )
        if isinstance(block.mlp, _MoE):
            block.mlp.moe_mlp.prefer_ranked_in_high = tier.prefer_ranked_in_high
            block.mlp.moe_mlp.nvfp4_activation = tier.nvfp4_activation
            block.mlp.moe_mlp.w8a16_nonvideo_bypass = tier.moe_w8a16_bypass
            block.mlp.moe_mlp.w4a16_nonvideo_bypass = tier.moe_w4a16_bypass
            block.mlp.moe_mlp.bf16_nonvideo_bypass = tier.moe_bf16_nonvideo_bypass
            block.mlp.unchunked = tier.unchunked
            block.mlp.moe_mlp.router.use_bf16x3 = (
                tier.bf16x3_router or envs.SGLANG_MAGI2_SM103_BF16X3_ROUTER
            )
            experts = block.mlp.moe_mlp.experts
            if revert_experts:
                experts.clear_quant_cache()
                block.mlp.moe_mlp.clear_weight_cache()
            else:
                fmt = tier.expert_fmt
                release = release_bf16
                if (
                    release
                    and tier.moe_bf16_nonvideo_bypass
                    and fmt in ("fp8", "hip_fp8", "hip_a8w4")
                ):
                    release = not self._can_retain_bf16_experts(experts)
                if fmt in ("fp8", "hip_fp8", "grouped_fp8"):
                    w8a16 = tier.moe_w8a16_bypass and not (
                        tier.moe_bf16_nonvideo_bypass and not release
                    )
                    experts.quantize_experts_fp8(
                        release_bf16=release,
                        grouped=fmt == "grouped_fp8",
                        use_hip_asm=fmt == "hip_fp8" or (fmt == "fp8" and not w8a16),
                    )
                elif fmt == "gptq_int4":
                    from sglang.kernels.ops.diffusion.quantization.magi2_gptq import (
                        Magi2GptqExperts,
                    )

                    if packed_experts is None:
                        raise ValueError(
                            "GPTQ INT4 requires prequantized expert weights at load time"
                        )
                    experts._gptq_int4 = Magi2GptqExperts(packed_experts)
                elif fmt == "nvfp4":
                    experts.quantize_experts_nvfp4(
                        release_bf16=release, packed=packed_experts
                    )
                elif fmt == "hip_a8w4":
                    experts.quantize_experts_mxfp4(release_bf16=release)
                else:
                    raise ValueError(f"Unsupported MAGI-2 expert format {fmt!r}")
        return n_lin

    @torch.no_grad()
    def apply_tier(
        self,
        tier: Magi2BaseTierSpec | str,
        *,
        release_bf16: bool = True,
    ) -> int:
        """Apply a ``Magi2BaseTierSpec`` (or tier name) across all blocks of a loaded model."""
        if isinstance(tier, str):
            resolved = resolve_magi2_base_tier(tier)
            if resolved is None:
                return 0
            tier = resolved
        return sum(
            self.apply_tier_to_block(i, tier, release_bf16=release_bf16)
            for i in range(len(self.blocks))
        )

    def _bcg_owns_input(self, tensor: torch.Tensor) -> bool:
        return bool(self._bcg_owned_tensors.get(tensor, False))

    def _reuse_streams(self) -> bool:
        # When cache-dit is mounted, CachedBlocks snapshots the pre-Fn and
        # pre-Mn hidden states by reference to compute block residuals; disable
        # in-place stream reuse so those snapshots are never overwritten.
        is_cached = bool(
            getattr(self, "_is_cached", False)
            or hasattr(self, "_sglang_cache_dit_adapter")
        )
        return (
            (
                torch.version.cuda is not None
                or torch.version.hip is not None
                or current_platform.is_npu()
            )
            and self.config.num_stream == 4
            and not is_cached
        )

    @staticmethod
    def _resolve_sol_anchor_ranges(
        force_dense_video_ranges: Iterable[tuple[int, int]] | None,
        *,
        valid: int,
        plan_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> tuple[tuple[int, int], ...]:
        if force_dense_video_ranges is not None:
            return _normalize_force_dense_ranges(force_dense_video_ranges, limit=valid)
        if plan_ranges is not None:
            return plan_ranges
        fc = get_forward_context_or_none()
        fb = None if fc is None else fc.forward_batch
        extra = getattr(fb, "extra", None)
        raw_ranges = (
            extra.get("_magi2_sol_anchor_ranges") if isinstance(extra, dict) else None
        )
        return _normalize_force_dense_ranges(raw_ranges, limit=valid)

    def bcg_step_phase(
        self,
        step: int,
        *,
        quality: str | None = None,
        device: torch.device | None = None,
    ) -> tuple[bool, ...]:
        """Immutable execution-phase flags for timestep-dependent kernels.

        Included in BCG kwargs so graphs captured before and after a step
        threshold (quantized/Sol-Attn BF16 warmup or Hopper FP8 sigmoid->tanh)
        never replay the wrong kernel specialization.
        """
        from sglang.kernels.ops.diffusion.common.platform import is_cuda_cap
        from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows

        allow_high = (
            quality_allows(quality, "high")
            if quality is not None
            else request_allows("high")
        )
        if not allow_high:
            return ()
        step_i = int(step)
        flags: list[bool] = []
        dev = device if device is not None else self.bands.device
        if (
            dev.type == "cuda"
            and is_cuda_cap(9, 0, dev)
            and any(
                isinstance(b.mlp, _MoE) and b.mlp.moe_mlp.experts.grouped_fp8
                for b in self.blocks
            )
        ):
            flags.append(step_i >= 3)
        thresholds: set[int] = set()
        for b in self.blocks:
            n_bf16 = b.attention.attn_bf16_steps
            if n_bf16 > 0 and (
                b.attention._resolved_attn_format() not in ("bf16", "bf16_v3")
                or b.attention._resolved_sol_attn_beta() is not None
            ):
                thresholds.add(n_bf16)
        if is_magi2_rocm_sol_selected() or is_magi2_cuda_sol_selected():
            sol_dense_steps = int(get_magi2_sol_config()["dense_steps"])
            if sol_dense_steps > 0:
                thresholds.add(sol_dense_steps)
        for thr in sorted(thresholds):
            flags.append(step_i < thr)
        return tuple(flags)

    def _packed_layout(self, text, coords, modality, valid) -> _PackedLayout:
        cfg = self.config
        if modality.ndim != 1:
            raise ValueError(
                "Invalid MAGI-2 packed latents, coordinates, modalities or time features"
            )
        total = modality.size(0)
        if total % self.sp_size or not 0 < valid <= total:
            raise ValueError("Expected a nonempty valid prefix padded to the SP size")
        if (
            coords.shape != (total, 10)
            or modality.dtype not in (torch.int32, torch.int64)
            or text.ndim != 2
            or text.size(1) != cfg.text_in_channels
        ):
            raise ValueError(
                "Invalid MAGI-2 packed latents, coordinates, modalities or time features"
            )
        if self.sp_size > 1:
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_sp_group,
                model_parallel_is_initialized,
            )

            if model_parallel_is_initialized():
                sp = get_sp_group()
                if self.size > 1 and sp.ulysses_group is not self.group:
                    raise ValueError(
                        "MAGI-2 requires the same Ulysses and expert group"
                    )
                if self.ring_size > 1 and sp.ring_group is not self.ring_group:
                    raise ValueError("MAGI-2 ring_group must match the SP ring group")
            elif self.size > 1:
                get_sp_group()

        count = total // self.sp_size
        start = self.sp_rank * count
        local = slice(start, start + count)
        ids = modality[local]
        text_mask = modality == MAGI2_MODALITY_TEXT
        valid_vid_mask = modality[:valid] == MAGI2_MODALITY_VIDEO
        # All ranks validate the global layout before any collective, including
        # ranks that have no text and would otherwise miss a malformed suffix.
        # Also check global shard-sortedness so every rank constructs the same
        # SDMA verification signature (avoiding rank-local first-sight divergence).
        shards = modality.view(self.sp_size, count)
        shard_vid_counts_t = (shards == MAGI2_MODALITY_VIDEO).sum(dim=1)
        pad_all_text_t = (modality[valid:] == MAGI2_MODALITY_TEXT).all().to(torch.long)
        first_nonvid_t = (~valid_vid_mask).to(torch.int8).argmax().to(torch.long)
        meta_vals = torch.cat(
            (
                torch.stack(
                    (
                        text_mask[:start].sum(),
                        text_mask[local].sum(),
                        text_mask.sum(),
                        ((modality < 0) | (modality > MAGI2_MODALITY_TEXT)).sum(),
                        (ids[1:] < ids[:-1]).any(),
                        (shards[:, 1:] < shards[:, :-1]).any(),
                        valid_vid_mask.sum(),
                        (valid_vid_mask[1:] != valid_vid_mask[:-1]).sum(),
                        valid_vid_mask[:1].any().to(torch.long),
                        (ids == MAGI2_MODALITY_VIDEO).sum(),
                        first_nonvid_t,
                        pad_all_text_t,
                    )
                ),
                shard_vid_counts_t,
            )
        ).tolist()
        (
            before,
            local_text,
            total_text,
            invalid,
            unsorted,
            any_shard_unsorted,
            vid_count,
            vid_trans,
            first_vid,
            local_video,
            first_nonvid,
            pad_all_text,
        ) = meta_vals[:12]
        shard_vid_counts = meta_vals[12:]
        if invalid or total_text != text.size(0):
            raise ValueError("Invalid MAGI-2 modality IDs or text row count")
        video_prefix_len = (
            int(vid_count)
            if first_vid and vid_trans == 1 and 0 < vid_count < valid
            else 0
        )
        # Preserve modality-split MXFP8 attention and MoE BF16/W8A16 non-video
        # bypass when reference images/videos follow audio/text (vid_trans == 2).
        attn_nonvideo_span: tuple[int, int] | None = None
        if video_prefix_len > 0:
            attn_nonvideo_span = (video_prefix_len, valid)
        elif first_vid and vid_trans == 2 and 0 < vid_count < valid:
            nv_start = int(first_nonvid)
            attn_nonvideo_span = (nv_start, nv_start + valid - int(vid_count))
        # _MoE exchanges only within this Ring node's EP (= Ulysses) subgroup,
        # covering global tokens [ring_rank * S_ring, (ring_rank + 1) * S_ring).
        s_ring = self.size * count
        node_lo = self.ring_rank * s_ring
        node_hi = node_lo + s_ring
        moe_video_prefix_len = 0
        moe_nonvideo_spans: tuple[tuple[int, int], ...] | None = None
        if video_prefix_len > 0:
            if node_lo < video_prefix_len < node_hi:
                moe_video_prefix_len = video_prefix_len - node_lo
            elif video_prefix_len <= node_lo and node_lo < valid:
                # Entire Ring node lies in the non-video tail.
                spans_list = []
                for u in range(self.size):
                    g = self.ring_rank * self.size + u
                    pad_g = (
                        max(0, (g + 1) * count - max(valid, g * count))
                        if pad_all_text
                        else 0
                    )
                    spans_list.append((0, count - pad_g))
                if any(lo < hi for lo, hi in spans_list):
                    moe_nonvideo_spans = tuple(spans_list)
        elif 0 < vid_count < valid:
            spans_list = []
            for u in range(self.size):
                g = self.ring_rank * self.size + u
                pad_g = (
                    max(0, (g + 1) * count - max(valid, g * count))
                    if pad_all_text
                    else 0
                )
                nv_hi = count - pad_g
                nv_lo = min(int(shard_vid_counts[g]), nv_hi)
                spans_list.append((nv_lo, nv_hi))
            if any(lo < hi for lo, hi in spans_list):
                moe_nonvideo_spans = tuple(spans_list)
        return _PackedLayout(
            count=count,
            start=start,
            text_offset=before,
            local_text=local_text,
            local_video=local_video,
            unsorted=bool(unsorted),
            video_prefix_len=video_prefix_len,
            global_unsorted=bool(any_shard_unsorted),
            has_nonvideo=int(vid_count) < valid,
            attn_nonvideo_span=attn_nonvideo_span,
            moe_nonvideo_spans=moe_nonvideo_spans,
            moe_video_prefix_len=moe_video_prefix_len,
        )

    def prepare_step_plan(
        self,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        valid: int,
        *,
        force_dense_video_ranges: Iterable[tuple[int, int]] | None = None,
    ) -> Magi2StepPlan:
        """Precompute request-invariant layout, RoPE, and text embeddings once per request."""
        layout = self._packed_layout(text, coords, modality, valid)
        count, start = layout.count, layout.start
        local = slice(start, start + count)
        ids = modality[local]
        local_text, local_video = layout.local_text, layout.local_video
        unsorted = layout.unsorted
        total = modality.size(0)
        cos, sin = _rope(coords[local], self.bands)
        text_embed = self.pre_adapter.text_embedder(
            text.narrow(0, layout.text_offset, local_text).float()
        ).bfloat16()
        if unsorted:
            perm: torch.Tensor | None = ids.argsort(stable=True)
            inv_perm: torch.Tensor | None = perm.argsort()
            sorted_ids = ids.index_select(0, perm)
        else:
            perm = None
            inv_perm = None
            sorted_ids = ids.clone()
        runs = tuple(modality_runs(sorted_ids))
        global_runs = tuple(modality_runs(modality))

        if not unsorted:
            text_start = count - local_text
            video_span: tuple[int, int] | None = (0, int(local_video))
            audio_span: tuple[int, int] | None = (int(local_video), int(text_start))
            text_span: tuple[int, int] | None = (int(text_start), count)
            video_idx = audio_idx = text_idx = None
        else:

            def _span_or_index(
                tag: int,
            ) -> tuple[tuple[int, int] | None, torch.Tensor | None]:
                idx = (ids == tag).nonzero().flatten()
                n = int(idx.numel())
                if n == 0:
                    return (0, 0), None
                lo, hi_minus_1 = torch.stack((idx[0], idx[-1])).tolist()
                hi = hi_minus_1 + 1
                if hi - lo == n:
                    return (lo, hi), None
                return None, idx.contiguous()

            video_span, video_idx = _span_or_index(MAGI2_MODALITY_VIDEO)
            audio_span, audio_idx = _span_or_index(MAGI2_MODALITY_AUDIO)
            text_span, text_idx = _span_or_index(MAGI2_MODALITY_TEXT)

        def _materialize_bcg_owned(
            t: torch.Tensor | None, *, force_copy: bool = False
        ) -> torch.Tensor | None:
            if t is None:
                return None
            # BCG readonly skipping requires non-inference versioned tensors
            # with private storage (runner checks ``not live.is_inference()``).
            if t.is_inference() or torch.is_inference_mode_enabled():
                with torch.inference_mode(False), torch.no_grad():
                    out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
                    out.copy_(t)
            else:
                out = t.clone() if force_copy else t
            self._bcg_owned_tensors[out] = True
            return out

        cos = _materialize_bcg_owned(cos)
        sin = _materialize_bcg_owned(sin)
        sorted_ids = _materialize_bcg_owned(sorted_ids)
        text_embed = _materialize_bcg_owned(text_embed)
        perm = _materialize_bcg_owned(perm)
        inv_perm = _materialize_bcg_owned(inv_perm)
        video_idx = _materialize_bcg_owned(video_idx)
        audio_idx = _materialize_bcg_owned(audio_idx)
        text_idx = _materialize_bcg_owned(text_idx)
        sol_modality_valid = _materialize_bcg_owned(modality[:valid], force_copy=True)
        sol_anchor_ranges = (
            None
            if force_dense_video_ranges is None
            else _normalize_force_dense_ranges(force_dense_video_ranges, limit=valid)
        )

        meta = _Magi2StepPlanMeta(
            total=total,
            valid=int(valid),
            count=count,
            start=start,
            unsorted=bool(unsorted),
            modality_runs=runs,
            video_span=video_span,
            audio_span=audio_span,
            text_span=text_span,
            video_prefix_len=layout.video_prefix_len,
            moe_video_prefix_len=layout.moe_video_prefix_len,
            global_unsorted=layout.global_unsorted,
            has_nonvideo=layout.has_nonvideo,
            attn_nonvideo_span=layout.attn_nonvideo_span,
            moe_nonvideo_spans=layout.moe_nonvideo_spans,
            sol_anchor_ranges=sol_anchor_ranges,
            global_modality_runs=global_runs,
        )
        asym_ctrl = getattr(self, "_sglang_asym_cache_controller", None)
        return Magi2StepPlan(
            meta=meta,
            cos=cos,
            sin=sin,
            sorted_ids=sorted_ids,
            text_embed=text_embed,
            perm=perm,
            inv_perm=inv_perm,
            video_idx=video_idx,
            audio_idx=audio_idx,
            text_idx=text_idx,
            sol_modality_valid=sol_modality_valid,
            coords=coords if asym_ctrl is not None else None,
            modality=modality if asym_ctrl is not None else None,
        )

    def _prepare_planned_input(
        self, x: torch.Tensor, time_features: torch.Tensor, plan: Magi2StepPlan
    ) -> tuple[torch.Tensor, list[tuple[str, slice | torch.Tensor]]]:
        meta = plan.meta
        cos, sin, sorted_ids = plan.cos, plan.sin, plan.sorted_ids
        perm, inv_perm = plan.perm, plan.inv_perm
        video_idx, audio_idx, text_idx = plan.video_idx, plan.audio_idx, plan.text_idx
        text_embed, sol_modality_valid = plan.text_embed, plan.sol_modality_valid
        cfg = self.config
        total, channels = x.shape
        if (
            total != meta.total
            or channels != max(cfg.num_channels_latents, cfg.audio_in_channels)
            or time_features.shape != (total, cfg.time_channel_dim)
        ):
            raise ValueError(
                "Invalid MAGI-2 packed latents, coordinates, modalities or time features"
            )
        count = meta.count
        if (
            count <= 0
            or meta.start < 0
            or meta.start + count > meta.total
            or not 0 < meta.valid <= meta.total
            or sorted_ids.shape != (count,)
            or cos.ndim < 2
            or cos.shape[0] != count
            or sin.shape != cos.shape
            or (
                sol_modality_valid is not None
                and sol_modality_valid.shape != (meta.valid,)
            )
        ):
            raise ValueError("Incomplete or inconsistent MAGI-2 step plan arguments")
        if meta.unsorted:
            if (
                perm is None
                or inv_perm is None
                or perm.shape != (count,)
                or inv_perm.shape != (count,)
            ):
                raise ValueError("Unsorted MAGI-2 step plan requires perm and inv_perm")
        elif perm is not None or inv_perm is not None:
            raise ValueError(
                "Ordered MAGI-2 step plan must not supply perm or inv_perm"
            )
        expected_counts = [0, 0, 0]
        total_run_rows = 0
        for run_start, run_len, run_mod in meta.modality_runs:
            if (
                run_start < 0
                or run_len < 0
                or run_start + run_len > count
                or not (0 <= run_mod <= MAGI2_MODALITY_TEXT)
            ):
                raise ValueError("Invalid modality_runs in MAGI-2 step plan")
            expected_counts[run_mod] += run_len
            total_run_rows += run_len
        if total_run_rows != count:
            raise ValueError("modality_runs length mismatch in MAGI-2 step plan")
        for tag, span, idx in (
            (MAGI2_MODALITY_VIDEO, meta.video_span, video_idx),
            (MAGI2_MODALITY_AUDIO, meta.audio_span, audio_idx),
            (MAGI2_MODALITY_TEXT, meta.text_span, text_idx),
        ):
            if span is None:
                if idx is None or idx.ndim != 1:
                    raise ValueError(
                        "Fragmented MAGI-2 step plan requires 1-D modality index tensor"
                    )
                actual_n = int(idx.numel())
            else:
                if not (0 <= span[0] <= span[1] <= count):
                    raise ValueError("Out-of-bounds modality span in MAGI-2 step plan")
                actual_n = span[1] - span[0]
            if actual_n != expected_counts[tag]:
                raise ValueError(
                    "Modality span/index row count mismatch in MAGI-2 step plan"
                )
        expected_text = expected_counts[MAGI2_MODALITY_TEXT]
        if text_embed.shape != (expected_text, cfg.num_stream * cfg.hidden_size):
            raise ValueError("Mismatched text_embed shape in MAGI-2 step plan")

        local = slice(meta.start, meta.start + count)
        x_local = x[local]
        rows = torch.empty(
            count,
            cfg.num_stream * cfg.hidden_size,
            device=x.device,
            dtype=torch.bfloat16,
        )
        if meta.text_span is not None:
            lo, hi = meta.text_span
            if hi > lo:
                rows[lo:hi].copy_(text_embed)
        elif text_idx is not None and text_idx.numel() > 0:
            rows.index_copy_(0, text_idx, text_embed)

        streams = []
        for span, idx, name in (
            (meta.video_span, video_idx, "video"),
            (meta.audio_span, audio_idx, "audio"),
        ):
            proj = getattr(self.pre_adapter, name + "_embedder")
            if span is not None:
                lo, hi = span
                if hi > lo:
                    sl = slice(lo, hi)
                    _project_pre_adapter(proj, x_local, rows, sl)
                    streams.append((name, sl))
            elif idx is not None and idx.numel() > 0:
                _project_pre_adapter(proj, x_local, rows, idx)
                streams.append((name, idx))

        rows[:, : cfg.time_channel_dim] = time_features[local]
        register_modality_runs(sorted_ids, list(meta.modality_runs))
        hidden = (rows if perm is None else rows.index_select(0, perm)).view(
            count, cfg.num_stream, cfg.hidden_size
        )
        return hidden, streams

    def _prepare_direct_input(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        layout: _PackedLayout,
    ):
        cfg = self.config
        count, start = layout.count, layout.start
        local = slice(start, start + count)
        ids = modality[local]
        local_text, local_video = layout.local_text, layout.local_video
        unsorted = layout.unsorted
        rows = torch.empty(
            count,
            cfg.num_stream * cfg.hidden_size,
            device=x.device,
            dtype=torch.bfloat16,
        )
        # Ordered shards have contiguous video, audio and text runs. Slices
        # let the input projection cast directly into its destination and the
        # output adapter read hidden rows without gathering another copy.
        text_start = count - local_text
        text_rows = ids == MAGI2_MODALITY_TEXT if unsorted else slice(text_start, count)
        rows[text_rows] = self.pre_adapter.text_embedder(
            text.narrow(0, layout.text_offset, local_text).float()
        ).bfloat16()
        streams = (
            (
                "video",
                ids == MAGI2_MODALITY_VIDEO if unsorted else slice(0, local_video),
            ),
            (
                "audio",
                (
                    ids == MAGI2_MODALITY_AUDIO
                    if unsorted
                    else slice(local_video, text_start)
                ),
            ),
        )
        for name, index in streams:
            proj = getattr(self.pre_adapter, name + "_embedder")
            _project_pre_adapter(proj, x[local], rows, index)
        rows[:, : cfg.time_channel_dim] = time_features[local]
        rope = _rope(coords[local], self.bands)
        # One projection per modality, including non-adjacent reference rows.
        # Only attention and the output adapter use the original sequence order.
        # Most shards already have contiguous video, audio and text runs.
        # A full slice keeps the same indexing code without per-layer gathers.
        if unsorted:
            perm = ids.argsort(stable=True)
            inv_perm = perm.argsort()
        else:
            perm = inv_perm = slice(None)
        sorted_ids = ids[perm]
        hidden = rows[perm].view(count, cfg.num_stream, cfg.hidden_size)
        return hidden, sorted_ids, rope, perm, inv_perm, streams

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        modality: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        valid: int | None = None,
        *,
        force_dense_video_ranges: Iterable[tuple[int, int]] | None = None,
        step_plan: Magi2StepPlan | None = None,
        plan_meta: _Magi2StepPlanMeta | None = None,
        plan_cos: torch.Tensor | None = None,
        plan_sin: torch.Tensor | None = None,
        plan_sorted_ids: torch.Tensor | None = None,
        plan_text_embed: torch.Tensor | None = None,
        plan_perm: torch.Tensor | None = None,
        plan_inv_perm: torch.Tensor | None = None,
        plan_video_idx: torch.Tensor | None = None,
        plan_audio_idx: torch.Tensor | None = None,
        plan_text_idx: torch.Tensor | None = None,
        plan_sol_modality_valid: torch.Tensor | None = None,
        plan_step_phase: tuple[bool, ...] = (),
    ) -> torch.Tensor:
        """Full padded rows on each rank, native ordering; text includes pad rows.

        For multi-reference requests, packing tokens in modality-grouped order
        ``[V_all | A_all | T | pad]`` keeps ``video_prefix_len == v_all`` and
        ``global_unsorted == False`` so Modality-Split MXFP8, BF16/W8A16
        non-video MoE bypass, and asymmetric ``audio_never_skip`` Cache-DiT all
        activate. Direct callers with unsorted ``modality`` remain safe: MXFP8
        attention falls back to BF16 when non-video tokens cannot be isolated,
        and asymmetric Cache-DiT falls back to modality-split TaylorSeer.
        """
        del plan_step_phase
        if self.ring_size > 1 and _is_exact_quality_request():
            raise ValueError(
                "MAGI-2 Ring Attention (ring_degree > 1) does not support "
                "quality='exact'; use quality='lossless' or quality='high'."
            )
        # BCG keeps tensors as top-level arguments for readonly input tracking.
        if step_plan is None and plan_meta is not None:
            if (
                time_features is None
                or plan_cos is None
                or plan_sin is None
                or plan_sorted_ids is None
                or plan_text_embed is None
            ):
                raise ValueError("Incomplete MAGI-2 step plan arguments")
            step_plan = Magi2StepPlan(
                meta=plan_meta,
                cos=plan_cos,
                sin=plan_sin,
                sorted_ids=plan_sorted_ids,
                text_embed=plan_text_embed,
                perm=plan_perm,
                inv_perm=plan_inv_perm,
                video_idx=plan_video_idx,
                audio_idx=plan_audio_idx,
                text_idx=plan_text_idx,
                sol_modality_valid=plan_sol_modality_valid,
            )
        total, channels = x.shape
        if step_plan is not None:
            if time_features is None:
                raise ValueError("time_features is required with step_plan")
            layout = step_plan.meta
            valid = layout.valid
            hidden, streams = self._prepare_planned_input(x, time_features, step_plan)
            sorted_ids = step_plan.sorted_ids
            rope = (step_plan.cos, step_plan.sin)
            perm = slice(None) if step_plan.perm is None else step_plan.perm
            inv_perm = slice(None) if step_plan.inv_perm is None else step_plan.inv_perm
            coords, modality = step_plan.coords, step_plan.modality
            sol_modality_valid = step_plan.sol_modality_valid
        else:
            if (
                text is None
                or coords is None
                or modality is None
                or time_features is None
                or valid is None
            ):
                raise ValueError(
                    "Invalid MAGI-2 packed latents, coordinates, modalities or time features"
                )
            cfg = self.config
            if total % self.sp_size or not 0 < valid <= total:
                raise ValueError(
                    "Expected a nonempty valid prefix padded to the SP size"
                )
            if (
                channels != max(cfg.num_channels_latents, cfg.audio_in_channels)
                or modality.shape != (total,)
                or time_features.shape != (total, cfg.time_channel_dim)
            ):
                raise ValueError(
                    "Invalid MAGI-2 packed latents, coordinates, modalities or time features"
                )
            layout = self._packed_layout(text, coords, modality, valid)
            hidden, sorted_ids, rope, perm, inv_perm, streams = (
                self._prepare_direct_input(
                    x, text, coords, modality, time_features, layout
                )
            )
            sol_modality_valid = modality[:valid]

        count, start = layout.count, layout.start
        # Keep only the current block's activation alive across the loop.
        reuse_streams = self._reuse_streams()
        sol_force_mask_cache: dict[tuple, torch.Tensor] = {}
        sol_anchor_ranges = self._resolve_sol_anchor_ranges(
            force_dense_video_ranges,
            valid=valid,
            plan_ranges=layout.sol_anchor_ranges if step_plan is not None else None,
        )
        asym_ctrl = getattr(self, "_sglang_asym_cache_controller", None)
        if asym_ctrl is not None:
            if coords is None or modality is None:
                raise RuntimeError(
                    "Asymmetric cache controller requires coords and modality in Magi2StepPlan"
                )
            asym_ctrl.begin_forward(
                coords=coords,
                modality=modality,
                valid=valid,
                video_prefix_len=layout.video_prefix_len,
                count=count,
                start=start,
                perm=perm,
                inv_perm=inv_perm,
                bands=self.bands,
                group=self.sp_group,
                size=self.sp_size,
                rank=self.sp_rank,
                rope_fn=_rope,
            )
        try:
            prefetch = self._expert_prefetch
            with (
                prefetch.run(x.device)
                if prefetch is not None
                and x.is_cuda
                and not torch.compiler.is_compiling()
                and not _is_graph_mode()
                else nullcontext()
            ):
                blocks = self.blocks
                if self._prefetched_cache_step is not None:
                    # Cache-DiT wraps the whole stack in one block during forward.
                    (cached,) = blocks
                    blocks = (partial(self._prefetched_cache_step, cached),)
                for block in blocks:
                    hidden = block(
                        hidden,
                        sorted_ids,
                        rope,
                        valid,
                        perm,
                        inv_perm,
                        reuse=reuse_streams,
                        video_prefix_len=layout.video_prefix_len,
                        moe_video_prefix_len=layout.moe_video_prefix_len,
                        sol_modality_valid=sol_modality_valid,
                        sol_force_mask_cache=sol_force_mask_cache,
                        global_unsorted=layout.global_unsorted,
                        force_dense_video_ranges=sol_anchor_ranges,
                        has_nonvideo=layout.has_nonvideo,
                        attn_nonvideo_span=layout.attn_nonvideo_span,
                        moe_nonvideo_spans=layout.moe_nonvideo_spans,
                    )
        finally:
            if asym_ctrl is not None:
                asym_ctrl.end_forward()
        if not isinstance(inv_perm, slice):
            hidden = hidden.index_select(0, inv_perm)
        flat_hidden = hidden.flatten(1)
        out = x.new_zeros(count, channels, dtype=torch.float32)
        for name, index in streams:
            proj = getattr(self.post_adapter, "final_linear_" + name)
            # Plans supply slices or integer indices, direct requests use slices or masks.
            _project_post_adapter(proj, flat_hidden, out, index, channels)
        if self.sp_size == 1:
            return out
        full = out.new_empty(total, channels)
        dist.all_gather_into_tensor(full, out, group=self.sp_group)
        return full


EntryClass = Magi2BaseDiT
