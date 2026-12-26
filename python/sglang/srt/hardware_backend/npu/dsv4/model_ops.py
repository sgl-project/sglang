"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

import functools
import math

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as mhc
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as rope
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

__all__ = [
    "mhc",
    "rope",
    "uses_stage_local_draft_weights",
    "stage_local_draft_weight_mapper",
    "needs_fp8_byte_gather",
    "engram_signed_root",
    "is_engram_tilelang_enabled",
    "try_engram_gate_fwd",
    "try_engram_fused_weight",
    "supports_engram_host_uva",
    "make_engram_offload_backend",
]


def uses_stage_local_draft_weights() -> bool:
    # The 910 export carries MTP-local QuaRot embedding/head weights;
    # the native 950 draft shares the target vocabulary.
    return not is_npu_arch35()


def stage_local_draft_weight_mapper():
    from sglang.srt.layers.quantization.modelslim.modelslim import (
        remap_dspark_weight_name_npu,
    )

    return remap_dspark_weight_name_npu


def needs_fp8_byte_gather() -> bool:
    # Ascend 950 implements neither FP8 indexing nor the E8M0 cast.
    return is_npu_arch35()


def supports_engram_host_uva() -> bool:
    # The per-rank host mapping is A2-only; A3 uses the shared mapped pool.
    return 220 <= torch.npu.get_soc_version() < 230


def make_engram_offload_backend(layout, dim: int, layer_id: int, weight_dtype):
    from sglang.srt.hardware_backend.npu.modules.engram_offload import (
        NpuEngramOffloadBackend,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    if weight_dtype == torch.uint8:
        raise ValueError("NPU Engram offload supports INT8/FP8 tables, not MXFP4")
    if weight_dtype == torch.int8 and not is_npu_arch22():
        # Only the arch22 mapped lookup accepts offloaded INT8 codes.
        raise ValueError("INT8 Engram requires device-local table shards")
    assert layout is not None, "NPU Engram offload requires the layer's EngramLayout"
    return NpuEngramOffloadBackend(layout, dim, layer_id, weight_dtype)


@functools.lru_cache(maxsize=None)
def _resolve_engram_tilelang_op(name):
    try:
        from sgl_kernel_npu.operators import engram as engram_ops
        from sgl_kernel_npu.operators.utils.registry import (
            UnsupportedGenerationError,
            get_impl,
        )
        from sgl_kernel_npu.operators.utils.tilelang_utils import (
            tilelang_arch35_api_ready,
        )
    except ImportError:
        return None
    if not tilelang_arch35_api_ready():
        return None
    operator = getattr(engram_ops, name, None)
    if operator is None:
        return None
    try:
        get_impl(operator, "auto")
    except UnsupportedGenerationError:
        return None
    return operator


def _engram_tilelang_op(name):
    """Resolve an optional Engram operator only on arch35 NPU with TileLang enabled."""
    if not envs.SGLANG_NPU_ENGRAM_TILELANG.get() or not is_npu_arch35():
        return None
    return _resolve_engram_tilelang_op(name)


def is_engram_tilelang_enabled() -> bool:
    """Return True when the arch35 Engram TileLang path is enabled and ready."""
    return _engram_tilelang_op("engram_gate_fwd") is not None


def try_engram_gate_fwd(
    x: torch.Tensor,
    kv: torch.Tensor,
    weight_fused: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: torch.Tensor | None,
    image_token_id: int | None,
    gate_basis: torch.Tensor | None,
) -> torch.Tensor | None:
    """Run the TileLang Engram gate forward when its layout contract holds."""
    if gate_basis is not None or x.device.type != "npu":
        return None
    operator = _engram_tilelang_op("engram_gate_fwd")
    if operator is None:
        return None
    if x.ndim != 3 or x.shape[1] != 4:
        return None
    tokens, _, width = x.shape
    if (
        width <= 0
        or width % 128
        or x.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or kv.shape != (tokens, 5 * width)
        or weight_fused.dtype != torch.float32
        or weight_fused.shape != (4, width)
        or type(eps) not in (int, float)
        or not math.isfinite(eps)
        or eps <= 0
        or type(clamp_value) not in (int, float)
        or not math.isfinite(clamp_value)
        or clamp_value < 0
    ):
        return None
    if input_ids is not None and image_token_id is None:
        return None
    if input_ids is not None and (
        input_ids.shape != (tokens,)
        or input_ids.dtype not in (torch.int32, torch.int64)
        or type(image_token_id) is not int
        or not 0 <= image_token_id < 2**31
    ):
        return None
    for tensor in (x, kv, weight_fused):
        if (
            not tensor.is_contiguous()
            or tensor.device != x.device
            or tensor.requires_grad
        ):
            return None
    if input_ids is not None and (
        not input_ids.is_contiguous()
        or input_ids.device != x.device
        or input_ids.requires_grad
    ):
        return None
    image_mask = (
        None if input_ids is None else (input_ids == image_token_id).contiguous()
    )
    return operator(
        x,
        kv.view(tokens, 5, width),
        weight_fused,
        None,
        float(eps),
        float(clamp_value),
        save_for_backward=False,
        image_token_mask=image_mask,
        inplace=False,
    )[0]


def try_engram_fused_weight(
    weight_hidden: torch.Tensor, weight_embed: torch.Tensor
) -> torch.Tensor | None:
    """Run the TileLang Engram gate-weight product when the layout contract holds."""
    if weight_hidden.device.type != "npu":
        return None
    operator = _engram_tilelang_op("fused_weight")
    if operator is None:
        return None
    if (
        weight_hidden.ndim != 2
        or weight_hidden.shape != weight_embed.shape
        or weight_hidden.shape[1] % 128
        or weight_hidden.dtype != torch.bfloat16
        or weight_embed.dtype != torch.bfloat16
    ):
        return None
    for tensor in (weight_hidden, weight_embed):
        if (
            not tensor.is_contiguous()
            or tensor.device != weight_hidden.device
            or tensor.requires_grad
        ):
            return None
    return operator(weight_hidden, weight_embed)


def engram_signed_root(magnitude: torch.Tensor, dot: torch.Tensor) -> torch.Tensor:
    if dot.device.type != "npu":
        return torch.copysign(magnitude, dot)
    # Preserve 950's numeric comparison; 910 graph capture reads the FP32
    # sign bit, including negative zero, without executing copysign.
    negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
    return torch.where(negative, -magnitude, magnitude)
