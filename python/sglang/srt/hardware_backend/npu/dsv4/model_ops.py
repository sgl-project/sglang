"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

import math

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as mhc
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as rope
from sglang.srt.hardware_backend.npu.dsv4.fused_ops import get_dsv41_fused_op
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.runtime_context import get_context, process_model_config

__all__ = [
    "mhc",
    "rope",
    "uses_stage_local_draft_weights",
    "stage_local_draft_weight_mapper",
    "needs_fp8_byte_gather",
    "try_engram_gate",
    "engram_signed_root",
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


def _engram_op(device_type: str, group: str, name: str):
    operator = get_dsv41_fused_op(device_type, group, name)
    if operator is None or not get_context().is_config_namespace_published("model"):
        return None
    config = getattr(process_model_config(), "hf_config", None)
    if getattr(config, "model_type", None) != "deepseek_v41":
        return None
    return operator


def try_engram_gate(
    residual: torch.Tensor,
    key_value: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: torch.Tensor | None,
    image_token_id: int | None,
    gate_basis: torch.Tensor | None,
) -> torch.Tensor | None:
    """Rotate the gate query only, preserving the original residual and value."""
    operator = _engram_op(residual.device.type, "activation", "engram_gate")
    if operator is None or residual.ndim != 3 or residual.dtype != torch.bfloat16:
        return None
    tokens, copies, width = residual.shape
    if (
        not 1024 <= width <= 8192
        or width % 1024
        or copies == 0
        or key_value.shape != (tokens, (copies + 1) * width)
        or key_value.dtype != residual.dtype
        or type(eps) not in (int, float)
        or not math.isfinite(eps)
        or eps <= 0
        or type(clamp_value) not in (int, float)
        or not math.isfinite(clamp_value)
        or clamp_value < 0
    ):
        return None
    for gain in (query_weight, key_weight):
        if gain.shape != (copies, width) or gain.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            return None
    if (input_ids is None) != (image_token_id is None):
        return None
    if input_ids is not None and (
        input_ids.shape != (tokens,)
        or input_ids.dtype not in (torch.int32, torch.int64)
        or type(image_token_id) is not int
        or not 0 <= image_token_id < 2**31
    ):
        return None
    for tensor in (residual, key_value, query_weight, key_weight, input_ids):
        if tensor is not None and (
            not tensor.is_contiguous()
            or tensor.device != residual.device
            or tensor.requires_grad
        ):
            return None
    query = None
    if gate_basis is not None:
        if (
            gate_basis.shape != (width, width)
            or gate_basis.dtype != torch.float32
            or gate_basis.device != residual.device
            or gate_basis.requires_grad
        ):
            return None
        query = (residual.float() @ gate_basis.T).contiguous()
        if query.dtype != torch.float32:
            return None
    return operator(
        residual,
        key_value,
        query_weight,
        key_weight,
        eps,
        clamp_value,
        query=query,
        input_ids=input_ids,
        image_token_id=image_token_id,
    )


def engram_signed_root(magnitude: torch.Tensor, dot: torch.Tensor) -> torch.Tensor:
    if dot.device.type != "npu":
        return torch.copysign(magnitude, dot)
    # Preserve 950's numeric comparison; 910 graph capture reads the FP32
    # sign bit, including negative zero, without executing copysign.
    negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
    return torch.where(negative, -magnitude, magnitude)
