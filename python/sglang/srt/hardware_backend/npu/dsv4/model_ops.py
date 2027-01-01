"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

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
    "engram_signed_root",
    "supports_engram_host_uva",
    "make_engram_offload_backend",
    "try_engram_verify_hash",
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


def engram_signed_root(magnitude: torch.Tensor, dot: torch.Tensor) -> torch.Tensor:
    if dot.device.type != "npu":
        return torch.copysign(magnitude, dot)
    # Preserve 950's numeric comparison; 910 graph capture reads the FP32
    # sign bit, including negative zero, without executing copysign.
    negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
    return torch.where(negative, -magnitude, magnitude)


def try_engram_verify_hash(
    hasher,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    mm_pad_shift: int,
) -> torch.Tensor | None:
    """Hash fixed-width verification blocks without committing any history."""
    operator = _engram_op(input_ids.device.type, "embedding", "engram_verify_hash")
    if operator is None:
        return None
    batch = req_slots.numel()
    history = hasher.history
    if (
        hasher.max_ngram_size != 4
        or not 4 * batch <= input_ids.numel() <= 8 * batch
        or positions.shape != input_ids.shape
        or history.shape[1:] != (3,)
        or history.dtype != torch.int32
        or hasher.multipliers.shape != (2, 4)
        or hasher.primes.shape != (2, 3, 8)
        or hasher.offsets.shape != (2, 24)
    ):
        return None
    vectors = (input_ids, positions, req_slots)
    tables = (hasher.token_map, hasher.multipliers, hasher.primes, hasher.offsets)
    if (
        any(
            vector.ndim != 1 or vector.dtype not in (torch.int32, torch.int64)
            for vector in vectors
        )
        or any(table.dtype != torch.int64 for table in tables)
        or any(
            not tensor.is_contiguous() or tensor.device != input_ids.device
            for tensor in (*vectors, history, *tables)
        )
    ):
        return None
    return operator(
        *vectors,
        history,
        *tables,
        hasher.pad_id,
        image_token_id=hasher.image_token_id,
        mm_pad_shift=mm_pad_shift,
    )
