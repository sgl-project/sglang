"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as mhc
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as rope
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

__all__ = [
    "make_dspark_commit_kv",
    "mhc",
    "rope",
    "uses_stage_local_draft_weights",
    "stage_local_draft_weight_mapper",
    "needs_fp8_byte_gather",
    "engram_signed_root",
    "supports_engram_host_uva",
    "make_engram_offload_backend",
]


def make_dspark_commit_kv(model):
    from sglang.srt.environ import envs

    if not envs.SGLANG_NPU_DSV4_FUSED_COMMIT_KV.get():
        return None
    from sglang.srt.hardware_backend.npu.dsv4.dspark_commit import build_commit

    return build_commit(model)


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


def engram_signed_root(magnitude: torch.Tensor, dot: torch.Tensor) -> torch.Tensor:
    if dot.device.type != "npu":
        return torch.copysign(magnitude, dot)
    # Preserve 950's numeric comparison; 910 graph capture reads the FP32
    # sign bit, including negative zero, without executing copysign.
    negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
    return torch.where(negative, -magnitude, magnitude)
