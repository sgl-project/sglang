"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

from contextlib import contextmanager, nullcontext

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as mhc
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as rope
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

__all__ = [
    "mhc",
    "rope",
    "get_decoder_tail_graph_config",
    "uses_stage_local_draft_weights",
    "stage_local_draft_weight_mapper",
    "needs_fp8_byte_gather",
    "engram_signed_root",
    "supports_engram_host_uva",
    "make_engram_offload_backend",
]


@contextmanager
def _allgather_tail_graph_scope():
    from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
    from sglang.srt.runtime_context import get_forward

    # The outer batch describes unpadded prefill rows, including empty ranks.
    # Let Ascend AllGather use the fixed local bucket size on every rank.
    with (
        get_forward().scoped(forward_batch=None),
        prefill_graph_scope(full_graph=False),
    ):
        yield


def get_decoder_tail_graph_config(max_rows: int, row_step: int):
    """Return the bucket limit and scope factory for static MoE communication."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_ascend_ops_config
    from sglang.srt.runtime_context import get_flags, get_parallel, get_schedule

    if get_flags().capture.enable_torch_compile:
        return None
    backend = get_moe_a2a_backend()
    if backend.is_none():
        return (max_rows, nullcontext) if get_parallel().attn_dp_size == 1 else None
    if backend.is_ascend_ops() and get_moe_ascend_ops_config().prefill == "allgather":
        # AllGather pads every rank to the largest bucket, including idle ranks.
        # Default to two SWA windows and never capture unreachable request counts.
        if not envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS.is_set():
            max_rows = min(max_rows, 2 * row_step)
        if limit := get_schedule().prefill_max_requests:
            max_rows = min(max_rows, limit * row_step)
        return max_rows, _allgather_tail_graph_scope
    return None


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
