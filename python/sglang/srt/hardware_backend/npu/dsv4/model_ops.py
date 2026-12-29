"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

import torch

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
    "prepare_engram_gate",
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


class _EngramGate:
    def __init__(self, gate_fwd, weight, eps, clamp_value, image_token_id):
        self.gate_fwd = gate_fwd
        self.weight = weight
        self.eps = eps
        self.clamp_value = clamp_value
        self.image_token_id = image_token_id

    def __call__(self, x, kv, image_ids):
        if (
            x.dtype != torch.bfloat16
            or kv.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not kv.is_contiguous()
        ):
            return None
        mask = None if image_ids is None else image_ids == self.image_token_id
        return self.gate_fwd(
            x,
            kv.unflatten(-1, (5, self.weight.shape[1])),
            self.weight,
            None,
            self.eps,
            self.clamp_value,
            save_for_backward=False,
            image_token_mask=mask,
        )[0]


@torch.inference_mode()
def prepare_engram_gate(q_weight, k_weight, eps, clamp_value, image_token_id, gate):
    if q_weight.device.type != "npu" or not is_npu_arch35():
        return None
    copies, width = q_weight.shape
    if (
        copies != 4
        or width % 128
        or q_weight.dtype != torch.bfloat16
        or k_weight.dtype != torch.bfloat16
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
    ):
        return None
    try:
        from sgl_kernel_npu.operators.engram import engram_gate_fwd, fused_weight
        from sgl_kernel_npu.operators.utils.tilelang_utils import (
            tilelang_arch35_api_ready,
        )
    except ImportError:
        # Older kernel wheels do not export the Engram operators.
        return None
    if not tilelang_arch35_api_ready():
        return None

    weight = fused_weight(q_weight, k_weight)
    if gate is not None and gate.weight.device == weight.device:
        # Graph replay reads the original allocation even after a direct weight update.
        gate.weight.copy_(weight)
        return gate

    gate = _EngramGate(engram_gate_fwd, weight, eps, clamp_value, image_token_id)
    # The JIT specializes on mask presence and width, with a dynamic token count.
    image_ids = (
        None if image_token_id is None else q_weight.new_zeros(1, dtype=torch.int32)
    )
    gate(
        q_weight.new_zeros((1, copies, width)),
        q_weight.new_zeros((1, 5 * width)),
        image_ids,
    )
    return gate


def engram_signed_root(magnitude: torch.Tensor, dot: torch.Tensor) -> torch.Tensor:
    if dot.device.type != "npu":
        return torch.copysign(magnitude, dot)
    # Preserve 950's numeric comparison; 910 graph capture reads the FP32
    # sign bit, including negative zero, without executing copysign.
    negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
    return torch.where(negative, -magnitude, magnitude)
