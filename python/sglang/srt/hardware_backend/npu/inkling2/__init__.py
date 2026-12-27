"""Ascend NPU kernels and execution paths for Inkling-2 models."""

from sglang.srt.hardware_backend.npu.inkling2.attention import (
    forward as attention_forward,
)
from sglang.srt.hardware_backend.npu.inkling2.moe import (
    experts_forward,
    gate_forward,
    moe_forward,
    prepare_experts,
)
from sglang.srt.hardware_backend.npu.inkling2.ops import (
    block_attn_res,
    compute_log_scaling_tau,
    fused_capped_swiglu,
    gate_sink,
    message_controllers,
    qk_l2_clip,
    residual_add,
    rms_norm,
    short_convolution,
)

__all__ = [
    "attention_forward",
    "block_attn_res",
    "compute_log_scaling_tau",
    "experts_forward",
    "fused_capped_swiglu",
    "gate_forward",
    "gate_sink",
    "message_controllers",
    "moe_forward",
    "prepare_experts",
    "qk_l2_clip",
    "residual_add",
    "rms_norm",
    "short_convolution",
]
