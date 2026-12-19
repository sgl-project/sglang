"""NPU fast path for an outstanding routed scale and a separate shared output."""

import torch

from sglang.srt.hardware_backend.npu.dsv4.fused_ops import get_dsv41_fused_op
from sglang.srt.hardware_backend.npu.utils import is_npu_arch22
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_context, process_model_config


def try_merge_routed_experts(
    shared: torch.Tensor, routed: torch.Tensor, scale: float
) -> bool:
    """Update shared only for small A3 graphs matching BF16 add_(alpha=scale).

    Native add_ wins in eager mode and for large batches. Other architectures
    need independent verification of scalar and product rounding.
    """
    if torch.compiler.is_compiling() or not get_is_capture_mode():
        return False
    if (
        shared.ndim != 2
        or not 1 <= shared.shape[0] <= 256
        or shared.shape[1] not in (4096, 5120)
        or routed.shape != shared.shape
        or shared.dtype != torch.bfloat16
        or routed.dtype != torch.bfloat16
        or shared.device != routed.device
        or not shared.is_contiguous()
        or not routed.is_contiguous()
        or shared.requires_grad
        or routed.requires_grad
        or type(scale) not in (int, float)
        or not abs(scale) <= torch.finfo(torch.bfloat16).max
        or not is_npu_arch22()
    ):
        return False
    merge = get_dsv41_fused_op(shared.device.type, "moe", "merge_routed_experts_")
    if merge is None or not get_context().is_config_namespace_published("model"):
        return False
    config = getattr(process_model_config(), "hf_config", None)
    if (
        getattr(config, "model_type", None) != "deepseek_v41"
        or abs(shared.data_ptr() - routed.data_ptr()) < shared.nbytes
    ):
        return False
    merge(shared, routed, scale)
    return True
