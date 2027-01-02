"""A draft-private rowwise FP8 copy of the lm_head for MTP/EAGLE drafts.

The draft reads the full lm_head once per draft step, which is memory-bandwidth
bound for large-vocabulary BF16 heads during low-batch decode. Keeping a private
FP8 copy cuts draft lm_head weight bandwidth in half while leaving the target's
BF16 lm_head untouched so target verification logits remain exact.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from sglang.kernels.ops.gemm import fp8_scaled_mm
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    DERIVED_WEIGHT_COPY,
    derived_weights_region,
)
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

_FP8_MAX = 448.0
_FP8_PARAMS = ("weight", "weight_scale")
# Minimum BF16 lm_head partition size (elements) worth keeping an FP8 draft copy:
# ~256M elements (~512 MiB BF16 -> ~256 MiB FP8). Small heads are launch-bound.
_MIN_HEAD_ELEMENTS = 256 * 1024 * 1024
# Leave enough free GPU memory for activation scratch and CUDA graph capture.
_MIN_FREE_HEADROOM_BYTES = 2 * 1024 * 1024 * 1024


def fp8_draft_lm_head_applies(head: nn.Module) -> bool:
    """Dense BF16 ParallelLMHead on CUDA SM >= 8.9 (when NVFP4 draft head is unused)."""
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
    from sglang.srt.runtime_context import get_exec

    if not is_cuda():
        return False
    if get_exec().deterministic.enable_deterministic_inference:
        return False
    if not isinstance(head, ParallelLMHead):
        return False
    eligible = _fp8_shard_fits(head)
    group = head.tp_group
    if group is None or group.world_size == 1:
        return eligible

    # Vote once at initialization. Free memory can differ after KV allocation.
    vote = torch.tensor(int(eligible), device="cpu", dtype=torch.int32)
    torch.distributed.all_reduce(
        vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return bool(vote.item())


def _fp8_shard_fits(head: nn.Module) -> bool:
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    weight = getattr(head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
    ):
        return False
    if head.bias is not None:
        return False
    if should_apply_lm_head_quant_method(head, head.quant_method):
        return False
    if torch.cuda.get_device_capability(weight.device) < (8, 9):
        return False
    n, k = weight.shape
    if n % 16 != 0 or k % 16 != 0 or n * k < _MIN_HEAD_ELEMENTS:
        return False
    free_bytes, _ = torch.cuda.mem_get_info(weight.device)
    fp8_bytes = n * k + n * 4
    return free_bytes >= fp8_bytes + _MIN_FREE_HEADROOM_BYTES


@torch.no_grad()
def quantize_fp8_rowwise(
    weight: torch.Tensor, *, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] BF16 weight -> (FP8 [N, K] e4m3fn, FP32 [N, 1] rowwise scales)."""
    rows, cols = weight.shape
    qweight = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=weight.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        w = weight[start:end].float()
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        s = amax / _FP8_MAX
        scales[start:end] = s
        qweight[start:end] = (w / s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return qweight, scales


class Fp8DraftLmHeadMethod(QuantizeMethodBase):
    """Runs per-token dynamic FP8 x rowwise FP8 GEMM for the draft lm_head."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], layer.weight.shape[0]))
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        q_x, x_scale = sglang_per_token_quant_fp8(x_2d)
        out = fp8_scaled_mm(
            q_x,
            layer.weight.t(),
            x_scale,
            layer.weight_scale.t(),
            x.dtype,
            bias=bias,
        )
        return out.reshape(*orig_shape[:-1], out.shape[-1])


def make_fp8_draft_lm_head(
    source: nn.Module,
    *,
    memory_saver_adapter: Optional[TorchMemorySaverAdapter] = None,
) -> nn.Module:
    """A copy of `source` (a BF16 ParallelLMHead) whose GEMM runs rowwise FP8."""
    weight = source.weight.data
    head = copy.copy(source)
    head._parameters = {}
    head._buffers = dict(source._buffers)
    head._modules = {}
    head.quant_config = None
    with derived_weights_region(memory_saver_adapter):
        qweight, scales = quantize_fp8_rowwise(weight)
        w_param = nn.Parameter(qweight, requires_grad=False)
        s_param = nn.Parameter(scales, requires_grad=False)
        setattr(w_param, DERIVED_WEIGHT_COPY, True)
        setattr(s_param, DERIVED_WEIGHT_COPY, True)
    head.register_parameter("weight", w_param)
    head.register_parameter("weight_scale", s_param)
    head.params_dtype = weight.dtype
    head.output_size_per_partition, head.input_size_per_partition = weight.shape
    head.quant_method = Fp8DraftLmHeadMethod()
    logger.info(
        "Draft lm_head quantized to rowwise FP8 for the draft: %s rows, %.2f GB -> %.2f GB.",
        weight.shape[0],
        weight.numel() * weight.element_size() / 1e9,
        (head.weight.numel() + head.weight_scale.numel() * 4) / 1e9,
    )
    return head


@torch.no_grad()
def refresh_fp8_draft_lm_head(head: nn.Module, weight: torch.Tensor) -> None:
    """Re-quantize `weight` into `head`'s FP8 buffers in place; graphs keep pointers."""
    if tuple(weight.shape) != (
        head.output_size_per_partition,
        head.input_size_per_partition,
    ):
        raise ValueError(
            f"Draft lm_head refresh got shape {tuple(weight.shape)}, expected "
            f"{(head.output_size_per_partition, head.input_size_per_partition)}."
        )
    qweight, scales = quantize_fp8_rowwise(weight)
    head.weight.data.copy_(qweight)
    head.weight_scale.data.copy_(scales)


def refresh_fp8_draft_lm_head_from_target(
    *,
    head: nn.Module,
    target_model: nn.Module,
    hot_token_id: torch.Tensor | None,
) -> None:
    """Re-quantize the draft FP8 copy from the target's current head."""
    from sglang.srt.speculative.pp_draft_embedding import (
        resolve_target_embed_and_head,
    )

    _, weight = resolve_target_embed_and_head(target_model)
    if hot_token_id is not None:
        weight = weight[hot_token_id]
    refresh_fp8_draft_lm_head(head, weight)
