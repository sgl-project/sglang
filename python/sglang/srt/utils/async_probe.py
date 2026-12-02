"""Async invariant probes — fire device-side assertions without CPU sync.

NaN probes run when SGLANG_ENABLE_NAN_LOGITS_CHECK or SGLANG_ENABLE_ASYNC_ASSERT
is enabled. Other probes require SGLANG_ENABLE_ASYNC_ASSERT. Both flags default
off. A violation surfaces at the next CUDA sync point instead of a silent NaN
cascade or illegal-address crash.
"""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class _AsyncNanWarner:
    """One-shot NaN monitor: device-side detection lands in pinned host
    memory without any stream sync; the host reads the (slightly stale) flag
    on a later call, warns once, and stops detecting."""

    def __init__(self):
        self._dev = None
        self._host = None
        self._warned = False

    def check(self, tensor: torch.Tensor, msg: str):
        if self._warned or not tensor.is_cuda:
            return
        if self._dev is None:
            self._dev = torch.zeros(1, dtype=torch.int32, device=tensor.device)
            self._host = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        # Report a hit enqueued on an earlier step (pinned read, no sync).
        if int(self._host[0]):
            logger.warning(
                "NaN detected in %s; values were sanitized before sampling. "
                "This usually indicates numerical overflow (e.g. fp16 "
                "activations) or an upstream bug producing NaN. "
                "Logged once; further occurrences are silent.",
                msg,
            )
            self._warned = True
            return

        # Enqueue this step's detection (async, no sync).
        self._dev.add_(torch.isnan(tensor).any().to(torch.int32))
        self._host.copy_(self._dev, non_blocking=True)


_nan_warner = _AsyncNanWarner()


def maybe_warn_nan(tensor: Optional[torch.Tensor], msg: str = ""):
    """Non-fatal counterpart of maybe_detect_nan: throttled sync-free warning
    instead of crashing. Callers sanitize the tensor themselves."""
    if (
        envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        or envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
    ):
        # The hard assert path already covers detection.
        return
    if tensor is None:
        return
    _nan_warner.check(tensor, msg)


def sanitize_nan_logits(logits: torch.Tensor, msg: str = ""):
    """Detect NaN (assert when enabled, otherwise a throttled warning), then sanitize in
    place: NaN logits (e.g. fp16 activation overflow) are undefined behavior
    in sampling kernels and can come back as out-of-vocab token ids. +-1e30
    rather than dtype min/max because callers divide logits by temperature,
    which would overflow dtype min/max to +-Inf and softmax back to NaN."""
    maybe_detect_nan(logits, msg)
    if not envs.SGLANG_SANITIZE_NAN_LOGITS.get():
        return
    maybe_warn_nan(logits, msg)
    torch.nan_to_num_(logits, nan=-1e30, posinf=1e30, neginf=-1e30)


def maybe_assert_async(cond: torch.Tensor, msg: str = ""):
    if not envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        return
    torch._assert_async(cond, msg)


def maybe_assert_sum(tensor: torch.Tensor, expected: int, msg: str = "") -> None:
    if not envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        return
    torch._assert_async(tensor.sum() == expected, msg)


_NAN_CHECK_BLOCK = 1024


# Device assertions must remain enabled independently of TRITON_DEBUG.
@triton.jit(debug=True, do_not_specialize=["columns", "blocks_per_row", "stride_row"])
def _assert_no_nan_kernel(
    tensor,
    columns,
    blocks_per_row,
    stride_row,
    stride_col,
    MESSAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    row = (block // blocks_per_row).to(tl.int64)
    cols = (block % blocks_per_row).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(tensor + row * stride_row + cols * stride_col, cols < columns, 0)
    tl.device_assert(values == values, MESSAGE)


def maybe_detect_nan(tensor: Optional[torch.Tensor], msg: str = ""):
    """Async NaN check — no GPU-CPU sync, error surfaces at next sync point."""
    if not (
        envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        or envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
    ):
        return
    # A None tensor means there is nothing to probe, e.g. hidden_states on
    # capture_hidden_mode=NULL paths (STANDALONE speculative decoding).
    if tensor is None:
        return
    message = f"NaN detected! {msg}"
    contiguous = tensor.is_contiguous()
    # torch.compile can eliminate the read-only Triton call, losing its assertion.
    if torch.compiler.is_compiling() or not (
        tensor.is_cuda
        and tensor.is_floating_point()
        and (contiguous or tensor.ndim == 2)
    ):
        torch._assert_async(~torch.any(torch.isnan(tensor)), message)
        return
    if tensor.numel() == 0:
        return
    if contiguous:
        rows, columns, stride_row, stride_col = 1, tensor.numel(), 0, 1
    else:
        rows, columns = tensor.shape
        stride_row, stride_col = tensor.stride()
        if 0 < stride_row < stride_col:
            rows, columns = columns, rows
            stride_row, stride_col = stride_col, stride_row
    blocks_per_row = triton.cdiv(columns, _NAN_CHECK_BLOCK)
    _assert_no_nan_kernel[(rows * blocks_per_row,)](
        tensor,
        columns,
        blocks_per_row,
        stride_row,
        stride_col,
        message,
        _NAN_CHECK_BLOCK,
        num_warps=4,
    )


def maybe_detect_inf(tensor: Optional[torch.Tensor], msg: str = ""):
    """Async Inf check — fp16 overflow surfaces as Inf before NaN."""
    if not envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        return
    if tensor is None:
        return
    torch._assert_async(~torch.any(torch.isinf(tensor)), f"Inf detected! {msg}")


def maybe_detect_logits_inf(tensor: Optional[torch.Tensor], msg: str = ""):
    """Async +Inf check for logits, where -inf is a mask value (e.g. padded
    vocab columns) rather than an overflow."""
    if not envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        return
    if tensor is None:
        return
    torch._assert_async(~torch.any(torch.isposinf(tensor)), f"Inf detected! {msg}")


def maybe_detect_in_closed_range(
    tensor: Optional[torch.Tensor], low: float, high: float, msg: str = ""
):
    if not envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        return
    if tensor is None or tensor.numel() == 0:
        return
    torch._assert_async(
        ((tensor >= low) & (tensor <= high)).all(),
        f"value outside [{low}, {high}]: {msg}",
    )


def maybe_detect_oob(indices: Optional[torch.Tensor], low: int, high: int, msg: str):
    """Async OOB check — no GPU-CPU sync, error surfaces at next sync point.

    Low/high asserted separately so the message names which failed (low =
    negative/sentinel, high = out of range).
    """
    if not envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        return
    if indices is None or indices.numel() == 0:
        return
    torch._assert_async(
        indices.min() >= low,
        f"index < {low} (negative / unmasked sentinel?): {msg}",
    )
    torch._assert_async(
        indices.max() < high,
        f"index >= {high} (out of range): {msg}",
    )


def maybe_detect_page_aligned(
    indices: Optional[torch.Tensor], page_size: int, msg: str
):
    """Async page-alignment check on slot ids."""
    if not envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        return
    if indices is None or indices.numel() == 0 or page_size <= 1:
        return
    torch._assert_async(
        (indices % page_size == 0).all(),
        f"page-misaligned indices (page_size={page_size}): {msg}",
    )
