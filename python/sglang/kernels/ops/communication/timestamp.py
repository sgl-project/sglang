"""Stream-ordered timestamps for communication diagnostics."""

import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer


@triton.jit
def _record_timestamp(output, index: tl.constexpr, start_window: tl.constexpr):
    now = globaltimer()
    if start_window:
        previous_end = tl.load(output + index + 1)
        tl.store(output + index + 2, tl.where(previous_end > 0, now - previous_end, 0))
    tl.store(output + index, now)


def record_timestamp(output, index: int, *, start_window: bool = False):
    _record_timestamp[(1,)](output, index, start_window, num_warps=1)
