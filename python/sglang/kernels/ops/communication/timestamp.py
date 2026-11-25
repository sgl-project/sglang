"""Stream-ordered timestamps for communication diagnostics."""

import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer


@triton.jit
def _record_timestamp(output, index: tl.constexpr):
    tl.store(output + index, globaltimer())


def record_timestamp(output, index: int):
    _record_timestamp[(1,)](output, index, num_warps=1)
