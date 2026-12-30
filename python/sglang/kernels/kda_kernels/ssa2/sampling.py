# SPDX-License-Identifier: Apache-2.0
"""F sampling in the original token order, before the window-local sort."""

import triton
import triton.language as tl


@triton.jit
def sample_group(start, head, C: tl.constexpr, FRAME_TOKENS: tl.constexpr):
    # Each stratum starts at K16 group `start`. Use group units when exact.
    if FRAME_TOKENS % 16 == 0:
        groups: tl.constexpr = FRAME_TOKENS // 16
        frame = start // groups
        span = (start % groups) // 16
    else:
        offset = start * 16
        frame = offset // FRAME_TOKENS
        span = (offset % FRAME_TOKENS) // 256
    rot = (5 * frame + 3 * span + 7 * head) % 16
    side = rot // 8
    return start + (side * 8 + (rot + 3 * side) % 8) % tl.minimum(16, C - start)
