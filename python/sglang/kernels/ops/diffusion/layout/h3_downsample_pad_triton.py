# SPDX-License-Identifier: Apache-2.0
"""Bit-exact MiniMax H3 encoder padding on contiguous BCTHW tensors.

Copy the input, reflect one bottom/right pixel and prepend two zero frames.
Tested against torch.nn.functional.pad on single-frame, rectangular and
multi-frame inputs, including a 17-frame 256 x 256 BF16 encoder tile.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "H", "W"])
def _h3_downsample_pad(X, Y, T, H, W, BLOCK: tl.constexpr):
    # Assign each block to a single output frame, including the two zero planes.
    plane_size = (H + 1) * (W + 1)
    blocks = (plane_size - 1) // BLOCK + 1
    pid = tl.program_id(0)
    plane = pid // blocks
    pixel = (pid % blocks) * BLOCK + tl.arange(0, BLOCK)
    # Keep per-plane arithmetic in int32, widening before any volume offset.
    dst = Y + plane.to(tl.int64) * plane_size + pixel
    mask = pixel < plane_size
    frame = plane % (T + 2) - 2
    if frame < 0:
        tl.store(dst, 0, mask=mask)
    else:
        row = pixel // (W + 1)
        col = pixel % (W + 1)
        row = tl.where(row == H, H - 2, row)
        col = tl.where(col == W, W - 2, col)
        src_plane = (plane // (T + 2) * T + frame).to(tl.int64)
        src = src_plane * H * W + row * W + col
        tl.store(dst, tl.load(X + src, mask=mask), mask=mask)


def h3_downsample_pad(x: torch.Tensor) -> torch.Tensor:
    """Pad BCTHW for a causal H3 stride-two spatial downsample."""
    if not (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.ndim == 5
        and x.is_contiguous()
        and x.numel() > 0
        and min(x.shape[-2:]) > 1
    ):
        raise ValueError("expected contiguous CUDA FP16/BF16/FP32 BCTHW with H,W > 1")
    b, c, t, h, w = x.shape
    if (h + 1) * (w + 1) >= 2**31:
        raise ValueError("padded H3 frame must fit in a signed 32-bit index")
    out = x.new_empty((b, c, t + 2, h + 1, w + 1))
    block = 512
    grid = (b * c * (t + 2) * triton.cdiv((h + 1) * (w + 1), block),)
    with torch.cuda.device(x.device):
        _h3_downsample_pad[grid](x, out, t, h, w, block)
    return out
