# SPDX-License-Identifier: Apache-2.0
"""Spatial-only depthwise convolution for VDN-H3 on SM100."""

import torch
import triton
import triton.language as tl


@triton.jit
def _register_window_5x5(
    X,
    W,
    Y,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    C: tl.constexpr,
    STRIDE: tl.constexpr,
    R: tl.constexpr,
    GROUPS: tl.constexpr,
    COLS: tl.constexpr,
    BC: tl.constexpr,
):
    NX: tl.constexpr = triton.cdiv(WIDTH, GROUPS * COLS)
    NY: tl.constexpr = triton.cdiv(H, R)

    tile = tl.program_id(0)
    frame = tile // (NX * NY)
    y0 = (tile // NX % NY) * R
    x0 = (tile % NX * GROUPS + tl.arange(0, GROUPS)) * COLS
    c = tl.program_id(1) * BC + tl.arange(0, BC)

    zeros = ()
    for col in tl.static_range(COLS):
        zeros += (tl.full((GROUPS, BC), 0, tl.float32),)

    acc = ()
    for r in tl.static_range(R):
        acc += (zeros,)

    for source_row in tl.static_range(R + 4):
        y = y0 + source_row - 2
        row = (frame * H * WIDTH + y * WIDTH).to(tl.int64) * STRIDE
        mask = (y >= 0) & (y < H) & (c[None, :] < C)

        window = ()
        for col in tl.static_range(COLS - 1):
            x = x0 + col - 2
            window += (
                tl.load(
                    X + row + x[:, None] * STRIDE + c[None, :],
                    mask & (x[:, None] >= 0) & (x[:, None] < WIDTH),
                    other=0,
                ),
            )

        for kx in tl.static_range(5):
            x = x0 + kx + COLS - 3
            window += (
                tl.load(
                    X + row + x[:, None] * STRIDE + c[None, :],
                    mask & (x[:, None] >= 0) & (x[:, None] < WIDTH),
                    other=0,
                ),
            )

            for r in tl.static_range(R):
                if r <= source_row and source_row < r + 5:
                    ky = source_row - r
                    weight = tl.load(
                        W + c * 25 + ky * 5 + kx,
                        c < C,
                        other=0,
                    ).to(tl.float32)

                    updated = ()
                    for col in tl.static_range(COLS):
                        updated += (
                            tl.fma(
                                window[col].to(tl.float32),
                                weight[None, :],
                                acc[r][col],
                            ),
                        )
                    acc = acc[:r] + (updated,) + acc[r + 1 :]

            window = window[1:]

    for r in tl.static_range(R):
        for col in tl.static_range(COLS):
            x = x0 + col
            p = frame * H * WIDTH + (y0 + r) * WIDTH + x
            tl.store(
                Y + p[:, None].to(tl.int64) * C + c[None, :],
                acc[r][col],
                (y0 + r < H) & (x[:, None] < WIDTH) & (c[None, :] < C),
            )


def vdn_spatial_conv(tokens, weight, frames, grid_h, grid_w):
    channels = tokens.shape[1] * tokens.shape[2]
    rows, groups, cols, block_channels = 12, 2, 3, 32

    output = torch.empty(
        (frames, grid_h * grid_w, channels),
        device=tokens.device,
        dtype=tokens.dtype,
    )

    grid = (
        frames * triton.cdiv(grid_h, rows) * triton.cdiv(grid_w, groups * cols),
        triton.cdiv(channels, block_channels),
    )

    with torch.cuda.device(tokens.device):
        _register_window_5x5[grid](
            tokens,
            weight,
            output,
            grid_h,
            grid_w,
            channels,
            tokens.stride(0),
            rows,
            groups,
            cols,
            block_channels,
            num_warps=2,
            num_stages=1,
            maxnreg=128,
        )

    return output
