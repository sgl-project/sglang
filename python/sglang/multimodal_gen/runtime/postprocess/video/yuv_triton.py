# SPDX-License-Identifier: Apache-2.0
"""Fused CUDA/Triton RGB [0, 1] -> YUV420p uint8 conversion for video encoding.

Matches ``(frames * 255).clamp(0, 255).to(torch.uint8)`` followed by FFmpeg
``libswscale`` BT.601 studio-range 16-bit fixed-point ``rgb24 -> yuv420p``
conversion (Y in [16, 235], U/V in [16, 240], 2x2 chroma box downsampling).
Performing the conversion on GPU halves host D2H DMA bandwidth (1.5 vs 3.0
bytes/pixel) and eliminates CPU ``swscale`` overhead inside ``ffmpeg``.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _rgb_to_yuv420p_kernel(
        r_ptr,
        g_ptr,
        b_ptr,
        out_ptr,
        stride_t: tl.int64,
        stride_h: tl.int64,
        stride_w: tl.int64,
        W: tl.int64,
        half_w: tl.int64,
        y_plane_size: tl.int64,
        uv_plane_size: tl.int64,
        frame_bytes: tl.int64,
        BLOCK_HALF_W: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        yh = tl.program_id(1).to(tl.int64)
        bw = tl.program_id(2).to(tl.int64)

        BLOCK_W: tl.constexpr = BLOCK_HALF_W * 2
        w_offs = bw * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        w_mask = w_offs < W

        h0 = yh * 2
        h1 = h0 + 1

        base = t * stride_t + w_offs * stride_w
        off0 = base + h0 * stride_h
        off1 = base + h1 * stride_h

        # Truncate to uint8 first to match (frames * 255).clamp(0, 255).to(uint8)
        # before applying libswscale exact 16-bit fixed-point BT.601 coefficients.
        r0 = (
            tl.clamp(
                tl.load(r_ptr + off0, mask=w_mask, other=0.0).to(tl.float32) * 255.0,
                0.0,
                255.0,
            )
            .to(tl.uint8)
            .to(tl.int32)
        )
        g0 = (
            tl.clamp(
                tl.load(g_ptr + off0, mask=w_mask, other=0.0).to(tl.float32) * 255.0,
                0.0,
                255.0,
            )
            .to(tl.uint8)
            .to(tl.int32)
        )
        b0 = (
            tl.clamp(
                tl.load(b_ptr + off0, mask=w_mask, other=0.0).to(tl.float32) * 255.0,
                0.0,
                255.0,
            )
            .to(tl.uint8)
            .to(tl.int32)
        )

        r1 = (
            tl.clamp(
                tl.load(r_ptr + off1, mask=w_mask, other=0.0).to(tl.float32) * 255.0,
                0.0,
                255.0,
            )
            .to(tl.uint8)
            .to(tl.int32)
        )
        g1 = (
            tl.clamp(
                tl.load(g_ptr + off1, mask=w_mask, other=0.0).to(tl.float32) * 255.0,
                0.0,
                255.0,
            )
            .to(tl.uint8)
            .to(tl.int32)
        )
        b1 = (
            tl.clamp(
                tl.load(b_ptr + off1, mask=w_mask, other=0.0).to(tl.float32) * 255.0,
                0.0,
                255.0,
            )
            .to(tl.uint8)
            .to(tl.int32)
        )

        # Coalesced Y stores for row h0 and row h1
        y0 = tl.clamp(
            ((16829 * r0 + 33039 * g0 + 6416 * b0 + 32768) >> 16) + 16,
            16,
            235,
        ).to(tl.uint8)
        y1 = tl.clamp(
            ((16829 * r1 + 33039 * g1 + 6416 * b1 + 32768) >> 16) + 16,
            16,
            235,
        ).to(tl.uint8)

        out_frame = out_ptr + t * frame_bytes
        tl.store(out_frame + h0 * W + w_offs, y0, mask=w_mask)
        tl.store(out_frame + h1 * W + w_offs, y1, mask=w_mask)

        # Exact 2x2 integer sums for chroma downsampling (shift by 18 = 16 + 2)
        r_sum_h = tl.reshape(r0 + r1, [BLOCK_HALF_W, 2])
        g_sum_h = tl.reshape(g0 + g1, [BLOCK_HALF_W, 2])
        b_sum_h = tl.reshape(b0 + b1, [BLOCK_HALF_W, 2])
        r_even, r_odd = tl.split(r_sum_h)
        g_even, g_odd = tl.split(g_sum_h)
        b_even, b_odd = tl.split(b_sum_h)

        r4 = r_even + r_odd
        g4 = g_even + g_odd
        b4 = b_even + b_odd

        u = tl.clamp(
            ((-9714 * r4 - 19070 * g4 + 28784 * b4 + 131072) >> 18) + 128,
            16,
            240,
        ).to(tl.uint8)
        v = tl.clamp(
            ((28784 * r4 - 24103 * g4 - 4681 * b4 + 131072) >> 18) + 128,
            16,
            240,
        ).to(tl.uint8)

        uv_w = bw * BLOCK_HALF_W + tl.arange(0, BLOCK_HALF_W).to(tl.int64)
        uv_mask = uv_w < half_w
        uv_off = yh * half_w + uv_w
        tl.store(out_frame + y_plane_size + uv_off, u, mask=uv_mask)
        tl.store(out_frame + y_plane_size + uv_plane_size + uv_off, v, mask=uv_mask)


def rgb_to_yuv420p_uint8(frames: torch.Tensor) -> torch.Tensor:
    """Convert ``[3, T, H, W]`` RGB frames in ``[0, 1]`` to ``[T, H*W*3//2]`` YUV420p uint8.

    Requires even ``H`` and ``W``. Uses a single-pass fused Triton kernel on
    CUDA when available and falls back to PyTorch otherwise.
    """
    if frames.ndim != 4 or frames.shape[0] != 3:
        raise ValueError(f"Expected [3, T, H, W] frames, got {tuple(frames.shape)}")
    _, num_frames, height, width = frames.shape
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            f"YUV420p requires even height and width, got {height}x{width}"
        )

    y_plane = height * width
    half_h = height // 2
    half_w = width // 2
    uv_plane = half_h * half_w
    frame_bytes = y_plane + 2 * uv_plane
    out = torch.empty(
        (num_frames, frame_bytes), dtype=torch.uint8, device=frames.device
    )
    if num_frames == 0 or y_plane == 0:
        return out

    if _HAS_TRITON and frames.is_cuda:
        r, g, b = frames[0], frames[1], frames[2]
        block_half_w = 128
        grid = (num_frames, half_h, triton.cdiv(half_w, block_half_w))
        with torch.cuda.device(frames.device):
            _rgb_to_yuv420p_kernel[grid](
                r,
                g,
                b,
                out,
                r.stride(0),
                r.stride(1),
                r.stride(2),
                width,
                half_w,
                y_plane,
                uv_plane,
                frame_bytes,
                BLOCK_HALF_W=block_half_w,
            )
        return out

    # Pure PyTorch fallback (CPU / non-Triton devices) — bit-exact to Triton kernel.
    rgb = (frames.float() * 255.0).clamp_(0.0, 255.0).to(torch.uint8).to(torch.int32)
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = (
        (((16829 * r + 33039 * g + 6416 * b + 32768) >> 16) + 16)
        .clamp_(16, 235)
        .to(torch.uint8)
    )
    r4 = r.view(num_frames, half_h, 2, half_w, 2).sum(dim=(2, 4))
    g4 = g.view(num_frames, half_h, 2, half_w, 2).sum(dim=(2, 4))
    b4 = b.view(num_frames, half_h, 2, half_w, 2).sum(dim=(2, 4))
    u = (
        (((-9714 * r4 - 19070 * g4 + 28784 * b4 + 131072) >> 18) + 128)
        .clamp_(16, 240)
        .to(torch.uint8)
    )
    v = (
        (((28784 * r4 - 24103 * g4 - 4681 * b4 + 131072) >> 18) + 128)
        .clamp_(16, 240)
        .to(torch.uint8)
    )
    out[:, :y_plane] = y.reshape(num_frames, y_plane)
    out[:, y_plane : y_plane + uv_plane] = u.reshape(num_frames, uv_plane)
    out[:, y_plane + uv_plane :] = v.reshape(num_frames, uv_plane)
    return out
