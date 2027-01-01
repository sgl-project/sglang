# SPDX-License-Identifier: Apache-2.0
"""
GPU DCT-II / IDCT-II via torch.fft — no CPU↔GPU transfers.

Algorithm: Makhoul (1980) "A fast cosine transform in one and two dimensions",
adapted for PyTorch. Operates on the last two spatial dims; input can be any
shape (..., H, W).
"""

import math

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

# ---------------------------------------------------------------------------
# 1-D DCT-II / IDCT-II (ortho-normalized, operates on last dim)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _idct_pack_half_kernel(
        x_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        scale_0: float,
        scale_1: float,
        angle_step: float,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        k = tile * BLOCK + tl.arange(0, BLOCK)
        mask = k < K

        row_in = x_ptr + row * N
        row_out = out_ptr + row * (K * 2)

        x_k = tl.load(row_in + k, mask=mask, other=0.0).to(tl.float32)
        nk = tl.where(k == 0, 0, N - k)
        x_nk = tl.load(row_in + nk, mask=mask & (k > 0), other=0.0).to(tl.float32)

        s = tl.where(k == 0, scale_0, scale_1)
        x_k = x_k * s
        x_nk = x_nk * s

        angle = k.to(tl.float32) * angle_step
        c = tl.cos(angle)
        sn = tl.sin(angle)

        # (x_k - i * x_nk) * (cos(angle) + i * sin(angle))
        re = tl.where(k == 0, x_k, x_k * c + x_nk * sn)
        im = tl.where(k == 0, 0.0, x_k * sn - x_nk * c)

        tl.store(row_out + k * 2, re, mask=mask)
        tl.store(row_out + k * 2 + 1, im, mask=mask)

    @triton.jit
    def _idct_unpack_interleave_kernel(
        v_ptr,
        out_ptr,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        j = tile * BLOCK + tl.arange(0, BLOCK)
        mask = j < N

        half = j >> 1
        src = tl.where((j & 1) == 0, half, N - 1 - half)
        val = tl.load(v_ptr + row * N + src, mask=mask, other=0.0)
        tl.store(out_ptr + row * N + j, val, mask=mask)


def dct_1d(x: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """1-D DCT-II via torch.fft. Input: (..., N). Output: same shape."""
    shape = x.shape
    N = shape[-1]
    x = x.reshape(-1, N)

    # Reorder: [x0, x2, x4, ..., xN-1, ..., x3, x1]
    v = torch.cat([x[:, ::2], x[:, 1::2].flip(dims=[1])], dim=1)

    Vc = torch.fft.fft(v, dim=1)

    k = torch.arange(N, dtype=x.dtype, device=x.device) * (-math.pi / (2 * N))
    W = torch.exp(torch.complex(torch.zeros_like(k), k))  # e^{-i*pi*k/(2N)}
    V = (Vc * W).real

    if norm == "ortho":
        V[:, 0] /= math.sqrt(N) * 2
        V[:, 1:] /= math.sqrt(N / 2) * 2

    return (2 * V).reshape(shape)


def _idct_1d_half_torch(X_v: torch.Tensor, N: int, norm: str) -> torch.Tensor:
    K = N // 2 + 1
    if norm == "ortho":
        scale_0 = math.sqrt(N)
        scale_1 = math.sqrt(N / 2)
    else:
        scale_0 = 0.5
        scale_1 = 0.5

    k = torch.arange(K, dtype=X_v.dtype, device=X_v.device)
    angle = k * (math.pi / (2 * N))
    cos_k = torch.cos(angle)
    sin_k = torch.sin(angle)

    x_k = X_v[:, :K]
    x_nk = X_v[:, N - K + 1 :].flip(dims=[1])
    re_pos = (x_k[:, 1:] * cos_k[1:] + x_nk * sin_k[1:]) * scale_1
    im_pos = (x_k[:, 1:] * sin_k[1:] - x_nk * cos_k[1:]) * scale_1
    re = torch.cat([x_k[:, :1] * scale_0, re_pos], dim=1)
    im = torch.cat([torch.zeros_like(x_k[:, :1]), im_pos], dim=1)

    v = torch.fft.irfft(torch.complex(re, im), n=N, dim=1)
    x = torch.empty_like(v)
    x[:, ::2] = v[:, : N - (N // 2)]
    x[:, 1::2] = v.flip(dims=[1])[:, : N // 2]
    return x


def _idct_1d_reference(X: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """1-D IDCT-II (= scaled DCT-III) via torch.fft. Input: (..., N)."""
    shape = X.shape
    N = shape[-1]
    X_v = X.reshape(-1, N) / 2

    if norm == "ortho":
        X_v = X_v.clone()
        X_v[:, 0] *= math.sqrt(N) * 2
        X_v[:, 1:] *= math.sqrt(N / 2) * 2

    k = torch.arange(N, dtype=X.dtype, device=X.device) * (math.pi / (2 * N))
    W = torch.exp(torch.complex(torch.zeros_like(k), k))  # e^{i*pi*k/(2N)}

    V_t_i = torch.cat([X_v[:, :1] * 0, -X_v.flip(dims=[1])[:, :-1]], dim=1)
    Vc = torch.complex(X_v, V_t_i) * W

    v = torch.fft.ifft(Vc, dim=1).real
    x = torch.zeros_like(v)
    x[:, ::2] = v[:, : N - (N // 2)]
    x[:, 1::2] = v.flip(dims=[1])[:, : N // 2]
    return x.reshape(shape)


def idct_1d(X: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """1-D IDCT-II (= scaled DCT-III) via half-spectrum irfft. Input: (..., N)."""
    shape = X.shape
    N = shape[-1]
    if X.numel() == 0:
        return torch.empty_like(X)
    if N == 1:
        return X.clone() if norm == "ortho" else X * 0.5

    X_v = X.reshape(-1, N)
    rows = X_v.shape[0]
    if _HAS_TRITON and X_v.is_cuda and X_v.dtype == torch.float32:
        X_v = X_v.contiguous()
        K = N // 2 + 1
        if norm == "ortho":
            scale_0 = math.sqrt(N)
            scale_1 = math.sqrt(N / 2)
        else:
            scale_0 = 0.5
            scale_1 = 0.5
        buf = torch.empty((rows, K * 2), dtype=torch.float32, device=X_v.device)
        block = 256 if K >= 128 else 128
        grid_pack = (rows, triton.cdiv(K, block))
        _idct_pack_half_kernel[grid_pack](
            X_v,
            buf,
            N=N,
            K=K,
            scale_0=scale_0,
            scale_1=scale_1,
            angle_step=math.pi / (2.0 * N),
            BLOCK=block,
        )
        v = torch.fft.irfft(torch.view_as_complex(buf.view(rows, K, 2)), n=N, dim=1)
        out = torch.empty((rows, N), dtype=torch.float32, device=X_v.device)
        block_u = 256 if N >= 128 else 128
        grid_unpack = (rows, triton.cdiv(N, block_u))
        _idct_unpack_interleave_kernel[grid_unpack](
            v,
            out,
            N=N,
            BLOCK=block_u,
        )
        return out.reshape(shape)

    return _idct_1d_half_torch(X_v, N, norm).reshape(shape)


# ---------------------------------------------------------------------------
# 2-D DCT-II / IDCT-II (separable: apply 1-D along H then W)
# ---------------------------------------------------------------------------


def dct_2d(x: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """2-D DCT-II on the last two dims of x (..., H, W)."""
    return dct_1d(dct_1d(x, norm).transpose(-1, -2), norm).transpose(-1, -2)


def idct_2d(
    X: torch.Tensor, norm: str = "ortho", *, use_half_spectrum: bool = False
) -> torch.Tensor:
    """2-D IDCT-II on the last two dims of X (..., H, W)."""
    transform = idct_1d if use_half_spectrum else _idct_1d_reference
    return transform(transform(X, norm).transpose(-1, -2), norm).transpose(-1, -2)
