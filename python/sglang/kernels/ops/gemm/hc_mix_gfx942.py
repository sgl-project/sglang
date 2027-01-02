"""HC low-rank mix for batches of up to 64 rows on gfx942.

Three launches replace ``fused_hc_mix`` (up to 16 rows) and the compiled mix's four:
the down GEMM splits K and writes ``_SPLIT`` fp32 partial sums, the second launch adds
them in a fixed order and applies the SiLU, and the up GEMM also takes the sigmoid gate
and the mean over the branches. No atomics, so replays are bitwise reproducible.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx942_supported

_is_gfx942 = is_gfx942_supported()

HC_MIX_GFX942_MAX_ROWS = 64
_SPLIT = 20
_BLOCK_R = 32
_BLOCK_K = 512
_BLOCK_H = 16


@triton.jit
def _hc_mix_down_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    rows,
    stride_x,
    K: tl.constexpr,
    R: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    K_SPLIT: tl.constexpr = K // SPLIT
    pid_s = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)[:, None]
    offs_r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_R), tl.float32)
    for kk in tl.static_range(0, K_SPLIT, BLOCK_K):
        k = pid_s * K_SPLIT + kk + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m.to(tl.int64) * stride_x + k[None, :],
            mask=offs_m < rows,
            other=0.0,
        )
        acc = tl.dot(x, tl.load(w_ptr + offs_r * K + k[:, None]), acc)
    tl.store(part_ptr + (pid_s * rows + offs_m) * R + offs_r, acc, mask=offs_m < rows)


# The partial sums' total through the SiLU, rounded where the compiled mix stores bf16.
@triton.jit
def _hc_mix_silu_kernel(
    part_ptr,
    z_ptr,
    numel,
    HC: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLIT):
        t += tl.load(part_ptr + s * numel + offs, mask=offs < numel, other=0.0)
    t = t.to(tl.bfloat16).to(tl.float32) / HC
    z = t / (1.0 + tl.exp(-t))
    tl.store(z_ptr + offs, z.to(tl.bfloat16), mask=offs < numel)


@triton.jit
def _hc_mix_up_kernel(
    z_ptr,
    w_ptr,
    x_ptr,
    out_ptr,
    rows,
    stride_x,
    stride_out,
    HC: tl.constexpr,
    HS: tl.constexpr,
    R: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)[:, None]
    offs_h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
    offs_j = tl.arange(0, R_PAD)
    mask_m = offs_m < rows
    z = tl.load(
        z_ptr + offs_m * R + offs_j[None, :],
        mask=mask_m & (offs_j[None, :] < R),
        other=0.0,
    )
    acc = tl.zeros((BLOCK_M, BLOCK_H), tl.float32)
    for b in tl.static_range(HC):
        w = tl.load(
            w_ptr + (b * HS + offs_h) * R + offs_j[:, None],
            mask=offs_j[:, None] < R,
            other=0.0,
        )
        y = tl.dot(z, w).to(tl.bfloat16).to(tl.float32)
        x = tl.load(
            x_ptr + offs_m.to(tl.int64) * stride_x + b * HS + offs_h,
            mask=mask_m,
            other=0.0,
        )
        acc += tl.sigmoid(y) * x.to(tl.float32)
    tl.store(
        out_ptr + offs_m * stride_out + offs_h,
        (acc / HC).to(tl.bfloat16),
        mask=mask_m,
    )


def hc_mix_gfx942_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
) -> bool:
    if not _is_gfx942 or hc != 4 or hyper_input_normed.dim() != 2:
        return False
    rows, k = hyper_input_normed.shape
    r = w_down.shape[0]
    return (
        1 <= rows <= HC_MIX_GFX942_MAX_ROWS
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype == torch.bfloat16
        and w_down.dtype == w_up.dtype == torch.bfloat16
        and w_down.shape == (r, k)
        and w_up.shape == (k, r)
        and 0 < r <= 512
        and r % _BLOCK_R == 0
        and k % (_SPLIT * _BLOCK_K) == 0
        and (k // hc) % _BLOCK_H == 0
        and hyper_input_normed.stride(1) == 1
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def hc_mix_gfx942(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    x = hyper_input_normed
    rows, k = x.shape
    r = w_down.shape[0]
    block_m = max(16, triton.next_power_of_2(rows))
    part = x.new_empty((_SPLIT, rows, r), dtype=torch.float32)
    z = x.new_empty((rows, r))
    out = x.new_empty((rows, hs))
    _hc_mix_down_kernel[(r // _BLOCK_R, _SPLIT)](
        x,
        w_down,
        part,
        rows,
        x.stride(0),
        K=k,
        R=r,
        SPLIT=_SPLIT,
        BLOCK_M=block_m,
        BLOCK_R=_BLOCK_R,
        BLOCK_K=_BLOCK_K,
        num_warps=2 if rows <= 16 else 4,
        num_stages=1,
        matrix_instr_nonkdim=16,
    )
    _hc_mix_silu_kernel[(triton.cdiv(rows * r, 128),)](
        part, z, rows * r, HC=hc, SPLIT=_SPLIT, BLOCK=128, num_warps=2
    )
    _hc_mix_up_kernel[(hs // _BLOCK_H,)](
        z,
        w_up,
        x,
        out,
        rows,
        x.stride(0),
        out.stride(0),
        HC=hc,
        HS=hs,
        R=r,
        R_PAD=triton.next_power_of_2(r),
        BLOCK_M=block_m,
        BLOCK_H=_BLOCK_H,
        num_warps=2 if rows <= 32 else 4,
        num_stages=1,
        matrix_instr_nonkdim=16,
    )
    return out
