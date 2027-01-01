"""XPU fused DeepSeek-V4.1 low-ratio compressor: the ratio-2 pair pooling plus the
compressor's RMSNorm (``DeepseekV41Compressor.finish``) for any batch (extend,
decode, target verify), in place of ``_low_ratio_compress_torch``'s torch ops.

``low_ratio_c2_pool_norm`` is two launches. The first pools every row with its
partner (the previous row when it is the same request's previous position, else
the carried compress state) and writes the normalized bf16 latent, the group
position and the slot. The second writes the kept rows (each request's last
``ring_size`` rows) into the compress state; it runs after the first, so every
read of the old state precedes every write, as in the torch path. Rows the torch
path sends to the spare row are skipped: that row is cleared after every write.

``compress_finish`` is ``finish`` alone: round to bf16, then RMSNorm with fp32
statistics and fp32 weight multiply, stored as bf16.
"""

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.triton_rounding import round_to_bf16


@triton.jit
def _norm_store(x, w_ptr, out_ptr, offs, mask, eps, D: tl.constexpr):
    # x is fp32 holding bf16 values (masked lanes are 0).
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(out_ptr + offs, (w * (x * inv_rms)).to(tl.bfloat16), mask=mask)


@triton.jit
def _c2_pool_norm_kernel(
    kv_ptr,  # [n, D] fp32
    score_ptr,  # [n, D] fp32
    req_ptr,  # [n] int64
    pos_ptr,  # [n] int64
    pad_ptr,  # [n] uint8, 1 = padded row
    out_loc_ptr,  # [n] c2 out_loc
    state_ptr,  # [R, 2 * D] fp32, | kv | score |
    w_ptr,  # [D] norm weight
    latent_ptr,  # [n, D] bf16, out
    group_pos_ptr,  # [n] int64, out
    slots_ptr,  # [n] out_loc dtype, out
    kv_stride,
    score_stride,
    state_stride,
    spare_row,
    eps,
    RING: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(req_ptr + row)
    pos = tl.load(pos_ptr + row)
    pad = tl.load(pad_ptr + row) != 0
    prev = tl.maximum(row - 1, 0)
    in_batch = (
        (row > 0)
        & (tl.load(req_ptr + prev) == req)
        & (tl.load(pos_ptr + prev) + 1 == pos)
        & ~pad
        & (tl.load(pad_ptr + prev) == 0)
    )
    # The carried state of position pos - 1; padded rows and position 0 read the
    # spare row (kv 0, score -inf), which pools to the row itself.
    read_pos = tl.where(pad, -1, pos - 1)
    srow = tl.where(read_pos < 0, spare_row, req * RING + read_pos % RING)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    kv = tl.load(kv_ptr + row * kv_stride + offs, mask=mask, other=0.0)
    score = tl.load(score_ptr + row * score_stride + offs, mask=mask, other=0.0)
    p_kv_ptr = tl.where(
        in_batch, kv_ptr + prev * kv_stride, state_ptr + srow * state_stride
    )
    p_score_ptr = tl.where(
        in_batch, score_ptr + prev * score_stride, state_ptr + srow * state_stride + D
    )
    p_kv = tl.load(p_kv_ptr + offs, mask=mask, other=0.0)
    p_score = tl.load(p_score_ptr + offs, mask=mask, other=0.0)

    # (kv2 * score2.softmax(dim=1)).sum(dim=1) over the pair [partner, row].
    m = tl.maximum(p_score, score)
    e0 = tl.exp(p_score - m)
    e1 = tl.exp(score - m)
    denom = e0 + e1
    pooled = p_kv * (e0 / denom) + kv * (e1 / denom)
    x = tl.where(mask, round_to_bf16(pooled), 0.0)
    _norm_store(x, w_ptr, latent_ptr + row * D, offs, mask, eps, D)

    out_loc = tl.load(out_loc_ptr + row)
    tl.store(group_pos_ptr + row, tl.where(pos % 2 == 1, pos - 1, pos))
    tl.store(slots_ptr + row, tl.where(out_loc >= 0, out_loc, 0))


@triton.jit
def _c2_state_write_kernel(
    kv_ptr,
    score_ptr,
    req_ptr,
    pos_ptr,
    pad_ptr,
    state_ptr,
    n,
    kv_stride,
    score_stride,
    state_stride,
    RING: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(req_ptr + row)
    keep = tl.load(pad_ptr + row) == 0
    # Only a request's last RING rows are live; an earlier row's slot is rewritten.
    nxt = tl.minimum(row + RING, n - 1)
    later_same_req = (
        (row + RING < n)
        & (tl.load(req_ptr + nxt) == req)
        & (tl.load(pad_ptr + nxt) == 0)
    )
    if keep & ~later_same_req:
        pos = tl.load(pos_ptr + row)
        dst = state_ptr + (req * RING + pos % RING) * state_stride
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        kv = tl.load(kv_ptr + row * kv_stride + offs, mask=mask)
        score = tl.load(score_ptr + row * score_stride + offs, mask=mask)
        tl.store(dst + offs, kv, mask=mask)
        tl.store(dst + D + offs, score, mask=mask)


@triton.jit
def _finish_kernel(
    x_ptr, w_ptr, out_ptr, x_stride, eps, D: tl.constexpr, BLOCK_D: tl.constexpr
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, round_to_bf16(x), 0.0)
    _norm_store(x, w_ptr, out_ptr + row * D, offs, mask, eps, D)


def _check_rows(t: torch.Tensor, n: int, d: int) -> None:
    assert t.dim() == 2 and t.shape == (n, d) and t.stride(1) == 1, t.shape


def low_ratio_c2_pool_norm(
    kv: torch.Tensor,
    score: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    pad: torch.Tensor,
    out_loc: torch.Tensor,
    state_kv_score: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    ring_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ratio-2 compress of ``n`` rows: returns the bf16 latent ``[n, D]`` (finish
    applied), the group positions and the slots, and updates ``state_kv_score``
    (``[R, 2 * D]``, last row the spare) in place."""
    n, d = kv.shape
    _check_rows(kv, n, d)
    _check_rows(score, n, d)
    assert kv.dtype == score.dtype == state_kv_score.dtype == torch.float32
    assert state_kv_score.shape[1] == 2 * d and state_kv_score.stride(1) == 1
    assert req.dtype == pos.dtype == torch.int64
    latent = torch.empty((n, d), dtype=torch.bfloat16, device=kv.device)
    group_pos = torch.empty_like(pos)
    slots = torch.empty((n,), dtype=out_loc.dtype, device=out_loc.device)
    if n == 0:
        return latent, group_pos, slots
    pad_u8 = pad.view(torch.uint8)
    block_d = triton.next_power_of_2(d)
    _c2_pool_norm_kernel[(n,)](
        kv_ptr=kv,
        score_ptr=score,
        req_ptr=req,
        pos_ptr=pos,
        pad_ptr=pad_u8,
        out_loc_ptr=out_loc,
        state_ptr=state_kv_score,
        w_ptr=norm_weight,
        latent_ptr=latent,
        group_pos_ptr=group_pos,
        slots_ptr=slots,
        kv_stride=kv.stride(0),
        score_stride=score.stride(0),
        state_stride=state_kv_score.stride(0),
        spare_row=state_kv_score.shape[0] - 1,
        eps=eps,
        RING=ring_size,
        D=d,
        BLOCK_D=block_d,
        num_warps=4,
    )
    _c2_state_write_kernel[(n,)](
        kv_ptr=kv,
        score_ptr=score,
        req_ptr=req,
        pos_ptr=pos,
        pad_ptr=pad_u8,
        state_ptr=state_kv_score,
        n=n,
        kv_stride=kv.stride(0),
        score_stride=score.stride(0),
        state_stride=state_kv_score.stride(0),
        RING=ring_size,
        D=d,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return latent, group_pos, slots


def compress_finish(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``DeepseekV41Compressor.finish``: round to bf16, then fp32 RMSNorm, bf16 out."""
    n, d = x.shape
    assert x.stride(1) == 1
    out = torch.empty((n, d), dtype=torch.bfloat16, device=x.device)
    if n:
        _finish_kernel[(n,)](
            x_ptr=x,
            w_ptr=weight,
            out_ptr=out,
            x_stride=x.stride(0),
            eps=eps,
            D=d,
            BLOCK_D=triton.next_power_of_2(d),
            num_warps=4,
        )
    return out
