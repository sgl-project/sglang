"""Small fused kernels around the GDP target-verify launch (one launch each)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _verify_rows_kernel(SLOTS, SROWS, RD, SC, B, T: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < B
    slot = tl.load(SLOTS + i, mask=m, other=-1)
    base = tl.load(SROWS + i, mask=m, other=0).to(tl.int64) * T
    tl.store(RD + i, tl.where(slot >= 0, base, -1).to(tl.int32), mask=m)
    for t in tl.static_range(T):
        tl.store(SC + i * T + t, (base + t).to(tl.int32), mask=m)


def verify_rows(slots: torch.Tensor, scratch_rows: torch.Tensor, num_draft_tokens: int):
    """Initial-state row per request (-1 for a padded request) and the scratch row
    each draft token writes its state to, [B, T]."""
    B = slots.shape[0]
    read = torch.empty(B, dtype=torch.int32, device=slots.device)
    write = torch.empty(B, num_draft_tokens, dtype=torch.int32, device=slots.device)
    _verify_rows_kernel[(triton.cdiv(B, 128),)](
        slots, scratch_rows, read, write, B, T=num_draft_tokens, BLOCK=128, num_warps=1
    )
    return read, write


@triton.jit
def _seed_kernel(SSM, FLAT, SLOTS, SROWS, s_ssm, s_flat, T, ELEMS, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    slot = tl.load(SLOTS + b)
    if slot < 0:
        return
    row = tl.load(SROWS + b).to(tl.int64) * T
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < ELEMS
    v = tl.load(SSM + slot.to(tl.int64) * s_ssm + offs, mask=m)
    tl.store(FLAT + row * s_flat + offs, v, mask=m)


def seed_state(
    ssm: torch.Tensor,
    flat: torch.Tensor,
    slots: torch.Tensor,
    scratch_rows: torch.Tensor,
    num_draft_tokens: int,
):
    """flat[scratch_rows[b] * T] = ssm[slots[b]] for every non-padded request."""
    elems = ssm[0].numel()
    assert ssm[0].is_contiguous() and flat[0].is_contiguous()
    _seed_kernel[(slots.shape[0], triton.cdiv(elems, 4096))](
        ssm,
        flat,
        slots,
        scratch_rows,
        ssm.stride(0),
        flat.stride(0),
        num_draft_tokens,
        elems,
        BLOCK=4096,
        num_warps=4,
    )


@triton.jit
def _gates_kernel(A, BND, BIN, AO, BO, NH, NB, stride_a, stride_b, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    a = tl.load(A + row * stride_a + offs, mask=offs < NH, other=0.0).to(tl.float32)
    bound = tl.load(BND + offs, mask=offs < NH, other=0.0)
    tl.store(AO + row * NH + offs, tl.minimum(a, bound).to(tl.bfloat16), mask=offs < NH)
    b = tl.load(BIN + row * stride_b + offs, mask=offs < NB, other=0.0)
    tl.store(BO + row * NB + offs, b, mask=offs < NB)


def gates_prep(a: torch.Tensor, b: torch.Tensor, upper: torch.Tensor):
    """min(a.float(), upper) as bf16 and a dense copy of b, in one launch.
    a: [M, H] bf16, b: [M, n*H], rows may be strided; upper: [H] fp32."""
    M, NH = a.shape
    NB = b.shape[1]
    a_out = torch.empty(M, NH, dtype=torch.bfloat16, device=a.device)
    b_out = torch.empty(M, NB, dtype=b.dtype, device=b.device)
    _gates_kernel[(M,)](
        a,
        upper,
        b,
        a_out,
        b_out,
        NH,
        NB,
        a.stride(0),
        b.stride(0),
        BLOCK=triton.next_power_of_2(max(NH, NB)),
        num_warps=1,
    )
    return a_out, b_out
