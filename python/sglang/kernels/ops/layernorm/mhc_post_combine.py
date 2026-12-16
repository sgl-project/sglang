"""HC=4 post-mix fused with the next sublayer's pre-collapse (DeepSeek-V4.1).

One launch computes ``R' = mhc_post(x, residual, post, comb)`` and
``y = mhc_combine(R', pre)``. Each output element follows the exact operation
sequence of the two kernels it replaces, so both outputs are bitwise identical:

* ``R'`` repeats ``mhc_post_split_h`` (itself matched to the TileLang post kernel):
  round ``comb[0] * residual[0]`` first, FMA ``post * x`` into it, then FMA the
  remaining ``comb[i] * residual[i]`` terms in order, all in fp32; store BF16.
* ``y`` repeats ``_mhc_combine_kernel`` on the BF16-rounded ``R'``: an fp32
  accumulator starting at zero, ``acc += pre[k] * R'[k]`` for k = 0..3 in order,
  compiled with the same (default) fp-fusion setting; store BF16.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _mhc_post_combine_kernel(
    X,
    R,
    P,
    C,
    PRE,
    Y,
    OUT,
    pre_stride_m,
    pre_stride_k,
    H: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0)
    h = tl.program_id(1) * B + tl.arange(0, B)
    mask = h < H
    x = tl.load(X + token * H + h, mask, 0).to(tl.float32)
    r0 = tl.load(R + (token * 4 + 0) * H + h, mask, 0).to(tl.float32)
    r1 = tl.load(R + (token * 4 + 1) * H + h, mask, 0).to(tl.float32)
    r2 = tl.load(R + (token * 4 + 2) * H + h, mask, 0).to(tl.float32)
    r3 = tl.load(R + (token * 4 + 3) * H + h, mask, 0).to(tl.float32)
    acc_y = tl.zeros([B], dtype=tl.float32)
    for o in tl.static_range(4):
        # comb is [token, i, o]: residual stream i feeds output stream o.
        acc = tl.fma(
            tl.load(P + token * 4 + o),
            x,
            tl.load(C + token * 16 + 0 * 4 + o) * r0,
        )
        acc = tl.fma(tl.load(C + token * 16 + 1 * 4 + o), r1, acc)
        acc = tl.fma(tl.load(C + token * 16 + 2 * 4 + o), r2, acc)
        acc = tl.fma(tl.load(C + token * 16 + 3 * 4 + o), r3, acc)
        out = acc.to(tl.bfloat16)
        tl.store(OUT + (token * 4 + o) * H + h, out, mask)
        pk = tl.load(PRE + token * pre_stride_m + o * pre_stride_k).to(tl.float32)
        acc_y += pk * out.to(tl.float32)
    tl.store(Y + token * H + h, acc_y, mask)


def can_use_mhc_post_combine(x, residual, post, comb, pre) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and x.shape[1] == 5120
        and residual.shape == (x.shape[0], 4, x.shape[1])
        and x.dtype == residual.dtype == torch.bfloat16
        and post.dtype == comb.dtype == pre.dtype == torch.float32
        and post.numel() == x.shape[0] * 4
        and comb.shape == (x.shape[0], 4, 4)
        and pre.shape == (x.shape[0], 4)
        and all(t.is_contiguous() for t in (x, residual, post, comb))
    )


def mhc_post_combine(x, residual, post, comb, pre):
    """Returns (mhc_post(x, residual, post, comb), mhc_combine(that, pre)), bitwise."""
    assert can_use_mhc_post_combine(x, residual, post, comb, pre)
    m, hidden = x.shape
    output = torch.empty_like(residual)
    y = torch.empty((m, hidden), dtype=x.dtype, device=x.device)
    if m == 0:
        return output, y
    block = 128 if m <= 8 else 1024
    _mhc_post_combine_kernel[(m, triton.cdiv(hidden, block))](
        x,
        residual,
        post,
        comb,
        pre,
        y,
        output,
        pre.stride(0),
        pre.stride(1),
        H=hidden,
        B=block,
        num_warps=4,
    )
    return output, y


@triton.jit
def _mhc_post_cp8_slots_kernel(
    X,
    R,
    P,
    C,
    PRE,
    Y,
    OUT,
    pre_stride_m,
    pre_stride_k,
    slot_stride,
    H: tl.constexpr,
    B: tl.constexpr,
    COMBINE: tl.constexpr,
    STRICT_PTX_ADD: tl.constexpr,
):
    token = tl.program_id(0)
    h = tl.program_id(1) * B + tl.arange(0, B)
    mask = h < H
    token64 = token.to(tl.int64)
    row = token64 * H + h
    x = tl.load(X + row, mask, 0).to(tl.float32)
    slot_stride64 = tl.cast(slot_stride, tl.int64)
    for s in tl.static_range(1, 8):
        v = tl.load(X + s * slot_stride64 + row, mask, 0).to(tl.float32)
        if STRICT_PTX_ADD:
            # Prevent LLVM from reassociating/reversing the rank-ordered fp32
            # sum at small B=128 (matches CUDA/sum_slots strict left-to-right).
            x = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [x, v],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            x = x + v
    x = x.to(tl.bfloat16).to(tl.float32)
    r_base = token64 * (4 * H) + h
    r0 = tl.load(R + r_base + 0 * H, mask, 0).to(tl.float32)
    r1 = tl.load(R + r_base + 1 * H, mask, 0).to(tl.float32)
    r2 = tl.load(R + r_base + 2 * H, mask, 0).to(tl.float32)
    r3 = tl.load(R + r_base + 3 * H, mask, 0).to(tl.float32)
    acc_y = tl.zeros([B], dtype=tl.float32)
    for o in tl.static_range(4):
        # comb is [token, i, o]: residual stream i feeds output stream o.
        acc = tl.fma(
            tl.load(P + token64 * 4 + o),
            x,
            tl.load(C + token64 * 16 + 0 * 4 + o) * r0,
        )
        acc = tl.fma(tl.load(C + token64 * 16 + 1 * 4 + o), r1, acc)
        acc = tl.fma(tl.load(C + token64 * 16 + 2 * 4 + o), r2, acc)
        acc = tl.fma(tl.load(C + token64 * 16 + 3 * 4 + o), r3, acc)
        out = acc.to(tl.bfloat16)
        tl.store(OUT + r_base + o * H, out, mask)
        if COMBINE:
            pk = tl.load(PRE + token64 * pre_stride_m + o * pre_stride_k).to(tl.float32)
            acc_y += pk * out.to(tl.float32)
    if COMBINE:
        tl.store(Y + token64 * H + h, acc_y, mask)


def mhc_post_cp8_slots(slots, residual, post, comb, pre, *, combine: bool):
    """Post (and optionally collapse) the rank-ordered, BF16-rounded CP8 sum."""
    m, _, hidden = residual.shape
    assert slots.shape[0] == 8 and slots.shape[1] >= m and slots.is_contiguous()
    assert can_use_mhc_post_combine(slots[0, :m], residual, post, comb, pre)
    output = torch.empty_like(residual)
    y = slots.new_empty((m, hidden)) if combine else None
    if m:
        block = 128 if m <= 8 else 1024
        _mhc_post_cp8_slots_kernel[(m, triton.cdiv(hidden, block))](
            slots,
            residual,
            post,
            comb,
            pre,
            y,
            output,
            pre.stride(0),
            pre.stride(1),
            slots.stride(0),
            H=hidden,
            B=block,
            COMBINE=combine,
            STRICT_PTX_ADD=(torch.version.hip is None),
            num_warps=4,
        )
    return output, y
