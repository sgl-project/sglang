"""Single-pass online row logsumexp, optionally fused with a small top-k.

Reads the input exactly once with fp32 accumulation and writes per-row
``(max, log_sum_exp - max)`` fp32 pairs. Keeping the two terms separate lets
callers compute ``logprob[i] = (logit[i] - max) - log_sum`` the same
shift-invariant way log-softmax does: folding them into one absolute
normalizer would round the small log-sum term away whenever rows carry a
large common offset.

``row_logsumexp_topk`` additionally maintains a running top-k
(k <= FUSED_TOPK_MAX_K) in registers during the same pass, so callers that
need both the normalizer and the top-k tokens pay for a single read of the
input.
"""

import torch
import triton
import triton.language as tl

# Maximum k for the fused top-k kernel; larger k should fall back to
# torch.topk. The per-block selection cost grows with k: measured on GB300
# at vocab=151936 the fused kernel beats a separate logsumexp + top-k up to
# k~6 and drops below plain torch.topk near k=32.
FUSED_TOPK_MAX_K = 8


@triton.jit
def _accumulate_block_lse(x, m_i, l_i):
    """Fold one block of fp32 values into the running (max, sum_exp).

    Per-block max first: a single dominant logit stays exact instead of
    being renormalized against a stale running max. A +/-inf block max
    makes exp(x - m_blk) nan; the true normalized sum_exp there is 1 (unless
    the block actually contained a NaN, which must stay NaN).
    Shared by both kernels so their (max, log_sum) outputs are bitwise
    identical by construction.
    """
    m_blk = tl.max(x)
    if (m_blk == float("inf")) | (m_blk == float("-inf")):
        # Finite blocks cannot produce l_blk = NaN without an input NaN, so
        # only the rare +/-inf block branch needs the explicit bitmask scan.
        x_bits = x.to(tl.uint32, bitcast=True)
        has_nan = tl.max(((x_bits & 0x7FFFFFFF) > 0x7F800000).to(tl.int32)) > 0
        m_blk = tl.where(has_nan, float("nan"), m_blk)
        l_blk = tl.where(has_nan, float("nan"), 1.0)
    else:
        l_blk = tl.sum(tl.exp(x - m_blk))
        has_nan = l_blk != l_blk
        m_blk = tl.where(has_nan, float("nan"), m_blk)
    m_i, l_i = _combine_lse(m_i, l_i, m_blk, l_blk)
    return m_i, l_i, m_blk, has_nan


@triton.jit
def _combine_lse(m_a, l_a, m_b, l_b):
    """Merge two (max, sum_exp) accumulators.

    The tl.where guards keep fully -inf inputs nan-free: exp(-inf - -inf)
    would otherwise poison the sum, while any NaN input propagates as NaN.
    """
    m_new = tl.where(
        (m_a != m_a) | (m_b != m_b),
        float("nan"),
        tl.maximum(m_a, m_b),
    )
    l_new = l_a * tl.exp(tl.where(m_a == m_new, 0.0, m_a - m_new)) + l_b * tl.exp(
        tl.where(m_b == m_new, 0.0, m_b - m_new)
    )
    return m_new, l_new


@triton.jit
def _row_logsumexp_kernel(
    x_ptr,
    out_max_ptr,
    out_log_sum_ptr,
    row_stride,
    col_stride,
    # int rather than tl.constexpr so triton does not unroll the loop
    num_cols,
    BLOCK_N: tl.constexpr,
):
    # One program per row.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + row * row_stride

    m_i = float("-inf")
    l_i = 0.0
    for start in range(0, num_cols, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        x = tl.load(
            row_ptr + offs * col_stride, mask=offs < num_cols, other=float("-inf")
        ).to(tl.float32)
        m_i, l_i, _, _ = _accumulate_block_lse(x, m_i, l_i)

    tl.store(out_max_ptr + row, m_i)
    tl.store(out_log_sum_ptr + row, tl.log(l_i))


def row_logsumexp(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row ``(max, logsumexp - max)`` of a 2D tensor, as fp32."""
    assert x.ndim == 2
    assert x.dtype in (torch.float16, torch.bfloat16, torch.float32)

    num_rows, num_cols = x.shape
    out_max = torch.empty(num_rows, device=x.device, dtype=torch.float32)
    out_log_sum = torch.empty(num_rows, device=x.device, dtype=torch.float32)
    if num_rows == 0:
        return out_max, out_log_sum
    if num_cols == 0:
        return out_max.fill_(float("-inf")), out_log_sum.zero_()

    BLOCK_N = triton.next_power_of_2(min(num_cols, 16384))
    _row_logsumexp_kernel[(num_rows,)](
        x,
        out_max,
        out_log_sum,
        x.stride(0),
        x.stride(1),
        num_cols,
        BLOCK_N=BLOCK_N,
        num_warps=8,
    )
    return out_max, out_log_sum


@triton.jit
def _fpval_to_key(x):
    """fp32 bits (as uint32) -> unsigned key with float order.

    The standard sign-flip transform, specialized to 32-bit from
    kernels.ops.moe.gate_topk's generic helpers. Normalizes -0.0 to +0.0
    so both zeros share a single ranking key and break ties by lowest index.
    """
    x = tl.where(x == 0x80000000, 0, x)
    return x ^ tl.where((x & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)


@triton.jit
def _key_to_fpval(x):
    return x ^ tl.where((x & 0x80000000) == 0, 0xFFFFFFFF, 0x80000000)


@triton.jit
def _pack_key(vals, idxs):
    """Pack fp32 value + int32 index into one order-encoding int64 key.

    Key order == candidate order: higher value wins, value ties go to the
    LOWER index. The fp32 bits are mapped through the sign-flip
    transform so unsigned bit order matches float order, then placed above
    the complemented index; all keys land in [0, 2**63), so signed int64
    comparison is the candidate comparison. The 2147483647 (int32 max)
    index sentinel yields the smallest key for a given value, so "empty"
    (-inf, sentinel) candidates lose against everything, including genuine
    -inf lanes.
    """
    sortable = _fpval_to_key(vals.to(tl.uint32, bitcast=True))
    return (sortable.to(tl.int64) << 31) | (2147483647 - idxs).to(tl.int64)


@triton.jit
def _unpack_val(keys):
    sortable = ((keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    return _key_to_fpval(sortable).to(tl.float32, bitcast=True)


@triton.jit
def _unpack_idx(keys):
    return 2147483647 - (keys & 0x7FFFFFFF).to(tl.int32)


@triton.jit
def _merge_topk(run_keys, cand_keys, kth_key, slots, K: tl.constexpr):
    """Merge a sorted-candidate batch into the running top-K register vector."""
    go = tl.max(cand_keys) > kth_key
    if go:
        # Sorted-sequence merge: max(A, reverse(B)) holds exactly the
        # top-K_PAD of the union (both inputs sorted descending, keys
        # distinct), then re-sort. Compare-exchange networks only; no
        # reductions.
        cand_sorted = tl.sort(cand_keys, descending=True)
        merged = tl.maximum(run_keys, tl.flip(cand_sorted, 0))
        run_keys = tl.sort(merged, descending=True)
        kth_key = tl.max(tl.where(slots == K - 1, run_keys, -1))
    return go, run_keys, kth_key


@triton.jit
def _row_logsumexp_topk_kernel(
    x_ptr,
    out_max_ptr,
    out_log_sum_ptr,
    out_top_vals_ptr,
    out_top_idx_ptr,
    row_stride,
    col_stride,
    # int rather than tl.constexpr so triton does not unroll the loop
    num_cols,
    K: tl.constexpr,
    # K rounded up to a power of 2: register tensors need pow2 shapes. The
    # padding slots hold (-inf, sentinel) and lose every comparison.
    K_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per row.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + row * row_stride

    m_i = float("-inf")
    l_i = 0.0
    slots = tl.arange(0, K_PAD)
    # Running top-K as packed keys, sorted descending. Slots beyond the
    # genuine entries hold the (-inf, sentinel) key, which loses everything.
    run_keys = _pack_key(
        tl.full((K_PAD,), float("-inf"), tl.float32),
        tl.full((K_PAD,), 2147483647, tl.int32),
    )
    kth_key = tl.min(run_keys)

    for start in range(0, num_cols, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        x = tl.load(
            row_ptr + offs * col_stride, mask=offs < num_cols, other=float("-inf")
        ).to(tl.float32)

        m_i, l_i, m_blk, has_nan = _accumulate_block_lse(x, m_i, l_i)

        # Top-k maintenance. Blocks are visited in ascending column order and
        # the wrapper guarantees the first block holds >= K in-row lanes, so
        # after the first block every running slot carries a genuine index
        # smaller than any later block's. A later block whose max does not
        # strictly beat the running k-th value (and has no NaN) therefore cannot
        # contribute: on equal values the running entry's lower index wins. The
        # first block must merge unconditionally to displace the sentinel slots.
        # View the block as K_PAD contiguous segments of SEG lanes (a
        # row-major reshape, so no data movement) and surface up to K_PAD
        # candidates per pass via exact int64 key max-reductions. Operating on
        # canonicalized int64 keys avoids NaN == NaN misses in float comparisons
        # that would otherwise fail to retire lanes and hang the loop.
        SEG: tl.constexpr = BLOCK_N // K_PAD
        i2 = start + tl.arange(0, K_PAD)[:, None] * SEG + tl.arange(0, SEG)[None, :]
        avail2 = i2 < num_cols
        go = (start == 0) | (m_blk > _unpack_val(kth_key)) | has_nan
        if go:
            if has_nan:
                x_bits2 = tl.reshape(x, (K_PAD, SEG)).to(tl.uint32, bitcast=True)
                is_nan2 = (x_bits2 & 0x7FFFFFFF) > 0x7F800000
                # Canonicalize all NaNs (+NaN/-NaN/sNaN) to +qNaN (0x7FC00000)
                # and rank 32-bit unsigned keys so NaN > +inf without NaN == NaN
                # misses or full-tile int64 reductions.
                canon_bits2 = tl.where(
                    is_nan2, tl.full(x_bits2.shape, 0x7FC00000, tl.uint32), x_bits2
                )
                sort2 = _fpval_to_key(canon_bits2)
                # 0x007FFFFF is _fpval_to_key(-inf), matching the finite path's
                # float("-inf") fill so empty masked segments unpack to -inf.
                empty_sort = tl.full(sort2.shape, 0x007FFFFF, tl.uint32)
                while go:
                    sa2 = tl.where(avail2, sort2, empty_sort)
                    cand_sort = tl.max(sa2, axis=1)
                    attain = avail2 & (sa2 == cand_sort[:, None])
                    cand_idxs = tl.min(tl.where(attain, i2, 2147483647), axis=1)
                    avail2 = avail2 & (i2 != cand_idxs[:, None])

                    cand_vals = _key_to_fpval(cand_sort).to(tl.float32, bitcast=True)
                    cand_keys = _pack_key(cand_vals, cand_idxs)
                    go, run_keys, kth_key = _merge_topk(
                        run_keys, cand_keys, kth_key, slots, K
                    )
            else:
                x2 = tl.reshape(x, (K_PAD, SEG))
                while go:
                    xa2 = tl.where(avail2, x2, float("-inf"))
                    cand_vals = tl.max(xa2, axis=1)
                    attain = avail2 & (xa2 == cand_vals[:, None])
                    cand_idxs = tl.min(tl.where(attain, i2, 2147483647), axis=1)
                    # Surfaced lanes are spent either way: winners enter the running
                    # top-K and losers lost against a set that only ever improves,
                    # so neither can matter again.
                    avail2 = avail2 & (i2 != cand_idxs[:, None])

                    cand_keys = _pack_key(cand_vals, cand_idxs)
                    go, run_keys, kth_key = _merge_topk(
                        run_keys, cand_keys, kth_key, slots, K
                    )

    tl.store(out_max_ptr + row, m_i)
    tl.store(out_log_sum_ptr + row, tl.log(l_i))
    out_mask = slots < K
    tl.store(out_top_vals_ptr + row * K + slots, _unpack_val(run_keys), mask=out_mask)
    tl.store(
        out_top_idx_ptr + row * K + slots,
        _unpack_idx(run_keys).to(tl.int64),
        mask=out_mask,
    )


def row_logsumexp_topk(
    x: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row ``(max, logsumexp - max, top_vals, top_idx)`` in one read.

    ``top_vals`` are the RAW input values upcast to fp32 (normalize with
    ``(v - max) - log_sum``; the subtraction is shift-invariant), sorted
    descending with value ties broken by the lowest index. ``top_idx`` is
    int64 like torch.topk's. The (max, log_sum) pair is bitwise identical to
    ``row_logsumexp`` on the same input.

    k is a tl.constexpr, so each distinct k compiles its own kernel: k is the
    per-batch max of the requested top-logprob counts and rarely varies
    within a deployment, while padding every launch to k=32 would make the
    common k<=2 case do 16x the selection work.
    """
    assert x.ndim == 2
    assert x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    num_rows, num_cols = x.shape
    # Like torch.topk, selecting more entries than a row holds is an error.
    assert 1 <= k <= min(FUSED_TOPK_MAX_K, num_cols), (k, num_cols)

    out_max = torch.empty(num_rows, device=x.device, dtype=torch.float32)
    out_log_sum = torch.empty(num_rows, device=x.device, dtype=torch.float32)
    top_vals = torch.empty((num_rows, k), device=x.device, dtype=torch.float32)
    top_idx = torch.empty((num_rows, k), device=x.device, dtype=torch.int64)
    if num_rows == 0:
        return out_max, out_log_sum, top_vals, top_idx

    # Floor 2: K_PAD=1 would degenerate the kernel's [K_PAD, SEG] view
    # (and flip/sort of single-lane tensors).
    k_pad = max(2, triton.next_power_of_2(k))
    # next_power_of_2(num_cols) >= num_cols >= k when num_cols < 16384, and
    # 16384 > FUSED_TOPK_MAX_K otherwise: the kernel's first block always
    # sees at least k in-row lanes. The K_PAD floor keeps SEG =
    # BLOCK_N // K_PAD >= 1 for tiny vocabularies.
    BLOCK_N = max(triton.next_power_of_2(min(num_cols, 16384)), k_pad)
    _row_logsumexp_topk_kernel[(num_rows,)](
        x,
        out_max,
        out_log_sum,
        top_vals,
        top_idx,
        x.stride(0),
        x.stride(1),
        num_cols,
        K=k,
        K_PAD=k_pad,
        BLOCK_N=BLOCK_N,
        num_warps=8,
    )
    return out_max, out_log_sum, top_vals, top_idx
