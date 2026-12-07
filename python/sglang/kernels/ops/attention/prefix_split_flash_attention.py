"""Causal extend attention over a cached prefix with aiter's flash-attention forward (ROCm).

Each request's new tokens attend to its cached prefix (rows of a paged KV pool,
FP8 or BF16) and causally to themselves. The prefix rows are gathered into
contiguous BF16 rows, then:

  * the prefix is cut into chunks of ``PREFIX_CHUNK`` keys when a pass has fewer
    than ``SPLIT_BELOW_NEW_TOKENS`` new tokens, so a few thousand query rows over
    a ~100k-key prefix still fill the GPU (the query rows repeat once per chunk);
    larger passes take each prefix whole;
  * one non-causal varlen call covers every (request, chunk) piece, one causal
    varlen call covers the new tokens, and the partial outputs merge by their
    log-sum-exp in one kernel that adds each query row's pieces in a fixed
    order (new tokens first, then the prefix chunks in order), so a pass gives
    the same bits on every run.

Products and softmax run in BF16 / fp32 as in the BF16-cache kernel; an FP8
cache is upcast exactly (no FP8 queries or probabilities).

The first request's new K/V may start ``head_rows`` rows ahead of its first query
row (the head of a request cut between two micro-batches, handed over in BF16):
those rows are the last rows of its prefix, which the prefix call then leaves out,
and the causal call aligns each request's queries with the end of its keys.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl
from aiter import flash_attn_varlen_func

PREFIX_CHUNK = 16384
SPLIT_BELOW_NEW_TOKENS = 4096


class _Plan:
    """The (request, chunk) pieces of one pass, shared by its layers."""

    def __init__(
        self,
        prefix_lens: Sequence[int],
        extend_lens: Sequence[int],
        device,
        head_rows: int = 0,
    ) -> None:
        num_tokens = sum(extend_lens)
        # Prefix keys of the first request that ride with its new K/V instead.
        kv_rows = [n + (head_rows if i == 0 else 0) for i, n in enumerate(extend_lens)]
        all_prefix = list(prefix_lens)
        prefix_lens = [
            p - (head_rows if i == 0 else 0) for i, p in enumerate(all_prefix)
        ]
        chunk = (
            PREFIX_CHUNK
            if num_tokens < SPLIT_BELOW_NEW_TOKENS
            else max(max(prefix_lens, default=1), 1)
        )
        rows, cu_q, cu_k, cu_ext, cu_kv = [], [0], [0], [0], [0]
        first, step, count = [], [], []
        q_start = 0
        for p, n in zip(prefix_lens, extend_lens):
            num_chunks = -(-p // chunk)
            # Query row i's piece of chunk c is row cu_q[-1] + c * n + i of the prefix call.
            first.append(torch.arange(cu_q[-1], cu_q[-1] + n, dtype=torch.int32))
            step.append(torch.full((n,), n, dtype=torch.int32))
            count.append(torch.full((n,), num_chunks, dtype=torch.int32))
            for c0 in range(0, p, chunk):
                rows.append((q_start, n))
                cu_q.append(cu_q[-1] + n)
                cu_k.append(cu_k[-1] + min(chunk, p - c0))
            q_start += n
            cu_ext.append(q_start)
        for n in kv_rows:
            cu_kv.append(cu_kv[-1] + n)
        self.num_prefix_keys = sum(prefix_lens)
        self.max_new = max(extend_lens)
        self.max_new_kv = max(kv_rows)
        self.cu_ext_kv = (
            torch.tensor(cu_kv, dtype=torch.int32, device=device) if head_rows else None
        )
        # Prefix key r is row r of kv_indices, or row r + head_rows from the
        # first request's last prefix key on (its head leaves a gap there).
        self.head_end = prefix_lens[0]
        self.head_rows = head_rows
        self.max_chunk = max((b - a for a, b in zip(cu_k, cu_k[1:])), default=0)
        self.cu_ext = torch.tensor(cu_ext, dtype=torch.int32, device=device)
        self.cu_q = torch.tensor(cu_q, dtype=torch.int32, device=device)
        self.cu_k = torch.tensor(cu_k, dtype=torch.int32, device=device)
        # The query row behind each repeated row of the prefix call; None when
        # those are the query rows in order (every request has one prefix chunk).
        self.q_rows = (
            None
            if not rows or all(0 < p <= chunk for p in prefix_lens)
            else torch.cat([torch.arange(s, s + n) for s, n in rows]).to(device)
        )
        # Per query row: its first prefix-call row, the row step between chunks, the chunk count.
        # One copy to the device; rows padded to 16 bytes so the merge sees one pointer alignment.
        index = torch.zeros(3, -(-num_tokens // 4) * 4, dtype=torch.int32)
        for row, parts in zip(index, (first, step, count)):
            row[:num_tokens] = torch.cat(parts)
        self.pre_first, self.pre_step, self.pre_count = index.to(device)


def plan_for(forward_batch, device, head_rows: int = 0) -> _Plan:
    plan = getattr(forward_batch, "_prefix_split_plan", None)
    if plan is None:
        plan = _Plan(
            forward_batch.extend_prefix_lens_cpu,
            forward_batch.extend_seq_lens_cpu,
            device,
            head_rows,
        )
        forward_batch._prefix_split_plan = plan
    return plan


def extend_attention_prefix_split(
    q: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    kv_indices: torch.Tensor,
    plan: _Plan,
    k_scale: float,
    v_scale: float,
    sm_scale: float,
    prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Writes ``o`` ([T, H, D]) for queries ``q`` ([T, H, D], BF16); ``k_extend``
    and ``v_extend`` ([T + head_rows, Hkv, D]) are the new tokens' keys and values,
    the prefixes are ``k_buffer[kv_indices]`` in request order, given in BF16 as
    ``prefix_kv`` when another call already gathered them. Returns the prefix
    keys and values in BF16 (None without prefix keys)."""
    head = plan.cu_ext_kv is not None
    new_out, new_lse = flash_attn_varlen_func(
        q,
        k_extend,
        v_extend,
        plan.cu_ext,
        plan.cu_ext_kv if head else plan.cu_ext,
        plan.max_new,
        plan.max_new_kv,
        softmax_scale=sm_scale,
        causal=True,
        return_lse=True,
    )[:2]
    if plan.num_prefix_keys == 0:
        o.copy_(new_out)
        return None
    k_prefix, v_prefix = prefix_kv or _gather_prefix(
        k_buffer, v_buffer, kv_indices, plan, k_scale, v_scale
    )
    pre_out, pre_lse = flash_attn_varlen_func(
        q if plan.q_rows is None else q.index_select(0, plan.q_rows),
        k_prefix,
        v_prefix,
        plan.cu_q,
        plan.cu_k,
        plan.max_new,
        plan.max_chunk,
        softmax_scale=sm_scale,
        causal=False,
        return_lse=True,
    )[:2]
    _merge(
        o,
        new_out,
        new_lse,
        pre_out,
        pre_lse,
        plan.pre_first,
        plan.pre_step,
        plan.pre_count,
    )
    return k_prefix, v_prefix


# Key rows of one KV head per gather program.
GATHER_BLOCK_ROWS = 32


@triton.jit(do_not_specialize=["num_rows", "num_kv_heads", "head_end", "head_rows"])
def _gather_prefix_kernel(
    k_out,
    v_out,
    k_buf,
    v_buf,
    kv_indices,
    num_rows,
    num_kv_heads,
    head_end,
    head_rows,
    k_scale,
    v_scale,
    buf_stride,
    buf_head_stride,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """BLOCK_ROWS (key, KV head) rows of K (program_id(1) == 0) or V: key r reads
    cache slot kv_indices[r], or kv_indices[r + head_rows] from r = head_end on."""
    s = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    sm = s < num_rows * num_kv_heads
    r = s // num_kv_heads
    r += tl.where(r >= head_end, head_rows, 0)
    slot = tl.load(kv_indices + r, mask=sm, other=0).to(tl.int64)
    src = slot[:, None] * buf_stride + (s % num_kv_heads)[:, None] * buf_head_stride
    dst = s.to(tl.int64)[:, None] * D
    d = tl.arange(0, BLOCK_D)[None, :]
    m = sm[:, None] & (d < D)
    if tl.program_id(1) == 0:
        _upcast(k_out + dst + d, k_buf + src + d, k_scale, m)
    else:
        _upcast(v_out + dst + d, v_buf + src + d, v_scale, m)


@triton.jit
def _upcast(out_ptrs, in_ptrs, scale, mask):
    """BF16(fp32(x) * scale): an exact upcast and the rounding of a BF16 tensor's
    multiply by a Python float."""
    x = tl.load(in_ptrs, mask=mask).to(tl.float32)
    tl.store(out_ptrs, (x * scale).to(tl.bfloat16), mask=mask)


def _gather_prefix(k_buffer, v_buffer, kv_indices, plan, k_scale, v_scale):
    """The prefix keys and values in BF16 ([num_prefix_keys, Hkv, D] each), in
    one launch."""
    _, num_kv_heads, D = k_buffer.shape
    num_rows = plan.num_prefix_keys
    k = k_buffer.new_empty(num_rows, num_kv_heads, D, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    _gather_prefix_kernel[(triton.cdiv(num_rows * num_kv_heads, GATHER_BLOCK_ROWS), 2)](
        k,
        v,
        k_buffer,
        v_buffer,
        kv_indices,
        num_rows,
        num_kv_heads,
        plan.head_end,
        plan.head_rows,
        k_scale,
        v_scale,
        k_buffer.stride(0),
        k_buffer.stride(1),
        D=D,
        BLOCK_ROWS=GATHER_BLOCK_ROWS,
        BLOCK_D=triton.next_power_of_2(D),
    )
    return k, v


# Query rows of one head per merge program.
MERGE_BLOCK_T = 16


@triton.jit(do_not_specialize=["T", "new_lse_stride", "pre_lse_stride"])
def _merge_kernel(
    o_ptr,
    new_ptr,
    new_lse_ptr,
    pre_ptr,
    pre_lse_ptr,
    first_ptr,
    step_ptr,
    count_ptr,
    T,
    new_lse_stride,
    pre_lse_stride,
    o_stride,
    new_stride,
    pre_stride,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """BLOCK_T query rows of one head: each row's new-token output and its
    prefix-chunk outputs, weighted by exp(lse - max lse), summed in chunk order."""
    h = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, BLOCK_D)
    tm = t < T
    tdm = tm[:, None] & (d < D)[None, :]
    t = t.to(tl.int64)
    first = tl.load(first_ptr + t, mask=tm, other=0).to(tl.int64)
    step = tl.load(step_ptr + t, mask=tm, other=0).to(tl.int64)
    count = tl.load(count_ptr + t, mask=tm, other=0)
    new_lse = tl.load(new_lse_ptr + h * new_lse_stride + t, mask=tm, other=0.0)
    m = new_lse
    for c in range(tl.max(count, 0)):
        live = c < count
        r = first + c * step
        lse = tl.load(pre_lse_ptr + h * pre_lse_stride + r, mask=live, other=0.0)
        m = tl.where(live, tl.maximum(m, lse), m)
    w = tl.exp(new_lse - m)
    new = tl.load(new_ptr + t[:, None] * new_stride + h * D + d[None, :], mask=tdm)
    num = new.to(tl.float32) * w[:, None]
    den = w
    for c in range(tl.max(count, 0)):
        live = c < count
        r = first + c * step
        lse = tl.load(pre_lse_ptr + h * pre_lse_stride + r, mask=live, other=0.0)
        w = tl.exp(lse - m)
        pre = tl.load(
            pre_ptr + r[:, None] * pre_stride + h * D + d[None, :],
            mask=tdm & live[:, None],
        )
        num = tl.where(live[:, None], num + pre.to(tl.float32) * w[:, None], num)
        den = tl.where(live, den + w, den)
    out = (num / den[:, None]).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + t[:, None] * o_stride + h * D + d[None, :], out, mask=tdm)


def _merge(o, new_out, new_lse, pre_out, pre_lse, first, step, count) -> None:
    """``o`` [T, H, D] from the new-token output [T, H, D] with its lse [H, T] and
    the prefix-chunk outputs [rows, H, D] with their lse [H, rows]."""
    T, H, D = o.shape
    _merge_kernel[(H, triton.cdiv(T, MERGE_BLOCK_T))](
        o,
        new_out,
        new_lse,
        pre_out,
        pre_lse,
        first,
        step,
        count,
        T,
        new_lse.stride(0),
        pre_lse.stride(0),
        o.stride(0),
        new_out.stride(0),
        pre_out.stride(0),
        D=D,
        BLOCK_T=MERGE_BLOCK_T,
        BLOCK_D=triton.next_power_of_2(D),
        # Rounds each product before adding it; a fused multiply-add changes
        # the last bit of some outputs.
        enable_fp_fusion=False,
    )


def build(
    num_heads: int,
    head_dim: int,
    kv_buffers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Compiles the merge kernel for this model's heads (one row with no prefix
    chunk) and the prefix gather for each ``(k_buffer, v_buffer)`` pair, the KV
    cache tensors it reads (one row from slot 0, into new tensors), so that no
    pass compiles them when it first runs. The cache tensors themselves are
    passed because the gather's variant follows their dtype, strides, alignment
    and size (a cache of 2 GiB or more takes no 32-bit offset range)."""
    if not kv_buffers:
        return
    device = kv_buffers[0][0].device
    out = torch.zeros(1, num_heads, head_dim, dtype=torch.bfloat16, device=device)
    lse = torch.zeros(num_heads, 1, dtype=torch.float32, device=device)
    zero = torch.zeros(1, dtype=torch.int32, device=device)
    _merge(out, out.clone(), lse, out.clone(), lse.clone(), zero, zero, zero)
    for k_buffer, v_buffer in kv_buffers:
        _gather_prefix(
            k_buffer, v_buffer, zero.long(), _Plan([1], [1], device), 1.0, 1.0
        )
