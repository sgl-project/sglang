# SPDX-License-Identifier: Apache-2.0
"""MiniMax sparse attention plans and kernels for SAIL."""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.kernels.msa_metadata import (
    _PAGE_SIZE,
    _force_init_local_scores_into,
    _pack_len_meta_into,
)

logger = logging.getLogger(__name__)

# msa_for_sail 0.1.1 sparse_topk_select.cuh rejects K >= 12288.
# K counts candidate pages after alignment, independently of the selected top-k.
_MAX_TOPK_SELECT_K_TILES = 12288


def _aligned_max_k_tiles(max_kv_len: int) -> int:
    """MSA's ``max_k_tiles`` for a KV length (128-aligned page-tile count)."""
    return ((max_kv_len + 127) // 128 + 127) // 128 * 128


def _prefill_chunk_token_cap(
    num_idx_heads: int,
    max_kv_len: int,
    score_itemsize: int = 4,
    *,
    round_up: bool = False,
) -> int:
    """Max query tokens per prefill chunk given the score-buffer budget (MB)."""
    if num_idx_heads <= 0 or max_kv_len <= 0 or score_itemsize <= 0:
        raise ValueError(
            "num_idx_heads, max_kv_len, and score_itemsize must all be positive"
        )
    budget = max(16, envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_MEM_BUDGET_MB.get()) * (
        1024 * 1024
    )
    per_token = num_idx_heads * _aligned_max_k_tiles(max_kv_len) * score_itemsize * 2
    if round_up:
        # Warmup must cover K*T at every shorter K, not just floor(budget/K)*K.
        return (budget + per_token - 1) // per_token
    return max(1, budget // per_token)


def _prefill_workspace_bytes(
    backend, qo_lens: list[int], device, *, indexer: bool
) -> int:
    """Match the two prefill plans in msa_for_sail 0.1.1."""
    import msa_for_sail.api as api

    total_q = sum(qo_lens)
    num_sms = api._get_num_cta(device)
    if indexer:
        heads = backend._ppu_msa_num_idx_heads
        kv_heads = 1
        qo_len = max(qo_lens)
        tile, _, occupancy = api._get_indexer_qotile_and_occupancy(
            qo_len, heads, kv_heads, num_sms
        )
    else:
        # Sparse attention expands each query token into a separate plan row.
        heads = backend._ppu_msa_num_q_heads
        kv_heads = backend.num_kv_heads
        qo_len = 1
        tile, _, occupancy = api._get_fmha_qotile_and_occupancy(
            qo_len, heads, kv_heads, num_sms, is_fp8=backend._ppu_msa_use_fp8_kvcache
        )
    pack = api._compute_pack_factor(qo_len, heads, kv_heads)
    # Graph-safe indexing and per-token sparse attention both size by total_q.
    return api._plan_splits_and_sizes(
        not indexer,
        tile,
        min(num_sms * occupancy, 256),
        len(qo_lens) if indexer else total_q,
        total_q,
        total_q * pack,
        pack,
        heads // pack,
        -1,
    )[-1]


@functools.lru_cache(maxsize=1)
def ppu_msa_available() -> bool:
    """Check the internal planner signature because the public API forwards kwargs."""
    try:
        import msa_for_sail as msa
        import msa_for_sail.api as api
    except Exception:
        return False

    try:
        required = (
            msa.allocate_graph_workspace,
            msa.fmha_sail,
            msa.fmha_sail_plan,
            msa.sparse_topk_select,
            api._get_workspace_buf,
            api._detect_paged_kv_layout,
            api._get_indexer_qotile_and_occupancy,
            api._get_fmha_qotile_and_occupancy,
            api._get_num_cta,
            api._compute_pack_factor,
            api._plan_splits_and_sizes,
            api._prefill_qlen_threshold,
        )
        if not all(map(callable, required)):
            return False
        plan_args = {
            "graph_safe",
            "given_workspace",
            "max_total_q",
            "max_qo_len_override",
            "qo_len_uniform_override",
            "max_kv_len_override",
            "use_fp8_kvcache",
        }
        return (
            hasattr(api._BuffTag, "sparse_topk_workspace")
            and plan_args <= inspect.signature(api._fmha_sail_plan).parameters.keys()
            and "max_score_dtype" in inspect.signature(api._fmha_sail).parameters
            and {"num_valid_pages", "output"}
            <= inspect.signature(msa.sparse_topk_select).parameters.keys()
        )
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


def _paged_nhd_view(cache: torch.Tensor) -> torch.Tensor:
    """Slot-major NHD pool -> MSA paged NHD view (no copy)."""
    max_slots, num_heads, head_dim = cache.shape
    assert max_slots % _PAGE_SIZE == 0, (
        f"KV pool size {max_slots} is not a multiple of page size {_PAGE_SIZE}"
    )
    return cache.view(max_slots // _PAGE_SIZE, _PAGE_SIZE, num_heads, head_dim)


# ============================================================================
# Decode/verify state: fixed-address buffers shared across CUDA-graph buckets
# ============================================================================


class _PpuMsaForwardState:
    """Persistent graph-safe forward buffers and per-forward plans.

    ``qo_len`` is the uniform number of query tokens each request carries in
    one forward: 1 for decode, ``speculative_num_draft_tokens`` for a
    TARGET_VERIFY batch (every request verifies the same draft width). Plans
    use bottom-right causal alignment, so query ``j`` of a request sees the
    first ``prefix + j + 1`` KV positions in both cases.
    """

    def __init__(self, backend, device, output_dtype, qo_len: int = 1):
        self.qo_len = int(qo_len)
        self.max_bs = backend._ppu_msa_max_bs
        self.max_ctx = backend.max_kv_len
        self.max_pages = (self.max_ctx + _PAGE_SIZE - 1) // _PAGE_SIZE
        self.need_build = True
        self.key = None
        self.capture_built = False
        self.indexer_plan = None
        self.attend_plan = None

        h_idx = backend._ppu_msa_num_idx_heads
        h_q = backend._ppu_msa_num_q_heads
        topk = backend.topk_blocks
        mb, mp, ql = self.max_bs, self.max_pages, self.qo_len
        t_cap = mb * ql
        self.h_idx = h_idx
        self.qo_buf = torch.full((mb,), ql, dtype=torch.int32, device=device)
        self.kv_buf = torch.zeros(mb, dtype=torch.int32, device=device)
        self.tok_pages = torch.zeros(t_cap, dtype=torch.int32, device=device)
        # The final packed request can select padding up to the aligned tile bound.
        self.k_tiles = _aligned_max_k_tiles(self.max_ctx)
        self.kv_indices = torch.zeros(
            (mb - 1) * mp + self.k_tiles, dtype=torch.int32, device=device
        )
        if ql > 1:
            self.qo_offsets_page = (
                torch.arange(ql, dtype=torch.int32, device=device) + _PAGE_SIZE
            )
            self.prefix_buf = torch.zeros(mb, dtype=torch.int32, device=device)
        self.topk_buf = torch.zeros(
            t_cap, h_idx, topk, dtype=torch.int32, device=device
        )
        if backend._ppu_msa_indexer_fp8:
            self.idx_q_fp8 = torch.zeros(
                t_cap,
                h_idx,
                backend.idx_head_dim,
                dtype=torch.float8_e4m3fn,
                device=device,
            )
        else:
            self.idx_q_fp8 = None
        if backend._ppu_msa_attend:
            self.out_buf = torch.zeros(
                t_cap, h_q, 128, dtype=output_dtype, device=device
            )
            if backend._ppu_msa_use_fp8_kvcache:
                self.attend_q_fp8 = torch.empty_like(
                    self.out_buf, dtype=torch.float8_e4m3fn
                )


def _forward_build(
    backend,
    st,
    forward_batch,
    bs,
    n_phys_pages: int,
    *,
    seq_lens: torch.Tensor,
) -> None:
    """Build both plans on device from post-write KV lengths on every replay."""
    from msa_for_sail import fmha_sail_plan

    if n_phys_pages <= 0:
        raise ValueError("MSA decode requires the physical cache page count")

    if bs > st.max_bs:
        raise ValueError(f"SAIL MSA batch {bs} exceeds plan capacity {st.max_bs}")
    device = st.kv_buf.device
    qo_lens = st.qo_buf[:bs]
    kv_lens = st.kv_buf[:bs]

    _pack_len_meta_into(
        st.kv_indices,
        backend.req_to_token,
        forward_batch.req_pool_indices,
        seq_lens,
        bs,
        st.max_pages,
        n_phys_pages,
        kv_lens=kv_lens,
        tok_pages=st.tok_pages if st.qo_len == 1 else None,
    )
    n_q = bs * st.qo_len
    if st.qo_len > 1:
        # Verify query j can see the prefix and the first j + 1 draft tokens.
        torch.sub(kv_lens, st.qo_len, out=st.prefix_buf[:bs])
        pages = st.tok_pages[:n_q].view(bs, st.qo_len)
        torch.add(
            st.prefix_buf[:bs].unsqueeze(1),
            st.qo_offsets_page.unsqueeze(0),
            out=pages,
        )
        pages.floor_divide_(_PAGE_SIZE)
    # One -inf base per step; layers overwrite visited tiles, padding stays -inf.
    st.max_score_active = torch.full(
        (st.h_idx, st.k_tiles, n_q),
        -float("inf"),
        dtype=backend._ppu_msa_score_dtype,
        device=device,
    )

    indexer_ws, attend_ws = backend._ppu_msa_shared.for_qo_len(st.qo_len)
    st.indexer_plan = fmha_sail_plan(
        qo_lens,
        kv_lens,
        backend._ppu_msa_num_idx_heads,
        num_kv_heads=1,
        page_size=_PAGE_SIZE,
        num_kv_splits=-1,
        output_maxscore=True,
        causal=True,
        graph_safe=True,
        max_qo_len_override=st.qo_len,
        qo_len_uniform_override=True,
        max_total_q=st.max_bs * st.qo_len,
        max_kv_len_override=st.max_ctx,  # required by output_maxscore=True
        given_workspace=indexer_ws,
        device=device,
    )
    if backend._ppu_msa_attend:
        st.attend_plan = fmha_sail_plan(
            qo_lens,
            kv_lens,
            backend._ppu_msa_num_q_heads,
            num_kv_heads=backend.num_kv_heads,
            page_size=_PAGE_SIZE,
            kv_block_num=backend.topk_blocks,
            num_kv_splits=-1,
            causal=True,
            use_fp8_kvcache=backend._ppu_msa_use_fp8_kvcache,
            graph_safe=True,
            max_qo_len_override=st.qo_len,
            qo_len_uniform_override=True,
            max_total_q=st.max_bs * st.qo_len,
            given_workspace=attend_ws,
            device=device,
        )
    else:
        st.attend_plan = None


def _decode_attend_triton(
    backend, q, k_cache, v_cache, topk, forward_batch
) -> torch.Tensor:
    """Triton sparse decode using MSA top-k page indices."""
    from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
        flash_decode_with_gqa_share_sparse,
    )

    topk_h = topk.permute(1, 0, 2).contiguous()
    return flash_decode_with_gqa_share_sparse(
        q=q,
        sink=None,
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=backend.req_to_token,
        seq_lens=forward_batch.seq_lens,
        slot_ids=forward_batch.req_pool_indices,
        block_size=backend.block_size_k,
        topk_idx=topk_h,
    )


def _select_topk(backend, scores, tok_pages, topk):
    from msa_for_sail import sparse_topk_select

    _force_init_local_scores_into(
        scores, tok_pages, backend.init_blocks, backend.local_blocks
    )
    sparse_topk_select(
        scores, backend.topk_blocks, num_valid_pages=scores.shape[1], output=topk
    )
    if not backend._ppu_msa_attend:
        # Triton counts nonnegative IDs, then reads that many leading entries.
        # Pack each query/head independently, preserving the selected page order.
        invalid = (topk < 0) | (topk >= tok_pages[:, None, None])
        order = torch.argsort(invalid.int(), dim=-1, stable=True)
        torch.gather(topk.masked_fill(invalid, -1), -1, order, out=topk)


def _decode_layer(backend, st, bs, q, idx_q, idx_k_cache, k_cache, v_cache):
    """Run one sparse layer's indexer and optional direct NHD attend.

    ``bs`` counts requests; token-shaped buffers are indexed by
    ``bs * st.qo_len`` (one token for decode, the draft width for verify).
    """
    from msa_for_sail import fmha_sail

    n_q = bs * st.qo_len
    kv_indices = st.kv_indices
    max_score = st.max_score_active
    idx_k_paged = _paged_nhd_view(idx_k_cache)
    if st.idx_q_fp8 is not None and idx_q.dtype != torch.float8_e4m3fn:
        # fp8 indexer: idx_k_cache is already an e4m3 pool; stage idx_q
        # through the fixed-address fp8 buffer (graph-safe cast).
        idx_q = st.idx_q_fp8[:n_q].copy_(idx_q)
    fmha_sail(
        idx_q,
        idx_k_paged,
        idx_k_paged,
        st.indexer_plan,
        kv_indices=kv_indices,
        output_o=False,
        output_maxscore=True,
        max_score=max_score,
        sm_scale=backend._ppu_msa_idx_scale,
    )
    topk = st.topk_buf[:n_q]
    _select_topk(backend, max_score, st.tok_pages[:n_q], topk)
    if st.capture_built:
        # A different backend can replace the device-global cache after capture.
        from msa_for_sail.api import _BuffTag, _get_workspace_buf

        backend._ppu_msa_shared.captured_topk_workspaces.add(
            _get_workspace_buf(_BuffTag.sparse_topk_workspace, max_score.device)
        )

    if not backend._ppu_msa_attend:
        return None

    attend_q = q
    if backend._ppu_msa_use_fp8_kvcache:
        attend_q = st.attend_q_fp8[:n_q].copy_(q)
    out = st.out_buf[:n_q]
    fmha_sail(
        attend_q,
        _paged_nhd_view(k_cache),
        _paged_nhd_view(v_cache),
        st.attend_plan,
        kv_indices=kv_indices,
        kv_block_indexes=topk,
        out=out,
        sm_scale=backend._ppu_msa_scale,
        output_maxscore=False,
    )
    return out


def msa_ppu_forward_decode(
    backend,
    q: torch.Tensor,
    idx_q: torch.Tensor,
    idx_k_cache: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    forward_batch,
    *,
    verify_meta=None,
):
    """Run decode or fixed-width TARGET_VERIFY with one plan per forward.

    Verify uses the graph-owned post-write lengths (prefix + draft width).
    Decode uses the lengths from the batch directly.
    """
    n_q = q.shape[0]
    if n_q == 0:
        return None, q.new_zeros(0, q.shape[1] * q.shape[2])

    if verify_meta is None:
        st = backend._ppu_msa_dec
        seq_lens = forward_batch.seq_lens
        bs = n_q
    else:
        st = backend._ppu_msa_ver
        prefix_lens, seq_lens, cu_seqlens = verify_meta
        bs = seq_lens.shape[0]

    capturing = torch.cuda.is_current_stream_capturing()
    key = (id(forward_batch), seq_lens.data_ptr(), bs)
    # Capture must record the plan kernels even after an eager warmup.
    if st.need_build or st.key != key or (capturing and not st.capture_built):
        _forward_build(
            backend,
            st,
            forward_batch,
            bs,
            _paged_nhd_view(k_cache).shape[0],
            seq_lens=seq_lens,
        )
        st.key = key
        st.capture_built = capturing
        st.need_build = False

    out = _decode_layer(backend, st, bs, q, idx_q, idx_k_cache, k_cache, v_cache)
    if out is None:
        topk = st.topk_buf[:n_q]
        if verify_meta is None:
            out = _decode_attend_triton(
                backend, q, k_cache, v_cache, topk, forward_batch
            )
        else:
            out = _extend_layer_triton(
                backend,
                q,
                k_cache,
                v_cache,
                topk,
                cu_seqlens,
                seq_lens,
                prefix_lens,
                st.qo_len,
                forward_batch,
            )
    return None, out.reshape(n_q, -1)


# ============================================================================
# Prefill: eager chunked indexer + whole-batch direct NHD attend
# ============================================================================


def _prefill_chunks(ext_lens, kv_lens, cap):
    """Group whole requests, splitting only those that exceed the score budget."""
    start = 0
    while start < len(ext_lens):
        length = ext_lens[start]
        if not length:
            start += 1
            continue
        if length > cap:
            # Every segment still reads the original page table from page zero.
            # Bottom-right causal alignment uses the KV length at its end.
            prefix = kv_lens[start] - length
            for offset in range(0, length, cap):
                size = min(cap, length - offset)
                yield start, [size], [prefix + offset + size]
            start += 1
            continue

        end = start + 1
        while end < len(ext_lens) and ext_lens[end] and length + ext_lens[end] <= cap:
            length += ext_lens[end]
            end += 1
        yield start, ext_lens[start:end], kv_lens[start:end]
        start = end


def _plan_indexer_chunk(chunk, num_heads, workspace):
    from msa_for_sail import fmha_sail_plan

    # Keep adaptive splitting: a short query chunk can still see a very long KV.
    # Device lengths and explicit bounds avoid host synchronization on replan.
    return fmha_sail_plan(
        chunk["qo_lens"],
        chunk["kv_lens"],
        num_heads,
        num_kv_heads=1,
        page_size=_PAGE_SIZE,
        num_kv_splits=-1,
        output_maxscore=True,
        causal=True,
        graph_safe=True,
        max_total_q=chunk["T"],
        max_qo_len_override=chunk["max_qo"],
        max_kv_len_override=chunk["max_kv"],
        qo_len_uniform_override=chunk["uniform"],
        given_workspace=workspace,
        device=workspace.device,
    )


def _extend_build(
    backend,
    q,
    forward_batch,
    seq_lens,
    extend_seq_lens,
    extend_seq_lens_cpu,
    *,
    n_phys_pages=None,
):
    """Build per-forward prefill state: chunked indexer plan + whole-batch attend plan."""
    device = q.device
    bs = seq_lens.shape[0]
    total_q = q.shape[0]
    if bs == 0:
        raise ValueError("SAIL MSA prefill planning requires a non-empty batch")

    if n_phys_pages is None:
        raise ValueError("MSA prefill requires the physical cache page count")

    from msa_for_sail import fmha_sail_plan

    if extend_seq_lens_cpu is not None:
        ext_list = [int(x) for x in extend_seq_lens_cpu]
    else:
        ext_list = extend_seq_lens.tolist()
    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    kv_list = (seq_lens_cpu if seq_lens_cpu is not None else seq_lens).tolist()

    h_idx = backend._ppu_msa_num_idx_heads
    h_kv = backend.num_kv_heads
    topk = backend.topk_blocks

    max_pages_cap = (backend.max_kv_len + _PAGE_SIZE - 1) // _PAGE_SIZE
    # Zero-fill: padding tiles may read past sum_pages, and only the last
    # packed slice can pass the table end, by up to the aligned tile count.
    # Size for that worst case and resolve the overshoot to physical page 0,
    # matching the decode path's persistent buffer guarantee.
    kv_indices = torch.zeros(
        (bs - 1) * max_pages_cap + _aligned_max_k_tiles(backend.max_kv_len),
        dtype=torch.int32,
        device=device,
    )
    _pack_len_meta_into(
        kv_indices,
        backend.req_to_token,
        forward_batch.req_pool_indices,
        seq_lens,
        bs,
        max_pages_cap,
        n_phys_pages,
    )
    page_offsets = [0]
    for length in kv_list:
        page_offsets.append(page_offsets[-1] + (length + _PAGE_SIZE - 1) // _PAGE_SIZE)

    cap_tokens = _prefill_chunk_token_cap(
        h_idx,
        max(kv_list),
        backend._ppu_msa_score_dtype.itemsize,
    )
    chunks = []
    indexer_bytes = 0
    token_base = 0
    for first, qo, kv in _prefill_chunks(ext_list, kv_list, cap_tokens):
        # Absolute positions include the prefix and any earlier segments.
        pos = torch.cat(
            [
                torch.arange(k - n, k, dtype=torch.int32, device=device)
                for n, k in zip(qo, kv)
            ]
        )
        qo_lens, kv_lens = torch.tensor([qo, kv], dtype=torch.int32).to(
            device, non_blocking=True
        )
        chunk = {
            "T": sum(qo),
            "q_begin": token_base,
            "qo_lens": qo_lens,
            "kv_lens": kv_lens,
            "max_qo": max(qo),
            "max_kv": max(kv),
            "uniform": min(qo) == max(qo),
            "kv_indices": kv_indices[
                page_offsets[first] : page_offsets[first + len(qo)]
            ],
            "tok_pages": (pos + _PAGE_SIZE) >> 7,
            "k_tiles": _aligned_max_k_tiles(max(kv)),
        }
        # Adaptive split counts depend on the shape, so the longest chunk
        # does not necessarily need the largest workspace.
        size = _prefill_workspace_bytes(backend, qo, device, indexer=True)
        indexer_bytes = max(indexer_bytes, size)
        chunks.append(chunk)
        token_base += chunk["T"]

    # A plan aliases its workspace. Only a single chunk can keep its plan
    # across layers. Multiple chunks plan and execute in order on one stream.
    indexer_workspace = torch.empty(indexer_bytes, dtype=torch.uint8, device=device)
    if len(chunks) == 1:
        chunks[0]["plan"] = _plan_indexer_chunk(chunks[0], h_idx, indexer_workspace)

    scratch = torch.empty(
        h_idx * max(ch["k_tiles"] * ch["T"] for ch in chunks),
        dtype=backend._ppu_msa_score_dtype,
        device=device,
    )
    for ch in chunks:
        size = h_idx * ch["k_tiles"] * ch["T"]
        ch["max_score"] = scratch[:size].view(h_idx, ch["k_tiles"], ch["T"])

    # Whole-batch attend plan (eager; planner consumes CPU lengths, no D2H).
    attend_plan = None
    attend_workspace = None
    if backend._ppu_msa_attend:
        from msa_for_sail.api import _prefill_qlen_threshold

        # Eager CSR prefill manages its own workspace. Only short queries
        # need a dedicated buffer to keep the legacy plan alive across layers.
        if max(ext_list) <= _prefill_qlen_threshold(True):
            size = _prefill_workspace_bytes(backend, ext_list, device, indexer=False)
            attend_workspace = torch.empty(size, dtype=torch.uint8, device=device)
        attend_plan = fmha_sail_plan(
            torch.tensor(ext_list, dtype=torch.int32),
            torch.tensor(kv_list, dtype=torch.int32),
            backend._ppu_msa_num_q_heads,
            num_kv_heads=h_kv,
            page_size=_PAGE_SIZE,
            kv_block_num=topk,
            num_kv_splits=-1,
            causal=True,
            use_fp8_kvcache=backend._ppu_msa_use_fp8_kvcache,
            given_workspace=attend_workspace,
        )

    state = {
        "chunks": chunks,
        "indexer_workspace": indexer_workspace,
        "attend_plan": attend_plan,
        "attend_workspace": attend_workspace,
        "kv_indices": kv_indices,
        "topk_buf": torch.zeros(total_q, h_idx, topk, dtype=torch.int32, device=device),
    }
    if backend._ppu_msa_attend:
        state["out_buf"] = torch.zeros(
            total_q, backend._ppu_msa_num_q_heads, 128, dtype=q.dtype, device=device
        )
        if backend._ppu_msa_use_fp8_kvcache:
            state["attend_q_fp8"] = torch.empty_like(
                state["out_buf"], dtype=torch.float8_e4m3fn
            )
    return state


def _extend_layer_triton(
    backend,
    q,
    k_cache,
    v_cache,
    topk_buf,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    max_seqlen_q,
    forward_batch,
) -> torch.Tensor:
    """Triton attention for prefill and fixed-width verify with ATTEND=0."""
    from sglang.kernels.ops.attention.minimax_sparse.prefill.topk_sparse import (
        flash_prefill_with_gqa_share_sparse,
    )

    topk_h = topk_buf.permute(1, 0, 2).contiguous()
    return flash_prefill_with_gqa_share_sparse(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        sink=None,
        req_to_token=backend.req_to_token,
        slot_ids=forward_batch.req_pool_indices[: seq_lens.shape[0]],
        topk_idx=topk_h,
        block_size_q=backend.block_size_q,
        block_size_k=backend.block_size_k,
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        max_seqlen_q=max_seqlen_q,
        # MiniMax uses one token per query block. Reuse offsets to avoid
        # get_cu_seqblocks() synchronizing the device during verify capture.
        cu_seqblocks_q=cu_seqlens,
        max_seqblock_q=max_seqlen_q,
    )


def _extend_reuse_key(forward_batch, extend_seq_lens_cpu, total_q):
    """Stable reuse key for the per-forward prefill state (shared across layers)."""
    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    kv_key = tuple(seq_lens_cpu.tolist()) if seq_lens_cpu is not None else None
    ext_key = (
        tuple(int(x) for x in extend_seq_lens_cpu)
        if extend_seq_lens_cpu is not None
        else None
    )
    return (
        id(forward_batch),
        forward_batch.seq_lens.data_ptr(),
        total_q,
        ext_key,
        kv_key,
    )


def msa_ppu_forward_extend(
    backend,
    q: torch.Tensor,
    idx_q: torch.Tensor,
    idx_k_cache: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    forward_batch,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_seq_lens_cpu,
    max_seqlen_q: int,
):
    """SAIL MSA prefill entry. Returns (None, out)."""
    from msa_for_sail import fmha_sail

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "msa_ppu_forward_extend called under CUDA-graph capture; the SAIL MSA "
            "prefill path is eager-only. This should be unreachable (the backend "
            "routes captured extends to the Triton path)."
        )

    if extend_seq_lens_cpu is not None:
        total_q = sum(int(length) for length in extend_seq_lens_cpu)
    else:
        total_q = int(extend_seq_lens.sum().item())
    assert q.shape[0] >= total_q, (
        f"q has {q.shape[0]} tokens, fewer than the planned {total_q} tokens"
    )
    q = q[:total_q]
    if total_q == 0:
        return None, q.new_zeros(0, q.shape[1] * q.shape[2])
    assert idx_q.shape[0] >= total_q, (
        f"idx_q has {idx_q.shape[0]} tokens, fewer than the planned {total_q} tokens"
    )
    idx_q = idx_q[:total_q]

    key = _extend_reuse_key(forward_batch, extend_seq_lens_cpu, total_q)
    state = backend._ppu_msa_state
    if state is None or state["key"] != key:
        state = _extend_build(
            backend,
            q,
            forward_batch,
            seq_lens,
            extend_seq_lens,
            extend_seq_lens_cpu,
            n_phys_pages=_paged_nhd_view(k_cache).shape[0],
        )
        state["key"] = key
        backend._ppu_msa_state = state

    idx_k_paged = _paged_nhd_view(idx_k_cache)
    topk_buf = state["topk_buf"]
    for ch in state["chunks"]:
        sl = slice(ch["q_begin"], ch["q_begin"] + ch["T"])
        idx_q_ch = idx_q[sl]
        if backend._ppu_msa_indexer_fp8:
            # Eager prefill fp8 cast (MSA fp8 OnlyScore uses scale 1.0).
            idx_q_ch = idx_q_ch.to(torch.float8_e4m3fn)
        # Both padding tiles and the previous chunk's scores must be cleared.
        scores = ch["max_score"].fill_(-float("inf"))
        plan = (
            ch["plan"]
            if "plan" in ch
            else _plan_indexer_chunk(
                ch, backend._ppu_msa_num_idx_heads, state["indexer_workspace"]
            )
        )
        fmha_sail(
            idx_q_ch,
            idx_k_paged,
            idx_k_paged,
            plan,
            kv_indices=ch["kv_indices"],
            output_o=False,
            output_maxscore=True,
            max_score=scores,
            sm_scale=backend._ppu_msa_idx_scale,
        )
        _select_topk(backend, scores, ch["tok_pages"], topk_buf[sl])

    if not backend._ppu_msa_attend:
        return None, _extend_layer_triton(
            backend,
            q,
            k_cache,
            v_cache,
            topk_buf,
            cu_seqlens,
            seq_lens,
            prefix_lens,
            max_seqlen_q,
            forward_batch,
        )

    attend_q = q
    if backend._ppu_msa_use_fp8_kvcache:
        attend_q = state["attend_q_fp8"].copy_(q)
    out = state["out_buf"]
    fmha_sail(
        attend_q,
        _paged_nhd_view(k_cache),
        _paged_nhd_view(v_cache),
        state["attend_plan"],
        kv_indices=state["kv_indices"],
        kv_block_indexes=topk_buf,
        out=out,
        sm_scale=backend._ppu_msa_scale,
        output_maxscore=False,
    )
    return None, out


# ============================================================================
# Gate, shared state init, warmup
# ============================================================================


def _num_idx_heads_after_tp(sparse_cfg, attn_tp_size: int) -> int:
    """Indexer-head TP split (same as minimax_m3.py)."""
    total_idx = sparse_cfg["sparse_num_index_heads"]
    idx_tp = min(attn_tp_size, total_idx)
    if total_idx % idx_tp != 0:
        return -1
    return total_idx // idx_tp


def _ragged_verify_compact(speculative_algorithm) -> bool:
    from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algorithm = SpeculativeAlgorithm.from_string(speculative_algorithm)
    return algorithm.supports_ragged_verify() and ragged_verify_compact_enabled()


def _msa_ppu_config_reason(
    sparse_cfg,
    *,
    page_size: int,
    head_dim: int,
    num_kv_heads: int,
    num_idx_heads: int,
    main_dtype: torch.dtype,
    model_dtype: torch.dtype,
    max_context_len: int,
) -> Optional[str]:
    """Check the same constraints before allocation and against the actual pool."""
    from sglang.srt.configs.model_config import (
        get_minimax_sparse_disable_value_layer_ids,
        get_minimax_sparse_layer_ids,
        get_minimax_sparse_score_type,
    )
    from sglang.srt.runtime_context import get_memory, get_spec
    from sglang.srt.utils.device import get_device_sm

    if get_memory().enable_hisparse:
        return "HiSparse is not supported by SAIL MSA"
    sm = get_device_sm()
    if sm < 80:
        return "SM<80"
    if not envs.SGLANG_SAIL_MINIMAX_M3_MSA.get():
        return "SGLANG_SAIL_MINIMAX_M3_MSA=0"
    if not ppu_msa_available():
        return "msa_for_sail unavailable or API drifted"
    if sparse_cfg["sparse_block_size"] != _PAGE_SIZE:
        return "block_size_k!=128"
    if page_size != _PAGE_SIZE:
        return "page_size!=128"
    if sparse_cfg["sparse_topk_blocks"] != 16:
        return "topk_blocks!=16"
    if sparse_cfg["sparse_index_dim"] != 128:
        return "idx_head_dim!=128"
    if head_dim != 128:
        return "main head_dim!=128"
    if num_kv_heads == _PAGE_SIZE:
        return "num_kv_heads==128 is layout-ambiguous"
    if num_idx_heads != num_kv_heads:
        return "num_idx_heads!=num_kv_heads"
    if get_minimax_sparse_score_type(sparse_cfg) != "max":
        return "score_type!=max"
    _, sparse_layer_ids = get_minimax_sparse_layer_ids(sparse_cfg)
    disable_value_layer_ids = get_minimax_sparse_disable_value_layer_ids(sparse_cfg)
    if not set(sparse_layer_ids) <= set(disable_value_layer_ids):
        return "non-disable-value sparse layers exist (MSA produces no idx_o)"
    if main_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return "main KV dtype must be bf16 or fp8_e4m3"
    # Direct FP8 attention needs matching FP8 Q/K/V and a PPU0015 kernel.
    if (
        sm < 89
        and main_dtype == torch.float8_e4m3fn
        and envs.SGLANG_SAIL_MINIMAX_M3_MSA_ATTEND.get()
    ):
        return "SAIL direct attention with FP8 main KV requires SM89+"
    if model_dtype != torch.bfloat16:
        return "SAIL MSA requires bf16 model Q"
    if _aligned_max_k_tiles(max_context_len) >= _MAX_TOPK_SELECT_K_TILES:
        return "aligned max_k_tiles >= 12288 (context too long)"
    speculative_algorithm = get_spec().speculative_algorithm
    if speculative_algorithm is not None and _ragged_verify_compact(
        speculative_algorithm
    ):
        # Compact ragged verify mixes per-request draft widths; the MSA verify
        # plan needs one static width for every request.
        return "compact ragged verify (SGLANG_RAGGED_VERIFY_MODE=compact)"
    return None


def _indexer_fp8_enabled() -> bool:
    from sglang.srt.utils.device import get_device_sm

    value = envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_FP8.get()
    return get_device_sm() >= 89 and value is not False


def _validate_msa_layout():
    from sglang.srt.runtime_context import get_parallel, get_spec

    # The inherited Triton path also assumes local pages and linear verification.
    if get_parallel().attn_dcp_size > 1:
        raise ValueError("SAIL MiniMax sparse attention does not support DCP")

    spec = get_spec()
    # NGRAM can merge multiple draft sources even with topk=1.
    if spec.speculative_algorithm is not None and (
        spec.speculative_algorithm.upper() == "NGRAM"
        or (spec.speculative_eagle_topk or 1) > 1
    ):
        raise ValueError(
            "SAIL MiniMax sparse attention requires linear verification "
            "and does not support NGRAM or --speculative-eagle-topk > 1"
        )


def get_sail_msa_index_dtype(
    model_config, *, page_size: int, main_dtype: torch.dtype, model_dtype: torch.dtype
) -> torch.dtype:
    """Keep index K readable by Triton when MSA cannot run."""
    from sglang.srt.configs.model_config import (
        get_minimax_sparse_attention_config,
        uses_minimax_m3_nvfp4_native_stack,
    )
    from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
    from sglang.srt.runtime_context import get_parallel

    _validate_msa_layout()
    if (
        uses_minimax_m3_nvfp4_native_stack(model_config.quantization)
        or not _indexer_fp8_enabled()
    ):
        return model_dtype
    cfg = get_minimax_sparse_attention_config(model_config.hf_config)
    parallel = get_parallel()
    reason = _msa_ppu_config_reason(
        cfg,
        page_size=page_size,
        head_dim=model_config.head_dim,
        num_kv_heads=model_config.get_num_kv_heads(
            parallel.attn_tp_size, parallel.attn_dcp_size
        ),
        num_idx_heads=_num_idx_heads_after_tp(cfg, parallel.attn_tp_size),
        main_dtype=main_dtype,
        model_dtype=model_dtype,
        # Plans use the pool row width, including decode headroom.
        max_context_len=get_req_to_token_row_width(model_config.context_len),
    )
    return model_dtype if reason else torch.float8_e4m3fn


def configure_msa(backend, runner) -> Optional[str]:
    """Configure the SAIL backend or return the first reason for fallback."""
    from sglang.srt.layers.attention.linear.utils import max_verify_batch_size
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils.device import get_device_sm

    _validate_msa_layout()
    kv_pool = backend.kv_pool
    main_pool = kv_pool.main_pool
    tp = get_parallel().attn_tp_size
    num_idx_heads = _num_idx_heads_after_tp(backend._sparse_cfg, tp)
    reason = _msa_ppu_config_reason(
        backend._sparse_cfg,
        page_size=backend.page_size,
        head_dim=main_pool.head_dim,
        num_kv_heads=main_pool.head_num,
        num_idx_heads=num_idx_heads,
        main_dtype=main_pool.dtype,
        model_dtype=runner.dtype,
        max_context_len=backend.max_kv_len,
    )
    if reason:
        return reason

    indexer_fp8 = _indexer_fp8_enabled()
    expected_dtype = torch.float8_e4m3fn if indexer_fp8 else torch.bfloat16
    index_pool = kv_pool.index_k_pool or kv_pool.index_kv_pool
    if index_pool.dtype != expected_dtype:
        return f"index KV dtype!={expected_dtype}"
    if backend.index_cache_enabled:
        return "top-k index cache enabled (--index-topk-freq > 1)"
    if backend._loc_mapping is not None:
        return "hisparse loc_mapping enabled"

    sm89_plus = get_device_sm() >= 89
    # The FP8 indexer requires BF16 max_score even with an explicit override.
    score_bf16 = envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_SCORE_BF16.get()
    if score_bf16 is None:
        score_bf16 = sm89_plus
    backend._ppu_msa_indexer_fp8 = indexer_fp8
    backend._ppu_msa_score_dtype = (
        torch.bfloat16 if indexer_fp8 or score_bf16 else torch.float32
    )
    backend._ppu_msa_use_fp8_kvcache = (
        sm89_plus and main_pool.dtype == torch.float8_e4m3fn
    )
    backend._ppu_msa_num_idx_heads = num_idx_heads
    backend._ppu_msa_num_q_heads = runner.model_config.num_attention_heads // tp
    backend._ppu_msa_max_bs = max_verify_batch_size(runner.req_to_token_pool.size)
    backend._ppu_msa_attend = envs.SGLANG_SAIL_MINIMAX_M3_MSA_ATTEND.get()
    return None


class _PpuMsaSharedState:
    """Backend-level fixed-address plan workspaces, keyed by per-request qo_len.

    One entry per forward shape: qo_len 1 (decode) and the draft width
    (TARGET_VERIFY). Everything is allocated eagerly, before capture, so a
    captured plan build only writes into fixed addresses.
    """

    def __init__(self, backend):
        self._backend = backend
        self.captured_topk_workspaces = set()
        self._by_qo_len: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def for_qo_len(self, qo_len: int):
        entry = self._by_qo_len.get(qo_len)
        if entry is None:
            entry = self._allocate(qo_len)
            self._by_qo_len[qo_len] = entry
        return entry

    def _allocate(self, qo_len: int):
        from msa_for_sail import allocate_graph_workspace

        backend = self._backend
        allocate = functools.partial(
            allocate_graph_workspace,
            backend._ppu_msa_max_bs,
            max_qo_len=qo_len,
            page_size=_PAGE_SIZE,
            num_kv_splits=-1,
            device=backend.kv_pool.main_pool.device,
        )
        indexer_ws = allocate(
            backend._ppu_msa_num_idx_heads, num_kv_heads=1, output_maxscore=True
        )
        if not backend._ppu_msa_attend:
            return indexer_ws, None
        attend_ws = allocate(
            backend._ppu_msa_num_q_heads,
            num_kv_heads=backend.num_kv_heads,
            kv_block_num=backend.topk_blocks,
            use_fp8_kvcache=backend._ppu_msa_use_fp8_kvcache,
        )
        return indexer_ws, attend_ws


def init_msa_ppu_state(backend, runner) -> None:
    """Allocate the backend-held SAIL MSA state (call once after the gate passes)."""
    from sglang.srt.runtime_context import get_spec

    backend._ppu_msa_q_dtype = runner.dtype
    backend._ppu_msa_shared = _PpuMsaSharedState(backend)
    device = backend.kv_pool.main_pool.device
    backend._ppu_msa_dec = _PpuMsaForwardState(backend, device, runner.dtype)
    # Speculative decoding verifies a fixed draft width per request under the
    # decode graph; a dedicated state carries that width through the plan.
    spec = get_spec()
    verify_width = (
        int(spec.speculative_num_draft_tokens or 0)
        if spec.speculative_algorithm is not None
        else 0
    )
    backend._ppu_msa_ver = (
        _PpuMsaForwardState(backend, device, runner.dtype, qo_len=verify_width)
        if verify_width > 0
        else None
    )
    backend._ppu_msa_shared.for_qo_len(1)
    if verify_width > 0:
        backend._ppu_msa_shared.for_qo_len(verify_width)
    backend._ppu_msa_state = None  # per-forward prefill state
    backend._ppu_msa_scale = 128**-0.5
    backend._ppu_msa_idx_scale = float(backend.idx_head_dim) ** -0.5


def msa_ppu_warmup(backend) -> None:
    """Pre-capture warmup: JIT-compile MSA variants and pre-grow workspaces."""
    from types import SimpleNamespace

    from msa_for_sail import sparse_topk_select

    device = backend.kv_pool.main_pool.device
    q_dtype = backend._ppu_msa_q_dtype
    main_kv_dtype = backend.kv_pool.main_pool.dtype
    index_dtype = (
        backend.kv_pool.index_kv_pool.dtype
        if backend.kv_pool.index_kv_pool is not None
        else backend.kv_pool.index_k_pool.dtype
    )
    h_idx = backend._ppu_msa_num_idx_heads
    h_q = backend._ppu_msa_num_q_heads
    h_kv = backend.num_kv_heads
    st = backend._ppu_msa_dec

    # Pre-grow the select transpose workspace to its serving-time maximum.
    ver = backend._ppu_msa_ver
    t_max = max(
        st.max_bs * (ver.qo_len if ver is not None else 1),
        _prefill_chunk_token_cap(
            h_idx, st.max_ctx, backend._ppu_msa_score_dtype.itemsize, round_up=True
        ),
    )
    dummy_ms = torch.full(
        (h_idx, st.k_tiles, t_max),
        -float("inf"),
        dtype=backend._ppu_msa_score_dtype,
        device=device,
    )
    dummy_out = torch.empty(
        (t_max, h_idx, backend.topk_blocks), dtype=torch.int32, device=device
    )
    sparse_topk_select(
        dummy_ms, backend.topk_blocks, num_valid_pages=st.k_tiles, output=dummy_out
    )

    del dummy_ms, dummy_out

    # Mini end-to-end forwards to force-compile decode and prefill kernels.
    pages = 4
    k_cache = torch.randn(
        pages * _PAGE_SIZE, h_kv, 128, dtype=q_dtype, device=device
    ).to(main_kv_dtype)
    v_cache = torch.randn(
        pages * _PAGE_SIZE, h_kv, 128, dtype=q_dtype, device=device
    ).to(main_kv_dtype)
    # Indexer K dtype must match the index pool to compile the right variant.
    idx_k = torch.randn(
        pages * _PAGE_SIZE, 1, backend.idx_head_dim, dtype=q_dtype, device=device
    ).to(index_dtype)
    fake_fb = SimpleNamespace(
        seq_lens=torch.tensor([2 * _PAGE_SIZE], dtype=torch.int32, device=device),
        req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
    )

    for state in (st, ver):
        if state is None:
            continue
        n_q = state.qo_len
        verify_meta = None
        if state is ver:
            verify_meta = (
                fake_fb.seq_lens - n_q,
                fake_fb.seq_lens,
                torch.tensor([0, n_q], dtype=torch.int32, device=device),
            )
        msa_ppu_forward_decode(
            backend,
            torch.randn(n_q, h_q, 128, dtype=q_dtype, device=device),
            torch.randn(n_q, h_idx, backend.idx_head_dim, dtype=q_dtype, device=device),
            idx_k,
            k_cache,
            v_cache,
            fake_fb,
            verify_meta=verify_meta,
        )
        state.need_build = True  # Real forwards rebuild with live metadata.

    msa_ppu_forward_extend(
        backend,
        torch.randn(4, h_q, 128, dtype=q_dtype, device=device),
        torch.randn(4, h_idx, backend.idx_head_dim, dtype=q_dtype, device=device),
        idx_k,
        k_cache,
        v_cache,
        fake_fb,
        cu_seqlens=torch.tensor([0, 4], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([2 * _PAGE_SIZE], dtype=torch.int32, device=device),
        prefix_lens=torch.tensor(
            [2 * _PAGE_SIZE - 4], dtype=torch.int32, device=device
        ),
        extend_seq_lens=torch.tensor([4], dtype=torch.int32, device=device),
        extend_seq_lens_cpu=[4],
        max_seqlen_q=4,
    )
    backend._ppu_msa_state = None  # discard the warmup prefill state
    torch.cuda.synchronize()
    logger.info(
        "[MiniMaxSparse][SAIL MSA] warmup done (indexer=msa, main_attn=%s, "
        "max_bs=%d, k_tiles=%d, select_ws pre-grown to T=%d, verify_width=%s).",
        "msa(direct_nhd)" if backend._ppu_msa_attend else "triton",
        st.max_bs,
        st.k_tiles,
        t_max,
        ver.qo_len if ver is not None else "off",
    )
