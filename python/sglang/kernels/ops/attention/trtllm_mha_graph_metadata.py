"""Fused CUDA-graph metadata update for the TRTLLM MHA backend.

`TRTLLMHAAttnBackend._apply_cuda_graph_metadata` used to rebuild the
page table(s) and seqlen buffers with ~25 small aten ops per graph
replay (index gathers, floor_divide, cumsum, dtype casts, copies).
On some CPUs that is ~0.7-1.0 ms of pure host dispatch, repeated 4x
per decode step (2 draft-decode steps + target-verify + draft-extend)
on every TP rank. The resulting per-rank CPU jitter skews the
cudaGraphLaunch across ranks and is paid as spin time inside the first
custom all-reduce of every replayed graph.

This kernel performs the whole update in ONE launch:
  - cache_seqlens[i]  = seq_lens[i] + seqlen_offset            (int32)
  - cu_seqlens_k[1:]  = cumsum(cache_seqlens)                  (int32)
  - cu_seqlens_q[1:]  = cumsum(qlens) or arange*q_stride       (optional)
  - page_table[i, p]  = req_to_token[req_pool_indices[i],
                                     p * page_size] // page_size
  - swa_page_table    = full_to_swa_mapping[token] // page_size (optional)
  - swa_out_cache_loc = full_to_swa_mapping[out_cache_loc], zero padded
                                                               (optional)
"""

import triton
import triton.language as tl

# cu_seqlens_q handling inside the fused kernel
Q_MODE_NONE = 0  # cu_seqlens_q is preset (decode / target-verify)
Q_MODE_CUMSUM = 1  # cu_seqlens_q[1:] = cumsum(qlens)   (draft-extend)
Q_MODE_STRIDED = 2  # cu_seqlens_q[1:] = arange*q_stride (draft-extend v2)


@triton.jit
def update_trtllm_mha_graph_metadata_kernel(
    # inputs
    req_pool_indices_ptr,  # [bs] int
    seq_lens_ptr,  # [bs] int
    req_to_token_ptr,  # [pool_size, req_to_token_stride] int32
    full_v2p,
    swa_v2p,
    swa_mapping_ptr,  # [full_size + page_size + 1] int64, or None
    out_cache_loc_ptr,  # [num_out_tokens] int64, or None
    qlens_ptr,  # [bs] int, or None (Q_MODE_CUMSUM only)
    causal_seqlens_kv_global_ptr,  # [bs] int32, or None
    # outputs
    cache_seqlens_ptr,  # [bs] int32
    cu_seqlens_k_ptr,  # [bs + 1] int32
    cu_seqlens_q_ptr,  # [bs + 1] int32, or None
    page_table_ptr,  # [bs, page_table_stride] int32
    swa_page_table_ptr,  # [bs, swa_page_table_stride] int32, or None
    swa_out_cache_loc_ptr,  # [swa_out_len] int64, or None
    # scalars
    bs,
    seqlen_offset,  # added to seq_lens for cache_seqlens / cu_seqlens_k
    max_seq_pages,  # page-table columns to (re)write per row
    q_stride,  # Q_MODE_STRIDED stride
    causal_seqlen_offset,  # added to raw seq_lens for the speculative prefix
    num_out_tokens,  # valid prefix of out_cache_loc
    swa_out_len,  # full swa_out_cache_loc length (zero-padded tail)
    req_to_token_stride,
    page_table_stride,
    swa_page_table_stride,
    # constexpr
    PAGE_SIZE: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    HAS_SWA: tl.constexpr,
    HAS_SWA_OUT: tl.constexpr,
    Q_MODE: tl.constexpr,
    HAS_CAUSAL_SEQLENS: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    BS_BLOCK: tl.constexpr,
    # 1: the page tables are refreshed out-of-graph, so rebuild only the
    # seqlen metadata. Otherwise rebuild live pages from the current rows.
    SKIP_PAGE_TABLE: tl.constexpr = 0,
    ROW_TILES: tl.constexpr = 1,
):
    pid = tl.program_id(axis=0)
    # The final program is still the prefix sum. Only translated reads
    # use multiple tiles and they never launch SWA write programs.
    tile = pid % ROW_TILES
    pid = pid // ROW_TILES

    if pid < bs:
        raw_seqlen = tl.load(seq_lens_ptr + pid)
        global_seqlen = (raw_seqlen + seqlen_offset).to(tl.int32)
        seqlen = (global_seqlen // DCP_SIZE + (DCP_RANK < global_seqlen % DCP_SIZE)).to(
            tl.int32
        )
        if tile == 0:
            if HAS_CAUSAL_SEQLENS:
                tl.store(
                    causal_seqlens_kv_global_ptr + pid,
                    (raw_seqlen + causal_seqlen_offset).to(tl.int32),
                )
            tl.store(cache_seqlens_ptr + pid, seqlen)

        if not SKIP_PAGE_TABLE:
            req_pool_index = tl.load(req_pool_indices_ptr + pid).to(tl.int64)
            row_in = req_to_token_ptr + req_pool_index * req_to_token_stride
            row_out = page_table_ptr + pid.to(tl.int64) * page_table_stride
            if HAS_SWA:
                swa_row_out = (
                    swa_page_table_ptr + pid.to(tl.int64) * swa_page_table_stride
                )
            # Self-guard on the device-side seqlen: pages past cdiv(cache_seqlen,
            # PAGE_SIZE) keep stale values the attention kernels never read.
            num_live_pages = tl.minimum(tl.cdiv(seqlen, PAGE_SIZE), max_seq_pages)
            for i in range(tile, tl.cdiv(num_live_pages, PAGE_BLOCK), ROW_TILES):
                page_idx = i * PAGE_BLOCK + tl.arange(0, PAGE_BLOCK)
                mask = page_idx < num_live_pages
                token = tl.load(
                    row_in + page_idx.to(tl.int64) * PAGE_SIZE * DCP_SIZE + DCP_RANK,
                    mask=mask,
                    other=0,
                )
                local_token = token // DCP_SIZE
                page = local_token // PAGE_SIZE
                if full_v2p is not None:
                    # Row zero and unbound virtual pages read the sink.
                    virtual = tl.maximum(page, 0)
                    page = tl.maximum(tl.load(full_v2p + virtual, mask, 0), 0)
                    if HAS_SWA:
                        window = tl.maximum(tl.load(swa_v2p + virtual, mask, 0), 0)
                        tl.store(swa_row_out + page_idx, window, mask)
                tl.store(row_out + page_idx, page, mask=mask)
                if HAS_SWA and full_v2p is None:
                    token64 = token.to(tl.int64)
                    # Real req_to_token slots are >=0; the token>=0 guard + other=-1 mirror
                    # the swa_out_cache_loc -1 sentinel (uniform handling, no wrap).
                    swa_token = tl.load(
                        swa_mapping_ptr + token64, mask=mask & (token64 >= 0), other=-1
                    )
                    swa_page = tl.where(swa_token < 0, -1, swa_token // PAGE_SIZE)
                    tl.store(swa_row_out + page_idx, swa_page.to(tl.int32), mask=mask)
    elif pid == bs:
        # Single program: cu_seqlens_k (+ optional cu_seqlens_q) cumsum.
        offs = tl.arange(0, BS_BLOCK)
        mask = offs < bs
        global_seqlens = (
            tl.load(seq_lens_ptr + offs, mask=mask, other=0) + seqlen_offset
        ).to(tl.int32)
        seqlens = (
            global_seqlens // DCP_SIZE + (DCP_RANK < global_seqlens % DCP_SIZE)
        ).to(tl.int32)
        seqlens = tl.where(mask, seqlens, 0)
        tl.store(cu_seqlens_k_ptr + 1 + offs, tl.cumsum(seqlens, axis=0), mask=mask)
        if Q_MODE == 1:  # Q_MODE_CUMSUM
            qlens = tl.load(qlens_ptr + offs, mask=mask, other=0).to(tl.int32)
            qlens = tl.where(mask, qlens, 0)
            tl.store(cu_seqlens_q_ptr + 1 + offs, tl.cumsum(qlens, axis=0), mask=mask)
        if Q_MODE == 2:  # Q_MODE_STRIDED
            tl.store(
                cu_seqlens_q_ptr + 1 + offs,
                ((offs + 1) * q_stride).to(tl.int32),
                mask=mask,
            )
    else:
        # Remaining programs: swa_out_cache_loc translate + zero padding.
        if HAS_SWA_OUT:
            out_idx = (pid - bs - 1) * PAGE_BLOCK + tl.arange(0, PAGE_BLOCK)
            in_range = out_idx < swa_out_len
            is_real = in_range & (out_idx < num_out_tokens)
            loc = tl.load(out_cache_loc_ptr + out_idx, mask=is_real, other=0)
            translated = tl.load(
                swa_mapping_ptr + loc, mask=is_real & (loc >= 0), other=0
            )
            translated = tl.where(is_real & (loc < 0), -1, translated)
            tl.store(swa_out_cache_loc_ptr + out_idx, translated, mask=in_range)


def update_trtllm_mha_graph_metadata(
    *,
    req_pool_indices,
    seq_lens,
    req_to_token,
    cache_seqlens,
    cu_seqlens_k,
    page_table,
    bs: int,
    seqlen_offset: int,
    max_seq_pages: int,
    page_size: int,
    swa_mapping=None,
    swa_page_table=None,
    out_cache_loc=None,
    swa_out_cache_loc=None,
    cu_seqlens_q=None,
    qlens=None,
    q_stride: int = 0,
    q_mode: int = Q_MODE_NONE,
    causal_seqlens_kv_global=None,
    causal_seqlen_offset: int = 0,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    skip_page_table: bool = False,
    full_v2p=None,
    swa_v2p=None,
):
    """Launch the fused metadata update (one kernel for the whole replay init).

    Contract: only the live prefix (cdiv(cache_seqlens, page_size) pages) of each
    page_table / swa_page_table row is (re)written; the tail keeps stale values
    across replays, so consumers must bound reads by cache_seqlens.

    For unified decode, full_v2p and optional swa_v2p map virtual pages
    independently. Writes still use the iteration's prepared locations.
    skip_page_table leaves tables built outside the graph untouched.
    """
    if bs == 0:
        return

    # Launch-block width: page-table columns each program writes per iteration
    # (also the swa_out_cache_loc tile width). 512 keeps the per-program working
    # set small enough to stay off the register-pressure / occupancy cliff while
    # being wide enough to cover the static page-table width in few iterations.
    PAGE_BLOCK = 512
    if skip_page_table:
        # Dead pointers under SKIP_PAGE_TABLE=1; pass a valid dummy for codegen.
        page_table = cache_seqlens
        swa_page_table = None
    has_swa = swa_page_table is not None
    has_swa_out = swa_out_cache_loc is not None
    has_causal_seqlens = causal_seqlens_kv_global is not None
    if full_v2p is not None:
        assert not has_swa_out and full_v2p.stride(0) == 1
        assert not has_swa or (swa_v2p is not None and swa_v2p.stride(0) == 1)

    swa_out_len = swa_out_cache_loc.shape[0] if has_swa_out else 0
    if has_swa_out and out_cache_loc is not None:
        num_out_tokens = min(swa_out_len, out_cache_loc.shape[0])
    else:
        num_out_tokens = 0
    if num_out_tokens == 0:
        # All loads are masked out; pass a valid dummy pointer for codegen.
        out_cache_loc = swa_out_cache_loc

    grid_extra = triton.cdiv(swa_out_len, PAGE_BLOCK) if has_swa_out else 0
    # Parallelize dependent token and mapping loads on long rows. Bound the
    # number of idle programs when short requests replay a wide capture.
    row_tiles = 1
    if full_v2p is not None:
        row_tiles = max(1, min(triton.cdiv(max_seq_pages, PAGE_BLOCK), 1024 // bs))
    grid = (bs * row_tiles + 1 + grid_extra,)

    update_trtllm_mha_graph_metadata_kernel[grid](
        req_pool_indices,
        seq_lens,
        req_to_token,
        full_v2p,
        swa_v2p,
        swa_mapping,
        out_cache_loc,
        qlens,
        causal_seqlens_kv_global,
        cache_seqlens,
        cu_seqlens_k,
        cu_seqlens_q,
        page_table,
        swa_page_table,
        swa_out_cache_loc,
        bs,
        seqlen_offset,
        max_seq_pages,
        q_stride,
        causal_seqlen_offset,
        num_out_tokens,
        swa_out_len,
        req_to_token.stride(0),
        page_table.stride(0),
        swa_page_table.stride(0) if has_swa else 0,
        PAGE_SIZE=page_size,
        DCP_SIZE=dcp_size,
        DCP_RANK=dcp_rank,
        HAS_SWA=has_swa,
        HAS_SWA_OUT=has_swa_out,
        Q_MODE=q_mode,
        HAS_CAUSAL_SEQLENS=has_causal_seqlens,
        PAGE_BLOCK=PAGE_BLOCK,
        BS_BLOCK=triton.next_power_of_2(bs),
        SKIP_PAGE_TABLE=1 if skip_page_table else 0,
        ROW_TILES=row_tiles,
    )


@triton.jit
def _draft_step_seqlens_kernel(
    seq_lens_ptr,  # [bs] int
    cache_seqlens_ptr,  # [steps, cache_seqlens_stride] int32
    cu_seqlens_k_ptr,  # [steps, cu_seqlens_k_stride] int32
    bs,
    first_offset,
    cache_seqlens_stride,
    cu_seqlens_k_stride,
    BS_BLOCK: tl.constexpr,
):
    # One program per draft step s: cache_seqlens = seq_lens + first_offset + s, and its
    # cu_seqlens_k cumsum (cu_seqlens_k[s, 0] stays the preset 0).
    s = tl.program_id(axis=0)
    offs = tl.arange(0, BS_BLOCK)
    mask = offs < bs
    seqlens = tl.load(seq_lens_ptr + offs, mask=mask, other=0).to(tl.int32)
    seqlens = tl.where(mask, seqlens + first_offset + s, 0)
    tl.store(cache_seqlens_ptr + s * cache_seqlens_stride + offs, seqlens, mask=mask)
    tl.store(
        cu_seqlens_k_ptr + s * cu_seqlens_k_stride + 1 + offs,
        tl.cumsum(seqlens, axis=0),
        mask=mask,
    )


def update_draft_step_seqlens(
    *, seq_lens, cache_seqlens, cu_seqlens_k, bs: int, steps: int, first_offset: int
):
    """The cache_seqlens / cu_seqlens_k rows of ``steps`` draft decode steps in one launch:
    row s holds what ``update_trtllm_mha_graph_metadata`` writes at
    ``seqlen_offset = first_offset + s``."""
    if bs == 0 or steps == 0:
        return
    _draft_step_seqlens_kernel[(steps,)](
        seq_lens,
        cache_seqlens,
        cu_seqlens_k,
        bs,
        first_offset,
        cache_seqlens.stride(0),
        cu_seqlens_k.stride(0),
        BS_BLOCK=triton.next_power_of_2(bs),
    )
