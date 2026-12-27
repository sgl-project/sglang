"""Ascend NPU relative-bias paged attention for Inkling-2."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.hardware_backend.npu.inkling2.ops import gate_sink, num_ai_cores
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, layer_window_locs
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
    has_forward_context,
)
from sglang.srt.runtime_context import get_parallel

_LOG2E = 1.4426950408889634
_MAX_SCORE_ELEMENTS = 32 * 1024 * 1024


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "stride_qt",
        "stride_qh",
        "stride_kb",
        "stride_kp",
        "stride_kh",
        "stride_vb",
        "stride_vp",
        "stride_vh",
        "stride_rt",
        "stride_rh",
        "stride_ot",
        "stride_oh",
        "stride_lt",
        "stride_table",
    ]
)
def _npu_rel_bias_decode_attn_kernel(
    Q,
    K,
    V,
    RelBiasRev,
    Out,
    Lse,
    BlockTable,
    SeqLens,
    scale_log2,
    num_reqs,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_rt,
    stride_rh,
    stride_ot,
    stride_oh,
    stride_lt,
    stride_table,
    NUM_KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """UB-safe Ascend Triton decode attention with 3D per-token relative bias & LSE."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_work = num_reqs * NUM_KV_HEADS
    base = total_work // num_progs
    extra = total_work % num_progs
    work_start = pid * base + tl.minimum(pid, extra)
    work_count = base + tl.where(pid < extra, 1, 0)

    d = tl.arange(0, D)
    m_offs = tl.arange(0, BLOCK_M)
    off_n = tl.arange(0, BLOCK_N)
    stride_qt_64 = stride_qt.to(tl.int64)
    stride_qh_64 = stride_qh.to(tl.int64)
    stride_kb_64 = stride_kb.to(tl.int64)
    stride_kp_64 = stride_kp.to(tl.int64)
    stride_kh_64 = stride_kh.to(tl.int64)
    stride_vb_64 = stride_vb.to(tl.int64)
    stride_vp_64 = stride_vp.to(tl.int64)
    stride_vh_64 = stride_vh.to(tl.int64)
    stride_rt_64 = stride_rt.to(tl.int64)
    stride_rh_64 = stride_rh.to(tl.int64)
    stride_ot_64 = stride_ot.to(tl.int64)
    stride_oh_64 = stride_oh.to(tl.int64)
    stride_lt_64 = stride_lt.to(tl.int64)
    stride_table_64 = stride_table.to(tl.int64)

    for work_idx in range(work_count):
        item = work_start + work_idx
        req = item // NUM_KV_HEADS
        kv_head = item % NUM_KV_HEADS

        seq_len = tl.load(SeqLens + req)
        req_64 = req.to(tl.int64)
        table = BlockTable + req_64 * stride_table_64
        kv_h_k = kv_head.to(tl.int64) * stride_kh_64
        kv_h_v = kv_head.to(tl.int64) * stride_vh_64

        for g0 in range(0, GROUP, BLOCK_M):
            g_idx = g0 + m_offs
            row_valid = g_idx < GROUP
            head = (kv_head * GROUP + g_idx).to(tl.int64)

            if seq_len <= 0:
                zeros = tl.zeros((BLOCK_M, D), dtype=tl.float32)
                tl.store(
                    Out
                    + req_64 * stride_ot_64
                    + head[:, None] * stride_oh_64
                    + d[None, :],
                    zeros,
                    mask=row_valid[:, None],
                )
                tl.store(
                    Lse + req_64 * stride_lt_64 + head,
                    tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32),
                    mask=row_valid,
                )
            else:
                q = tl.load(
                    Q
                    + req_64 * stride_qt_64
                    + head[:, None] * stride_qh_64
                    + d[None, :],
                    mask=row_valid[:, None],
                    other=0.0,
                )
                q_pos = seq_len - 1
                lo = tl.maximum(seq_len - WINDOW, 0) if WINDOW > 0 else 0
                m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
                l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
                acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

                blk_first = lo // PAGE
                blk_end = (seq_len + PAGE - 1) // PAGE
                for blk_idx in range(blk_first, blk_end):
                    page = tl.maximum(tl.load(table + blk_idx), 0).to(tl.int64)
                    k_page_base = K + page * stride_kb_64 + kv_h_k
                    v_page_base = V + page * stride_vb_64 + kv_h_v
                    page_pos0 = blk_idx * PAGE
                    for tile_start in range(0, PAGE, BLOCK_N):
                        tile_lo = page_pos0 + tile_start
                        keys = tile_lo + off_n
                        key_valid = (keys >= lo) & (keys < seq_len)
                        slot_n = (tile_start + off_n).to(tl.int64)
                        k = tl.load(
                            k_page_base + slot_n[:, None] * stride_kp_64 + d[None, :],
                        )
                        k = tl.where(key_valid[:, None], k, 0.0)
                        s = tl.dot(q, tl.trans(k)) * scale_log2
                        # RelBiasRev is left/right zero-padded by BLOCK_N on host;
                        # clamping the scalar start offset keeps every tile branch-free,
                        # strictly in-bounds, unit +1 stride, with a pure 1D row mask.
                        rb_start = REL_EXTENT - 1 - q_pos + tile_lo
                        padded_start = tl.minimum(
                            tl.maximum(rb_start + BLOCK_N, 0),
                            REL_EXTENT + BLOCK_N,
                        )
                        padded_cols = (padded_start + off_n).to(tl.int64)
                        rb = tl.load(
                            RelBiasRev
                            + req_64 * stride_rt_64
                            + head[:, None] * stride_rh_64
                            + padded_cols[None, :],
                            mask=row_valid[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        s = s + rb * 1.4426950408889634
                        valid = row_valid[:, None] & key_valid[None, :]
                        s = tl.where(valid, s, float("-inf"))

                        m_new = tl.maximum(m_i, tl.max(s, axis=1))
                        active = m_new > float("-inf")
                        m_ref = tl.where(active, m_new, 0.0)
                        alpha = tl.where(active, tl.exp2(m_i - m_ref), 0.0)
                        p = tl.where(
                            valid & active[:, None],
                            tl.exp2(s - m_ref[:, None]),
                            0.0,
                        )
                        v = tl.load(
                            v_page_base + slot_n[:, None] * stride_vp_64 + d[None, :],
                        )
                        v = tl.where(key_valid[:, None], v, 0.0)
                        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                        l_i = l_i * alpha + tl.sum(p, axis=1)
                        m_i = m_new

                safe_l = tl.where(l_i > 0.0, l_i, 1.0)
                y = acc / safe_l[:, None]
                lse_nat = tl.where(
                    l_i > 0.0,
                    m_i * 0.6931471805599453 + tl.log(safe_l),
                    float("-inf"),
                )
                tl.store(
                    Out
                    + req_64 * stride_ot_64
                    + head[:, None] * stride_oh_64
                    + d[None, :],
                    y,
                    mask=row_valid[:, None],
                )
                tl.store(
                    Lse + req_64 * stride_lt_64 + head,
                    lse_nat,
                    mask=row_valid,
                )


def _paged_rel_bias_decode_triton(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    rel_bias: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    scaling: float,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch UB-safe Ascend Triton paged relative-bias decode attention."""
    num_reqs, num_heads, head_dim = q.shape
    page_size = k_pages.shape[1]
    num_kv_heads = k_pages.shape[2]
    group = num_heads // num_kv_heads
    rel_extent = rel_bias.shape[-1]
    out = torch.empty(
        (num_reqs, num_heads, head_dim), dtype=torch.float32, device=q.device
    )
    lse = torch.empty((num_reqs, num_heads), dtype=torch.float32, device=q.device)
    if num_reqs == 0:
        return out, lse
    block_n = 32 if (page_size % 32 == 0) else 16
    grid = (min(num_reqs * num_kv_heads, num_ai_cores(q.device)),)
    # Reverse and zero-pad last dim by block_n on both ends (16-elem aligned stride)
    # so in-kernel relative-bias load uses unit +1 stride with a pure 1D row mask.
    pad_left = block_n
    total_r = rel_extent + 2 * block_n
    pad_right = block_n + ((-total_r) % 16)
    rel_bias_rev = F.pad(
        rel_bias.flip(-1), (pad_left, pad_right), value=0.0
    ).contiguous()
    _npu_rel_bias_decode_attn_kernel[grid](
        q,
        k_pages,
        v_pages,
        rel_bias_rev,
        out,
        lse,
        block_table,
        seq_lens,
        scaling * _LOG2E,
        num_reqs,
        q.stride(0),
        q.stride(1),
        k_pages.stride(0),
        k_pages.stride(1),
        k_pages.stride(2),
        v_pages.stride(0),
        v_pages.stride(1),
        v_pages.stride(2),
        rel_bias_rev.stride(0),
        rel_bias_rev.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        block_table.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        GROUP=group,
        D=head_dim,
        PAGE=page_size,
        WINDOW=window,
        REL_EXTENT=rel_extent,
        BLOCK_M=16,
        BLOCK_N=block_n,
        multibuffer=False,
    )
    return out, lse


def _tiled_rel_bias_attention_single(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    *,
    q_start_pos: int,
    k_start_pos: int,
    scaling: float,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tiled causal/SWA relative-bias attention for one sequence.

    Returns `(out_fp32 [Q, H, D], lse_fp32 [Q, H])` where `lse` is natural log.
    """
    q_len, num_heads, head_dim = q.shape
    k_len, num_kv_heads, _ = k.shape
    rel_extent = rel_bias.shape[-1]
    out = torch.zeros(
        (q_len, num_heads, head_dim), dtype=torch.float32, device=q.device
    )
    lse = torch.full(
        (q_len, num_heads), float("-inf"), dtype=torch.float32, device=q.device
    )
    if q_len == 0 or k_len == 0:
        return out, lse

    tile_q = max(1, _MAX_SCORE_ELEMENTS // (num_heads * max(k_len, rel_extent)))
    keys = k.float().permute(1, 2, 0)  # [H_kv, D, K]
    vals = v.float().transpose(0, 1)  # [H_kv, K, D]
    group = num_heads // num_kv_heads

    for start in range(0, q_len, tile_q):
        stop = min(start + tile_q, q_len)
        left = (
            max(k_start_pos, q_start_pos + start - window + 1)
            if window > 0
            else k_start_pos
        )
        right = min(k_start_pos + k_len, q_start_pos + stop)
        if right <= left:
            continue
        span = slice(left - k_start_pos, right - k_start_pos)
        q_pos = torch.arange(q_start_pos + start, q_start_pos + stop, device=q.device)
        k_pos = torch.arange(left, right, device=q.device)
        delta = q_pos[:, None] - k_pos[None, :]  # [Qt, Kt]

        q_tile = (
            q[start:stop]
            .float()
            .transpose(0, 1)
            .reshape(num_kv_heads, group * (stop - start), head_dim)
        )
        scores = torch.bmm(q_tile, keys[:, :, span]).view(
            num_heads, stop - start, right - left
        )
        scores = scores * scaling

        rb_tile = rel_bias[start:stop].float().transpose(0, 1)  # [H, Qt, R]
        safe_delta = delta.clamp(0, rel_extent - 1).expand(num_heads, -1, -1)
        bias = rb_tile.gather(-1, safe_delta)
        bias = bias.masked_fill(delta.unsqueeze(0) >= rel_extent, 0.0)
        scores = scores + bias

        invalid = delta < 0
        if window > 0:
            invalid = invalid | (delta >= window)
        scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))

        tile_lse = torch.logsumexp(scores, dim=-1)  # [H, Qt]
        probs = torch.exp(scores - tile_lse.unsqueeze(-1))
        probs = torch.where(invalid.unsqueeze(0), 0.0, probs)
        res = torch.bmm(
            probs.reshape(num_kv_heads, group * (stop - start), right - left),
            vals[:, span],
        ).view(num_heads, stop - start, head_dim)
        out[start:stop] = res.transpose(0, 1)
        lse[start:stop] = tile_lse.transpose(0, 1)
    return out, lse


def _is_swa_layer(pool, layer_id: int) -> bool:
    if not isinstance(pool, SWAKVPool):
        return False
    mapping = pool.layers_mapping.get(layer_id)
    return bool(mapping is not None and mapping[1])


def _unwrap_attn_backend(forward_batch):
    backend = getattr(forward_batch, "attn_backend", None)
    if backend is None and has_forward_context():
        backend = get_attn_backend()
    if backend is None:
        return None
    resolve = getattr(backend, "resolve", None)
    if callable(resolve):
        return resolve(forward_batch.forward_mode)
    return getattr(backend, "full_attn_backend", backend)


def _resolve_write_loc(pool, attn, forward_batch):
    cache_loc = forward_batch.out_cache_loc
    physical = getattr(forward_batch, "out_cache_loc_is_physical", False)
    if not isinstance(pool, SWAKVPool):
        return KVWriteLoc(cache_loc, physical=physical)
    is_swa = _is_swa_layer(pool, attn.layer_id)
    if not is_swa:
        return KVWriteLoc(cache_loc, physical=physical)
    # Reuse AscendAttnBackend's pre-translated SWA loc when available.
    swa_loc = None
    backend = _unwrap_attn_backend(forward_batch)
    if backend is not None:
        meta = getattr(backend, "forward_metadata", None)
        if meta is not None:
            swa_loc = getattr(meta, "swa_out_cache_loc", None)
    if swa_loc is None:
        swa_loc = pool.translate_loc_from_full_to_swa(cache_loc)
    return KVWriteLoc(
        cache_loc,
        window_locs=layer_window_locs(pool, attn.layer_id, swa_loc),
        physical=physical,
    )


def _can_use_paged_decode_triton(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    rel_bias: torch.Tensor,
    page_size: int,
) -> bool:
    return (
        q.device.type == "npu"
        and k_buf.ndim == 4
        and v_buf.ndim == 4
        and page_size >= 16
        and page_size % 16 == 0
        and k_buf.shape[1] == page_size
        and q.stride(2) == 1
        and k_buf.stride(3) == 1
        and v_buf.stride(3) == 1
        and rel_bias.stride(2) == 1
        and rel_bias.shape[-1] > 0
        and q.dtype == k_buf.dtype == v_buf.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] >= 16
        and (q.shape[-1] & (q.shape[-1] - 1)) == 0
    )


def paged_rel_bias_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    attn,
    forward_batch,
    *,
    is_local: bool,
    sliding_window_size: int,
    save_kv_cache: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Save K/V and run Ascend NPU causal/SWA relative-bias paged attention."""
    mode = forward_batch.forward_mode
    tokens, num_heads, head_dim = q.shape
    if mode.is_idle() or tokens == 0:
        return (
            torch.zeros(
                (tokens, num_heads, head_dim), dtype=torch.float32, device=q.device
            ),
            torch.full(
                (tokens, num_heads), float("-inf"), dtype=torch.float32, device=q.device
            ),
        )

    pool = getattr(forward_batch, "token_to_kv_pool", None)
    if pool is None:
        pool = get_token_to_kv_pool()
    if save_kv_cache and forward_batch.out_cache_loc is not None:
        write_loc = _resolve_write_loc(pool, attn, forward_batch)
        pool.set_kv_buffer(attn, write_loc, k, v)

    k_buf, v_buf = pool.get_kv_buffer(attn.layer_id)
    is_swa = _is_swa_layer(pool, attn.layer_id)
    window = sliding_window_size if is_local else 0
    req_pool = getattr(forward_batch, "req_to_token_pool", None)
    if req_pool is None:
        req_pool = get_req_to_token_pool()
    req_to_token = req_pool.req_to_token
    req_indices = forward_batch.req_pool_indices
    seq_lens = forward_batch.seq_lens
    bs = forward_batch.batch_size
    page_size = int(getattr(pool, "page_size", 1))

    # Normalize FIA-layout 4D views `(num_pages * page_size, 1, H, D)` back to
    # zero-copy `(num_pages, page_size, H, D)` so ASCEND_USE_FIA=True stays on
    # the graph-safe Triton path.
    k_pages, v_pages = k_buf, v_buf
    if (
        k_buf.ndim == 4
        and v_buf.ndim == 4
        and k_buf.shape[1] == 1
        and v_buf.shape[1] == 1
        and page_size >= 16
        and k_buf.shape[0] % page_size == 0
        and v_buf.shape[0] % page_size == 0
        and k_buf.is_contiguous()
        and v_buf.is_contiguous()
    ):
        k_pages = k_buf.view(-1, page_size, k_buf.shape[2], k_buf.shape[3])
        v_pages = v_buf.view(-1, page_size, v_buf.shape[2], v_buf.shape[3])

    # Fast single-launch UB-safe Triton decode path on paged NPU KV pools.
    if (
        mode.is_decode()
        and tokens == bs
        and _can_use_paged_decode_triton(q, k_pages, v_pages, rel_bias, page_size)
    ):
        block_table = None
        backend = _unwrap_attn_backend(forward_batch)
        meta = (
            getattr(backend, "forward_metadata", None) if backend is not None else None
        )
        if meta is not None:
            cached_bt = (
                getattr(meta, "block_tables_swa", None)
                if is_swa
                else getattr(meta, "block_tables", None)
            )
            if cached_bt is not None and cached_bt.shape[0] >= bs:
                block_table = cached_bt[:bs].to(torch.int32).contiguous()
        if block_table is None:
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_lens_cpu is not None and seq_lens_cpu.numel() >= bs:
                max_len = int(seq_lens_cpu[:bs].max().item()) if bs > 0 else 0
            else:
                max_len = int(seq_lens[:bs].max().item()) if bs > 0 else 0
            max_cols = max(
                page_size, ((max_len + page_size - 1) // page_size) * page_size
            )
            req_rows = req_to_token[req_indices[:bs], :max_cols]
            first_slots = req_rows[:, ::page_size]
            if is_swa:
                first_slots = pool.translate_loc_from_full_to_swa(
                    first_slots.clamp(min=0)
                ).clamp(min=0)
            else:
                first_slots = first_slots.clamp(min=0)
            block_table = (first_slots // page_size).to(torch.int32).contiguous()
        return _paged_rel_bias_decode_triton(
            q,
            k_pages,
            v_pages,
            rel_bias,
            block_table,
            seq_lens[:bs].to(torch.int32).contiguous(),
            scaling=attn.scaling,
            window=window,
        )

    # General tiled path: handles prefill/extend, target_verify, page_size=1, and CPU UTs.
    k_flat = k_buf.reshape(-1, k_buf.shape[-2], k_buf.shape[-1])
    v_flat = v_buf.reshape(-1, v_buf.shape[-2], v_buf.shape[-1])
    out = torch.zeros(
        (tokens, num_heads, head_dim), dtype=torch.float32, device=q.device
    )
    lse = torch.full(
        (tokens, num_heads), float("-inf"), dtype=torch.float32, device=q.device
    )

    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    if seq_lens_cpu is not None and seq_lens_cpu.numel() >= bs:
        seq_lens_list = [int(x) for x in seq_lens_cpu[:bs].tolist()]
    else:
        seq_lens_list = [int(x) for x in seq_lens[:bs].tolist()]
    req_idx_list = [int(x) for x in req_indices[:bs].tolist()]
    if mode.is_decode():
        q_lens_list = [1] * bs
        kv_lens_list = seq_lens_list
        prefix_lens_list = [max(0, sl - 1) for sl in kv_lens_list]
    elif mode.is_target_verify():
        spec_info = getattr(forward_batch, "spec_info", None)
        draft_num = getattr(spec_info, "draft_token_num", None)
        if draft_num is None:
            draft_num = tokens // bs if bs > 0 else 0
        draft_num = int(draft_num)
        q_lens_list = [draft_num] * bs
        is_dflash = (
            spec_info is not None
            and getattr(getattr(spec_info, "spec_input_type", None), "name", None)
            == "DFLASH_VERIFY"
        )
        if is_dflash:
            kv_lens_list = seq_lens_list
            prefix_lens_list = [max(0, sl - draft_num) for sl in kv_lens_list]
        else:
            prefix_lens_list = seq_lens_list
            kv_lens_list = [sl + draft_num for sl in prefix_lens_list]
    else:
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if extend_seq_lens is None:
            extend_seq_lens = forward_batch.extend_seq_lens[:bs].tolist()
        q_lens_list = [int(x) for x in extend_seq_lens]
        kv_lens_list = seq_lens_list
        extend_prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if extend_prefix_lens is not None:
            prefix_lens_list = [int(x) for x in extend_prefix_lens]
        elif getattr(forward_batch, "extend_prefix_lens", None) is not None:
            prefix_lens_list = [
                int(x) for x in forward_batch.extend_prefix_lens[:bs].tolist()
            ]
        else:
            prefix_lens_list = [
                max(0, sl - ql) for sl, ql in zip(kv_lens_list, q_lens_list)
            ]

    q_off = 0
    for i in range(bs):
        ql = q_lens_list[i]
        sl = kv_lens_list[i]
        if ql <= 0 or sl <= 0:
            q_off += max(0, ql)
            continue
        q_start_pos = prefix_lens_list[i]
        k_lo = max(0, q_start_pos - window + 1) if window > 0 else 0
        locs = req_to_token[req_idx_list[i], k_lo:sl]
        if is_swa:
            locs = pool.translate_loc_from_full_to_swa(locs.clamp(min=0)).clamp(min=0)
        else:
            locs = locs.clamp(min=0)
        locs_l = locs.long()
        k_seq = k_flat.index_select(0, locs_l)
        v_seq = v_flat.index_select(0, locs_l)
        o_i, l_i = _tiled_rel_bias_attention_single(
            q[q_off : q_off + ql],
            k_seq,
            v_seq,
            rel_bias[q_off : q_off + ql],
            q_start_pos=q_start_pos,
            k_start_pos=k_lo,
            scaling=attn.scaling,
            window=window,
        )
        out[q_off : q_off + ql] = o_i
        lse[q_off : q_off + ql] = l_i
        q_off += ql
    return out, lse


def forward(
    attention,
    attn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    sources,
    positions: torch.Tensor,
    forward_batch,
) -> torch.Tensor:
    """Ascend NPU Inkling-2 relative-bias attention forward."""
    tokens = q.shape[0]
    q, k, v, r = attention._prologue(q, k, v, r, sources, positions, forward_batch)
    rel_bias = attention.rel_logits_proj(r)
    window = attention.rel_extent if attention.is_local else 0
    output, lse = paged_rel_bias_attention(
        q,
        k,
        v,
        rel_bias,
        attn,
        forward_batch,
        is_local=attention.is_local,
        sliding_window_size=window,
        save_kv_cache=True,
    )
    output = gate_sink(
        output.reshape(tokens, -1), gate, lse, sinks, output_dtype=q.dtype
    )
    output, _ = attention.wo_ud(output)
    return get_parallel().attn_tp_group.all_reduce(output)
