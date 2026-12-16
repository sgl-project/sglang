import triton
import triton.language as tl

from sglang.kernels.ops.pdl_small import EARLY as _PDL_EARLY
from sglang.kernels.ops.pdl_small import ENABLED as _PDL_SMALL
from sglang.srt.layers.attention.qsa.mtp_lookup import DeferredMtpSparseIndices


@triton.jit
def _mtp_lookup_positions(
    IDX, REQ, CAPTURED_LEN, QPOS, row, c, T: tl.constexpr, TAIL: tl.constexpr
):
    req = tl.load(REQ + row).to(tl.int64)
    pos = tl.load(IDX + req * T + c, c < T - TAIL, -1)
    base = tl.load(CAPTURED_LEN + req).to(tl.int64)
    tail = base + c - (T - TAIL)
    qpos = tl.load(QPOS + row).to(tl.int64)
    return tl.where(
        c < T - TAIL, pos, tl.where((c < T) & (tail <= qpos), tail, -1)
    ).to(tl.int32)


@triton.jit
def _qsa_fused_kv_prepare(
    K,
    V,
    NK,
    NV,
    LOC,
    MAP,
    REQ,
    IDX,
    LENGTH,
    QPOS,
    COUNTS,
    OK,
    OV,
    LOOKUP_REQ,
    CAPTURED_LEN,
    LOOKUP_QPOS,
    H: tl.constexpr,
    D: tl.constexpr,
    MAP_STRIDE: tl.constexpr,
    NK_STRIDE: tl.constexpr,
    NV_STRIDE: tl.constexpr,
    T: tl.constexpr,
    S: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
    BT: tl.constexpr,
    R: tl.constexpr,
    G: tl.constexpr,
    EXPAND: tl.constexpr,
    RATIO: tl.constexpr,
    IB: tl.constexpr,
    CHAIN: tl.constexpr,
    PAGE: tl.constexpr,
    LOOKUP: tl.constexpr,
    TAIL: tl.constexpr,
    MIXED: tl.constexpr = False,
    PDL_SMALL: tl.constexpr = False,
    EARLY: tl.constexpr = False,
):
    if PDL_SMALL:
        tl.extra.cuda.gdc_wait()
        if EARLY:
            tl.extra.cuda.gdc_launch_dependents()
    tiles = tl.cdiv(S, B) + 2
    pid = tl.program_id(0)
    row = (pid // (G * tiles * H)) * G + pid % G
    tile = (pid // G) % tiles
    head = (pid // (G * tiles)) % H
    if row >= R:
        return
    req = tl.load(REQ + row)
    row_active = tl.load(LOC + row) != 0
    d = tl.arange(0, D)
    if tile < tl.cdiv(S, B):
        c = tile * B + tl.arange(0, B)
        if EXPAND:
            n = tl.minimum((tl.load(LENGTH + row) // RATIO), IB) * RATIO
            qpos = tl.load(QPOS + row)
            tail_start = (qpos + 1) // RATIO * RATIO
            if PAGE > 0:
                # Same count as the COUNTS tile below; the paged consumer never
                # reads past the page that holds it.
                tail_count = tl.maximum(
                    0, tl.minimum(qpos + 1, tl.load(LENGTH + row)) - tail_start
                )
                if tile * B >= (n + tail_count + PAGE - 1) // PAGE * PAGE:
                    return
            blocks = tl.load(IDX + row * IB + c // RATIO, c < IB * RATIO, -1)
            expanded = blocks * RATIO + c % RATIO
            tail_off = c - n
            tail = tail_start + tail_off
            pos = tl.where(
                (c < n) & (blocks >= 0),
                expanded,
                tl.where(
                    (tail_off >= 0) & (tail_off < RATIO - 1) & (tail < qpos + 1),
                    tail,
                    -1,
                ),
            )
        else:
            if LOOKUP:
                pos = _mtp_lookup_positions(
                    IDX, LOOKUP_REQ, CAPTURED_LEN, LOOKUP_QPOS, row, c, T, TAIL
                )
            else:
                pos = tl.load(IDX + row * T + c, c < T, -1)
        length = tl.load(LENGTH + row)
        valid = (pos >= 0) & (pos < length) & (c < T)
        valid = valid & row_active
        slot = tl.load(MAP + req.to(tl.int64) * MAP_STRIDE + pos, valid, 0).to(tl.int64)
        if EXPAND and CHAIN and W > 1:
            group_row = row // W * W
            first_pos = length - 1 - row % W
            relative_pos = pos - first_pos
            fresh = valid & (relative_pos >= 0)
            input_row = tl.where(fresh, group_row + relative_pos, 0)
        else:
            input_row = tl.full((B,), 0, tl.int32)
            fresh = tl.full((B,), False, tl.int1)
            for j in tl.static_range(W):
                candidate_row = row // W * W + j
                candidate_slot = tl.load(LOC + candidate_row)
                matches = valid & (candidate_slot != 0) & (slot == candidate_slot)
                input_row = tl.where(matches, candidate_row, input_row)
                fresh = fresh | matches
        oldoff = slot[:, None] * H * D + head * D + d[None, :]
        nkoff = input_row.to(tl.int64)[:, None] * NK_STRIDE + head * D + d[None, :]
        nvoff = input_row.to(tl.int64)[:, None] * NV_STRIDE + head * D + d[None, :]
        # MIXED: new rows arrive in BF16 over an FP8 cache (cast here, as the cache write below does);
        # tiles without a fresh row (almost all of them) read only the cache.
        if not MIXED:
            kp = tl.where(fresh[:, None], NK + nkoff, K + oldoff)
            vp = tl.where(fresh[:, None], NV + nvoff, V + oldoff)
            k = tl.load(kp, valid[:, None], 0.0)
            v = tl.load(vp, valid[:, None], 0.0)
        elif tl.max((valid & fresh).to(tl.int32), axis=0) > 0:
            newm = (valid & fresh)[:, None]
            oldm = (valid & ~fresh)[:, None]
            k = tl.where(newm, tl.load(NK + nkoff, newm, 0.0).to(OK.dtype.element_ty), tl.load(K + oldoff, oldm, 0.0))
            v = tl.where(newm, tl.load(NV + nvoff, newm, 0.0).to(OV.dtype.element_ty), tl.load(V + oldoff, oldm, 0.0))
        else:
            k = tl.load(K + oldoff, valid[:, None], 0.0)
            v = tl.load(V + oldoff, valid[:, None], 0.0)
        outoff = (row.to(tl.int64) * S + c[:, None]) * H * D + head * D + d[None, :]
        tl.store(OK + outoff, k, (c < S)[:, None])
        tl.store(OV + outoff, v, (c < S)[:, None])
    elif tile == tl.cdiv(S, B):
        slot = tl.load(LOC + row).to(tl.int64)
        k = tl.load(NK + row.to(tl.int64) * NK_STRIDE + head * D + d).to(
            K.dtype.element_ty
        )
        v = tl.load(NV + row.to(tl.int64) * NV_STRIDE + head * D + d).to(
            V.dtype.element_ty
        )
        tl.store(K + slot * H * D + head * D + d, k, slot != 0)
        tl.store(V + slot * H * D + head * D + d, v, slot != 0)
    elif head == 0:
        if EXPAND:
            n = tl.minimum((tl.load(LENGTH + row) // RATIO), IB) * RATIO
            qpos = tl.load(QPOS + row)
            tail_start = (qpos + 1) // RATIO * RATIO
            length = tl.load(LENGTH + row)
            tail_count = tl.maximum(0, tl.minimum(qpos + 1, length) - tail_start)
            tl.store(COUNTS + row, n + tail_count)
        else:
            c = tl.arange(0, BT)
            if LOOKUP:
                pos = _mtp_lookup_positions(
                    IDX, LOOKUP_REQ, CAPTURED_LEN, LOOKUP_QPOS, row, c, T, TAIL
                )
            else:
                pos = tl.load(IDX + row * T + c, c < T, -1)
            length = tl.load(LENGTH + row)
            tl.store(COUNTS + row, tl.sum(((pos >= 0) & (pos < length)).to(tl.int32)))


def fused_kv_prepare(
    k_cache,
    v_cache,
    k,
    v,
    loc,
    req_to_token,
    row_requests,
    indices,
    sequence_lengths,
    counts,
    packed_k,
    packed_v,
    width,
    compress_ratio=1,
    query_positions=None,
    chain_positions=False,
    visible_page_size=0,
):
    """With block indices (compress_ratio > 1) and ``visible_page_size`` set, a
    row's packed K/V is written only up to its valid count rounded up to that
    page: a paged consumer bounded by ``counts`` never reads further, and the
    rest of the row keeps whatever the buffer held."""
    rows, input_topk = indices.shape
    topk = input_topk * compress_ratio + compress_ratio - 1
    if rows == 0:
        return
    heads, dim = k_cache.shape[1:]
    lookup = isinstance(indices, DeferredMtpSparseIndices)
    if lookup:
        assert compress_ratio == 1
    stride = packed_k.shape[0] // rows
    block = 8 if compress_ratio > 1 and rows <= 4 else 16
    _qsa_fused_kv_prepare[(rows * heads * (triton.cdiv(stride, block) + 2),)](
        k_cache,
        v_cache,
        k,
        v,
        loc,
        req_to_token,
        row_requests,
        indices.indices if lookup else indices,
        sequence_lengths,
        query_positions,
        counts,
        packed_k,
        packed_v,
        indices.requests if lookup else None,
        indices.captured_len if lookup else None,
        indices.positions if lookup else None,
        heads,
        dim,
        req_to_token.stride(0),
        k.stride(0),
        v.stride(0),
        topk,
        stride,
        width,
        block,
        triton.next_power_of_2(topk),
        rows,
        width,
        compress_ratio > 1,
        compress_ratio,
        input_topk,
        chain_positions,
        visible_page_size if compress_ratio > 1 else 0,
        lookup,
        indices.tail_width if lookup else 0,
        **({"MIXED": True} if k.dtype != k_cache.dtype else {}),
        num_warps=4,
        launch_pdl=_PDL_SMALL,
        PDL_SMALL=_PDL_SMALL,
        EARLY=_PDL_SMALL and _PDL_EARLY,
    )
