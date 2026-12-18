"""Inkling2 prefill on the UA-Gluon fork: the window KV staging and the launchers of
inkling2_ua_gluon_hip's kernel for local (sliding-window) and global layers. The kernel
computes the bias itself from r and the transposed projection (FOLD); a precomputed sheared bias
(sglang.test.kernels.inkling2_ua_reference.rel_bias_sheared) is the reference path tests use.

Tested at Inkling2-Small's TP8 geometry only: one KV head and 6 query heads per rank, head dim
128, d_rel 16, bf16 q and KV, a local window of at most 1023 keys, global pages of PAGE_GLOBAL
tokens. triton_backend_hip.ua_supports gates the callers to it.

Sheared bias: row (t, h) holds the bias of key key0(t) + c at column c, with
key0(t) = floor8(pos(t)) - (E_PAD - 8), pos the token's absolute position. Distance d = pos - key
sits at column pos % 8 + E_PAD - 8 - d, so a row is the 1024 projected logits, reversed and shifted;
key0 being a multiple of 8 keeps each row's key run 16-byte aligned for the kernel's async copy.
Columns outside a row's written run are never initialised: the kernel reads them only for keys
its window or causal mask drops.

KV staging: per request, the window rail's prefix slots and the extend's K/V are copied into one
buffer as a 64-token-page sequence, behind 0-7 zero rows that start the request at an absolute
position that is a multiple of 8 (the kernel derives key0 from local positions). The zero rows sit
before the rail, so beyond every query's window. Rows past a request's end up to its page end are
zero: masked keys still meet V in the PV dot.
"""

import torch
import triton
import triton.language as tl

# the sheared reference layout's row width: E_PAD - 8 = 1032 >= window 1023, a column per key
E_PAD = 1040
_PAGE = (
    64  # the kernel's TILE_SIZE == BLOCK_SIZE fast path: one staging page per key tile
)
PAGE_GLOBAL = 128  # SGLang's KV page size for Inkling2 (--page-size 128); global layers read pages
# AITER 581579ab5's attn_2d gluon config for Inkling2-Small TP8 (6 q heads, 1 KV head, hd 128,
# bf16) at every prefill shape we measured, 17 to 16384 tokens.
_BLOCK_M = 128
_NUM_WARPS = 4
_MFMA_DIM = 32
_NUM_BUFFERS = 2
# the longest-first batch order holds the requests' block counts in one thread: up to 64 requests
_LPT_MAX_BS = 64
# global layers, one request of at most _SPLIT_MAX_T new tokens (a handful of query blocks on a
# 256-CU part): the keys run in _SPLITS splits of at least SPLIT_MIN_TILES tiles, then a combine
_SPLIT_MAX_T = 128
_SPLITS = 32
# ... buckets of at most one query block (16 rows: one block a request): 64 (the combine's
# split-by-split loop)
_SPLITS_ONE_BLOCK = 64
_SPLITS_LOCAL = 32
# global layers, 129 to 512 tokens (dozens of query blocks): fewer splits
_SPLIT_MAX_T_GLOBAL = 512
_SPLITS_MID = 8
# global layers, 513 to _SPLIT_MAX_T_LONG tokens (one round of query blocks or less: a long prefix's
# blocks each walk every key tile while most CUs idle): split too, into at most _SPLITS_LONG
# pieces a block, the kernel's choice per request (SPLIT_FIT). (4096 rows, 196 blocks: 8 splits
# measured 1.27-1.35x slower: the split path's hi + lo PV costs more than the idle CUs)
_SPLIT_MAX_T_LONG = 2048
_SPLITS_LONG = 16
# SPLIT_FIT: 16 splits a block, 8 or 16 of them live as the kernel chooses per request (a split-major
# 16-split grid put 8 live splits on half of each XCD's shader arrays: 1.4-1.7x slower than 8)
_SPLIT_FIT = True
# local layers: read the rails in place whatever the rail buffer's length (no staging launch)
_DIRECT_ALWAYS = True
# the longest-first program order on unsplit launches only (local batches need it too: their
# blocks' windows ramp up over each request's first 1023 tokens)
_LPT_UNSPLIT_ONLY = True
# split launches: grid (heads, splits, blocks), the blocks in order (the batch's before the empty
# slots' and the padding's, which exit at once)
_SPLIT_MAJOR = True
# global layers on a small (<= 2 GB) pool: the serving pool's page loader too (PAGED_TILE, the
# page's base rebased per tile), not the buffer-op gather over the whole pool
_SMALL_POOL_PAGED = True
# the kernel's round order (ROUND_REV) on unsplit program-order grids of over two rounds of
# _ROUND_CUS programs whose last round holds at most _ROUND_TAIL (one 16384-token extend: 781)
_ROUND_REV = True
_ROUND_CUS = 256
_ROUND_TAIL = 64
# one global request of 1-2 rounds of work-groups (an 8192-token extend's 391 programs): grid
# (heads, blocks, 2), and the kernel splits each block's keys in two when the request's work
# allows (a long prefix: blocks of near equal cost leave half the CUs idle in the 2nd round)
_LONG_SPLIT = True
# longest-first batch launches: the token count and (num_seqs == BS_P2) the request count as constants
_CONST_COUNTS = True
# global layers of 3 to 3.25 blocks per compute unit: the persistent launch (sglang PR #56755)
PERSIST = True
# global grids just over 3 rounds of work-groups (one 16384-token request: 781 blocks, 13 past
# 3 x 256): the tail ranks' blocks run as pieces of their keys when long (XS, the kernel's choice)
_XS = True
# ... and on global grids of one round of work-groups or less (the 4096-row buckets: 196 blocks
# over a long prefix leave 60 CUs idle): pieces a block (1: off), and the
# fewest key tiles of a block that is cut (a piece then walks at least 16 tiles)
_XS_ROUND1 = 16
# ... with the PV of a cut block's near (biased) tiles in hi + lo: pieces round P against their own running max,
# which put o up to 1.0026x the PR head's largest error (with this 0.09-0.38x; hi + lo on every tile cost 20%)
_XS_HILO = True
# ... and a cut block's last piece (its near tiles cost more, in hi + lo) this many tiles shorter than the others
# (measured best of 0 / 8 / 16 / 24 / 32 on 4,096 rows over 16k-250k keys)
_XS_EXTRA = 16
_XS_ROUND1_MIN_TILES = 256
# ... a piece's fixed cost, as a share of a whole block's key walk (the piece-count choice)
_XS_ROUND1_F = 0.01
# ... and the in-register bias (REG_G_LPT) on such a launch when longest-first (32-slot buckets)
_XS_ROUND1_REG_G = True
# longest-first (multi-slot) global grids of over 3 rounds of work-groups: the in-register bias
_REG_G_LPT = True
# ... and on the longest-first LONG_SPLIT launches (16- and 32-slot 8192-row buckets)
_REG_G_LPT_LS = True
# ... and on every longest-first unsplit global launch of over one round of work-groups (eager
# batches, 16/32-slot buckets; the 32-slot 513-4096-row buckets, one round, keep LDS-G)
_REG_G_LPT_ALL = True
# ... and the round order (ROUND_REV / ROUND_TRIPLE) on those longest-first grids' ranks
_ROUND_LPT = True
# the combine's loads (partials, every split's acc, gate, sink) issued together: one round trip
COMBINE_LOADS_FIRST = tl.constexpr(True)
# local 32-split launches: no programs for the splits past the window's tiles (always empty)
_LOCAL_LIVE_SPLITS = True
# the 32-split combine's warps
_COMBINE_WARPS_32 = 4
# the 32-split combine as the split-by-split loop (measured 10-13% faster on the serving image
# than the tile reduction, 4% slower on Triton 3.8)
COMBINE_LOOP_32 = tl.constexpr(True)
# the split combine (a token a program): the partials' loads not behind the q_end load and its
# branch; a padded token's stores masked instead
COMBINE_NO_QEND_WAIT = tl.constexpr(True)
# the 64-split combine (16-row buckets): a token whose rows have keys in split 0 only (a fresh prompt) takes split 0's
# partial, loaded with the max tile, instead of the split loop (one round trip, not the loop's)
COMBINE_ONE = tl.constexpr(True)
# o / lse launches (the second launch of a call that passes o and lse: tests only) plain unsplit: o and lse from one
# running max and sum, not a merge of key splits or pieces (whose rounding put lse / o above the PR head's at times)
_OLSE_UNSPLIT = True
_CU_COUNT = {}
# local unsplit launches of at most _LPT_MAX_BS requests: ROW_PACK (16384 tokens: 768 blocks, 3 rounds of 256 CUs, not
# 781: a 4th round of 13 whole blocks over a full window)
_ROW_PACK = True
# ... and the one-round global launches (XS_ROUND1's: 4,096 rows = 192 blocks, 4 pieces each = 3 rounds)
_ROW_PACK_XS1 = True
# ... and batched global launches just past 3 rounds (a 32-slot 16,384-row bucket: 812 programs, 800 packed)
_ROW_PACK_G3 = True


def _num_cus(device):
    """The device's compute units (cached; host only, no sync)."""
    if device.index not in _CU_COUNT:
        try:
            _CU_COUNT[device.index] = torch.cuda.get_device_properties(device).multi_processor_count
        except Exception:  # shortcut: no device to ask (an offline compile): gfx950's 256
            _CU_COUNT[device.index] = 256
    return _CU_COUNT[device.index]


@triton.jit
def _ua_split_combine_kernel(
    PM,
    PL,
    PAcc,
    QoIndptr,
    num_seqs,
    Gate,
    stride_gate,
    Sink,
    stride_tsink,
    Y,
    stride_y,
    O,
    stride_o0,
    stride_o1,
    LSE,
    stride_lse,
    H: tl.constexpr,
    HP2: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    WRITE_O: tl.constexpr,
    SeqLens=None,
    LONG_SPLIT: tl.constexpr = False,
    BLOCK_Q: tl.constexpr = 21,
    CUS: tl.constexpr = 256,
    TOK: tl.constexpr = 1,
    BSP: tl.constexpr = 1,
    XS_ROWS: tl.constexpr = 0,
    XsRec=None,
    S_LIVE: tl.constexpr = 0,
    FIT: tl.constexpr = False,
    XS_PACK: tl.constexpr = 0,
):
    """Token t's split-KV partials (raw row max, exp sum, un-normalised acc) merged, then the
    unsplit kernel's epilogue: o * sigmoid(gate) * sigmoid(lse - sink). A sequence whole in
    split 0 gets the unsplit lse (the weights are exactly 1 and 0). XS_ROWS > 0: the tail split's
    rows (tail block r // BLOCK_Q), merged into the token its record names (none: -1)."""
    if XS_ROWS > 0:
        for i in tl.static_range(TOK):
            r = tl.program_id(0) * TOK + i
            if r < XS_ROWS:
                rec = tl.load(XsRec + r // BLOCK_Q)
                if XS_PACK > 0:
                    # a packed block of XS_PACK rows (first token rec // 256, its first row's head
                    # (rec // 32) % 8): this token's heads in the block only
                    if (rec >= 0) & (r % BLOCK_Q < rec % 32):
                        _combine_token(
                            rec // 256 + r % BLOCK_Q, PM, PL, PAcc, Gate, stride_gate, Sink, stride_tsink,
                            Y, stride_y, O, stride_o0, stride_o1, LSE, stride_lse, H, HP2, D, S, WRITE_O,
                            tp=r, S_LIVE=S_LIVE, hrow=(r % BLOCK_Q) * H - (rec // 32) % 8, PKM=XS_PACK,
                        )  # fmt: skip
                elif (rec >= 0) & (r % BLOCK_Q < rec % 32):
                    _combine_token(
                        rec // 32 + r % BLOCK_Q, PM, PL, PAcc, Gate, stride_gate, Sink, stride_tsink,
                        Y, stride_y, O, stride_o0, stride_o1, LSE, stride_lse, H, HP2, D, S, WRITE_O,
                        tp=r, S_LIVE=S_LIVE,
                    )  # fmt: skip
        return
    q_end = tl.load(QoIndptr + num_seqs)
    todo = True
    if LONG_SPLIT:
        # Inkling2 LONG_SPLIT: the main kernel's choice, by the same integer math over the
        # batch's requests; an unsplit launch's rows were written by the main kernel
        ir = tl.arange(0, BSP)
        rq0 = tl.load(QoIndptr + tl.minimum(ir, num_seqs)).to(tl.int32)
        rq1 = tl.load(QoIndptr + tl.minimum(ir + 1, num_seqs)).to(tl.int32)
        rsl = tl.load(SeqLens + tl.minimum(ir, num_seqs - 1)).to(tl.int32)
        r_nb = (rq1 - rq0 + BLOCK_Q - 1) // BLOCK_Q
        ls_w = tl.sum(
            tl.where(r_nb > 0, r_nb * (rsl - (rq1 - rq0)) + (BLOCK_Q * r_nb * (r_nb + 1)) // 2, 0)
        )
        ls_l = tl.max(tl.where(r_nb > 0, rsl, 0))
        # (a batch splits only with one request with blocks)
        todo = (ls_l * CUS <= ls_w) & (tl.sum(tl.where(r_nb > 0, 1, 0)) == 1)
    if todo:
        # TOK tokens a program (LONG_SPLIT: fewer programs, so an unsplit launch's exit is quick)
        for i in tl.static_range(TOK):
            t = tl.program_id(0) * TOK + i
            if COMBINE_NO_QEND_WAIT and TOK == 1 and not LONG_SPLIT:
                # Inkling2: a token past q_end (bucket padding, < T: its partial rows and its
                # gate / sink rows lie inside their buffers) merges garbage and stores nothing;
                # the partials' loads do not wait for the q_end load
                _combine_token(
                    t, PM, PL, PAcc, Gate, stride_gate, Sink, stride_tsink, Y, stride_y, O,
                    stride_o0, stride_o1, LSE, stride_lse, H, HP2, D, S, WRITE_O, S_LIVE=S_LIVE, FIT=FIT,
                    qe_ptr=QoIndptr + num_seqs,
                )  # fmt: skip
            elif t < q_end:
                _combine_token(
                    t, PM, PL, PAcc, Gate, stride_gate, Sink, stride_tsink, Y, stride_y, O,
                    stride_o0, stride_o1, LSE, stride_lse, H, HP2, D, S, WRITE_O, S_LIVE=S_LIVE, FIT=FIT,
                )  # fmt: skip


@triton.jit
def _combine_token(
    t, PM, PL, PAcc, Gate, stride_gate, Sink, stride_tsink, Y, stride_y, O, stride_o0,
    stride_o1, LSE, stride_lse, H: tl.constexpr, HP2: tl.constexpr, D: tl.constexpr,
    S: tl.constexpr, WRITE_O: tl.constexpr, tp=None, S_LIVE: tl.constexpr = 0, qe_ptr=None,
    FIT: tl.constexpr = False, hrow=None, PKM: tl.constexpr = 0,
):  # fmt: skip
    if tp is None:
        # (the partials' row: the token, except on the tail split's rows)
        tp = t
    h = tl.arange(0, HP2)
    hm = h < H
    if hrow is not None:
        # (a packed block's token: its heads h with 0 <= hrow + h < PKM)
        hm = hm & (hrow + h >= 0) & (hrow + h < PKM)
    s = tl.arange(0, S)
    d = tl.arange(0, D)
    ml = (tp * H + h)[:, None] * S + s[None, :]
    cols = h[:, None] * D + d[None, :]
    # (8 / 16 splits: their loop's loads already overlap; the gate there stays in the epilogue)
    # the split-by-split loop (8 / 16 / 64 splits; 32 too when COMBINE_LOOP_32: measured faster
    # on the serving image than the (HP2, S) tile reduction)
    LOOP: tl.constexpr = S == 8 or S == 16 or S >= 64 or (S == 32 and COMBINE_LOOP_32)
    # (not on 2 splits (LONG_SPLIT): acc selected after the load changed o's rounding there, 1.0001x the PR
    # head's error; that combine keeps its acc load after m)
    LOADS_FIRST: tl.constexpr = COMBINE_LOADS_FIRST and not LOOP and S != 2
    ONE: tl.constexpr = COMBINE_ONE and LOOP and S >= 64 and not FIT
    GATE_FIRST: tl.constexpr = LOADS_FIRST
    if GATE_FIRST:
        # Inkling2: the epilogue's gate and sink issued with the partials (one round trip, not
        # one after the merge); the same values
        gate_f = tl.load(Gate + t * stride_gate + cols, mask=hm[:, None], other=0.0)
        sink_f = tl.load(Sink + t * stride_tsink + h, mask=hm, other=0.0)
    # each split's l is relative to exp2(round(M log2 e)), the main loop's rounded max: rescale
    # and add back that same rounded value (an unrounded M log2 e shifts lse by its rounding)
    if S_LIVE > 0 and S_LIVE < S:
        # Inkling2: splits past S_LIVE had no program (a local launch's splits past its
        # window's tiles: always empty); read as an empty split's -inf max and 0 sum
        sm = hm[:, None] & (s < S_LIVE)[None, :]
    else:
        sm = hm[:, None]
    m_raw = tl.load(PM + ml, mask=sm, other=float("-inf"))
    l = tl.load(PL + ml, mask=sm, other=0.0)
    if LOADS_FIRST:
        # every split's acc loaded with m (not after it, masked by its max): a split without a
        # key for the row is dropped by the select below, as the masked load dropped it
        acc_raw = tl.load(
            PAcc + ml[:, :, None] * D + d[None, None, :], mask=sm[:, :, None], other=0.0
        )
    if qe_ptr is not None:
        # (COMBINE_NO_QEND_WAIT: q_end as a lane load issued after the partials', used only by
        # the stores' mask)
        qe = tl.load(qe_ptr + h * 0)
    if ONE:
        l0 = tl.load(PL + (tp * H + h) * S, mask=hm, other=0.0)
        a0 = tl.load(PAcc + ((tp * H + h) * S)[:, None] * D + d[None, :], mask=hm[:, None], other=0.0)
    else:
        # (the short path's operands, never used: its branch folds away)
        l0 = 0.0
        a0 = 0.0
    m = m_raw * 1.4426950408889634
    mmax = tl.max(m, axis=1)
    mmax = tl.where(mmax > float("-inf"), mmax, 0.0)
    w = tl.exp2(m - mmax[:, None])
    if LOOP:
        # L and acc summed split by split, in split order: the (HP2, S) tile's cross-lane sums are
        # replicated across lanes, their rounding differs per lane, and which lane fed y differed
        # between the y-only and the o / lse variants; also 4-7 us faster (8 splits; 32 measured
        # 4% slower on Triton 3.8). A split of weight 0 (no key for the row: its acc unwritten) is
        # read but not used
        rows = (tp * H + h) * S
        L = tl.zeros([HP2], dtype=tl.float32)
        acc = tl.zeros([HP2, D], dtype=tl.float32)
        one = False
        m0 = mmax
        if ONE:
            # (splits are key ranges in order: no key in split 1 and one in split 0 = none past split 0; the
            # loop's other splits then add exactly 0)
            m0 = tl.load(PM + rows, mask=hm, other=float("-inf"))
            m1 = tl.load(PM + rows + 1, mask=hm, other=float("-inf"))
            one = (tl.max(tl.where(hm, m1, float("-inf")), axis=0) == float("-inf")) & (
                tl.min(tl.where(hm, m0, float("inf")), axis=0) > float("-inf")
            )
            if qe_ptr is not None:
                # (a padded token: nothing stored, so the short path)
                one = one | (t >= tl.max(qe, axis=0))
        if one:
            w_0 = tl.exp2(tl.fma(m0, 1.4426950408889634, 0.0) - mmax)
            L = tl.fma(l0, w_0, L)
            acc = tl.fma(tl.where((w_0 > 0.0)[:, None], a0, 0.0), w_0[:, None], acc)
        else:
            for j in tl.static_range(S_LIVE if S_LIVE > 0 and S_LIVE < S else S):
                # (S_LIVE: the XS one-round pieces; splits past them have no program)
                # (m_j: m's rounded product, not fused into the subtraction)
                m_j = tl.fma(tl.load(PM + rows + j, mask=hm, other=float("-inf")), 1.4426950408889634, 0.0)
                w_j = tl.exp2(m_j - mmax)
                L = tl.fma(tl.load(PL + rows + j, mask=hm, other=0.0), w_j, L)
                if FIT or S >= 32:
                    # (SPLIT_FIT: most splits of a request are empty; their acc, unwritten, not read;
                    # 64 splits: a short prefix's too)
                    a_j = tl.load(
                        PAcc + (rows + j)[:, None] * D + d[None, :],
                        mask=(hm & (m_j > float("-inf")))[:, None], other=0.0,
                    )  # fmt: skip
                else:
                    a_j = tl.load(
                        PAcc + (rows + j)[:, None] * D + d[None, :], mask=hm[:, None], other=0.0
                    )
                acc = tl.fma(tl.where((w_j > 0.0)[:, None], a_j, 0.0), w_j[:, None], acc)
    else:
        # (2 and 32 splits: the (HP2, S) tile covers the lanes once; its bits kept)
        L = tl.sum(l * w, axis=1)
        # a split without a key for the row (its max -inf) weighs 0: its acc is not read
        live = hm[:, None] & (m > float("-inf"))
        if LOADS_FIRST:
            acc = tl.where(live[:, :, None], acc_raw, 0.0)
        else:
            acc = tl.load(
                PAcc + ml[:, :, None] * D + d[None, None, :], mask=live[:, :, None], other=0.0
            )
        acc = tl.sum(acc * w[:, :, None], axis=1)
    has = L > 0.0
    L_safe = tl.where(has, L, 1.0)
    out = acc / L_safe[:, None]
    lse = tl.where(
        has,
        (mmax + tl.log2(L_safe)) * 0.6931471805599453,
        float("-inf"),
    )
    if GATE_FIRST:
        gate = gate_f.to(tl.float32)
        sink = sink_f.to(tl.float32)
    else:
        gate = tl.load(Gate + t * stride_gate + cols, mask=hm[:, None], other=0.0).to(
            tl.float32
        )
        sink = tl.load(Sink + t * stride_tsink + h, mask=hm, other=0.0).to(tl.float32)
    y = out * (1.0 / (tl.exp2(-gate * 1.4426950408889634) + 1.0))
    y = y * (1.0 / (tl.exp2(-(lse - sink) * 1.4426950408889634) + 1.0))[:, None]
    if qe_ptr is not None:
        # (COMBINE_NO_QEND_WAIT: a padded token's stores dropped)
        hm = hm & (t < qe)
    tl.store(Y + t * stride_y + cols, y.to(Y.dtype.element_ty), mask=hm[:, None])
    if WRITE_O:
        tl.store(
            O + t * stride_o0 + h[:, None] * stride_o1 + d[None, :],
            out.to(O.dtype.element_ty),
            mask=hm[:, None],
        )
        tl.store(LSE + t * stride_lse + h, lse, mask=hm)


@triton.jit
def _request_extent(QoIndptr, KvIndptr, SeqLens, i, WINDOW, PAGE: tl.constexpr):
    """(extend start, extend len, rail start, rail len, pad, staged len, staged pages) of request i.
    Only the rail's last WINDOW keys are staged: an older one no query attends to, and the window
    sub-pool may have released it (its id then reads back as the -1 tombstone)."""
    q0 = tl.load(QoIndptr + i)
    qn = tl.load(QoIndptr + i + 1) - q0
    p0 = tl.load(KvIndptr + i)
    pn_rail = tl.load(KvIndptr + i + 1) - p0
    pn = tl.minimum(pn_rail, WINDOW)
    p0 += pn_rail - pn
    pad = (tl.load(SeqLens + i) - qn - pn) % 8
    n = pad + pn + qn
    return q0, qn, p0, pn, pad, n, (n + PAGE - 1) // PAGE


@triton.jit
def _stage_window_kv_kernel(
    K,
    V,
    KPool,
    VPool,
    KS,
    VS,
    BlockTable,
    StagedLens,
    QoIndptr,
    KvIndptr,
    KvIndices,
    SeqLens,
    stride_k,
    stride_v,
    stride_kp,
    stride_vp,
    bs,
    max_pages,
    WINDOW,
    BS_P2: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
):
    # one program per staging page g; the requests' page counts, prefix-summed in one vector,
    # say which request owns it (a slot-padded graph batch costs one cheap program per page)
    g = tl.program_id(0)
    r = tl.arange(0, BS_P2)
    valid = r < bs
    q0_r = tl.load(QoIndptr + r, valid, other=0)
    qn_r = tl.load(QoIndptr + r + 1, valid, other=0) - q0_r
    p0_r = tl.load(KvIndptr + r, valid, other=0)
    pnr_r = tl.load(KvIndptr + r + 1, valid, other=0) - p0_r
    pn_r = tl.minimum(pnr_r, WINDOW)
    pad_r = (tl.load(SeqLens + r, valid, other=0) - qn_r - pn_r) % 8
    n_r = pad_r + pn_r + qn_r
    pages_r = tl.where(valid, (n_r + PAGE - 1) // PAGE, 0)
    end_r = tl.cumsum(pages_r, axis=0)
    if g < bs:
        tl.store(StagedLens + g, tl.sum(tl.where(r == g, n_r, 0), axis=0).to(tl.int32))
    if g < tl.sum(pages_r, axis=0):
        i = tl.sum(
            (end_r <= g).to(tl.int32), axis=0
        )  # first request whose pages end past g
        # request i's extent (_request_extent's values) from the vectors already loaded, not
        # reloaded: one dependent round trip less before the row copies
        sel = r == i
        q0 = tl.sum(tl.where(sel, q0_r, 0), axis=0)
        qn = tl.sum(tl.where(sel, qn_r, 0), axis=0)
        pn = tl.sum(tl.where(sel, pn_r, 0), axis=0)
        p0 = tl.sum(tl.where(sel, p0_r + pnr_r - pn_r, 0), axis=0)
        pad = tl.sum(tl.where(sel, pad_r, 0), axis=0)
        n = pad + pn + qn
        pages = (n + PAGE - 1) // PAGE
        base = tl.sum(tl.where(r < i, pages_r, 0), axis=0)
        blk = g - base
        tl.store(BlockTable + i * max_pages + blk, g.to(tl.int32))
        if blk == pages - 1:
            # the attention kernel prefetches block ids up to two tiles past its last one
            tl.store(BlockTable + i * max_pages + blk + 1, (g + 1).to(tl.int32))
            tl.store(BlockTable + i * max_pages + blk + 2, (g + 2).to(tl.int32))
        rows = blk * PAGE + tl.arange(0, PAGE)
        d = tl.arange(0, D)
        in_pre = (rows >= pad) & (rows < pad + pn)
        in_ext = (rows >= pad + pn) & (rows < n)
        slot = tl.load(KvIndices + p0 + rows - pad, mask=in_pre, other=0).to(tl.int64)
        tok = (q0 + rows - pad - pn).to(tl.int64)
        dst = (g.to(tl.int64) * PAGE + tl.arange(0, PAGE))[:, None] * D + d[None, :]
        kp = tl.load(
            KPool + slot[:, None] * stride_kp + d[None, :],
            mask=in_pre[:, None],
            other=0.0,
        )
        ke = tl.load(
            K + tok[:, None] * stride_k + d[None, :], mask=in_ext[:, None], other=0.0
        )
        tl.store(KS + dst, tl.where(in_pre[:, None], kp, ke))
        vp = tl.load(
            VPool + slot[:, None] * stride_vp + d[None, :],
            mask=in_pre[:, None],
            other=0.0,
        )
        ve = tl.load(
            V + tok[:, None] * stride_v + d[None, :], mask=in_ext[:, None], other=0.0
        )
        tl.store(VS + dst, tl.where(in_pre[:, None], vp, ve))


def _stage_window_kv(
    k, v, k_pool, v_pool, qo_indptr, kv_indptr, kv_indices, seq_lens, window
):
    """Pages (R / 64, 64, 1, D) of K and V, the block table, and each request's staged length,
    in one launch; device-only, so it captures in a prefill graph (sizes from shapes).
    Block-table entries past a request's pages + 2 are never written: the attention kernel
    reads at most two past its last tile."""
    T, HKV, D = k.shape
    assert HKV == 1, "one KV head per rank (staging rows are one head wide)"
    bs = qo_indptr.shape[0] - 1
    # at most window rail keys staged per request; +2 pages: the kernel prefetches one key tile past the last
    max_pages = triton.cdiv(T + 7 + window + 1, _PAGE) + 2
    rows = triton.cdiv(T + bs * (7 + window + 1 + _PAGE) + 2 * _PAGE, _PAGE) * _PAGE
    ks = k.new_empty((rows, 1, D))
    vs = v.new_empty((rows, 1, D))
    block_table = torch.empty((bs, max_pages), dtype=torch.int32, device=k.device)
    staged_lens = torch.empty(bs, dtype=torch.int32, device=k.device)
    _stage_window_kv_kernel[(max(rows // _PAGE - 2, bs),)](
        k,
        v,
        k_pool,
        v_pool,
        ks,
        vs,
        block_table,
        staged_lens,
        qo_indptr,
        kv_indptr,
        kv_indices,
        seq_lens,
        k.stride(0),
        v.stride(0),
        k_pool.stride(0),
        v_pool.stride(0),
        bs,
        max_pages,
        window,
        BS_P2=triton.next_power_of_2(max(bs, 2)),
        D=D,
        PAGE=_PAGE,
        num_warps=4,
    )
    return (
        ks.view(rows // _PAGE, _PAGE, 1, D),
        vs.view(rows // _PAGE, _PAGE, 1, D),
        block_table,
        staged_lens,
    )


def _window_direct_ok(k, v, k_pool, v_pool):
    """The local kernel can read the rail and the extend in place: one KV head, unit-stride rows
    of one dtype, and the extend's rows a whole number of elements from the pool's base."""
    return (
        k.shape[1] == 1
        and k_pool.shape[1] == 1
        and k.dtype == k_pool.dtype == v.dtype == v_pool.dtype == torch.bfloat16
        and k.stride(2) == v.stride(2) == k_pool.stride(2) == v_pool.stride(2) == 1
        # rows in whole 16-byte units, as the kernel's 16-byte copies read them
        and all(t.data_ptr() % 16 == 0 for t in (k, v, k_pool, v_pool))
        and all(t.stride(0) % 8 == 0 for t in (k, v, k_pool, v_pool))
    )


def _launch(
    *,
    q,
    kc,
    vc,
    block_table,
    seq_lens_k,
    qo_indptr,
    window,
    rel_bias,
    r,
    proj_t,
    gate,
    sinks,
    scale,
    o,
    lse,
    y=None,
    window_kv=None,
    _y_first=True,
):
    """One launch of the UA kernel over paged K/V (pages, page, 1, D) and a block table;
    window < 0 is causal over every key. Returns the gated output (T, H * D), written into
    y when given (the caller's buffer, so it needs no copy afterwards)."""
    # imported here: it needs aiter and Triton's Gluon, which the constants above do not
    from sglang.kernels.ops.attention.inkling2_ua_gluon_hip import (
        _ua_persistent_kernel,
        _unified_attention_gluon_kernel,
    )

    if o is not None and _y_first:
        # y from the serving launch (no o / lse), o and lse from a second one: the o / lse kernels are
        # other binaries, which a Triton build may round differently (AMD 3.7.0: split-path y)
        kw = dict(q=q, kc=kc, vc=vc, block_table=block_table, seq_lens_k=seq_lens_k,
                  qo_indptr=qo_indptr, window=window, rel_bias=rel_bias, r=r, proj_t=proj_t,
                  gate=gate, sinks=sinks, scale=scale, window_kv=window_kv)  # fmt: skip
        y = _launch(**kw, o=None, lse=None, y=y)
        _launch(**kw, o=o, lse=lse, y=torch.empty_like(y), _y_first=False)
        return y
    T, H, D = q.shape
    HKV = kc.shape[2]
    bs = qo_indptr.shape[0] - 1
    fold = r is not None
    if fold:
        # the kernel reads r (T, H, d_rel) with unit stride over d_rel, proj_t row-major (E, d_rel)
        assert r.shape[:2] == (T, H) and r.stride(-1) == 1
        assert proj_t.is_contiguous() and proj_t.shape[1] == r.shape[2]
    if y is None:
        y = q.new_empty((T, H * D))
    assert y.shape == (T, H * D) and y.dtype == q.dtype and y.is_contiguous()
    write_o = o is not None
    # local layers: K/V read in place from the window rail and the extend (no staging)
    direct = window_kv is not None
    small_pool = max(kc.numel(), vc.numel()) * kc.element_size() <= 2**31 - 1
    # the page loader on a > 2 GB pool (64-bit addresses), and on any global layer's pool
    paged = not direct and (not small_pool or (_SMALL_POOL_PAGED and window < 0))
    block_q = _BLOCK_M // (H // HKV)
    max_int32 = 2**31 - 1
    # a batch's query blocks longest-first (one request's reversed block ids already are)
    lpt = 1 < bs <= _LPT_MAX_BS
    # program p also zeroes the padded rows among [p * block_q, (p + 1) * block_q): cover all T
    programs = max(T // block_q + bs, triton.cdiv(T, block_q))
    row_pack = False
    # a short extend: split the keys (partials, then a combine). The split count is a constant
    # of the token bucket (a request's split boundaries depend only on its keys), so a request
    # gets the same bits alone or in a padded graph batch (global layers, any batch size)
    if window < 0 and T <= _SPLIT_MAX_T_GLOBAL:
        splits = _SPLITS if T <= _SPLIT_MAX_T else _SPLITS_MID
        if T <= block_q:
            # a bucket of one query block a request (16 rows): its requests' blocks are few,
            # so more splits a block (a long prefix's walk on 64 CUs, not 32; an empty
            # program costs ~0.3 us)
            splits = _SPLITS_ONE_BLOCK
    elif window < 0 and T <= _SPLIT_MAX_T_LONG:
        splits = _SPLITS_LONG if _SPLIT_FIT else _SPLITS_MID
    elif window >= 0 and direct and T <= _SPLIT_MAX_T_GLOBAL:
        # local layers read in place (ua_local_extend: always at <= _SPLIT_MAX_T tokens)
        splits = _SPLITS_LOCAL if T <= _SPLIT_MAX_T else _SPLITS_MID
    else:
        splits = 1
    olse_whole = write_o and _OLSE_UNSPLIT
    if olse_whole:
        splits = 1
    if _LPT_UNSPLIT_ONLY:
        # longest-first only on unsplit launches; split programs cost a few tiles each: program
        # order there, the request found by _find_seq_idx_par (one load, no rank search)
        lpt = lpt and splits == 1
    if _ROW_PACK and window >= 0 and splits == 1 and bs <= _LPT_MAX_BS:
        # a request's blocks: cdiv(rows, BLOCK_M), at most rows / BLOCK_M + 1 each; one request: exactly its blocks
        row_pack = True
        assert HKV == 1
        programs = triton.cdiv(T * H, _BLOCK_M) + (bs if bs > 1 else 0)
    elif (
        _ROW_PACK_XS1 and _XS_ROUND1 > 1 and window < 0 and splits == 1 and bs <= _LPT_MAX_BS and HKV == 1
        and not olse_whole and triton.cdiv(T * H, _BLOCK_M) + (bs if bs > 1 else 0) <= _num_cus(q.device) // 2 * 2
    ):
        row_pack = True
        programs = triton.cdiv(T * H, _BLOCK_M) + (bs if bs > 1 else 0)
    elif (
        _ROW_PACK_G3 and window < 0 and splits == 1 and 1 < bs <= _LPT_MAX_BS and HKV == 1 and not olse_whole
        and 3 * (_num_cus(q.device) // 2 * 2) < programs <= 3 * (_num_cus(q.device) // 2 * 2) + _num_cus(q.device) // 4
    ):
        row_pack = True
        programs = triton.cdiv(T * H, _BLOCK_M) + (bs if bs > 1 else 0)
    # (XS tail rows a block: a packed block's rows span block_q + 1 tokens)
    xs_rb = block_q + 1 if row_pack else block_q
    # tail split (XS): ranks past 3 rounds of the CUs cut into 16 pieces each (a graph bucket's tail
    # ranks are mostly empty slots: 16 measured faster than pieces sized for a full tail)
    n_cus = _num_cus(q.device) // 2 * 2
    n_tail = programs - 3 * n_cus
    xs = 16 if _XS and window < 0 and splits == 1 and 0 < n_tail <= n_cus // 4 and not olse_whole else 1
    xs_base = 3 * n_cus
    xs_min = 32
    xs_live = xs
    if xs == 1 and _XS_ROUND1 > 1 and window < 0 and splits == 1 and programs <= n_cus and not olse_whole:
        # XS on a global grid of one round or less (a 4096-row bucket: 192-224 packed programs, ~64 CUs
        # idle): every rank a tail rank, its block cut into pieces when long (unsplit variant,
        # hi + lo PV on the near tiles only), so the pieces fill every CU. Pieces: the count (<= _XS_ROUND1) of least
        # rounds x (piece + a piece's fixed cost), one request's blocks on the CUs (192 packed blocks:
        # 4 pieces, 3 rounds; unpacked 196 blocks: 5 pieces, 3.8 rounds)
        nb1 = triton.cdiv(T * H, _BLOCK_M) if row_pack else triton.cdiv(T, block_q)
        xs_live = min(
            range(2, _XS_ROUND1 + 1),
            key=lambda p: (triton.cdiv(nb1 * p, n_cus) * (1.0 / p + _XS_ROUND1_F), p),
        )
        xs, n_tail, xs_base, xs_min = (
            8 if xs_live <= 8 else 16, programs, 0, _XS_ROUND1_MIN_TILES
        )
    # persistent launch (sglang PR #56755): a global layer whose blocks (equal-length requests)
    # number 3 to 3.25 per compute unit runs one program per unit over three blocks of balanced
    # cost, instead of the dispatcher's heavy-first order, whose last round leaves units idle.
    # Not under a capture of several slots: a replay may leave them empty. Not with a tail split
    # (its tail blocks a 4th round at a long prefix; the dispatcher's order is as fast at prefix 0
    # on the serving image)
    persist = False
    if PERSIST and window < 0 and splits == 1 and T % bs == 0 and xs == 1:
        n_cu = _num_cus(q.device) // 2 * 2
        nbp = bs * (triton.cdiv(T // bs * H, _BLOCK_M) if row_pack else triton.cdiv(T // bs, block_q))
        persist = 3 * n_cu <= nbp <= 3 * n_cu + n_cu // 4 and (
            bs == 1 or not torch.cuda.is_current_stream_capturing()
        )
    # one global request of 1-2 rounds of work-groups: two key splits per block, the kernel's choice
    # whether to use them (LONG_SPLIT; never on a persistent launch, whose blocks run whole)
    long_split = (
        _LONG_SPLIT and window < 0 and splits == 1 and (bs == 1 or (lpt and bs >= 16))
        and _ROUND_CUS < programs <= 2 * _ROUND_CUS and not persist and not olse_whole
    )
    xs_rec = None
    if splits > 1 or long_split:
        ps = 2 if long_split else splits
        part_m = torch.empty((T, H, ps), dtype=torch.float32, device=q.device)
        part_l = torch.empty((T, H, ps), dtype=torch.float32, device=q.device)
        part_acc = torch.empty((T, H, ps, D), dtype=torch.float32, device=q.device)
    elif xs > 1:
        part_m = torch.empty((n_tail * xs_rb, H, xs), dtype=torch.float32, device=q.device)
        part_l = torch.empty((n_tail * xs_rb, H, xs), dtype=torch.float32, device=q.device)
        part_acc = torch.empty((n_tail * xs_rb, H, xs, D), dtype=torch.float32, device=q.device)
        xs_rec = torch.empty((n_tail,), dtype=torch.int32, device=q.device)
    else:
        part_m = part_l = part_acc = None
    # (blocks-first only for request-slot batches and <= 128-token extends: a single 129-512 token
    # request keeps (heads, blocks, splits), its last blocks first)
    split_major = _SPLIT_MAJOR and splits > 1 and (bs > 1 or T <= _SPLIT_MAX_T)
    if _SPLIT_FIT and window < 0 and splits > 1 and _SPLIT_MAX_T_GLOBAL < T:
        # SPLIT_FIT: grid (heads, splits, blocks) whatever the batch: consecutive work-group ids
        # go to the 8 XCDs in turn, so split s runs on XCD s % 8, which the kernel gives one
        # range of the keys (a blocks-first grid, each XCD reading every range, measured 1.1-1.5x
        # slower on 25-98 blocks)
        split_major = True
    # local layers' 32-split launches: a request's staged keys (at most 7 pad + window rail + its
    # <= T rows) span at most s_live tiles; with s_live <= 32 each split holds one tile from tile 0,
    # so splits past s_live are always empty: no programs for them (the combine reads them as empty)
    s_live = splits
    if _LOCAL_LIVE_SPLITS and window >= 0 and direct and splits == 32:
        s_live = min(splits, triton.cdiv(7 + window + T, _PAGE))
    grid = (HKV, s_live, programs) if split_major else (HKV, programs, s_live)
    if _SPLIT_FIT and window < 0 and splits == 16 and _SPLIT_MAX_T_GLOBAL < T:
        # SPLIT_FIT: (heads, 8, 2 x blocks), the kernel's split s % 8 + 8 (pid2 // blocks)
        grid = (HKV, 8, 2 * programs)
    if long_split:
        # all blocks' split 0 (longest first), then all blocks' split 1
        grid = (HKV, programs, 2)
    # (on a global layer's 1-2 round grid, one 8192-token extend's 391 programs, round 0's
    # chunks reversed measured faster on an 8k prefix and 1% slower without one; reversing only
    # round 0's last 64 ranks, or all its chunks but the first, measured slower: not taken)
    round_rev = (
        _ROUND_REV and splits == 1 and not lpt and programs > 2 * _ROUND_CUS
        and programs % _ROUND_CUS <= _ROUND_TAIL and not persist
    )
    # longest-first global grids of over 3 rounds (a 32-slot 16384-row bucket): the same round
    # order on the longest-first ranks (one live request then runs the one-request order)
    round_lpt = (
        _ROUND_LPT and _ROUND_REV and lpt and window < 0 and splits == 1
        and programs > 3 * n_cus and programs % _ROUND_CUS <= _ROUND_TAIL and not persist
    )
    round_rev = round_rev or round_lpt
    kernel, persist_args = _unified_attention_gluon_kernel, {}
    if xs > 1:
        persist_args = {"XS": xs, "xs_rec_ptr": xs_rec, "xs_np": programs, "xs_base": xs_base}
        if xs_min != 32:
            persist_args["XS_MIN"] = xs_min
        if xs_live < xs:
            persist_args["XS_LIVE"] = xs_live
        if _XS_HILO and xs_base == 0:
            persist_args["XS_HILO"] = True
        if _XS_EXTRA and xs_base == 0:
            persist_args["XS_EXTRA"] = _XS_EXTRA
        grid = (HKV, programs + n_tail * (xs_live - 1), 1)
    if persist:
        kernel, persist_args = _ua_persistent_kernel, {"n_pid1": programs, "n_cu": n_cu}
        grid = (HKV, programs - 2 * n_cu)
    # (not on the 3-round tail-split launches: 32-slot 16384-row buckets measured 0.7-1.1% slower with it
    # over long prefixes and no faster at prefix 0)
    if _REG_G_LPT and lpt and window < 0 and splits == 1 and (xs == 1 or xs_base == 0) and (
        programs > 3 * n_cus or (_REG_G_LPT_LS and long_split)
        # (over one round of work-groups only: the 32-slot 513-4096-row buckets, one round,
        # measured 0.5-1.7% slower with it)
        or (_REG_G_LPT_ALL and programs > n_cus)
        # (and the one-round XS launch: its pieces are several rounds)
        or (_XS_ROUND1_REG_G and xs > 1 and xs_base == 0)
    ):
        # the in-register bias on longest-first global launches of over one round (one path for
        # a request alone and in a slot-padded graph batch of the same size class); a persistent
        # launch takes it too, so its bits are those of the launch it replaces
        persist_args["REG_G_LPT"] = True
    if round_lpt:
        persist_args["ROUND_LPT"] = True
    split_fit = _SPLIT_FIT and window < 0 and splits > 1 and _SPLIT_MAX_T_GLOBAL < T
    if split_fit:
        persist_args["SPLIT_FIT"] = True
    if row_pack:
        persist_args["ROW_PACK"] = True
    kernel[grid](
        query_ptr=q,
        key_cache_ptr=kc,
        value_cache_ptr=vc,
        sink_ptr=None,
        output_ptr=o if write_o else q,
        block_tables_ptr=block_table,
        seq_lens_ptr=seq_lens_k,
        query_start_len_ptr=qo_indptr,
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=o.stride(0) if write_o else q.stride(0),
        output_stride_1=o.stride(1) if write_o else q.stride(1),
        k_descale_ptr=None,
        v_descale_ptr=None,
        q_descale_ptr=None,
        out_scale_ptr=None,
        USE_SINKS=False,
        SLIDING_WINDOW=window + 1 if window >= 0 else 0,
        num_blocks=kc.shape[0],
        stride_k_cache_0=kc.stride(0),
        stride_k_cache_1=kc.stride(1),
        stride_k_cache_2=kc.stride(2),
        stride_k_cache_3=kc.stride(3),
        stride_v_cache_0=vc.stride(0),
        stride_v_cache_1=vc.stride(1),
        stride_v_cache_2=vc.stride(2),
        stride_v_cache_3=vc.stride(3),
        block_table_stride=0 if direct else block_table.stride(0),
        num_seqs=bs,
        SCALE=scale,
        SOFTCAP=0.0,
        USE_SOFTCAP=False,
        NUM_QUERY_HEADS=H,
        NUM_KV_HEADS=HKV,
        BLOCK_SIZE=_PAGE if direct else kc.shape[1],
        TILE_SIZE=_PAGE,
        HEAD_SIZE=D,
        BLOCK_Q=block_q,
        BLOCK_M=_BLOCK_M,
        MFMA_DIM=_MFMA_DIM,
        ARCH_NAME="gfx950",
        waves_per_eu=0,
        USE_LOAD_BUFFER_OP=not direct and small_pool and not paged,
        USE_STORE_BUFFER_OP=max(
            (o if write_o else q).numel() * 4, y.numel() * y.element_size()
        )
        <= max_int32,
        num_warps=_NUM_WARPS,
        ALL_DECODE=False,
        CAUSAL=True,
        REMOVE_INDIRECT_ACCESS=False,
        NUM_BUFFERS=_NUM_BUFFERS,
        SHUFFLED_KV_CACHE=False,
        KV_SHUFFLE_WIDTH=8,
        NUM_SPLITS=splits,
        partial_m_ptr=part_m,
        partial_l_ptr=part_l,
        partial_acc_ptr=part_acc,
        rel_bias_ptr=rel_bias,
        stride_rb_t=0 if fold else rel_bias.stride(0),
        stride_rb_h=0 if fold else rel_bias.stride(1),
        E_PAD=E_PAD,
        gate_ptr=gate,
        stride_gate=gate.stride(0),
        tsink_ptr=sinks,
        stride_tsink=sinks.stride(0),
        y_ptr=y,
        stride_y=y.stride(0),
        lse_ptr=lse if write_o else y,
        stride_lse=lse.stride(0) if write_o else 0,
        WRITE_O=write_o,
        FOLD=fold,
        r_ptr=r,
        stride_r_t=r.stride(0) if fold else 0,
        stride_r_h=r.stride(1) if fold else 0,
        wt_ptr=proj_t if fold else None,
        D_REL=r.shape[2] if fold else 16,
        REL_E=proj_t.shape[0] if fold else 1024,
        LPT_ORDER=lpt,
        BS_P2=triton.next_power_of_2(bs) if 1 < bs <= _LPT_MAX_BS else 1,
        LPT_EXACT=1 < bs <= _LPT_MAX_BS and triton.next_power_of_2(bs) == bs,
        SPLIT_MAJOR=split_major,
        ROUND_REV=round_rev,
        LONG_SPLIT=long_split,
        # the row strides as constants on longest-first batch launches (shapes, not data)
        CONST_STRIDES=lpt,
        Q_S0_C=q.stride(0) if lpt else 0,
        Q_S1_C=q.stride(1) if lpt else 0,
        GATE_S_C=gate.stride(0) if lpt else 0,
        TSINK_S_C=sinks.stride(0) if lpt else 0,
        Y_S_C=y.stride(0) if lpt else 0,
        R_ST_C=r.stride(0) if lpt and fold else 0,
        R_SH_C=r.stride(1) if lpt and fold else 0,
        # (windowed layers' graph batches: their kernel spills 41 -> 35 SGPRs, measured faster;
        # the global graph one 44 -> 45; eager local batches measured slower)
        CONST_COUNTS=lpt and _CONST_COUNTS and window >= 0 and bs >= 16,
        NT_C=T if lpt and _CONST_COUNTS and window >= 0 and bs >= 16 else 0,
        # Rows past the batch's last query (a prefill graph's bucket padding) are never stored by
        # a query block; the kernel zeroes them (y, and o and lse when given) so stale buffer
        # contents do not flow downstream. Device-side, graph-safe, no fill kernels.
        num_tokens=T,
        ZERO_PAD=True,
        # the padded-row check after the request lookup
        ZERO_PAD_LATE=True,
        WINDOW_DIRECT=direct,
        kv_indptr_ptr=window_kv[2] if direct else None,
        kv_indices_ptr=window_kv[3] if direct else None,
        # in 16-byte units (AsyncWindowKVLoader._rows)
        k_ext_delta=(window_kv[0].data_ptr() - kc.data_ptr()) // 16 if direct else 0,
        v_ext_delta=(window_kv[1].data_ptr() - vc.data_ptr()) // 16 if direct else 0,
        stride_k_ext=window_kv[0].stride(0) * kc.element_size() // 16 if direct else 0,
        stride_v_ext=window_kv[1].stride(0) * vc.element_size() // 16 if direct else 0,
        # the page loader on a > 2 GB pool (64-bit addresses); a small pool's buffer-op gather
        # measured faster than the page loader's buffer path
        PAGED_TILE=paged,
        enable_fp_fusion=True,
        **persist_args,
    )
    if xs > 1:
        # the tail rows: 8 a program (an unsplit tail's exit at once)
        _ua_split_combine_kernel[(triton.cdiv(n_tail * xs_rb, 8),)](
            part_m, part_l, part_acc, qo_indptr, bs, gate, gate.stride(0), sinks, sinks.stride(0),
            y, y.stride(0), o if write_o else y, o.stride(0) if write_o else 0,
            o.stride(1) if write_o else 0, lse if write_o else y, lse.stride(0) if write_o else 0,
            H=H, HP2=triton.next_power_of_2(H), D=D, S=xs, WRITE_O=write_o, BLOCK_Q=xs_rb,
            TOK=8, XS_ROWS=n_tail * xs_rb, XsRec=xs_rec, XS_PACK=_BLOCK_M if row_pack else 0,
            S_LIVE=xs_live if xs_live < xs else 0, num_warps=4,
        )  # fmt: skip
    if splits > 1 or long_split:
        # LONG_SPLIT: 8 tokens a program (an unsplit launch's combine programs exit at once)
        tok = 8 if long_split else 1
        _ua_split_combine_kernel[(triton.cdiv(T, tok),)](
            part_m,
            part_l,
            part_acc,
            qo_indptr,
            bs,
            gate,
            gate.stride(0),
            sinks,
            sinks.stride(0),
            y,
            y.stride(0),
            o if write_o else y,
            o.stride(0) if write_o else 0,
            o.stride(1) if write_o else 0,
            lse if write_o else y,
            lse.stride(0) if write_o else 0,
            H=H,
            HP2=triton.next_power_of_2(H),
            D=D,
            S=2 if long_split else splits,
            WRITE_O=write_o,
            SeqLens=seq_lens_k,
            LONG_SPLIT=long_split,
            BLOCK_Q=block_q,
            CUS=_ROUND_CUS,
            TOK=tok,
            BSP=triton.next_power_of_2(bs),
            S_LIVE=0 if long_split or s_live >= splits else s_live,
            FIT=split_fit,
            # (32 / 64 splits, the split-by-split loop: _COMBINE_WARPS_32; local 32 splits measured
            # 4-5% faster on 4 warps than on 2, the tile reduction's best; 8 warps: 5-80% slower)
            num_warps=_COMBINE_WARPS_32 if splits >= 32 and not long_split else 4,
            # (64 splits: compiled for one wave a SIMD, so the split loop keeps its loads in flight behind
            # COMBINE_ONE's branch; at most 21 programs)
            waves_per_eu=1 if splits >= 64 and not long_split else 0,
        )
    return y


def ua_local_extend(
    *,
    q,
    k,
    v,
    k_pool,
    v_pool,
    qo_indptr,
    kv_indptr,
    kv_indices,
    seq_lens,
    rel_bias=None,
    r=None,
    proj_t=None,
    gate,
    sinks,
    scale,
    window,
    o=None,
    lse=None,
    y=None,
):
    """Local (sliding-window) relative-bias prefill with the gate and sink applied:
    o * sigmoid(gate) * sigmoid(lse - sink), (T, H * D) in q's dtype. q (T, H, D); k, v the
    extend's (T, 1, D); k_pool, v_pool the layer's KV buffers that kv_indices (the window rail
    of each request's prefix) index; seq_lens absolute; rel_bias from rel_bias_sheared; gate
    (T, H * D); sinks (T, H) per token. With o and lse, also the FP32 output and natural-log LSE.
    With r and proj_t (the (d_rel, E) projection transposed, contiguous) instead of rel_bias,
    the kernel computes the bias itself (no producer); pass exactly one bias source. y: the
    output buffer to write (T, H * D), else a new one."""
    T, H, D = q.shape
    if r is not None:
        assert rel_bias is None, "pass exactly one bias source"
    else:
        assert rel_bias.shape[1:] == (H, E_PAD) and rel_bias.stride(-1) == 1
        # the bias copy is a buffer op with 32-bit offsets; +2 rows of margin, as the copy is
        # unmasked and reads past the last row's end
        assert (rel_bias.shape[0] + 2) * rel_bias.stride(
            0
        ) * rel_bias.element_size() < 2**31
    # (a rail longer than the extend: its gathered rows cost more than the staging copy, but
    # not under split-KV, where each program gathers a few tiles)
    split = T <= _SPLIT_MAX_T
    # (a prefill graph's rail buffer is slot-sized, 16 x 1024, whatever its requests' rails: its
    # length says nothing of the rails. The choice must not depend on the batch either: a request
    # alone and in a slot-padded graph batch take one path, so they get the same bits)
    if (kv_indices.shape[0] <= T or split or _DIRECT_ALWAYS) and _window_direct_ok(
        k, v, k_pool, v_pool
    ):
        # the kernel reads the rail and the extend where they are (AsyncWindowKVLoader): no
        # staging launch; its keys are _stage_window_kv's, in the same order
        return _launch(q=q, kc=k_pool.unsqueeze(1), vc=v_pool.unsqueeze(1), block_table=kv_indices,
                       seq_lens_k=seq_lens, qo_indptr=qo_indptr, window=window, rel_bias=rel_bias,
                       r=r, proj_t=proj_t, gate=gate, sinks=sinks, scale=scale, o=o, lse=lse, y=y,
                       window_kv=(k, v, kv_indptr, kv_indices))  # fmt: skip
    ks, vs, block_table, staged_lens = _stage_window_kv(
        k, v, k_pool, v_pool, qo_indptr, kv_indptr, kv_indices, seq_lens, window
    )
    return _launch(q=q, kc=ks, vc=vs, block_table=block_table, seq_lens_k=staged_lens,
                   qo_indptr=qo_indptr, window=window, rel_bias=rel_bias, r=r, proj_t=proj_t,
                   gate=gate, sinks=sinks, scale=scale, o=o, lse=lse, y=y)  # fmt: skip


def ua_global_extend(
    *,
    q,
    k_pool,
    v_pool,
    block_table,
    qo_indptr,
    seq_lens,
    r,
    proj_t,
    gate,
    sinks,
    scale,
    o=None,
    lse=None,
    y=None,
):
    """Full-attention (global) relative-bias prefill with the gate and sink applied, on the UA
    kernel: causal over every key, the bias (computed in the kernel from r and proj) only on
    key tiles within its extent (proj_t as in ua_local_extend). k_pool, v_pool the layer's paged KV buffers (slots, 1, D) with
    the extend's K/V already stored; block_table (requests, pages) of page ids over the
    request's whole sequence, pages of PAGE_GLOBAL tokens; seq_lens absolute. Returns
    (T, H * D) in q's dtype; o, lse and y as ua_local_extend."""
    page = PAGE_GLOBAL
    n_pages = k_pool.shape[0] // page
    kc = k_pool[: n_pages * page].view(n_pages, page, k_pool.shape[1], k_pool.shape[2])
    vc = v_pool[: n_pages * page].view(n_pages, page, v_pool.shape[1], v_pool.shape[2])
    return _launch(q=q, kc=kc, vc=vc, block_table=block_table, seq_lens_k=seq_lens,
                   qo_indptr=qo_indptr, window=-1, rel_bias=None, r=r, proj_t=proj_t,
                   gate=gate, sinks=sinks, scale=scale, o=o, lse=lse, y=y)  # fmt: skip
