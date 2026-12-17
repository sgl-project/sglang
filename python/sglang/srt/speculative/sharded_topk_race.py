"""Top-k (<= 20) / top-p / temperature race sampler on vocabulary shards (GB300 TEP verify; e.g. the model
defaults T 1.0 / top_k 20 / top_p 0.95). Three pieces:
  shard_top20: exact per-row top-20 of a [rows, S] shard (grid rows x chunks; a chunk keeps its elements >= the
               20th largest lane maximum, sorts them, and the last chunk of a row merges the chunk lists).
  gather_keys: the rows' 32-slot key lists of every rank in one launch (epoch-tagged peer stores, TEP4).
  final:       per row the global top-20, softmax(x / T) over the row's top_k, the top-p cut (the compact sampler's
               rule: drop a token when the mass before it exceeds top_p), Gumbel-max (log1p noise) over the
               survivors, then the linear chain accept of every request; one program, seed = device counter.
A key is (order-preserving FP32 bits << 32) | (0xFFFFFFFF - token id): larger value first, smaller id on ties."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.standard import _bitonic_merge_hypercube
from triton.language.standard import _log2 as _ilog2

from sglang.srt.environ import envs

KP = 32  # key slots per row list (top-20 + floor padding)
FLOOR = -(2**63)


@triton.jit
def _key(x, gid):
    x = x + 0.0
    bits = x.to(tl.int32, bitcast=True)
    hi = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
    return (hi << 32) | (4294967295 - gid.to(tl.int64))


@triton.jit
def _key_val(k):
    hb = (k >> 32).to(tl.int32)
    return tl.where(hb < 0, hb ^ 0x7FFFFFFF, hb).to(tl.float32, bitcast=True)


@triton.jit
def _first(sorted_keys, N: tl.constexpr, M: tl.constexpr):
    # the first M of a length-N tensor (N a multiple of M)
    r = tl.reshape(sorted_keys, [N // M, M])
    sel = tl.arange(0, N // M)[:, None] == 0
    return tl.sum(tl.where(sel, r, 0), axis=0)


@triton.jit
def _shard_top20_kernel(
    x_ptr, stride, S, start, scr_ptr, part_ptr, ticket_ptr, out_ptr, val_ptr, idx_ptr, span,
    K: tl.constexpr, KP: tl.constexpr, BLOCK: tl.constexpr, CAP: tl.constexpr, CP: tl.constexpr,
    FLOOR: tl.constexpr, VALIDX: tl.constexpr, NB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    nc = tl.num_programs(1)
    lo = c * span
    hi = tl.minimum(lo + span, S)
    lanes = tl.arange(0, BLOCK)
    rp = x_ptr + row * stride
    lm = tl.full([BLOCK], float("-inf"), tl.float32)
    for off in range(lo, hi, BLOCK):
        cols = off + lanes
        lm = tl.maximum(lm, tl.load(rp + cols, mask=cols < hi, other=float("-inf")).to(tl.float32))
    # tau: the K-th largest of NB bucket maxima; >= K elements of the chunk are >= tau, and so is each of its top K
    bm = tl.max(tl.reshape(lm, [BLOCK // NB, NB]), axis=0)
    ls = tl.sort(bm, descending=True)
    tau = tl.max(tl.where(tl.arange(0, NB) == K - 1, ls, float("-inf")), axis=0)
    scr = scr_ptr + (row * nc + c) * CAP
    cnt = 0
    for off in range(lo, hi, BLOCK):
        cols = off + lanes
        x = tl.load(rp + cols, mask=cols < hi, other=float("-inf")).to(tl.float32)
        m = (x >= tau) & (cols < hi)
        pos = cnt + tl.cumsum(m.to(tl.int32), axis=0) - 1
        tl.store(scr + pos, _key(x, start + cols), mask=m & (pos < CAP))
        cnt += tl.sum(m.to(tl.int32), axis=0)
    tl.debug_barrier()
    ci = tl.arange(0, CAP)
    if cnt <= CAP:
        ks = tl.sort(tl.load(scr + ci, mask=ci < cnt, other=FLOOR), descending=True)
        top = _first(ks, CAP, KP)
    else:
        # rare (many ties at tau): exact running top-KP over sorted blocks
        top = tl.full([KP], FLOOR, tl.int64)
        for off in range(lo, hi, BLOCK):
            cols = off + lanes
            x = tl.load(rp + cols, mask=cols < hi, other=float("-inf")).to(tl.float32)
            kb = tl.where(cols < hi, _key(x, start + cols), FLOOR)
            bt = _first(tl.sort(kb, descending=True), BLOCK, KP)
            both = tl.reshape(tl.join(top, bt), [2 * KP])
            top = _first(tl.sort(both, descending=True), 2 * KP, KP)
    kk = tl.arange(0, KP)
    top = tl.where(kk < K, top, FLOOR)
    tl.store(part_ptr + (row * nc + c) * KP + kk, top)
    tl.debug_barrier()
    t = tl.atomic_add(ticket_ptr + row, 1, sem="acq_rel", scope="gpu")
    if t == nc - 1:
        tl.store(ticket_ptr + row, 0)
        pi = tl.arange(0, CP)
        pk = tl.load(part_ptr + row * nc * KP + pi, mask=pi < nc * KP, other=FLOOR, volatile=True)
        rt = _first(tl.sort(pk, descending=True), CP, KP)
        rt = tl.where(kk < K, rt, FLOOR)
        tl.store(out_ptr + row * KP + kk, rt)
        if VALIDX:
            tl.store(val_ptr + row * K + kk, _key_val(rt), mask=kk < K)
            tl.store(idx_ptr + row * K + kk, (4294967295 - (rt & 4294967295)).to(tl.int32), mask=kk < K)


def shard_top20(x, start, state, validx=None, chunks=None, block=1024, cap=128, nb=128):
    """x [rows, S] (fp32 or bf16) -> keys [rows, KP] int64 (top 20 sorted, then floor). validx=(val [rows,20] f32,
    idx [rows,20] int32) also writes the per-rank candidate layout (ids start + column)."""
    rows, S = x.shape
    sms = state["sms"]
    chunks = chunks or max(1, min(triton.cdiv(S, 2 * block), max(8, triton.cdiv(4 * sms, rows))))
    span = triton.cdiv(triton.cdiv(S, chunks), block) * block
    chunks = triton.cdiv(S, span)
    need = rows * chunks
    if state["scr"].numel() < need * cap:
        state["scr"] = torch.empty(need * cap, dtype=torch.int64, device=x.device)
        state["part"] = torch.empty(need * KP, dtype=torch.int64, device=x.device)
        state["ticket"] = torch.zeros(max(rows, state["ticket"].numel()), dtype=torch.int32, device=x.device)
    if state["ticket"].numel() < rows:
        state["ticket"] = torch.zeros(rows, dtype=torch.int32, device=x.device)
    out = torch.empty((rows, KP), dtype=torch.int64, device=x.device)
    v, i = validx if validx is not None else (out, out)
    _shard_top20_kernel[(rows, chunks)](
        x, x.stride(0), S, start, state["scr"], state["part"], state["ticket"], out, v, i, span,
        K=20, KP=KP, BLOCK=block, CAP=cap, CP=triton.next_power_of_2(chunks * KP), FLOOR=FLOOR,
        VALIDX=validx is not None, NB=nb, num_warps=4,
    )
    return out


@triton.jit
def _shard_top20_v2_kernel(
    x_ptr, stride, S, start, cand_ptr, meta_ptr, mscr_ptr, ticket_ptr, out_ptr, val_ptr, idx_ptr,
    K: tl.constexpr, KP: tl.constexpr, SPAN: tl.constexpr, NB: tl.constexpr, CAP: tl.constexpr, CC: tl.constexpr,
    MCAP: tl.constexpr, FLOOR: tl.constexpr, VALIDX: tl.constexpr,
):
    # GLUE1 v2: one load per chunk, unsorted candidates (>= the chunk's tau) + tau; the row's last CTA keeps the
    # candidates >= max tau (>= K elements are >= it, so the row's top K are among them) and sorts <= MCAP of them.
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    nc = tl.num_programs(1)
    cols = c * SPAN + tl.arange(0, SPAN)
    valid = cols < S
    x = tl.load(x_ptr + row * stride + cols, mask=valid, other=float("-inf")).to(tl.float32)
    bm = tl.max(tl.reshape(x, [SPAN // NB, NB]), axis=0)
    ls = tl.sort(bm, descending=True)
    tau = tl.max(tl.where(tl.arange(0, NB) == K - 1, ls, float("-inf")), axis=0)
    m = (x >= tau) & valid
    cnt = tl.sum(m.to(tl.int32), axis=0)
    base = (row * nc + c) * CAP
    kk = tl.arange(0, KP)
    if cnt <= CAP:
        pos = tl.cumsum(m.to(tl.int32), axis=0) - 1
        tl.store(cand_ptr + base + pos, _key(x, start + cols), mask=m)
        cnt_o = cnt
        tau_o = tau
    else:
        # rare (ties at tau): the chunk's exact top K; tau = its K-th value (K elements are >= it)
        top = _first(tl.sort(tl.where(valid, _key(x, start + cols), FLOOR), descending=True), SPAN, KP)
        tl.store(cand_ptr + base + kk, top, mask=kk < K)
        cnt_o = cnt * 0 + K
        tau_o = _key_val(tl.max(tl.where(kk == K - 1, top, FLOOR), axis=0))
    tl.store(meta_ptr + (row * nc + c) * 2, cnt_o)
    tl.store(meta_ptr + (row * nc + c) * 2 + 1, tau_o.to(tl.int32, bitcast=True))
    tl.debug_barrier()
    t = tl.atomic_add(ticket_ptr + row, 1, sem="acq_rel", scope="gpu")
    if t == nc - 1:
        tl.store(ticket_ptr + row, 0)
        ci = tl.arange(0, CC)
        cm = ci < nc
        cn = tl.load(meta_ptr + (row * nc + ci) * 2, mask=cm, other=0, volatile=True)
        tb = tl.load(meta_ptr + (row * nc + ci) * 2 + 1, mask=cm, other=-8388608, volatile=True)
        T = tl.max(tb.to(tl.float32, bitcast=True), axis=0)
        kc = tl.arange(0, CAP)
        msk = cm[:, None] & (kc[None, :] < cn[:, None])
        ck = tl.load(cand_ptr + (row * nc + ci[:, None]) * CAP + kc[None, :], mask=msk, other=FLOOR, volatile=True)
        keep = msk & (_key_val(ck) >= T)
        fk = tl.reshape(ck, [CC * CAP])
        fm = tl.reshape(keep, [CC * CAP])
        n2 = tl.sum(fm.to(tl.int32), axis=0)
        if n2 <= MCAP:
            p2 = tl.cumsum(fm.to(tl.int32), axis=0) - 1
            tl.store(mscr_ptr + row * MCAP + p2, fk, mask=fm)
            tl.debug_barrier()
            mi = tl.arange(0, MCAP)
            mk = tl.load(mscr_ptr + row * MCAP + mi, mask=mi < n2, other=FLOOR)
            rt = _first(tl.sort(mk, descending=True), MCAP, KP)
        else:
            rt = _first(tl.sort(tl.where(fm, fk, FLOOR), descending=True), CC * CAP, KP)
        rt = tl.where(kk < K, rt, FLOOR)
        tl.store(out_ptr + row * KP + kk, rt)
        if VALIDX:
            tl.store(val_ptr + row * K + kk, _key_val(rt), mask=kk < K)
            tl.store(idx_ptr + row * K + kk, (4294967295 - (rt & 4294967295)).to(tl.int32), mask=kk < K)


def shard_top20_v2(x, start, state, validx=None, span=2048, cap=64, nb=128, mcap=64, num_warps=4):
    """shard_top20 with the same output bits: chunks of `span` loaded once, no
    per-chunk sort, a filtered merge."""
    rows, S = x.shape
    chunks = triton.cdiv(S, span)
    need = rows * chunks
    if state["scr"].numel() < need * cap:
        state["scr"] = torch.empty(need * cap, dtype=torch.int64, device=x.device)
    if state["part"].numel() < rows * mcap + need:  # merge scratch [rows, mcap] + meta at the end
        state["part"] = torch.empty(rows * mcap + need, dtype=torch.int64, device=x.device)
    if state["ticket"].numel() < rows:
        state["ticket"] = torch.zeros(rows, dtype=torch.int32, device=x.device)
    meta = state["part"].view(torch.int32)[-need * 2:]  # [rows * chunks, 2] (count, tau bits) at the buffer end
    out = torch.empty((rows, KP), dtype=torch.int64, device=x.device)
    v, i = validx if validx is not None else (out, out)
    _shard_top20_v2_kernel[(rows, chunks)](
        x, x.stride(0), S, start, state["scr"], meta, state["part"], state["ticket"], out, v, i,
        K=20, KP=KP, SPAN=span, NB=nb, CAP=cap, CC=max(2, triton.next_power_of_2(chunks)), MCAP=mcap, FLOOR=FLOOR,
        VALIDX=validx is not None, num_warps=num_warps,
    )
    return out


def new_state(device, max_rows=0, max_chunks=64):
    # sized up front: a buffer grown under a CUDA graph capture would be freed into the graph's pool
    need = max_rows * max_chunks
    return {
        "sms": torch.cuda.get_device_properties(device).multi_processor_count,
        "scr": torch.empty(need * 128, dtype=torch.int64, device=device),
        "part": torch.empty(need * KP, dtype=torch.int64, device=device),
        "ticket": torch.zeros(max(1024, max_rows), dtype=torch.int32, device=device),
        "seed": torch.zeros(1, dtype=torch.int64, device=device),
        "fticket": torch.zeros(1, dtype=torch.int32, device=device),
        # TAIL1 top20: bucket-max keys, candidate keys (per row)
        "t1_bk": torch.empty(max(max_rows, 1) * _T1_NBP, dtype=torch.int64, device=device),
        "t1_ck": torch.empty(max(max_rows, 1) * _T1_CAP, dtype=torch.int64, device=device),
    }


# Rubin TEP: shard_top20's output bits in two short passes.
# Pass 1 ([rows, S / SPAN] CTAs): the max key of every BK-column bucket. Pass 2 (one CTA a row): the K buckets with
# the largest maxima (found through the K largest group maxima), keys >= the K-th bucket max, sort <= CAP of them.
_T1_SPAN = 2048
_T1_BK = 64
_T1_G = 8
_T1_NBP = 1024  # bucket slots a row (S <= _T1_NBP * _T1_BK = 65536)
_T1_CAP = 128
_T1_W1, _T1_W2 = 8, 8


@triton.jit
def _s1_push(k, m, pv_ptr, state_ptr, rank, NRANKS: tl.constexpr, WORDS: tl.constexpr, N: tl.constexpr):
    # keys k at word ids m (= row * KP + slot) of this rank, epoch-tagged lo / hi words, to every rank
    pv = tl.load(pv_ptr + tl.arange(0, NRANKS))
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * WORDS)
    tag = epoch.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    lo_mask = tl.full([N], 0xFFFFFFFF, tl.int64)
    pk_lo = (tag | (k & lo_mask).to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)
    pk_hi = (tag | ((k >> 32) & lo_mask).to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)
    mine_off = slot + rank * WORDS + 2 * m
    ar = tl.arange(0, NRANKS)
    for peer in tl.static_range(NRANKS):
        dst = tl.sum(tl.where(ar == peer, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
        tl.store(dst + mine_off, pk_lo)
        tl.store(dst + mine_off + 1, pk_hi)


@triton.jit
def _t1_bucket_kernel(x_ptr, stride, S, start, bk_ptr, NBP: tl.constexpr, SPAN: tl.constexpr, BK: tl.constexpr,
                      FLOOR: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    cols = c * SPAN + tl.arange(0, SPAN)
    valid = cols < S
    x = tl.load(x_ptr + row * stride + cols, mask=valid, other=float("-inf")).to(tl.float32)
    # NaN never wins, as in shard_top20's candidate pass
    k = tl.where(valid & (x == x), _key(x, start + cols), FLOOR)
    bm = tl.max(tl.reshape(k, [SPAN // BK, BK]), axis=1)
    tl.store(bk_ptr + row * NBP + c * (SPAN // BK) + tl.arange(0, SPAN // BK), bm)


@triton.jit
def _t1_select_kernel(x_ptr, stride, S, start, bk_ptr, nbr, ck_ptr, out_ptr,
                      NBP: tl.constexpr, G: tl.constexpr, BK: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
                      CAP: tl.constexpr, FLOOR: tl.constexpr,
                      pv_ptr=None, state_ptr=None, rank=0, NRANKS: tl.constexpr = 1, WORDS: tl.constexpr = 0,
                      PUSH: tl.constexpr = False, REV: tl.constexpr = False):
    # Keys are unique and carry their column, so the K largest group maxima name K groups, the K largest bucket maxima
    # inside them name K buckets (T = the K-th of those, <= the row's K-th key), and every top-K key sits in one of
    # those K buckets: one re-read of K * BK columns, whatever the logits look like.
    row = tl.program_id(0).to(tl.int64)
    NG: tl.constexpr = NBP // G
    b = tl.arange(0, NG)[:, None] * G + tl.arange(0, G)[None, :]
    bk = tl.load(bk_ptr + row * NBP + b, mask=b < nbr, other=FLOOR)
    gs = _first(tl.sort(tl.max(bk, axis=1), descending=True), NG, KP)
    j = tl.arange(0, KP)
    gok = (j < K) & (gs > FLOOR)
    g = tl.where(gok, (4294967295 - (gs & 4294967295) - start) // (G * BK), 0)
    bk2 = tl.load(bk_ptr + row * NBP + g[:, None] * G + tl.arange(0, G)[None, :], mask=gok[:, None], other=FLOOR)
    bs = _first(tl.sort(tl.reshape(bk2, [KP * G]), descending=True), KP * G, KP)
    T = tl.max(tl.where(j == K - 1, bs, FLOOR), axis=0)
    bok = (j < K) & (bs > FLOOR)
    bid = tl.where(bok, (4294967295 - (bs & 4294967295) - start) // BK, 0)
    cols = bid[:, None] * BK + tl.arange(0, BK)[None, :]
    m2 = bok[:, None] & (cols < S)
    x = tl.load(x_ptr + row * stride + cols, mask=m2, other=float("-inf")).to(tl.float32)
    k = _key(x, start + cols)
    cm = tl.reshape(m2 & (x == x) & (k >= T), [KP * BK])
    kf = tl.reshape(k, [KP * BK])
    cnt = tl.sum(cm.to(tl.int32), axis=0)
    if cnt <= CAP:
        ci = tl.arange(0, CAP)
        tl.store(ck_ptr + row * CAP + tl.cumsum(cm.to(tl.int32), axis=0) - 1, kf, mask=cm)
        tl.debug_barrier()
        ck = tl.load(ck_ptr + row * CAP + ci, mask=ci < cnt, other=FLOOR)
        top = _first(tl.sort(ck, descending=True), CAP, KP)
    else:
        # many keys >= T (ties or a dense top): sort the K buckets' keys
        top = _first(tl.sort(tl.where(cm, kf, FLOOR), descending=True), KP * BK, KP)
    res = tl.where(j < K, top, FLOOR)
    if PUSH:
        # SAMP1: the row's KP words straight into every rank's exchange slot (the _gather_keys_kernel protocol); REV
        # (even ranks) lays the run out ascending, the direction tl.sort's stage log2(KP) leaves it in (_s1_merge)
        _s1_push(res, row * KP + (KP - 1 - j if REV else j), pv_ptr, state_ptr, rank, NRANKS, WORDS, KP)
    else:
        tl.store(out_ptr + row * KP + j, res)


_fs_state = [None]  # FS select: None = not tried, True = compiled and loaded, False = unavailable
_fs_logged: set = set()


def fs_prepare(device):
    """Compile the one-warp-a-row select (tsel3_fs) and launch it once eagerly (module load outside graph capture)."""
    if _fs_state[0] is None:
        try:
            from sglang.srt.speculative import tsel3_fs

            x = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
            bk = torch.full((_T1_NBP,), FLOOR, dtype=torch.int64, device=device)
            out = torch.empty((1, KP), dtype=torch.int64, device=device)
            tsel3_fs.launch(x, 0, bk, 32, out)
            if envs.SGLANG_TSEL5_PDL.get():
                tsel3_fs.launch(x, 0, bk, 32, out, pdl=True)  # the PDL form, loaded outside capture too
            torch.cuda.synchronize(device)
            _fs_state[0] = True
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning("Top-20 select: one-warp-a-row kernel unavailable, Triton select kept: %s", e)
            _fs_state[0] = False
    return _fs_state[0]


def _fs_ready(x, push):
    from sglang.srt.speculative import tsel3_fs

    if not tsel3_fs.takes(x, 1 if push is None else push.nranks):
        return False
    if _fs_state[0] is None and not torch.cuda.is_current_stream_capturing():
        fs_prepare(x.device)
    return _fs_state[0] is True


def tail1_top20(x, start, state, push=None, fs=None, pdl=False):
    """shard_top20(x, start, state) bits (keys [rows, KP], top 20 sorted then floor) in two short passes; None when
    the shard is wider than the state's bucket slots. fs (default: Rubin TEP) runs the select pass as one warp a row
    (tsel3_fs, the same bits)."""
    rows, S = x.shape
    chunks = triton.cdiv(S, _T1_SPAN)
    nbr = chunks * (_T1_SPAN // _T1_BK)
    if nbr > _T1_NBP or state["t1_bk"].numel() < rows * _T1_NBP or x.stride(-1) != 1:
        return None
    out = torch.empty((rows, KP), dtype=torch.int64, device=x.device)
    _t1_bucket_kernel[(rows, chunks)](
        x, x.stride(0), S, start, state["t1_bk"], NBP=_T1_NBP, SPAN=_T1_SPAN, BK=_T1_BK, FLOOR=FLOOR,
        num_warps=_T1_W1,
    )
    if (_on_rubin_tep() if fs is None else fs) and _fs_ready(x, push):
        from sglang.srt.speculative import tsel3_fs

        tsel3_fs.launch(x, start, state["t1_bk"], nbr, out, push, None if push is None else push.peer_ptrs,
                        pdl=pdl and push is not None)
        if (rows, push is not None) not in _fs_logged:
            import logging

            _fs_logged.add((rows, push is not None))
            logging.getLogger(__name__).info("Top-20 select: one-warp-a-row kernel in use: rows=%d S=%d push=%d",
                                             rows, S, push is not None)
        return out
    extra = {} if push is None else dict(
        pv_ptr=push.peers, state_ptr=push.state, rank=push.rank, NRANKS=push.nranks, WORDS=push.words, PUSH=True,
        REV=push.nranks > 1 and push.rank % 2 == 0,
    )
    _t1_select_kernel[(rows,)](
        x, x.stride(0), S, start, state["t1_bk"], nbr, state["t1_ck"], out,
        NBP=_T1_NBP, G=_T1_G, BK=_T1_BK, K=20, KP=KP, CAP=_T1_CAP, FLOOR=FLOOR,
        num_warps=_T1_W2, **extra,
    )
    return out


@triton.jit
def _gather_keys_kernel(keys_ptr, out_ptr, state_ptr, pv_ptr, rank, M,
                        NRANKS: tl.constexpr, WORDS: tl.constexpr, BLOCK_M: tl.constexpr):
    # race_kernels._ll_exchange_words, keeping every rank's word: out[m, s] = rank s's key m
    pv = tl.load(pv_ptr + tl.arange(0, NRANKS))
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * WORDS)
    tag = epoch.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    rows = tl.arange(0, BLOCK_M)
    ok = rows < M
    lo_mask = tl.full([BLOCK_M], 0xFFFFFFFF, tl.int64)
    k = tl.load(keys_ptr + rows, mask=ok, other=0)
    pk_lo = (tag | (k & lo_mask).to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)
    pk_hi = (tag | ((k >> 32) & lo_mask).to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)
    mine_off = slot + rank * WORDS + 2 * rows
    ar = tl.arange(0, NRANKS)
    for peer in tl.static_range(NRANKS):
        dst = tl.sum(tl.where(ar == peer, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
        tl.store(dst + mine_off, pk_lo, mask=ok)
        tl.store(dst + mine_off + 1, pk_hi, mask=ok)
    mine = tl.sum(tl.where(ar == rank, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
    offs = slot + ar[:, None] * WORDS + 2 * rows[None, :]
    mask = (ar[:, None] < NRANKS) & ok[None, :]
    g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
    g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
    stale = ((g_lo >> 32).to(tl.int32) != epoch) | ((g_hi >> 32).to(tl.int32) != epoch)
    waiting = tl.sum((stale & mask).to(tl.int32))
    while waiting > 0:
        g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
        g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
        stale = ((g_lo >> 32).to(tl.int32) != epoch) | ((g_hi >> 32).to(tl.int32) != epoch)
        waiting = tl.sum((stale & mask).to(tl.int32))
    keys = ((g_hi & lo_mask[None, :]) << 32) | (g_lo & lo_mask[None, :])
    # out [M // KP rows][NRANKS * KP]: row r, slot s * KP + k  <-  word m = r * KP + k of rank s
    r = rows // 32
    kk = rows % 32
    tl.store(out_ptr + r[None, :] * (NRANKS * 32) + ar[:, None] * 32 + kk[None, :], keys, mask=mask)
    nxt = epoch + 1
    nxt = tl.where(nxt == 0, 2, nxt)
    tl.store(state_ptr, nxt)


class KeyGather:
    """Peer buffers (2 slots x nranks x 2 * max_words int64) for gather_keys; max_words = 32 * max_rows."""

    def __init__(self, rank, nranks, max_rows, group, device, barrier_group=None):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.nranks = nranks
        self.words = 2 * KP * triton.next_power_of_2(max_rows)
        with torch.inference_mode(False), torch.no_grad():
            self.buf = symm_mem.empty((2 * nranks * self.words,), dtype=torch.int64, device=device)
        self.hdl = symm_mem.rendezvous(self.buf, group=group)
        self.rank = self.hdl.rank
        self.buf.zero_()
        torch.cuda.synchronize()
        dist.barrier(group=barrier_group if barrier_group is not None else group)
        self.peers = torch.tensor(list(self.hdl.buffer_ptrs), dtype=torch.int64, device=device)
        self.peer_ptrs = tuple(int(p) for p in self.hdl.buffer_ptrs)  # tsel3_fs kernel arguments
        self.state = torch.ones(1, dtype=torch.int32, device=device)
        if _on_rubin_tep():
            fs_prepare(device)

    def __call__(self, keys):
        rows = keys.shape[0]
        out = torch.empty((rows, self.nranks * KP), dtype=torch.int64, device=keys.device)
        _gather_keys_kernel[(1,)](keys, out, self.state, self.peers, self.rank, rows * KP,
                                  NRANKS=self.nranks, WORDS=self.words, BLOCK_M=triton.next_power_of_2(rows * KP),
                                  num_warps=8)
        return out


@triton.jit
def _s1_merge(x, BR: tl.constexpr, NK: tl.constexpr, LOG_RUN: tl.constexpr):
    # tl.sort(x, dim=1, descending=True) for rows made of sorted runs of 2**LOG_RUN, each already in the direction
    # sort_impl's stage LOG_RUN leaves it (ascending where bit LOG_RUN of the column is 0, descending where 1; one run
    # per row: descending): only sort_impl's own last merge stages, on the same hypercube
    LOG_N: tl.constexpr = _ilog2(NK)
    N_DIMS: tl.constexpr = _ilog2(BR) + LOG_N
    h = tl.reshape(x, [2] * N_DIMS)
    for i in tl.static_range(LOG_RUN + 1, LOG_N + 1):
        h = _bitonic_merge_hypercube(h, i, 2 if i < LOG_N else True)
    return tl.reshape(h, x.shape)


@triton.jit
def _final_kernel(
    keys_ptr, cval_ptr, cid_ptr, rows, temp_ptr, topk_ptr, topp_ptr, seed_ptr, target_ptr,
    cand_ptr, predict_ptr, accept_ptr, num_ptr, alen_ptr, bs,
    G: tl.constexpr, NK: tl.constexpr, K: tl.constexpr, W: tl.constexpr, WB: tl.constexpr,
    BR: tl.constexpr, BB: tl.constexpr, VALIDX: tl.constexpr, ACCEPT: tl.constexpr, FLOOR: tl.constexpr,
    fticket_ptr, amax_ptr=None, AMAX: tl.constexpr = False, SINGLE: tl.constexpr = False,
    MERGE: tl.constexpr = False,
):
    seed = tl.load(seed_ptr)
    pos = tl.arange(0, NK)
    if True:
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        rm = r < rows
        if VALIDX:
            # per-rank candidates [G, rows, K] (value f32, global id int32)
            s_ = pos // K
            k_ = pos % K
            ok = rm[:, None] & (pos[None, :] < G * K)
            off = (s_[None, :] * rows + r[:, None]) * K + k_[None, :]
            cv = tl.load(cval_ptr + off, mask=ok, other=float("-inf"))
            cid = tl.load(cid_ptr + off, mask=ok, other=0)
            kk = tl.where(ok, _key(cv, cid), FLOOR)
        else:
            kk = tl.load(keys_ptr + r[:, None] * NK + pos[None, :], mask=rm[:, None], other=FLOOR)
        if MERGE:
            ks = _s1_merge(kk, BR, NK, 5)
        else:
            ks = tl.sort(kk, dim=1, descending=True)
        v = _key_val(ks)
        tid = 4294967295 - (ks & 4294967295)
        if AMAX:
            # GLUE1: column 0 of the row's merged keys is its argmax (larger value, then smaller id)
            tl.store(amax_ptr + r, tl.sum(tl.where(pos[None, :] == 0, tid, 0), axis=1), mask=rm)
        t = tl.load(temp_ptr + r // W, mask=rm, other=1.0)
        tk = tl.minimum(tl.load(topk_ptr + r // W, mask=rm, other=K), K)
        tp = tl.load(topp_ptr + r // W, mask=rm, other=1.0)
        valid = pos[None, :] < tk[:, None]
        sx = tl.where(valid, v / tl.maximum(t, 1e-20)[:, None], float("-inf"))
        mx = tl.max(sx, axis=1)
        e = tl.where(valid, tl.exp(sx - mx[:, None]), 0.0)
        p = e / tl.sum(e, axis=1)[:, None]
        cdf = tl.cumsum(p, axis=1)
        keep = valid & ((cdf - p) <= tp[:, None])
        u = tl.rand(seed, (r[:, None] * NK + pos[None, :]).to(tl.int32))
        gs = tl.where(keep, sx - tl.log(-libdevice.log1p(-tl.maximum(u, 1e-10))), float("-inf"))
        gs = tl.where((t > 0.0)[:, None], gs, tl.where(pos[None, :] == 0, 0.0, float("-inf")))
        gm = tl.max(gs, axis=1)
        pick = tl.min(tl.where(gs == gm[:, None], pos[None, :], NK), axis=1)
        tgt = tl.sum(tl.where(pos[None, :] == pick[:, None], tid, 0), axis=1)
        tl.store(target_ptr + r, tgt, mask=rm)
    if SINGLE:
        # SAMP1 K1: the only program (rows <= BR); the CTA barrier orders target for its readers
        tl.store(seed_ptr, seed + 1)
        tl.debug_barrier()
        ft = tl.num_programs(0) - 1
    else:
        tl.debug_barrier()
        ft = tl.atomic_add(fticket_ptr, 1, sem="acq_rel", scope="gpu")
        if ft == tl.num_programs(0) - 1:
            tl.store(fticket_ptr, 0)
            tl.store(seed_ptr, seed + 1)
    if ACCEPT and ft == tl.num_programs(0) - 1:
        cols = tl.arange(0, WB)
        for b0 in range(0, bs, BB):
            b = b0 + tl.arange(0, BB)
            bm = b < bs
            base = b.to(tl.int64) * W
            tg = tl.load(target_ptr + base[:, None] + cols[None, :], mask=bm[:, None] & (cols[None, :] < W), other=0, volatile=True)
            dr = tl.load(cand_ptr + base[:, None] + cols[None, :] + 1, mask=bm[:, None] & (cols[None, :] < W - 1), other=0)
            hit = (cols[None, :] < W - 1) & (dr.to(tl.int64) == tg)
            num = tl.min(tl.where(hit, W - 1, cols[None, :]), axis=1).to(tl.int64)
            acc = tl.where(cols[None, :] <= num[:, None], base[:, None] + cols[None, :], -1)
            pred = tl.where(cols[None, :] <= num[:, None], tg, 0)
            om = bm[:, None] & (cols[None, :] < W)
            tl.store(accept_ptr + base[:, None] + cols[None, :], acc.to(tl.int32), mask=om)
            tl.store(predict_ptr + base[:, None] + cols[None, :], pred.to(tl.int32), mask=om)
            tl.store(num_ptr + b, num.to(tl.int32), mask=bm)
            tl.store(alen_ptr + b, (num + 1).to(tl.int32), mask=bm)


def final(rows, temps, topks, topps, state, keys=None, cval=None, cid=None, G=4, cand=None, outs=None, W=4,
          amax=None):
    """Per row: the global top-20 of keys [rows, G*KP] (or per-rank candidates cval/cid [G, rows, 20]), the
    top-k/top-p/T sample; with cand [bs, W] and outs (predict, accept_index, num, accept_lens) the linear
    chain accept. temps/topks/topps are per request ([rows // W])."""
    dev = temps.device
    target = torch.empty(rows, dtype=torch.int64, device=dev)
    validx = keys is None
    nk = triton.next_power_of_2(G * (20 if validx else KP))
    acc = cand is not None
    bs = rows // W
    z = target
    p, a, n, al = outs if acc else (z, z, z, z)
    br = 8 if nk >= 128 else 16
    if "fticket" not in state:
        state["fticket"] = torch.zeros(1, dtype=torch.int32, device=dev)
    _final_kernel[(triton.cdiv(rows, br),)](
        z if validx else keys, cval if validx else z, cid if validx else z, rows, temps, topks, topps,
        state["seed"], target, cand if acc else z, p, a, n, al, bs,
        G=G, NK=nk, K=20, W=W, WB=triton.next_power_of_2(W), BR=br, BB=16,
        VALIDX=validx, ACCEPT=acc, FLOOR=FLOOR, fticket_ptr=state["fticket"],
        amax_ptr=amax if amax is not None else z, AMAX=amax is not None, num_warps=4,
    )
    return target


# ---- fused verify sampling: K1 = poll + final + chain accept, K2 = accept finish + commit + draft window ----
from sglang.kernels.ops.speculative.cache_locs import _prepare_draft_window_kernel  # noqa: E402
from sglang.kernels.ops.speculative.eagle import (  # noqa: E402
    _LINEAR_ACCEPT,
    _chain_accept_kernel,
    _chain_is_canonical,
    _chain_linear,
    _chain_walk,
    _verify_commit_outputs_kernel,
)


@triton.jit
def _s1_k1_kernel(
    gk_ptr, state_ptr, pv_ptr, rank, M, rows, temp_ptr, topk_ptr, topp_ptr, seed_ptr, target_ptr, fticket_ptr,
    amax_ptr, predict, accept_index, num_correct_drafts, candidates, retrieve_index, retrieve_next_token,
    retrieve_next_sibling,
    NRANKS: tl.constexpr, WORDS: tl.constexpr, BLOCK_M: tl.constexpr, G: tl.constexpr, NK: tl.constexpr,
    K: tl.constexpr, W: tl.constexpr, WB: tl.constexpr, BR: tl.constexpr, FLOOR: tl.constexpr, AMAX: tl.constexpr,
    LINEAR: tl.constexpr, MERGE: tl.constexpr = False,
):
    # the accept's tree check, loaded before the poll (inputs of the round, not of the sample)
    acols = tl.arange(0, WB)
    abase = tl.program_id(0).to(tl.int64) * W  # 0, typed as chain_accept's base
    canon = _chain_is_canonical(retrieve_index, retrieve_next_token, retrieve_next_sibling, abase, acols, W)
    # _gather_keys_kernel's poll (the select kernels pushed every rank's words), the same gathered layout
    pv = tl.load(pv_ptr + tl.arange(0, NRANKS))
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * WORDS)
    words = tl.arange(0, BLOCK_M)
    ok = words < M
    lo_mask = tl.full([BLOCK_M], 0xFFFFFFFF, tl.int64)
    ar = tl.arange(0, NRANKS)
    mine = tl.sum(tl.where(ar == rank, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
    offs = slot + ar[:, None] * WORDS + 2 * words[None, :]
    mask = (ar[:, None] < NRANKS) & ok[None, :]
    g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
    g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
    stale = ((g_lo >> 32).to(tl.int32) != epoch) | ((g_hi >> 32).to(tl.int32) != epoch)
    waiting = tl.sum((stale & mask).to(tl.int32))
    while waiting > 0:
        g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
        g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
        stale = ((g_lo >> 32).to(tl.int32) != epoch) | ((g_hi >> 32).to(tl.int32) != epoch)
        waiting = tl.sum((stale & mask).to(tl.int32))
    keys = ((g_hi & lo_mask[None, :]) << 32) | (g_lo & lo_mask[None, :])
    r = words // 32
    kk = words % 32
    tl.store(gk_ptr + r[None, :] * (NRANKS * 32) + ar[:, None] * 32 + kk[None, :], keys, mask=mask)
    nxt = epoch + 1
    nxt = tl.where(nxt == 0, 2, nxt)
    tl.store(state_ptr, nxt)
    tl.debug_barrier()
    # _final_kernel's body, unchanged (one program: the seed moves without the ticket)
    _final_kernel(
        gk_ptr, gk_ptr, gk_ptr, rows, temp_ptr, topk_ptr, topp_ptr, seed_ptr, target_ptr,
        gk_ptr, gk_ptr, gk_ptr, gk_ptr, gk_ptr, 0,
        G=G, NK=NK, K=K, W=W, WB=WB, BR=BR, BB=16, VALIDX=False, ACCEPT=False, FLOOR=FLOOR,
        fticket_ptr=fticket_ptr, amax_ptr=amax_ptr, AMAX=AMAX, SINGLE=True, MERGE=MERGE,
    )
    # chain_accept(verify, not finish) for the one request: the linear form on a canonical chain (the walk's result,
    # chain_accept's LINEAR path), the walk otherwise
    in_row = acols < W
    if canon:
        first, acc, pred, num = _chain_linear(candidates, target_ptr, abase, acols, W)
    else:
        first, acc, pred, num = _chain_walk(retrieve_index, retrieve_next_token, retrieve_next_sibling, candidates,
                                            target_ptr, abase, acols, W, WB)
    tl.store(accept_index + acols, acc.to(tl.int32), mask=in_row)
    tl.store(predict + acols, pred.to(tl.int32), mask=in_row)
    tl.store(num_correct_drafts, num.to(tl.int32))


@triton.jit
def _s1_k1_slim_kernel(
    gk_ptr, state_ptr, pv_ptr, rank, M, rows, temp_ptr, topk_ptr, topp_ptr, seed_ptr, target_ptr, predict,
    accept_index, num_correct_drafts, candidates, retrieve_index, retrieve_next_token, retrieve_next_sibling,
    NRANKS: tl.constexpr, WORDS: tl.constexpr, BLOCK_M: tl.constexpr, NK: tl.constexpr, K: tl.constexpr,
    W: tl.constexpr, WB: tl.constexpr, BR: tl.constexpr, FLOOR: tl.constexpr, NOGK: tl.constexpr,
    ACCREG: tl.constexpr, PDLW: tl.constexpr = False,
):
    # K1 slim (SGLANG_TSEL4_K1SLIM): _s1_k1_kernel (MERGE, no AMAX) with _final_kernel's body inlined on a BR-row
    # tile (BR 4: no FLOOR padding rows). Every float op and the layout of every float reduce / scan stay the served
    # ones, so the outputs are bitwise. NOGK 2: the gathered keys stay
    # in registers (no gk store / CTA barrier / reload); the never-reading gk load anchors the served math layout.
    # ACCREG (BR == WB): chain_linear's target comes from registers.
    acols = tl.arange(0, WB)
    abase = tl.program_id(0).to(tl.int64) * W
    canon = _chain_is_canonical(retrieve_index, retrieve_next_token, retrieve_next_sibling, abase, acols, W)
    if ACCREG:
        drf = tl.load(candidates + abase + acols + 1, mask=acols < W - 1, other=0)
    pv = tl.load(pv_ptr + tl.arange(0, NRANKS))
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * WORDS)
    want = epoch
    words = tl.arange(0, BLOCK_M)
    ok = words < M
    lo_mask = tl.full([BLOCK_M], 0xFFFFFFFF, tl.int64)
    ar = tl.arange(0, NRANKS)
    mine = tl.sum(tl.where(ar == rank, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
    offs = slot + ar[:, None] * WORDS + 2 * words[None, :]
    mask = (ar[:, None] < NRANKS) & ok[None, :]
    g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
    g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
    stale = ((g_lo >> 32).to(tl.int32) != want) | ((g_hi >> 32).to(tl.int32) != want)
    waiting = tl.sum((stale & mask).to(tl.int32))
    it = waiting * 0
    while waiting > 0:
        g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
        g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
        stale = ((g_lo >> 32).to(tl.int32) != want) | ((g_hi >> 32).to(tl.int32) != want)
        waiting = tl.sum((stale & mask).to(tl.int32))
        it += 1
        if it > 268435456:  # bounded: a lost exchange traps (seconds) instead of hanging the graph
            tl.inline_asm_elementwise("trap;", "=r,r", [it], dtype=tl.int32, is_pure=False, pack=1)
    keys = ((g_hi & lo_mask[None, :]) << 32) | (g_lo & lo_mask[None, :])
    if NOGK == 0:
        rw = words // 32
        kw = words % 32
        tl.store(gk_ptr + rw[None, :] * (NRANKS * 32) + ar[:, None] * 32 + kw[None, :], keys, mask=mask)
    nxt = epoch + 1
    nxt = tl.where(nxt == 0, 2, nxt)
    tl.store(state_ptr, nxt)
    if NOGK == 2:
        # [rank, row * 32 + k] -> [row, rank * 32 + k]: the gathered layout without the gk round trip
        k3 = tl.permute(tl.reshape(keys, [NRANKS, BLOCK_M // 32, 32]), (1, 0, 2))
        kk = tl.reshape(k3, [BLOCK_M // 32, NRANKS * 32])
        seed = tl.load(seed_ptr)
        pos = tl.arange(0, NK)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        rm = r < rows
        anchor = tl.load(gk_ptr + r[:, None] * NK + pos[None, :], mask=rm[:, None] & (rows < 0), other=FLOOR)
        kk = tl.where(rm[:, None], kk, anchor)
    else:
        tl.debug_barrier()
        seed = tl.load(seed_ptr)
        pos = tl.arange(0, NK)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        rm = r < rows
        kk = tl.load(gk_ptr + r[:, None] * NK + pos[None, :], mask=rm[:, None], other=FLOOR)
    ks = _s1_merge(kk, BR, NK, 5)
    v = _key_val(ks)
    tid = 4294967295 - (ks & 4294967295)
    t = tl.load(temp_ptr + r // W, mask=rm, other=1.0)
    tk = tl.minimum(tl.load(topk_ptr + r // W, mask=rm, other=K), K)
    tp = tl.load(topp_ptr + r // W, mask=rm, other=1.0)
    valid = pos[None, :] < tk[:, None]
    sx = tl.where(valid, v / tl.maximum(t, 1e-20)[:, None], float("-inf"))
    mx = tl.max(sx, axis=1)
    e = tl.where(valid, tl.exp(sx - mx[:, None]), 0.0)
    p = e / tl.sum(e, axis=1)[:, None]
    cdf = tl.cumsum(p, axis=1)
    keep = valid & ((cdf - p) <= tp[:, None])
    u = tl.rand(seed, (r[:, None] * NK + pos[None, :]).to(tl.int32))
    gs = tl.where(keep, sx - tl.log(-libdevice.log1p(-tl.maximum(u, 1e-10))), float("-inf"))
    gs = tl.where((t > 0.0)[:, None], gs, tl.where(pos[None, :] == 0, 0.0, float("-inf")))
    gm = tl.max(gs, axis=1)
    pick = tl.min(tl.where(gs == gm[:, None], pos[None, :], NK), axis=1)
    tgt = tl.sum(tl.where(pos[None, :] == pick[:, None], tid, 0), axis=1)
    tl.store(target_ptr + r, tgt, mask=rm)
    tl.store(seed_ptr, seed + 1)
    tl.debug_barrier()
    in_row = acols < W
    if ACCREG:
        if canon:
            tg = tl.where(in_row, tgt, 0)
            hit = (acols < W - 1) & (drf.to(tl.int64) == tg)
            num = tl.min(tl.where(hit, W - 1, acols), axis=0).to(tl.int64)
            acc = tl.where(acols <= num, abase + acols, -1)
            pred = tl.where(acols <= num, tg, 0)
        else:
            first, acc, pred, num = _chain_walk(retrieve_index, retrieve_next_token, retrieve_next_sibling,
                                                candidates, target_ptr, abase, acols, W, WB)
    else:
        if canon:
            first, acc, pred, num = _chain_linear(candidates, target_ptr, abase, acols, W)
        else:
            first, acc, pred, num = _chain_walk(retrieve_index, retrieve_next_token, retrieve_next_sibling,
                                                candidates, target_ptr, abase, acols, W, WB)
    tl.store(accept_index + acols, acc.to(tl.int32), mask=in_row)
    tl.store(predict + acols, pred.to(tl.int32), mask=in_row)
    tl.store(num_correct_drafts, num.to(tl.int32))
    if PDLW:
        # SGLANG_TSEL5_PDL: launched early (it polls epoch-tagged words, no wait at entry); completes after its FS predecessor
        tl.extra.cuda.gdc_wait()


@triton.jit
def _s1_k2_kernel(
    predict, accept_index, num_correct_drafts, accept_lens, sim_accept_index, candidates, bonus_target,
    simulated_acc_len,
    c_accept_index, seq_lens, new_seq_lens, bonus, BS, PREDICT_SIZE, last_steps, track_steps, correct, select, ids,
    prefix, extend, post_lens, positions, start_locs, mrope, MROPE_STRIDE,
    req_pool_indices, req_to_token, w_seq_lens_out, w_positions, w_mrope, w_draft_locs, w_window_locs,
    w_mrope_stride, w_fill,
    c_req_pool_indices, runner_write_window, track_indices, num_accept_tokens, runner_req_pool_indices,
    runner_out_cache_loc, runner_track_indices, published_seq_lens,
    W: tl.constexpr, WB: tl.constexpr, SIMULATE: tl.constexpr, REAL_DRAFT_TOKENS: tl.constexpr,
    PREDICT_STRIDE: tl.constexpr, INDEX_STRIDE_0: tl.constexpr, INDEX_STRIDE_1: tl.constexpr,
    ACCEPT_STRIDE: tl.constexpr, SEQ_STRIDE: tl.constexpr, CBLOCK: tl.constexpr, DRAFT_WIDTH: tl.constexpr,
    TRACK_INTERVAL: tl.constexpr, EXTEND_LAYOUT: tl.constexpr, EXTEND_MROPE: tl.constexpr,
    WINDOW_ON: tl.constexpr, POOL_LEN: tl.constexpr, STEPS: tl.constexpr, WINDOW: tl.constexpr,
    WBLOCK: tl.constexpr, WRITE_SEQ_LENS: tl.constexpr, WRITE_POSITIONS: tl.constexpr, WRITE_MROPE: tl.constexpr,
    WRITE_DRAFT: tl.constexpr, WRITE_WINDOW: tl.constexpr,
    RUNNER_INPUTS: tl.constexpr = False, RUNNER_TRACK: tl.constexpr = False,
):
    # chain_accept(finish) -> prepare_verify_commit_outputs -> stage_next_draft, each body unchanged, one request
    _chain_accept_kernel(
        predict, accept_index, num_correct_drafts, accept_lens, sim_accept_index, candidates, candidates,
        candidates, candidates, candidates, bonus_target, simulated_acc_len,
        WIDTH=W, BLOCK=WB, VERIFY=False, FINISH=True, SIMULATE=SIMULATE, REAL_DRAFT_TOKENS=REAL_DRAFT_TOKENS,
    )
    tl.debug_barrier()
    _verify_commit_outputs_kernel(
        predict, c_accept_index, accept_lens, seq_lens, new_seq_lens, bonus, BS, PREDICT_SIZE, PREDICT_STRIDE,
        INDEX_STRIDE_0, INDEX_STRIDE_1, ACCEPT_STRIDE, SEQ_STRIDE, CBLOCK, last_steps, track_steps, correct, select,
        ids, DRAFT_WIDTH, TRACK_INTERVAL, prefix=prefix, extend=extend, post_lens=post_lens, positions=positions,
        start_locs=start_locs, mrope=mrope, MROPE_STRIDE=MROPE_STRIDE, EXTEND_LAYOUT=EXTEND_LAYOUT,
        EXTEND_MROPE=EXTEND_MROPE, req_pool_indices=c_req_pool_indices, runner_write_window=runner_write_window,
        track_indices=track_indices, num_accept_tokens=num_accept_tokens,
        runner_req_pool_indices=runner_req_pool_indices, runner_out_cache_loc=runner_out_cache_loc,
        runner_track_indices=runner_track_indices, published_seq_lens=published_seq_lens,
        RUNNER_INPUTS=RUNNER_INPUTS, RUNNER_TRACK=RUNNER_TRACK,
    )
    if WINDOW_ON:
        tl.debug_barrier()
        _prepare_draft_window_kernel(
            req_pool_indices, req_to_token, new_seq_lens, w_seq_lens_out, w_positions, w_mrope, w_draft_locs,
            w_window_locs, w_mrope_stride, w_fill, pool_len=POOL_LEN, STEPS=STEPS, WINDOW=WINDOW, BLOCK=WBLOCK,
            WRITE_SEQ_LENS=WRITE_SEQ_LENS, WRITE_POSITIONS=WRITE_POSITIONS, WRITE_MROPE=WRITE_MROPE,
            WRITE_DRAFT=WRITE_DRAFT, WRITE_WINDOW=WRITE_WINDOW,
        )


@triton.jit
def _s1_k2v3_kernel(
    predict, accept_index, num_correct_drafts, accept_lens, sim_accept_index, candidates, bonus_target,
    simulated_acc_len,
    c_accept_index, seq_lens, new_seq_lens, bonus, BS, PREDICT_SIZE, last_steps, track_steps, correct, select, ids,
    prefix, extend, post_lens, positions, start_locs, mrope, MROPE_STRIDE,
    req_pool_indices, req_to_token, w_seq_lens_out, w_positions, w_mrope, w_draft_locs, w_window_locs,
    w_mrope_stride, w_fill,
    c_req_pool_indices, runner_write_window, track_indices, num_accept_tokens, runner_req_pool_indices,
    runner_out_cache_loc, runner_track_indices, published_seq_lens,
    W: tl.constexpr, WB: tl.constexpr, SIMULATE: tl.constexpr, REAL_DRAFT_TOKENS: tl.constexpr,
    PREDICT_STRIDE: tl.constexpr, INDEX_STRIDE_0: tl.constexpr, INDEX_STRIDE_1: tl.constexpr,
    ACCEPT_STRIDE: tl.constexpr, SEQ_STRIDE: tl.constexpr, CBLOCK: tl.constexpr, DRAFT_WIDTH: tl.constexpr,
    TRACK_INTERVAL: tl.constexpr, EXTEND_LAYOUT: tl.constexpr, EXTEND_MROPE: tl.constexpr,
    WINDOW_ON: tl.constexpr, POOL_LEN: tl.constexpr, STEPS: tl.constexpr, WINDOW: tl.constexpr,
    WBLOCK: tl.constexpr, WRITE_SEQ_LENS: tl.constexpr, WRITE_POSITIONS: tl.constexpr, WRITE_MROPE: tl.constexpr,
    WRITE_DRAFT: tl.constexpr, WRITE_WINDOW: tl.constexpr,
    RUNNER_INPUTS: tl.constexpr = False, RUNNER_TRACK: tl.constexpr = False,
):
    # K2 v3: the values of _s1_k2_kernel's three bodies for one request, integer only. Every
    # input is loaded up front; accept_lens / the accept index / new_seq_lens / predict stay in registers instead of
    # being stored and re-read across barriers, so the only dependent load is the req_to_token window.
    cols = tl.arange(0, WB)
    in_row = cols < W
    pred = tl.load(predict + cols * PREDICT_STRIDE, mask=in_row, other=0).to(tl.int64)
    acc = tl.load(accept_index + cols, mask=in_row, other=0).to(tl.int64)
    length0 = tl.load(seq_lens).to(tl.int64)
    if SIMULATE:
        slen = tl.load(simulated_acc_len).to(tl.int64)
        if REAL_DRAFT_TOKENS:
            drafted = tl.load(candidates + tl.minimum(cols + 1, W - 1), mask=in_row, other=0)
            bt = tl.load(bonus_target + cols, mask=in_row, other=0)
    else:
        num0 = tl.load(num_correct_drafts).to(tl.int64)
    if RUNNER_INPUTS:
        req_c = tl.load(c_req_pool_indices).to(tl.int64)
        wwin = tl.load(runner_write_window + cols, mask=in_row, other=0).to(tl.int64)
        if RUNNER_TRACK:
            trk = tl.load(track_indices)
    if WINDOW_ON:
        req_w = tl.load(req_pool_indices).to(tl.int64)
    # chain_accept(finish)
    if SIMULATE:
        first = tl.sum(tl.where(cols == 0, acc, 0))
        sim = tl.where(cols < slen, first + cols, -1)
        tl.store(sim_accept_index + cols, sim.to(tl.int32), mask=in_row)
        num = slen - 1
        if REAL_DRAFT_TOKENS:
            pred = tl.where(
                cols < slen - 1,
                drafted.to(tl.int32).to(tl.int64),
                tl.where(cols == slen - 1, bt.to(tl.int32).to(tl.int64), pred),
            )
        else:
            pred = tl.full([WB], 100, dtype=tl.int64)
        tl.store(predict + cols * PREDICT_STRIDE, pred.to(tl.int32), mask=in_row)
        tl.store(num_correct_drafts, num.to(tl.int32))
        cacc = sim.to(tl.int32).to(tl.int64)
    else:
        num = num0
        cacc = acc
    accepted = (num + 1).to(tl.int32).to(tl.int64)
    tl.store(accept_lens, accepted.to(tl.int32))
    pred = pred.to(tl.int32).to(tl.int64)  # the int32 predict the commit body reads
    # prepare_verify_commit_outputs, row 0 and its W token rows
    idx = tl.sum(tl.where(cols == accepted - 1, cacc, 0))
    if DRAFT_WIDTH > 0:
        tl.store(last_steps, idx)
        tl.store(correct, accepted - 1)
        tl.store(select, accepted - 1)
        tl.store(ids + cols, pred, mask=cols < PREDICT_SIZE)
        if TRACK_INTERVAL > 0:
            post = length0 + accepted
            crossing = length0 // TRACK_INTERVAL != post // TRACK_INTERVAL
            tp = tl.maximum(post // TRACK_INTERVAL * TRACK_INTERVAL - length0 - 1, 0)
            track = tl.sum(tl.where(cols == tp, cacc, 0))
            tl.store(track_steps, tl.where(crossing, track, -1))
    if EXTEND_LAYOUT:
        tl.store(prefix, tl.maximum(length0, 0))
        tl.store(extend, tl.full([], DRAFT_WIDTH, tl.int32))
        tl.store(post_lens, length0 + DRAFT_WIDTH)
        tl.store(start_locs, tl.zeros([], tl.int64))
        tokens = cols < W
        position = tl.maximum(length0, 0).to(tl.int32) + cols.to(tl.int32)
        tl.store(positions + cols, position.to(tl.int64), tokens)
        if EXTEND_MROPE:
            for axis in tl.static_range(3):
                tl.store(mrope + axis * MROPE_STRIDE + cols, position.to(tl.int64), tokens)
    new_len = length0 + accepted
    if RUNNER_INPUTS:
        tl.store(num_accept_tokens, accepted)
        tl.store(runner_req_pool_indices, req_c)
        tl.store(published_seq_lens + req_c, new_len)
        if RUNNER_TRACK:
            tl.store(runner_track_indices, trk)
        tl.store(runner_out_cache_loc + cols, wwin, in_row)
    idx = tl.where(idx < 0, idx + PREDICT_SIZE, idx)
    token = tl.sum(tl.where(cols == idx, pred, 0))
    tl.store(new_seq_lens, new_len)
    tl.store(bonus, token.to(bonus.dtype.element_ty))
    # prepare_draft_window, row 0
    if WINDOW_ON:
        wl = new_len.to(new_seq_lens.dtype.element_ty).to(tl.int64)  # the stored length the window body reads
        valid = (req_w >= 0) & (wl > 0) & (wl + WINDOW <= POOL_LEN)
        wc = tl.arange(0, WBLOCK)
        in_window = wc < WINDOW
        locs = tl.load(req_to_token + req_w * POOL_LEN + wl + wc, in_window & valid, other=0).to(tl.int64)
        if WRITE_WINDOW:
            tl.store(w_window_locs + wc, locs, in_window)
        if WRITE_DRAFT:
            tl.store(w_draft_locs + wc, locs, wc < STEPS)
        wpos = tl.where(valid, wl, 0)
        if WRITE_SEQ_LENS:
            tl.store(w_seq_lens_out, tl.where(valid, wl, w_fill))
        if WRITE_POSITIONS:
            tl.store(w_positions, wpos)
        if WRITE_MROPE:
            for axis in tl.static_range(3):
                tl.store(w_mrope + axis * w_mrope_stride, wpos)


_S1_RUNNER_ARGS = (
    "req_pool_indices", "runner_write_window", "track_indices", "num_accept_tokens", "runner_req_pool_indices",
    "runner_out_cache_loc", "runner_track_indices", "published_seq_lens",
)


def s1_k2_outputs(pending):
    """The (accept_lens, accept_index) chain_accept(finish) would return for SAMP1's deferred finish, unwritten."""
    acc = pending["accept_index"]
    accept_lens = torch.empty((acc.shape[0],), dtype=torch.int32, device=acc.device)
    return accept_lens, (torch.empty_like(acc) if pending["simulated_acc_len"] is not None else acc)


def s1_k2(pending, accept_lens, out_index, commit_launch, window_launch, v3=None):
    """SAMP1 K2: pending = eagle_sample's deferred chain_accept(finish) (one request), writing accept_lens /
    out_index (s1_k2_outputs); commit_launch / window_launch = the (args, kwargs) prepare_verify_commit_outputs /
    prepare_draft_window would launch with."""
    p = pending
    acc = p["accept_index"]
    sim = p["simulated_acc_len"]
    sim_index = out_index if sim is not None else acc
    if v3 is None:
        v3 = _on_rubin_tep()
    ca, ck = commit_launch
    (c_pred, c_idx, c_lens, seq_lens, new_seq_lens, bonus, bs, psize, pstride, is0, is1, astride, sstride) = ca
    assert c_pred is p["predict"] and c_idx is out_index and c_lens is accept_lens and bs == 1
    dummy = new_seq_lens
    w = window_launch
    if w is not None:
        wa, wk = w
        (w_req, w_r2t, w_seq, w_out, w_pos, w_mrope, w_draft, w_win, w_mstride, w_fill) = wa
        assert w_seq is new_seq_lens
    # v3 addresses one contiguous request row; anything else keeps the v2 body
    v3 = v3 and psize == acc.shape[1] and is0 == acc.shape[1] and is1 == 1 and acc.stride(1) == 1
    (_s1_k2v3_kernel if v3 else _s1_k2_kernel)[(1,)](
        p["predict"], acc, p["num_correct_drafts"], accept_lens, sim_index, p["candidates"],
        p["bonus_target"] if p["bonus_target"] is not None else dummy, sim if sim is not None else dummy,
        out_index, seq_lens, new_seq_lens, bonus, bs, psize, ck["last_steps"],
        ck["track_steps"] if ck["track_steps"] is not None else dummy, ck["correct"], ck["select"], ck["ids"],
        ck.get("prefix", dummy), ck.get("extend", dummy), ck.get("post_lens", dummy), ck.get("positions", dummy),
        ck.get("start_locs", dummy), ck.get("mrope") if ck.get("mrope") is not None else dummy,
        ck.get("MROPE_STRIDE", 0),
        *((w_req, w_r2t) if w is not None else (dummy, dummy)),
        *((x if x is not None else dummy for x in (w_out, w_pos, w_mrope, w_draft, w_win)) if w is not None
          else (dummy,) * 5),
        w_mstride if w is not None else 0, w_fill if w is not None else 0,
        # greedy draft fast path: the commit body also writes the draft extend runner's inputs
        *(ck.get(k) if ck.get(k) is not None else dummy for k in _S1_RUNNER_ARGS),
        W=acc.shape[1], WB=triton.next_power_of_2(acc.shape[1]), SIMULATE=sim is not None,
        REAL_DRAFT_TOKENS=p["real_draft_tokens"],
        PREDICT_STRIDE=pstride, INDEX_STRIDE_0=is0, INDEX_STRIDE_1=is1,
        ACCEPT_STRIDE=astride, SEQ_STRIDE=sstride, CBLOCK=ck["BLOCK"],
        DRAFT_WIDTH=ck["DRAFT_WIDTH"], TRACK_INTERVAL=ck["TRACK_INTERVAL"],
        EXTEND_LAYOUT=ck.get("EXTEND_LAYOUT", False), EXTEND_MROPE=ck.get("EXTEND_MROPE", False),
        RUNNER_INPUTS=ck.get("RUNNER_INPUTS", False), RUNNER_TRACK=ck.get("RUNNER_TRACK", False),
        WINDOW_ON=w is not None,
        **(dict(POOL_LEN=wk["pool_len"], STEPS=wk["STEPS"], WINDOW=wk["WINDOW"], WBLOCK=wk["BLOCK"],
                WRITE_SEQ_LENS=wk["WRITE_SEQ_LENS"], WRITE_POSITIONS=wk["WRITE_POSITIONS"],
                WRITE_MROPE=wk["WRITE_MROPE"], WRITE_DRAFT=wk["WRITE_DRAFT"], WRITE_WINDOW=wk["WRITE_WINDOW"])
           if w is not None else dict(POOL_LEN=1, STEPS=1, WINDOW=1, WBLOCK=1, WRITE_SEQ_LENS=False,
                                      WRITE_POSITIONS=False, WRITE_MROPE=False, WRITE_DRAFT=False,
                                      WRITE_WINDOW=False)),
        num_warps=1 if v3 else 4,
    )


# ---- server glue ----
MAX_ROWS = 64
_gather = None  # KeyGather; False when unavailable
_state = None


def race_target_tokens(logits, shard, sampling_info, width, tp_group, amax=None):
    """[rows] target tokens sampled with every request's T / top_k (<= 20) / top_p from the vocabulary
    shards, the same on every rank (exchanged top-20 keys, one shared device seed); None when the
    exchange is unavailable (first call under a graph capture, no symmetric memory). amax [rows] int64
    (GLUE1): also written with each row's argmax over the whole vocabulary, from the same keys."""
    global _gather, _state
    rows, world = logits.shape[0], tp_group.world_size
    if not 0 < rows <= MAX_ROWS or world & (world - 1):
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if _gather is None:
        if capturing:  # the gathered path would be baked into this graph
            from sglang.srt.utils.common import print_warning_once

            print_warning_once(f"Sharded top-k race sampling: first call under a graph capture (rows {rows}); gathered path captured")
            return None
        try:
            _gather = KeyGather(tp_group.rank_in_group, tp_group.world_size, MAX_ROWS,
                                tp_group.device_group, logits.device, barrier_group=tp_group.cpu_group)
            _state = new_state(logits.device, MAX_ROWS)
        except Exception as e:  # no symmetric memory: the gathered path
            from sglang.srt.utils.common import print_info_once

            print_info_once(f"Sharded top-k race sampling: key exchange unavailable ({e}); not used")
            _gather = False
    if _gather is False:
        return None
    keys = None
    if _on_rubin_tep():
        keys = tail1_top20(logits[:, : shard.valid], shard.start, _state)
    if keys is None:
        keys = shard_top20(logits[:, : shard.valid], shard.start, _state)
    return final(rows, sampling_info.temperatures.view(-1), sampling_info.top_ks, sampling_info.top_ps,
                 _state, keys=_gather(keys), G=tp_group.world_size, W=width, amax=amax)


def _on_rubin_tep() -> bool:
    from sglang.srt.layers.dp_attention import is_sm107_tep

    return is_sm107_tep()


def samp1_on():
    """Rubin TEP: the fused verify sampling chain (K1 + K2 v3 body)."""
    return _on_rubin_tep()


_k1slim_logged: set = set()
_pdl_logged: set = set()


def k1slim_form(rows, width, world, nk, amax):
    """SGLANG_TSEL4_K1SLIM (Rubin TEP default NGLA): B4 | NGL | NGLA, or "" (served K1). B4 needs rows <= 4; NGL / NGLA
    need the 4-row gathered tile (rows 3-4) and NGLA a 4-wide accept."""
    form = envs.SGLANG_TSEL4_K1SLIM.get()
    if not form or amax is not None or world * KP != nk or nk != 128:
        return ""
    if form not in ("B4", "NGL", "NGLA"):
        raise ValueError(f"SGLANG_TSEL4_K1SLIM={form!r}: B4, NGL or NGLA")
    if rows > 4 or (form != "B4" and rows < 3) or (form == "NGLA" and triton.next_power_of_2(width) != 4):
        return ""
    return form


def race_target_tokens_s1(logits, shard, sampling_info, width, tp_group, accept, amax=None):
    """Fused verify sampling (Rubin TEP): race_target_tokens for one request whose select kernels push the keys and whose
    K1 polls them, runs final's body and chain_accept(verify) into accept = (predict, accept_index,
    num_correct_drafts, candidates, retrieve_index, retrieve_next_token, retrieve_next_sibling).
    Returns (target, True) when K1 ran, else (race_target_tokens(...), False)."""
    rows, world = logits.shape[0], tp_group.world_size
    nk = triton.next_power_of_2(world * KP)
    br = 8 if nk >= 128 else 16
    st = _state
    if (
        _gather is None
        or _gather is False
        or rows != width
        or rows > br
        or not _on_rubin_tep()
    ):
        return race_target_tokens(logits, shard, sampling_info, width, tp_group, amax=amax), False
    x = logits[:, : shard.valid]
    chunks = triton.cdiv(shard.valid, _T1_SPAN)
    if chunks * (_T1_SPAN // _T1_BK) > _T1_NBP or x.stride(-1) != 1:
        return race_target_tokens(logits, shard, sampling_info, width, tp_group, amax=amax), False
    pk = _gather
    slim = k1slim_form(rows, width, world, nk, amax)
    pdl = bool(slim) and envs.SGLANG_TSEL5_PDL.get()
    tail1_top20(x, shard.start, st, push=pk, pdl=pdl)
    gk = torch.empty((rows, world * KP), dtype=torch.int64, device=logits.device)
    target = torch.empty(rows, dtype=torch.int64, device=logits.device)
    predict, accept_index, num, candidates, ri, rnt, rns = accept
    if slim:
        _s1_k1_slim_kernel[(1,)](
            gk, pk.state, pk.peers, pk.rank, rows * KP, rows, sampling_info.temperatures.view(-1),
            sampling_info.top_ks, sampling_info.top_ps, st["seed"], target, predict, accept_index, num, candidates,
            ri, rnt, rns, NRANKS=world, WORDS=pk.words, BLOCK_M=triton.next_power_of_2(rows * KP), NK=nk, K=20,
            W=width, WB=triton.next_power_of_2(width), BR=4, FLOOR=FLOOR, NOGK=0 if slim == "B4" else 2,
            ACCREG=slim == "NGLA", PDLW=pdl, num_warps=4, launch_pdl=pdl,
        )
        cap = torch.cuda.is_current_stream_capturing()
        if (slim, rows, cap) not in _k1slim_logged:
            import logging

            _k1slim_logged.add((slim, rows, cap))
            logging.getLogger(__name__).info("Fused verify K1 slim form in use: form=%s rows=%d capturing=%d",
                                             slim, rows, int(cap))
        if pdl and (rows, cap) not in _pdl_logged:
            import logging

            _pdl_logged.add((rows, cap))
            logging.getLogger(__name__).info("Fused verify PDL chain in use (FS -> K1 slim): fs=%d rows=%d capturing=%d",
                                             int(_fs_ready(x, pk)), rows, int(cap))
        return target, True
    _s1_k1_kernel[(1,)](
        gk, pk.state, pk.peers, pk.rank, rows * KP, rows, sampling_info.temperatures.view(-1),
        sampling_info.top_ks, sampling_info.top_ps, st["seed"], target, st["fticket"],
        amax if amax is not None else target, predict, accept_index, num, candidates, ri, rnt, rns,
        NRANKS=world, WORDS=pk.words, BLOCK_M=triton.next_power_of_2(rows * KP), G=world, NK=nk, K=20, W=width,
        WB=triton.next_power_of_2(width), BR=br, FLOOR=FLOOR, AMAX=amax is not None, LINEAR=_LINEAR_ACCEPT,
        MERGE=nk == world * KP and KP == 32, num_warps=4,
    )
    return target, True

