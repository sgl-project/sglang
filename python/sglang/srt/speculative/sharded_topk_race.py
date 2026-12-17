"""Top-k (<= 20) / top-p / temperature race sampler on vocabulary shards (GB300 TEP verify; e.g. the model
defaults T 1.0 / top_k 20 / top_p 0.95). Three pieces:
  shard_top20: exact per-row top-20 of a [rows, S] shard (grid rows x chunks; a chunk keeps its elements >= the
               20th largest lane maximum, sorts them, and the last chunk of a row merges the chunk lists).
  gather_keys: the rows' 32-slot key lists of every rank in one launch (epoch-tagged peer stores, TEP4).
  final:       per row the global top-20, softmax(x / T) over the row's top_k, the top-p cut (the compact sampler's
               rule: drop a token when the mass before it exceeds top_p), Gumbel-max (log1p noise) over the
               survivors, then the linear chain accept of every request; one program, seed = device counter.
A key is (order-preserving FP32 bits << 32) | (0xFFFFFFFF - token id): larger value first, smaller id on ties."""
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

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
    """shard_top20 with the same output bits (GLUE1 SGLANG_Q38_TOP20_V2): chunks of `span` loaded once, no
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


# TAIL1 SGLANG_TAIL1_TOP20 (read per call; q38_ab key): shard_top20's output bits in two short passes.
# Pass 1 ([rows, S / SPAN] CTAs): the max key of every BK-column bucket. Pass 2 (one CTA a row): the K buckets with
# the largest maxima (found through the K largest group maxima), keys >= the K-th bucket max, sort <= CAP of them.
_T1_SPAN = 2048
_T1_BK = 64
_T1_G = 8
_T1_NBP = 1024  # bucket slots a row (S <= _T1_NBP * _T1_BK = 65536)
_T1_CAP = 128
_T1_W1, _T1_W2 = (int(v) for v in os.environ.get("SGLANG_TAIL1_TOP20_WARPS", "8,8").split(","))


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
                      CAP: tl.constexpr, FLOOR: tl.constexpr):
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
    tl.store(out_ptr + row * KP + j, tl.where(j < K, top, FLOOR))


def tail1_top20(x, start, state):
    """shard_top20(x, start, state) bits (keys [rows, KP], top 20 sorted then floor) in two short passes; None when
    the shard is wider than the state's bucket slots."""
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
    _t1_select_kernel[(rows,)](
        x, x.stride(0), S, start, state["t1_bk"], nbr, state["t1_ck"], out,
        NBP=_T1_NBP, G=_T1_G, BK=_T1_BK, K=20, KP=KP, CAP=_T1_CAP, FLOOR=FLOOR,
        num_warps=_T1_W2,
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
        self.state = torch.ones(1, dtype=torch.int32, device=device)

    def __call__(self, keys):
        rows = keys.shape[0]
        out = torch.empty((rows, self.nranks * KP), dtype=torch.int64, device=keys.device)
        _gather_keys_kernel[(1,)](keys, out, self.state, self.peers, self.rank, rows * KP,
                                  NRANKS=self.nranks, WORDS=self.words, BLOCK_M=triton.next_power_of_2(rows * KP),
                                  num_warps=8)
        return out


@triton.jit
def _final_kernel(
    keys_ptr, cval_ptr, cid_ptr, rows, temp_ptr, topk_ptr, topp_ptr, seed_ptr, target_ptr,
    cand_ptr, predict_ptr, accept_ptr, num_ptr, alen_ptr, bs,
    G: tl.constexpr, NK: tl.constexpr, K: tl.constexpr, W: tl.constexpr, WB: tl.constexpr,
    BR: tl.constexpr, BB: tl.constexpr, VALIDX: tl.constexpr, ACCEPT: tl.constexpr, FLOOR: tl.constexpr,
    fticket_ptr, amax_ptr=None, AMAX: tl.constexpr = False,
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


# ---- server glue ----
MAX_ROWS = 64
_gather = None  # KeyGather; False when unavailable
_t1_logged: set = set()
_t1_check = [0, 0]  # SGLANG_TAIL1_TOP20_CHECK: calls, mismatches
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
    if os.environ.get("SGLANG_TAIL1_TOP20", "0") == "1":
        keys = tail1_top20(logits[:, : shard.valid], shard.start, _state)
        if (rows, keys is not None) not in _t1_logged:
            import logging

            _t1_logged.add((rows, keys is not None))
            logging.getLogger(__name__).info(
                "TAIL1_TOP20 %s rows=%d S=%d", "ENGAGED" if keys is not None else "SKIP", rows, shard.valid
            )
        if (
            keys is not None
            and os.environ.get("SGLANG_TAIL1_TOP20_CHECK", "0") == "1"
            and not torch.cuda.is_current_stream_capturing()
        ):
            # eager check runs only: bitwise vs shard_top20 on the served logits (host sync every call)
            ref = shard_top20(logits[:, : shard.valid], shard.start, _state)
            _t1_check[0] += 1
            bad = not torch.equal(keys, ref)
            _t1_check[1] += bad
            if bad or _t1_check[0] % 256 == 1:
                import logging

                logging.getLogger(__name__).info(
                    "TAIL1_TOP20_CHECK calls=%d bad=%d rows=%d start=%d", _t1_check[0], _t1_check[1], rows, shard.start
                )
    if keys is None:
        top20 = shard_top20_v2 if os.environ.get("SGLANG_Q38_TOP20_V2", "0") == "1" else shard_top20
        keys = top20(logits[:, : shard.valid], shard.start, _state)
    return final(rows, sampling_info.temperatures.view(-1), sampling_info.top_ks, sampling_info.top_ps,
                 _state, keys=_gather(keys), G=tp_group.world_size, W=width, amax=amax)


def q38_preflight():
    """ovlpre compile hook (TAIL1): tail1_top20 compiles and equals shard_top20 bit for bit at the served shape."""
    dev = torch.device("cuda", torch.cuda.current_device())
    st = new_state(dev, MAX_ROWS)
    g = torch.Generator(device=dev).manual_seed(7)
    for rows, S, dt in ((4, 62080, torch.bfloat16), (1, 62080, torch.bfloat16), (4, 62080, torch.float32)):
        x = torch.randn(rows, S + 64, device=dev, generator=g).to(dt)[:, :S]
        a, b = shard_top20(x, 124160, st), tail1_top20(x, 124160, st)
        assert b is not None and torch.equal(a, b), ("TAIL1 top20 differs from shard_top20", rows, S, dt)
    torch.cuda.synchronize(dev)
