"""K44 hybrid GDN prefill core (SM107; gated in layers/attention/linear/kernels/gdn_flashinfer.py).

The longest sequence of an eager prefill batch runs on the K44 chain kernel (gdn_k44_chain: K25's state chain, one CTA
per v head) fed by a concurrent prep producer (gdn_k44_prep: FlashInfer's own CG0 code exporting A_inv / Qk per
chunk); the other sequences run FlashInfer's non-CP kernel (checkpoint targets) on a capped persistent grid on a third
stream.  All three are launched together; the chain waits on per-(chunk, head) flags only.  Outputs, final states and
checkpoint rows are FlashInfer non-CP's bits (same arithmetic).  A host model picks hybrid vs the stock path per batch.
"""
import functools
import heapq
import math
import time

import torch

HV, HQ, D = 48, 16, 128
PIECES = (2, 2, 4, 8)  # first prep pieces (chunks); then PIECE
PIECE = 16
# Calibrated on VR200 (k44 README section 5, ns x slack sweep): chain ~1.0 us / chunk with the other two kernels
# alongside plus ~15 us start; prep (FlashInfer CG0) 1.58 us.SM per (chunk, head) while concurrent; FlashInfer non-CP
# 1.45 us per chunk-walk + 5 per tile alone, x XS while the chain and prep run.
T_CHAIN, T_START, T_PREP, T_FI, XS = 1.0, 15.0, 1.58, 1.45, 1.2
MIN_LONG = 2048
# Tested envelope (K44b fuzz: every chunk count of the long sequence 32..256 with ragged tails and checkpoint rows,
# 1..32 sequences, totals up to one 16K chunked-prefill batch); any other shape runs the production path.
MAX_LONG = 16384
MAX_SEQS = 32
MAX_TOTAL = 16384
NS_OPTS = (32, 48, 64)  # short-call grid sizes the planner may pick (each one is a compiled variant; ties -> first)
SM_SLACK = 40  # SMs left out of the prep grid (fewer prep CTAs interfere less)


def _sms():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _npieces(L):
    """Prep pieces of a long sequence of L tokens (PIECES, then PIECE chunks each), as _batch_meta cuts them."""
    nblk, n, b0 = (L + 63) // 64, 0, 0
    for sz in list(PIECES) + [PIECE] * nblk:
        if b0 >= nblk:
            break
        b0 += min(sz, nblk - b0)
        n += 1
    return n


def plan(lens, prod_us):
    """Host decision for one eager prefill batch: (long index, short grid, est us, prod us) or None (stock path).
    prod_us: production's own modeled time of the batch (us / layer).  Cached: every GDN layer of a batch asks."""
    return _plan(tuple(int(n) for n in lens), round(float(prod_us), 1))


def ck_ok(lens, ck_tok):
    """Checkpoint tokens inside the tested envelope: 0 (none) or a multiple of 64 strictly inside its sequence."""
    return len(ck_tok) == len(lens) and all(t == 0 or (t % 64 == 0 and 0 < t < n) for n, t in zip(lens, ck_tok))


@functools.lru_cache(maxsize=1024)
def _plan(lens, prod_us):
    if not lens or len(lens) > MAX_SEQS or min(lens) < 1 or sum(lens) > MAX_TOTAL:
        return None
    i = max(range(len(lens)), key=lambda j: lens[j])
    if not MIN_LONG <= lens[i] <= MAX_LONG:
        return None
    blocks = [(n + 63) // 64 for n in lens]
    long_b = blocks[i]
    short = sorted((b for j, b in enumerate(blocks) if j != i), reverse=True)
    best = None
    for ns in (NS_OPTS if short else (0,)):
        np_ = _sms() - HV - ns - SM_SLACK
        if np_ < 16:
            continue
        prep_us = 8.0 + long_b * HV * T_PREP / np_
        long_us = max(T_START + T_CHAIN * long_b, prep_us)
        short_us = 0.0
        if short:
            # FlashInfer's persistent grid walks (sequence, head) tiles round-robin over ns CTAs
            load = [0.0] * ns
            for b in short:
                for _ in range(HV):
                    heapq.heapreplace(load, load[0] + 5.0 + T_FI * b)
            short_us = max(load)
        est = max(long_us, XS * short_us)
        if best is None or est < best[0]:
            best = (est, ns)
    if best is None or best[0] >= 0.95 * prod_us:
        return None
    return i, best[1], best[0], prod_us


_RUNNER = None


def runner():
    """Process-wide runner (compiled kernels, side streams, record buffer)."""
    global _RUNNER
    if _RUNNER is None:
        try:
            from sglang.kernels.ops.mamba import gdn_k44_chain as kch
            from sglang.kernels.ops.mamba import gdn_k44_prep as kpr
        except ImportError:  # bench path
            import gdn_k44_chain as kch
            import gdn_k44_prep as kpr
        _RUNNER = K44Runner(kch, kpr)
    return _RUNNER


class K44Runner:
    """Compiled kernels and per-call buffers (one per process)."""

    def __init__(self, chain_mod, prep_mod):
        self.kch = chain_mod
        self.kpr = prep_mod
        self.chain_c = None
        self.prep_c = {}
        self.short_c = {}
        self.rec = None
        self.s_short = torch.cuda.Stream()
        self.pinit = {}
        self.meta = {}  # batch shape -> device metadata
        self.wsb = {}  # workspaces (stream-ordered reuse)
        self.dummy_ck = None
        self.compile_s = {}  # variant -> JIT compile seconds
        self.warm = False  # precompile() done: a later compile is logged as late JIT
        self.late_jit = []

    # ------------------------------------------------------------ buffers
    def _records(self, nblk, dev):
        need = nblk * HV * self.kpr.REC_BYTES
        rows = (need + HV * D * D * 2 - 1) // (HV * D * D * 2) + 1
        if self.rec is None or self.rec.shape[0] < rows:
            self.rec = torch.zeros(rows, HV, D, D, dtype=torch.float16, device=dev)  # flags start at 0
        return self.rec

    def _pinit(self, npc, dev):
        """The prep's zero initial states (read only), one buffer sliced per piece count."""
        if npc not in self.pinit:
            if self.pinit.get("max") is None or self.pinit["max"].shape[0] < npc:
                self.pinit["max"] = torch.zeros(max(npc, _npieces(MAX_LONG)), HV, D, D, dtype=torch.float16,
                                                device=dev)
            self.pinit[npc] = self.pinit["max"][:npc]
        return self.pinit[npc]

    def _jit(self, tag):
        if self.warm:
            self.late_jit.append(tag)

    # ------------------------------------------------------------ compile
    def _compile_chain(self, k, q, v, alpha, rec, init0, st0, ck, o, ws):
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from flashinfer.gdn_kernels.device_target import gdn_compile_options

        ch = self.kch.K44Chain(use_pdl=True)  # the prep's PDL dependent (see run)
        ct = []
        for i, t in enumerate((k, q, v, alpha, rec, init0, st0, ck, o, ws)):
            c = from_dlpack(t, assumed_align=16)
            if i in (0, 1, 2, 3, 8):
                c.mark_compact_shape_dynamic(mode=0, stride_order=tuple(range(t.dim())), divisibility=1)
            elif i in (4, 9):
                c = c.mark_layout_dynamic()
            ct.append(c)
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile[gdn_compile_options(k.device, cute.EnableTVMFFI(True), cute.OptLevel(3))](
            ch, *ct, cutlass.Int32(1), cutlass.Int32(64), cutlass.Int32(-1), cutlass.Float32(1.0), st)

    def _compile_prep(self, np_, q, k, v, alpha, beta, o, cu_p, pinit, rec4, cu_ck, scale):
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from flashinfer.gdn_kernels.blackwell import gdn_prefill as fp
        from flashinfer.gdn_kernels.device_target import gdn_compile_options

        gdn = self.kpr.GatedDeltaNetK44Prep(
            io_dtype=cutlass.BFloat16, inverse_dtype=cutlass.BFloat16, acc_dtype=cutlass.Float32,
            state_dtype=cutlass.Float16, mma_tiler_qk=(64, 64, 128), mma_tiler_qs=(128, 64, 128),
            mma_tiler_qkv=(128, 64, 64), mma_tiler_kv=(128, 128, 64), max_active_clusters=np_, num_sm=np_,
            is_GQA=False, use_initial_state=True, store_final_state=False, enable_checkpoints=True,
            is_persistent=True)

        def dyn(t, n):
            c = from_dlpack(t, assumed_align=16)
            c.mark_compact_shape_dynamic(mode=0, stride_order=tuple(range(n)), divisibility=1)
            return c
        s_in = from_dlpack(pinit, assumed_align=16)
        fp._mark_state_layout(s_in, False, D)
        s_ck = from_dlpack(rec4, assumed_align=16)
        s_ck.mark_layout_dynamic().mark_compact_shape_dynamic(mode=3, stride_order=(0, 1, 2, 3), divisibility=D)
        ws = torch.empty(self.kpr.GatedDeltaNetK44Prep.get_workspace_size(np_, cu_p.numel() - 1, HQ, HV, True),
                         dtype=torch.int8, device=q.device)
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile[gdn_compile_options(q.device, cute.EnableTVMFFI(True), cute.OptLevel(3))](
            gdn, dyn(q, 3), dyn(k, 3), dyn(v, 3), dyn(alpha, 2), dyn(beta, 2), dyn(o, 3),
            from_dlpack(cu_p, assumed_align=4).mark_layout_dynamic(), s_in, None, None, s_ck,
            from_dlpack(cu_ck, assumed_align=4).mark_layout_dynamic(), 64, scale,
            from_dlpack(ws, assumed_align=16), st)

    def _compile_short(self, ns, q, k, v, alpha, beta, o, cu, init, ost, codes, ck, scale):
        """sglang's checkpoint-targets launcher with a capped persistent grid (num_sm = ns)."""
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from flashinfer.gdn_kernels.blackwell import gdn_prefill as fp
        from flashinfer.gdn_kernels.device_target import gdn_compile_options
        from sglang.kernels.ops.mamba import gdn_prefill_ckpt_targets as ckt

        cls = ckt.GatedDeltaNetChunkedCheckpointTargetsKernel
        try:  # production runs the SM107 build of the same class when installed
            from sglang.kernels.ops.mamba import gdn_prefill_sm107 as s107
            cls = getattr(s107, "GatedDeltaNetChunkedCheckpointTargetsKernelSm107", cls)
        except Exception:  # noqa: BLE001
            pass
        gdn = cls(io_dtype=cutlass.BFloat16, inverse_dtype=cutlass.BFloat16, acc_dtype=cutlass.Float32,
                  state_dtype=cutlass.Float16, mma_tiler_qk=(64, 64, 128), mma_tiler_qs=(128, 64, 128),
                  mma_tiler_qkv=(128, 64, 64), mma_tiler_kv=(128, 128, 64), max_active_clusters=ns, num_sm=ns,
                  is_GQA=False, use_initial_state=True, store_final_state=True, enable_checkpoints=True,
                  is_persistent=True)
        ts = []
        for t in (q, k, v, o):
            c = from_dlpack(t, assumed_align=16)
            c.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2), divisibility=1)
            ts.append(c)
        ga = from_dlpack(alpha, assumed_align=16)
        ga.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        gb = from_dlpack(beta, assumed_align=16)
        gb.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        s_in = from_dlpack(init, assumed_align=16)
        fp._mark_state_layout(s_in, False, D)
        s_out = from_dlpack(ost, assumed_align=16)
        fp._mark_state_layout(s_out, False, D)
        s_ck = from_dlpack(ck, assumed_align=16)
        s_ck.mark_layout_dynamic().mark_compact_shape_dynamic(mode=3, stride_order=(0, 1, 2, 3), divisibility=D)
        ws = torch.empty(cls.get_workspace_size(ns, cu.numel() - 1, HQ, HV, True), dtype=torch.int8, device=q.device)
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cls, cute.compile[gdn_compile_options(q.device, cute.EnableTVMFFI(True), cute.OptLevel(3))](
            gdn, ts[0], ts[1], ts[2], ga, gb, ts[3], from_dlpack(cu, assumed_align=8).mark_layout_dynamic(), s_in,
            s_out, None, s_ck, from_dlpack(codes, assumed_align=8).mark_layout_dynamic(), 64, scale,
            from_dlpack(ws, assumed_align=16), st)

    # ------------------------------------------------------------ run
    def _batch_meta(self, lens, ck_tok, ck_row, i, ns, dev):
        """Device metadata of one batch shape (every GDN layer of the forward reuses it: one H2D per batch)."""
        key = (lens, ck_tok, ck_row, i, ns)
        m = self.meta.get(key)
        if m is not None:
            return m
        cu = [0]
        for n in lens:
            cu.append(cu[-1] + n)
        t0, t1 = cu[i], cu[i + 1]
        L = t1 - t0
        nblk = (L + 63) // 64
        sizes, b0 = [], 0
        for sz in list(PIECES) + [PIECE] * nblk:
            if b0 >= nblk:
                break
            sizes.append(min(sz, nblk - b0))
            b0 += sizes[-1]
        starts = [sum(sizes[:j]) for j in range(len(sizes))]
        tab = torch.tensor([min(s * 64, L) for s in starts] + [L] + starts + [nblk], dtype=torch.int32,
                           pin_memory=True).to(dev, non_blocking=True)
        runs, host64 = [], []
        if ns:
            for a, b in ((0, i), (i + 1, len(lens))):
                if b <= a:
                    continue
                o = len(host64)
                host64 += [c - cu[a] for c in cu[a:b + 1]]
                host64 += [(ck_row[j] * 65536 + ck_tok[j] // 64) if ck_tok[j] else 0 for j in range(a, b)]
                runs.append((a, b, o))
        d64 = torch.tensor(host64 or [0], dtype=torch.int64, pin_memory=True).to(dev, non_blocking=True)
        runs = [(a, b, d64[o:o + b - a + 1], d64[o + b - a + 1:o + 2 * (b - a) + 1]) for a, b, o in runs]
        m = (cu, t0, t1, L, nblk, len(sizes), tab[:len(sizes) + 1], tab[len(sizes) + 1:], runs)
        if len(self.meta) >= 32:
            self.meta.pop(next(iter(self.meta)))
        self.meta[key] = m
        return m

    def _ws(self, nbytes, dev, tag):
        w = self.wsb.get(tag)
        if w is None or w.numel() < nbytes:
            w = torch.empty(max(nbytes, 1), dtype=torch.int8, device=dev)
            self.wsb[tag] = w
        return w[:max(nbytes, 1)]  # exact size: the compiled calls check it

    def run(self, lens, ck_tok, ck_row, q, k, v, alpha, beta, init, out_state, out, ckpts, scale, decision):
        """lens: host per-sequence lengths; ck_tok[i] the checkpoint token (multiple of 64, 0 none) and ck_row[i]
        its row in ckpts; init / out_state [nseq, HV, D, D] fp16; out [T, HV, D]; returns nothing (fills).
        Main stream: prep (normal launch, triggers at CTA start) then the chain (its PDL dependent, which completes
        after the prep): no cross-stream hop on the critical path.  Short sequences: FlashInfer on a side stream."""
        import cuda.bindings.driver as cuda

        dev = q.device
        i, ns, _, _ = decision
        cu, t0, t1, L, nblk, npc, cu_p, cu_ck, runs = self._batch_meta(
            tuple(lens), tuple(ck_tok), tuple(ck_row), i, ns, dev)
        main = torch.cuda.current_stream()
        np_ = _sms() - HV - ns - SM_SLACK
        rec4 = self._records(nblk, dev)
        pinit = self._pinit(npc, dev)
        ql, kl, vl, al, bl, ol = (x[t0:t1] for x in (q, k, v, alpha, beta, out))
        # every kernel compiled before the first launch: a prep never runs without its chain (stale flags)
        if np_ not in self.prep_c:
            self._jit(f"prep{np_}")
            tc = time.perf_counter()
            self.prep_c[np_] = self._compile_prep(np_, ql, kl, vl, al, bl, ol, cu_p, pinit, rec4, cu_ck, scale)
            self.compile_s[f"prep{np_}"] = round(time.perf_counter() - tc, 1)
        if self.chain_c is None:
            self._jit("chain")
            tc = time.perf_counter()
            self.chain_c = self._compile_chain(kl, ql, vl, al, rec4.view(torch.int32).view(-1), init[i],
                                               out_state[i], ckpts[0] if ckpts is not None else init[i], ol,
                                               self._ws(HV * 512, dev, "chain"))
            self.compile_s["chain"] = round(time.perf_counter() - tc, 1)
        if ckpts is None and runs and self.dummy_ck is None:
            self.dummy_ck = torch.zeros(1, HV, D, D, dtype=torch.float16, device=dev)
        cks = ckpts if ckpts is not None else self.dummy_ck
        if runs and ns not in self.short_c:
            a, b, cu_s, codes = runs[0]
            ta, tb = cu[a], cu[b]
            self._jit(f"short{ns}")
            tc = time.perf_counter()
            self.short_c[ns] = self._compile_short(ns, q[ta:tb], k[ta:tb], v[ta:tb], alpha[ta:tb], beta[ta:tb],
                                                   out[ta:tb], cu_s, init[a:b], out_state[a:b], codes, cks, scale)
            self.compile_s[f"short{ns}"] = round(time.perf_counter() - tc, 1)
        if runs:  # fork before the prep: the side stream sees the inputs and the batch metadata
            ev = torch.cuda.Event()
            ev.record(main)
            self.s_short.wait_event(ev)
        ck_chunk = ck_tok[i] // 64 if ck_tok[i] else -1
        ck_dst = ckpts[ck_row[i]] if ck_tok[i] else init[i]
        wsp = self._ws(self.kpr.GatedDeltaNetK44Prep.get_workspace_size(np_, npc, HQ, HV, True), dev, "prep")
        self.prep_c[np_](ql, kl, vl, al, bl, ol, cu_p, pinit, None, None, rec4, cu_ck, 64, scale, wsp,
                         cuda.CUstream(main.cuda_stream))
        self.chain_c(kl, ql, vl, al, rec4.view(torch.int32).view(-1), init[i], out_state[i], ck_dst, ol,
                     self._ws(HV * 512, dev, "chain"), nblk, L, ck_chunk, scale, cuda.CUstream(main.cuda_stream))
        if not runs:
            return
        # ---- short sequences: FlashInfer non-CP on a capped grid, one call per contiguous run
        with torch.cuda.stream(self.s_short):  # TVM-FFI launches go to the current stream
            for a, b, cu_s, codes in runs:
                ta, tb = cu[a], cu[b]
                cls, fn = self.short_c[ns]
                ws = self._ws(cls.get_workspace_size(ns, b - a, HQ, HV, True), dev, ("short", a))
                fn(q[ta:tb], k[ta:tb], v[ta:tb], alpha[ta:tb], beta[ta:tb], out[ta:tb], cu_s, init[a:b],
                   out_state[a:b], None, cks, codes, 64, scale, ws, cuda.CUstream(self.s_short.cuda_stream))
        e2 = torch.cuda.Event()
        e2.record(self.s_short)
        main.wait_event(e2)


def precompile(dev=None):
    """JIT every kernel variant the planner can pick (prep per short grid incl. none, the chain, the capped short
    calls) and allocate the records / prep states at their largest, by running small dummy batches through run().
    Called once per process at backend init, before the server takes requests.  Returns {variant: seconds}."""
    dev = torch.device("cuda", torch.cuda.current_device()) if dev is None else dev
    r = runner()
    t0 = time.perf_counter()
    lens2 = (4096, 1024)
    T = sum(lens2)
    q = torch.zeros(T, HQ, D, dtype=torch.bfloat16, device=dev)
    k = torch.zeros_like(q)
    v = torch.zeros(T, HV, D, dtype=torch.bfloat16, device=dev)
    alpha = torch.ones(T, HV, dtype=torch.float32, device=dev)
    beta = torch.zeros(T, HV, dtype=torch.float32, device=dev)
    init = torch.zeros(2, HV, D, D, dtype=torch.float16, device=dev)
    ost = torch.empty_like(init)
    out = torch.empty_like(v)
    ck = torch.empty(2, HV, D, D, dtype=torch.float16, device=dev)
    scale = 1.0 / math.sqrt(D)
    r._records((MAX_LONG + 63) // 64, dev)
    r._pinit(_npieces(MAX_LONG), dev)
    r.run(lens2[:1], (64,), (0,), q[:4096], k[:4096], v[:4096], alpha[:4096], beta[:4096], init[:1], ost[:1],
          out[:4096], ck, scale, (0, 0, 0.0, 0.0))
    for ns in NS_OPTS:
        r.run(lens2, (64, 128), (0, 1), q, k, v, alpha, beta, init, ost, out, ck, scale, (0, ns, 0.0, 0.0))
        r.run(lens2, (0, 0), (0, 0), q, k, v, alpha, beta, init, ost, out, None, scale, (0, ns, 0.0, 0.0))
    torch.cuda.synchronize(dev)
    r.warm = True
    return dict(r.compile_s, total=round(time.perf_counter() - t0, 1))
