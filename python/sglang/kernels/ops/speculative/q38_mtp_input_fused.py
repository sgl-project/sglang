"""LLK3 I1a: the FN MTP input fusion of the draft decode as one CuTe DSL launch (TP1, HC4, H2560, BF16).

Replaces pre_fc_norm_embedding -> fc_embedding, pre_fc_norm_hidden -> fc_hidden and the broadcast add of
Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared (five launches) for T <= 4 token rows:
  out[t, r * 2560 + n] = bf16(bf16(e[t, n]) + bf16(h[t, r, n])),
  e = gemma_norm(emb[t]) @ W_e^T,  h[t, r] = gemma_norm(hid[t])[r * 2560:(r + 1) * 2560] @ W_h^T.
One warp owns one output column n (both weights, all T rows); each lane issues its 20 weight loads of 16 B before
the PDL wait. Every CTA recomputes the two row RMS norms of its T rows into shared memory (inputs are L2-hot).
Numerics: the norms round to BF16 like the served GemmaRMSNorm and e / h round to BF16 before the BF16 add, as
served; the FP32 sum orders of the RMS and of the K dot products differ (Q2).
"""

from functools import cache

import torch

H = 2560
HC = 4
MAX_T = 2  # ALU-bound above (one warp per column on CUDA cores): T 4 measured 23 us vs served 12 (i1a1)
_SLICES = 320  # 8-element K slices of a 2560-wide row: threads 0..319 run the norm phase
_THREADS = 512
_WARPS = _THREADS // 32  # output columns per CTA: 160 CTAs, one wave on 212 SMs
_VEC = 8  # BF16 per 16-byte load
_KV = H // (_VEC * 32)  # 16-byte weight vectors per lane per weight row (10)


def eligible(emb: torch.Tensor, hid: torch.Tensor) -> bool:
    return (
        emb.is_cuda
        and emb.dtype == hid.dtype == torch.bfloat16
        and emb.dim() == 2
        and hid.dim() == 2
        and 1 <= emb.shape[0] <= MAX_T
        and emb.shape == (hid.shape[0], H)
        and hid.shape[1] == HC * H
        and emb.is_contiguous()
        and hid.is_contiguous()
        and emb.data_ptr() % 16 == 0
        and hid.data_ptr() % 16 == 0
    )


def fused_input(emb, hid, w_ne, w_nh, w_e, w_h, eps_e, eps_h, out=None, use_pdl=True, threads=_THREADS):
    """emb [T, 2560], hid [T, 10240] -> [T, 10240] (the fused HC stream); weights as the module holds them."""
    t = emb.shape[0]
    if out is None:
        out = torch.empty((t, HC * H), dtype=torch.bfloat16, device=emb.device)
    _compile(t, float(eps_e), float(eps_h), bool(use_pdl), int(threads))(emb, hid, w_ne, w_nh, w_e, w_h, out)
    return out


@cache
def _compile(tokens, eps_e, eps_h, use_pdl, threads):
    import cutlass
    import cutlass.cute as cute

    kernel = _kernel_type()(tokens, eps_e, eps_h, use_pdl, threads)
    bf = cutlass.BFloat16

    def row(shape):
        return cute.runtime.make_fake_compact_tensor(bf, shape, stride_order=(1, 0), assumed_align=16)

    def vec(n):
        return cute.runtime.make_fake_compact_tensor(bf, (n,), stride_order=(0,), assumed_align=16)

    return cute.compile(
        kernel,
        row((tokens, H)),
        row((tokens, HC * H)),
        vec(H),
        vec(HC * H),
        row((H, H)),
        row((H, H)),
        row((tokens, HC * H)),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cache
def _kernel_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32

    def ld_f32(atom, tensor, coord, cp, width):
        """One thread's 16-byte slice of tile ``coord`` of width ``width``, widened to FP32."""
        src = cp.partition_S(cute.local_tile(tensor, (1, width), coord))
        raw = cute.make_fragment_like(src)
        cute.copy(atom, src, raw)
        f32 = cute.make_fragment_like(raw, Float32)
        f32.store(raw.load().to(Float32))
        return f32

    class FusedMtpInput:
        def __init__(self, tokens, eps_e, eps_h, use_pdl, threads):
            self.T = tokens
            self.eps_e = eps_e
            self.eps_h = eps_h
            self.use_pdl = use_pdl
            self.threads = threads
            self.warps = threads // 32

        @cute.jit
        def __call__(self, mE, mHd, mWne, mWnh, mWe, mWh, mOut, stream):
            smem = (self.T + 1) * (H + HC * H) * 2 + self.warps * 2 * self.T * 4 + 64
            self.kernel(mE, mHd, mWne, mWnh, mWe, mWh, mOut).launch(
                grid=[H // self.warps, 1, 1],
                block=[self.threads, 1, 1],
                smem=smem,
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(self, mE, mHd, mWne, mWnh, mWe, mWh, mOut):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = tidx // 32
            lane = tidx % 32
            n = bidx * self.warps + warp
            atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
            # lane-level 16-byte slices of a (1, 256) tile (weights) and thread-level of a (1, 2560) tile (inputs)
            lane_cp = cute.make_tiled_copy(
                atom, cute.make_layout(((32, 1), (_VEC, 1)), stride=((_VEC, 1), (1, 32 * _VEC))), (1, 32 * _VEC)
            ).get_slice(lane)
            thr_cp = cute.make_tiled_copy(
                atom, cute.make_layout(((_SLICES, 1), (_VEC, 1)), stride=((_VEC, 1), (1, H))), (1, H)
            ).get_slice(tidx % _SLICES)
            alloc = cutlass.utils.SmemAllocator()
            sG = alloc.allocate_tensor(BFloat16, cute.make_layout((1, H + HC * H), stride=(0, 1)), 16)
            sE = alloc.allocate_tensor(BFloat16, cute.make_layout((self.T, H), stride=(H, 1)), 16)
            sH = alloc.allocate_tensor(BFloat16, cute.make_layout((self.T, HC * H), stride=(HC * H, 1)), 16)
            red = alloc.allocate_tensor(Float32, cute.make_layout((self.warps, 2 * self.T)), 16)

            # 1. weights (static): every 16-byte load of this lane before the dependency wait, kept BF16
            we = []
            wh = []
            for j in cutlass.range_constexpr(_KV):
                s = lane_cp.partition_S(cute.local_tile(mWe, (1, 32 * _VEC), (n, j)))
                f = cute.make_fragment_like(s)
                cute.copy(atom, s, f)
                we.append(f)
            for j in cutlass.range_constexpr(_KV):
                s = lane_cp.partition_S(cute.local_tile(mWh, (1, 32 * _VEC), (n, j)))
                f = cute.make_fragment_like(s)
                cute.copy(atom, s, f)
                wh.append(f)
            # norm gains staged in shared memory (slot 0 = embedding norm, 1 + r = hidden norm branch r)
            if tidx < _SLICES:
                mWne2 = cute.make_tensor(mWne.iterator, cute.make_layout((1, H), stride=(0, 1)))
                mWnh2 = cute.make_tensor(mWnh.iterator, cute.make_layout((1, HC * H), stride=(0, 1)))
                s = thr_cp.partition_S(cute.local_tile(mWne2, (1, H), (0, 0)))
                f = cute.make_fragment_like(s)
                cute.copy(atom, s, f)
                cute.copy(atom, f, thr_cp.partition_D(cute.local_tile(sG, (1, H), (0, 0))))
                for r in cutlass.range_constexpr(HC):
                    s = thr_cp.partition_S(cute.local_tile(mWnh2, (1, H), (0, r)))
                    f = cute.make_fragment_like(s)
                    cute.copy(atom, s, f)
                    cute.copy(atom, f, thr_cp.partition_D(cute.local_tile(sG, (1, H), (0, 1 + r))))

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            # 2. threads < 320 stage the raw K slice of every input row in shared memory and sum its squares
            if tidx < _SLICES:
                ss = []
                for t in cutlass.range_constexpr(self.T):
                    s = thr_cp.partition_S(cute.local_tile(mE, (1, H), (t, 0)))
                    f = cute.make_fragment_like(s)
                    cute.copy(atom, s, f)
                    cute.copy(atom, f, thr_cp.partition_D(cute.local_tile(sE, (1, H), (t, 0))))
                    x = f.load().to(Float32)
                    q = Float32(0.0)
                    for i in cutlass.range_constexpr(_VEC):
                        q = q + x[i] * x[i]
                    ss.append(q)
                    q = Float32(0.0)
                    for r in cutlass.range_constexpr(HC):
                        s = thr_cp.partition_S(cute.local_tile(mHd, (1, H), (t, r)))
                        f = cute.make_fragment_like(s)
                        cute.copy(atom, s, f)
                        cute.copy(atom, f, thr_cp.partition_D(cute.local_tile(sH, (1, H), (t, r))))
                        x = f.load().to(Float32)
                        for i in cutlass.range_constexpr(_VEC):
                            q = q + x[i] * x[i]
                    ss.append(q)
                for v in cutlass.range_constexpr(2 * self.T):
                    for step in cutlass.range_constexpr(5):
                        ss[v] = ss[v] + cute.arch.shuffle_sync_bfly(ss[v], offset=1 << step)
                if lane == 0:
                    for v in cutlass.range_constexpr(2 * self.T):
                        red[warp, v] = ss[v]
            cute.arch.sync_threads()

            # 3. normalize the own slices in place (fixed cross-warp order), rounded to BF16 as served
            if tidx < _SLICES:
                for t in cutlass.range_constexpr(self.T):
                    se = red[0, 2 * t]
                    sh = red[0, 2 * t + 1]
                    for w in cutlass.range_constexpr(1, _SLICES // 32):
                        se = se + red[w, 2 * t]
                        sh = sh + red[w, 2 * t + 1]
                    re = cute.math.rsqrt(se / Float32(H) + Float32(self.eps_e), fastmath=True)
                    rh = cute.math.rsqrt(sh / Float32(HC * H) + Float32(self.eps_h), fastmath=True)
                    g = ld_f32(atom, sG, (0, 0), thr_cp, H)
                    dst = thr_cp.partition_D(cute.local_tile(sE, (1, H), (t, 0)))
                    x = ld_f32(atom, sE, (t, 0), thr_cp, H)
                    o = cute.make_fragment_like(dst)
                    o.store((x.load() * re * (g.load() + Float32(1.0))).to(BFloat16))
                    cute.copy(atom, o, dst)
                    for r in cutlass.range_constexpr(HC):
                        g = ld_f32(atom, sG, (0, 1 + r), thr_cp, H)
                        dst = thr_cp.partition_D(cute.local_tile(sH, (1, H), (t, r)))
                        x = ld_f32(atom, sH, (t, r), thr_cp, H)
                        o = cute.make_fragment_like(dst)
                        o.store((x.load() * rh * (g.load() + Float32(1.0))).to(BFloat16))
                        cute.copy(atom, o, dst)
            cute.arch.sync_threads()

            # 4. column n: T x (1 + HC) dot products over K, lane slices k = (lane + 32 j) * 8 + i; each weight
            #    vector widens once and serves every row (same per-accumulator FP32 order as one row at a time)
            acc = [Float32(0.0)] * (self.T * (1 + HC))  # t * (1 + HC) + (0: e, 1 + r: h_r)
            for j in cutlass.range_constexpr(_KV):
                w = we[j].load().to(Float32)
                for t in cutlass.range_constexpr(self.T):
                    x = ld_f32(atom, sE, (t, j), lane_cp, 32 * _VEC)
                    a = acc[t * (1 + HC)]
                    for i in cutlass.range_constexpr(_VEC):
                        a = a + w[i] * x[i]
                    acc[t * (1 + HC)] = a
                w = wh[j].load().to(Float32)
                for t in cutlass.range_constexpr(self.T):
                    for r in cutlass.range_constexpr(HC):
                        x = ld_f32(atom, sH, (t, r * _KV + j), lane_cp, 32 * _VEC)
                        a = acc[t * (1 + HC) + 1 + r]
                        for i in cutlass.range_constexpr(_VEC):
                            a = a + w[i] * x[i]
                        acc[t * (1 + HC) + 1 + r] = a
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            for v in cutlass.range_constexpr(self.T * (1 + HC)):
                for step in cutlass.range_constexpr(5):
                    acc[v] = acc[v] + cute.arch.shuffle_sync_bfly(acc[v], offset=1 << step)
            # e and h_r round to BF16, then the BF16 add (FP32 sum rounded once), as served
            p = cute.make_rmem_tensor(cute.make_layout((1 + HC,)), Float32)
            pb = cute.make_rmem_tensor(cute.make_layout((1 + HC,)), BFloat16)
            q = cute.make_rmem_tensor(cute.make_layout((HC,)), Float32)
            qb = cute.make_rmem_tensor(cute.make_layout((HC,)), BFloat16)
            if lane == 0:
                for t in cutlass.range_constexpr(self.T):
                    for v in cutlass.range_constexpr(1 + HC):
                        p[v] = acc[t * (1 + HC) + v]
                    pb.store(p.load().to(BFloat16))
                    p.store(pb.load().to(Float32))
                    for r in cutlass.range_constexpr(HC):
                        q[r] = p[0] + p[1 + r]
                    qb.store(q.load().to(BFloat16))
                    for r in cutlass.range_constexpr(HC):
                        mOut[t, r * H + n] = qb[r]

    return FusedMtpInput
