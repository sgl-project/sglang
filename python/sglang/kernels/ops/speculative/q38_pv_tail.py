"""SGLANG_Q38_MG_TAIL (MGRAPH1): fused post-verify tail (CuTe DSL), one launch for a topk-1 chain verify on the
compact top-k branch:

  fast_sample's  clamp_min(q, tiny), probs / q, row argmax (ties: lowest index), support-id gather   (target per node)
  _verify_outputs init (predict 0, accept_index -1), VerifyTreeGreedy
  SIMULATE_ACC (device length, real-draft-token): generate_simulated_accept_index_device
  accept_lens = num_correct + 1
  prepare_verify_commit_outputs (DRAFT_WIDTH = W, TRACK_INTERVAL 0, no extend layout, no runner inputs)

Same op order and dtypes as the eager chain (Q1). Inputs it does not recompute: probs (the inductor softmax of
_sparse_support_from_topk_tensors), q (torch exponential_, same RNG draw), support ids (logits_topk), the B2 bonus
argmax (torch.argmax over the full logits; synthetic only, kept as its own launch).
Layout assumption (checked by the caller): retrieve_index[b, :] is within [b*W, (b+1)*W) (topk-1 chain).
Thread (b, j) samples node b*W+j; lane j == 0 of each request then runs the serial part for request b.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

TINY = float(torch.finfo(torch.float32).tiny)


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None):
    """IEEE round-to-nearest fp32 division (torch's `/` on CUDA fp32)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class PvTail:
    def __init__(self, *, width: int, k: int, sim: bool, real_tokens: bool, threads: int = 128, pdl: bool = False,
                 sim_scalar: bool = False):
        assert 32 % width == 0 and threads % 32 == 0
        self.W, self.K, self.sim, self.real, self.threads, self.pdl = width, k, sim, real_tokens, threads, pdl
        self.sim_scalar = sim_scalar  # sim_len is an Int32 kernel argument (a host-drawn length) instead of a [1] tensor

    @cute.jit
    def __call__(self, probs: cute.Tensor, q: cute.Tensor, sup_ids: cute.Tensor, cand: cute.Tensor,
                 ridx: cute.Tensor, rnext: cute.Tensor, rsib: cute.Tensor, bonus_t: cute.Tensor,
                 sim_len, seq_lens: cute.Tensor, predict: cute.Tensor, acc_out: cute.Tensor,
                 acc_lens: cute.Tensor, new_seq_lens: cute.Tensor, bonus: cute.Tensor, last_steps: cute.Tensor,
                 correct: cute.Tensor, select: cute.Tensor, ids: cute.Tensor, stream=None):
        n = seq_lens.shape[0] * self.W
        grid = (n + self.threads - 1) // self.threads
        self.kernel(probs, q, sup_ids, cand, ridx, rnext, rsib, bonus_t, sim_len, seq_lens, predict, acc_out,
                    acc_lens, new_seq_lens, bonus, last_steps, correct, select, ids).launch(
            grid=[grid, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, probs: cute.Tensor, q: cute.Tensor, sup_ids: cute.Tensor, cand: cute.Tensor,
               ridx: cute.Tensor, rnext: cute.Tensor, rsib: cute.Tensor, bonus_t: cute.Tensor,
               sim_len, seq_lens: cute.Tensor, predict: cute.Tensor, acc_out: cute.Tensor,
               acc_lens: cute.Tensor, new_seq_lens: cute.Tensor, bonus: cute.Tensor, last_steps: cute.Tensor,
               correct: cute.Tensor, select: cute.Tensor, ids: cute.Tensor):
        W: cutlass.Constexpr = self.W
        K: cutlass.Constexpr = self.K
        sel = cutlass.select_
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        g = Int32(bidx * self.threads + tidx)
        nreq = Int32(seq_lens.shape[0])
        j = g % W
        b_raw = g // W
        ok = b_raw < nreq
        b = sel(ok, b_raw, nreq - 1)  # loads stay in bounds; stores are gated by ok
        base = b * W
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        # every load is issued up front, independent of the others: the walk below runs on registers
        rI = [Int32(ridx[b, k]) for k in range(W)]
        rN = [Int32(rnext[b, k]) for k in range(W)]
        rS = [Int32(rsib[b, k]) for k in range(W)]
        cD = [Int32(cand[b, k]) for k in range(W)]
        bT = [Int32(bonus_t[base + k]) for k in range(W)] if const_expr(self.sim and self.real) else None
        L = Int32(0)
        if const_expr(self.sim):
            L = Int32(sim_len) if const_expr(self.sim_scalar) else Int32(sim_len[0])
        # 1. this node's target: support id of argmax_c probs / clamp_min(q, tiny); ties to the lowest c,
        #    a NaN beats any number and the first NaN wins (row_argmax's _argmax_pair order)
        r = base + j
        tiny = Float32(TINY)
        q0 = Float32(q[r, 0])
        best_v = _div_rn(Float32(probs[r, 0]), sel(q0 > tiny, q0, tiny))
        tgt = Int32(sup_ids[r, 0])
        for c in cutlass.range_constexpr(1, K):
            qc = Float32(q[r, c])
            v = _div_rn(Float32(probs[r, c]), sel(qc > tiny, qc, tiny))
            take = (best_v == best_v) & ((v != v) | (v > best_v))
            best_v = sel(take, v, best_v)
            tgt = sel(take, Int32(sup_ids[r, c]), tgt)
        lane = Int32(cute.arch.lane_idx())
        t = [Int32(cute.arch.shuffle_sync(tgt, lane - j + k)) for k in range(W)]
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        # 2. predict 0 / accept_index -1, then VerifyTreeGreedy (num_speculative_tokens = W), break-free;
        #    node offsets (next / sibling) are in [0, W) or -1, retrieve_index[b, :] in [b*W, (b+1)*W)
        p = [Int32(0) for _ in range(W)]
        acc = [Int32(-1) for _ in range(W)]
        last = rI[0]
        acc[0] = last
        nacc = Int32(0)
        cur = Int32(0)
        stop = Int32(0)
        for s in cutlass.range_constexpr(1, W):
            active = stop == 0
            cs0 = sel(cur >= 0, cur, Int32(0))
            nxt = rN[0]
            for k in cutlass.range_constexpr(1, W):
                nxt = sel(cs0 == k, rN[k], nxt)
            cur = sel(active, nxt, cur)
            found = Int32(0)
            for _it in cutlass.range_constexpr(W):
                live = active & (found == 0) & (cur != -1)
                cs = sel(cur >= 0, cur, Int32(0))
                di = rI[0]
                dt = cD[0]
                sib = rS[0]
                for k in cutlass.range_constexpr(1, W):
                    hit = cs == k
                    di = sel(hit, rI[k], di)
                    dt = sel(hit, cD[k], dt)
                    sib = sel(hit, rS[k], sib)
                tt = t[0]
                for k in cutlass.range_constexpr(1, W):
                    tt = sel(last - base == k, t[k], tt)
                match = live & (dt == tt)
                miss = live & (dt != tt)
                for k in cutlass.range_constexpr(W):
                    p[k] = sel(match & (last - base == k), tt, p[k])
                nacc1 = nacc + 1
                for k in cutlass.range_constexpr(1, W):
                    acc[k] = sel(match & (nacc1 == k), di, acc[k])
                nacc = sel(match, nacc1, nacc)
                last = sel(match, di, last)
                found = sel(match, Int32(1), found)
                cur = sel(miss, sib, cur)
            stop = sel(active & (cur == -1), Int32(1), stop)
        tt = t[0]
        for k in cutlass.range_constexpr(1, W):
            tt = sel(last - base == k, t[k], tt)
        for k in cutlass.range_constexpr(W):
            p[k] = sel(last - base == k, tt, p[k])
        ncorr = nacc
        out_acc = acc
        if const_expr(self.sim):
            # 3. generate_simulated_accept_index_device (width = W)
            out_acc = [sel(Int32(s) < L, acc[0] + s, Int32(-1)) for s in range(W)]
            ncorr = L - 1
            for s in cutlass.range_constexpr(W):
                if const_expr(self.real):
                    drafted = cD[s + 1] if const_expr(s + 1 < W) else cD[W - 1]
                    p[s] = sel(Int32(s) < L - 1, drafted, sel(Int32(s) == L - 1, bT[s], p[s]))
                else:
                    p[s] = Int32(100)
        # 4. accept_lens; 5. prepare_verify_commit_outputs. idx = accept_index[b, alen - 1] >= 0 for every chain
        #    (retrieve_index >= 0), so the eager kernel's negative-index wrap into predict never applies
        alen = ncorr + 1
        idx = out_acc[0]
        for k in cutlass.range_constexpr(1, W):
            idx = sel(alen - 1 == k, out_acc[k], idx)
        tok = p[0]
        for k in cutlass.range_constexpr(1, W):
            tok = sel(idx - base == k, p[k], tok)
        if ok & (j == 0):
            for s in cutlass.range_constexpr(W):
                predict[base + s] = predict.element_type(p[s])
                acc_out[b, s] = acc_out.element_type(out_acc[s])
                ids[base + s] = ids.element_type(Int64(p[s]))
            acc_lens[b] = acc_lens.element_type(alen)
            last_steps[b] = last_steps.element_type(Int64(idx) - Int64(base))
            correct[b] = correct.element_type(alen - 1)
            select[b] = select.element_type(Int64(base) + Int64(alen - 1))
            new_seq_lens[b] = new_seq_lens.element_type(Int64(seq_lens[b]) + Int64(alen))
            bonus[b] = bonus.element_type(tok)


_CACHE: dict = {}


def _ct(t: torch.Tensor):
    return from_dlpack(t.detach(), assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=t.dim() - 1)


def pv_tail(probs, q, sup_ids, cand, ridx, rnext, rsib, bonus_t, sim_len, seq_lens, *, sim: bool,
            real_tokens: bool = True, pdl: bool = False, bonus_dtype=torch.int32, out=None):
    """Outputs as the eager chain: predict [R*W] i32, accept_index [R, W] i32, accept_lens [R] i32,
    new_seq_lens [R] i64, bonus [R], last_steps [R] i64, correct [R] i32, select [R] i64, ids [R*W] i64."""
    R, W = cand.shape
    K = probs.shape[1]
    dev = probs.device
    if out is None:
        out = (
            torch.empty((R * W,), dtype=torch.int32, device=dev),
            torch.empty((R, W), dtype=torch.int32, device=dev),
            torch.empty((R,), dtype=torch.int32, device=dev),
            torch.empty((R,), dtype=torch.promote_types(seq_lens.dtype, torch.int32), device=dev),
            torch.empty((R,), dtype=bonus_dtype, device=dev),
            torch.empty((R,), dtype=torch.int64, device=dev),
            torch.empty((R,), dtype=torch.int32, device=dev),
            torch.empty((R,), dtype=torch.int64, device=dev),
            torch.empty((R * W,), dtype=torch.int64, device=dev),
        )
    scalar = isinstance(sim_len, int)  # a host-drawn length: a kernel argument, no H2D copy
    args = (probs, q, sup_ids, cand, ridx, rnext, rsib, bonus_t, sim_len, seq_lens) + tuple(out)
    key = (W, K, sim, real_tokens, pdl, scalar,
           tuple((a.dtype, a.dim()) for a in args if isinstance(a, torch.Tensor)), dev.index)
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(PvTail(width=W, k=K, sim=sim, real_tokens=real_tokens, pdl=pdl, sim_scalar=scalar),
                          *[Int32(a) if isinstance(a, int) else _ct(a) for a in args],
                          make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")
        _CACHE[key] = fn
    fn(*args)
    return out
