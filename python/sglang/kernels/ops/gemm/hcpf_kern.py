"""LLHC2 form c at TEP4 decode (SGLANG_Q38_HC_PFOLD): the HC write-back folded into the two all-reduce epilogues.

Both all-reduces of a TEP4 decode layer (the attention / GDN out-projection TP sum, tep_allreduce.build_tp_sum, and
the MoE finalize + shared gate + TP4 push all-reduce, all_reduce_fusion.cuh) end with the reduced bf16 row y of
hidden 2560. Here their epilogue also does the served hc_combine_norm_gate's write-back of the 4 streams R:

    gate[b] = 2 / (1 + exp(-sum_s part[row, s, b] / 4))        (s over the 8 slots, in order, as served)
    c[b]    = bf16(R[b] + gate[b] * y)                         -> combined   (bitwise the served combined)
    y_w[b]  = bf16(c[b] * (1 + w[b]))                           -> yw         (w: the next read's hc_norm)
    ss[b]   = sum of c[b]^2 over this warp's 256 columns (fp32) -> ss [rows, 10, 4] (5 CTAs x 2 warps)

and the next read is the split-K down' / up' of hcpf_splitk (rstd from ss; xn = y_w * rstd in fp32). The R / partial
loads issue right after the PDL wait, ahead of the exchange, and the dependents are released right after the wait.
The TP sum's y is still stored (any other reader keeps working); the finalize's too.

HCK2 SGLANG_Q38_HC_GE=1 (read per call, compile key; same bits as off):
  finalize: the gate (slot sum, exp, div.rn) is computed between the push and the poll, while the peers' rows are in
    flight (ge1 4-rank rig: -0.45 us/site; in the TP sum the same move costs +0.12, the exchange is too short);
  TP sum: the gate stays after the poll, with div.rn(2, d) as 2 * rcp.rn(d) through rcp.rn's fast path written out
    branch-free (exact for 1 <= d < 2^126, hck2/bench/sgx.py), so the 4 gates interleave instead of running one
    div.rn slow-path region at a time; a thread with any d outside that range recomputes them with div.rn.
"""
from __future__ import annotations

import hashlib
import os

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.trtllm_cute import tep_allreduce as TA

H = 2560
HC = 4
NPIN = 8  # gate partial slots in (the served [rows, 8, 4] layout)
NPINS = (8, 16)  # 16: a folded read's down' wrote one slot per split (640 columns), see q38_hcpf
NPP = 10  # ss slots: 5 CTAs (or cluster blocks) x 2 warps of 64-thread blocks


def _asm(res, ops, text, cons, loc, ip):
    return llvm.inline_asm(res, ops, text, cons, has_side_effects=True, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def ld_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.f32()] * 4), [addr.ir_value(loc=loc, ip=ip)],
               "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def st_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> None:
    _asm(None, [addr.ir_value(loc=loc, ip=ip)] + [x.ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
         "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", loc, ip)


@dsl_user_op
def div_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)], "div.rn.f32 $0, $1, $2;",
                        "=f,f,f", loc, ip))


@dsl_user_op
def mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)], "mul.rn.f32 $0, $1, $2;",
                        "=f,f,f", loc, ip))


def fold_loads(npin, row, col, res, part):
    """The fold's predecessor-written loads (R for 4 branches, the npin gate partials) in one batch: inline loads
    keep program order, so batching them makes one memory round trip."""
    rvs = [TA._ld_v4(res + ((Int64(row) * Int64(HC) + Int64(b)) * Int64(H) + Int64(col)) * Int64(2)) for b in range(HC)]
    pvs = [ld_v4_f32(part + (Int64(row) * Int64(npin) + Int64(s)) * Int64(16)) for s in range(npin)]
    return rvs, pvs


#: HCK2 GE: d below this takes the branch-free reciprocal (normal 1/d and 2/d, no slow path).
SIG_FAST_LIM = 8.507059173023462e37  # 2^126


@dsl_user_op
def rcp_nr(d: Float32, *, loc=None, ip=None) -> Float32:
    """rcp.rn.f32's fast path without its range branch: MUFU.RCP, e = 1 - d * r0, r0 + r0 * e (HCK2)."""
    return Float32(llvm.inline_asm(
        T.f32(), [d.ir_value(loc=loc, ip=ip)],
        "{\n.reg .f32 hk2r, hk2n, hk2e;\nrcp.approx.ftz.f32 hk2r, $1;\nneg.f32 hk2n, $1;\n"
        "fma.rn.f32 hk2e, hk2n, hk2r, 0f3F800000;\nfma.rn.f32 $0, hk2r, hk2e, hk2r;\n}\n",
        "=f,f", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


def fold_gate_d(npin, pvs):
    """d[b] = 1 + exp(-sum_s part[s, b] / 4), slots in order (the served arithmetic); gate[b] = 2 / d[b]."""
    tot = [Float32(0.0)] * HC
    for s in range(npin):
        for b in range(HC):
            tot[b] = TA._add(tot[b], pvs[s][b])
    return [TA._add(Float32(1.0), cute.math.exp(mul_rn(tot[b], Float32(-0.25)))) for b in range(HC)]


def fold_gate(npin, pvs):
    """gate[b] = 2 / (1 + exp(-sum_s part[s, b] / 4)) (the served arithmetic)."""
    return [div_rn(Float32(2.0), d) for d in fold_gate_d(npin, pvs)]


def fold_epilogue(npin, y8, row, col, w1, rvs, pvs, comb, yw, gate=None):
    """y8: this thread's 8 fp32 lanes of the bf16 block output; w1: 4 x 8 fp32 (1 + w). Stores combined and y_w;
    returns the 4 per-branch sums of c^2 over the warp (every lane holds them). gate: precomputed (HCK2 GE)."""
    if gate is None:
        gate = fold_gate(npin, pvs)
    sq = [Float32(0.0)] * HC
    for b in range(HC):
        off = ((Int64(row) * Int64(HC) + Int64(b)) * Int64(H) + Int64(col)) * Int64(2)
        cw, ww = [], []
        for j in range(4):
            r_lo, r_hi = TA._unpack_bf16x2(rvs[b][j])
            word = TA._pack_bf16x2(TA._fma(gate[b], y8[2 * j], r_lo), TA._fma(gate[b], y8[2 * j + 1], r_hi))
            c_lo, c_hi = TA._unpack_bf16x2(word)
            sq[b] = TA._fma(c_lo, c_lo, sq[b])
            sq[b] = TA._fma(c_hi, c_hi, sq[b])
            ww.append(TA._pack_bf16x2(mul_rn(c_lo, w1[b][2 * j]), mul_rn(c_hi, w1[b][2 * j + 1])))
            cw.append(word)
        TA._st_v4(comb + off, cw[0], cw[1], cw[2], cw[3])
        TA._st_v4(yw + off, ww[0], ww[1], ww[2], ww[3])
    for b in range(HC):
        for i in range(5):
            sq[b] = sq[b] + cute.arch.shuffle_sync_bfly(sq[b], offset=16 >> i)
    return sq


def load_w1(normw, col):
    """(1 + w[b, col..col+7]) as 4 x 8 fp32: a constant, read before the PDL wait."""
    w1 = []
    for b in range(HC):
        wv = TA._ld_v4(normw + (Int64(b) * Int64(H) + Int64(col)) * Int64(2))
        lanes = []
        for j in range(4):
            lo, hi = TA._unpack_bf16x2(wv[j])
            lanes += [TA._add(lo, Float32(1.0)), TA._add(hi, Float32(1.0))]
        w1.append(lanes)
    return w1


def _reduce_fold(k, local, bufs, slot, row, col, out):
    """TA._reduce_store_clean (rank-order fp32 sum, one rounding, store, self-clean) that also returns y as 8 fp32
    lanes. A plain function: its Python loops unroll at trace time (a loop in the kernel body becomes an scf.for)."""
    own = bufs[k.rank]
    peers = [p for p in range(k.world) if p != k.rank]
    addrs = [own + TA._offset(k, slot, p, row, col) for p in peers]
    got = (TA._poll3_lanes if k.pub else TA._poll3)(addrs[0], addrs[1], addrs[2])  # AR1 SR: 16-bit-lane writers
    words = {k.rank: list(local)}
    for i, p in enumerate(peers):
        words[p] = [got[4 * i + j] for j in range(4)]
    red = [Float32(0.0)] * 8
    for r in range(k.world):  # rank order 0..3, as the plain launch
        for j in range(4):
            v_lo, v_hi = TA._unpack_bf16x2(words[r][j])
            red[2 * j] = TA._add(red[2 * j], v_lo)
            red[2 * j + 1] = TA._add(red[2 * j + 1], v_hi)
    o = [TA._pack_bf16x2(red[2 * j], red[2 * j + 1]) for j in range(4)]
    TA._st_v4(out + Int64(row) * Int64(k.hidden * 2) + Int64(col) * Int64(2), o[0], o[1], o[2], o[3])
    s = Int32(TA._SENTINEL_WORD)
    for a in addrs:  # self-clean, as the plain launch
        TA._st_v4_volatile(a, s, s, s, s)
    y8 = []
    for j in range(4):
        lo, hi = TA._unpack_bf16x2(o[j])
        y8 += [lo, hi]
    return y8


def _store_ss(ss, row, slot_ss, sq):
    st_v4_f32(ss + ((Int64(row) * Int64(NPP) + Int64(slot_ss)) * Int64(HC)) * Int64(4), sq[0], sq[1], sq[2], sq[3])


# ------------------------------------------------------------------ the TP sum (attention / GDN out-projection) ---
class _TpSumFold(TA._Kernel):
    """build_tp_sum's plain launch (same slots, transport and rank-order fp32 sum, one rounding) + the fold."""

    def __init__(self, rank: int, npin: int, pub: bool = False, ge: bool = False):
        # pub (AR1 SR): the split-K GEMM epilogue already published this rank's partial; reduce-only
        # ge: HCK2 branch-free gate after the poll (see the module docstring)
        super().__init__(rank, TA.TP_SUM_CHUNK, True, True, False, True, TA.TP_SUM_MAX_ROWS, pub)
        self.npin = npin
        self.ge = ge
        self.warps = self.threads // 32
        assert (self.hidden // self.chunk) * self.warps == NPP and self.hidden == H

    @cute.jit
    def __call__(self, x: Int64, x_row_bytes: Int64, out: Int64, b0: Int64, b1: Int64, b2: Int64, b3: Int64,
                 slot: Int32, res: Int64, part: Int64, normw: Int64, comb: Int64, yw: Int64, ss: Int64,
                 state: cute.Tensor, num_rows: Int32, stream: CUstream):
        self.kernel(x, x_row_bytes, out, b0, b1, b2, b3, slot, res, part, normw, comb, yw, ss, state,
                    num_rows).launch(grid=[self.hidden // self.chunk, num_rows, 1], block=[self.threads, 1, 1],
                                     stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, x: Int64, x_row_bytes: Int64, out: Int64, b0: Int64, b1: Int64, b2: Int64, b3: Int64,
               slot: Int32, res: Int64, part: Int64, normw: Int64, comb: Int64, yw: Int64, ss: Int64,
               state_tensor: cute.Tensor, num_rows: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        col = (cta * Int32(self.threads) + tidx) * Int32(8)
        w1 = load_w1(normw, col)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        bufs = [b0, b1, b2, b3]
        rvs, pvs = fold_loads(self.npin, row, col, res, part)
        local = TA._plain_partial(self, x, x_row_bytes, row, col)
        if cutlass.const_expr(not self.pub):
            TA._publish(self, local, bufs, slot, row, col)
        y8 = _reduce_fold(self, local, bufs, slot, row, col, out)
        gate = None
        if cutlass.const_expr(self.ge):
            gd = fold_gate_d(self.npin, pvs)
            g0 = mul_rn(Float32(2.0), rcp_nr(gd[0]))
            g1 = mul_rn(Float32(2.0), rcp_nr(gd[1]))
            g2 = mul_rn(Float32(2.0), rcp_nr(gd[2]))
            g3 = mul_rn(Float32(2.0), rcp_nr(gd[3]))
            nbad = (Int32(cutlass.select_(gd[0] < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(gd[1] < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(gd[2] < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(gd[3] < SIG_FAST_LIM, Int32(0), Int32(1))))
            if nbad != Int32(0):
                g0 = div_rn(Float32(2.0), gd[0])
                g1 = div_rn(Float32(2.0), gd[1])
                g2 = div_rn(Float32(2.0), gd[2])
                g3 = div_rn(Float32(2.0), gd[3])
            gate = [g0, g1, g2, g3]
        sq = fold_epilogue(self.npin, y8, row, col, w1, rvs, pvs, comb, yw, gate)
        if tidx % Int32(32) == Int32(0):
            slot_ss = cta * Int32(self.warps) + tidx // Int32(32)
            _store_ss(ss, row, slot_ss, sq)


_TP_FOLD: dict = {}


def ge_variants():
    """HCK2 GE variants to compile outside capture: both when SGLANG_Q38_HC_GE is set or A/B'd in q38_ab arms."""
    k = "SGLANG_Q38_HC_GE"
    return (False, True) if k in os.environ or k in os.environ.get("SGLANG_Q38_AB_ARMS", "") else (False,)


def _tp_fold_fn(rank: int, npin: int, pub: bool = False, ge: bool = False):
    key = (int(rank), int(npin), bool(pub), bool(ge))
    fn = _TP_FOLD.get(key)
    if fn is None:
        from cutlass.cute import runtime as cr

        z64, z32 = Int64(0), Int32(0)
        st = cr.make_fake_compact_tensor(Int32, (4,), stride_order=(0,), assumed_align=16)
        fn = cute.compile(_TpSumFold(rank, npin, pub, ge), z64, z64, z64, z64, z64, z64, z64, z32, z64, z64, z64, z64, z64, z64,
                          st, z32, cr.make_fake_stream(), options="--enable-tvm-ffi")
        _TP_FOLD[key] = fn
    return fn


def tp_sum_fold(op, x, slot, res, part, normw, pub=False):
    """op: build_tp_sum's TepTpSum. Returns (y, combined, yw, ss). pub (AR1 SR): x is already in the peers' slot."""
    rows = x.shape[0]
    assert op.takes(x) and 0 <= slot < TA.SLOTS and op.early and op.use_pdl
    y = torch.empty((rows, H), dtype=torch.bfloat16, device=x.device)
    comb = torch.empty((rows, HC * H), dtype=torch.bfloat16, device=x.device)
    yw = torch.empty_like(comb)
    ss = torch.empty((rows, NPP * HC), dtype=torch.float32, device=x.device)
    _tp_fold_fn(op.rank, part.shape[1] // HC, pub, os.environ.get("SGLANG_Q38_HC_GE", "0") == "1")(
        x.data_ptr(), x.stride(0) * 2, y.data_ptr(), op.peers[0], op.peers[1], op.peers[2], op.peers[3], int(slot),
        res.data_ptr(), part.data_ptr(), normw.data_ptr(), comb.data_ptr(), yw.data_ptr(), ss.data_ptr(), op.state,
        int(rows), TA._stream())
    return y, comb, yw, ss


# ------------------------------------ DRAFTS1: y_w / ss of a read with no folded write-back before it (MTP entry) ---
class _YwSs:
    """fold_epilogue's y_w and ss on streams c as given (no write-back): the read then runs down' / up' instead of the
    grouped norm and the side-stream gate. Same grid, columns and ss slots as the TP-sum fold."""

    threads, chunk = 64, 512

    @cute.jit
    def __call__(self, c: Int64, normw: Int64, yw: Int64, ss: Int64, num_rows: Int32, stream: CUstream):
        self.kernel(c, normw, yw, ss).launch(grid=[H // self.chunk, num_rows, 1], block=[self.threads, 1, 1],
                                             stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, c: Int64, normw: Int64, yw: Int64, ss: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        col = (cta * Int32(self.threads) + tidx) * Int32(8)
        w1 = load_w1(normw, col)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        sq = _yw_ss_body(c, yw, row, col, w1)
        if tidx % Int32(32) == Int32(0):
            _store_ss(ss, row, cta * Int32(self.threads // 32) + tidx // Int32(32), sq)


def _yw_ss_body(c, yw, row, col, w1):
    """A plain function (its loops unroll at trace time): the 4 branch loads in one batch, y_w stores, warp ss."""
    offs = [((Int64(row) * Int64(HC) + Int64(b)) * Int64(H) + Int64(col)) * Int64(2) for b in range(HC)]
    cvs = [TA._ld_v4(c + offs[b]) for b in range(HC)]
    sq = [Float32(0.0)] * HC
    for b in range(HC):
        ww = []
        for j in range(4):
            c_lo, c_hi = TA._unpack_bf16x2(cvs[b][j])
            sq[b] = TA._fma(c_lo, c_lo, sq[b])
            sq[b] = TA._fma(c_hi, c_hi, sq[b])
            ww.append(TA._pack_bf16x2(mul_rn(c_lo, w1[b][2 * j]), mul_rn(c_hi, w1[b][2 * j + 1])))
        TA._st_v4(yw + offs[b], ww[0], ww[1], ww[2], ww[3])
    for b in range(HC):
        for i in range(5):
            sq[b] = sq[b] + cute.arch.shuffle_sync_bfly(sq[b], offset=16 >> i)
    return sq


_YW: list = []


def yw_ss(c, normw):
    """c: [rows, 4 * H] bf16 streams; normw: the read's hc_norm weight [4 * H]. Returns (y_w, ss)."""
    rows = c.shape[0]
    assert c.dtype == torch.bfloat16 and c.is_contiguous() and tuple(c.shape) == (rows, HC * H) and normw.numel() == HC * H
    if not _YW:
        from cutlass.cute import runtime as cr

        z64, z32 = Int64(0), Int32(0)
        _YW.append(cute.compile(_YwSs(), z64, z64, z64, z64, z32, cr.make_fake_stream(), options="--enable-tvm-ffi"))
    yw = torch.empty_like(c)
    ss = torch.empty((rows, NPP * HC), dtype=torch.float32, device=c.device)
    _YW[0](c.data_ptr(), normw.data_ptr(), yw.data_ptr(), ss.data_ptr(), int(rows), TA._stream())
    return yw, ss


# ------------------------------------------------- the MoE finalize + shared gate + TP4 push all-reduce (CUDA JIT) ---
_CUDA = r"""
namespace sglang {

struct HcpfFold {
  const bf16_t* residual;     // [T, 4 * 2560] the streams the write-back adds to
  const float* part;          // [T, kNpin, 4] gate partials of the read this write-back closes
  const bf16_t* norm_weight;  // [4 * 2560] the next read's hc_norm
  bf16_t* combined;           // [T, 4 * 2560]
  bf16_t* yw;                 // [T, 4 * 2560] bf16(combined * (1 + w))
  float* ss;                  // [T, kNpp, 4] per-warp sums of combined^2
};

template <uint32_t kWorldSize, typename WeightT>
struct HcpfParams {
  MoeFinalizeAllReduceParams<kWorldSize, WeightT> base;
  HcpfFold hc;
};

// moe_finalize_all_reduce_kernel's kHasShared + kGatedShared, !kNorm, one-shot, kVecs 1 path, with the HC write-back
// as its epilogue. The fold's loads issue right after the PDL wait; the dependents are released after the finalize.
template <
    uint32_t kWorldSize,
    uint32_t kHiddenDim,
    uint32_t kTopK,
    uint32_t kClusterSize,
    bool kUsePDL,
    typename WeightT,
    uint32_t kNpin,
    bool kGateEarly>
__global__ __launch_bounds__(RowClusterTrait<kHiddenDim, kClusterSize>::kBlockSize)
    __cluster_dims__(1, kClusterSize, 1) void hcpf_finalize_kernel(
        const __grid_constant__ HcpfParams<kWorldSize, WeightT> p) {
  using namespace device;
  using Tr = RowClusterTrait<kHiddenDim, kClusterSize>;
  constexpr uint32_t kRowVecs = Tr::kRowVecs;
  constexpr uint32_t kBlockSize = Tr::kBlockSize;
  constexpr uint32_t kNumWarps = Tr::kNumWarps;
  constexpr uint32_t kHc = 4;
  constexpr uint32_t kNpp = kClusterSize * kNumWarps;
  const auto& params = p.base;
  const auto tx = threadIdx.x;
  const auto row_idx = blockIdx.x;
  const auto cluster_rank = blockIdx.y;
  const auto hvec = cluster_rank * kBlockSize + tx;

  // A constant: (1 + w) of the next read's norm, read before the wait.
  float w1[kHc][8];
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) {
    StageVec w;
    w.load(p.hc.norm_weight + b * kHiddenDim, hvec);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto [lo, hi] = cast<fp32x2_t>(w[j]);
      w1[b][2 * j] = 1.0f + lo;
      w1[b][2 * j + 1] = 1.0f + hi;
    }
  }

  PDLWaitPrimary<kUsePDL>();

  if (row_idx == params.num_tokens) {
    if (cluster_rank == 0) {
      const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
      __syncthreads();
      epoch.unsafe_flip_range(row_idx, params.num_push_counters);
    }
    return PDLTriggerSecondary<kUsePDL>();
  }

  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
  const auto r = params.rank;
  void* push_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
  }
  const uint32_t vid = row_idx * kRowVecs + hvec;

  // The write-back's loads: in flight under the finalize gathers and the exchange.
  StageVec res[kHc];
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) {
    res[b].load(p.hc.residual + (static_cast<int64_t>(row_idx) * kHc + b) * kHiddenDim, hvec);
  }
  fp32x4_t pin[kNpin];
#pragma unroll
  for (uint32_t s = 0; s < kNpin; ++s) {
    pin[s] = reinterpret_cast<const fp32x4_t*>(p.hc.part)[row_idx * kNpin + s];
  }

  StageVec staged = finalize_vec<kHiddenDim, kTopK, true, kUsePDL, kWorldSize, WeightT, true>(params, row_idx, hvec);
  // Early trigger: the down' prologue streams its weights under the exchange (its wait still covers this grid).
  PDLTriggerSecondary<kUsePDL>();
  Lamport::clear_pos_zero(staged.data());
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    ptx::st_relaxed_16B(staged, push_ptrs[i], vid);
  }
  barrier_cluster_arrive_relaxed();

  // HCK2 GE: the gate (the served arithmetic) while the peers' partials are in flight; the empty volatile asm keeps
  // it ahead of the poll.
  float gate_e[kHc];
  if constexpr (kGateEarly) {
    float tot[kHc];
#pragma unroll
    for (uint32_t b = 0; b < kHc; ++b) tot[b] = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < kNpin; ++s) {
      tot[0] += pin[s].x;
      tot[1] += pin[s].y;
      tot[2] += pin[s].z;
      tot[3] += pin[s].w;
    }
#pragma unroll
    for (uint32_t b = 0; b < kHc; ++b) {
      gate_e[b] = 2.0f / (1.0f + math::exp(-tot[b] / kHc));
      asm volatile("" : "+f"(gate_e[b]));
    }
  }

  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }
  StageVec vec[kWorldSize];
  do {
    bool has_zero = false;
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], vid);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) has_zero |= Lamport::has_pos_zero(vec[i].data());
    if (!has_zero) break;
  } while (true);
  StageVec red = reduce_vec(vec);
  ptx::st_global_16B(red, params.out, vid);

  // The served hc_combine_norm_gate's gate and combine arithmetic (bitwise), then y_w and the sums of squares.
  float total[kHc];
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) total[b] = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kNpin; ++s) {
    total[0] += pin[s].x;
    total[1] += pin[s].y;
    total[2] += pin[s].z;
    total[3] += pin[s].w;
  }
  float sq[kHc];
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) {
    const float gate = kGateEarly ? gate_e[b] : 2.0f / (1.0f + math::exp(-total[b] / kHc));
    StageVec comb, ywv;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto [rx, ry] = cast<fp32x2_t>(res[b][j]);
      const auto [yx, yy] = cast<fp32x2_t>(red[j]);
      comb[j] = cast<bf16x2_t>(fp32x2_t{rx + gate * yx, ry + gate * yy});
      const auto [cx, cy] = cast<fp32x2_t>(comb[j]);
      acc = fmaf(cx, cx, acc);
      acc = fmaf(cy, cy, acc);
      ywv[j] = cast<bf16x2_t>(fp32x2_t{__fmul_rn(cx, w1[b][2 * j]), __fmul_rn(cy, w1[b][2 * j + 1])});
    }
    comb.store(p.hc.combined + (static_cast<int64_t>(row_idx) * kHc + b) * kHiddenDim, hvec);
    ywv.store(p.hc.yw + (static_cast<int64_t>(row_idx) * kHc + b) * kHiddenDim, hvec);
    sq[b] = warp::reduce_sum(acc);
  }
  if (tx % kWarpThreads == 0) {
    reinterpret_cast<fp32x4_t*>(p.hc.ss)[row_idx * kNpp + cluster_rank * kNumWarps + tx / kWarpThreads] =
        fp32x4_t{sq[0], sq[1], sq[2], sq[3]};
  }
  barrier_cluster_wait();

  StageVec zero_vec;
  Lamport::fill_pos_zero(zero_vec.data());
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) ptx::st_global_16B(zero_vec, poll_ptrs[i], vid);
  if (cluster_rank == 0) epoch.flip();
}

template <
    uint32_t kWorldSize,
    uint32_t kHiddenDim,
    uint32_t kTopK,
    uint32_t kClusterSize,
    bool kUsePDL,
    typename WeightT,
    uint32_t kNpin,
    bool kGateEarly>
struct HcpfFinalize {
  using TensorView = tvm::ffi::TensorView;
  using Params = MoeFinalizeAllReduceParams<kWorldSize, WeightT>;
  using Trait = RowClusterTrait<kHiddenDim, kClusterSize>;
  static constexpr uint32_t kNpp = kClusterSize * Trait::kNumWarps;

  static void
  run(CommunicatorRef ref,
      TensorView out,
      TensorView gemm2_out,
      TensorView permuted_idx,
      TensorView expert_weights,
      TensorView shared_output,
      TensorView shared_gate,
      TensorView residual,
      TensorView part,
      TensorView norm_weight,
      TensorView combined,
      TensorView yw,
      TensorView ss) {
    using namespace host;
    const auto& comm = *ref.get();
    const auto& push = comm.get_push_obj();
    CHECK_HOST(push.world_size == kWorldSize) << "communicator holds " << push.world_size << " ranks";
    auto T = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_permuted_rows"};
    auto TK = SymbolicSize{"num_expanded"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHiddenDim}).with_strides({kHiddenDim, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(out).verify(shared_output);
    TensorMatcher({P, kHiddenDim}).with_strides({kHiddenDim, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(gemm2_out);
    TensorMatcher({T, kTopK}).with_strides({kTopK, 1}).with_dtype<WeightT>().template with_device<kDLCUDA>(device)
        .verify(expert_weights);
    TK.set_value(T.unwrap() * kTopK);
    TensorMatcher({TK}).with_strides({1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(permuted_idx);
    TensorMatcher({T}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(shared_gate);
    TensorMatcher({T, 4 * kHiddenDim}).with_strides({4 * kHiddenDim, 1}).with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device).verify(residual).verify(combined).verify(yw);
    TensorMatcher({T, kNpin * 4}).with_strides({kNpin * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
        .verify(part);
    TensorMatcher({T, kNpp * 4}).with_strides({kNpp * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
        .verify(ss);
    TensorMatcher({4 * kHiddenDim}).with_strides({1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(norm_weight);
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens > 0);
    const int64_t nbytes = num_tokens * int64_t(kHiddenDim) * sizeof(bf16_t);
    CHECK_HOST(nbytes <= push.slot_bytes) << "push slot too small";
    CHECK_HOST(num_tokens <= push.num_blocks) << "too many rows for the push counters";
    const uint32_t num_clusters = num_tokens + (num_tokens < push.num_blocks ? 1 : 0);
    const HcpfParams<kWorldSize, WeightT> p{
        Params{
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .gemm2 = static_cast<const bf16_t*>(gemm2_out.data_ptr()),
        .idx = static_cast<const int32_t*>(permuted_idx.data_ptr()),
        .weights = static_cast<const WeightT*>(expert_weights.data_ptr()),
        .shared = static_cast<const bf16_t*>(shared_output.data_ptr()),
        .shared_gate = static_cast<const float*>(shared_gate.data_ptr()),
        .norm_weight = nullptr,
        .norm_eps = 0.0f,
        .prefetch_metadata = false,
        .rank = push.rank,
        .num_tokens = num_tokens,
        .num_push_counters = push.num_blocks,
            .ws = push.get_workspace<kWorldSize>(nbytes),
        },
        HcpfFold{
            static_cast<const bf16_t*>(residual.data_ptr()),
            static_cast<const float*>(part.data_ptr()),
            static_cast<const bf16_t*>(norm_weight.data_ptr()),
            static_cast<bf16_t*>(combined.data_ptr()),
            static_cast<bf16_t*>(yw.data_ptr()),
            static_cast<float*>(ss.data_ptr()),
        }};
    LaunchKernel(dim3(num_clusters, kClusterSize), Trait::kBlockSize, out.device())
        .enable_pdl(kUsePDL)(hcpf_finalize_kernel<kWorldSize, kHiddenDim, kTopK, kClusterSize, kUsePDL, WeightT, kNpin, kGateEarly>, p);
  }
};

}  // namespace sglang
"""


def _finalize_source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    hdr = KERNEL_PATH / "csrc" / "distributed" / "all_reduce_fusion.cuh"
    data = (f'#include "{hdr}"\n' + _CUDA).encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"hcpf_finalize-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


_FIN: dict = {}


def _finalize_module(world: int, top_k: int, wdtype: torch.dtype, npin: int = NPIN, ge: bool = False):
    key = (world, top_k, wdtype, npin, ge)
    mod = _FIN.get(key)
    if mod is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
        from sglang.kernels.ops.communication.all_reduce_fusion import default_cluster_size

        cluster = default_cluster_size(H)
        assert cluster * 2 == NPP, cluster  # 64-thread blocks: 2 warps a block
        args = make_cpp_args(world, H, top_k, cluster, is_arch_support_pdl(), wdtype, npin, ge)
        mod = load_jit("hcpf_finalize", *args, cuda_files=[_finalize_source_path()],
                       cuda_wrappers=[("run", f"HcpfFinalize<{args}>::run")])
        _FIN[key] = mod
    return mod


def finalize_fold(gemm2_out, idx, weights, shared, gate, comm, res, part, normw):
    """moe_finalize_shared_gate_all_reduce + the fold. Returns (y, combined, yw, ss)."""
    rows = shared.shape[0]
    y = torch.empty_like(shared)
    comb = torch.empty((rows, HC * H), dtype=torch.bfloat16, device=shared.device)
    yw = torch.empty_like(comb)
    ss = torch.empty((rows, NPP * HC), dtype=torch.float32, device=shared.device)
    _finalize_module(comm.world_size, weights.shape[1], weights.dtype, part.shape[1] // HC,
                     os.environ.get("SGLANG_Q38_HC_GE", "0") == "1").run(
        comm, y, gemm2_out, idx, weights, shared, gate, res, part, normw, comb, yw, ss)
    return y, comb, yw, ss


def q38_preflight():
    """ovlpre hook (DRAFTS1): compile yw_ss; y_w bitwise and ss against torch on two rows."""
    c = torch.randn(2, HC * H, device="cuda").to(torch.bfloat16)
    w = (torch.randn(HC * H, device="cuda") * 0.1).to(torch.bfloat16)
    yw, ss = yw_ss(c, w)
    assert torch.equal(yw, (c.float() * (w.float() + 1.0)).to(torch.bfloat16)), "yw_ss: y_w not bitwise"
    ref = c.float().view(2, HC, H).pow(2).sum(-1)
    assert torch.allclose(ss.view(2, NPP, HC).sum(1), ref, rtol=1e-4), "yw_ss: ss"
