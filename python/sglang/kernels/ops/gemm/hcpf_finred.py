"""MOEC8 F form at the TEP4 decode MoE finalize sites (SGLANG_Q38_FIN_F): the FC engine's FC2 epilogue publishes every
routed expert row, and its shared down every shared-partial row, straight into a symmetric ring; the finalize is
reduce-only ("finred").

Ring (per rank, symmetric over the 4-rank group, filled with bf16 -0.0 = not ready):
    [SLOTS][NSRC = 10 top-k slots, then the shared partial of ranks 0..3][MAXR rows][2560] bf16.
A writer stores 16-bit lanes (a -0.0 value is written as +0.0) into the same place of all four ranks' rings. The
slot is the MoE layer index mod SLOTS (host-chosen, baked into the graph). Between two MoE sites every rank passes an
attention TP sum, so a rank is never a site ahead of a peer's read: SLOTS = 3 is ample.

finred, per (row, 8 columns), after the PDL wait: poll the 14 vectors, then rebuild each rank's partial exactly as the
served hcpf_finalize_kernel's finalize_vec + push does on that rank
    P_r = bf16(fma(gate, sh_r, bf16(sum over k in 0..9 with tids[k] >> 7 == r, in k order, of w_k * row_k)))
(fp32 FMA with bf16 operands; then Lamport::clear_pos_zero, as the push), sum P_0..P_3 in rank order (reduce_vec),
store y, then the served fold (gate, combined, y_w, sums of squares). Bitwise the served kernel (a row's top-k never
names an expert twice; owner = expert id >> 7 is the rank whose e2p is >= 0 there). It cleans the 14 vectors after use.
Every spin is bounded (trap after ~2 s).

pubstand (rig only): a 212-CTA producer stand-in that triggers its dependents at entry, waits, spins busy_ns, then
writes staged rows either to local tensors (served arm: g2 at e2p positions, sh) or into the four rings (F arm).
"""
from __future__ import annotations

import hashlib
import os

import torch

H = 2560
HC = 4
TOPK = 10
WORLD = 4
NSRC = TOPK + WORLD
MAXR = 8
SLOTS = 3
NPP = 10
NEG0 = -32768  # bf16 -0.0 as int16

_CUDA = r"""
namespace sglang {

struct FinRedFold {
  const bf16_t* residual;     // [T, 4 * 2560]
  const float* part;          // [T, kNpin, 4]
  const bf16_t* norm_weight;  // [4 * 2560]
  bf16_t* combined;           // [T, 4 * 2560]
  bf16_t* yw;                 // [T, 4 * 2560]
  float* ss;                  // [T, 10, 4]
};

struct FinRedParams {
  bf16_t* out;              // [T, 2560]
  const bf16_t* ring;       // this rank's ring [SLOTS, 14, MAXR, 2560]
  const int32_t* tids;      // [T, 10] global expert ids
  const bf16_t* weights;    // [T, 10]
  const float* shared_gate; // [T]
  uint32_t slot;
  uint32_t num_tokens;
  FinRedFold hc;
};

SGL_DEVICE uint64_t fr_gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

SGL_DEVICE uint4 fr_ld_volatile(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void fr_st_volatile(void* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// 1 when any 16-bit lane of the 4 words is bf16 -0.0 (not yet written)
SGL_DEVICE uint32_t fr_has_marker(uint4 v) {
  constexpr uint32_t kMk = 0x80008000u;
  return __vcmpeq2(v.x, kMk) | __vcmpeq2(v.y, kMk) | __vcmpeq2(v.z, kMk) | __vcmpeq2(v.w, kMk);
}

template <uint32_t kHiddenDim, uint32_t kTopK, uint32_t kNpin, bool kUsePDL, uint32_t kMaxRows, bool kGateEarly,
          bool kWait, uint32_t kSleepNs, bool kProbe4, bool kTrigLate>
__global__ __launch_bounds__(64) void hcpf_finred_kernel(const __grid_constant__ FinRedParams p) {
  using namespace device;
  constexpr uint32_t kHc = 4;
  constexpr uint32_t kWorld = 4;
  constexpr uint32_t kSrc = kTopK + kWorld;
  constexpr uint32_t kS0 = kProbe4 ? kTopK : 0;  // kProbe4 (rig only): poll / clean the 4 shared sources, no combine
  constexpr uint32_t kBlock = 64;
  constexpr uint32_t kNumWarps = 2;
  constexpr uint32_t kNpp = 5 * kNumWarps;
  static_assert(kHiddenDim == 2560, "5 blocks of 64 threads x 8 columns");
  const auto tx = threadIdx.x;
  const auto row = blockIdx.x;
  const auto crank = blockIdx.y;
  const auto hvec = crank * kBlock + tx;

  StageVec w1v[kHc];  // norm weights stay bf16 until the fold (registers during the poll)
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) w1v[b].load(p.hc.norm_weight + b * kHiddenDim, hvec);

  // Early trigger: the down' prologue streams its weights under the poll (its own wait still covers this grid).
  if constexpr (!kTrigLate) PDLTriggerSecondary<kUsePDL>();
  // Everything read before the PDL wait was written before this grid could launch: R, the gate partials and the
  // front's ids / weights precede the FC engine's own wait (it triggers after it), the shared gate joins by a full
  // graph edge. The ring is self-validating (marker lanes). Nothing global but the own ring is written before the wait.
  StageVec res[kHc];
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) {
    res[b].load(p.hc.residual + (static_cast<int64_t>(row) * kHc + b) * kHiddenDim, hvec);
  }
  fp32x4_t pin[kNpin];
#pragma unroll
  for (uint32_t s = 0; s < kNpin; ++s) {
    pin[s] = reinterpret_cast<const fp32x4_t*>(p.hc.part)[row * kNpin + s];
  }
  int32_t own[kTopK];
  bf16_t wk[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    own[k] = p.tids[row * kTopK + k] >> 7;
    wk[k] = p.weights[row * kTopK + k];
  }
  const float sgate = p.shared_gate[row];

  // The gate (served arithmetic, slot sum in order, exp, div) before the poll: the part loads die here and the
  // exp / div run under the wait. kGateEarly only selects the served variant this matches; both are this expression.
  float gate_e[kHc];
  {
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

  const bf16_t* base = p.ring + (static_cast<int64_t>(p.slot) * kSrc * kMaxRows + row) * kHiddenDim + hvec * 8;
  constexpr int64_t kSrcStride = static_cast<int64_t>(kMaxRows) * kHiddenDim;
  uint4 v[kSrc];
  const uint64_t t0 = fr_gtimer();
  uint32_t spins = 0;
  while (true) {
    uint32_t bad = 0;
#pragma unroll
    for (uint32_t s = kS0; s < kSrc; ++s) v[s] = fr_ld_volatile(base + s * kSrcStride);
#pragma unroll
    for (uint32_t s = kS0; s < kSrc; ++s) bad |= fr_has_marker(v[s]);
    if (!bad) break;
    if constexpr (kSleepNs > 0) __nanosleep(kSleepNs);
    if ((++spins & 255u) == 0 && fr_gtimer() - t0 > 2000000000ull) __trap();
  }

  // Each rank's partial as that rank's finalize_vec builds it: its experts' rows in slot order (FMA with bf16
  // operands), bf16, then the gated shared partial. Rank-outer so one accumulator set stays in registers (a
  // rank-indexed accumulator array went to the stack); the owner test is block-uniform.
  StageVec part_r[kWorld];
#pragma unroll
  for (uint32_t r = 0; r < kWorld && kProbe4; ++r) {
    part_r[r] = *reinterpret_cast<const StageVec*>(&v[kTopK + r]);
    Lamport::clear_pos_zero(part_r[r].data());
  }
#pragma unroll
  for (uint32_t r = 0; r < kWorld && !kProbe4; ++r) {
    fp32x2_t acc[4];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[j] = fp32x2_t{0.0f, 0.0f};
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (own[k] == static_cast<int32_t>(r)) {
        const auto in = *reinterpret_cast<const StageVec*>(&v[k]);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          acc[j].x = math::fma_f32_bf16(in[j].x, wk[k], acc[j].x);
          acc[j].y = math::fma_f32_bf16(in[j].y, wk[k], acc[j].y);
        }
      }
    }
    const auto sh_in = *reinterpret_cast<const StageVec*>(&v[kTopK + r]);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto routed = cast<fp32x2_t>(cast<bf16x2_t>(acc[j]));
      const auto sh = cast<fp32x2_t>(sh_in[j]);
      part_r[r][j] = cast<bf16x2_t>(fp32x2_t{fmaf(sgate, sh.x, routed.x), fmaf(sgate, sh.y, routed.y)});
    }
    Lamport::clear_pos_zero(part_r[r].data());  // as the push: every rank's partial goes out remapped
  }
  StageVec red = reduce_vec(part_r);

  StageVec comb[kHc], ywv[kHc];
  float sq[kHc];
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) {
    const float gate = gate_e[b];
    float a2 = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto [rx, ry] = cast<fp32x2_t>(res[b][j]);
      const auto [yx, yy] = cast<fp32x2_t>(red[j]);
      comb[b][j] = cast<bf16x2_t>(fp32x2_t{rx + gate * yx, ry + gate * yy});
      const auto [cx, cy] = cast<fp32x2_t>(comb[b][j]);
      a2 = fmaf(cx, cx, a2);
      a2 = fmaf(cy, cy, a2);
      const auto [wlo, whi] = cast<fp32x2_t>(w1v[b][j]);
      ywv[b][j] = cast<bf16x2_t>(fp32x2_t{__fmul_rn(cx, 1.0f + wlo), __fmul_rn(cy, 1.0f + whi)});
    }
    sq[b] = warp::reduce_sum(a2);
  }

  // The predecessor (the FC engine) may still be running: its buffers may alias ours until it completes.
  if constexpr (kWait) PDLWaitPrimary<kUsePDL>();  // kWait = false: rig probe only (no aliasing there)
  if constexpr (kTrigLate) PDLTriggerSecondary<kUsePDL>();  // rig probe
  red.store(p.out + static_cast<int64_t>(row) * kHiddenDim, hvec);
#pragma unroll
  for (uint32_t b = 0; b < kHc; ++b) {
    comb[b].store(p.hc.combined + (static_cast<int64_t>(row) * kHc + b) * kHiddenDim, hvec);
    ywv[b].store(p.hc.yw + (static_cast<int64_t>(row) * kHc + b) * kHiddenDim, hvec);
  }
  if (tx % kWarpThreads == 0) {
    reinterpret_cast<fp32x4_t*>(p.hc.ss)[row * kNpp + crank * kNumWarps + tx / kWarpThreads] =
        fp32x4_t{sq[0], sq[1], sq[2], sq[3]};
  }
  // this thread is the one reader of its 14 vectors: back to the marker
  const uint4 mk = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
#pragma unroll
  for (uint32_t s = kS0; s < kSrc; ++s) fr_st_volatile(const_cast<bf16_t*>(base + s * kSrcStride), mk);
}

template <uint32_t kNpin, bool kUsePDL, bool kGateEarly, bool kWait, uint32_t kSleepNs, bool kProbe4,
          bool kTrigLate>
struct HcpfFinRed {
  using TensorView = tvm::ffi::TensorView;
  static void run(TensorView out, TensorView ring, int64_t slot, TensorView tids, TensorView weights,
                  TensorView shared_gate, TensorView residual, TensorView part, TensorView norm_weight,
                  TensorView combined, TensorView yw, TensorView ss) {
    using namespace host;
    constexpr uint32_t H = 2560;
    auto T = SymbolicSize{"num_tokens"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({T, H}).with_strides({H, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
    TensorMatcher({T, 10}).with_strides({10, 1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(tids);
    TensorMatcher({T, 10}).with_strides({10, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(weights);
    TensorMatcher({T}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(shared_gate);
    TensorMatcher({T, 4 * H}).with_strides({4 * H, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(residual).verify(combined).verify(yw);
    TensorMatcher({T, kNpin * 4}).with_strides({kNpin * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
        .verify(part);
    TensorMatcher({T, 40}).with_strides({40, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(ss);
    TensorMatcher({4 * H}).with_strides({1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(norm_weight);
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens > 0 && num_tokens <= 8) << "finred: 1..8 rows";
    CHECK_HOST(slot >= 0 && slot < 3) << "finred: slot";
    const FinRedParams p{
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const bf16_t*>(ring.data_ptr()),
        static_cast<const int32_t*>(tids.data_ptr()),
        static_cast<const bf16_t*>(weights.data_ptr()),
        static_cast<const float*>(shared_gate.data_ptr()),
        static_cast<uint32_t>(slot),
        num_tokens,
        FinRedFold{
            static_cast<const bf16_t*>(residual.data_ptr()),
            static_cast<const float*>(part.data_ptr()),
            static_cast<const bf16_t*>(norm_weight.data_ptr()),
            static_cast<bf16_t*>(combined.data_ptr()),
            static_cast<bf16_t*>(yw.data_ptr()),
            static_cast<float*>(ss.data_ptr()),
        }};
    LaunchKernel(dim3(num_tokens, 5), 64, out.device())
        .enable_pdl(kUsePDL)(
            hcpf_finred_kernel<H, 10, kNpin, kUsePDL, 8, kGateEarly, kWait, kSleepNs, kProbe4, kTrigLate>, p);
  }
};

// ---------------------------------------------------------------- v2: one warp per rank, then one warp per branch
// Block (row, g) owns the 256 columns of the served kernel's (cluster rank g / 2, warp g % 2) slot; lane l has the
// 8 columns of hvec = 32 g + l. Warp w rebuilds rank w's partial from only the top-k slots that rank owns (a uniform
// branch, ~2.5 sources instead of 10), the 4 partials meet in smem, every warp sums them in rank order (reduce_vec),
// then warp w folds HC branch w (a fourth of the served fold per lane). Same arithmetic, same ss partition: bitwise.
template <uint32_t kHiddenDim, uint32_t kTopK, uint32_t kNpin, bool kUsePDL, uint32_t kMaxRows, bool kWait,
          bool kTrigLate>
__global__ __launch_bounds__(128) void hcpf_finred_w_kernel(const __grid_constant__ FinRedParams p) {
  using namespace device;
  constexpr uint32_t kHc = 4;
  constexpr uint32_t kWorld = 4;
  constexpr uint32_t kSrc = kTopK + kWorld;
  constexpr uint32_t kNpp = 10;
  static_assert(kHiddenDim == 2560, "10 groups of 32 lanes x 8 columns");
  __shared__ StageVec sp[kWorld][32];
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t w = threadIdx.x / 32;  // the rank of the combine, the HC branch of the fold
  const uint32_t row = blockIdx.x;
  const uint32_t g = blockIdx.y;
  const uint32_t hvec = g * 32 + lane;

  StageVec w1v;
  w1v.load(p.hc.norm_weight + w * kHiddenDim, hvec);
  if constexpr (!kTrigLate) PDLTriggerSecondary<kUsePDL>();  // the down' prologue streams its weights under the poll
  // Read before the PDL wait: written before this grid could launch (see hcpf_finred_kernel).
  StageVec res;
  res.load(p.hc.residual + (static_cast<int64_t>(row) * kHc + w) * kHiddenDim, hvec);
  float tot = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kNpin; ++s) tot += p.hc.part[(row * kNpin + s) * kHc + w];
  const float gate = 2.0f / (1.0f + math::exp(-tot / kHc));  // the served gate, slots in order
  // The front's ids / weights are this site's: written by its router CTA before the LL tile words the FC engine
  // acquires before triggering this grid. Loaded through L2 (.cg): an SM's L1 may hold the previous step's lines.
  uint32_t mine = 0;
  bf16_t wk[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    mine |= static_cast<uint32_t>((__ldcg(p.tids + row * kTopK + k) >> 7) == static_cast<int32_t>(w)) << k;
    wk[k] = __ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(p.weights) + row * kTopK + k));
  }
  const float sgate = p.shared_gate[row];

  const bf16_t* base = p.ring + (static_cast<int64_t>(p.slot) * kSrc * kMaxRows + row) * kHiddenDim + hvec * 8;
  constexpr int64_t kSrcStride = static_cast<int64_t>(kMaxRows) * kHiddenDim;
  uint4 v[kTopK];
  uint4 vs;
  const uint64_t t0 = fr_gtimer();
  uint32_t spins = 0;
  while (true) {
    uint32_t bad = 0;
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if ((mine >> k) & 1u) {
        v[k] = fr_ld_volatile(base + k * kSrcStride);
        bad |= fr_has_marker(v[k]);
      }
    }
    vs = fr_ld_volatile(base + (kTopK + w) * kSrcStride);
    bad |= fr_has_marker(vs);
    if (!bad) break;
    if ((++spins & 255u) == 0 && fr_gtimer() - t0 > 2000000000ull) __trap();
  }

  fp32x2_t acc[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) acc[j] = fp32x2_t{0.0f, 0.0f};
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    if ((mine >> k) & 1u) {
      const auto in = *reinterpret_cast<const StageVec*>(&v[k]);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        acc[j].x = math::fma_f32_bf16(in[j].x, wk[k], acc[j].x);
        acc[j].y = math::fma_f32_bf16(in[j].y, wk[k], acc[j].y);
      }
    }
  }
  StageVec pr;
  const auto sh_in = *reinterpret_cast<const StageVec*>(&vs);
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const auto routed = cast<fp32x2_t>(cast<bf16x2_t>(acc[j]));
    const auto sh = cast<fp32x2_t>(sh_in[j]);
    pr[j] = cast<bf16x2_t>(fp32x2_t{fmaf(sgate, sh.x, routed.x), fmaf(sgate, sh.y, routed.y)});
  }
  Lamport::clear_pos_zero(pr.data());  // as the served push
  sp[w][lane] = pr;
  __syncthreads();
  StageVec parts[kWorld];
#pragma unroll
  for (uint32_t r = 0; r < kWorld; ++r) parts[r] = sp[r][lane];
  StageVec red = reduce_vec(parts);

  StageVec comb, ywv;
  float a2 = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const auto [rx, ry] = cast<fp32x2_t>(res[j]);
    const auto [yx, yy] = cast<fp32x2_t>(red[j]);
    comb[j] = cast<bf16x2_t>(fp32x2_t{rx + gate * yx, ry + gate * yy});
    const auto [cx, cy] = cast<fp32x2_t>(comb[j]);
    a2 = fmaf(cx, cx, a2);
    a2 = fmaf(cy, cy, a2);
    const auto [wlo, whi] = cast<fp32x2_t>(w1v[j]);
    ywv[j] = cast<bf16x2_t>(fp32x2_t{__fmul_rn(cx, 1.0f + wlo), __fmul_rn(cy, 1.0f + whi)});
  }
  const float sq = warp::reduce_sum(a2);

  if constexpr (kWait) PDLWaitPrimary<kUsePDL>();  // the FC engine's buffers may alias ours until it completes
  if constexpr (kTrigLate) PDLTriggerSecondary<kUsePDL>();
  if (w == 0) red.store(p.out + static_cast<int64_t>(row) * kHiddenDim, hvec);
  comb.store(p.hc.combined + (static_cast<int64_t>(row) * kHc + w) * kHiddenDim, hvec);
  ywv.store(p.hc.yw + (static_cast<int64_t>(row) * kHc + w) * kHiddenDim, hvec);
  if (lane == 0) p.hc.ss[(row * kNpp + g) * kHc + w] = sq;
  const uint4 mk = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    if ((mine >> k) & 1u) fr_st_volatile(const_cast<bf16_t*>(base + k * kSrcStride), mk);
  }
  fr_st_volatile(const_cast<bf16_t*>(base + (kTopK + w) * kSrcStride), mk);
}

template <uint32_t kNpin, bool kUsePDL, bool kWait, bool kTrigLate>
struct HcpfFinRedW {
  using TensorView = tvm::ffi::TensorView;
  static void run(TensorView out, TensorView ring, int64_t slot, TensorView tids, TensorView weights,
                  TensorView shared_gate, TensorView residual, TensorView part, TensorView norm_weight,
                  TensorView combined, TensorView yw, TensorView ss) {
    using namespace host;
    constexpr uint32_t H = 2560;
    auto T = SymbolicSize{"num_tokens"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({T, H}).with_strides({H, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
    TensorMatcher({T, 10}).with_strides({10, 1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(tids);
    TensorMatcher({T, 10}).with_strides({10, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(weights);
    TensorMatcher({T}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(shared_gate);
    TensorMatcher({T, 4 * H}).with_strides({4 * H, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(residual).verify(combined).verify(yw);
    TensorMatcher({T, kNpin * 4}).with_strides({kNpin * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
        .verify(part);
    TensorMatcher({T, 40}).with_strides({40, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(ss);
    TensorMatcher({4 * H}).with_strides({1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(norm_weight);
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens > 0 && num_tokens <= 8) << "finred: 1..8 rows";
    CHECK_HOST(slot >= 0 && slot < 3) << "finred: slot";
    const FinRedParams p{
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const bf16_t*>(ring.data_ptr()),
        static_cast<const int32_t*>(tids.data_ptr()),
        static_cast<const bf16_t*>(weights.data_ptr()),
        static_cast<const float*>(shared_gate.data_ptr()),
        static_cast<uint32_t>(slot),
        num_tokens,
        FinRedFold{
            static_cast<const bf16_t*>(residual.data_ptr()),
            static_cast<const float*>(part.data_ptr()),
            static_cast<const bf16_t*>(norm_weight.data_ptr()),
            static_cast<bf16_t*>(combined.data_ptr()),
            static_cast<bf16_t*>(yw.data_ptr()),
            static_cast<float*>(ss.data_ptr()),
        }};
    LaunchKernel(dim3(num_tokens, 10), 128, out.device())
        .enable_pdl(kUsePDL)(hcpf_finred_w_kernel<H, 10, kNpin, kUsePDL, 8, kWait, kTrigLate>, p);
  }
};

// ---------------------------------------------------------------- rig only: the producer stand-in
struct PubStandParams {
  const bf16_t* stage;    // [n_items, 2560] rows to write
  const int64_t* dst;     // [n_items, 4] destination row addresses (0 = none)
  uint32_t n_items;
  uint32_t sanitize;      // 1: -0.0 lanes as +0.0, volatile stores (ring)
  uint64_t busy_ns;
};

__global__ __launch_bounds__(128) void finred_pubstand_kernel(const __grid_constant__ PubStandParams p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const uint64_t t0 = fr_gtimer();
  while (fr_gtimer() - t0 < p.busy_ns) {
  }
  const uint32_t nv = p.n_items * 320;
  for (uint32_t q = blockIdx.x * 128 + threadIdx.x; q < nv; q += gridDim.x * 128) {
    const uint32_t i = q / 320, c = q % 320;
    uint4 v = *reinterpret_cast<const uint4*>(p.stage + static_cast<int64_t>(i) * 2560 + c * 8);
    if (p.sanitize) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if ((w[j] & 0xFFFFu) == 0x8000u) w[j] &= 0xFFFF0000u;
        if ((w[j] >> 16) == 0x8000u) w[j] &= 0x0000FFFFu;
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
#pragma unroll
    for (uint32_t d = 0; d < 4; ++d) {
      const int64_t a = p.dst[i * 4 + d];
      if (a != 0) {
        if (p.sanitize) fr_st_volatile(reinterpret_cast<void*>(a + c * 16), v);
        else *reinterpret_cast<uint4*>(a + c * 16) = v;
      }
    }
  }
}

struct FinRedPubStand {
  using TensorView = tvm::ffi::TensorView;
  static void run(TensorView stage, TensorView dst, int64_t n_items, int64_t sanitize, int64_t busy_ns) {
    using namespace host;
    const PubStandParams p{static_cast<const bf16_t*>(stage.data_ptr()), static_cast<const int64_t*>(dst.data_ptr()),
                           static_cast<uint32_t>(n_items), static_cast<uint32_t>(sanitize),
                           static_cast<uint64_t>(busy_ns)};
    LaunchKernel(dim3(212), 128, stage.device()).enable_pdl(true)(finred_pubstand_kernel, p);
  }
};

}  // namespace sglang
"""


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    hdr = KERNEL_PATH / "csrc" / "distributed" / "all_reduce_fusion.cuh"
    data = (f'#include "{hdr}"\n' + _CUDA).encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"hcpf_finred-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


_MOD: dict = {}


def _module(npin: int, ge: bool, wait: bool = True, sleep_ns: int = 0, probe4: bool = False, trig_late: bool = False):
    key = (npin, ge, wait, sleep_ns, probe4, trig_late)
    mod = _MOD.get(key)
    if mod is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

        args = make_cpp_args(npin, is_arch_support_pdl(), ge, wait, sleep_ns, probe4, trig_late)
        mod = load_jit("hcpf_finred", *args, cuda_files=[_source_path()],
                       cuda_wrappers=[("run", f"HcpfFinRed<{args}>::run")])
        _MOD[key] = mod
    return mod


def _module_w(npin: int, wait: bool = True, trig_late: bool = False):
    key = ("w", npin, wait, trig_late)
    mod = _MOD.get(key)
    if mod is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

        args = make_cpp_args(npin, is_arch_support_pdl(), wait, trig_late)
        mod = load_jit("hcpf_finred_w", *args, cuda_files=[_source_path()],
                       cuda_wrappers=[("run", f"HcpfFinRedW<{args}>::run")])
        _MOD[key] = mod
    return mod


def _stand_module():
    mod = _MOD.get("stand")
    if mod is None:
        from sglang.kernels.jit.utils import load_jit

        mod = load_jit("hcpf_finred_stand", cuda_files=[_source_path()],
                       cuda_wrappers=[("run", "FinRedPubStand::run")])
        _MOD["stand"] = mod
    return mod


def warm(npins=(8, 16), ges=(False, True)):
    for n in npins:
        _module_w(n)
        for g in ges:
            _module(n, g)


def finred(ring, slot, tids, weights, gate, res, part, normw, wait=True, sleep_ns=0, probe4=False, trig_late=False,
           impl="w"):
    """The reduce-only finalize + fold of one site. Returns (y, combined, yw, ss). wait / sleep_ns: rig probes (wait
    False skips the PDL wait before the stores: only where no output can alias the predecessor's buffers)."""
    rows = tids.shape[0]
    y = torch.empty((rows, H), dtype=torch.bfloat16, device=tids.device)
    comb = torch.empty((rows, HC * H), dtype=torch.bfloat16, device=tids.device)
    yw = torch.empty_like(comb)
    ss = torch.empty((rows, NPP * HC), dtype=torch.float32, device=tids.device)
    if impl == "w":  # v2 (warp per rank, then warp per branch); the gate is the same expression in both GE modes
        mod = _module_w(part.shape[1] // HC, wait, trig_late)
    else:
        mod = _module(part.shape[1] // HC, os.environ.get("SGLANG_Q38_HC_GE", "0") == "1", wait, sleep_ns, probe4,
                      trig_late)
    mod.run(y, ring, int(slot), tids, weights, gate, res, part, normw, comb, yw, ss)
    return y, comb, yw, ss


def pubstand(stage, dst, n_items, sanitize, busy_ns):
    _stand_module().run(stage, dst, int(n_items), int(sanitize), int(busy_ns))


class Ring:
    """This rank's [SLOTS, NSRC, MAXR, H] bf16 symmetric ring and the four ranks' base addresses (rank order)."""

    def __init__(self, buffer, peer_buffers, rank):
        self.buffer = buffer
        self.peer_buffers = peer_buffers
        self.peers = tuple(int(b.data_ptr()) for b in peer_buffers)
        self.rank = rank

    def addr(self, dst_rank: int, slot: int, src: int, row: int) -> int:
        return self.peers[dst_rank] + (((slot * NSRC + src) * MAXR + row) * H) * 2

    def clean(self) -> bool:
        return bool((self.buffer.view(torch.int16) == NEG0).all())

    def pub_table(self, slot: int) -> torch.Tensor:
        """FceFront opt pub's table for a slot: the four rings' slot bases (rank order), this rank's shared offset."""
        t = self._tabs.get(slot) if hasattr(self, "_tabs") else None
        if t is None:
            self._tabs = getattr(self, "_tabs", {})
            v = [p + slot * NSRC * MAXR * H * 2 for p in self.peers] + [(TOPK + self.rank) * MAXR * H * 2]
            t = self._tabs[slot] = torch.tensor(v, dtype=torch.int64, device=self.buffer.device)
        return t


def build_ring(rank: int, group=None) -> Ring:
    """Collective over the 4-rank group: allocate and rendezvous the ring."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    group = group or dist.group.WORLD
    dev = torch.device("cuda", torch.cuda.current_device())
    buffer = symm_mem.empty((SLOTS, NSRC, MAXR, H), dtype=torch.bfloat16, device=dev)
    buffer.view(torch.int16).fill_(NEG0)
    handle = symm_mem.rendezvous(buffer, group=getattr(group, "group_name", group))
    peer_buffers = [handle.get_buffer(p, buffer.shape, buffer.dtype) for p in range(WORLD)]
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)
    return Ring(buffer, peer_buffers, rank)
