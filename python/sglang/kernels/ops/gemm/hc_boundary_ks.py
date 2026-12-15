"""One-launch HyperConnection boundary for decode verify rows, K-sliced (TP1, hc 4, hidden 2560, rank 320).

A write-back (combine + the next read's per-branch norm and gate dots) and the next read's mix run as one launch
of 40 CTAs per 64-row tile (hc_boundary_ks_src). Each CTA combines a 256-column slice of its rows and runs the
mix down of that slice on tcgen05; the inverse RMS, a per-(row, branch) scalar, is applied after the K sum, so no
CTA waits for the norm before its GEMM (the reassociation upstream #40552 and #46881 use for this boundary). The
40 partials of a row tile are reduced in a fixed order through an L2 scratch buffer, then each CTA runs the mix up
and gated mean for 64 hidden columns. The combined streams are hc_combine_extend's bits; the normalized streams,
next gate totals and mixed input are not bitwise to the separate kernels (rounding points and K order differ).
Every CTA must be resident at once: rows <= 320 (200 CTAs), checked against the device at launch. With
SGLANG_HC_BOUNDARY_K37 set, rows past 320 (up to 640) run hc_boundary_k37's wide row tiles: the same 40 slices per
tile, up to 128 rows per tile at M = 128, so the 5 x 40 grid stays resident; same outputs bit for bit.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HC, HS, LOWRANK = 4, 2560, 320
MIN_ROWS = 33
MAX_ROWS = 320
_ROW_TILE = 64
_SLICES = 40
_MAX_ROW_TILES = MAX_ROWS // _ROW_TILE
_P_BLOCK = _ROW_TILE * (LOWRANK // _SLICES)
_CTR_SIZE = 32
DBG_SLOTS = 24 if int(os.environ.get("SGLANG_HC_BOUNDARY_KS_V4", "0")) or int(os.environ.get("SGLANG_HC_BOUNDARY_K37", "0")) else 16
# Kernel flags: 1 drops the consumed scratch lines from L2 (no DRAM write-back); 2 runs the gate sigmoid as
# 0.5 tanh(x / 2) + 0.5 (one MUFU op) in place of Triton's ex2 + div. 4 is the caller's: always write the
# normalized streams (GatedResidual otherwise skips them where only the gate totals are read).
FLAG_DISCARD = 1
FLAG_TANH = 2
FLAG_WRITE_NORMED = 4
FLAGS_DEFAULT = FLAG_DISCARD | FLAG_TANH
_logged = False
# SGLANG_HC_BOUNDARY_KS_V4 = schedule variant bits of hc_boundary_ks4 (2 phase-2 partials by TMA, 8 tanh gate
# sigmoid compiled in, 16 relaxed counter polling); 0 keeps this module's kernel. Outputs are bitwise the same.
_V4 = int(os.environ.get("SGLANG_HC_BOUNDARY_KS_V4", "0"))
# SGLANG_HC_BOUNDARY_K37 = variant bits of hc_boundary_k37 (the _V4 = 10 schedule + 32 epoch-banked counters / no exit
# atomics, 1024 32-lane normed loads, 2048 split gated-mean epilogue); wins over _V4. Outputs are bitwise the same.
# The counters advance by a launch epoch, so the workspace must only be used by launches in one stream order.
_K37 = int(os.environ.get("SGLANG_HC_BOUNDARY_K37", "0"))
# K37 wide row tiles (M = 128, up to 128 rows per tile) serve rows past MAX_ROWS, and from this many rows if lower.
WIDE_MAX_ROWS = 640
_WIDE_ROW_TILE = 128
_WIDE_MIN_ROWS = int(os.environ.get("SGLANG_HC_BOUNDARY_K37_WIDE_MIN_ROWS", str(MAX_ROWS + 1)))


_V4_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if !SGL_ARCH_BLACKWELL_OR_GREATER
#error "hc_boundary_ks4 requires SM100-class tensor cores"
#endif

namespace sglang {

namespace hcks4 {

constexpr int kHC = 4;
constexpr int kH = 2560;
constexpr int kW = kHC * kH;
constexpr int kL = 320;
constexpr int kThreads = 512;
constexpr int kRT = 64;
constexpr int kKS = 256;
constexpr int kS = kW / kKS;           // 40
constexpr int kSPG = kH / kKS;         // 10
constexpr int kBK = 64;
constexpr int kKB1 = kKS / kBK;        // 4
constexpr int kKB2 = kL / kBK;         // 5
constexpr int kOB = kL / kS;           // 8
constexpr int kCols2 = kH / kS;        // 64
constexpr int kLog2 = kHC * kCols2;    // 256
constexpr int kMaxRT = 5;
constexpr int kMaxRows = kMaxRT * kRT; // 320
constexpr int kNQ = 8;
constexpr int kWBox1 = (kL + kNQ) * 128;
constexpr int kWBox2 = kLog2 * 128;
constexpr int kXBox = kRT * 128;
constexpr int kWBytes = kKB1 * kWBox1;
static_assert(kWBytes >= kKB2 * kWBox2, "the W_up tile reuses the W_down slice's buffer");
constexpr int kXBytes = kKB2 * kXBox;
constexpr int kTmemCols = 512;
constexpr int kPBlock = kRT * kOB;     // 512 floats per (row tile, source slice, output block)
// Phase 2 staging (variant bit 2): the 40 source blocks of this CTA's outputs + the row tile's sums of squares,
// copied into the W buffer by bulk TMA. W_up boxes from kWuEarly on do not overlap it and load right after the
// down MMAs; boxes below it load once the staged partials are consumed.
constexpr int kStageBytes = kS * kPBlock * 4;  // 81920
constexpr int kStageSsBytes = kS * kRT * 4;    // 10240
constexpr int kWuEarly = 3;
static_assert(kStageBytes + kStageSsBytes <= kWuEarly * kWBox2, "staging overlaps the early W_up boxes");

constexpr int kCtrP = 0;
constexpr int kCtrT = 8;
constexpr int kCtrExit = 16;
constexpr int kCtrSize = 32;
constexpr int kDbgSlots = 24;
constexpr int kSmemCap = 232448;

// Variant bits.
constexpr int kVarPipe = 1;   // phase 1: the down MMA of a K box issues as soon as every warp wrote it
constexpr int kVarP2T = 2;    // phase 2: partials staged into shared memory by bulk TMA
constexpr int kVarSwapD = 4;  // down MMA swap-AB: M = 128 W rows (3 tiles), N = 64 token rows
constexpr int kVarTanh = 8;   // gate sigmoid fixed to the tanh form at compile time (caller passes FLAG_TANH)
constexpr int kVarPoll = 16;  // counter waits: relaxed loads with a short backoff, then one acquire fence

struct Params {
  const void* block_output;
  const void* residual;
  const float* partials;
  const void* norm_weight;
  const void* next_inject_weight;
  void* output;
  void* normed_output;
  float* next_partials;
  void* mixed;
  float* ws_p;
  float* ws_ss;
  float* ws_q;
  void* ws_t;
  int* ctr;
  long long* dbg;
  int rows;
  int flags;
  float eps;
};

constexpr int kFlagDiscard = 1;
constexpr int kFlagTanh = 2;

struct alignas(1024) Smem {
  alignas(1024) uint8_t w[kWBytes];
  alignas(1024) uint8_t x[kXBytes];
  float wn2[kHC][kCols2];
  float rs[kRT][kHC];
  alignas(16) bf16_t tb[kRT][kOB];
  uint64_t w_full;
  uint64_t d1_full;
  uint64_t d1b_full;
  uint64_t wu_full;
  uint64_t t_full;
  uint64_t d2_full;
  uint64_t d2b_full;
  uint64_t p_full;
  uint64_t x_full[kKB1];
  uint32_t taddr;
};

// ---------------------------------------------------------------------------------------------- PTX
// TMA and tcgen05 wrappers follow kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh (measured on SM100).
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

SGL_DEVICE void tma_2d(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void prefetch_l2_2d(const CUtensorMap* tmap, int32_t x, int32_t y) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tmap), "r"(x), "r"(y)
               : "memory");
}

SGL_DEVICE void signal_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void wait_ge(const int* p, int target) {
  while (ld_acquire(p) < target) {
  }
}

// Drop a consumed scratch line from L2 without writing it back to DRAM.
SGL_DEVICE void discard_l2(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}

SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

SGL_DEVICE void tc_alloc(uint32_t smem_dst, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_dst), "r"(n_cols));
}
SGL_DEVICE void tc_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}
SGL_DEVICE void tc_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols));
}
SGL_DEVICE void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem_u32(bar)));
}
SGL_DEVICE void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

SGL_DEVICE void tc_ld_x8(uint32_t taddr, uint32_t* d) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
               : "r"(taddr));
}

SGL_DEVICE void tc_ld_x16(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(taddr));
}

SGL_DEVICE void tc_ld_x32(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%"
      "28,%29,%30,%31}, [%32];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
        "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(taddr));
}

// Dense kind::f16 shapes: M in {64, 128}, N in {8..256 step 8}, K = 16.
SGL_DEVICE void tc_mma(uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0;"
      "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(d),
      "l"(desc_a),
      "l"(desc_b),
      "r"(idesc),
      "r"(accumulate));
}

// K-major, 128B-swizzled operand in 8-row groups of 1024 B (what a 64-column TMA box writes): addr>>4 | SBO
// 1024>>4 at bit 32 | version 1 at bit 46 | layout 2 (128B) at bit 61. A K step of 16 adds 32 B.
SGL_DEVICE uint64_t smem_desc(uint32_t addr) {
  auto enc = [](uint32_t v) -> uint64_t { return uint64_t((v & 0x3FFFFu) >> 4); };
  return enc(addr) | (enc(1024u) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

// kind::f16 instruction descriptor: F32 accumulator, BF16 A and B, both K-major.
constexpr uint32_t idesc_bf16(uint32_t M, uint32_t N) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

SGL_DEVICE long long global_ns() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

SGL_DEVICE void trace(const Params& p, int slot) {
  if (p.dbg != nullptr) p.dbg[static_cast<int64_t>(blockIdx.x) * kDbgSlots + slot] = global_ns();
}

// Triton's tl.sigmoid on fp32 as the up/gate kernel's PTX has it: ex2.approx(x * -log2 e), add, div.full.
SGL_DEVICE float sigmoid_triton(float x) {
  float e, r;
  const float xm = __fmul_rn(x, -1.44269502162933349609375f);
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(xm));
  const float d = __fadd_rn(1.0f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(1.0f), "f"(d));
  return r;
}

SGL_DEVICE float sigmoid_tanh(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
  return __fmaf_rn(0.5f, th, 0.5f);
}

SGL_DEVICE float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

using Vec8 = device::AlignedVector<packed_t<bf16_t>, 4>;  // 8 bf16, 16 bytes

// ---------------------------------------------------------------------------------------------- v4 PTX
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

SGL_DEVICE void tma_3d(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, int32_t z, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          dst),
      "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void wait_ge_relaxed(const int* p, int target) {
  while (true) {
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    if (v >= target) break;
    __nanosleep(32);
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

SGL_DEVICE bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}

SGL_DEVICE void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

SGL_DEVICE void st_f4(float* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  *reinterpret_cast<float4*>(p) = make_float4(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c), __uint_as_float(d));
}

// ---------------------------------------------------------------------------------------------- kernel
// hc_boundary_ks's arithmetic and fixed reduction orders (every output is hc_boundary_ks's bits); kVar picks the
// schedule changes (kVarPipe / kVarP2T / kVarSwapD).
template <bool kUsePDL, bool kNextGate, bool kWriteNormed, int kVar>
__global__ __launch_bounds__(kThreads, 1) void hc_boundary_ks4_kernel(
    const __grid_constant__ CUtensorMap wd_map,
    const __grid_constant__ CUtensorMap wu_map,
    const __grid_constant__ CUtensorMap t_map,
    const __grid_constant__ CUtensorMap inj_map,
    const __grid_constant__ CUtensorMap ws_map,
    const Params __grid_constant__ p) {
  using namespace device;
  using Float2 = packed_t<bf16_t>;
  constexpr bool kPipe = (kVar & kVarPipe) != 0;
  constexpr bool kP2T = (kVar & kVarP2T) != 0;
  constexpr bool kSwapD = (kVar & kVarSwapD) != 0;
  constexpr bool kTanhT = (kVar & kVarTanh) != 0;
  constexpr bool kPoll = (kVar & kVarPoll) != 0;
  auto wait_ctr = [&](const int* c, int target) {
    if constexpr (kPoll) {
      wait_ge_relaxed(c, target);
    } else {
      wait_ge(c, target);
    }
  };
  extern __shared__ __align__(1024) uint8_t hcks_smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(hcks_smem_raw + ((1024u - (smem_u32(hcks_smem_raw) & 1023u)) & 1023u));

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int G = gridDim.x;
  const int cta = blockIdx.x;
  const int rt = cta / kS;
  const int s = cta % kS;
  const int branch = s / kSPG;
  const int k0 = s * kKS;
  const int kh0 = k0 - branch * kH;
  const int R = p.rows;
  const int row0 = rt * kRT;
  constexpr uint32_t kW1Bytes = kKB1 * (kNextGate ? kWBox1 : kL * 128);

  if (tid == 0) trace(p, 0);
  if (warp == 0) {
    tc_alloc(smem_u32(&sm.taddr), kTmemCols);
    tc_relinquish();
  } else if (warp == 1 && lane == 0) {
    device::ptx::mbar_init(&sm.w_full, 1);
    device::ptx::mbar_init(&sm.d1_full, 1);
    device::ptx::mbar_init(&sm.d1b_full, 1);
    device::ptx::mbar_init(&sm.wu_full, 1);
    device::ptx::mbar_init(&sm.t_full, 1);
    device::ptx::mbar_init(&sm.d2_full, 1);
    device::ptx::mbar_init(&sm.d2b_full, 1);
    device::ptx::mbar_init(&sm.p_full, 1);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) device::ptx::mbar_init(&sm.x_full[i], kThreads / 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    prefetch_tensormap(&wd_map);
    prefetch_tensormap(&wu_map);
    prefetch_tensormap(&t_map);
    if constexpr (kNextGate) prefetch_tensormap(&inj_map);
    if constexpr (kP2T) prefetch_tensormap(&ws_map);
    device::ptx::mbar_arrive_expect_tx(&sm.w_full, kW1Bytes);
    for (int kb = 0; kb < kKB1; ++kb) {
      tma_2d(smem_u32(sm.w + kb * kWBox1), &wd_map, k0 + kb * kBK, 0, &sm.w_full);
      tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 64), &wd_map, k0 + kb * kBK, kL / 2, &sm.w_full);
      if constexpr (kNextGate) tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 128), &inj_map, k0 + kb * kBK, 0, &sm.w_full);
    }
    for (int kb = 0; kb < kKB2; ++kb) prefetch_l2_2d(&wu_map, kb * kBK, s * kLog2);
  }
  const bf16_t* nw = static_cast<const bf16_t*>(p.norm_weight);
  if (tid < kHC * kCols2) {
    const int g = tid / kCols2, c = tid % kCols2;
    sm.wn2[g][c] = 1.0f + __bfloat162float(nw[g * kH + s * kCols2 + c]);
  }
  const int prow = tid >> 3;
  const int cg = tid & 7;
  Vec8 w_vec[kKB1];
  {
    const auto wp = reinterpret_cast<const Vec8*>(nw + k0);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) w_vec[i] = wp[cg + 8 * i];
  }
  __syncthreads();
  const uint32_t taddr = sm.taddr;
  device::PDLWaitPrimary<kUsePDL>();
  if (tid == 0) trace(p, 1);

  // Down MMAs of K box kb (thread 0 of warp 0). Per accumulator the K order is hc_boundary_ks's (kb, k ascending).
  auto issue_box = [&](int kb, bool split) {
    const uint64_t dx = smem_desc(smem_u32(sm.x + kb * kXBox));
    if constexpr (kSwapD) {
      constexpr uint32_t idesc = idesc_bf16(128, kRT);
      if (split) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + t * 128 * 128));
#pragma unroll
          for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + t * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
        }
        if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
      }
      {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + 2 * 128 * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 2 * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
      }
      if (kb == kKB1 - 1) tc_commit(&sm.d1b_full);
    } else {
      constexpr uint32_t idesc_a = idesc_bf16(kRT, 256);
      constexpr uint32_t idesc_b = idesc_bf16(kRT, kL - 256 + (kNextGate ? kNQ : 0));
      if (split) {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
        if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
      }
      const uint64_t dw2 = smem_desc(smem_u32(sm.w + kb * kWBox1 + 256 * 128));
#pragma unroll
      for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 256, dx + 2 * k, dw2 + 2 * k, idesc_b, (kb | k) != 0);
      if (kb == kKB1 - 1) tc_commit(&sm.d1b_full);
    }
  };
  // The first-accumulator-group-only half of issue_box (non-pipelined order: all of [0,256) first).
  auto issue_box_a = [&](int kb) {
    const uint64_t dx = smem_desc(smem_u32(sm.x + kb * kXBox));
    if constexpr (kSwapD) {
      constexpr uint32_t idesc = idesc_bf16(128, kRT);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + t * 128 * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + t * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
      }
    } else {
      constexpr uint32_t idesc_a = idesc_bf16(kRT, 256);
      const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1));
#pragma unroll
      for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
    }
  };

  // ---- phase 1: combine, sums of squares, down operand
  {
    constexpr int64_t kHcCount = kHC;
    const int m = row0 + prow;
    const bool valid = m < R;
    Vec8 r_vec[kKB1], y_vec[kKB1];
    float a = 0.0f;
    if (valid) {
      const auto rp =
          reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.residual) + static_cast<int64_t>(m) * kW + k0);
      const auto yp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.block_output) +
                                                    static_cast<int64_t>(m) * kH + kh0);
#pragma unroll
      for (int i = 0; i < kKB1; ++i) {
        r_vec[i] = rp[cg + 8 * i];
        y_vec[i] = yp[cg + 8 * i];
      }
      const float total = p.partials[static_cast<int64_t>(m) * kHcCount + branch];
      a = 2.0f / (1.0f + math::exp(-total / kHcCount));
    }
    float ss = 0.0f;
    const auto out_ptr =
        reinterpret_cast<Vec8*>(static_cast<bf16_t*>(p.output) + static_cast<int64_t>(m) * kW + k0);
    int issued = 0;
    bool w_ok = false;
    Vec8 outs[kKB1];
#pragma unroll
    for (int i = 0; i < kKB1; ++i) {
      Vec8 xw_vec;
      if (valid) {
        Vec8& out_vec = outs[i];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [rx, ry] = cast<fp32x2_t>(r_vec[i][e]);
          const auto [yx, yy] = cast<fp32x2_t>(y_vec[i][e]);
          out_vec[e] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
        }
        // Pipelined: the combined streams are stored after the K boxes, so no per-box proxy fence waits on them.
        if constexpr (!kPipe) out_ptr[cg + 8 * i] = out_vec;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [x0, x1] = cast<fp32x2_t>(out_vec[e]);
          const auto [w0, w1] = cast<fp32x2_t>(w_vec[i][e]);
          ss = __fmaf_rn(x0, x0, ss);
          ss = __fmaf_rn(x1, x1, ss);
          xw_vec[e] = cast<Float2>(fp32x2_t{__fmul_rn(x0, 1.0f + w0), __fmul_rn(x1, 1.0f + w1)});
        }
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) xw_vec[e] = cast<Float2>(fp32x2_t{0.0f, 0.0f});
      }
      *reinterpret_cast<Vec8*>(sm.x + i * kXBox + prow * 128 + ((cg ^ (prow & 7)) << 4)) = xw_vec;
      if constexpr (kPipe) {
        fence_proxy_async_shared();
        __syncwarp();
        if (lane == 0) mbar_arrive1(&sm.x_full[i]);
        if (warp == 0) {
          if (lane == 0) {
            if (!w_ok) w_ok = mbar_test(&sm.w_full, 0);
            while (w_ok && issued <= i && mbar_test(&sm.x_full[issued], 0)) {
              if (issued == 0) trace(p, 3);
              tc_fence_after();
              issue_box(issued, true);
              ++issued;
            }
          }
          __syncwarp();
        }
      }
    }
    if constexpr (kPipe) {
      if (warp == 0 && lane == 0) {
        device::ptx::mbar_wait_parity(&sm.w_full, 0);
        while (issued < kKB1) {
          device::ptx::mbar_wait_parity(&sm.x_full[issued], 0);
          if (issued == 0) trace(p, 3);
          tc_fence_after();
          issue_box(issued, true);
          ++issued;
        }
      }
      __syncwarp();
      if (valid) {
#pragma unroll
        for (int i = 0; i < kKB1; ++i) out_ptr[cg + 8 * i] = outs[i];
      }
    }
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (cg == 0) p.ws_ss[(static_cast<int64_t>(rt) * kS + s) * kRT + prow] = ss;
  }
  if constexpr (!kPipe) fence_proxy_async_shared();
  __syncthreads();
  if (tid == 0) trace(p, 2);

  if (warp == 0) {
    if constexpr (!kPipe) {
      if (lane == 0) {
        device::ptx::mbar_wait_parity(&sm.w_full, 0);
        trace(p, 3);
        tc_fence_after();
        // hc_boundary_ks's issue order: the first accumulator group over every K box, then the rest.
#pragma unroll
        for (int kb = 0; kb < kKB1; ++kb) issue_box_a(kb);
        tc_commit(&sm.d1_full);
#pragma unroll
        for (int kb = 0; kb < kKB1; ++kb) issue_box(kb, false);
      }
    }
    __syncwarp();
  } else if (warp == 1) {
    if (lane == 0) {
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      device::ptx::mbar_arrive_expect_tx(&sm.wu_full, kKB2 * kWBox2);
      for (int kb = kP2T ? kWuEarly : 0; kb < kKB2; ++kb) {
        tma_2d(smem_u32(sm.w + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
      }
    }
    __syncwarp();
  }

  // ---- drain 1
  if constexpr (kSwapD) {
    // TMEM tile t (columns [64 t, 64 t + 64)), lane = W row 128 t + lane: output o, columns = the tile's 64 rows.
    // Work unit = (tile, 16-row quarter) of one 32-lane band; bands 0-1 hold 3 tiles (12 units), bands 2-3 two.
    const int band = warp & 3;
    const int slot = warp >> 2;
    const uint32_t tl = taddr + ((band * 32) << 16);
    const int per = band < 2 ? 3 : 2;
    float* pbase = p.ws_p + (static_cast<int64_t>(rt) * kS + s) * kS * kPBlock;
    uint32_t v[3][16];
    int units[3];
#pragma unroll
    for (int u = 0; u < 3; ++u) units[u] = slot * per + u;
    // tile 0/1 units first (d1), then tile 2 (d1b)
    device::ptx::mbar_wait_parity(&sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    if (band < 2 && slot >= 2) device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
    tc_fence_after();
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u < per) {
        const int unit = units[u];
        tc_ld_x16(tl + (unit >> 2) * kRT + (unit & 3) * 16, v[u]);
      }
    }
    uint32_t qv[16];
    if (kNextGate && band == 2) {
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      tc_fence_after();
      tc_ld_x16(tl + 2 * kRT + slot * 16, qv);
    }
    tc_wait_ld();
    if (tid == 128) trace(p, 5);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u < per) {
        const int unit = units[u];
        const int o = (unit >> 2) * 128 + band * 32 + lane;
        float* dst = pbase + o * kRT + (unit & 3) * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q) st_f4(dst + 4 * q, v[u][4 * q], v[u][4 * q + 1], v[u][4 * q + 2], v[u][4 * q + 3]);
      }
    }
    if (kNextGate && band == 2 && lane < kHC) {
      float* dst = p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kHC + lane) * kRT + slot * 16;
#pragma unroll
      for (int q = 0; q < 4; ++q) st_f4(dst + 4 * q, qv[4 * q], qv[4 * q + 1], qv[4 * q + 2], qv[4 * q + 3]);
    }
    tc_fence_before();
  } else {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 16 + lane;
    device::ptx::mbar_wait_parity(quarter == 3 ? &sm.d1b_full : &sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    tc_fence_after();
    const uint32_t tb = taddr + ((band * 32) << 16);
    uint32_t v[80];
    tc_ld_x32(tb + quarter * 80, v);
    tc_ld_x32(tb + quarter * 80 + 32, v + 32);
    tc_ld_x16(tb + quarter * 80 + 64, v + 64);
    uint32_t qv[8];
    if (kNextGate && quarter == 3) tc_ld_x8(tb + kL, qv);
    tc_wait_ld();
    if (tid == 128) trace(p, 5);
    {
      const int hi = lane >> 4;
      const int srow = band * 16 + (lane & 15);
      float* dst = p.ws_p + ((static_cast<int64_t>(rt) * kS + s) * kS + quarter * 10) * kPBlock + hi * 4 * kRT + srow;
      const bool st_ok = row0 + srow < R;
#pragma unroll
      for (int b = 0; b < 10; ++b) {
#pragma unroll
        for (int o = 0; o < 4; ++o) {
          const uint32_t up = __shfl_sync(0xffffffffu, v[8 * b + 4 + o], lane & 15);
          if (st_ok) dst[b * kPBlock + o * kRT] = __uint_as_float(hi ? up : v[8 * b + o]);
        }
      }
    }
    if (lane < 16 && row0 + row < R) {
      if (kNextGate && quarter == 3) {
        *reinterpret_cast<float4*>(p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kRT + row) * kHC) =
            make_float4(__uint_as_float(qv[0]), __uint_as_float(qv[1]), __uint_as_float(qv[2]),
                        __uint_as_float(qv[3]));
      }
    }
    tc_fence_before();
  }
  // Partials and sums of squares are read by bulk TMA (async proxy) in other CTAs.
  if constexpr (kP2T) fence_proxy_async_global();
  __syncthreads();
  if (tid == 0) {
    trace(p, 6);
    signal_add(&p.ctr[kCtrP + rt], 1);
    trace(p, 13);
  }

  // ---- phase 2
  if (tid == 0) {
    wait_ctr(&p.ctr[kCtrP + rt], kS);
    if constexpr (kP2T) {
      fence_proxy_async_global();
      device::ptx::mbar_arrive_expect_tx(&sm.p_full, kStageBytes + kStageSsBytes);
      // [half][source j][256 floats]: the 40 source blocks of output block s, two 3D boxes (256, 1, 40).
      tma_3d(smem_u32(sm.w), &ws_map, 0, s, rt * kS, &sm.p_full);
      tma_3d(smem_u32(sm.w + kStageBytes / 2), &ws_map, kPBlock / 2, s, rt * kS, &sm.p_full);
      bulk_g2s(smem_u32(sm.w + kStageBytes), p.ws_ss + static_cast<int64_t>(rt) * kS * kRT, kStageSsBytes, &sm.p_full);
    }
  }
  __syncthreads();
  (void)ld_acquire(&p.ctr[kCtrP + rt]);
  if (tid == 0) trace(p, 7);
  {
    const int row = tid & (kRT - 1);
    const int o8 = tid / kRT;
    float pv[kS];
    float sv[kSPG];
    if constexpr (kP2T) {
      device::ptx::mbar_wait_parity(&sm.p_full, 0);
      const float* stage = reinterpret_cast<const float*>(sm.w);
#pragma unroll
      for (int j = 0; j < kS; ++j) pv[j] = stage[(o8 >> 2) * (kS * kPBlock / 2) + j * (kPBlock / 2) + (o8 & 3) * kRT + row];
      if (o8 < kHC) {
#pragma unroll
        for (int j = 0; j < kSPG; ++j) sv[j] = stage[kS * kPBlock + (o8 * kSPG + j) * kRT + row];
      }
    } else {
      const float* src = p.ws_p + ((static_cast<int64_t>(rt) * kS) * kS + s) * kPBlock + o8 * kRT + row;
      constexpr int64_t kSrcStride = static_cast<int64_t>(kS) * kPBlock;
#pragma unroll
      for (int j = 0; j < kS; ++j) pv[j] = __ldcg(src + j * kSrcStride);
      if (o8 < kHC) {
        const float* ssrc = p.ws_ss + (static_cast<int64_t>(rt) * kS + o8 * kSPG) * kRT + row;
#pragma unroll
        for (int j = 0; j < kSPG; ++j) sv[j] = __ldcg(ssrc + j * kRT);
      }
    }
    if (o8 < kHC) {
      float tot_ss = sv[0];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) tot_ss += sv[j];
      constexpr int64_t kHiddenSize = kH;
      sm.rs[row][o8] = math::rsqrt(tot_ss / kHiddenSize + p.eps);
    }
    // The staged partials are consumed (in registers) before the W_up boxes below kWuEarly land over them.
    if constexpr (kP2T) fence_proxy_async_shared();
    __syncthreads();
    if constexpr (kP2T) {
      if (warp == 1 && lane == 0) {
        for (int kb = 0; kb < kWuEarly; ++kb) {
          tma_2d(smem_u32(sm.w + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
        }
      }
    }
    float tot = 0.0f;
#pragma unroll
    for (int g = 0; g < kHC; ++g) {
      float gs = pv[g * kSPG];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, pv[g * kSPG + j]);
      tot = __fmaf_rn(sm.rs[row][g], gs, tot);
    }
    const float v = __fmul_rn(tot, 0.25f);
    const float sig = __frcp_rn(__fadd_rn(expf(-v), 1.0f));
    sm.tb[row][o8] = __float2bfloat16_rn(__fmul_rn(v, sig));
  }
  __syncthreads();
  if (tid < kRT && row0 + tid < R) {
    *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.ws_t) + static_cast<int64_t>(row0 + tid) * kL + s * kOB) =
        *reinterpret_cast<const uint4*>(&sm.tb[tid][0]);
  }
  fence_proxy_async_global();
  __syncthreads();
  if (tid == 0) {
    trace(p, 8);
    signal_add(&p.ctr[kCtrT + rt], 1);
    trace(p, 15);
  }
  if constexpr (kNextGate) {
    constexpr int kQPerCta = (kRT * kHC + kS - 1) / kS;
    const int pi = s * kQPerCta + tid;
    if (tid < kQPerCta && pi < kRT * kHC) {
      const int row = pi >> 2;
      const int g2 = pi & 3;
      const int m = row0 + row;
      const float* src = p.ws_q + (static_cast<int64_t>(rt) * kS) * kRT * kHC + (kSwapD ? g2 * kRT + row : row * kHC + g2);
      float qv[kS];
#pragma unroll
      for (int j = 0; j < kS; ++j) qv[j] = __ldcg(src + static_cast<int64_t>(j) * kRT * kHC);
      float tot = 0.0f;
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        float gs = qv[g * kSPG];
#pragma unroll
        for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, qv[g * kSPG + j]);
        tot = __fmaf_rn(sm.rs[row][g], gs, tot);
      }
      if (m < R) p.next_partials[static_cast<int64_t>(m) * kHC + g2] = tot;
    }
  }
  if (p.flags & kFlagDiscard) {
    const int line = ((tid / kRT) * kRT + (warp & 1) * 32);
    for (int j = lane; j < kS; j += 32) {
      discard_l2(p.ws_p + ((static_cast<int64_t>(rt) * kS + j) * kS + s) * kPBlock + line);
    }
  }
  if (tid == 64) trace(p, 14);
  device::PDLTriggerSecondary<kUsePDL>();

  // ---- phase 3: mix up and gated mean (hc_boundary_ks's)
  if (warp == 2 && lane == 0) {
    wait_ctr(&p.ctr[kCtrT + rt], kS);
    trace(p, 9);
    fence_proxy_async_global();
    device::ptx::mbar_arrive_expect_tx(&sm.t_full, kXBytes);
    for (int kb = 0; kb < kKB2; ++kb) {
      tma_2d(smem_u32(sm.x + kb * kXBox), &t_map, kb * kBK, row0, &sm.t_full);
    }
  } else if (warp == 0 && lane == 0) {
    device::ptx::mbar_wait_parity(&sm.wu_full, 0);
    device::ptx::mbar_wait_parity(&sm.t_full, 0);
    trace(p, 10);
    tc_fence_after();
    constexpr uint32_t idesc = idesc_bf16(kRT, kLog2 / 2);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int kb = 0; kb < kKB2; ++kb) {
        const uint64_t dt = smem_desc(smem_u32(sm.x + kb * kXBox));
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox2 + half * (kLog2 / 2) * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) {
          tc_mma(taddr + half * (kLog2 / 2), dt + 2 * k, dw + 2 * k, idesc, (kb | k) != 0);
        }
      }
      tc_commit(half == 0 ? &sm.d2_full : &sm.d2b_full);
    }
  }
  __syncwarp();
  {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 16 + lane;
    const int m = row0 + row;
    const bool live = lane < 16 && m < R;
    const int jc0 = s * kCols2 + quarter * 16;
    const bf16_t* comb = static_cast<const bf16_t*>(p.output);
    uint4 xn[kHC][2];
    if (live) {
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          xn[g][u] = __ldcg(reinterpret_cast<const uint4*>(comb + static_cast<int64_t>(m) * kW + g * kH + jc0 + 8 * u));
        }
      }
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        const float nf = sm.rs[row][g];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          bf16_t* xb = reinterpret_cast<bf16_t*>(&xn[g][u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float ix = __bfloat162float(xb[e]);
            xb[e] = __float2bfloat16_rn(ix * nf * sm.wn2[g][quarter * 16 + 8 * u + e]);
          }
          if constexpr (kWriteNormed) {
            *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.normed_output) + static_cast<int64_t>(m) * kW + g * kH +
                                      jc0 + 8 * u) = xn[g][u];
          }
        }
      }
    }
    const bool use_tanh = (p.flags & kFlagTanh) != 0;
    if (tid == 128) trace(p, 19);
    device::ptx::mbar_wait_parity(quarter < 2 ? &sm.d2_full : &sm.d2b_full, 0);
    tc_fence_after();
    if (tid == 128) trace(p, 11);
    if (tid == 384) trace(p, 16);
    bf16_t* out = static_cast<bf16_t*>(p.mixed) + static_cast<int64_t>(m) * kH + jc0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t v[32];
      tc_ld_x32(taddr + ((band * 32) << 16) + quarter * 64 + 32 * u, v);
      tc_wait_ld();
      if (live) {
        uint4 o;
        bf16_t* ob = reinterpret_cast<bf16_t*>(&o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float sg[kHC], x[kHC];
#pragma unroll
          for (int g = 0; g < kHC; ++g) {
            const float logit = round_bf16(__uint_as_float(v[4 * e + g]));
            if constexpr (kTanhT) {
              sg[g] = sigmoid_tanh(logit);
            } else {
              sg[g] = use_tanh ? sigmoid_tanh(logit) : sigmoid_triton(logit);
            }
            x[g] = __bfloat162float(reinterpret_cast<const bf16_t*>(&xn[g][u])[e]);
          }
          float total = __fadd_rn(__fmul_rn(sg[0], x[0]), __fmul_rn(sg[1], x[1]));
          total = __fmaf_rn(sg[2], x[2], total);
          total = __fmaf_rn(sg[3], x[3], total);
          ob[e] = __float2bfloat16_rn(__fmul_rn(total, 0.25f));
        }
        *reinterpret_cast<uint4*>(out + 8 * u) = o;
      }
    }
    if (tid == 128) trace(p, 17);
    if (tid == 384) trace(p, 18);
    tc_fence_before();
  }

  __syncthreads();
  if (tid == 0) trace(p, 12);
  if (warp == 0) {
    tc_fence_after();
    tc_dealloc(taddr, kTmemCols);
  }

  if (tid == 0) {
    __threadfence();
    const int done = atomicAdd(&p.ctr[kCtrExit], 1);
    if (done == G - 1) {
      __threadfence();
      const int n_rt = (R + kRT - 1) / kRT;
      for (int i = 0; i < n_rt; ++i) {
        p.ctr[kCtrP + i] = 0;
        p.ctr[kCtrT + i] = 0;
      }
      p.ctr[kCtrExit] = 0;
      __threadfence();
    }
    trace(p, 20);
  }
}

inline CUtensorMap make_map(const void* base, uint64_t cols, uint64_t rows, uint64_t row_stride_bytes,
                            uint32_t box_cols, uint32_t box_rows) {
  CUtensorMap map{};
  uint64_t dim[2] = {cols, rows};
  uint64_t stride[1] = {row_stride_bytes};
  uint32_t box[2] = {box_cols, box_rows};
  uint32_t elem_stride[2] = {1, 1};
  const CUresult res = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dim, stride, box, elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "hc_boundary_ks4: cuTensorMapEncodeTiled failed");
  return map;
}

}  // namespace hcks4

template <bool kUsePDL, bool kNextGate, bool kWriteNormed, int kVar>
struct HcBoundaryKs4Kernel {
  static constexpr auto kernel = hcks4::hc_boundary_ks4_kernel<kUsePDL, kNextGate, kWriteNormed, kVar>;
  static constexpr int kSmem = sizeof(hcks4::Smem) + 1024;
  static_assert(kSmem <= hcks4::kSmemCap, "shared memory");

  static int resident_ctas() {
    static int cached = 0;
    if (cached == 0) {
      host::RuntimeCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess,
                         "hc_boundary_ks4: smem attribute");
      int per_sm = 0;
      host::RuntimeCheck(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, hcks4::kThreads, kSmem) == cudaSuccess,
          "hc_boundary_ks4: occupancy");
      int dev = 0, sms = 0;
      host::RuntimeCheck(cudaGetDevice(&dev) == cudaSuccess, "hc_boundary_ks4: device");
      host::RuntimeCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess,
                         "hc_boundary_ks4: SM count");
      cached = per_sm * sms;
    }
    return cached;
  }

  static int64_t capacity(const tvm::ffi::TensorView probe) {
    (void)probe;
    return static_cast<int64_t>(resident_ctas());
  }

  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView next_inject_weight,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView normed_output,
      const tvm::ffi::TensorView next_partials,
      const tvm::ffi::TensorView mixed,
      const tvm::ffi::TensorView ws_p,
      const tvm::ffi::TensorView ws_ss,
      const tvm::ffi::TensorView ws_q,
      const tvm::ffi::TensorView ws_t,
      const tvm::ffi::TensorView ctr,
      const tvm::ffi::TensorView dbg,
      int64_t use_dbg,
      int64_t flags,
      double eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, hcks4::kH}).with_dtype<bf16_t>().with_device(device).verify(block_output).verify(mixed);
    TensorMatcher({M, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(residual).verify(output);
    if constexpr (kWriteNormed) {
      TensorMatcher({M, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(normed_output);
    }
    TensorMatcher({M, hcks4::kHC}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    if constexpr (kNextGate) {
      TensorMatcher({hcks4::kHC, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(next_inject_weight);
      TensorMatcher({M, hcks4::kHC}).with_dtype<fp32_t>().with_device(device).verify(next_partials);
    }
    TensorMatcher({hcks4::kL, hcks4::kW}).with_dtype<bf16_t>().with_device(device).verify(w_down);
    auto LDU = SymbolicSize{"ldu"};
    TensorMatcher({hcks4::kW, LDU}).with_dtype<bf16_t>().with_device(device).verify(w_up);
    TensorMatcher({hcks4::kMaxRT * hcks4::kS * hcks4::kS * hcks4::kPBlock}).with_dtype<fp32_t>().with_device(device).verify(
        ws_p);
    TensorMatcher({hcks4::kMaxRT * hcks4::kS * hcks4::kRT}).with_dtype<fp32_t>().with_device(device).verify(ws_ss);
    TensorMatcher({hcks4::kMaxRT * hcks4::kS * hcks4::kRT * hcks4::kHC}).with_dtype<fp32_t>().with_device(device).verify(
        ws_q);
    TensorMatcher({hcks4::kMaxRows, hcks4::kL}).with_dtype<bf16_t>().with_device(device).verify(ws_t);
    TensorMatcher({hcks4::kCtrSize}).with_dtype<int32_t>().with_device(device).verify(ctr);
    const auto rows = static_cast<int64_t>(M.unwrap());
    const auto ldu = static_cast<int64_t>(LDU.unwrap());
    RuntimeCheck(rows >= 1 && rows <= hcks4::kMaxRows, "hc_boundary_ks4 serves 1..320 rows");
    RuntimeCheck(ldu >= hcks4::kL && ldu % 8 == 0, "w_up must hold >= 320 columns, 16-byte rows");
    const int64_t n_rt = (rows + hcks4::kRT - 1) / hcks4::kRT;
    const int64_t grid = n_rt * hcks4::kS;
    if (use_dbg) {
      auto DN = SymbolicSize{"dbg_numel"};
      TensorMatcher({DN}).with_dtype<int64_t>().with_device(device).verify(dbg);
      RuntimeCheck(static_cast<int64_t>(DN.unwrap()) >= grid * hcks4::kDbgSlots, "trace buffer too small");
    }
    RuntimeCheck(grid <= resident_ctas(), "hc_boundary_ks4: the grid would not be resident at once");
    const auto dev = device.unwrap();

    const auto wd_map = hcks4::make_map(w_down.data_ptr(), hcks4::kW, hcks4::kL, hcks4::kW * 2, hcks4::kBK, hcks4::kL / 2);
    const auto wu_map = hcks4::make_map(w_up.data_ptr(), ldu, hcks4::kW, ldu * 2, hcks4::kBK, hcks4::kLog2);
    const auto t_map = hcks4::make_map(ws_t.data_ptr(), hcks4::kL, rows, hcks4::kL * 2, hcks4::kBK, hcks4::kRT);
    const auto inj_map = hcks4::make_map(kNextGate ? next_inject_weight.data_ptr() : w_down.data_ptr(), hcks4::kW,
                                         hcks4::kHC, hcks4::kW * 2, hcks4::kBK, hcks4::kNQ);
    CUtensorMap ws_map{};
    {
      uint64_t dim[3] = {hcks4::kPBlock, hcks4::kS, hcks4::kMaxRT * hcks4::kS};
      uint64_t stride[2] = {hcks4::kPBlock * 4, uint64_t(hcks4::kS) * hcks4::kPBlock * 4};
      uint32_t box[3] = {hcks4::kPBlock / 2, 1, hcks4::kS};
      uint32_t es[3] = {1, 1, 1};
      const CUresult r3 = cuTensorMapEncodeTiled(&ws_map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, ws_p.data_ptr(), dim, stride,
                                                 box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      RuntimeCheck(r3 == CUDA_SUCCESS, "hc_boundary_ks4: ws_p tensor map");
    }
    const auto params = hcks4::Params{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .partials = static_cast<const float*>(partials.data_ptr()),
        .norm_weight = norm_weight.data_ptr(),
        .next_inject_weight = kNextGate ? next_inject_weight.data_ptr() : nullptr,
        .output = output.data_ptr(),
        .normed_output = kWriteNormed ? normed_output.data_ptr() : nullptr,
        .next_partials = kNextGate ? static_cast<float*>(next_partials.data_ptr()) : nullptr,
        .mixed = mixed.data_ptr(),
        .ws_p = static_cast<float*>(ws_p.data_ptr()),
        .ws_ss = static_cast<float*>(ws_ss.data_ptr()),
        .ws_q = static_cast<float*>(ws_q.data_ptr()),
        .ws_t = ws_t.data_ptr(),
        .ctr = static_cast<int*>(ctr.data_ptr()),
        .dbg = use_dbg ? static_cast<long long*>(dbg.data_ptr()) : nullptr,
        .rows = static_cast<int>(rows),
        .flags = static_cast<int>(flags),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(grid), hcks4::kThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL})(kernel, wd_map, wu_map, t_map, inj_map, ws_map, params);
  }
};

}  // namespace sglang
'''


_K37_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if !SGL_ARCH_BLACKWELL_OR_GREATER
#error "hc_boundary_k37 requires SM100-class tensor cores"
#endif

namespace sglang {

namespace hck37 {

constexpr int kHC = 4;
constexpr int kH = 2560;
constexpr int kW = kHC * kH;
constexpr int kL = 320;
constexpr int kThreads = 512;
constexpr int kRT = 64;
constexpr int kKS = 256;
constexpr int kS = kW / kKS;           // 40
constexpr int kSPG = kH / kKS;         // 10
constexpr int kBK = 64;
constexpr int kKB1 = kKS / kBK;        // 4
constexpr int kKB2 = kL / kBK;         // 5
constexpr int kOB = kL / kS;           // 8
constexpr int kCols2 = kH / kS;        // 64
constexpr int kLog2 = kHC * kCols2;    // 256
constexpr int kMaxRT = 5;
constexpr int kMaxRows = kMaxRT * kRT; // 320
constexpr int kNQ = 8;
constexpr int kWBox1 = (kL + kNQ) * 128;
constexpr int kWBox2 = kLog2 * 128;
constexpr int kXBox = kRT * 128;
constexpr int kWBytes = kKB1 * kWBox1;
static_assert(kWBytes >= kKB2 * kWBox2, "the W_up tile reuses the W_down slice's buffer");
constexpr int kXBytes = kKB2 * kXBox;
constexpr int kTmemCols = 512;
constexpr int kPBlock = kRT * kOB;     // 512 floats per (row tile, source slice, output block)
// Phase 2 staging (variant bit 2): the 40 source blocks of this CTA's outputs + the row tile's sums of squares,
// copied into the W buffer by bulk TMA. W_up boxes from kWuEarly on do not overlap it and load right after the
// down MMAs; boxes below it load once the staged partials are consumed.
constexpr int kStageBytes = kS * kPBlock * 4;  // 81920
constexpr int kStageSsBytes = kS * kRT * 4;    // 10240
constexpr int kWuEarly = 3;
static_assert(kStageBytes + kStageSsBytes <= kWuEarly * kWBox2, "staging overlaps the early W_up boxes");

constexpr int kCtrP = 0;
constexpr int kCtrT = 8;
constexpr int kCtrExit = 16;
// Fast exit (variant bit 32): two counter banks picked by the launch epoch's parity. A launch uses bank
// epoch & 1 (P at +0, T at +8, arrive at +16); CTA 0 zeroes the other bank (the previous launch's, complete) and the
// last CTA to arrive bumps the epoch, so nothing is left to reset at exit.
constexpr int kCtrBank = 20;
constexpr int kCtrArrive = 16;
constexpr int kCtrEpoch = 40;
constexpr int kCtrSize = 64;
constexpr int kDbgSlots = 24;
constexpr int kSmemCap = 232448;

// Variant bits.
constexpr int kVarPipe = 1;   // phase 1: the down MMA of a K box issues as soon as every warp wrote it
constexpr int kVarP2T = 2;    // phase 2: partials staged into shared memory by bulk TMA
constexpr int kVarSwapD = 4;  // down MMA swap-AB: M = 128 W rows (3 tiles), N = 64 token rows
constexpr int kVarTanh = 8;   // gate sigmoid fixed to the tanh form at compile time (caller passes FLAG_TANH)
constexpr int kVarPoll = 16;  // counter waits: relaxed loads with a short backoff, then one acquire fence
constexpr int kVarFast = 32;  // epoch-banked counters, no exit fence / atomic / reset
constexpr int kVarPreR = 64;  // residual + gate totals (written >= 2 kernels back) loaded before the PDL wait
// Fine-grained sync t exchange (needs kVarFast): t goes to a sentinel-filled buffer picked by the epoch parity and every CTA
// polls the 64 x 320 t block it needs straight into its MMA operand (no t counter, release or TMA). The other buffer
// is refilled with the sentinel during the launch (it belongs to the previous launch, complete).
constexpr int kVarLamT = 128;
constexpr int kVarLateDiscard = 256;  // the L2 discard of consumed partials moves after barrier 2
// The epilogue's normed operand (R' x rstd x (1 + w), 64 rows x 64 cols x 4 branches) loads right after
// barrier 1 and is normalized before the t exchange, instead of after barrier 2.
constexpr int kVarEarlyXn = 512;
// The epilogue's normed operand loads with all 32 lanes (lane l: row l & 15, column half l >> 4) and the
// upper half moves to lanes 0-15 by shuffle: half the load / normalize instructions per warp, same values.
constexpr int kVarXn32 = 1024;
// Needs kVarXn32: lanes 16-31 take the second 8-column half of the gated mean (their TMEM values come from
// lanes 0-15 by shuffle, their normed chunk is already theirs), so each lane computes 8 outputs instead of 16.
constexpr int kVarEpiSplit = 2048;

struct Params {
  const void* block_output;
  const void* residual;
  const float* partials;
  const void* norm_weight;
  const void* next_inject_weight;
  void* output;
  void* normed_output;
  float* next_partials;
  void* mixed;
  float* ws_p;
  float* ws_ss;
  float* ws_q;
  void* ws_t;
  void* ws_tl;
  int* ctr;
  long long* dbg;
  int rows;
  int flags;
  float eps;
  int tile_rows;  // wide kernel: rows per row tile
};

constexpr int kFlagDiscard = 1;
constexpr int kFlagTanh = 2;

struct alignas(1024) Smem {
  alignas(1024) uint8_t w[kWBytes];
  alignas(1024) uint8_t x[kXBytes];
  float wn2[kHC][kCols2];
  float rs[kRT][kHC];
  alignas(16) bf16_t tb[kRT][kOB];
  uint64_t w_full;
  uint64_t d1_full;
  uint64_t d1b_full;
  uint64_t wu_full;
  uint64_t t_full;
  uint64_t d2_full;
  uint64_t d2b_full;
  uint64_t p_full;
  uint64_t x_full[kKB1];
  uint32_t taddr;
  int bank;
};

// ---------------------------------------------------------------------------------------------- PTX
// TMA and tcgen05 wrappers follow kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh (measured on SM100).
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void prefetch_tensormap(const void* tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

SGL_DEVICE void tma_2d(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void prefetch_l2_2d(const CUtensorMap* tmap, int32_t x, int32_t y) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tmap), "r"(x), "r"(y)
               : "memory");
}

SGL_DEVICE void signal_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

SGL_DEVICE uint4 ld_relaxed_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

SGL_DEVICE void st_relaxed_v4(void* p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// bf16 0xFFFF is a NaN pattern cvt.rn.bf16.f32 never produces (its NaN is 0x7FFF): the fine-grained sync "not written" mark.
SGL_DEVICE bool no_sentinel(uint4 v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  bool ok = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) ok &= ((w[i] & 0xFFFFu) != 0xFFFFu) & ((w[i] >> 16) != 0xFFFFu);
  return ok;
}

SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void wait_ge(const int* p, int target) {
  while (ld_acquire(p) < target) {
  }
}

// Drop a consumed scratch line from L2 without writing it back to DRAM.
SGL_DEVICE void discard_l2(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}

SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

SGL_DEVICE void tc_alloc(uint32_t smem_dst, uint32_t n_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_dst), "r"(n_cols));
}
SGL_DEVICE void tc_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}
SGL_DEVICE void tc_dealloc(uint32_t taddr, uint32_t n_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols));
}
SGL_DEVICE void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem_u32(bar)));
}
SGL_DEVICE void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
SGL_DEVICE void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

SGL_DEVICE void tc_ld_x8(uint32_t taddr, uint32_t* d) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
               : "r"(taddr));
}

SGL_DEVICE void tc_ld_x16(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(taddr));
}

SGL_DEVICE void tc_ld_x32(uint32_t taddr, uint32_t* d) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%"
      "28,%29,%30,%31}, [%32];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
        "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(taddr));
}

// Dense kind::f16 shapes: M in {64, 128}, N in {8..256 step 8}, K = 16.
SGL_DEVICE void tc_mma(uint32_t d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0;"
      "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(d),
      "l"(desc_a),
      "l"(desc_b),
      "r"(idesc),
      "r"(accumulate));
}

// K-major, 128B-swizzled operand in 8-row groups of 1024 B (what a 64-column TMA box writes): addr>>4 | SBO
// 1024>>4 at bit 32 | version 1 at bit 46 | layout 2 (128B) at bit 61. A K step of 16 adds 32 B.
SGL_DEVICE uint64_t smem_desc(uint32_t addr) {
  auto enc = [](uint32_t v) -> uint64_t { return uint64_t((v & 0x3FFFFu) >> 4); };
  return enc(addr) | (enc(1024u) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

// kind::f16 instruction descriptor: F32 accumulator, BF16 A and B, both K-major.
constexpr uint32_t idesc_bf16(uint32_t M, uint32_t N) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

SGL_DEVICE long long global_ns() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

SGL_DEVICE void trace(const Params& p, int slot) {
  if (p.dbg != nullptr) p.dbg[static_cast<int64_t>(blockIdx.x) * kDbgSlots + slot] = global_ns();
}

// Triton's tl.sigmoid on fp32 as the up/gate kernel's PTX has it: ex2.approx(x * -log2 e), add, div.full.
SGL_DEVICE float sigmoid_triton(float x) {
  float e, r;
  const float xm = __fmul_rn(x, -1.44269502162933349609375f);
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(xm));
  const float d = __fadd_rn(1.0f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(1.0f), "f"(d));
  return r;
}

SGL_DEVICE float sigmoid_tanh(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
  return __fmaf_rn(0.5f, th, 0.5f);
}

SGL_DEVICE float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

using Vec8 = device::AlignedVector<packed_t<bf16_t>, 4>;  // 8 bf16, 16 bytes

// ---------------------------------------------------------------------------------------------- v4 PTX
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

SGL_DEVICE void tma_3d(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, int32_t z, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          dst),
      "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE void wait_ge_relaxed(const int* p, int target) {
  while (true) {
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    if (v >= target) break;
    __nanosleep(32);
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

SGL_DEVICE bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}

SGL_DEVICE void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

SGL_DEVICE void st_f4(float* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  *reinterpret_cast<float4*>(p) = make_float4(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c), __uint_as_float(d));
}

// ---------------------------------------------------------------------------------------------- kernel
// hc_boundary_ks's arithmetic and fixed reduction orders (every output is hc_boundary_ks's bits); kVar picks the
// schedule changes (kVarPipe / kVarP2T / kVarSwapD).
template <bool kUsePDL, bool kNextGate, bool kWriteNormed, int kVar>
__global__ __launch_bounds__(kThreads, 1) void hc_boundary_k37_kernel(
    const __grid_constant__ CUtensorMap wd_map,
    const __grid_constant__ CUtensorMap wu_map,
    const __grid_constant__ CUtensorMap t_map,
    const __grid_constant__ CUtensorMap inj_map,
    const __grid_constant__ CUtensorMap ws_map,
    const Params __grid_constant__ p) {
  using namespace device;
  using Float2 = packed_t<bf16_t>;
  constexpr bool kPipe = (kVar & kVarPipe) != 0;
  constexpr bool kP2T = (kVar & kVarP2T) != 0;
  constexpr bool kSwapD = (kVar & kVarSwapD) != 0;
  constexpr bool kTanhT = (kVar & kVarTanh) != 0;
  constexpr bool kPoll = (kVar & kVarPoll) != 0;
  constexpr bool kFast = (kVar & kVarFast) != 0;
  constexpr bool kPreR = (kVar & kVarPreR) != 0;
  constexpr bool kLamT = (kVar & kVarLamT) != 0;
  constexpr bool kLateDiscard = (kVar & kVarLateDiscard) != 0;
  constexpr bool kEarlyXn = (kVar & kVarEarlyXn) != 0;
  constexpr bool kXn32 = (kVar & kVarXn32) != 0;
  constexpr bool kEpiSplit = (kVar & kVarEpiSplit) != 0;
  static_assert(!kEpiSplit || kXn32, "the split epilogue uses the 32-lane normed chunks");
  static_assert(!kLamT || kFast, "the fine-grained sync t exchange needs the launch epoch");
  auto wait_ctr = [&](const int* c, int target) {
    if constexpr (kPoll) {
      wait_ge_relaxed(c, target);
    } else {
      wait_ge(c, target);
    }
  };
  extern __shared__ __align__(1024) uint8_t hcks_smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(hcks_smem_raw + ((1024u - (smem_u32(hcks_smem_raw) & 1023u)) & 1023u));

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int G = gridDim.x;
  const int cta = blockIdx.x;
  const int rt = cta / kS;
  const int s = cta % kS;
  const int branch = s / kSPG;
  const int k0 = s * kKS;
  const int kh0 = k0 - branch * kH;
  const int R = p.rows;
  const int row0 = rt * kRT;
  constexpr uint32_t kW1Bytes = kKB1 * (kNextGate ? kWBox1 : kL * 128);

  if (tid == 0) trace(p, 0);
  if (warp == 0) {
    tc_alloc(smem_u32(&sm.taddr), kTmemCols);
    tc_relinquish();
  } else if (warp == 1 && lane == 0) {
    device::ptx::mbar_init(&sm.w_full, 1);
    device::ptx::mbar_init(&sm.d1_full, 1);
    device::ptx::mbar_init(&sm.d1b_full, 1);
    device::ptx::mbar_init(&sm.wu_full, 1);
    device::ptx::mbar_init(&sm.t_full, 1);
    device::ptx::mbar_init(&sm.d2_full, 1);
    device::ptx::mbar_init(&sm.d2b_full, 1);
    device::ptx::mbar_init(&sm.p_full, 1);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) device::ptx::mbar_init(&sm.x_full[i], kThreads / 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    prefetch_tensormap(&wd_map);
    prefetch_tensormap(&wu_map);
    prefetch_tensormap(&t_map);
    if constexpr (kNextGate) prefetch_tensormap(&inj_map);
    if constexpr (kP2T) prefetch_tensormap(&ws_map);
    device::ptx::mbar_arrive_expect_tx(&sm.w_full, kW1Bytes);
    for (int kb = 0; kb < kKB1; ++kb) {
      tma_2d(smem_u32(sm.w + kb * kWBox1), &wd_map, k0 + kb * kBK, 0, &sm.w_full);
      tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 64), &wd_map, k0 + kb * kBK, kL / 2, &sm.w_full);
      if constexpr (kNextGate) tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 128), &inj_map, k0 + kb * kBK, 0, &sm.w_full);
    }
    for (int kb = 0; kb < kKB2; ++kb) prefetch_l2_2d(&wu_map, kb * kBK, s * kLog2);
  }
  const bf16_t* nw = static_cast<const bf16_t*>(p.norm_weight);
  if (tid < kHC * kCols2) {
    const int g = tid / kCols2, c = tid % kCols2;
    sm.wn2[g][c] = 1.0f + __bfloat162float(nw[g * kH + s * kCols2 + c]);
  }
  const int prow = tid >> 3;
  const int cg = tid & 7;
  Vec8 w_vec[kKB1];
  {
    const auto wp = reinterpret_cast<const Vec8*>(nw + k0);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) w_vec[i] = wp[cg + 8 * i];
  }
  // kPreR: the residual and the gate totals were written by the previous HC site (>= 2 kernels back), so they are
  // complete once the immediately preceding kernel runs; only the block output needs the PDL wait.
  Vec8 r_pre[kKB1];
  float total_pre = 0.0f;
  if constexpr (kPreR) {
    const int m = row0 + prow;
    if (m < R) {
      const auto rp =
          reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.residual) + static_cast<int64_t>(m) * kW + k0);
#pragma unroll
      for (int i = 0; i < kKB1; ++i) r_pre[i] = rp[cg + 8 * i];
      total_pre = p.partials[static_cast<int64_t>(m) * kHC + branch];
    }
  }
  __syncthreads();
  const uint32_t taddr = sm.taddr;
  device::PDLWaitPrimary<kUsePDL>();
  if (tid == 0) trace(p, 1);

  // Down MMAs of K box kb (thread 0 of warp 0). Per accumulator the K order is hc_boundary_ks's (kb, k ascending).
  auto issue_box = [&](int kb, bool split) {
    const uint64_t dx = smem_desc(smem_u32(sm.x + kb * kXBox));
    if constexpr (kSwapD) {
      constexpr uint32_t idesc = idesc_bf16(128, kRT);
      if (split) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + t * 128 * 128));
#pragma unroll
          for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + t * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
        }
        if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
      }
      {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + 2 * 128 * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 2 * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
      }
      if (kb == kKB1 - 1) tc_commit(&sm.d1b_full);
    } else {
      constexpr uint32_t idesc_a = idesc_bf16(kRT, 256);
      constexpr uint32_t idesc_b = idesc_bf16(kRT, kL - 256 + (kNextGate ? kNQ : 0));
      if (split) {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
        if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
      }
      const uint64_t dw2 = smem_desc(smem_u32(sm.w + kb * kWBox1 + 256 * 128));
#pragma unroll
      for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 256, dx + 2 * k, dw2 + 2 * k, idesc_b, (kb | k) != 0);
      if (kb == kKB1 - 1) tc_commit(&sm.d1b_full);
    }
  };
  // The first-accumulator-group-only half of issue_box (non-pipelined order: all of [0,256) first).
  auto issue_box_a = [&](int kb) {
    const uint64_t dx = smem_desc(smem_u32(sm.x + kb * kXBox));
    if constexpr (kSwapD) {
      constexpr uint32_t idesc = idesc_bf16(128, kRT);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1 + t * 128 * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + t * kRT, dw + 2 * k, dx + 2 * k, idesc, (kb | k) != 0);
      }
    } else {
      constexpr uint32_t idesc_a = idesc_bf16(kRT, 256);
      const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1));
#pragma unroll
      for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
    }
  };

  // ---- phase 1: combine, sums of squares, down operand
  {
    constexpr int64_t kHcCount = kHC;
    const int m = row0 + prow;
    const bool valid = m < R;
    Vec8 r_vec[kKB1], y_vec[kKB1];
    float a = 0.0f;
    if (valid) {
      const auto rp =
          reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.residual) + static_cast<int64_t>(m) * kW + k0);
      const auto yp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.block_output) +
                                                    static_cast<int64_t>(m) * kH + kh0);
#pragma unroll
      for (int i = 0; i < kKB1; ++i) {
        if constexpr (kPreR) {
          r_vec[i] = r_pre[i];
        } else {
          r_vec[i] = rp[cg + 8 * i];
        }
        y_vec[i] = yp[cg + 8 * i];
      }
      const float total = kPreR ? total_pre : p.partials[static_cast<int64_t>(m) * kHcCount + branch];
      a = 2.0f / (1.0f + math::exp(-total / kHcCount));
    }
    if constexpr (kFast) {
      // After this thread's phase 1 loads are in flight; visible: every earlier launch is complete (PDL wait).
      if (tid == 0) {
        int e;
        asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(e) : "l"(p.ctr + kCtrEpoch) : "memory");
        sm.bank = e;
      }
    }
    float ss = 0.0f;
    const auto out_ptr =
        reinterpret_cast<Vec8*>(static_cast<bf16_t*>(p.output) + static_cast<int64_t>(m) * kW + k0);
    int issued = 0;
    bool w_ok = false;
    Vec8 outs[kKB1];
#pragma unroll
    for (int i = 0; i < kKB1; ++i) {
      Vec8 xw_vec;
      if (valid) {
        Vec8& out_vec = outs[i];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [rx, ry] = cast<fp32x2_t>(r_vec[i][e]);
          const auto [yx, yy] = cast<fp32x2_t>(y_vec[i][e]);
          out_vec[e] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
        }
        // Pipelined: the combined streams are stored after the K boxes, so no per-box proxy fence waits on them.
        if constexpr (!kPipe) out_ptr[cg + 8 * i] = out_vec;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto [x0, x1] = cast<fp32x2_t>(out_vec[e]);
          const auto [w0, w1] = cast<fp32x2_t>(w_vec[i][e]);
          ss = __fmaf_rn(x0, x0, ss);
          ss = __fmaf_rn(x1, x1, ss);
          xw_vec[e] = cast<Float2>(fp32x2_t{__fmul_rn(x0, 1.0f + w0), __fmul_rn(x1, 1.0f + w1)});
        }
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) xw_vec[e] = cast<Float2>(fp32x2_t{0.0f, 0.0f});
      }
      *reinterpret_cast<Vec8*>(sm.x + i * kXBox + prow * 128 + ((cg ^ (prow & 7)) << 4)) = xw_vec;
      if constexpr (kPipe) {
        fence_proxy_async_shared();
        __syncwarp();
        if (lane == 0) mbar_arrive1(&sm.x_full[i]);
        if (warp == 0) {
          if (lane == 0) {
            if (!w_ok) w_ok = mbar_test(&sm.w_full, 0);
            while (w_ok && issued <= i && mbar_test(&sm.x_full[issued], 0)) {
              if (issued == 0) trace(p, 3);
              tc_fence_after();
              issue_box(issued, true);
              ++issued;
            }
          }
          __syncwarp();
        }
      }
    }
    if constexpr (kPipe) {
      if (warp == 0 && lane == 0) {
        device::ptx::mbar_wait_parity(&sm.w_full, 0);
        while (issued < kKB1) {
          device::ptx::mbar_wait_parity(&sm.x_full[issued], 0);
          if (issued == 0) trace(p, 3);
          tc_fence_after();
          issue_box(issued, true);
          ++issued;
        }
      }
      __syncwarp();
      if (valid) {
#pragma unroll
        for (int i = 0; i < kKB1; ++i) out_ptr[cg + 8 * i] = outs[i];
      }
    }
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (cg == 0) p.ws_ss[(static_cast<int64_t>(rt) * kS + s) * kRT + prow] = ss;
  }
  if constexpr (!kPipe) fence_proxy_async_shared();
  __syncthreads();
  if (tid == 0) trace(p, 2);
  const int epoch = kFast ? sm.bank : 0;
  int* const cb = p.ctr + (kFast ? (epoch & 1) * kCtrBank : 0);
  if constexpr (kFast) {
    if (warp == 3 && lane == 0) {
      // Every CTA read the epoch before its arrive (release); the last to arrive moves it on for the next launch.
      const int old = atom_add_acq_rel(cb + kCtrArrive, 1);
      if (old == G - 1) asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p.ctr + kCtrEpoch), "r"(epoch + 1) : "memory");
      if (cta == 0) {
        // The other bank belongs to the previous launch (complete); the next launch uses it.
        int* ob = p.ctr + ((epoch & 1) ^ 1) * kCtrBank;
#pragma unroll
        for (int i = 0; i < kMaxRT; ++i) {
          ob[kCtrP + i] = 0;
          ob[kCtrT + i] = 0;
        }
        ob[kCtrArrive] = 0;
      }
    }
  }
  if constexpr (kLamT) {
    const uint4 sent = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    uint4* ob = reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.ws_tl) +
                                         static_cast<int64_t>((epoch & 1) ^ 1) * kMaxRows * kL);
    constexpr int kChunks = kMaxRows * kL / 8;
    for (int c = cta * kThreads + tid; c < kChunks; c += G * kThreads) ob[c] = sent;
  }

  if (warp == 0) {
    if constexpr (!kPipe) {
      if (lane == 0) {
        device::ptx::mbar_wait_parity(&sm.w_full, 0);
        trace(p, 3);
        tc_fence_after();
        // hc_boundary_ks's issue order: the first accumulator group over every K box, then the rest.
#pragma unroll
        for (int kb = 0; kb < kKB1; ++kb) issue_box_a(kb);
        tc_commit(&sm.d1_full);
#pragma unroll
        for (int kb = 0; kb < kKB1; ++kb) issue_box(kb, false);
      }
    }
    __syncwarp();
  } else if (warp == 1) {
    if (lane == 0) {
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      device::ptx::mbar_arrive_expect_tx(&sm.wu_full, kKB2 * kWBox2);
      for (int kb = kP2T ? kWuEarly : 0; kb < kKB2; ++kb) {
        tma_2d(smem_u32(sm.w + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
      }
    }
    __syncwarp();
  }

  // ---- drain 1
  if constexpr (kSwapD) {
    // TMEM tile t (columns [64 t, 64 t + 64)), lane = W row 128 t + lane: output o, columns = the tile's 64 rows.
    // Work unit = (tile, 16-row quarter) of one 32-lane band; bands 0-1 hold 3 tiles (12 units), bands 2-3 two.
    const int band = warp & 3;
    const int slot = warp >> 2;
    const uint32_t tl = taddr + ((band * 32) << 16);
    const int per = band < 2 ? 3 : 2;
    float* pbase = p.ws_p + (static_cast<int64_t>(rt) * kS + s) * kS * kPBlock;
    uint32_t v[3][16];
    int units[3];
#pragma unroll
    for (int u = 0; u < 3; ++u) units[u] = slot * per + u;
    // tile 0/1 units first (d1), then tile 2 (d1b)
    device::ptx::mbar_wait_parity(&sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    if (band < 2 && slot >= 2) device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
    tc_fence_after();
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u < per) {
        const int unit = units[u];
        tc_ld_x16(tl + (unit >> 2) * kRT + (unit & 3) * 16, v[u]);
      }
    }
    uint32_t qv[16];
    if (kNextGate && band == 2) {
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      tc_fence_after();
      tc_ld_x16(tl + 2 * kRT + slot * 16, qv);
    }
    tc_wait_ld();
    if (tid == 128) trace(p, 5);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      if (u < per) {
        const int unit = units[u];
        const int o = (unit >> 2) * 128 + band * 32 + lane;
        float* dst = pbase + o * kRT + (unit & 3) * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q) st_f4(dst + 4 * q, v[u][4 * q], v[u][4 * q + 1], v[u][4 * q + 2], v[u][4 * q + 3]);
      }
    }
    if (kNextGate && band == 2 && lane < kHC) {
      float* dst = p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kHC + lane) * kRT + slot * 16;
#pragma unroll
      for (int q = 0; q < 4; ++q) st_f4(dst + 4 * q, qv[4 * q], qv[4 * q + 1], qv[4 * q + 2], qv[4 * q + 3]);
    }
    tc_fence_before();
  } else {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 16 + lane;
    device::ptx::mbar_wait_parity(quarter == 3 ? &sm.d1b_full : &sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    tc_fence_after();
    const uint32_t tb = taddr + ((band * 32) << 16);
    uint32_t v[80];
    tc_ld_x32(tb + quarter * 80, v);
    tc_ld_x32(tb + quarter * 80 + 32, v + 32);
    tc_ld_x16(tb + quarter * 80 + 64, v + 64);
    uint32_t qv[8];
    if (kNextGate && quarter == 3) tc_ld_x8(tb + kL, qv);
    tc_wait_ld();
    if (tid == 128) trace(p, 5);
    {
      const int hi = lane >> 4;
      const int srow = band * 16 + (lane & 15);
      float* dst = p.ws_p + ((static_cast<int64_t>(rt) * kS + s) * kS + quarter * 10) * kPBlock + hi * 4 * kRT + srow;
      const bool st_ok = row0 + srow < R;
#pragma unroll
      for (int b = 0; b < 10; ++b) {
#pragma unroll
        for (int o = 0; o < 4; ++o) {
          const uint32_t up = __shfl_sync(0xffffffffu, v[8 * b + 4 + o], lane & 15);
          if (st_ok) dst[b * kPBlock + o * kRT] = __uint_as_float(hi ? up : v[8 * b + o]);
        }
      }
    }
    if (lane < 16 && row0 + row < R) {
      if (kNextGate && quarter == 3) {
        *reinterpret_cast<float4*>(p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kRT + row) * kHC) =
            make_float4(__uint_as_float(qv[0]), __uint_as_float(qv[1]), __uint_as_float(qv[2]),
                        __uint_as_float(qv[3]));
      }
    }
    tc_fence_before();
  }
  // Partials and sums of squares are read by bulk TMA (async proxy) in other CTAs.
  if constexpr (kP2T) fence_proxy_async_global();
  __syncthreads();
  if (tid == 0) {
    trace(p, 6);
    signal_add(cb + kCtrP + rt, 1);
    trace(p, 13);
  }

  // ---- phase 2
  if (tid == 0) {
    wait_ctr(cb + kCtrP + rt, kS);
    if constexpr (kP2T) {
      fence_proxy_async_global();
      device::ptx::mbar_arrive_expect_tx(&sm.p_full, kStageBytes + kStageSsBytes);
      // [half][source j][256 floats]: the 40 source blocks of output block s, two 3D boxes (256, 1, 40).
      tma_3d(smem_u32(sm.w), &ws_map, 0, s, rt * kS, &sm.p_full);
      tma_3d(smem_u32(sm.w + kStageBytes / 2), &ws_map, kPBlock / 2, s, rt * kS, &sm.p_full);
      bulk_g2s(smem_u32(sm.w + kStageBytes), p.ws_ss + static_cast<int64_t>(rt) * kS * kRT, kStageSsBytes, &sm.p_full);
    }
  }
  __syncthreads();
  (void)ld_acquire(cb + kCtrP + rt);
  // Epilogue mapping (also used by phase 3): rows band*16 + lane (lane < 16), columns s*64 + quarter*16 + 8u.
  const int ep_band = warp & 3;
  const int ep_quarter = warp >> 2;
  const int ep_row = ep_band * 16 + lane;
  const bool ep_live = lane < 16 && row0 + ep_row < R;
  const int ep_jc0 = s * kCols2 + ep_quarter * 16;
  uint4 xe[kHC][2];
  if constexpr (kEarlyXn) {
    // Every CTA of the row tile wrote its combined slice before signalling barrier 1 (acquired above).
    if (ep_live) {
      const bf16_t* comb = static_cast<const bf16_t*>(p.output);
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          xe[g][u] = __ldcg(
              reinterpret_cast<const uint4*>(comb + static_cast<int64_t>(row0 + ep_row) * kW + g * kH + ep_jc0 + 8 * u));
        }
      }
    }
  }
  if (tid == 0) trace(p, 7);
  {
    const int row = tid & (kRT - 1);
    const int o8 = tid / kRT;
    float pv[kS];
    float sv[kSPG];
    if constexpr (kP2T) {
      device::ptx::mbar_wait_parity(&sm.p_full, 0);
      const float* stage = reinterpret_cast<const float*>(sm.w);
#pragma unroll
      for (int j = 0; j < kS; ++j) pv[j] = stage[(o8 >> 2) * (kS * kPBlock / 2) + j * (kPBlock / 2) + (o8 & 3) * kRT + row];
      if (o8 < kHC) {
#pragma unroll
        for (int j = 0; j < kSPG; ++j) sv[j] = stage[kS * kPBlock + (o8 * kSPG + j) * kRT + row];
      }
    } else {
      const float* src = p.ws_p + ((static_cast<int64_t>(rt) * kS) * kS + s) * kPBlock + o8 * kRT + row;
      constexpr int64_t kSrcStride = static_cast<int64_t>(kS) * kPBlock;
#pragma unroll
      for (int j = 0; j < kS; ++j) pv[j] = __ldcg(src + j * kSrcStride);
      if (o8 < kHC) {
        const float* ssrc = p.ws_ss + (static_cast<int64_t>(rt) * kS + o8 * kSPG) * kRT + row;
#pragma unroll
        for (int j = 0; j < kSPG; ++j) sv[j] = __ldcg(ssrc + j * kRT);
      }
    }
    if (o8 < kHC) {
      float tot_ss = sv[0];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) tot_ss += sv[j];
      constexpr int64_t kHiddenSize = kH;
      sm.rs[row][o8] = math::rsqrt(tot_ss / kHiddenSize + p.eps);
    }
    // The staged partials are consumed (in registers) before the W_up boxes below kWuEarly land over them.
    if constexpr (kP2T) fence_proxy_async_shared();
    __syncthreads();
    if constexpr (kP2T) {
      if (warp == 1 && lane == 0) {
        for (int kb = 0; kb < kWuEarly; ++kb) {
          tma_2d(smem_u32(sm.w + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
        }
      }
    }
    float tot = 0.0f;
#pragma unroll
    for (int g = 0; g < kHC; ++g) {
      float gs = pv[g * kSPG];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, pv[g * kSPG + j]);
      tot = __fmaf_rn(sm.rs[row][g], gs, tot);
    }
    const float v = __fmul_rn(tot, 0.25f);
    const float sig = __frcp_rn(__fadd_rn(expf(-v), 1.0f));
    sm.tb[row][o8] = __float2bfloat16_rn(__fmul_rn(v, sig));
  }
  __syncthreads();
  if constexpr (kLamT) {
    if (tid < kRT && row0 + tid < R) {
      st_relaxed_v4(static_cast<bf16_t*>(p.ws_tl) + static_cast<int64_t>(epoch & 1) * kMaxRows * kL +
                        static_cast<int64_t>(row0 + tid) * kL + s * kOB,
                    *reinterpret_cast<const uint4*>(&sm.tb[tid][0]));
    }
    if (tid == 0) {
      trace(p, 8);
      trace(p, 15);
    }
  } else {
    if (tid < kRT && row0 + tid < R) {
      *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.ws_t) + static_cast<int64_t>(row0 + tid) * kL + s * kOB) =
          *reinterpret_cast<const uint4*>(&sm.tb[tid][0]);
    }
    fence_proxy_async_global();
    __syncthreads();
    if (tid == 0) {
      trace(p, 8);
      signal_add(cb + kCtrT + rt, 1);
      trace(p, 15);
    }
  }
  if constexpr (kNextGate) {
    constexpr int kQPerCta = (kRT * kHC + kS - 1) / kS;
    const int pi = s * kQPerCta + tid;
    if (tid < kQPerCta && pi < kRT * kHC) {
      const int row = pi >> 2;
      const int g2 = pi & 3;
      const int m = row0 + row;
      const float* src = p.ws_q + (static_cast<int64_t>(rt) * kS) * kRT * kHC + (kSwapD ? g2 * kRT + row : row * kHC + g2);
      float qv[kS];
#pragma unroll
      for (int j = 0; j < kS; ++j) qv[j] = __ldcg(src + static_cast<int64_t>(j) * kRT * kHC);
      float tot = 0.0f;
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        float gs = qv[g * kSPG];
#pragma unroll
        for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, qv[g * kSPG + j]);
        tot = __fmaf_rn(sm.rs[row][g], gs, tot);
      }
      if (m < R) p.next_partials[static_cast<int64_t>(m) * kHC + g2] = tot;
    }
  }
  auto discard_partials = [&]() {
    if (p.flags & kFlagDiscard) {
      const int line = ((tid / kRT) * kRT + (warp & 1) * 32);
      for (int j = lane; j < kS; j += 32) {
        discard_l2(p.ws_p + ((static_cast<int64_t>(rt) * kS + j) * kS + s) * kPBlock + line);
      }
    }
  };
  if constexpr (!kLateDiscard) discard_partials();
  if (tid == 64) trace(p, 14);
  device::PDLTriggerSecondary<kUsePDL>();

  if constexpr (kEarlyXn) {
    // sm.rs is complete (phase 2's barriers); same arithmetic as the epilogue's normalization.
    if (ep_live) {
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        const float nf = sm.rs[ep_row][g];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          bf16_t* xb = reinterpret_cast<bf16_t*>(&xe[g][u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float ix = __bfloat162float(xb[e]);
            xb[e] = __float2bfloat16_rn(ix * nf * sm.wn2[g][ep_quarter * 16 + 8 * u + e]);
          }
          if constexpr (kWriteNormed) {
            *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.normed_output) + static_cast<int64_t>(row0 + ep_row) * kW +
                                      g * kH + ep_jc0 + 8 * u) = xe[g][u];
          }
        }
      }
    }
  }
  // ---- phase 3: mix up and gated mean (hc_boundary_ks's)
  auto lam_gather_mma = [&]() {
    // Poll this row tile's t (64 x 320) into the x buffer in the TMA box layout (SW128); rows >= R read as 0.
    const bf16_t* tl = static_cast<const bf16_t*>(p.ws_tl) + static_cast<int64_t>(epoch & 1) * kMaxRows * kL;
    constexpr int kCh = kRT * (kL / 8);
    constexpr int kPer = kCh / kThreads;
    static_assert(kCh % kThreads == 0, "t chunks per thread");
    uint4 tv[kPer];
    bool ok[kPer];
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
      const int j = tid + q * kThreads;
      ok[q] = row0 + j / (kL / 8) >= R;
      tv[q] = make_uint4(0u, 0u, 0u, 0u);
    }
    while (true) {
#pragma unroll
      for (int q = 0; q < kPer; ++q) {
        if (!ok[q]) {
          const int j = tid + q * kThreads;
          tv[q] = ld_relaxed_v4(tl + static_cast<int64_t>(row0 + j / (kL / 8)) * kL + (j % (kL / 8)) * 8);
        }
      }
      bool all = true;
#pragma unroll
      for (int q = 0; q < kPer; ++q) {
        if (!ok[q]) ok[q] = no_sentinel(tv[q]);
        all &= ok[q];
      }
      if (all) break;
    }
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
      const int j = tid + q * kThreads;
      const int r = j / (kL / 8), c8 = j % (kL / 8);
      const int kb = c8 >> 3, cc = c8 & 7;
      *reinterpret_cast<uint4*>(sm.x + kb * kXBox + r * 128 + ((cc ^ (r & 7)) << 4)) = tv[q];
    }
    fence_proxy_async_shared();
    __syncthreads();
    if (tid == 0) trace(p, 9);
    if (warp == 0 && lane == 0) {
      device::ptx::mbar_wait_parity(&sm.wu_full, 0);
      trace(p, 10);
      tc_fence_after();
      constexpr uint32_t idesc = idesc_bf16(kRT, kLog2 / 2);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int kb = 0; kb < kKB2; ++kb) {
          const uint64_t dt = smem_desc(smem_u32(sm.x + kb * kXBox));
          const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox2 + half * (kLog2 / 2) * 128));
#pragma unroll
          for (int k = 0; k < kBK / 16; ++k) {
            tc_mma(taddr + half * (kLog2 / 2), dt + 2 * k, dw + 2 * k, idesc, (kb | k) != 0);
          }
        }
        tc_commit(half == 0 ? &sm.d2_full : &sm.d2b_full);
      }
    }
    __syncwarp();
  };
  if (kLamT) {
  } else if (warp == 2 && lane == 0) {
    wait_ctr(cb + kCtrT + rt, kS);
    trace(p, 9);
    fence_proxy_async_global();
    device::ptx::mbar_arrive_expect_tx(&sm.t_full, kXBytes);
    for (int kb = 0; kb < kKB2; ++kb) {
      tma_2d(smem_u32(sm.x + kb * kXBox), &t_map, kb * kBK, row0, &sm.t_full);
    }
  } else if (warp == 0 && lane == 0) {
    device::ptx::mbar_wait_parity(&sm.wu_full, 0);
    device::ptx::mbar_wait_parity(&sm.t_full, 0);
    trace(p, 10);
    tc_fence_after();
    constexpr uint32_t idesc = idesc_bf16(kRT, kLog2 / 2);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int kb = 0; kb < kKB2; ++kb) {
        const uint64_t dt = smem_desc(smem_u32(sm.x + kb * kXBox));
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox2 + half * (kLog2 / 2) * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) {
          tc_mma(taddr + half * (kLog2 / 2), dt + 2 * k, dw + 2 * k, idesc, (kb | k) != 0);
        }
      }
      tc_commit(half == 0 ? &sm.d2_full : &sm.d2b_full);
    }
  }
  __syncwarp();
  {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 16 + lane;
    const int m = row0 + row;
    const bool live = lane < 16 && m < R;
    const int jc0 = s * kCols2 + quarter * 16;
    const bf16_t* comb = static_cast<const bf16_t*>(p.output);
    uint4 xn[kHC][2];
    uint4 mine[kHC];
    if constexpr (kEarlyXn) {
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
#pragma unroll
        for (int u = 0; u < 2; ++u) xn[g][u] = xe[g][u];
      }
      if constexpr (kLamT) lam_gather_mma();
    } else if constexpr (kXn32) {
      const int r16 = lane & 15;
      const int uu = lane >> 4;
      const int mrow = row0 + band * 16 + r16;
      const bool lv = mrow < R;
      if (lv) {
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
          mine[g] = __ldcg(reinterpret_cast<const uint4*>(comb + static_cast<int64_t>(mrow) * kW + g * kH + jc0 + 8 * uu));
        }
      }
      if constexpr (kLamT) lam_gather_mma();
      if (lv) {
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
          const float nf = sm.rs[band * 16 + r16][g];
          bf16_t* xb = reinterpret_cast<bf16_t*>(&mine[g]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float ix = __bfloat162float(xb[e]);
            xb[e] = __float2bfloat16_rn(ix * nf * sm.wn2[g][quarter * 16 + 8 * uu + e]);
          }
          if constexpr (kWriteNormed) {
            *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.normed_output) + static_cast<int64_t>(mrow) * kW + g * kH +
                                      jc0 + 8 * uu) = mine[g];
          }
        }
      }
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        uint4 up;
        up.x = __shfl_down_sync(0xffffffffu, mine[g].x, 16);
        up.y = __shfl_down_sync(0xffffffffu, mine[g].y, 16);
        up.z = __shfl_down_sync(0xffffffffu, mine[g].z, 16);
        up.w = __shfl_down_sync(0xffffffffu, mine[g].w, 16);
        xn[g][0] = mine[g];
        xn[g][1] = up;
      }
    } else {
      if (live) {
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            xn[g][u] = __ldcg(reinterpret_cast<const uint4*>(comb + static_cast<int64_t>(m) * kW + g * kH + jc0 + 8 * u));
          }
        }
      }
      if constexpr (kLamT) lam_gather_mma();
      if (live) {
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
          const float nf = sm.rs[row][g];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            bf16_t* xb = reinterpret_cast<bf16_t*>(&xn[g][u]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float ix = __bfloat162float(xb[e]);
              xb[e] = __float2bfloat16_rn(ix * nf * sm.wn2[g][quarter * 16 + 8 * u + e]);
            }
            if constexpr (kWriteNormed) {
              *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.normed_output) + static_cast<int64_t>(m) * kW + g * kH +
                                        jc0 + 8 * u) = xn[g][u];
            }
          }
        }
      }
    }
    const bool use_tanh = (p.flags & kFlagTanh) != 0;
    if constexpr (kLateDiscard) discard_partials();
    if (tid == 128) trace(p, 19);
    device::ptx::mbar_wait_parity(quarter < 2 ? &sm.d2_full : &sm.d2b_full, 0);
    tc_fence_after();
    if (tid == 128) trace(p, 11);
    if (tid == 384) trace(p, 16);
    bf16_t* out = static_cast<bf16_t*>(p.mixed) + static_cast<int64_t>(m) * kH + jc0;
    if constexpr (kEpiSplit) {
      uint32_t v0[32], v1[32];
      tc_ld_x32(taddr + ((band * 32) << 16) + quarter * 64, v0);
      tc_ld_x32(taddr + ((band * 32) << 16) + quarter * 64 + 32, v1);
      tc_wait_ld();
      uint32_t vv[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const uint32_t hi = __shfl_up_sync(0xffffffffu, v1[i], 16);
        vv[i] = lane < 16 ? v0[i] : hi;
      }
      const int uu = lane >> 4;
      const int mrow = row0 + band * 16 + (lane & 15);
      if (mrow < R) {
        uint4 o;
        bf16_t* ob = reinterpret_cast<bf16_t*>(&o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float sg[kHC], x[kHC];
#pragma unroll
          for (int g = 0; g < kHC; ++g) {
            const float logit = round_bf16(__uint_as_float(vv[4 * e + g]));
            if constexpr (kTanhT) {
              sg[g] = sigmoid_tanh(logit);
            } else {
              sg[g] = use_tanh ? sigmoid_tanh(logit) : sigmoid_triton(logit);
            }
            x[g] = __bfloat162float(reinterpret_cast<const bf16_t*>(&mine[g])[e]);
          }
          float total = __fadd_rn(__fmul_rn(sg[0], x[0]), __fmul_rn(sg[1], x[1]));
          total = __fmaf_rn(sg[2], x[2], total);
          total = __fmaf_rn(sg[3], x[3], total);
          ob[e] = __float2bfloat16_rn(__fmul_rn(total, 0.25f));
        }
        *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.mixed) + static_cast<int64_t>(mrow) * kH + jc0 + 8 * uu) = o;
      }
    }
#pragma unroll
    for (int u = 0; u < (kEpiSplit ? 0 : 2); ++u) {
      uint32_t v[32];
      tc_ld_x32(taddr + ((band * 32) << 16) + quarter * 64 + 32 * u, v);
      tc_wait_ld();
      if (live) {
        uint4 o;
        bf16_t* ob = reinterpret_cast<bf16_t*>(&o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float sg[kHC], x[kHC];
#pragma unroll
          for (int g = 0; g < kHC; ++g) {
            const float logit = round_bf16(__uint_as_float(v[4 * e + g]));
            if constexpr (kTanhT) {
              sg[g] = sigmoid_tanh(logit);
            } else {
              sg[g] = use_tanh ? sigmoid_tanh(logit) : sigmoid_triton(logit);
            }
            x[g] = __bfloat162float(reinterpret_cast<const bf16_t*>(&xn[g][u])[e]);
          }
          float total = __fadd_rn(__fmul_rn(sg[0], x[0]), __fmul_rn(sg[1], x[1]));
          total = __fmaf_rn(sg[2], x[2], total);
          total = __fmaf_rn(sg[3], x[3], total);
          ob[e] = __float2bfloat16_rn(__fmul_rn(total, 0.25f));
        }
        *reinterpret_cast<uint4*>(out + 8 * u) = o;
      }
    }
    if (tid == 128) trace(p, 17);
    if (tid == 384) trace(p, 18);
    tc_fence_before();
  }

  __syncthreads();
  if (tid == 0) trace(p, 12);
  if (warp == 0) {
    tc_fence_after();
    tc_dealloc(taddr, kTmemCols);
  }

  if constexpr (kFast) {
    if (tid == 0) trace(p, 20);
  } else if (tid == 0) {
    __threadfence();
    const int done = atomicAdd(&p.ctr[kCtrExit], 1);
    if (done == G - 1) {
      __threadfence();
      const int n_rt = (R + kRT - 1) / kRT;
      for (int i = 0; i < n_rt; ++i) {
        p.ctr[kCtrP + i] = 0;
        p.ctr[kCtrT + i] = 0;
      }
      p.ctr[kCtrExit] = 0;
      __threadfence();
    }
    trace(p, 20);
  }
}

inline CUtensorMap make_map(const void* base, uint64_t cols, uint64_t rows, uint64_t row_stride_bytes,
                            uint32_t box_cols, uint32_t box_rows) {
  CUtensorMap map{};
  uint64_t dim[2] = {cols, rows};
  uint64_t stride[1] = {row_stride_bytes};
  uint32_t box[2] = {box_cols, box_rows};
  uint32_t elem_stride[2] = {1, 1};
  const CUresult res = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dim, stride, box, elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "hc_boundary_k37: cuTensorMapEncodeTiled failed");
  return map;
}

// ---------------------------------------------------------------------------------------------- wide row tiles
// Rows past kMaxRows: the 5 x 40 grid stays resident because a row tile holds up to 128 rows (tile_rows, a multiple
// of 8, the rows split evenly over the tiles) and its MMAs run at M = 128. Same arithmetic and reduction orders as
// the 64-row kernel, so every output is hc_boundary_ks's bits; only the schedule and the scratch layout differ:
// the down operand ring holds 3 of the 4 K boxes, the partials are [row][output] (16-byte stores), phase 2 reads
// them directly (no staging) and the t boxes share the W_up buffer's tail and the ring.
constexpr int kRTW = 128;
constexpr int kMaxRTW = kMaxRT;            // 5 tiles x 40 CTAs: 200 resident CTAs; also the counter range
constexpr int kMaxRowsW = kMaxRTW * kRTW;  // 640
constexpr int kPBlockW = kRTW * kOB;       // 1024 floats per (row tile, source slice, output block)
constexpr int kXBoxW = kRTW * 128;         // one 64-column K box of 128 rows
constexpr int kXSlotsW = 3;
constexpr int kWuBytes = kKB2 * kWBox2;    // 163840: the W_up tile; t boxes start right after it
constexpr int kNbW = ((kL - 256 + kNQ) + 15) / 16 * 16;  // 80: M = 128 takes N in steps of 16
static_assert(kNbW - (kL - 256 + kNQ) <= kNQ, "the padded N reads at most kNQ rows past the box");
constexpr int kQPerCtaW = (kRTW * kHC + kS - 1) / kS;    // 13

struct alignas(1024) SmemW {
  alignas(1024) uint8_t w[kWBytes];
  alignas(1024) uint8_t x[kXSlotsW * kXBoxW];
  float wn2[kHC][kCols2];
  float rs[kRTW][kHC];
  alignas(16) bf16_t tb[kRTW][kOB];
  uint64_t w_full;
  uint64_t d1_full;
  uint64_t d1b_full;
  uint64_t wu_full;
  uint64_t d2_full;
  uint64_t x_free;
  uint64_t x_full[kKB1];
  uint64_t t_full[kKB2];
  uint64_t t_free[kKB2];
  uint32_t taddr;
  int bank;
};
constexpr int kXEndW = static_cast<int>(offsetof(SmemW, x)) + kXSlotsW * kXBoxW;

// t boxes resident at once (3..5): box kb lands in slot kb % n, a slot holding [tile_rows, 64] bf16 from the end of
// W_up; every slot lies before the misc fields, and the M = 128 MMA's 128-row read stays inside the struct.
SGL_DEVICE int t_slots_w(int trb) {
  const int box = trb * 128;
  const int by_write = (kXEndW - kWuBytes) / box;
  const int by_read = 1 + (static_cast<int>(sizeof(SmemW)) - kXBoxW - kWuBytes) / box;
  const int n = by_write < by_read ? by_write : by_read;
  return n < kKB2 ? n : kKB2;
}

template <bool kUsePDL, bool kNextGate, bool kWriteNormed, int kVar>
__global__ __launch_bounds__(kThreads, 1) void hc_boundary_k37w_kernel(
    const __grid_constant__ CUtensorMap wd_map,
    const __grid_constant__ CUtensorMap wu_map,
    const __grid_constant__ CUtensorMap t_map,
    const __grid_constant__ CUtensorMap inj_map,
    const Params __grid_constant__ p) {
  using namespace device;
  using Float2 = packed_t<bf16_t>;
  constexpr bool kTanhT = (kVar & kVarTanh) != 0;
  constexpr bool kPoll = (kVar & kVarPoll) != 0;
  constexpr bool kFast = (kVar & kVarFast) != 0;
  auto wait_ctr = [&](const int* c, int target) {
    if constexpr (kPoll) {
      wait_ge_relaxed(c, target);
    } else {
      wait_ge(c, target);
    }
  };
  extern __shared__ __align__(1024) uint8_t hcks_smem_raw[];
  SmemW& sm = *reinterpret_cast<SmemW*>(hcks_smem_raw + ((1024u - (smem_u32(hcks_smem_raw) & 1023u)) & 1023u));

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int G = gridDim.x;
  const int cta = blockIdx.x;
  const int rt = cta / kS;
  const int s = cta % kS;
  const int branch = s / kSPG;
  const int k0 = s * kKS;
  const int kh0 = k0 - branch * kH;
  const int R = p.rows;
  const int TRb = p.tile_rows;
  const int row0 = rt * TRb;
  constexpr uint32_t kW1Bytes = kKB1 * (kNextGate ? kWBox1 : kL * 128);

  if (tid == 0) trace(p, 0);
  if (warp == 0) {
    tc_alloc(smem_u32(&sm.taddr), kTmemCols);
    tc_relinquish();
  } else if (warp == 1 && lane == 0) {
    device::ptx::mbar_init(&sm.w_full, 1);
    device::ptx::mbar_init(&sm.d1_full, 1);
    device::ptx::mbar_init(&sm.d1b_full, 1);
    device::ptx::mbar_init(&sm.wu_full, 1);
    device::ptx::mbar_init(&sm.d2_full, 1);
    device::ptx::mbar_init(&sm.x_free, 1);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) device::ptx::mbar_init(&sm.x_full[i], kThreads / 32);
#pragma unroll
    for (int i = 0; i < kKB2; ++i) {
      device::ptx::mbar_init(&sm.t_full[i], 1);
      device::ptx::mbar_init(&sm.t_free[i], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    prefetch_tensormap(&wd_map);
    prefetch_tensormap(&wu_map);
    prefetch_tensormap(&t_map);
    if constexpr (kNextGate) prefetch_tensormap(&inj_map);
    device::ptx::mbar_arrive_expect_tx(&sm.w_full, kW1Bytes);
    for (int kb = 0; kb < kKB1; ++kb) {
      tma_2d(smem_u32(sm.w + kb * kWBox1), &wd_map, k0 + kb * kBK, 0, &sm.w_full);
      tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 64), &wd_map, k0 + kb * kBK, kL / 2, &sm.w_full);
      if constexpr (kNextGate) tma_2d(smem_u32(sm.w + kb * kWBox1 + kL * 128), &inj_map, k0 + kb * kBK, 0, &sm.w_full);
    }
    for (int kb = 0; kb < kKB2; ++kb) prefetch_l2_2d(&wu_map, kb * kBK, s * kLog2);
  }
  const bf16_t* nw = static_cast<const bf16_t*>(p.norm_weight);
  if (tid < kHC * kCols2) {
    const int g = tid / kCols2, c = tid % kCols2;
    sm.wn2[g][c] = 1.0f + __bfloat162float(nw[g * kH + s * kCols2 + c]);
  }
  const int prow = tid >> 3;
  const int cg = tid & 7;
  Vec8 w_vec[kKB1];
  {
    const auto wp = reinterpret_cast<const Vec8*>(nw + k0);
#pragma unroll
    for (int i = 0; i < kKB1; ++i) w_vec[i] = wp[cg + 8 * i];
  }
  __syncthreads();
  const uint32_t taddr = sm.taddr;
  device::PDLWaitPrimary<kUsePDL>();
  if (tid == 0) trace(p, 1);

  // Down MMAs of K box kb from ring slot kb % 3: [0, 256) then the rest, the per-accumulator K order of
  // hc_boundary_ks (kb, k ascending). Columns 328..335 of the padded group are never read.
  auto issue_box = [&](int kb) {
    const uint64_t dx = smem_desc(smem_u32(sm.x + (kb % kXSlotsW) * kXBoxW));
    constexpr uint32_t idesc_a = idesc_bf16(kRTW, 256);
    constexpr uint32_t idesc_b = idesc_bf16(kRTW, kNextGate ? kNbW : kL - 256);
    const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox1));
#pragma unroll
    for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr, dx + 2 * k, dw + 2 * k, idesc_a, (kb | k) != 0);
    if (kb == kKB1 - 1) tc_commit(&sm.d1_full);
    const uint64_t dw2 = smem_desc(smem_u32(sm.w + kb * kWBox1 + 256 * 128));
#pragma unroll
    for (int k = 0; k < kBK / 16; ++k) tc_mma(taddr + 256, dx + 2 * k, dw2 + 2 * k, idesc_b, (kb | k) != 0);
    if (kb == kKB1 - 1) tc_commit(&sm.d1b_full);
    if (kb == 0) tc_commit(&sm.x_free);
  };

  // ---- phase 1: combine, sums of squares, down operand (rows prow and prow + 64 of the tile)
  {
    constexpr int64_t kHcCount = kHC;
    int m[2];
    bool valid[2];
    Vec8 r_vec[2][kKB1], y_vec[2][kKB1];
    float a[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      m[h] = row0 + prow + 64 * h;
      valid[h] = prow + 64 * h < TRb && m[h] < R;
      a[h] = 0.0f;
      if (valid[h]) {
        const auto rp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.residual) +
                                                      static_cast<int64_t>(m[h]) * kW + k0);
        const auto yp = reinterpret_cast<const Vec8*>(static_cast<const bf16_t*>(p.block_output) +
                                                      static_cast<int64_t>(m[h]) * kH + kh0);
#pragma unroll
        for (int i = 0; i < kKB1; ++i) {
          r_vec[h][i] = rp[cg + 8 * i];
          y_vec[h][i] = yp[cg + 8 * i];
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (valid[h]) {
        const float total = p.partials[static_cast<int64_t>(m[h]) * kHcCount + branch];
        a[h] = 2.0f / (1.0f + math::exp(-total / kHcCount));
      }
    }
    if constexpr (kFast) {
      if (tid == 0) {
        int e;
        asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(e) : "l"(p.ctr + kCtrEpoch) : "memory");
        sm.bank = e;
      }
    }
    float ss[2] = {0.0f, 0.0f};
    int issued = 0;
    bool w_ok = false;
#pragma unroll
    for (int i = 0; i < kKB1; ++i) {
      // Box 3 reuses slot 0 once box 0's MMAs are done.
      if (i == kXSlotsW) device::ptx::mbar_wait_parity(&sm.x_free, 0);
      uint8_t* xs = sm.x + (i % kXSlotsW) * kXBoxW;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int lr = prow + 64 * h;
        Vec8 xw_vec;
        if (valid[h]) {
          Vec8 out_vec;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [rx, ry] = cast<fp32x2_t>(r_vec[h][i][e]);
            const auto [yx, yy] = cast<fp32x2_t>(y_vec[h][i][e]);
            out_vec[e] = cast<Float2>(fp32x2_t{rx + a[h] * yx, ry + a[h] * yy});
          }
          reinterpret_cast<Vec8*>(static_cast<bf16_t*>(p.output) + static_cast<int64_t>(m[h]) * kW + k0)[cg + 8 * i] =
              out_vec;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const auto [x0, x1] = cast<fp32x2_t>(out_vec[e]);
            const auto [w0, w1] = cast<fp32x2_t>(w_vec[i][e]);
            ss[h] = __fmaf_rn(x0, x0, ss[h]);
            ss[h] = __fmaf_rn(x1, x1, ss[h]);
            xw_vec[e] = cast<Float2>(fp32x2_t{__fmul_rn(x0, 1.0f + w0), __fmul_rn(x1, 1.0f + w1)});
          }
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) xw_vec[e] = cast<Float2>(fp32x2_t{0.0f, 0.0f});
        }
        *reinterpret_cast<Vec8*>(xs + lr * 128 + ((cg ^ (lr & 7)) << 4)) = xw_vec;
      }
      fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) mbar_arrive1(&sm.x_full[i]);
      if (warp == 0) {
        if (lane == 0) {
          if (!w_ok) w_ok = mbar_test(&sm.w_full, 0);
          while (w_ok && issued <= i && mbar_test(&sm.x_full[issued], 0)) {
            if (issued == 0) trace(p, 3);
            tc_fence_after();
            issue_box(issued);
            ++issued;
          }
          if (i == kXSlotsW - 1 && issued == 0) {
            // Box 3 waits on box 0's MMAs: issue it now.
            device::ptx::mbar_wait_parity(&sm.w_full, 0);
            device::ptx::mbar_wait_parity(&sm.x_full[0], 0);
            trace(p, 3);
            tc_fence_after();
            issue_box(0);
            issued = 1;
          }
        }
        __syncwarp();
      }
    }
    if (warp == 0) {
      if (lane == 0) {
        device::ptx::mbar_wait_parity(&sm.w_full, 0);
        while (issued < kKB1) {
          device::ptx::mbar_wait_parity(&sm.x_full[issued], 0);
          tc_fence_after();
          issue_box(issued);
          ++issued;
        }
      }
      __syncwarp();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) ss[h] += __shfl_xor_sync(0xffffffffu, ss[h], off);
      if (cg == 0) p.ws_ss[(static_cast<int64_t>(rt) * kS + s) * kRTW + prow + 64 * h] = ss[h];
    }
  }
  __syncthreads();
  if (tid == 0) trace(p, 2);
  const int epoch = kFast ? sm.bank : 0;
  int* const cb = p.ctr + (kFast ? (epoch & 1) * kCtrBank : 0);
  if constexpr (kFast) {
    if (warp == 3 && lane == 0) {
      const int old = atom_add_acq_rel(cb + kCtrArrive, 1);
      if (old == G - 1) asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p.ctr + kCtrEpoch), "r"(epoch + 1) : "memory");
      if (cta == 0) {
        int* ob = p.ctr + ((epoch & 1) ^ 1) * kCtrBank;
#pragma unroll
        for (int i = 0; i < kMaxRT; ++i) {
          ob[kCtrP + i] = 0;
          ob[kCtrT + i] = 0;
        }
        ob[kCtrArrive] = 0;
      }
    }
  }
  if (warp == 1) {
    if (lane == 0) {
      // The W_down slice is consumed: the W_up tile goes in its place.
      device::ptx::mbar_wait_parity(&sm.d1b_full, 0);
      device::ptx::mbar_arrive_expect_tx(&sm.wu_full, kWuBytes);
      for (int kb = 0; kb < kKB2; ++kb) tma_2d(smem_u32(sm.w + kb * kWBox2), &wu_map, kb * kBK, s * kLog2, &sm.wu_full);
    }
    __syncwarp();
  }

  // ---- drain 1: lane = row (M = 128); partials [row][8 outputs] per (source, output block), 16-byte stores
  {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 32 + lane;
    device::ptx::mbar_wait_parity(quarter == 3 ? &sm.d1b_full : &sm.d1_full, 0);
    if (tid == 128) trace(p, 4);
    tc_fence_after();
    const uint32_t tl = taddr + ((band * 32) << 16);
    uint32_t v[80];
    tc_ld_x32(tl + quarter * 80, v);
    tc_ld_x32(tl + quarter * 80 + 32, v + 32);
    tc_ld_x16(tl + quarter * 80 + 64, v + 64);
    uint32_t qv[8];
    if (kNextGate && quarter == 3) tc_ld_x8(tl + kL, qv);
    tc_wait_ld();
    if (tid == 128) trace(p, 5);
    if (row < TRb && row0 + row < R) {
      float* dst = p.ws_p + ((static_cast<int64_t>(rt) * kS + s) * kS + quarter * 10) * kPBlockW + row * kOB;
#pragma unroll
      for (int b = 0; b < 10; ++b) {
        st_f4(dst + b * kPBlockW, v[8 * b], v[8 * b + 1], v[8 * b + 2], v[8 * b + 3]);
        st_f4(dst + b * kPBlockW + 4, v[8 * b + 4], v[8 * b + 5], v[8 * b + 6], v[8 * b + 7]);
      }
      if (kNextGate && quarter == 3) {
        *reinterpret_cast<float4*>(p.ws_q + ((static_cast<int64_t>(rt) * kS + s) * kRTW + row) * kHC) =
            make_float4(__uint_as_float(qv[0]), __uint_as_float(qv[1]), __uint_as_float(qv[2]),
                        __uint_as_float(qv[3]));
      }
    }
    tc_fence_before();
  }
  __syncthreads();
  if (tid == 0) {
    trace(p, 6);
    signal_add(cb + kCtrP + rt, 1);
    trace(p, 13);
  }

  // ---- phase 2: thread (row, q) reduces outputs 2q, 2q + 1 of this CTA's block and branch q's inverse RMS
  if (tid == 0) wait_ctr(cb + kCtrP + rt, kS);
  __syncthreads();
  (void)ld_acquire(cb + kCtrP + rt);
  if (tid == 0) trace(p, 7);
  {
    const int row = tid >> 2;
    const int q = tid & 3;
    const bool live = row < TRb && row0 + row < R;
    float2 pv[kS];
    if (live) {
      const float* src = p.ws_p + ((static_cast<int64_t>(rt) * kS) * kS + s) * kPBlockW + row * kOB + 2 * q;
      constexpr int64_t kSrcStride = static_cast<int64_t>(kS) * kPBlockW;
#pragma unroll
      for (int j = 0; j < kS; ++j) pv[j] = __ldcg(reinterpret_cast<const float2*>(src + j * kSrcStride));
      float sv[kSPG];
      const float* ssrc = p.ws_ss + (static_cast<int64_t>(rt) * kS + q * kSPG) * kRTW + row;
#pragma unroll
      for (int j = 0; j < kSPG; ++j) sv[j] = __ldcg(ssrc + j * kRTW);
      float tot_ss = sv[0];
#pragma unroll
      for (int j = 1; j < kSPG; ++j) tot_ss += sv[j];
      constexpr int64_t kHiddenSize = kH;
      sm.rs[row][q] = math::rsqrt(tot_ss / kHiddenSize + p.eps);
    }
    __syncthreads();
    if (live) {
#pragma unroll
      for (int o = 0; o < 2; ++o) {
        float tot = 0.0f;
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
          float gs = o ? pv[g * kSPG].y : pv[g * kSPG].x;
#pragma unroll
          for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, o ? pv[g * kSPG + j].y : pv[g * kSPG + j].x);
          tot = __fmaf_rn(sm.rs[row][g], gs, tot);
        }
        const float v = __fmul_rn(tot, 0.25f);
        const float sig = __frcp_rn(__fadd_rn(expf(-v), 1.0f));
        sm.tb[row][2 * q + o] = __float2bfloat16_rn(__fmul_rn(v, sig));
      }
    }
  }
  __syncthreads();
  if (tid < TRb && row0 + tid < R) {
    *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.ws_t) + static_cast<int64_t>(row0 + tid) * kL + s * kOB) =
        *reinterpret_cast<const uint4*>(&sm.tb[tid][0]);
  }
  fence_proxy_async_global();
  __syncthreads();
  if (tid == 0) {
    trace(p, 8);
    signal_add(cb + kCtrT + rt, 1);
    trace(p, 15);
  }
  if constexpr (kNextGate) {
    const int pi = s * kQPerCtaW + tid;
    if (tid < kQPerCtaW && pi < TRb * kHC) {
      const int row = pi >> 2;
      const int g2 = pi & 3;
      const int m = row0 + row;
      if (m < R) {
        const float* src = p.ws_q + (static_cast<int64_t>(rt) * kS) * kRTW * kHC + row * kHC + g2;
        float qv[kS];
#pragma unroll
        for (int j = 0; j < kS; ++j) qv[j] = __ldcg(src + static_cast<int64_t>(j) * kRTW * kHC);
        float tot = 0.0f;
#pragma unroll
        for (int g = 0; g < kHC; ++g) {
          float gs = qv[g * kSPG];
#pragma unroll
          for (int j = 1; j < kSPG; ++j) gs = __fadd_rn(gs, qv[g * kSPG + j]);
          tot = __fmaf_rn(sm.rs[row][g], gs, tot);
        }
        p.next_partials[static_cast<int64_t>(m) * kHC + g2] = tot;
      }
    }
  }
  if (p.flags & kFlagDiscard) {
    // This CTA's consumed partial blocks: 40 sources x 32 lines.
    for (int i = tid; i < kS * (kPBlockW / 32); i += kThreads) {
      const int j = i / (kPBlockW / 32);
      const int l = i % (kPBlockW / 32);
      discard_l2(p.ws_p + ((static_cast<int64_t>(rt) * kS + j) * kS + s) * kPBlockW + l * 32);
    }
  }
  if (tid == 64) trace(p, 14);
  device::PDLTriggerSecondary<kUsePDL>();

  // ---- phase 3: mix up (M = 128, two N = 128 halves interleaved per K box) and gated mean
  const int nsl = t_slots_w(TRb);
  auto t_slot = [&](int kb) { return sm.w + kWuBytes + (kb % nsl) * (TRb * 128); };
  if (warp == 2 && lane == 0) {
    wait_ctr(cb + kCtrT + rt, kS);
    trace(p, 9);
    fence_proxy_async_global();
    for (int kb = 0; kb < kKB2; ++kb) {
      if (kb >= nsl) device::ptx::mbar_wait_parity(&sm.t_free[kb - nsl], 0);
      device::ptx::mbar_arrive_expect_tx(&sm.t_full[kb], TRb * 128);
      tma_2d(smem_u32(t_slot(kb)), &t_map, kb * kBK, row0, &sm.t_full[kb]);
    }
  } else if (warp == 0 && lane == 0) {
    device::ptx::mbar_wait_parity(&sm.wu_full, 0);
    constexpr uint32_t idesc = idesc_bf16(kRTW, kLog2 / 2);
    for (int kb = 0; kb < kKB2; ++kb) {
      device::ptx::mbar_wait_parity(&sm.t_full[kb], 0);
      if (kb == 0) trace(p, 10);
      tc_fence_after();
      const uint64_t dt = smem_desc(smem_u32(t_slot(kb)));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint64_t dw = smem_desc(smem_u32(sm.w + kb * kWBox2 + half * (kLog2 / 2) * 128));
#pragma unroll
        for (int k = 0; k < kBK / 16; ++k) {
          tc_mma(taddr + half * (kLog2 / 2), dt + 2 * k, dw + 2 * k, idesc, (kb | k) != 0);
        }
      }
      if (kb + nsl < kKB2) tc_commit(&sm.t_free[kb]);
    }
    tc_commit(&sm.d2_full);
  }
  __syncwarp();
  {
    const int band = warp & 3;
    const int quarter = warp >> 2;
    const int row = band * 32 + lane;
    const int m = row0 + row;
    const bool live = row < TRb && m < R;
    const int jc0 = s * kCols2 + quarter * 16;
    const bf16_t* comb = static_cast<const bf16_t*>(p.output);
    uint4 xn[kHC][2];
    if (live) {
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          xn[g][u] = __ldcg(reinterpret_cast<const uint4*>(comb + static_cast<int64_t>(m) * kW + g * kH + jc0 + 8 * u));
        }
      }
#pragma unroll
      for (int g = 0; g < kHC; ++g) {
        const float nf = sm.rs[row][g];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          bf16_t* xb = reinterpret_cast<bf16_t*>(&xn[g][u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float ix = __bfloat162float(xb[e]);
            xb[e] = __float2bfloat16_rn(ix * nf * sm.wn2[g][quarter * 16 + 8 * u + e]);
          }
          if constexpr (kWriteNormed) {
            *reinterpret_cast<uint4*>(static_cast<bf16_t*>(p.normed_output) + static_cast<int64_t>(m) * kW + g * kH +
                                      jc0 + 8 * u) = xn[g][u];
          }
        }
      }
    }
    const bool use_tanh = (p.flags & kFlagTanh) != 0;
    if (tid == 128) trace(p, 19);
    device::ptx::mbar_wait_parity(&sm.d2_full, 0);
    tc_fence_after();
    if (tid == 128) trace(p, 11);
    bf16_t* out = static_cast<bf16_t*>(p.mixed) + static_cast<int64_t>(m) * kH + jc0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t v[32];
      tc_ld_x32(taddr + ((band * 32) << 16) + quarter * 64 + 32 * u, v);
      tc_wait_ld();
      if (live) {
        uint4 o;
        bf16_t* ob = reinterpret_cast<bf16_t*>(&o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float sg[kHC], x[kHC];
#pragma unroll
          for (int g = 0; g < kHC; ++g) {
            const float logit = round_bf16(__uint_as_float(v[4 * e + g]));
            if constexpr (kTanhT) {
              sg[g] = sigmoid_tanh(logit);
            } else {
              sg[g] = use_tanh ? sigmoid_tanh(logit) : sigmoid_triton(logit);
            }
            x[g] = __bfloat162float(reinterpret_cast<const bf16_t*>(&xn[g][u])[e]);
          }
          float total = __fadd_rn(__fmul_rn(sg[0], x[0]), __fmul_rn(sg[1], x[1]));
          total = __fmaf_rn(sg[2], x[2], total);
          total = __fmaf_rn(sg[3], x[3], total);
          ob[e] = __float2bfloat16_rn(__fmul_rn(total, 0.25f));
        }
        *reinterpret_cast<uint4*>(out + 8 * u) = o;
      }
    }
    if (tid == 128) trace(p, 17);
    tc_fence_before();
  }

  __syncthreads();
  if (tid == 0) trace(p, 12);
  if (warp == 0) {
    tc_fence_after();
    tc_dealloc(taddr, kTmemCols);
  }
  if constexpr (kFast) {
    if (tid == 0) trace(p, 20);
  } else if (tid == 0) {
    __threadfence();
    const int done = atomicAdd(&p.ctr[kCtrExit], 1);
    if (done == G - 1) {
      __threadfence();
      const int n_rt = (R + TRb - 1) / TRb;
      for (int i = 0; i < n_rt; ++i) {
        p.ctr[kCtrP + i] = 0;
        p.ctr[kCtrT + i] = 0;
      }
      p.ctr[kCtrExit] = 0;
      __threadfence();
    }
    trace(p, 20);
  }
}

}  // namespace hck37

template <bool kUsePDL, bool kNextGate, bool kWriteNormed, int kVar>
struct HcBoundaryK37Kernel {
  static constexpr auto kernel = hck37::hc_boundary_k37_kernel<kUsePDL, kNextGate, kWriteNormed, kVar>;
  static constexpr auto kernel_w = hck37::hc_boundary_k37w_kernel<kUsePDL, kNextGate, kWriteNormed, kVar>;
  static constexpr int kSmem = sizeof(hck37::Smem) + 1024;
  static constexpr int kSmemW = sizeof(hck37::SmemW) + 1024;
  static_assert(kSmem <= hck37::kSmemCap, "shared memory");
  static_assert(kSmemW <= hck37::kSmemCap, "shared memory (wide)");

  template <bool kWide>
  static int resident_ctas() {
    static int cached = 0;
    if (cached == 0) {
      const auto k = [] {
        if constexpr (kWide) {
          return kernel_w;
        } else {
          return kernel;
        }
      }();
      constexpr int smem = kWide ? kSmemW : kSmem;
      host::RuntimeCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                         "hc_boundary_k37: smem attribute");
      int per_sm = 0;
      host::RuntimeCheck(
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, hck37::kThreads, smem) == cudaSuccess,
          "hc_boundary_k37: occupancy");
      int dev = 0, sms = 0;
      host::RuntimeCheck(cudaGetDevice(&dev) == cudaSuccess, "hc_boundary_k37: device");
      host::RuntimeCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess,
                         "hc_boundary_k37: SM count");
      cached = per_sm * sms;
    }
    return cached;
  }

  static int64_t capacity(const tvm::ffi::TensorView probe) {
    (void)probe;
    return static_cast<int64_t>(resident_ctas<false>());
  }

  // Rows per wide row tile: the rows split evenly over the resident tiles, rounded up to 8; 0 if they do not fit.
  static int64_t wide_tile_rows(int64_t rows) {
    const int64_t n_max = std::min<int64_t>(hck37::kMaxRTW, resident_ctas<true>() / hck37::kS);
    if (n_max < 1) return 0;
    const int64_t trb = ((rows + n_max - 1) / n_max + 7) / 8 * 8;
    return trb <= hck37::kRTW ? trb : 0;
  }

  static int64_t capacity_wide(const tvm::ffi::TensorView probe, int64_t rows) {
    (void)probe;
    return wide_tile_rows(rows);
  }

  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView next_inject_weight,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView normed_output,
      const tvm::ffi::TensorView next_partials,
      const tvm::ffi::TensorView mixed,
      const tvm::ffi::TensorView ws_p,
      const tvm::ffi::TensorView ws_ss,
      const tvm::ffi::TensorView ws_q,
      const tvm::ffi::TensorView ws_t,
      const tvm::ffi::TensorView ws_tl,
      const tvm::ffi::TensorView ctr,
      const tvm::ffi::TensorView dbg,
      int64_t use_dbg,
      int64_t flags,
      double eps,
      int64_t wide_min_rows) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, hck37::kH}).with_dtype<bf16_t>().with_device(device).verify(block_output).verify(mixed);
    TensorMatcher({M, hck37::kW}).with_dtype<bf16_t>().with_device(device).verify(residual).verify(output);
    if constexpr (kWriteNormed) {
      TensorMatcher({M, hck37::kW}).with_dtype<bf16_t>().with_device(device).verify(normed_output);
    }
    TensorMatcher({M, hck37::kHC}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({hck37::kW}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    if constexpr (kNextGate) {
      TensorMatcher({hck37::kHC, hck37::kW}).with_dtype<bf16_t>().with_device(device).verify(next_inject_weight);
      TensorMatcher({M, hck37::kHC}).with_dtype<fp32_t>().with_device(device).verify(next_partials);
    }
    TensorMatcher({hck37::kL, hck37::kW}).with_dtype<bf16_t>().with_device(device).verify(w_down);
    auto LDU = SymbolicSize{"ldu"};
    TensorMatcher({hck37::kW, LDU}).with_dtype<bf16_t>().with_device(device).verify(w_up);
    // Sized for the wide tiles; the 64-row kernel uses their prefixes.
    TensorMatcher({hck37::kMaxRTW * hck37::kS * hck37::kS * hck37::kPBlockW}).with_dtype<fp32_t>().with_device(device).verify(
        ws_p);
    TensorMatcher({hck37::kMaxRTW * hck37::kS * hck37::kRTW}).with_dtype<fp32_t>().with_device(device).verify(ws_ss);
    TensorMatcher({hck37::kMaxRTW * hck37::kS * hck37::kRTW * hck37::kHC}).with_dtype<fp32_t>().with_device(device).verify(
        ws_q);
    TensorMatcher({hck37::kMaxRowsW, hck37::kL}).with_dtype<bf16_t>().with_device(device).verify(ws_t);
    TensorMatcher({2 * hck37::kMaxRows, hck37::kL}).with_dtype<bf16_t>().with_device(device).verify(ws_tl);
    TensorMatcher({hck37::kCtrSize}).with_dtype<int32_t>().with_device(device).verify(ctr);
    const auto rows = static_cast<int64_t>(M.unwrap());
    const auto ldu = static_cast<int64_t>(LDU.unwrap());
    RuntimeCheck(rows >= 1 && rows <= hck37::kMaxRowsW, "hc_boundary_k37 serves 1..640 rows");
    RuntimeCheck(ldu >= hck37::kL && ldu % 8 == 0, "w_up must hold >= 320 columns, 16-byte rows");
    const bool wide = rows > hck37::kMaxRows || rows >= wide_min_rows;
    const int64_t trb = wide ? wide_tile_rows(rows) : hck37::kRT;
    RuntimeCheck(trb > 0, "hc_boundary_k37: the rows do not fit the resident wide tiles");
    const int64_t n_rt = (rows + trb - 1) / trb;
    const int64_t grid = n_rt * hck37::kS;
    if (use_dbg) {
      auto DN = SymbolicSize{"dbg_numel"};
      TensorMatcher({DN}).with_dtype<int64_t>().with_device(device).verify(dbg);
      RuntimeCheck(static_cast<int64_t>(DN.unwrap()) >= grid * hck37::kDbgSlots, "trace buffer too small");
    }
    RuntimeCheck(grid <= (wide ? resident_ctas<true>() : resident_ctas<false>()),
                 "hc_boundary_k37: the grid would not be resident at once");
    const auto dev = device.unwrap();

    const auto wd_map = hck37::make_map(w_down.data_ptr(), hck37::kW, hck37::kL, hck37::kW * 2, hck37::kBK, hck37::kL / 2);
    const auto wu_map = hck37::make_map(w_up.data_ptr(), ldu, hck37::kW, ldu * 2, hck37::kBK, hck37::kLog2);
    const auto t_map = hck37::make_map(ws_t.data_ptr(), hck37::kL, rows, hck37::kL * 2, hck37::kBK, trb);
    const auto inj_map = hck37::make_map(kNextGate ? next_inject_weight.data_ptr() : w_down.data_ptr(), hck37::kW,
                                         hck37::kHC, hck37::kW * 2, hck37::kBK, hck37::kNQ);
    CUtensorMap ws_map{};
    {
      uint64_t dim[3] = {hck37::kPBlock, hck37::kS, hck37::kMaxRT * hck37::kS};
      uint64_t stride[2] = {hck37::kPBlock * 4, uint64_t(hck37::kS) * hck37::kPBlock * 4};
      uint32_t box[3] = {hck37::kPBlock / 2, 1, hck37::kS};
      uint32_t es[3] = {1, 1, 1};
      const CUresult r3 = cuTensorMapEncodeTiled(&ws_map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, ws_p.data_ptr(), dim, stride,
                                                 box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      RuntimeCheck(r3 == CUDA_SUCCESS, "hc_boundary_k37: ws_p tensor map");
    }
    const auto params = hck37::Params{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .partials = static_cast<const float*>(partials.data_ptr()),
        .norm_weight = norm_weight.data_ptr(),
        .next_inject_weight = kNextGate ? next_inject_weight.data_ptr() : nullptr,
        .output = output.data_ptr(),
        .normed_output = kWriteNormed ? normed_output.data_ptr() : nullptr,
        .next_partials = kNextGate ? static_cast<float*>(next_partials.data_ptr()) : nullptr,
        .mixed = mixed.data_ptr(),
        .ws_p = static_cast<float*>(ws_p.data_ptr()),
        .ws_ss = static_cast<float*>(ws_ss.data_ptr()),
        .ws_q = static_cast<float*>(ws_q.data_ptr()),
        .ws_t = ws_t.data_ptr(),
        .ws_tl = ws_tl.data_ptr(),
        .ctr = static_cast<int*>(ctr.data_ptr()),
        .dbg = use_dbg ? static_cast<long long*>(dbg.data_ptr()) : nullptr,
        .rows = static_cast<int>(rows),
        .flags = static_cast<int>(flags),
        .eps = static_cast<float>(eps),
        .tile_rows = static_cast<int>(trb),
    };
    if (wide) {
      LaunchKernel(static_cast<uint32_t>(grid), hck37::kThreads, dev, kSmemW)
          .config({.use_pdl = kUsePDL})(kernel_w, wd_map, wu_map, t_map, inj_map, params);
    } else {
      LaunchKernel(static_cast<uint32_t>(grid), hck37::kThreads, dev, kSmem)
          .config({.use_pdl = kUsePDL})(kernel, wd_map, wu_map, t_map, inj_map, ws_map, params);
    }
  }
};

}  // namespace sglang
'''


def _source_path() -> str:
    import hashlib
    import os

    from sglang.kernels.jit.utils.compile.cache import cache_root
    if _K37:
        CUDA_SOURCE = _K37_SOURCE
    elif _V4:
        CUDA_SOURCE = _V4_SOURCE
    else:
        from sglang.kernels.ops.gemm.hc_boundary_ks_src import CUDA_SOURCE

    data = CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"hc_boundary_{'k37' if _K37 else ('ks4' if _V4 else 'ks')}-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


def _b(x: bool) -> str:
    return "true" if x else "false"


def _name(next_gate: bool, write_normed: bool) -> str:
    return f"run_{'g' if next_gate else 'x'}{'n' if write_normed else 'x'}"


@cache_once
def _jit_module() -> Module:
    pdl = is_arch_support_pdl()
    if _K37:
        wrappers = [
            (_name(g, n), f"HcBoundaryK37Kernel<{_b(pdl)}, {_b(g)}, {_b(n)}, {_K37}>::run")
            for g in (True, False)
            for n in (True, False)
        ]
        wrappers.append(("capacity", f"HcBoundaryK37Kernel<{_b(pdl)}, true, true, {_K37}>::capacity"))
        wrappers.append(("capacity_wide", f"HcBoundaryK37Kernel<{_b(pdl)}, true, true, {_K37}>::capacity_wide"))
    elif _V4:
        wrappers = [
            (_name(g, n), f"HcBoundaryKs4Kernel<{_b(pdl)}, {_b(g)}, {_b(n)}, {_V4}>::run")
            for g in (True, False)
            for n in (True, False)
        ]
        wrappers.append(("capacity", f"HcBoundaryKs4Kernel<{_b(pdl)}, true, true, {_V4}>::capacity"))
    else:
        wrappers = [
            (_name(g, n), f"HcBoundaryKsKernel<{_b(pdl)}, {_b(g)}, {_b(n)}>::run")
            for g in (True, False)
            for n in (True, False)
        ]
        wrappers.append(("capacity", f"HcBoundaryKsKernel<{_b(pdl)}, true, true>::capacity"))
    return load_jit(
        ("hc_boundary_k37_v%d" % _K37) if _K37 else ("hc_boundary_ks4_v%d" % _V4 if _V4 else "hc_boundary_ks"),
        str(pdl),
        cuda_files=[_source_path()],
        cuda_wrappers=wrappers,
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


_workspaces: dict = {}


def _workspace(device: torch.device):
    key = device.index if device.index is not None else torch.cuda.current_device()
    ws = _workspaces.get(key)
    if ws is None:
        dev = torch.device("cuda", key)
        # K37: sized for the wide row tiles (up to 128 rows each); the 64-row kernel uses the prefixes.
        tile = _WIDE_ROW_TILE if _K37 else _ROW_TILE
        ws = (
            torch.empty(_MAX_ROW_TILES * _SLICES * _SLICES * tile * (LOWRANK // _SLICES), dtype=torch.float32, device=dev),
            torch.empty(_MAX_ROW_TILES * _SLICES * tile, dtype=torch.float32, device=dev),
            torch.empty(_MAX_ROW_TILES * _SLICES * tile * HC, dtype=torch.float32, device=dev),
            torch.zeros((WIDE_MAX_ROWS if _K37 else MAX_ROWS, LOWRANK), dtype=torch.bfloat16, device=dev),
            torch.zeros(64 if _K37 else _CTR_SIZE, dtype=torch.int32, device=dev),
        )
        if _K37:  # fine-grained sync t buffers (variant bit 128), sentinel 0xFFFF; the hc_boundary_k37 launcher always takes them
            ws = ws + (torch.full((2 * MAX_ROWS, LOWRANK), -1, dtype=torch.int16, device=dev).view(torch.bfloat16),)
        _workspaces[key] = ws
    return ws


def warmup(device: Optional[torch.device] = None) -> None:
    """Compile (or load from the JIT cache) and allocate the scratch before graph capture."""
    _jit_module()
    _workspace(device if device is not None else torch.device("cuda", torch.cuda.current_device()))


def _wide(rows: int) -> bool:
    return bool(_K37) and (rows > MAX_ROWS or rows >= _WIDE_MIN_ROWS)


def grid_for(rows: int, device_index: Optional[int] = None) -> int:
    if _wide(rows):
        tile = wide_tile_rows(rows, torch.cuda.current_device() if device_index is None else device_index)
        return -(-rows // tile) * _SLICES if tile else 0
    return -(-rows // _ROW_TILE) * _SLICES


@cache_once
def capacity(device_index: int) -> int:
    probe = torch.empty(1, device=f"cuda:{device_index}")
    return int(_jit_module().capacity(probe))


@cache_once
def wide_tile_rows(rows: int, device_index: int) -> int:
    """Rows per K37 wide row tile for this many rows (0: they do not fit the resident grid)."""
    probe = torch.empty(1, device=f"cuda:{device_index}")
    return int(_jit_module().capacity_wide(probe, rows))


def supported(rows: int, device_index: int) -> bool:
    if _wide(rows):
        return MIN_ROWS <= rows <= WIDE_MAX_ROWS and wide_tile_rows(rows, device_index) > 0
    return MIN_ROWS <= rows <= MAX_ROWS and grid_for(rows) <= capacity(device_index)


def hc_boundary_ks(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    *,
    partials: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    next_inject_weight: Optional[torch.Tensor],
    w_down: torch.Tensor,
    w_up_permuted: torch.Tensor,
    write_normed: bool = True,
    flags: Optional[int] = None,
    trace: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Return ``(combined, normalized, next_partials, mixed)`` for MIN_ROWS..MAX_ROWS rows (K37: ..WIDE_MAX_ROWS).

    ``partials`` are this read's [rows, 4] fp32 gate dot totals (the extend boundary's); ``next_partials`` is
    None without ``next_inject_weight`` and ``normalized`` None without ``write_normed``. ``w_up_permuted`` is
    hc_mix_splitk.permute_pad_up_weight's layout (rows j*4 + g, the first 320 columns used).
    """
    global _logged
    rows = residual.shape[0]
    device = residual.device
    dev_index = device.index if device.index is not None else torch.cuda.current_device()
    if not supported(rows, dev_index):
        raise ValueError(
            f"hc_boundary_ks serves {MIN_ROWS}..{WIDE_MAX_ROWS if _K37 else MAX_ROWS} rows within the resident grid, got {rows}"
        )
    next_gate = next_inject_weight is not None
    ws_p, ws_ss, ws_q, ws_t, ctr = _workspace(device)[:5]
    ws_tl = (_workspace(device)[5],) if _K37 else ()
    out = torch.empty_like(residual)
    normed = torch.empty_like(residual) if write_normed else None
    mixed = torch.empty((rows, HS), dtype=residual.dtype, device=device)
    next_partials = torch.empty((rows, HC), dtype=torch.float32, device=device) if next_gate else None
    if not _logged:
        _logged = True
        logger.info(
            "HC boundary KS on (K37 variant %d, KS_V4 %d): rows %d..%d in one launch (K-sliced combine + tcgen05 down, fixed-order L2 "
            "reduction, tcgen05 up/gate; K37 wide row tiles from %d rows); first rows=%d grid=%d next_gate=%s normed=%s",
            _K37, _V4, MIN_ROWS, WIDE_MAX_ROWS if _K37 else MAX_ROWS, min(_WIDE_MIN_ROWS, MAX_ROWS + 1) if _K37 else 0,
            rows, grid_for(rows, dev_index), next_gate, write_normed,
        )
    if (_K37 or _V4) & 8 and not ((FLAGS_DEFAULT if flags is None else int(flags)) & FLAG_TANH):
        raise ValueError("SGLANG_HC_BOUNDARY_KS_V4 bit 8 compiles in the tanh gate sigmoid; flags must set FLAG_TANH")
    getattr(_jit_module(), _name(next_gate, write_normed))(
        block_output,
        residual,
        partials,
        norm_weight,
        next_inject_weight if next_gate else w_down,
        w_down,
        w_up_permuted,
        out,
        normed if write_normed else out,
        next_partials if next_gate else partials,
        mixed,
        ws_p,
        ws_ss,
        ws_q,
        ws_t,
        *ws_tl,
        ctr,
        trace if trace is not None else ctr,
        int(trace is not None),
        FLAGS_DEFAULT if flags is None else int(flags) & (FLAG_DISCARD | FLAG_TANH),
        float(eps),
        *((_WIDE_MIN_ROWS,) if _K37 else ()),
    )
    return out, normed, next_partials, mixed
