/*
 * Copyright 2026 SGLang Team.
 *
 * Adapted from https://github.com/gauravjain14/muse-okc-submissions
 * (muse_moe_w4a16, commit 30a2bcfcee0f0f4b1a10043191a359c725c2f5e1, Apache-2.0)
 * and modified in SGLang; its upstream NOTICE and the changes made here are in
 * THIRD_PARTY_NOTICES in this directory.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SM90 (Hopper) MXFP4 (E2M1 + per-32 UE8M0) weight x BF16 activation (W4A16)
 * fused MoE: shared PTX helpers and the packed weight layout.
 */
#ifndef SGLANG_SM90_MXFP4_W4A16_COMMON_CUH_
#define SGLANG_SM90_MXFP4_W4A16_COMMON_CUH_

#include <sgl_kernel/warp.cuh>

#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

namespace sglang {
namespace sm90_mxfp4_w4a16_moe {

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
typedef long long i64;

#define SGLANG_SM90_MXFP4_DEVI __device__ __forceinline__
#define SGLANG_SM90_MXFP4_AS(T, p) reinterpret_cast<T*>(p)

// ---------------------------------------------------------------------------
// Packed weight layout (produced by sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe
// pack_mxfp4_weights). A matrix [N, K] of one expert is cut into blocks of
// 256 output rows x 256 reduction columns. Each block is kWeightBlockBytes
// (34816 B): 16 row groups x 2048 B of FP4 codes (stored in the MMA fragment
// order the in-register decoder expects), then 2048 B of deduplicated shifted
// UE8M0 block scales (128 B per 16-row group). Blocks are ordered
// [expert][k_chunk][row_block].
// ---------------------------------------------------------------------------
constexpr int kWeightBlockBytes = 34816;
constexpr int kWeightCodeBytes = 32768;
// Tokens are routed through exactly this many top-k slots; the host pads
// smaller top-k with id -1 / weight 0.
constexpr int kTopKSlots = 16;
// Default-on SM90 XDEC optimization flags (passed via JIT -D flags).
#ifndef SGLANG_SM90_MXFP4_DECODE_FAST
#define SGLANG_SM90_MXFP4_DECODE_FAST 1
#endif
#ifndef SGLANG_SM90_MXFP4_PREFILL_FAST
#define SGLANG_SM90_MXFP4_PREFILL_FAST 1
#endif
#ifndef SGLANG_SM90_MXFP4_USE_V2_LAYOUT
#define SGLANG_SM90_MXFP4_USE_V2_LAYOUT 1
#endif
#ifndef SGLANG_SM90_MXFP4_PREFILL_TMA_REDUCE
#define SGLANG_SM90_MXFP4_PREFILL_TMA_REDUCE 1
#endif
#ifndef SGLANG_SM90_MXFP4_MAX_LOCAL_EXPERTS
#define SGLANG_SM90_MXFP4_MAX_LOCAL_EXPERTS 160
#endif

// Experts are tracked in warp-32 groups (default 5 groups = 160 experts: 128 routed + optional
// shared; specialized to 4 groups = 128 experts when SGLANG_SM90_MXFP4_MAX_LOCAL_EXPERTS=128).
constexpr int kMaxLocalExperts = SGLANG_SM90_MXFP4_MAX_LOCAL_EXPERTS;
constexpr int kExpGroups = kMaxLocalExperts / 32;
using ExpIdT = std::conditional_t<(kMaxLocalExperts <= 255), u8, u16>;
constexpr ExpIdT kSkipExpert = (kMaxLocalExperts <= 255) ? (ExpIdT)255 : (ExpIdT)65535;
static_assert(
    kMaxLocalExperts % 32 == 0 && kMaxLocalExperts <= 1024, "kMaxLocalExperts must be a multiple of 32 and <= 1024");

SGLANG_SM90_MXFP4_DEVI const u8* weight_block(const void* w, int e, int nkc, int nrg, int kc, int rg) {
  return SGLANG_SM90_MXFP4_AS(const u8, w) + ((size_t)(e * nkc + kc) * (nrg >> 4) + (rg >> 4)) * kWeightBlockBytes +
         (rg & 15) * 2048;
}
SGLANG_SM90_MXFP4_DEVI const u8* weight_scales(const void* w, int e, int nkc, int nrg, int kc, int rg) {
  return weight_block(w, e, nkc, nrg, kc, rg & ~15) + kWeightCodeBytes + (rg & 15) * 128;
}

template <class T>
SGLANG_SM90_MXFP4_DEVI T shfl(T v, int src) {
  return sglang::device::warp::broadcast(v, static_cast<uint32_t>(src));
}
template <class T>
SGLANG_SM90_MXFP4_DEVI T shfl_xor(T v, int m) {
  return __shfl_xor_sync(~0u, v, m);
}
template <class T>
SGLANG_SM90_MXFP4_DEVI T shfl_up(T v, int d) {
  return __shfl_up_sync(~0u, v, d);
}
SGLANG_SM90_MXFP4_DEVI u32 ballot(bool p) {
  return __ballot_sync(~0u, p);
}
// inclusive prefix sum over the warp
SGLANG_SM90_MXFP4_DEVI int wscan(int v, int lane) {
  return sglang::device::warp::inclusive_sum(v, static_cast<uint32_t>(lane));
}
template <int N, class T>
SGLANG_SM90_MXFP4_DEVI void advance(T& s, u32& ph) {
  if (++s == N) {
    s = 0;
    ph ^= 1;
  }
}
SGLANG_SM90_MXFP4_DEVI u32 smem_u32(const void* p) {
  return static_cast<u32>(__cvta_generic_to_shared(p));
}
SGLANG_SM90_MXFP4_DEVI void mbar_init(u32 bar, u32 n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void mbar_arrive(u32 bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void mbar_expect(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void mbar_wait(u32 bar, u32 ph) {
  asm volatile(
      "{ .reg .pred P1; W%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @!P1 bra W%=; "
      "}" ::"r"(bar),
      "r"(ph)
      : "memory");
}
SGLANG_SM90_MXFP4_DEVI u32 cl_rank() {
  u32 r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
SGLANG_SM90_MXFP4_DEVI u32 mapa(u32 a, u32 rank) {
  u32 d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
SGLANG_SM90_MXFP4_DEVI void cl_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void stmatrix_t(u32 a, const u32 (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a),
               "r"(r[0]),
               "r"(r[1]),
               "r"(r[2]),
               "r"(r[3])
               : "memory");
}
SGLANG_SM90_MXFP4_DEVI void sts32(u32 a, u32 v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void sts16(u32 a, u16 v) {
  asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(v) : "memory");
}
SGLANG_SM90_MXFP4_DEVI u16 lds16(u32 a) {
  u16 v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
SGLANG_SM90_MXFP4_DEVI uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
SGLANG_SM90_MXFP4_DEVI void fence_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void fence_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, "
      "[%3];" ::"r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(bar)
      : "memory");
}
SGLANG_SM90_MXFP4_DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], "
      "[%1], %2, [%3], %4;" ::"r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(bar),
      "l"(pol)
      : "memory");
}
SGLANG_SM90_MXFP4_DEVI void bulk_s2g(void* dst, u32 src, u32 bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
// Hopper SM90a TMA hardware BF16 atomic vector reduction (requires 16B alignment on dst, src, bytes).
SGLANG_SM90_MXFP4_DEVI void bulk_reduce_add_bf16(void* dst, u32 src, u32 bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" ::"l"(dst),
               "r"(src),
               "r"(bytes)
               : "memory");
}
SGLANG_SM90_MXFP4_DEVI float2 ldcg_f2(const float* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}
SGLANG_SM90_MXFP4_DEVI void prefetch_l2(const void* p, u32 bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void cpa16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void bulk_commit_wait_read() {
  asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void bulk_wait() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGLANG_SM90_MXFP4_DEVI void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
SGLANG_SM90_MXFP4_DEVI u64 policy_evict_first() {
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
SGLANG_SM90_MXFP4_DEVI u64 policy_evict_last() {
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
template <int kRegs>
SGLANG_SM90_MXFP4_DEVI void nreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs) : "memory");
}
template <int kRegs>
SGLANG_SM90_MXFP4_DEVI void nreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs) : "memory");
}
SGLANG_SM90_MXFP4_DEVI void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGLANG_SM90_MXFP4_DEVI void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int kPending>
SGLANG_SM90_MXFP4_DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}
// 128B-swizzled K-major shared-memory descriptor (wgmma B operand).
SGLANG_SM90_MXFP4_DEVI u64 sw128_desc(u32 a) {
  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);
}
SGLANG_SM90_MXFP4_DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
SGLANG_SM90_MXFP4_DEVI u16 f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}
SGLANG_SM90_MXFP4_DEVI float bf_lo(u32 v) {
  return __uint_as_float(v << 16);
}
SGLANG_SM90_MXFP4_DEVI float bf_hi(u32 v) {
  return __uint_as_float(v & 0xFFFF0000u);
}
SGLANG_SM90_MXFP4_DEVI u32 bf2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
SGLANG_SM90_MXFP4_DEVI u32 rotl(u32 x, u32 r) {
  return __funnelshift_l(x, x, r);
}
// bf16x2 a times the low (H = 0) or high bf16 of b
#define SGLANG_SM90_MXFP4_BMUL2S(X)                                                                                \
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {" #X ", " #X "}; mul.rn.bf16x2 %0, %1, t; }" \
      : "=r"(d)                                                                                                    \
      : "r"(a), "r"(b))
template <int H>
SGLANG_SM90_MXFP4_DEVI u32 bmul2s(u32 a, u32 b) {
  u32 d;
  if (H == 0)
    SGLANG_SM90_MXFP4_BMUL2S(l);
  else
    SGLANG_SM90_MXFP4_BMUL2S(h);
  return d;
}
#undef SGLANG_SM90_MXFP4_BMUL2S

// wgmma.m64nNk16.f32.bf16.bf16 with A from registers.
// Shared specializations are provided by sgl_kernel/ptx/wgmma_rs.cuh.
template <int N>
SGLANG_SM90_MXFP4_DEVI void wgmma_rs(float* d, const u32* a, u64 desc);

#include <sgl_kernel/ptx/wgmma_rs.cuh>

}  // namespace sm90_mxfp4_w4a16_moe
}  // namespace sglang

#endif  // SGLANG_SM90_MXFP4_W4A16_COMMON_CUH_
