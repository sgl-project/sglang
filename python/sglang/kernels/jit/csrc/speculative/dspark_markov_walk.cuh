// SPDX-License-Identifier: Apache-2.0
// Int8 DSpark markov walk for bs 1..128: wgmma with u as the register A operand and W2 as the SMEM B operand, so the
// register file holds no W2 and W2 may partly stream from L2. python/sglang/kernels/ops/speculative/dspark/
// markov_walk.py builds the weight layouts.
//
//   for every request b:  prev_b = anchor_b;  for k < K:  logit = bf16(base[b, k] + W2 W1[prev_b]);
//                         tok[b, k] = argmax(logit)  or  a sample of softmax(logit / T_b);  prev_b = tok[b, k]
//
// GEMM per (32-request block, 64-row W2 tile): wgmma m64n64k32 s8 over 8 k-chunks, A from registers. M row 16 w + g is
// q_hi of request 8 w + g of the block and row 16 w + g + 8 its q_lo, so a thread's A fragment for chunk j is
// {hi[32j + 4tig ..], lo[..], hi[32j + 16 + 4tig ..], lo[..]}; the host stores W1 rows in that byte order (w1f), and
// the per-step gather is 8 LDG.128 straight into the fragment registers. Accumulator d[4i + e] / d[4i + 2 + e] is the
// hi / lo dot with tile column n = 8i + 2tig + e. The host permutes every tile's rows (column n is tile row
// i < 4 ? 8tig + 2i + e : 32 + 8tig + 2(i - 4) + e), so a thread owns one request and two aligned 8-row runs
// (8tig .. +8 and 32 + 8tig .. +8): base and corrected move as 16-B accesses and the running best is one (value, row).
// bias = s_lo float(256 d_hi + d_lo) (exact int32), logit = fma(row scale, bias, base), rounded to bf16 once (RNE);
// argmax and sampler read the rounded values and corrected receives exactly those bits. Sampling per 8-row item: the
// row by inverse CDF inside the item (uniform_23bit), the item by Gumbel-max on log2 of its mass (gumbel2_fast).
//
// W2 per CTA: kTiles tiles of 64 rows (16 KiB, canonical K-major B layout); kRes are SMEM-resident (TMA once per
// launch), the others (bit t of kStreamMask = tile t) stream every step from L2 through a kRing-slot TMA ring.
// Ring protocol: streamed tiles form one FIFO q = step * num_streamed + rank of the tile among the streamed ones; each
// consuming warpgroup takes its tiles in increasing q. The warp whose arrival completes q's consumption (monotone
// per-slot count, 4 arrivals per consuming warpgroup) refills the slot with q + kRing: it writes the slot's tag
// s_slot_q = q + kRing, arms the full barrier and issues the TMA. A consumer waits for its tag before the parity wait,
// since warpgroups skip each other's fills and a parity cannot tell fill f from fill f - 2.
// Ordering (CTA scope): arrivals are acq_rel RMWs, so the refill's TMA write follows every consumer's completed wgmma
// reads of the slot; the tag is a release exchange polled by acquire loads, so a consumer that sees tag q also sees the
// completion of fill q - kRing, which the refiller observed. Deadlock-free for any mask: the smallest unconsumed q is
// always filled, and every warpgroup reaches it without waiting on a larger q.
//
// Work split: power-of-two request blocks in {1, 2, 4}, 4 / blocks warpgroups per block. Warpgroup w serves block
// w / wpb and tiles t = w (mod wpb). Rows reach a thread in increasing order, so strict > keeps the smallest row. After
// the tiles, thread b runs the cross-CTA exchange for request b (up to kMaxBatch threads across warps).
// Vocabulary rows [valid_rows, rows_pad), the last CTA's last tiles, are never loaded or stored. State: int64 [16 + 2 S
// state_batch kPairWords] = round | pad to 128 B | two sets of [S >= num_steps][state_batch requests] {key, count}
// pairs. Round r uses set r & 1; CTA 0 clears the other set at the start and stores round + 1 after the last step.
// Nothing is reset between launches.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/sampling.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace sglang::device::ptx {

SGL_DEVICE uint64_t ld_relaxed_u64(const uint64_t* ptr) {
  uint64_t value;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr) : "memory");
  return value;
}

SGL_DEVICE uint64_t ld_acquire_u64(const uint64_t* ptr) {
  uint64_t value;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr) : "memory");
  return value;
}

SGL_DEVICE void st_relaxed_u64(uint64_t* ptr, uint64_t value) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(ptr), "l"(value) : "memory");
}

// Cross-CTA exchange. Per (step, request) a 16-B aligned pair {key, count}: every CTA posts red.max(key, its best)
// and any per-CTA q_part stats, then red.release.add(count, 1). Polling count with ld.acquire.gpu synchronizes with
// every CTA's release on both Hopper and multi-die Blackwell architectures before reading key and q_part.
SGL_DEVICE void red_relaxed_max_u64(uint64_t* ptr, uint64_t value) {
  asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1;" ::"l"(ptr), "l"(value) : "memory");
}

// No return value: a returning atom would make the following poll wait for its round trip
SGL_DEVICE void red_release_add_u64(uint64_t* ptr, uint64_t value) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(value) : "memory");
}

SGL_DEVICE uint64_t create_policy_evict_first() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

SGL_DEVICE void prefetch_l2_evict_last(const void* ptr) {
  asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(ptr));
}

SGL_DEVICE void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// mbar_wait_parity with a memory clobber, so the SMEM the barrier tracks is read after it
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(to_shared(bar)), "r"(parity)
        : "memory");
  } while (!done);
}

// global -> this CTA's SMEM (the .shared::cluster destination is this CTA's SMEM without a cluster launch)
SGL_DEVICE void cp_async_bulk_g2s(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(to_shared(smem)),
      "l"(gmem),
      "r"(bytes),
      "r"(to_shared(bar)),
      "l"(policy)
      : "memory");
}

// An 8-row run's bf16 logits as 4 packed pairs p0..p3 (pair i = rows 2i (low half), 2i + 1 (high half)).
// bf16x8_max: their max in both halves; bf16x8_first_eq: the first row whose value equals m (ties take the smallest
// row, as torch.argmax). HMNMX2 / HSETP2 on the packed values, no unpacking to fp32.
SGL_DEVICE uint32_t bf16x8_max(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
  uint32_t m;
  asm("{\n\t.reg .b32 a, b;\n\t"
      "max.bf16x2 a, %1, %2;\n\tmax.bf16x2 b, %3, %4;\n\tmax.bf16x2 a, a, b;\n\t"
      "prmt.b32 b, a, a, 0x1032;\n\tmax.bf16x2 %0, a, b;\n\t}"
      : "=r"(m)
      : "r"(p0), "r"(p1), "r"(p2), "r"(p3));
  return m;
}

SGL_DEVICE int32_t bf16x8_first_eq(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t m) {
  int32_t row;
  asm("{\n\t.reg .pred e0, e1, e2, e3, e4, e5, e6, e7;\n\t"
      "setp.eq.bf16x2 e0|e1, %1, %5;\n\tsetp.eq.bf16x2 e2|e3, %2, %5;\n\t"
      "setp.eq.bf16x2 e4|e5, %3, %5;\n\tsetp.eq.bf16x2 e6|e7, %4, %5;\n\t"
      "mov.b32 %0, 7;\n\t@e6 mov.b32 %0, 6;\n\t@e5 mov.b32 %0, 5;\n\t@e4 mov.b32 %0, 4;\n\t"
      "@e3 mov.b32 %0, 3;\n\t@e2 mov.b32 %0, 2;\n\t@e1 mov.b32 %0, 1;\n\t@e0 mov.b32 %0, 0;\n\t}"
      : "=r"(row)
      : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(m));
  return row;
}

// MUFU ex2 without the denormal fix-up around every MUFU: for a normal argument .ftz returns the same bits, and
// every caller passes normal numbers
SGL_DEVICE float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wgmma_commit_group() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int32_t N>
SGL_DEVICE void wgmma_wait_group() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// d (+)= a b, m64n64k32 s8 -> s32 with A from registers, scale_d = 0 overwrites d
SGL_DEVICE void
wgmma_m64n64k32_s8_rs(int32_t (&d)[32], const uint4& a, uint32_t desc_lo, uint32_t desc_hi, int32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\n.reg .b64 bd;\nsetp.ne.b32 p, %37, 0;\nmov.b64 bd, {%36, %38};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, bd, p;\n}"
      // clang-format off
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      // clang-format on
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(desc_lo), "r"(scale_d), "r"(desc_hi));
}

// No instruction: keeps every later read of d below the wgmma wait, as the compiler does not see the async write
SGL_DEVICE void wgmma_fence_operand(int32_t (&d)[32]) {
#pragma unroll
  for (int32_t i = 0; i < 32; ++i) {
    asm volatile("" : "+r"(d[i])::"memory");
  }
}
#endif

// Portable warp-level int8 MMA (SM80/SM89/SM90/SM100+) matching wgmma_m64n64k32_s8_rs fragment layout bit-for-bit
SGL_DEVICE void
mma_m16n8k32_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

SGL_DEVICE void ldmatrix_m8n8_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(to_shared(smem_ptr)));
}

// The read-only path: u rows are shared by many CTAs and L1 merges them
SGL_DEVICE uint4 ld_nc_v4(const void* ptr) {
  uint4 value;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(ptr));
  return value;
}

SGL_DEVICE uint4 ld_hint_v4(const void* ptr, uint64_t policy) {
  uint4 value;
  asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(ptr), "l"(policy));
  return value;
}

SGL_DEVICE void st_hint_v4(void* ptr, uint4 value, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(ptr),
               "r"(value.x),
               "r"(value.y),
               "r"(value.z),
               "r"(value.w),
               "l"(policy)
               : "memory");
}

SGL_DEVICE uint64_t create_policy_evict_last() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// The ring hand-off; the writer sides are RMWs, which racecheck does not report against the polls
SGL_DEVICE int32_t ld_acquire_cta_s32(const int32_t* ptr) {
  int32_t value;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(value) : "r"(to_shared(ptr)) : "memory");
  return value;
}

SGL_DEVICE void exch_release_cta_s32(int32_t* ptr, int32_t value) {
  asm volatile("{ .reg .b32 o; atom.release.cta.shared::cta.exch.b32 o, [%0], %1; }" ::"r"(to_shared(ptr)), "r"(value)
               : "memory");
}

SGL_DEVICE int32_t add_acq_rel_cta_s32(int32_t* ptr, int32_t value) {
  int32_t old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "r"(to_shared(ptr)), "r"(value)
               : "memory");
  return old;
}

}  // namespace sglang::device::ptx

namespace sglang::dspark_markov_walk {

namespace ptx = device::ptx;
using device::sampling::gumbel2_fast;
using device::sampling::philox;
using device::sampling::uniform_23bit;

// The Philox counters pack the step into 8 bits (step | request << 8)
inline constexpr int32_t kMaxSteps = 256;
// w1f row: the 512 q bytes in A-fragment order | s_hi f32 | s_lo f32 | 8 B pad
inline constexpr int32_t kURowWords = 132;
inline constexpr int32_t kURowBytes = kURowWords * 4;
// State: one {key, count} pair per 128-B line, since atomics to one line serialize in its L2 slice
inline constexpr int32_t kMaxBatch = 128;
inline constexpr int32_t kPairWords = 16;

// An out-of-range anchor would make the first W1 gather an illegal address
SGL_DEVICE uint32_t clamp_row(int64_t row, int32_t valid_rows) {
  return static_cast<uint32_t>(row < 0 ? 0 : row >= valid_rows ? valid_rows - 1 : row);
}

// 1 / T, with T clamped to [1e-5, 1e4] so +inf and denormals stay finite; 0 (greedy) for T <= 0 or NaN
SGL_DEVICE float inv_temperature(float t) {
  return t > 0.f ? 1.f / fminf(fmaxf(t, 1e-5f), 1e4f) : 0.f;
}

// Argmax key (order-preserving fp32 << 32) | (0xFFFFFFFF - row): the max is the best score, ties take the smallest row
SGL_DEVICE uint64_t pack_key(float score, uint32_t row) {
  const auto ordered = device::math::to_ordered(score);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - row);
}

SGL_DEVICE uint32_t key_row(uint64_t key) {
  return 0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFu);
}

// The bits of a bf16 pair as F2FP packs them, .x in the low half
SGL_DEVICE uint32_t bf16x2_bits(bf16x2_t value) {
  return *reinterpret_cast<const uint32_t*>(&value);
}

// Every CTA must be co-resident, since they spin on each other's exchange slots: with the cooperative attribute the
// driver rejects a grid that is not, instead of letting it hang. kMaxSmem is the most any launch of kKernel uses.
template <auto kKernel, std::size_t kMaxSmem, typename... Args>
inline void
launch_cooperative(DLDevice device, uint32_t num_ctas, uint32_t num_threads, std::size_t smem, Args&&... args) {
  using namespace host;
  CHECK_HOST(num_ctas <= runtime::get_sm_count(device.device_id)) << "markov walk: more CTAs than SMs";
  runtime::set_max_dynamic_smem_per_device<kKernel>(device, kMaxSmem);
  LaunchKernel(num_ctas, num_threads, device, smem)  //
      .enable_cooperative()(kKernel, std::forward<Args>(args)...);
}

inline constexpr int32_t kCtaThreads = 512;
inline constexpr int32_t kWarpgroups = 4;
inline constexpr int32_t kW2TileRows = 64;  // the wgmma N
inline constexpr int32_t kW2TileBytes = kW2TileRows * 256;
inline constexpr int32_t kChunkBytes = kW2TileBytes / 8;  // one k32 chunk
inline constexpr int32_t kBlockRequests = 32;             // M = 64: the hi and lo rows of 32 requests

// K-major, no swizzle, LBO 128, SBO 256: the high word is the constant SBO field, the low word start address | LBO.
// Offsets inside the 228 KiB window never carry out of the 14-bit address field, so they are 32-bit adds.
inline constexpr uint32_t kDescHi = 256 >> 4;
SGL_DEVICE uint32_t smem_desc_lo(uint32_t addr) {
  return ((addr & 0x3FFFF) >> 4) | ((128 >> 4) << 16);
}

inline constexpr int32_t kLegacyBatch = 64;

template <int32_t kTiles, int32_t kRes, int32_t kRing, bool kExtended = false>
struct Smem {
  uint8_t res[kRes * kW2TileBytes];    // resident tiles
  uint8_t ring[kRing * kW2TileBytes];  // the streamed tiles' TMA ring
  float scale[kTiles * kW2TileRows];   // natural row order
};

template <int32_t kTiles, int32_t kRes, int32_t kRing>
struct Smem<kTiles, kRes, kRing, true> {
  uint8_t res[kRes * kW2TileBytes];    // resident tiles
  uint8_t ring[kRing * kW2TileBytes];  // the streamed tiles' TMA ring
  float scale[kTiles * kW2TileRows];   // natural row order
  float wg_m[kWarpgroups * kBlockRequests];
  float wg_z[kWarpgroups * kBlockRequests];
  int32_t corr_slot[kMaxBatch];
  uint32_t token_hi[kMaxBatch - kLegacyBatch];
  float inv_t_hi[kMaxBatch - kLegacyBatch];
};

SGL_DEVICE void merge_mz_log2(float& m1, float& z1, float m2, float z2) {
  if (z2 == 0.f) return;
  if (z1 == 0.f) {
    m1 = m2;
    z1 = z2;
    return;
  }
  if (m2 > m1) {
    z1 = fmaf(z1, ptx::ex2_approx_ftz(m1 - m2), z2);
    m1 = m2;
  } else {
    z1 = fmaf(z2, ptx::ex2_approx_ftz(m2 - m1), z1);
  }
}

template <int32_t kTiles, int32_t kRes, int32_t kRing, uint32_t kStreamMask, bool kUseMmaSync, bool kExtended>
__global__ void __launch_bounds__(kCtaThreads, 1) markov_walk_kernel(
    const uint8_t* __restrict__ w2_res,
    const uint8_t* __restrict__ w2_str,
    const float* __restrict__ row_scale,
    const uint32_t* __restrict__ w1f,
    const bf16_t* __restrict__ base,
    const int64_t* __restrict__ anchor,
    int64_t* __restrict__ tokens,
    bf16_t* __restrict__ corrected,
    const int64_t* __restrict__ corrected_slots,
    float* __restrict__ q_stats,
    float* __restrict__ q_part,
    uint64_t* __restrict__ state,
    const float* __restrict__ temps,
    int32_t nb,
    int32_t num_steps,
    int32_t state_steps,
    int32_t state_batch,
    int32_t kb,
    int32_t ld,
    int32_t corr_steps,
    int32_t corr_step_offset,
    int32_t valid_rows,
    uint64_t seed) {
  constexpr int32_t kRowsCta = kTiles * kW2TileRows;
  constexpr int32_t kStr = kTiles - kRes;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<Smem<kTiles, kRes, kRing, kExtended>*>(smem_raw);
  __shared__ uint64_t s_mbar_res[kRes + 1];  // one per resident tile (its first use waits for it), then the scales
  __shared__ uint64_t s_mbar_full[kRing];
  __shared__ uint64_t s_mbar_empty[kRing];
  __shared__ int32_t s_slot_q[kRing];      // the FIFO index the slot holds or is being filled with
  __shared__ int32_t s_slot_count[kRing];  // monotone: 4 warps per consuming warpgroup per fill
  // Total (request, phase) slots across the CTA is always num_blocks * 32 * wpb = 128.
  __shared__ uint64_t s_wg_best[kWarpgroups * kBlockRequests];
  __shared__ uint32_t s_token[kLegacyBatch];
  __shared__ float s_inv_t[kLegacyBatch];
  auto token_ref = [&](int32_t idx) -> uint32_t& {
    if constexpr (kExtended) {
      return idx < kLegacyBatch ? s_token[idx] : smem.token_hi[idx - kLegacyBatch];
    } else {
      return s_token[idx];
    }
  };
  auto inv_t_ref = [&](int32_t idx) -> float& {
    if constexpr (kExtended) {
      return idx < kLegacyBatch ? s_inv_t[idx] : smem.inv_t_hi[idx - kLegacyBatch];
    } else {
      return s_inv_t[idx];
    }
  };
  const int32_t lane_id = threadIdx.x & 31, warp_id = threadIdx.x >> 5;
  const int32_t wg_id = warp_id >> 2, wg_warp = warp_id & 3, g = lane_id >> 2, tig = lane_id & 3;
  const int32_t row_base = blockIdx.x * kRowsCta;

  const auto round = ptx::ld_relaxed_u64(state);
  const int32_t set = static_cast<int32_t>(round & 1);
  const int32_t set_words = state_steps * state_batch * kPairWords;
  const auto pairs = state + 16 + set * set_words;
  const auto pair = [&](int32_t k, int32_t b) { return pairs + kPairWords * (k * state_batch + b); };
  if (blockIdx.x == 0) {
    for (int32_t i = threadIdx.x; i < state_steps * state_batch * 2; i += kCtaThreads) {
      ptx::st_relaxed_u64(state + 16 + (set ^ 1) * set_words + (i >> 1) * kPairWords + (i & 1), 0);
    }
  }
  const auto philox_key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));

  // Power-of-two block count divides threads cleanly so all 16 warps stay utilized on the ring.
  // On SM100+ (kUseMmaSync), mma_m16n8k32 is warp-local (8 reqs/warp), so nb <= 16 fans out across
  // 16 or 8 independent tile phases per CTA to keep all 16 warps active on the tile ring.
  int32_t wpb;
  int32_t phase;
  int32_t b;
  int32_t consumers;
  if constexpr (kUseMmaSync) {
    const int32_t nwb = nb <= 8 ? 1 : (nb <= 16 ? 2 : (nb <= 32 ? 4 : (nb <= 64 ? 8 : 16)));
    wpb = 16 / nwb;
    const int32_t block_w = warp_id / wpb;
    phase = warp_id % wpb;
    b = block_w * 8 + g;
    consumers = nwb;
  } else {
    const int32_t num_blocks = nb <= kBlockRequests ? 1 : (nb <= 2 * kBlockRequests ? 2 : 4);
    wpb = kWarpgroups / num_blocks;
    const int32_t block = wg_id / wpb;
    phase = wg_id % wpb;
    b = block * kBlockRequests + 8 * wg_warp + g;
    consumers = 4 * num_blocks;  // ring arrivals per fill, 4 warps per warpgroup
  }
  const bool live = b < nb;
  // Run 0 (tile rows 8 tig .. +8) / run 1 (32 + 8 tig ..) of tile t is a valid vocabulary run iff t < lim0 / lim1; a
  // run is all valid or all padding. Dead requests get 0, which also skips their base loads.
  const int32_t local_rows = valid_rows - row_base;
  const int32_t lim0 = live ? min(kTiles, max(0, local_rows - 8 * tig + kW2TileRows - 1) / kW2TileRows) : 0;
  const int32_t lim1 = live ? min(kTiles, max(0, local_rows - 32 - 8 * tig + kW2TileRows - 1) / kW2TileRows) : 0;
  const int32_t num_fills = kStr * num_steps;
  const int32_t last_step_q = num_fills - kStr;  // fills q >= this load the last step's tiles
  const auto stream_rank = [&](int32_t t) { return __popc(kStreamMask & ((1u << t) - 1u)); };

  // Once per round: resident tiles and row scales by TMA, then the ring prefill
  const auto evict_last = ptx::create_policy_evict_last(), evict_first = ptx::create_policy_evict_first();
  const auto issue_fill = [&](int32_t q) {  // thread-local: tag, arm, copy (q < num_fills)
    const int32_t slot = q % kRing;
    ptx::exch_release_cta_s32(&s_slot_q[slot], q);
    ptx::mbar_arrive_expect_tx(&s_mbar_full[slot], kW2TileBytes);
    ptx::cp_async_bulk_g2s(
        smem.ring + slot * kW2TileBytes,
        w2_str + (static_cast<size_t>(blockIdx.x) * kStr + q % kStr) * kW2TileBytes,
        kW2TileBytes,
        &s_mbar_full[slot],
        q >= last_step_q ? evict_first : evict_last);  // last step: demote the lines for whatever runs next
  };
  if (threadIdx.x == 0) {
    for (int32_t i = 0; i <= kRes; ++i) {
      ptx::mbar_init(&s_mbar_res[i], 1);
    }
    for (int32_t s = 0; s < kRing; ++s) {
      ptx::mbar_init(&s_mbar_full[s], 1);
      ptx::mbar_init(&s_mbar_empty[s], static_cast<uint32_t>(consumers * 32));
      s_slot_count[s] = 0;
    }
    ptx::fence_mbarrier_init();
    // Scales first (every epilogue needs them), then the ring prefill, then the resident tiles in first-use order
    ptx::mbar_arrive_expect_tx(&s_mbar_res[kRes], sizeof(smem.scale));
    ptx::cp_async_bulk_g2s(smem.scale, row_scale + row_base, sizeof(smem.scale), &s_mbar_res[kRes], evict_first);
    for (int32_t q = 0; q < kRing && q < num_fills; ++q) {
      issue_fill(q);
    }
    for (int32_t i = 0; i < kRes; ++i) {
      ptx::mbar_arrive_expect_tx(&s_mbar_res[i], kW2TileBytes);
      ptx::cp_async_bulk_g2s(
          smem.res + i * kW2TileBytes,
          w2_res + (static_cast<size_t>(blockIdx.x) * kRes + i) * kW2TileBytes,
          kW2TileBytes,
          &s_mbar_res[i],
          evict_first);
    }
  }
  for (int32_t i = threadIdx.x; i < nb; i += kCtaThreads) {
    token_ref(i) = clamp_row(anchor[i], valid_rows);
    inv_t_ref(i) = inv_temperature(temps[i]);
    if constexpr (kExtended) {
      smem.corr_slot[i] = corrected_slots != nullptr ? static_cast<int32_t>(corrected_slots[i]) : i;
    }
  }
  __syncthreads();  // barriers initialized, as no thread touches one before this
  ptx::mbar_wait(&s_mbar_res[kRes], 0);

  const float inv_t = live ? inv_t_ref(b) : 0.f;
  const float inv_t_log2e = inv_t * 1.4426950408889634f;
  const int64_t corr_slot_b = [&]() -> int64_t {
    if (!live) return 0;
    if constexpr (kExtended) {
      return static_cast<int64_t>(smem.corr_slot[b]);
    } else {
      return static_cast<int64_t>(b);
    }
  }();
  const auto res_desc = smem_desc_lo(ptx::to_shared(smem.res)), ring_desc = smem_desc_lo(ptx::to_shared(smem.ring));
  auto next0 = make_uint4(0, 0, 0, 0), next1 = make_uint4(0, 0, 0, 0);  // the next tile's base runs (bf16 x 8)

  for (int32_t k = 0; k < num_steps; ++k) {
    // u fragments of this thread's request: dead requests take zeros so the MMA stays well defined
    uint4 a[8];
    float s_lo = 0.f;
    if (live) {
      const auto src = w1f + static_cast<size_t>(token_ref(b)) * kURowWords;
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        a[j] = ptx::ld_nc_v4(src + j * 16 + tig * 4);
      }
      s_lo = __uint_as_float(__ldg(src + 129));
    } else {
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        a[j] = make_uint4(0, 0, 0, 0);
      }
    }
    const int64_t base_off = (static_cast<int64_t>(b) * kb + k) * ld + row_base + 8 * tig;
    const int64_t corr_off = (corr_slot_b * corr_steps + k + corr_step_offset) * ld + row_base + 8 * tig;
    if (k == 0 && base != nullptr) {  // later steps load the first tile's base before the previous step's exchange
      if (phase < lim0) next0 = ptx::ld_hint_v4(base + base_off + phase * kW2TileRows, evict_first);
      if (phase < lim1) next1 = ptx::ld_hint_v4(base + base_off + phase * kW2TileRows + 32, evict_first);
    }
    float cur_v = -INFINITY;
    int32_t cur_r = -1;
    float cur_m = -INFINITY;
    float cur_z = 0.f;

#pragma unroll 2
    for (int32_t t = phase; t < kTiles; t += wpb) {
      const bool streamed = (kStreamMask & (1u << t)) != 0u;
      uint32_t desc = 0;
      const uint8_t* tile_ptr = nullptr;
      int32_t q = 0;
      if (streamed) {
        q = k * kStr + stream_rank(t);
        const int32_t slot = q % kRing;
        while (ptx::ld_acquire_cta_s32(&s_slot_q[slot]) != q) {
        }
        ptx::mbar_wait(&s_mbar_full[slot], static_cast<uint32_t>((q / kRing) & 1));
        desc = ring_desc + slot * (kW2TileBytes >> 4);
        tile_ptr = smem.ring + slot * kW2TileBytes;
      } else {
        const int32_t ri = t - stream_rank(t);
        if (k == 0) ptx::mbar_wait(&s_mbar_res[ri], 0);  // first use of a resident tile overlaps step 0
        desc = res_desc + ri * (kW2TileBytes >> 4);
        tile_ptr = smem.res + ri * kW2TileBytes;
      }
      int32_t d[32];
      const int64_t o = base_off + t * kW2TileRows;
      const int64_t co = corr_off + t * kW2TileRows;
      const auto cur0 = next0, cur1 = next1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
      if constexpr (!kUseMmaSync) {
        ptx::wgmma_fence();
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          ptx::wgmma_m64n64k32_s8_rs(d, a[j], desc + j * (kChunkBytes >> 4), kDescHi, j);
        }
        ptx::wgmma_commit_group();
        if (base != nullptr) {
          if (t + wpb < lim0) next0 = ptx::ld_hint_v4(base + o + wpb * kW2TileRows, evict_first);
          if (t + wpb < lim1) next1 = ptx::ld_hint_v4(base + o + wpb * kW2TileRows + 32, evict_first);
        }
        ptx::wgmma_wait_group<0>();
        ptx::wgmma_fence_operand(d);
      } else
#endif
      {
        (void)desc;
        if (base != nullptr) {
          if (t + wpb < lim0) next0 = ptx::ld_hint_v4(base + o + wpb * kW2TileRows, evict_first);
          if (t + wpb < lim1) next1 = ptx::ld_hint_v4(base + o + wpb * kW2TileRows + 32, evict_first);
        }
#pragma unroll
        for (int32_t i = 0; i < 32; ++i) {
          d[i] = 0;
        }
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          const uint8_t* chunk_lane_ptr = tile_ptr + j * 2048 + lane_id * 16;
          uint32_t b0, b1, b2, b3;
          ptx::ldmatrix_m8n8_x4(b0, b1, b2, b3, chunk_lane_ptr);
#pragma unroll
          for (int32_t i = 0; i < 8; i += 2) {
            uint32_t nb0, nb1, nb2, nb3;
            if (i + 2 < 8) {
              ptx::ldmatrix_m8n8_x4(nb0, nb1, nb2, nb3, chunk_lane_ptr + (i + 2) * 256);
            }
            ptx::mma_m16n8k32_s8(d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3], a[j], b0, b1);
            ptx::mma_m16n8k32_s8(
                d[4 * (i + 1)], d[4 * (i + 1) + 1], d[4 * (i + 1) + 2], d[4 * (i + 1) + 3], a[j], b2, b3);
            if (i + 2 < 8) {
              b0 = nb0;
              b1 = nb1;
              b2 = nb2;
              b3 = nb3;
            }
          }
        }
        if (streamed) {
          ptx::fence_proxy_async_shared();
        }
      }
      if (streamed) {  // all consuming threads signal mbarrier before TMA refills the ring slot
        const int32_t slot = q % kRing;
        ptx::mbar_arrive(&s_mbar_empty[slot]);
        if (lane_id == 0) {
          const int32_t done = ptx::add_acq_rel_cta_s32(&s_slot_count[slot], 1) + 1;
          if (done == (q / kRing + 1) * consumers && q + kRing < num_fills) {
            ptx::mbar_wait(&s_mbar_empty[slot], static_cast<uint32_t>((q / kRing) & 1));
            issue_fill(q + kRing);
          }
        }
      }
      if (!live) continue;
      device::AlignedVector<float, 4> scale_v[4];  // run 0 rows, then run 1 rows
      scale_v[0].load(smem.scale + t * kW2TileRows + 8 * tig);
      scale_v[1].load(smem.scale + t * kW2TileRows + 8 * tig + 4);
      scale_v[2].load(smem.scale + t * kW2TileRows + 32 + 8 * tig);
      scale_v[3].load(smem.scale + t * kW2TileRows + 32 + 8 * tig + 4);
      const uint32_t base_w[8] = {cur0.x, cur0.y, cur0.z, cur0.w, cur1.x, cur1.y, cur1.z, cur1.w};
      float lg[16];  // [run][row]: run 0 = i < 4, row 2 (i % 4) + e
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
#pragma unroll
        for (int32_t e = 0; e < 2; ++e) {
          const int32_t idx = 8 * (i >> 2) + 2 * (i & 3) + e;
          const float bias = s_lo * static_cast<float>(d[4 * i + e] * 256 + d[4 * i + 2 + e]);
          const uint32_t w = base_w[idx >> 1];
          lg[idx] = fmaf(scale_v[idx / 4][idx % 4], bias, __uint_as_float(e ? (w & 0xFFFF0000u) : (w << 16)));
        }
      }
      uint32_t pk[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        pk[i] = bf16x2_bits(__floats2bfloat162_rn(lg[2 * i], lg[2 * i + 1]));
      }
      const int32_t r = row_base + t * kW2TileRows + 8 * tig;  // run 0 rows r .. r + 8, run 1 rows r + 32 .. r + 40
      if (row_base + (t + 1) * kW2TileRows > valid_rows) {  // the last CTA's padding runs, uniform per tile: bf16 -inf
#pragma unroll
        for (int32_t run = 0; run < 2; ++run) {
          if (r + 32 * run >= valid_rows) {
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
              pk[4 * run + i] = 0xFF80FF80u;
            }
          }
        }
      }
      if (inv_t > 0.f) {
        // corrected: sampling requests (the verifier's q), valid runs only
        if (corrected != nullptr) {
          if (t < lim0) ptx::st_hint_v4(corrected + co, make_uint4(pk[0], pk[1], pk[2], pk[3]), evict_first);
          if (t < lim1) ptx::st_hint_v4(corrected + co + 32, make_uint4(pk[4], pk[5], pk[6], pk[7]), evict_first);
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          lg[2 * i] = __uint_as_float(pk[i] << 16);
          lg[2 * i + 1] = __uint_as_float(pk[i] & 0xFFFF0000u);
        }
        const auto x = philox(
            make_uint4(
                static_cast<uint32_t>(r >> 3),
                static_cast<uint32_t>(k) | (static_cast<uint32_t>(b) << 8),
                static_cast<uint32_t>(round),
                static_cast<uint32_t>(round >> 32)),
            philox_key);
#pragma unroll
        for (int32_t run = 0; run < 2; ++run) {
          const auto l8 = lg + 8 * run;
          const float m =
              __uint_as_float(ptx::bf16x8_max(pk[4 * run], pk[4 * run + 1], pk[4 * run + 2], pk[4 * run + 3]) << 16);
          const float m_scaled = m * inv_t_log2e;
          float mass = 0.f;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            mass += ptx::ex2_approx_ftz(fmaf(l8[i], inv_t_log2e, -m_scaled));
          }
          const bool run_valid = (run == 0) ? (t < lim0) : (t < lim1);
          if (q_stats != nullptr && run_valid && isfinite(m_scaled) && mass > 0.f) {
            merge_mz_log2(cur_m, cur_z, m_scaled, mass);
          }
          const float key_v = m_scaled + ptx::lg2_approx_ftz(mass) + gumbel2_fast(run == 0 ? x.y : x.w);
          if (key_v > cur_v) {
            const float target = uniform_23bit(run == 0 ? x.x : x.z) * mass;  // < mass (uniform_23bit)
            float cum = 0.f;
            int32_t row = 7;
#pragma unroll
            for (int32_t i = 0; i < 7; ++i) {
              cum += ptx::ex2_approx_ftz(fmaf(l8[i], inv_t_log2e, -m_scaled));
              if (row == 7 && target < cum) row = i;
            }
            cur_v = key_v;
            cur_r = r + 32 * run + row;
          }
        }
      } else {
#pragma unroll
        for (int32_t run = 0; run < 2; ++run) {
          const auto p8 = pk + 4 * run;
          const auto m2 = ptx::bf16x8_max(p8[0], p8[1], p8[2], p8[3]);
          const int32_t row = ptx::bf16x8_first_eq(p8[0], p8[1], p8[2], p8[3], m2);
          const float m = __uint_as_float(m2 << 16);
          if (m > cur_v) {
            cur_v = m;
            cur_r = r + 32 * run + row;
          }
        }
      }
    }
    {  // the request's 4 tig lanes: this warpgroup's best for it
      auto key = cur_r >= 0 ? pack_key(cur_v, static_cast<uint32_t>(cur_r)) : uint64_t{0};
      key = max(key, __shfl_xor_sync(0xffffffffu, key, 1));
      key = max(key, __shfl_xor_sync(0xffffffffu, key, 2));
      if constexpr (kExtended) {
        if (q_stats != nullptr) {
          float om = __shfl_xor_sync(0xffffffffu, cur_m, 1);
          float oz = __shfl_xor_sync(0xffffffffu, cur_z, 1);
          merge_mz_log2(cur_m, cur_z, om, oz);
          om = __shfl_xor_sync(0xffffffffu, cur_m, 2);
          oz = __shfl_xor_sync(0xffffffffu, cur_z, 2);
          merge_mz_log2(cur_m, cur_z, om, oz);
        }
      }
      if (tig == 0 && live) {
        const int32_t wg_slot = b * wpb + phase;
        s_wg_best[wg_slot] = key;
        if constexpr (kExtended) {
          if (q_stats != nullptr) {
            smem.wg_m[wg_slot] = cur_m;
            smem.wg_z[wg_slot] = cur_z;
          }
        }
      }
    }
    // The next step's base does not depend on the tokens: its first tile into registers under the exchange
    if (k + 1 < num_steps && base != nullptr) {
      const int64_t o1 = base_off + ld + phase * kW2TileRows;
      if (phase < lim0) next0 = ptx::ld_hint_v4(base + o1, evict_first);
      if (phase < lim1) next1 = ptx::ld_hint_v4(base + o1 + 32, evict_first);
    }
    __syncthreads();
    if (threadIdx.x < static_cast<uint32_t>(nb)) {
      const int32_t bq = static_cast<int32_t>(threadIdx.x);
      uint64_t best = 0;
      float cta_m = -INFINITY;
      float cta_z = 0.f;
      for (int32_t p = 0; p < wpb; ++p) {
        const int32_t wg_slot = bq * wpb + p;
        best = max(best, s_wg_best[wg_slot]);
        if constexpr (kExtended) {
          if (q_stats != nullptr && inv_t_ref(bq) > 0.f) {
            merge_mz_log2(cta_m, cta_z, smem.wg_m[wg_slot], smem.wg_z[wg_slot]);
          }
        }
      }
      if constexpr (kExtended) {
        if (q_stats != nullptr && inv_t_ref(bq) > 0.f) {
          const size_t qp_idx = (static_cast<size_t>(k * state_batch + bq) * gridDim.x + blockIdx.x) * 2;
          q_part[qp_idx] = cta_m;
          q_part[qp_idx + 1] = cta_z;
        }
      }
      ptx::red_relaxed_max_u64(pair(k, bq), best);
      ptx::red_release_add_u64(pair(k, bq) + 1, 1);
      // Poll arrival count with acquire semantics so key and q_part are visible on all architectures
      const uint64_t num_ctas = gridDim.x;
      while (ptx::ld_acquire_u64(pair(k, bq) + 1) < num_ctas) {
      }
      const uint64_t key = ptx::ld_relaxed_u64(pair(k, bq));
      const auto token = key != 0 ? key_row(key) : 0u;
      token_ref(bq) = token;
      if (blockIdx.x == 0) tokens[static_cast<size_t>(bq) * num_steps + k] = token;
      if (blockIdx.x == 0 && k + 1 < num_steps) {
        const auto src = w1f + static_cast<size_t>(token) * kURowWords;
#pragma unroll
        for (int32_t line = 0; line < 5; ++line) {
          ptx::prefetch_l2_evict_last(src + line * 32);  // 128-B lines
        }
      }
    }
    __syncthreads();
  }
  if constexpr (kExtended) {
    if (q_stats != nullptr) {
      // Reduce per-CTA log2 (m, z) partials after the walk completes, distributing steps across CTAs
      // so CTA 0 does not serialize step k+1 on all other CTAs.
      for (int32_t k = static_cast<int32_t>(blockIdx.x); k < num_steps; k += static_cast<int32_t>(gridDim.x)) {
        for (int32_t bq = warp_id; bq < nb; bq += 16) {
          if (inv_t_ref(bq) > 0.f) {
            float rm = -INFINITY;
            float rz = 0.f;
            const size_t base_qp = static_cast<size_t>(k * state_batch + bq) * gridDim.x;
            for (int32_t c = lane_id; c < static_cast<int32_t>(gridDim.x); c += 32) {
              const size_t qp_idx = (base_qp + static_cast<size_t>(c)) * 2;
              merge_mz_log2(rm, rz, q_part[qp_idx], q_part[qp_idx + 1]);
            }
#pragma unroll
            for (int32_t off = 16; off >= 1; off >>= 1) {
              const float om = __shfl_xor_sync(0xffffffffu, rm, off);
              const float oz = __shfl_xor_sync(0xffffffffu, rz, off);
              merge_mz_log2(rm, rz, om, oz);
            }
            if (lane_id == 0) {
              const int64_t dst_slot = static_cast<int64_t>(smem.corr_slot[bq]);
              const size_t out_idx = (static_cast<size_t>(dst_slot) * corr_steps + k + corr_step_offset) * 2;
              q_stats[out_idx] = rz > 0.f ? (rm * 0.6931471805599453f) : 0.f;
              q_stats[out_idx + 1] = rz > 0.f ? rz : 1.f;
            }
          }
        }
      }
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) ptx::st_relaxed_u64(state, round + 1);
}

template <int32_t kTiles, int32_t kRes, int32_t kRing, uint32_t kStreamMask, bool kUseMmaSync>
inline void walk(
    tvm::ffi::TensorView w2_res,
    tvm::ffi::TensorView w2_str,
    tvm::ffi::TensorView row_scale,
    tvm::ffi::TensorView w1f,
    tvm::ffi::Optional<tvm::ffi::TensorView> base,
    tvm::ffi::TensorView anchor,
    tvm::ffi::TensorView tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> corrected,
    tvm::ffi::Optional<tvm::ffi::TensorView> corrected_slots,
    tvm::ffi::Optional<tvm::ffi::TensorView> q_stats,
    tvm::ffi::Optional<tvm::ffi::TensorView> q_part,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView temps,
    int64_t num_steps,
    int64_t valid_rows,
    int64_t seed,
    int64_t corr_step_offset,
    int64_t state_batch) {
  using namespace host;
  static_assert(kTiles <= 32, "kStreamMask is a 32-bit word");
  static_assert(kRes >= 1 && kRing >= 1 && kTiles - kRes >= kRing, "ring depth");
  static_assert(std::popcount(kStreamMask) == kTiles - kRes, "kStreamMask must name kTiles - kRes tiles");
  static_assert(kTiles == 32 || (kStreamMask >> (kTiles % 32)) == 0, "kStreamMask bits must be below bit kTiles");
  using LayoutBase = Smem<kTiles, kRes, kRing, false>;
  using LayoutExt = Smem<kTiles, kRes, kRing, true>;
  auto grid = SymbolicSize{"grid"};
  auto batch = SymbolicSize{"batch"};
  auto device = SymbolicDevice{};
  TensorMatcher({grid, kRes, kW2TileBytes})  //
      .with_dtype<int8_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(w2_res);
  TensorMatcher({grid, kTiles - kRes, kW2TileBytes})  //
      .with_dtype<int8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(w2_str);
  const auto rows_pad = grid.unwrap() * kTiles * kW2TileRows;
  TensorMatcher({rows_pad})  //
      .with_dtype<float>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(row_scale);
  TensorMatcher({-1, kURowBytes})  //
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(w1f);
  int64_t base_steps_val = num_steps;
  int64_t ld_val = valid_rows;
  if (base.has_value()) {
    auto base_steps = SymbolicSize{"base_steps"};
    auto ld = SymbolicSize{"ld"};
    TensorMatcher({batch, base_steps, ld})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(base.value());
    base_steps_val = base_steps.unwrap();
    ld_val = ld.unwrap();
  }
  TensorMatcher({batch})  //
      .with_dtype<int64_t>()
      .with_device(device)
      .verify(anchor);
  CHECK_HOST(corr_step_offset >= 0) << "markov walk: corr_step_offset must be non-negative";
  int64_t corr_steps = base_steps_val;
  if (corrected.has_value()) {
    auto c_steps = SymbolicSize{"c_steps"};
    auto c_ld = SymbolicSize{"c_ld"};
    if (corrected_slots.has_value()) {
      auto corr_cap = SymbolicSize{"corr_cap"};
      TensorMatcher({corr_cap, c_steps, c_ld})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(corrected.value());
    } else {
      TensorMatcher({batch, c_steps, c_ld})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(corrected.value());
    }
    if (base.has_value()) {
      CHECK_HOST(c_ld.unwrap() == ld_val)
          << "markov walk: corrected stride " << c_ld.unwrap() << " != base stride " << ld_val;
    } else {
      ld_val = c_ld.unwrap();
    }
    corr_steps = c_steps.unwrap();
    CHECK_HOST(corr_step_offset + num_steps <= corr_steps);
  }
  if (corrected_slots.has_value()) {
    TensorMatcher({batch})  //
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(corrected_slots.value());
  }
  if (q_stats.has_value()) {
    CHECK_HOST(q_part.has_value()) << "markov walk: q_part is required when q_stats is passed";
    auto qs_cap = SymbolicSize{"qs_cap"};
    auto qs_steps = SymbolicSize{"qs_steps"};
    TensorMatcher({qs_cap, qs_steps, 2})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(q_stats.value());
    if (!corrected_slots.has_value()) {
      CHECK_HOST(qs_cap.unwrap() >= batch.unwrap());
    }
    if (!corrected.has_value()) {
      corr_steps = qs_steps.unwrap();
    } else {
      CHECK_HOST(qs_steps.unwrap() == corr_steps);
    }
    CHECK_HOST(corr_step_offset + num_steps <= qs_steps.unwrap());
    TensorMatcher({-1})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(q_part.value());
    CHECK_HOST(q_part.value().size(0) >= num_steps * state_batch * grid.unwrap() * 2);
  }
  TensorMatcher({batch})  //
      .with_dtype<float>()
      .with_device(device)
      .verify(temps);
  TensorMatcher({batch.unwrap() * num_steps})  //
      .with_dtype<int64_t>()
      .with_device(device)
      .verify(tokens);
  TensorMatcher({-1})  //
      .with_dtype<int64_t>()
      .with_device(device)
      .ensure_alignment(128)
      .verify(state);
  const auto nb = batch.unwrap();
  CHECK_HOST(1 <= state_batch && state_batch <= kMaxBatch)
      << "markov walk: state_batch " << state_batch << " outside [1, " << kMaxBatch << "]";
  CHECK_HOST(1 <= nb && nb <= state_batch) << "markov walk: batch " << nb << " outside [1, " << state_batch << "]";
  const int64_t step_words = state_batch * kPairWords;
  const auto state_steps = (state.size(0) - 16) / (2 * step_words);
  CHECK_HOST(
      1 <= num_steps && num_steps <= state_steps && state_steps <= kMaxSteps &&
      state.size(0) == 16 + 2 * step_words * state_steps)
      << "markov walk: need int64 state [16 + " << 2 * step_words << " S] with 1 <= num_steps " << num_steps
      << " <= S <= " << kMaxSteps;
  CHECK_HOST(base_steps_val >= num_steps);
  CHECK_HOST(valid_rows % 8 == 0 && 8 <= valid_rows && valid_rows <= std::min({ld_val, rows_pad, w1f.size(0)}))
      << "markov walk: vocab " << valid_rows << " must be a multiple of 8 within the base logits and the weights";
  CHECK_HOST(ld_val % 8 == 0);
  auto launch_variant = [&]<bool kExt, typename LayoutT>() {
    launch_cooperative<markov_walk_kernel<kTiles, kRes, kRing, kStreamMask, kUseMmaSync, kExt>, sizeof(LayoutT)>(
        device.unwrap(),
        static_cast<uint32_t>(grid.unwrap()),
        kCtaThreads,
        sizeof(LayoutT),
        static_cast<const uint8_t*>(w2_res.data_ptr()),
        static_cast<const uint8_t*>(w2_str.data_ptr()),
        static_cast<const float*>(row_scale.data_ptr()),
        static_cast<const uint32_t*>(w1f.data_ptr()),
        base.has_value() ? static_cast<const bf16_t*>(base.value().data_ptr()) : nullptr,
        static_cast<const int64_t*>(anchor.data_ptr()),
        static_cast<int64_t*>(tokens.data_ptr()),
        corrected.has_value() ? static_cast<bf16_t*>(corrected.value().data_ptr()) : nullptr,
        corrected_slots.has_value() ? static_cast<const int64_t*>(corrected_slots.value().data_ptr()) : nullptr,
        q_stats.has_value() ? static_cast<float*>(q_stats.value().data_ptr()) : nullptr,
        q_part.has_value() ? static_cast<float*>(q_part.value().data_ptr()) : nullptr,
        static_cast<uint64_t*>(state.data_ptr()),
        static_cast<const float*>(temps.data_ptr()),
        static_cast<int32_t>(nb),
        static_cast<int32_t>(num_steps),
        static_cast<int32_t>(state_steps),
        static_cast<int32_t>(state_batch),
        static_cast<int32_t>(base_steps_val),
        static_cast<int32_t>(ld_val),
        static_cast<int32_t>(corr_steps),
        static_cast<int32_t>(corr_step_offset),
        static_cast<int32_t>(valid_rows),
        static_cast<uint64_t>(seed));
  };
  if constexpr (!kUseMmaSync) {
    if (nb <= kLegacyBatch && !q_stats.has_value() && !corrected_slots.has_value()) {
      launch_variant.template operator()<false, LayoutBase>();
      return;
    }
  }
  launch_variant.template operator()<true, LayoutExt>();
}

}  // namespace sglang::dspark_markov_walk
