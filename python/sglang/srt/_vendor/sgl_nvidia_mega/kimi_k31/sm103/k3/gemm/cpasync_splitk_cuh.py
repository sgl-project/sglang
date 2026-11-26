# SPDX-License-Identifier: Apache-2.0
"""``cpasync_splitk.cuh`` of sgl-nvidia-mega 72e0907 (sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/cpasync_splitk.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "cpasync_splitk.cuh"
SHA256 = "aef327df9fdd4faa35008d5f0b2067407561842af6b16e8dcbc3f43ac65df488"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// R5-C: cp.async warp split-K projection for 1-8 activation rows (BF16 weight [N, K] row-major, BF16 x [M, K],
// BF16 out [M, N]; FP32 accumulation, one BF16 rounding), as one persistent PDL kernel.
//
// Grid: one CTA per SM (or `ctas`), each owning a contiguous run of full-K output columns (weight rows), so there
// is no cross-CTA reduction. 16 warps split K (K / 16 per warp, in 64-wide steps). Per step and 16-row tile a lane
// (group g, quad lane t) streams two 16-B chunks of weight rows g and g + 8 (the quad covers each row's 128-B line)
// into a thread-private SMEM ring with cp.async; mma.sync m16n8k16 takes the weight rows as A (16 rows) and the
// tokens as B (8 columns). The lane's k values are a fixed bijection of the step's 64 k (same for A and B).
//
// The first `ring` units (4 chunks each) of every thread are issued BEFORE griddepcontrol.wait (weights only); with
// `l2_prefetch` every warp also issues cp.async.bulk.prefetch.L2 for the rest of its rows' K slice. x is read after
// the wait. Summation order (per output): each warp accumulates its K slice in FP32 in step order (4 MMAs of k16 per
// step, hardware order inside an MMA); the 16 warp partials are then summed in warp order 0..15 and rounded to BF16.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace r5c_cpasync_splitk {

constexpr int kThreads = 512, kWarps = kThreads / 32, kMaxTokens = 8;
constexpr int kStep = 64;                        // k per warp step: one 128-B line of each weight row
constexpr int kKPerPass = kWarps * kStep;        // K granularity (1024)
constexpr int kSlotStride = kThreads * 16;       // bytes between a thread's consecutive ring chunks
constexpr int kMaxRegs = 96;                     // 48K registers: room for a co-resident producer CTA (PDL)
constexpr int kXDepth = 4;                       // x steps in flight (registers) after the PDL wait
constexpr int kStamps = 8;                       // dbg stamps per CTA

struct Params {
  const __nv_bfloat16* w;
  const __nv_bfloat16* x;
  __nv_bfloat16* out;
  unsigned long long* dbg;  // optional [grid, 8] globaltimer stamps (start, wait, x, ring, loop, end); null when off
  int64_t w_pitch, x_pitch, out_pitch;  // elements
  int m, n, main_ctas, late_weight, total_weight;  // CTA b owns rows [n*W(b)/total, n*W(b+1)/total)
};

// Row split: weight 8 per CTA below main_ctas, late_weight (0-8) for the rest (the CTAs the scheduler places last,
// e.g. on the SMs a PDL producer still occupies when they cannot co-reside with it).
__host__ __device__ __forceinline__ int64_t row_start(int b, int n, int main_ctas, int late_weight, int total) {
  const int64_t w = b <= main_ctas ? 8ll * b : 8ll * main_ctas + static_cast<int64_t>(late_weight) * (b - main_ctas);
  return static_cast<int64_t>(n) * w / total;
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ldg128_cg(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ unsigned long long global_timer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// T: 16-row tiles per CTA; KS: 64-wide K steps per warp (K = KS * 1024); G: ring units (4 chunks) per thread;
// PF: L2-prefetch the rest of the CTA's weights before the PDL wait.
template <int T, int KS, int G, bool PF>
__global__ void __maxnreg__(kMaxRegs) splitk_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int U = T * KS;  // units per thread: (step, tile), step-major
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int b = blockIdx.x;
  const bool stamp = p.dbg != nullptr && tid == 0;
  if (stamp) p.dbg[kStamps * b] = global_timer();
  const int64_t r0 = row_start(b, p.n, p.main_ctas, p.late_weight, p.total_weight);
  const int rows = static_cast<int>(row_start(b + 1, p.n, p.main_ctas, p.late_weight, p.total_weight) - r0);
  const int k_warp = warp * KS * kStep;
  const uint32_t ring = smem_addr(smem) + tid * 16;
  const __nv_bfloat16* wcta = p.w + r0 * p.w_pitch + k_warp;
  const __nv_bfloat16* wlane = wcta + 8 * t;

  // Unit u = (step u / T, tile u % T): chunk c holds row tile*16 + g + 8*(c>>1), k [k_warp + step*64 + (c&1)*32 + 8t, +8).
  auto issue = [&](int u) {
    const int step = u / T, tile = u % T, slot = u % G;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int row = tile * 16 + g + 8 * (c >> 1);
      if (row < rows) {
        cp_async16(ring + (slot * 4 + c) * kSlotStride, wlane + row * p.w_pitch + step * kStep + (c & 1) * 32);
      }
    }
  };

  // Before the PDL wait: weights only.
#pragma unroll
  for (int u = 0; u < G; ++u) {
    if (u < U) issue(u);
    cp_async_commit();
  }
  if constexpr (PF) {
    for (int row = lane; row < rows; row += 32) {
      const int tile = row >> 4;
      const int step0 = (G - tile + T - 1) / T;  // first step whose (step, tile) unit is not in the ring
      if (step0 < KS) prefetch_l2(wcta + row * p.w_pitch + step0 * kStep, (KS - step0) * kStep * 2);
    }
  }

  pdl_wait();
  if (stamp) p.dbg[kStamps * b + 1] = global_timer();

  // x fragments: lane (g, t) holds token g's k [step*64 + 8t, +8) and [step*64 + 32 + 8t, +8) of its warp's slice;
  // kXDepth steps in flight (step s + kXDepth is loaded once step s is consumed).
  uint4 xf[KS][2];
  const bool token = g < p.m;
  const __nv_bfloat16* xrow = p.x + static_cast<int64_t>(token ? g : 0) * p.x_pitch + k_warp + 8 * t;
  auto load_x = [&](int s) {
#pragma unroll
    for (int h = 0; h < 2; ++h) xf[s][h] = token ? ldg128_cg(xrow + s * kStep + h * 32) : make_uint4(0, 0, 0, 0);
  };
#pragma unroll
  for (int s = 0; s < (kXDepth < KS ? kXDepth : KS); ++s) load_x(s);

  float acc[T][4];
#pragma unroll
  for (int i = 0; i < T; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int step = u / T, tile = u % T, slot = u % G;
    cp_async_wait<G - 1>();  // this thread's unit u has landed (one commit group per unit)
    uint4 a[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) a[c] = lds128(ring + (slot * 4 + c) * kSlotStride);
    // MMA j: A slots (2t, 2t+1) / (2t+8, 2t+9) <- k (8t + 4j' + 0,1) / (+2,3) of chunk half j/2.
    mma16816(acc[tile], a[0].x, a[2].x, a[0].y, a[2].y, xf[step][0].x, xf[step][0].y);
    mma16816(acc[tile], a[0].z, a[2].z, a[0].w, a[2].w, xf[step][0].z, xf[step][0].w);
    mma16816(acc[tile], a[1].x, a[3].x, a[1].y, a[3].y, xf[step][1].x, xf[step][1].y);
    mma16816(acc[tile], a[1].z, a[3].z, a[1].w, a[3].w, xf[step][1].z, xf[step][1].w);
    if (u + G < U) issue(u + G);  // refill the slot just consumed (its registers fed the MMAs above)
    cp_async_commit();
    if (tile == T - 1 && step + kXDepth < KS) load_x(step + kXDepth);
    if (stamp && (u == 0 || u == G - 1)) p.dbg[kStamps * b + (u == 0 ? 2 : 3)] = global_timer();
  }
  if (stamp) p.dbg[kStamps * b + 4] = global_timer();

  pdl_trigger();
  cp_async_wait<0>();
  __syncthreads();

  // In-CTA reduction over the 16 warps (fixed order), then one BF16 rounding.
  constexpr int RS = T * 16 + 1;
  float* red = reinterpret_cast<float*>(smem);  // [warp][token][row]
#pragma unroll
  for (int i = 0; i < T; ++i) {
    const int row = i * 16 + g;
    red[(warp * kMaxTokens + 2 * t) * RS + row] = acc[i][0];
    red[(warp * kMaxTokens + 2 * t + 1) * RS + row] = acc[i][1];
    red[(warp * kMaxTokens + 2 * t) * RS + row + 8] = acc[i][2];
    red[(warp * kMaxTokens + 2 * t + 1) * RS + row + 8] = acc[i][3];
  }
  __syncthreads();
  for (int i = tid; i < p.m * rows; i += kThreads) {
    const int tok = i / rows, row = i - tok * rows;
    float s = red[tok * RS + row];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) s += red[(w * kMaxTokens + tok) * RS + row];
    p.out[tok * p.out_pitch + r0 + row] = __float2bfloat16_rn(s);
  }
  if (p.dbg != nullptr) {
    __syncthreads();
    if (tid == 0) p.dbg[kStamps * b + 5] = global_timer();
  }
}

template <int T, int KS, int G, bool PF>
void launch(const Params& p, int grid, DLDevice device) {
  constexpr size_t ring_bytes = static_cast<size_t>(G) * 4 * kSlotStride;
  constexpr size_t red_bytes = static_cast<size_t>(kWarps) * kMaxTokens * (T * 16 + 1) * 4;
  constexpr size_t bytes = ring_bytes > red_bytes ? ring_bytes : red_bytes;
  static bool configured = false;  // per instantiation (single device per process in the engine)
  if (!configured) {
    CHECK_CUDA(cudaFuncSetAttribute(
        splitk_kernel<T, KS, G, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    configured = true;
  }
  sglang::host::LaunchKernel(grid, kThreads, device, bytes).config({.use_pdl = true})(splitk_kernel<T, KS, G, PF>, p);
}

template <int T, int KS>
void dispatch_ring(const Params& p, int grid, DLDevice device, int ring, bool pf) {
  using sglang::host::RuntimeCheck;
  switch (ring * 2 + (pf ? 1 : 0)) {
    case 8: return launch<T, KS, 4, false>(p, grid, device);
    case 9: return launch<T, KS, 4, true>(p, grid, device);
    case 10: return launch<T, KS, 5, false>(p, grid, device);
    case 11: return launch<T, KS, 5, true>(p, grid, device);
    case 12: return launch<T, KS, 6, false>(p, grid, device);
    case 13: return launch<T, KS, 6, true>(p, grid, device);
    default: RuntimeCheck(false, "cp.async split-K: ring units must be 4, 5 or 6");
  }
}

inline int sm_count(int device) {
  static int cached[64] = {0};
  if (cached[device] == 0) {
    CHECK_CUDA(cudaDeviceGetAttribute(&cached[device], cudaDevAttrMultiProcessorCount, device));
  }
  return cached[device];
}

template <int T, int KS>
const void* kernel_of(int ring, bool pf) {
  switch (ring * 2 + (pf ? 1 : 0)) {
    case 8: return reinterpret_cast<const void*>(splitk_kernel<T, KS, 4, false>);
    case 9: return reinterpret_cast<const void*>(splitk_kernel<T, KS, 4, true>);
    case 10: return reinterpret_cast<const void*>(splitk_kernel<T, KS, 5, false>);
    case 11: return reinterpret_cast<const void*>(splitk_kernel<T, KS, 5, true>);
    case 12: return reinterpret_cast<const void*>(splitk_kernel<T, KS, 6, false>);
    default: return reinterpret_cast<const void*>(splitk_kernel<T, KS, 6, true>);
  }
}

struct Binding {
  // Resource usage of one instantiation: registers * 100000 + local (spill) bytes.
  static int64_t resources(const int64_t tiles, const int64_t ring, const int64_t l2_prefetch) {
    const bool pf = l2_prefetch != 0;
    const int r = static_cast<int>(ring);
    const void* f = tiles == 1 ? kernel_of<1, 7>(r, pf)
                  : tiles == 2 ? kernel_of<2, 7>(r, pf)
                  : tiles == 3 ? kernel_of<3, 7>(r, pf)
                               : kernel_of<4, 7>(r, pf);
    cudaFuncAttributes a;
    CHECK_CUDA(cudaFuncGetAttributes(&a, f));
    return static_cast<int64_t>(a.numRegs) * 100000 + static_cast<int64_t>(a.localSizeBytes);
  }

  // weight [N, K] (row pitch >= K, 16-B aligned), x [M, K] (M <= 8), out [M, N]; BF16, unit inner stride.
  // ring: units (4 x 16 B per thread, 32 KB per CTA each) prefetched before the PDL wait; ctas <= 0: one per SM.
  // reserve / late_weight: the last `reserve` CTAs get late_weight/8 of a normal CTA's rows (0 = none).
  // dbg: int64 [>= 8 * grid] stamps, or an empty tensor.
  static void run(const tvm::ffi::TensorView w, const tvm::ffi::TensorView x, const tvm::ffi::TensorView out,
                  const int64_t ring, const int64_t l2_prefetch, const int64_t ctas, const int64_t reserve,
                  const int64_t late_weight, const tvm::ffi::TensorView dbg) {
    using namespace sglang::host;
    const int64_t n = w.size(0), k = w.size(1), m = x.size(0);
    RuntimeCheck(m >= 1 && m <= kMaxTokens, "cp.async split-K serves 1-8 rows");
    RuntimeCheck(x.size(1) == k && out.size(0) == m && out.size(1) == n, "shapes: w [N, K], x [M, K], out [M, N]");
    RuntimeCheck(w.stride(1) == 1 && x.stride(1) == 1 && out.stride(1) == 1, "unit inner strides");
    RuntimeCheck(w.stride(0) % 8 == 0 && x.stride(0) % 8 == 0, "16-B row pitches for w and x");
    RuntimeCheck(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                 "16-B aligned w and x");
    RuntimeCheck(k % kKPerPass == 0, "K must be a multiple of 1024");
    const int device = w.device().device_id;
    int grid = ctas > 0 ? static_cast<int>(ctas) : sm_count(device);
    if (grid > n) grid = static_cast<int>(n);
    RuntimeCheck(reserve >= 0 && reserve < grid && late_weight >= 0 && late_weight <= 8, "reserve / late weight");
    const int main_ctas = grid - static_cast<int>(reserve), lw = static_cast<int>(late_weight);
    const int total = 8 * main_ctas + lw * static_cast<int>(reserve);
    int max_rows = 0;
    for (int b = 0; b < grid; ++b) {
      const int r = static_cast<int>(row_start(b + 1, n, main_ctas, lw, total) - row_start(b, n, main_ctas, lw, total));
      max_rows = r > max_rows ? r : max_rows;
    }
    const int tiles = (max_rows + 15) / 16;
    RuntimeCheck(tiles >= 1 && tiles <= 4, "at most 64 output columns per CTA");
    const bool use_dbg = dbg.size(0) >= kStamps * grid;
    Params p{static_cast<const __nv_bfloat16*>(w.data_ptr()),
             static_cast<const __nv_bfloat16*>(x.data_ptr()),
             static_cast<__nv_bfloat16*>(out.data_ptr()),
             use_dbg ? static_cast<unsigned long long*>(dbg.data_ptr()) : nullptr,
             w.stride(0),
             x.stride(0),
             out.stride(0),
             static_cast<int>(m),
             static_cast<int>(n),
             main_ctas,
             lw,
             total};
    const int r = static_cast<int>(ring);
    const bool pf = l2_prefetch != 0;
    const int ks = static_cast<int>(k / kKPerPass);
    RuntimeCheck(ks == 7, "cp.async split-K is instantiated for K = 7168");
    switch (tiles) {
      case 1: return dispatch_ring<1, 7>(p, grid, w.device(), r, pf);
      case 2: return dispatch_ring<2, 7>(p, grid, w.device(), r, pf);
      case 3: return dispatch_ring<3, 7>(p, grid, w.device(), r, pf);
      default: return dispatch_ring<4, 7>(p, grid, w.device(), r, pf);
    }
  }
};

}  // namespace r5c_cpasync_splitk
'''
