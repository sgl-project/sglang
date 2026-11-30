#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tma_utils.cuh>
#include <sgl_kernel/utils.cuh>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cooperative_groups.h>
#include <cstdint>
#include <cublasLt.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <type_traits>
#include <utility>

#define SGL_WG_STR(A, B, C, D) "%" #A ", %" #B ", %" #C ", %" #D
#define SGL_WG_OUT(A, B, C, D) "+f"(c[A]), "+f"(c[A + 1]), "+f"(c[A + 2]), "+f"(c[A + 3])
#define SGL_WG_STRSEP() ", "
#define SGL_WG_COMMA() ,
#define SGL_REGS1(M, S) M(0, 1, 2, 3)
#define SGL_REGS2(M, S) SGL_REGS1(M, S) S() M(4, 5, 6, 7)

#define SGL_REGS4(M, S) SGL_REGS2(M, S) S() M(8, 9, 10, 11) S() M(12, 13, 14, 15)

#define SGL_REGS6(M, S) SGL_REGS4(M, S) S() M(16, 17, 18, 19) S() M(20, 21, 22, 23)

#define SGL_REGS8(M, S) SGL_REGS6(M, S) S() M(24, 25, 26, 27) S() M(28, 29, 30, 31)
#define SGL_REGS9(M, S) SGL_REGS8(M, S) S() M(32, 33, 34, 35)
#define SGL_REGS10(M, S) SGL_REGS9(M, S) S() M(36, 37, 38, 39)
#define SGL_REGS11(M, S) SGL_REGS10(M, S) S() M(40, 41, 42, 43)
#define SGL_REGS12(M, S) SGL_REGS11(M, S) S() M(44, 45, 46, 47)
#define SGL_REGS13(M, S) SGL_REGS12(M, S) S() M(48, 49, 50, 51)
#define SGL_REGS14(M, S) SGL_REGS13(M, S) S() M(52, 53, 54, 55)
#define SGL_REGS15(M, S) SGL_REGS14(M, S) S() M(56, 57, 58, 59)
#define SGL_REGS16(M, S) SGL_REGS15(M, S) S() M(60, 61, 62, 63)
#define SGL_WGMMA(N, Q, DA, DB, TA)                                                                               \
  asm volatile("wgmma.mma_async.sync.aligned.m64n" #N                                                             \
               "k16.f32.bf16.bf16{" SGL_REGS##Q(SGL_WG_STR, SGL_WG_STRSEP) "},%" #DA ",%" #DB ",1,1,1," #TA ",0;" \
               : SGL_REGS##Q(SGL_WG_OUT, SGL_WG_COMMA)                                                            \
               : "l"(a), "l"(b))
#define SGL_PROJ_WAIT(BAR, PHASE)                                        \
  asm volatile(                                                          \
      "{.reg .pred p;Lwait: mbarrier.try_wait.parity.shared::cta.b64 p," \
      "[%0],%1;@!p bra Lwait;}" ::"r"(BAR),                              \
      "r"(PHASE)                                                         \
      : "memory")
namespace sglang {

template <class Params>
__forceinline__ Params projection_params(TV x, TV w, TV y, i64 seglen) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"m"}, K = SymbolicSize{"k"}, N = SymbolicSize{"n"};
  SGL_CHECK_TENSOR(bf16_t, x, device, M, K);
  SGL_CHECK_TENSOR(bf16_t, w, device, N, K);
  SGL_CHECK_TENSOR(bf16_t, y, device, M, N);
  Params p{};
  p.m = M.unwrap();
  p.n = N.unwrap();
  p.k = K.unwrap();
  p.seglen = seglen;
  p.y = static_cast<decltype(p.y)>(y.data_ptr());
  if constexpr (requires {
                  p.x;
                  p.w;
                }) {
    p.x = static_cast<decltype(p.x)>(x.data_ptr());
    p.w = static_cast<decltype(p.w)>(w.data_ptr());
  }
  return p;
}
template <int NT, int MT, int Threads, class Kernel, class Params>
inline void launch_clustered_projection(Kernel kernel, Params p, TV x, int bytes, i64 seglen) {
  using namespace host;
  SGL_MAX_SMEM(kernel, bytes);
  int splits = (p.k + seglen - 1) / seglen;
  RuntimeCheck(splits <= 8, "at most 8 segments: ", splits);
  LaunchKernel(dim3(splits, p.n / NT, (p.m + MT - 1) / MT), Threads, x.device(), bytes)
      .enable_pdl(true)
      .enable_cluster(dim3(splits, 1, 1))(kernel, p);
}
namespace tma_exact {
extern "C" {
__device__ u32 __nvvm_get_smem_pointer(void*);
}
struct alignas(64) Params {
  CUtensorMap xm, wm;
  bf16_t* y;
  int m, n, k, seglen;
};
template <int N>
SGL_DEVICE void wg(float (&a)[N / 2], u64 da, u64 db);
#define SGL_DEFINE_WG(N, Q, DA, DB, TA)                    \
  template <>                                              \
  SGL_DEVICE void wg<N>(float (&c)[N / 2], u64 a, u64 b) { \
    SGL_WGMMA(N, Q, DA, DB, TA);                           \
  }
SGL_DEFINE_WG(8, 1, 4, 5, 0)
SGL_DEFINE_WG(16, 2, 8, 9, 0)
SGL_DEFINE_WG(32, 4, 16, 17, 0)
SGL_DEFINE_WG(64, 8, 32, 33, 0)
SGL_DEFINE_WG(48, 6, 24, 25, 0)
#undef SGL_DEFINE_WG
SGL_DEVICE u64 descriptor(void* ptr) {
  u64 addr = __nvvm_get_smem_pointer(ptr);
  return (addr >> 4) | (u64(1) << 16) | (u64(64) << 32) | (u64(1) << 62);
}
template <int R>
SGL_DEVICE int swidx(int row, int k) {
  return (k / 64) * (R * 64) + row * 64 + ((k % 64) ^ ((row & 7) * 8));
}
SGL_DEVICE void initbar(u64* b) {
  SGL_MBAR_INIT(__nvvm_get_smem_pointer(b));
}
SGL_DEVICE void expect(u64* b, int bytes) {
  SGL_MBAR_EXPECT(__nvvm_get_smem_pointer(b), bytes);
}
SGL_DEVICE void waitbar(u64* b, int phase) {
  asm volatile("{.reg .pred p;L: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra L;}" ::"r"(
                   __nvvm_get_smem_pointer(b)),
               "r"(phase)
               : "memory");
}
SGL_DEVICE void tmaload(u16* sm, const CUtensorMap* map, u64* bar, int k, int r) {
  asm volatile(SGL_TMA_LOAD(2) "[%0],[%1,{%2,%3}],[%4];" ::"r"(__nvvm_get_smem_pointer(sm)),
               "l"(map),
               "r"(k),
               "r"(r),
               "r"(__nvvm_get_smem_pointer(bar))
               : "memory");
}
// Compute this projection tile.
template <int MT, int NT, int KS, int NS, int PD = 2>
__global__ void kernel(const __grid_constant__ Params p) {
  static_assert(KS == 64);
  const bool Prefetch = MT / 2 <= 16;
  if constexpr (Prefetch) device::PDLTriggerSecondary<true>();
  const int T = 128 * (NT / 64), ST = (MT + NT) * KS, Pending = Prefetch ? 1 : PD;
  extern __shared__ __align__(1024) u16 sm[];
  auto bars = ((u64*)(sm + NS * ST));
  auto empty = bars + NS;
  int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, seg = blockIdx.x, ns = gridDim.x, n0 = blockIdx.y * NT,
      m0 = blockIdx.z * MT;
  int rows = min(MT, p.m - m0), kb = seg * p.seglen, ke = min(p.k, kb + p.seglen), stages = (ke - kb + KS - 1) / KS;
  if (tid == 0)
    for (int s = 0; s < NS; s++) {
      initbar(bars + s);
      asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(__nvvm_get_smem_pointer(empty + s)), "r"(NT / 64)
                   : "memory");
    }
  __syncthreads();
  SGL_MBAR_FENCE();
  auto load = [&](int st) {
    auto ws = sm + (st % NS) * ST;
    auto xs = ws + NT * KS;
    auto bar = bars + (st % NS);
    expect(bar, 2 * (MT + NT) * KS);
    tmaload(ws, &p.wm, bar, kb + st * KS, n0);
    tmaload(xs, &p.xm, bar, kb + st * KS, m0);
  };
  float acc[MT / 2];
  CUTE_UNROLL
  for (int i = 0; i < MT / 2; i++)
    acc[i] = 0;
  if (tid >= T) {
    if (tid == T) {
      if constexpr (Prefetch) {
        for (int st = 0; st < NS && st < stages; st++) {
          auto ws = sm + st * ST;
          auto bar = bars + st;
          expect(bar, 2 * (MT + NT) * KS);
          tmaload(ws, &p.wm, bar, kb + st * KS, n0);
        }
        device::PDLWaitPrimary<true>();
        for (int st = 0; st < NS && st < stages; st++)
          tmaload(sm + st * ST + NT * KS, &p.xm, bars + st, kb + st * KS, m0);
        for (int st = NS; st < stages; st++) {
          waitbar(empty + st % NS, ((st / NS) - 1) & 1);
          load(st);
        }
      } else {
        for (int st = 0; st < stages; st++) {
          if (st >= NS) waitbar(empty + st % NS, ((st / NS) - 1) & 1);
          load(st);
        }
      }
    }
  } else {
    if constexpr (Prefetch) device::PDLWaitPrimary<true>();
    SGL_WG_ARRIVE();
    for (int st = 0; st < stages; st++) {
      waitbar(bars + st % NS, (st / NS) & 1);
      auto ws = sm + (st % NS) * ST;
      auto xs = ws + NT * KS;
      CUTE_UNROLL
      for (int kk = 0; kk < KS; kk += 16) {
        wg<MT>(acc, descriptor(ws + swidx<NT>((tid / 128) * 64, kk)), descriptor(xs + swidx<MT>(0, kk)));
      }
      SGL_WG_COMMIT();
      SGL_WG_WAIT(Pending);
      if (st >= Pending && tid % 128 == 0) {
        auto bar = empty + (st - Pending) % NS;
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(__nvvm_get_smem_pointer(bar)) : "memory");
      }
    }
    SGL_WG_WAIT(0);
  }
  __syncthreads();
  int nr = (tid / 128) * 64 + ((tid % 128) / 32) * 16 + (lane / 4), tc = (lane % 4) * 2;
  if (ns == 1) {
    if (tid < T) {
      CUTE_UNROLL
      for (int j = 0; j < MT / 8; j++) {
        int col = j * 8 + tc;
        if (col < rows) {
          p.y[(m0 + col) * p.n + n0 + nr] = __float2bfloat16_rn(acc[4 * j]);
          p.y[(m0 + col) * p.n + n0 + nr + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
        }
        if (col + 1 < rows) {
          p.y[(m0 + col + 1) * p.n + n0 + nr] = __float2bfloat16_rn(acc[4 * j + 1]);
          p.y[(m0 + col + 1) * p.n + n0 + nr + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
        }
      }
    }
  } else {
    auto sw = [](int i) { return MT > 32 ? i ^ (((i / NT) & 7) * 4) : i; };
    float* ps = ((float*)(sm));
    if (tid < T) {
      CUTE_UNROLL
      for (int j = 0; j < MT / 8; j++) {
        int col = j * 8 + tc;
        ps[sw(col * NT + nr)] = acc[4 * j];
        ps[sw(col * NT + nr + 8)] = acc[4 * j + 2];
        ps[sw((col + 1) * NT + nr)] = acc[4 * j + 1];
        ps[sw((col + 1) * NT + nr + 8)] = acc[4 * j + 3];
      }
    }
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    {
      for (int idx = (tid + seg * (T + 32)) * 4; idx < rows * NT; idx += (T + 32) * ns * 4) {
        float4 a[8];
        a[0] = *((float4*)(cluster.map_shared_rank(ps, 0) + sw(idx)));
        CUTE_UNROLL
        for (int s = 1; s < 8; s++)
          if (s < ns) a[s] = *((float4*)(cluster.map_shared_rank(ps, s) + sw(idx)));
        float4 v = a[0];
        CUTE_UNROLL
        for (int s = 1; s < 8; s++)
          if (s < ns) {
            v.x += a[s].x;
            v.y += a[s].y;
            v.z += a[s].z;
            v.w += a[s].w;
          }
        int r = idx / NT, c = idx % NT;
        auto yy = p.y + (m0 + r) * p.n + n0 + c;
        *((bf16x2_t*)(yy)) = __floats2bfloat162_rn(v.x, v.y);
        *((bf16x2_t*)(yy + 2)) = __floats2bfloat162_rn(v.z, v.w);
      }
    }
    cluster.sync();
  }
}
}  // namespace tma_exact
template <int MT, int NT, int KS, int NS, int PD = 2>
struct DenseTma {
  static constexpr int Threads = 128 * (NT / 64) + 32, Smem = 2 * NS * (MT + NT) * KS + 16 * NS;
  static void run(TV x, TV w, TV y, i64 seglen) {
    using namespace host;
    auto p = projection_params<tma_exact::Params>(x, w, y, seglen);
    int m = p.m, n = p.n, k = p.k, ns = (k + seglen - 1) / seglen;
    u64 xd[2] = {u64(k), u64(m)}, wd[2] = {u64(k), u64(n)}, strides[1] = {u64(k * 2)};
    u32 xb[2] = {64, MT}, wb[2] = {64, NT};
    auto er1 = host::encode_tma(&p.xm, 2, x.data_ptr(), xd, strides, xb);
    auto er2 = host::encode_tma(&p.wm, 2, w.data_ptr(), wd, strides, wb);
    RuntimeCheck(er1 == CUDA_SUCCESS && er2 == CUDA_SUCCESS, "tensor map encode failed");
    RuntimeCheck(ns <= 8 && n % NT == 0, "at most 8 segments and whole column tiles: ", ns, " ", n);
    auto kern = tma_exact::kernel<MT, NT, KS, NS, PD>;
    SGL_MAX_SMEM(kern, Smem);
    LaunchKernel launch(dim3(ns, n / NT, (m + MT - 1) / MT), Threads, x.device(), Smem);
    launch.enable_pdl(MT / 2 <= 16);
    if (ns > 1) launch.enable_cluster(dim3(ns, 1, 1));
    launch(kern, p);
  }
};
namespace router_tma4 {
using namespace cute::SM90;
struct Params {
  CUtensorMap h, l, x;
  float* p;
  int m, n, k, span;
};
__device__ u32 sa(const void* p) {
  return __cvta_generic_to_shared(p);
}
__device__ u64 desc(const void* p) {
  return (u64)(sa(p) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int N>
__device__ void mma(u64 a, u64 b, float* c);
#define SGL_DEFINE_MMA(N, Q, DA, DB, TA)           \
  template <>                                      \
  SGL_DEVICE void mma<N>(u64 a, u64 b, float* c) { \
    SGL_WGMMA(N, Q, DA, DB, TA);                   \
  }
SGL_DEFINE_MMA(16, 2, 8, 9, 1)
SGL_DEFINE_MMA(32, 4, 16, 17, 1)
SGL_DEFINE_MMA(48, 6, 24, 25, 1)
SGL_DEFINE_MMA(64, 8, 32, 33, 1)
SGL_DEFINE_MMA(72, 9, 36, 37, 1)
SGL_DEFINE_MMA(80, 10, 40, 41, 1)
SGL_DEFINE_MMA(88, 11, 44, 45, 1)
SGL_DEFINE_MMA(96, 12, 48, 49, 1)
SGL_DEFINE_MMA(104, 13, 52, 53, 1)
SGL_DEFINE_MMA(112, 14, 56, 57, 1)
SGL_DEFINE_MMA(120, 15, 60, 61, 1)
SGL_DEFINE_MMA(128, 16, 64, 65, 1)
#undef SGL_DEFINE_MMA
__device__ void wait(u64* b, int phase) {
  asm volatile("{.reg .pred p;WAIT: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra WAIT;}" ::"r"(sa(b)),
               "r"(phase)
               : "memory");
}
__device__ void load(u16* sm, const CUtensorMap* map, u64* bar, int i, int j) {
  asm volatile(SGL_TMA_LOAD(2) "[%0],[%1,{%2,%3}],[%4];" ::"r"(sa(sm)), "l"(map), "r"(i), "r"(j), "r"(sa(bar))
               : "memory");
}
// Compute this projection tile.
template <int BM, int ST, bool Cluster = 0>
__global__ void kernel(const __grid_constant__ Params p) {
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
  const int W = BM > 128 ? BM / 2 : BM, T = 128 * ((BM + 127) / 128), E = (128 + BM) * 64;
  extern __shared__ __align__(1024) u16 sm[];
  auto full = (u64*)(sm + ST * E);
  auto empty = full + ST;
  int tid = threadIdx.x, s = Cluster ? blockIdx.x : blockIdx.z, n0 = blockIdx.y * 64,
      m0 = (Cluster ? blockIdx.z : blockIdx.x) * BM, wg = tid / 128;
  int start = s * p.span, stages = (min(p.k, start + p.span) - start + 63) / 64;
  if (tid == 0)
    for (int st = 0; st < ST; st++) {
      SGL_MBAR_INIT(sa(full + st));
      asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(sa(empty + st)), "r"(T / 128) : "memory");
    }
  __syncthreads();
  SGL_MBAR_FENCE();
  if (tid == T) {
    for (int st = 0; st < stages; st++) {
      if (st >= ST) wait(empty + st % ST, ((st / ST) - 1) & 1);
      auto hs = sm + (st % ST) * E;
      auto ls = hs + 4096;
      auto xs = ls + 4096;
      auto bar = full + st % ST;
      SGL_MBAR_EXPECT(sa(bar), 2 * E);
      load(hs, &p.h, bar, n0, start + st * 64);
      load(ls, &p.l, bar, n0, start + st * 64);
      load(xs, &p.x, bar, start + st * 64, m0);
    }
  }
  float ah[W / 2] = {}, al[W / 2] = {};
  if (tid < T) {
    SGL_WG_ARRIVE();
    for (int st = 0; st < stages; st++) {
      wait(full + st % ST, (st / ST) & 1);
      auto hs = sm + (st % ST) * E;
      auto ls = hs + 4096;
      auto xs = ls + 4096;
      CUTE_UNROLL
      for (int k = 0; k < 64; k += 16) {
        mma<W>(desc(hs + k * 64), desc(xs + (wg * W) * 64 + k), ah);
        mma<W>(desc(ls + k * 64), desc(xs + (wg * W) * 64 + k), al);
      }
      SGL_WG_COMMIT();
      SGL_WG_WAIT(1);
      if (st >= 1 && tid % 128 == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(sa(empty + (st - 1) % ST)) : "memory");
    }
    SGL_WG_WAIT(0);
  }
  if constexpr (Cluster) {
    __syncthreads();

    auto sw = [](int i) { return i ^ (((i >> 6) & 7) * 4); };
    float* ph = (float*)sm;
    float* pl = ph + BM * 64;
    if (tid < T) {
      int r = ((tid % 128) / 32) * 16 + (tid % 32) / 4, c = (tid % 4) * 2;
      CUTE_UNROLL
      for (int f = 0; f < W / 8; f++) {
        int col = wg * W + f * 8 + c;
        ph[sw(col * 64 + r)] = ah[f * 4];
        ph[sw(col * 64 + r + 8)] = ah[f * 4 + 2];
        pl[sw(col * 64 + r)] = al[f * 4];
        pl[sw(col * 64 + r + 8)] = al[f * 4 + 2];
        ph[sw((col + 1) * 64 + r)] = ah[f * 4 + 1];
        ph[sw((col + 1) * 64 + r + 8)] = ah[f * 4 + 3];
        pl[sw((col + 1) * 64 + r)] = al[f * 4 + 1];
        pl[sw((col + 1) * 64 + r + 8)] = al[f * 4 + 3];
      }
    }
    auto cl = cooperative_groups::this_cluster();
    cl.sync();
    {
      int S = gridDim.x;
      for (int q = (tid + s * blockDim.x) * 4; q < min(BM, p.m - m0) * 64; q += blockDim.x * S * 4) {
        float4 hs[8], ls[8];
        CUTE_UNROLL
        for (int seg = 0; seg < 8; seg++)
          if (seg < S) {
            hs[seg] = *((float4*)(cl.map_shared_rank(ph, seg) + sw(q)));
            ls[seg] = *((float4*)(cl.map_shared_rank(pl, seg) + sw(q)));
          }
        float4 h = hs[0], l = ls[0];
        CUTE_UNROLL
        for (int seg = 1; seg < 8; seg++)
          if (seg < S) {
            float4 a = hs[seg], b = ls[seg];
            h.x += a.x;
            h.y += a.y;
            h.z += a.z;
            h.w += a.w;
            l.x += b.x;
            l.y += b.y;
            l.z += b.z;
            l.w += b.w;
          }
        float4 out = {h.x + l.x, h.y + l.y, h.z + l.z, h.w + l.w};
        int row = m0 + q / 64, col = n0 + q % 64;
        *((float4*)(p.p + row * 256 + col)) = out;
      }
    }
    cl.sync();
  } else if (tid < T) {
    int r = ((tid % 128) / 32) * 16 + (tid % 32) / 4, c = (tid % 4) * 2;
    auto ph = p.p + (s * 2) * p.m * 256;
    auto pl = ph + p.m * 256;
    CUTE_UNROLL
    for (int f = 0; f < W / 8; f++) {
      int col = m0 + wg * W + f * 8 + c;
      if (col < p.m) {
        ph[col * 256 + n0 + r] = ah[f * 4];
        ph[col * 256 + n0 + r + 8] = ah[f * 4 + 2];
        pl[col * 256 + n0 + r] = al[f * 4];
        pl[col * 256 + n0 + r + 8] = al[f * 4 + 2];
      }
      if (col + 1 < p.m) {
        ph[(col + 1) * 256 + n0 + r] = ah[f * 4 + 1];
        ph[(col + 1) * 256 + n0 + r + 8] = ah[f * 4 + 3];
        pl[(col + 1) * 256 + n0 + r] = al[f * 4 + 1];
        pl[(col + 1) * 256 + n0 + r + 8] = al[f * 4 + 3];
      }
    }
  }
}
}  // namespace router_tma4
template <int BM, int ST, bool Cluster = 0>
struct RouterTma4 {
  static void run(TV x, TV h, TV l, TV out, i64 span) {
    using namespace host;
    router_tma4::Params p{};
    p.p = (float*)out.data_ptr();
    p.m = x.size(0);
    p.n = 256;
    p.k = 8192;
    p.span = span;
    u64 dw[2] = {256, 8192}, dx[2] = {8192, (u64)p.m}, sw[1] = {512}, sx[1] = {16384};
    u32 bw[2] = {64, 64}, bx[2] = {64, BM};
    auto make = [&](CUtensorMap* map, void* ptr, u64* dims, u64* stride, u32* box) {
      auto ret = host::encode_tma(map, 2, ptr, dims, stride, box);
      RuntimeCheck(ret == CUDA_SUCCESS, "map failed");
    };
    make(&p.h, h.data_ptr(), dw, sw, bw);
    make(&p.l, l.data_ptr(), dw, sw, bw);
    make(&p.x, x.data_ptr(), dx, sx, bx);
    const int bytes = 2 * ST * (128 + BM) * 64 + 16 * ST;
    auto kern = router_tma4::kernel<BM, ST, Cluster>;
    SGL_MAX_SMEM(kern, bytes);

    RuntimeDeviceCheck(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    if constexpr (Cluster) {
      int splits = (8192 + span - 1) / span;
      RuntimeCheck(splits <= 8, "at most 8 segments: ", splits);
      LaunchKernel(dim3(splits, 4, (p.m + BM - 1) / BM), 128 * ((BM + 127) / 128) + 32, x.device(), bytes)
          .enable_pdl(true)
          .enable_cluster(dim3(splits, 1, 1))(kern, p);
    } else {
      LaunchKernel(
          dim3((p.m + BM - 1) / BM, 4, (8192 + span - 1) / span), 128 * ((BM + 127) / 128) + 32, x.device(), bytes)
          .enable_pdl(true)(kern, p);
    }
  }
};
struct ProjectionLtChoice {
  int split, id, cluster, option, reduction;
};
template <bool Checked>
inline cublasStatus_t projection_lt_choice(cublasLtMatmulAlgo_t* algo, ProjectionLtChoice& cfg) {
  size_t written;
  cublasStatus_t status;
#define SGL_LT_CHOICE(FIELD, NAME, BYTES)                                                                        \
  status = cublasLtMatmulAlgoConfigGetAttribute(algo, CUBLASLT_ALGO_CONFIG_##NAME, &cfg.FIELD, BYTES, &written); \
  if constexpr (Checked) {                                                                                       \
    if (status != CUBLAS_STATUS_SUCCESS) return status;                                                          \
  }
  SGL_LT_CHOICE(split, SPLITK_NUM, 4)
  SGL_LT_CHOICE(id, ID, 4)
  SGL_LT_CHOICE(cluster, CLUSTER_SHAPE_ID, 2)
  SGL_LT_CHOICE(option, CUSTOM_OPTION, 4)
  SGL_LT_CHOICE(reduction, REDUCTION_SCHEME, 4)
#undef SGL_LT_CHOICE
  return status;
}
struct ProjectionLtConfig {
  int tile, stage, split, reduction, option;
  u16 cluster;
};
template <bool Checked>
inline cublasStatus_t set_projection_lt_attributes(cublasLtMatmulAlgo_t* algo, ProjectionLtConfig cfg) {
  cublasStatus_t status;
#define SGL_LT_ATTRIBUTE(FIELD, NAME, BYTES)                                                           \
  status = cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_##NAME, &cfg.FIELD, BYTES); \
  if constexpr (Checked) {                                                                             \
    if (status != CUBLAS_STATUS_SUCCESS) return status;                                                \
  }
  SGL_LT_ATTRIBUTE(tile, TILE_ID, 4)
  SGL_LT_ATTRIBUTE(stage, STAGES_ID, 4)
  SGL_LT_ATTRIBUTE(split, SPLITK_NUM, 4)
  SGL_LT_ATTRIBUTE(reduction, REDUCTION_SCHEME, 4)
  SGL_LT_ATTRIBUTE(option, CUSTOM_OPTION, 4)
  SGL_LT_ATTRIBUTE(cluster, CLUSTER_SHAPE_ID, 2)
#undef SGL_LT_ATTRIBUTE
  return status;
}
template <bool Sliced = 0>
inline ProjectionLtConfig projection_lt_config(
    int m,
    int n,
    int k,
    int sms,
    int split,
    int tile,
    int cluster,
    int custom,
    int reduction_default,
    int pooler_budget = 0) {
  constexpr int t128[] = {393, 394, 395, 16, 396, 397, 398, 18, 399, 400, 401, 33, 402, 403, 404, 20};
  int tile_id = tile, stage = 35, splitk = split, reduction = reduction_default, option = custom;
  u16 cluster_id = cluster;
  if (split <= 1 && n < 4096) {
    constexpr int t64[] = {10, 312, 313, 13, 314, 315, 316, 15, 317, 318, 319, 26, 320, 321, 322, 17};
    int columns = (n + 63) / 64, max_rows = std::max(1, sms / columns),
        min_rows = std::max(1, (66 + columns - 1) / columns), mt = 128, padding = 100000;
    for (int r = min_rows; r <= max_rows; r++) {
      int tile = ((m + r - 1) / r + 7) / 8 * 8, padded = (m + tile - 1) / tile * tile;
      if (padded < padding || (padded == padding && tile < mt)) {
        padding = padded;
        mt = tile;
      }
    }
    if (Sliced && k == 8192 && n == 512) {
      const int row_tiles = std::max(1, int(pooler_budget) / columns);
      mt = ((m + row_tiles - 1) / row_tiles + 7) / 8 * 8;
    }
    tile_id = t64[mt / 8 - 1];
    cluster_id = 2;
    option = 1;
  }
  if (split > 1) {
    constexpr int t256[] = {486, 487, 488, 35,  489, 490, 491, 21,  492, 493, 494, 495, 496, 497, 498, 24,
                            499, 500, 501, 502, 503, 504, 505, 232, 506, 507, 508, 509, 510, 511, 512, 513};
    if (n < 4096 && m <= 128) {
      tile_id = 27;
      cluster_id = 5;
      option = 0;
    } else if (n < 4096) {
      tile_id = t128[(m + 15) / 16 - 1];
      cluster_id = 2;
      option = 5;
    } else if (split == 2 && n >= 4096 && n < k) {
      constexpr int t192[] = {448, 449, 450, 451, 452, 453, 454, 208, 455, 456, 457, 458, 459, 460, 461, 31};
      int rows = ((m + 1) / 2 + 7) / 8;
      tile_id = t192[rows - 1];
      cluster_id = 2;
      option = 1;
    } else if (split == 2 && m <= 128) {
      tile_id = t128[(m + 7) / 8 - 1];
      cluster_id = 2;
      option = 3;
    } else {
      int reserved = std::min(((m + 31) / 32) * 32, 66), columns = (n + 255) / 256,
          row_tiles = std::max(1, std::min(2, (sms - reserved) / (columns * split)));
      int row_tile = ((m + row_tiles - 1) / row_tiles + 7) / 8;
      tile_id = t256[row_tile - 1];
      cluster_id = row_tiles == 2 ? 5 : 2;
      option = 1;
    }
  }
  if (split <= 1 && n >= 4096 && k >= n) {
    int channels = (n + 127) / 128, row_tiles = std::max(1, (sms * 3 / 4) / channels);
    row_tiles = std::max(row_tiles, (m + 127) / 128);
    int rows = ((m + row_tiles - 1) / row_tiles + 7) / 8;
    tile_id = t128[rows - 1];
    cluster_id = 2;
    option = 1;
  }
  return {tile_id, stage, splitk, reduction, option, cluster_id};
}
inline bool dense_lt(TV x, TV w, TV y, TV workspace, i64 handle, i64 tile, i64 cluster, i64 custom) {
  using namespace host;
  cublasLtHandle_t h = reinterpret_cast<cublasLtHandle_t>(handle);
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  int m = x.size(0), n = w.size(0), k = x.size(1);
  if (m <= 8 && k >= 4096) return false;

  const auto ok = [](cublasStatus_t status) { return status == CUBLAS_STATUS_SUCCESS; };
  const bool ran = [&] {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.device().device_id) != cudaSuccess) return false;
    cublasOperation_t trans = CUBLAS_OP_T;
    size_t bytes = 8 * 1024 * 1024;
    if (!ok(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F)) ||
        !ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans))) ||
        !ok(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k)) ||
        !ok(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k)) ||
        !ok(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n)) || !ok(cublasLtMatmulPreferenceCreate(&pref)) ||
        !ok(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes))))
      return false;
    cublasLtMatmulHeuristicResult_t heuristic{};
    int count = 0;
    if (!ok(cublasLtMatmulAlgoGetHeuristic(h, op, a, b, c, c, pref, 1, &heuristic, &count)) || !count) return false;
    ProjectionLtChoice choice{};
    if (!ok(projection_lt_choice<true>(&heuristic.algo, choice))) return false;
    auto [split, id, stock_cluster, stock_option, reduction_default] = choice;
    if (id != 66 || !(n >= 4096 || (2 * n < k && split <= 1 && stock_cluster == 7 && stock_option == 3) ||
                      (2 * n < k && m > 128 && split > 1) || (2 * n < k && split == 2 && m <= 128)))
      return false;
    cublasLtMatmulAlgo_t algo;
    if (!ok(cublasLtMatmulAlgoInit(
            h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 66, &algo)))
      return false;
    auto config = projection_lt_config(m, n, k, sms, split, tile, cluster, custom, reduction_default);
    cublasLtMatmulHeuristicResult_t check{};
    if (!ok(set_projection_lt_attributes<true>(&algo, config)) ||
        !ok(cublasLtMatmulAlgoCheck(h, op, a, b, c, c, &algo, &check)) || !ok(check.state) ||
        check.workspaceSize > size_t(workspace.size(0)))
      return false;
    float alpha = 1, beta = 0;
    auto stream = cudaStream_t(TVMFFIEnvGetStream(x.device().device_type, x.device().device_id));
    return ok(cublasLtMatmul(
        h,
        op,
        &alpha,
        w.data_ptr(),
        a,
        x.data_ptr(),
        b,
        &beta,
        y.data_ptr(),
        c,
        y.data_ptr(),
        c,
        &algo,
        workspace.data_ptr(),
        workspace.size(0),
        stream));
  }();
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  if (a) cublasLtMatrixLayoutDestroy(a);
  if (b) cublasLtMatrixLayoutDestroy(b);
  if (c) cublasLtMatrixLayoutDestroy(c);
  if (op) cublasLtMatmulDescDestroy(op);
  return ran;
}
namespace dense_deep8 {
template <int T>
struct Op;
template <>
struct Op<8> {
  using type = cute::SM90::GMMA::MMA_64x8x16_F32BF16BF16_SS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
};
template <int T, size_t... I>
SGL_DEVICE void mma(u64 a, u64 b, float (&d)[T / 2], std::index_sequence<I...>) {
  Op<T>::type::fma(a, b, d[I]...);
}
SGL_DEVICE u64 desc(void* p, int ks) {
  return ((__cvta_generic_to_shared(p) & 0x3ffff) >> 4) | (u64(1) << 16) | (u64(ks) << 32) | (u64(1) << 62);
}
template <int R>
SGL_DEVICE int ix(int r, int k) {
  return (k / 64) * (R * 64) + r * 64 + ((k % 64) ^ ((r & 7) * 8));
}
struct Params {
  CUtensorMap wmap, xmap;
  const u16 *x, *w;
  u16* y;
  int m, n, k, seglen;
};
}  // namespace dense_deep8
template <int T, int NT, int Threads, bool Resident, class Params>
SGL_DEVICE void
store_clustered_projection(const Params& p, float (&d)[T / 2], u16* sm, int m0, int n0, int seg, int tid) {
  int lane = tid % 32, warp = Resident ? (tid % 128) / 32 : tid / 32, feature = Resident ? (tid / 128) * 64 : 0;
  if (gridDim.x == 1) {
    CUTE_UNROLL
    for (int j = 0; j < T / 8; ++j) {
      int r = feature + warp * 16 + lane / 4, m = m0 + j * 8 + (lane % 4) * 2;
      if (m < p.m) {
        p.y[(i64)m * p.n + n0 + r] = __bfloat16_as_ushort(__float2bfloat16_rn(d[j * 4]));
        p.y[(i64)m * p.n + n0 + r + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(d[j * 4 + 2]));
      }
      if (m + 1 < p.m) {
        p.y[(i64)(m + 1) * p.n + n0 + r] = __bfloat16_as_ushort(__float2bfloat16_rn(d[j * 4 + 1]));
        p.y[(i64)(m + 1) * p.n + n0 + r + 8] = __bfloat16_as_ushort(__float2bfloat16_rn(d[j * 4 + 3]));
      }
    }
  }

  else {
    float* part = ((float*)(sm));
    CUTE_UNROLL
    for (int j = 0; j < T / 8; ++j) {
      int r = feature + warp * 16 + lane / 4, m = j * 8 + (lane % 4) * 2;
      part[m * NT + r] = d[j * 4];
      part[(m + 1) * NT + r] = d[j * 4 + 1];
      part[m * NT + r + 8] = d[j * 4 + 2];
      part[(m + 1) * NT + r + 8] = d[j * 4 + 3];
    }
    auto cl = cooperative_groups::this_cluster();
    cl.sync();
    for (int i = (tid + seg * Threads) * 4; i < NT * T; i += Threads * gridDim.x * 4) {
      float4 v[8];
      v[0] = *((float4*)(cl.map_shared_rank(part, 0) + i));
      CUTE_UNROLL
      for (int s = 1; s < 8; ++s)
        if (s < gridDim.x) v[s] = *((float4*)(cl.map_shared_rank(part, s) + i));
      float4 a = v[0];
      CUTE_UNROLL
      for (int s = 1; s < 8; ++s)
        if (s < gridDim.x) {
          a.x += v[s].x;
          a.y += v[s].y;
          a.z += v[s].z;
          a.w += v[s].w;
        }
      int m = i / NT, r = i % NT;
      if (m0 + m < p.m) {
        uint2 q;
        auto* h = ((bf16x2_t*)(&q));
        h[0] = __floats2bfloat162_rn(a.x, a.y);
        h[1] = __floats2bfloat162_rn(a.z, a.w);
        *((uint2*)(p.y + (i64)(m0 + m) * p.n + n0 + r)) = q;
      }
    }
    cl.sync();
  }
}

// Compute this projection tile.
template <int T, int KS, int ST, int Pending, bool Sync>
__global__ void dense_deep8_kernel(const __grid_constant__ dense_deep8::Params p) {
  using namespace dense_deep8;
  extern __shared__ __align__(128) u16 sm[];
  const int WE = 64 * KS, XE = T * KS, SE = WE + XE;
  device::PDLTriggerSecondary<true>();
  int tid = threadIdx.x;
  const int n0 = blockIdx.y * 64, m0 = blockIdx.z * T, seg = blockIdx.x, kb = seg * p.seglen,
            ke = min(p.k, kb + p.seglen), nst = (ke - kb + KS - 1) / KS;
  u64* bars = ((u64*)(sm + ST * SE));
  if (tid == 0)
    for (int i = 0; i < ST; ++i) {
      u32 b = SGL_SMEM(bars + i);
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(b));
    }
  __syncthreads();
  auto load = [&](int st, bool input = 1) {
    if (tid == 0) {
      u32 ws = SGL_SMEM(sm + (st % ST) * SE), xs = ws + WE * 2, bar = SGL_SMEM(bars + st % ST);
      int kg = kb + st * KS;
      SGL_MBAR_EXPECT(bar, SE * 2);
      asm volatile(SGL_TMA_LOAD(3) "[%0],[%1,{0,%3,%2}],[%4];" ::"r"(ws), "l"(&p.wmap), "r"(kg / 64), "r"(n0), "r"(bar)
                   : "memory");
      if (input)
        asm volatile(
            SGL_TMA_LOAD(3) "[%0],[%1,{0,%3,%2}],[%4];" ::"r"(xs), "l"(&p.xmap), "r"(kg / 64), "r"(m0), "r"(bar)
            : "memory");
    }
  };
  for (int st = 0; st < ST - Pending - 1; ++st)
    if (st < nst) load(st, false);
  device::PDLWaitPrimary<true>();
  if (tid == 0)
    for (int st = 0; st < ST - Pending - 1 && st < nst; st++) {
      u32 xs = SGL_SMEM(sm + (st % ST) * SE + WE), bar = SGL_SMEM(bars + st % ST);
      asm volatile(SGL_TMA_LOAD(3) "[%0],[%1,{0,%3,%2}],[%4];" ::"r"(xs),
                   "l"(&p.xmap),
                   "r"((kb + st * KS) / 64),
                   "r"(m0),
                   "r"(bar)
                   : "memory");
    }
  float d[T / 2] = {0};
  SGL_WG_ARRIVE();
  for (int st = 0; st < nst; ++st) {
    if (st + ST - Pending - 1 < nst) load(st + ST - Pending - 1);
    u32 bar = SGL_SMEM(bars + st % ST);
    int phase = (st / ST) & 1;
    SGL_PROJ_WAIT(bar, phase);
    if constexpr (Sync) __syncthreads();
    u16 *ws = sm + (st % ST) * SE, *xs = ws + WE;
    CUTE_UNROLL
    for (int k = 0; k < KS; k += 16) {
      if (st * KS + k < ke - kb)
        mma<T>(desc(ws + ix<64>(0, k), 64), desc(xs + ix<T>(0, k), 64), d, std::make_index_sequence<T / 2>{});
    }
    SGL_WG_COMMIT();
    SGL_WG_WAIT(Pending);
    if constexpr (Sync) __syncthreads();
  }
  SGL_WG_WAIT(0);
  store_clustered_projection<T, 64, 128, false>(p, d, sm, m0, n0, seg, tid);
}
template <int T, int KS, int ST, int Pending, bool Sync>
struct DenseDeep8 {
  static void run(TV x, TV w, TV y, i64 seglen) {
    using namespace host;
    auto p = projection_params<dense_deep8::Params>(x, w, y, seglen);
    int m = p.m, n = p.n, k = p.k;
    u64 wd[3] = {64, (u64)n, (u64)(k / 64)}, xd[3] = {64, (u64)m, (u64)(k / 64)}, stride[2] = {(u64)k * 2, 128};
    u32 wb[3] = {64, 64, KS / 64}, xb[3] = {64, T, KS / 64};
    auto code = host::encode_tma(&p.wmap, 3, (void*)w.data_ptr(), wd, stride, wb);
    RuntimeCheck(code == CUDA_SUCCESS, "weight tensor map failed");
    code = host::encode_tma(&p.xmap, 3, (void*)x.data_ptr(), xd, stride, xb);
    RuntimeCheck(code == CUDA_SUCCESS, "activation tensor map failed");
    const int SM = ST * (64 + T) * KS * 2 + ST * 8;
    auto kernel = dense_deep8_kernel<T, KS, ST, Pending, Sync>;
    launch_clustered_projection<64, T, 128>(kernel, p, x, SM, seglen);
  }
};
namespace dense_resident_input {
using namespace dense_deep8;
SGL_DEVICE int wix(int r, int k, int ks) {
  int a = (r / 8) * (8 * ks) + (k / 64) * 512 + (r % 8) * 64 + k % 64;
  return a ^ ((a >> 3) & 56);
}
}  // namespace dense_resident_input
// Compute this projection tile.
template <int T, int NT, int KS, int ST, int Pending, bool Sync>
__global__ void dense_resident_input_kernel(const __grid_constant__ dense_resident_input::Params p) {
  using namespace dense_resident_input;
  extern __shared__ __align__(128) u16 sm[];
  const int WE = NT * KS, Threads = 128 * (NT / 64), SE = WE;
  device::PDLTriggerSecondary<true>();
  int tid = threadIdx.x;
  const int n0 = blockIdx.y * NT, m0 = blockIdx.z * T, seg = blockIdx.x, kb = seg * p.seglen,
            ke = min(p.k, kb + p.seglen), nst = (ke - kb + KS - 1) / KS;
  u16* allx = sm + ST * SE;
  u64 *bars = ((u64*)(allx + T * p.seglen)), *xbar = bars + ST;
  if (tid == 0)
    for (int i = 0; i < ST + 1; ++i) {
      u32 b = SGL_SMEM(bars + i);
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(b));
    }
  __syncthreads();
  auto load = [&](int st) {
    if (tid == 0) {
      u32 ws = SGL_SMEM(sm + (st % ST) * SE), bar = SGL_SMEM(bars + st % ST);
      int kg = kb + st * KS;
      SGL_MBAR_EXPECT(bar, SE * 2);
      asm volatile(
          SGL_TMA_LOAD(4) "[%0],[%1,{0,0,%2,%3}],[%4];" ::"r"(ws), "l"(&p.wmap), "r"(kg / 64), "r"(n0 / 8), "r"(bar)
          : "memory");
    }
  };
  for (int st = 0; st < ST - Pending - 1; ++st)
    if (st < nst) load(st);
  device::PDLWaitPrimary<true>();
  if (tid == 0) {
    u32 bar = SGL_SMEM(xbar);
    SGL_MBAR_EXPECT(bar, 2 * T * p.seglen);
    asm volatile(
        SGL_TMA_LOAD(3) "[%0],[%1,{0,%2,%3}],[%4];" ::"r"(SGL_SMEM(allx)), "l"(&p.xmap), "r"(m0), "r"(kb / 64), "r"(bar)
        : "memory");
  }
  asm volatile("{.reg .pred q;W: mbarrier.try_wait.parity.shared::cta.b64 q,[%0],0;@!q bra W;}" ::"r"(SGL_SMEM(xbar))
               : "memory");
  float d[T / 2] = {0};
  SGL_WG_ARRIVE();
  for (int st = 0; st < nst; ++st) {
    if (st + ST - Pending - 1 < nst) load(st + ST - Pending - 1);
    u32 bar = SGL_SMEM(bars + st % ST);
    int phase = (st / ST) & 1;
    SGL_PROJ_WAIT(bar, phase);
    u16 *ws = sm + (st % ST) * SE, *xs = allx + st * T * KS;
    CUTE_UNROLL
    for (int k = 0; k < KS; k += 16) {
      if (st * KS + k < ke - kb)
        mma<T>(
            desc(ws + wix((tid / 128) * 64, k, KS), KS),
            desc(xs + ix<T>(0, k), 64),
            d,
            std::make_index_sequence<T / 2>{});
    }
    SGL_WG_COMMIT();
    SGL_WG_WAIT(Pending);
    if constexpr (Sync) __syncthreads();
  }
  SGL_WG_WAIT(0);
  __syncthreads();
  store_clustered_projection<T, NT, Threads, true>(p, d, sm, m0, n0, seg, tid);
}
template <int T, int NT, int KS, int ST, int Pending, bool Sync>
struct DenseResidentInput {
  static void run(TV x, TV w, TV y, i64 seglen) {
    using namespace host;
    auto p = projection_params<dense_resident_input::Params>(x, w, y, seglen);
    int m = p.m, n = p.n, k = p.k;
    u64 wd[4] = {64, 8, u64(k / 64), u64(n / 8)}, xd[3] = {64, u64(m), u64(k / 64)}, stride[2] = {u64(k * 2), 128},
        wstride[3] = {u64(k * 2), 128, u64(k * 16)};
    u32 wb[4] = {64, 8, KS / 64, NT / 8}, xb[3] = {64, T, u32(seglen / 64)};
    auto code = host::encode_tma(&p.wmap, 4, (void*)w.data_ptr(), wd, wstride, wb);
    RuntimeCheck(code == CUDA_SUCCESS, "weight tensor map failed");
    code = host::encode_tma(&p.xmap, 3, (void*)x.data_ptr(), xd, stride, xb);
    RuntimeCheck(code == CUDA_SUCCESS, "activation tensor map failed");
    int SM = std::max(int(ST * NT * KS * 2 + T * seglen * 2 + (ST + 1) * 8), T * NT * 4);
    auto kernel = dense_resident_input_kernel<T, NT, KS, ST, Pending, Sync>;
    launch_clustered_projection<NT, T, 128 * (NT / 64)>(kernel, p, x, SM, seglen);
  }
};
namespace small_stream {
SGL_DEVICE unsigned smptr(void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}
SGL_DEVICE void tma_load(void* dst, const CUtensorMap* map, int k, int n, u64* bar) {
  asm volatile(SGL_TMA_LOAD(3, "tile.") "[%0],[%1,{0,%2,%3}],[%4];" ::"r"(smptr(dst)),
               "l"(map),
               "r"(n),
               "r"(k / 64),
               "r"(smptr(bar))
               : "memory");
}
struct Params {
  CUtensorMap xmap, wmap;
  u16* y;
  int m, n, k, seg;
};
template <int N>
struct WgOp;
template <>
struct WgOp<8> {
  using type = cute::SM90::GMMA::MMA_64x8x16_F32BF16BF16_SS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
};
template <int N, size_t... I>
SGL_DEVICE void wg_impl(float (&c)[N / 2], u64 a, u64 b, std::index_sequence<I...>) {
  WgOp<N>::type::fma(a, b, c[I]...);
}
template <int N>
SGL_DEVICE void wg(float (&c)[N / 2], u64 a, u64 b) {
  wg_impl<N>(c, a, b, std::make_index_sequence<N / 2>{});
}
SGL_DEVICE u64 desc(void* p) {
  return u64(smptr(p) >> 4) | (u64(1) << 16) | (u64(64) << 32) | (u64(1) << 62);
}
// Compute this projection tile.
template <int NT, int MT, int KS, int WN, int WM>
__global__ void kernel(const __grid_constant__ Params p) {
  const int NS = WN, TH = 128, STR = KS, STAGE = (NT + MT) * STR, TILE = NT * MT;
  extern __shared__ __align__(128) u16 sm[];
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, seg = blockIdx.x, S = gridDim.x, n0 = blockIdx.y * NT,
      m0 = blockIdx.z * MT;
  int kb = seg * p.seg, ke = min(p.k, kb + p.seg), nst = (ke - kb + KS - 1) / KS, nr = min(NT, p.n - n0),
      mr = min(MT, p.m - m0);
  u64* bars = ((u64*)(sm + NS * STAGE));
  if (tid == 0) {
    for (int i = 0; i < NS; i++)
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(smptr(bars + i)));
    SGL_MBAR_FENCE();
  }
  __syncthreads();
  auto load_w = [&](int st) {
    if (tid == 0) {
      int slot = st % NS;
      u64* bar = bars + slot;
      SGL_MBAR_EXPECT(smptr(bar), STAGE * 2);
      tma_load(sm + slot * STAGE, &p.wmap, kb + st * KS, n0, bar);
    }
  };
  auto load_x = [&](int st) {
    if (tid == 0) tma_load(sm + (st % NS) * STAGE + NT * STR, &p.xmap, kb + st * KS, m0, bars + (st % NS));
  };
  auto load = [&](int st) {
    load_w(st);
    load_x(st);
  };
  for (int i = 0; i < NS; i++)
    if (i < nst) load_w(i);
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
  for (int i = 0; i < NS; i++)
    if (i < nst) load_x(i);
  float acc[MT / 2] = {};
  SGL_WG_ARRIVE();
  for (int st = 0; st < nst; st++) {
    unsigned addr = smptr(bars + (st % NS));
    int phase = (st / NS) & 1;
    asm volatile("{.reg .pred p;WAIT: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra WAIT;}" ::"r"(addr),
                 "r"(phase)
                 : "memory");
    __syncthreads();
    u16* a = sm + (st % NS) * STAGE;
    u16* b = a + NT * KS;
    int len = min(KS, ke - kb - st * KS);
    u64 ad = desc(a), bd = desc(b);
    if (len == KS) {
      CUTE_UNROLL
      for (int kk = 0; kk < KS; kk += 16)
        wg<MT>(acc, ad + (kk / 64) * NT * 8 + (kk % 64) / 8, bd + (kk / 64) * MT * 8 + (kk % 64) / 8);
    } else {
      CUTE_UNROLL
      for (int kk = 0; kk < KS; kk += 16)
        if (kk < len) wg<MT>(acc, ad + (kk / 64) * NT * 8 + (kk % 64) / 8, bd + (kk / 64) * MT * 8 + (kk % 64) / 8);
    }

    SGL_WG_COMMIT();
    if constexpr (WM == 1)
      SGL_WG_WAIT(1);
    else if constexpr (WM == 2)
      asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
    else
      SGL_WG_WAIT(0);
    __syncthreads();
    if (st >= WM && st + NS - WM < nst) load(st + NS - WM);
  }
  SGL_WG_WAIT(0);
  float* part = ((float*)(sm));
  int rn = warp * 16 + lane / 4;
  CUTE_UNROLL
  for (int j = 0; j < MT / 8; j++) {
    int rm = j * 8 + (lane % 4) * 2;
    part[rm * NT + rn] = acc[j * 4 + 0];
    part[(rm + 1) * NT + rn] = acc[j * 4 + 1];
    part[rm * NT + rn + 8] = acc[j * 4 + 2];
    part[(rm + 1) * NT + rn + 8] = acc[j * 4 + 3];
  }
  auto cluster = cooperative_groups::this_cluster();
  if (S > 1)
    cluster.sync();
  else
    __syncthreads();
  for (int idx = (seg * TH + tid) * 4; idx < mr * NT; idx += S * TH * 4) {
    float4 v;
    if (S == 1)
      v = *((float4*)(part + idx));
    else {
      float4 pv[8];
      CUTE_UNROLL
      for (int r = 0; r < 8; r++)
        if (r < S) pv[r] = *((float4*)(cluster.map_shared_rank(part + idx, r)));
      v = pv[0];
      CUTE_UNROLL
      for (int r = 1; r < 8; r++)
        if (r < S) {
          v.x += pv[r].x;
          v.y += pv[r].y;
          v.z += pv[r].z;
          v.w += pv[r].w;
        }
    }
    int r = idx / NT, c = idx % NT;
    if (c < nr) {
      bf16x2_t a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      *((uint2*)(p.y + (m0 + r) * p.n + n0 + c)) = make_uint2(*((unsigned*)(&a)), *((unsigned*)(&b)));
    }
  }
  if (S > 1) cluster.sync();
}
}  // namespace small_stream
template <class Tag>
inline CUresult encode_projection_3d(CUtensorMap* map, void* ptr, int rows, int cols, int tile_rows, int tile_k) {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  const cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)cols / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)cols * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)tile_rows, (cuuint32_t)tile_k / 64}, element[3] = {1, 1, 1};
  return fn(
      map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3,
      ptr,
      dims,
      strides,
      box,
      element,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <int NT, int MT, int KS, int WN, int WM>
struct SmallStream {
  static void run(TV x, TV w, TV y, i64 seg) {
    using namespace host;
    using namespace small_stream;
    int m = x.size(0), k = x.size(1), n = w.size(0), S = (k + seg - 1) / seg;
    Params p{};
    p.y = (u16*)y.data_ptr();
    p.m = m;
    p.n = n;
    p.k = k;
    p.seg = seg;
    auto encode = [](CUtensorMap* map, void* ptr, int rows, int cols, int tile_rows) {
      auto err = encode_projection_3d<SmallStream>(map, ptr, rows, cols, tile_rows, KS);
      RuntimeCheck(err == CUDA_SUCCESS, "TMA descriptor failed ", int(err));
    };
    encode(&p.xmap, x.data_ptr(), m, k, MT);
    encode(&p.wmap, w.data_ptr(), n, k, NT);
    const int TH = 128, SM = WN * (NT + MT) * KS * 2 + WN * 8;
    RuntimeCheck(S <= 8, "at most 8 segments: ", S);
    auto f = kernel<NT, MT, KS, WN, WM>;
    SGL_MAX_SMEM(f, SM);
    LaunchKernel(dim3(S, (n + NT - 1) / NT, (m + MT - 1) / MT), TH, x.device(), SM)
        .enable_pdl(true)
        .enable_cluster(dim3(S, 1, 1))(f, p);
  }
};
namespace dense_pdl {
using small_stream::smptr, small_stream::tma_load, small_stream::wg;
struct Params {
  CUtensorMap xmap, wmap;
  u16* y;
  int m, n, k, seg, nt;
};
SGL_DEVICE u64 desc(void* p) {
  return u64((smptr(p) >> 4) & 0x3fff) | (u64(1) << 16) | (u64(64) << 32) | (u64(1) << 62);
}

// Compute this projection tile.
__global__ void whole_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) u16 sm[];
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, NT = p.nt, KS = p.seg, S = gridDim.x, seg = blockIdx.x,
      n0 = blockIdx.y * NT;
  int kb = seg * KS, ke = min(p.k, kb + KS), weight = NT * KS, bytes = (NT + 8) * KS * 2;
  auto bar = ((u64*)(sm + (NT + 8) * KS));
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(smptr(bar)));
    SGL_MBAR_FENCE();
    SGL_MBAR_EXPECT(smptr(bar), bytes);
    tma_load(sm, &p.wmap, kb, n0, bar);
  }
  __syncthreads();
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
  if (tid == 0) tma_load(sm + weight, &p.xmap, kb, 0, bar);
  unsigned addr = smptr(bar);
  asm volatile("{.reg .pred p;WAIT: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0;@!p bra WAIT;}" ::"r"(addr)
               : "memory");
  __syncthreads();
  float acc[4] = {};
  u64 ad = desc(sm), bd = desc(sm + weight);
  SGL_WG_ARRIVE();
  for (int kk = 0; kk < ke - kb; kk += 64) {
    CUTE_UNROLL
    for (int q = 0; q < 64; q += 16)
      wg<8>(acc, ad + (kk / 64) * NT * 8 + q / 8, bd + (kk / 64) * 8 * 8 + q / 8);
    asm volatile("wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 2;" ::: "memory");
  }
  SGL_WG_WAIT(0);
  __syncthreads();
  float* part = ((float*)(sm));
  int rn = warp * 16 + lane / 4, rm = (lane % 4) * 2;
  if (rn < NT) {
    part[rm * NT + rn] = acc[0];
    part[(rm + 1) * NT + rn] = acc[1];
  }
  if (rn + 8 < NT) {
    part[rm * NT + rn + 8] = acc[2];
    part[(rm + 1) * NT + rn + 8] = acc[3];
  }
  auto cluster = cooperative_groups::this_cluster();
  cluster.sync();
  for (int idx = (seg * 128 + tid) * 4; idx < p.m * NT; idx += S * 128 * 4) {
    float4 sums[8];
    CUTE_UNROLL
    for (int r = 0; r < 8; r++)
      if (r < S) sums[r] = *((float4*)(cluster.map_shared_rank(part + idx, r)));
    float4 v = sums[0];
    CUTE_UNROLL
    for (int r = 1; r < 8; r++)
      if (r < S) {
        v.x += sums[r].x;
        v.y += sums[r].y;
        v.z += sums[r].z;
        v.w += sums[r].w;
      }
    int row = idx / NT, c = idx % NT;
    if (n0 + c < p.n) {
      bf16x2_t a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      *((uint2*)(p.y + row * p.n + n0 + c)) = make_uint2(*((unsigned*)(&a)), *((unsigned*)(&b)));
    }
  }
  cluster.sync();
}
}  // namespace dense_pdl
inline void whole_dense(TV x, TV w, TV y, i64 segment, i64 channels, i64 policy) {
  using namespace host;
  using namespace dense_pdl;
  Params p{};
  p.m = x.size(0);
  p.k = x.size(1);
  p.n = w.size(0);
  p.seg = segment;
  p.nt = channels;
  p.y = (u16*)y.data_ptr();
  auto encode = [](CUtensorMap* map, void* ptr, int rows, int cols, int tile_rows, int tile_k) {
    auto e = encode_projection_3d<dense_pdl::Params>(map, ptr, rows, cols, tile_rows, tile_k);
    RuntimeCheck(e == CUDA_SUCCESS, "TMA", int(e));
  };
  encode(&p.xmap, x.data_ptr(), p.m, p.k, 8, segment);
  encode(&p.wmap, w.data_ptr(), p.n, p.k, channels, segment);
  int sm = (channels + 8) * segment * 2 + 8;
  SGL_MAX_SMEM(whole_kernel, sm);
  int S = (p.k + segment - 1) / segment;
  RuntimeCheck(S <= 8, "at most 8 segments: ", S);
  LaunchKernel launch(dim3(S, (p.n + channels - 1) / channels), 128, x.device(), sm);
  launch.enable_pdl(true).enable_cluster(dim3(S, 1, 1));
  launch(whole_kernel, p);
}
}  // namespace sglang

#undef SGL_PROJ_WAIT
