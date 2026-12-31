// SPDX-License-Identifier: Apache-2.0
// SM120 PDL-launched low-M BF16 projection (GEMV) for M = 1..16 rows:
//   out[m, n] = bf16(sum_k x[m, k] * w[n, k])   (FP32 accumulation)
//
// One CTA owns 16 consecutive weight rows and the full K. Its KS warps split K
// into KS contiguous slices of KC x 64 columns; every lane holds its whole
// slice share of the weight tile in registers (2 x KC 32-byte loads), so a CTA
// keeps 16 x K x 2 bytes of weights in flight. The weights are constant, so the
// first EARLY chunks are issued before griddepcontrol.wait and stream while the
// previous kernel drains; x (produced upstream) is read after the wait.
//
// The weight tile is the m16n8k16 A operand (16 weight rows) and x is the B
// operand (8 batch rows per fragment, NB fragments). Each lane loads 16
// contiguous K values of one row; A and B use the same lane-to-K mapping, so a
// fragment covers 64 K columns in 4 MMAs. Warp partials are summed in shared
// memory in a fixed warp order, so results are deterministic and each output
// row depends only on its own x row (and not on M).

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::sm120_pdl_gemv {

namespace {

using bf16 = __nv_bfloat16;

constexpr int kTileRows = 16;
constexpr int kVector = 16;         // BF16 values per lane load (32 bytes)
constexpr int kSpan = 4 * kVector;  // K columns per fragment
constexpr int kMaxRows = 16;

using u32x8 = device::AlignedStorage<uint32_t, 8>;

// One 32-byte load per lane. ld.global.v8.b32 needs PTX ISA 8.8 (CUDA 12.9);
// older toolkits issue the same bytes as two 16-byte loads with the same qualifiers.
#if CUDA_VERSION >= 12090
#define SM120_PDL_GEMV_LOAD(QUAL, r, ptr)                                         \
  asm volatile("ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];" \
               : "=r"(r.data[0]),                                                 \
                 "=r"(r.data[1]),                                                 \
                 "=r"(r.data[2]),                                                 \
                 "=r"(r.data[3]),                                                 \
                 "=r"(r.data[4]),                                                 \
                 "=r"(r.data[5]),                                                 \
                 "=r"(r.data[6]),                                                 \
                 "=r"(r.data[7])                                                  \
               : "l"(ptr)                                                         \
               : "memory")
#else
#define SM120_PDL_GEMV_LOAD(QUAL, r, ptr)                            \
  asm volatile("ld.global" QUAL                                      \
               ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                 \
               "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];" \
               : "=r"(r.data[0]),                                    \
                 "=r"(r.data[1]),                                    \
                 "=r"(r.data[2]),                                    \
                 "=r"(r.data[3]),                                    \
                 "=r"(r.data[4]),                                    \
                 "=r"(r.data[5]),                                    \
                 "=r"(r.data[6]),                                    \
                 "=r"(r.data[7])                                     \
               : "l"(ptr)                                            \
               : "memory")
#endif

// Non-coherent streaming load (after the wait).
__device__ __forceinline__ u32x8 load_weight(void const* ptr) {
  u32x8 r;
  SM120_PDL_GEMV_LOAD(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

// Coherent variant issued before the PDL wait so ptxas keeps it ahead of it.
__device__ __forceinline__ u32x8 load_weight_now(void const* ptr) {
  u32x8 r;
  SM120_PDL_GEMV_LOAD(".L1::no_allocate.L2::256B", r, ptr);
  return r;
}

__device__ __forceinline__ u32x8 load_value(void const* ptr) {
  u32x8 r;
  SM120_PDL_GEMV_LOAD("", r, ptr);
  return r;
}

#undef SM120_PDL_GEMV_LOAD

__device__ __forceinline__ void mma_step(float (&acc)[4], u32x8 const& lo, u32x8 const& hi, u32x8 const& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(lo.data[2 * i]),
          "r"(hi.data[2 * i]),
          "r"(lo.data[2 * i + 1]),
          "r"(hi.data[2 * i + 1]),
          "r"(b.data[2 * i]),
          "r"(b.data[2 * i + 1]));
  }
}

}  // namespace

template <int KS, int KC, int NB, int EARLY, bool PDL>
__global__ void __launch_bounds__(KS * 32) pdl_gemv_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ w,
    bf16* __restrict__ out,
    int64_t x_stride,
    int64_t out_stride,
    int rows,
    int n) {
  constexpr int K = KS * KC * kSpan;
  __shared__ float s_part[KS][NB * 8][kTileRows + 1];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const n0 = blockIdx.x * kTileRows;
  bool const lo_ok = n0 + group < n;
  bool const hi_ok = n0 + group + 8 < n;
  int const column = warp * (KC * kSpan) + quarter * kVector;

  bf16 const* lo_ptr = w + static_cast<int64_t>(lo_ok ? n0 + group : 0) * K + column;
  bf16 const* hi_ptr = w + static_cast<int64_t>(hi_ok ? n0 + group + 8 : 0) * K + column;

  u32x8 wl[KC], wh[KC];
#pragma unroll
  for (int c = 0; c < EARLY; ++c) {
    wl[c] = lo_ok ? load_weight_now(lo_ptr + c * kSpan) : u32x8{};
    wh[c] = hi_ok ? load_weight_now(hi_ptr + c * kSpan) : u32x8{};
  }
  device::PDLTriggerSecondary<PDL>();
  device::PDLWaitPrimary<PDL>();
#pragma unroll
  for (int c = EARLY; c < KC; ++c) {
    wl[c] = lo_ok ? load_weight(lo_ptr + c * kSpan) : u32x8{};
    wh[c] = hi_ok ? load_weight(hi_ptr + c * kSpan) : u32x8{};
  }

  u32x8 xv[NB][KC];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    int const row = group + 8 * b;
    bool const ok = row < rows;
    bf16 const* x_ptr = x + static_cast<int64_t>(ok ? row : 0) * x_stride + column;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
      xv[b][c] = ok ? load_value(x_ptr + c * kSpan) : u32x8{};
    }
  }

  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
  }
#pragma unroll
  for (int c = 0; c < KC; ++c) {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      mma_step(acc[b], wl[c], wh[c], xv[b][c]);
    }
  }

  // acc[b] = {(row g, batch 2q), (row g, batch 2q+1), (row g+8, batch 2q), (row g+8, batch 2q+1)}
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    int const col = b * 8 + quarter * 2;
    s_part[warp][col][group] = acc[b][0];
    s_part[warp][col + 1][group] = acc[b][1];
    s_part[warp][col][group + 8] = acc[b][2];
    s_part[warp][col + 1][group + 8] = acc[b][3];
  }
  __syncthreads();

  if (tid < NB * 8 * kTileRows) {
    int const batch = tid / kTileRows;
    int const r = tid % kTileRows;
    if (batch < rows && n0 + r < n) {
      float sum = s_part[0][batch][r];
#pragma unroll
      for (int s = 1; s < KS; ++s) {
        sum = __fadd_rn(sum, s_part[s][batch][r]);
      }
      out[static_cast<int64_t>(batch) * out_stride + n0 + r] = __float2bfloat16_rn(sum);
    }
  }
}

namespace {

struct Operands {
  bf16 const* x;
  bf16 const* w;
  bf16* out;
  int64_t x_stride;
  int64_t out_stride;
  int rows;
  int n;
  DLDevice device;
};

template <int KS, int KC, int NB, int EARLY, bool PDL>
inline void launch(Operands const& o) {
  int const blocks = (o.n + kTileRows - 1) / kTileRows;
  host::LaunchKernel(blocks, KS * 32, o.device)
      .enable_pdl(PDL)(pdl_gemv_kernel<KS, KC, NB, EARLY, PDL>, o.x, o.w, o.out, o.x_stride, o.out_stride, o.rows, o.n);
}

template <int KS, int KC, int NB>
inline void launch_early(Operands const& o, bool pdl, bool half_early) {
  if (pdl) {
    if (half_early) {
      launch<KS, KC, NB, KC / 2, true>(o);
    } else {
      launch<KS, KC, NB, KC, true>(o);
    }
  } else {
    launch<KS, KC, NB, KC, false>(o);
  }
}

template <int KS, int KC>
inline void launch_nb(Operands const& o, bool pdl, bool half_early) {
  if (o.rows <= 8) {
    launch_early<KS, KC, 1>(o, pdl, half_early);
  } else {
    launch_early<KS, KC, 2>(o, pdl, half_early);
  }
}

}  // namespace

// variant bit 0 selects fewer warps with more chunks each (8 x 4 at K = 2048, 16 x 4 at
// K = 4096); bit 2 issues only half the chunks before the wait.
inline void
pdl_gemv(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t pdl, int64_t variant) {
  using namespace host;
  auto M = SymbolicSize{"rows"};
  auto K = SymbolicSize{"k"};
  auto N = SymbolicSize{"n"};
  auto SX = SymbolicSize{"x_stride"};
  auto SO = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_strides({SX, 1}).with_dtype<bf16>().with_device(device).verify(x);
  TensorMatcher({N, K}).with_dtype<bf16>().with_device(device).verify(w);
  TensorMatcher({M, N}).with_strides({SO, 1}).with_dtype<bf16>().with_device(device).verify(out);
  int const rows = static_cast<int>(M.unwrap());
  int const k = static_cast<int>(K.unwrap());
  RuntimeCheck(rows >= 1 && rows <= kMaxRows, "sm120_pdl_gemv: rows must be 1..16");
  RuntimeCheck(SX.unwrap() % 16 == 0, "sm120_pdl_gemv: x row stride must be a multiple of 16");
  RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0, "sm120_pdl_gemv: x must be 32-byte aligned");
  RuntimeCheck(reinterpret_cast<uintptr_t>(w.data_ptr()) % 32 == 0, "sm120_pdl_gemv: w must be 32-byte aligned");
  Operands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      static_cast<bf16 const*>(w.data_ptr()),
      static_cast<bf16*>(out.data_ptr()),
      SX.unwrap(),
      SO.unwrap(),
      rows,
      static_cast<int>(N.unwrap()),
      x.device(),
  };
  bool const use_pdl = pdl != 0;
  bool const alt = (variant & 1) != 0;
  bool const half_early = (variant & 4) != 0;
  if (k == 512) {
    launch_nb<8, 1>(o, use_pdl, half_early);
  } else if (k == 1024) {
    launch_nb<8, 2>(o, use_pdl, half_early);
  } else if (k == 2048) {
    // Measured after a non-triggering producer: 16 x 2 is 1-4% faster than 8 x 4 on 256-12352 columns.
    if (alt) {
      launch_nb<8, 4>(o, use_pdl, half_early);
    } else {
      launch_nb<16, 2>(o, use_pdl, half_early);
    }
  } else if (k == 4096) {
    if (alt) {
      launch_nb<16, 4>(o, use_pdl, half_early);
    } else {
      launch_nb<32, 2>(o, use_pdl, half_early);
    }
  } else {
    RuntimeCheck(false, "sm120_pdl_gemv: K must be 512, 1024, 2048 or 4096");
  }
}

}  // namespace sglang::sm120_pdl_gemv
