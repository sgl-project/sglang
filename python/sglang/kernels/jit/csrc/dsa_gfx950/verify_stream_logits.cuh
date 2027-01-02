/// GLM-5.x DSA indexer, target-verify (MTP) logits above the fused path's row
/// cap: a page-streamed scorer whose work is the batch's PAGES, split into equal
/// runs over a grid sized to the GPU, instead of a fixed split per request.
///
/// technique: TokenSpeed #4245 (https://github.com/lightseekorg/tokenspeed/pull/4245,
/// head 48e7944c169a7985691b7b85a22890a5b07e3032), MIT -- one launch on a CU-sized
/// grid, the batch's pages cut request after request into equal runs (one per
/// workgroup), each 64-key page read once and scored against all of its
/// request's draft rows.  Written here for SGLang's PRESHUFFLED 16x16 (token x
/// dim) index-K page and its ue8m0 scales; the MFMA scoring is the fused path's
/// (paged_mqa_logits.cuh logits_hist_m).  No TokenSpeed code is used.
///
/// Per row r (request b = r / NN, draft n = r % NN), per position t < lens[r]:
///   out[r, t] = k_scale_t * sum_h w[r, h] * relu(q8[r, h] . k8_t)
/// positions in [lens[r], end of the page) get -inf; nothing past the last page
/// of the request (or past out's row) is written.  The top-k reads each row only
/// up to its own length.
///
/// Graph-safe: the grid is fixed by the host (CUs x blocks per CU); the page
/// count of every request, the runs and the request each page belongs to come
/// from the device lens / page table.  No atomics, no workspace.

#pragma once

#ifndef USE_ROCM
#error "verify_stream_logits.cuh targets gfx950; it is raw CDNA4 MFMA and wave64"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace dsa_gfx950::vstream {

typedef __attribute__((__vector_size__(8 * sizeof(int)))) int i32x8;
typedef __attribute__((__vector_size__(4 * sizeof(int)))) int i32x4;
typedef __attribute__((__vector_size__(4 * sizeof(float)))) float f32x4;
typedef __attribute__((__vector_size__(2 * sizeof(int)))) int i32x2;

constexpr int kPageTok = 64;
constexpr int kHd = 128;
constexpr int kHeads = 32;
constexpr int kTokStride = 132;
constexpr int kPageBytes = kPageTok * kTokStride;  // 8448
constexpr int kKBytes = kPageTok * kHd;            // 8192
constexpr int kMaxReq = 64;                        // requests one launch takes (one lane each)

union V8 {
  i32x8 v;
  i32x4 h[2];
};

__device__ __forceinline__ f32x4 mfma128(i32x8 a, i32x8 b, f32x4 c) {
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c, 0, 0, 0, 127, 0, 127);
}

__device__ __forceinline__ float xor32(float x, int lane) {
  int v = __builtin_bit_cast(int, x);
  i32x2 r = __builtin_amdgcn_permlane32_swap(v, v, false, false);
  return __builtin_bit_cast(float, (lane & 32) ? r[0] : r[1]);
}
__device__ __forceinline__ float xor16(float x, int lane) {
  int v = __builtin_bit_cast(int, x);
  i32x2 r = __builtin_amdgcn_permlane16_swap(v, v, false, false);
  return __builtin_bit_cast(float, (lane & 16) ? r[0] : r[1]);
}

// One page's K for this lane: token (tt*16 + c), dims [32g, 32g+32) of tile tt.
struct PageK {
  V8 k[4];
  float ks;
};

__device__ __forceinline__ void load_page(PageK& pk, const uint8_t* __restrict__ kv, int phys, int koff, int lane) {
  const uint8_t* base = kv + (size_t)phys * kPageBytes;
  const uint8_t* kb = base + koff;
#pragma unroll
  for (int tt = 0; tt < 4; ++tt) {
    pk.k[tt].h[0] = *(const i32x4*)(kb + tt * 2048);
    pk.k[tt].h[1] = *(const i32x4*)(kb + tt * 2048 + 256);
  }
  pk.ks = ((const float*)(base + kKBytes))[lane];
}

// Score one page against one row: returns this lane's token's logit (before
// the key scale).  Lane (g, c) computes heads 4g..4g+3 and 16+4g..16+4g+3 of
// token tt*16+c, then the four g groups and the four tiles are folded so lane l
// holds token l.
__device__ __forceinline__ float
score_row(const PageK& pk, const V8& qa0, const V8& qa1, const f32x4& w0, const f32x4& w1, int lane, int g) {
  float s[4];
#pragma unroll
  for (int tt = 0; tt < 4; ++tt) {
    const f32x4 z = {0.f, 0.f, 0.f, 0.f};
    f32x4 a0 = mfma128(qa0.v, pk.k[tt].v, z);
    f32x4 a1 = mfma128(qa1.v, pk.k[tt].v, z);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc = fmaf(fmaxf(a0[i], 0.f), w0[i], acc);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc = fmaf(fmaxf(a1[i], 0.f), w1[i], acc);
    s[tt] = acc;
  }
  const bool hi = (g & 2) != 0;
  float A0 = (hi ? s[2] : s[0]) + xor32(hi ? s[0] : s[2], lane);
  float A1 = (hi ? s[3] : s[1]) + xor32(hi ? s[1] : s[3], lane);
  const bool odd = (g & 1) != 0;
  return (odd ? A1 : A0) + xor16(odd ? A0 : A1, lane);
}

template <int NN, int WARPS>
__global__ __launch_bounds__(WARPS * 64) void verify_stream_logits(
    const uint8_t* __restrict__ q,   // [B * NN, 32, 128] e4m3fn
    const uint8_t* __restrict__ kv,  // [pages, 8448]
    const float* __restrict__ wgt,   // [B * NN, 32]
    const int* __restrict__ lens,    // [B * NN] each row's own length
    const int* __restrict__ ptable,  // row b * NN of request b, row stride pt_stride
    float* __restrict__ out,         // [B * NN, out_stride]
    int B,
    int max_pages,
    long long pt_stride,
    long long out_stride) {
  __shared__ int s_pref[kMaxReq + 1];
  const int lane = threadIdx.x & 63;
  const int warp = threadIdx.x >> 6;
  const long long pages_out = (out_stride + kPageTok - 1) / kPageTok;
  const int npages_cap = (long long)max_pages < pages_out ? max_pages : (int)pages_out;

  // ---- each request's page count and their prefix (wave 0, one lane per request)
  if (warp == 0) {
    int np = 0;
    if (lane < B) {
      int L = 0;
#pragma unroll
      for (int n = 0; n < NN; ++n) {
        const int l = lens[lane * NN + n];
        L = l > L ? l : L;
      }
      np = (L + kPageTok - 1) / kPageTok;
      np = np < npages_cap ? np : npages_cap;
    }
    int incl = np;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
      const int t = __shfl_up(incl, o, 64);
      if (lane >= o) incl += t;
    }
    s_pref[lane + 1] = incl;
    if (lane == 0) s_pref[0] = 0;
  }
  __syncthreads();

  // ---- this workgroup's equal run of the batch's pages
  const long long T = s_pref[B];
  const int start = (int)((T * blockIdx.x) / gridDim.x);
  const int end = (int)((T * (blockIdx.x + 1)) / gridDim.x);
  int gp = start + warp;
  if (gp >= end) return;

  const int g = lane >> 4, c = lane & 15;
  const int koff = g * 512 + c * 16;

  // first page of this wave and its request
  int b = 0;
  while (s_pref[b + 1] <= gp)
    ++b;
  PageK cur;
  load_page(cur, kv, ptable[(size_t)b * NN * pt_stride + (gp - s_pref[b])], koff, lane);
  int cb = b, cp = gp - s_pref[b];

  int qb = -1;
  V8 qa0[NN], qa1[NN];
  f32x4 w0[NN], w1[NN];
  int rl[NN];

  while (true) {
    // issue the next page's loads before scoring this one
    const int ngp = gp + WARPS;
    const bool more = ngp < end;
    PageK nxt;
    int nb = cb, np = 0;
    if (more) {
      while (s_pref[nb + 1] <= ngp)
        ++nb;
      np = ngp - s_pref[nb];
      load_page(nxt, kv, ptable[(size_t)nb * NN * pt_stride + np], koff, lane);
    }
    if (cb != qb) {
      qb = cb;
#pragma unroll
      for (int n = 0; n < NN; ++n) {
        const int row = cb * NN + n;
        const uint8_t* qp = q + (size_t)row * (kHeads * kHd) + (size_t)c * kHd + g * 32;
        qa0[n].h[0] = *(const i32x4*)(qp);
        qa0[n].h[1] = *(const i32x4*)(qp + 16);
        qa1[n].h[0] = *(const i32x4*)(qp + 16 * kHd);
        qa1[n].h[1] = *(const i32x4*)(qp + 16 * kHd + 16);
        const float* wp = wgt + (size_t)row * kHeads + g * 4;
        w0[n] = *(const f32x4*)(wp);
        w1[n] = *(const f32x4*)(wp + 16);
        rl[n] = lens[row];
      }
    }
    const long long pos = (long long)cp * kPageTok + lane;
#pragma unroll
    for (int n = 0; n < NN; ++n) {
      const float v = score_row(cur, qa0[n], qa1[n], w0[n], w1[n], lane, g) * cur.ks;
      if (pos < out_stride) out[(size_t)(cb * NN + n) * out_stride + pos] = pos < rl[n] ? v : -INFINITY;
    }
    if (!more) break;
    cur = nxt;
    cb = nb;
    cp = np;
    gp = ngp;
  }
}

inline auto is_fp8_e4m3fn(DLDataType dtype) -> bool {
  return dtype.lanes == 1 && dtype.bits == 8 && dtype.code == kDLFloat8_e4m3fn;
}

}  // namespace dsa_gfx950::vstream

/// Host side: q [B*next_n, 32, 128] e4m3fn, kv [pages, 8448] e4m3fn, weights
/// [B*next_n, 32] fp32, lens [>= B*next_n] int32 (each row's own length),
/// page_table [>= B*next_n, table_pages] int32 (row stride free, columns packed;
/// request b reads row b*next_n), out [B*next_n, cols] fp32 (row packed).
/// `blocks` is the fixed grid (the caller sizes it to the CUs).
struct VerifyStreamLogitsKernel {
  template <int NN>
  static void launch(
      const tvm::ffi::TensorView& q,
      const tvm::ffi::TensorView& kv,
      const tvm::ffi::TensorView& weights,
      const tvm::ffi::TensorView& lens,
      const tvm::ffi::TensorView& page_table,
      const tvm::ffi::TensorView& out,
      int B,
      int blocks,
      DLDevice dev) {
    namespace impl = dsa_gfx950::vstream;
    host::LaunchKernel(dim3(blocks), dim3(4 * 64), dev)(
        impl::verify_stream_logits<NN, 4>,
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(kv.data_ptr()),
        static_cast<const float*>(weights.data_ptr()),
        static_cast<const int*>(lens.data_ptr()),
        static_cast<const int*>(page_table.data_ptr()),
        static_cast<float*>(out.data_ptr()),
        B,
        static_cast<int>(page_table.size(1)),
        static_cast<long long>(page_table.stride(0)),
        static_cast<long long>(out.stride(0)));
  }

  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      int64_t next_n,
      int64_t blocks) {
    using namespace host;
    namespace impl = dsa_gfx950::vstream;
    auto rows_ = SymbolicSize{"rows"};
    auto cols_ = SymbolicSize{"logits_cols"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    auto fp8_ = SymbolicDType{};
    TensorMatcher({rows_, int64_t{impl::kHeads}, int64_t{impl::kHd}}).with_dtype(fp8_).with_device(device_).verify(q);
    TensorMatcher({-1, int64_t{impl::kPageBytes}}).with_dtype(fp8_).with_device(device_).verify(kv);
    RuntimeCheck(impl::is_fp8_e4m3fn(fp8_.unwrap()), "q and the index-K cache must be fp8 e4m3fn");
    TensorMatcher({rows_, int64_t{impl::kHeads}}).with_dtype<fp32_t>().with_device(device_).verify(weights);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(lens);
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device_).with_strides({-1, 1}).verify(page_table);
    TensorMatcher({rows_, cols_}).with_dtype<fp32_t>().with_device(device_).with_strides({-1, 1}).verify(out);
    const int64_t rows = rows_.unwrap();
    RuntimeCheck(next_n >= 2 && next_n <= 6, "next_n must be 2..6, got ", next_n);
    RuntimeCheck(rows % next_n == 0, "rows must be whole requests of next_n");
    const int64_t B = rows / next_n;
    RuntimeCheck(B >= 1 && B <= impl::kMaxReq, "1..", impl::kMaxReq, " requests, got ", B);
    RuntimeCheck(lens.size(0) >= rows, "lens needs one entry per row");
    RuntimeCheck(page_table.size(0) >= rows, "page_table needs one row per q row");
    RuntimeCheck(blocks >= 1 && blocks <= 65535, "blocks out of range: ", blocks);
    const DLDevice dev = device_.unwrap();
    switch (next_n) {
      case 2:
        launch<2>(q, kv, weights, lens, page_table, out, (int)B, (int)blocks, dev);
        break;
      case 3:
        launch<3>(q, kv, weights, lens, page_table, out, (int)B, (int)blocks, dev);
        break;
      case 4:
        launch<4>(q, kv, weights, lens, page_table, out, (int)B, (int)blocks, dev);
        break;
      case 5:
        launch<5>(q, kv, weights, lens, page_table, out, (int)B, (int)blocks, dev);
        break;
      default:
        launch<6>(q, kv, weights, lens, page_table, out, (int)B, (int)blocks, dev);
        break;
    }
  }
};

}  // namespace sglang
