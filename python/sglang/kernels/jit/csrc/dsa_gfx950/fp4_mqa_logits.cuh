/// Kimi-K3.1 DSA indexer, the FP4 decode logits kernel: paged MQA logits of
/// e2m1 queries over the page-64 e2m1 index-K cache, plus the fine histogram and
/// coarse summary topk_transform.cuh selects from.  The logits are bit-identical
/// to AITER FlyDSL's pa_mqa_logits_fp4_rowgroup: the same scaled MFMA operands,
/// the same per-lane fold over heads and the same cross-lane sums.
///
/// Built with the -DDSA_TOPK_HIST_BITS of the topk_transform.cuh module that
/// reads the histogram.

#pragma once

#ifndef USE_ROCM
#error "fp4_mqa_logits.cuh targets gfx950; it is raw CDNA4 MFMA and wave64"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>

#ifndef DSA_TOPK_HIST_BITS
#error "build with the -DDSA_TOPK_HIST_BITS of the topk_transform.cuh module that reads the histogram"
#endif

namespace sglang {

namespace dsa_gfx950::fp4_logits {

typedef __attribute__((__vector_size__(8 * sizeof(int)))) int i32x8;
typedef __attribute__((__vector_size__(4 * sizeof(int)))) int i32x4;
typedef __attribute__((__vector_size__(2 * sizeof(int)))) int i32x2;
typedef __attribute__((__vector_size__(4 * sizeof(float)))) float f32x4;

constexpr int PAGE = 64;
constexpr int HEADS = 32;
constexpr int HEAD_BYTES = 64;  // 128 e2m1
// topk_transform.cuh's TOPK: both kernels must agree on which rows get binned.
constexpr int TOPK = 2048;
// [4 K chunks][64 keys][16 bytes]: chunk c holds head dims [32 c, 32 c + 32).
constexpr int KV_PAGE_BYTES = 4 * PAGE * 16;
// [4 K chunks][64 e8m0]: key s of a chunk at (s % 16) * 4 + s / 16, so one dword
// holds the four 16-key tiles' bytes of a column.
constexpr int KS_PAGE_BYTES = 4 * PAGE;
// [4 K chunks][16 heads][4]: the m-tile innermost, two of four bytes used.
constexpr int QS_ROW_BYTES = 4 * 16 * 4;
constexpr int CBITS = 6;
constexpr int CBINS = 1 << CBITS;
constexpr int HIST_BITS = DSA_TOPK_HIST_BITS;
constexpr int MAX_ROWS = 8;  // max rows a block scores: a verify request's
constexpr int E2M1 = 4;  // the scaled MFMA's operand format code

// One 16-head x 16-key tile over K = 128.  Only the low four dwords of an e2m1
// operand are read; OA / OB pick each lane's byte of its scale dword.
template <int OA, int OB>
__device__ __forceinline__ f32x4 mfma_e2m1(i32x4 a, i32x4 b, int sa, int sb) {
  const i32x8 a8 = {a[0], a[1], a[2], a[3], 0, 0, 0, 0};
  const i32x8 b8 = {b[0], b[1], b[2], b[3], 0, 0, 0, 0};
  const f32x4 z = {0.f, 0.f, 0.f, 0.f};
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a8, b8, z, E2M1, E2M1, OA, sa, OB, sb);
}

// sum_h w_h relu(x_h) over a lane's 8 heads of one key, as FlyDSL folds it: the
// weights carry relu's 1/2 of (x + |x|), the first term is a plain multiply and
// the rest one fma chain, m-tile 0 first.
__device__ __forceinline__ float fold_heads(f32x4 a0, f32x4 a1, f32x4 w0, f32x4 w1) {
  float s = (a0[0] + fabsf(a0[0])) * w0[0];
#pragma unroll
  for (int e = 1; e < 4; ++e) {
    s = fmaf(a0[e] + fabsf(a0[e]), w0[e], s);
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    s = fmaf(a1[e] + fabsf(a1[e]), w1[e], s);
  }
  return s;
}

__device__ __forceinline__ float swap32_sum(float x, float y) {
  const i32x2 r = __builtin_amdgcn_permlane32_swap(__float_as_int(x), __float_as_int(y), false, false);
  return __int_as_float(r[0]) + __int_as_float(r[1]);
}

__device__ __forceinline__ float swap16_sum(float x, float y) {
  const i32x2 r = __builtin_amdgcn_permlane16_swap(__float_as_int(x), __float_as_int(y), false, false);
  return __int_as_float(r[0]) + __int_as_float(r[1]);
}

// topk_transform.cuh's order_key16(x) >> LOWB, bit-identical for every finite x
// and for +/-0 (as paged_mqa_logits.cuh's order_bin_fast).
template <int LOWB>
__device__ __forceinline__ uint32_t order_bin(float x) {
  const uint32_t h = (uint32_t)__half_as_ushort(__float2half_rn(x));
  const uint32_t m = (uint32_t)((int32_t)__float_as_int(x) >> 31);
  return (h >> LOWB) ^ (0x8000u >> LOWB) ^ (m & (0x7fffu >> LOWB));
}

struct KeyPage {
  i32x4 b[4];  // tile t: key 16 t + (lane % 16), K chunk lane / 16
  int s;       // the four tiles' e8m0 of that column and chunk
};

__device__ __forceinline__ KeyPage
load_page(const uint8_t* __restrict__ kv, const uint8_t* __restrict__ ks, int phys, int g, int c) {
  KeyPage k;
  const uint8_t* base = kv + (size_t)phys * KV_PAGE_BYTES + g * (PAGE * 16) + c * 16;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    k.b[t] = *(const i32x4*)(base + t * 256);
  }
  k.s = *(const int*)(ks + (size_t)phys * KS_PAGE_BYTES + g * PAGE + c * 4);
  return k;
}

/// One block scores up to RW rows of one sequence (blockIdx.y) against every
/// gridDim.x-th group of WARPS pages, one page a wave, so a page is read once
/// for all the rows.  Lane (g, c) holds K chunk g of head 16 mi + c (queries)
/// and of key 16 t + c (keys); group g ends up with tile g's head sums.
template <int RW, int WARPS, int HB>
__global__ __launch_bounds__(WARPS * 64) void fp4_logits_hist(
    const uint8_t* __restrict__ q,
    const uint8_t* __restrict__ qs,
    const float* __restrict__ wgt,
    const uint8_t* __restrict__ kv,
    const uint8_t* __restrict__ ks,
    const int* __restrict__ tables,
    int table_stride,
    const int* __restrict__ row_ends,
    float* __restrict__ out,
    int out_stride,
    int row_cap,
    int rows_per_seq,
    unsigned int* __restrict__ ghist,
    int hcopies) {
  constexpr int NBIN = 1 << HB;
  constexpr int LOWB = 16 - HB;
  constexpr int GHS = NBIN + CBINS;
  constexpr int NTH = WARPS * 64;
  // The coarse summary: thread t < ACTIVE owns bins [t * PERT, t * PERT + PERT),
  // inside coarse bin (t * PERT) >> CSH, whose GRP owners are adjacent lanes.
  constexpr int PERT = NBIN >= NTH ? NBIN / NTH : 1;
  constexpr int ACTIVE = NBIN / PERT;
  constexpr int CSH = HB - CBITS;
  constexpr int GRP = (NBIN >> CBITS) / PERT;
  static_assert(HB >= CBITS && NBIN % PERT == 0 && ACTIVE % 64 == 0, "whole waves own the bins");
  static_assert(GRP >= 1 && GRP <= 64 && (GRP & (GRP - 1)) == 0, "a coarse bin's owners share one wave");
  static_assert(RW * NBIN * 4 <= 160 * 1024, "the rows' histograms must fit LDS");
  alignas(16) __shared__ unsigned int s_hist[RW][NBIN];
  alignas(16) __shared__ float s_w[RW][HEADS];

  const int seq = blockIdx.y;
  const int lane = threadIdx.x & 63;
  const int warp = threadIdx.x >> 6;
  const int g = lane >> 4, c = lane & 15;
  // Uniform specialization: each request owns rows_per_seq <= RW consecutive rows.
  const int first = seq * rows_per_seq;
  const int count = rows_per_seq;

  // Only the rows the paired top-k selects from (longer than TOPK) are scored
  // and binned, len 0 marking the rest: it maps a shorter row's positions
  // without reading its logits, and a row binned here but skipped there is never
  // zeroed, staying dirty for the life of the process.  A row's keys stop at the
  // bound that top-k clamps it to.
  int len[RW];
  int max_len = 0;
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int e = r < count ? min(max(row_ends[first + r], 0), row_cap) : 0;
    len[r] = e > TOPK ? e : 0;
    max_len = max(max_len, len[r]);
  }
  if (max_len == 0) return;
  const int npages = (max_len + PAGE - 1) / PAGE;
  if ((int)blockIdx.x * WARPS >= npages) return;
  for (int i = threadIdx.x; i < RW * NBIN / 4; i += NTH) {
    reinterpret_cast<i32x4*>(&s_hist[0][0])[i] = i32x4{0, 0, 0, 0};
  }

  // The rows' query operands, scale dwords and weights (times relu's 1/2).  A
  // row past the sequence reads its first row; a row of len 0 is never stored.
  i32x4 qa[RW][2];
  int qsd[RW];
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int row = first + (r < count ? r : 0);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      qa[r][mi] = *(const i32x4*)(q + ((size_t)row * HEADS + mi * 16 + c) * HEAD_BYTES + g * 16);
    }
    qsd[r] = *(const int*)(qs + (size_t)row * QS_ROW_BYTES + g * 64 + c * 4);
  }
  for (int i = threadIdx.x; i < RW * HEADS; i += NTH) {
    const int r = i / HEADS;
    const int h = i % HEADS;
    const int row = first + (r < count ? r : 0);
    s_w[r][h] = wgt[(size_t)row * HEADS + h] * 0.5f;
  }

  __syncthreads();

  const int* __restrict__ pt = tables + (size_t)seq * table_stride;
  const int stride = gridDim.x * WARPS;
  int p = blockIdx.x * WARPS + warp;

  KeyPage cur, nxt;
  if (p < npages) cur = load_page(kv, ks, pt[p], g, c);
  for (; p < npages; p += stride) {
    const bool has_next = (p + stride < npages);
    if (has_next) nxt = load_page(kv, ks, pt[p + stride], g, c);
    const int key = p * PAGE + g * 16 + c;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      if (len[r] == 0) continue;
      const f32x4 w0 = *reinterpret_cast<const f32x4*>(&s_w[r][g * 4]);
      const f32x4 w1 = *reinterpret_cast<const f32x4*>(&s_w[r][16 + g * 4]);
      float tile[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        f32x4 a0, a1;
        switch (t) {
          case 0:
            a0 = mfma_e2m1<0, 0>(qa[r][0], cur.b[0], qsd[r], cur.s);
            a1 = mfma_e2m1<1, 0>(qa[r][1], cur.b[0], qsd[r], cur.s);
            break;
          case 1:
            a0 = mfma_e2m1<0, 1>(qa[r][0], cur.b[1], qsd[r], cur.s);
            a1 = mfma_e2m1<1, 1>(qa[r][1], cur.b[1], qsd[r], cur.s);
            break;
          case 2:
            a0 = mfma_e2m1<0, 2>(qa[r][0], cur.b[2], qsd[r], cur.s);
            a1 = mfma_e2m1<1, 2>(qa[r][1], cur.b[2], qsd[r], cur.s);
            break;
          default:
            a0 = mfma_e2m1<0, 3>(qa[r][0], cur.b[3], qsd[r], cur.s);
            a1 = mfma_e2m1<1, 3>(qa[r][1], cur.b[3], qsd[r], cur.s);
            break;
        }
        tile[t] = fold_heads(a0, a1, w0, w1);
      }
      // lanes 0-31 hold tile 0 (1), lanes 32-63 tile 2 (3); then group g tile g
      const float lo = swap32_sum(tile[0], tile[2]);
      const float hi = swap32_sum(tile[1], tile[3]);
      const float v = swap16_sum(lo, hi);
      if (key < len[r]) {
        out[(size_t)(first + r) * out_stride + key] = v;
        atomicAdd(&s_hist[r][order_bin<LOWB>(v)], 1u);
      }
    }
    if (has_next) cur = nxt;
  }

  __syncthreads();
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    if (len[r] == 0) continue;
    // Every block of a sequence adds into the same bins at about the same
    // time, so the blocks are spread over the row's hcopies histograms.
    unsigned int* __restrict__ gh = ghist + ((size_t)(first + r) * hcopies + blockIdx.x % hcopies) * GHS;
    if ((int)threadIdx.x < ACTIVE) {
      const int g0 = (int)threadIdx.x * PERT;
      unsigned int acc = 0u;
#pragma unroll
      for (int j = 0; j < PERT; ++j) {
        acc += s_hist[r][g0 + j];
      }
#pragma unroll
      for (int o = GRP >> 1; o >= 1; o >>= 1) {
        acc += __shfl_down(acc, o, 64);
      }
      if ((threadIdx.x & (GRP - 1)) == 0 && acc) atomicAdd(&gh[NBIN + (g0 >> CSH)], acc);
    }
    for (int i = threadIdx.x; i < NBIN / 2; i += NTH) {
      const unsigned long long vv =
          (unsigned long long)s_hist[r][2 * i] | ((unsigned long long)s_hist[r][2 * i + 1] << 32);
      if (vv) atomicAdd((unsigned long long*)(gh + 2 * i), vv);
    }
  }
}

}  // namespace dsa_gfx950::fp4_logits

struct Fp4LogitsHistKernel {
  /// For each row with n = min(row_ends[r], row_cap) > TOPK, the only rows that
  /// topk_transform.cuh reads: logits[r, k] for k < n, and the row's histogram
  /// added into ghist, whose rows are k histograms of 2^DSA_TOPK_HIST_BITS + 64
  /// bins.  Other rows are left as they were.  A sequence's rows are
  /// query_start_loc's, at most rows_per_seq <= 8 of them.
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView q_scale,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kv_scale,
      const tvm::ffi::TensorView tables,
      const tvm::ffi::TensorView query_start_loc,
      const tvm::ffi::TensorView row_ends,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ghist,
      int64_t row_cap,
      int64_t rows_per_seq,
      int64_t blocks_per_seq) {
    using namespace host;
    namespace impl = dsa_gfx950::fp4_logits;
    constexpr int64_t GHS = (int64_t{1} << impl::HIST_BITS) + impl::CBINS;

    auto rows_ = SymbolicSize{"rows"};
    auto seqs_ = SymbolicSize{"seqs"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    // q, weights and the pages are read 16 bytes at a time.
    TensorMatcher({rows_, int64_t{impl::HEADS}, int64_t{impl::HEAD_BYTES}})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({rows_, int64_t{impl::QS_ROW_BYTES}})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_scale);
    TensorMatcher({rows_, int64_t{impl::HEADS}})
        .with_dtype<fp32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(weights);
    auto pages_ = SymbolicSize{"pages"};
    TensorMatcher({pages_, int64_t{impl::KV_PAGE_BYTES}})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv);
    TensorMatcher({pages_, int64_t{impl::KS_PAGE_BYTES}})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_scale);
    TensorMatcher({seqs_, -1}).with_dtype<int32_t>().with_device(device_).with_strides({-1, 1}).verify(tables);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(query_start_loc);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(row_ends);
    TensorMatcher({rows_, -1}).with_dtype<fp32_t>().with_device(device_).with_strides({-1, 1}).verify(out);
    auto hist_cols_ = SymbolicSize{"hist_cols"};
    TensorMatcher({rows_, hist_cols_}).with_dtype<int32_t>().with_device(device_).verify(ghist);
    RuntimeCheck(
        hist_cols_.unwrap() >= GHS && hist_cols_.unwrap() % GHS == 0,
        "ghist rows must be positive whole histograms of ",
        GHS);
    const int64_t seqs = seqs_.unwrap();
    const int64_t rows = rows_.unwrap();
    RuntimeCheck(seqs >= 1 && seqs <= 65535, "seqs must be in [1, 65535], got ", seqs);
    RuntimeCheck(rows == seqs * rows_per_seq, "rows (", rows, ") must equal seqs * rows_per_seq");
    RuntimeCheck(query_start_loc.size(0) >= seqs + 1, "query_start_loc needs num_seqs + 1 entries");
    RuntimeCheck(row_ends.size(0) >= rows, "row_ends needs one entry per row");
    // Rows past the bound would be scored by no block.
    RuntimeCheck(rows_per_seq >= 1 && rows_per_seq <= impl::MAX_ROWS, "1..8 rows a sequence, got ", rows_per_seq);
    RuntimeCheck(
        row_cap >= 0 && row_cap <= out.size(1) && row_cap <= tables.size(1) * impl::PAGE,
        "row_cap must fit the logits row and the block table");
    RuntimeCheck(
        row_cap <= std::numeric_limits<int>::max() && tables.stride(0) >= 0 &&
            tables.stride(0) <= std::numeric_limits<int>::max() && out.stride(0) >= 0 &&
            out.stride(0) <= std::numeric_limits<int>::max(),
        "strides and row_cap must fit in int32");
    RuntimeCheck(blocks_per_seq >= 1 && blocks_per_seq <= 65535, "blocks_per_seq must be in [1, 65535]");

    if (row_cap <= impl::TOPK) {
      return;
    }

    const int max_pages = static_cast<int>((row_cap + impl::PAGE - 1) / impl::PAGE);
    const bool use_4_warps = (max_pages <= 512);
    auto launch = [&]<int RW, int W>() {
      const int capped_blocks = std::min<int>(static_cast<int>(blocks_per_seq), (max_pages + W - 1) / W);
      const dim3 grid(static_cast<unsigned>(std::max(1, capped_blocks)), static_cast<unsigned>(seqs));
      LaunchKernel(grid, dim3(W * 64), device_.unwrap())(
          impl::fp4_logits_hist<RW, W, impl::HIST_BITS>,
          static_cast<const uint8_t*>(q.data_ptr()),
          static_cast<const uint8_t*>(q_scale.data_ptr()),
          static_cast<const fp32_t*>(weights.data_ptr()),
          static_cast<const uint8_t*>(kv.data_ptr()),
          static_cast<const uint8_t*>(kv_scale.data_ptr()),
          static_cast<const int*>(tables.data_ptr()),
          static_cast<int>(tables.stride(0)),
          static_cast<const int*>(row_ends.data_ptr()),
          static_cast<fp32_t*>(out.data_ptr()),
          static_cast<int>(out.stride(0)),
          static_cast<int>(row_cap),
          static_cast<int>(rows_per_seq),
          reinterpret_cast<unsigned int*>(ghist.data_ptr()),
          static_cast<int>(hist_cols_.unwrap() / GHS));
    };
    if (rows_per_seq == 1) {
      if (use_4_warps) {
        launch.template operator()<1, 4>();
      } else {
        launch.template operator()<1, 8>();
      }
    } else if (rows_per_seq <= 4) {
      if (use_4_warps) {
        launch.template operator()<4, 4>();
      } else {
        launch.template operator()<4, 8>();
      }
    } else {
      if (use_4_warps) {
        launch.template operator()<8, 4>();
      } else {
        launch.template operator()<8, 8>();
      }
    }
  }
};

}  // namespace sglang
