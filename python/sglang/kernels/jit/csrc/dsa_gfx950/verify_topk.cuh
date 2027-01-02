/// GLM-5.x DSA indexer, target-verify top-2048 above the fused path's row cap:
/// the exact selection of topk_transform.cuh (k_scatter, the fused path's node
/// 4) fed by a row-split histogram pass, so a long row's selection is spread
/// over G workgroups instead of the single workgroup per row of top-k v2
/// (whose time follows the longest row of the batch).
///
///   1. row_hist  grid [ncopy, rows]: block g bins slice g of ncopy float4-aligned
///      slices of the row's logits [0, row_len) into the 4096-bin fp16-key
///      histogram + 64-bin coarse summary, in exactly the ghist layout
///      logits_hist_m writes, and stores it into copy g of the row.
///   2. k_scatter<PTMODE, false, 0, OVF=true>  grid [G, rows]: threshold from
///      the histogram, winners and threshold-bin candidates, exact refinement,
///      page_size-64 physical slots, -1 padded; it zeroes ghist and the cursor
///      again (the workspace's zero-in / zero-out invariant).  A threshold bin
///      wider than the candidate buffer is refined from the logits row
///      (refine_scan), whose last round emits ties after the keys above them.
///
/// Rows whose length is <= 2048 are skipped by row_hist and emitted whole by
/// k_scatter, both from the same clamped length, as on the fused path.
/// Graph-safe: grids are host constants, all work comes from the device lens.

#pragma once

#include "topk_transform.cuh"

namespace sglang {

namespace dsa_gfx950::vtopk {

using namespace dsa_gfx950::topk;

// 1024 threads: the scan is LDS-atomic latency bound, so more waves per block
// keep more of them in flight.
constexpr uint32_t HB = 1024u;

__global__ __launch_bounds__(HB) void row_hist(
    const float* __restrict__ logits,
    const int32_t* __restrict__ row_ends,
    uint32_t* __restrict__ ghist,
    int64_t lg_stride,
    int64_t pt_stride,
    uint32_t page_bits,
    uint32_t G,
    uint32_t ncopy) {
  __shared__ uint32_t s_h[HIST_BINS];
  const uint32_t row = blockIdx.y;
  const uint32_t g = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  // k_scatter's clamp, verbatim: the two must agree on which rows are binned
  // and over which range.
  const int32_t rl_s = row_ends[row];
  const uint32_t pt_cap_pt = (uint32_t)((uint64_t)pt_stride << page_bits);
  const uint32_t pt_cap_lg = (uint32_t)lg_stride;
  const uint32_t pt_cap = pt_cap_pt < pt_cap_lg ? pt_cap_pt : pt_cap_lg;
  const uint32_t rl_u = rl_s > 0 ? (uint32_t)rl_s : 0u;
  const uint32_t row_len = rl_u < pt_cap ? rl_u : pt_cap;
  if (row_len <= TOPK) {
    return;
  }
  const Slice sl = slice_of(row_len, g, G);
  for (uint32_t i = tx; i < HIST_BINS; i += HB) {
    s_h[i] = 0u;
  }
  __syncthreads();
  const float* __restrict__ in = logits + (int64_t)row * lg_stride + sl.start;
  const uint32_t n4 = sl.len >> 2;
  const float4* __restrict__ in4 = reinterpret_cast<const float4*>(in);
  uint32_t i = tx;
  for (; i + HB < n4; i += 2u * HB) {
    const float4 v0 = in4[i];
    const float4 v1 = in4[i + HB];
    atomicAdd(&s_h[order_key16(v0.x) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v0.y) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v0.z) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v0.w) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v1.x) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v1.y) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v1.z) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v1.w) >> LOW_BITS], 1u);
  }
  for (; i < n4; i += HB) {
    const float4 v0 = in4[i];
    atomicAdd(&s_h[order_key16(v0.x) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v0.y) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v0.z) >> LOW_BITS], 1u);
    atomicAdd(&s_h[order_key16(v0.w) >> LOW_BITS], 1u);
  }
  for (uint32_t t = (n4 << 2) + tx; t < sl.len; t += HB) {
    atomicAdd(&s_h[order_key16(in[t]) >> LOW_BITS], 1u);
  }
  __syncthreads();

  // One copy per block (G <= NCOPY): plain stores of every bin, zeros included,
  // so no atomics and no contention; k_scatter sums the G copies.
  uint32_t* __restrict__ gh = ghist + (size_t)row * GH_ROW + (size_t)g * GH_STRIDE;
  constexpr uint32_t PER = HIST_BINS / HB;  // 4
  static_assert(HIST_BINS % HB == 0u && PER == 4u && FINE_PER_CRS % PER == 0u, "a thread's bins sit in one coarse bin");
  constexpr uint32_t TPC = FINE_PER_CRS / PER;  // threads per coarse bin (16)
  static_assert(TPC <= WAVE && (WAVE % TPC) == 0u, "a coarse bin's threads sit in one wave");
  const uint32_t b0 = tx * PER;
  const uint4 v = make_uint4(s_h[b0], s_h[b0 + 1], s_h[b0 + 2], s_h[b0 + 3]);
  *(uint4*)(gh + b0) = v;
  uint32_t sum = v.x + v.y + v.z + v.w;
#pragma unroll
  for (uint32_t o = 1; o < TPC; o <<= 1) {
    sum += __shfl_xor(sum, (int)o, WAVE);
  }
  if ((tx % TPC) == 0u) {
    gh[GH_CRS_OFF + b0 / FINE_PER_CRS] = sum;
  }
}

}  // namespace dsa_gfx950::vtopk

/// logits [rows, L] fp32 (unit stride, L % 4 == 0), row_ends [>= rows] int32,
/// page_table [>= rows, width] int32 (page_size 64), out [>= rows, 2048] int32,
/// ghist [rows * GH_ROW] int32 zeroed, cursor [rows * 32] int32 zeroed,
/// cand_idx / cand_val [>= rows, cap] (cap >= 2048).  Two launches: row_hist on
/// [ncopy, rows], then k_scatter on [g_per_row, rows].
struct VerifyTopKKernel {
  static void
  run(const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView row_ends,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ghist,
      const tvm::ffi::TensorView cursor,
      const tvm::ffi::TensorView cand_idx,
      const tvm::ffi::TensorView cand_val,
      int64_t g_per_row,
      int64_t page_size,
      int64_t ncopy) {
    using namespace host;
    namespace impl = dsa_gfx950::topk;
    namespace vimpl = dsa_gfx950::vtopk;
    const int64_t R = logits.size(0);
    const int64_t L = logits.stride(0);
    const int64_t PTS = page_table.stride(0);
    RuntimeCheck(
        logits.dim() == 2 && logits.stride(1) == 1 && L % 4 == 0, "logits must be unit-stride, stride(0) % 4 == 0");
    RuntimeCheck(cand_idx.dim() == 2 && cand_val.dim() == 2, "cand_idx / cand_val must be 2-D");
    const int64_t cap = cand_idx.size(1);
    RuntimeCheck(page_size == 64, "page_size must be 64");
    RuntimeCheck(g_per_row >= 1 && g_per_row <= 1024, "blocks per row out of range");
    RuntimeCheck(R >= 1 && R <= 65535, "rows out of range");
    RuntimeCheck(ghist.numel() == R * static_cast<int64_t>(impl::GH_ROW), "ghist must be [rows, ", impl::GH_ROW, "]");
    RuntimeCheck(
        cursor.numel() == R * static_cast<int64_t>(impl::RC_STRIDE), "cursor must be [rows, ", impl::RC_STRIDE, "]");
    RuntimeCheck(
        out.dim() == 2 && out.size(0) >= R && out.size(1) == static_cast<int64_t>(impl::TOPK) &&
            out.stride(0) == impl::TOPK && out.stride(1) == 1,
        "out must be a packed [>=rows, ",
        impl::TOPK,
        "]");
    RuntimeCheck(row_ends.is_contiguous() && row_ends.numel() >= R, "row_ends needs one entry per row");
    RuntimeCheck(
        page_table.dim() == 2 && page_table.size(0) >= R && page_table.stride(1) == 1,
        "page_table must be [>=rows, width]");
    RuntimeCheck(
        cand_idx.size(0) >= R && cand_val.size(0) >= R && cand_val.size(1) >= cap, "candidate buffers too small");
    RuntimeCheck(
        cand_idx.stride(1) == 1 && cand_val.stride(1) == 1 && cand_idx.stride(0) == cap &&
            cand_val.stride(0) == cand_val.size(1),
        "candidate buffers must be packed");
    RuntimeCheck(cand_val.size(1) == cap, "cand_val must be as wide as cand_idx");
    RuntimeCheck(cap >= static_cast<int64_t>(impl::TOPK), "candidate capacity must be >= TopK");
    RuntimeCheck(ncopy >= 1 && ncopy <= static_cast<int64_t>(impl::NCOPY), "histogram copies must be 1..", impl::NCOPY);
    RuntimeCheck(
        is_type<fp32_t>(logits.dtype()) && is_type<int32_t>(out.dtype()) && is_type<int32_t>(page_table.dtype()) &&
            is_type<int32_t>(row_ends.dtype()) && is_type<int32_t>(ghist.dtype()) && is_type<int32_t>(cursor.dtype()) &&
            is_type<int32_t>(cand_idx.dtype()) && is_type<fp32_t>(cand_val.dtype()),
        "logits/cand_val fp32, the rest int32");
    const uint32_t G = static_cast<uint32_t>(g_per_row);
    const uint32_t PB = 6u, PM = 63u;
    const auto stream = LaunchKernel::resolve_device(logits.device());
    dim3 grid(G, static_cast<unsigned>(R), 1);
    dim3 blk(impl::BS, 1, 1);
    // the histogram pass: one block per copy of each row
    hipLaunchKernelGGL(
        vimpl::row_hist,
        dim3(static_cast<unsigned>(ncopy), static_cast<unsigned>(R), 1),
        dim3(vimpl::HB, 1, 1),
        0,
        stream,
        static_cast<const fp32_t*>(logits.data_ptr()),
        static_cast<const int32_t*>(row_ends.data_ptr()),
        static_cast<uint32_t*>(ghist.data_ptr()),
        L,
        PTS,
        PB,
        static_cast<uint32_t>(ncopy),
        static_cast<uint32_t>(ncopy));
    const bool use_pt_window =
        (PTS + static_cast<int64_t>(G) - 1) / static_cast<int64_t>(G) + 2 <= static_cast<int64_t>(impl::PT_WIN);
#define SGL_VTOPK_ARGS                                                                                       \
  grid, blk, 0, stream, static_cast<fp32_t*>(logits.data_ptr()), static_cast<int32_t*>(row_ends.data_ptr()), \
      static_cast<int32_t*>(page_table.data_ptr()), static_cast<int32_t*>(out.data_ptr()),                   \
      static_cast<uint32_t*>(ghist.data_ptr()), static_cast<int32_t*>(cursor.data_ptr()),                    \
      static_cast<int32_t*>(cand_idx.data_ptr()), static_cast<fp32_t*>(cand_val.data_ptr()), L, PTS, PB, PM, \
      static_cast<uint32_t>(cap), G, static_cast<uint32_t>(ncopy)
    if (use_pt_window) {
      hipLaunchKernelGGL((impl::k_scatter<2, false, 0, true>), SGL_VTOPK_ARGS);
    } else {
      hipLaunchKernelGGL((impl::k_scatter<0, false, 0, true>), SGL_VTOPK_ARGS);
    }
#undef SGL_VTOPK_ARGS
    RuntimeDeviceCheck();
  }
};

}  // namespace sglang
