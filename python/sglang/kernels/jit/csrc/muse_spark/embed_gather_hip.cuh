// Fused sequence-parallel embedding for Muse Spark on ROCm (SGLANG_ROCM_MUSE_FUSED_SP_EMBED).
//
// A sequence-parallel prefill keeps a 1/TP token shard of the stream on every rank. Instead of
// looking every token up in the local vocab shard and reduce-scattering the [T, H] partial sums
// (256 MiB in per rank at 16k x 8192 bf16), each rank reads only its own token shard's rows,
// straight from the rank that owns each row: every rank's vocab shard is mapped into this process
// once at load (hipIpc, see srt/rocm_muse_spark/hip_peer.py) and `peer_bases[r]` holds rank r's
// table address. Vocab shards must be uniform: row `id` lives on rank `id / partition` at row
// `id % partition` (the Python gate checks that before the first launch).
//
// The result is bitwise the reduce-scatter's: a row is a plain copy, except that the sum with the
// other ranks' zero rows turns -0.0 into +0.0 and quiets signalling NaNs (`as_all_reduced`).
// Ids outside [0, vocab) give a zero row, as the masked lookup does (the padding rows of an SP
// forward are passed as -1).
//
// Launch: one block per (XCD, 8-row candidate group); the 64 leading lanes split the group's rows
// over the 8 XCDs by `id % 8` so the rows one XCD copies are spread over the owners.
#pragma once

#ifndef USE_ROCM
#error "embed_gather_hip.cuh is the ROCm (hipIpc peer-read) fused SP embedding"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace muse_spark_embed_gather {

constexpr int kThreads = 256;
constexpr int kUnroll = 4;
constexpr int kXcds = 8;
constexpr int kCand = 8;

// The reduce-scatter adds +0.0 from every non-owner: -0.0 becomes +0.0 and NaNs come back quiet.
__device__ __forceinline__ uint32_t as_all_reduced(uint32_t w) {
  uint32_t r = 0;
#pragma unroll
  for (int s = 0; s < 32; s += 16) {
    uint32_t h = (w >> s) & 0xFFFFu;
    const uint32_t a = h & 0x7FFFu;
    h = a == 0 ? 0u : (a > 0x7F80u ? h | 0x40u : h);
    r |= h << s;
  }
  return r;
}

__device__ __forceinline__ uint4 as_all_reduced(uint4 v) {
  return make_uint4(as_all_reduced(v.x), as_all_reduced(v.y), as_all_reduced(v.z), as_all_reduced(v.w));
}

template <typename IdT>
__global__ void __launch_bounds__(kThreads) embed_gather_kernel(
    const IdT* __restrict__ ids,
    const int64_t* __restrict__ peer_bases,
    uint4* __restrict__ out,
    int64_t row0,
    int rows,
    int64_t partition,
    int64_t vocab,
    int vec_per_row,
    int nb) {
  __shared__ int list[kCand];
  __shared__ int64_t list_id[kCand];
  __shared__ int count;
  const int xcd = blockIdx.x % kXcds;
  const int j = blockIdx.x / kXcds;
  if (threadIdx.x < 64) {
    const int lane = threadIdx.x;
    const int r = j + nb * lane;
    bool take = false;
    int64_t id = -1;
    if (lane < kCand && r < rows) {
      id = static_cast<int64_t>(ids[row0 + r]);
      const bool valid = id >= 0 && id < vocab;
      take = (valid ? static_cast<int>(id & (kXcds - 1)) : (r & (kXcds - 1))) == xcd;
      if (!valid) id = -1;
    }
    const uint64_t m = __ballot(take);
    if (take) {
      const int k = __popcll(m & ((1ull << lane) - 1));
      list[k] = r;
      list_id[k] = id;
    }
    if (lane == 0) count = __popcll(m);
  }
  __syncthreads();
  const int n = count;
  for (int k = 0; k < n; k += 2) {
    uint4 v[2][kUnroll];
    const uint4* src[2];
    uint4* dst[2];
    bool live[2], zero[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      live[q] = k + q < n;
      const int64_t id = live[q] ? list_id[k + q] : -1;
      zero[q] = id < 0;
      const int64_t owner = zero[q] ? 0 : id / partition;
      src[q] = reinterpret_cast<const uint4*>(peer_bases[owner]) + (zero[q] ? 0 : id - owner * partition) * vec_per_row;
      dst[q] = out + static_cast<int64_t>(live[q] ? list[k + q] : 0) * vec_per_row;
    }
    for (int base = 0; base < vec_per_row; base += kThreads * kUnroll) {
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int i = base + u * kThreads + threadIdx.x;
          v[q][u] = make_uint4(0, 0, 0, 0);
          if (live[q] && !zero[q] && i < vec_per_row) v[q][u] = src[q][i];
        }
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int i = base + u * kThreads + threadIdx.x;
          if (live[q] && i < vec_per_row) dst[q][i] = as_all_reduced(v[q][u]);
        }
    }
  }
}

template <typename IdT>
struct EmbedGather {
  /// out[r] = table row ids[row0 + r] read from its owner (r < out.shape[0]); zero when the id is
  /// outside [0, vocab).
  static void
  run(tvm::ffi::TensorView ids,
      tvm::ffi::TensorView peer_bases,
      tvm::ffi::TensorView out,
      int64_t row0,
      int64_t partition,
      int64_t vocab) {
    using namespace host;
    auto T = SymbolicSize{"T"}, W = SymbolicSize{"W"}, R = SymbolicSize{"R"}, H = SymbolicSize{"H"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({T}).with_dtype<IdT>().with_device(device).verify(ids);
    TensorMatcher({W}).with_dtype<int64_t>().with_device(device).verify(peer_bases);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int64_t rows = R.unwrap();
    const int64_t hidden = H.unwrap();
    RuntimeCheck(hidden % 8 == 0, "embed_gather: hidden must be a multiple of 8, got ", hidden);
    RuntimeCheck(partition > 0 && vocab > 0, "embed_gather: partition and vocab must be positive");
    RuntimeCheck(
        (vocab + partition - 1) / partition <= W.unwrap(),
        "embed_gather: ",
        W.unwrap(),
        " peer bases cover fewer than vocab / partition shards");
    RuntimeCheck(
        row0 >= 0 && row0 + rows <= T.unwrap(),
        "embed_gather: row window [",
        row0,
        ", ",
        row0 + rows,
        ") exceeds ",
        T.unwrap(),
        " ids");
    RuntimeCheck(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "embed_gather: out must be 16 B aligned");
    if (rows == 0) return;
    const int nb = static_cast<int>((rows + kCand - 1) / kCand);
    LaunchKernel(static_cast<unsigned>(nb * kXcds), kThreads, device.unwrap())(
        embed_gather_kernel<IdT>,
        static_cast<const IdT*>(ids.data_ptr()),
        static_cast<const int64_t*>(peer_bases.data_ptr()),
        static_cast<uint4*>(out.data_ptr()),
        row0,
        static_cast<int>(rows),
        partition,
        vocab,
        static_cast<int>(hidden / 8),
        nb);
  }
};

}  // namespace muse_spark_embed_gather
}  // namespace sglang
