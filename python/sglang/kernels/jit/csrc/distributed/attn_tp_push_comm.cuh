#pragma once

// Single-kernel double-buffered symmetric-memory push comm for attention-TP2
// all-gather and reduce-scatter over NVLink.
//
// Each CTA b owns a disjoint 16B-vector slice of the tensor and maintains a
// rank-local monotonic generation counter `local_gen[b]` in device memory,
// selecting `slot = gen & 1` of the 2-slot symmetric workspace:
//   1. Push this rank's slice to `peer_buf[slot]` via system-scope 16B stores
//      (and write this rank's local half of `output` for all-gather).
//   2. Block-sync, release-increment `peer_flags[b]` at system scope, and
//      acquire-spin until `local_flags[b] >= gen`.
//   3. Read the peer's slice from `local_buf[slot]` via system-scope 16B loads
//      and store (all-gather) or bf16-add (reduce-scatter) into `output`.
//
// Why no exit barrier is needed, even across odd-layer CUDA graph replays:
//   - Kernel (g - 2) on `peer` completes all reads from `peer_buf[g & 1]`
//     before kernel (g - 1) starts on `peer` (same CUDA stream).
//   - Kernel (g - 1) on `peer` only increments `rank`'s flag to (g - 1) after
//     starting, and kernel (g - 1) on `rank` only exits after acquiring
//     (g - 1). Thus kernel g on `rank` cannot start writing `peer_buf[g & 1]`
//     until `peer` has completely finished reading it in kernel (g - 2).
//   - Launching a fixed grid (`num_ctas <= multi_processor_count`) on every call
//     keeps every CTA's generation in lockstep across varying row counts and
//     fits all CTAs concurrently when no unrelated stream or parallel CUDA graph
//     branch saturates the GPU (same assumption as other push collectives).
//   - CTA element ranges `[start_elem, end_elem)` depend only on rank-identical
//     `(shard_rows, hidden, num_ctas)`, so an aligned rank (16B vectorized fast
//     path) and an unaligned rank (2B bf16 path) share the exact same workspace
//     offsets and flag handshakes without cross-rank divergence deadlock.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cuda_bf16.h>
#include <dlpack/dlpack.h>

#include <cstdint>

#ifdef USE_ROCM
#error "attn_tp_push_comm fused kernel is CUDA-only"
#endif

namespace sglang {

namespace attn_tp_push_detail {

inline constexpr uint32_t kBlockSize = 512;
// 128-byte cache-line stride per CTA (32 x uint32_t) to avoid flag false sharing.
inline constexpr uint32_t kFlagStrideU32 = 32;
inline constexpr int64_t kElemsPerVec = 8;  // 8 x bf16 = 16 bytes
// 256 bf16 elements = 512 bytes = 32 x 16B (one full warp of 16B loads/stores).
inline constexpr int64_t kCtaAlignElems = 256;

SGL_DEVICE __nv_bfloat16 bf16_add(__nv_bfloat16 a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __hadd(a, b);
#else
  return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
#endif
}

SGL_DEVICE uint4 bf16x8_add(uint4 a, uint4 b) {
  uint4 out;
  const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
  auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    o2[i] = __hadd2(a2[i], b2[i]);
#else
    o2[i] = __floats2bfloat162_rn(
        __bfloat162float(a2[i].x) + __bfloat162float(b2[i].x),
        __bfloat162float(a2[i].y) + __bfloat162float(b2[i].y));
#endif
  }
  return out;
}

SGL_DEVICE int64_t strided_offset(int64_t flat_idx, int64_t row_width, int64_t row_stride) {
  const int64_t row = flat_idx / row_width;
  const int64_t col = flat_idx - row * row_width;
  return row * row_stride + col;
}

// NOTE: `src` and `dst` intentionally omit `__restrict__` because callers may
// pass an in-place slice (`dst == src + rank * shard_rows * stride0`, e.g.
// `local_tokens.tensor_split(2)[rank]` for reduce-scatter). Phase 1 reads only
// the peer half for RS (disjoint from `dst`), and Phase 2 reads `src[i]` before
// writing `dst[i]` within the same CTA/thread, so aliasing is race-free.
template <bool kIsAllGather, bool kContiguous, bool kAligned16B>
__global__ __launch_bounds__(kBlockSize, 1) void attn_tp_push_kernel(
    const void* src_raw,
    void* dst_raw,
    void* __restrict__ local_buf_raw,
    void* __restrict__ peer_buf_raw,
    uint32_t* __restrict__ local_flags,
    uint32_t* __restrict__ peer_flags,
    uint32_t* __restrict__ local_gen,
    int64_t shard_rows,
    int64_t hidden,
    int64_t src_stride0,
    int64_t dst_stride0,
    int64_t slot_stride_elems,
    int rank,
    uint64_t late_reader_cycles) {
  using namespace device;
  const uint32_t cta = blockIdx.x;
  const uint32_t grid = gridDim.x;

  __shared__ uint32_t s_gen;
  if (threadIdx.x == 0) {
    const uint32_t g = local_gen[cta] + 1u;
    local_gen[cta] = g;
    s_gen = g;
  }
  __syncthreads();

  const uint32_t gen = s_gen;
  const int64_t slot_elem_off = (gen & 1u) ? slot_stride_elems : 0;
  const int64_t n_elems = shard_rows * hidden;
  const int64_t raw_per_cta_elems = (n_elems + grid - 1) / grid;
  const int64_t per_cta_elems = (raw_per_cta_elems + kCtaAlignElems - 1) & ~(kCtaAlignElems - 1);
  const int64_t start_elem = static_cast<int64_t>(cta) * per_cta_elems;
  const int64_t end_elem =
      start_elem < n_elems ? (start_elem + per_cta_elems < n_elems ? start_elem + per_cta_elems : n_elems) : start_elem;

  const int peer = 1 - rank;

  if constexpr (kAligned16B) {
    const auto* src = reinterpret_cast<const uint4*>(src_raw);
    auto* dst = reinterpret_cast<uint4*>(dst_raw);
    uint4* const peer_slot = reinterpret_cast<uint4*>(peer_buf_raw) + (slot_elem_off / kElemsPerVec);
    const uint4* const local_slot = reinterpret_cast<const uint4*>(local_buf_raw) + (slot_elem_off / kElemsPerVec);

    const int64_t row_vecs = hidden / kElemsPerVec;
    const int64_t src_stride_vecs = src_stride0 / kElemsPerVec;
    const int64_t dst_stride_vecs = dst_stride0 / kElemsPerVec;
    const int64_t start = start_elem / kElemsPerVec;
    const int64_t end = end_elem / kElemsPerVec;
    const int64_t full_stride_vecs = kIsAllGather ? dst_stride_vecs : src_stride_vecs;
    const int64_t own_full_off = static_cast<int64_t>(rank) * shard_rows * full_stride_vecs;
    const int64_t peer_full_off = static_cast<int64_t>(peer) * shard_rows * full_stride_vecs;

    // Phase 1: push this rank's payload into peer_slot (and fill own half for AG).
    int64_t i = start + threadIdx.x;
    if constexpr (kContiguous) {
      constexpr int64_t kUnroll = 4;
      constexpr int64_t kStep = kBlockSize * kUnroll;
      for (; i + kBlockSize * (kUnroll - 1) < end; i += kStep) {
        uint4 v[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int64_t idx = i + u * kBlockSize;
          if constexpr (kIsAllGather) {
            ptx::ld_global_16B(v[u], src, idx);
          } else {
            ptx::ld_global_16B(v[u], src, peer_full_off + idx);
          }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int64_t idx = i + u * kBlockSize;
          if constexpr (kIsAllGather) {
            ptx::st_global_16B(v[u], dst, own_full_off + idx);
          }
          ptx::st_global_16B(v[u], peer_slot, idx);
        }
      }
    }
    for (; i < end; i += kBlockSize) {
      uint4 v;
      if constexpr (kIsAllGather) {
        const int64_t src_off = kContiguous ? i : strided_offset(i, row_vecs, src_stride_vecs);
        const int64_t dst_off = own_full_off + (kContiguous ? i : strided_offset(i, row_vecs, dst_stride_vecs));
        ptx::ld_global_16B(v, src, src_off);
        ptx::st_global_16B(v, dst, dst_off);
        ptx::st_global_16B(v, peer_slot, i);
      } else {
        const int64_t peer_src_off =
            peer_full_off + (kContiguous ? i : strided_offset(i, row_vecs, src_stride_vecs));
        ptx::ld_global_16B(v, src, peer_src_off);
        ptx::st_global_16B(v, peer_slot, i);
      }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
      const uint32_t flag_idx = cta * kFlagStrideU32;
      ptx::red_add_release_sys(peer_flags + flag_idx, 1u);
      while (static_cast<int32_t>(ptx::load_acquire_sys(local_flags + flag_idx) - gen) < 0) {
      }
      if (late_reader_cycles > 0) {
        const uint64_t t0 = clock64();
        while (clock64() - t0 < late_reader_cycles) {
        }
      }
    }
    __syncthreads();

    // Phase 2: consume peer payload from local_slot into output.
    i = start + threadIdx.x;
    if constexpr (kContiguous) {
      constexpr int64_t kUnroll = 4;
      constexpr int64_t kStep = kBlockSize * kUnroll;
      for (; i + kBlockSize * (kUnroll - 1) < end; i += kStep) {
        uint4 recv[kUnroll];
        uint4 own[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int64_t idx = i + u * kBlockSize;
          ptx::ld_global_16B(recv[u], local_slot, idx);
          if constexpr (!kIsAllGather) {
            ptx::ld_global_16B(own[u], src, own_full_off + idx);
          }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const int64_t idx = i + u * kBlockSize;
          if constexpr (kIsAllGather) {
            ptx::st_global_16B(recv[u], dst, peer_full_off + idx);
          } else {
            ptx::st_global_16B(bf16x8_add(own[u], recv[u]), dst, idx);
          }
        }
      }
    }
    for (; i < end; i += kBlockSize) {
      uint4 recv;
      ptx::ld_global_16B(recv, local_slot, i);
      if constexpr (kIsAllGather) {
        const int64_t dst_off =
            peer_full_off + (kContiguous ? i : strided_offset(i, row_vecs, dst_stride_vecs));
        ptx::st_global_16B(recv, dst, dst_off);
      } else {
        uint4 own;
        const int64_t own_src_off =
            own_full_off + (kContiguous ? i : strided_offset(i, row_vecs, src_stride_vecs));
        const int64_t dst_off = kContiguous ? i : strided_offset(i, row_vecs, dst_stride_vecs);
        ptx::ld_global_16B(own, src, own_src_off);
        ptx::st_global_16B(bf16x8_add(own, recv), dst, dst_off);
      }
    }
  } else {
    // Unaligned or non-multiple-of-8 scalar bf16 path sharing the exact same
    // workspace layout and flag protocol as kAligned16B so ranks never diverge.
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(src_raw);
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_raw);
    auto* const peer_slot = reinterpret_cast<__nv_bfloat16*>(peer_buf_raw) + slot_elem_off;
    const auto* const local_slot = reinterpret_cast<const __nv_bfloat16*>(local_buf_raw) + slot_elem_off;

    const int64_t full_stride = kIsAllGather ? dst_stride0 : src_stride0;
    const int64_t own_full_off = static_cast<int64_t>(rank) * shard_rows * full_stride;
    const int64_t peer_full_off = static_cast<int64_t>(peer) * shard_rows * full_stride;

    for (int64_t e = start_elem + threadIdx.x; e < end_elem; e += kBlockSize) {
      if constexpr (kIsAllGather) {
        const int64_t src_off = kContiguous ? e : strided_offset(e, hidden, src_stride0);
        const int64_t dst_off = own_full_off + (kContiguous ? e : strided_offset(e, hidden, dst_stride0));
        const __nv_bfloat16 v = src[src_off];
        dst[dst_off] = v;
        peer_slot[e] = v;
      } else {
        const int64_t peer_src_off =
            peer_full_off + (kContiguous ? e : strided_offset(e, hidden, src_stride0));
        peer_slot[e] = src[peer_src_off];
      }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
      const uint32_t flag_idx = cta * kFlagStrideU32;
      ptx::red_add_release_sys(peer_flags + flag_idx, 1u);
      while (static_cast<int32_t>(ptx::load_acquire_sys(local_flags + flag_idx) - gen) < 0) {
      }
      if (late_reader_cycles > 0) {
        const uint64_t t0 = clock64();
        while (clock64() - t0 < late_reader_cycles) {
        }
      }
    }
    __syncthreads();

    for (int64_t e = start_elem + threadIdx.x; e < end_elem; e += kBlockSize) {
      const __nv_bfloat16 recv = local_slot[e];
      if constexpr (kIsAllGather) {
        const int64_t dst_off = peer_full_off + (kContiguous ? e : strided_offset(e, hidden, dst_stride0));
        dst[dst_off] = recv;
      } else {
        const int64_t own_src_off =
            own_full_off + (kContiguous ? e : strided_offset(e, hidden, src_stride0));
        const int64_t dst_off = kContiguous ? e : strided_offset(e, hidden, dst_stride0);
        dst[dst_off] = bf16_add(src[own_src_off], recv);
      }
    }
  }
}

template <bool kIsAllGather>
inline void launch_attn_tp_push(
    const tvm::ffi::TensorView dst,
    const tvm::ffi::TensorView src,
    const tvm::ffi::TensorView local_buf,
    const tvm::ffi::TensorView peer_buf,
    const tvm::ffi::TensorView local_flags,
    const tvm::ffi::TensorView peer_flags,
    const tvm::ffi::TensorView local_gen,
    int64_t rank,
    int64_t num_ctas,
    int64_t late_reader_cycles) {
  using namespace host;

  auto shard_rows_sym = SymbolicSize{"shard_rows"};
  auto hidden_sym = SymbolicSize{"hidden"};
  auto src_stride0 = SymbolicSize{"src_stride0"};
  auto dst_stride0 = SymbolicSize{"dst_stride0"};
  auto max_shard_rows = SymbolicSize{"max_shard_rows"};
  auto num_ctas_sym = SymbolicSize{"num_ctas"};
  auto device_ = SymbolicDevice{};

  if constexpr (kIsAllGather) {
    auto full_rows_sym = SymbolicSize{"full_rows"};
    TensorMatcher({full_rows_sym, hidden_sym})
        .with_strides({dst_stride0, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(device_)
        .verify(dst);
    TensorMatcher({shard_rows_sym, hidden_sym})
        .with_strides({src_stride0, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(device_)
        .verify(src);
    RuntimeCheck(full_rows_sym.unwrap() == 2 * shard_rows_sym.unwrap(), "all-gather requires full rows == 2 * shard rows");
  } else {
    auto full_rows_sym = SymbolicSize{"full_rows"};
    TensorMatcher({shard_rows_sym, hidden_sym})
        .with_strides({dst_stride0, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(device_)
        .verify(dst);
    TensorMatcher({full_rows_sym, hidden_sym})
        .with_strides({src_stride0, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(device_)
        .verify(src);
    RuntimeCheck(full_rows_sym.unwrap() == 2 * shard_rows_sym.unwrap(), "reduce-scatter requires full rows == 2 * shard rows");
  }

  TensorMatcher({2, max_shard_rows, hidden_sym})
      .with_dtype<bf16_t>()
      .with_device<kDLGPU>(device_)
      .verify(local_buf)
      .verify(peer_buf);
  TensorMatcher({num_ctas_sym, static_cast<int64_t>(kFlagStrideU32)})
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device_)
      .verify(local_flags)
      .verify(peer_flags);
  TensorMatcher({num_ctas_sym})
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device_)
      .verify(local_gen);

  const int64_t shard_rows = shard_rows_sym.unwrap();
  const int64_t hidden = hidden_sym.unwrap();
  const int64_t s_stride0 = src_stride0.unwrap();
  const int64_t d_stride0 = dst_stride0.unwrap();

  RuntimeCheck(rank == 0 || rank == 1, "attn_tp_push_comm expects TP2 rank 0 or 1");
  RuntimeCheck(num_ctas > 0 && num_ctas == num_ctas_sym.unwrap(), "num_ctas must match flag buffer rows");
  RuntimeCheck(shard_rows > 0 && shard_rows <= max_shard_rows.unwrap(), "shard_rows out of workspace bounds");
  RuntimeCheck(hidden > 0, "hidden must be positive");
  RuntimeCheck(late_reader_cycles >= 0, "late_reader_cycles must be non-negative");

  const int64_t slot_stride_elems = max_shard_rows.unwrap() * hidden;
  const bool is_contiguous = (s_stride0 == hidden) && (d_stride0 == hidden);
  const bool is_aligned_16b =
      (hidden % kElemsPerVec == 0) && (s_stride0 % kElemsPerVec == 0) && (d_stride0 % kElemsPerVec == 0) &&
      (slot_stride_elems % kElemsPerVec == 0) &&
      ((reinterpret_cast<uintptr_t>(src.data_ptr()) | reinterpret_cast<uintptr_t>(dst.data_ptr()) |
        reinterpret_cast<uintptr_t>(local_buf.data_ptr()) | reinterpret_cast<uintptr_t>(peer_buf.data_ptr())) &
       15) == 0;

  const auto kernel = is_aligned_16b
                          ? (is_contiguous ? attn_tp_push_kernel<kIsAllGather, true, true>
                                           : attn_tp_push_kernel<kIsAllGather, false, true>)
                          : (is_contiguous ? attn_tp_push_kernel<kIsAllGather, true, false>
                                           : attn_tp_push_kernel<kIsAllGather, false, false>);
  LaunchKernel(static_cast<uint32_t>(num_ctas), kBlockSize, device_.unwrap())(
      kernel,
      src.data_ptr(),
      dst.data_ptr(),
      local_buf.data_ptr(),
      peer_buf.data_ptr(),
      reinterpret_cast<uint32_t*>(local_flags.data_ptr()),
      reinterpret_cast<uint32_t*>(peer_flags.data_ptr()),
      reinterpret_cast<uint32_t*>(local_gen.data_ptr()),
      shard_rows,
      hidden,
      s_stride0,
      d_stride0,
      slot_stride_elems,
      static_cast<int>(rank),
      static_cast<uint64_t>(late_reader_cycles));
}

}  // namespace attn_tp_push_detail

struct AttnTpPushCommKernel {
  static void run_all_gather(
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView shard,
      const tvm::ffi::TensorView local_buf,
      const tvm::ffi::TensorView peer_buf,
      const tvm::ffi::TensorView local_flags,
      const tvm::ffi::TensorView peer_flags,
      const tvm::ffi::TensorView local_gen,
      int64_t rank,
      int64_t num_ctas,
      int64_t late_reader_cycles) {
    attn_tp_push_detail::launch_attn_tp_push<true>(
        output, shard, local_buf, peer_buf, local_flags, peer_flags, local_gen, rank, num_ctas, late_reader_cycles);
  }

  static void run_reduce_scatter(
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView local_buf,
      const tvm::ffi::TensorView peer_buf,
      const tvm::ffi::TensorView local_flags,
      const tvm::ffi::TensorView peer_flags,
      const tvm::ffi::TensorView local_gen,
      int64_t rank,
      int64_t num_ctas,
      int64_t late_reader_cycles) {
    attn_tp_push_detail::launch_attn_tp_push<false>(
        output, partial, local_buf, peer_buf, local_flags, peer_flags, local_gen, rank, num_ctas, late_reader_cycles);
  }
};

}  // namespace sglang
