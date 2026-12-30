// Fused MoE finalize + shared-expert add + equal-shard CP/TP ReduceScatter on Blackwell (SM100/SM103).
//
// Eliminates the full [T, H] BF16 HBM round-trip between `moe_finalize_fuse_shared` and the
// subsequent `attn_cp_interleave_reduce_scatter` collective by streaming each rank's finalized
// rows directly into peer symmetric-memory slots over NVLink/NVSwitch, then reducing in canonical
// rank order (0..kWorld-1) in FP32 directly into each rank's [T / kWorld, H] output slice.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sglang {

namespace device::moe_finalize_cp_rs {

inline constexpr uint32_t kBlockSize = 128;
inline constexpr uint32_t kVec = 8;
inline constexpr uint32_t kPairs = kVec / 2;
inline constexpr uint32_t kMaxWorld = 8;
inline constexpr uint32_t kFlagPhases = 3;  // 0, 1: tile phases; 2: cross-call exit barrier

using Pairs = AlignedVector<bf16x2_t, kPairs>;

namespace ptx {

// Predicated 16-byte global load with L1/L2 evict-first cache policy so streaming gemm2_out
// gathers do not evict peer symmetric workspace rows from L2.
SGL_DEVICE void ld_global_or_zero_ef(void* dst, const void* ptr, bool valid) {
  auto* r = static_cast<uint32_t*>(dst);
  const uint32_t pred = static_cast<uint32_t>(valid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "{\n\t.reg .pred p;\n\t.reg .b64 pol;\n\tsetp.ne.b32 p, %5, 0;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "mov.b32 %0, 0;\n\tmov.b32 %1, 0;\n\tmov.b32 %2, 0;\n\tmov.b32 %3, 0;\n\t"
      "@p ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], pol;\n\t}"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "l"(ptr), "r"(pred));
#else
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %5, 0;\n\t"
      "mov.b32 %0, 0;\n\tmov.b32 %1, 0;\n\tmov.b32 %2, 0;\n\tmov.b32 %3, 0;\n\t"
      "@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "l"(ptr), "r"(pred));
#endif
}

SGL_DEVICE void st_peer_16B(const void* src, void* dst) {
  const auto* r = static_cast<const uint32_t*>(src);
  asm volatile("st.relaxed.sys.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
               "r"(r[0]),
               "r"(r[1]),
               "r"(r[2]),
               "r"(r[3])
               : "memory");
}

SGL_DEVICE void ld_peer_16B(void* dst, const void* src) {
  auto* r = static_cast<uint32_t*>(dst);
  asm volatile("ld.relaxed.sys.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "l"(src)
               : "memory");
}

SGL_DEVICE void st_release_sys_u64(uint64_t* dst, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(val) : "memory");
}

SGL_DEVICE uint64_t ld_acquire_sys_u64(const uint64_t* src) {
  uint64_t val;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(src) : "memory");
  return val;
}

}  // namespace ptx

struct Params {
  const bf16_t* __restrict__ gemm2_out;
  const int32_t* __restrict__ permuted_idx;
  const void* __restrict__ expert_weights;
  const bf16_t* __restrict__ shared;
  bf16_t* __restrict__ out;
  uint8_t* peer_ws[kMaxWorld];
  uint64_t* peer_flags[kMaxWorld];
  uint64_t* cta_epochs;
  int64_t out_stride;
  int64_t shared_stride;
  uint64_t gemm2_stride;
  uint32_t local_tokens;
  uint32_t num_chunks;
  uint32_t col_blocks;
  uint32_t row_blocks;
  uint32_t rows_per_tile;
  uint32_t rank;
  uint32_t flag_stride;
  uint32_t ws_ctas;
  bool round_routed;
};

template <typename TW, uint32_t K, bool kHasShared>
struct Route {
  using wbits_t = std::conditional_t<sizeof(TW) == 2, uint16_t, uint32_t>;
  static constexpr uint32_t kNegZero = sizeof(TW) == 2 ? 0x8000u : 0x80000000u;

  int32_t row;
  uint32_t weight;
  Pairs shared;

  SGL_DEVICE void load(const Params& p, uint32_t token, uint32_t chunk, uint32_t lane_id) {
    row = -1;
    weight = 0;
    if (lane_id < K) {
      row = p.permuted_idx[static_cast<size_t>(token) * K + lane_id];
      weight = static_cast<const wbits_t*>(p.expert_weights)[static_cast<size_t>(token) * K + lane_id];
      if (row == -1) weight = kNegZero;
    }
    if constexpr (kHasShared) {
      shared.load(p.shared + static_cast<int64_t>(token) * p.shared_stride, chunk);
    }
  }
};

template <typename TW, uint32_t K, bool kHasShared>
SGL_DEVICE Pairs finalize_with_prefetch(
    const Params& p,
    const Route<TW, K, kHasShared>& cur,
    Route<TW, K, kHasShared>& nxt,
    bool has_nxt,
    uint32_t nxt_token,
    uint32_t safe_chunk,
    uint32_t col,
    uint32_t lane_id) {
  Pairs in[K];
#pragma unroll
  for (uint32_t k = 0; k < K; ++k) {
    const int32_t row = __shfl_sync(0xffffffffu, cur.row, k);
    const auto* src = p.gemm2_out + static_cast<size_t>(max(row, 0)) * p.gemm2_stride + col;
    ptx::ld_global_or_zero_ef(&in[k], src, row != -1);
  }
  asm volatile("" ::: "memory");
  if (has_nxt) {
    nxt.load(p, nxt_token, safe_chunk, lane_id);
  }
  fp32x2_t acc[kPairs];
#pragma unroll
  for (uint32_t e = 0; e < kPairs; ++e) {
    acc[e] = {0.0f, 0.0f};
  }
#pragma unroll
  for (uint32_t k = 0; k < K; ++k) {
    const uint32_t w_bits = __shfl_sync(0xffffffffu, cur.weight, k);
    if constexpr (std::is_same_v<TW, bf16_t>) {
      const auto w = __ushort_as_bfloat16(static_cast<uint16_t>(w_bits));
#pragma unroll
      for (uint32_t e = 0; e < kPairs; ++e) {
        acc[e].x = math::fma_f32_bf16(in[k][e].x, w, acc[e].x);
        acc[e].y = math::fma_f32_bf16(in[k][e].y, w, acc[e].y);
      }
    } else {
      const auto w = __uint_as_float(w_bits);
#pragma unroll
      for (uint32_t e = 0; e < kPairs; ++e) {
        acc[e] = math::fma_f32x2({w, w}, cast<fp32x2_t>(in[k][e]), acc[e]);
      }
    }
  }
  Pairs out;
#pragma unroll
  for (uint32_t e = 0; e < kPairs; ++e) {
    if constexpr (kHasShared) {
      // Native TRT-LLM finalize materializes BF16 before the separate shared add.
      if (p.round_routed) {
        out[e] = __hadd2(cast<bf16x2_t>(acc[e]), cur.shared[e]);
        continue;
      }
      const auto sh = cast<fp32x2_t>(cur.shared[e]);
      acc[e].x += sh.x;
      acc[e].y += sh.y;
    }
    out[e] = cast<bf16x2_t>(acc[e]);
  }
  return out;
}

template <typename TW, uint32_t K, uint32_t kWorld, bool kHasShared>
__global__ __launch_bounds__(kBlockSize, 4) void finalize_cp_rs_kernel(const __grid_constant__ Params p) {
  static_assert(K >= 1 && K <= 32);
  static_assert(kWorld >= 2 && kWorld <= kMaxWorld);

  const uint32_t cta_id = blockIdx.x;
  const uint32_t col_blk = cta_id % p.col_blocks;
  const uint32_t row_blk = cta_id / p.col_blocks;
  const uint32_t lane_id = threadIdx.x & 31u;
  const uint32_t chunk = col_blk * kBlockSize + threadIdx.x;
  const uint32_t safe_chunk = min(chunk, p.num_chunks - 1u);
  const uint32_t col = safe_chunk * kVec;
  const bool active_col = chunk < p.num_chunks;

  const uint32_t rpt = p.rows_per_tile;
  const uint32_t tile_stride = p.row_blocks * rpt;
  const uint32_t num_tiles = (p.local_tokens + tile_stride - 1u) / tile_stride;
  const uint32_t my_rank = p.rank;
  const uint64_t my_epoch = p.cta_epochs[cta_id];

  auto peer_slot = [](uint32_t src, uint32_t dst) -> uint32_t { return src < dst ? src : (src - 1u); };

  const size_t cta_slot_bytes = size_t{rpt} * kBlockSize * sizeof(Pairs);
  const size_t rank_slot_bytes = size_t{p.ws_ctas} * cta_slot_bytes;
  const size_t phase_slot_bytes = size_t{kWorld - 1u} * rank_slot_bytes;

  const size_t rank_flag_stride = size_t{p.flag_stride};
  const size_t phase_flag_stride = size_t{kWorld} * rank_flag_stride;

  uint8_t* const local_ws = p.peer_ws[my_rank];
  uint64_t* const local_flags = p.peer_flags[my_rank];

  const uint32_t total_items = kWorld * rpt;

  for (uint32_t tile = 0; tile < num_tiles; ++tile) {
    const uint32_t phase = tile & 1u;
    const uint64_t sig = my_epoch + static_cast<uint64_t>(tile) + 1ull;
    const uint32_t r_start = tile * tile_stride + row_blk * rpt;
    const size_t phase_base = phase * phase_slot_bytes + cta_id * cta_slot_bytes;

    auto item_token = [&](uint32_t idx, uint32_t& dst_out, uint32_t& j_out) -> int64_t {
      const uint32_t step = idx / rpt;
      const uint32_t j = idx - step * rpt;
      dst_out = (my_rank + step) % kWorld;
      j_out = j;
      const uint32_t u = r_start + j;
      return (u < p.local_tokens) ? static_cast<int64_t>(dst_out * p.local_tokens + u) : -1;
    };

    uint32_t cur_dst = 0, cur_j = 0;
    int64_t cur_tok = item_token(0, cur_dst, cur_j);
    Route<TW, K, kHasShared> cur_rt;
    if (cur_tok >= 0) cur_rt.load(p, static_cast<uint32_t>(cur_tok), safe_chunk, lane_id);

    for (uint32_t idx = 0; idx < total_items; ++idx) {
      uint32_t nxt_dst = 0, nxt_j = 0;
      int64_t nxt_tok = (idx + 1u < total_items) ? item_token(idx + 1u, nxt_dst, nxt_j) : -1;
      Route<TW, K, kHasShared> nxt_rt;
      if (cur_tok >= 0) {
        Pairs val = finalize_with_prefetch<TW, K, kHasShared>(
            p, cur_rt, nxt_rt, nxt_tok >= 0, static_cast<uint32_t>(max(nxt_tok, int64_t{0})), safe_chunk, col, lane_id);
        if (active_col) {
          if (cur_dst == my_rank) {
            const uint32_t u = r_start + cur_j;
            val.store(p.out + static_cast<int64_t>(u) * p.out_stride, chunk);
          } else {
            const uint32_t slot = peer_slot(my_rank, cur_dst);
            ptx::st_peer_16B(
                &val,
                p.peer_ws[cur_dst] + phase_base + slot * rank_slot_bytes +
                    (size_t{cur_j} * kBlockSize + threadIdx.x) * sizeof(Pairs));
          }
        }
      } else if (nxt_tok >= 0) {
        nxt_rt.load(p, static_cast<uint32_t>(nxt_tok), safe_chunk, lane_id);
      }
      cur_dst = nxt_dst;
      cur_j = nxt_j;
      cur_tok = nxt_tok;
      cur_rt = nxt_rt;
    }

    __syncthreads();
    if (threadIdx.x < kWorld && threadIdx.x != my_rank) {
      const uint32_t dst = threadIdx.x;
      ptx::st_release_sys_u64(p.peer_flags[dst] + phase * phase_flag_stride + my_rank * rank_flag_stride + cta_id, sig);
    }

    if (threadIdx.x < kWorld && threadIdx.x != my_rank) {
      const uint32_t src = threadIdx.x;
      const uint64_t* fptr = local_flags + phase * phase_flag_stride + src * rank_flag_stride + cta_id;
      while (ptx::ld_acquire_sys_u64(fptr) < sig) {
      }
    }
    __syncthreads();

    // Parallel-load reduce in deterministic canonical rank order (0..kWorld-1).
    for (uint32_t j = 0; j < rpt; ++j) {
      const uint32_t u = r_start + j;
      if (u < p.local_tokens && active_col) {
        Pairs local_v;
        local_v.load(p.out + static_cast<int64_t>(u) * p.out_stride, chunk);
        Pairs peers[kWorld - 1u];
#pragma unroll
        for (uint32_t slot = 0; slot < kWorld - 1u; ++slot) {
          ptx::ld_peer_16B(
              &peers[slot],
              local_ws + phase_base + slot * rank_slot_bytes + (size_t{j} * kBlockSize + threadIdx.x) * sizeof(Pairs));
        }
        fp32x2_t acc[kPairs];
#pragma unroll
        for (uint32_t e = 0; e < kPairs; ++e) {
          acc[e] = {0.0f, 0.0f};
        }
#pragma unroll
        for (uint32_t src = 0; src < kWorld; ++src) {
          const Pairs& v = (src == my_rank) ? local_v : peers[peer_slot(src, my_rank)];
#pragma unroll
          for (uint32_t e = 0; e < kPairs; ++e) {
            const auto vf = cast<fp32x2_t>(v[e]);
            acc[e].x += vf.x;
            acc[e].y += vf.y;
          }
        }
        Pairs out_v;
#pragma unroll
        for (uint32_t e = 0; e < kPairs; ++e) {
          out_v[e] = cast<bf16x2_t>(acc[e]);
        }
        out_v.store(p.out + static_cast<int64_t>(u) * p.out_stride, chunk);
      }
    }
    __syncthreads();
  }

  // Per-CTA exit barrier (phase slot 2) ensures every peer has finished reading workspace
  // before any subsequent invocation (with any T / rows_per_tile / num_ctas) can reuse it.
  const uint64_t end_sig = my_epoch + static_cast<uint64_t>(num_tiles) + 1ull;
  if (threadIdx.x < kWorld && threadIdx.x != my_rank) {
    const uint32_t dst = threadIdx.x;
    ptx::st_release_sys_u64(p.peer_flags[dst] + 2u * phase_flag_stride + my_rank * rank_flag_stride + cta_id, end_sig);
  }
  if (threadIdx.x < kWorld && threadIdx.x != my_rank) {
    const uint32_t src = threadIdx.x;
    const uint64_t* fptr = local_flags + 2u * phase_flag_stride + src * rank_flag_stride + cta_id;
    while (ptx::ld_acquire_sys_u64(fptr) < end_sig) {
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    p.cta_epochs[cta_id] = end_sig;
  }
}

}  // namespace device::moe_finalize_cp_rs

template <typename TW, uint32_t K, uint32_t kWorld, bool kHasShared>
struct MoeFinalizeCpReduceScatterKernel {
  static void
  run(const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView gemm2_out,
      const tvm::ffi::TensorView permuted_idx,
      const tvm::ffi::TensorView expert_weights,
      const tvm::ffi::Optional<tvm::ffi::TensorView> shared,
      const tvm::ffi::TensorView peer_ws_ptrs,
      const tvm::ffi::TensorView peer_flag_ptrs,
      const tvm::ffi::TensorView cta_epochs,
      int64_t rank,
      int64_t ws_bytes,
      int64_t flag_stride,
      bool round_routed) {
    using namespace host;
    namespace d = device::moe_finalize_cp_rs;

    RuntimeCheck(rank >= 0 && rank < static_cast<int64_t>(kWorld), "rank out of range: ", rank);
    RuntimeCheck(out.dim() == 2 && gemm2_out.dim() == 2, "out and gemm2_out must be 2D");
    const int64_t local_tokens = out.size(0);
    const int64_t hidden_size = out.size(1);
    const int64_t total_tokens = local_tokens * static_cast<int64_t>(kWorld);
    if (local_tokens == 0) return;

    RuntimeCheck(hidden_size > 0 && (hidden_size % d::kVec) == 0, "hidden_size must be a positive multiple of 8");
    RuntimeCheck(
        out.stride(1) == 1 && out.stride(0) >= hidden_size && (out.stride(0) % d::kVec) == 0,
        "out must have non-overlapping 16B-aligned rows");
    RuntimeCheck(
        gemm2_out.size(1) >= hidden_size && gemm2_out.stride(1) == 1 && gemm2_out.stride(0) >= hidden_size &&
            (gemm2_out.stride(0) % d::kVec) == 0,
        "gemm2_out must have non-overlapping 16B-aligned rows with width >= hidden_size");
    const auto out_begin = reinterpret_cast<uintptr_t>(out.data_ptr());
    const auto gemm2_begin = reinterpret_cast<uintptr_t>(gemm2_out.data_ptr());
    RuntimeCheck(out_begin % 16 == 0 && gemm2_begin % 16 == 0, "out and gemm2_out must be 16-byte aligned");
    auto span_bytes = [](int64_t rows, int64_t row_stride, int64_t cols, size_t elem_bytes) -> size_t {
      if (rows <= 0 || cols <= 0) return 0;
      return (static_cast<size_t>(rows - 1) * static_cast<size_t>(row_stride) + static_cast<size_t>(cols)) * elem_bytes;
    };
    auto ranges_disjoint = [](uintptr_t a0, size_t alen, uintptr_t b0, size_t blen) -> bool {
      if (alen == 0 || blen == 0) return true;
      return (a0 + alen <= b0) || (b0 + blen <= a0);
    };
    const size_t out_bytes = span_bytes(local_tokens, out.stride(0), hidden_size, sizeof(bf16_t));
    const size_t gemm2_bytes = span_bytes(gemm2_out.size(0), gemm2_out.stride(0), gemm2_out.size(1), sizeof(bf16_t));
    RuntimeCheck(ranges_disjoint(out_begin, out_bytes, gemm2_begin, gemm2_bytes), "out must not overlap gemm2_out");

    auto dev = out.device();
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();
    auto local_tokens_sym = SymbolicSize{"local_tokens"};
    auto hidden_sym = SymbolicSize{"hidden"};
    auto perm_rows_sym = SymbolicSize{"perm_rows"};
    auto padded_hidden_sym = SymbolicSize{"padded_hidden"};
    TensorMatcher({local_tokens_sym, hidden_sym})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .verify(out);
    TensorMatcher({perm_rows_sym, padded_hidden_sym})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .verify(gemm2_out);
    RuntimeCheck(
        permuted_idx.dim() == 1 && permuted_idx.size(0) >= total_tokens * K && permuted_idx.is_contiguous() &&
            permuted_idx.dtype().code == kDLInt && permuted_idx.dtype().bits == 32 &&
            permuted_idx.device().device_type == kDLGPU && permuted_idx.device().device_id == dev.device_id,
        "permuted_idx must be contiguous int32 on same GPU with len >= T * K");
    const auto idx_begin = reinterpret_cast<uintptr_t>(permuted_idx.data_ptr());
    const size_t idx_bytes = static_cast<size_t>(total_tokens) * K * sizeof(int32_t);
    RuntimeCheck(ranges_disjoint(out_begin, out_bytes, idx_begin, idx_bytes), "out must not overlap permuted_idx");
    RuntimeCheck(
        expert_weights.dim() == 2 && expert_weights.size(0) >= total_tokens && expert_weights.size(1) == K &&
            expert_weights.is_contiguous() && expert_weights.device().device_type == kDLGPU &&
            expert_weights.device().device_id == dev.device_id,
        "expert_weights must be contiguous [>=T, K] on same GPU");
    if constexpr (std::is_same_v<TW, bf16_t>) {
      RuntimeCheck(
          expert_weights.dtype().code == kDLBfloat && expert_weights.dtype().bits == 16,
          "expert_weights dtype mismatch (expected bf16)");
    } else {
      RuntimeCheck(
          expert_weights.dtype().code == kDLFloat && expert_weights.dtype().bits == 32,
          "expert_weights dtype mismatch (expected fp32)");
    }
    const auto weights_begin = reinterpret_cast<uintptr_t>(expert_weights.data_ptr());
    const size_t weights_bytes = static_cast<size_t>(total_tokens) * K * sizeof(TW);
    RuntimeCheck(
        ranges_disjoint(out_begin, out_bytes, weights_begin, weights_bytes), "out must not overlap expert_weights");

    const bf16_t* shared_ptr = nullptr;
    int64_t shared_stride = 0;
    if constexpr (kHasShared) {
      RuntimeCheck(shared.has_value(), "shared tensor required when kHasShared=true");
      const auto& sh = shared.value();
      const auto sh_begin = reinterpret_cast<uintptr_t>(sh.data_ptr());
      const size_t sh_bytes = (sh.dim() == 2 && sh.stride(0) >= hidden_size)
                                  ? span_bytes(total_tokens, sh.stride(0), hidden_size, sizeof(bf16_t))
                                  : 0;
      RuntimeCheck(
          sh.dim() == 2 && sh.size(0) >= total_tokens && sh.size(1) == hidden_size && sh.stride(1) == 1 &&
              sh.stride(0) >= hidden_size && (sh.stride(0) % d::kVec) == 0 && sh_begin % 16 == 0 &&
              sh.dtype().code == kDLBfloat && sh.dtype().bits == 16 && sh.device().device_type == kDLGPU &&
              sh.device().device_id == dev.device_id && ranges_disjoint(out_begin, out_bytes, sh_begin, sh_bytes),
          "shared must be [>=T, H] bf16 16B-aligned non-overlapping tensor on same GPU");
      shared_ptr = static_cast<const bf16_t*>(sh.data_ptr());
      shared_stride = sh.stride(0);
    }

    RuntimeCheck(
        peer_ws_ptrs.dim() == 1 && peer_ws_ptrs.size(0) == kWorld && peer_ws_ptrs.is_contiguous() &&
            peer_ws_ptrs.dtype().code == kDLInt && peer_ws_ptrs.dtype().bits == 64 &&
            peer_ws_ptrs.device().device_type == kDLCPU,
        "peer_ws_ptrs must be contiguous CPU int64[kWorld]");
    RuntimeCheck(
        peer_flag_ptrs.dim() == 1 && peer_flag_ptrs.size(0) == kWorld && peer_flag_ptrs.is_contiguous() &&
            peer_flag_ptrs.dtype().code == kDLInt && peer_flag_ptrs.dtype().bits == 64 &&
            peer_flag_ptrs.device().device_type == kDLCPU,
        "peer_flag_ptrs must be contiguous CPU int64[kWorld]");
    RuntimeCheck(
        flag_stride > 0 && cta_epochs.dim() == 1 && cta_epochs.size(0) >= flag_stride && cta_epochs.is_contiguous() &&
            cta_epochs.dtype().code == kDLInt && cta_epochs.dtype().bits == 64 &&
            cta_epochs.device().device_type == kDLGPU && cta_epochs.device().device_id == dev.device_id,
        "cta_epochs must be contiguous int64[>=flag_stride] on same GPU");

    const uint32_t num_chunks = static_cast<uint32_t>(hidden_size / d::kVec);
    const uint32_t col_blocks = (num_chunks + d::kBlockSize - 1u) / d::kBlockSize;

    auto kernel = d::finalize_cp_rs_kernel<TW, K, kWorld, kHasShared>;
    int max_blocks_per_sm = 0;
    int num_sms = 0;
    RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, d::kBlockSize, 0));
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev.device_id));
    const uint32_t max_resident = static_cast<uint32_t>(max_blocks_per_sm * num_sms);
    RuntimeCheck(
        max_resident >= static_cast<uint32_t>(flag_stride),
        "Device resident CTA capacity (",
        max_resident,
        ") below negotiated flag_stride (",
        flag_stride,
        ")");
    const uint32_t max_ctas = static_cast<uint32_t>(flag_stride);
    const uint32_t max_rb = max_ctas / col_blocks;
    RuntimeCheck(max_rb >= 1u, "Insufficient resident CTA capacity for col_blocks=", col_blocks);

    uint32_t rb = std::min(max_rb, static_cast<uint32_t>(local_tokens));
    if (rb >= 96u) rb = 96u;
    const uint32_t num_ctas = col_blocks * rb;
    const uint32_t rows_needed_for_1_tile = (static_cast<uint32_t>(local_tokens) + rb - 1u) / rb;
    const size_t bytes_per_row_1phase = size_t{kWorld - 1u} * num_ctas * d::kBlockSize * sizeof(d::Pairs);
    RuntimeCheck(ws_bytes > 0, "ws_bytes must be positive");
    uint32_t rpt = rows_needed_for_1_tile;
    if (size_t{rpt} * bytes_per_row_1phase > static_cast<size_t>(ws_bytes)) {
      const size_t max_rpt_2phase = static_cast<size_t>(ws_bytes) / (2u * bytes_per_row_1phase);
      RuntimeCheck(max_rpt_2phase >= 1u, "Symmetric workspace too small for 2-phase tiling");
      rpt = static_cast<uint32_t>(std::min<size_t>(rows_needed_for_1_tile, max_rpt_2phase));
    }

    d::Params p{};
    p.gemm2_out = static_cast<const bf16_t*>(gemm2_out.data_ptr());
    p.permuted_idx = static_cast<const int32_t*>(permuted_idx.data_ptr());
    p.expert_weights = expert_weights.data_ptr();
    p.shared = shared_ptr;
    p.out = static_cast<bf16_t*>(out.data_ptr());
    const auto* ws_ptrs = static_cast<const int64_t*>(peer_ws_ptrs.data_ptr());
    const auto* fl_ptrs = static_cast<const int64_t*>(peer_flag_ptrs.data_ptr());
    for (uint32_t r = 0; r < kWorld; ++r) {
      RuntimeCheck(ws_ptrs[r] != 0 && fl_ptrs[r] != 0, "Null symmetric peer pointer for rank ", r);
      p.peer_ws[r] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(ws_ptrs[r]));
      p.peer_flags[r] = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(fl_ptrs[r]));
    }
    const auto epochs_begin = reinterpret_cast<uintptr_t>(cta_epochs.data_ptr());
    const size_t epochs_bytes = static_cast<size_t>(flag_stride) * sizeof(uint64_t);
    const auto local_ws_begin = reinterpret_cast<uintptr_t>(p.peer_ws[rank]);
    const auto local_fl_begin = reinterpret_cast<uintptr_t>(p.peer_flags[rank]);
    const size_t local_fl_bytes =
        static_cast<size_t>(d::kFlagPhases) * kWorld * static_cast<size_t>(flag_stride) * sizeof(uint64_t);
    RuntimeCheck(
        ranges_disjoint(out_begin, out_bytes, epochs_begin, epochs_bytes) &&
            ranges_disjoint(out_begin, out_bytes, local_ws_begin, static_cast<size_t>(ws_bytes)) &&
            ranges_disjoint(out_begin, out_bytes, local_fl_begin, local_fl_bytes),
        "out must not overlap workspace-owned buffers");
    p.cta_epochs = static_cast<uint64_t*>(cta_epochs.data_ptr());
    p.out_stride = out.stride(0);
    p.shared_stride = shared_stride;
    p.gemm2_stride = static_cast<uint64_t>(gemm2_out.stride(0));
    p.local_tokens = static_cast<uint32_t>(local_tokens);
    p.num_chunks = num_chunks;
    p.col_blocks = col_blocks;
    p.row_blocks = rb;
    p.rows_per_tile = rpt;
    p.rank = static_cast<uint32_t>(rank);
    p.flag_stride = static_cast<uint32_t>(flag_stride);
    p.ws_ctas = num_ctas;
    p.round_routed = round_routed;

    LaunchKernel(num_ctas, d::kBlockSize, dev)(kernel, p);
  }
};

}  // namespace sglang
