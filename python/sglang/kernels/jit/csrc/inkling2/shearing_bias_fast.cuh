// SPDX-License-Identifier: Apache-2.0
// Fast 128-bit coalesced CUDA varlen ShearingBias (v2) for BF16 causal extend.
// Uses 8 warps/CTA (256 threads), 32-bit aligned SMEM loads + __byte_perm reversal,
// and .cs streaming global loads/stores (bitwise max_diff = 0).

#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::inkling2_shearing_bias_fast {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = kWarpsPerBlock * 32;
constexpr uint16_t kNegInfBf16 = 0xFF80u;
constexpr uint16_t kZeroBf16 = 0x0000u;

__device__ __forceinline__ uint4 ld_u4_cs(void const* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void st_u4_cs(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 pack8_u16(uint16_t const (&v)[8]) {
  uint32_t const w0 = uint32_t(v[0]) | (uint32_t(v[1]) << 16);
  uint32_t const w1 = uint32_t(v[2]) | (uint32_t(v[3]) << 16);
  uint32_t const w2 = uint32_t(v[4]) | (uint32_t(v[5]) << 16);
  uint32_t const w3 = uint32_t(v[6]) | (uint32_t(v[7]) << 16);
  return make_uint4(w0, w1, w2, w3);
}

// Load 8 reversed u16 elements srow[p_hi], srow[p_hi-1], ..., srow[p_hi-7]
// using aligned 32-bit SMEM loads + __byte_perm (3x fewer SMEM ops than 8x u16).
__device__ __forceinline__ uint4 load_rev8_smem(uint16_t const* srow, int p_hi) {
  int const p_lo = p_hi - 7;
  uint32_t const* s32 = reinterpret_cast<uint32_t const*>(srow);
  int const idx32 = p_lo >> 1;
  if ((p_lo & 1) == 0) {
    // srow[p_lo..p_lo+7] spans 4 aligned u32 words: w0=[0,1], w1=[2,3], w2=[4,5], w3=[6,7]
    // Reversed output wants: [7,6], [5,4], [3,2], [1,0]
    uint32_t const w0 = s32[idx32 + 0];
    uint32_t const w1 = s32[idx32 + 1];
    uint32_t const w2 = s32[idx32 + 2];
    uint32_t const w3 = s32[idx32 + 3];
    return make_uint4(
        __byte_perm(w3, 0u, 0x1032u),
        __byte_perm(w2, 0u, 0x1032u),
        __byte_perm(w1, 0u, 0x1032u),
        __byte_perm(w0, 0u, 0x1032u));
  } else {
    // p_lo is odd: spans 5 aligned u32 words:
    // w0=[_,0], w1=[1,2], w2=[3,4], w3=[5,6], w4=[7,_]
    // Reversed wants: [7,6] from (w4.lo, w3.hi), [5,4] from (w3.lo, w2.hi),
    //                 [3,2] from (w2.lo, w1.hi), [1,0] from (w1.lo, w0.hi)
    uint32_t const w0 = s32[idx32 + 0];
    uint32_t const w1 = s32[idx32 + 1];
    uint32_t const w2 = s32[idx32 + 2];
    uint32_t const w3 = s32[idx32 + 3];
    uint32_t const w4 = s32[idx32 + 4];
    return make_uint4(
        __byte_perm(w4, w3, 0x7610u),
        __byte_perm(w3, w2, 0x7610u),
        __byte_perm(w2, w1, 0x7610u),
        __byte_perm(w1, w0, 0x7610u));
  }
}

template <int REL_EXTENT>
__global__ __launch_bounds__(kThreads) void shearing_bias_varlen_bf16_kernel(
    uint16_t const* __restrict__ pre_bias,
    uint16_t* __restrict__ bias,
    int32_t const* __restrict__ cu_q,
    int32_t const* __restrict__ cu_k,
    int32_t const* __restrict__ seqused_k,
    int32_t batch_size,
    int32_t total_q,
    int32_t num_heads,
    int32_t max_seqlen_k,
    uint16_t left_pad_u16) {
  static_assert(REL_EXTENT % 256 == 0, "REL_EXTENT must be a multiple of 256");
  constexpr int kRelPad = REL_EXTENT + 256;
  constexpr int kInVecs = REL_EXTENT / 8;
  constexpr int kOutVecs = kRelPad / 8;
  constexpr int kInIters = kInVecs / 32;
  constexpr int kOutIters = kOutVecs / 32;

  __shared__ __align__(16) uint16_t sPre[kWarpsPerBlock][REL_EXTENT];

  int const warp = int(threadIdx.x) >> 5;
  int const lane = int(threadIdx.x) & 31;
  int const g_row = int(blockIdx.x) * kWarpsPerBlock + warp;
  int const head = int(blockIdx.y);

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");

  if (g_row >= total_q) return;

  int valid = 0;
  int bias_idx_left = 0;
  int bias_idx_right = 0;
  if (lane == 0) {
    int const actual_total_q = cu_q[batch_size];
    if (g_row < actual_total_q) {
      valid = 1;
      int lo = 0, hi = batch_size - 1;
      while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_q[mid] <= g_row) {
          lo = mid;
        } else {
          hi = mid - 1;
        }
      }
      int const b = lo;
      int const q_start = cu_q[b];
      int const seqlen_q = cu_q[b + 1] - q_start;
      int const seqlen_k =
          (seqused_k != nullptr) ? seqused_k[b]
                                 : ((cu_k != nullptr) ? (cu_k[b + 1] - cu_k[b]) : max_seqlen_k);
      int const m_idx = g_row - q_start;
      int const attn_m_block = m_idx >> 7;
      int const n_idx_right = m_idx + 1 + seqlen_k - seqlen_q;
      int const m_idx_max = (attn_m_block + 1) * 128;
      int const n_idx_right_blk = m_idx_max + seqlen_k - seqlen_q;
      int const attn_n_block_max = min((seqlen_k + 127) >> 7, (n_idx_right_blk + 127) >> 7);
      int const num_bias_vals = (n_idx_right > 0) ? min(n_idx_right, REL_EXTENT) : 0;
      if (num_bias_vals > 0) {
        int const n_block_for_rel0 = (n_idx_right - 1) >> 7;
        int const diff_blocks = attn_n_block_max - n_block_for_rel0;
        int const bias_block_idx_right = 1 + max((kRelPad >> 7) - diff_blocks, 0);
        bias_idx_right = (bias_block_idx_right - 1) * 128 + ((n_idx_right - 1) & 127) + 1;
        bias_idx_left = max(0, bias_idx_right - num_bias_vals);
      } else {
        bias_idx_left = 0;
        bias_idx_right = 0;
      }
    }
  }
  valid = __shfl_sync(0xffffffffu, valid, 0);
  if (!valid) return;
  bias_idx_left = __shfl_sync(0xffffffffu, bias_idx_left, 0);
  bias_idx_right = __shfl_sync(0xffffffffu, bias_idx_right, 0);

  uint16_t const* in_row = pre_bias + (int64_t(g_row) * num_heads + head) * REL_EXTENT;
  uint4* sPre_u4 = reinterpret_cast<uint4*>(&sPre[warp][0]);
  uint4 const* in_u4 = reinterpret_cast<uint4 const*>(in_row);
  uint4 reg_in[kInIters];
#pragma unroll
  for (int k = 0; k < kInIters; ++k) {
    reg_in[k] = ld_u4_cs(&in_u4[lane + k * 32]);
  }
#pragma unroll
  for (int k = 0; k < kInIters; ++k) {
    sPre_u4[lane + k * 32] = reg_in[k];
  }
  __syncwarp();

  uint16_t* out_row = bias + (int64_t(g_row) * num_heads + head) * kRelPad;
  uint4* out_u4 = reinterpret_cast<uint4*>(out_row);
  uint32_t const rpad_u32 = uint32_t(kNegInfBf16) | (uint32_t(kNegInfBf16) << 16);
  uint32_t const lpad_u32 = uint32_t(left_pad_u16) | (uint32_t(left_pad_u16) << 16);
  uint4 const rpad_u4 = make_uint4(rpad_u32, rpad_u32, rpad_u32, rpad_u32);
  uint4 const lpad_u4 = make_uint4(lpad_u32, lpad_u32, lpad_u32, lpad_u32);
  uint16_t const* srow = &sPre[warp][0];

#pragma unroll
  for (int k = 0; k < kOutIters; ++k) {
    int const v_idx = lane + k * 32;
    int const c0 = v_idx * 8;
    uint4 out_v;
    if (c0 >= bias_idx_right) {
      out_v = rpad_u4;
    } else if (c0 + 8 <= bias_idx_left) {
      out_v = lpad_u4;
    } else if (c0 >= bias_idx_left && c0 + 8 <= bias_idx_right) {
      out_v = load_rev8_smem(srow, bias_idx_right - 1 - c0);
    } else {
      uint16_t tmp[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int const c = c0 + j;
        if (c >= bias_idx_right) {
          tmp[j] = kNegInfBf16;
        } else if (c < bias_idx_left) {
          tmp[j] = left_pad_u16;
        } else {
          tmp[j] = srow[bias_idx_right - 1 - c];
        }
      }
      out_v = pack8_u16(tmp);
    }
    st_u4_cs(&out_u4[v_idx], out_v);
  }
}

template <int REL_EXTENT>
void run(
    tvm::ffi::TensorView pre_bias,
    tvm::ffi::TensorView bias,
    int64_t cu_q_ptr,
    int64_t cu_k_ptr,
    int64_t seqused_k_ptr,
    int64_t batch_size,
    int64_t total_q,
    int64_t num_heads,
    int64_t max_seqlen_k,
    int64_t has_window_left) {
  dim3 grid(int((total_q + kWarpsPerBlock - 1) / kWarpsPerBlock), int(num_heads));
  uint16_t const left_pad = has_window_left ? kNegInfBf16 : kZeroBf16;
  host::LaunchKernel(grid, kThreads, pre_bias.device())
      .enable_pdl(true)(
          shearing_bias_varlen_bf16_kernel<REL_EXTENT>,
          static_cast<uint16_t const*>(pre_bias.data_ptr()),
          static_cast<uint16_t*>(bias.data_ptr()),
          reinterpret_cast<int32_t const*>(cu_q_ptr),
          reinterpret_cast<int32_t const*>(cu_k_ptr),
          reinterpret_cast<int32_t const*>(seqused_k_ptr),
          int32_t(batch_size),
          int32_t(total_q),
          int32_t(num_heads),
          int32_t(max_seqlen_k),
          left_pad);
}

}  // namespace sglang::inkling2_shearing_bias_fast
