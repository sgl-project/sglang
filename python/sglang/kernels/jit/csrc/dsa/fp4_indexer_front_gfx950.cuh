// Native CDNA4 (gfx950) fused FP4 DSA indexer prologue kernel.
//
// Replaces the 3-branch Triton `_indexer_front_fp4_kernel` (768 CTAs at B16 L6, software FP4 RNE)
// with a single-wave native gfx950 HIP kernel (192 CTAs at B16 L6 <= 256 CUs):
//   - Blocks [0, T):      MXFP4 Q quantization + [T, 1, 4, 16, 4] UE8M0 scale tile + BF16 head gate
//                         using hardware `v_cvt_scalef32_pk_fp4_f32` and DPP amax reduction.
//   - Blocks [T, T+K):    Wave 0 (lanes 0..15): FP32 LayerNorm k_norm + MXFP4 index-K paged store
//                         (supports page_keys == 8 and page_keys == 64, DCP sharded or replicated).
//                         Waves 0..3: optional deferred FP8 MLA KV cache quant + store
//                         (`fp8_ds_mla`: NoPE blocks of 128 via `v_cvt_pk_fp8_f32` + BF16 RoPE copy).
//
// Bit-exact with Triton `_indexer_front_fp4_kernel` (including RNE bf16/fp4/fp8 and -0 -> +0).

#pragma once

#ifndef USE_ROCM
#error "fp4_indexer_front_gfx950.cuh targets ROCm gfx950"
#endif

#include "fp4_q_gate_gfx950.cuh"

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {
namespace fp4_indexer_front_gfx950 {

using fp4_q_gate_gfx950::bf16_u16_to_f32;
using fp4_q_gate_gfx950::f32_to_bf16_rn_u16;
using fp4_q_gate_gfx950::kBlockThreads;
using fp4_q_gate_gfx950::kHeadDim;
using fp4_q_gate_gfx950::kPayloadBytesPerHead;
using fp4_q_gate_gfx950::kScaleBytesPerToken;
using fp4_q_gate_gfx950::kWarpSize;
using fp4_q_gate_gfx950::quantize_group_8xbf16;
using fp4_q_gate_gfx950::store_head_gate;

SGL_DEVICE float wave64_max(float v) {
#if defined(__gfx950__)
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 0xf, 0xf, true)));
  v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 0xf, 0xf, true)));
  v = fmaxf(v, __shfl_xor(v, 4));
  v = fmaxf(v, __shfl_xor(v, 8));
  auto r16 = __builtin_amdgcn_permlane16_swap(__float_as_uint(v), __float_as_uint(v), false, true);
  v = fmaxf(__uint_as_float(r16[0]), __uint_as_float(r16[1]));
  auto r32 = __builtin_amdgcn_permlane32_swap(__float_as_uint(v), __float_as_uint(v), false, true);
  v = fmaxf(__uint_as_float(r32[0]), __uint_as_float(r32[1]));
#else
  for (int mask = 1; mask < 64; mask <<= 1) {
    v = fmaxf(v, __shfl_xor(v, mask));
  }
#endif
  return v;
}

SGL_DEVICE float lane16_sum(float v) {
#if defined(__gfx950__)
  v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 0xf, 0xf, true));
  v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 0xf, 0xf, true));
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8);
#else
  v += __shfl_xor(v, 1);
  v += __shfl_xor(v, 2);
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 8);
#endif
  return v;
}

SGL_DEVICE int64_t read_loc_i64(const void* ptr, int64_t idx, bool is_i64) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

SGL_DEVICE int64_t py_mod(int64_t a, int64_t m) {
  const int64_t r = a % m;
  return r < 0 ? r + m : r;
}

SGL_DEVICE int64_t py_floordiv(int64_t a, int64_t m) {
  const int64_t q = a / m;
  const int64_t r = a % m;
  return (r < 0) ? (q - 1) : q;
}

struct FrontParams {
  // Q + Gate
  const uint16_t* __restrict__ query;
  const uint16_t* __restrict__ gate;
  uint8_t* __restrict__ q_payload;
  uint8_t* __restrict__ q_scale;
  float* __restrict__ weights;
  int64_t num_tokens;
  int64_t q_stride;
  int64_t gate_stride;
  float gate_scale;
  float softmax_scale;

  // K norm + FP4 index-K paged store
  const uint16_t* __restrict__ key;
  const float* __restrict__ k_weight;
  const float* __restrict__ k_bias;
  const void* __restrict__ k_loc;
  uint8_t* __restrict__ k_payload;
  uint8_t* __restrict__ k_scale;
  int64_t k_tokens;
  int64_t k_stride;
  float eps;
  int32_t page_keys;
  int32_t k_dcp_rank;
  int32_t k_dcp_world;
  bool k_loc_is_i64;

  // Deferred FP8 MLA KV store
  uint8_t* __restrict__ kv_u8;
  const uint16_t* __restrict__ kv_nope;
  const uint16_t* __restrict__ kv_rope;
  const void* __restrict__ kv_loc;
  int64_t kv_tokens;
  int64_t kv_reserved;
  int64_t kv_nope_stride;
  int64_t kv_rope_stride;
  int64_t kv_row_stride;
  int64_t kv_page_stride;
  int32_t kv_page_size;
  int32_t kv_dim_nope;
  int32_t kv_dim_rope;
  int32_t kv_nope_part_bytes;
  int32_t kv_dcp_rank;
  int32_t kv_dcp_world;
  bool kv_ue8m0;
  bool kv_loc_is_i64;
};

template <int kHeadGroups, bool kHasKv>
__global__ __launch_bounds__(kBlockThreads) void fp4_indexer_front_kernel(const FrontParams p) {
  constexpr int kHeads = kHeadGroups * 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t bid = static_cast<int64_t>(blockIdx.x);

  // -------------------------------------------------------------------------
  // Branch 1: Blocks [0, T) -> Q MXFP4 quant + scale tile + BF16 head gate
  // -------------------------------------------------------------------------
  if (bid < p.num_tokens) {
    const int64_t t = bid;
    const int h_local = tid >> 4;      // 0..15
    const int chunk = (tid >> 2) & 3;  // 0..3
    const int sub = tid & 3;           // 0..3

    const uint16_t* __restrict__ q_tok = p.query + t * p.q_stride;
    uint8_t* __restrict__ qp_tok = p.q_payload + t * (kHeads * kPayloadBytesPerHead);
    uint8_t* __restrict__ qs_tok = p.q_scale + t * kScaleBytesPerToken;

    uint16_t g_raw = 0;
    if (tid < kWarpSize) {
      g_raw = p.gate[t * p.gate_stride + (tid < kHeads ? tid : 0)];
    }

    uint4 q_raw[kHeadGroups];
#pragma unroll
    for (int g = 0; g < kHeadGroups; ++g) {
      const int h = g * 16 + h_local;
      q_raw[g] = *reinterpret_cast<const uint4*>(q_tok + h * kHeadDim + chunk * 32 + sub * 8);
    }

    uint32_t qs_pack = 0u;
#pragma unroll
    for (int g = 0; g < kHeadGroups; ++g) {
      uint32_t exp = 0u;
      const uint32_t packed = quantize_group_8xbf16(q_raw[g], exp);
      const int h = g * 16 + h_local;
      *reinterpret_cast<uint32_t*>(qp_tok + h * kPayloadBytesPerHead + chunk * 16 + sub * 4) =
          packed;
      qs_pack |= (exp << (g * 8));
    }

    if (sub == 0) {
      *reinterpret_cast<uint32_t*>(qs_tok + chunk * 64 + h_local * 4) = qs_pack;
    }

    if (tid < kHeads) {
      store_head_gate(
          p.weights + t * kHeads, tid, bf16_u16_to_f32(g_raw), p.gate_scale, p.softmax_scale);
    }
    return;
  }

  // -------------------------------------------------------------------------
  // Branch 2: Blocks [T, T + max(K, KV)) -> K LayerNorm+FP4 store + MLA KV store
  // -------------------------------------------------------------------------
  const int64_t t = bid - p.num_tokens;
  const int wave = tid >> 6;
  const int lane = tid & 63;

  // 2A) K LayerNorm (D=128) + MXFP4 paged store on wave 0, lanes 0..15.
  if (wave == 0 && t < p.k_tokens) {
    const int64_t raw_loc = read_loc_i64(p.k_loc, t, p.k_loc_is_i64);
    const bool owned = (p.k_dcp_world == 1)
                           ? (raw_loc >= 0)
                           : (raw_loc >= 0 && (raw_loc % p.k_dcp_world) == p.k_dcp_rank);
    if (owned && lane < 16) {
      const int64_t loc = (p.k_dcp_world == 1) ? raw_loc : (raw_loc / p.k_dcp_world);
      const int chunk = lane >> 2;  // 0..3
      const int sub = lane & 3;     // 0..3
      const int col0 = chunk * 32 + sub * 8;

      const uint4 k_raw = *reinterpret_cast<const uint4*>(p.key + t * p.k_stride + col0);
      const float4 w0 = *reinterpret_cast<const float4*>(p.k_weight + col0);
      const float4 w1 = *reinterpret_cast<const float4*>(p.k_weight + col0 + 4);
      const float4 b0 = *reinterpret_cast<const float4*>(p.k_bias + col0);
      const float4 b1 = *reinterpret_cast<const float4*>(p.k_bias + col0 + 4);

      const float x[8] = {
          __uint_as_float(k_raw.x << 16),
          __uint_as_float(k_raw.x & 0xFFFF0000u),
          __uint_as_float(k_raw.y << 16),
          __uint_as_float(k_raw.y & 0xFFFF0000u),
          __uint_as_float(k_raw.z << 16),
          __uint_as_float(k_raw.z & 0xFFFF0000u),
          __uint_as_float(k_raw.w << 16),
          __uint_as_float(k_raw.w & 0xFFFF0000u),
      };

      const float local_sum =
          ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
      const float mean = lane16_sum(local_sum) * (1.0f / 128.0f);

      float xb[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) xb[i] = x[i] - mean;
      const float local_var =
          ((xb[0] * xb[0] + xb[1] * xb[1]) + (xb[2] * xb[2] + xb[3] * xb[3])) +
          ((xb[4] * xb[4] + xb[5] * xb[5]) + (xb[6] * xb[6] + xb[7] * xb[7]));
      const float rstd = rsqrtf(lane16_sum(local_var) * (1.0f / 128.0f) + p.eps);

      const uint16_t y0 = f32_to_bf16_rn_u16(xb[0] * rstd * w0.x + b0.x);
      const uint16_t y1 = f32_to_bf16_rn_u16(xb[1] * rstd * w0.y + b0.y);
      const uint16_t y2 = f32_to_bf16_rn_u16(xb[2] * rstd * w0.z + b0.z);
      const uint16_t y3 = f32_to_bf16_rn_u16(xb[3] * rstd * w0.w + b0.w);
      const uint16_t y4 = f32_to_bf16_rn_u16(xb[4] * rstd * w1.x + b1.x);
      const uint16_t y5 = f32_to_bf16_rn_u16(xb[5] * rstd * w1.y + b1.y);
      const uint16_t y6 = f32_to_bf16_rn_u16(xb[6] * rstd * w1.z + b1.z);
      const uint16_t y7 = f32_to_bf16_rn_u16(xb[7] * rstd * w1.w + b1.w);

      const uint4 y_raw = make_uint4(
          static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16),
          static_cast<uint32_t>(y2) | (static_cast<uint32_t>(y3) << 16),
          static_cast<uint32_t>(y4) | (static_cast<uint32_t>(y5) << 16),
          static_cast<uint32_t>(y6) | (static_cast<uint32_t>(y7) << 16));

      uint32_t exp = 0u;
      const uint32_t packed = quantize_group_8xbf16(y_raw, exp);

      const int64_t pk = static_cast<int64_t>(p.page_keys);
      const int64_t page = loc / pk;
      const int64_t slot = loc % pk;

      if (pk >= 64) {
        const int64_t p_off = page * (pk * 64) + static_cast<int64_t>(chunk) * (pk * 16) +
                              slot * 16 + static_cast<int64_t>(sub) * 4;
        *reinterpret_cast<uint32_t*>(p.k_payload + p_off) = packed;
        if (sub == 0) {
          const int64_t s_off = page * (pk * 4) + static_cast<int64_t>(chunk) * pk +
                                (slot & 15) * 4 + (slot >> 4);
          p.k_scale[s_off] = static_cast<uint8_t>(exp);
        }
      } else {
        const int64_t p_off = page * (pk * 64) + (slot & 3) * (pk * 16) +
                              static_cast<int64_t>(chunk) * (pk * 4) + (slot >> 2) * 16 +
                              static_cast<int64_t>(sub) * 4;
        *reinterpret_cast<uint32_t*>(p.k_payload + p_off) = packed;
        if (sub == 0) {
          const int64_t s_off = page * (pk * 4) + static_cast<int64_t>(chunk) * pk + slot;
          p.k_scale[s_off] = static_cast<uint8_t>(exp);
        }
      }
    }
  }

  // 2B) Deferred FP8 MLA KV cache quant + store across all 4 waves (1 wave per 128-dim NoPE tile).
  if constexpr (kHasKv) {
    if (t < p.kv_tokens) {
      const int64_t raw_loc = read_loc_i64(p.kv_loc, t, p.kv_loc_is_i64);
      const bool valid =
          (raw_loc != p.kv_reserved) && (py_mod(raw_loc, p.kv_dcp_world) == p.kv_dcp_rank);
      if (valid) {
        const int64_t row = py_floordiv(raw_loc, p.kv_dcp_world);
        const int64_t row_off =
            (p.kv_page_size == 1)
                ? (row * p.kv_row_stride)
                : ((row / p.kv_page_size) * p.kv_page_stride +
                   (row % p.kv_page_size) * p.kv_row_stride);

        const int num_nope_blocks = p.kv_dim_nope >> 7;
        for (int blk = wave; blk < num_nope_blocks; blk += 4) {
          const int col = blk * 128 + lane * 2;
          const uint32_t pair =
              *reinterpret_cast<const uint32_t*>(p.kv_nope + t * p.kv_nope_stride + col);
          const float y0 = __uint_as_float(pair << 16);
          const float y1 = __uint_as_float(pair & 0xFFFF0000u);

          const float amax = wave64_max(fmaxf(fabsf(y0), fabsf(y1)));
          float y_s = amax / 448.0f;
          if (p.kv_ue8m0) {
            const uint32_t bits = __float_as_uint(fmaxf(y_s, 1.0e-4f));
            const uint32_t exp = (bits >> 23) + static_cast<uint32_t>((bits & 0x7FFFFFu) != 0u);
            y_s = __uint_as_float(exp << 23);
          }
          const float y_s_inv = 1.0f / y_s;
          const float q0 = fminf(fmaxf(y0 * y_s_inv, -448.0f), 448.0f);
          const float q1 = fminf(fmaxf(y1 * y_s_inv, -448.0f), 448.0f);
#if defined(__gfx950__)
          const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(q0, q1, 0, false);
          *reinterpret_cast<uint16_t*>(p.kv_u8 + row_off + col) = static_cast<uint16_t>(pk);
#else
          p.kv_u8[row_off + col] = 0;
          p.kv_u8[row_off + col + 1] = 0;
#endif
          if (lane == 0) {
            *reinterpret_cast<float*>(p.kv_u8 + row_off + p.kv_dim_nope + blk * 4) = y_s;
          }
        }

        if (p.kv_dim_rope > 0 && wave == 0 && lane < (p.kv_dim_rope >> 1)) {
          const int col = lane * 2;
          const uint32_t rpair =
              *reinterpret_cast<const uint32_t*>(p.kv_rope + t * p.kv_rope_stride + col);
          *reinterpret_cast<uint32_t*>(p.kv_u8 + row_off + p.kv_nope_part_bytes + col * 2) = rpair;
        }
      }
    }
  }
}

template <bool kHasKv>
inline void dispatch_heads(int heads, const FrontParams& p, uint32_t grid, DLDevice dev) {
  using namespace host;
  switch (heads) {
    case 16:
      LaunchKernel(grid, kBlockThreads, dev)(fp4_indexer_front_kernel<1, kHasKv>, p);
      break;
    case 32:
      LaunchKernel(grid, kBlockThreads, dev)(fp4_indexer_front_kernel<2, kHasKv>, p);
      break;
    case 64:
      LaunchKernel(grid, kBlockThreads, dev)(fp4_indexer_front_kernel<4, kHasKv>, p);
      break;
    default:
      RuntimeCheck(false, "fp4_indexer_front expects heads in {16, 32, 64}");
  }
}

}  // namespace fp4_indexer_front_gfx950

struct Fp4IndexerFrontGfx950Kernel {
  static void run(
      const tvm::ffi::TensorView query,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView q_payload,
      const tvm::ffi::TensorView q_scale,
      const tvm::ffi::TensorView weights,
      const double gate_scale_d,
      const double softmax_scale_d,
      const tvm::ffi::TensorView key,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView k_bias,
      const tvm::ffi::TensorView k_loc,
      const tvm::ffi::TensorView k_payload,
      const tvm::ffi::TensorView k_scale,
      const double eps_d,
      const int64_t k_tokens,
      const int64_t page_keys,
      const int64_t k_dcp_rank,
      const int64_t k_dcp_world,
      const int64_t has_kv,
      const tvm::ffi::TensorView kv_u8,
      const tvm::ffi::TensorView kv_nope,
      const tvm::ffi::TensorView kv_rope,
      const tvm::ffi::TensorView kv_loc,
      const int64_t kv_tokens,
      const int64_t kv_reserved,
      const int64_t kv_row_stride,
      const int64_t kv_page_size,
      const int64_t kv_page_stride,
      const int64_t kv_dim_nope,
      const int64_t kv_dim_rope,
      const int64_t kv_nope_part_bytes,
      const int64_t kv_ue8m0,
      const int64_t kv_dcp_rank,
      const int64_t kv_dcp_world) {
    using namespace host;
    namespace k = fp4_indexer_front_gfx950;

    const int64_t num_tokens = query.size(0);
    const int64_t heads = query.size(1);
    const int64_t tail_tokens = std::max<int64_t>(k_tokens, has_kv ? kv_tokens : 0);
    const int64_t total_blocks = num_tokens + tail_tokens;
    if (total_blocks == 0) return;

    const DLDataType kl_dt = k_loc.dtype();
    const bool k_loc_is_i64 = (kl_dt.code == kDLInt && kl_dt.bits == 64);
    RuntimeCheck(
        k_loc_is_i64 || (kl_dt.code == kDLInt && kl_dt.bits == 32),
        "k_loc must be int32 or int64");

    k::FrontParams p{};
    p.query = static_cast<const uint16_t*>(query.data_ptr());
    p.gate = static_cast<const uint16_t*>(gate.data_ptr());
    p.q_payload = static_cast<uint8_t*>(q_payload.data_ptr());
    p.q_scale = static_cast<uint8_t*>(q_scale.data_ptr());
    p.weights = static_cast<float*>(weights.data_ptr());
    p.num_tokens = num_tokens;
    p.q_stride = query.stride(0);
    p.gate_stride = gate.stride(0);
    p.gate_scale = static_cast<float>(gate_scale_d);
    p.softmax_scale = static_cast<float>(softmax_scale_d);

    p.key = static_cast<const uint16_t*>(key.data_ptr());
    p.k_weight = static_cast<const float*>(k_weight.data_ptr());
    p.k_bias = static_cast<const float*>(k_bias.data_ptr());
    p.k_loc = k_loc.data_ptr();
    p.k_payload = static_cast<uint8_t*>(k_payload.data_ptr());
    p.k_scale = static_cast<uint8_t*>(k_scale.data_ptr());
    p.k_tokens = k_tokens;
    p.k_stride = key.stride(0);
    p.eps = static_cast<float>(eps_d);
    p.page_keys = static_cast<int32_t>(page_keys);
    p.k_dcp_rank = static_cast<int32_t>(k_dcp_rank);
    p.k_dcp_world = static_cast<int32_t>(k_dcp_world);
    p.k_loc_is_i64 = k_loc_is_i64;

    if (has_kv) {
      const DLDataType kvl_dt = kv_loc.dtype();
      const bool kv_loc_is_i64 = (kvl_dt.code == kDLInt && kvl_dt.bits == 64);
      RuntimeCheck(
          kv_loc_is_i64 || (kvl_dt.code == kDLInt && kvl_dt.bits == 32),
          "kv_loc must be int32 or int64");
      p.kv_u8 = static_cast<uint8_t*>(kv_u8.data_ptr());
      p.kv_nope = static_cast<const uint16_t*>(kv_nope.data_ptr());
      p.kv_rope = static_cast<const uint16_t*>(kv_rope.data_ptr());
      p.kv_loc = kv_loc.data_ptr();
      p.kv_tokens = kv_tokens;
      p.kv_reserved = kv_reserved;
      p.kv_nope_stride = kv_nope.stride(0);
      p.kv_rope_stride = kv_rope.stride(0);
      p.kv_row_stride = kv_row_stride;
      p.kv_page_stride = kv_page_stride;
      p.kv_page_size = static_cast<int32_t>(kv_page_size);
      p.kv_dim_nope = static_cast<int32_t>(kv_dim_nope);
      p.kv_dim_rope = static_cast<int32_t>(kv_dim_rope);
      p.kv_nope_part_bytes = static_cast<int32_t>(kv_nope_part_bytes);
      p.kv_dcp_rank = static_cast<int32_t>(kv_dcp_rank);
      p.kv_dcp_world = static_cast<int32_t>(kv_dcp_world);
      p.kv_ue8m0 = (kv_ue8m0 != 0);
      p.kv_loc_is_i64 = kv_loc_is_i64;
      k::dispatch_heads<true>(
          static_cast<int>(heads), p, static_cast<uint32_t>(total_blocks), query.device());
    } else {
      k::dispatch_heads<false>(
          static_cast<int>(heads), p, static_cast<uint32_t>(total_blocks), query.device());
    }
  }
};

}  // namespace sglang
