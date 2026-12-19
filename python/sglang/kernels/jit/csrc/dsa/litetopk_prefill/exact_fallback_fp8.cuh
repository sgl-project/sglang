// Exact FP8 DSA prefill indexer top-k fallback kernel (SM100+, graph-safe).
//
// Launched unconditionally after `topk_candidates_fp32` on the same stream with zero host sync.
// When `*any_bad == 0` (the normal fast path), every CTA exits on its first read (~2-5 us).
// For any row flagged in `bad_rows` (candidate underflow, slab overflow, non-finite score/thr),
// its CTA computes exact per-head ReLU FP32 scores directly over `[ks[row], ke[row])` and runs
// single-pass streaming exact top-k in shared memory with zero global scratch allocation,
// guaranteeing exact results in both eager execution and direct CUDA Graph capture/replay.
#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang {

struct ExactFallbackFP8Params {
  const uint8_t* __restrict__ q_fp8;        // [rows, num_heads, 128]
  const float* __restrict__ weights;        // [rows, num_heads]
  const uint8_t* __restrict__ kv_fp8;       // [num_keys, 128]
  const float* __restrict__ kv_scale;       // [num_keys]
  const int32_t* __restrict__ ks;           // [rows]
  const int32_t* __restrict__ ke;           // [rows]
  const uint8_t* __restrict__ bad_rows;     // [rows]
  const int32_t* __restrict__ any_bad;      // nullable: [1] fast-exit scalar
  const int32_t* __restrict__ out_offsets;  // nullable: [rows]
  int32_t* __restrict__ out;                // [rows, topk]
  int64_t out_stride;
  uint32_t num_rows;
  uint32_t num_keys;
};

namespace device::exact_fallback_fp8 {

SGL_DEVICE uint32_t score_to_key(float v) {
  if (isnan(v)) return 0u;  // strictly below -inf (0x007FFFFFu)
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t bits = __float_as_uint(v);
  return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

template <uint32_t kNumHeads, uint32_t kTopK>
struct ExactFallbackFP8Impl {
  static_assert(kNumHeads == 32 || kNumHeads == 64, "32 or 64 index heads");
  static_assert(kTopK == 512 || kTopK == 1024 || kTopK == 2048, "topk in {512, 1024, 2048}");
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kQStride = kHeadDim + 4;  // 16B aligned, avoids bank conflicts across sub=0..3
  static constexpr uint32_t kBlockSize = 256;
  static constexpr uint32_t kNumWarps = kBlockSize / kWarpThreads;
  static constexpr uint32_t kTileK = 64;  // 64 keys per tile x 4 threads/key = 256 threads
  static constexpr uint32_t kHeadsPerThread = kNumHeads / 4;
  static constexpr uint32_t kBufCap = 2 * kTopK;

  struct Smem {
    alignas(16) float q_smem[kNumHeads][kQStride];
    alignas(16) uint8_t kv_smem[kTileK][kHeadDim];
    alignas(16) float w_smem[kNumHeads];
    alignas(16) float sf_smem[kTileK];
    uint32_t buf_key[kBufCap];
    int32_t buf_idx[kBufCap];
    uint32_t out_key[kTopK];
    int32_t out_idx[kTopK];
    uint32_t hist[2][256];
    uint32_t warp_sums[kNumWarps];
    uint32_t match[3];
    uint32_t counter;
    uint32_t eq_counter;
    uint32_t buf_cnt;
    uint32_t min_key;
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);
  static_assert(kSmemBytes <= 227 * 1024, "shared memory exceeds SM100 opt-in limit");

  Smem& smem;
  const uint32_t tx, warp_id, lane_id;

  // Compute exact minimum key over smem.buf_key[0..kTopK) and publish smem.min_key.
  SGL_DEVICE void publish_min_key() {
    uint32_t local_min = 0xFFFFFFFFu;
    for (uint32_t i = tx; i < kTopK; i += kBlockSize) {
      local_min = min(local_min, smem.buf_key[i]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_min = min(local_min, __shfl_xor_sync(0xFFFFFFFFu, local_min, offset));
    }
    if (lane_id == 0) smem.warp_sums[warp_id] = local_min;
    __syncthreads();
    if (warp_id == 0) {
      uint32_t m = lane_id < kNumWarps ? smem.warp_sums[lane_id] : 0xFFFFFFFFu;
#pragma unroll
      for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
        m = min(m, __shfl_xor_sync(0xFFFFFFFFu, m, offset));
      }
      if (lane_id == 0) {
        smem.min_key = m;
        smem.buf_cnt = kTopK;
      }
    }
    __syncthreads();
  }

  // Exact 4-round 8-bit CTA radix select over smem.buf_key[0..cnt) -> top kTopK back in smem.buf_key[0..kTopK).
  SGL_DEVICE void compact_buffer() {
    const uint32_t cnt = smem.buf_cnt;
    uint32_t prefix_val = 0, prefix_mask = 0;
    uint32_t remain = kTopK;
    uint32_t total = cnt;
    if (tx < 256) smem.hist[0][tx] = 0;
    if (tx == 0) {
      smem.counter = 0;
      smem.eq_counter = 0;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t round = 0; round < 4; ++round) {
      const uint32_t shift = 24 - 8 * round;
      uint32_t* hist = smem.hist[round % 2];
      for (uint32_t i = tx; i < cnt; i += kBlockSize) {
        const uint32_t k = smem.buf_key[i];
        if ((k & prefix_mask) == prefix_val) {
          atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
        }
      }
      if (tx < 256) smem.hist[(round + 1) % 2][tx] = 0;
      __syncthreads();

      const uint32_t c = hist[tx];
      const uint32_t inc = warp::inclusive_sum(c, lane_id);
      if (lane_id == kWarpThreads - 1) smem.warp_sums[warp_id] = inc;
      __syncthreads();
      uint32_t prefix = inc;
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w) {
        if (w < warp_id) prefix += smem.warp_sums[w];
      }
      const uint32_t above = total - prefix;
      if (above < remain && above + c >= remain) {
        smem.match[0] = tx;
        smem.match[1] = above;
        smem.match[2] = c;
      }
      __syncthreads();

      const uint32_t bin = smem.match[0];
      const uint32_t above_bin = smem.match[1];
      const uint32_t bin_cnt = smem.match[2];
      if (above_bin > 0) {
        for (uint32_t i = tx; i < cnt; i += kBlockSize) {
          const uint32_t k = smem.buf_key[i];
          if ((k & prefix_mask) == prefix_val && ((k >> shift) & 0xFFu) > bin) {
            const uint32_t dst = atomicAdd(&smem.counter, 1u);
            if (dst < kTopK) {
              smem.out_key[dst] = k;
              smem.out_idx[dst] = smem.buf_idx[i];
            }
          }
        }
      }
      remain -= above_bin;
      total = bin_cnt;
      prefix_val |= bin << shift;
      prefix_mask |= 0xFFu << shift;
      __syncthreads();
      if (remain == 0) break;
    }

    if (remain > 0) {
      for (uint32_t i = tx; i < cnt; i += kBlockSize) {
        const uint32_t k = smem.buf_key[i];
        if (k == prefix_val) {
          const uint32_t slot = atomicAdd(&smem.eq_counter, 1u);
          if (slot < remain) {
            const uint32_t dst = kTopK - remain + slot;
            smem.out_key[dst] = k;
            smem.out_idx[dst] = smem.buf_idx[i];
          }
        }
      }
      __syncthreads();
    }

    for (uint32_t i = tx; i < kTopK; i += kBlockSize) {
      smem.buf_key[i] = smem.out_key[i];
      smem.buf_idx[i] = smem.out_idx[i];
    }
    __syncthreads();
    publish_min_key();
  }

  SGL_DEVICE void run(const ExactFallbackFP8Params& params) {
    const uint32_t bx = blockIdx.x;
    if (params.any_bad != nullptr && __ldg(params.any_bad) == 0) return;
    if (__ldg(params.bad_rows + bx) == 0) return;

    const uint32_t s = min(static_cast<uint32_t>(max(__ldg(params.ks + bx), 0)), params.num_keys);
    const uint32_t e = max(min(static_cast<uint32_t>(max(__ldg(params.ke + bx), 0)), params.num_keys), s);
    const uint32_t row_len = e - s;
    const int32_t off = params.out_offsets != nullptr ? __ldg(params.out_offsets + bx) : 0;
    int32_t* const out_row = params.out + static_cast<int64_t>(bx) * params.out_stride;

    if (row_len <= kTopK) {
      for (uint32_t i = tx; i < kTopK; i += kBlockSize) {
        out_row[i] = i < row_len ? static_cast<int32_t>(i) + off : -1;
      }
      return;
    }

    // Load Q[bx] (unpacking FP8 E4M3 -> FP32 once) and weights[bx] into shared memory.
    const uint32_t* const q_u32 =
        reinterpret_cast<const uint32_t*>(params.q_fp8 + static_cast<int64_t>(bx) * kNumHeads * kHeadDim);
    constexpr uint32_t kQWords = (kNumHeads * kHeadDim) / 4;
    for (uint32_t i = tx; i < kQWords; i += kBlockSize) {
      const uint32_t packed = __ldg(q_u32 + i);
      const __half2_raw lo =
          __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
      const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
      const uint32_t h = i >> 5;
      const uint32_t d = (i & 31u) * 4;
      *reinterpret_cast<float4*>(&smem.q_smem[h][d]) = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    if (tx < kNumHeads) {
      smem.w_smem[tx] = __ldg(params.weights + static_cast<int64_t>(bx) * kNumHeads + tx);
    }
    if (tx == 0) {
      smem.buf_cnt = 0;
      smem.min_key = 0;
    }
    __syncthreads();

    bool buf_ready = false;
    const uint32_t k_local = tx >> 2;  // 0..63
    const uint32_t sub = tx & 3u;      // 0..3

    for (uint32_t rel = 0; rel < row_len; rel += kTileK) {
      const uint32_t tile_n = min(kTileK, row_len - rel);
      const uint32_t key_base = s + rel;

      // Coalesced 16B loads of kv_fp8[key_base..key_base+tile_n) into smem.kv_smem.
      const uint32_t total_vec16 = tile_n * (kHeadDim / 16);
      const uint4* const kv_src =
          reinterpret_cast<const uint4*>(params.kv_fp8 + static_cast<int64_t>(key_base) * kHeadDim);
      uint4* const kv_dst = reinterpret_cast<uint4*>(&smem.kv_smem[0][0]);
      for (uint32_t v = tx; v < total_vec16; v += kBlockSize) {
        kv_dst[v] = __ldg(kv_src + v);
      }
      if (tx < tile_n) {
        smem.sf_smem[tx] = __ldg(params.kv_scale + key_base + tx);
      }
      __syncthreads();

      float part = 0.0f;
      if (k_local < tile_n) {
        float acc[kHeadsPerThread];
#pragma unroll
        for (uint32_t ih = 0; ih < kHeadsPerThread; ++ih) {
          acc[ih] = 0.0f;
        }
        const uint32_t* const k_ptr = reinterpret_cast<const uint32_t*>(&smem.kv_smem[k_local][0]);
#pragma unroll 4
        for (uint32_t d4 = 0; d4 < kHeadDim / 4; ++d4) {
          const uint32_t packed = k_ptr[d4];
          const __half2_raw lo =
              __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
          const __half2_raw hi =
              __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
          const uint32_t d = d4 * 4;
#pragma unroll
          for (uint32_t ih = 0; ih < kHeadsPerThread; ++ih) {
            const float4 qv = *reinterpret_cast<const float4*>(&smem.q_smem[ih * 4 + sub][d]);
            acc[ih] = fmaf(qv.x, f0.x, acc[ih]);
            acc[ih] = fmaf(qv.y, f0.y, acc[ih]);
            acc[ih] = fmaf(qv.z, f1.x, acc[ih]);
            acc[ih] = fmaf(qv.w, f1.y, acc[ih]);
          }
        }
#pragma unroll
        for (uint32_t ih = 0; ih < kHeadsPerThread; ++ih) {
          part = fmaf(fmaxf(acc[ih], 0.0f), smem.w_smem[ih * 4 + sub], part);
        }
      }
      // All 32 warp lanes participate unconditionally in the 4-lane key reduction.
      part += __shfl_xor_sync(0xFFFFFFFFu, part, 1);
      part += __shfl_xor_sync(0xFFFFFFFFu, part, 2);

      if (k_local < tile_n && sub == 0) {
        const float score = part * smem.sf_smem[k_local];
        const uint32_t key = score_to_key(score);
        if (!buf_ready || key > smem.min_key) {
          const uint32_t dst = atomicAdd(&smem.buf_cnt, 1u);
          smem.buf_key[dst] = key;
          smem.buf_idx[dst] = static_cast<int32_t>(rel + k_local);
        }
      }
      __syncthreads();

      if (smem.buf_cnt + kTileK > kBufCap || (!buf_ready && smem.buf_cnt >= kTopK)) {
        if (smem.buf_cnt > kTopK) {
          compact_buffer();
        } else {
          publish_min_key();
        }
        buf_ready = true;
      }
    }

    if (smem.buf_cnt > kTopK) {
      compact_buffer();
    }

    for (uint32_t i = tx; i < kTopK; i += kBlockSize) {
      out_row[i] = smem.buf_idx[i] + off;
    }
  }
};

template <typename Impl>
__global__ void __launch_bounds__(Impl::kBlockSize, 2)
    exact_fallback_fp8_kernel(const __grid_constant__ ExactFallbackFP8Params params) {
  alignas(16) extern __shared__ uint8_t smem_raw[];
  const uint32_t tx = threadIdx.x;
  Impl impl{
      .smem = *reinterpret_cast<typename Impl::Smem*>(smem_raw),
      .tx = tx,
      .warp_id = tx / kWarpThreads,
      .lane_id = get_lane_id(),
  };
  impl.run(params);
}

}  // namespace device::exact_fallback_fp8

template <uint32_t kNumHeads, uint32_t kTopK>
struct ExactFallbackFP8Kernel {
  using Impl = device::exact_fallback_fp8::ExactFallbackFP8Impl<kNumHeads, kTopK>;

  static void
  run(const tvm::ffi::TensorView q_fp8,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView kv_fp8,
      const tvm::ffi::TensorView kv_scale,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView bad_rows,
      const tvm::ffi::Optional<tvm::ffi::TensorView> any_bad,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView out) {
    using namespace host;
    constexpr uint32_t kHeadDim = Impl::kHeadDim;
    auto R = SymbolicSize{"rows"};
    auto K = SymbolicSize{"keys"};
    auto O = SymbolicSize{"out_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, kNumHeads, kHeadDim})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_fp8);
    TensorMatcher({R, kNumHeads})
        .with_dtype<fp32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(weights);
    TensorMatcher({K, kHeadDim})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_fp8);
    TensorMatcher({K})
        .with_dtype<fp32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_scale);
    TensorMatcher({R})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(ks)
        .verify(ke);
    TensorMatcher({R})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(bad_rows);
    TensorMatcher({R, kTopK})
        .with_strides({O, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(out);

    const int64_t num_rows = R.unwrap();
    const int64_t num_keys = K.unwrap();
    CHECK_HOST(num_rows > 0 && num_rows <= INT32_MAX) << "rows out of range";
    CHECK_HOST(num_keys >= 0 && num_keys <= INT32_MAX) << "keys out of range";

    auto params = ExactFallbackFP8Params{
        .q_fp8 = static_cast<const uint8_t*>(q_fp8.data_ptr()),
        .weights = static_cast<const float*>(weights.data_ptr()),
        .kv_fp8 = static_cast<const uint8_t*>(kv_fp8.data_ptr()),
        .kv_scale = static_cast<const float*>(kv_scale.data_ptr()),
        .ks = static_cast<const int32_t*>(ks.data_ptr()),
        .ke = static_cast<const int32_t*>(ke.data_ptr()),
        .bad_rows = static_cast<const uint8_t*>(bad_rows.data_ptr()),
        .any_bad = nullptr,
        .out_offsets = nullptr,
        .out = static_cast<int32_t*>(out.data_ptr()),
        .out_stride = O.unwrap(),
        .num_rows = static_cast<uint32_t>(num_rows),
        .num_keys = static_cast<uint32_t>(num_keys),
    };
    if (any_bad.has_value()) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(any_bad.value());
      params.any_bad = static_cast<const int32_t*>(any_bad.value().data_ptr());
    }
    if (out_offsets.has_value()) {
      TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_offsets.value());
      params.out_offsets = static_cast<const int32_t*>(out_offsets.value().data_ptr());
    }

    const DLDevice device = device_.unwrap();
    const auto kernel = device::exact_fallback_fp8::exact_fallback_fp8_kernel<Impl>;
    init_once([&] {
      runtime::set_max_dynamic_smem(kernel, Impl::kSmemBytes);
      return true;
    });
    LaunchKernel(static_cast<uint32_t>(num_rows), Impl::kBlockSize, device, Impl::kSmemBytes)(kernel, params);
  }
};

}  // namespace sglang
