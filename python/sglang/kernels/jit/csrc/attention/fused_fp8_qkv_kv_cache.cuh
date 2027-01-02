#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp8.h>
#include <type_traits>

namespace sglang {

struct FusedQkvParams {
  const void* __restrict__ q;
  const void* __restrict__ k;
  const void* __restrict__ v;
  void* __restrict__ q_out;
  void* __restrict__ k_cache;
  void* __restrict__ v_cache;
  const void* __restrict__ cache_loc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  int64_t q_stride;
  int64_t k_stride;
  int64_t v_stride;
  // Elements between consecutive cache slots; may exceed kv_dim (strided per-layer views).
  int64_t k_cache_stride;
  int64_t v_cache_stride;
  // Slot reserved for CUDA-graph padding: KV writes targeting it are dropped so
  // its bytes stay whatever the allocator left (padded lanes carry NaN). -1
  // disables the skip. Q is written for every token regardless.
  int64_t reserved_skip_index;
  // HND pools ([pages, heads, page_size, head_dim]) pass page_size > 1: a slot is
  // (slot / page_size, :, slot % page_size, :). NHD pools pass page_size = 1.
  uint32_t page_size;
  uint32_t head_dim;
  uint32_t num_tokens;
  uint32_t q_dim;
  uint32_t kv_dim;
};

constexpr uint32_t kBlockSize = 128;

// Element i goes to dst[(i / head_dim) * head_stride + i % head_dim]; head_dim % kVecN == 0.
template <typename T, int kVecN>
SGL_DEVICE void quant_row(
    const T* __restrict__ src,
    fp8_e4m3_t* __restrict__ dst,
    uint32_t n,
    float inv_scale,
    uint32_t head_dim,
    uint32_t head_stride) {
  using namespace device;
  using in_vec = AlignedVector<T, kVecN>;
  using out_vec = AlignedVector<fp8_e4m3_t, kVecN>;

  const uint32_t n_vec = n / kVecN;
  for (uint32_t vi = threadIdx.x; vi < n_vec; vi += blockDim.x) {
    in_vec iv;
    iv.load(src, vi);
    out_vec ov;
#pragma unroll
    for (int i = 0; i < kVecN; ++i) {
      ov[i] = static_cast<fp8_e4m3_t>(static_cast<float>(iv[i]) * inv_scale);
    }
    const uint32_t e = vi * kVecN;
    ov.store(dst + (e / head_dim) * head_stride + e % head_dim);
  }

  const uint32_t base = n_vec * kVecN;
  for (uint32_t i = base + threadIdx.x; i < n; i += blockDim.x) {
    dst[(i / head_dim) * head_stride + i % head_dim] = static_cast<fp8_e4m3_t>(static_cast<float>(src[i]) * inv_scale);
  }
}

template <typename T, typename IdxT, int kVecN, bool kUsePDL, bool kQuantizeQ>
__global__ void fused_fp8_qkv_kv_cache_kernel(const __grid_constant__ FusedQkvParams params) {
  using namespace device;
  const uint32_t token = blockIdx.x;
  if (token >= params.num_tokens) return;

  PDLWaitPrimary<kUsePDL>();

  const IdxT slot = static_cast<const IdxT*>(params.cache_loc)[token];
  const float inv_k = 1.0f / (*params.k_scale);
  const float inv_v = 1.0f / (*params.v_scale);

  if constexpr (kQuantizeQ) {
    quant_row<T, kVecN>(
        static_cast<const T*>(params.q) + static_cast<size_t>(token) * params.q_stride,
        static_cast<fp8_e4m3_t*>(params.q_out) + static_cast<size_t>(token) * params.q_dim,
        params.q_dim,
        1.0f,
        params.q_dim,
        params.q_dim);
  }
  // Slot is block-uniform, so this skips the whole K/V store for the block. Q
  // above and the PDL trigger below stay outside: neither depends on the slot.
  if (static_cast<int64_t>(slot) != params.reserved_skip_index) {
    // HND: page base + token offset, heads page_size * head_dim apart (page_size 1 = slot rows).
    const int64_t page = static_cast<int64_t>(slot) / params.page_size;
    const int64_t off = static_cast<int64_t>(slot) % params.page_size;
    const int64_t k_row = page * params.page_size * params.k_cache_stride + off * params.head_dim;
    const int64_t v_row = page * params.page_size * params.v_cache_stride + off * params.head_dim;
    const uint32_t head_stride = params.page_size * params.head_dim;
    quant_row<T, kVecN>(
        static_cast<const T*>(params.k) + static_cast<size_t>(token) * params.k_stride,
        static_cast<fp8_e4m3_t*>(params.k_cache) + k_row,
        params.kv_dim,
        inv_k,
        params.head_dim,
        head_stride);
    quant_row<T, kVecN>(
        static_cast<const T*>(params.v) + static_cast<size_t>(token) * params.v_stride,
        static_cast<fp8_e4m3_t*>(params.v_cache) + v_row,
        params.kv_dim,
        inv_v,
        params.head_dim,
        head_stride);
  }

  PDLTriggerSecondary<kUsePDL>();
}

#if SGL_ARCH_BLACKWELL_OR_GREATER
struct FusedQkvFlatParams {
  const void* __restrict__ q;
  const void* __restrict__ k;
  const void* __restrict__ v;
  void* __restrict__ q_out;
  void* __restrict__ k_cache;
  void* __restrict__ v_cache;
  const void* __restrict__ cache_loc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  int64_t q_stride;
  int64_t k_stride;
  int64_t v_stride;
  int64_t k_cache_stride;
  int64_t v_cache_stride;
  int64_t reserved_skip_index;
  device::math::fast_mod_div_u32_t page_size_div{1u};
  device::math::fast_mod_div_u32_t head_dim_vec_div{1u};
  device::math::fast_mod_div_u32_t total_vecs_div{1u};
  uint32_t head_dim;
  uint32_t num_tokens;
  uint32_t q_vecs;
  uint32_t kv_vecs;
  uint32_t total_vecs_per_token;
};

// Load 16 bf16/fp16 elements via a single 256-bit LDG.E.256 (4 x uint64_t), quantize via
// hardware packed FP8 conversion, and store 16 fp8 bytes via a single 128-bit STG.E.128.
template <typename T, bool kUnitScale>
SGL_DEVICE void cvt16_fp8_store_v256(
    const void* __restrict__ src, void* __restrict__ dst, int64_t src_vi, int64_t dst_vi, float inv_scale) {
  using namespace device;
  AlignedVector<uint64_t, 4> in_raw;
  in_raw.load(assume_global(src), src_vi);
  AlignedVector<uint64_t, 2> out_raw;
  auto* out_u16 = reinterpret_cast<uint16_t*>(&out_raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint64_t w = in_raw[i];
    const uint32_t lo32 = static_cast<uint32_t>(w);
    const uint32_t hi32 = static_cast<uint32_t>(w >> 32);
    if constexpr (std::is_same_v<T, bf16_t>) {
      if constexpr (kUnitScale) {
        __nv_bfloat162_raw r0, r1;
        __builtin_memcpy(&r0, &lo32, 4);
        __builtin_memcpy(&r1, &hi32, 4);
        out_u16[2 * i] = __nv_cvt_bfloat16raw2_to_fp8x2(r0, __NV_SATFINITE, __NV_E4M3);
        out_u16[2 * i + 1] = __nv_cvt_bfloat16raw2_to_fp8x2(r1, __NV_SATFINITE, __NV_E4M3);
      } else {
        const float a0 = __uint_as_float(lo32 << 16) * inv_scale;
        const float a1 = __uint_as_float(lo32 & 0xFFFF0000u) * inv_scale;
        const float b0 = __uint_as_float(hi32 << 16) * inv_scale;
        const float b1 = __uint_as_float(hi32 & 0xFFFF0000u) * inv_scale;
        out_u16[2 * i] = __nv_cvt_float2_to_fp8x2(make_float2(a0, a1), __NV_SATFINITE, __NV_E4M3);
        out_u16[2 * i + 1] = __nv_cvt_float2_to_fp8x2(make_float2(b0, b1), __NV_SATFINITE, __NV_E4M3);
      }
    } else {
      if constexpr (kUnitScale) {
        __half2_raw h0, h1;
        __builtin_memcpy(&h0, &lo32, 4);
        __builtin_memcpy(&h1, &hi32, 4);
        out_u16[2 * i] = __nv_cvt_halfraw2_to_fp8x2(h0, __NV_SATFINITE, __NV_E4M3);
        out_u16[2 * i + 1] = __nv_cvt_halfraw2_to_fp8x2(h1, __NV_SATFINITE, __NV_E4M3);
      } else {
        __half2 h0, h1;
        __builtin_memcpy(&h0, &lo32, 4);
        __builtin_memcpy(&h1, &hi32, 4);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        out_u16[2 * i] =
            __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_scale, f0.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
        out_u16[2 * i + 1] =
            __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_scale, f1.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
  out_raw.store(assume_global(dst), dst_vi);
}

// Blackwell unified flat 1D kernel: maps every 16-element vector across Q, K, and V
// to its own thread so Q/K/V execute concurrently with zero idle threads and full SM
// utilization at both small decode batches and large prefill batches.
template <typename T, typename IdxT, bool kUsePDL, bool kQuantizeQ, bool kNHD>
__global__ void __launch_bounds__(256)
    fused_fp8_qkv_kv_cache_flat_v256_kernel(const __grid_constant__ FusedQkvFlatParams params) {
  using namespace device;
  const uint32_t total_work = params.num_tokens * params.total_vecs_per_token;
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= total_work) return;

  PDLWaitPrimary<kUsePDL>();

  const uint32_t token = gid / params.total_vecs_div;
  const uint32_t v_in_tok = gid - token * params.total_vecs_per_token;

  if constexpr (kQuantizeQ) {
    if (v_in_tok < params.q_vecs) {
      const auto* q_row = static_cast<const T*>(params.q) + static_cast<int64_t>(token) * params.q_stride;
      auto* q_dst = static_cast<fp8_e4m3_t*>(params.q_out) +
                    static_cast<int64_t>(token) * (static_cast<int64_t>(params.q_vecs) * 16);
      cvt16_fp8_store_v256<T, true>(q_row, q_dst, v_in_tok, v_in_tok, 1.0f);
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  }

  const uint32_t kv_local = kQuantizeQ ? (v_in_tok - params.q_vecs) : v_in_tok;
  const bool is_v = (kv_local >= params.kv_vecs);
  const uint32_t vi = is_v ? (kv_local - params.kv_vecs) : kv_local;

  const int64_t slot = static_cast<int64_t>(__ldg(static_cast<const IdxT*>(params.cache_loc) + token));
  if (slot != params.reserved_skip_index) {
    const float inv_scale = 1.0f / __ldg(is_v ? params.v_scale : params.k_scale);
    const auto* src = static_cast<const T*>(is_v ? params.v : params.k) +
                      static_cast<int64_t>(token) * (is_v ? params.v_stride : params.k_stride);
    auto* cache_base = static_cast<fp8_e4m3_t*>(is_v ? params.v_cache : params.k_cache);
    const int64_t cache_stride = is_v ? params.v_cache_stride : params.k_cache_stride;
    if constexpr (kNHD) {
      cvt16_fp8_store_v256<T, false>(src, cache_base + slot * cache_stride, vi, vi, inv_scale);
    } else {
      const uint32_t uslot = static_cast<uint32_t>(slot);
      const uint32_t ps = static_cast<uint32_t>(params.page_size_div);
      const uint32_t page = uslot / params.page_size_div;
      const uint32_t off = uslot - page * ps;
      const uint32_t head = vi / params.head_dim_vec_div;
      const uint32_t v_in_head = vi - head * static_cast<uint32_t>(params.head_dim_vec_div);
      const int64_t dst_row = static_cast<int64_t>(page) * ps * cache_stride +
                              static_cast<int64_t>(head) * ps * params.head_dim +
                              static_cast<int64_t>(off) * params.head_dim;
      cvt16_fp8_store_v256<T, false>(src, cache_base + dst_row, vi, v_in_head, inv_scale);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}
#endif

template <typename T, bool kUsePDL>
struct FusedFp8QkvKvCache {
  static constexpr int kVecWide = device::kMaxVecBytes / sizeof(T);
  static constexpr int kVec128 = 16 / sizeof(T);

  template <typename IdxT, int kVecN, bool kQuantizeQ>
  static constexpr auto kernel = fused_fp8_qkv_kv_cache_kernel<T, IdxT, kVecN, kUsePDL, kQuantizeQ>;

  template <typename IdxT, bool kQuantizeQ>
  static auto get_kernel(int vec_n) {
    if (vec_n == kVecWide) return kernel<IdxT, kVecWide, kQuantizeQ>;
    if (vec_n == kVec128) return kernel<IdxT, kVec128, kQuantizeQ>;
    return kernel<IdxT, 1, kQuantizeQ>;
  }

  static bool aligned(const void* p, int bytes) {
    return reinterpret_cast<uintptr_t>(p) % bytes == 0;
  }

  static void
  run(const tvm::ffi::Optional<tvm::ffi::TensorView> q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::Optional<tvm::ffi::TensorView> q_out,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView cache_loc,
      const tvm::ffi::TensorView k_scale,
      const tvm::ffi::TensorView v_scale,
      int64_t page_size,
      int64_t head_dim,
      int64_t reserved_skip_index) {
    using namespace host;
    const bool quantize_q = q.has_value();
    CHECK_HOST(quantize_q == q_out.has_value());

    auto N = SymbolicSize{"num_tokens"};
    auto Dkv = SymbolicSize{"kv_dim"};
    auto S = SymbolicSize{"num_slots"};
    auto SK = SymbolicSize{"k_stride"};
    auto SV = SymbolicSize{"v_stride"};
    auto SKC = SymbolicSize{"k_cache_stride"};
    auto SVC = SymbolicSize{"v_cache_stride"};
    auto device = SymbolicDevice{};
    auto idx_dtype = SymbolicDType{};
    device.set_options<kDLGPU>();

    TensorMatcher({N, Dkv}).with_strides({SK, 1}).with_dtype<T>().with_device(device).verify(k);
    TensorMatcher({N, Dkv}).with_strides({SV, 1}).with_dtype<T>().with_device(device).verify(v);
    TensorMatcher({S, Dkv}).with_strides({SKC, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache);
    TensorMatcher({S, Dkv}).with_strides({SVC, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(v_cache);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(cache_loc);
    TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(k_scale).verify(v_scale);

    uint32_t q_dim = 0;
    int64_t q_stride = 0;
    const void* q_ptr = nullptr;
    void* q_out_ptr = nullptr;
    if (quantize_q) {
      auto Dq = SymbolicSize{"q_dim"};
      auto SQ = SymbolicSize{"q_stride"};
      TensorMatcher({N, Dq}).with_strides({SQ, 1}).with_dtype<T>().with_device(device).verify(q.value());
      TensorMatcher({N, Dq}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q_out.value());
      q_dim = static_cast<uint32_t>(Dq.unwrap());
      q_stride = SQ.unwrap();
      q_ptr = q.value().data_ptr();
      q_out_ptr = q_out.value().data_ptr();
    }

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    const uint32_t kv_dim = static_cast<uint32_t>(Dkv.unwrap());
    const auto num_slots = S.unwrap();
    const int64_t k_stride = SK.unwrap();
    const int64_t v_stride = SV.unwrap();
    const int64_t k_cache_stride = SKC.unwrap();
    const int64_t v_cache_stride = SVC.unwrap();
    CHECK_HOST(num_tokens > 0 && num_slots > 0) << num_tokens << ' ' << num_slots;
    CHECK_HOST(page_size >= 1 && num_slots % page_size == 0) << page_size << ' ' << num_slots;
    CHECK_HOST(head_dim >= 1 && kv_dim % head_dim == 0) << head_dim << ' ' << kv_dim;
    CHECK_HOST(page_size == 1 || (k_cache_stride == kv_dim && v_cache_stride == kv_dim))
        << k_cache_stride << ' ' << v_cache_stride << ' ' << kv_dim;

    auto fits = [&](int vec) {
      const int in_bytes = vec * static_cast<int>(sizeof(T));
      const int out_bytes = vec * static_cast<int>(sizeof(fp8_e4m3_t));
      bool ok = kv_dim % vec == 0 && head_dim % vec == 0 && k_stride % vec == 0 && v_stride % vec == 0 &&
                aligned(k.data_ptr(), in_bytes) && aligned(v.data_ptr(), in_bytes);
      ok = ok && k_cache_stride % vec == 0 && v_cache_stride % vec == 0 && aligned(k_cache.data_ptr(), out_bytes) &&
           aligned(v_cache.data_ptr(), out_bytes);
      if (quantize_q) {
        ok = ok && q_dim % vec == 0 && q_stride % vec == 0 && aligned(q_ptr, in_bytes) && aligned(q_out_ptr, out_bytes);
      }
      return ok;
    };
    const int vec_n = fits(kVecWide) ? kVecWide : (fits(kVec128) ? kVec128 : 1);

#if SGL_ARCH_BLACKWELL_OR_GREATER
    if (vec_n == kVecWide && sizeof(T) == 2 && head_dim >= 16 && head_dim % 16 == 0) {
      const uint32_t q_vecs = quantize_q ? (q_dim / 16u) : 0u;
      const uint32_t kv_vecs = kv_dim / 16u;
      const uint32_t total_vecs = q_vecs + 2u * kv_vecs;
      const uint64_t total_work = static_cast<uint64_t>(num_tokens) * total_vecs;
      const bool slot_fits_u31 = (page_size == 1) || (num_slots < (1LL << 31));
      if (total_vecs > 0 && total_work < (1ULL << 31) && slot_fits_u31) {
        auto flat_params = FusedQkvFlatParams{
            .q = q_ptr,
            .k = k.data_ptr(),
            .v = v.data_ptr(),
            .q_out = q_out_ptr,
            .k_cache = k_cache.data_ptr(),
            .v_cache = v_cache.data_ptr(),
            .cache_loc = cache_loc.data_ptr(),
            .k_scale = static_cast<const float*>(k_scale.data_ptr()),
            .v_scale = static_cast<const float*>(v_scale.data_ptr()),
            .q_stride = q_stride,
            .k_stride = k_stride,
            .v_stride = v_stride,
            .k_cache_stride = k_cache_stride,
            .v_cache_stride = v_cache_stride,
            .reserved_skip_index = reserved_skip_index,
            .total_vecs_div = device::math::fast_mod_div_u32_t(total_vecs),
            .head_dim = static_cast<uint32_t>(head_dim),
            .num_tokens = num_tokens,
            .q_vecs = q_vecs,
            .kv_vecs = kv_vecs,
            .total_vecs_per_token = total_vecs,
        };
        if (page_size > 1) {
          flat_params.page_size_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(page_size));
          flat_params.head_dim_vec_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(head_dim / 16));
        }
        constexpr uint32_t kFlatBlockSize = 256u;
        const uint32_t blocks = static_cast<uint32_t>(div_ceil(total_work, static_cast<uint64_t>(kFlatBlockSize)));
        auto launch_flat = [&]<typename IdxT, bool kQuantizeQ>() {
          if (page_size == 1) {
            LaunchKernel(blocks, kFlatBlockSize, device.unwrap())
                .enable_pdl(kUsePDL)(
                    fused_fp8_qkv_kv_cache_flat_v256_kernel<T, IdxT, kUsePDL, kQuantizeQ, true>, flat_params);
          } else {
            LaunchKernel(blocks, kFlatBlockSize, device.unwrap())
                .enable_pdl(kUsePDL)(
                    fused_fp8_qkv_kv_cache_flat_v256_kernel<T, IdxT, kUsePDL, kQuantizeQ, false>, flat_params);
          }
        };
        if (quantize_q) {
          if (idx_dtype.is_type<int32_t>()) {
            launch_flat.template operator()<int32_t, true>();
          } else {
            launch_flat.template operator()<int64_t, true>();
          }
        } else {
          if (idx_dtype.is_type<int32_t>()) {
            launch_flat.template operator()<int32_t, false>();
          } else {
            launch_flat.template operator()<int64_t, false>();
          }
        }
        return;
      }
    }
#endif

    const auto params = FusedQkvParams{
        .q = q_ptr,
        .k = k.data_ptr(),
        .v = v.data_ptr(),
        .q_out = q_out_ptr,
        .k_cache = k_cache.data_ptr(),
        .v_cache = v_cache.data_ptr(),
        .cache_loc = cache_loc.data_ptr(),
        .k_scale = static_cast<const float*>(k_scale.data_ptr()),
        .v_scale = static_cast<const float*>(v_scale.data_ptr()),
        .q_stride = q_stride,
        .k_stride = k_stride,
        .v_stride = v_stride,
        .k_cache_stride = k_cache_stride,
        .v_cache_stride = v_cache_stride,
        .reserved_skip_index = reserved_skip_index,
        .page_size = static_cast<uint32_t>(page_size),
        .head_dim = static_cast<uint32_t>(head_dim),
        .num_tokens = num_tokens,
        .q_dim = q_dim,
        .kv_dim = kv_dim,
    };

    auto launch = [&](auto kernel) {
      LaunchKernel(num_tokens, kBlockSize, device.unwrap())  //
          .enable_pdl(kUsePDL)(kernel, params);
    };
    if (quantize_q) {
      launch(idx_dtype.is_type<int32_t>() ? get_kernel<int32_t, true>(vec_n) : get_kernel<int64_t, true>(vec_n));
    } else {
      launch(idx_dtype.is_type<int32_t>() ? get_kernel<int32_t, false>(vec_n) : get_kernel<int64_t, false>(vec_n));
    }
  }
};

}  // namespace sglang
