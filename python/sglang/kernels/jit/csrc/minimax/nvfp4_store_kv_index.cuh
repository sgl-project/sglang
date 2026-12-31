#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize/DType/Device
#include <sgl_kernel/utils.h>   // For RuntimeCheck, div_ceil, pointer::offset

#include <sgl_kernel/math.cuh>   // For fast_mod_div_u32_t, math::abs/max
#include <sgl_kernel/type.cuh>   // For bf16x2_t, fp32x2_t, cast
#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE, PDL helpers
#include <sgl_kernel/vec.cuh>    // For AlignedVector
#include <sgl_kernel/warp.cuh>   // For warp::broadcast

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

/// Elements sharing one E4M3 block scale in the NVFP4 KV format.
inline constexpr int64_t kNvfp4BlockSize = 16;
/// Packed payload bytes produced by one block (two e2m1 codes per byte).
inline constexpr int64_t kNvfp4BlockBytes = kNvfp4BlockSize / 2;

namespace minimax_nvfp4 {

/// \brief `rcp.approx.ftz.f32`, the reciprocal the reference quantizer uses.
///
/// Deliberately not IEEE division. The MiniMax NVFP4 KV reference
/// (`flashinfer::nvfp4_kv_quantize`) forms both the block scale and the
/// quantization multiplier through this instruction, and its ~1 ulp error
/// crosses e2m1 round-to-nearest ties: substituting an exact divide changes
/// roughly 0.1% of output nibbles on random BF16 input. Measured on B300 /
/// flashinfer 0.6.18 against the six cache buffers.
///
/// This is also why `deepseek_v4::fp4` is not reused here -- that path pins
/// itself to IEEE division and additionally clamps the scale to `[2^-9, 448]`,
/// whereas this reference applies no floor and lets small blocks underflow the
/// scale to zero.
SGL_DEVICE float rcp_approx(float a) {
  float b;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(a));
  return b;
}

/// \brief Convert fp32 scale to E4M3 byte via hardware `cvt.rn.satfinite.e4m3x2.f32`.
SGL_DEVICE uint32_t cvt_f32_to_e4m3(float a) {
  uint32_t r;
  asm("{\n"
      ".reg .b16 pair;\n"
      "cvt.rn.satfinite.e4m3x2.f32 pair, 0f00000000, %1;\n"
      "cvt.u32.u16 %0, pair;\n"
      "}"
      : "=r"(r)
      : "f"(a));
  return r & 0xFFu;
}

/// \brief Decode E4M3 byte back to fp32 via hardware `cvt.rn.f16x2.e4m3x2`.
SGL_DEVICE float cvt_e4m3_to_f32(uint32_t fp8) {
  float r;
  asm("{\n"
      ".reg .b16 fp8_pair;\n"
      ".reg .b32 h2_32;\n"
      ".reg .b16 h_lo, h_hi;\n"
      "cvt.u16.u32 fp8_pair, %1;\n"
      "cvt.rn.f16x2.e4m3x2 h2_32, fp8_pair;\n"
      "mov.b32 {h_lo, h_hi}, h2_32;\n"
      "cvt.f32.f16 %0, h_lo;\n"
      "}"
      : "=f"(r)
      : "r"(fp8));
  return r;
}

/// \brief Convert eight scaled fp32 values to eight packed e2m1 codes.
///
/// `cvt.rn.satfinite.e2m1x2.f32 d, hi, lo` puts `lo` in the low nibble, so the
/// first element of each pair occupies the low nibble of its byte. Requires the
/// arch-specific target (sm_100a / sm_103a).
SGL_DEVICE uint32_t f32x8_to_e2m1x8(const float (&x)[8]) {
  uint32_t out;
  asm("{\n"
      ".reg .b8 b0;\n.reg .b8 b1;\n.reg .b8 b2;\n.reg .b8 b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}"
      : "=r"(out)
      : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
  return out;
}

/// \brief Quantize one 16-element BF16 block (held as 8 `bf16x2_t` pairs) to NVFP4.
///
/// Reproduces the reference operation order exactly:
///   `sf  = rcp(gs) * (amax * rcp(6))`, rounded to E4M3 and read back,
///   `osc = sf != 0 ? rcp(sf * gs) : 0`, so a block whose scale underflows
///   to zero stores an all-zero payload,
///   each value scaled by `osc` then `cvt.rn.satfinite.e2m1x2.f32`.
/// `amax` is exact in BF16 because `fabsf` and `fmaxf` of BF16 values are
/// representable in BF16.
SGL_DEVICE uint64_t quantize_block_vec(
    const bf16x2_t (&x_vec)[8], float global_scale, float rcp_global_scale, float rcp_6, uint32_t* scale_out) {
  using namespace device;
  const bf16x2_t m0 = math::max(math::abs(x_vec[0]), math::abs(x_vec[1]));
  const bf16x2_t m1 = math::max(math::abs(x_vec[2]), math::abs(x_vec[3]));
  const bf16x2_t m2 = math::max(math::abs(x_vec[4]), math::abs(x_vec[5]));
  const bf16x2_t m3 = math::max(math::abs(x_vec[6]), math::abs(x_vec[7]));
  const auto bm2 = cast<fp32x2_t>(math::max(math::max(m0, m1), math::max(m2, m3)));
  const float amax = fmaxf(bm2.x, bm2.y);

  const float sf_raw = rcp_global_scale * (amax * rcp_6);
  const uint32_t sf_u8 = cvt_f32_to_e4m3(sf_raw);
  *scale_out = sf_u8;
  const float sf_f32 = cvt_e4m3_to_f32(sf_u8);
  const float osc = sf_f32 != 0.0f ? rcp_approx(sf_f32 * global_scale) : 0.0f;

  float lo[8], hi[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto v_lo = cast<fp32x2_t>(x_vec[i]);
    lo[2 * i] = v_lo.x * osc;
    lo[2 * i + 1] = v_lo.y * osc;
    const auto v_hi = cast<fp32x2_t>(x_vec[i + 4]);
    hi[2 * i] = v_hi.x * osc;
    hi[2 * i + 1] = v_hi.y * osc;
  }
  return (static_cast<uint64_t>(f32x8_to_e2m1x8(hi)) << 32) | f32x8_to_e2m1x8(lo);
}

}  // namespace minimax_nvfp4

/// Branch index into the three quantized streams.
enum Nvfp4Branch : uint32_t { kMainK = 0, kMainV = 1, kIndexK = 2 };

struct Nvfp4StoreParams {
  const void* __restrict__ in_ptrs[3];  // main K, main V, index K (BF16)
  int64_t in_token_stride[3];           // elements
  int64_t in_head_stride[3];            // elements; unused for index K

  void* __restrict__ payload_ptrs[3];
  void* __restrict__ scale_ptrs[3];
  int64_t payload_strides[3][3];  // [branch][page, head, row], bytes
  int64_t scale_strides[3][3];    // [branch][page, head, row], bytes

  const void* __restrict__ indices;
  const float* __restrict__ global_scale;
  uint32_t num_kv_heads;
  device::math::fast_mod_div_u32_t total_heads_div{1u};  // 2 * num_kv_heads + 1
  device::math::fast_mod_div_u32_t page_size_div{1u};
  uint32_t total_jobs;  // num_tokens * num_total_heads
};

template <int64_t kHeadDim, bool kUsePDL>
struct Nvfp4StoreTrait {
  static_assert(kHeadDim % kNvfp4BlockSize == 0, "head dim must be a multiple of 16");
  /// One thread per 16-element block; the whole head is one worker group.
  static constexpr uint32_t kWorkerSize = kHeadDim / kNvfp4BlockSize;

  template <typename T, bool kAlignedIn, bool kPackScale32>
  SGL_DEVICE static void forward(const Nvfp4StoreParams& params) {
    using namespace device;

    // Keep all threads converged across PDLWaitPrimary, warp scale packing, and PDLTriggerSecondary.
    PDLWaitPrimary<kUsePDL>();

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t work_id = tid / kWorkerSize;   // which (token, head) job
    const uint32_t block_id = tid % kWorkerSize;  // which 16-element block
    const bool valid = (work_id < params.total_jobs);

    uint32_t scale_u8 = 0u;
    void* scale = nullptr;

    if (valid) {
      const float gs = __ldg(params.global_scale);
      const float rcp_gs = minimax_nvfp4::rcp_approx(gs);
      const float rcp_6 = minimax_nvfp4::rcp_approx(6.0f);

      const uint32_t num_kv_heads = params.num_kv_heads;
      const uint32_t token_id = work_id / params.total_heads_div;
      const uint32_t slot_id = work_id - token_id * static_cast<uint32_t>(params.total_heads_div);

      uint32_t branch, head_id;
      if (slot_id < num_kv_heads) {
        branch = kMainK;
        head_id = slot_id;
      } else if (slot_id < 2 * num_kv_heads) {
        branch = kMainV;
        head_id = slot_id - num_kv_heads;
      } else {
        branch = kIndexK;
        head_id = 0;
      }

      const auto src = assume_global(
          static_cast<const bf16_t*>(params.in_ptrs[branch]) +
          static_cast<int64_t>(token_id) * params.in_token_stride[branch] +
          static_cast<int64_t>(head_id) * params.in_head_stride[branch] +
          static_cast<int64_t>(block_id) * kNvfp4BlockSize);

      const uint32_t uloc = static_cast<uint32_t>(__ldg(static_cast<const T*>(params.indices) + token_id));
      const uint32_t page = uloc / params.page_size_div;
      const uint32_t row = uloc - page * static_cast<uint32_t>(params.page_size_div);

      const auto& pay_s = params.payload_strides[branch];
      const auto& sc_s = params.scale_strides[branch];
      const auto payload = assume_global(
          pointer::offset(
              params.payload_ptrs[branch],
              static_cast<int64_t>(page) * pay_s[0],
              static_cast<int64_t>(head_id) * pay_s[1],
              static_cast<int64_t>(row) * pay_s[2],
              static_cast<int64_t>(block_id) * kNvfp4BlockBytes));
      scale = assume_global(
          pointer::offset(
              params.scale_ptrs[branch],
              static_cast<int64_t>(page) * sc_s[0],
              static_cast<int64_t>(head_id) * sc_s[1],
              static_cast<int64_t>(row) * sc_s[2],
              static_cast<int64_t>(block_id)));

      bf16x2_t x_vec[8];
      if constexpr (kAlignedIn) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
        AlignedVector<bf16x2_t, 8> raw;
        raw.load(src, 0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          x_vec[i] = raw[i];
        }
#else
        AlignedVector<bf16x2_t, 4> lo, hi;
        lo.load(src, 0);
        hi.load(src, 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          x_vec[i] = lo[i];
          x_vec[i + 4] = hi[i];
        }
#endif
      } else {
        auto* elems = reinterpret_cast<bf16_t*>(x_vec);
#pragma unroll
        for (int i = 0; i < kNvfp4BlockSize; ++i) {
          elems[i] = src[i];
        }
      }

      const uint64_t packed = minimax_nvfp4::quantize_block_vec(x_vec, gs, rcp_gs, rcp_6, &scale_u8);
      *static_cast<uint64_t*>(payload) = packed;
    }

    if constexpr (kPackScale32 && (kWorkerSize % 4 == 0)) {
      // Pack 4 consecutive E4M3 scale bytes across 4 lanes of the same (token, head)
      // into a single coalesced 32-bit store. All 32 lanes stay converged for the shuffle,
      // and since kWorkerSize % 4 == 0, all 4 lanes in [base, base + 3] share `valid` and `work_id`.
      const uint32_t base = (threadIdx.x & 31u) & ~3u;
      const uint32_t s0 = warp::broadcast(scale_u8, base);
      const uint32_t s1 = warp::broadcast(scale_u8, base + 1u);
      const uint32_t s2 = warp::broadcast(scale_u8, base + 2u);
      const uint32_t s3 = warp::broadcast(scale_u8, base + 3u);
      if (valid && (block_id & 3u) == 0u) {
        *static_cast<uint32_t*>(scale) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      }
    } else if (valid) {
      *static_cast<uint8_t*>(scale) = static_cast<uint8_t>(scale_u8);
    }
    PDLTriggerSecondary<kUsePDL>();
  }
};

template <typename Trait, typename T, bool kAlignedIn, bool kPackScale32>
__global__ void __launch_bounds__(256) nvfp4_store_kv_index_kernel(const __grid_constant__ Nvfp4StoreParams params) {
  Trait::template forward<T, kAlignedIn, kPackScale32>(params);
}

/// \brief Quantize main K/V and index K to NVFP4 and scatter into their caches.
///
/// Replaces the three `contiguous` copies, three `nvfp4_kv_quantize` calls, four
/// page/row arithmetic kernels and six scatters of the eager path with a single
/// launch, writing all six cache buffers byte-identically to that path.
///
/// \tparam kHeadDim Head dimension shared by the main and index caches.
/// \tparam kUsePDL Whether to emit the PDL wait/trigger pair.
/// \param k Main K, `[tokens, num_kv_heads, kHeadDim]` BF16; any outer strides.
/// \param v Main V, same shape and dtype as `k`.
/// \param idx_k Index K, `[tokens, kHeadDim]` BF16.
/// \param indices Physical slots per token, int32 or int64.
/// \param global_scale One-element fp32 outer scale on the same device.
/// \param page_size Rows per cache page.
template <int64_t kHeadDim, bool kUsePDL>
void nvfp4_store_kv_index(
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView idx_k,
    tvm::ffi::TensorView k_payload,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView v_payload,
    tvm::ffi::TensorView v_scale,
    tvm::ffi::TensorView idx_k_payload,
    tvm::ffi::TensorView idx_k_scale,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView global_scale,
    int64_t page_size) {
  using namespace host;
  auto T = SymbolicSize{"tokens"};
  auto H = SymbolicSize{"kv_heads"};
  auto P = SymbolicSize{"pages"};
  auto R = SymbolicSize{"page_size"};
  auto in_dtype = SymbolicDType{};
  auto indice_dtype = SymbolicDType{};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  constexpr int64_t kPayloadBytes = kHeadDim / 2;
  constexpr int64_t kScaleBytes = kHeadDim / kNvfp4BlockSize;

  // The reference quantizer is BF16-only on this path; FP16 stays on the eager
  // route until it has its own bit-exact acceptance.
  TensorMatcher({T, H, kHeadDim})  //
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>(in_dtype)
      .with_device(device)
      .verify(k)
      .verify(v);
  TensorMatcher({T, kHeadDim})  //
      .with_strides({-1, 1})
      .with_dtype<bf16_t>(in_dtype)
      .with_device(device)
      .verify(idx_k);

  // Cache views may sit inside wider per-page rows; only each token row must be packed.
  TensorMatcher({P, H, R, kPayloadBytes})  //
      .with_strides({-1, -1, kPayloadBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(k_payload)
      .verify(v_payload);
  TensorMatcher({P, H, R, kScaleBytes})  //
      .with_strides({-1, -1, kScaleBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(k_scale)
      .verify(v_scale);
  TensorMatcher({P, R, kPayloadBytes})  //
      .with_strides({-1, kPayloadBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(idx_k_payload);
  TensorMatcher({P, R, kScaleBytes})  //
      .with_strides({-1, kScaleBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(idx_k_scale);
  // Payload blocks are written as one 64-bit store.
  for (const auto& payload : {k_payload, v_payload}) {
    CHECK_HOST(payload.stride(0) % kNvfp4BlockBytes == 0 && payload.stride(1) % kNvfp4BlockBytes == 0)
        << "main payload page and head strides must be multiples of " << kNvfp4BlockBytes;
  }
  CHECK_HOST(idx_k_payload.stride(0) % kNvfp4BlockBytes == 0)
      << "index payload page stride must be a multiple of " << kNvfp4BlockBytes;
  for (const auto& payload : {k_payload, v_payload, idx_k_payload}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(payload.data_ptr()) % kNvfp4BlockBytes == 0)
        << "payload base must be " << kNvfp4BlockBytes << "-byte aligned";
  }

  TensorMatcher({T})  //
      .with_dtype<int32_t, int64_t>(indice_dtype)
      .with_device(device)
      .verify(indices);
  TensorMatcher({1})  //
      .with_dtype<float>()
      .with_device(device)
      .verify(global_scale);

  CHECK_HOST(R.unwrap() == page_size) << "page size " << page_size << " does not match the cache row count "
                                      << R.unwrap();
  CHECK_HOST(P.unwrap() * page_size < (1LL << 31)) << "total cache slots must fit in signed 32-bit range";

  const int64_t num_tokens = T.unwrap();
  const int64_t num_kv_heads = H.unwrap();
  const int64_t num_total_heads = 2 * num_kv_heads + 1;

  auto params = Nvfp4StoreParams{};
  params.in_ptrs[kMainK] = k.data_ptr();
  params.in_ptrs[kMainV] = v.data_ptr();
  params.in_ptrs[kIndexK] = idx_k.data_ptr();
  params.in_token_stride[kMainK] = k.stride(0);
  params.in_token_stride[kMainV] = v.stride(0);
  params.in_token_stride[kIndexK] = idx_k.stride(0);
  params.in_head_stride[kMainK] = k.stride(1);
  params.in_head_stride[kMainV] = v.stride(1);
  params.in_head_stride[kIndexK] = 0;

  params.payload_ptrs[kMainK] = k_payload.data_ptr();
  params.payload_ptrs[kMainV] = v_payload.data_ptr();
  params.payload_ptrs[kIndexK] = idx_k_payload.data_ptr();
  params.scale_ptrs[kMainK] = k_scale.data_ptr();
  params.scale_ptrs[kMainV] = v_scale.data_ptr();
  params.scale_ptrs[kIndexK] = idx_k_scale.data_ptr();

  // Index caches carry no head axis, so their head stride is zero.
  const tvm::ffi::TensorView main_payload[2] = {k_payload, v_payload};
  const tvm::ffi::TensorView main_scale[2] = {k_scale, v_scale};
  for (int b = 0; b < 2; ++b) {
    params.payload_strides[b][0] = main_payload[b].stride(0);
    params.payload_strides[b][1] = main_payload[b].stride(1);
    params.payload_strides[b][2] = main_payload[b].stride(2);
    params.scale_strides[b][0] = main_scale[b].stride(0);
    params.scale_strides[b][1] = main_scale[b].stride(1);
    params.scale_strides[b][2] = main_scale[b].stride(2);
  }
  params.payload_strides[kIndexK][0] = idx_k_payload.stride(0);
  params.payload_strides[kIndexK][1] = 0;
  params.payload_strides[kIndexK][2] = idx_k_payload.stride(1);
  params.scale_strides[kIndexK][0] = idx_k_scale.stride(0);
  params.scale_strides[kIndexK][1] = 0;
  params.scale_strides[kIndexK][2] = idx_k_scale.stride(1);

  params.indices = indices.data_ptr();
  params.global_scale = static_cast<const float*>(global_scale.data_ptr());
  params.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  params.total_heads_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(num_total_heads));
  params.page_size_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(page_size));
  params.total_jobs = static_cast<uint32_t>(num_tokens * num_total_heads);
  if (params.total_jobs == 0) return;

  constexpr uintptr_t kVecAlignBytes = device::kMaxVecBytes;
  constexpr int64_t kVecAlignElems = static_cast<int64_t>(kVecAlignBytes / sizeof(bf16_t));
  bool aligned_in = true;
  for (int b = 0; b < 3; ++b) {
    if ((reinterpret_cast<uintptr_t>(params.in_ptrs[b]) % kVecAlignBytes != 0) ||
        (params.in_token_stride[b] % kVecAlignElems != 0) || (params.in_head_stride[b] % kVecAlignElems != 0)) {
      aligned_in = false;
      break;
    }
  }

  using Trait = Nvfp4StoreTrait<kHeadDim, kUsePDL>;
  bool pack_scale32 = (Trait::kWorkerSize % 4 == 0);
  if (pack_scale32) {
    for (int b = 0; b < 3; ++b) {
      if ((reinterpret_cast<uintptr_t>(params.scale_ptrs[b]) % 4 != 0) || (params.scale_strides[b][0] % 4 != 0) ||
          (params.scale_strides[b][1] % 4 != 0) || (params.scale_strides[b][2] % 4 != 0)) {
        pack_scale32 = false;
        break;
      }
    }
  }

  constexpr uint32_t kBlockSize = 256u;
  const uint32_t num_blocks = div_ceil(params.total_jobs * Trait::kWorkerSize, kBlockSize);
  auto launch = [&]<typename IdxT>() {
    if (aligned_in && pack_scale32) {
      LaunchKernel(num_blocks, kBlockSize, device.unwrap())
          .enable_pdl(kUsePDL)(nvfp4_store_kv_index_kernel<Trait, IdxT, true, true>, params);
    } else if (aligned_in) {
      LaunchKernel(num_blocks, kBlockSize, device.unwrap())
          .enable_pdl(kUsePDL)(nvfp4_store_kv_index_kernel<Trait, IdxT, true, false>, params);
    } else if (pack_scale32) {
      LaunchKernel(num_blocks, kBlockSize, device.unwrap())
          .enable_pdl(kUsePDL)(nvfp4_store_kv_index_kernel<Trait, IdxT, false, true>, params);
    } else {
      LaunchKernel(num_blocks, kBlockSize, device.unwrap())
          .enable_pdl(kUsePDL)(nvfp4_store_kv_index_kernel<Trait, IdxT, false, false>, params);
    }
  };
  if (indice_dtype.is_type<int32_t>()) {
    launch.template operator()<int32_t>();
  } else {
    launch.template operator()<int64_t>();
  }
}

}  // namespace sglang
