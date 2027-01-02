// Share the FlashInfer-compatible PTX conversions and rounding order.
#include "../minimax/nvfp4_store_kv_index.cuh"

namespace sglang {
namespace nvfp4_cache {

inline constexpr uint32_t kBlockSize = 128;

struct Stream {
  const bf16_t* __restrict__ src;
  uint8_t* dst;
  uint8_t* scales;
  const float* __restrict__ global_scale;
  int64_t token_stride, head_stride;
  int64_t dst_slot_stride, dst_head_stride;
  int64_t scale_slot_stride, scale_head_stride;
  uint32_t load_bytes;
  bool pack_scales;
};

struct Params {
  Stream kv[2];
  const void* __restrict__ indices;
  int64_t loc_stride;
  uint64_t num_slots;
  int64_t reserved_skip_index;
  device::math::fast_mod_div_u32_t heads;
  uint32_t jobs;
};

SGL_DEVICE void load_block(const bf16_t* src, uint32_t bytes, bf16x2_t (&x)[8]) {
  using device::AlignedVector;
#if SGL_ARCH_BLACKWELL_OR_GREATER
  if (bytes == 32) {
    AlignedVector<bf16x2_t, 8> vec;
    vec.load(src);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      x[i] = vec[i];
    return;
  }
#endif
  if (bytes >= 16) {
    AlignedVector<bf16x2_t, 4> lo, hi;
    lo.load(src, 0);
    hi.load(src, 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[i] = lo[i];
      x[i + 4] = hi[i];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      x[i] = __halves2bfloat162(src[2 * i], src[2 * i + 1]);
  }
}

template <uint32_t kWorkerSize, bool kUsePDL, typename Index>
__global__ void __launch_bounds__(kBlockSize) store(const __grid_constant__ Params params) {
  using namespace device;
  static_assert(kWorkerSize % 4 == 0 && kBlockSize % kWorkerSize == 0);

  // One grid plane per stream keeps load width and scale packing uniform within each CTA.
  const auto& kv = params.kv[blockIdx.y];
  const uint32_t job = blockIdx.x * (kBlockSize / kWorkerSize) + threadIdx.x / kWorkerSize;
  const uint32_t block = threadIdx.x % kWorkerSize;
  const bool valid = job < params.jobs;
  uint32_t sf = 0;
  uint8_t* scale = nullptr;
  bool active = false;

  PDLWaitPrimary<kUsePDL>();
  if (valid) {
    const auto [token_id, head_id] = math::div(job, params.heads);
    const auto* indices = static_cast<const Index*>(params.indices);
    const int64_t slot = indices[static_cast<int64_t>(token_id) * params.loc_stride];
    active = static_cast<uint64_t>(slot) < params.num_slots &&
             (params.reserved_skip_index < 0 || slot != params.reserved_skip_index);
    if (active) {
      const float gs = __ldg(kv.global_scale);
      const auto* src =
          assume_global(kv.src + token_id * kv.token_stride + head_id * kv.head_stride + block * kNvfp4BlockSize);
      bf16x2_t x[8];
      load_block(src, kv.load_bytes, x);
      const uint64_t packed =
          minimax_nvfp4::quantize_block_vec(x, gs, minimax_nvfp4::rcp_approx(gs), minimax_nvfp4::rcp_approx(6.0f), &sf);

      auto* dst = kv.dst + slot * kv.dst_slot_stride + head_id * kv.dst_head_stride;
      reinterpret_cast<uint64_t*>(dst)[block] = packed;
      scale = kv.scales + slot * kv.scale_slot_stride + head_id * kv.scale_head_stride + block;
    }
  }

  // Tail and skipped lanes participate in both full-mask shuffles.
  // Every four-lane quartet belongs to one (token, head) job and shares `active`.
  if (kv.pack_scales) {
    const uint32_t pair = sf | (warp::broadcast<2>(sf, 1) << 8);
    const uint32_t word = pair | (warp::broadcast<4>(pair, 2) << 16);
    if (active && block % 4 == 0) *reinterpret_cast<uint32_t*>(scale) = word;
  } else if (active) {
    *scale = static_cast<uint8_t>(sf);
  }
  PDLTriggerSecondary<kUsePDL>();
}

inline bool aligned(tvm::ffi::TensorView t, int64_t bytes) {
  const int64_t elems = bytes / static_cast<int64_t>(host::dtype_bytes(t.dtype()));
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0 && (t.size(0) <= 1 || t.stride(0) % elems == 0) &&
         (t.size(1) <= 1 || t.stride(1) % elems == 0);
}

}  // namespace nvfp4_cache

/// \brief Quantize finite BF16 K/V rows and write packed NVFP4 payloads and linear E4M3 scales at loc.
///
/// Live destination slots must be unique across tokens (duplicate padding slots are
/// suppressed when `reserved_skip_index >= 0`), and writable destination buffers must
/// not overlap. Byte-identical to `flashinfer.nvfp4_kv_quantize` + linear scatter for
/// finite BF16 activations and positive finite global scales.
template <int64_t kHeadDim, bool kUsePDL>
void nvfp4_store_kv_cache(
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView loc,
    tvm::ffi::TensorView k_dst,
    tvm::ffi::TensorView v_dst,
    tvm::ffi::TensorView k_scale_dst,
    tvm::ffi::TensorView v_scale_dst,
    tvm::ffi::TensorView k_global_scale,
    tvm::ffi::TensorView v_global_scale,
    int64_t reserved_skip_index) {
  using namespace host;
  using namespace nvfp4_cache;
  using tvm::ffi::TensorView;
  static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);
  constexpr uint32_t kWorkerSize = kHeadDim / kNvfp4BlockSize;

  auto T = SymbolicSize{"tokens"};
  auto H = SymbolicSize{"heads"};
  auto S = SymbolicSize{"slots"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  // Bind shapes across streams, but match each stream's outer strides independently.
  auto stream = [&](TensorView src, TensorView dst, TensorView scales, TensorView gs) {
    TensorMatcher({T, H, kHeadDim})  //
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(src);
    TensorMatcher({S, H, kHeadDim / 2})  //
        .with_strides({-1, -1, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(kNvfp4BlockBytes)
        .verify(dst);
    TensorMatcher({S, H, kWorkerSize})  //
        .with_strides({-1, -1, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(scales);
    TensorMatcher({1})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(gs);

    return Stream{
        .src = static_cast<const bf16_t*>(src.data_ptr()),
        .dst = static_cast<uint8_t*>(dst.data_ptr()),
        .scales = static_cast<uint8_t*>(scales.data_ptr()),
        .global_scale = static_cast<const float*>(gs.data_ptr()),
        .token_stride = src.stride(0),
        .head_stride = src.stride(1),
        .dst_slot_stride = dst.stride(0),
        .dst_head_stride = dst.stride(1),
        .scale_slot_stride = scales.stride(0),
        .scale_head_stride = scales.stride(1),
        .load_bytes = aligned(src, 32)   ? 32u
                      : aligned(src, 16) ? 16u
                                         : 2u,
        .pack_scales = aligned(scales, 4),
    };
  };
  const auto key = stream(k, k_dst, k_scale_dst, k_global_scale);
  const auto value = stream(v, v_dst, v_scale_dst, v_global_scale);
  auto index_dtype = SymbolicDType{};
  TensorMatcher({T})  //
      .with_strides({-1})
      .with_dtype<int32_t, int64_t>(index_dtype)
      .with_device(device)
      .verify(loc);

  const int64_t jobs = T.unwrap() * H.unwrap();
  if (jobs == 0) return;
  CHECK_HOST(S.unwrap() > 0) << "nvfp4_store_kv_cache: nonempty writes require cache slots";
  CHECK_HOST(jobs <= INT32_MAX) << "Too many token-head pairs for fast division";
  const Params params{
      .kv = {key, value},
      .indices = loc.data_ptr(),
      .loc_stride = loc.stride(0),
      .num_slots = static_cast<uint64_t>(S.unwrap()),
      .reserved_skip_index = reserved_skip_index,
      .heads = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(H.unwrap())),
      .jobs = static_cast<uint32_t>(jobs),
  };
  const dim3 grid(static_cast<uint32_t>(div_ceil(jobs, kBlockSize / kWorkerSize)), 2);
  auto kernel = store<kWorkerSize, kUsePDL, int64_t>;
  if (index_dtype.is_type<int32_t>()) kernel = store<kWorkerSize, kUsePDL, int32_t>;
  LaunchKernel(grid, kBlockSize, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace sglang
