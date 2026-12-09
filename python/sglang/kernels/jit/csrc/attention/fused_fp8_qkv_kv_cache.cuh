#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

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
    const float inv_k = 1.0f / (*params.k_scale);
    const float inv_v = 1.0f / (*params.v_scale);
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
    RuntimeCheck(
        quantize_q == q_out.has_value(), "fused_fp8_qkv_kv_cache: q and q_out must both be given or both omitted");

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
    const int64_t k_stride = SK.unwrap();
    const int64_t v_stride = SV.unwrap();
    const int64_t k_cache_stride = SKC.unwrap();
    const int64_t v_cache_stride = SVC.unwrap();
    RuntimeCheck(num_tokens > 0, "fused_fp8_qkv_kv_cache: num_tokens must be > 0, got ", num_tokens);
    RuntimeCheck(
        page_size >= 1 && head_dim >= 1 && kv_dim % head_dim == 0 &&
            (page_size == 1 || (k_cache_stride == kv_dim && v_cache_stride == kv_dim)),
        "fused_fp8_qkv_kv_cache: bad paged geometry");

    auto fits = [&](int vec) {
      const int in_bytes = vec * static_cast<int>(sizeof(T));
      const int out_bytes = vec * static_cast<int>(sizeof(fp8_e4m3_t));
      bool ok = kv_dim % vec == 0 && head_dim % vec == 0 && k_stride % vec == 0 && v_stride % vec == 0 &&
                aligned(k.data_ptr(), in_bytes) && aligned(v.data_ptr(), in_bytes);
      ok = ok && k_cache_stride % vec == 0 && v_cache_stride % vec == 0 && aligned(k_cache.data_ptr(), out_bytes) &&
           aligned(v_cache.data_ptr(), out_bytes);
      if (quantize_q) {
        ok = ok && q_dim % vec == 0 && q_stride % vec == 0 && aligned(q_ptr, in_bytes);
      }
      return ok;
    };
    const int vec_n = fits(kVecWide) ? kVecWide : (fits(kVec128) ? kVec128 : 1);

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
