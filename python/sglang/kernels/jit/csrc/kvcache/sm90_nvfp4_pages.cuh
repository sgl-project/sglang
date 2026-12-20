// Write and gather of the SM90 NVFP4 page layout (pages read by jit/csrc/attention/sm90_nvfp4_decode.cuh).
//
// A page holds 64 tokens of one KV head, 9216 bytes: K codes 4096 | K scales 512 | V codes 4096 | V scales 512. Every
// page has the same local layout, so the position of a value depends only on its token's offset in the page (0..63)
// and its dim; the position tables (17664 int32) come from sglang/kernels/ops/kvcache/sm90_nvfp4_pages.py:
// [K word of dim d (128) | K bit positions (128) | V word of (offset, dim) (8192) | V bit positions (8192) |
//  K scale byte of (offset, group) (512) | V scale byte (512)]; a bit-position entry packs the positions of the code
// bits (m, e0, e1, sign) as 4 x 5 bits.
//
// Quantization is bit-exact with SGLang's SM90 NVFP4 KV reference (sglang/test/quant_ref_utils.py,
// nvfp4_kv_quantize): per 16 values, scale = e4m3(min(amax / (6 * global), 448)); inv = amax != 0 ? 1 / (scale *
// global) : 0; code = nearest e2m1 of x * inv (ties to the even code), sign bit set when x * inv < 0. The rounding
// intrinsics pin IEEE results whatever the module's math flags.
//
// Store: one warp per (token, KV head); lane holds dims 4 lane .. 4 lane + 3 (a 16-value scale group = 4 lanes). The
// token owns its 16-word K row (built in shared memory, stored whole) and its 8 K and 8 V scale bytes. A V word holds
// codes of 4 tokens (offsets 2t, 2t+1, 2t+8, 2t+9 of a 16-token block): when all four are in this call at
// consecutive slots of one page, the warp of the first writes the word whole; otherwise the token's bits are cleared
// and set with atomicAnd / atomicOr (other tokens of the word may be written concurrently).
//
// Gather: K and V of arbitrary slots back to bf16 rows (prefill over a cached prefix).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace sm90_nvfp4_pages {

inline constexpr int kHeadDim = 128;
inline constexpr int kPageSize = 64;
inline constexpr int kPageBytes = 9216;
inline constexpr int kKScaleOff = 4096, kVCodeOff = 4608, kVScaleOff = 8704;
inline constexpr int kGroups = 8;  // E4M3 scales per token row
inline constexpr int kTableSize = 17664;
// Offsets of the sub-tables in the position table.
inline constexpr int kTabKWord = 0, kTabKBits = 128, kTabVWord = 256, kTabVBits = 256 + 8192,
                     kTabKScale = 256 + 2 * 8192, kTabVScale = 256 + 2 * 8192 + 512;
inline constexpr int kStoreWarps = 4;
inline constexpr int kGatherThreads = 256;

}  // namespace sm90_nvfp4_pages

namespace device::sm90_nvfp4_pages {

using namespace ::sglang::sm90_nvfp4_pages;

struct Tables {
  const int32_t* kword;
  const uint32_t* kbits;
  const int32_t* vword;
  const uint32_t* vbits;
  const int32_t* kspos;
  const int32_t* vspos;
};

SGL_DEVICE Tables split_tables(const int32_t* tab) {
  return Tables{
      tab + kTabKWord,
      reinterpret_cast<const uint32_t*>(tab + kTabKBits),
      tab + kTabVWord,
      reinterpret_cast<const uint32_t*>(tab + kTabVBits),
      tab + kTabKScale,
      tab + kTabVScale};
}

// e2m1 magnitude index of |v| (the reference's comparisons; NaN gives 0, +-inf gives 7) and the sign bit of v < 0.
SGL_DEVICE int e2m1_code(float v) {
  const float a = fabsf(v);
  const int mag = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
  return mag | (v < 0.f ? 8 : 0);
}

// The 4 values of one lane -> codes and the group's E4M3 scale byte (group = 4 lanes = 16 values).
SGL_DEVICE void quant4(const float (&x)[4], float global_scale, int (&code)[4], uint8_t& s8) {
  float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int off = 1; off < 4; off <<= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  const __nv_fp8_e4m3 q(fminf(__fdiv_rn(m, __fmul_rn(6.f, global_scale)), 448.f));
  s8 = q.__x;
  const float inv = m != 0.f ? __frcp_rn(__fmul_rn(static_cast<float>(q), global_scale)) : 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    code[j] = e2m1_code(__fmul_rn(x[j], inv));
}

// bits: positions of (m, e0, e1, s), 5 bits each
SGL_DEVICE uint32_t place(int code, uint32_t bits) {
  uint32_t w = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    w |= static_cast<uint32_t>((code >> i) & 1) << ((bits >> (5 * i)) & 31);
  return w;
}

SGL_DEVICE uint32_t mask_of(uint32_t bits) {
  uint32_t w = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    w |= 1u << ((bits >> (5 * i)) & 31);
  return w;
}

SGL_DEVICE int code_of(uint32_t w, uint32_t bits) {
  int c = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    c |= static_cast<int>((w >> ((bits >> (5 * i)) & 31)) & 1) << i;
  return c;
}

SGL_DEVICE float e2m1_value(int c) {
  // 0, 0.5, 1, 1.5, 2, 3, 4, 6
  const int m = c & 7;
  const float v = m < 4 ? 0.5f * m : static_cast<float>(1 << ((m >> 1) - 1)) * (m & 1 ? 1.5f : 1.f);
  return c & 8 ? -v : v;
}

SGL_DEVICE float e4m3_value(uint8_t b) {
  __nv_fp8_e4m3 q;
  q.__x = b;
  return static_cast<float>(q);
}

template <typename IdxT>
__global__ void __launch_bounds__(kStoreWarps * 32) store_kernel(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    int64_t k_token_stride,
    int64_t k_head_stride,
    int64_t v_token_stride,
    int64_t v_head_stride,
    const IdxT* __restrict__ slots,
    uint8_t* __restrict__ pages,
    const int32_t* __restrict__ tables,
    const float* __restrict__ k_mean,
    int32_t num_tokens,
    int32_t num_kv_heads,
    float k_scale,
    float v_scale) {
  const Tables tab = split_tables(tables);
  __shared__ uint32_t krow[kStoreWarps][16];
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int64_t item = static_cast<int64_t>(blockIdx.x) * kStoreWarps + w;  // (token, head)
  const bool live = item < static_cast<int64_t>(num_tokens) * num_kv_heads;
  const int n = live ? static_cast<int>(item / num_kv_heads) : 0, h = static_cast<int>(item % num_kv_heads);
  const int64_t slot = live ? static_cast<int64_t>(slots[n]) : -1;
  if (lane < 16) krow[w][lane] = 0;
  __syncwarp();
  if (slot < 0) return;  // padding token; the whole warp leaves together
  const int64_t page = slot / kPageSize;
  const int o = static_cast<int>(slot % kPageSize);
  uint8_t* pg = pages + (static_cast<size_t>(page) * num_kv_heads + h) * kPageBytes;

  // ---- K: the token's whole 16-word row
  float x[4];
  const __nv_bfloat16* ks = key + n * k_token_stride + h * k_head_stride + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    x[j] = __bfloat162float(ks[j]);
  if (k_mean != nullptr) {  // static K mean: x - mean in fp32 (round to nearest), as the reference
    const float* mu = k_mean + h * kHeadDim + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      x[j] = __fsub_rn(x[j], mu[j]);
  }
  int code[4];
  uint8_t s8;
  quant4(x, k_scale, code, s8);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane * 4 + j;
    atomicOr(&krow[w][tab.kword[d]], place(code[j], tab.kbits[d]));
  }
  __syncwarp();
  if (lane < 16) reinterpret_cast<uint32_t*>(pg)[o * 16 + lane] = krow[w][lane];
  if (lane % 4 == 0) pg[kKScaleOff + tab.kspos[o * kGroups + lane / 4]] = s8;

  // ---- V
  uint32_t* vw = reinterpret_cast<uint32_t*>(pg + kVCodeOff);
  // The 4 tokens sharing this token's V words: offsets qb, qb + 1, qb + 8, qb + 9 of the page.
  const int qb = (o & ~15) | (o & 6), me = (o & 1) | ((o >> 2) & 2);
  const int64_t pbase = slot - o;
  bool full = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int mo = qb + (i & 1) + 8 * (i >> 1);
    const int idx = n + (mo - o);
    full = full && idx >= 0 && idx < num_tokens && static_cast<int64_t>(slots[idx]) == pbase + mo;
  }
  if (full) {
    if (me != 0) return;  // the quad's first token's warp writes it
    uint32_t acc[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int mo = qb + (i & 1) + 8 * (i >> 1);
      const __nv_bfloat16* vs = value + (n + (mo - o)) * v_token_stride + h * v_head_stride + lane * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        x[j] = __bfloat162float(vs[j]);
      quant4(x, v_scale, code, s8);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[j] |= place(code[j], tab.vbits[mo * kHeadDim + lane * 4 + j]);
      if (lane % 4 == 0) pg[kVScaleOff + tab.vspos[mo * kGroups + lane / 4]] = s8;
    }
    // lanes l and l ^ 2 hold the other half of the same words
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[j] |= __shfl_xor_sync(0xffffffffu, acc[j], 2);
    if (!(lane & 2)) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        vw[tab.vword[qb * kHeadDim + lane * 4 + j]] = acc[j];
    }
    return;
  }
  const __nv_bfloat16* vs = value + n * v_token_stride + h * v_head_stride + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    x[j] = __bfloat162float(vs[j]);
  quant4(x, v_scale, code, s8);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int t = o * kHeadDim + lane * 4 + j;
    const uint32_t b = tab.vbits[t];
    atomicAnd(&vw[tab.vword[t]], ~mask_of(b));
    atomicOr(&vw[tab.vword[t]], place(code[j], b));
  }
  if (lane % 4 == 0) pg[kVScaleOff + tab.vspos[o * kGroups + lane / 4]] = s8;
}

// One block per (64 consecutive entries of slots, KV head); thread = (entry, dim).
template <typename IdxT>
__global__ void __launch_bounds__(kGatherThreads) gather_kernel(
    const uint8_t* __restrict__ pages,
    const IdxT* __restrict__ slots,
    const int32_t* __restrict__ tables,
    const int64_t* __restrict__ out_rows,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int32_t num_tokens,
    int32_t num_kv_heads,
    float k_scale,
    float v_scale) {
  const Tables tab = split_tables(tables);
  const int h = blockIdx.y;
  const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kPageSize;
  for (int e = threadIdx.x; e < kPageSize * kHeadDim; e += kGatherThreads) {
    const int64_t t = t0 + e / kHeadDim;
    const int d = e % kHeadDim;
    if (t >= num_tokens) break;  // e grows with t
    const int64_t slot = static_cast<int64_t>(slots[t]);
    const int o = static_cast<int>(slot % kPageSize);
    const uint8_t* pg = pages + (static_cast<size_t>(slot / kPageSize) * num_kv_heads + h) * kPageBytes;
    const uint32_t* kw = reinterpret_cast<const uint32_t*>(pg);
    const uint32_t* vw = reinterpret_cast<const uint32_t*>(pg + kVCodeOff);
    const int64_t row = out_rows != nullptr ? out_rows[t] : t;
    const size_t out = (static_cast<size_t>(row) * num_kv_heads + h) * kHeadDim + d;
    int c = code_of(kw[o * 16 + tab.kword[d]], tab.kbits[d]);
    k_out[out] =
        __float2bfloat16(e2m1_value(c) * e4m3_value(pg[kKScaleOff + tab.kspos[o * kGroups + d / 16]]) * k_scale);
    const int vt = o * kHeadDim + d;
    c = code_of(vw[tab.vword[vt]], tab.vbits[vt]);
    v_out[out] =
        __float2bfloat16(e2m1_value(c) * e4m3_value(pg[kVScaleOff + tab.vspos[o * kGroups + d / 16]]) * v_scale);
  }
}

}  // namespace device::sm90_nvfp4_pages

/// \brief Quantize bf16 K / V of new tokens into their slots of the SM90 NVFP4 page layout.
/// \param k `[tokens, num_kv_heads, 128]` bf16, any token and head strides (inner dim contiguous).
/// \param v Same shape as `k`.
/// \param slots `[tokens]` int32 or int64 slot = page * 64 + offset; negative slots are skipped.
/// \param kv_cache `[num_pages, num_kv_heads, 9216]` uint8 pages of one layer.
/// \param tables `[17664]` int32 position tables (sm90_nvfp4_pages.page_tables).
/// \param k_scale, v_scale The layer's fp32 global scales.
/// \param k_mean Optional `[num_kv_heads, 128]` fp32 static K mean, subtracted from K before quantization.
template <typename IdxT>
void sm90_nvfp4_store_pages(
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView kv_cache,
    tvm::ffi::TensorView tables,
    const tvm::ffi::Optional<tvm::ffi::TensorView> k_mean,
    double k_scale,
    double v_scale) {
  using namespace host;
  using namespace ::sglang::sm90_nvfp4_pages;
  auto T = SymbolicSize{"tokens"};
  auto H = SymbolicSize{"num_kv_heads"};
  auto P = SymbolicSize{"num_pages"};
  auto dev_sym = SymbolicDevice{};
  dev_sym.set_options<kDLCUDA>();
  // K and V are checked separately: each may be its own view of a fused projection (or K a rotated copy), so their
  // token and head strides may differ.
  TensorMatcher({T, H, int64_t{kHeadDim}})  //
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(dev_sym)
      .verify(k);
  TensorMatcher({T, H, int64_t{kHeadDim}})  //
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(dev_sym)
      .verify(v);
  TensorMatcher({T})  //
      .with_dtype<IdxT>()
      .with_device(dev_sym)
      .verify(slots);
  TensorMatcher({P, H, int64_t{kPageBytes}})  //
      .with_dtype<uint8_t>()
      .with_device(dev_sym)
      .ensure_alignment(16)
      .verify(kv_cache);
  TensorMatcher({int64_t{kTableSize}})  //
      .with_dtype<int32_t>()
      .with_device(dev_sym)
      .verify(tables);
  const float* k_mean_ptr = nullptr;
  if (k_mean.has_value()) {
    TensorMatcher({H, int64_t{kHeadDim}})  //
        .with_dtype<float>()
        .with_device(dev_sym)
        .verify(k_mean.value());
    k_mean_ptr = static_cast<const float*>(k_mean.value().data_ptr());
  }
  // The lanes read 4 consecutive bf16 values: 8-byte aligned rows.
  for (const auto& x : {k, v}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0 && x.stride(0) % 4 == 0 && x.stride(1) % 4 == 0)
        << "k / v rows must be 8-byte aligned";
  }
  const float ks = static_cast<float>(k_scale), vs = static_cast<float>(v_scale);
  CHECK_HOST(std::isfinite(ks) && ks > 0.f && std::isfinite(vs) && vs > 0.f)
      << "k_scale and v_scale must be positive and finite";
  const int64_t num_tokens = T.unwrap(), num_kv_heads = H.unwrap();
  CHECK_HOST(num_tokens * num_kv_heads < int64_t{INT32_MAX}) << "too many (token, head) items";
  if (num_tokens == 0) return;
  const int64_t items = num_tokens * num_kv_heads;
  LaunchKernel(
      dim3(static_cast<uint32_t>((items + kStoreWarps - 1) / kStoreWarps)), dim3(kStoreWarps * 32), dev_sym.unwrap())(
      device::sm90_nvfp4_pages::store_kernel<IdxT>,
      static_cast<const __nv_bfloat16*>(k.data_ptr()),
      static_cast<const __nv_bfloat16*>(v.data_ptr()),
      k.stride(0),
      k.stride(1),
      v.stride(0),
      v.stride(1),
      static_cast<const IdxT*>(slots.data_ptr()),
      static_cast<uint8_t*>(kv_cache.data_ptr()),
      static_cast<const int32_t*>(tables.data_ptr()),
      k_mean_ptr,
      static_cast<int32_t>(num_tokens),
      static_cast<int32_t>(num_kv_heads),
      ks,
      vs);
}

/// \brief Dequantize K / V of arbitrary slots of the SM90 NVFP4 page layout into bf16 rows.
/// \param kv_cache `[num_pages, num_kv_heads, 9216]` uint8 pages of one layer.
/// \param slots `[tokens]` int32 or int64 slot = page * 64 + offset (all valid).
/// \param tables `[17664]` int32 position tables.
/// \param out_rows `[tokens]` int64 output row of each slot, or an empty tensor for rows 0..tokens-1.
/// \param k_out, v_out `[rows, num_kv_heads, 128]` bf16, contiguous (rows >= every output row).
template <typename IdxT>
void sm90_nvfp4_gather_pages(
    tvm::ffi::TensorView kv_cache,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView tables,
    tvm::ffi::TensorView out_rows,
    tvm::ffi::TensorView k_out,
    tvm::ffi::TensorView v_out,
    double k_scale,
    double v_scale) {
  using namespace host;
  using namespace ::sglang::sm90_nvfp4_pages;
  auto T = SymbolicSize{"tokens"};
  auto H = SymbolicSize{"num_kv_heads"};
  auto P = SymbolicSize{"num_pages"};
  auto dev_sym = SymbolicDevice{};
  dev_sym.set_options<kDLCUDA>();
  TensorMatcher({P, H, int64_t{kPageBytes}})  //
      .with_dtype<uint8_t>()
      .with_device(dev_sym)
      .verify(kv_cache);
  TensorMatcher({T})  //
      .with_dtype<IdxT>()
      .with_device(dev_sym)
      .verify(slots);
  TensorMatcher({int64_t{kTableSize}})  //
      .with_dtype<int32_t>()
      .with_device(dev_sym)
      .verify(tables);
  auto R = SymbolicSize{"rows"};
  TensorMatcher({R, H, int64_t{kHeadDim}})  //
      .with_dtype<bf16_t>()
      .with_device(dev_sym)
      .verify(k_out)
      .verify(v_out);
  const int64_t num_tokens = T.unwrap(), num_kv_heads = H.unwrap();
  CHECK_HOST(num_kv_heads <= 65535) << "num_kv_heads must be at most 65535";
  const int64_t* rows_ptr = nullptr;
  if (out_rows.numel() > 0) {
    TensorMatcher({T})  //
        .with_dtype<int64_t>()
        .with_device(dev_sym)
        .verify(out_rows);
    rows_ptr = static_cast<const int64_t*>(out_rows.data_ptr());
  } else {
    CHECK_HOST(R.unwrap() >= num_tokens) << "k_out / v_out have fewer rows than slots";
  }
  if (num_tokens == 0) return;
  LaunchKernel(
      dim3(static_cast<uint32_t>((num_tokens + kPageSize - 1) / kPageSize), static_cast<uint32_t>(num_kv_heads)),
      dim3(kGatherThreads),
      dev_sym.unwrap())(
      device::sm90_nvfp4_pages::gather_kernel<IdxT>,
      static_cast<const uint8_t*>(kv_cache.data_ptr()),
      static_cast<const IdxT*>(slots.data_ptr()),
      static_cast<const int32_t*>(tables.data_ptr()),
      rows_ptr,
      static_cast<__nv_bfloat16*>(k_out.data_ptr()),
      static_cast<__nv_bfloat16*>(v_out.data_ptr()),
      static_cast<int32_t>(num_tokens),
      static_cast<int32_t>(num_kv_heads),
      static_cast<float>(k_scale),
      static_cast<float>(v_scale));
}

}  // namespace sglang
