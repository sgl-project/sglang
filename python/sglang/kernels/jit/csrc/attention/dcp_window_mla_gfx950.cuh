// DCP sliding-window MLA attention on gfx950: each query row attends to its own
// rank-local window keys, given as indices into a raw FP8 E4M3 [N, 576] KV cache (512
// NoPE + 64 RoPE bytes, scale 1), for 1..16 heads. BF16 MFMA with FP32 accumulation;
// returns the BF16 output and the FP32 base-2 LSE of each (row, head), -inf for a row
// with no valid key, as triton_sparse_mla_fwd(bf16_dot=True) returns them.
//
// One block per query row, four waves: each wave scores the block's 32-key tile against
// all heads over a quarter of the 512 NoPE dims (two waves take the 64 RoPE dims), the
// partial scores meet in LDS, then each wave accumulates P @ V for its 128 output dims.
// Key rows are DMA'd straight into LDS (two stages), V is read transposed with
// ds_read_tr8. An index of -1 (or past the cache) is a masked key.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace dcp_window_mla_gfx950 {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef int intx2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) intx2 lds_intx2;
typedef unsigned uintx2 __attribute__((ext_vector_type(2)));

constexpr int kDv = 512;
constexpr int kPe = 64;
constexpr int kRow = 576;  // 512 fp8 NoPE + 64 fp8 RoPE
constexpr int kRopeOff = 512;
constexpr int kKeys = 32;
constexpr int kWaves = 4;
constexpr int kThreads = 64 * kWaves;
constexpr int kTileBytes = kKeys * kRow;  // 18432 B
constexpr int kRowChunks = kRow / 16;     // 36 16-B chunks per row
constexpr int kRowsPerWave = kKeys / kWaves;
constexpr int kStages = 2;
constexpr int kBufferConfig = 0x00020000;
constexpr int kXcds = 8;

struct Params {
  const __bf16* q_nope;  // [T, H, 512] (strided)
  const __bf16* q_rope;  // [T, H, 64] (strided)
  const uint8_t* kv;     // [N, 576] raw fp8 e4m3
  int64_t kv_rows;
  const int32_t* idx;  // [T, topk] int32 (-1 = masked)
  int topk;
  __bf16* out;  // [T, H, 512] bf16
  float* lse;   // [T, H] fp32 base-2 LSE
  int64_t sqn_t, sqn_h, sqr_t, sqr_h;
  int64_t so_t, so_h;  // out element strides
  int H;
  float qk_scale;  // sm_scale * log2(e)
};

SGL_DEVICE bf16x8 cvt_fp8x8(intx2 v) {
  const bf16x2 a = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[0], 1.0f, false);
  const bf16x2 b = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[0], 1.0f, true);
  const bf16x2 c = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[1], 1.0f, false);
  const bf16x2 d = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[1], 1.0f, true);
  return bf16x8{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

SGL_DEVICE void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
}

SGL_DEVICE floatx4 mfma(bf16x8 a, bf16x8 b, floatx4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0);
}

SGL_DEVICE float xmax32(float x) {
  const uintx2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
SGL_DEVICE float xmax16(float x) {
  const uintx2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
SGL_DEVICE float xsum32(float x) {
  const uintx2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}
SGL_DEVICE float xsum16(float x) {
  const uintx2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}

__global__ __launch_bounds__(kThreads) void dcp_window_mla_kernel(const Params p) {
  __shared__ __attribute__((aligned(16))) uint8_t s_kv[kStages][kTileBytes];
  __shared__ __attribute__((aligned(16))) float s_mask[kStages][kKeys];
  __shared__ floatx4 s_red[kWaves][2][64];

  int t;
  {
    const int T = static_cast<int>(gridDim.x);
    const int q = T / kXcds;
    const int b = static_cast<int>(blockIdx.x);
    t = b < q * kXcds ? (b % kXcds) * q + b / kXcds : b;
  }
  const int tid = threadIdx.x;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int l = tid & 63;
  const int n = l & 15;  // head
  const int g = l >> 4;

  const int32_t* idx_row = p.idx + static_cast<int64_t>(t) * p.topk;
  const int ntiles = (p.topk + kKeys - 1) / kKeys;

  // Load Q_nope (512) and Q_rope (64) into registers.
  const bf16x8 zero8 = {};
  const bool head_ok = n < p.H;
  bf16x8 qn[4];
  bf16x8 qr = zero8;
  const int rks = w & 1;
  const int rnb = w >> 1;
  {
    const __bf16* qp = p.q_nope + t * p.sqn_t + n * p.sqn_h + w * 128 + g * 8;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      qn[ks] = head_ok ? *reinterpret_cast<const bf16x8*>(qp + ks * 32) : zero8;
    if (head_ok) qr = *reinterpret_cast<const bf16x8*>(p.q_rope + t * p.sqr_t + n * p.sqr_h + rks * 32 + g * 8);
  }

  auto load_idx = [&](int j) -> int {
    const int pos = j * kKeys + kRowsPerWave * w + (l & 7);
    const int v = idx_row[min(pos, p.topk - 1)];
    return pos < p.topk ? v : -1;
  };

  const __amdgpu_buffer_rsrc_t rsrc_none =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.kv), 0, 0, kBufferConfig);
  auto issue_kv = [&](int stage, int vidx) {
    if (l < kRowsPerWave) s_mask[stage][kRowsPerWave * w + l] = vidx >= 0 ? 0.0f : -INFINITY;
    if (l < kRowChunks) {
#pragma unroll
      for (int r = 0; r < kRowsPerWave; ++r) {
        const int id = __builtin_amdgcn_readlane(vidx, r);
        auto* dst = (__attribute__((address_space(3))) void*)&s_kv[stage][(kRowsPerWave * w + r) * kRow];
        if (id >= 0 && static_cast<int64_t>(id) < p.kv_rows) {
          const __amdgpu_buffer_rsrc_t rsrc_row = __builtin_amdgcn_make_buffer_rsrc(
              const_cast<uint8_t*>(p.kv + static_cast<int64_t>(id) * kRow), 0, kRow, kBufferConfig);
          __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc_row, dst, 16, l * 16, 0, 0, 0);
        } else {
          __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc_none, dst, 16, l * 16, 0, 0, 0);
        }
      }
    }
  };

  int vq[kStages];
#pragma unroll
  for (int j = 0; j < kStages - 1; ++j)
    if (j < ntiles) issue_kv(j, load_idx(j));
#pragma unroll
  for (int r = 0; r < kStages; ++r)
    vq[r] = (ntiles > 0) ? load_idx(kStages - 1 + r) : -1;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  floatx4 acc[8];
#pragma unroll
  for (int nb = 0; nb < 8; ++nb)
    acc[nb] = floatx4{0, 0, 0, 0};

  const int v_j = n >> 1;
  const int v_key = v_j < 4 ? g * 4 + v_j : 16 + g * 4 + (v_j - 4);
  const int v_off = v_key * kRow + w * 128 + (n & 1) * 8;

  for (int j = 0; j < ntiles; ++j) {
    const int stage = j % kStages;
    asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
    lds_barrier();
    if (j + kStages - 1 < ntiles) issue_kv((j + kStages - 1) % kStages, vq[0]);
#pragma unroll
    for (int r = 0; r + 1 < kStages; ++r)
      vq[r] = vq[r + 1];
    vq[kStages - 1] = load_idx(j + 2 * kStages - 1);

    const uint8_t* kvs = s_kv[stage];

    // QK over 512 FP8 NoPE + 64 FP8 RoPE
    floatx4 c0 = {0, 0, 0, 0}, c1 = {0, 0, 0, 0};
    {
      const uint8_t* r0 = kvs + n * kRow + w * 128 + g * 8;
      const uint8_t* r1 = r0 + 16 * kRow;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        c0 = mfma(cvt_fp8x8(*reinterpret_cast<const intx2*>(r0 + ks * 32)), qn[ks], c0);
        c1 = mfma(cvt_fp8x8(*reinterpret_cast<const intx2*>(r1 + ks * 32)), qn[ks], c1);
      }
    }
    {
      const bf16x8 kr =
          cvt_fp8x8(*reinterpret_cast<const intx2*>(kvs + (rnb * 16 + n) * kRow + kRopeOff + rks * 32 + g * 8));
      if (rnb == 0)
        c0 = mfma(kr, qr, c0);
      else
        c1 = mfma(kr, qr, c1);
    }
    s_red[w][0][l] = c0;
    s_red[w][1][l] = c1;
    lds_barrier();
    floatx4 s0 = s_red[0][0][l], s1 = s_red[0][1][l];
#pragma unroll
    for (int ww = 1; ww < kWaves; ++ww) {
      s0 += s_red[ww][0][l];
      s1 += s_red[ww][1][l];
    }

    const floatx4 mk0 = *reinterpret_cast<const floatx4*>(&s_mask[stage][g * 4]);
    const floatx4 mk1 = *reinterpret_cast<const floatx4*>(&s_mask[stage][16 + g * 4]);
    float sv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sv[i] = fmaf(s0[i], p.qk_scale, mk0[i]);
      sv[4 + i] = fmaf(s1[i], p.qk_scale, mk1[i]);
    }
    float mloc =
        fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
    mloc = xmax16(xmax32(mloc));
    if (__builtin_amdgcn_ballot_w64(mloc > m_i + 8.0f) != 0) {
      const float m_new = fmaxf(m_i, mloc);
      const float alpha = __builtin_amdgcn_exp2f(m_i - (m_new == -INFINITY ? 0.0f : m_new));
      l_i *= alpha;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        acc[nb] *= alpha;
      m_i = m_new;
    }
    const float m_use = m_i == -INFINITY ? 0.0f : m_i;
    float psum = 0.0f;
    bf16x8 pb;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p0 = __builtin_amdgcn_exp2f(sv[i] - m_use);
      const float p1 = __builtin_amdgcn_exp2f(sv[4 + i] - m_use);
      psum += p0 + p1;
      pb[i] = static_cast<__bf16>(p0);
      pb[4 + i] = static_cast<__bf16>(p1);
    }
    l_i += psum;

    // PV over 128 output dims for wave w
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const intx2 v = __builtin_amdgcn_ds_read_tr8_b64_v2i32((lds_intx2*)(kvs + v_off + nb * 16));
      acc[nb] = mfma(cvt_fp8x8(v), pb, acc[nb]);
    }
  }

  const float l_tot = xsum16(xsum32(l_i));
  if (!head_ok) return;
  const float inv = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
  __bf16* op = p.out + static_cast<int64_t>(t) * p.so_t + static_cast<int64_t>(n) * p.so_h + w * 128 + g * 4;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    typedef __bf16 bf16x4 __attribute__((ext_vector_type(4)));
    const bf16x4 o = {
        static_cast<__bf16>(acc[nb][0] * inv),
        static_cast<__bf16>(acc[nb][1] * inv),
        static_cast<__bf16>(acc[nb][2] * inv),
        static_cast<__bf16>(acc[nb][3] * inv)};
    *reinterpret_cast<bf16x4*>(op + nb * 16) = o;
  }
  if (w == 0 && g == 0) p.lse[static_cast<int64_t>(t) * p.H + n] = l_tot > 0.0f ? (m_i + log2f(l_tot)) : -INFINITY;
}

}  // namespace dcp_window_mla_gfx950

struct DcpWindowMlaGfx950Kernel {
  static void
  run(const tvm::ffi::TensorView q_nope,     // [T, H, 512] bf16
      const tvm::ffi::TensorView q_rope,     // [T, H, 64] bf16
      const tvm::ffi::TensorView kv_buffer,  // [N, 576] uint8 (raw fp8 e4m3)
      const tvm::ffi::TensorView indices,    // [T, K] int32 (-1 = masked)
      const tvm::ffi::TensorView out,        // [T, H, 512] bf16
      const tvm::ffi::TensorView lse,        // [T, H] fp32 base-2 LSE
      const double sm_scale) {
    using namespace host;
    namespace k = dcp_window_mla_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(is_type<bf16_t>(q_nope.dtype()) && is_type<bf16_t>(q_rope.dtype()), "bf16 q");
    RuntimeCheck(q_nope.size(2) == k::kDv && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(
        q_rope.size(0) == T && q_rope.size(1) == H && q_rope.size(2) == k::kPe && q_rope.stride(2) == 1,
        "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q alignment");
    RuntimeCheck(
        is_type<uint8_t>(kv_buffer.dtype()) && kv_buffer.size(-1) == k::kRow && kv_buffer.stride(0) == k::kRow,
        "kv_buffer uint8 [N, 576]");
    RuntimeCheck(
        is_type<int32_t>(indices.dtype()) && indices.size(0) == T && indices.size(1) >= 1 && indices.stride(1) == 1 &&
            indices.stride(0) == indices.size(1),
        "indices dense int32 [T, K]");
    RuntimeCheck(
        is_type<bf16_t>(out.dtype()) && out.size(0) == T && out.size(1) == H && out.stride(1) == k::kDv &&
            out.stride(0) == H * k::kDv,
        "out dense bf16 [T, H, 512]");
    RuntimeCheck(
        is_type<float>(lse.dtype()) && lse.size(0) == T && lse.size(1) == H && lse.stride(0) == H,
        "lse dense fp32 [T, H]");
    if (T == 0) return;

    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv_buffer.data_ptr());
    p.kv_rows = kv_buffer.size(0);
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.topk = static_cast<int>(indices.size(1));
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.so_t = out.stride(0);
    p.so_h = out.stride(1);
    p.H = static_cast<int>(H);
    p.qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    LaunchKernel(static_cast<uint32_t>(T), k::kThreads, q_nope.device())(k::dcp_window_mla_kernel, p);
  }
};

}  // namespace sglang
