// DFlash2 MLA draft verify & DCP sliding-window attention on gfx950 for raw FP8 E4M3
// KV rows (576 B: 512 fp8 NoPE + 64 fp8 RoPE, scalar k_scale / v_scale), H <= 16 heads,
// BF16 MFMA with FP32 accumulation.
//
// Two entry points sharing the same single-KV-load LDS-DMA / ds_read_tr8 core:
// 1. run_draft_verify: DCP=1 sliding-window prefix (FP8 KV via kv_indptr/kv_indices) +
//    in-kernel BF16 draft-draft causal/non-causal extend (l_ext <= 16) + cooperative
//    single-launch split-KV combine.
// 2. run_dcp_window: DCP>1 rank-local sparse sliding-window (FP8 KV via indices [T, K])
//    returning BF16 output + FP32 base-2 LSE (matching triton_sparse_mla_fwd natural_lse=False).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace draft_verify_mla_gfx950 {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef int intx2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) intx2 lds_intx2;
typedef unsigned uintx2 __attribute__((ext_vector_type(2)));

constexpr int kDv = 512;
constexpr int kPe = 64;
constexpr int kRow = 576;       // 512 fp8 NoPE + 64 fp8 RoPE
constexpr int kRopeOff = 512;
constexpr int kKeys = 32;
constexpr int kWaves = 4;
constexpr int kThreads = 64 * kWaves;
constexpr int kTileBytes = kKeys * kRow;   // 18432 B
constexpr int kRowChunks = kRow / 16;      // 36 16-B chunks per row
constexpr int kRowsPerWave = kKeys / kWaves;
constexpr int kStages = 2;
constexpr int kBufferConfig = 0x00020000;
constexpr int kXcds = 8;
constexpr int kMaxExtend = 16;

struct Params {
  const __bf16* q_nope;
  const __bf16* q_rope;
  const uint8_t* kv;       // [N, 576] raw fp8 e4m3
  int64_t kv_rows;
  // Indptr mode (run_draft_verify):
  const int32_t* qo_indptr;
  const int32_t* kv_indptr;
  const int32_t* kv_indices;
  const __bf16* k_extend;      // [T, 576] bf16 contiguous (or [T, skn_t] NoPE when k_ext_rope != nullptr)
  const __bf16* k_ext_rope;    // [T, skr_t] bf16 RoPE when split (nullptr = packed k_extend)
  const __bf16* v_extend;      // [T, 512] bf16 contiguous (or [T, skn_t] when split)
  int64_t skn_t, skr_t;
  int bs;
  int window;              // <=0 means full prefix
  int is_causal;
  // Sparse index mode (run_dcp_window):
  const int32_t* idx;      // [T, topk] int32 (-1 = masked)
  int topk;
  // Output:
  __bf16* out;             // [T, H, 512] bf16
  float* lse;              // [T, H] fp32 base-2 LSE (for run_dcp_window)
  int64_t sqn_t, sqn_h, sqr_t, sqr_h;
  int64_t so_t, so_h;      // out element strides
  int H;
  float qk_scale;          // sm_scale * k_scale * log2(e)
  float ext_qk_scale;      // sm_scale * log2(e) (for BF16 extend)
  float v_scale;
  int store_lse;           // store base-2 LSE (-inf if no valid key)
  // Split-KV scratch:
  float* part_acc;         // [T, splits, H, 512]
  float* part_m;           // [T, splits, H]
  float* part_l;           // [T, splits, H]
  int32_t* barrier;        // [T, 32] zero-in/zero-out (arr, dep)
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

template <bool kUseIndptr, bool kSplit, bool kFusedCombine>
__global__ __launch_bounds__(kThreads) void draft_verify_mla_kernel(const Params p) {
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
  const int splits = kSplit ? static_cast<int>(gridDim.y) : 1;
  const int s_id = kSplit ? static_cast<int>(blockIdx.y) : 0;

  // Locate request bounds for indptr mode, or sparse row for DCP window mode.
  int q_start = 0, l_ext = 0, q_off = 0;
  int kv_start = 0, eff_len = 0, min_valid_pos = 0;
  int ntiles_total = 0;
  const int32_t* idx_row = nullptr;
  if constexpr (kUseIndptr) {
    int req = p.bs - 1;
    for (int b = 0; b < p.bs; ++b) {
      if (t < p.qo_indptr[b + 1]) {
        req = b;
        break;
      }
    }
    q_start = p.qo_indptr[req];
    l_ext = p.qo_indptr[req + 1] - q_start;
    q_off = t - q_start;
    const int raw_start = p.kv_indptr[req];
    const int raw_len = p.kv_indptr[req + 1] - raw_start;
    const int skip = (p.window > 0 && raw_len > p.window) ? (raw_len - p.window) : 0;
    kv_start = raw_start + skip;
    eff_len = raw_len - skip;
    min_valid_pos = (p.window > 0) ? max(0, eff_len + q_off - p.window) : 0;
    ntiles_total = (eff_len + kKeys - 1) / kKeys;
  } else {
    idx_row = p.idx + static_cast<int64_t>(t) * p.topk;
    ntiles_total = (p.topk + kKeys - 1) / kKeys;
  }

  int j0 = 0;
  int ntiles = ntiles_total;
  if constexpr (kSplit) {
    const int tps = (ntiles_total + splits - 1) / splits;
    j0 = s_id * tps;
    ntiles = max(0, min(ntiles_total - j0, tps));
  }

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
    const int pos = (j0 + j) * kKeys + kRowsPerWave * w + (l & 7);
    if constexpr (kUseIndptr) {
      if (eff_len <= 0) return -1;
      const int clamped = min(pos, eff_len - 1);
      const int v = p.kv_indices[kv_start + clamped];
      return (pos >= min_valid_pos && pos < eff_len) ? v : -1;
    } else {
      const int v = idx_row[min(pos, p.topk - 1)];
      return pos < p.topk ? v : -1;
    }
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
      const bf16x8 kr = cvt_fp8x8(
          *reinterpret_cast<const intx2*>(kvs + (rnb * 16 + n) * kRow + kRopeOff + rks * 32 + g * 8));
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

  // Apply scalar FP8 V scale to prefix accumulator before merging unscaled BF16 extend.
  if constexpr (kUseIndptr) {
    if (p.v_scale != 1.0f) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        acc[nb] *= p.v_scale;
    }
    // Split 0 incorporates the <= 16 BF16 draft-draft extend keys in-register.
    if (s_id == 0 && l_ext > 0) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      lds_barrier();
      // Reuse s_kv[0] as __bf16 s_ke[16][576] (18432 B) and s_kv[1] as __bf16 s_ve[16][512] (16384 B).
      __bf16* s_ke = reinterpret_cast<__bf16*>(s_kv[0]);
      __bf16* s_ve = reinterpret_cast<__bf16*>(s_kv[1]);
      // Cooperative load of k_extend (l_ext * 576 bf16) and v_extend (l_ext * 512 bf16) via bf16x8 (16B).
      const int ke_vecs = kMaxExtend * (kRow / 8);  // 16 * 72 = 1152
      const int ve_vecs = kMaxExtend * (kDv / 8);   // 16 * 64 = 1024
      bf16x8* ke_dst = reinterpret_cast<bf16x8*>(s_ke);
      bf16x8* ve_dst = reinterpret_cast<bf16x8*>(s_ve);
      if (p.k_ext_rope == nullptr) {
        const int live_ke_vecs = l_ext * (kRow / 8);
        const int live_ve_vecs = l_ext * (kDv / 8);
        const bf16x8* ke_src = reinterpret_cast<const bf16x8*>(p.k_extend + static_cast<int64_t>(q_start) * kRow);
        const bf16x8* ve_src = reinterpret_cast<const bf16x8*>(p.v_extend + static_cast<int64_t>(q_start) * kDv);
        for (int idx = tid; idx < ke_vecs; idx += kThreads)
          ke_dst[idx] = idx < live_ke_vecs ? ke_src[idx] : zero8;
        for (int idx = tid; idx < ve_vecs; idx += kThreads)
          ve_dst[idx] = idx < live_ve_vecs ? ve_src[idx] : zero8;
      } else {
        // Split mode: k_extend = k_nope [T, skn_t], k_ext_rope = k_pe [T, skr_t], v_extend = k_nope.
        for (int idx = tid; idx < ke_vecs; idx += kThreads) {
          const int r = idx / 72;
          const int c = idx - r * 72;
          if (r < l_ext) {
            if (c < 64) {
              const bf16x8 v = *reinterpret_cast<const bf16x8*>(
                  p.k_extend + static_cast<int64_t>(q_start + r) * p.skn_t + c * 8);
              ke_dst[idx] = v;
              ve_dst[r * 64 + c] = v;
            } else {
              ke_dst[idx] = *reinterpret_cast<const bf16x8*>(
                  p.k_ext_rope + static_cast<int64_t>(q_start + r) * p.skr_t + (c - 64) * 8);
            }
          } else {
            ke_dst[idx] = zero8;
            if (c < 64) ve_dst[r * 64 + c] = zero8;
          }
        }
      }
      __syncthreads();

      // QK over <= 16 extend keys (waves 0..3 cover 512 NoPE, waves 0..1 cover 64 RoPE).
      floatx4 c0 = {0, 0, 0, 0};
      {
        const __bf16* ke_row = s_ke + n * kRow + w * 128 + g * 8;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          c0 = mfma(*reinterpret_cast<const bf16x8*>(ke_row + ks * 32), qn[ks], c0);
      }
      if (rnb == 0) {
        const __bf16* kr_row = s_ke + n * kRow + kRopeOff + rks * 32 + g * 8;
        c0 = mfma(*reinterpret_cast<const bf16x8*>(kr_row), qr, c0);
      }
      s_red[w][0][l] = c0;
      lds_barrier();
      floatx4 s0 = s_red[0][0][l];
#pragma unroll
      for (int ww = 1; ww < kWaves; ++ww)
        s0 += s_red[ww][0][l];

      float sv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int k = g * 4 + i;
        const bool vis = (k < l_ext) && (!p.is_causal || k <= q_off);
        sv[i] = vis ? (s0[i] * p.ext_qk_scale) : -INFINITY;
      }
      float mloc = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
      mloc = xmax16(xmax32(mloc));
      if (mloc > m_i) {
        const float alpha = (m_i == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_i - mloc);
        l_i *= alpha;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb)
          acc[nb] *= alpha;
        m_i = mloc;
      }
      const float m_use = (m_i == -INFINITY) ? 0.0f : m_i;
      float psum = 0.0f;
      bf16x8 pb = zero8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float p0 = __builtin_amdgcn_exp2f(sv[i] - m_use);
        psum += p0;
        pb[i] = static_cast<__bf16>(p0);
      }
      l_i += psum;

      // PV over <= 16 BF16 extend V rows: A lane (g, n) holds dim w*128 + nb*16 + n, keys 4*g..4*g+3.
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        bf16x8 vv = zero8;
        const int d_col = w * 128 + nb * 16 + n;
        vv[0] = s_ve[(g * 4 + 0) * kDv + d_col];
        vv[1] = s_ve[(g * 4 + 1) * kDv + d_col];
        vv[2] = s_ve[(g * 4 + 2) * kDv + d_col];
        vv[3] = s_ve[(g * 4 + 3) * kDv + d_col];
        acc[nb] = mfma(vv, pb, acc[nb]);
      }
    }
  }

  const float l_tot = xsum16(xsum32(l_i));

  if constexpr (kSplit) {
    if (head_ok) {
      const int64_t ps = (static_cast<int64_t>(t) * splits + s_id) * p.H + n;
      float* ap = p.part_acc + ps * kDv + w * 128 + g * 4;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        *reinterpret_cast<floatx4*>(ap + nb * 16) = acc[nb];
      if (w == 0 && g == 0) {
        p.part_m[ps] = m_i;
        p.part_l[ps] = l_tot;
      }
    }
    if constexpr (!kFusedCombine) return;
    int32_t* arr = p.barrier + static_cast<int64_t>(t) * 32;
    int32_t* dep = arr + 1;
    __syncthreads();
    if (tid == 0) {
      __hip_atomic_fetch_add(arr, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      while (__hip_atomic_load(arr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != splits) {
      }
    }
    __syncthreads();
    const int d = tid * 2;
    for (int h = s_id; h < p.H; h += splits) {
      const int64_t base = static_cast<int64_t>(t) * splits * p.H + h;
      float m = -INFINITY;
      for (int s = 0; s < splits; ++s) {
        const float ms = __hip_atomic_load(p.part_m + base + s * p.H, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        m = fmaxf(m, ms);
      }
      const float m_use = m == -INFINITY ? 0.0f : m;
      float l_acc = 0.0f;
      float o0 = 0.0f, o1 = 0.0f;
      for (int s = 0; s < splits; ++s) {
        const int64_t ps = base + s * p.H;
        const float ms = __hip_atomic_load(p.part_m + ps, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float ls = __hip_atomic_load(p.part_l + ps, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float scale = __builtin_amdgcn_exp2f(ms - m_use);
        l_acc += ls * scale;
        const uint64_t raw = __hip_atomic_load(
            reinterpret_cast<const uint64_t*>(p.part_acc + ps * kDv + d),
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT);
        const float v0 = __uint_as_float(static_cast<uint32_t>(raw));
        const float v1 = __uint_as_float(static_cast<uint32_t>(raw >> 32));
        o0 = fmaf(v0, scale, o0);
        o1 = fmaf(v1, scale, o1);
      }
      const float inv = l_acc > 0.0f ? 1.0f / l_acc : 0.0f;
      const bf16x2 r = {static_cast<__bf16>(o0 * inv), static_cast<__bf16>(o1 * inv)};
      *reinterpret_cast<bf16x2*>(p.out + static_cast<int64_t>(t) * p.so_t + static_cast<int64_t>(h) * p.so_h + d) = r;
      if (p.store_lse && tid == 0) {
        p.lse[static_cast<int64_t>(t) * p.H + h] = l_acc > 0.0f ? (m + log2f(l_acc)) : -INFINITY;
      }
    }
    __syncthreads();
    if (tid == 0) {
      if (__hip_atomic_fetch_add(dep, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == splits - 1) {
        __hip_atomic_store(arr, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(dep, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    return;
  }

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
  if (p.store_lse && w == 0 && g == 0)
    p.lse[static_cast<int64_t>(t) * p.H + n] = l_tot > 0.0f ? (m_i + log2f(l_tot)) : -INFINITY;
}

__global__ __launch_bounds__(128) void draft_verify_mla_combine_kernel(const Params p, int splits) {
  const int t = blockIdx.x / p.H;
  const int h = blockIdx.x - t * p.H;
  const int d = threadIdx.x * 4;
  const int64_t base = static_cast<int64_t>(t) * splits * p.H + h;
  float m = -INFINITY;
  for (int s = 0; s < splits; ++s)
    m = fmaxf(m, p.part_m[base + s * p.H]);
  const float m_use = m == -INFINITY ? 0.0f : m;
  float l = 0.0f;
  floatx4 o = {0, 0, 0, 0};
  for (int s = 0; s < splits; ++s) {
    const int64_t ps = base + s * p.H;
    const float scale = __builtin_amdgcn_exp2f(p.part_m[ps] - m_use);
    l += p.part_l[ps] * scale;
    o += *reinterpret_cast<const floatx4*>(p.part_acc + ps * kDv + d) * scale;
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  typedef __bf16 bf16x4 __attribute__((ext_vector_type(4)));
  const bf16x4 r = {
      static_cast<__bf16>(o[0] * inv),
      static_cast<__bf16>(o[1] * inv),
      static_cast<__bf16>(o[2] * inv),
      static_cast<__bf16>(o[3] * inv)};
  *reinterpret_cast<bf16x4*>(p.out + static_cast<int64_t>(t) * p.so_t + static_cast<int64_t>(h) * p.so_h + d) = r;
  if (p.store_lse && threadIdx.x == 0)
    p.lse[static_cast<int64_t>(t) * p.H + h] = l > 0.0f ? (m + log2f(l)) : -INFINITY;
}

template <bool kUseIndptr>
inline bool resident_ok(int dev_id, int64_t total_blocks) {
  int ncu = 0, bpsm = 0;
  if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev_id) != hipSuccess || ncu <= 0)
    return false;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &bpsm, reinterpret_cast<const void*>(draft_verify_mla_kernel<kUseIndptr, true, true>), kThreads, 0) !=
          hipSuccess ||
      bpsm <= 0)
    return false;
  return total_blocks <= static_cast<int64_t>(ncu) * static_cast<int64_t>(bpsm);
}

}  // namespace draft_verify_mla_gfx950

struct DraftVerifyMlaGfx950Kernel {
  static void run_draft_verify(
      const tvm::ffi::TensorView q_extend,    // [T, H, 576] bf16
      const tvm::ffi::TensorView k_extend,    // [T, 576] bf16 contiguous
      const tvm::ffi::TensorView v_extend,    // [T, 512] bf16 contiguous
      const tvm::ffi::TensorView kv_buffer,   // [N, 576] uint8 (raw fp8 e4m3)
      const tvm::ffi::TensorView qo_indptr,   // [bs + 1] int32
      const tvm::ffi::TensorView kv_indptr,   // [bs + 1] int32
      const tvm::ffi::TensorView kv_indices,  // [total_kv] int32
      const tvm::ffi::TensorView out,         // [T, H, 512] bf16
      const tvm::ffi::TensorView part_acc,
      const tvm::ffi::TensorView part_ml,
      const tvm::ffi::TensorView barrier,
      const double sm_scale,
      const double k_scale,
      const double v_scale,
      const int64_t window,
      const int64_t is_causal,
      const int64_t splits) {
    using namespace host;
    namespace k = draft_verify_mla_gfx950;
    const int64_t T = q_extend.size(0);
    const int64_t H = q_extend.size(1);
    const int64_t bs = qo_indptr.size(0) - 1;
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_extend.size(2) == k::kRow && q_extend.stride(2) == 1, "q_extend [T, H, 576]");
    RuntimeCheck(q_extend.stride(0) % 8 == 0 && q_extend.stride(1) % 8 == 0, "q alignment");
    RuntimeCheck(k_extend.size(0) == T && k_extend.size(1) == k::kRow && k_extend.is_contiguous(), "k_extend");
    RuntimeCheck(v_extend.size(0) == T && v_extend.size(1) == k::kDv && v_extend.is_contiguous(), "v_extend");
    RuntimeCheck(kv_buffer.size(-1) == k::kRow && kv_buffer.stride(0) == k::kRow, "kv_buffer [N, 576]");
    RuntimeCheck(out.size(0) == T && out.size(1) == H && out.size(2) == k::kDv && out.stride(2) == 1, "out");
    RuntimeCheck(out.stride(0) % 4 == 0 && out.stride(1) % 4 == 0, "out alignment");
    RuntimeCheck(splits >= 1, "splits >= 1");
    if (T == 0 || bs <= 0) return;

    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_extend.data_ptr());
    p.q_rope = p.q_nope + k::kRopeOff;
    p.kv = static_cast<const uint8_t*>(kv_buffer.data_ptr());
    p.kv_rows = kv_buffer.size(0);
    p.qo_indptr = static_cast<const int32_t*>(qo_indptr.data_ptr());
    p.kv_indptr = static_cast<const int32_t*>(kv_indptr.data_ptr());
    p.kv_indices = static_cast<const int32_t*>(kv_indices.data_ptr());
    p.k_extend = static_cast<const __bf16*>(k_extend.data_ptr());
    p.k_ext_rope = nullptr;
    p.v_extend = static_cast<const __bf16*>(v_extend.data_ptr());
    p.skn_t = k::kRow;
    p.skr_t = k::kPe;
    p.bs = static_cast<int>(bs);
    p.window = static_cast<int>(window);
    p.is_causal = static_cast<int>(is_causal);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = nullptr;
    p.sqn_t = q_extend.stride(0);
    p.sqn_h = q_extend.stride(1);
    p.sqr_t = q_extend.stride(0);
    p.sqr_h = q_extend.stride(1);
    p.so_t = out.stride(0);
    p.so_h = out.stride(1);
    p.H = static_cast<int>(H);
    p.qk_scale = static_cast<float>(sm_scale * k_scale * 1.4426950408889634);
    p.ext_qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.v_scale = static_cast<float>(v_scale);
    p.store_lse = 0;

    const DLDevice dev = q_extend.device();
    if (splits == 1) {
      LaunchKernel(static_cast<uint32_t>(T), k::kThreads, dev)(k::draft_verify_mla_kernel<true, false, false>, p);
      return;
    }
    RuntimeCheck(part_acc.numel() >= T * splits * H * k::kDv && part_ml.numel() >= 2 * T * splits * H, "workspace");
    RuntimeCheck(barrier.numel() >= T * 32, "barrier");
    p.part_acc = static_cast<float*>(part_acc.data_ptr());
    p.part_m = static_cast<float*>(part_ml.data_ptr());
    p.part_l = p.part_m + T * splits * H;
    p.barrier = static_cast<int32_t*>(barrier.data_ptr());
    if (k::resident_ok<true>(dev.device_id, T * splits)) {
      LaunchKernel(dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)), k::kThreads, dev)(
          k::draft_verify_mla_kernel<true, true, true>, p);
    } else {
      LaunchKernel(dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)), k::kThreads, dev)(
          k::draft_verify_mla_kernel<true, true, false>, p);
      LaunchKernel(static_cast<uint32_t>(T * H), 128, dev)(
          k::draft_verify_mla_combine_kernel, p, static_cast<int>(splits));
    }
  }

  static void run_draft_verify_split(
      const tvm::ffi::TensorView q_nope,      // [T, H, 512] bf16
      const tvm::ffi::TensorView q_rope,      // [T, H, 64] bf16
      const tvm::ffi::TensorView k_nope,      // [T, 512] bf16 (also v_extend)
      const tvm::ffi::TensorView k_rope,      // [T, 64] bf16
      const tvm::ffi::TensorView kv_buffer,   // [N, 576] uint8 (raw fp8 e4m3)
      const tvm::ffi::TensorView qo_indptr,   // [bs + 1] int32
      const tvm::ffi::TensorView kv_indptr,   // [bs + 1] int32
      const tvm::ffi::TensorView kv_indices,  // [total_kv] int32
      const tvm::ffi::TensorView out,         // [T, H, 512] bf16
      const tvm::ffi::TensorView part_acc,
      const tvm::ffi::TensorView part_ml,
      const tvm::ffi::TensorView barrier,
      const double sm_scale,
      const double k_scale,
      const double v_scale,
      const int64_t window,
      const int64_t is_causal,
      const int64_t splits) {
    using namespace host;
    namespace k = draft_verify_mla_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    const int64_t bs = qo_indptr.size(0) - 1;
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == k::kDv && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(0) == T && q_rope.size(1) == H && q_rope.size(2) == k::kPe && q_rope.stride(2) == 1, "q_rope");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 &&
            q_rope.stride(0) % 8 == 0 && q_rope.stride(1) % 8 == 0,
        "q alignment");
    RuntimeCheck(k_nope.size(0) == T && k_nope.size(1) == k::kDv && k_nope.stride(1) == 1 && k_nope.stride(0) % 8 == 0, "k_nope");
    RuntimeCheck(k_rope.size(0) == T && k_rope.size(1) == k::kPe && k_rope.stride(1) == 1 && k_rope.stride(0) % 8 == 0, "k_rope");
    RuntimeCheck(kv_buffer.size(-1) == k::kRow && kv_buffer.stride(0) == k::kRow, "kv_buffer [N, 576]");
    RuntimeCheck(out.size(0) == T && out.size(1) == H && out.size(2) == k::kDv && out.stride(2) == 1, "out");
    RuntimeCheck(out.stride(0) % 4 == 0 && out.stride(1) % 4 == 0, "out alignment");
    RuntimeCheck(splits >= 1, "splits >= 1");
    if (T == 0 || bs <= 0) return;

    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv_buffer.data_ptr());
    p.kv_rows = kv_buffer.size(0);
    p.qo_indptr = static_cast<const int32_t*>(qo_indptr.data_ptr());
    p.kv_indptr = static_cast<const int32_t*>(kv_indptr.data_ptr());
    p.kv_indices = static_cast<const int32_t*>(kv_indices.data_ptr());
    p.k_extend = static_cast<const __bf16*>(k_nope.data_ptr());
    p.k_ext_rope = static_cast<const __bf16*>(k_rope.data_ptr());
    p.v_extend = static_cast<const __bf16*>(k_nope.data_ptr());
    p.skn_t = k_nope.stride(0);
    p.skr_t = k_rope.stride(0);
    p.bs = static_cast<int>(bs);
    p.window = static_cast<int>(window);
    p.is_causal = static_cast<int>(is_causal);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = nullptr;
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.so_t = out.stride(0);
    p.so_h = out.stride(1);
    p.H = static_cast<int>(H);
    p.qk_scale = static_cast<float>(sm_scale * k_scale * 1.4426950408889634);
    p.ext_qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.v_scale = static_cast<float>(v_scale);
    p.store_lse = 0;

    const DLDevice dev = q_nope.device();
    if (splits == 1) {
      LaunchKernel(static_cast<uint32_t>(T), k::kThreads, dev)(k::draft_verify_mla_kernel<true, false, false>, p);
      return;
    }
    RuntimeCheck(part_acc.numel() >= T * splits * H * k::kDv && part_ml.numel() >= 2 * T * splits * H, "workspace");
    RuntimeCheck(barrier.numel() >= T * 32, "barrier");
    p.part_acc = static_cast<float*>(part_acc.data_ptr());
    p.part_m = static_cast<float*>(part_ml.data_ptr());
    p.part_l = p.part_m + T * splits * H;
    p.barrier = static_cast<int32_t*>(barrier.data_ptr());
    if (k::resident_ok<true>(dev.device_id, T * splits)) {
      LaunchKernel(dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)), k::kThreads, dev)(
          k::draft_verify_mla_kernel<true, true, true>, p);
    } else {
      LaunchKernel(dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)), k::kThreads, dev)(
          k::draft_verify_mla_kernel<true, true, false>, p);
      LaunchKernel(static_cast<uint32_t>(T * H), 128, dev)(
          k::draft_verify_mla_combine_kernel, p, static_cast<int>(splits));
    }
  }

  static void run_dcp_window(
      const tvm::ffi::TensorView q_nope,     // [T, H, 512] bf16
      const tvm::ffi::TensorView q_rope,     // [T, H, 64] bf16
      const tvm::ffi::TensorView kv_buffer,  // [N, 576] uint8 (raw fp8 e4m3)
      const tvm::ffi::TensorView indices,    // [T, K] int32 (-1 = masked)
      const tvm::ffi::TensorView out,        // [T, H, 512] bf16
      const tvm::ffi::TensorView lse,        // [T, H] fp32 base-2 LSE
      const tvm::ffi::TensorView part_acc,
      const tvm::ffi::TensorView part_ml,
      const tvm::ffi::TensorView barrier,
      const double sm_scale,
      const int64_t splits) {
    using namespace host;
    namespace k = draft_verify_mla_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == k::kDv && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(2) == k::kPe && q_rope.stride(2) == 1, "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q alignment");
    RuntimeCheck(kv_buffer.size(-1) == k::kRow && kv_buffer.stride(0) == k::kRow, "kv_buffer [N, 576]");
    RuntimeCheck(indices.size(0) == T && indices.stride(1) == 1 && indices.stride(0) == indices.size(1), "indices");
    RuntimeCheck(indices.size(1) >= 1, "topk >= 1");
    RuntimeCheck(out.stride(1) == k::kDv && out.stride(0) == H * k::kDv && lse.stride(0) == H, "out / lse dense");
    RuntimeCheck(splits >= 1, "splits >= 1");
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
    p.ext_qk_scale = p.qk_scale;
    p.v_scale = 1.0f;
    p.store_lse = 1;

    const DLDevice dev = q_nope.device();
    if (splits == 1) {
      LaunchKernel(static_cast<uint32_t>(T), k::kThreads, dev)(k::draft_verify_mla_kernel<false, false, false>, p);
      return;
    }
    RuntimeCheck(part_acc.numel() >= T * splits * H * k::kDv && part_ml.numel() >= 2 * T * splits * H, "workspace");
    RuntimeCheck(barrier.numel() >= T * 32, "barrier");
    p.part_acc = static_cast<float*>(part_acc.data_ptr());
    p.part_m = static_cast<float*>(part_ml.data_ptr());
    p.part_l = p.part_m + T * splits * H;
    p.barrier = static_cast<int32_t*>(barrier.data_ptr());
    if (k::resident_ok<false>(dev.device_id, T * splits)) {
      LaunchKernel(dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)), k::kThreads, dev)(
          k::draft_verify_mla_kernel<false, true, true>, p);
    } else {
      LaunchKernel(dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)), k::kThreads, dev)(
          k::draft_verify_mla_kernel<false, true, false>, p);
      LaunchKernel(static_cast<uint32_t>(T * H), 128, dev)(
          k::draft_verify_mla_combine_kernel, p, static_cast<int>(splits));
    }
  }
};

}  // namespace sglang
