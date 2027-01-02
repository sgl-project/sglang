#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "vec_pack.h"
#include "workspace.h"

// [NB]: CPU Mamba2 SSD Kernels (Prefill Chunked Scan & Decode Selective State Update)
//
//  * Prefill (`mamba_chunk_scan_combined[_varlen]_cpu`):
//    - Accepts strided [Bs, T, H, P] / [Bs, T, G, N] inputs directly (zero .contiguous()
//      copies for fused-projection torch.split views) and reads dt in bf16/fp16/fp32.
//    - Uses a single cpu::Workspace (M-invariant per-thread scratch reserved first,
//      M-dependent buffers second).
//    - Fused single-pass path (when R == 0 and S * H saturates cores): parallelizes over
//      [S, G, HB] and streams chunks with L2-resident running_state [N, P], fusing
//      FP32->VNNI2 state packing with running_state *= exp(cum_last) and updating
//      running_state += B^T @ xw in-place via AMX brgemm (add_C=true), eliminating
//      the global [NCt, H, N, P] states buffer and 2 OpenMP barriers.
//    - 3-stage fallback (when R > 0 or S * H is small): materializes chunk states in
//      cpu::Workspace and extracts requested intermediate/track states in O(1) chunk.
//  * Decode (`selective_state_update_cpu`):
//    - Accepts strided x, dt, B, C, z, out and int32/int64 state_batch_indices directly.
//    - Fast path for T == 1 && A_tied: hoists B/C FP32 conversion and broadcast dt/decay
//      out of the dim loop, updates FP32 state in-place (zero scratch copy), and processes
//      32 elements per iteration (2x FP32 vectors with dual accumulators).

namespace {

using fVec = at::vec::Vectorized<float>;

// pack [K, N] rows (leading dim ld_src) to vnni [Kp/2, N, 2], zero padding K to Kp
template <typename scalar_t>
inline void pack_rows_vnni(scalar_t* dst, const scalar_t* src, int64_t K, int64_t Kp, int64_t N, int64_t ld_src) {
  pack_vnni2<scalar_t>(dst, src, K, N, ld_src, N);
  const int64_t packed_pairs = div_up(K, int64_t(2));
  if (packed_pairs < Kp / 2) {
    std::fill(dst + packed_pairs * N * 2, dst + (Kp / 2) * N * 2, scalar_t(0));
  }
}

// scale [K, N] rows by scales[k] into contiguous tmp [K, N], then pack to vnni via vec_pack.h
template <typename scalar_t>
inline void scale_rows_to_buf(
    scalar_t* __restrict__ dst,
    const scalar_t* __restrict__ src,
    const float* __restrict__ scales,
    int64_t K,
    int64_t N,
    int64_t ld_src) {
  constexpr int64_t kVecSize = at::vec::Vectorized<scalar_t>::size();
  for (int64_t k = 0; k < K; ++k) {
    const float s = scales[k];
    const fVec vs(s);
    const scalar_t* __restrict__ r = src + k * ld_src;
    scalar_t* __restrict__ o = dst + k * N;
    int64_t n = 0;
#pragma GCC unroll 4
    for (; n <= N - kVecSize; n += kVecSize) {
      auto [v0, v1] = load_float_vec2(r + n);
      store_float_vec2(o + n, v0 * vs, v1 * vs);
    }
    for (; n < N; ++n) {
      o[n] = static_cast<scalar_t>(static_cast<float>(r[n]) * s);
    }
  }
}

// convert fp32 state [size] to scalar_t tmp [size], optionally scaling src in-place by decay_scale
template <typename scalar_t, bool scale_src_inplace>
inline void convert_state_to_buf(scalar_t* __restrict__ dst, float* __restrict__ src, float decay_scale, int64_t size) {
  if constexpr (!scale_src_inplace) {
    copy_stub<scalar_t>(dst, src, size);
  } else {
    constexpr int64_t kVecSize = at::vec::Vectorized<scalar_t>::size();
    const fVec vscale(decay_scale);
    int64_t i = 0;
#pragma GCC unroll 4
    for (; i <= size - kVecSize; i += kVecSize) {
      fVec v0 = fVec::loadu(src + i);
      fVec v1 = fVec::loadu(src + i + fVec::size());
      store_float_vec2(dst + i, v0, v1);
      (v0 * vscale).store(src + i);
      (v1 * vscale).store(src + i + fVec::size());
    }
    for (; i < size; ++i) {
      dst[i] = static_cast<scalar_t>(src[i]);
      src[i] *= decay_scale;
    }
  }
}

// transpose B [K, N] (leading dim ld_bc) to [N, Kp], zero padding K to Kp
template <typename scalar_t>
inline void transpose_pad_B(
    scalar_t* __restrict__ Bt, const scalar_t* __restrict__ B_src, int64_t K, int64_t Kp, int64_t N, int64_t ld_bc) {
  static_assert(sizeof(scalar_t) == sizeof(uint16_t));
#if defined(CPU_CAPABILITY_AVX512)
  const int64_t N16 = (N / 16) * 16;
  const __m256i vzero = _mm256_setzero_si256();
  for (int64_t n = 0; n < N16; n += 16) {
    int64_t k = 0;
    for (; k + 16 <= K; k += 16) {
      __m256i v[16];
      Unroll<16>{}(
          [&](auto r) { v[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B_src + (k + r) * ld_bc + n)); });
      transpose_16x16_16bit(v);
      Unroll<16>{}([&](auto r) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(Bt + (n + r) * Kp + k), v[r]); });
    }
    if (k < K) {
      __m256i v[16];
      const int64_t k_rem = K - k;
      for (int64_t r = 0; r < k_rem; ++r) {
        v[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B_src + (k + r) * ld_bc + n));
      }
      for (int64_t r = k_rem; r < 16; ++r) {
        v[r] = vzero;
      }
      transpose_16x16_16bit(v);
      Unroll<16>{}([&](auto r) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(Bt + (n + r) * Kp + k), v[r]); });
      k += 16;
    }
    for (; k < Kp; k += 16) {
      Unroll<16>{}([&](auto r) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(Bt + (n + r) * Kp + k), vzero); });
    }
  }
  if (N16 < N) {
    at::native::utils::transpose<uint16_t>(
        K,
        N - N16,
        reinterpret_cast<const uint16_t*>(B_src + N16),
        ld_bc,
        reinterpret_cast<uint16_t*>(Bt + N16 * Kp),
        Kp);
    if (K < Kp) {
      for (int64_t n = N16; n < N; ++n) {
        std::fill(Bt + n * Kp + K, Bt + n * Kp + Kp, scalar_t(0));
      }
    }
  }
#else
  at::native::utils::transpose<uint16_t>(
      K, N, reinterpret_cast<const uint16_t*>(B_src), ld_bc, reinterpret_cast<uint16_t*>(Bt), Kp);
  if (K < Kp) {
    for (int64_t n = 0; n < N; ++n) {
      std::fill(Bt + n * Kp + K, Bt + n * Kp + Kp, scalar_t(0));
    }
  }
#endif
}

// C [M, N] = (add_C ? C : 0) + A [M, K] @ B, with B in vnni [K/2, N, 2]
template <typename scalar_t>
inline void brgemm_vnni(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    bool add_C,
    const scalar_t* __restrict__ A,
    const scalar_t* __restrict__ B,
    float* __restrict__ C) {
#if defined(CPU_CAPABILITY_AVX512)
  at::native::cpublas::brgemm(M, N, K, lda, ldb, ldc, add_C, A, B, C);
#else
  // PyTorch only accepts vnni input on x86; its fp32 brgemm falls back to BLAS sgemm elsewhere.
  cpu::Workspace ws;
  float* __restrict__ A_f = ws.alloc<float>((M + N) * K);
  float* __restrict__ B_f = A_f + M * K;
  for (int64_t m = 0; m < M; ++m) {
    copy_stub<scalar_t>(A_f + m * K, A + m * lda, K);
  }
  for (int64_t k = 0; k < K; k += 2) {
    const scalar_t* __restrict__ b = B + k * ldb;
    for (int64_t n = 0; n < N; ++n) {
      B_f[k * N + n] = static_cast<float>(b[n * 2]);
      B_f[(k + 1) * N + n] = static_cast<float>(b[n * 2 + 1]);
    }
  }
  at::native::cpublas::brgemm(M, N, K, /* lda */ K, /* ldb */ N, ldc, add_C, A_f, B_f, C);
#endif
}

// compute chunk state: dst [N, P] = (add_C ? dst : 0) + Bt [N, Kp] @ (x [K, P] * dt * exp(cum_last - cum))
template <typename scalar_t, bool add_C = false>
inline void compute_chunk_state(
    float* __restrict__ dst,
    const scalar_t* __restrict__ Bt,
    const scalar_t* __restrict__ x_src,
    const float* __restrict__ dt_row,
    const float* __restrict__ cum_row,
    float* __restrict__ w_buf,
    scalar_t* __restrict__ xw_tmp,
    scalar_t* __restrict__ xw_packed,
    int64_t K,
    int64_t Kp,
    int64_t N,
    int64_t P,
    int64_t x_strideT) {
  constexpr int64_t kVecSize = fVec::size();
  const fVec vcum_last(cum_row[K - 1]);
  int64_t l = 0;
  for (; l <= K - kVecSize; l += kVecSize) {
    fVec decay = (vcum_last - fVec::loadu(cum_row + l)).exp_u20();
    (fVec::loadu(dt_row + l) * decay).store(w_buf + l);
  }
  if (l < K) {
    const int64_t rem = K - l;
    fVec decay = (vcum_last - fVec::loadu(cum_row + l, rem)).exp_u20();
    (fVec::loadu(dt_row + l, rem) * decay).store(w_buf + l, rem);
  }
  scale_rows_to_buf(xw_tmp, x_src, w_buf, K, P, x_strideT);
  pack_rows_vnni(xw_packed, xw_tmp, K, Kp, P, P);
  brgemm_vnni(
      /*     M */ N,
      /*     N */ P,
      /*     K */ Kp,
      /*   lda */ Kp,
      /*   ldb */ P,
      /*   ldc */ P,
      /* add_C */ add_C,
      /*     A */ Bt,
      /*     B */ xw_packed,
      /*     C */ dst);
}

// data[i] *= s
inline void scale_row(float* __restrict__ data, float s, int64_t size) {
  constexpr int64_t kVecSize = fVec::size();
  const fVec vs(s);
  int64_t d = 0;
#pragma GCC unroll 4
  for (; d <= size - 2 * kVecSize; d += 2 * kVecSize) {
    (fVec::loadu(data + d) * vs).store(data + d);
    (fVec::loadu(data + d + kVecSize) * vs).store(data + d + kVecSize);
  }
  for (; d <= size - kVecSize; d += kVecSize) {
    (fVec::loadu(data + d) * vs).store(data + d);
  }
  for (; d < size; ++d) {
    data[d] *= s;
  }
}

// w[s] = cb[s] * exp(cum_l - cum[s]) * dt[s] for s <= l, converted to scalar_t and zero padded to Kp
template <typename scalar_t>
inline void decay_row(
    scalar_t* __restrict__ w,
    const float* __restrict__ cb,
    const float* __restrict__ cum,
    const float* __restrict__ dt,
    int64_t l,
    int64_t Kp) {
  constexpr int64_t kVecSize = fVec::size();
  const fVec vcum_l(cum[l]);
  const int64_t len = l + 1;
  int64_t s = 0;
  for (; s <= len - 2 * kVecSize; s += 2 * kVecSize) {
    fVec d0 = (vcum_l - fVec::loadu(cum + s)).exp_u20();
    fVec d1 = (vcum_l - fVec::loadu(cum + s + kVecSize)).exp_u20();
    store_float_vec2(
        w + s,
        fVec::loadu(cb + s) * d0 * fVec::loadu(dt + s),
        fVec::loadu(cb + s + kVecSize) * d1 * fVec::loadu(dt + s + kVecSize));
  }
  for (; s <= len - kVecSize; s += kVecSize) {
    fVec decay = (vcum_l - fVec::loadu(cum + s)).exp_u20();
    store_from_float_ext<scalar_t>(w + s, fVec::loadu(cb + s) * decay * fVec::loadu(dt + s));
  }
  if (s < len) {
    const int64_t rem = len - s;
    alignas(64) float tmp[kVecSize];
    fVec decay = (vcum_l - fVec::loadu(cum + s, rem)).exp_u20();
    (fVec::loadu(cb + s, rem) * decay * fVec::loadu(dt + s, rem)).store(tmp);
    for (int64_t j = 0; j < rem; ++j) {
      w[s + j] = static_cast<scalar_t>(tmp[j]);
    }
  }
  if (len < Kp) {
    std::fill(w + len, w + Kp, scalar_t(0));
  }
}

// out = acc + x * D, then out *= silu(z)
template <typename scalar_t>
inline void scan_epilogue_row(
    scalar_t* __restrict__ out,
    const float* __restrict__ acc,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ z,
    const float* __restrict__ D,
    bool D_is_scalar,
    int64_t P) {
  constexpr int64_t kVecSize = at::vec::Vectorized<scalar_t>::size();
  const fVec vd_scalar(D != nullptr && D_is_scalar ? D[0] : 0.f);
  int64_t p = 0;
#pragma GCC unroll 4
  for (; p <= P - kVecSize; p += kVecSize) {
    fVec o0 = fVec::loadu(acc + p);
    fVec o1 = fVec::loadu(acc + p + fVec::size());
    if (D != nullptr) {
      auto [x0, x1] = load_float_vec2(x + p);
      if (D_is_scalar) {
        o0 = at::vec::fmadd(x0, vd_scalar, o0);
        o1 = at::vec::fmadd(x1, vd_scalar, o1);
      } else {
        o0 = at::vec::fmadd(x0, fVec::loadu(D + p), o0);
        o1 = at::vec::fmadd(x1, fVec::loadu(D + p + fVec::size()), o1);
      }
    }
    if (z != nullptr) {
      auto [z0, z1] = load_float_vec2(z + p);
      o0 = o0 * fast_silu(z0);
      o1 = o1 * fast_silu(z1);
    }
    store_float_vec2(out + p, o0, o1);
  }
  for (; p < P; ++p) {
    float o = acc[p];
    if (D != nullptr) {
      o += static_cast<float>(x[p]) * (D_is_scalar ? D[0] : D[p]);
    }
    if (z != nullptr) {
      const float g = static_cast<float>(z[p]);
      o *= g / (1.f + std::exp(-g));
    }
    out[p] = static_cast<scalar_t>(o);
  }
}

template <typename scalar_t>
inline void compute_dt_cum_row(
    float* __restrict__ dt_row,
    float* __restrict__ cum_row,
    const void* __restrict__ dt,
    bool dt_is_float,
    bool dt_softplus,
    int64_t t0,
    int64_t Lc,
    int64_t h,
    int64_t dt_strideT,
    int64_t dt_strideH,
    float bias,
    float ah,
    float dt_min,
    float dt_max) {
  constexpr int64_t kVecSize = fVec::size();
  const fVec vbias(bias);
  const fVec vmin(dt_min);
  const fVec vmax(dt_max);

  if (dt_is_float) {
    const float* __restrict__ dt_f = static_cast<const float*>(dt);
    for (int64_t l = 0; l < Lc; ++l) {
      dt_row[l] = dt_f[(t0 + l) * dt_strideT + h * dt_strideH];
    }
  } else {
    const scalar_t* __restrict__ dt_s = static_cast<const scalar_t*>(dt);
    for (int64_t l = 0; l < Lc; ++l) {
      dt_row[l] = static_cast<float>(dt_s[(t0 + l) * dt_strideT + h * dt_strideH]);
    }
  }
  int64_t l = 0;
  for (; l <= Lc - kVecSize; l += kVecSize) {
    fVec v = fVec::loadu(dt_row + l) + vbias;
    if (dt_softplus) {
      v = fast_softplus(v);
    }
    at::vec::minimum(at::vec::maximum(v, vmin), vmax).store(dt_row + l);
  }
  if (l < Lc) {
    const int64_t rem = Lc - l;
    fVec v = fVec::loadu(dt_row + l, rem) + vbias;
    if (dt_softplus) {
      v = fast_softplus(v);
    }
    at::vec::minimum(at::vec::maximum(v, vmin), vmax).store(dt_row + l, rem);
  }

  float running = 0.f;
  for (int64_t j = 0; j < Lc; ++j) {
    running += dt_row[j] * ah;
    cum_row[j] = running;
  }
}

template <typename T>
inline int64_t align64_elems(int64_t count) {
  constexpr int64_t kAlign = 64 / static_cast<int64_t>(sizeof(T));
  return div_up(count, kAlign) * kAlign;
}

struct SsdScanParams {
  int64_t S{0}, NCt{0}, R{0};
  int64_t H{0}, P{0}, G{0}, N{0}, L{0};
  int64_t out_strideT{0}, x_strideT{0}, B_strideT{0}, C_strideT{0}, z_strideT{0};
  int64_t dt_strideT{0}, dt_strideH{0}, D_head_stride{0};
  const void* dt{nullptr};
  const float* A{nullptr};
  const float* D{nullptr};
  const float* dt_bias{nullptr};
  const float* init{nullptr};
  const int64_t* cu_seqlens{nullptr};
  const int64_t* chunk_start{nullptr};
  const int64_t* chunk_seq{nullptr};
  const int64_t* req_seq{nullptr};
  const int64_t* req_pos{nullptr};
  float dt_min{0.f};
  float dt_max{0.f};
  bool dt_is_float{false};
  bool dt_softplus{false};
  bool D_is_scalar{true};
};

// Per-thread + M-dependent buffers reserved directly in a single cpu::Workspace.
template <typename scalar_t>
struct SsdScanWork {
  scalar_t* Bt{nullptr};
  int64_t Bt_stride{0};
  scalar_t* C_pad{nullptr};
  int64_t C_pad_stride{0};
  scalar_t* B_packed{nullptr};
  int64_t B_packed_stride{0};
  float* CB{nullptr};
  int64_t CB_stride{0};
  scalar_t* W{nullptr};
  int64_t W_stride{0};
  scalar_t* x_packed{nullptr};
  int64_t x_packed_stride{0};
  scalar_t* s_packed{nullptr};
  int64_t s_packed_stride{0};
  scalar_t* tmp_mat{nullptr};
  int64_t tmp_mat_stride{0};
  float* acc{nullptr};
  int64_t acc_stride{0};
  float* dt_row{nullptr};
  int64_t dt_row_stride{0};
  float* cum_row{nullptr};
  int64_t cum_row_stride{0};
  float* w_buf{nullptr};
  int64_t w_buf_stride{0};
  float* run{nullptr};
  int64_t run_stride{0};

  // M-dependent (3-stage only)
  float* states{nullptr};
  float* dt_buf{nullptr};
  float* cum_buf{nullptr};
  int64_t* chunk_seq{nullptr};

  void allocate(cpu::Workspace& ws, int64_t nth, const SsdScanParams& p, bool fused, int64_t run_heads) {
    const int64_t Lp = div_up(p.L, int64_t(TILE_K)) * TILE_K;
    const int64_t Np = div_up(p.N, int64_t(TILE_K)) * TILE_K;

    // 1. M-invariant per-thread scratch first (NUMA + TLB locality)
    Bt_stride = align64_elems<scalar_t>(p.N * Lp);
    C_pad_stride = p.N == Np ? 0 : align64_elems<scalar_t>(p.L * Np);
    B_packed_stride = align64_elems<scalar_t>(Np * p.L);
    CB_stride = align64_elems<float>(p.L * p.L);
    W_stride = align64_elems<scalar_t>(p.L * Lp);
    x_packed_stride = align64_elems<scalar_t>(Lp * p.P);
    s_packed_stride = align64_elems<scalar_t>(Np * p.P);
    tmp_mat_stride = align64_elems<scalar_t>(std::max(p.L, p.N) * p.P);
    acc_stride = align64_elems<float>(p.L * p.P);
    dt_row_stride = fused ? align64_elems<float>(p.L) : 0;
    cum_row_stride = fused ? align64_elems<float>(p.L) : 0;
    w_buf_stride = align64_elems<float>(p.L);
    run_stride = align64_elems<float>(run_heads * p.N * p.P);

    const size_t off_Bt = ws.reserve<scalar_t>(nth * Bt_stride);
    const size_t off_C_pad = C_pad_stride > 0 ? ws.reserve<scalar_t>(nth * C_pad_stride) : 0;
    const size_t off_B_packed = ws.reserve<scalar_t>(nth * B_packed_stride);
    const size_t off_CB = ws.reserve<float>(nth * CB_stride);
    const size_t off_W = ws.reserve<scalar_t>(nth * W_stride);
    const size_t off_x_packed = ws.reserve<scalar_t>(nth * x_packed_stride);
    const size_t off_s_packed = ws.reserve<scalar_t>(nth * s_packed_stride);
    const size_t off_tmp_mat = ws.reserve<scalar_t>(nth * tmp_mat_stride);
    const size_t off_acc = ws.reserve<float>(nth * acc_stride);
    const size_t off_dt_row = dt_row_stride > 0 ? ws.reserve<float>(nth * dt_row_stride) : 0;
    const size_t off_cum_row = cum_row_stride > 0 ? ws.reserve<float>(nth * cum_row_stride) : 0;
    const size_t off_w_buf = ws.reserve<float>(nth * w_buf_stride);
    const size_t off_run = ws.reserve<float>(nth * run_stride);

    // 2. M-dependent buffers second
    size_t off_states = 0, off_dt_buf = 0, off_cum_buf = 0, off_chunk_seq = 0;
    if (!fused) {
      off_states = ws.reserve<float>(p.NCt * p.H * p.N * p.P);
      off_dt_buf = ws.reserve<float>(p.NCt * p.H * p.L);
      off_cum_buf = ws.reserve<float>(p.NCt * p.H * p.L);
      off_chunk_seq = ws.reserve<int64_t>(p.NCt);
    }
    ws.allocate();

    Bt = ws.ptr<scalar_t>(off_Bt);
    C_pad = C_pad_stride > 0 ? ws.ptr<scalar_t>(off_C_pad) : nullptr;
    B_packed = ws.ptr<scalar_t>(off_B_packed);
    CB = ws.ptr<float>(off_CB);
    W = ws.ptr<scalar_t>(off_W);
    x_packed = ws.ptr<scalar_t>(off_x_packed);
    s_packed = ws.ptr<scalar_t>(off_s_packed);
    tmp_mat = ws.ptr<scalar_t>(off_tmp_mat);
    acc = ws.ptr<float>(off_acc);
    dt_row = dt_row_stride > 0 ? ws.ptr<float>(off_dt_row) : nullptr;
    cum_row = cum_row_stride > 0 ? ws.ptr<float>(off_cum_row) : nullptr;
    w_buf = ws.ptr<float>(off_w_buf);
    run = ws.ptr<float>(off_run);
    if (!fused) {
      states = ws.ptr<float>(off_states);
      dt_buf = ws.ptr<float>(off_dt_buf);
      cum_buf = ws.ptr<float>(off_cum_buf);
      chunk_seq = ws.ptr<int64_t>(off_chunk_seq);
    }
  }
};

template <typename scalar_t>
void mamba_chunk_scan_fused_impl(
    scalar_t* __restrict__ out,
    float* __restrict__ final_state,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ Bm,
    const scalar_t* __restrict__ Cm,
    const scalar_t* __restrict__ z,
    const SsdScanParams& p,
    const SsdScanWork<scalar_t>& w,
    int64_t HB,
    int64_t HB_size) {
  const int64_t HG = p.H / p.G;
  const int64_t Np = div_up(p.N, int64_t(TILE_K)) * TILE_K;
  const int64_t state_elems = p.N * p.P;

  at::parallel_for(0, p.S * p.G * HB, 0, [&](int64_t begin, int64_t end) {
    const int64_t tid = at::get_thread_num();
    scalar_t* __restrict__ Bt = w.Bt + tid * w.Bt_stride;
    scalar_t* __restrict__ C_pad = w.C_pad != nullptr ? w.C_pad + tid * w.C_pad_stride : nullptr;
    scalar_t* __restrict__ B_packed = w.B_packed + tid * w.B_packed_stride;
    float* __restrict__ CB = w.CB + tid * w.CB_stride;
    scalar_t* __restrict__ W = w.W + tid * w.W_stride;
    scalar_t* __restrict__ x_packed = w.x_packed + tid * w.x_packed_stride;
    scalar_t* __restrict__ s_packed = w.s_packed + tid * w.s_packed_stride;
    scalar_t* __restrict__ tmp_mat = w.tmp_mat + tid * w.tmp_mat_stride;
    float* __restrict__ acc = w.acc + tid * w.acc_stride;
    float* __restrict__ dt_row = w.dt_row + tid * w.dt_row_stride;
    float* __restrict__ cum_row = w.cum_row + tid * w.cum_row_stride;
    float* __restrict__ w_buf = w.w_buf + tid * w.w_buf_stride;
    float* __restrict__ run_states = w.run + tid * w.run_stride;

    int64_t s{0}, g{0}, hb{0};
    data_index_init(begin, s, p.S, g, p.G, hb, HB);
    for (int64_t i = begin; i < end; ++i) {
      const int64_t h_begin = g * HG + hb * HB_size;
      const int64_t h_end = std::min(h_begin + HB_size, (g + 1) * HG);
      const int64_t n_heads = h_end - h_begin;
      const int64_t seq_start = p.cu_seqlens[s];
      const int64_t seq_len = p.cu_seqlens[s + 1] - seq_start;
      const int64_t n_chunks = p.chunk_start[s + 1] - p.chunk_start[s];

      for (int64_t lh = 0; lh < n_heads; ++lh) {
        const int64_t h = h_begin + lh;
        float* __restrict__ run = run_states + lh * state_elems;
        if (p.init != nullptr) {
          at::native::utils::transpose<float>(p.P, p.N, p.init + (s * p.H + h) * state_elems, p.N, run, p.P);
        } else {
          std::fill(run, run + state_elems, 0.f);
        }
      }

      for (int64_t lc = 0; lc < n_chunks; ++lc) {
        const int64_t local = lc * p.L;
        const int64_t t0 = seq_start + local;
        const int64_t Lc = std::min(p.L, seq_len - local);
        const int64_t Kp = div_up(Lc, int64_t(TILE_K)) * TILE_K;

        const scalar_t* __restrict__ B_ptr = Bm + t0 * p.B_strideT + g * p.N;
        const scalar_t* __restrict__ C_ptr = Cm + t0 * p.C_strideT + g * p.N;

        transpose_pad_B(Bt, B_ptr, Lc, Kp, p.N, p.B_strideT);

        const scalar_t* A_C = C_ptr;
        int64_t lda_C = p.C_strideT;
        if (p.N != Np) {
          for (int64_t l = 0; l < Lc; ++l) {
            std::copy(C_ptr + l * p.C_strideT, C_ptr + l * p.C_strideT + p.N, C_pad + l * Np);
            std::fill(C_pad + l * Np + p.N, C_pad + l * Np + Np, scalar_t(0));
          }
          A_C = C_pad;
          lda_C = Np;
        }

        pack_vnni<scalar_t>(B_packed, B_ptr, Lc, p.N, p.B_strideT, Lc);
        if (p.N < Np) {
          std::fill(B_packed + (p.N / 2) * Lc * 2, B_packed + (Np / 2) * Lc * 2, scalar_t(0));
        }
        brgemm_vnni(
            /* M */ Lc,
            /* N */ Lc,
            /* K */ Np,
            /* lda */ lda_C,
            /* ldb */ Lc,
            /* ldc */ Lc,
            /* add_C */ false,
            /* A */ A_C,
            /* B */ B_packed,
            /* C */ CB);

        for (int64_t lh = 0; lh < n_heads; ++lh) {
          const int64_t h = h_begin + lh;
          float* __restrict__ run = run_states + lh * state_elems;
          const float bias = p.dt_bias != nullptr ? p.dt_bias[h] : 0.f;
          compute_dt_cum_row<scalar_t>(
              dt_row,
              cum_row,
              p.dt,
              p.dt_is_float,
              p.dt_softplus,
              t0,
              Lc,
              h,
              p.dt_strideT,
              p.dt_strideH,
              bias,
              p.A[h],
              p.dt_min,
              p.dt_max);

          const float chunk_decay = std::exp(cum_row[Lc - 1]);
          convert_state_to_buf<scalar_t, true>(tmp_mat, run, chunk_decay, state_elems);
          pack_rows_vnni(s_packed, tmp_mat, p.N, Np, p.P, p.P);

          brgemm_vnni(
              /* M */ Lc,
              /* N */ p.P,
              /* K */ Np,
              /* lda */ lda_C,
              /* ldb */ p.P,
              /* ldc */ p.P,
              /* add_C */ false,
              /* A */ A_C,
              /* B */ s_packed,
              /* C */ acc);
          for (int64_t l = 0; l < Lc; ++l) {
            scale_row(acc + l * p.P, std::exp(cum_row[l]), p.P);
          }

          for (int64_t l = 0; l < Lc; ++l) {
            decay_row(W + l * Kp, CB + l * Lc, cum_row, dt_row, l, Kp);
          }
          const scalar_t* __restrict__ x_head = x + t0 * p.x_strideT + h * p.P;
          pack_rows_vnni(x_packed, x_head, Lc, Kp, p.P, p.x_strideT);
          brgemm_vnni(
              /* M */ Lc,
              /* N */ p.P,
              /* K */ Kp,
              /* lda */ Kp,
              /* ldb */ p.P,
              /* ldc */ p.P,
              /* add_C */ true,
              /* A */ W,
              /* B */ x_packed,
              /* C */ acc);

          const float* D_head = p.D != nullptr ? p.D + h * p.D_head_stride : nullptr;
          for (int64_t l = 0; l < Lc; ++l) {
            const int64_t t = t0 + l;
            scan_epilogue_row<scalar_t>(
                out + t * p.out_strideT + h * p.P,
                acc + l * p.P,
                x + t * p.x_strideT + h * p.P,
                z != nullptr ? z + t * p.z_strideT + h * p.P : nullptr,
                D_head,
                p.D_is_scalar,
                p.P);
          }

          compute_chunk_state<scalar_t, true>(
              run, Bt, x_head, dt_row, cum_row, w_buf, tmp_mat, x_packed, Lc, Kp, p.N, p.P, p.x_strideT);
        }
      }

      for (int64_t lh = 0; lh < n_heads; ++lh) {
        const int64_t h = h_begin + lh;
        at::native::utils::transpose<float>(
            p.N, p.P, run_states + lh * state_elems, p.P, final_state + (s * p.H + h) * state_elems, p.N);
      }

      data_index_step(s, p.S, g, p.G, hb, HB);
    }
    at::native::cpublas::brgemm_release();
  });
}

// 3-stage chunked scan (plus optional stage 4 for R > 0 requested prefix states).
template <typename scalar_t>
void mamba_chunk_scan_3stage_impl(
    scalar_t* __restrict__ out,
    float* __restrict__ final_state,
    float* __restrict__ req_state,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ Bm,
    const scalar_t* __restrict__ Cm,
    const scalar_t* __restrict__ z,
    const SsdScanParams& p,
    const SsdScanWork<scalar_t>& w) {
  const int64_t HG = p.H / p.G;
  const int64_t Np = div_up(p.N, int64_t(TILE_K)) * TILE_K;
  const int64_t state_elems = p.N * p.P;

  auto chunk_range = [&](int64_t c, int64_t& t0, int64_t& Lc) {
    const int64_t s = p.chunk_seq[c];
    const int64_t local = (c - p.chunk_start[s]) * p.L;
    t0 = p.cu_seqlens[s] + local;
    Lc = std::min(p.L, p.cu_seqlens[s + 1] - p.cu_seqlens[s] - local);
  };

  const int64_t HB_raw =
      std::min(HG, std::max(int64_t(1), div_up(int64_t(at::get_num_threads()), std::max(int64_t(1), p.NCt * p.G))));
  const int64_t HB_size = div_up(HG, HB_raw);
  const int64_t HB = div_up(HG, HB_size);

  // stage 1: dt, cumsum and chunk local states, parallel on [NCt, G, HB]
  at::parallel_for(0, p.NCt * p.G * HB, 0, [&](int64_t begin, int64_t end) {
    const int64_t tid = at::get_thread_num();
    scalar_t* __restrict__ Bt = w.Bt + tid * w.Bt_stride;
    scalar_t* __restrict__ xw_packed = w.x_packed + tid * w.x_packed_stride;
    scalar_t* __restrict__ tmp_mat = w.tmp_mat + tid * w.tmp_mat_stride;
    float* __restrict__ w_buf = w.w_buf + tid * w.w_buf_stride;

    int64_t c{0}, g{0}, hb{0};
    data_index_init(begin, c, p.NCt, g, p.G, hb, HB);
    for (int64_t i = begin; i < end; ++i) {
      int64_t t0, Lc;
      chunk_range(c, t0, Lc);
      const int64_t Kp = div_up(Lc, int64_t(TILE_K)) * TILE_K;

      transpose_pad_B(Bt, Bm + t0 * p.B_strideT + g * p.N, Lc, Kp, p.N, p.B_strideT);

      for (int64_t h = g * HG + hb * HB_size; h < std::min(g * HG + (hb + 1) * HB_size, (g + 1) * HG); ++h) {
        float* __restrict__ dt_row = w.dt_buf + (c * p.H + h) * p.L;
        float* __restrict__ cum_row = w.cum_buf + (c * p.H + h) * p.L;
        const float bias = p.dt_bias != nullptr ? p.dt_bias[h] : 0.f;
        compute_dt_cum_row<scalar_t>(
            dt_row,
            cum_row,
            p.dt,
            p.dt_is_float,
            p.dt_softplus,
            t0,
            Lc,
            h,
            p.dt_strideT,
            p.dt_strideH,
            bias,
            p.A[h],
            p.dt_min,
            p.dt_max);

        compute_chunk_state<scalar_t, false>(
            w.states + (c * p.H + h) * state_elems,
            Bt,
            x + t0 * p.x_strideT + h * p.P,
            dt_row,
            cum_row,
            w_buf,
            tmp_mat,
            xw_packed,
            Lc,
            Kp,
            p.N,
            p.P,
            p.x_strideT);
      }
      data_index_step(c, p.NCt, g, p.G, hb, HB);
    }
    at::native::cpublas::brgemm_release();
  });

  // stage 2: inter-chunk recurrence, parallel on [S, H]
  at::parallel_for(0, p.S * p.H, 0, [&](int64_t begin, int64_t end) {
    constexpr int64_t kVecSize = fVec::size();
    float* __restrict__ run = w.run + static_cast<int64_t>(at::get_thread_num()) * w.run_stride;
    for (int64_t i = begin; i < end; ++i) {
      const int64_t s = i / p.H;
      const int64_t h = i % p.H;
      if (p.init != nullptr) {
        at::native::utils::transpose<float>(p.P, p.N, p.init + i * state_elems, p.N, run, p.P);
      } else {
        std::fill(run, run + state_elems, 0.f);
      }
      for (int64_t c = p.chunk_start[s]; c < p.chunk_start[s + 1]; ++c) {
        int64_t t0, Lc;
        chunk_range(c, t0, Lc);
        const float decay = std::exp(w.cum_buf[(c * p.H + h) * p.L + Lc - 1]);
        const fVec vdecay(decay);
        float* __restrict__ st = w.states + (c * p.H + h) * state_elems;
        int64_t j = 0;
#pragma GCC unroll 4
        for (; j <= state_elems - kVecSize; j += kVecSize) {
          fVec sv = fVec::loadu(st + j);
          fVec r = fVec::loadu(run + j);
          r.store(st + j);
          at::vec::fmadd(r, vdecay, sv).store(run + j);
        }
        for (; j < state_elems; ++j) {
          const float sv = st[j];
          st[j] = run[j];
          run[j] = run[j] * decay + sv;
        }
      }
      at::native::utils::transpose<float>(p.N, p.P, run, p.P, final_state + i * state_elems, p.N);
    }
  });

  // stage 3: chunk output, parallel on [NCt, G, HB]
  at::parallel_for(0, p.NCt * p.G * HB, 0, [&](int64_t begin, int64_t end) {
    const int64_t tid = at::get_thread_num();
    scalar_t* __restrict__ C_pad = w.C_pad != nullptr ? w.C_pad + tid * w.C_pad_stride : nullptr;
    scalar_t* __restrict__ B_packed = w.B_packed + tid * w.B_packed_stride;
    float* __restrict__ CB = w.CB + tid * w.CB_stride;
    scalar_t* __restrict__ W = w.W + tid * w.W_stride;
    scalar_t* __restrict__ x_packed = w.x_packed + tid * w.x_packed_stride;
    scalar_t* __restrict__ s_packed = w.s_packed + tid * w.s_packed_stride;
    scalar_t* __restrict__ tmp_mat = w.tmp_mat + tid * w.tmp_mat_stride;
    float* __restrict__ acc = w.acc + tid * w.acc_stride;

    int64_t c{0}, g{0}, hb{0};
    data_index_init(begin, c, p.NCt, g, p.G, hb, HB);
    for (int64_t i = begin; i < end; ++i) {
      int64_t t0, Lc;
      chunk_range(c, t0, Lc);
      const int64_t Kp = div_up(Lc, int64_t(TILE_K)) * TILE_K;
      const scalar_t* __restrict__ C_ptr = Cm + t0 * p.C_strideT + g * p.N;
      const scalar_t* __restrict__ B_ptr = Bm + t0 * p.B_strideT + g * p.N;

      const scalar_t* A_C = C_ptr;
      int64_t lda_C = p.C_strideT;
      if (p.N != Np) {
        for (int64_t l = 0; l < Lc; ++l) {
          std::copy(C_ptr + l * p.C_strideT, C_ptr + l * p.C_strideT + p.N, C_pad + l * Np);
          std::fill(C_pad + l * Np + p.N, C_pad + l * Np + Np, scalar_t(0));
        }
        A_C = C_pad;
        lda_C = Np;
      }

      pack_vnni<scalar_t>(B_packed, B_ptr, Lc, p.N, p.B_strideT, Lc);
      if (p.N < Np) {
        std::fill(B_packed + (p.N / 2) * Lc * 2, B_packed + (Np / 2) * Lc * 2, scalar_t(0));
      }
      brgemm_vnni(
          /* M */ Lc,
          /* N */ Lc,
          /* K */ Np,
          /* lda */ lda_C,
          /* ldb */ Lc,
          /* ldc */ Lc,
          /* add_C */ false,
          /* A */ A_C,
          /* B */ B_packed,
          /* C */ CB);

      for (int64_t h = g * HG + hb * HB_size; h < std::min(g * HG + (hb + 1) * HB_size, (g + 1) * HG); ++h) {
        const float* __restrict__ dt_row = w.dt_buf + (c * p.H + h) * p.L;
        const float* __restrict__ cum_row = w.cum_buf + (c * p.H + h) * p.L;

        for (int64_t l = 0; l < Lc; ++l) {
          decay_row(W + l * Kp, CB + l * Lc, cum_row, dt_row, l, Kp);
        }
        pack_rows_vnni(x_packed, x + t0 * p.x_strideT + h * p.P, Lc, Kp, p.P, p.x_strideT);

        float* __restrict__ st = w.states + (c * p.H + h) * state_elems;
        convert_state_to_buf<scalar_t, false>(tmp_mat, st, 1.f, state_elems);
        pack_rows_vnni(s_packed, tmp_mat, p.N, Np, p.P, p.P);

        brgemm_vnni(
            /* M */ Lc,
            /* N */ p.P,
            /* K */ Np,
            /* lda */ lda_C,
            /* ldb */ p.P,
            /* ldc */ p.P,
            /* add_C */ false,
            /* A */ A_C,
            /* B */ s_packed,
            /* C */ acc);
        for (int64_t l = 0; l < Lc; ++l) {
          scale_row(acc + l * p.P, std::exp(cum_row[l]), p.P);
        }

        brgemm_vnni(
            /* M */ Lc,
            /* N */ p.P,
            /* K */ Kp,
            /* lda */ Kp,
            /* ldb */ p.P,
            /* ldc */ p.P,
            /* add_C */ true,
            /* A */ W,
            /* B */ x_packed,
            /* C */ acc);

        const float* D_head = p.D != nullptr ? p.D + h * p.D_head_stride : nullptr;
        for (int64_t l = 0; l < Lc; ++l) {
          const int64_t t = t0 + l;
          scan_epilogue_row<scalar_t>(
              out + t * p.out_strideT + h * p.P,
              acc + l * p.P,
              x + t * p.x_strideT + h * p.P,
              z != nullptr ? z + t * p.z_strideT + h * p.P : nullptr,
              D_head,
              p.D_is_scalar,
              p.P);
        }
      }
      data_index_step(c, p.NCt, g, p.G, hb, HB);
    }
    at::native::cpublas::brgemm_release();
  });

  if (p.R == 0) {
    return;
  }

  // stage 4: states at requested positions, parallel on [R, H]
  at::parallel_for(0, p.R * p.H, 0, [&](int64_t begin, int64_t end) {
    const int64_t tid = at::get_thread_num();
    scalar_t* __restrict__ Bt = w.Bt + tid * w.Bt_stride;
    scalar_t* __restrict__ xw_packed = w.x_packed + tid * w.x_packed_stride;
    scalar_t* __restrict__ tmp_mat = w.tmp_mat + tid * w.tmp_mat_stride;
    float* __restrict__ w_buf = w.w_buf + tid * w.w_buf_stride;
    float* __restrict__ tmp = w.run + tid * w.run_stride;
    bool used_brgemm = false;
    constexpr int64_t kVecSize = fVec::size();

    for (int64_t i = begin; i < end; ++i) {
      const int64_t q = i / p.H;
      const int64_t h = i % p.H;
      const int64_t s = p.req_seq[q];
      const int64_t seq_len = p.cu_seqlens[s + 1] - p.cu_seqlens[s];
      const int64_t local = p.req_pos[q] - p.cu_seqlens[s];
      float* __restrict__ dst = req_state + i * state_elems;

      const int64_t k = local / p.L;
      const int64_t r = local % p.L;
      if (local == seq_len) {
        std::copy(final_state + (s * p.H + h) * state_elems, final_state + (s * p.H + h + 1) * state_elems, dst);
        continue;
      }
      const int64_t c = p.chunk_start[s] + k;
      const float* __restrict__ st = w.states + (c * p.H + h) * state_elems;
      if (r == 0) {
        at::native::utils::transpose<float>(p.N, p.P, st, p.P, dst, p.N);
        continue;
      }

      int64_t t0, Lc;
      chunk_range(c, t0, Lc);
      const int64_t Kp = div_up(r, int64_t(TILE_K)) * TILE_K;
      const float* __restrict__ dt_row = w.dt_buf + (c * p.H + h) * p.L;
      const float* __restrict__ cum_row = w.cum_buf + (c * p.H + h) * p.L;
      const float cum_last = cum_row[r - 1];

      transpose_pad_B(Bt, Bm + t0 * p.B_strideT + (h / HG) * p.N, r, Kp, p.N, p.B_strideT);
      compute_chunk_state<scalar_t, false>(
          tmp,
          Bt,
          x + t0 * p.x_strideT + h * p.P,
          dt_row,
          cum_row,
          w_buf,
          tmp_mat,
          xw_packed,
          r,
          Kp,
          p.N,
          p.P,
          p.x_strideT);
      used_brgemm = true;

      const float decay = std::exp(cum_last);
      const fVec vdecay(decay);
      int64_t j = 0;
#pragma GCC unroll 4
      for (; j <= state_elems - kVecSize; j += kVecSize) {
        at::vec::fmadd(fVec::loadu(st + j), vdecay, fVec::loadu(tmp + j)).store(tmp + j);
      }
      for (; j < state_elems; ++j) {
        tmp[j] += st[j] * decay;
      }
      at::native::utils::transpose<float>(p.N, p.P, tmp, p.P, dst, p.N);
    }
    if (used_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  });
}

struct SsuParams {
  int64_t Bs{0}, T{0}, H{0}, Dm{0}, G{0}, N{0};
  int64_t num_slots{0}, pad_slot_id{-1};
  int64_t state_strideS{0}, state_strideH{0}, state_strideD{0};
  int64_t out_strideB{0}, out_strideT{0}, out_strideH{0}, out_strideD{0};
  int64_t x_strideB{0}, x_strideT{0}, x_strideH{0}, x_strideD{0};
  int64_t dt_strideB{0}, dt_strideT{0}, dt_strideH{0}, dt_strideD{0};
  int64_t A_strideH{0}, A_strideD{0};
  int64_t B_strideB{0}, B_strideT{0}, B_strideG{0};
  int64_t C_strideB{0}, C_strideT{0}, C_strideG{0};
  int64_t D_strideH{0}, D_strideD{0};
  int64_t z_strideB{0}, z_strideT{0}, z_strideH{0}, z_strideD{0};
  int64_t bias_strideH{0}, bias_strideD{0};
  const float* A{nullptr};
  const float* D{nullptr};
  const float* dt_bias{nullptr};
  const int32_t* indices_i32{nullptr};
  const int64_t* indices_i64{nullptr};
  bool dt_softplus{false};
  bool A_tied{false};
};

// Fused recurrent update for decode:
//   s = s * exp(dt * A) + dt * x * B ;  y = s . C + D * x ;  y *= silu(z)
template <typename state_t, typename act_t, bool kDisableUpdate>
void selective_state_update_kernel_impl(
    state_t* __restrict__ state,
    act_t* __restrict__ out,
    const act_t* __restrict__ x,
    const act_t* __restrict__ dt,
    const act_t* __restrict__ Bm,
    const act_t* __restrict__ Cm,
    const act_t* __restrict__ z,
    const SsuParams& p,
    float* __restrict__ ws_scratch,
    int64_t scratch_stride) {
  constexpr int64_t kVecSize = fVec::size();
  constexpr int64_t kStackMaxN = 256;
  constexpr int64_t BLOCK_D = 16;
  const int64_t HG = p.H / p.G;
  const int64_t DB = div_up(p.Dm, BLOCK_D);
  const bool dt_broadcast_d = (p.dt_strideD == 0) && (p.dt_bias == nullptr || p.bias_strideD == 0);
  const bool fast_t1 = (p.T == 1) && p.A_tied;

  at::parallel_for(0, p.Bs * p.H * DB, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float stack_row[kStackMaxN];
    alignas(64) float stack_B[kStackMaxN];
    alignas(64) float stack_C[kStackMaxN];
    float* __restrict__ row = (p.N <= kStackMaxN)
                                  ? stack_row
                                  : (ws_scratch + static_cast<int64_t>(at::get_thread_num()) * scratch_stride * 3);
    float* __restrict__ B_buf = (p.N <= kStackMaxN) ? stack_B : (row + scratch_stride);
    float* __restrict__ C_buf = (p.N <= kStackMaxN) ? stack_C : (B_buf + scratch_stride);

    int64_t b{0}, h{0}, db{0};
    data_index_init(begin, b, p.Bs, h, p.H, db, DB);
    for (int64_t i = begin; i < end; ++i) {
      const int64_t slot = p.indices_i32 != nullptr ? static_cast<int64_t>(p.indices_i32[b])
                                                    : (p.indices_i64 != nullptr ? p.indices_i64[b] : b);
      if (slot != p.pad_slot_id) {
        TORCH_CHECK(slot >= 0 && slot < p.num_slots, "state batch index out of range");
        const int64_t g = h / HG;
        state_t* __restrict__ state_head = state + slot * p.state_strideS + h * p.state_strideH;
        const int64_t d_start = db * BLOCK_D;
        const int64_t d_end = std::min(p.Dm, d_start + BLOCK_D);

        if (fast_t1) {
          const act_t* __restrict__ B_row = Bm + b * p.B_strideB + g * p.B_strideG;
          const act_t* __restrict__ C_row = Cm + b * p.C_strideB + g * p.C_strideG;
          const float* __restrict__ B_f = B_buf;
          const float* __restrict__ C_f = C_buf;
          if constexpr (std::is_same_v<act_t, float>) {
            B_f = B_row;
            C_f = C_row;
          } else {
            copy_stub<act_t>(B_buf, B_row, p.N);
            copy_stub<act_t>(C_buf, C_row, p.N);
          }

          float shared_delta = 0.f;
          float shared_decay = 1.f;
          if (dt_broadcast_d) {
            const float bias = p.dt_bias != nullptr ? p.dt_bias[h * p.bias_strideH] : 0.f;
            shared_delta = static_cast<float>(dt[b * p.dt_strideB + h * p.dt_strideH]) + bias;
            if (p.dt_softplus) {
              shared_delta = fast_softplus(shared_delta);
            }
            shared_decay = std::exp(shared_delta * p.A[h * p.A_strideH]);
          }

          for (int64_t d = d_start; d < d_end; ++d) {
            state_t* __restrict__ state_row = state_head + d * p.state_strideD;
            float delta = shared_delta;
            float decay = shared_decay;
            if (!dt_broadcast_d) {
              const float bias = p.dt_bias != nullptr ? p.dt_bias[h * p.bias_strideH + d * p.bias_strideD] : 0.f;
              delta = static_cast<float>(dt[b * p.dt_strideB + h * p.dt_strideH + d * p.dt_strideD]) + bias;
              if (p.dt_softplus) {
                delta = fast_softplus(delta);
              }
              decay = std::exp(delta * p.A[h * p.A_strideH + d * p.A_strideD]);
            }

            const float xv = static_cast<float>(x[b * p.x_strideB + h * p.x_strideH + d * p.x_strideD]);
            const float dx = delta * xv;
            const fVec vdx(dx);
            const fVec vdecay(decay);
            fVec vacc0(0.f);
            fVec vacc1(0.f);
            float acc = 0.f;
            int64_t n = 0;

            if constexpr (std::is_same_v<state_t, float>) {
#pragma GCC unroll 4
              for (; n <= p.N - 2 * kVecSize; n += 2 * kVecSize) {
                fVec s0 = at::vec::fmadd(fVec::loadu(state_row + n), vdecay, vdx * fVec::loadu(B_f + n));
                fVec s1 = at::vec::fmadd(
                    fVec::loadu(state_row + n + kVecSize), vdecay, vdx * fVec::loadu(B_f + n + kVecSize));
                if constexpr (!kDisableUpdate) {
                  s0.store(state_row + n);
                  s1.store(state_row + n + kVecSize);
                }
                vacc0 = at::vec::fmadd(s0, fVec::loadu(C_f + n), vacc0);
                vacc1 = at::vec::fmadd(s1, fVec::loadu(C_f + n + kVecSize), vacc1);
              }
              for (; n <= p.N - kVecSize; n += kVecSize) {
                fVec s0 = at::vec::fmadd(fVec::loadu(state_row + n), vdecay, vdx * fVec::loadu(B_f + n));
                if constexpr (!kDisableUpdate) {
                  s0.store(state_row + n);
                }
                vacc0 = at::vec::fmadd(s0, fVec::loadu(C_f + n), vacc0);
              }
              for (; n < p.N; ++n) {
                const float s = state_row[n] * decay + dx * B_f[n];
                if constexpr (!kDisableUpdate) {
                  state_row[n] = s;
                }
                acc += s * C_f[n];
              }
            } else {
#pragma GCC unroll 4
              for (; n <= p.N - 2 * kVecSize; n += 2 * kVecSize) {
                auto [st0, st1] = load_float_vec2(state_row + n);
                fVec s0 = at::vec::fmadd(st0, vdecay, vdx * fVec::loadu(B_f + n));
                fVec s1 = at::vec::fmadd(st1, vdecay, vdx * fVec::loadu(B_f + n + kVecSize));
                if constexpr (!kDisableUpdate) {
                  store_float_vec2(state_row + n, s0, s1);
                }
                vacc0 = at::vec::fmadd(s0, fVec::loadu(C_f + n), vacc0);
                vacc1 = at::vec::fmadd(s1, fVec::loadu(C_f + n + kVecSize), vacc1);
              }
              for (; n < p.N; ++n) {
                const float s = static_cast<float>(state_row[n]) * decay + dx * B_f[n];
                if constexpr (!kDisableUpdate) {
                  state_row[n] = static_cast<state_t>(s);
                }
                acc += s * C_f[n];
              }
            }

            acc += vec_reduce_sum(vacc0 + vacc1);
            if (p.D != nullptr) {
              acc += xv * p.D[h * p.D_strideH + d * p.D_strideD];
            }
            if (z != nullptr) {
              const float gate = static_cast<float>(z[b * p.z_strideB + h * p.z_strideH + d * p.z_strideD]);
              acc *= gate / (1.f + std::exp(-gate));
            }
            out[b * p.out_strideB + h * p.out_strideH + d * p.out_strideD] = static_cast<act_t>(acc);
          }
        } else {
          for (int64_t d = d_start; d < d_end; ++d) {
            state_t* __restrict__ state_row = state_head + d * p.state_strideD;
            float* __restrict__ work_row = row;
            if constexpr (std::is_same_v<state_t, float>) {
              if constexpr (!kDisableUpdate) {
                work_row = state_row;
              } else {
                std::copy_n(state_row, p.N, work_row);
              }
            } else {
              copy_stub<state_t>(work_row, state_row, p.N);
            }
            const float* __restrict__ A_row = p.A + h * p.A_strideH + d * p.A_strideD;
            const float bias = p.dt_bias != nullptr ? p.dt_bias[h * p.bias_strideH + d * p.bias_strideD] : 0.f;

            for (int64_t t = 0; t < p.T; ++t) {
              const act_t* __restrict__ B_row = Bm + b * p.B_strideB + t * p.B_strideT + g * p.B_strideG;
              const act_t* __restrict__ C_row = Cm + b * p.C_strideB + t * p.C_strideT + g * p.C_strideG;
              float delta =
                  static_cast<float>(dt[b * p.dt_strideB + t * p.dt_strideT + h * p.dt_strideH + d * p.dt_strideD]) +
                  bias;
              if (p.dt_softplus) {
                delta = fast_softplus(delta);
              }
              const float xv =
                  static_cast<float>(x[b * p.x_strideB + t * p.x_strideT + h * p.x_strideH + d * p.x_strideD]);
              const float dx = delta * xv;
              const fVec vdx(dx);
              fVec vacc0(0.f);
              fVec vacc1(0.f);
              float acc = 0.f;
              int64_t n = 0;
              if (p.A_tied) {
                const float decay = std::exp(delta * A_row[0]);
                const fVec vdecay(decay);
                for (; n <= p.N - 2 * kVecSize; n += 2 * kVecSize) {
                  auto [b0, b1] = load_float_vec2(B_row + n);
                  auto [c0, c1] = load_float_vec2(C_row + n);
                  fVec s0 = at::vec::fmadd(fVec::loadu(work_row + n), vdecay, vdx * b0);
                  fVec s1 = at::vec::fmadd(fVec::loadu(work_row + n + kVecSize), vdecay, vdx * b1);
                  s0.store(work_row + n);
                  s1.store(work_row + n + kVecSize);
                  vacc0 = at::vec::fmadd(s0, c0, vacc0);
                  vacc1 = at::vec::fmadd(s1, c1, vacc1);
                }
                for (; n < p.N; ++n) {
                  work_row[n] = work_row[n] * decay + dx * static_cast<float>(B_row[n]);
                  acc += work_row[n] * static_cast<float>(C_row[n]);
                }
              } else {
                const fVec vdelta(delta);
                for (; n <= p.N - 2 * kVecSize; n += 2 * kVecSize) {
                  auto [b0, b1] = load_float_vec2(B_row + n);
                  auto [c0, c1] = load_float_vec2(C_row + n);
                  fVec d0 = (vdelta * fVec::loadu(A_row + n)).exp_u20();
                  fVec d1 = (vdelta * fVec::loadu(A_row + n + kVecSize)).exp_u20();
                  fVec s0 = at::vec::fmadd(fVec::loadu(work_row + n), d0, vdx * b0);
                  fVec s1 = at::vec::fmadd(fVec::loadu(work_row + n + kVecSize), d1, vdx * b1);
                  s0.store(work_row + n);
                  s1.store(work_row + n + kVecSize);
                  vacc0 = at::vec::fmadd(s0, c0, vacc0);
                  vacc1 = at::vec::fmadd(s1, c1, vacc1);
                }
                for (; n < p.N; ++n) {
                  work_row[n] = work_row[n] * std::exp(delta * A_row[n]) + dx * static_cast<float>(B_row[n]);
                  acc += work_row[n] * static_cast<float>(C_row[n]);
                }
              }
              acc += vec_reduce_sum(vacc0 + vacc1);
              if (p.D != nullptr) {
                acc += xv * p.D[h * p.D_strideH + d * p.D_strideD];
              }
              if (z != nullptr) {
                const float gate =
                    static_cast<float>(z[b * p.z_strideB + t * p.z_strideT + h * p.z_strideH + d * p.z_strideD]);
                acc *= gate / (1.f + std::exp(-gate));
              }
              out[b * p.out_strideB + t * p.out_strideT + h * p.out_strideH + d * p.out_strideD] =
                  static_cast<act_t>(acc);
            }
            if constexpr (!kDisableUpdate && !std::is_same_v<state_t, float>) {
              copy_stub<state_t>(state_row, work_row, p.N);
            }
          }
        }
      }
      data_index_step(b, p.Bs, h, p.H, db, DB);
    }
  });
}

}  // anonymous namespace

// Selective state update (decode):
//   s = s * exp(dt * A) + dt * x * B; y = (s * C).sum(-1) + D * x; y *= silu(z)
// state : [slots, heads, dim, dstate] (last-dim contiguous, fp32/bf16/fp16)
// x, dt, z, out : [batch, time, heads, dim] (strided, fp32/bf16/fp16)
// B, C  : [batch, time, groups, dstate] (last-dim contiguous, strided outer dims)
// A     : [heads, dim, dstate] (strided or expanded)
at::Tensor selective_state_update_cpu(
    at::Tensor& state,
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& dt_bias,
    bool dt_softplus,
    const std::optional<at::Tensor>& state_batch_indices,
    int64_t pad_slot_id,
    bool disable_state_update,
    const std::optional<at::Tensor>& out) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(state);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(B);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(C);
  CHECK_DIM(4, state);
  CHECK_DIM(4, x);
  CHECK_DIM(3, A);
  CHECK_DIM(4, B);
  TORCH_CHECK(dt.sizes() == x.sizes(), "dt must have the same shape as x");
  TORCH_CHECK(C.sizes() == B.sizes(), "B and C must have the same shape");

  const int64_t Bs = x.size(0);
  const int64_t T = x.size(1);
  const int64_t H = x.size(2);
  const int64_t Dm = x.size(3);
  const int64_t N = state.size(3);
  const int64_t G = B.size(2);
  TORCH_CHECK(H % G == 0, "heads must be divisible by groups");
  TORCH_CHECK(state.size(1) == H && state.size(2) == Dm, "state shape does not match x");
  TORCH_CHECK(A.sizes() == at::IntArrayRef({H, Dm, N}), "A shape does not match state");
  TORCH_CHECK(B.size(0) == Bs && B.size(1) == T && B.size(3) == N, "B shape does not match x/state");
  if (state_batch_indices.has_value()) {
    TORCH_CHECK(state_batch_indices->numel() == Bs, "state_batch_indices must have one entry per batch");
  }

  const auto act_dtype = x.scalar_type();
  TORCH_CHECK(
      act_dtype == at::kFloat || act_dtype == at::kBFloat16 || act_dtype == at::kHalf,
      "x must be float32, bfloat16 or float16");

  auto output = out.has_value() ? *out : at::empty_like(x);
  TORCH_CHECK(output.sizes() == x.sizes(), "out must have the same shape as x");
  if (Bs == 0 || T == 0) {
    return output;
  }

  // Avoid unnecessary copies: keep strided views in place and only cast on dtype mismatch.
  auto dt_a = dt.scalar_type() == act_dtype ? dt : dt.to(act_dtype);
  auto B_a = B.scalar_type() == act_dtype ? B : B.to(act_dtype);
  auto C_a = C.scalar_type() == act_dtype ? C : C.to(act_dtype);
  auto z_a = z.has_value() ? (z->scalar_type() == act_dtype ? *z : z->to(act_dtype)) : at::Tensor();
  auto A_f = A.scalar_type() == at::kFloat ? A : A.to(at::kFloat);
  const bool A_tied = A_f.stride(1) == 0 && A_f.stride(2) == 0;
  if (!A_tied && A_f.stride(2) != 1) {
    A_f = A_f.contiguous();
  }
  auto D_f = D.has_value() ? (D->scalar_type() == at::kFloat ? *D : D->to(at::kFloat)) : at::Tensor();
  auto bias_f =
      dt_bias.has_value() ? (dt_bias->scalar_type() == at::kFloat ? *dt_bias : dt_bias->to(at::kFloat)) : at::Tensor();
  auto out_a = output.scalar_type() == act_dtype ? output : output.to(act_dtype);

  at::Tensor indices_t;
  bool indices_is_i32 = false;
  if (state_batch_indices.has_value()) {
    const auto idx_st = state_batch_indices->scalar_type();
    if (idx_st == at::kInt && state_batch_indices->is_contiguous()) {
      indices_t = *state_batch_indices;
      indices_is_i32 = true;
    } else if (idx_st == at::kLong && state_batch_indices->is_contiguous()) {
      indices_t = *state_batch_indices;
    } else {
      indices_t = state_batch_indices->to(at::kLong).contiguous();
    }
  }

  // Use stack scratch for N <= 256; only reserve cpu::Workspace for unusually large N.
  constexpr int64_t kStackMaxN = 256;
  const int64_t scratch_stride = div_up(N, int64_t(16)) * 16;
  cpu::Workspace ws;
  float* ws_scratch = nullptr;
  if (N > kStackMaxN) {
    ws_scratch = ws.alloc<float>(static_cast<int64_t>(at::get_num_threads()) * scratch_stride * 3);
  }

  SsuParams p;
  p.Bs = Bs;
  p.T = T;
  p.H = H;
  p.Dm = Dm;
  p.G = G;
  p.N = N;
  p.num_slots = state.size(0);
  p.pad_slot_id = pad_slot_id;
  p.state_strideS = state.stride(0);
  p.state_strideH = state.stride(1);
  p.state_strideD = state.stride(2);
  p.out_strideB = out_a.stride(0);
  p.out_strideT = out_a.stride(1);
  p.out_strideH = out_a.stride(2);
  p.out_strideD = out_a.stride(3);
  p.x_strideB = x.stride(0);
  p.x_strideT = x.stride(1);
  p.x_strideH = x.stride(2);
  p.x_strideD = x.stride(3);
  p.dt_strideB = dt_a.stride(0);
  p.dt_strideT = dt_a.stride(1);
  p.dt_strideH = dt_a.stride(2);
  p.dt_strideD = dt_a.stride(3);
  p.A_strideH = A_f.stride(0);
  p.A_strideD = A_f.stride(1);
  p.B_strideB = B_a.stride(0);
  p.B_strideT = B_a.stride(1);
  p.B_strideG = B_a.stride(2);
  p.C_strideB = C_a.stride(0);
  p.C_strideT = C_a.stride(1);
  p.C_strideG = C_a.stride(2);
  p.A = A_f.data_ptr<float>();
  p.dt_softplus = dt_softplus;
  p.A_tied = A_tied;
  if (indices_t.defined()) {
    if (indices_is_i32) {
      p.indices_i32 = indices_t.data_ptr<int32_t>();
    } else {
      p.indices_i64 = indices_t.data_ptr<int64_t>();
    }
  }
  if (D.has_value()) {
    p.D = D_f.data_ptr<float>();
    p.D_strideH = D_f.stride(0);
    p.D_strideD = D_f.stride(1);
  }
  if (z.has_value()) {
    p.z_strideB = z_a.stride(0);
    p.z_strideT = z_a.stride(1);
    p.z_strideH = z_a.stride(2);
    p.z_strideD = z_a.stride(3);
  }
  if (dt_bias.has_value()) {
    p.dt_bias = bias_f.data_ptr<float>();
    p.bias_strideH = bias_f.stride(0);
    p.bias_strideD = bias_f.stride(1);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, state.scalar_type(), "selective_state_update_cpu", [&] {
    using state_t = scalar_t;
    AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, act_dtype, "selective_state_update_cpu_act", [&] {
      AT_DISPATCH_BOOL(disable_state_update, kDisableUpdate, [&] {
        selective_state_update_kernel_impl<state_t, scalar_t, kDisableUpdate>(
            state.data_ptr<state_t>(),
            out_a.data_ptr<scalar_t>(),
            x.data_ptr<scalar_t>(),
            dt_a.data_ptr<scalar_t>(),
            B_a.data_ptr<scalar_t>(),
            C_a.data_ptr<scalar_t>(),
            z.has_value() ? z_a.data_ptr<scalar_t>() : nullptr,
            p,
            ws_scratch,
            scratch_stride);
      });
    });
  });

  if (!out_a.is_same(output)) {
    output.copy_(out_a);
  }
  return output;
}

namespace {

// Returns true when a 4D [Bs, T_len, M, K] tensor can be indexed as [T_total, M, K] with
// token stride `t.stride(1)` and contiguous inner [M, K] (holds for torch.split views).
inline bool is_token_strided_4d(const at::Tensor& t) {
  const int64_t Bs = t.size(0);
  const int64_t T_len = t.size(1);
  const int64_t M = t.size(2);
  const int64_t K = t.size(3);
  if (t.stride(3) != 1 || (M > 1 && t.stride(2) != K)) {
    return false;
  }
  if (Bs > 1 && t.stride(0) != T_len * t.stride(1)) {
    return false;
  }
  return true;
}

inline bool is_token_strided_3d(const at::Tensor& t) {
  const int64_t Bs = t.size(0);
  const int64_t T_len = t.size(1);
  if (Bs > 1 && t.stride(0) != T_len * t.stride(1)) {
    return false;
  }
  return true;
}

// Shared launcher for dense [Bs, T, ...] and packed varlen [1, T, ...] scans.
// Returns (output, final_states [S, H, P, N], req_states [R, H, P, N]).
std::tuple<at::Tensor, at::Tensor, at::Tensor> mamba_chunk_scan_varlen_launch(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    int64_t L,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<at::Tensor>& initial_states,
    const at::Tensor& cu,
    const at::Tensor& req_seq,
    const at::Tensor& req_pos,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    const std::optional<at::ScalarType>& state_dtype,
    const std::optional<at::Tensor>& out) {
  const auto dtype = x.scalar_type();
  const int64_t T = x.size(0) * x.size(1);
  const int64_t H = x.size(2);
  const int64_t P = x.size(3);
  const int64_t G = B.size(2);
  const int64_t N = B.size(3);
  const int64_t S = cu.numel() - 1;
  const int64_t R = req_seq.defined() ? req_seq.numel() : 0;

  // Keep strided views directly (e.g. torch.split from fused in_proj) without copying.
  auto x_v = is_token_strided_4d(x) ? x : x.contiguous();
  auto B_v = (B.scalar_type() == dtype && is_token_strided_4d(B)) ? B : B.to(dtype).contiguous();
  auto C_v = (C.scalar_type() == dtype && is_token_strided_4d(C)) ? C : C.to(dtype).contiguous();
  auto z_v = z.has_value() ? ((z->scalar_type() == dtype && is_token_strided_4d(*z)) ? *z : z->to(dtype).contiguous())
                           : at::Tensor();

  auto output = out.has_value() ? *out : at::empty_like(x);
  const bool direct_out = output.scalar_type() == dtype && is_token_strided_4d(output);
  auto out_buf = direct_out ? output : at::empty_like(x_v);

  const bool dt_direct_scalar = (dt.scalar_type() == dtype) && is_token_strided_3d(dt);
  const bool dt_direct_float = (dt.scalar_type() == at::kFloat) && is_token_strided_3d(dt);
  auto dt_v = (dt_direct_scalar || dt_direct_float) ? dt : dt.to(at::kFloat).contiguous();
  const bool dt_is_float = (dt_v.scalar_type() == at::kFloat);

  auto A_f = (A.scalar_type() == at::kFloat && A.is_contiguous()) ? A : A.to(at::kFloat).contiguous();
  auto D_f = D.has_value()
                 ? ((D->scalar_type() == at::kFloat && D->is_contiguous()) ? *D : D->to(at::kFloat).contiguous())
                 : at::Tensor();
  auto bias_f = dt_bias.has_value() ? ((dt_bias->scalar_type() == at::kFloat && dt_bias->is_contiguous())
                                           ? *dt_bias
                                           : dt_bias->to(at::kFloat).contiguous())
                                    : at::Tensor();
  auto init_f = initial_states.has_value()
                    ? ((initial_states->scalar_type() == at::kFloat && initial_states->is_contiguous())
                           ? *initial_states
                           : initial_states->to(at::kFloat).contiguous())
                    : at::Tensor();

  auto cu_c = (cu.scalar_type() == at::kLong && cu.is_contiguous()) ? cu : cu.to(at::kLong).contiguous();
  const int64_t* cu_ptr = cu_c.data_ptr<int64_t>();
  TORCH_CHECK(S >= 0 && cu_ptr[0] == 0 && cu_ptr[S] == T, "cu_seqlens must start at 0 and end at total tokens");

  auto float_options = x_v.options().dtype(at::kFloat);
  auto final_f = at::empty({S, H, P, N}, float_options);
  auto req_f = at::empty({R, H, P, N}, float_options);
  const auto result_type = state_dtype.value_or(C.scalar_type());

  // Compute chunk boundaries on stack/small vector first to determine NCt before workspace allocation.
  std::vector<int64_t> chunk_start_vec(S + 1);
  chunk_start_vec[0] = 0;
  for (int64_t s = 0; s < S; ++s) {
    const int64_t len = cu_ptr[s + 1] - cu_ptr[s];
    TORCH_CHECK(len >= 0, "cu_seqlens must be non-decreasing");
    chunk_start_vec[s + 1] = chunk_start_vec[s] + div_up(len, L);
  }
  if (R > 0) {
    const int64_t* rs = req_seq.data_ptr<int64_t>();
    const int64_t* rp = req_pos.data_ptr<int64_t>();
    for (int64_t q = 0; q < R; ++q) {
      TORCH_CHECK(
          rp[q] >= cu_ptr[rs[q]] && rp[q] <= cu_ptr[rs[q] + 1], "state_pos must lie within its sequence [start, end]");
    }
  }
  const int64_t NCt = chunk_start_vec[S];

  if (NCt == 0) {
    final_f.copy_(init_f.defined() ? init_f : at::zeros_like(final_f));
    if (R > 0) {
      req_f.copy_(final_f.index_select(0, req_seq));
    }
    if (!direct_out) {
      output.copy_(out_buf);
    }
    return {output, final_f.to(result_type), req_f.to(result_type)};
  }

  const int64_t num_threads = at::get_num_threads();
  const int64_t HG = H / G;

  // Use fused single-pass scan when R == 0, [S, H] saturates cores, and splitting along H
  // does not multiply redundant group-shared B^T / CB recomputation vs 3-stage.
  const int64_t HB_3stage_raw = std::min(HG, std::max(int64_t(1), div_up(num_threads, std::max(int64_t(1), NCt * G))));
  const int64_t HB_fused_raw = std::min(HG, std::max(int64_t(1), div_up(num_threads, std::max(int64_t(1), S * G))));
  const int64_t HB_size_fused = div_up(HG, HB_fused_raw);
  const int64_t HB_fused = div_up(HG, HB_size_fused);
  const int64_t HB_3stage = div_up(HG, div_up(HG, HB_3stage_raw));
  const bool use_fused = (R == 0) && (S * H * 4 >= num_threads * 3) && (HB_fused <= HB_3stage * 2);

  const bool has_D = D_f.defined();
  const bool D_is_scalar = !(has_D && D_f.dim() == 2);
  const bool has_z = z_v.defined();

  SsdScanParams p;
  p.S = S;
  p.NCt = NCt;
  p.R = R;
  p.H = H;
  p.P = P;
  p.G = G;
  p.N = N;
  p.L = L;
  p.out_strideT = out_buf.stride(1);
  p.x_strideT = x_v.stride(1);
  p.B_strideT = B_v.stride(1);
  p.C_strideT = C_v.stride(1);
  p.z_strideT = has_z ? z_v.stride(1) : 0;
  p.dt_strideT = dt_v.stride(1);
  p.dt_strideH = dt_v.stride(2);
  p.D_head_stride = (has_D && D_f.dim() == 2) ? P : 1;
  p.dt = dt_v.data_ptr();
  p.A = A_f.data_ptr<float>();
  p.D = has_D ? D_f.data_ptr<float>() : nullptr;
  p.dt_bias = bias_f.defined() ? bias_f.data_ptr<float>() : nullptr;
  p.init = init_f.defined() ? init_f.data_ptr<float>() : nullptr;
  p.cu_seqlens = cu_ptr;
  p.chunk_start = chunk_start_vec.data();
  p.req_seq = R > 0 ? req_seq.data_ptr<int64_t>() : nullptr;
  p.req_pos = R > 0 ? req_pos.data_ptr<int64_t>() : nullptr;
  p.dt_min = static_cast<float>(dt_min);
  p.dt_max = static_cast<float>(dt_max);
  p.dt_is_float = dt_is_float;
  p.dt_softplus = dt_softplus;
  p.D_is_scalar = D_is_scalar;

  AT_DISPATCH_REDUCED_FLOATING_TYPES(dtype, "mamba_chunk_scan_combined_cpu", [&] {
    cpu::Workspace ws;
    SsdScanWork<scalar_t> work;
    work.allocate(ws, num_threads, p, use_fused, use_fused ? HB_size_fused : 1);

    if (use_fused) {
      mamba_chunk_scan_fused_impl<scalar_t>(
          out_buf.data_ptr<scalar_t>(),
          final_f.data_ptr<float>(),
          x_v.data_ptr<scalar_t>(),
          B_v.data_ptr<scalar_t>(),
          C_v.data_ptr<scalar_t>(),
          has_z ? z_v.data_ptr<scalar_t>() : nullptr,
          p,
          work,
          HB_fused,
          HB_size_fused);
    } else {
      for (int64_t s = 0; s < S; ++s) {
        std::fill(work.chunk_seq + chunk_start_vec[s], work.chunk_seq + chunk_start_vec[s + 1], s);
      }
      p.chunk_seq = work.chunk_seq;

      mamba_chunk_scan_3stage_impl<scalar_t>(
          out_buf.data_ptr<scalar_t>(),
          final_f.data_ptr<float>(),
          R > 0 ? req_f.data_ptr<float>() : nullptr,
          x_v.data_ptr<scalar_t>(),
          B_v.data_ptr<scalar_t>(),
          C_v.data_ptr<scalar_t>(),
          has_z ? z_v.data_ptr<scalar_t>() : nullptr,
          p,
          work);
    }
  });

  if (!direct_out) {
    output.copy_(out_buf);
  }
  return {output, final_f.to(result_type), req_f.to(result_type)};
}

void check_scan_inputs(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    int64_t chunk_size,
    const std::optional<at::Tensor>& D) {
  CHECK_DIM(4, x);
  TORCH_CHECK(chunk_size > 0, "chunk_size must be positive");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf, "x must be bfloat16 or float16 on CPU");
  TORCH_CHECK(dt.sizes() == at::IntArrayRef({x.size(0), x.size(1), x.size(2)}), "dt shape does not match x");
  TORCH_CHECK(B.dim() == 4 && C.sizes() == B.sizes(), "B and C must have shape [batch, time, groups, dstate]");
  TORCH_CHECK(B.size(0) == x.size(0) && B.size(1) == x.size(1), "B shape does not match x");
  TORCH_CHECK(x.size(2) % B.size(2) == 0, "heads must be divisible by groups");
  TORCH_CHECK(B.size(3) % 2 == 0, "dstate must be even");
  TORCH_CHECK(A.numel() == x.size(2), "A must have one value per head");
  if (D.has_value()) {
    const int64_t H = x.size(2);
    const int64_t P = x.size(3);
    TORCH_CHECK(
        D->sizes() == at::IntArrayRef({H}) || D->sizes() == at::IntArrayRef({H, P}),
        "D must be [heads] or [heads, dim]");
  }
}

}  // anonymous namespace

// Dense chunked SSD scan:
// x, z, out : [batch, seqlen, heads, headdim] (bf16/fp16)
// dt        : [batch, seqlen, heads] (bf16/fp16/fp32)
// B, C      : [batch, seqlen, groups, dstate] (bf16/fp16)
// A, dt_bias: [heads], D: [heads] or [heads, headdim], initial_states: [batch, heads, headdim, dstate]
std::tuple<at::Tensor, at::Tensor> mamba_chunk_scan_combined_cpu(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    int64_t chunk_size,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<at::Tensor>& initial_states,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    const std::optional<at::ScalarType>& state_dtype,
    const std::optional<at::Tensor>& out) {
  check_scan_inputs(x, dt, A, B, C, chunk_size, D);
  const int64_t Bs = x.size(0);
  const int64_t T = x.size(1);
  if (initial_states.has_value()) {
    TORCH_CHECK(
        initial_states->sizes() == at::IntArrayRef({Bs, x.size(2), x.size(3), B.size(3)}),
        "initial_states shape mismatch");
  }

  auto cu = at::arange(Bs + 1, at::TensorOptions().dtype(at::kLong)).mul_(T);
  auto [output, final_state, req_state] = mamba_chunk_scan_varlen_launch(
      x,
      dt,
      A,
      B,
      C,
      chunk_size,
      D,
      z,
      dt_bias,
      initial_states,
      cu,
      at::Tensor(),
      at::Tensor(),
      dt_softplus,
      dt_min,
      dt_max,
      state_dtype,
      out);
  return {output, final_state};
}

// Packed varlen chunked SSD scan:
// x, z, out  : [1, total_tokens, heads, headdim] (bf16/fp16)
// dt         : [1, total_tokens, heads] (bf16/fp16/fp32)
// B, C       : [1, total_tokens, groups, dstate] (bf16/fp16)
// cu_seqlens : [num_seqs + 1], initial_states: [num_seqs, heads, headdim, dstate]
// returns (out, final_states [num_seqs, H, P, N], req_states [R, H, P, N])
std::tuple<at::Tensor, at::Tensor, at::Tensor> mamba_chunk_scan_combined_varlen_cpu(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    int64_t chunk_size,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& z,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<at::Tensor>& initial_states,
    const at::Tensor& cu_seqlens,
    const std::optional<at::Tensor>& state_seq_idx,
    const std::optional<at::Tensor>& state_pos,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    const std::optional<at::ScalarType>& state_dtype,
    const std::optional<at::Tensor>& out) {
  check_scan_inputs(x, dt, A, B, C, chunk_size, D);
  TORCH_CHECK(x.size(0) == 1, "varlen scan expects batch == 1");
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.numel() >= 1, "cu_seqlens must be 1D [num_seqs + 1]");
  TORCH_CHECK(state_seq_idx.has_value() == state_pos.has_value(), "state_seq_idx and state_pos must be given together");
  const int64_t S = cu_seqlens.numel() - 1;
  if (initial_states.has_value()) {
    TORCH_CHECK(
        initial_states->sizes() == at::IntArrayRef({S, x.size(2), x.size(3), B.size(3)}),
        "initial_states shape mismatch");
  }

  at::Tensor req_seq, req_pos;
  if (state_seq_idx.has_value()) {
    TORCH_CHECK(state_seq_idx->numel() == state_pos->numel(), "state_seq_idx and state_pos size mismatch");
    req_seq = state_seq_idx->to(at::kLong).contiguous();
    req_pos = state_pos->to(at::kLong).contiguous();
    if (req_seq.numel() > 0) {
      TORCH_CHECK(
          req_seq.min().item<int64_t>() >= 0 && req_seq.max().item<int64_t>() < S, "state_seq_idx out of range");
    }
  }

  return mamba_chunk_scan_varlen_launch(
      x,
      dt,
      A,
      B,
      C,
      chunk_size,
      D,
      z,
      dt_bias,
      initial_states,
      cu_seqlens,
      req_seq,
      req_pos,
      dt_softplus,
      dt_min,
      dt_max,
      state_dtype,
      out);
}
