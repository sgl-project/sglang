// Fused QSA (Qwen4-Exp sparse attention) indexer-prep kernels.
// Outputs are bit-identical to the eager bf16/fp16 aten chain, mirrored step by step.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>
#ifdef USE_ROCM
#include <sgl_kernel/quantization/fp8.cuh>
#endif

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace sglang {

/// \brief Round a float to the storage dtype and back (one eager aten step).
/// The inline cvt keeps nvcc from folding the round-trip away: every eager
/// bf16/fp16 aten op rounds its result, and this kernel must round likewise.
template <typename T>
SGL_DEVICE float eager_round(float x) {
  return static_cast<float>(DTypeTrait<T>::from(x));
}

template <>
SGL_DEVICE float eager_round<bf16_t>(float x) {
#ifndef USE_ROCM
  uint16_t u;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(u) : "f"(x));
  return __bfloat162float(__ushort_as_bfloat16(u));
#else
  return static_cast<float>(DTypeTrait<bf16_t>::from(x));
#endif
}

template <>
SGL_DEVICE float eager_round<fp16_t>(float x) {
#ifndef USE_ROCM
  uint16_t u;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(x));
  return __ushort_as_half(u);
#else
  return static_cast<float>(DTypeTrait<fp16_t>::from(x));
#endif
}

/// \brief Convert a value computed in the compute dtype to the cache storage
/// dtype. Identity when both agree. The fp8 compressed cache takes a plain
/// e4m3 cast with no scale, as the row is RMSNormed before it gets here.
template <typename TOut, typename T>
SGL_DEVICE TOut qsa_storage_cast(T value) {
  if constexpr (std::is_same_v<TOut, T>) {
    return value;
  } else {
#ifdef USE_ROCM
    // fp8_e4m3_t is a plain uint8_t on ROCm, so DTypeTrait<TOut>::from would be an
    // integer conversion. Encode OCP e4m3 instead: v_cvt_pk_fp8_f32 (RNE) where the
    // arch has it, clamped like the shared fp8 helper since it does not saturate.
    static_assert(std::is_same_v<TOut, fp8_e4m3_t>, "ROCm QSA indexer cache: T or e4m3");
    const float f = static_cast<float>(value);
#if defined(__gfx1250__) || defined(__gfx950__) || defined(__gfx1200__) || defined(__gfx1201__)
    const float v = isnan(f) ? f : fmaxf(fminf(f, kFP8E4M3Max), -kFP8E4M3Max);
    return static_cast<TOut>(__builtin_amdgcn_cvt_pk_fp8_f32(v, v, 0, false) & 0xFF);
#else
    return device::fp8::cvt_float_to_fp8_e4m3</*kPreserveNaN=*/true>(f);
#endif
#else
    return DTypeTrait<TOut>::from(static_cast<float>(value));
#endif
  }
}

/**
 * \brief Apply (M)RoPE to a normed row staged in shared memory.
 *
 * Reproduces the eager `get_cos_sin_with_position` + `apply_rotary_emb` chain:
 * `axis_map[i]` selects which position axis feeds pair index i (plain RoPE
 * uses all-zero maps; Qwen interleaved/sectioned MRoPE maps are built on the
 * host). The cos/sin cache row is [cos(half), sin(half)] of width rotary_dim.
 *
 * \tparam T          Compute/ring element type: bf16_t | fp16_t.
 * \tparam TOut       Destination storage type: T, or fp8_e4m3_t for the fp8 compressed cache.
 * \tparam kHeadDim   Compile-time head dimension (multiple of 32).
 * \tparam kIsNeox    true -> NeoX pairing (d, d+half); false -> GPT-J (2i, 2i+1).
 * \param smem_row    Normed row [kHeadDim], one warp cooperates.
 * \param out_row     Destination row [kHeadDim].
 * \param cos_sin_cache [num_positions, rotary_dim] fp32 cache.
 * \param axis_map    [rotary_dim/2] int32 position-axis selector per pair.
 * \param pos         Resolved per-axis positions for this token (>= 3 entries).
 * \param rotary_dim  Rotated prefix length; tail dims pass through.
 */
template <typename T, typename TOut, int kHeadDim, bool kIsNeox>
SGL_DEVICE void qsa_mrope_apply(
    const T* __restrict__ smem_row,
    TOut* __restrict__ out_row,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ axis_map,
    const int64_t* pos,
    const int32_t rotary_dim) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using out_vec_t = AlignedVector<TOut, kPerLane>;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const int32_t half = rotary_dim / 2;

  out_vec_t ov;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int32_t d = static_cast<int32_t>(lane * kPerLane) + i;
    T o;
    if constexpr (kIsNeox) {
      if (d < half) {
        const int32_t p = d + half;
        const float* row = cos_sin_cache + pos[axis_map[d]] * rotary_dim;
        const float c = eager_round<T>(row[d]);
        const float s = eager_round<T>(row[half + d]);
        const float nd = static_cast<float>(smem_row[d]);
        const float np = static_cast<float>(smem_row[p]);
        o = DTypeTrait<T>::from(eager_round<T>(nd * c) - eager_round<T>(np * s));
      } else if (d < rotary_dim) {
        const int32_t p = d - half;
        const float* row = cos_sin_cache + pos[axis_map[p]] * rotary_dim;
        const float c = eager_round<T>(row[p]);
        const float s = eager_round<T>(row[half + p]);
        const float nd = static_cast<float>(smem_row[d]);
        const float np = static_cast<float>(smem_row[p]);
        o = DTypeTrait<T>::from(eager_round<T>(nd * c) + eager_round<T>(np * s));
      } else {
        o = smem_row[d];
      }
    } else {
      if (d < rotary_dim) {
        const int32_t p = d / 2;
        const float* row = cos_sin_cache + pos[axis_map[p]] * rotary_dim;
        const float c = eager_round<T>(row[p]);
        const float s = eager_round<T>(row[half + p]);
        const int32_t q = (d % 2 == 0) ? d + 1 : d - 1;
        const float nd = static_cast<float>(smem_row[d]);
        const float nq = static_cast<float>(smem_row[q]);
        const float t1 = eager_round<T>(nd * c);
        const float t2 = eager_round<T>(nq * s);
        o = DTypeTrait<T>::from((d % 2 == 0) ? t1 - t2 : t1 + t2);
      } else {
        o = smem_row[d];
      }
    }
    ov[i] = qsa_storage_cast<TOut>(o);
  }
  ov.store(out_row, lane);  // offset is in vector units
}

/// \brief `qsa_mrope_apply` in three steps, so that its dependent loads can be
/// issued early: the lane's `axis_map` entries (position independent), then its
/// cos/sin values for given positions, then the rotation (same arithmetic).
template <int kHeadDim, bool kIsNeox>
SGL_DEVICE int32_t qsa_mrope_pair(int32_t d, int32_t rotary_dim) {
  if constexpr (kIsNeox) {
    return d < rotary_dim / 2 ? d : d - rotary_dim / 2;
  } else {
    return d / 2;
  }
}

template <int kHeadDim, bool kIsNeox>
SGL_DEVICE void qsa_mrope_load_axes(
    const int32_t* __restrict__ axis_map, const int32_t rotary_dim, int32_t (&ax)[kHeadDim / device::kWarpThreads]) {
  constexpr int kPerLane = kHeadDim / device::kWarpThreads;
  const uint32_t lane = threadIdx.x % device::kWarpThreads;
  // Loads outside lane-dependent branches (clamped index), so they issue together.
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int32_t d = static_cast<int32_t>(lane * kPerLane) + i;
    const bool rot = d < rotary_dim;
    const int32_t a = axis_map[rot ? qsa_mrope_pair<kHeadDim, kIsNeox>(d, rotary_dim) : 0];
    ax[i] = rot ? a : 0;
  }
}

template <typename T, int kHeadDim, bool kIsNeox>
SGL_DEVICE void qsa_mrope_load_coef(
    const float* __restrict__ cos_sin_cache,
    const int32_t (&ax)[kHeadDim / device::kWarpThreads],
    const int64_t pos0,
    const int64_t pos1,
    const int64_t pos2,
    const int32_t rotary_dim,
    float (&c)[kHeadDim / device::kWarpThreads],
    float (&s)[kHeadDim / device::kWarpThreads]) {
  constexpr int kPerLane = kHeadDim / device::kWarpThreads;
  const uint32_t lane = threadIdx.x % device::kWarpThreads;
  const int32_t half = rotary_dim / 2;
  // Lanes past rotary_dim read pair 0 of the axis-0 row (a valid address); the
  // rotation passes those dims through without using c / s. No lane-dependent
  // branch here, so the loads issue together.
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int32_t d = static_cast<int32_t>(lane * kPerLane) + i;
    const int32_t p = d < rotary_dim ? qsa_mrope_pair<kHeadDim, kIsNeox>(d, rotary_dim) : 0;
    const int64_t ps = ax[i] == 0 ? pos0 : (ax[i] == 1 ? pos1 : pos2);
    const float* row = cos_sin_cache + ps * rotary_dim;
    c[i] = eager_round<T>(row[p]);
    s[i] = eager_round<T>(row[half + p]);
  }
}

template <typename T, typename TOut, int kHeadDim, bool kIsNeox>
SGL_DEVICE void qsa_mrope_apply_coef(
    const T* __restrict__ smem_row,
    TOut* __restrict__ out_row,
    const float (&c)[kHeadDim / device::kWarpThreads],
    const float (&s)[kHeadDim / device::kWarpThreads],
    const int32_t rotary_dim) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using out_vec_t = AlignedVector<TOut, kPerLane>;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const int32_t half = rotary_dim / 2;

  out_vec_t ov;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int32_t d = static_cast<int32_t>(lane * kPerLane) + i;
    T o;
    if constexpr (kIsNeox) {
      if (d < half) {
        const float nd = static_cast<float>(smem_row[d]);
        const float np = static_cast<float>(smem_row[d + half]);
        o = DTypeTrait<T>::from(eager_round<T>(nd * c[i]) - eager_round<T>(np * s[i]));
      } else if (d < rotary_dim) {
        const float nd = static_cast<float>(smem_row[d]);
        const float np = static_cast<float>(smem_row[d - half]);
        o = DTypeTrait<T>::from(eager_round<T>(nd * c[i]) + eager_round<T>(np * s[i]));
      } else {
        o = smem_row[d];
      }
    } else {
      if (d < rotary_dim) {
        const int32_t q = (d % 2 == 0) ? d + 1 : d - 1;
        const float nd = static_cast<float>(smem_row[d]);
        const float nq = static_cast<float>(smem_row[q]);
        const float t1 = eager_round<T>(nd * c[i]);
        const float t2 = eager_round<T>(nq * s[i]);
        o = DTypeTrait<T>::from((d % 2 == 0) ? t1 - t2 : t1 + t2);
      } else {
        o = smem_row[d];
      }
    }
    ov[i] = qsa_storage_cast<TOut>(o);
  }
  ov.store(out_row, lane);  // offset is in vector units
}

/**
 * \brief Gemma RMSNorm of one row into shared memory (warp-cooperative).
 *
 * out = x * rsqrt(mean(x^2) + eps) * (1 + w), fp32 math with one rounding.
 * The sum-of-squares uses flashinfer RMSNormKernel's exact partial layout
 * (vec_size = 8 for 2-byte dtypes, thread t sums elements [8t, 8t+8), inactive
 * lanes contribute 0, xor butterfly over the warp) so results stay bit-equal
 * to the eager sgl_kernel gemma_rmsnorm this replaces.
 */
template <typename T, int kHeadDim>
SGL_DEVICE void qsa_gemma_norm_row(
    const T* __restrict__ x_row, const T* __restrict__ weight, const float eps, T* __restrict__ smem_row) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  const uint32_t lane = threadIdx.x % kWarpThreads;

  vec_t xv, wv;
  xv.load(x_row, lane);  // offset is in vector units
  wv.load(weight, lane);

  float xf[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    xf[i] = static_cast<float>(xv[i]);
  }

  static_assert(kHeadDim % 8 == 0);
  constexpr uint32_t kNormThreads = kHeadDim / 8;
  float ss = 0.0f;
  if (lane < kNormThreads) {
    AlignedVector<T, 4> va, vb;
    va.load(x_row, lane * 2);      // elements [8*lane, 8*lane+4)
    vb.load(x_row, lane * 2 + 1);  // elements [8*lane+4, 8*lane+8)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f = static_cast<float>(va[i]);
      ss += f * f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f = static_cast<float>(vb[i]);
      ss += f * f;
    }
  }
  ss = warp::reduce_sum(ss);
  const float nf = math::rsqrt(ss / kHeadDim + eps);

#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const float wf = static_cast<float>(wv[i]);
    smem_row[lane * kPerLane + i] = DTypeTrait<T>::from(xf[i] * nf * (1.0f + wf));
  }
  __syncwarp();
}

/// \brief `qsa_gemma_norm_row` with every load outside lane-dependent branches
/// (lanes past the partial layout read lane 0's elements and contribute 0), so
/// they issue together. Same arithmetic: bit-identical.
template <typename T, int kHeadDim>
SGL_DEVICE void qsa_gemma_norm_row_unbranched(
    const T* __restrict__ x_row, const T* __restrict__ weight, const float eps, T* __restrict__ smem_row) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  static_assert(kHeadDim % 8 == 0);
  constexpr uint32_t kNormThreads = kHeadDim / 8;
  const bool norm_lane = lane < kNormThreads;
  const uint32_t nl = norm_lane ? lane : 0;

  vec_t xv, wv;
  AlignedVector<T, 4> va, vb;
  xv.load(x_row, lane);  // offset is in vector units
  wv.load(weight, lane);
  va.load(x_row, nl * 2);      // elements [8*lane, 8*lane+4)
  vb.load(x_row, nl * 2 + 1);  // elements [8*lane+4, 8*lane+8)

  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f = static_cast<float>(va[i]);
    ss += f * f;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f = static_cast<float>(vb[i]);
    ss += f * f;
  }
  ss = norm_lane ? ss : 0.0f;
  ss = warp::reduce_sum(ss);
  const float nf = math::rsqrt(ss / kHeadDim + eps);

#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const float xf = static_cast<float>(xv[i]);
    const float wf = static_cast<float>(wv[i]);
    smem_row[lane * kPerLane + i] = DTypeTrait<T>::from(xf * nf * (1.0f + wf));
  }
  __syncwarp();
}

struct QsaIndexQPrepParams {
  const void* qk;                 // [tokens, (num_q_heads + 1) * kHeadDim]
  void* q_out;                    // [tokens, q_heads_padded, kHeadDim]
  const void* weight;             // [kHeadDim]
  const float* cos_sin_cache;     // [positions_capacity, rotary_dim]
  const int32_t* axis_map;        // [rotary_dim / 2]
  const int64_t* positions;       // [num_axes, tokens] (row stride may exceed tokens)
  const int64_t* cache_loc;       // [tokens]
  void* key_state_buffer;         // [slots, kHeadDim]
  int64_t* rope_position_buffer;  // [slots, 3]
  int64_t positions_stride;
  int32_t num_axes;
  int32_t num_q_heads;
  int32_t q_heads_padded;
  int32_t rotary_dim;
  float eps;
  int64_t store_from = 0;  // q prep with kStoreFrom: raw-K / RoPE stores only to slots >= this
};

/**
 * \brief Per-token fused index-Q prep: gemma norm + MRoPE for every query
 * head, zero-fill of padded heads, raw token-K store and RoPE-position store.
 * One CTA (4 warps) per token; one warp per query head.
 */
template <typename T, typename TOut, int kHeadDim, bool kIsNeox, bool kUsePDL, bool kStoreFrom = false>
__global__ __launch_bounds__(128) void qsa_index_q_prep_kernel(const QsaIndexQPrepParams __grid_constant__ params) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  using out_vec_t = AlignedVector<TOut, kPerLane>;
  const uint32_t token = blockIdx.x;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  __shared__ T smem_rows[4][kHeadDim];

  device::PDLWaitPrimary<kUsePDL>();

  const int64_t qk_row = static_cast<int64_t>(token) * (params.num_q_heads + 1) * kHeadDim;
  const int64_t loc = params.cache_loc[token];
  int64_t pos[3];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const int64_t ax = a < params.num_axes ? a : 0;
    pos[a] = params.positions[ax * params.positions_stride + token];
  }

  for (int32_t h = static_cast<int32_t>(warp); h < params.q_heads_padded; h += 4) {
    TOut* out_row =
        static_cast<TOut*>(params.q_out) + (static_cast<int64_t>(token) * params.q_heads_padded + h) * kHeadDim;
    if (h < params.num_q_heads) {
      const T* x_row = static_cast<const T*>(params.qk) + qk_row + h * kHeadDim;
      qsa_gemma_norm_row<T, kHeadDim>(x_row, static_cast<const T*>(params.weight), params.eps, smem_rows[warp]);
      qsa_mrope_apply<T, TOut, kHeadDim, kIsNeox>(
          smem_rows[warp], out_row, params.cos_sin_cache, params.axis_map, pos, params.rotary_dim);
    } else {
      out_vec_t zv;
      zv.fill(DTypeTrait<TOut>::from(0.0f));
      zv.store(out_row, lane);  // offset is in vector units
    }
  }

  // Raw token-K and RoPE coordinates are stored for every token, whether or
  // not the token completes a compression group (with kStoreFrom, slots below
  // store_from excepted).
  const bool store = !kStoreFrom || loc >= params.store_from;
  if (warp == 0 && store) {
    vec_t kv;
    kv.load(
        static_cast<const T*>(params.qk) + qk_row + params.num_q_heads * kHeadDim,
        lane);  // offset is in vector units
    kv.store(static_cast<T*>(params.key_state_buffer) + loc * kHeadDim, lane);
  }
  if (warp == 1 && lane < 3 && store) {
    params.rope_position_buffer[loc * 3 + lane] = pos[lane];
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

struct QsaIndexQPrepTokenWarpParams {
  QsaIndexQPrepParams prep;
  int32_t num_tokens;
};

constexpr int kQsaQPrepTokenWarpMaxHeads = 4;
constexpr int kQsaQPrepTokenWarpTokensPerCta = 8;
constexpr uint32_t kQsaQPrepTokenWarpThreads = kQsaQPrepTokenWarpTokensPerCta * device::kWarpThreads;

/**
 * \brief `qsa_index_q_prep_kernel` (with kStoreFrom) as one warp per token, 8
 * tokens per CTA, for at most `kQsaQPrepTokenWarpMaxHeads` output heads: the
 * lane's axis-map entries and cos/sin values are loaded once per token for all
 * heads, and every head's row loads (plus the raw-K row) are issued before the
 * first norm reduction. Per row the arithmetic of `qsa_gemma_norm_row` (partial
 * layout, butterfly) and `qsa_mrope_apply` (via `qsa_mrope_apply_coef`) is
 * unchanged: bit-identical.
 */
template <typename T, typename TOut, int kHeadDim, bool kIsNeox, bool kUsePDL>
__global__ __launch_bounds__(kQsaQPrepTokenWarpThreads) void qsa_index_q_prep_token_warp_kernel(
    const QsaIndexQPrepTokenWarpParams __grid_constant__ params) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  constexpr int kHeads = kQsaQPrepTokenWarpMaxHeads;
  static_assert(kHeadDim % 8 == 0);
  constexpr uint32_t kNormThreads = kHeadDim / 8;
  using vec_t = AlignedVector<T, kPerLane>;
  using out_vec_t = AlignedVector<TOut, kPerLane>;
  const QsaIndexQPrepParams& p = params.prep;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const int32_t token = static_cast<int32_t>(blockIdx.x * kQsaQPrepTokenWarpTokensPerCta + warp);
  __shared__ T smem_rows[kQsaQPrepTokenWarpTokensPerCta][kHeads][kHeadDim];

  device::PDLWaitPrimary<kUsePDL>();

  // Warp-uniform: every lane of a warp has the same token.
  if (token < params.num_tokens) {
    const T* qk_row = static_cast<const T*>(p.qk) + static_cast<int64_t>(token) * (p.num_q_heads + 1) * kHeadDim;
    const int64_t loc = p.cache_loc[token];
    int64_t pos[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const int64_t ax = a < p.num_axes ? a : 0;
      pos[a] = p.positions[ax * p.positions_stride + token];
    }
    int32_t rope_ax[kPerLane];
    qsa_mrope_load_axes<kHeadDim, kIsNeox>(p.axis_map, p.rotary_dim, rope_ax);

    // Row loads of every head before any reduction; heads past num_q_heads read
    // head 0's row (a valid address) and are not used.
    const bool norm_lane = lane < kNormThreads;
    const uint32_t nl = norm_lane ? lane : 0;
    vec_t wv, kv;
    vec_t xv[kHeads];
    AlignedVector<T, 4> va[kHeads], vb[kHeads];
    wv.load(static_cast<const T*>(p.weight), lane);
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const T* x_row = qk_row + (h < p.num_q_heads ? h : 0) * kHeadDim;
      xv[h].load(x_row, lane);        // offset is in vector units
      va[h].load(x_row, nl * 2);      // elements [8*lane, 8*lane+4)
      vb[h].load(x_row, nl * 2 + 1);  // elements [8*lane+4, 8*lane+8)
    }
    kv.load(qk_row + p.num_q_heads * kHeadDim, lane);
    float rope_c[kPerLane], rope_s[kPerLane];
    qsa_mrope_load_coef<T, kHeadDim, kIsNeox>(
        p.cos_sin_cache, rope_ax, pos[0], pos[1], pos[2], p.rotary_dim, rope_c, rope_s);

#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      if (h < p.num_q_heads) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float f = static_cast<float>(va[h][i]);
          ss += f * f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float f = static_cast<float>(vb[h][i]);
          ss += f * f;
        }
        ss = norm_lane ? ss : 0.0f;
        ss = warp::reduce_sum(ss);
        const float nf = math::rsqrt(ss / kHeadDim + p.eps);
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
          const float xf = static_cast<float>(xv[h][i]);
          const float wf = static_cast<float>(wv[i]);
          smem_rows[warp][h][lane * kPerLane + i] = DTypeTrait<T>::from(xf * nf * (1.0f + wf));
        }
      }
    }
    __syncwarp();

    TOut* out_base = static_cast<TOut*>(p.q_out) + static_cast<int64_t>(token) * p.q_heads_padded * kHeadDim;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      if (h < p.num_q_heads) {
        qsa_mrope_apply_coef<T, TOut, kHeadDim, kIsNeox>(
            smem_rows[warp][h], out_base + h * kHeadDim, rope_c, rope_s, p.rotary_dim);
      } else if (h < p.q_heads_padded) {
        out_vec_t zv;
        zv.fill(DTypeTrait<TOut>::from(0.0f));
        zv.store(out_base + h * kHeadDim, lane);  // offset is in vector units
      }
    }

    if (loc >= p.store_from) {
      kv.store(static_cast<T*>(p.key_state_buffer) + loc * kHeadDim, lane);
      if (lane < 3) {
        p.rope_position_buffer[loc * 3 + lane] = pos[lane];
      }
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

struct QsaIndexKCompressParams {
  const void* key_state_buffer;         // [slots, kHeadDim]
  const int32_t* group_locs;            // [groups, compress_ratio]
  const int64_t* rope_position_buffer;  // [slots, 3]
  const float* cos_sin_cache;           // [positions_capacity, rotary_dim]
  const int32_t* axis_map;              // [rotary_dim / 2]
  const void* weight;                   // [kHeadDim]
  const int32_t* write_locs;            // [groups]
  void* compressed_k_buffer;            // [compressed_slots, kHeadDim]
  int32_t compress_ratio;
  int32_t rotary_dim;
  int32_t num_groups;
  float eps;
};

/**
 * \brief Per-group compressed-K prep: fp32 mean over the group, gemma norm,
 * MRoPE at the group-start position, store into the compressed cache.
 * One warp per group.
 */
template <typename T, typename TOut, int kHeadDim, bool kIsNeox, bool kUsePDL>
__global__
__launch_bounds__(128) void qsa_index_k_compress_kernel(const QsaIndexKCompressParams __grid_constant__ params) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t group = blockIdx.x * 4 + warp;
  if (group >= static_cast<uint32_t>(params.num_groups)) {
    return;
  }
  __shared__ T smem_rows[4][kHeadDim];

  device::PDLWaitPrimary<kUsePDL>();

  const int32_t* locs = params.group_locs + group * params.compress_ratio;
  const int32_t loc0 = locs[0];

  // fp32 mean over the group, rounded to the storage dtype exactly like
  // average_pool_qsa_keys (float().mean(dim=1).to(dtype)).
  float mf[kPerLane];
  {
    float acc[kPerLane];
    for (int32_t r = 0; r < params.compress_ratio; ++r) {
      vec_t v;
      v.load(
          static_cast<const T*>(params.key_state_buffer) + static_cast<int64_t>(locs[r]) * kHeadDim,
          lane);  // offset is in vector units
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const float f = static_cast<float>(v[i]);
        acc[i] = (r == 0) ? f : acc[i] + f;
      }
    }
    const float inv_ratio = 1.0f / static_cast<float>(params.compress_ratio);
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const T m = DTypeTrait<T>::from(acc[i] * inv_ratio);
      mf[i] = static_cast<float>(m);
      smem_rows[warp][lane * kPerLane + i] = m;
    }
    __syncwarp();
    // Sum of squares in flashinfer RMSNormKernel's exact partial layout
    // (thread t sums elements [8t, 8t+8), inactive lanes contribute 0), so
    // the result stays bit-equal to the eager k_layernorm this replaces.
    static_assert(kHeadDim % 8 == 0);
    float ss = 0.0f;
    if (lane < kHeadDim / 8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float f = static_cast<float>(smem_rows[warp][lane * 8 + j]);
        ss += f * f;
      }
    }
    ss = warp::reduce_sum(ss);
    const float nf = math::rsqrt(ss / kHeadDim + params.eps);
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const float wf = static_cast<float>(static_cast<const T*>(params.weight)[lane * kPerLane + i]);
      smem_rows[warp][lane * kPerLane + i] = DTypeTrait<T>::from(mf[i] * nf * (1.0f + wf));
    }
    __syncwarp();
  }

  int64_t pos[3];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    pos[a] = params.rope_position_buffer[static_cast<int64_t>(loc0) * 3 + a];
  }

  TOut* out_row =
      static_cast<TOut*>(params.compressed_k_buffer) + static_cast<int64_t>(params.write_locs[group]) * kHeadDim;
  qsa_mrope_apply<T, TOut, kHeadDim, kIsNeox>(
      smem_rows[warp], out_row, params.cos_sin_cache, params.axis_map, pos, params.rotary_dim);

  device::PDLTriggerSecondary<kUsePDL>();
}

struct QsaIndexPrepCompressParams {
  QsaIndexQPrepParams prep;
  QsaIndexKCompressParams comp;
  int32_t num_tokens;
  int32_t rows_per_cta;
};

/**
 * \brief `qsa_index_q_prep_kernel` and `qsa_index_k_compress_kernel` in one launch
 * for CUDA-graph decode rows, where row t owns compression group t.
 *
 * A CTA takes `rows_per_cta` consecutive rows (all rows of a request). Warps
 * [0, 4 * rows_per_cta) run the q prep of each row (storing its raw K and RoPE
 * coordinates into the pending ring); warp 4 * rows_per_cta + j compresses group
 * row0 + j concurrently, with no block barrier. A group's members are rows of the
 * same request: a member slot that a row of this CTA stores in this launch is read
 * from that row's raw K in `qk` (the bits the ring store writes), any other from
 * the ring, which no CTA of this launch writes; the group-start RoPE coordinates
 * likewise. Loads that do not depend on each other are issued together (the axis
 * map and weights up front, the cos/sin rows as soon as the positions are known,
 * the members of a ratio-4 group at once), so a q row takes two dependent round
 * trips and a group two (three when the guessed group-start coordinates miss)
 * instead of the q prep followed by a chain of about seven. Same arithmetic in the
 * same order as the two separate kernels: outputs are bit-identical.
 */
template <typename T, typename TOut, int kHeadDim, bool kIsNeox, bool kUsePDL>
__global__
__launch_bounds__(640) void qsa_index_prep_compress_kernel(const QsaIndexPrepCompressParams __grid_constant__ params) {
  using namespace device;
  constexpr int kPerLane = kHeadDim / kWarpThreads;
  using vec_t = AlignedVector<T, kPerLane>;
  using out_vec_t = AlignedVector<TOut, kPerLane>;
  const uint32_t warp_all = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const int32_t rows_per_cta = params.rows_per_cta;
  const int32_t row0 = static_cast<int32_t>(blockIdx.x) * rows_per_cta;
  // 16 q-prep warps, then 4 compression warps.
  __shared__ T smem_rows[20][kHeadDim];

  device::PDLWaitPrimary<kUsePDL>();

  const QsaIndexQPrepParams& qp = params.prep;
  if (static_cast<int32_t>(warp_all) < 4 * rows_per_cta) {
    const uint32_t warp = warp_all % 4;
    const int32_t token = row0 + static_cast<int32_t>(warp_all / 4);
    if (token < params.num_tokens) {
      const int64_t qk_row = static_cast<int64_t>(token) * (qp.num_q_heads + 1) * kHeadDim;
      const int64_t loc = qp.cache_loc[token];
      int64_t pos[3];
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const int64_t ax = a < qp.num_axes ? a : 0;
        pos[a] = qp.positions[ax * qp.positions_stride + token];
      }
      int32_t rope_ax[kPerLane];
      qsa_mrope_load_axes<kHeadDim, kIsNeox>(qp.axis_map, qp.rotary_dim, rope_ax);
      float rope_c[kPerLane], rope_s[kPerLane];
      qsa_mrope_load_coef<T, kHeadDim, kIsNeox>(
          qp.cos_sin_cache, rope_ax, pos[0], pos[1], pos[2], qp.rotary_dim, rope_c, rope_s);
      for (int32_t h = static_cast<int32_t>(warp); h < qp.q_heads_padded; h += 4) {
        TOut* out_row = static_cast<TOut*>(qp.q_out) + (static_cast<int64_t>(token) * qp.q_heads_padded + h) * kHeadDim;
        if (h < qp.num_q_heads) {
          const T* x_row = static_cast<const T*>(qp.qk) + qk_row + h * kHeadDim;
          qsa_gemma_norm_row_unbranched<T, kHeadDim>(
              x_row, static_cast<const T*>(qp.weight), qp.eps, smem_rows[warp_all]);
          qsa_mrope_apply_coef<T, TOut, kHeadDim, kIsNeox>(smem_rows[warp_all], out_row, rope_c, rope_s, qp.rotary_dim);
        } else {
          out_vec_t zv;
          zv.fill(DTypeTrait<TOut>::from(0.0f));
          zv.store(out_row, lane);  // offset is in vector units
        }
      }
      if (warp == 0) {
        vec_t kv;
        kv.load(static_cast<const T*>(qp.qk) + qk_row + qp.num_q_heads * kHeadDim, lane);
        kv.store(static_cast<T*>(qp.key_state_buffer) + loc * kHeadDim, lane);
      }
      if (warp == 1 && lane < 3) {
        qp.rope_position_buffer[loc * 3 + lane] = pos[lane];
      }
    }
  } else {
    const QsaIndexKCompressParams& cp = params.comp;
    const int32_t j = static_cast<int32_t>(warp_all) - 4 * rows_per_cta;
    const int32_t group = row0 + j;
    if (j < rows_per_cta && group < cp.num_groups) {
      // The ring stores of this launch by this CTA: whether row row0 + t exists, and
      // its slot and coordinates. Any slot value may occur, so `owned` and not a
      // sentinel slot marks the rows that exist.
      bool owned[4];
      int64_t own_loc[4];
      int64_t own_pos[4][3];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        owned[t] = t < rows_per_cta && row0 + t < params.num_tokens;
        const int32_t tr = owned[t] ? row0 + t : row0;  // a valid row, so the loads need no branch
        own_loc[t] = qp.cache_loc[tr];
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          const int64_t ax = a < qp.num_axes ? a : 0;
          const int64_t p = qp.positions[ax * qp.positions_stride + tr];
          own_pos[t][a] = owned[t] ? p : int64_t{0};
        }
      }
      int32_t rope_ax[kPerLane];
      qsa_mrope_load_axes<kHeadDim, kIsNeox>(cp.axis_map, cp.rotary_dim, rope_ax);
      float wf[kPerLane];
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        wf[i] = static_cast<float>(static_cast<const T*>(cp.weight)[lane * kPerLane + i]);
      }
      const int32_t ratio = cp.compress_ratio;
      const int32_t* locs = cp.group_locs + group * ratio;
      const int64_t write_loc = cp.write_locs[group];
      const T* qk_k = static_cast<const T*>(qp.qk) + qp.num_q_heads * kHeadDim;
      const int64_t qk_stride = (qp.num_q_heads + 1) * kHeadDim;
      float mf[kPerLane];
      float acc[kPerLane];
      int64_t pos[3];
      float rope_c[kPerLane], rope_s[kPerLane];
      // Group-start coordinates and their cos/sin rows: from this launch's rows, else
      // from the ring. In the second case the cos/sin rows are fetched first for a guess
      // (this row's coordinates minus ratio - 1 on every axis: consecutive text
      // positions) and fetched again only if the ring entry differs.
      auto group_coordinates = [&]() {
        const int32_t loc0 = locs[0];
        int32_t own0 = -1;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (own0 < 0 && owned[t] && own_loc[t] == loc0) own0 = t;
        }
        if (own0 >= 0) {
#pragma unroll
          for (int a = 0; a < 3; ++a) {
            int64_t p = own_pos[0][a];
#pragma unroll
            for (int t = 1; t < 4; ++t) {
              if (t == own0) p = own_pos[t][a];
            }
            pos[a] = p;
          }
          qsa_mrope_load_coef<T, kHeadDim, kIsNeox>(
              cp.cos_sin_cache, rope_ax, pos[0], pos[1], pos[2], cp.rotary_dim, rope_c, rope_s);
        } else {
          int64_t guess[3];
#pragma unroll
          for (int a = 0; a < 3; ++a) {
            int64_t p = own_pos[0][a];
#pragma unroll
            for (int t = 1; t < 4; ++t) {
              if (t == j) p = own_pos[t][a];
            }
            guess[a] = p >= ratio - 1 ? p - (ratio - 1) : 0;  // a valid cos/sin row
          }
          qsa_mrope_load_coef<T, kHeadDim, kIsNeox>(
              cp.cos_sin_cache, rope_ax, guess[0], guess[1], guess[2], cp.rotary_dim, rope_c, rope_s);
#pragma unroll
          for (int a = 0; a < 3; ++a) {
            pos[a] = cp.rope_position_buffer[static_cast<int64_t>(loc0) * 3 + a];
          }
          if (pos[0] != guess[0] || pos[1] != guess[1] || pos[2] != guess[2]) {
            qsa_mrope_load_coef<T, kHeadDim, kIsNeox>(
                cp.cos_sin_cache, rope_ax, pos[0], pos[1], pos[2], cp.rotary_dim, rope_c, rope_s);
          }
        }
      };
      if (ratio == 4) {
        vec_t v[4];
        // All member loads in flight at once (a runtime trip count would wait on each),
        // after all four slots (loaded inside the loop, each would wait on the last).
        int32_t mloc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          mloc[r] = locs[r];
        }
        const T* src[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          src[r] = static_cast<const T*>(cp.key_state_buffer) + static_cast<int64_t>(mloc[r]) * kHeadDim;
#pragma unroll
          for (int t = 3; t >= 0; --t) {
            if (owned[t] && own_loc[t] == mloc[r]) src[r] = qk_k + static_cast<int64_t>(row0 + t) * qk_stride;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          v[r].load(src[r], lane);
        }
        // Before the member sums, so that the cos/sin loads join the member loads in
        // flight; the barrier keeps the scheduler from hoisting the sums (and their
        // waits) above them.
        group_coordinates();
#ifdef USE_ROCM
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int i = 0; i < kPerLane; ++i) {
            const float f = static_cast<float>(v[r][i]);
            acc[i] = (r == 0) ? f : acc[i] + f;
          }
        }
      } else {
        for (int32_t r = 0; r < ratio; ++r) {
          const int32_t loc = locs[r];
          const T* src = static_cast<const T*>(cp.key_state_buffer) + static_cast<int64_t>(loc) * kHeadDim;
#pragma unroll
          for (int t = 3; t >= 0; --t) {
            if (owned[t] && own_loc[t] == loc) src = qk_k + static_cast<int64_t>(row0 + t) * qk_stride;
          }
          vec_t vg;
          vg.load(src, lane);
#pragma unroll
          for (int i = 0; i < kPerLane; ++i) {
            const float f = static_cast<float>(vg[i]);
            acc[i] = (r == 0) ? f : acc[i] + f;
          }
        }
        group_coordinates();
      }
      const float inv_ratio = 1.0f / static_cast<float>(ratio);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const T m = DTypeTrait<T>::from(acc[i] * inv_ratio);
        mf[i] = static_cast<float>(m);
        smem_rows[16 + j][lane * kPerLane + i] = m;
      }
      __syncwarp();
      float ss = 0.0f;
      if (lane < kHeadDim / 8) {
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const float f = static_cast<float>(smem_rows[16 + j][lane * 8 + jj]);
          ss += f * f;
        }
      }
      ss = warp::reduce_sum(ss);
      const float nf = math::rsqrt(ss / kHeadDim + cp.eps);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        smem_rows[16 + j][lane * kPerLane + i] = DTypeTrait<T>::from(mf[i] * nf * (1.0f + wf[i]));
      }
      __syncwarp();
      TOut* out_row = static_cast<TOut*>(cp.compressed_k_buffer) + write_loc * kHeadDim;
      qsa_mrope_apply_coef<T, TOut, kHeadDim, kIsNeox>(smem_rows[16 + j], out_row, rope_c, rope_s, cp.rotary_dim);
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

/**
 * \brief Validate inputs and launch `qsa_index_q_prep_kernel` (one CTA per token),
 * or with kTokenWarp `qsa_index_q_prep_token_warp_kernel`.
 *
 * \tparam T           Input/ring element type: bf16_t | fp16_t.
 * \tparam TOut        Output storage type: T, or fp8_e4m3_t (fp8 indexer cache).
 * \tparam kHeadDim    Index head dimension: 64 | 128 | 256.
 * \tparam kIsNeox     RoPE pairing style.
 * \tparam kUsePDL     Whether to launch with PDL enabled.
 * \tparam kStoreFrom  Raw-K / RoPE stores only to slots >= `store_from` (else it must be 0).
 * \tparam kTokenWarp  One warp per token, at most `kQsaQPrepTokenWarpMaxHeads` padded heads
 *                     (stores as with kStoreFrom).
 */
template <
    typename T,
    typename TOut,
    int kHeadDim,
    bool kIsNeox,
    bool kUsePDL,
    bool kStoreFrom = false,
    bool kTokenWarp = false>
void qsa_index_q_prep(
    tvm::ffi::TensorView qk,
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView axis_map,
    tvm::ffi::TensorView positions,
    int64_t num_axes,
    tvm::ffi::TensorView cache_loc,
    tvm::ffi::TensorView key_state_buffer,
    tvm::ffi::TensorView rope_position_buffer,
    int64_t num_q_heads,
    int64_t rotary_dim,
    float eps,
    int64_t store_from) {
  using namespace host;
  auto tokens = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  constexpr int64_t D = kHeadDim;

  TensorMatcher({tokens, (num_q_heads + 1) * D}).with_dtype<T>().with_device(device).verify(qk);
  auto heads_padded = SymbolicSize{"heads_padded"};
  TensorMatcher({tokens, heads_padded, D}).with_dtype<TOut>().with_device(device).verify(q_out);
  TensorMatcher({D}).with_dtype<T>().with_device(device).verify(weight);
  auto cache_rows = SymbolicSize{"cos_sin_cache_rows"};
  TensorMatcher({cache_rows, rotary_dim}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({rotary_dim / 2}).with_dtype<int32_t>().with_device(device).verify(axis_map);
  TensorMatcher({num_axes, tokens}).with_dtype<int64_t>().with_device(device).with_strides({-1, 1}).verify(positions);
  TensorMatcher({tokens}).with_dtype<int64_t>().with_device(device).verify(cache_loc);
  auto slots = SymbolicSize{"state_slots"};
  TensorMatcher({slots, D}).with_dtype<T>().with_device(device).verify(key_state_buffer);
  TensorMatcher({slots, 3}).with_dtype<int64_t>().with_device(device).verify(rope_position_buffer);

  const int64_t num_tokens = tokens.unwrap();
  const int64_t q_heads_padded = heads_padded.unwrap();
  CHECK_HOST(num_tokens > 0) << "qsa_index_q_prep: no tokens";
  CHECK_HOST(num_axes == 1 || num_axes == 3) << "qsa_index_q_prep: positions must have 1 or 3 axes, got " << num_axes;
  CHECK_HOST(q_heads_padded >= num_q_heads)
      << "qsa_index_q_prep: padded heads " << q_heads_padded << " < num_q_heads " << num_q_heads;
  CHECK_HOST(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= D)
      << "qsa_index_q_prep: invalid rotary_dim " << rotary_dim;
  CHECK_HOST(store_from >= 0 && (kStoreFrom || kTokenWarp || store_from == 0))
      << "qsa_index_q_prep: store_from " << store_from;

  const auto params = QsaIndexQPrepParams{
      .qk = qk.data_ptr(),
      .q_out = q_out.data_ptr(),
      .weight = weight.data_ptr(),
      .cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr()),
      .axis_map = static_cast<const int32_t*>(axis_map.data_ptr()),
      .positions = static_cast<const int64_t*>(positions.data_ptr()),
      .cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr()),
      .key_state_buffer = key_state_buffer.data_ptr(),
      .rope_position_buffer = static_cast<int64_t*>(rope_position_buffer.data_ptr()),
      .positions_stride = positions.stride(0),
      .num_axes = static_cast<int32_t>(num_axes),
      .num_q_heads = static_cast<int32_t>(num_q_heads),
      .q_heads_padded = static_cast<int32_t>(q_heads_padded),
      .rotary_dim = static_cast<int32_t>(rotary_dim),
      .eps = eps,
      .store_from = store_from,
  };
  if constexpr (kTokenWarp) {
    CHECK_HOST(num_q_heads >= 1 && q_heads_padded <= kQsaQPrepTokenWarpMaxHeads)
        << "qsa_index_q_prep: one warp per token takes 1 to " << kQsaQPrepTokenWarpMaxHeads << " heads, got "
        << num_q_heads << " padded to " << q_heads_padded;
    CHECK_HOST(num_tokens <= std::numeric_limits<int32_t>::max()) << "qsa_index_q_prep: " << num_tokens << " tokens";
    const auto token_warp_params =
        QsaIndexQPrepTokenWarpParams{.prep = params, .num_tokens = static_cast<int32_t>(num_tokens)};
    LaunchKernel(
        static_cast<uint32_t>(div_ceil(num_tokens, int64_t{kQsaQPrepTokenWarpTokensPerCta})),
        kQsaQPrepTokenWarpThreads,
        device.unwrap())
        .enable_pdl(kUsePDL)(
            qsa_index_q_prep_token_warp_kernel<T, TOut, kHeadDim, kIsNeox, kUsePDL>, token_warp_params);
  } else {
    LaunchKernel(static_cast<uint32_t>(num_tokens), 128, device.unwrap())
        .enable_pdl(kUsePDL)(qsa_index_q_prep_kernel<T, TOut, kHeadDim, kIsNeox, kUsePDL, kStoreFrom>, params);
  }
}

/**
 * \brief Validate inputs and launch `qsa_index_k_compress_kernel` (one warp per group).
 */
template <typename T, typename TOut, int kHeadDim, bool kIsNeox, bool kUsePDL>
void qsa_index_k_compress(
    tvm::ffi::TensorView key_state_buffer,
    tvm::ffi::TensorView group_locs,
    tvm::ffi::TensorView rope_position_buffer,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView axis_map,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView write_locs,
    tvm::ffi::TensorView compressed_k_buffer,
    int64_t compress_ratio,
    int64_t rotary_dim,
    float eps) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  constexpr int64_t D = kHeadDim;

  auto slots = SymbolicSize{"state_slots"};
  TensorMatcher({slots, D}).with_dtype<T>().with_device(device).verify(key_state_buffer);
  auto groups = SymbolicSize{"groups"};
  TensorMatcher({groups, compress_ratio}).with_dtype<int32_t>().with_device(device).verify(group_locs);
  TensorMatcher({slots, 3}).with_dtype<int64_t>().with_device(device).verify(rope_position_buffer);
  auto cache_rows = SymbolicSize{"cos_sin_cache_rows"};
  TensorMatcher({cache_rows, rotary_dim}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({rotary_dim / 2}).with_dtype<int32_t>().with_device(device).verify(axis_map);
  TensorMatcher({D}).with_dtype<T>().with_device(device).verify(weight);
  TensorMatcher({groups}).with_dtype<int32_t>().with_device(device).verify(write_locs);
  auto compressed_slots = SymbolicSize{"compressed_slots"};
  TensorMatcher({compressed_slots, D}).with_dtype<TOut>().with_device(device).verify(compressed_k_buffer);

  const int64_t num_groups = groups.unwrap();
  CHECK_HOST(num_groups > 0) << "qsa_index_k_compress: no groups";
  CHECK_HOST(compress_ratio > 0 && compress_ratio <= 16)
      << "qsa_index_k_compress: invalid compress_ratio " << compress_ratio;
  CHECK_HOST(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= D)
      << "qsa_index_k_compress: invalid rotary_dim " << rotary_dim;

  const auto params = QsaIndexKCompressParams{
      .key_state_buffer = key_state_buffer.data_ptr(),
      .group_locs = static_cast<const int32_t*>(group_locs.data_ptr()),
      .rope_position_buffer = static_cast<const int64_t*>(rope_position_buffer.data_ptr()),
      .cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr()),
      .axis_map = static_cast<const int32_t*>(axis_map.data_ptr()),
      .weight = weight.data_ptr(),
      .write_locs = static_cast<const int32_t*>(write_locs.data_ptr()),
      .compressed_k_buffer = compressed_k_buffer.data_ptr(),
      .compress_ratio = static_cast<int32_t>(compress_ratio),
      .rotary_dim = static_cast<int32_t>(rotary_dim),
      .num_groups = static_cast<int32_t>(num_groups),
      .eps = eps,
  };
  LaunchKernel(static_cast<uint32_t>(div_ceil(num_groups, 4)), 128, device.unwrap())
      .enable_pdl(kUsePDL)(qsa_index_k_compress_kernel<T, TOut, kHeadDim, kIsNeox, kUsePDL>, params);
}

/**
 * \brief Validate inputs and launch `qsa_index_prep_compress_kernel`: the
 * arguments of `qsa_index_q_prep` and `qsa_index_k_compress` (same key-state
 * and RoPE-position buffers), one group per token, `rows_per_cta` <= 4.
 */
template <typename T, typename TOut, int kHeadDim, bool kIsNeox, bool kUsePDL>
void qsa_index_prep_compress(
    tvm::ffi::TensorView qk,
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView q_weight,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView axis_map,
    tvm::ffi::TensorView positions,
    int64_t num_axes,
    tvm::ffi::TensorView cache_loc,
    tvm::ffi::TensorView key_state_buffer,
    tvm::ffi::TensorView rope_position_buffer,
    int64_t num_q_heads,
    int64_t rotary_dim,
    float q_eps,
    tvm::ffi::TensorView group_locs,
    tvm::ffi::TensorView k_weight,
    tvm::ffi::TensorView write_locs,
    tvm::ffi::TensorView compressed_k_buffer,
    int64_t compress_ratio,
    float k_eps,
    int64_t rows_per_cta) {
  using namespace host;
  auto tokens = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  constexpr int64_t D = kHeadDim;

  TensorMatcher({tokens, (num_q_heads + 1) * D}).with_dtype<T>().with_device(device).verify(qk);
  auto heads_padded = SymbolicSize{"heads_padded"};
  TensorMatcher({tokens, heads_padded, D}).with_dtype<TOut>().with_device(device).verify(q_out);
  TensorMatcher({D}).with_dtype<T>().with_device(device).verify(q_weight);
  TensorMatcher({D}).with_dtype<T>().with_device(device).verify(k_weight);
  auto cache_rows = SymbolicSize{"cos_sin_cache_rows"};
  TensorMatcher({cache_rows, rotary_dim}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({rotary_dim / 2}).with_dtype<int32_t>().with_device(device).verify(axis_map);
  TensorMatcher({num_axes, tokens}).with_dtype<int64_t>().with_device(device).with_strides({-1, 1}).verify(positions);
  TensorMatcher({tokens}).with_dtype<int64_t>().with_device(device).verify(cache_loc);
  auto slots = SymbolicSize{"state_slots"};
  TensorMatcher({slots, D}).with_dtype<T>().with_device(device).verify(key_state_buffer);
  TensorMatcher({slots, 3}).with_dtype<int64_t>().with_device(device).verify(rope_position_buffer);
  TensorMatcher({tokens, compress_ratio}).with_dtype<int32_t>().with_device(device).verify(group_locs);
  TensorMatcher({tokens}).with_dtype<int32_t>().with_device(device).verify(write_locs);
  auto compressed_slots = SymbolicSize{"compressed_slots"};
  TensorMatcher({compressed_slots, D}).with_dtype<TOut>().with_device(device).verify(compressed_k_buffer);

  const int64_t num_tokens = tokens.unwrap();
  CHECK_HOST(num_tokens > 0) << "qsa_index_prep_compress: no tokens";
  CHECK_HOST(rows_per_cta >= 1 && rows_per_cta <= 4) << "qsa_index_prep_compress: rows_per_cta " << rows_per_cta;
  CHECK_HOST(num_axes == 1 || num_axes == 3) << "qsa_index_prep_compress: positions must have 1 or 3 axes";
  CHECK_HOST(heads_padded.unwrap() >= num_q_heads) << "qsa_index_prep_compress: padded heads < num_q_heads";
  CHECK_HOST(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= D) << "qsa_index_prep_compress: rotary_dim";
  CHECK_HOST(compress_ratio > 0 && compress_ratio <= 16) << "qsa_index_prep_compress: compress_ratio";

  const auto params = QsaIndexPrepCompressParams{
      .prep =
          QsaIndexQPrepParams{
              .qk = qk.data_ptr(),
              .q_out = q_out.data_ptr(),
              .weight = q_weight.data_ptr(),
              .cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr()),
              .axis_map = static_cast<const int32_t*>(axis_map.data_ptr()),
              .positions = static_cast<const int64_t*>(positions.data_ptr()),
              .cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr()),
              .key_state_buffer = key_state_buffer.data_ptr(),
              .rope_position_buffer = static_cast<int64_t*>(rope_position_buffer.data_ptr()),
              .positions_stride = positions.stride(0),
              .num_axes = static_cast<int32_t>(num_axes),
              .num_q_heads = static_cast<int32_t>(num_q_heads),
              .q_heads_padded = static_cast<int32_t>(heads_padded.unwrap()),
              .rotary_dim = static_cast<int32_t>(rotary_dim),
              .eps = q_eps,
          },
      .comp =
          QsaIndexKCompressParams{
              .key_state_buffer = key_state_buffer.data_ptr(),
              .group_locs = static_cast<const int32_t*>(group_locs.data_ptr()),
              .rope_position_buffer = static_cast<const int64_t*>(rope_position_buffer.data_ptr()),
              .cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr()),
              .axis_map = static_cast<const int32_t*>(axis_map.data_ptr()),
              .weight = k_weight.data_ptr(),
              .write_locs = static_cast<const int32_t*>(write_locs.data_ptr()),
              .compressed_k_buffer = compressed_k_buffer.data_ptr(),
              .compress_ratio = static_cast<int32_t>(compress_ratio),
              .rotary_dim = static_cast<int32_t>(rotary_dim),
              .num_groups = static_cast<int32_t>(num_tokens),
              .eps = k_eps,
          },
      .num_tokens = static_cast<int32_t>(num_tokens),
      .rows_per_cta = static_cast<int32_t>(rows_per_cta),
  };
  LaunchKernel(
      static_cast<uint32_t>(div_ceil(num_tokens, rows_per_cta)),
      static_cast<uint32_t>(160 * rows_per_cta),
      device.unwrap())
      .enable_pdl(kUsePDL)(qsa_index_prep_compress_kernel<T, TOut, kHeadDim, kIsNeox, kUsePDL>, params);
}

}  // namespace sglang
