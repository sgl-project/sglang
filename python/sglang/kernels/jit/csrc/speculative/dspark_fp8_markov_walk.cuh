#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/sampling.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace sglang {

namespace device::fp8_markov_ptx {

SGL_DEVICE uint64_t ld_relaxed_gpu_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE void st_relaxed_gpu_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(ptr), "l"(v) : "memory");
}

SGL_DEVICE void red_relaxed_gpu_max_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1;" ::"l"(ptr), "l"(v) : "memory");
}

SGL_DEVICE void red_release_gpu_add_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(ptr), "l"(v) : "memory");
}

SGL_DEVICE uint64_t create_policy_evict_last() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

SGL_DEVICE uint4 ld_evict_last_v4(const void* ptr, uint64_t policy) {
  uint4 v;
  asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(policy));
  return v;
}

SGL_DEVICE uint4 ld_nc_v4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}

SGL_DEVICE void mma_m16n8k32_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

}  // namespace device::fp8_markov_ptx

namespace dspark_fp8_markov_walk {

constexpr int32_t kMarkovRank = 256, kMaxBatch = 64, kMaxSteps = 256;
constexpr int32_t kWarps = 8, kThreads = kWarps * 32, kPanelReqs = 8;
constexpr int32_t kChunkRows = 64, kSubTiles = kChunkRows / 16, kBiasStride = 68;
constexpr int32_t kPairWords = 16, kStepWords = kMaxBatch * kPairWords;
constexpr float kUniformScale = 2.3283064365386963e-10f;  // 2^-32

SGL_DEVICE uint64_t pack_key(float score, uint32_t row) {
  return (static_cast<uint64_t>(device::math::to_ordered(score)) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - row);
}

SGL_DEVICE uint32_t key_row(uint64_t key) {
  return 0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFu);
}

SGL_DEVICE uint32_t clamp_vocab_row(int64_t row, int32_t valid_rows) {
  return static_cast<uint32_t>(row < 0 ? 0 : (row >= valid_rows ? valid_rows - 1 : row));
}

SGL_DEVICE float gumbel_noise(uint32_t word) {
  return -logf(-log1pf(-(static_cast<float>(word) + 0.5f) * kUniformScale));
}

struct WalkParams {
  const uint8_t* __restrict__ w1_fp8;
  const float* __restrict__ w1_scale;
  const uint8_t* __restrict__ w2_fp8;
  const float* __restrict__ w2_scale;
  const bf16_t* __restrict__ base_logits;
  int64_t base_stride_b, base_stride_s;
  const int64_t* __restrict__ anchor;
  int64_t anchor_stride;
  const float* __restrict__ temps;
  int64_t* __restrict__ tokens_out;
  bf16_t* __restrict__ corrected_out;
  uint64_t* __restrict__ state;
  int32_t nb, num_steps, state_steps, valid_rows;
  uint64_t seed;
};

__global__ __launch_bounds__(kThreads, 2) void walk_kernel(const WalkParams __grid_constant__ params) {
  using namespace device;
  namespace ptx = device::fp8_markov_ptx;

  __shared__ float s_bias[kWarps][kPanelReqs][kBiasStride];
  __shared__ uint64_t s_warp_best[kWarps][kMaxBatch];
  __shared__ uint32_t s_token[kMaxBatch];
  __shared__ float s_inv_t[kMaxBatch];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = static_cast<int32_t>(get_lane_id());
  const int32_t g = lane >> 2, t = lane & 3;
  const int32_t total_warps = static_cast<int32_t>(gridDim.x) * kWarps;
  const int32_t global_warp = static_cast<int32_t>(blockIdx.x) * kWarps + warp_id;
  const int32_t num_chunks = (params.valid_rows + kChunkRows - 1) / kChunkRows;
  const int32_t num_panels = (params.nb + kPanelReqs - 1) / kPanelReqs;

  const uint64_t round = ptx::ld_relaxed_gpu_u64(params.state);
  const uint32_t round32 = static_cast<uint32_t>(round);
  const int32_t set = static_cast<int32_t>(round & 1u);
  const int32_t set_words = params.state_steps * kStepWords;
  uint64_t* pairs = params.state + 16 + set * set_words;
  auto pair_ptr = [&](int32_t k, int32_t b) -> uint64_t* { return pairs + kPairWords * (k * kMaxBatch + b); };

  if (blockIdx.x == 0) {
    uint64_t* next_pairs = params.state + 16 + (set ^ 1) * set_words;
    const int32_t total_slots = params.state_steps * kMaxBatch * 2;
    for (int32_t i = tid; i < total_slots; i += kThreads) {
      ptx::st_relaxed_gpu_u64(next_pairs + (i >> 1) * kPairWords + (i & 1), 0ULL);
    }
  }

  for (int32_t i = tid; i < params.nb; i += kThreads) {
    s_token[i] = clamp_vocab_row(params.anchor[static_cast<int64_t>(i) * params.anchor_stride], params.valid_rows);
    const float temp = params.temps[i];
    s_inv_t[i] = temp > 0.0f ? 1.0f / fmaxf(temp, 1e-5f) : 0.0f;
  }
  __syncthreads();

  const uint64_t evict_last = ptx::create_policy_evict_last();
  const uint8_t* w1_fp8 = assume_global(params.w1_fp8);
  const float* w1_scale = assume_global(params.w1_scale);
  const uint8_t* w2_fp8 = assume_global(params.w2_fp8);
  const float* w2_scale = assume_global(params.w2_scale);
  const bf16_t* base_logits = assume_global(params.base_logits);
  bf16_t* corrected_out = assume_global(params.corrected_out);
  int64_t* tokens_out = assume_global(params.tokens_out);

  for (int32_t k = 0; k < params.num_steps; ++k) {
    for (int32_t p = 0; p < num_panels; ++p) {
      const int32_t req_base = p * kPanelReqs;
      const int32_t panel_reqs = min(kPanelReqs, params.nb - req_base);
      uint32_t u_reg[2][8] = {};
      if (req_base + g < params.nb) {
        const uint8_t* u_ptr = w1_fp8 + static_cast<size_t>(s_token[req_base + g]) * kMarkovRank + t * 32;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const uint4 u0 = ptx::ld_nc_v4(u_ptr + kb * 128);
          const uint4 u1 = ptx::ld_nc_v4(u_ptr + kb * 128 + 16);
          __builtin_memcpy(&u_reg[kb][0], &u0, sizeof(u0));
          __builtin_memcpy(&u_reg[kb][4], &u1, sizeof(u1));
        }
      }

      const int32_t r0 = 2 * t, r1 = r0 + 1;
      const float su0 = (req_base + r0 < params.nb) ? __ldg(w1_scale + s_token[req_base + r0]) : 0.0f;
      const float su1 = (req_base + r1 < params.nb) ? __ldg(w1_scale + s_token[req_base + r1]) : 0.0f;

      float panel_inv_t[kPanelReqs];
      uint64_t lane_best[kPanelReqs];
#pragma unroll
      for (int r = 0; r < kPanelReqs; ++r) {
        panel_inv_t[r] = (req_base + r < params.nb) ? s_inv_t[req_base + r] : 0.0f;
        lane_best[r] = 0ULL;
      }

      for (int32_t c64 = global_warp; c64 < num_chunks; c64 += total_warps) {
        const int32_t row64 = c64 * kChunkRows;
#pragma unroll
        for (int32_t sub = 0; sub < kSubTiles; ++sub) {
          const int32_t r_lo = min(row64 + sub * 16 + g, params.valid_rows - 1);
          const int32_t r_hi = min(row64 + sub * 16 + g + 8, params.valid_rows - 1);
          const uint8_t* w_lo = w2_fp8 + static_cast<size_t>(r_lo) * kMarkovRank + t * 32;
          const uint8_t* w_hi = w2_fp8 + static_cast<size_t>(r_hi) * kMarkovRank + t * 32;
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            const size_t koff = static_cast<size_t>(kb) * 128;
            const uint4 wl0 = ptx::ld_evict_last_v4(w_lo + koff, evict_last);
            const uint4 wl1 = ptx::ld_evict_last_v4(w_lo + koff + 16, evict_last);
            const uint4 wh0 = ptx::ld_evict_last_v4(w_hi + koff, evict_last);
            const uint4 wh1 = ptx::ld_evict_last_v4(w_hi + koff + 16, evict_last);
            uint32_t rw[8], sw[8];
            __builtin_memcpy(&rw[0], &wl0, sizeof(wl0));
            __builtin_memcpy(&rw[4], &wl1, sizeof(wl1));
            __builtin_memcpy(&sw[0], &wh0, sizeof(wh0));
            __builtin_memcpy(&sw[4], &wh1, sizeof(wh1));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t a_frag[4] = {rw[2 * j], sw[2 * j], rw[2 * j + 1], sw[2 * j + 1]};
              const uint32_t b_frag[2] = {u_reg[kb][2 * j], u_reg[kb][2 * j + 1]};
              ptx::mma_m16n8k32_e4m3(acc, a_frag, b_frag);
            }
          }
          const float sw_lo = __ldg(w2_scale + r_lo), sw_hi = __ldg(w2_scale + r_hi);
          const int32_t c_lo = sub * 16 + g, c_hi = c_lo + 8;
          s_bias[warp_id][r0][c_lo] = acc[0] * (su0 * sw_lo);
          s_bias[warp_id][r1][c_lo] = acc[1] * (su1 * sw_lo);
          s_bias[warp_id][r0][c_hi] = acc[2] * (su0 * sw_hi);
          s_bias[warp_id][r1][c_hi] = acc[3] * (su1 * sw_hi);
        }
        __syncwarp();

        const int32_t v0 = row64 + 2 * lane, v1 = v0 + 1;
        if (v0 < params.valid_rows) {
          const uint32_t quad = static_cast<uint32_t>(v0 >> 2);
          for (int32_t r = 0; r < panel_reqs; ++r) {
            const int32_t req = req_base + r;
            const size_t base_off =
                static_cast<size_t>(req) * params.base_stride_b + static_cast<size_t>(k) * params.base_stride_s + v0;
            const uint32_t base_bits = __ldcs(reinterpret_cast<const uint32_t*>(base_logits + base_off));
            const auto base_f2 = cast<fp32x2_t>(*reinterpret_cast<const bf16x2_t*>(&base_bits));
            const bf16x2_t lg_b2 = cast<bf16x2_t>(
                fp32x2_t{base_f2.x + s_bias[warp_id][r][2 * lane], base_f2.y + s_bias[warp_id][r][2 * lane + 1]});
            const auto lg_f2 = cast<fp32x2_t>(lg_b2);
            const float inv_t = panel_inv_t[r];
            if (inv_t > 0.0f) {
              if (corrected_out != nullptr) {
                const size_t corr_off = (static_cast<size_t>(req) * params.num_steps + k) * params.valid_rows + v0;
                __stcs(
                    reinterpret_cast<uint32_t*>(corrected_out + corr_off), *reinterpret_cast<const uint32_t*>(&lg_b2));
              }
              const uint4 ph = device::sampling::philox(
                  make_uint4(quad, static_cast<uint32_t>(req), static_cast<uint32_t>(k), round32),
                  make_uint2(static_cast<uint32_t>(params.seed), static_cast<uint32_t>(params.seed >> 32)));
              const float s0 = lg_f2.x * inv_t + gumbel_noise((lane & 1) ? ph.z : ph.x);
              const float s1 = lg_f2.y * inv_t + gumbel_noise((lane & 1) ? ph.w : ph.y);
              if (s0 > -INFINITY) lane_best[r] = max(lane_best[r], pack_key(s0, static_cast<uint32_t>(v0)));
              if (s1 > -INFINITY) lane_best[r] = max(lane_best[r], pack_key(s1, static_cast<uint32_t>(v1)));
            } else {
              if (lg_f2.x > -INFINITY) lane_best[r] = max(lane_best[r], pack_key(lg_f2.x, static_cast<uint32_t>(v0)));
              if (lg_f2.y > -INFINITY) lane_best[r] = max(lane_best[r], pack_key(lg_f2.y, static_cast<uint32_t>(v1)));
            }
          }
        }
        __syncwarp();
      }

      for (int32_t r = 0; r < panel_reqs; ++r) {
        const uint64_t best = warp::reduce_max(lane_best[r]);
        if (lane == 0) s_warp_best[warp_id][req_base + r] = best;
      }
    }

    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t bq = lane + 32 * i;
        if (bq < params.nb) {
          uint64_t cta_best = 0ULL;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) {
            cta_best = max(cta_best, s_warp_best[w][bq]);
          }
          uint64_t* slot = pair_ptr(k, bq);
          ptx::red_relaxed_gpu_max_u64(slot, cta_best);
          ptx::red_release_gpu_add_u64(slot + 1, 1ULL);
        }
      }

      const uint64_t num_ctas = static_cast<uint64_t>(gridDim.x);
      bool done0 = (lane >= params.nb), done1 = (lane + 32 >= params.nb);
      while (!done0 || !done1) {
        if (!done0) done0 = (ptx::ld_acquire_gpu_u64(pair_ptr(k, lane) + 1) == num_ctas);
        if (!done1) done1 = (ptx::ld_acquire_gpu_u64(pair_ptr(k, lane + 32) + 1) == num_ctas);
      }

#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t bq = lane + 32 * i;
        if (bq < params.nb) {
          const uint64_t winning_key = ptx::ld_relaxed_gpu_u64(pair_ptr(k, bq));
          const uint32_t tok = (winning_key != 0ULL) ? key_row(winning_key) : 0u;
          s_token[bq] = tok;
          if (blockIdx.x == 0) {
            tokens_out[static_cast<size_t>(bq) * params.num_steps + k] = static_cast<int64_t>(tok);
          }
        }
      }
    }
    __syncthreads();
  }

  if (blockIdx.x == 0 && tid == 0) {
    ptx::st_relaxed_gpu_u64(params.state, round + 1ULL);
  }
}

using tvm::ffi::TensorView;

inline std::pair<uintptr_t, uintptr_t> view_byte_bounds(const TensorView t) {
  int64_t lo = 0, hi = 0;
  for (int i = 0; i < t.dim(); ++i) {
    if (t.size(i) == 0) return {0, 0};
    const int64_t d = (t.size(i) - 1) * t.stride(i);
    (d < 0 ? lo : hi) += d;
  }
  const int64_t elem = static_cast<int64_t>(host::dtype_bytes(t.dtype()));
  const auto base = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(t.data_ptr()));
  return {static_cast<uintptr_t>(base + lo * elem), static_cast<uintptr_t>(base + (hi + 1) * elem)};
}

inline bool disjoint_bounds(const TensorView a, const TensorView b) {
  const auto [a0, a1] = view_byte_bounds(a);
  const auto [b0, b1] = view_byte_bounds(b);
  return a0 == a1 || b0 == b1 || a1 <= b0 || b1 <= a0;
}

void walk(
    const TensorView w1_fp8,
    const TensorView w1_scale,
    const TensorView w2_fp8,
    const TensorView w2_scale,
    const TensorView base_logits,
    const TensorView anchor,
    const TensorView tokens_out,
    const tvm::ffi::Optional<TensorView> corrected_out,
    const TensorView state,
    const TensorView temps,
    const int64_t seed,
    const int64_t logical_vocab) {
  using namespace host;
  SymbolicSize V_w{"vocab_pad"}, V{"vocab"}, B{"bs"}, S{"steps"};
  SymbolicSize Sb{"base_stride_b"}, Ss{"base_stride_s"}, Sa{"anchor_stride"};
  SymbolicDevice device_sym{};
  device_sym.set_options<kDLCUDA>();

  TensorMatcher({V_w, kMarkovRank})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device_sym)
      .ensure_alignment(16)
      .verify(w1_fp8)
      .verify(w2_fp8);
  TensorMatcher({V_w}).with_dtype<fp32_t>().with_device(device_sym).verify(w1_scale).verify(w2_scale);
  TensorMatcher({B, S, V})
      .with_strides({Sb, Ss, 1})
      .with_dtype<bf16_t>()
      .with_device(device_sym)
      .ensure_alignment(4)
      .verify(base_logits);
  TensorMatcher({B}).with_strides({Sa}).with_dtype<int64_t>().with_device(device_sym).verify(anchor);
  TensorMatcher({B}).with_dtype<fp32_t>().with_device(device_sym).verify(temps);
  TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_sym).ensure_alignment(128).verify(state);

  const int32_t nb = static_cast<int32_t>(B.unwrap());
  const int32_t num_steps = static_cast<int32_t>(S.unwrap());
  const int32_t valid_rows = static_cast<int32_t>(V.unwrap());
  const int64_t state_words = state.size(0);
  const int32_t state_steps = static_cast<int32_t>((state_words - 16) / (2 * kStepWords));
  CHECK_HOST(1 <= nb && nb <= kMaxBatch) << "bs must be in [1, 64], got " << nb;
  CHECK_HOST(valid_rows == logical_vocab && valid_rows >= 8 && valid_rows % 8 == 0 && valid_rows <= V_w.unwrap())
      << "valid_rows must equal logical_vocab (" << logical_vocab << ") and be a multiple of 8 within weight rows";
  CHECK_HOST(
      1 <= num_steps && num_steps <= state_steps && state_steps <= kMaxSteps &&
      state_words == 16 + 2 * static_cast<int64_t>(state_steps) * kStepWords)
      << "invalid state buffer length " << state_words;

  TensorMatcher({static_cast<int64_t>(nb) * num_steps})
      .with_dtype<int64_t>()
      .with_device(device_sym)
      .verify(tokens_out);
  const tvm::ffi::TensorView ro_ins[] = {w1_fp8, w1_scale, w2_fp8, w2_scale, base_logits, anchor, temps};
  CHECK_HOST(disjoint_bounds(tokens_out, state)) << "tokens_out overlaps state";
  for (const auto& in : ro_ins) {
    CHECK_HOST(disjoint_bounds(tokens_out, in) && disjoint_bounds(state, in)) << "writable buffer overlaps input";
  }

  bf16_t* corr_ptr = nullptr;
  if (corrected_out.has_value()) {
    const auto corr = corrected_out.value();
    TensorMatcher({B, S, V}).with_dtype<bf16_t>().with_device(device_sym).ensure_alignment(4).verify(corr);
    CHECK_HOST(disjoint_bounds(corr, tokens_out) && disjoint_bounds(corr, state)) << "corrected_out overlaps output";
    for (const auto& in : ro_ins) {
      CHECK_HOST(disjoint_bounds(corr, in)) << "corrected_out overlaps input";
    }
    corr_ptr = static_cast<bf16_t*>(corr.data_ptr());
  }

  const int64_t base_sb = Sb.unwrap(), base_ss = Ss.unwrap(), anc_s = Sa.unwrap();
  CHECK_HOST((nb <= 1 || base_sb >= 0) && (num_steps <= 1 || base_ss >= 0) && (nb <= 1 || anc_s >= 0))
      << "base_logits and anchor strides must be non-negative";

  const DLDevice dev = device_sym.unwrap();
  const uint32_t grid =
      std::min(runtime::get_sm_count(dev.device_id), static_cast<uint32_t>(div_ceil(valid_rows, kChunkRows)));
  const WalkParams params = {
      static_cast<const uint8_t*>(w1_fp8.data_ptr()),
      static_cast<const float*>(w1_scale.data_ptr()),
      static_cast<const uint8_t*>(w2_fp8.data_ptr()),
      static_cast<const float*>(w2_scale.data_ptr()),
      static_cast<const bf16_t*>(base_logits.data_ptr()),
      base_sb,
      base_ss,
      static_cast<const int64_t*>(anchor.data_ptr()),
      anc_s,
      static_cast<const float*>(temps.data_ptr()),
      static_cast<int64_t*>(tokens_out.data_ptr()),
      corr_ptr,
      static_cast<uint64_t*>(state.data_ptr()),
      nb,
      num_steps,
      state_steps,
      valid_rows,
      static_cast<uint64_t>(seed)};
  LaunchKernel(grid, kThreads, dev).enable_cooperative(true)(walk_kernel, params);
}

}  // namespace dspark_fp8_markov_walk

}  // namespace sglang
