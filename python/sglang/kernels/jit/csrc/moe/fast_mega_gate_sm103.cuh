// SM103a (GB300) adaptive 1-wave LDG.256 MegaGate (N=384, K=5120, BF16->FP32) +
// Blackwell hardware-reduce Top-K with restrained PDL chaining.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/mma.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace sglang {

namespace device::fast_mega_gate {

inline constexpr uint32_t kNumExperts = 384u;
inline constexpr uint32_t kHiddenSize = 5120u;
inline constexpr uint32_t kTileN = 16u;
inline constexpr uint32_t kNumNTiles = kNumExperts / kTileN;
inline constexpr uint32_t kChunkK = 64u;
inline constexpr uint32_t kTopKBlockThreads = 384u;
inline constexpr uint32_t kTopKNumWarps = kTopKBlockThreads / kWarpThreads;
inline constexpr int64_t kEplbReplicaStride = 23333;

struct alignas(32) U32x8 {
  uint32_t v[8];
};

SGL_DEVICE U32x8 ldg256(void const* ptr) {
  U32x8 res;
  asm volatile(
      "ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(res.v[0]), "=r"(res.v[1]), "=r"(res.v[2]), "=r"(res.v[3]), "=r"(res.v[4]), "=r"(res.v[5]), "=r"(res.v[6]),
        "=r"(res.v[7])
      : "l"(ptr));
  return res;
}

SGL_DEVICE float ds_sqrtsoftplus(float const x) {
  float const sp = (x > 20.0f) ? x : __logf(1.0f + __expf(x));
  return sqrtf(fmaxf(sp, 0.0f));
}

SGL_DEVICE uint32_t float_to_key(float const v) {
  uint32_t const bits = __float_as_uint(v);
  uint32_t const k = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return k == 0u ? 1u : k;
}

}  // namespace device::fast_mega_gate

template <uint32_t kNumWarps, uint32_t kClusterSize, uint32_t kMTiles, bool kUsePDL>
__global__ __launch_bounds__(kNumWarps * 32u, kNumWarps <= 8u ? 2 : 1) void fast_mega_gate_mma_kernel(
    bf16_t const* __restrict__ x,
    bf16_t const* __restrict__ w,
    float* __restrict__ out,
    int32_t const num_tokens,
    int64_t const stride_x) {
  using namespace device;
  using namespace device::fast_mega_gate;

  constexpr uint32_t kNumChunks = kHiddenSize / kChunkK;
  constexpr uint32_t kNumSplits = kNumWarps * kClusterSize;
  constexpr uint32_t kMaxChunks = (kNumChunks + kNumSplits - 1u) / kNumSplits;
  constexpr bool kEvenSplit = (kNumChunks % kNumSplits) == 0u;
  constexpr uint32_t kNumTokens = kMTiles * 8u;
  constexpr uint32_t kNumOutputs = kNumTokens * kTileN;
  constexpr uint32_t kSlice = (kNumOutputs + kClusterSize - 1u) / kClusterSize;
  static_assert(kNumSplits <= kNumChunks, "every warp split must process at least one K chunk");

  __shared__ alignas(16) float s_partial[kNumWarps][kNumOutputs];
  __shared__ float s_inbox[kClusterSize][kClusterSize > 1u ? kSlice : 1u];
  __shared__ alignas(8) uint64_t s_bar;

  uint32_t const tid = threadIdx.x;
  uint32_t const warp_id = tid >> 5;
  uint32_t const lane_id = tid & 31u;
  uint32_t const g = lane_id >> 2;
  uint32_t const t = lane_id & 3u;
  uint32_t const rank = blockIdx.x % kClusterSize;
  uint32_t const tile = blockIdx.x / kClusterSize;
  uint32_t const token_begin = blockIdx.y * kNumTokens;
  uint32_t const split = rank * kNumWarps + warp_id;
  uint32_t const chunk_begin = split * kNumChunks / kNumSplits;
  uint32_t const num_chunks = (split + 1u) * kNumChunks / kNumSplits - chunk_begin;

  bf16_t const* const w_row = w + static_cast<int64_t>(tile * kTileN + g) * kHiddenSize +
                              static_cast<int64_t>(chunk_begin) * kChunkK + static_cast<int64_t>(t) * 16;
  U32x8 w_reg[kMaxChunks][2];
#pragma unroll
  for (uint32_t c = 0u; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
      w_reg[c][0] = ldg256(w_row + static_cast<int64_t>(c) * kChunkK);
      w_reg[c][1] = ldg256(w_row + static_cast<int64_t>(8) * kHiddenSize + static_cast<int64_t>(c) * kChunkK);
    }
  }

  uint32_t const cluster_slice =
      (kClusterSize > 1u && kNumOutputs > rank * kSlice) ? std::min<uint32_t>(kSlice, kNumOutputs - rank * kSlice) : 0u;
  if constexpr (kClusterSize > 1u) {
    if (tid == 0u) {
      ptx::mbar_init(&s_bar, 1u);
      ptx::mbar_arrive_expect_tx(&s_bar, kClusterSize * cluster_slice * static_cast<uint32_t>(sizeof(float)));
      ptx::fence_barrier_init();
    }
    ptx::bar_cluster_arrive_relaxed();
  }

  PDLWaitPrimary<kUsePDL>();

  bf16_t const* x_row[kMTiles];
#pragma unroll
  for (uint32_t i = 0u; i < kMTiles; ++i) {
    int32_t const m = std::min<int32_t>(static_cast<int32_t>(token_begin + i * 8u + g), num_tokens - 1);
    x_row[i] = x + static_cast<int64_t>(m) * stride_x + static_cast<int64_t>(chunk_begin) * kChunkK +
               static_cast<int64_t>(t) * 16;
  }

  float acc[kMTiles][4];
#pragma unroll
  for (uint32_t i = 0u; i < kMTiles; ++i) {
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      acc[i][r] = 0.0f;
    }
  }
#pragma unroll
  for (uint32_t c = 0u; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
      U32x8 x_reg[kMTiles];
#pragma unroll
      for (uint32_t i = 0u; i < kMTiles; ++i) {
        x_reg[i] = ldg256(x_row[i] + static_cast<int64_t>(c) * kChunkK);
      }
#pragma unroll
      for (uint32_t s = 0u; s < 4u; ++s) {
        uint32_t const a[4] = {
            w_reg[c][0].v[2u * s],
            w_reg[c][1].v[2u * s],
            w_reg[c][0].v[2u * s + 1u],
            w_reg[c][1].v[2u * s + 1u],
        };
#pragma unroll
        for (uint32_t i = 0u; i < kMTiles; ++i) {
          uint32_t const b[2] = {x_reg[i].v[2u * s], x_reg[i].v[2u * s + 1u]};
          ptx::mma_m16n8k16_bf16(acc[i], a, b);
        }
      }
    }
  }

#pragma unroll
  for (uint32_t i = 0u; i < kMTiles; ++i) {
    *reinterpret_cast<float4*>(&s_partial[warp_id][(i * 32u + lane_id) * 4u]) =
        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  }
  __syncthreads();

  auto const cta_sum = [&](uint32_t const o) -> float {
    float sum = s_partial[0][o];
#pragma unroll
    for (uint32_t w_idx = 1u; w_idx < kNumWarps; ++w_idx) {
      sum += s_partial[w_idx][o];
    }
    return sum;
  };

  float* const out_base = out + static_cast<int64_t>(tile * kTileN);
  auto const store = [&](uint32_t const o, float const val) {
    uint32_t const lane = (o >> 2) & 31u;
    uint32_t const tok = token_begin + (o >> 7) * 8u + (lane & 3u) * 2u + (o & 1u);
    uint32_t const row = (lane >> 2) + ((o & 3u) >> 1) * 8u;
    if (static_cast<int32_t>(tok) < num_tokens) {
      out_base[static_cast<int64_t>(tok) * kNumExperts + row] = val;
    }
  };

  if constexpr (kClusterSize == 1u) {
    PDLTriggerSecondary<kUsePDL>();
    for (uint32_t o = tid; o < kNumOutputs; o += kNumWarps * 32u) {
      store(o, cta_sum(o));
    }
  } else {
    ptx::bar_cluster_wait_acquire();
    uint32_t const inbox = ptx::to_shared(&s_inbox[rank][0]);
    uint32_t const bar = ptx::to_shared(&s_bar);
    for (uint32_t o = tid; o < kNumOutputs; o += kNumWarps * 32u) {
      uint32_t const dst = o / kSlice;
      uint32_t const byte_off = (o % kSlice) * static_cast<uint32_t>(sizeof(float));
      ptx::st_async_4B(ptx::mapa_shared(inbox + byte_off, dst), cta_sum(o), ptx::mapa_shared(bar, dst));
    }
    ptx::mbar_wait_parity_cluster(&s_bar, 0u);
    PDLTriggerSecondary<kUsePDL>();
    for (uint32_t o = tid; o < cluster_slice; o += kNumWarps * 32u) {
      float sum = s_inbox[0][o];
#pragma unroll
      for (uint32_t r = 1u; r < kClusterSize; ++r) {
        sum += s_inbox[r][o];
      }
      store(rank * kSlice + o, sum);
    }
  }
}

template <uint32_t kTopK, typename MapT, bool kUsePDL>
__global__ __launch_bounds__(device::fast_mega_gate::kTopKBlockThreads) void fast_mega_gate_topk_hw_kernel(
    float const* __restrict__ logits,
    float const* __restrict__ bias,
    float const* __restrict__ img_bias,
    bool const* __restrict__ img_mask,
    bool const* __restrict__ valid_mask,
    MapT const* __restrict__ to_phys,
    int32_t const* __restrict__ log_cnt,
    int64_t* __restrict__ topk_idx,
    float* __restrict__ topk_weights,
    int32_t const map_stride,
    int32_t const ep_rank,
    float const scale_factor) {
  using namespace device;
  using namespace device::fast_mega_gate;

  int32_t const row = static_cast<int32_t>(blockIdx.x);
  uint32_t const e = threadIdx.x;
  uint32_t const warp = e >> 5;
  uint32_t const lane = e & 31u;

  float const b_main = (bias != nullptr) ? bias[e] : 0.0f;
  float const b_alt = (img_bias != nullptr) ? img_bias[e] : b_main;

  PDLWaitPrimary<kUsePDL>();

  if (valid_mask != nullptr && !valid_mask[row]) {
    PDLTriggerSecondary<kUsePDL>();
    if (e < kTopK) {
      topk_idx[static_cast<int64_t>(row) * kTopK + e] = -1;
      topk_weights[static_cast<int64_t>(row) * kTopK + e] = 0.0f;
    }
    return;
  }

  float const b = ((img_mask != nullptr) && img_mask[row]) ? b_alt : b_main;
  float const act = ds_sqrtsoftplus(logits[static_cast<int64_t>(row) * kNumExperts + e]);
  uint32_t key = float_to_key(act + b);

  __shared__ uint32_t sm_key[kTopKNumWarps * kTopK];
  __shared__ uint32_t sm_id[kTopKNumWarps * kTopK];
  __shared__ float sm_act[kTopKNumWarps * kTopK];

#pragma unroll
  for (uint32_t k = 0u; k < kTopK; ++k) {
    uint32_t const top = __reduce_max_sync(0xFFFFFFFFu, key);
    uint32_t const eq = __ballot_sync(0xFFFFFFFFu, key == top);
    uint32_t const win_lane = static_cast<uint32_t>(__ffs(static_cast<int32_t>(eq)) - 1);
    if (lane == win_lane) {
      sm_key[warp * kTopK + k] = key;
      sm_id[warp * kTopK + k] = e;
      sm_act[warp * kTopK + k] = act;
      key = 0u;
    }
  }
  __syncthreads();
  if (warp != 0u) {
    return;
  }

  constexpr uint32_t kNumCandidates = kTopKNumWarps * kTopK;
  constexpr uint32_t kSlots = (kNumCandidates + 31u) / 32u;
  uint32_t ck[kSlots];
  uint32_t ci[kSlots];
#pragma unroll
  for (uint32_t j = 0u; j < kSlots; ++j) {
    uint32_t const c = lane + 32u * j;
    ck[j] = (c < kNumCandidates) ? sm_key[c] : 0u;
    ci[j] = (c < kNumCandidates) ? sm_id[c] : kNumExperts;
  }

  float sum = 0.0f;
  float w = 0.0f;
  uint32_t le = 0u;
#pragma unroll
  for (uint32_t k = 0u; k < kTopK; ++k) {
    uint32_t best = ck[0];
#pragma unroll
    for (uint32_t j = 1u; j < kSlots; ++j) {
      best = std::max<uint32_t>(best, ck[j]);
    }
    uint32_t const top = __reduce_max_sync(0xFFFFFFFFu, best);
    uint32_t mine = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t j = 0u; j < kSlots; ++j) {
      if (ck[j] == top) {
        mine = std::min<uint32_t>(mine, ci[j]);
      }
    }
    uint32_t const id = __reduce_min_sync(0xFFFFFFFFu, mine);
    int32_t slot = -1;
#pragma unroll
    for (uint32_t j = 0u; j < kSlots; ++j) {
      if (ck[j] == top && ci[j] == id) {
        slot = static_cast<int32_t>(lane + 32u * j);
        ck[j] = 0u;
      }
    }
    uint32_t const owner = __ballot_sync(0xFFFFFFFFu, slot >= 0);
    int32_t const src = __shfl_sync(0xFFFFFFFFu, slot, __ffs(static_cast<int32_t>(owner)) - 1);
    float const act_k = sm_act[src];
    sum += act_k;
    if (lane == k) {
      w = act_k;
      le = id;
    }
  }

  // Release dependent mega_moe after reduction so downstream CTAs do not starve gate SMs.
  PDLTriggerSecondary<kUsePDL>();

  if (lane < kTopK) {
    w = w / (sum + 1e-20f) * scale_factor;
    int64_t pe = static_cast<int64_t>(le);
    if (to_phys != nullptr) {
      int32_t const cnt = (log_cnt != nullptr) ? log_cnt[le] : 1;
      int64_t const slot =
          (cnt > 1) ? ((static_cast<int64_t>(ep_rank) + static_cast<int64_t>(row) * kEplbReplicaStride) % cnt) : 0;
      pe = static_cast<int64_t>(to_phys[static_cast<int64_t>(le) * map_stride + slot]);
    }
    topk_idx[static_cast<int64_t>(row) * kTopK + lane] = pe;
    topk_weights[static_cast<int64_t>(row) * kTopK + lane] = w;
  }
}

template <bool kUsePDL>
struct FastMegaGateSM103Kernel {
 private:
  template <typename T>
  static T const* opt_1d_ptr(
      tvm::ffi::Optional<tvm::ffi::TensorView> const& opt, int64_t const size, host::SymbolicDevice& dev) {
    if (!opt.has_value()) {
      return nullptr;
    }
    auto const& t = opt.value();
    host::TensorMatcher({size}).with_dtype<T>().with_device(dev).verify(t);
    return static_cast<T const*>(t.data_ptr());
  }

  static bool const* opt_bool_ptr(
      tvm::ffi::Optional<tvm::ffi::TensorView> const& opt, host::SymbolicSize& size, host::SymbolicDevice& dev) {
    if (!opt.has_value()) {
      return nullptr;
    }
    auto const& t = opt.value();
    host::TensorMatcher({size}).with_device(dev).verify(t);
    CHECK_HOST(t.dtype().code == kDLBool && t.dtype().bits == 8) << "mask must be bool";
    return static_cast<bool const*>(t.data_ptr());
  }

 public:
  static void run(
      tvm::ffi::TensorView const x,
      tvm::ffi::TensorView const w,
      tvm::ffi::TensorView const logits,
      tvm::ffi::Optional<tvm::ffi::TensorView> const bias,
      tvm::ffi::Optional<tvm::ffi::TensorView> const img_bias,
      tvm::ffi::Optional<tvm::ffi::TensorView> const img_mask,
      tvm::ffi::Optional<tvm::ffi::TensorView> const valid_mask,
      tvm::ffi::Optional<tvm::ffi::TensorView> const to_phys,
      tvm::ffi::Optional<tvm::ffi::TensorView> const log_cnt,
      tvm::ffi::TensorView const topk_idx,
      tvm::ffi::TensorView const topk_weights,
      int32_t const ep_rank,
      float const scale_factor) {
    using namespace host;
    using namespace device::fast_mega_gate;

    auto m_sym = SymbolicSize{"num_tokens"};
    auto k_sym = SymbolicSize{"top_k"};
    auto dev_sym = SymbolicDevice{};
    dev_sym.set_options<kDLCUDA>();

    TensorMatcher({m_sym, kHiddenSize})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(dev_sym)
        .ensure_alignment(32)
        .verify(x);
    TensorMatcher({kNumExperts, kHiddenSize}).with_dtype<bf16_t>().with_device(dev_sym).ensure_alignment(32).verify(w);
    TensorMatcher({m_sym, kNumExperts}).with_dtype<fp32_t>().with_device(dev_sym).verify(logits);
    TensorMatcher({m_sym, k_sym}).with_dtype<int64_t>().with_device(dev_sym).verify(topk_idx);
    TensorMatcher({m_sym, k_sym}).with_dtype<fp32_t>().with_device(dev_sym).verify(topk_weights);

    int32_t const num_tokens = static_cast<int32_t>(m_sym.unwrap());
    int32_t const topk = static_cast<int32_t>(k_sym.unwrap());
    CHECK_HOST(topk == 6 || topk == 8) << "fast_mega_gate_sm103 requires top_k in {6, 8}, got " << topk;
    CHECK_HOST(ep_rank >= 0) << "fast_mega_gate_sm103 requires ep_rank >= 0, got " << ep_rank;

    void const* to_phys_ptr = nullptr;
    int32_t map_stride = 0;
    bool map_i64 = false;
    if (to_phys.has_value()) {
      auto const& t = to_phys.value();
      TensorMatcher({kNumExperts, -1}).with_dtype<int32_t, int64_t>().with_device(dev_sym).verify(t);
      to_phys_ptr = t.data_ptr();
      map_stride = static_cast<int32_t>(t.size(1));
      CHECK_HOST(map_stride > 0) << "fast_mega_gate_sm103: to_phys must have non-zero second dimension";
      map_i64 = host::is_type<int64_t>(t.dtype());
    }

    DLDevice const device = dev_sym.unwrap();
    auto const logits_ptr = static_cast<float*>(logits.data_ptr());
    auto const bias_ptr = opt_1d_ptr<fp32_t>(bias, kNumExperts, dev_sym);
    auto const img_bias_ptr = opt_1d_ptr<fp32_t>(img_bias, kNumExperts, dev_sym);
    auto const img_mask_ptr = opt_bool_ptr(img_mask, m_sym, dev_sym);
    auto const valid_mask_ptr = opt_bool_ptr(valid_mask, m_sym, dev_sym);
    auto const log_cnt_ptr = opt_1d_ptr<int32_t>(log_cnt, kNumExperts, dev_sym);
    if (num_tokens <= 0) {
      return;
    }

    auto const x_ptr = static_cast<bf16_t const*>(x.data_ptr());
    auto const w_ptr = static_cast<bf16_t const*>(w.data_ptr());
    int64_t const stride_x = x.stride(0);

    auto const launch_mma = [&]<uint32_t kNumWarps, uint32_t kClusterSize, uint32_t kMTiles>() {
      uint32_t const grid_y = (static_cast<uint32_t>(num_tokens) + kMTiles * 8u - 1u) / (kMTiles * 8u);
      auto const fn = fast_mega_gate_mma_kernel<kNumWarps, kClusterSize, kMTiles, kUsePDL>;
      if constexpr (kClusterSize > 1u) {
        runtime::init_per_device(device, [fn] {
          CHECK_CUDA(::cudaFuncSetAttribute(fn, ::cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        });
      }
      auto const cluster =
          kClusterSize > 1u ? std::optional<dim3>{dim3{kClusterSize, 1u, 1u}} : std::optional<dim3>{std::nullopt};
      LaunchKernel(dim3(kNumNTiles * kClusterSize, grid_y, 1u), dim3(kNumWarps * 32u, 1u, 1u), device)
          .config({.use_pdl = kUsePDL, .cluster_dim = cluster})(fn, x_ptr, w_ptr, logits_ptr, num_tokens, stride_x);
    };

    // SM103a (152 SMs) 1-wave schedule for M<=192.
    if (num_tokens <= 32) {
      launch_mma.template operator()<8u, 5u, 2u>();
    } else if (num_tokens <= 48) {
      launch_mma.template operator()<8u, 4u, 3u>();
    } else if (num_tokens <= 72) {
      launch_mma.template operator()<16u, 2u, 3u>();
    } else if (num_tokens <= 96) {
      launch_mma.template operator()<16u, 2u, 4u>();
    } else {
      launch_mma.template operator()<16u, 1u, 4u>();
    }

    auto const launch_topk = [&]<uint32_t kTopK, typename MapT>() {
      LaunchKernel(dim3(static_cast<uint32_t>(num_tokens), 1u, 1u), dim3(kTopKBlockThreads, 1u, 1u), device)
          .config({.use_pdl = kUsePDL})(
              fast_mega_gate_topk_hw_kernel<kTopK, MapT, kUsePDL>,
              logits_ptr,
              bias_ptr,
              img_bias_ptr,
              img_mask_ptr,
              valid_mask_ptr,
              static_cast<MapT const*>(to_phys_ptr),
              log_cnt_ptr,
              static_cast<int64_t*>(topk_idx.data_ptr()),
              static_cast<float*>(topk_weights.data_ptr()),
              map_stride,
              ep_rank,
              scale_factor);
    };
    auto const dispatch_topk = [&]<uint32_t kTopK>() {
      if (map_i64) {
        launch_topk.template operator()<kTopK, int64_t>();
      } else {
        launch_topk.template operator()<kTopK, int32_t>();
      }
    };
    if (topk == 6) {
      dispatch_topk.template operator()<6u>();
    } else {
      dispatch_topk.template operator()<8u>();
    }
  }
};

}  // namespace sglang
