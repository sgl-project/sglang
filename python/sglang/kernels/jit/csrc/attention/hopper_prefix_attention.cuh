// Gated attention from M suffix tokens to a prefix KV cache plus the suffix itself (Hopper):
//   out = sigmoid(gate) * softmax(q @ concat(prefix_k, k)^T / sqrt(D)) @ concat(prefix_v, v)
// The raw QKV projection comes in, and q and k are RMS-normalized and rotated here. The prefix length is read on the
// device, so one launch (and one captured graph) serves every length.
//
// A cluster owns one query head and deals the keys to its CTAs in tiles of 64. One warp issues the TMA copies, one warp
// group computes. Every CTA keeps a running row maximum, and the partial sums meet over DSMEM.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/wgmma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

template <uint32_t kHeads_, uint32_t kKvHeads_, uint32_t kCluster_, uint32_t kStages_>
struct PrefixAttnTrait {
  static constexpr uint32_t kHeads = kHeads_;
  static constexpr uint32_t kKvHeads = kKvHeads_;
  static constexpr uint32_t kCluster = kCluster_;
  static constexpr uint32_t kStages = kStages_;

  static constexpr uint32_t kDim = 256;
  static constexpr uint32_t kHalf = 32;  // the rotation mixes value i with value i + 32 for i < 32
  static constexpr uint32_t kTile = 64;  // rows of a tile, and the most suffix tokens
  static constexpr uint32_t kRowWidth = 2 * (kHeads + kKvHeads) * kDim;  // q and gate per head, then k, then v
  static constexpr uint32_t kSpan = 128;                                 // bytes of one swizzled row
  static constexpr uint32_t kSpanValues = kSpan / sizeof(bf16_t);
  static constexpr uint32_t kBlocks = kDim / kSpanValues;
  static constexpr uint32_t kBytesBlock = kTile * kSpan;
  static constexpr uint32_t kComputeThreads = 4 * device::kWarpThreads;
  static constexpr uint32_t kNumThreads = kComputeThreads + device::kWarpThreads;

  // Shared memory: the q tile, then stages of one k and one v tile, then the barriers.
  static constexpr uint32_t kBytesTile = kBlocks * kBytesBlock;
  static constexpr uint32_t kBytesStage = 2 * kBytesTile;
  static constexpr uint32_t kStageOffset = kBytesTile;
  static constexpr uint32_t kBarOffset = kStageOffset + kStages * kBytesStage;
  static constexpr uint32_t kSmemBytes = kBarOffset + (2 * kStages + 1) * sizeof(uint64_t);

  // The partial sums of the 32 float4 chunks of each lane go to the CTAs of the cluster in runs of kChunksPerRank, and
  // the last run can be shorter. They and the (max, sum) pairs of every row reuse the stages.
  static constexpr uint32_t kChunks = kDim / 8;
  static constexpr uint32_t kChunksPerRank = (kChunks + kCluster - 1) / kCluster;
  static constexpr uint32_t kRankVecs = kChunksPerRank * kComputeThreads;
  static constexpr uint32_t kStatVecs = kTile / 2;
  static constexpr uint32_t kInboxOffset = kStageOffset;
  static constexpr uint32_t kStatOffset = kInboxOffset + kCluster * kRankVecs * sizeof(float4);

  static_assert(kHeads % kKvHeads == 0);
  static_assert(kCluster >= 2 && kCluster <= 8);
  static_assert(kStatOffset + kCluster * kStatVecs * sizeof(float4) <= kBarOffset);
};

struct PrefixAttnParams {
  const bf16_t* qkv;
  const int32_t* prefix_len;
  const float* cos;
  const float* sin;
  const float* q_gain;
  const float* k_gain;
  bf16_t* out;
  uint32_t m;
  float eps;
};

namespace prefix_attn {

using namespace device;

/// Two packed bf16 values as floats.
SGL_DEVICE float lo(uint32_t v) {
  return __uint_as_float(v << 16);
}
SGL_DEVICE float hi(uint32_t v) {
  return __uint_as_float(v & 0xFFFF0000u);
}
SGL_DEVICE uint32_t pack(float a, float b) {
  const bf16x2_t v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

/// Stores to the shared memory of a cluster peer. A cluster barrier makes the value visible there.
SGL_DEVICE void store_peer(uint32_t addr, const float4& v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

/// A lane holds words w, w + 16, w + 64 and w + 80 of the 128 packed words of a row. Lanes 0 to 15 thus hold both
/// values of each rotated pair, in words 0 and 1.
SGL_DEVICE uint32_t row_word(uint32_t i) {
  const uint32_t lane = get_lane_id();
  return (i / 2) * 64 + (lane / 16) * 32 + lane % 16 + (i % 2) * 16;
}

/// Shared-memory address of word `word` of row `row` of a 128-byte-swizzled 64-row tile.
SGL_DEVICE uint32_t* tile_word(uint8_t* tile, uint32_t row, uint32_t word) {
  const uint32_t chunk = ((word % 32) / 4) ^ (row % 8);
  return reinterpret_cast<uint32_t*>(tile + (word / 32) * 64 * 128 + row * 128 + chunk * 16 + (word % 4) * 4);
}

/// The rows warp, warp + 4, ... of the rotation table, for the lanes that rotate.
struct Rotation {
  float2 cos[16];
  float2 sin[16];

  SGL_DEVICE void load(const PrefixAttnParams& p, uint32_t warp) {
    const uint32_t lane = get_lane_id();
#pragma unroll
    for (uint32_t r = 0; r < 16; ++r) {
      const uint32_t row = 4 * r + warp;
      const bool used = lane < 16 && row < p.m;
      cos[r] = used ? reinterpret_cast<const float2*>(p.cos)[row * 16 + lane] : make_float2(1.0f, 1.0f);
      sin[r] = used ? reinterpret_cast<const float2*>(p.sin)[row * 16 + lane] : make_float2(0.0f, 0.0f);
    }
  }
};

/// RMS-normalizes rows warp, warp + 4, ... of a raw tile in place, scales them by `gain` and rotates them. Rows past
/// the suffix are zero and stay zero.
SGL_DEVICE void normalize_tile(uint8_t* tile, uint32_t warp, const Rotation& rot, const float2 (&gain)[4], float eps) {
  constexpr uint32_t kBatch = 8;  // rows in registers at a time
#pragma unroll
  for (uint32_t first = 0; first < 16; first += kBatch) {
    float2 v[kBatch][4];
    float sum[kBatch];
#pragma unroll
    for (uint32_t r = 0; r < kBatch; ++r) {
      sum[r] = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t w = *tile_word(tile, 4 * (first + r) + warp, row_word(i));
        v[r][i] = make_float2(lo(w), hi(w));
        sum[r] += v[r][i].x * v[r][i].x + v[r][i].y * v[r][i].y;
      }
    }
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset /= 2) {
#pragma unroll
      for (uint32_t r = 0; r < kBatch; ++r) {
        sum[r] += __shfl_xor_sync(device::warp::kFullMask, sum[r], offset);
      }
    }
#pragma unroll
    for (uint32_t r = 0; r < kBatch; ++r) {
      const float inv = rsqrtf(sum[r] * (1.0f / 256) + eps);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        v[r][i].x *= inv * gain[i].x;
        v[r][i].y *= inv * gain[i].y;
      }
      // The table is the identity in the lanes that hold no rotated pair.
      const float2 a = v[r][0];
      const float2 b = v[r][1];
      const float2 c = rot.cos[first + r];
      const float2 s = rot.sin[first + r];
      v[r][0] = make_float2(a.x * c.x - b.x * s.x, a.y * c.y - b.y * s.y);
      v[r][1] = make_float2(b.x * c.x + a.x * s.x, b.y * c.y + a.y * s.y);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        *tile_word(tile, 4 * (first + r) + warp, row_word(i)) = pack(v[r][i].x, v[r][i].y);
      }
    }
  }
}

}  // namespace prefix_attn

template <typename Trait, bool kUsePDL>
__global__ __launch_bounds__(Trait::kNumThreads, 1) void hopper_prefix_attention_kernel(
    const __grid_constant__ CUtensorMap map_qkv,
    const __grid_constant__ CUtensorMap map_k,
    const __grid_constant__ CUtensorMap map_v,
    const __grid_constant__ PrefixAttnParams p) {
  using namespace device;
  using namespace prefix_attn;
  constexpr uint32_t kDim = Trait::kDim;
  constexpr uint32_t kTile = Trait::kTile;
  constexpr uint32_t kStages = Trait::kStages;
  constexpr uint32_t kCluster = Trait::kCluster;
  constexpr uint32_t kBlocks = Trait::kBlocks;

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t base = ptx::to_shared(&smem[0]);
  const uint32_t bars = base + Trait::kBarOffset;
  const auto full = [&](uint32_t s) { return bars + 8 * s; };
  const auto empty = [&](uint32_t s) { return bars + 8 * (kStages + s); };
  const uint32_t q_bar = bars + 8 * 2 * kStages;
  const auto stage_k = [&](uint32_t s) { return base + Trait::kStageOffset + s * Trait::kBytesStage; };
  const auto stage_v = [&](uint32_t s) { return stage_k(s) + Trait::kBytesTile; };

  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = get_lane_id();
  const uint32_t rank = blockIdx.x % kCluster;
  const uint32_t head = blockIdx.x / kCluster;
  const uint32_t kv_head = head / (Trait::kHeads / Trait::kKvHeads);

  if (threadIdx.x == 0) {
#pragma unroll
    for (uint32_t s = 0; s < kStages; ++s) {
      ptx::mbar_init(full(s), 1);
      ptx::mbar_init(empty(s), 4);
    }
    ptx::mbar_init(q_bar, 1);
    ptx::fence_barrier_init();
  }
  __syncthreads();

  // Slot t of the cluster belongs to rank t % kCluster. The suffix takes slots 0 and kCluster, both of rank 0, because
  // its keys also need normalizing. The prefix tiles fill the other slots in order.
  const auto prefix_len = static_cast<uint32_t>(*p.prefix_len);
  const uint32_t prefix_tiles = div_ceil(prefix_len, kTile);
  const uint32_t slots = prefix_tiles + 1 + (prefix_tiles >= kCluster);
  const uint32_t steps = slots > rank ? div_ceil(slots - rank, kCluster) - (rank == 0 && slots > kCluster) : 0;
  const auto first_key = [&](uint32_t i) {
    const uint32_t slot = (i + (rank == 0)) * kCluster + rank;
    return (slot - 1 - (slot >= kCluster)) * kTile;
  };

  if (warp == 4) {
    if (lane == 0) {
      const auto load_prefix = [&](uint32_t i) {
        const uint32_t s = i % kStages;
        const auto key = static_cast<int32_t>(first_key(i));
        ptx::mbar_arrive_expect_tx(full(s), Trait::kBytesStage);
#pragma unroll
        for (uint32_t b = 0; b < kBlocks; ++b) {
          const uint32_t offset = b * Trait::kBytesBlock;
          const int32_t d = b * Trait::kSpanValues;
          ptx::cp_async_bulk_tensor_3d(stage_k(s) + offset, &map_k, d, key, kv_head, full(s));
          ptx::cp_async_bulk_tensor_3d(stage_v(s) + offset, &map_v, d, key, kv_head, full(s));
        }
      };
      const auto load_suffix = [&](uint32_t dst, uint32_t column, uint32_t bar) {
#pragma unroll
        for (uint32_t b = 0; b < kBlocks; ++b) {
          ptx::cp_async_bulk_tensor_2d(
              dst + b * Trait::kBytesBlock, &map_qkv, static_cast<int32_t>(column + b * Trait::kSpanValues), 0, bar);
        }
      };
      // The prefix does not depend on the previous kernel, so its first stages load before the wait.
#pragma unroll 1
      for (uint32_t i = rank == 0; i < min(steps, kStages); ++i) {
        load_prefix(i);
      }
      PDLWaitPrimary<kUsePDL>();
      PDLTriggerSecondary<kUsePDL>();
      ptx::mbar_arrive_expect_tx(q_bar, Trait::kBytesTile);
      load_suffix(base, head * 2 * kDim, q_bar);
      if (rank == 0) {
        const uint32_t k_column = (2 * Trait::kHeads + kv_head) * kDim;
        ptx::mbar_arrive_expect_tx(full(0), Trait::kBytesStage);
        load_suffix(stage_k(0), k_column, full(0));
        load_suffix(stage_v(0), k_column + Trait::kKvHeads * kDim, full(0));
      }
#pragma unroll 1
      for (uint32_t i = kStages; i < steps; ++i) {
        ptx::mbar_wait_parity(empty(i % kStages), (i / kStages - 1) & 1);
        load_prefix(i);
      }
    }
    __syncwarp();
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
      ptx::bar_cluster_arrive_release();
      ptx::bar_cluster_wait_acquire();
    }
    return;
  }

  {
    const auto load_gain = [&](const float* src, float2(&gain)[4]) {
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        gain[i] = reinterpret_cast<const float2*>(src)[row_word(i)];
      }
    };
    float2 q_gain[4];
    float2 k_gain[4];
    Rotation rot;
    load_gain(p.q_gain, q_gain);
    load_gain(p.k_gain, k_gain);
    rot.load(p, warp);
    PDLWaitPrimary<kUsePDL>();
    ptx::mbar_wait_parity(q_bar, 0);
    normalize_tile(smem, warp, rot, q_gain, p.eps);
    if (rank == 0) {
      ptx::mbar_wait_parity(full(0), 0);
      normalize_tile(smem + Trait::kStageOffset, warp, rot, k_gain, p.eps);
    }
    // wgmma reads the normalized tiles through the async proxy.
    ptx::fence_proxy_async_shared();
    ptx::bar_sync(1, Trait::kComputeThreads);
  }

  // Lane l of warp w holds rows 16 w + l / 4 (index 0) and that row + 8 (index 1) of every operand.
  const float scale = rsqrtf(static_cast<float>(kDim));
  float row_max[2] = {-1e30f, -1e30f};
  float row_sum[2] = {0.0f, 0.0f};
  float acc[kDim / 2];
#pragma unroll
  for (uint32_t i = 0; i < kDim / 2; ++i) {
    acc[i] = 0.0f;
  }
  uint32_t prob[kTile / 4];
  const uint64_t desc_q = ptx::wgmma_desc_sw128(base);
  const uint64_t desc_k = ptx::wgmma_desc_sw128(stage_k(0));
  const uint64_t desc_v = ptx::wgmma_desc_sw128(stage_v(0), Trait::kBytesBlock);
  const auto add_values = [&](uint32_t s) {
    ptx::wgmma_fence();
#pragma unroll
    for (uint32_t t = 0; t < kTile / 16; ++t) {
      const uint32_t a[4] = {prob[4 * t], prob[4 * t + 1], prob[4 * t + 2], prob[4 * t + 3]};
      ptx::wgmma_m64n256k16_bf16_reg(
          acc, a, ptx::wgmma_desc_offset(desc_v, s * Trait::kBytesStage + 16 * t * Trait::kSpan));
    }
    ptx::wgmma_commit();
  };

  float score[kTile / 2];
  float shrink[2];
  const auto add_scores = [&](uint32_t i) {
    const uint32_t s = i % kStages;
    ptx::mbar_wait_parity(full(s), (i / kStages) & 1);
    ptx::wgmma_fence();
#pragma unroll
    for (uint32_t b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (uint32_t k = 0; k < 4; ++k) {
        ptx::wgmma_m64k16_bf16<kTile>(
            score,
            ptx::wgmma_desc_offset(desc_q, b * Trait::kBytesBlock + 32 * k),
            ptx::wgmma_desc_offset(desc_k, s * Trait::kBytesStage + b * Trait::kBytesBlock + 32 * k),
            b + k > 0);
      }
    }
    ptx::wgmma_commit();
  };
  // Turns the scores of step i into weights relative to the new row maximum. `shrink` rescales the older sums to it.
  const auto soften = [&](uint32_t i) {
    ptx::wgmma_pin(score);
    const uint32_t valid = i == 0 && rank == 0 ? p.m : prefix_len - first_key(i);
    float peak[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (uint32_t j = 0; j < kTile / 2; ++j) {
      const uint32_t column = 8 * (j / 4) + 2 * (lane % 4) + j % 2;
      score[j] = column < valid ? score[j] * scale : -INFINITY;
      peak[j / 2 % 2] = fmaxf(peak[j / 2 % 2], score[j]);
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      peak[r] = fmaxf(peak[r], __shfl_xor_sync(device::warp::kFullMask, peak[r], 1));
      peak[r] = fmaxf(peak[r], __shfl_xor_sync(device::warp::kFullMask, peak[r], 2));
      const float next = fmaxf(row_max[r], peak[r]);
      shrink[r] = __expf(row_max[r] - next);
      row_max[r] = next;
      row_sum[r] *= shrink[r];
    }
#pragma unroll
    for (uint32_t j = 0; j < kTile / 2; ++j) {
      score[j] = __expf(score[j] - row_max[j / 2 % 2]);
      row_sum[j / 2 % 2] += score[j];
    }
  };
  const auto set_prob = [&] {
#pragma unroll
    for (uint32_t j = 0; j < kTile / 4; ++j) {
      prob[j] = pack(score[2 * j], score[2 * j + 1]);
    }
  };

  if (steps > 0) {
    // The first and last tiles sit outside the loop: ptxas 12.4 serializes wgmma groups that a branch can skip.
    add_scores(0);
    ptx::wgmma_wait<0>();
    soften(0);
    set_prob();
#pragma unroll 1
    for (uint32_t i = 1; i < steps; ++i) {
      add_scores(i);
      add_values((i - 1) % kStages);
      ptx::wgmma_wait<1>();
      soften(i);
      ptx::wgmma_wait<0>();
      ptx::wgmma_pin(acc);
      if (lane == 0) ptx::mbar_arrive(empty((i - 1) % kStages));
      if (shrink[0] != 1.0f || shrink[1] != 1.0f) {
#pragma unroll
        for (uint32_t j = 0; j < kDim / 2; ++j) {
          acc[j] *= shrink[j / 2 % 2];
        }
      }
      set_prob();
    }
    add_values((steps - 1) % kStages);
    ptx::wgmma_wait<0>();
    ptx::wgmma_pin(acc);
  }
#pragma unroll
  for (uint32_t r = 0; r < 2; ++r) {
    row_sum[r] += __shfl_xor_sync(device::warp::kFullMask, row_sum[r], 1);
    row_sum[r] += __shfl_xor_sync(device::warp::kFullMask, row_sum[r], 2);
  }

  const uint32_t row0 = warp * 16 + lane / 4;
  const auto column = [&](uint32_t c) { return 8 * (rank * Trait::kChunksPerRank + c) + 2 * (lane % 4); };
  uint32_t gate[Trait::kChunksPerRank][2];
#pragma unroll
  for (uint32_t c = 0; c < Trait::kChunksPerRank; ++c) {
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      const uint32_t row = row0 + 8 * r;
      if (row < p.m && column(c) < kDim) {
        gate[c][r] =
            *reinterpret_cast<const uint32_t*>(p.qkv + row * Trait::kRowWidth + head * 2 * kDim + kDim + column(c));
      }
    }
  }

  // Past this barrier no CTA of the cluster reads its stages, so they can receive the partial sums.
  ptx::bar_cluster_arrive_release();
  ptx::bar_cluster_wait_acquire();
  const uint32_t stat_slot = warp * 8 + lane / 4;
  if (lane % 4 == 0) {
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      const uint32_t dst = base + Trait::kStatOffset + (rank * Trait::kStatVecs + stat_slot) * sizeof(float4);
      store_peer(ptx::mapa_shared(dst, r), make_float4(row_max[0], row_sum[0], row_max[1], row_sum[1]));
    }
  }
#pragma unroll
  for (uint32_t c = 0; c < Trait::kChunks; ++c) {
    const uint32_t r = c / Trait::kChunksPerRank;
    const uint32_t slot = rank * Trait::kRankVecs + (c % Trait::kChunksPerRank) * Trait::kComputeThreads + threadIdx.x;
    store_peer(
        ptx::mapa_shared(base + Trait::kInboxOffset + slot * sizeof(float4), r),
        make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]));
  }

  ptx::bar_cluster_arrive_release();
  ptx::bar_cluster_wait_acquire();

  const auto* stats = reinterpret_cast<const float4*>(&smem[Trait::kStatOffset]);
  const auto* inbox = reinterpret_cast<const float4*>(&smem[Trait::kInboxOffset]);
  float weight[kCluster][2];
  float peak[2] = {-INFINITY, -INFINITY};
  float total[2] = {0.0f, 0.0f};
#pragma unroll
  for (uint32_t r = 0; r < kCluster; ++r) {
    const float4 v = stats[r * Trait::kStatVecs + stat_slot];
    peak[0] = fmaxf(peak[0], v.x);
    peak[1] = fmaxf(peak[1], v.z);
  }
#pragma unroll
  for (uint32_t r = 0; r < kCluster; ++r) {
    const float4 v = stats[r * Trait::kStatVecs + stat_slot];
    weight[r][0] = __expf(v.x - peak[0]);
    weight[r][1] = __expf(v.z - peak[1]);
    total[0] += weight[r][0] * v.y;
    total[1] += weight[r][1] * v.w;
  }
  const float inv[2] = {1.0f / total[0], 1.0f / total[1]};
  const auto sigmoid = [](float v) { return 1.0f / (1.0f + __expf(-v)); };
#pragma unroll
  for (uint32_t c = 0; c < Trait::kChunksPerRank; ++c) {
    if (column(c) >= kDim) break;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      const float4 v = inbox[r * Trait::kRankVecs + c * Trait::kComputeThreads + threadIdx.x];
      sum[0] += weight[r][0] * v.x;
      sum[1] += weight[r][0] * v.y;
      sum[2] += weight[r][1] * v.z;
      sum[3] += weight[r][1] * v.w;
    }
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      const uint32_t row = row0 + 8 * r;
      if (row < p.m) {
        const uint32_t g = gate[c][r];
        *reinterpret_cast<uint32_t*>(p.out + (row * Trait::kHeads + head) * kDim + column(c)) =
            pack(sum[2 * r] * inv[r] * sigmoid(lo(g)), sum[2 * r + 1] * inv[r] * sigmoid(hi(g)));
      }
    }
  }
}

template <uint32_t kHeads, uint32_t kKvHeads, uint32_t kCluster, uint32_t kStages, bool kUsePDL>
struct HopperPrefixAttention {
  using Trait = PrefixAttnTrait<kHeads, kKvHeads, kCluster, kStages>;

  static void
  run(const tvm::ffi::TensorView qkv,
      const tvm::ffi::TensorView prefix_k,
      const tvm::ffi::TensorView prefix_v,
      const tvm::ffi::TensorView prefix_len,
      const tvm::ffi::TensorView cos,
      const tvm::ffi::TensorView sin,
      const tvm::ffi::TensorView q_gain,
      const tvm::ffi::TensorView k_gain,
      const tvm::ffi::TensorView out,
      const float eps) {
    using namespace host;
    auto rows = SymbolicSize{"M"};
    auto capacity = SymbolicSize{"capacity"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({rows, Trait::kRowWidth})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(qkv);
    TensorMatcher({kKvHeads, capacity, Trait::kDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(prefix_k)
        .verify(prefix_v);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(prefix_len);
    TensorMatcher({rows, Trait::kHalf})  //
        .with_dtype<float>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(cos)
        .verify(sin);
    TensorMatcher({Trait::kDim})  //
        .with_dtype<float>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(q_gain)
        .verify(k_gain);
    TensorMatcher({rows, kHeads * Trait::kDim})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(out);
    const auto m = static_cast<uint32_t>(rows.unwrap());
    CHECK_HOST(m >= 1 && m <= Trait::kTile) << "M=" << m << " outside [1, " << Trait::kTile << "]";

    const auto keys = static_cast<cuuint64_t>(capacity.unwrap());
    constexpr cuuint64_t kRowBytes = Trait::kDim * sizeof(bf16_t);
    const tma::TensorMapParams params{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
    const auto kv_map = [&](const tvm::ffi::TensorView& t) {
      return tma::make_map(
          t.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {Trait::kDim, keys, kKvHeads},
          {kRowBytes, keys * kRowBytes},
          {Trait::kSpanValues, Trait::kTile, 1},
          params);
    };
    const CUtensorMap map_qkv = tma::make_map(
        qkv.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {Trait::kRowWidth, m},
        {Trait::kRowWidth * sizeof(bf16_t)},
        {Trait::kSpanValues, Trait::kTile},
        params);
    const CUtensorMap map_k = kv_map(prefix_k);
    const CUtensorMap map_v = kv_map(prefix_v);
    const PrefixAttnParams p{
        .qkv = static_cast<const bf16_t*>(qkv.data_ptr()),
        .prefix_len = static_cast<const int32_t*>(prefix_len.data_ptr()),
        .cos = static_cast<const float*>(cos.data_ptr()),
        .sin = static_cast<const float*>(sin.data_ptr()),
        .q_gain = static_cast<const float*>(q_gain.data_ptr()),
        .k_gain = static_cast<const float*>(k_gain.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .m = m,
        .eps = eps,
    };

    constexpr auto kernel = hopper_prefix_attention_kernel<Trait, kUsePDL>;
    runtime::set_max_dynamic_smem_per_device<kernel>(device.unwrap(), Trait::kSmemBytes);
    LaunchKernel(kHeads * kCluster, Trait::kNumThreads, device.unwrap(), Trait::kSmemBytes)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3{kCluster, 1, 1}})(kernel, map_qkv, map_k, map_v, p);
  }
};

}  // namespace sglang
