// SPDX-License-Identifier: Apache-2.0
#pragma once

#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cutlass/cutlass.h>
#include <tvm/ffi/container/tensor.h>

#include <cstring>
#include <cuda.h>
#include <cuda_bf16.h>
#include <type_traits>
#include <utility>

namespace sglang::h3::hopper {

// W @ X^T in K-major tiles. Two consumer warp groups each accumulate
// two 64-row slices of W against the same token tile. The third warp
// group loads the operands and, for QKV, also normalizes completed tiles.
constexpr int kChannels = 128;
constexpr int kStep = 64;
constexpr int kThreads = 384;
constexpr int kRowBytes = kStep * sizeof(__nv_bfloat16);
constexpr int kWeightBytes = 2 * kChannels * kRowBytes;

using namespace cute::SM90::GMMA;

template <int Tokens, class MmaOp>
struct SwiGLU {
  using Mma = MmaOp;
  static constexpr int kTokens = Tokens, kStages = 3, kGroup = 8;
};

using SwiGLU192 = SwiGLU<192, MMA_64x192x16_F32BF16BF16_SS<Major::K, Major::K>>;
using SwiGLU200 = SwiGLU<200, MMA_64x200x16_F32BF16BF16_SS<Major::K, Major::K>>;
using SwiGLU208 = SwiGLU<208, MMA_64x208x16_F32BF16BF16_SS<Major::K, Major::K>>;

using Pair = __nv_bfloat162;
struct alignas(16) Vector {
  Pair data[4];
};

// Access each group of eight BF16 values as a single 128-bit word.
// The array of pairs alone can compile to four scalar global accesses.
static_assert(sizeof(Vector) == sizeof(uint4));

SGL_DEVICE Vector read_vector(const uint4* ptr) {
  uint4 chunk = *ptr;
  Vector value;
  memcpy(&value, &chunk, sizeof(value));
  return value;
}

SGL_DEVICE void write_vector(uint4* ptr, const Vector& value) {
  uint4 chunk;
  memcpy(&chunk, &value, sizeof(chunk));
  *ptr = chunk;
}

struct QKV {
  using Mma = MMA_64x192x16_F32BF16BF16_SS<Major::K, Major::K>;
  static constexpr int kTokens = 192, kStages = 3, kGroup = 12;
  uint4* out;
  const uint4 *qw, *kw, *cache;
  const int64_t* positions;
  int tokens, width;
  float eps;
};

// Three warps handle six rows at a time while the consumers start the next
// tile. Each half-warp implements the same 128-wide RMS reduction as
// fused_qknorm_rope_half_warp, with two partial sums per lane.
SGL_DEVICE void normalize(const QKV& p, uint32_t src, int start, int channel) {
  constexpr int kTokens = QKV::kTokens;
  const int id = threadIdx.x % 32, lane = id % 16;
  const int partner = lane < 6 ? id + 6 : (lane < 12 ? id - 6 : id);
  auto weight = read_vector((channel < p.width / 3 ? p.qw : p.kw) + lane);
  float2 w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    w[i] = __bfloat1622float2(weight.data[i]);

  // Three warps cover 64 rows each. Each lane fetches two positions
  // and broadcasts them to the half-warps that handle those rows.
  static_assert(kTokens == 3 * 64);
  const int warp = (threadIdx.x - 288) / 32;
  const int first = start + warp * 64 + id;
  const int first_pos = static_cast<int>(p.positions[min(first, p.tokens - 1)]);
  const int second_pos = static_cast<int>(p.positions[min(first + 32, p.tokens - 1)]);
#pragma unroll 2
  for (int j = 0; j < kTokens / 6; ++j) {
    int row = warp * 64 + j * 2 + id / 16;
    int token = start + row;
    uint32_t addr = src + ((lane / 8) * kTokens + row) * 128 + ((lane % 8) ^ (row % 8)) * 16;
    auto vec = *reinterpret_cast<const Vector*>(__cvta_shared_to_generic(addr));
    // NeoX rotation pairs the first two 48-wide intervals. Every lane
    // participates in the shuffles, including on the final partial tile.
    const int pos = __shfl_sync(0xffffffff, j < 16 ? first_pos : second_pos, 2 * (j % 16) + id / 16);
    auto cos = read_vector(p.cache + pos * 12 + lane % 6);
    auto sin = read_vector(p.cache + pos * 12 + lane % 6 + 6);
    if (lane < 6) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sin.data[i] = __hneg2(sin.data[i]);
    }

    float part[2] = {};
    float2 x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[i] = __bfloat1622float2(vec.data[i]);
      part[i / 2] += x[i].x * x[i].x;
      part[i / 2] += x[i].y * x[i].y;
    }
#pragma unroll
    for (int mask = 8; mask; mask >>= 1) {
      part[0] += __shfl_xor_sync(0xffffffff, part[0], mask);
      part[1] += __shfl_xor_sync(0xffffffff, part[1], mask);
    }
    float r = rsqrtf((part[0] + part[1]) / 128.0f + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      auto v = __floats2bfloat162_rn(x[i].x * r * w[i].x, x[i].y * r * w[i].y);
      auto other = __shfl_sync(0xffffffff, v, partner);
      if (lane < 12) {
        v = __hadd2_rn(__hmul2_rn(v, cos.data[i]), __hmul2_rn(other, sin.data[i]));
      }
      vec.data[i] = v;
    }
    if (token < p.tokens) {
      write_vector(p.out + token * (p.width / 8) + channel / 8 + lane, vec);
    }
  }
}

template <class Op>
struct Layout {
  static constexpr int kStageBytes = kWeightBytes + Op::kTokens * kRowBytes;
  static constexpr int kPlaneBytes = kChannels * Op::kTokens * sizeof(__nv_bfloat16);
  static constexpr int kOutputBytes = kPlaneBytes * (std::is_same_v<Op, QKV> ? 2 : 1);
  // QKV uses the tail of the third input slot for the first output head.
  // The second head lies entirely outside the input ring.
  static constexpr int kOverlap = std::is_same_v<Op, QKV> ? kPlaneBytes : 0;
  static_assert(kOverlap <= kStageBytes);
  static constexpr int kSmem = Op::kStages * (kStageBytes + 2 * sizeof(uint64_t)) + kOutputBytes - kOverlap;
  static_assert(kSmem <= 227 * 1024);
};

template <class Mma, size_t... I>
SGL_DEVICE void mma(uint64_t a, uint64_t b, float* f, bool accumulate, std::index_sequence<I...>) {
  Mma::fma(a, b, f[I]..., accumulate ? ScaleOut::One : ScaleOut::Zero);
}

// K-major descriptor for 128-byte swizzling, with a 1024-byte stride
// between groups of eight rows. WGMMA encodes addresses in 16-byte units.
SGL_DEVICE uint64_t descriptor(uint32_t addr) {
  return (1ull << 62) | (64ull << 32) | (addr >> 4);
}

SGL_DEVICE void wait_phase(uint32_t barrier, int phase) {
  asm volatile(
      "{.reg .pred ready;\n"
      "L_WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n"
      "@!ready bra L_WAIT;}"
      :
      : "r"(barrier), "r"(phase)
      : "memory");
}

template <class Op>
SGL_DEVICE void load_stage(
    uint32_t dst, const CUtensorMap* weight, const CUtensorMap* x, int k, int channel, int token, uint32_t barrier) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :
               : "r"(barrier), "r"(Layout<Op>::kStageBytes)
               : "memory");
  if constexpr (std::is_same_v<Op, QKV>) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :
        : "r"(dst), "l"(weight), "r"(k), "r"(channel), "r"(barrier)
        : "memory");
  } else {
    // Select the same channel interval from the two halves of weight in one TMA.
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :
        : "r"(dst), "l"(weight), "r"(k), "r"(channel), "r"(0), "r"(barrier)
        : "memory");
  }
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];"
      :
      : "r"(dst + kWeightBytes), "l"(x), "r"(k), "r"(token), "r"(barrier)
      : "memory");
}

// Preserve the BF16 rounding of both projection halves and of SiLU before
// multiplying. Scaling both operands by 1/4 keeps the reciprocal of every
// finite denominator in the normal FP32 range. Even the smallest BF16
// numerator remains exactly representable. The loader checks all finite
// BF16 inputs against the reference.
SGL_DEVICE float silu(float x) {
  float exp, rcp;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp) : "f"(0.25f + 0.25f * exp));
  return (0.25f * x) * rcp;
}

template <class Op>
SGL_DEVICE uint32_t convert_pair(const float* gate, const float* up) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(gate[0]), "f"(gate[1]));
  if constexpr (std::is_same_v<Op, QKV>) return packed;
  float x = __uint_as_float(packed << 16);
  float y = __uint_as_float(packed & 0xffff0000u);
  auto act = __floats2bfloat162_rn(silu(x), silu(y));
  auto val = __floats2bfloat162_rn(up[0], up[1]);
  auto out = __hmul2_rn(act, val);
  uint32_t bits;
  memcpy(&bits, &out, sizeof(bits));
  return bits;
}

template <class Op>
SGL_DEVICE void store_tile(const float* f, uint32_t dst) {
  constexpr int kTokens = Op::kTokens;
  // stmatrix transposes WGMMA's channel-major fragments to token-major
  // output in two swizzled [kTokens, 64] planes.
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint32_t row = lane % 8 + (lane / 16) * 8;
  const uint32_t col = (warp % 4) * 2 + (lane / 8) % 2;
  const uint32_t base = dst + ((warp / 4) * kTokens + row) * 128 + (col ^ (row % 8)) * 16;
#pragma unroll
  for (int i = 0; i < kTokens / 16; ++i) {
    const auto* gate = f + i * 8;
    const auto* up = std::is_same_v<Op, QKV> ? gate : gate + kTokens / 2;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :
                 : "r"(base + i * 16 * 128),
                   "r"(convert_pair<Op>(gate, up)),
                   "r"(convert_pair<Op>(gate + 2, up + 2)),
                   "r"(convert_pair<Op>(gate + 4, up + 4)),
                   "r"(convert_pair<Op>(gate + 6, up + 6))
                 : "memory");
  }
  // An odd number of 8-token fragments leaves one 8x16 store.
  if constexpr (kTokens % 16 == 8) {
    constexpr int i = kTokens / 16;
    const auto* gate = f + i * 8;
    const auto* up = std::is_same_v<Op, QKV> ? gate : gate + kTokens / 2;
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 :
                 : "r"(base + i * 16 * 128), "r"(convert_pair<Op>(gate, up)), "r"(convert_pair<Op>(gate + 2, up + 2))
                 : "memory");
  }
}

SGL_DEVICE void write_plane(const CUtensorMap* out, uint32_t src, int token, int channel) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
      "cp.async.bulk.commit_group;"
      :
      : "l"(out), "r"(src), "r"(0), "r"(token), "r"(channel / 64)
      : "memory");
}

// Traverse adjacent channel tiles together to reuse weights in L2 across
// successive token tiles. Each SwiGLU tile reduces the channel count by half.
template <class Op>
struct Tile {
  int token, channel;
  SGL_DEVICE Tile(int tile, int token_tiles) {
    constexpr int group = Op::kGroup;
    constexpr int width = std::is_same_v<Op, QKV> ? 2 * kChannels : kChannels;
    token = (tile / group % token_tiles) * Op::kTokens;
    channel = (tile / group / token_tiles * group + tile % group) * width;
  }
};

template <class Op>
__global__ __launch_bounds__(kThreads, 1) void project(
    const __grid_constant__ CUtensorMap weight,
    const __grid_constant__ CUtensorMap x,
    const __grid_constant__ CUtensorMap out,
    int token_tiles,
    int channel_tiles,
    int iterations,
    int initial_pairs,
    const __grid_constant__ Op op) {
  constexpr bool kQKV = std::is_same_v<Op, QKV>;
  constexpr int kTokens = Op::kTokens, kStages = Op::kStages;
  constexpr int kStageBytes = Layout<Op>::kStageBytes, kPlaneBytes = Layout<Op>::kPlaneBytes;
  constexpr int kOutputBytes = Layout<Op>::kOutputBytes;
  extern __shared__ __align__(1024) char smem[];
  const uint32_t base = __cvta_generic_to_shared(smem);
  const uint32_t dst = base + kStages * kStageBytes - Layout<Op>::kOverlap;
  const uint32_t ready = dst + kOutputBytes, empty = ready + kStages * 8;
  if (threadIdx.x == 256) {
    asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                 :
                 : "l"(&weight), "l"(&x), "l"(&out));
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], 2;"
                   :
                   : "r"(ready + 8 * s), "r"(empty + 8 * s)
                   : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  }
  __syncthreads();

  // Each CTA redistributes 504 registers per warp-group lane.
  // The stages form a ring. Carry parity across output tile boundaries.
  const int pairs = kQKV ? initial_pairs : 0;
  int phase = 0;
  const int tiles = token_tiles * channel_tiles;
  if (threadIdx.x >= 256) {
    if constexpr (kQKV) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    } else {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
    }
    // Keep the TMA coordinates uniform across the loading warp. Elect
    // one lane after the wait to issue both transfers for this stage.
    if (cutlass::canonical_warp_idx_sync() == 8) {
      for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        Tile<Op> tile(t, token_tiles);
        int k = 0;
#pragma unroll 1
        for (int i = 0; i < iterations; ++i) {
#pragma unroll
          for (int s = 0; s < kStages; ++s) {
            if constexpr (kQKV) {
              if (s == 2 && i < pairs) continue;
            }
            wait_phase(empty + 8 * s, phase ^ 1);
            if (cute::elect_one_sync()) {
              load_stage<Op>(base + s * kStageBytes, &weight, &x, k, tile.channel, tile.token, ready + 8 * s);
            }
            k += kStep;
          }
          // Initially only the first two slots are free. Wait for the
          // previous head to finish reading slot 2 before enabling it.
          if constexpr (kQKV) {
            if (i + 1 == pairs && t != blockIdx.x) {
              asm volatile("barrier.cta.sync 4, 128;" : : : "memory");
            }
          }
          phase ^= 1;
        }
      }
    }
    if constexpr (kQKV) {
      if (threadIdx.x >= 288) {
        // The 96 epilogue threads and 256 consumers rendezvous before
        // reusing the output buffer and again after both planes are ready.
        for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
          Tile<Op> tile(t, token_tiles);
          asm volatile("barrier.cta.sync 2, 352; barrier.cta.sync 3, 352;" : : : "memory");
          const bool rotate = tile.channel < op.width / 3 * 2;
          if (rotate) {
            normalize(op, dst, tile.token, tile.channel);
          } else if (threadIdx.x == 288) {
            write_plane(&out, dst, tile.token, tile.channel);
            write_plane(&out, dst + kPlaneBytes, tile.token, tile.channel + kChannels);
            asm volatile("cp.async.bulk.wait_group.read 0;" : : : "memory");
          }
          // Only the load warp waits at barrier 4. Once the first head
          // is consumed these three warps can proceed to the second.
          if (tiles - t > gridDim.x) {
            asm volatile("fence.proxy.async.shared::cta; barrier.cta.arrive 4, 128;" : : : "memory");
          }
          if (rotate) normalize(op, dst + kPlaneBytes, tile.token, tile.channel + kChannels);
        }
        if (threadIdx.x == 288) asm volatile("cp.async.bulk.wait_group 0;" : : : "memory");
      }
    }
    return;
  }

  if constexpr (kQKV) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 240;");
  }
  const int group = cutlass::canonical_warp_group_idx();
  const auto a = descriptor(base + group * 64 * kRowBytes);
  const auto b = descriptor(base + kWeightBytes);
  for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
    float f[kTokens];
    // The first instruction of each half discards the old accumulator.
    // Explicit register dependencies keep the compiler from moving accesses
    // across the asynchronous WGMMA fences and waits.
#pragma unroll
    for (int j = 0; j < kTokens; ++j)
      asm volatile("" : "=f"(f[j]));
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
#pragma unroll
      for (int s = 0; s < kStages; ++s) {
        if constexpr (kQKV) {
          if (s == 2 && i < pairs) continue;
        }
        const auto ad = a + s * (kStageBytes / 16), bd = b + s * (kStageBytes / 16);
        wait_phase(ready + 8 * s, phase);
#pragma unroll
        for (int j = 0; j < kTokens; ++j)
          asm volatile("" : "+f"(f[j]));
        asm volatile("wgmma.fence.sync.aligned;" : : : "memory");
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
          for (int j = 0; j < kStep / 16; ++j) {
            mma<typename Op::Mma>(
                ad + half * kChannels * (kRowBytes / 16) + j * 2,
                bd + j * 2,
                f + half * (kTokens / 2),
                i != 0 || s != 0 || j != 0,
                std::make_index_sequence<kTokens / 2>{});
          }
        }
        asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" : : : "memory");
        if (threadIdx.x % 128 == 0) {
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(empty + 8 * s) : "memory");
        }
#pragma unroll
        for (int j = 0; j < kTokens; ++j)
          asm volatile("" : "+f"(f[j]));
      }
      phase ^= 1;
    }

    if constexpr (kQKV) {
      asm volatile("barrier.cta.sync 2, 352;" : : : "memory");
      store_tile<Op>(f, dst);
      store_tile<Op>(f + kTokens / 2, dst + kPlaneBytes);
      asm volatile("fence.proxy.async.shared::cta; barrier.cta.sync 3, 352;" : : : "memory");
    } else {
      // Each group owns a disjoint 64-channel output plane. Use separate
      // barriers so the faster group can begin its next projection while
      // the other group is still applying the activation.
      if (threadIdx.x % 128 == 0) {
        asm volatile("cp.async.bulk.wait_group.read 0;" : : : "memory");
      }
      asm volatile("barrier.cta.sync %0, 128;" : : "r"(group + 1) : "memory");
      Tile<Op> tile(t, token_tiles);
      store_tile<Op>(f, dst);
      asm volatile("fence.proxy.async.shared::cta; barrier.cta.sync %0, 128;" : : "r"(group + 1) : "memory");
      if (threadIdx.x % 128 == 0) {
        write_plane(&out, dst + group * kPlaneBytes / 2, tile.token, tile.channel + group * kChannels / 2);
      }
    }
  }
  if constexpr (!kQKV) {
    if (threadIdx.x % 128 == 0) asm volatile("cp.async.bulk.wait_group 0;" : : : "memory");
  }
}

template <int Rank>
CUtensorMap encode(
    void* ptr,
    const cuuint64_t (&shape)[Rank],
    const cuuint64_t (&strides)[Rank - 1],
    const cuuint32_t (&box)[Rank],
    CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  CUtensorMap map;
  const cuuint32_t step[] = {1, 1, 1};
  auto status = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      Rank,
      ptr,
      shape,
      strides,
      box,
      step,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      promotion,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(status == CUDA_SUCCESS, "Failed to encode H3 projection tensor map");
  return map;
}

using Tensor = tvm::ffi::TensorView;

template <class Op>
void run(Tensor x, Tensor weight, Tensor out, int sms, Op op) {
  constexpr int kTokens = Op::kTokens, kStages = Op::kStages, kSmem = Layout<Op>::kSmem;
  constexpr int projections = std::is_same_v<Op, QKV> ? 1 : 2;
  host::TensorMatcher({-1, -1}).with_dtype<bf16_t>().with_device<kDLGPU>().verify(x);
  host::TensorMatcher({x.size(0), -1}).with_dtype<bf16_t>().with_device(x.device()).verify(out);
  host::TensorMatcher({out.size(1) * projections, x.size(1)})
      .with_dtype<bf16_t>()
      .with_device(x.device())
      .verify(weight);
  const cuuint64_t m = x.size(0), k = x.size(1), n = out.size(1);
  constexpr bool kQKV = std::is_same_v<Op, QKV>;
  host::RuntimeCheck(
      sms > 0 && m && k && n && k % (kStep * (kQKV ? 2 : kStages)) == 0 &&
          weight.size(0) % (2 * kChannels * Op::kGroup) == 0,
      "Invalid H3 projection tiling");
  const int channel_tiles = weight.size(0) / (2 * kChannels);
  CUtensorMap a;
  if constexpr (std::is_same_v<Op, QKV>) {
    a = encode<2>(weight.data_ptr(), {k, n}, {k * 2}, {kStep, 2 * kChannels});
  } else {
    a = encode<3>(weight.data_ptr(), {k, n, 2}, {k * 2, n * k * 2}, {kStep, kChannels, 2});
  }
  // QKV loads two adjacent 128-byte slices per row and iteration.
  // Bring both into L2 on the first activation load.
  constexpr auto promotion =
      std::is_same_v<Op, QKV> ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  auto b = encode<2>(x.data_ptr(), {k, m}, {k * 2}, {kStep, kTokens}, promotion);
  // QKV stores an entire head. Each MLP consumer stores half a tile.
  constexpr int planes = kQKV ? kChannels / 64 : 1;
  auto d = encode<3>(out.data_ptr(), {64, m, n / 64}, {n * 2, 128}, {64, kTokens, planes});
  auto status = cudaFuncSetAttribute(project<Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  host::RuntimeCheck(status == cudaSuccess, "Cannot allocate H3 projection shared memory");
  const int steps = int(k / kStep);
  // Allow 24 reduction steps for the first head to release the shared
  // slot. Switching after an even number of two-stage iterations keeps
  // all three barrier phases aligned. Use two slots throughout if the
  // remaining steps cannot fill complete three-stage iterations.
  constexpr int prefix = 24;
  static_assert(prefix % 4 == 0);
  int pairs = 0;
  if constexpr (kQKV) {
    pairs = steps > prefix && (steps - prefix) % kStages == 0 ? prefix / 2 : steps / 2;
  }
  const int iterations = pairs + (steps - 2 * pairs) / kStages;
  host::LaunchKernel(sms, kThreads, x.device(), kSmem)(
      project<Op>, a, b, d, int((m + kTokens - 1) / kTokens), channel_tiles, iterations, pairs, op);
}

inline void swiglu(Tensor x, Tensor weight, Tensor out, int sms) {
  host::RuntimeCheck(sms > 0 && x.ndim() == 2 && weight.ndim() == 2, "Invalid SwiGLU launch");
  // A partial final wave still costs a whole tile. Estimate work on
  // the busiest SM for each width, keeping the K loop identical.
  auto cost = [&](int width) {
    const auto tiles = ((x.size(0) + width - 1) / width) * (weight.size(0) / (2 * kChannels));
    return ((tiles + sms - 1) / sms) * width;
  };
  const auto small = cost(SwiGLU192::kTokens);
  const auto medium = cost(SwiGLU200::kTokens);
  const auto large = cost(SwiGLU208::kTokens);
  if (large <= medium && large <= small) {
    run(x, weight, out, sms, SwiGLU208{});
  } else if (medium <= small) {
    run(x, weight, out, sms, SwiGLU200{});
  } else {
    run(x, weight, out, sms, SwiGLU192{});
  }
}

inline void
qkv(Tensor x, Tensor weight, Tensor out, int sms, Tensor qw, Tensor kw, Tensor cache, Tensor positions, double eps) {
  host::TensorMatcher({kChannels}).with_dtype<bf16_t>().with_device(x.device()).verify(qw).verify(kw);
  host::TensorMatcher({-1, 96}).with_dtype<bf16_t>().with_device(x.device()).verify(cache);
  host::TensorMatcher({x.size(0)}).with_dtype<int64_t>().with_device(x.device()).verify(positions);
  for (auto t : {qw, kw, cache, out}) {
    host::RuntimeCheck(reinterpret_cast<uintptr_t>(t.data_ptr()) % alignof(Vector) == 0, "Misaligned H3 QKV vector");
  }
  QKV op{
      static_cast<uint4*>(out.data_ptr()),
      static_cast<const uint4*>(qw.data_ptr()),
      static_cast<const uint4*>(kw.data_ptr()),
      static_cast<const uint4*>(cache.data_ptr()),
      static_cast<const int64_t*>(positions.data_ptr()),
      int(x.size(0)),
      int(out.size(1)),
      float(eps)};
  run(x, weight, out, sms, op);
}

// Check the same device instructions used in the epilogue with a unit multiplier.
__global__ void activation_table(uint32_t* table) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float gate[] = {__bfloat162float(__ushort_as_bfloat16(2 * i)), __bfloat162float(__ushort_as_bfloat16(2 * i + 1))};
  float up[] = {1.0f, 1.0f};
  table[i] = convert_pair<SwiGLU208>(gate, up);
}

inline void table(tvm::ffi::TensorView out) {
  host::TensorMatcher({65536}).with_dtype<bf16_t>().with_device<kDLGPU>().verify(out);
  host::LaunchKernel(128, 256, out.device())(activation_table, static_cast<uint32_t*>(out.data_ptr()));
}

}  // namespace sglang::h3::hopper
