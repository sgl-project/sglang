// Token packing for FlashMLA's V3.2 sparse decode kernel (heads_per_group > 0): up to 5 tokens share
// one q row of the kernel, and each packed index carries in bits 26..30 which of them attend to it.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#if SGL_ARCH_BLACKWELL_OR_GREATER
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>
#endif

#include <cub/block/block_scan.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace flashmla_token_pack {

inline constexpr int32_t kTable = 16384;
inline constexpr int32_t kThreads = 256;
inline constexpr int32_t kPerThread = kTable / kThreads;
inline constexpr int32_t kShift = 26;
inline constexpr int32_t kSlotMask = (1 << kShift) - 1;
/// 16-byte vectors per 576-wide BF16 q row, and the first of them that holds RoPE.
inline constexpr int32_t kVecsPerRow = 72;
inline constexpr int32_t kNopeVecs = 64;

struct Params {
  const uint4* __restrict__ q;
  const uint4* __restrict__ q_rope;  // nullptr: q already holds all 576 dims
  int64_t q_row_stride;              // in 16-byte vectors
  int64_t q_head_stride;
  int64_t rope_row_stride;
  int64_t rope_head_stride;
  uint4* __restrict__ packed_q;  // nullptr: packed_q is a view of q, nothing to copy
  const int32_t* __restrict__ rows;
  int64_t row_stride;
  int32_t tokens;
  int32_t heads;
  int32_t topk;
  int32_t group;
  int32_t out_stride;
  int32_t* __restrict__ out;
  int32_t* __restrict__ lengths;
};

/**
 * \brief One CTA per group of `group` tokens: copy their q rows into the packed q and write the union of
 *        their top-k slots, each tagged with the tokens that attend to it.
 *
 * A group holds at most 5 * 2048 entries, so the 16384-entry hash table cannot fill. Top-k slots must be
 * unique within each input row. The union order is not significant.
 */
__global__ void __launch_bounds__(kThreads) prepare_kernel(const Params params) {
  extern __shared__ int32_t table[];
  using Scan = cub::BlockScan<int32_t, kThreads>;
  __shared__ typename Scan::TempStorage scan_tmp;
  const int32_t first_token = blockIdx.x * params.group;
  int32_t* dst = params.out + int64_t(blockIdx.x) * params.out_stride;
  for (int32_t i = threadIdx.x; i < params.out_stride; i += kThreads)
    dst[i] = -1;

  // Concatenate split Q directly into the packed allocation, zeroing only the final group's missing tokens.
  if (params.packed_q != nullptr) {
    const int32_t row_vecs = params.heads * kVecsPerRow;
    for (int32_t i = threadIdx.x; i < params.group * row_vecs; i += kThreads) {
      const int32_t token = first_token + i / row_vecs;
      const int32_t head = (i / kVecsPerRow) % params.heads;
      const int32_t vec = i % kVecsPerRow;
      uint4 value = make_uint4(0, 0, 0, 0);
      if (token < params.tokens) {
        value = params.q_rope != nullptr && vec >= kNopeVecs
                    ? params.q_rope
                          [int64_t(token) * params.rope_row_stride + head * params.rope_head_stride + vec - kNopeVecs]
                    : params.q[int64_t(token) * params.q_row_stride + head * params.q_head_stride + vec];
      }
      params.packed_q[int64_t(blockIdx.x) * params.group * row_vecs + i] = value;
    }
  }
  for (int32_t i = threadIdx.x; i < kTable; i += kThreads)
    table[i] = -1;
  __syncthreads();
  for (int32_t e = threadIdx.x; e < params.group * params.topk; e += kThreads) {
    const int32_t token = first_token + e / params.topk;
    if (token >= params.tokens) continue;
    const int32_t slot = params.rows[int64_t(token) * params.row_stride + e % params.topk];
    if (slot == -1) continue;
    if (slot < 0 || slot > kSlotMask) __trap();  // the slot bits would collide with the token bits
    const int32_t bit = 1 << (kShift + e / params.topk);
    uint32_t h = (static_cast<uint32_t>(slot) * 2654435761u) & (kTable - 1);
    while (true) {
      const int32_t prev = atomicCAS(&table[h], -1, slot | bit);
      if (prev == -1) break;
      if ((prev & kSlotMask) == slot) {
        atomicOr(&table[h], bit);
        break;
      }
      h = (h + 1) & (kTable - 1);
    }
  }
  __syncthreads();
  int32_t values[kPerThread], count = 0;
#pragma unroll
  for (int32_t j = 0; j < kPerThread; ++j) {
    // Consecutive lanes read different banks; a blocked per-thread layout creates a 32-way conflict here.
    values[j] = table[j * kThreads + threadIdx.x];
    count += values[j] != -1;
  }
  int32_t offset, total;
  Scan(scan_tmp).ExclusiveSum(count, offset, total);
#pragma unroll
  for (int32_t j = 0; j < kPerThread; ++j) {
    if (values[j] != -1) dst[offset++] = values[j];
  }
  if (threadIdx.x == 0) params.lengths[blockIdx.x] = total;
}

#if SGL_ARCH_BLACKWELL_OR_GREATER

inline constexpr int32_t kBlackwellThreads = 1024;
inline constexpr int32_t kBlackwellWarps = kBlackwellThreads / 32;
inline constexpr int32_t kVecsPerRow32 = 36;  // 576 bf16 = 1152B = 36 * 32B
inline constexpr int32_t kNopeVecs32 = 32;    // 512 bf16 = 1024B = 32 * 32B

struct BlackwellParams {
  const void* __restrict__ q;
  const void* __restrict__ q_rope;
  int64_t q_row_stride;  // in 32B (when kUseVec32) or 16B vectors
  int64_t q_head_stride;
  int64_t rope_row_stride;
  int64_t rope_head_stride;
  void* __restrict__ packed_q;
  const int32_t* __restrict__ rows;
  int64_t row_stride;
  int32_t tokens;
  int32_t heads;
  int32_t topk;
  int32_t group;
  device::math::fast_mod_div_u32_t heads_div;
  device::math::fast_mod_div_u32_t vecs_div;
  int32_t out_stride;
  int32_t* __restrict__ out;
  int32_t* __restrict__ lengths;
};

template <bool kUseVec32>
__global__ void __launch_bounds__(kBlackwellThreads)
    prepare_blackwell_kernel(const __grid_constant__ BlackwellParams params) {
  extern __shared__ int32_t table[];
  __shared__ int32_t s_warp_sums[kBlackwellWarps];

  const uint32_t tx = threadIdx.x;
  const uint32_t wid = tx >> 5;
  const uint32_t lane = tx & 31;
  const int32_t first_token = static_cast<int32_t>(blockIdx.x) * params.group;
  int32_t* dst = params.out + static_cast<int64_t>(blockIdx.x) * params.out_stride;

  // 1. Vectorized 16B init of shared hash table (16384 int32 = 4096 int4 -> 4 stores/thread).
  int4* table4 = reinterpret_cast<int4*>(table);
  const int4 neg1_4 = make_int4(-1, -1, -1, -1);
#pragma unroll
  for (uint32_t i = tx; i < static_cast<uint32_t>(kTable / 4); i += kBlackwellThreads) {
    table4[i] = neg1_4;
  }

  // 2. Overlap Q packing with table init before the first __syncthreads().
  if (params.packed_q != nullptr) {
    constexpr uint32_t kVPR = kUseVec32 ? kVecsPerRow32 : kVecsPerRow;
    constexpr uint32_t kNV = kUseVec32 ? kNopeVecs32 : kNopeVecs;
    const uint32_t row_vecs = static_cast<uint32_t>(params.heads) * kVPR;
    const uint32_t total_vecs = static_cast<uint32_t>(params.group) * row_vecs;
    const uint64_t dst_base = static_cast<uint64_t>(blockIdx.x) * total_vecs;

    for (uint32_t i = tx; i < total_vecs; i += kBlackwellThreads) {
      const uint32_t vh = i / params.vecs_div;
      const uint32_t vec = i - vh * kVPR;
      const uint32_t tok_in_grp = vh / params.heads_div;
      const uint32_t head = vh - tok_in_grp * static_cast<uint32_t>(params.heads);
      const int32_t token = first_token + static_cast<int32_t>(tok_in_grp);
      if constexpr (kUseVec32) {
        using Vec32 = device::AlignedVector<uint64_t, 4>;
        Vec32 val;
        if (token < params.tokens) {
          if (params.q_rope != nullptr && vec >= kNV) {
            val.load(
                params.q_rope,
                static_cast<int64_t>(token) * params.rope_row_stride + head * params.rope_head_stride + (vec - kNV));
          } else {
            val.load(params.q, static_cast<int64_t>(token) * params.q_row_stride + head * params.q_head_stride + vec);
          }
        } else {
          val[0] = 0;
          val[1] = 0;
          val[2] = 0;
          val[3] = 0;
        }
        val.store(params.packed_q, dst_base + i);
      } else {
        uint4 val = make_uint4(0, 0, 0, 0);
        if (token < params.tokens) {
          const auto* q16 = static_cast<const uint4*>(params.q);
          const auto* r16 = static_cast<const uint4*>(params.q_rope);
          if (r16 != nullptr && vec >= kNV) {
            val =
                r16[static_cast<int64_t>(token) * params.rope_row_stride + head * params.rope_head_stride +
                    (vec - kNV)];
          } else {
            val = q16[static_cast<int64_t>(token) * params.q_row_stride + head * params.q_head_stride + vec];
          }
        }
        static_cast<uint4*>(params.packed_q)[dst_base + i] = val;
      }
    }
  }
  __syncthreads();

  // 3. Insert active tokens' top-k slots into the shared hash table (zero integer division).
  const int32_t active_group = min(params.group, params.tokens - first_token);
  for (int32_t t = 0; t < active_group; ++t) {
    const int32_t* row_ptr = params.rows + static_cast<int64_t>(first_token + t) * params.row_stride;
    const int32_t bit = 1 << (kShift + t);
    for (int32_t col = static_cast<int32_t>(tx); col < params.topk; col += kBlackwellThreads) {
      const int32_t slot = __ldg(row_ptr + col);
      if (slot == -1) continue;
      if (slot < 0 || slot > kSlotMask) __trap();
      uint32_t h = (static_cast<uint32_t>(slot) * 2654435761u) & (kTable - 1);
      while (true) {
        const int32_t prev = atomicCAS(&table[h], -1, slot | bit);
        if (prev == -1) break;
        if ((prev & kSlotMask) == slot) {
          atomicOr(&table[h], bit);
          break;
        }
        h = (h + 1) & (kTable - 1);
      }
    }
  }
  __syncthreads();

  // 4. Vectorized 16B SMEM compaction + 2-barrier warp-level block exclusive scan.
  constexpr int32_t kVec4PerThread = (kTable / 4) / kBlackwellThreads;
  static_assert(kVec4PerThread * 4 <= 32);
  int32_t vals[kVec4PerThread * 4];
  uint32_t valid_mask = 0;
#pragma unroll
  for (int32_t j = 0; j < kVec4PerThread; ++j) {
    const int4 v4 = table4[j * kBlackwellThreads + tx];
    vals[4 * j + 0] = v4.x;
    vals[4 * j + 1] = v4.y;
    vals[4 * j + 2] = v4.z;
    vals[4 * j + 3] = v4.w;
    if (v4.x != -1) valid_mask |= (1u << (4 * j + 0));
    if (v4.y != -1) valid_mask |= (1u << (4 * j + 1));
    if (v4.z != -1) valid_mask |= (1u << (4 * j + 2));
    if (v4.w != -1) valid_mask |= (1u << (4 * j + 3));
  }

  const int32_t count = __popc(valid_mask);
  const int32_t warp_incl = device::warp::inclusive_sum(count, lane);
  if (lane == 31) s_warp_sums[wid] = warp_incl;
  __syncthreads();

  if (wid == 0) {
    static_assert(kBlackwellWarps == 32);
    int32_t wv = s_warp_sums[lane];
    wv = device::warp::inclusive_sum(wv, lane);
    s_warp_sums[lane] = wv;
  }
  __syncthreads();

  const int32_t warp_base = (wid > 0) ? s_warp_sums[wid - 1] : 0;
  int32_t offset = warp_base + warp_incl - count;
  const int32_t total = s_warp_sums[kBlackwellWarps - 1];

  while (valid_mask != 0u) {
    const int bit = __ffs(valid_mask) - 1;
    valid_mask &= valid_mask - 1u;
    dst[offset++] = vals[bit];
  }
  for (int32_t i = total + static_cast<int32_t>(tx); i < params.out_stride; i += kBlackwellThreads) {
    dst[i] = -1;
  }
  if (tx == 0) params.lengths[blockIdx.x] = total;
}

#endif  // SGL_ARCH_BLACKWELL_OR_GREATER

/// Switches to `device_id` for its lifetime: the smem attribute and the launch apply to the current device.
class DeviceGuard {
 public:
  explicit DeviceGuard(const int32_t device_id) {
    CHECK_CUDA(cudaGetDevice(&m_prev));
    if (m_prev != device_id) CHECK_CUDA(cudaSetDevice(device_id));
  }
  ~DeviceGuard() {
    int32_t current = m_prev;
    cudaGetDevice(&current);
    if (current != m_prev) cudaSetDevice(m_prev);
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int32_t m_prev = 0;
};

}  // namespace flashmla_token_pack

/**
 * \brief Pack `tokens` query rows and their top-k indices for FlashMLA's token-packed sparse decode.
 *
 * \param q              [tokens, heads, 576] BF16, or [tokens, heads, 512] when `q_rope` is given
 * \param q_rope         Optional [tokens, heads, 64] BF16 RoPE part
 * \param indices        [>= tokens, topk] int32 top-k slots, inner stride 1
 * \param packed_q       Optional [groups, 1, group * heads, 576] BF16 output; omit when it is a view of `q`
 * \param packed_indices [groups, width] int32 output, width a multiple of 64 covering `group * topk`
 * \param lengths        [groups] int32 output, the union size of each group
 * \param group          Tokens per group (at most 5)
 */
inline void flashmla_token_pack_prepare(
    const tvm::ffi::TensorView q,
    const tvm::ffi::Optional<tvm::ffi::TensorView> q_rope,
    const tvm::ffi::TensorView indices,
    const tvm::ffi::Optional<tvm::ffi::TensorView> packed_q,
    const tvm::ffi::TensorView packed_indices,
    const tvm::ffi::TensorView lengths,
    const int64_t group) {
  using namespace host;
  using namespace flashmla_token_pack;

  auto T = SymbolicSize{"tokens"};
  auto H = SymbolicSize{"heads"};
  auto R = SymbolicSize{"index_rows"};
  auto K = SymbolicSize{"topk"};
  auto G = SymbolicSize{"groups"};
  auto W = SymbolicSize{"width"};
  auto SQ0 = SymbolicSize{"q_row_stride"};
  auto SQ1 = SymbolicSize{"q_head_stride"};
  auto SI = SymbolicSize{"index_row_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  const int64_t q_dim = q_rope.has_value() ? 512 : 576;
  TensorMatcher({T, H, q_dim})  //
      .with_strides({SQ0, SQ1, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(q);
  TensorMatcher({R, K}).with_strides({SI, 1}).with_dtype<int32_t>().with_device(device).verify(indices);
  TensorMatcher({G, W}).with_dtype<int32_t>().with_device(device).verify(packed_indices);
  TensorMatcher({G}).with_dtype<int32_t>().with_device(device).verify(lengths);

  const int64_t tokens = T.unwrap();
  const int64_t heads = H.unwrap();
  const int64_t topk = K.unwrap();
  const int64_t groups = G.unwrap();
  const int64_t width = W.unwrap();
  CHECK_HOST(R.unwrap() >= tokens) << "indices has " << R.unwrap() << " rows for " << tokens << " tokens";
  CHECK_HOST(1 <= topk && topk <= 2048) << "top-k must be in [1, 2048], got " << topk;
  CHECK_HOST(1 <= heads && heads <= 32) << "head count must be in [1, 32], got " << heads;
  CHECK_HOST(1 <= group && group <= 5 && group * heads <= 64)
      << "invalid group " << group << " for " << heads << " heads";
  CHECK_HOST(groups == div_ceil(tokens, group)) << groups << " groups for " << tokens << " tokens of group " << group;
  CHECK_HOST(width % 64 == 0 && width >= group * topk) << "packed index width " << width << " is too small";

  int64_t rope_row_stride = 0, rope_head_stride = 0;
  const void* rope_ptr = nullptr;
  if (q_rope.has_value()) {
    auto SR0 = SymbolicSize{"rope_row_stride"};
    auto SR1 = SymbolicSize{"rope_head_stride"};
    TensorMatcher({T, H, 64})  //
        .with_strides({SR0, SR1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q_rope.value());
    rope_row_stride = SR0.unwrap() / 8;
    rope_head_stride = SR1.unwrap() / 8;
    rope_ptr = q_rope.value().data_ptr();
  }
  void* packed_q_ptr = nullptr;
  if (packed_q.has_value()) {
    TensorMatcher({G, 1, group * heads, 576}).with_dtype<bf16_t>().with_device(device).verify(packed_q.value());
    packed_q_ptr = packed_q.value().data_ptr();
  } else {
    CHECK_HOST(!q_rope.has_value() && tokens % group == 0) << "packed_q may be omitted only when it is a view of q";
  }
  if (tokens == 0) return;

  constexpr uint32_t kSmemBytes = kTable * sizeof(int32_t);
  const DLDevice dl_device = device.unwrap();
  const DeviceGuard device_guard{dl_device.device_id};
#if SGL_ARCH_BLACKWELL_OR_GREATER
  const bool use_vec32 = (packed_q_ptr == nullptr) ||
                         ((reinterpret_cast<uintptr_t>(q.data_ptr()) % 32 == 0) && (SQ0.unwrap() % 16 == 0) &&
                          (SQ1.unwrap() % 16 == 0) && (reinterpret_cast<uintptr_t>(packed_q_ptr) % 32 == 0) &&
                          (!q_rope.has_value() || ((reinterpret_cast<uintptr_t>(rope_ptr) % 32 == 0) &&
                                                   (rope_row_stride % 2 == 0) && (rope_head_stride % 2 == 0))));
  const auto bw_params = BlackwellParams{
      .q = q.data_ptr(),
      .q_rope = rope_ptr,
      .q_row_stride = use_vec32 ? (SQ0.unwrap() / 16) : (SQ0.unwrap() / 8),
      .q_head_stride = use_vec32 ? (SQ1.unwrap() / 16) : (SQ1.unwrap() / 8),
      .rope_row_stride = use_vec32 ? (rope_row_stride / 2) : rope_row_stride,
      .rope_head_stride = use_vec32 ? (rope_head_stride / 2) : rope_head_stride,
      .packed_q = packed_q_ptr,
      .rows = static_cast<const int32_t*>(indices.data_ptr()),
      .row_stride = SI.unwrap(),
      .tokens = static_cast<int32_t>(tokens),
      .heads = static_cast<int32_t>(heads),
      .topk = static_cast<int32_t>(topk),
      .group = static_cast<int32_t>(group),
      .heads_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(heads)),
      .vecs_div = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(use_vec32 ? kVecsPerRow32 : kVecsPerRow)),
      .out_stride = static_cast<int32_t>(width),
      .out = static_cast<int32_t*>(packed_indices.data_ptr()),
      .lengths = static_cast<int32_t*>(lengths.data_ptr()),
  };
  if (use_vec32) {
    runtime::set_max_dynamic_smem_per_device<prepare_blackwell_kernel<true>>(dl_device, kSmemBytes);
    LaunchKernel(static_cast<uint32_t>(groups), kBlackwellThreads, dl_device, kSmemBytes)(
        prepare_blackwell_kernel<true>, bw_params);
  } else {
    runtime::set_max_dynamic_smem_per_device<prepare_blackwell_kernel<false>>(dl_device, kSmemBytes);
    LaunchKernel(static_cast<uint32_t>(groups), kBlackwellThreads, dl_device, kSmemBytes)(
        prepare_blackwell_kernel<false>, bw_params);
  }
#else
  const auto params = Params{
      .q = static_cast<const uint4*>(q.data_ptr()),
      .q_rope = static_cast<const uint4*>(rope_ptr),
      .q_row_stride = SQ0.unwrap() / 8,
      .q_head_stride = SQ1.unwrap() / 8,
      .rope_row_stride = rope_row_stride,
      .rope_head_stride = rope_head_stride,
      .packed_q = static_cast<uint4*>(packed_q_ptr),
      .rows = static_cast<const int32_t*>(indices.data_ptr()),
      .row_stride = SI.unwrap(),
      .tokens = static_cast<int32_t>(tokens),
      .heads = static_cast<int32_t>(heads),
      .topk = static_cast<int32_t>(topk),
      .group = static_cast<int32_t>(group),
      .out_stride = static_cast<int32_t>(width),
      .out = static_cast<int32_t*>(packed_indices.data_ptr()),
      .lengths = static_cast<int32_t*>(lengths.data_ptr()),
  };
  runtime::set_max_dynamic_smem_per_device<prepare_kernel>(dl_device, kSmemBytes);
  LaunchKernel(static_cast<uint32_t>(groups), kThreads, dl_device, kSmemBytes)(prepare_kernel, params);
#endif
}

}  // namespace sglang
