// Expert-parallel decode MoE for block-FP8 experts over a multicast-capable symmetric buffer (NVLink / MNNVL):
// every rank's tokens go to every rank, each rank runs its local experts on all of them with the block-FP8 decode
// MoE kernel, and each FC2 row is stored straight into the combine slot of the rank that owns the token.
//
// No flags and no fences: every word a peer writes is its own arrival signal. Receive buffers hold a sentinel word
// (kSentinel) that no payload word equals (ids are expert ids, -1 or kNoToken; bf16 pairs have -0 written as +0); a
// reader polls the words it needs with system-scope relaxed loads until none is the sentinel, and the receiving rank
// writes the sentinel back in the same call, once the word's last reader is done (re-arming).
//
// Four kernels, each the PDL secondary of the one before, launched by one host call:
//   dispatch  (one CTA per token slot): multicast its top-k ids (kNoToken past the rank's tokens) and its bf16 row
//             into every rank's receive buffer
//   route     CTA 0 polls all ranks' ids and routes them onto the local experts (the MXFP4 decode MoE's routing, plus
//             the row -> (token, k) map the FC2 epilogue needs); CTA 1 resets the MoE kernel's counters; CTA 2 + r
//             polls gathered row r when it was sent, quantizes it to MXFP8 when it has a local expert, and re-arms it
//   moe       the block-FP8 decode MoE kernel in its kEP + kMx mode (FC2 rows stored into the owners' combine slots)
//   combine   y[t] = sum_k w[t][k] * slot[t][k], polling each slot, then re-arming it; then re-arms the ids
// The combine launches while the MoE grid runs and loads all of its top-k slots before polling any.
//
// Buffers are double-buffered by the phase of an EpochCounter that the combine grid flips. A peer writes this rank's
// phase p again only in its call N + 2, after its route of call N + 1 has seen this rank's call-(N + 1) ids, which
// this rank's dispatch sends only after its own call-N grids, and so every re-arm of phase p, have completed.
#pragma once

#include <sgl_kernel/distributed/communicator.cuh>

#include "moe_fp8_block.cuh"

namespace sglang {

namespace device::ep_fp8_block_moe {

using device::distributed::EpochCounter;
using fp8_block_moe::kMaxPeers;

inline constexpr uint32_t kSentinel = 0x80008000u;  // two bf16 -0: never a payload word
inline constexpr uint32_t kNoToken = 0xFFFFFFFEu;   // the ids of a token slot past the sender's tokens (-2)

// Per-rank symmetric buffer; offsets are the same on every rank. Two phases of each region.
template <uint32_t kRanks, uint32_t kTokensPerRank, uint32_t kHidden, uint32_t kTopK>
struct Layout {
  static constexpr uint64_t align_up(uint64_t x) {
    return (x + 255) / 256 * 256;
  }
  static constexpr uint64_t kRows = uint64_t(kRanks) * kTokensPerRank;
  static constexpr uint64_t kXOffset = 0;  // [kRows, H] bf16
  static constexpr uint64_t kXBytes = kRows * kHidden * 2;
  static constexpr uint64_t kIdsOffset = kXOffset + 2 * kXBytes;  // [kRows, top-k] int32
  static constexpr uint64_t kIdsBytes = align_up(kRows * kTopK * 4);
  static constexpr uint64_t kCombOffset = kIdsOffset + 2 * kIdsBytes;  // [kTokensPerRank, top-k, H] bf16
  static constexpr uint64_t kCombBytes = uint64_t(kTokensPerRank) * kTopK * kHidden * 2;
  static constexpr uint64_t kBytes = kCombOffset + 2 * kCombBytes;
  static_assert(kRanks <= kMaxPeers && kTopK % 4 == 0 && kHidden % 1024 == 0);
};

inline constexpr uint32_t kDispatchSplit = 4;  // CTAs per token row: more SMs issue the multicast stores
inline constexpr uint32_t kPollThreads = mxfp4_moe::kRouteThreads;  // the route grid runs route() in CTAs 0 and 1
inline constexpr uint32_t kCombineThreads = 128;  // 8 columns each: a CTA reduces 1024 columns of one token

using vec_t = AlignedVector<uint32_t, 4>;

SGL_DEVICE bool arrived(const vec_t& v) {
  return v[0] != kSentinel && v[1] != kSentinel && v[2] != kSentinel && v[3] != kSentinel;
}

SGL_DEVICE vec_t poll16(const void* addr) {
  vec_t v;
  do {
    device::ptx::ld_relaxed_16B(v, addr, 0);
  } while (!arrived(v));
  return v;
}

// acc[2 j], acc[2 j + 1] += w * the two bf16 of word j
SGL_DEVICE void accumulate(float (&acc)[8], const vec_t& v, float w) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    acc[2 * j] += w * __uint_as_float(v[j] << 16);
    acc[2 * j + 1] += w * __uint_as_float(v[j] & 0xFFFF0000u);
  }
}

SGL_DEVICE void rearm16(void* addr) {
  vec_t v;
  v.fill(kSentinel);
  device::ptx::st_relaxed_16B(v, addr, 0);
}

struct DispatchParams {
  const uint32_t* __restrict__ x;   // [T, H] bf16
  const int32_t* __restrict__ ids;  // [T, top-k] global expert ids
  uint8_t* mc;                      // multicast alias of the symmetric buffer
  const EpochCounter* epoch;
  uint32_t num_tokens, rank;
};

template <class L, uint32_t kHidden, uint32_t kTopK, uint32_t kTokensPerRank>
__global__ void __launch_bounds__(kHidden / 8 / kDispatchSplit, 1) dispatch_kernel(const DispatchParams q) {
  constexpr uint32_t kThreads = kHidden / 8 / kDispatchSplit;  // one 16-byte vector each
  PDLWaitPrimary<true>();
  const uint32_t ph = q.epoch->load();
  const uint32_t t = blockIdx.x / kDispatchSplit, part = blockIdx.x % kDispatchSplit, tid = threadIdx.x;
  const uint64_t row = uint64_t(q.rank) * kTokensPerRank + t;
  if (part == 0 && tid < kTopK / 4) {
    vec_t v;
    if (t < q.num_tokens) {
      v.load(q.ids + size_t(t) * kTopK, tid);
    } else {
      v.fill(kNoToken);
    }
    device::ptx::st_multimem_16B(v, q.mc + L::kIdsOffset + ph * L::kIdsBytes + row * kTopK * 4, tid);
  }
  if (t < q.num_tokens) {
    uint8_t* dst = q.mc + L::kXOffset + ph * L::kXBytes + row * kHidden * 2;
    const uint32_t i = part * kThreads + tid;
    vec_t v;
    v.load(q.x + size_t(t) * (kHidden / 2), i);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      v[j] = fp8_block_moe::clear_neg_zero_bf16x2(v[j]);
    }
    device::ptx::st_multimem_16B(v, dst, i);
  }
  PDLTriggerSecondary<true>();
}

struct RouteExtra {
  uint8_t* local;  // this rank's symmetric buffer
  const EpochCounter* epoch;
  uint32_t* __restrict__ rev;  // [kMaxRows]
  uint8_t* __restrict__ x8;    // [kRows, H] e4m3
  uint8_t* __restrict__ x_sf;  // [kRows, H / 32] UE8M0
};

template <class Sh, class L>
__global__ void __launch_bounds__(kPollThreads, 1) route_kernel(mxfp4_moe::RouteParams rp, const RouteExtra q) {
  constexpr uint32_t kWords = mxfp4_moe::kMaxWords, kTopK = Sh::kTopK, kHidden = Sh::kHidden;
  if (blockIdx.x == 1) {
    mxfp4_moe::route<Sh, false, kWords>(rp);  // CTA 1: the MoE kernel's counters
    return;
  }
  PDLWaitPrimary<true>();
  const uint32_t ph = q.epoch->load(), tid = threadIdx.x;
  const uint8_t* ids_now = q.local + L::kIdsOffset + ph * L::kIdsBytes;
  if (blockIdx.x == 0) {
    for (uint32_t i = tid; i < L::kRows * kTopK / 4; i += kPollThreads) {
      poll16(ids_now + 16 * i);
    }
    __syncthreads();
    rp.topk_ids = reinterpret_cast<const int32_t*>(ids_now);
    mxfp4_moe::route<Sh, false, kWords>(rp);
    __syncthreads();
    for (uint32_t i = tid; i < rp.num_tokens * kTopK; i += kPollThreads) {
      const int32_t r = rp.expanded_idx[i];
      if (r >= 0) q.rev[r] = i;
    }
    return;
  }
  // CTA 2 + r: gathered row r. Early trigger: the MoE kernel launches and runs its prologue meanwhile; its PDL wait
  // still covers this grid.
  PDLTriggerSecondary<true>();
  __shared__ uint32_t s_local, s_sent;
  const uint32_t r = blockIdx.x - 2;
  if (tid == 0) {
    bool local = false;
#pragma unroll
    for (uint32_t i = 0; i < kTopK / 4; ++i) {
      const vec_t v = poll16(ids_now + (size_t(r) * kTopK + 4 * i) * 4);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        local |= v[j] - rp.expert_offset < Sh::kNumExperts;
      }
      if (i == 0) s_sent = v[0] != kNoToken;
    }
    s_local = local;
  }
  __syncthreads();
  // this CTA is the row's only reader: poll every vector (the row arrives after its ids), then re-arm it
  if (s_sent && tid < kHidden / 8) {
    uint8_t* row = q.local + L::kXOffset + ph * L::kXBytes + size_t(r) * kHidden * 2;
    const vec_t v = poll16(row + 16 * tid);
    if (s_local) fp8_block_moe::quant_mx8(v, tid, q.x8 + size_t(r) * kHidden, q.x_sf + size_t(r) * (kHidden / 32));
    rearm16(row + 16 * tid);
  }
}

struct CombineParams {
  uint8_t* local;
  const EpochCounter* epoch;
  const int32_t* __restrict__ ids;    // [T, top-k] this rank's tokens
  const float* __restrict__ weights;  // [T, top-k]
  bf16_t* __restrict__ y;             // [T, H]
  uint32_t num_tokens;
  float weight_scale;  // applied to every top-k weight
};

template <class L, uint32_t kHidden, uint32_t kTopK>
__global__ void __launch_bounds__(kCombineThreads, 1) combine_kernel(const CombineParams q) {
  constexpr uint32_t kColBlocks = kHidden / (8 * kCombineThreads);
  // no PDL wait yet: every slot read is checked against the sentinel; the wait sits before the epoch flip
  const uint32_t ph = q.epoch->load();
  const uint32_t t = blockIdx.x / kColBlocks, col = (blockIdx.x % kColBlocks) * (8 * kCombineThreads) + 8 * threadIdx.x;
  if (t < q.num_tokens) {
    uint8_t* slots = q.local + L::kCombOffset + ph * L::kCombBytes;
    float acc[8] = {};
    // TODO(yz-wqf): issue one load per top-k slot before checking any, then re-poll only the slots that still
    // hold a sentinel word (the combine overlaps the MoE grid's tail)
    vec_t v[kTopK];
    uint32_t pending = 0;
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (q.ids[t * kTopK + k] >= 0) {
        device::ptx::ld_relaxed_16B(v[k], slots + ((size_t(t) * kTopK + k) * kHidden + col) * 2, 0);
        pending |= 1u << k;
      }
    }
    while (pending != 0) {
#pragma unroll
      for (uint32_t k = 0; k < kTopK; ++k) {
        if ((pending >> k) & 1u) {
          if (arrived(v[k])) {
            pending &= ~(1u << k);
          } else {
            device::ptx::ld_relaxed_16B(v[k], slots + ((size_t(t) * kTopK + k) * kHidden + col) * 2, 0);
          }
        }
      }
    }
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (q.ids[t * kTopK + k] < 0) continue;
      const float w = q.weights[t * kTopK + k] * q.weight_scale;
      rearm16(slots + ((size_t(t) * kTopK + k) * kHidden + col) * 2);
      accumulate(acc, v[k], w);
    }
    AlignedVector<bf16x2_t, 4> o;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      o[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    }
    o.store(q.y + size_t(t) * kHidden + col);
  }
  // the ids' readers (the route grid) are done
  uint8_t* ids = q.local + L::kIdsOffset + ph * L::kIdsBytes;
  for (uint32_t i = blockIdx.x * kCombineThreads + threadIdx.x; i < L::kIdsBytes / 16;
       i += gridDim.x * kCombineThreads) {
    rearm16(ids + 16 * i);
  }
  PDLWaitPrimary<true>();  // the MoE grid has completed before the epoch flips
  __syncthreads();
  if (threadIdx.x == 0) const_cast<EpochCounter*>(q.epoch)->commit();
}

}  // namespace device::ep_fp8_block_moe

// One call: dispatch -> route -> MoE -> combine. y [T, H] = weight_scale * sum_k topk_weights[t, k] *
// expert_{id[t, k]}(x[t]) over all ranks' experts. `symm_local` is this rank's symmetric buffer (Layout::kBytes, every
// int32 word filled with sentinel() once), `peer_bases` (CPU
// int64 [kRanks]) every rank's symmetric buffer address in this process, `mc_base` its multicast alias, `epoch` an
// 8-byte device counter (zeroed once) shared by the calls on this buffer.
template <
    uint32_t kNumExperts,
    uint32_t kTopK,
    uint32_t kHidden,
    uint32_t kInter,
    uint32_t kBlockN,
    uint32_t kRanks,
    uint32_t kTokensPerRank,
    uint32_t kFc1Prefetch,
    uint32_t kFc2Prefetch,
    auto kAct,
    uint32_t kDomains,
    bool kOversized,
    bool kCkpt = false>  // experts in the checkpoint layout with fp32 128 x 128 block scales (moe_fp8_block.cuh)
struct EPFP8BlockDecodeMoE {
  using Sh = device::fp8_block_moe::Shape<kNumExperts, kTopK, kHidden, kInter, kBlockN>;
  using L = device::ep_fp8_block_moe::Layout<kRanks, kTokensPerRank, kHidden, kTopK>;
  static_assert(kRanks * kTokensPerRank <= device::mxfp4_moe::kMaxM, "the gathered tokens fit one routing call");
  static_assert(
      kHidden % 256 == 0 && kHidden / 8 <= device::ep_fp8_block_moe::kPollThreads,
      "route: one 16-byte vector per thread, whole warps");
  static constexpr uint64_t kExpandedOffset = Sh::kWorkspaceBytes;
  static constexpr uint64_t kRevOffset = kExpandedOffset + Sh::align_up(uint64_t(kRanks) * kTokensPerRank * kTopK * 4);
  static constexpr uint64_t kWorkspaceBytes = kRevOffset + Sh::align_up(uint64_t(Sh::kMaxRows) * 4);

  static int64_t workspace_bytes() {
    return static_cast<int64_t>(kWorkspaceBytes);
  }
  static int64_t symm_bytes() {
    return static_cast<int64_t>(L::kBytes);
  }
  // the int32 every receive word of the symmetric buffer starts as
  static int64_t sentinel() {
    return static_cast<int32_t>(device::ep_fp8_block_moe::kSentinel);
  }

  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      double weight_scale,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_scale,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_scale,
      int64_t rank,
      tvm::ffi::TensorView symm_local,
      tvm::ffi::TensorView peer_bases,
      int64_t mc_base,
      tvm::ffi::TensorView epoch,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView y,
      tvm::ffi::Optional<tvm::ffi::TensorView> sm_domain) {
    using namespace host;
    using namespace device::fp8_block_moe;
    namespace ep = device::ep_fp8_block_moe;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(topk_ids);
    TensorMatcher({T, kTopK}).with_dtype<float>().with_device(device).verify(topk_weights);
    TensorMatcher({kNumExperts, 2 * kInter, kHidden}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({kNumExperts, kHidden, kInter}).with_dtype<uint8_t>().with_device(device).verify(w2);
    if constexpr (kCkpt) {
      TensorMatcher({kNumExperts, 2 * kInter / 128, kHidden / 128})
          .with_dtype<float>()
          .with_device(device)
          .verify(w13_scale);
      TensorMatcher({kNumExperts, kHidden / 128, kInter / 128})
          .with_dtype<float>()
          .with_device(device)
          .verify(w2_scale);
    } else {
      TensorMatcher({kNumExperts, 2 * kInter, kHidden / 32})
          .with_dtype<uint8_t>()
          .with_device(device)
          .verify(w13_scale);
      TensorMatcher({kNumExperts, kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
      for (const auto* t : {&w13_scale, &w2_scale}) {
        CHECK_HOST(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0) << "MXFP8 scale atoms are not 16-byte aligned";
      }
    }
    TensorMatcher({static_cast<int64_t>(L::kBytes)})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(256)
        .verify(symm_local);
    TensorMatcher({8}).with_dtype<uint8_t>().with_device(device).ensure_alignment(8).verify(epoch);
    TensorMatcher({static_cast<int64_t>(kWorkspaceBytes)})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(256)
        .verify(workspace);
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(y);
    CHECK_HOST(
        peer_bases.device().device_type == kDLCPU && peer_bases.dtype().bits == 64 && peer_bases.numel() == kRanks)
        << "peer_bases: CPU int64 [" << kRanks << "]";
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens <= kTokensPerRank) << "num_tokens = " << num_tokens;
    CHECK_HOST(rank >= 0 && rank < kRanks && mc_base != 0);
    const DLDevice dev = device.unwrap();

    const auto ws = static_cast<uint8_t*>(workspace.data_ptr());
    const auto counters = reinterpret_cast<uint32_t*>(ws + Sh::kCountersOffset);
    const auto vinfo = reinterpret_cast<uint32_t*>(ws + Sh::kVInfoOffset);
    const auto token_bits = reinterpret_cast<uint32_t*>(ws + Sh::kTokenBitsOffset);
    const auto expanded = reinterpret_cast<int32_t*>(ws + kExpandedOffset);
    const auto rev = reinterpret_cast<uint32_t*>(ws + kRevOffset);
    const auto local = static_cast<uint8_t*>(symm_local.data_ptr());
    const auto mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(mc_base));
    const auto* ep_counter = static_cast<const device::distributed::EpochCounter*>(epoch.data_ptr());
    const auto* peers = static_cast<const int64_t*>(peer_bases.data_ptr());

    const ep::DispatchParams dp{
        .x = static_cast<const uint32_t*>(x.data_ptr()),
        .ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .mc = mc,
        .epoch = ep_counter,
        .num_tokens = num_tokens,
        .rank = static_cast<uint32_t>(rank),
    };
    LaunchKernel(kTokensPerRank * ep::kDispatchSplit, kHidden / 8 / ep::kDispatchSplit, dev)
        .enable_pdl(true)(ep::dispatch_kernel<L, kHidden, kTopK, kTokensPerRank>, dp);

    const device::mxfp4_moe::RouteParams rp{
        .topk_ids = nullptr,
        .topk_weights = nullptr,
        .expanded_idx = expanded,
        .token_bits = token_bits,
        .vinfo = vinfo,
        .counters = counters,
        .num_tokens = kRanks * kTokensPerRank,
        .expert_offset = static_cast<uint32_t>(rank) * kNumExperts,
    };
    const ep::RouteExtra rx{
        .local = local, .epoch = ep_counter, .rev = rev, .x8 = ws + Sh::kX8Offset, .x_sf = ws + Sh::kXSfOffset};
    LaunchKernel(2 + kRanks * kTokensPerRank, ep::kPollThreads, dev).enable_pdl(true)(ep::route_kernel<Sh, L>, rp, rx);

    constexpr uint32_t kBudget = kOversized ? kOversizedSmemBudget : kSmemBudget;
    constexpr auto kernel =
        moe_kernel<Sh, kFc1Prefetch, kFc2Prefetch, kAct, kDomains, true, kBudget, true, true, kCkpt>;
    if constexpr (kDomains > 1) {
      CHECK_HOST(sm_domain.has_value()) << "kDomains > 1 needs the SM locality-domain map";
      TensorMatcher({static_cast<int64_t>(runtime::get_sm_count(dev.device_id))})
          .with_dtype<uint8_t>()
          .with_device(device)
          .verify(sm_domain.value());
    }
    Params params{
        .w13_scale = kCkpt ? static_cast<const float*>(w13_scale.data_ptr()) : nullptr,
        .w2_scale = kCkpt ? static_cast<const float*>(w2_scale.data_ptr()) : nullptr,
        .token_bits = token_bits,
        .vinfo = vinfo,
        .act = reinterpret_cast<float*>(ws + Sh::kActOffset),
        .counters = counters,
        .sm_domain = sm_domain.has_value() ? static_cast<const uint8_t*>(sm_domain.value().data_ptr()) : nullptr,
        .rev = rev,
        .tokens_per_rank = kTokensPerRank,
        .epoch = ep_counter,
        .x_sf = ws + Sh::kXSfOffset,
        .act_sf = ws + Sh::kActSfOffset,
        .w13_sf = kCkpt ? nullptr : static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .w2_sf = kCkpt ? nullptr : static_cast<const uint8_t*>(w2_scale.data_ptr()),
    };
    for (uint32_t r = 0; r < kRanks; ++r) {
      params.comb_peer[r] = static_cast<uint64_t>(peers[r]) + L::kCombOffset;
    }
    host::fp8_block_moe::launch<kernel, kOversized>(
        dev,
        host::fp8_block_moe::kSmem<Sh, kBudget, true, true>,
        host::fp8_block_moe::make_maps<Sh, true, kCkpt>(w13.data_ptr(), w2.data_ptr(), ws, L::kRows, L::kRows * kTopK),
        params);

    constexpr uint32_t kColBlocks = kHidden / (8 * ep::kCombineThreads);
    const ep::CombineParams cp{
        .local = local,
        .epoch = ep_counter,
        .ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .weights = static_cast<const float*>(topk_weights.data_ptr()),
        .y = static_cast<bf16_t*>(y.data_ptr()),
        .num_tokens = num_tokens,
        .weight_scale = static_cast<float>(weight_scale),
    };
    LaunchKernel(kTokensPerRank * kColBlocks, ep::kCombineThreads, dev)
        .enable_pdl(true)(ep::combine_kernel<L, kHidden, kTopK>, cp);
  }
};

}  // namespace sglang
