#pragma once

#include "../dsa/dcp_topk_merge.cuh"

namespace sglang {

namespace sail_dsa {

struct PeerPush {
  template <int kNumRanks, int kCandK>
  SGL_DEVICE static void push(const dcp_topk_merge::Params& p, int64_t base, const uint64_t* stage) {
    constexpr int kPerLane = kCandK / 32;
    const int warp = threadIdx.x / 32;
    const int dst_rank = (p.dcp_rank + warp) % kNumRanks;
    const uint32_t lane = device::get_lane_id();
    uint64_t* const dst =
        reinterpret_cast<uint64_t*>(p.peer_ptrs[dst_rank]) + base + static_cast<int64_t>(p.dcp_rank) * kCandK;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      device::ptx::store_relaxed_sys(dst + lane + 32 * i, stage[lane + 32 * i]);
    }
  }
};

}  // namespace sail_dsa

template <int64_t kNumRanks, int64_t kTopK, int64_t kCandK>
using SailDcpTopKMergeKernel = DcpTopKMergeKernel<kNumRanks, kTopK, kCandK, sail_dsa::PeerPush>;

}  // namespace sglang
