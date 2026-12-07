#pragma once

#include "../dsa/dcp_push_combine.cuh"

namespace sglang {

template <uint32_t kWorldSize, bool kUsePDL>
struct SailDcpPushCombineKernel : DcpPushCombineKernel<kWorldSize, kUsePDL> {
  static int64_t max_active_blocks(int64_t device_id) {
    using namespace dcp_push_combine;
    const auto bpsm = host::runtime::get_blocks_per_sm(push_combine_kernel<kWorldSize, kUsePDL>, kBlockSize);
    const auto num_sm = host::runtime::get_sm_count(static_cast<int>(device_id));
    return static_cast<int64_t>(bpsm) * static_cast<int64_t>(num_sm);
  }
};

}  // namespace sglang
