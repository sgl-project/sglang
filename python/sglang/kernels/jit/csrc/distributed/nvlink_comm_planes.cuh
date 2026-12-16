// Multi-plane multicast all-gather over the NVLink pull plane: up to three
// rank-major planes land in one launch with one exit barrier, each plane
// contiguous [world * rows, row_bytes] in the symmetric output.
#include "nvlink_comm.cuh"

namespace sglang {

inline constexpr uint32_t kMaxGatherPlanes = 3;

struct GatherPlane {
  const uint8_t* __restrict__ input;  // this rank's contiguous slice
  uint8_t* output_mc;                 // multicast alias of this rank's slot in the plane
  uint32_t num_units;                 // copy units in this rank's slice
  uint32_t unit_bytes;                // 16, or 4 for a slice that is not 16B aligned
  uint32_t row_units;                 // copy units per row (0 if row width is not unit_bytes-aligned)
};

struct NVLinkPlanesPullParams {
  GatherPlane planes[kMaxGatherPlanes];
  uint32_t num_planes;
  const int32_t* plane0_live_rows;  // optional [world_size] live-row cap for plane 0 only
  NVLinkCommPullParams sync;        // only the barrier fields are read
};

SGL_DEVICE void st_multimem_4B(uint32_t x, uint8_t* mc_addr) {
#if SGL_ARCH_HOPPER_OR_GREATER
  asm volatile("multimem.st.weak.global.b32 [%0], %1;" : : "l"(mc_addr), "r"(x) : "memory");
#else
  assert(false && "multimem store is only supported on Hopper or later architecture");
#endif
}

template <bool kUsePDL, uint32_t kPullUnroll>
PULL_KERNEL void nvlink_pull_planes_kernel(const __grid_constant__ NVLinkPlanesPullParams params) {
  using namespace device;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t num_threads = gridDim.x * blockDim.x;

  // No entry barrier: the output is a ping-pong slot whose previous readers
  // already synchronized through a later group collective (all_gather_pull_1bar).
  PDLWaitPrimary<kUsePDL>();

  for (uint32_t p = 0; p < params.num_planes; ++p) {
    const GatherPlane& plane = params.planes[p];
    uint32_t n = plane.num_units;
    if (p == 0 && params.plane0_live_rows != nullptr) {
      // Truncate ONLY plane 0 (hidden states). Planes 1..2 always broadcast all
      // rows so -1 padded topk_ids sentinels reach every peer, and num_blocks
      // stays world-uniform so McBarrier never deadlocks even when live == 0.
      const int32_t raw_live = params.plane0_live_rows[params.sync.rank];
      const uint32_t live = raw_live > 0 ? static_cast<uint32_t>(raw_live) : 0u;
      const uint64_t live_units =
          static_cast<uint64_t>(live) * static_cast<uint64_t>(plane.row_units);
      if (live_units < static_cast<uint64_t>(n)) {
        n = static_cast<uint32_t>(live_units);
      }
    }
    if (plane.unit_bytes == 16) {
      for (uint32_t base = tid; base < n; base += num_threads * kPullUnroll) {
        uint4 vecs[kPullUnroll];
#pragma unroll
        for (uint32_t i = 0; i < kPullUnroll; ++i) {
          const uint32_t vid = base + i * num_threads;
          if (vid < n) ptx::ld_global_16B(vecs[i], plane.input, vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kPullUnroll; ++i) {
          const uint32_t vid = base + i * num_threads;
          if (vid < n) ptx::st_multimem_16B(vecs[i], plane.output_mc, vid);
        }
      }
    } else {
      const auto* in = reinterpret_cast<const uint32_t*>(plane.input);
      for (uint32_t i = tid; i < n; i += num_threads) {
        st_multimem_4B(in[i], plane.output_mc + static_cast<uint64_t>(i) * 4);
      }
    }
  }

  // Peer multicast stores are only visible after the group exit barrier.
  __syncthreads();
  params.sync.arrive();
  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct NVLinkPlanes {
 private:
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;

  static int64_t nbytes(const TensorView& t) {
    return t.numel() * static_cast<int64_t>((t.dtype().bits * t.dtype().lanes + 7) / 8);
  }

  static GatherPlane make_plane(
      const TensorView& in, const TensorView& out, int64_t out_mc, uint32_t rank, uint32_t world_size) {
    using namespace host;
    CHECK_HOST(in.IsContiguous() && out.IsContiguous()) << "gather planes must be contiguous";
    CHECK_HOST(in.device().device_type == kDLCUDA && out.device().device_type == kDLCUDA);
    CHECK_HOST(
        in.dtype().code == out.dtype().code && in.dtype().bits == out.dtype().bits &&
        in.dtype().lanes == out.dtype().lanes)
        << "plane input and output dtypes differ";
    CHECK_HOST(in.size(0) > 0 && in.size(0) * world_size == out.size(0))
        << "plane has " << out.size(0) << " output rows for " << in.size(0) << " rows per rank";
    const int64_t slice_bytes = nbytes(in);
    const int64_t row_bytes = slice_bytes / in.size(0);
    CHECK_HOST(nbytes(out) == slice_bytes * world_size) << "plane rows differ in width";
    CHECK_HOST(out_mc != 0) << "plane has no multicast alias";
    const auto in_ptr = std::bit_cast<uintptr_t>(in.data_ptr());
    const auto mc_ptr = static_cast<uintptr_t>(out_mc) + static_cast<uintptr_t>(slice_bytes) * rank;
    CHECK_HOST(slice_bytes % 4 == 0 && in_ptr % 4 == 0 && mc_ptr % 4 == 0) << "plane is not 4B aligned";
    // Hardware constraint: the 16B multimem store needs a 16B-aligned address.
    const bool vec16 = slice_bytes % 16 == 0 && in_ptr % 16 == 0 && mc_ptr % 16 == 0;
    const uint32_t unit_bytes = vec16 ? 16u : 4u;
    const uint32_t row_units =
        (row_bytes % unit_bytes == 0) ? static_cast<uint32_t>(row_bytes / unit_bytes) : 0u;
    return GatherPlane{
        .input = std::bit_cast<const uint8_t*>(in_ptr),
        .output_mc = std::bit_cast<uint8_t*>(mc_ptr),
        .num_units = static_cast<uint32_t>(slice_bytes / unit_bytes),
        .unit_bytes = unit_bytes,
        .row_units = row_units,
    };
  }

 public:
  /// \brief One-barrier multicast all-gather of two or three planes into a
  /// ping-pong symmetric slot whose previous readers already synchronized.
  /// \param in0,in1,in2 This rank's rows of each plane, [rows, ...] contiguous.
  /// \param out0,out1,out2 The gathered planes, [world * rows, ...] contiguous.
  /// \param out_mc0,out_mc1,out_mc2 Multicast alias of each output's first byte.
  /// \param plane0_live_rows Optional [world_size] int32 live-row counts for plane 0 only.
  template <uint32_t kPullUnroll>
  static void all_gather_planes_pull_1bar(
      CommunicatorRef comm,
      TensorView in0,
      TensorView out0,
      int64_t out_mc0,
      TensorView in1,
      TensorView out1,
      int64_t out_mc1,
      tvm::ffi::Optional<TensorView> in2,
      tvm::ffi::Optional<TensorView> out2,
      int64_t out_mc2,
      uint32_t num_blocks_hint,
      tvm::ffi::Optional<TensorView> plane0_live_rows = {}) {
    using namespace host;
    const auto& pull = comm->get_pull_obj();
    CHECK_HOST(pull.mc_semaphore != nullptr);
    CHECK_HOST(in2.has_value() == out2.has_value()) << "third plane needs both input and output";
    const auto rank = pull.rank;
    const auto world_size = pull.world_size;

    NVLinkPlanesPullParams params{};
    params.planes[0] = make_plane(in0, out0, out_mc0, rank, world_size);
    params.planes[1] = make_plane(in1, out1, out_mc1, rank, world_size);
    params.num_planes = 2;
    if (in2.has_value()) {
      params.planes[2] = make_plane(in2.value(), out2.value(), out_mc2, rank, world_size);
      params.num_planes = 3;
    }
    params.plane0_live_rows = nullptr;
    if (plane0_live_rows.has_value()) {
      const TensorView& live_rows = plane0_live_rows.value();
      CHECK_HOST(live_rows.IsContiguous()) << "plane0_live_rows must be contiguous";
      TensorMatcher({world_size}).with_dtype<int32_t>().with_device(in0.device()).verify(live_rows);
      const int64_t row_bytes0 = nbytes(in0) / in0.size(0);
      CHECK_HOST(row_bytes0 > 0 && row_bytes0 % params.planes[0].unit_bytes == 0)
          << "plane0 row width (" << row_bytes0 << "B) must be divisible by unit_bytes ("
          << params.planes[0].unit_bytes << "B) when plane0_live_rows is set";
      CHECK_HOST(params.planes[0].row_units > 0) << "plane0 row_units must be positive";
      params.plane0_live_rows = static_cast<const int32_t*>(live_rows.data_ptr());
    }
    params.sync = NVLinkCommPullParams{
        .input = nullptr,
        .residual = nullptr,
        .output = nullptr,
        .num_vecs = 0,
        .input_mc = nullptr,
        .output_mc = nullptr,
        .sem_local = pull.semaphores[rank],
        .sem_mc = pull.mc_semaphore,
        .rank = rank,
        .world_size = world_size,
    };

    /// NOTE: the grid must be world uniform or McBarrier deadlocks, so size it
    /// from the slice widths (equal on every rank), never from the unit choice.
    uint32_t total_vecs = 0;
    for (uint32_t p = 0; p < params.num_planes; ++p) {
      total_vecs += div_ceil(params.planes[p].num_units * params.planes[p].unit_bytes, 16u);
    }
    if (num_blocks_hint == 0) num_blocks_hint = std::min(pull.default_blocks, 8u);
    num_blocks_hint = std::min(num_blocks_hint, pull.capacity);
    const auto max_num_blocks = div_ceil(total_vecs, kPullUnroll * kPullCTASize);
    const auto num_blocks = std::max(1u, std::min(max_num_blocks, num_blocks_hint));
    const auto kernel = nvlink_pull_planes_kernel<kUsePDL, kPullUnroll>;
    LaunchKernel(num_blocks, kPullCTASize, in0.device()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
