// TP8 or TP16, attention DP (TP / 2) x TP2, fixed decode slots. Compared with
// a dense one-shot push, each (dst, src) mailbox holds one DP slot, not all.
#include "custom_all_reduce_rmsnorm.cuh"

namespace sglang {

template <uint32_t kWorldSize>
struct DpPushParams {
  const void* input;
  const void* residual;
  void* output;
  uint32_t slot_vecs;
  uint32_t rank;
  device::distributed::PushWorkSpace<kWorldSize> ws;
  const void* weight;
  void* residual_out;
  uint64_t* partials;
  float eps;
};

// One warp per 32-vector segment. Dispatch drains just the two sources
// belonging to each global row; combine drains every rank's for a local row.
template <typename T, uint32_t kWorldSize, bool kDispatch>
SGL_DEVICE void
dp_drain_norm(const DpPushParams<kWorldSize>& p, const device::distributed::PushEpoch<kWorldSize>& epoch) {
  using namespace device;
  using T2 = packed_t<T>;
  using Vec = AlignedVector<T2, 4>;
  using Lamport = distributed::LamportTrait<T, 8, 4>;
  constexpr uint32_t kRow = 7168 / 8;
  constexpr uint32_t kSources = kDispatch ? 2 : kWorldSize;
  const auto tag = uint64_t{p.ws.counter->round() + 1u} << 32;
  Vec empty;
  Lamport::fill_pos_zero(empty.data());
  for (auto i = round_robin_tid(); i < (kDispatch ? kWorldSize / 2 : 1) * p.slot_vecs; i += blockDim.x * gridDim.x) {
    const auto dp = kDispatch ? i / p.slot_vecs : p.rank / 2;
    const auto offset = kDispatch ? i - dp * p.slot_vecs : i;
    const auto first = kDispatch ? 2 * dp : 0;
    Vec weight, res;
    weight.load(p.weight, i % kRow);
    if constexpr (!kDispatch) res.load(p.residual, i);
    Vec inbox[kSources];
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (uint32_t j = 0; j < kSources; ++j) {
        ptx::ld_relaxed_16B(inbox[j], epoch.slot_ptr(p.rank, first + j), offset);
        pending |= Lamport::has_pos_zero(inbox[j].data());
      }
    } while (pending);
#pragma unroll
    for (uint32_t j = 0; j < kSources; ++j) {
      ptx::st_global_16B(empty, epoch.slot_ptr(p.rank, first + j), offset);
    }
    // Round the collective to BF16 first. On dispatch the residual was
    // already added by the even rank; on combine add it in FP32 before RMS.
    auto x = reduce_vec(inbox);
    fp32x2_t acc[4];
    float sum_sq = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      acc[j] = cast<fp32x2_t>(x[j]);
      if constexpr (!kDispatch) {
        const auto b = cast<fp32x2_t>(res[j]);
        acc[j].x += b.x;
        acc[j].y += b.y;
        x[j] = cast<T2>(acc[j]);
      }
      sum_sq += acc[j].x * acc[j].x + acc[j].y * acc[j].y;
    }
    if (dp == p.rank / 2) x.store(p.residual_out, offset);
    const auto scale =
        push_rms_scale(p.partials, tag, i / kWarpThreads, i / kRow, kRow / kWarpThreads, sum_sq, 1.0f / 7168, p.eps);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto w = cast<fp32x2_t>(weight[j]);
      x[j] = cast<T2>(fp32x2_t{acc[j].x * scale * w.x, acc[j].y * scale * w.y});
    }
    x.store(p.output, i);
  }
}

template <typename T, uint32_t kWorldSize, bool kDispatch, bool kNorm>
__global__ void dp_decode_push_kernel(const __grid_constant__ DpPushParams<kWorldSize> p) {
  constexpr uint32_t kSlots = kWorldSize / 2;
  using namespace device;
  using Vec = AlignedVector<packed_t<T>, 4>;
  using Lamport = distributed::LamportTrait<T, 8, 4>;
  const auto epoch = distributed::PushEpoch<kWorldSize>{p.ws};
  const auto tid = round_robin_tid();
  const auto stride = gridDim.x * blockDim.x;
  const auto n = p.slot_vecs;
  const auto r = p.rank;

  // Every rank posts and drains one message per rank and vector,
  // including self. Keep the same vector -> CTA mapping on all ranks.
  for (auto i = tid; i < n; i += stride) {
    if constexpr (kDispatch) {
      Vec val;
      val.load(p.input, i);
      if ((r & 1) == 0) {
        Vec pair[2];
        pair[0] = val;
        pair[1].load(p.residual, i);
        val = reduce_vec(pair);  // round to BF16 before the TP sum, as in pack
      }
      Lamport::clear_pos_zero(val.data());
#pragma unroll
      for (uint32_t dst = 0; dst < kWorldSize; ++dst) {
        ptx::st_relaxed_16B(val, epoch.slot_ptr(dst, r), i);
      }
    } else {
#pragma unroll
      for (uint32_t dp = 0; dp < kSlots; ++dp) {
        Vec val;
        val.load(p.input, dp * n + i);
        Lamport::clear_pos_zero(val.data());
        ptx::st_relaxed_16B(val, epoch.slot_ptr(2 * dp, r), i);
        ptx::st_relaxed_16B(val, epoch.slot_ptr(2 * dp + 1, r), i);
      }
    }
  }

  if constexpr (kNorm) {
    dp_drain_norm<T, kWorldSize, kDispatch>(p, epoch);
    __syncthreads();
    epoch.commit();
    return;
  }
  Vec empty;
  Lamport::fill_pos_zero(empty.data());
  for (auto i = tid; i < n; i += stride) {
    Vec inbox[kWorldSize];
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (uint32_t src = 0; src < kWorldSize; ++src) {
        ptx::ld_relaxed_16B(inbox[src], epoch.slot_ptr(r, src), i);
        pending |= Lamport::has_pos_zero(inbox[src].data());
      }
    } while (pending);
    if constexpr (kDispatch) {
#pragma unroll
      for (uint32_t dp = 0; dp < kSlots; ++dp) {
        Vec pair[2] = {inbox[2 * dp], inbox[2 * dp + 1]};
        reduce_vec(pair).store(p.output, dp * n + i);
      }
    } else {
      reduce_vec(inbox).store(p.output, i);
    }
#pragma unroll
    for (uint32_t src = 0; src < kWorldSize; ++src) {
      ptx::st_global_16B(empty, epoch.slot_ptr(r, src), i);
    }
  }
  __syncthreads();
  epoch.commit();
}

template <typename T, uint32_t kWorldSize>
struct DpDecodePush {
  static_assert(kWorldSize == 8 || kWorldSize == 16);

  static void
  run(const host::distributed::CommunicatorRef ref,
      tvm::ffi::TensorView in,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView out,
      bool dispatch) {
    launch<false>(ref, in, residual, out, dispatch, in, in, in, 0.0);
  }

  template <bool kNorm>
  static void launch(
      const host::distributed::CommunicatorRef ref,
      tvm::ffi::TensorView in,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView out,
      bool dispatch,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView partials,
      double eps) {
    using namespace host;
    static_assert(sizeof(T) == 2);
    const auto& comm = *ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize);
    CHECK_HOST(in.device().device_type == kDLGPU);
    for (const auto& t : {in, residual, out}) {
      CHECK_HOST(t.device().device_type == in.device().device_type && t.device().device_id == in.device().device_id);
      CHECK_HOST(t.ndim() == 2 && t.IsContiguous() && is_type<T>(t.dtype()));
      CHECK_HOST(t.size(1) == 7168 && reinterpret_cast<intptr_t>(t.data_ptr()) % 16 == 0);
    }
    const auto rows = dispatch ? in.size(0) : out.size(0);
    CHECK_HOST(rows > 0 && rows <= 32);
    CHECK_HOST((dispatch ? out.size(0) : in.size(0)) == kWorldSize / 2 * rows);
    CHECK_HOST(!(dispatch || kNorm) || residual.size(0) == rows);
    const auto& push = comm.get_push_obj();
    const auto bytes = rows * 7168 * sizeof(T);
    auto p = DpPushParams<kWorldSize>{
        in.data_ptr(),
        residual.data_ptr(),
        out.data_ptr(),
        static_cast<uint32_t>(bytes / 16),
        push.rank,
        push.get_workspace<kWorldSize>(bytes),
        nullptr,
        nullptr,
        nullptr,
        0.0f};
    if constexpr (kNorm) {
      for (const auto& t : {weight, residual_out, partials}) {
        CHECK_HOST(t.device().device_type == in.device().device_type && t.device().device_id == in.device().device_id);
        CHECK_HOST(t.IsContiguous() && reinterpret_cast<intptr_t>(t.data_ptr()) % 16 == 0);
      }
      CHECK_HOST(is_type<T>(weight.dtype()) && weight.ndim() == 1 && weight.size(0) == 7168);
      CHECK_HOST(is_type<T>(residual_out.dtype()) && residual_out.ndim() == 2);
      CHECK_HOST(residual_out.size(0) == rows && residual_out.size(1) == 7168);
      CHECK_HOST(is_type<int64_t>(partials.dtype()) && partials.ndim() == 1);
      constexpr auto segments = 7168 / 8 / device::kWarpThreads;
      CHECK_HOST(partials.size(0) >= out.size(0) * segments);
      p.weight = weight.data_ptr();
      p.residual_out = residual_out.data_ptr();
      p.partials = static_cast<uint64_t*>(partials.data_ptr());
      p.eps = static_cast<float>(eps);
      // A warp waits for all segments of its row. Keep every block resident.
      const auto blocks = std::min(push.default_blocks, runtime::get_sm_count(in.device().device_id));
      // Dispatch reads every slot's rows. Combine keeps the smaller block to
      // avoid register pressure from one simultaneous source per rank.
      const uint32_t threads = dispatch && rows > 8 ? 512 : 256;
      CHECK_HOST(blocks * threads / device::kWarpThreads >= segments);
      const auto kernel = dispatch ? dp_decode_push_kernel<T, kWorldSize, true, true>
                                   : dp_decode_push_kernel<T, kWorldSize, false, true>;
      LaunchKernel(blocks, threads, LaunchKernel::resolve_device(in.device()))(kernel, p);
      return;
    }
    const auto kernel = dispatch ? dp_decode_push_kernel<T, kWorldSize, true, false>
                                 : dp_decode_push_kernel<T, kWorldSize, false, false>;
    LaunchKernel(push.default_blocks, 256, LaunchKernel::resolve_device(in.device()))(kernel, p);
  }
};

}  // namespace sglang
