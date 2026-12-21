// TP8, attention DP4 x TP2, fixed decode slots. Compared with a dense
// one-shot push, each (dst, src) mailbox holds one DP slot, not four.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/distributed/communicator.cuh>

namespace sglang {

struct DpPushParams {
  const void* input;
  const void* residual;
  void* output;
  uint32_t slot_vecs;
  uint32_t rank;
  device::distributed::PushWorkSpace<8> ws;
};

template <typename T, bool kDispatch>
__global__ void dp_decode_push_kernel(const __grid_constant__ DpPushParams p) {
  using namespace device;
  using Vec = AlignedVector<packed_t<T>, 4>;
  using Lamport = distributed::LamportTrait<T, 8, 4>;
  const auto epoch = distributed::PushEpoch<8>{p.ws};
  const auto warp = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  const auto tid = warp * kWarpThreads + threadIdx.x % kWarpThreads;
  const auto stride = gridDim.x * blockDim.x;
  const auto n = p.slot_vecs;
  const auto r = p.rank;

  // Every rank posts and drains the same eight messages per vector,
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
      for (uint32_t dst = 0; dst < 8; ++dst) {
        ptx::st_relaxed_16B(val, epoch.slot_ptr(dst, r), i);
      }
    } else {
#pragma unroll
      for (uint32_t dp = 0; dp < 4; ++dp) {
        Vec val;
        val.load(p.input, dp * n + i);
        Lamport::clear_pos_zero(val.data());
        ptx::st_relaxed_16B(val, epoch.slot_ptr(2 * dp, r), i);
        ptx::st_relaxed_16B(val, epoch.slot_ptr(2 * dp + 1, r), i);
      }
    }
  }

  Vec empty;
  Lamport::fill_pos_zero(empty.data());
  for (auto i = tid; i < n; i += stride) {
    Vec inbox[8];
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (uint32_t src = 0; src < 8; ++src) {
        ptx::ld_relaxed_16B(inbox[src], epoch.slot_ptr(r, src), i);
        pending |= Lamport::has_pos_zero(inbox[src].data());
      }
    } while (pending);
    if constexpr (kDispatch) {
#pragma unroll
      for (uint32_t dp = 0; dp < 4; ++dp) {
        Vec pair[2] = {inbox[2 * dp], inbox[2 * dp + 1]};
        reduce_vec(pair).store(p.output, dp * n + i);
      }
    } else {
      reduce_vec(inbox).store(p.output, i);
    }
#pragma unroll
    for (uint32_t src = 0; src < 8; ++src) {
      ptx::st_global_16B(empty, epoch.slot_ptr(r, src), i);
    }
  }
  __syncthreads();
  epoch.commit();
}

template <typename T>
struct DpDecodePush {
  static void run(
      const host::distributed::CommunicatorRef ref,
      tvm::ffi::TensorView in,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView out,
      bool dispatch) {
    using namespace host;
    static_assert(sizeof(T) == 2);
    const auto& comm = *ref.get();
    CHECK_HOST(comm.get_world_size() == 8);
    CHECK_HOST(in.device().device_type == kDLGPU);
    for (const auto& t : {in, residual, out}) {
      CHECK_HOST(t.device().device_type == in.device().device_type && t.device().device_id == in.device().device_id);
      CHECK_HOST(t.ndim() == 2 && t.IsContiguous() && is_type<T>(t.dtype()));
      CHECK_HOST(t.size(1) == 7168 && reinterpret_cast<intptr_t>(t.data_ptr()) % 16 == 0);
    }
    const auto rows = dispatch ? in.size(0) : out.size(0);
    CHECK_HOST(rows > 0 && rows <= 32);
    CHECK_HOST((dispatch ? out.size(0) : in.size(0)) == 4 * rows);
    CHECK_HOST(!dispatch || residual.size(0) == rows);
    const auto& push = comm.get_push_obj();
    const auto bytes = rows * 7168 * sizeof(T);
    const auto p = DpPushParams{
        in.data_ptr(), residual.data_ptr(), out.data_ptr(), static_cast<uint32_t>(bytes / 16),
        push.rank, push.get_workspace<8>(bytes)};
    const auto kernel = dispatch ? dp_decode_push_kernel<T, true> : dp_decode_push_kernel<T, false>;
    LaunchKernel(push.default_blocks, 256, LaunchKernel::resolve_device(in.device()))(kernel, p);
  }
};

}  // namespace sglang
