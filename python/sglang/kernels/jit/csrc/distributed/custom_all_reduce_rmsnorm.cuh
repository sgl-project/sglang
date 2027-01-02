// Fused all-reduce + residual add + RMSNorm over the Lamport push plane.
//
//   residual_out = all_reduce(input) + residual
//   output       = rmsnorm(residual_out) * weight
//
// Both variants share the push plane, the epoch counter and the slot layout
// conventions of `custom_all_reduce.cuh`, so they interleave freely with the
// plain push all-reduce:
//   - 1shot_push (decode sizes): every rank reduces every row, a warp per
//     segment of a row, and the segments exchange their sums of squares in a
//     rank-local buffer; see the kernel.
//   - 2shot_push: ownership is by whole rows (rank c owns rows
//     [c * R, (c + 1) * R)). The exchange and the owner's reduction are spread
//     over the whole grid as in the plain kernel; the owner fans the bf16 sum
//     out to every rank, itself included, and one block per row (block b takes
//     rows b, b + grid, ...) drains it from local memory and normalises it.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/object.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace sglang {

using device::distributed::PushWorkSpace;
using host::distributed::CommunicatorRef;

template <uint32_t kWorldSize>
struct AllReduceRMSNormParams {
  const void* __restrict__ input;
  const void* __restrict__ residual;
  const void* __restrict__ weight;
  void* __restrict__ output;
  void* __restrict__ residual_out;
  uint32_t num_rows;
  uint32_t row_vecs;
  uint32_t rows_per_rank;
  uint32_t rank;
  float eps;
  float inv_hidden;
  uint64_t* __restrict__ partials;  // 1shot only: rank-local, [num_rows * segments]
  PushWorkSpace<kWorldSize> ws;
};

/// Round-robin warps to blocks, as `custom_all_reduce.cuh` does: a decode-sized
/// push then spreads over many CUs instead of saturating the first few.
SGL_DEVICE uint32_t round_robin_tid() {
  using device::kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  return global_warp_id * kWarpThreads + threadIdx.x % kWarpThreads;
}

/// `rsqrtf` is approximate on ROCm; the norm scale must be correctly rounded,
/// as `torch.rsqrt` is, or the fused path loses accuracy against the unfused one.
SGL_DEVICE float rsqrt_rn(double x) {
  return static_cast<float>(1.0 / sqrt(x));
}

template <typename T, uint32_t kBlockSize, uint32_t kMaxVecs>
struct RowEpilogue {
  static constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using T2 = packed_t<T>;
  using vec_t = device::AlignedVector<T2, kVecSize>;

  /// Element `k` of every per-thread array is row vector `threadIdx.x + k * kBlockSize`.
  struct Operands {
    vec_t residual[kMaxVecs];
    vec_t weight[kMaxVecs];
  };

  SGL_DEVICE static bool valid(uint32_t k, uint32_t row_vecs) {
    return threadIdx.x + k * kBlockSize < row_vecs;
  }

  /// Issued before polling, so these loads overlap the wait for peers.
  template <uint32_t kWorldSize>
  SGL_DEVICE static Operands load(const AllReduceRMSNormParams<kWorldSize>& params, uint32_t row) {
    const auto row_vecs = params.row_vecs;
    const auto base = static_cast<int64_t>(row) * row_vecs;
    Operands ops;
#pragma unroll
    for (uint32_t k = 0; k < kMaxVecs; ++k) {
      const auto v = threadIdx.x + k * kBlockSize;
      if (!valid(k, row_vecs)) continue;
      ops.residual[k].load(params.residual, base + v);
      ops.weight[k].load(params.weight, v);
    }
    return ops;
  }

  template <uint32_t kWorldSize>
  SGL_DEVICE static void apply(
      const AllReduceRMSNormParams<kWorldSize>& params,
      uint32_t row,
      const vec_t (&x)[kMaxVecs],
      Operands& ops,
      double* smem) {
    using namespace device;
    const auto row_vecs = params.row_vecs;
    const auto base = static_cast<int64_t>(row) * row_vecs;
    fp32x2_t acc[kMaxVecs][kVecSize];
    // in double: the fp32 sum's rounding shifts the scale enough to cost accuracy
    double sum_sq = 0.0;
#pragma unroll
    for (uint32_t k = 0; k < kMaxVecs; ++k) {
      const auto v = threadIdx.x + k * kBlockSize;
      if (!valid(k, row_vecs)) continue;
      auto& res = ops.residual[k];
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto a = cast<fp32x2_t>(x[k][j]);
        const auto b = cast<fp32x2_t>(res[j]);
        acc[k][j] = fp32x2_t{a.x + b.x, a.y + b.y};
        sum_sq += static_cast<double>(acc[k][j].x) * acc[k][j].x + static_cast<double>(acc[k][j].y) * acc[k][j].y;
        res[j] = cast<T2>(acc[k][j]);
      }
      res.store(params.residual_out, base + v);
    }
    sum_sq = cta::reduce_sum<kBlockSize>(sum_sq, smem);
    const auto scale = rsqrt_rn(sum_sq * params.inv_hidden + params.eps);
#pragma unroll
    for (uint32_t k = 0; k < kMaxVecs; ++k) {
      const auto v = threadIdx.x + k * kBlockSize;
      if (!valid(k, row_vecs)) continue;
      const auto& w = ops.weight[k];
      vec_t y;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto wf = cast<fp32x2_t>(w[j]);
        y[j] = cast<T2>(fp32x2_t{acc[k][j].x * scale * wf.x, acc[k][j].y * scale * wf.y});
      }
      y.store(params.output, base + v);
    }
    // `smem` is reused by the next row's reduction
    __syncthreads();
  }

  /// Poll reduced row `row` from `poll_ptr` (vectors from `offset` on), reset
  /// its slots and normalise it.
  template <typename Lamport, uint32_t kWorldSize>
  SGL_DEVICE static void drain_apply(
      const AllReduceRMSNormParams<kWorldSize>& params, uint32_t row, void* poll_ptr, uint32_t offset, double* smem) {
    using namespace device;
    const auto row_vecs = params.row_vecs;
    const auto base = offset + threadIdx.x;
    auto ops = load(params, row);
    vec_t x[kMaxVecs];
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t k = 0; k < kMaxVecs; ++k) {
        if (valid(k, row_vecs)) ptx::ld_relaxed_16B(x[k], poll_ptr, base + k * kBlockSize);
      }
#pragma unroll
      for (uint32_t k = 0; k < kMaxVecs; ++k) {
        has_zero |= valid(k, row_vecs) && Lamport::has_pos_zero(x[k].data());
      }
      if (!has_zero) break;
    } while (true);
    vec_t pos_zero_vec;
    Lamport::fill_pos_zero(pos_zero_vec.data());
#pragma unroll
    for (uint32_t k = 0; k < kMaxVecs; ++k) {
      if (valid(k, row_vecs)) ptx::st_global_16B(pos_zero_vec, poll_ptr, base + k * kBlockSize);
    }
    apply(params, row, x, ops, smem);
  }
};

#define ALL_REDUCE_RMSNORM_KERNEL __global__ __launch_bounds__(1024, 1)

/// Agent-scope accesses for the per-row partials, which only this GPU's
/// workers exchange: they stay in L2.
SGL_DEVICE uint64_t ld_relaxed_agent(const uint64_t* ptr) {
#ifdef USE_ROCM
  return __hip_atomic_load(const_cast<uint64_t*>(ptr), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  return *reinterpret_cast<const volatile uint64_t*>(ptr);
#endif
}

SGL_DEVICE void st_relaxed_agent(uint64_t* ptr, uint64_t val) {
#ifdef USE_ROCM
  __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}

// Both dense and DP-slot pushes use the same rank-local scratch and the same
// push epoch. One warp publishes one segment; the tag changes on every push.
SGL_DEVICE float push_rms_scale(
    uint64_t* partials,
    uint64_t tag,
    uint32_t item,
    uint32_t row,
    uint32_t num_segs,
    float sum_sq,
    float inv_hidden,
    float eps) {
  using namespace device;
  const auto lane = threadIdx.x % kWarpThreads;
  sum_sq = warp::reduce_sum(sum_sq);
  if (lane == 0) st_relaxed_agent(partials + item, tag | __float_as_uint(sum_sq));
  const auto row_partials = partials + row * num_segs;
  float part = 0.0f;
  for (auto s = lane; s < num_segs; s += kWarpThreads) {
    uint64_t word;
    do {
      word = ld_relaxed_agent(row_partials + s);
    } while ((word & ~uint64_t{0xffffffffu}) != tag);
    part += __uint_as_float(static_cast<uint32_t>(word));
  }
  const auto total = warp::reduce_sum(part);
  return rsqrt_rn(static_cast<double>(total) * inv_hidden + eps);
}

/// Every rank pushes its whole input to every peer and reduces every row
/// itself: one cross-rank hop instead of 2shot's two, for decode sizes. A slot
/// (dst, src) holds src's whole input; the local partial comes straight from
/// the input, so the (r, r) slot is unused.
///
/// Every warp is an independent worker (round-robin over blocks, as the push
/// is) and takes segments of `kWarpThreads` vectors: item `row * num_segs +
/// seg` goes to worker item % workers. A worker reduces its segment, adds the
/// residual and publishes the segment's sum of squares in `params.partials`,
/// tagged with the plane's round so that no reset is needed; every worker of
/// the row then sums the row's partials in the same order, so the scale agrees
/// bit for bit across workers and ranks. Nothing here needs a block barrier,
/// which on gfx1250 would wait for the push's peer stores to be acknowledged.
/// A worker waits only on the other segments of its own row, which needs
/// every block resident and `num_segs <= workers`.
template <typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_RMSNORM_KERNEL void
all_reduce_rmsnorm_1shot_push_kernel(const __grid_constant__ AllReduceRMSNormParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using T2 = packed_t<T>;
  using vec_t = AlignedVector<T2, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const auto r = params.rank;
  const auto row_vecs = params.row_vecs;
  const auto num_vecs = params.num_rows * row_vecs;
  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = round_robin_tid();
  const auto lane = threadIdx.x % kWarpThreads;
  const auto worker = global_tid / kWarpThreads;
  const auto num_workers = num_threads / kWarpThreads;
  const auto num_segs = div_ceil(row_vecs, kWarpThreads);
  const auto num_items = params.num_rows * num_segs;
  const auto locate = [&](uint32_t item, uint32_t& row, uint32_t& v) {
    row = item / num_segs;
    v = (item - row * num_segs) * kWarpThreads + lane;
    return v < row_vecs;
  };

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
  // + 1: the buffer starts zeroed, and the plane's first round is 0
  const auto tag = uint64_t{params.ws.counter->round() + 1u} << 32;

  void* push_ptrs[kWorldSize];
  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    vec.load(params.input, vid);
    Lamport::clear_pos_zero(vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_relaxed_16B(vec, push_ptrs[i], vid);
    }
  }

  // the first item's operands load while the peers' partials arrive
  vec_t res, weight;
  {
    uint32_t row, v;
    if (worker < num_items && locate(worker, row, v)) {
      res.load(params.residual, row * row_vecs + v);
      weight.load(params.weight, v);
    }
  }
  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());
  for (auto item = worker; item < num_items; item += num_workers) {
    uint32_t row, v;
    const auto valid = locate(item, row, v);
    const auto vid = row * row_vecs + v;
    if (item != worker && valid) {
      res.load(params.residual, vid);
      weight.load(params.weight, v);
    }
    fp32x2_t acc[kVecSize];
    float sum_sq = 0.0f;
    if (valid) {
      vec_t vec[kWorldSize];
      vec_t local_vec;
      local_vec.load(params.input, vid);
      // as pushed, so every rank sums the same signed zeros
      Lamport::clear_pos_zero(local_vec.data());
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          has_zero |= (i != r) & Lamport::has_pos_zero(vec[i].data());
        }
        if (!has_zero) break;
      } while (true);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], vid);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i == r) vec[i] = local_vec;
      }
      const auto x = reduce_vec(vec);
      vec_t res_out;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto a = cast<fp32x2_t>(x[j]);
        const auto b = cast<fp32x2_t>(res[j]);
        acc[j] = fp32x2_t{a.x + b.x, a.y + b.y};
        sum_sq += acc[j].x * acc[j].x + acc[j].y * acc[j].y;
        res_out[j] = cast<T2>(acc[j]);
      }
      res_out.store(params.residual_out, vid);
    }
    const auto scale = push_rms_scale(params.partials, tag, item, row, num_segs, sum_sq, params.inv_hidden, params.eps);
    if (valid) {
      vec_t y;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto wf = cast<fp32x2_t>(weight[j]);
        y[j] = cast<T2>(fp32x2_t{acc[j].x * scale * wf.x, acc[j].y * scale * wf.y});
      }
      y.store(params.output, vid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

/// A slot (dst, src) holds two `chunk_vecs = rows_per_rank * row_vecs` halves:
/// [0, chunk) takes src's partial of dst's rows, and [chunk, 2 * chunk) takes
/// src's reduced rows. Only the second half of the (r, r) slot is used.
template <typename T, uint32_t kWorldSize, uint32_t kBlockSize, uint32_t kMaxVecs, bool kUsePDL>
ALL_REDUCE_RMSNORM_KERNEL void
all_reduce_rmsnorm_2shot_push_kernel(const __grid_constant__ AllReduceRMSNormParams<kWorldSize> params) {
  using namespace device;
  using Epilogue = RowEpilogue<T, kBlockSize, kMaxVecs>;
  using vec_t = typename Epilogue::vec_t;
  using Lamport = distributed::LamportTrait<T, Epilogue::kVecSize * 2, /*kAtom=*/4>;
  __shared__ double smem[kBlockSize / kWarpThreads];
  const auto r = params.rank;
  const auto row_vecs = params.row_vecs;
  const auto rows_per_rank = params.rows_per_rank;
  const auto chunk_vecs = rows_per_rank * row_vecs;
  const auto num_vecs = params.num_rows * row_vecs;
  const auto num_threads = kBlockSize * gridDim.x;
  const auto global_tid = round_robin_tid();
  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  // reduce-scatter: my partial of every peer-owned row to its owner
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    const auto owner = vid / chunk_vecs;
    if (owner == r) continue;
    vec_t vec;
    vec.load(params.input, vid);
    Lamport::clear_pos_zero(vec.data());
    ptx::st_relaxed_16B(vec, epoch.slot_ptr(/*dst=*/owner, /*src=*/r), vid - owner * chunk_vecs);
  }

  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());
  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }

  // reduce my rows across the whole grid and fan the sum out to every rank,
  // this one included, so the norm below reads every row the same way
  const auto my_len = min(chunk_vecs, num_vecs - min(num_vecs, r * chunk_vecs));
  for (auto j = global_tid; j < my_len; j += num_threads) {
    vec_t vec[kWorldSize];
    vec_t local_vec;
    local_vec.load(params.input, r * chunk_vecs + j);
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != r) ptx::ld_relaxed_16B(vec[i], poll_ptrs[i], j);
      }
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= ((i != r) & Lamport::has_pos_zero(vec[i].data()));
      }
      if (!has_zero) break;
    } while (true);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i == r) vec[i] = local_vec;
    }
    auto out_vec = reduce_vec(vec);
    Lamport::clear_pos_zero(out_vec.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      ptx::st_relaxed_16B(out_vec, epoch.slot_ptr(/*dst=*/i, /*src=*/r), chunk_vecs + j);
    }
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != r) ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], j);
    }
  }

  // all-gather + norm: one block per row
  for (auto row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    const auto owner = row / rows_per_rank;
    const auto poll_ptr = poll_ptrs[owner];
    const auto row_offset = chunk_vecs + (row - owner * rows_per_rank) * row_vecs;
    Epilogue::template drain_apply<Lamport>(params, row, poll_ptr, row_offset, smem);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct AllReduceRMSNormKernel {
  static constexpr uint32_t kSmallBlockSize = 256;
  static constexpr uint32_t kSmallMaxVecs = 4;
  static constexpr uint32_t kBlockSize = 1024;
  static constexpr uint32_t kMaxVecs = 4;
  static constexpr uint32_t kVecElems = 16 / sizeof(T);

  static void
  run(const CommunicatorRef comm_ref,
      const tvm::ffi::TensorView in,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView residual_out,
      const tvm::ffi::TensorView partials,
      const double eps,
      const std::string algo) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(algo == "1shot_push" || algo == "2shot_push") << algo;
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.ndim() == 2 && in.IsContiguous() && is_type<T>(in.dtype()) && in.device().device_type == kDLGPU);
    const auto num_rows = in.size(0);
    const auto hidden = in.size(1);
    for (const auto& t : {residual, out, residual_out}) {
      CHECK_HOST(t.ndim() == 2 && t.size(0) == num_rows && t.size(1) == hidden);
      CHECK_HOST(t.IsContiguous() && is_type<T>(t.dtype()));
    }
    CHECK_HOST(weight.ndim() == 1 && weight.size(0) == hidden && weight.IsContiguous() && is_type<T>(weight.dtype()));
    for (const auto& t : {in, residual, weight, out, residual_out}) {
      CHECK_HOST(reinterpret_cast<intptr_t>(t.data_ptr()) % 16 == 0);
    }
    CHECK_HOST(hidden % kVecElems == 0 && hidden / kVecElems <= kBlockSize * kMaxVecs) << hidden;
    CHECK_HOST(num_rows > 0 && num_rows * hidden <= INT32_MAX) << num_rows;
    const auto row_vecs = static_cast<uint32_t>(hidden / kVecElems);
    const auto rows = static_cast<uint32_t>(num_rows);

    const auto& push = comm.get_push_obj();
    const auto one_shot = algo == "1shot_push";
    const auto rows_per_rank = div_ceil(rows, kWorldSize);
    const auto slot_bytes = one_shot ? int64_t{rows} * row_vecs * 16 : int64_t{2} * rows_per_rank * row_vecs * 16;
    const auto params = AllReduceRMSNormParams<kWorldSize>{
        .input = in.data_ptr(),
        .residual = residual.data_ptr(),
        .weight = weight.data_ptr(),
        .output = out.data_ptr(),
        .residual_out = residual_out.data_ptr(),
        .num_rows = rows,
        .row_vecs = row_vecs,
        .rows_per_rank = rows_per_rank,
        .rank = push.rank,
        .eps = static_cast<float>(eps),
        .inv_hidden = 1.0f / static_cast<float>(hidden),
        .partials = static_cast<uint64_t*>(partials.data_ptr()),
        .ws = push.get_workspace<kWorldSize>(slot_bytes),
    };
    const auto stream = LaunchKernel::resolve_device(in.device());
    if (one_shot) {
      const auto num_segs = div_ceil(row_vecs, device::kWarpThreads);
      CHECK_HOST(partials.ndim() == 1 && partials.IsContiguous() && is_type<int64_t>(partials.dtype()));
      CHECK_HOST(partials.size(0) >= int64_t{rows} * num_segs) << partials.size(0) << " < " << rows * num_segs;
      // A worker spins on the other segments of its row, so every block must be
      // resident at once: at most one block per CU. A kernel on another stream
      // may delay blocks while it holds CUs, but must not wait on this one.
      const auto blocks = std::min(push.default_blocks, runtime::get_sm_count(in.device().device_id));
      // a warp per segment where the grid allows: gfx1250 TP8 at 7168 is within
      // noise of a fixed 1024 threads, and a narrower block launches faster
      uint32_t threads = 128;
      while (threads < 1024 && blocks * threads < rows * num_segs * device::kWarpThreads) {
        threads *= 2;
      }
      // every segment of a row needs a worker of its own
      CHECK_HOST(num_segs <= blocks * (threads / device::kWarpThreads)) << num_segs;
      LaunchKernel(blocks, threads, stream)  //
          .enable_pdl(kUsePDL)(all_reduce_rmsnorm_1shot_push_kernel<T, kWorldSize, kUsePDL>, params);
      return;
    }
    const auto launch = [&]<uint32_t kThreads, uint32_t kVecs>() {
      const auto kernel = all_reduce_rmsnorm_2shot_push_kernel<T, kWorldSize, kThreads, kVecs, kUsePDL>;
      LaunchKernel(push.default_blocks, kThreads, stream)  //
          .enable_pdl(kUsePDL)(kernel, params);
    };
    // gfx1250 TP8: wider blocks are slower (512 x 2 loses ~3 us to 256 x 4 at
    // 7168), and 128 x 8 spills; 1024 threads only for rows 256 x 4 cannot hold
    if (row_vecs <= kSmallBlockSize * kSmallMaxVecs) {
      launch.template operator()<kSmallBlockSize, kSmallMaxVecs>();
    } else {
      launch.template operator()<kBlockSize, kMaxVecs>();
    }
  }
};

}  // namespace sglang
