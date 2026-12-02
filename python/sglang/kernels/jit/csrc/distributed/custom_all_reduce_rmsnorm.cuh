// Fused all-reduce + residual add + RMSNorm over the Lamport push plane.
//
//   residual_out = all_reduce(input) + residual
//   output       = rmsnorm(residual_out) * weight
//
// Both variants share the push plane, the epoch counter and the slot layout
// conventions of `custom_all_reduce.cuh`, so they interleave freely with the
// plain push all-reduce:
//   - 1shot_push (decode sizes): the push spreads over the whole grid as in
//     the plain kernel, then every rank reduces every row itself, a block per
//     row; see the kernel.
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

  /// `block_sum(v)` returns the sum of `v` over the block.
  template <uint32_t kWorldSize, typename BlockSum>
  SGL_DEVICE static void apply(
      const AllReduceRMSNormParams<kWorldSize>& params,
      uint32_t row,
      const vec_t (&x)[kMaxVecs],
      Operands& ops,
      BlockSum&& block_sum) {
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
    sum_sq = block_sum(sum_sq);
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
  }

  /// Poll reduced row `row` from `poll_ptr` (vectors from `offset` on), reset
  /// its slots and normalise it.
  template <typename Lamport, uint32_t kWorldSize, typename BlockSum>
  SGL_DEVICE static void drain_apply(
      const AllReduceRMSNormParams<kWorldSize>& params,
      uint32_t row,
      void* poll_ptr,
      uint32_t offset,
      BlockSum&& block_sum) {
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
    apply(params, row, x, ops, block_sum);
  }
};

#define ALL_REDUCE_RMSNORM_KERNEL __global__ __launch_bounds__(1024, 1)

/// Relaxed workgroup-scope accesses to shared memory: with no fence, they never
/// wait for the push's outstanding peer stores.
SGL_DEVICE uint64_t ld_relaxed_block(const uint64_t* ptr) {
#ifdef USE_ROCM
  return __hip_atomic_load(const_cast<uint64_t*>(ptr), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
  return *reinterpret_cast<const volatile uint64_t*>(ptr);
#endif
}

SGL_DEVICE void st_relaxed_block(uint64_t* ptr, uint64_t val) {
#ifdef USE_ROCM
  __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
  *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}

/// Sum over the block without `__syncthreads()`, which on gfx1250 also waits for
/// the push's peer stores to be acknowledged. Every warp publishes its sum as a
/// float pair (hi + lo keeps ~48 bits), each word tagged with the call number.
/// A warp can be at most one call ahead of the others, so two slot sets
/// alternate. `init` is its one barrier and must come before any remote store:
/// shared memory starts with whatever the CU's previous block left there.
template <uint32_t kBlockSize>
struct SyncFreeBlockSum {
  static constexpr uint32_t kNumWarps = kBlockSize / device::kWarpThreads;
  static_assert(kNumWarps <= device::kWarpThreads);
  using Slots = uint64_t[2][kNumWarps][2];

  Slots& slots;
  uint32_t calls = 0;

  SGL_DEVICE void init() {
    for (auto i = threadIdx.x; i < sizeof(Slots) / sizeof(uint64_t); i += kBlockSize) {
      (&slots[0][0][0])[i] = 0;
    }
    __syncthreads();
  }

  SGL_DEVICE double operator()(double value) {
    using namespace device;
    constexpr auto kTagMask = ~uint64_t{0xffffffffu};
    value = warp::reduce_sum(value);
    const auto tag = uint64_t{++calls} << 32;
    auto& set = slots[calls & 1];
    const auto lane = threadIdx.x % kWarpThreads;
    if (lane == 0) {
      const auto hi = static_cast<float>(value);
      const auto lo = static_cast<float>(value - hi);
      const auto warp_id = threadIdx.x / kWarpThreads;
      st_relaxed_block(&set[warp_id][0], tag | __float_as_uint(hi));
      st_relaxed_block(&set[warp_id][1], tag | __float_as_uint(lo));
    }
    double part = 0.0;
    if (lane < kNumWarps) {
      uint64_t hi, lo;
      do {
        hi = ld_relaxed_block(&set[lane][0]);
      } while ((hi & kTagMask) != tag);
      do {
        lo = ld_relaxed_block(&set[lane][1]);
      } while ((lo & kTagMask) != tag);
      part = static_cast<double>(__uint_as_float(static_cast<uint32_t>(hi))) +
             static_cast<double>(__uint_as_float(static_cast<uint32_t>(lo)));
    }
    return warp::reduce_sum(part);
  }
};

/// Every rank pushes its whole input to every peer and reduces every row
/// itself: one cross-rank hop instead of 2shot's two, for decode sizes. A slot
/// (dst, src) holds src's whole input; the local partial comes straight from
/// the input, so the (r, r) slot is unused.
///
/// The push spreads over the whole grid as the plain 1shot's does; then block
/// b reduces and normalises rows b, b + grid, ..., so a row waits only on the
/// peers and on its own block, never on another block. `kBlockBarrier` sums a
/// row's squares with `cta::reduce_sum`, whose barrier on gfx1250 also waits
/// for the push's peer stores; otherwise with `SyncFreeBlockSum`.
template <typename T, uint32_t kWorldSize, uint32_t kBlockSize, uint32_t kMaxVecs, bool kBlockBarrier, bool kUsePDL>
ALL_REDUCE_RMSNORM_KERNEL void
all_reduce_rmsnorm_1shot_push_kernel(const __grid_constant__ AllReduceRMSNormParams<kWorldSize> params) {
  using namespace device;
  using Epilogue = RowEpilogue<T, kBlockSize, kMaxVecs>;
  using vec_t = typename Epilogue::vec_t;
  using Lamport = distributed::LamportTrait<T, Epilogue::kVecSize * 2, /*kAtom=*/4>;
  using BlockSum = SyncFreeBlockSum<kBlockSize>;
  __shared__ double smem[kBlockSize / kWarpThreads];
  __shared__ typename BlockSum::Slots slots;
  BlockSum sync_free{slots};
  if constexpr (!kBlockBarrier) sync_free.init();
  const auto block_sum = [&](double v) {
    if constexpr (kBlockBarrier) {
      return cta::reduce_sum<kBlockSize>(v, smem);
    } else {
      return sync_free(v);
    }
  };
  const auto r = params.rank;
  const auto row_vecs = params.row_vecs;
  const auto num_vecs = params.num_rows * row_vecs;
  const auto num_threads = kBlockSize * gridDim.x;
  const auto global_tid = round_robin_tid();

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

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

  vec_t pos_zero_vec;
  Lamport::fill_pos_zero(pos_zero_vec.data());
  for (auto row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    auto ops = Epilogue::load(params, row);
    vec_t x[kMaxVecs];
#pragma unroll
    for (uint32_t k = 0; k < kMaxVecs; ++k) {
      if (!Epilogue::valid(k, row_vecs)) continue;
      const auto vid = row * row_vecs + threadIdx.x + k * kBlockSize;
      vec_t vec[kWorldSize];
      vec_t local_vec;
      local_vec.load(params.input, vid);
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
      x[k] = reduce_vec(vec);
    }
    Epilogue::apply(params, row, x, ops, block_sum);
    if constexpr (kBlockBarrier) {
      // `smem` is reused by the next row's reduction
      __syncthreads();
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
  const auto block_sum = [&](double v) { return cta::reduce_sum<kBlockSize>(v, smem); };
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
    Epilogue::template drain_apply<Lamport>(params, row, poll_ptr, row_offset, block_sum);
    // `smem` is reused by the next row's reduction
    __syncthreads();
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
      const double eps,
      const std::string algo,
      const bool block_barrier) {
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
        .ws = push.get_workspace<kWorldSize>(slot_bytes),
    };
    const auto stream = LaunchKernel::resolve_device(in.device());
    if (one_shot) {
      const auto launch = [&]<uint32_t kThreads, uint32_t kVecs>() {
        const auto kernel = block_barrier
                                ? all_reduce_rmsnorm_1shot_push_kernel<T, kWorldSize, kThreads, kVecs, true, kUsePDL>
                                : all_reduce_rmsnorm_1shot_push_kernel<T, kWorldSize, kThreads, kVecs, false, kUsePDL>;
        LaunchKernel(push.default_blocks, kThreads, stream)  //
            .enable_pdl(kUsePDL)(kernel, params);
      };
      // a vector per thread up to 1024 vectors, so a row's peer loads all issue at once
      if (row_vecs <= 512) {
        launch.template operator()<512, 1>();
      } else if (row_vecs <= 1024) {
        launch.template operator()<1024, 1>();
      } else if (row_vecs <= 2048) {
        launch.template operator()<1024, 2>();
      } else {
        launch.template operator()<kBlockSize, kMaxVecs>();
      }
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
