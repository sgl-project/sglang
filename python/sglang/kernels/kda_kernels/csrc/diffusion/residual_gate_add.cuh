// KDA provenance: SGLang PR #29361.
// CUDA fast path for bit-exact diffusion residual-gate updates:
//   out = residual + update * gate
// With kHasPeer, update is the sum of two TP ranks' partials (update + peer),
// rounded as their all-reduce leaves it, so the bytes match the all-reduce
// followed by the plain kernel.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sglang {

namespace residual_gate_add {

namespace {

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kBroadcastRowsPerBlock = 4;
constexpr uint32_t kBroadcastColsPerBlock = 256;
constexpr uint32_t kMaxGrid = 65535;
constexpr uintptr_t kAlignment = 16;

enum class GateMode : int { kFull, kBroadcastRow, kPerToken, kBatchedRow };

template <typename T>
SGL_DEVICE T residual_gate_value(T residual, T update, T gate) {
  const T product = device::cast<T>(device::cast<fp32_t>(update) * device::cast<fp32_t>(gate));
  return device::cast<T>(device::cast<fp32_t>(residual) + device::cast<fp32_t>(product));
}

template <typename T>
SGL_DEVICE T all_reduced(T mine, T peer) {
  return device::cast<T>(device::cast<fp32_t>(mine) + device::cast<fp32_t>(peer));
}

template <bool kHasPeer, typename T, std::size_t kVec>
SGL_DEVICE void
load_update(device::AlignedVector<T, kVec>& update_vec, const T* update, const T* peer, int64_t vector) {
  update_vec.load(update, vector);
  if constexpr (kHasPeer) {
    device::AlignedVector<T, kVec> peer_vec;
    peer_vec.load(peer, vector);
#pragma unroll
    for (std::size_t i = 0; i < kVec; ++i) {
      update_vec[i] = all_reduced(update_vec[i], peer_vec[i]);
    }
  }
}

template <typename T, int kVec, bool kHasPeer>
__global__ void residual_gate_add_vec_kernel(
    T* __restrict__ out,
    const T* __restrict__ residual,
    const T* __restrict__ update,
    const T* __restrict__ peer,
    const T* __restrict__ gate,
    int64_t num_vectors) {
  using Vec = device::AlignedVector<T, kVec>;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t vector = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; vector < num_vectors;
       vector += stride) {
    Vec residual_vec, update_vec, gate_vec, out_vec;
    residual_vec.load(residual, vector);
    load_update<kHasPeer>(update_vec, update, peer, vector);
    gate_vec.load(gate, vector);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out_vec[i] = residual_gate_value(residual_vec[i], update_vec[i], gate_vec[i]);
    }
    out_vec.store(out, vector);
  }
}

template <typename T, int kVec, bool kHasPeer>
__global__ void residual_gate_add_broadcast_kernel(
    T* __restrict__ out,
    const T* __restrict__ residual,
    const T* __restrict__ update,
    const T* __restrict__ peer,
    const T* __restrict__ gate,
    int64_t rows,
    int64_t row_vectors) {
  using Vec = device::AlignedVector<T, kVec>;
  const int64_t column = static_cast<int64_t>(blockIdx.x) * kBroadcastColsPerBlock + threadIdx.x;
  if (column >= row_vectors) {
    return;
  }

  Vec gate_vec;
  gate_vec.load(gate, static_cast<int64_t>(blockIdx.z) * row_vectors + column);
  const int64_t row_stride = static_cast<int64_t>(gridDim.y) * kBroadcastRowsPerBlock;
  for (int64_t row_base = static_cast<int64_t>(blockIdx.y) * kBroadcastRowsPerBlock; row_base < rows;
       row_base += row_stride) {
#pragma unroll
    for (uint32_t row_offset = 0; row_offset < kBroadcastRowsPerBlock; ++row_offset) {
      const int64_t row = row_base + row_offset;
      if (row >= rows) {
        continue;
      }
      const int64_t vector = (static_cast<int64_t>(blockIdx.z) * rows + row) * row_vectors + column;
      Vec residual_vec, update_vec, out_vec;
      residual_vec.load(residual, vector);
      load_update<kHasPeer>(update_vec, update, peer, vector);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        out_vec[i] = residual_gate_value(residual_vec[i], update_vec[i], gate_vec[i]);
      }
      out_vec.store(out, vector);
    }
  }
}

template <typename T, GateMode kGateMode, bool kHasPeer>
__global__ void residual_gate_add_scalar_kernel(
    T* __restrict__ out,
    const T* __restrict__ residual,
    const T* __restrict__ update,
    const T* __restrict__ peer,
    const T* __restrict__ gate,
    int64_t numel,
    int64_t hidden_size,
    int64_t batch_numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < numel; index += stride) {
    int64_t gate_index;
    if constexpr (kGateMode == GateMode::kFull) {
      gate_index = index;
    } else if constexpr (kGateMode == GateMode::kPerToken) {
      gate_index = index / hidden_size;
    } else if constexpr (kGateMode == GateMode::kBatchedRow) {
      gate_index = (index / batch_numel) * hidden_size + index % hidden_size;
    } else {
      gate_index = index % hidden_size;
    }
    const T gate_value = SGLANG_LDG(gate + gate_index);
    T update_value = update[index];
    if constexpr (kHasPeer) {
      update_value = all_reduced(update_value, peer[index]);
    }
    out[index] = residual_gate_value(residual[index], update_value, gate_value);
  }
}

}  // namespace

/**
 * \brief Validate and launch a bit-exact residual-gate update.
 *
 * Python flattens the tensors before dispatch. A broadcast gate contains one
 * hidden-size row; a full gate has the same number of elements as the inputs.
 * With kHasPeer, ``peer`` holds the other TP rank's partial of ``update``;
 * otherwise it is ignored (Python passes ``update`` again).
 */
template <typename T, bool kHasPeer>
struct ResidualGateAddKernel {
  static_assert(std::is_same_v<T, fp16_t> || std::is_same_v<T, bf16_t> || std::is_same_v<T, fp32_t>);

  static void
  run(tvm::ffi::TensorView out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView peer,
      tvm::ffi::TensorView gate,
      int64_t hidden_size,
      int64_t gate_mode) {
    using namespace host;

    auto N = SymbolicSize{"numel"};
    auto G = SymbolicSize{"gate_numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N}).with_dtype<T>().with_device(device).verify(out).verify(residual).verify(update).verify(peer);
    TensorMatcher({G}).with_dtype<T>().with_device(device).verify(gate);

    const int64_t numel = N.unwrap();
    CHECK_HOST(hidden_size > 0 && numel % hidden_size == 0) << "hidden size must be positive and divide the input size";
    // 0 = full, 1 = shared row, 2 = per-token, 3 = one row per batch.
    CHECK_HOST(gate_mode >= 0 && gate_mode <= 3) << "invalid gate mode";
    const int64_t rows = numel / hidden_size;
    int64_t batches = 1;
    if (gate_mode == 3) {
      CHECK_HOST(G.unwrap() > hidden_size && G.unwrap() % hidden_size == 0) << "invalid batched gate size";
      batches = G.unwrap() / hidden_size;
      CHECK_HOST(batches <= kMaxGrid && rows % batches == 0) << "invalid batched gate layout";
    } else {
      const int64_t expected_gate = gate_mode == 0 ? numel : (gate_mode == 1 ? hidden_size : rows);
      CHECK_HOST(G.unwrap() == expected_gate) << "gate size does not match its mode";
    }
    if (numel == 0) {
      return;
    }

    auto* out_ptr = static_cast<T*>(out.data_ptr());
    const auto* residual_ptr = static_cast<const T*>(residual.data_ptr());
    const auto* update_ptr = static_cast<const T*>(update.data_ptr());
    const auto* peer_ptr = static_cast<const T*>(peer.data_ptr());
    const auto* gate_ptr = static_cast<const T*>(gate.data_ptr());
    CHECK_HOST(out_ptr != residual_ptr && out_ptr != update_ptr && out_ptr != peer_ptr && out_ptr != gate_ptr)
        << "output must not alias an input";

    constexpr int kVec = kAlignment / sizeof(T);
    const bool aligned = reinterpret_cast<uintptr_t>(out_ptr) % kAlignment == 0 &&
                         reinterpret_cast<uintptr_t>(residual_ptr) % kAlignment == 0 &&
                         reinterpret_cast<uintptr_t>(update_ptr) % kAlignment == 0 &&
                         reinterpret_cast<uintptr_t>(peer_ptr) % kAlignment == 0 &&
                         reinterpret_cast<uintptr_t>(gate_ptr) % kAlignment == 0;
    const bool vectorized = aligned && hidden_size % kVec == 0;
    if (vectorized) {
      const int64_t num_vectors = numel / kVec;
      if (gate_mode == 0) {
        const auto blocks =
            static_cast<uint32_t>(std::min<int64_t>(div_ceil(num_vectors, static_cast<int64_t>(kBlockSize)), kMaxGrid));
        LaunchKernel(blocks, kBlockSize, device.unwrap())(
            residual_gate_add_vec_kernel<T, kVec, kHasPeer>,
            out_ptr,
            residual_ptr,
            update_ptr,
            peer_ptr,
            gate_ptr,
            num_vectors);
        return;
      }
      if (gate_mode == 2) {
        const auto blocks =
            static_cast<uint32_t>(std::min<int64_t>(div_ceil(numel, static_cast<int64_t>(kBlockSize)), kMaxGrid));
        LaunchKernel(blocks, kBlockSize, device.unwrap())(
            residual_gate_add_scalar_kernel<T, GateMode::kPerToken, kHasPeer>,
            out_ptr,
            residual_ptr,
            update_ptr,
            peer_ptr,
            gate_ptr,
            numel,
            hidden_size,
            numel / batches);
        return;
      }

      const int64_t rows = numel / hidden_size / batches;
      const int64_t row_vectors = hidden_size / kVec;
      const auto column_blocks =
          static_cast<uint32_t>(div_ceil(row_vectors, static_cast<int64_t>(kBroadcastColsPerBlock)));
      const int64_t row_tiles = div_ceil(rows, static_cast<int64_t>(kBroadcastRowsPerBlock));
      const auto row_blocks = static_cast<uint32_t>(std::min<int64_t>(row_tiles, kMaxGrid));
      LaunchKernel(dim3(column_blocks, row_blocks, batches), kBroadcastColsPerBlock, device.unwrap())(
          residual_gate_add_broadcast_kernel<T, kVec, kHasPeer>,
          out_ptr,
          residual_ptr,
          update_ptr,
          peer_ptr,
          gate_ptr,
          rows,
          row_vectors);
      return;
    }

    const auto blocks =
        static_cast<uint32_t>(std::min<int64_t>(div_ceil(numel, static_cast<int64_t>(kBlockSize)), kMaxGrid));
    if (gate_mode == 3) {
      LaunchKernel(blocks, kBlockSize, device.unwrap())(
          residual_gate_add_scalar_kernel<T, GateMode::kBatchedRow, kHasPeer>,
          out_ptr,
          residual_ptr,
          update_ptr,
          peer_ptr,
          gate_ptr,
          numel,
          hidden_size,
          numel / batches);
    } else if (gate_mode == 2) {
      LaunchKernel(blocks, kBlockSize, device.unwrap())(
          residual_gate_add_scalar_kernel<T, GateMode::kPerToken, kHasPeer>,
          out_ptr,
          residual_ptr,
          update_ptr,
          peer_ptr,
          gate_ptr,
          numel,
          hidden_size,
          numel / batches);
    } else if (gate_mode == 1) {
      LaunchKernel(blocks, kBlockSize, device.unwrap())(
          residual_gate_add_scalar_kernel<T, GateMode::kBroadcastRow, kHasPeer>,
          out_ptr,
          residual_ptr,
          update_ptr,
          peer_ptr,
          gate_ptr,
          numel,
          hidden_size,
          numel / batches);
    } else {
      LaunchKernel(blocks, kBlockSize, device.unwrap())(
          residual_gate_add_scalar_kernel<T, GateMode::kFull, kHasPeer>,
          out_ptr,
          residual_ptr,
          update_ptr,
          peer_ptr,
          gate_ptr,
          numel,
          hidden_size,
          numel / batches);
    }
  }
};

namespace {

constexpr uint32_t kTp4MaxBlocks = 256u;
constexpr uint32_t kTp4DefaultBlocks = 96u;
constexpr uint32_t kTp4BlockSize = 1024u;
constexpr int64_t kTp4ChunkBytes = 64LL * 1024LL * 1024LL;

struct alignas(128) Tp4Semaphore {
  uint32_t bar1_rel;
  uint32_t bar2_rel;
  uint32_t pad[30];
};
static_assert(sizeof(Tp4Semaphore) == 128);

struct Tp4GateParams {
  void* out;
  const void* residual;
  const void* p[4];
  void* r[4];
  Tp4Semaphore* s[4];
  const void* gate;
  uint32_t num_vecs;
  uint32_t chunk_vecs;
  uint32_t row_vecs;
  uint32_t batch_vecs;
  uint32_t rank;
};

__device__ __forceinline__ void tp4_barrier_rel_acq(Tp4Semaphore* const* s, uint32_t rank, uint32_t bid, int phase) {
  const uint32_t tx = threadIdx.x;
  if (tx < 4u) {
    uint32_t* ptr = (phase == 1) ? &s[tx][bid].bar1_rel : &s[tx][bid].bar2_rel;
    device::ptx::red_add_release_sys(ptr, 1u);
    if (tx == rank) {
      if (static_cast<int32_t>(device::ptx::atomic_add_acquire_sys(ptr, static_cast<uint32_t>(-4)) - 4u) < 0) {
        while (static_cast<int32_t>(device::ptx::load_acquire_sys(ptr)) < 0) {
        }
      }
    }
  }
}

template <typename T, std::size_t kVec>
__device__ __forceinline__ void
tp4_ld_vec(device::AlignedVector<T, kVec>& v, const device::AlignedVector<T, kVec>* base, uint32_t idx) {
  static_assert(sizeof(T) * kVec == 16 || sizeof(T) * kVec == 32);
  const uint32_t* ptr = reinterpret_cast<const uint32_t*>(base + idx);
  uint32_t* d = reinterpret_cast<uint32_t*>(v.data());
  if constexpr (sizeof(T) * kVec == 32) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
                 : "l"(ptr));
#else
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "l"(ptr));
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
                 : "l"(ptr + 4));
#endif
  } else {
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "l"(ptr));
  }
}

template <typename T, std::size_t kVec>
__device__ __forceinline__ void
tp4_st_vec(const device::AlignedVector<T, kVec>& v, device::AlignedVector<T, kVec>* base, uint32_t idx) {
  static_assert(sizeof(T) * kVec == 16 || sizeof(T) * kVec == 32);
  uint32_t* ptr = reinterpret_cast<uint32_t*>(base + idx);
  const uint32_t* s = reinterpret_cast<const uint32_t*>(v.data());
  if constexpr (sizeof(T) * kVec == 32) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(ptr), "r"(s[0]), "r"(s[1]), "r"(s[2]), "r"(s[3]), "r"(s[4]), "r"(s[5]), "r"(s[6]), "r"(s[7])
                 : "memory");
#else
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "r"(s[0]), "r"(s[1]), "r"(s[2]), "r"(s[3])
                 : "memory");
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr + 4), "r"(s[4]), "r"(s[5]), "r"(s[6]), "r"(s[7])
                 : "memory");
#endif
  } else {
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "r"(s[0]), "r"(s[1]), "r"(s[2]), "r"(s[3])
                 : "memory");
  }
}

template <typename T, std::size_t kVec>
__device__ __forceinline__ device::AlignedVector<T, kVec>
tp4_reduce4_canonical(const device::AlignedVector<T, kVec> (&vecs)[4]) {
  device::AlignedVector<T, kVec> out;
#pragma unroll
  for (std::size_t i = 0; i < kVec; ++i) {
    const float sum = static_cast<float>(vecs[0][i]) + static_cast<float>(vecs[1][i]) + static_cast<float>(vecs[2][i]) +
                      static_cast<float>(vecs[3][i]);
    out[i] = static_cast<T>(sum);
  }
  return out;
}

template <typename T, std::size_t kVec, GateMode kGateMode>
__device__ __forceinline__ void tp4_apply_gate_store(
    device::AlignedVector<T, kVec>* out_ptr,
    const device::AlignedVector<T, kVec>* res_ptr,
    const T* gate_scalar,
    const device::AlignedVector<T, kVec>* gate_vec_base,
    const device::AlignedVector<T, kVec>& red,
    uint32_t local_idx,
    uint32_t global_vec_idx,
    uint32_t row_vecs,
    uint32_t batch_vecs,
    bool pow2_row,
    uint32_t row_mask) {
  using Vec = device::AlignedVector<T, kVec>;
  Vec res_v;
  tp4_ld_vec(res_v, res_ptr, local_idx);
  Vec out_v;
  if constexpr (kGateMode == GateMode::kPerToken) {
    const uint32_t row = pow2_row ? (global_vec_idx >> (__ffs(row_vecs) - 1)) : (global_vec_idx / row_vecs);
    const float g = static_cast<float>(gate_scalar[row]);
#pragma unroll
    for (std::size_t i = 0; i < kVec; ++i) {
      const T gated = static_cast<T>(static_cast<float>(red[i]) * g);
      out_v[i] = static_cast<T>(static_cast<float>(res_v[i]) + static_cast<float>(gated));
    }
  } else {
    Vec gate_v;
    if constexpr (kGateMode == GateMode::kBroadcastRow) {
      const uint32_t col = pow2_row ? (global_vec_idx & row_mask) : (global_vec_idx % row_vecs);
      tp4_ld_vec(gate_v, gate_vec_base, col);
    } else if constexpr (kGateMode == GateMode::kFull) {
      tp4_ld_vec(gate_v, gate_vec_base, global_vec_idx);
    } else {
      const uint32_t batch = global_vec_idx / batch_vecs;
      const uint32_t col = pow2_row ? (global_vec_idx & row_mask) : (global_vec_idx % row_vecs);
      tp4_ld_vec(gate_v, gate_vec_base, batch * row_vecs + col);
    }
#pragma unroll
    for (std::size_t i = 0; i < kVec; ++i) {
      const T gated = static_cast<T>(static_cast<float>(red[i]) * static_cast<float>(gate_v[i]));
      out_v[i] = static_cast<T>(static_cast<float>(res_v[i]) + static_cast<float>(gated));
    }
  }
  tp4_st_vec(out_v, out_ptr, local_idx);
}

template <typename T, std::size_t kVec, GateMode kGateMode, bool kUsePDL>
__global__ __launch_bounds__(kTp4BlockSize, 1) void residual_gate_add_tp4_2stage_kernel(
    const __grid_constant__ Tp4GateParams params) {
  using Vec = device::AlignedVector<T, kVec>;
  const uint32_t rank = params.rank;
  const uint32_t num_vecs = params.num_vecs;
  const uint32_t chunk_vecs = params.chunk_vecs;
  const uint32_t row_vecs = params.row_vecs;
  const uint32_t batch_vecs = params.batch_vecs;
  const bool pow2_row = (row_vecs & (row_vecs - 1u)) == 0u;
  const uint32_t row_mask = row_vecs - 1u;
  const uint32_t num_threads = gridDim.x * blockDim.x;
  const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  const T* const gate_scalar = reinterpret_cast<const T*>(params.gate);
  const Vec* const gate_vec_base = reinterpret_cast<const Vec*>(params.gate);
  const Vec* const my_inbox = reinterpret_cast<const Vec*>(params.r[rank]);
  const uint32_t p1 = (rank + 1u) & 3u;
  const uint32_t p2 = (rank + 2u) & 3u;
  const uint32_t p3 = (rank + 3u) & 3u;

  device::PDLWaitPrimary<kUsePDL>();

  for (uint32_t chunk_start = 0; chunk_start < num_vecs; chunk_start += chunk_vecs) {
    const uint32_t cur_vecs = min(chunk_vecs, num_vecs - chunk_start);
    const uint32_t avg = cur_vecs / 4u;
    const uint32_t rem = cur_vecs % 4u;

    // Barrier 1: wait for GEMMs (chunk 0) or prior chunk Stage 2 reads (chunk > 0).
    if (chunk_start > 0u) __syncthreads();
    tp4_barrier_rel_acq(params.s, rank, blockIdx.x, 1);
    __syncthreads();

    const uint32_t my_len = avg + (rank < rem ? 1u : 0u);
    const uint32_t my_off_c = rank * avg + (rank < rem ? rank : rem);
    const uint32_t my_off_g = chunk_start + my_off_c;

    const Vec* const lp0 = reinterpret_cast<const Vec*>(params.p[0]) + my_off_g;
    const Vec* const lp1 = reinterpret_cast<const Vec*>(params.p[1]) + my_off_g;
    const Vec* const lp2 = reinterpret_cast<const Vec*>(params.p[2]) + my_off_g;
    const Vec* const lp3 = reinterpret_cast<const Vec*>(params.p[3]) + my_off_g;
    Vec* const dst1 = reinterpret_cast<Vec*>(params.r[p1]) + my_off_c;
    Vec* const dst2 = reinterpret_cast<Vec*>(params.r[p2]) + my_off_c;
    Vec* const dst3 = reinterpret_cast<Vec*>(params.r[p3]) + my_off_c;
    const Vec* const my_res = reinterpret_cast<const Vec*>(params.residual) + my_off_g;
    Vec* const my_out = reinterpret_cast<Vec*>(params.out) + my_off_g;

    for (uint32_t j = global_tid; j < my_len; j += num_threads) {
      Vec vecs[4];
      tp4_ld_vec(vecs[0], lp0, j);
      tp4_ld_vec(vecs[1], lp1, j);
      tp4_ld_vec(vecs[2], lp2, j);
      tp4_ld_vec(vecs[3], lp3, j);
      const Vec red = tp4_reduce4_canonical(vecs);
      // Posted NVLink writes overlap full-duplex with remote pulls above.
      tp4_st_vec(red, dst1, j);
      tp4_st_vec(red, dst2, j);
      tp4_st_vec(red, dst3, j);
      tp4_apply_gate_store<T, kVec, kGateMode>(
          my_out, my_res, gate_scalar, gate_vec_base, red, j, my_off_g + j, row_vecs, batch_vecs, pow2_row, row_mask);
    }

    // Barrier 2: publish posted shard writes into peers' L2 inboxes and ensure
    // all peers finished reading P[rank] for this chunk.
    __syncthreads();
    tp4_barrier_rel_acq(params.s, rank, blockIdx.x, 2);
    __syncthreads();

#pragma unroll
    for (uint32_t step = 1u; step < 4u; ++step) {
      const uint32_t peer = (rank + step) & 3u;
      const uint32_t p_len = avg + (peer < rem ? 1u : 0u);
      const uint32_t p_off_c = peer * avg + (peer < rem ? peer : rem);
      const uint32_t p_off_g = chunk_start + p_off_c;
      const Vec* const src_l2 = my_inbox + p_off_c;
      const Vec* const p_res = reinterpret_cast<const Vec*>(params.residual) + p_off_g;
      Vec* const p_out = reinterpret_cast<Vec*>(params.out) + p_off_g;
      for (uint32_t j = global_tid; j < p_len; j += num_threads) {
        Vec red;
        tp4_ld_vec(red, src_l2, j);
        tp4_apply_gate_store<T, kVec, kGateMode>(
            p_out, p_res, gate_scalar, gate_vec_base, red, j, p_off_g + j, row_vecs, batch_vecs, pow2_row, row_mask);
      }
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

inline uint32_t tp4_choose_blocks(int device_id) {
  static const uint32_t kSmCount = [device_id]() {
    int sm = 0;
    host::RuntimeCheck(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device_id) == cudaSuccess);
    return static_cast<uint32_t>(sm);
  }();
  return std::min<uint32_t>({kSmCount, kTp4DefaultBlocks, kTp4MaxBlocks});
}

template <typename T, std::size_t kVec, bool kUsePDL>
void launch_tp4_2stage(
    const Tp4GateParams& params, int64_t gate_mode, uint32_t blocks, uint32_t threads, DLDevice dev) {
  const auto kernel =
      gate_mode == 1
          ? residual_gate_add_tp4_2stage_kernel<T, kVec, GateMode::kBroadcastRow, kUsePDL>
          : (gate_mode == 0
                 ? residual_gate_add_tp4_2stage_kernel<T, kVec, GateMode::kFull, kUsePDL>
                 : (gate_mode == 3 ? residual_gate_add_tp4_2stage_kernel<T, kVec, GateMode::kBatchedRow, kUsePDL>
                                   : residual_gate_add_tp4_2stage_kernel<T, kVec, GateMode::kPerToken, kUsePDL>));
  host::LaunchKernel(blocks, threads, dev).enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace

template <typename T>
struct ResidualGateAddTP4Kernel {
  static_assert(std::is_same_v<T, fp16_t> || std::is_same_v<T, bf16_t>);

  static void
  run(tvm::ffi::TensorView out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView p0,
      tvm::ffi::TensorView p1,
      tvm::ffi::TensorView p2,
      tvm::ffi::TensorView p3,
      tvm::ffi::TensorView r0,
      tvm::ffi::TensorView r1,
      tvm::ffi::TensorView r2,
      tvm::ffi::TensorView r3,
      tvm::ffi::TensorView s0,
      tvm::ffi::TensorView s1,
      tvm::ffi::TensorView s2,
      tvm::ffi::TensorView s3,
      tvm::ffi::TensorView gate,
      int64_t hidden_size,
      int64_t gate_mode,
      int64_t rank) {
    using namespace host;

    auto N = SymbolicSize{"numel"};
    auto R = SymbolicSize{"reduced_numel"};
    auto S = SymbolicSize{"sem_numel"};
    auto G = SymbolicSize{"gate_numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N})
        .with_dtype<T>()
        .with_device(device)
        .verify(out)
        .verify(residual)
        .verify(p0)
        .verify(p1)
        .verify(p2)
        .verify(p3);
    TensorMatcher({R}).with_dtype<T>().with_device(device).verify(r0).verify(r1).verify(r2).verify(r3);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device).verify(s0).verify(s1).verify(s2).verify(s3);
    TensorMatcher({G}).with_dtype<T>().with_device(device).verify(gate);

    const int64_t numel = N.unwrap();
    CHECK_HOST(rank >= 0 && rank < 4) << "invalid TP4 rank";
    CHECK_HOST(hidden_size > 0 && numel % hidden_size == 0) << "hidden size must divide numel";
    CHECK_HOST(gate_mode >= 0 && gate_mode <= 3) << "invalid gate mode";
    const int64_t rows = numel / hidden_size;
    int64_t batches = 1;
    if (gate_mode == 3) {
      CHECK_HOST(G.unwrap() > hidden_size && G.unwrap() % hidden_size == 0) << "invalid batched gate size";
      batches = G.unwrap() / hidden_size;
      CHECK_HOST(rows % batches == 0) << "invalid batched gate layout";
    } else {
      const int64_t expected_gate = gate_mode == 0 ? numel : (gate_mode == 1 ? hidden_size : rows);
      CHECK_HOST(G.unwrap() == expected_gate) << "gate size does not match its mode";
    }
    if (numel == 0) {
      return;
    }

    constexpr std::size_t kVec16 = 16 / sizeof(T);
    constexpr std::size_t kVec32 = 32 / sizeof(T);
    const auto dev = device.unwrap();
    const uint32_t blocks = tp4_choose_blocks(dev.device_id);
    CHECK_HOST(S.unwrap() >= static_cast<int64_t>(blocks) * 32) << "semaphore buffer too small";

    auto ptr_aligned = [](const void* ptr, uintptr_t align) { return reinterpret_cast<uintptr_t>(ptr) % align == 0; };
    const bool aligned16 = hidden_size % kVec16 == 0 && ptr_aligned(out.data_ptr(), 16) &&
                           ptr_aligned(residual.data_ptr(), 16) && ptr_aligned(p0.data_ptr(), 16) &&
                           ptr_aligned(p1.data_ptr(), 16) && ptr_aligned(p2.data_ptr(), 16) &&
                           ptr_aligned(p3.data_ptr(), 16) && ptr_aligned(r0.data_ptr(), 16) &&
                           ptr_aligned(r1.data_ptr(), 16) && ptr_aligned(r2.data_ptr(), 16) &&
                           ptr_aligned(r3.data_ptr(), 16) && (gate_mode == 2 || ptr_aligned(gate.data_ptr(), 16));
    CHECK_HOST(aligned16) << "TP4 fused residual_gate_add requires 16-byte aligned tensors and hidden_size % 8 == 0";

    const int64_t chunk_elems =
        std::min<int64_t>(numel, std::min<int64_t>(R.unwrap(), kTp4ChunkBytes / static_cast<int64_t>(sizeof(T))));
    CHECK_HOST(chunk_elems >= static_cast<int64_t>(kVec16)) << "chunk inbox too small";

    const bool use32 =
#if SGL_ARCH_BLACKWELL_OR_GREATER
        hidden_size % kVec32 == 0 && chunk_elems >= static_cast<int64_t>(kVec32) && ptr_aligned(out.data_ptr(), 32) &&
        ptr_aligned(residual.data_ptr(), 32) && ptr_aligned(p0.data_ptr(), 32) && ptr_aligned(p1.data_ptr(), 32) &&
        ptr_aligned(p2.data_ptr(), 32) && ptr_aligned(p3.data_ptr(), 32) && ptr_aligned(r0.data_ptr(), 32) &&
        ptr_aligned(r1.data_ptr(), 32) && ptr_aligned(r2.data_ptr(), 32) && ptr_aligned(r3.data_ptr(), 32) &&
        (gate_mode == 2 || ptr_aligned(gate.data_ptr(), 32));
#else
        false;
#endif

    constexpr bool kUsePDL = SGL_ARCH_HOPPER_OR_GREATER;
    Tp4GateParams params{};
    params.out = out.data_ptr();
    params.residual = residual.data_ptr();
    params.p[0] = p0.data_ptr();
    params.p[1] = p1.data_ptr();
    params.p[2] = p2.data_ptr();
    params.p[3] = p3.data_ptr();
    params.r[0] = r0.data_ptr();
    params.r[1] = r1.data_ptr();
    params.r[2] = r2.data_ptr();
    params.r[3] = r3.data_ptr();
    params.s[0] = static_cast<Tp4Semaphore*>(s0.data_ptr());
    params.s[1] = static_cast<Tp4Semaphore*>(s1.data_ptr());
    params.s[2] = static_cast<Tp4Semaphore*>(s2.data_ptr());
    params.s[3] = static_cast<Tp4Semaphore*>(s3.data_ptr());
    params.gate = gate.data_ptr();
    params.rank = static_cast<uint32_t>(rank);

    if (use32) {
      CHECK_HOST(numel / static_cast<int64_t>(kVec32) <= static_cast<int64_t>(UINT32_MAX));
      params.num_vecs = static_cast<uint32_t>(numel / static_cast<int64_t>(kVec32));
      params.chunk_vecs = static_cast<uint32_t>(chunk_elems / static_cast<int64_t>(kVec32));
      params.row_vecs = static_cast<uint32_t>(hidden_size / static_cast<int64_t>(kVec32));
      params.batch_vecs = static_cast<uint32_t>((numel / batches) / static_cast<int64_t>(kVec32));
      launch_tp4_2stage<T, kVec32, kUsePDL>(params, gate_mode, blocks, kTp4BlockSize, dev);
    } else {
      CHECK_HOST(numel / static_cast<int64_t>(kVec16) <= static_cast<int64_t>(UINT32_MAX));
      params.num_vecs = static_cast<uint32_t>(numel / static_cast<int64_t>(kVec16));
      params.chunk_vecs = static_cast<uint32_t>(chunk_elems / static_cast<int64_t>(kVec16));
      params.row_vecs = static_cast<uint32_t>(hidden_size / static_cast<int64_t>(kVec16));
      params.batch_vecs = static_cast<uint32_t>((numel / batches) / static_cast<int64_t>(kVec16));
      launch_tp4_2stage<T, kVec16, kUsePDL>(params, gate_mode, blocks, kTp4BlockSize, dev);
    }
  }
};

}  // namespace residual_gate_add

}  // namespace sglang
