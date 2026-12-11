// Union of G adjacent tokens' DSA top-k rows with a per-row ownership mask, for the union path of
// triton_sparse_mla_prefill.py. One CTA per group builds an open-addressing table in shared memory
// (row in bits 0..25, owner token i in bit 26 + i), then compacts it and stages the output through
// the same shared memory so the global stores are coalesced.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cub/block/block_scan.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace dsa_union {

inline constexpr int32_t kOwnerShift = 26;
inline constexpr int32_t kRowMask = (1 << kOwnerShift) - 1;
inline constexpr int32_t kEmpty = -1;

struct Params {
  const int32_t* __restrict__ indices;
  int64_t index_stride;
  int32_t topk;
  int64_t out_stride;
  int32_t* __restrict__ uidx;
  int32_t* __restrict__ ubits;
  int32_t* __restrict__ ulen;
};

/**
 * \brief One CTA per group of `kGroup` tokens: write the distinct rows the group selected and, per row,
 *        a bitmask of the tokens that selected it.
 *
 * The table holds at least 2 * kGroup * topk slots, so its load factor stays at or below 0.5 and its
 * halves can hold the staged rows and masks. Rows must be unique within a token and below 2^26. The
 * output order is not significant.
 */
template <int32_t kGroup, int32_t kThreads, int32_t kLogTable>
__global__ void __launch_bounds__(kThreads) union_dedup_kernel(const __grid_constant__ Params params) {
  constexpr int32_t kTable = 1 << kLogTable;
  constexpr int32_t kHalf = kTable / 2;
  constexpr int32_t kPerThread = kTable / kThreads;
  static_assert(kPerThread * kThreads == kTable, "threads must divide the table");
  static_assert(kPerThread <= 64, "each thread holds its slots in registers; bound the register use");
  static_assert(kOwnerShift + kGroup <= 31, "owner bits must stay below the sign bit");
  using Scan = cub::BlockScan<int32_t, kThreads>;
  extern __shared__ int32_t table[];
  __shared__ typename Scan::TempStorage scan_tmp;

  const int32_t tx = threadIdx.x;
  const int64_t group = blockIdx.x;
#pragma unroll
  for (int32_t j = 0; j < kPerThread; ++j)
    table[j * kThreads + tx] = kEmpty;
  __syncthreads();

  const int32_t* rows = params.indices + group * kGroup * params.index_stride;
#pragma unroll
  for (int32_t tok = 0; tok < kGroup; ++tok) {
    const int32_t owner = 1 << (kOwnerShift + tok);
    for (int32_t c = tx; c < params.topk; c += kThreads) {
      const int32_t row = rows[tok * params.index_stride + c];
      if (row < 0) continue;
      if (row > kRowMask) __trap();  // the row bits would collide with the owner bits
      // Knuth multiplicative hash with linear probing, as in flashmla_token_pack.cuh.
      uint32_t h = (static_cast<uint32_t>(row) * 2654435761u) & (kTable - 1);
      while (true) {
        const int32_t prev = atomicCAS(&table[h], kEmpty, row | owner);
        if (prev == kEmpty) break;
        if ((prev & kRowMask) == row) {
          atomicOr(&table[h], owner);
          break;
        }
        h = (h + 1) & (kTable - 1);
      }
    }
  }
  __syncthreads();

  int32_t slots[kPerThread], count = 0;
#pragma unroll
  for (int32_t j = 0; j < kPerThread; ++j) {
    // Strided: consecutive lanes read consecutive banks.
    slots[j] = table[j * kThreads + tx];
    count += slots[j] != kEmpty;
  }
  int32_t offset, total;
  Scan(scan_tmp).ExclusiveSum(count, offset, total);
  __syncthreads();  // every slot is in registers before the table becomes the staging buffer
#pragma unroll
  for (int32_t j = 0; j < kPerThread; ++j) {
    if (slots[j] != kEmpty) {
      table[offset] = slots[j] & kRowMask;
      table[kHalf + offset] = static_cast<int32_t>(static_cast<uint32_t>(slots[j]) >> kOwnerShift);
      ++offset;
    }
  }
  __syncthreads();
  int32_t* uidx = params.uidx + group * params.out_stride;
  int32_t* ubits = params.ubits + group * params.out_stride;
  for (int32_t i = tx; i < total; i += kThreads) {
    uidx[i] = table[i];
    ubits[i] = table[kHalf + i];
  }
  if (tx == 0) params.ulen[group] = total;
}

}  // namespace dsa_union

/**
 * \brief Per-group union of adjacent tokens' top-k rows with ownership masks.
 *
 * \tparam kGroup    Tokens per group
 * \tparam kThreads  Threads per CTA; divides the table size
 * \tparam kLogTable log2 of the shared-memory table size, at least log2(2 * kGroup * topk)
 * \param indices    [>= groups * kGroup, topk] int32 top-k rows, -1 marks an empty slot, inner stride 1
 * \param uidx       [groups, kGroup * topk] int32 output: the group's distinct rows in [0, ulen[g])
 * \param ubits      [groups, kGroup * topk] int32 output: bit i set when token i selected uidx's row
 * \param ulen       [groups] int32 output: the number of distinct rows of each group
 */
template <int32_t kGroup, int32_t kThreads, int32_t kLogTable>
void dsa_union_dedup(
    const tvm::ffi::TensorView indices,
    const tvm::ffi::TensorView uidx,
    const tvm::ffi::TensorView ubits,
    const tvm::ffi::TensorView ulen) {
  using namespace host;
  using namespace dsa_union;

  auto R = SymbolicSize{"index_rows"};
  auto K = SymbolicSize{"topk"};
  auto SI = SymbolicSize{"index_row_stride"};
  auto G = SymbolicSize{"groups"};
  auto W = SymbolicSize{"width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({R, K}).with_strides({SI, 1}).with_dtype<int32_t>().with_device(device).verify(indices);
  TensorMatcher({G, W}).with_dtype<int32_t>().with_device(device).verify(uidx).verify(ubits);
  TensorMatcher({G}).with_dtype<int32_t>().with_device(device).verify(ulen);

  const int64_t topk = K.unwrap();
  const int64_t groups = G.unwrap();
  CHECK_HOST(R.unwrap() >= groups * kGroup) << "indices has " << R.unwrap() << " rows for " << groups << " groups";
  CHECK_HOST(W.unwrap() == kGroup * topk) << "output width " << W.unwrap() << " != group * topk";
  CHECK_HOST(2 * kGroup * topk <= (int64_t{1} << kLogTable)) << "table 2^" << kLogTable << " too small for " << topk;
  if (groups == 0) return;

  const auto params = Params{
      .indices = static_cast<const int32_t*>(indices.data_ptr()),
      .index_stride = SI.unwrap(),
      .topk = static_cast<int32_t>(topk),
      .out_stride = W.unwrap(),
      .uidx = static_cast<int32_t*>(uidx.data_ptr()),
      .ubits = static_cast<int32_t*>(ubits.data_ptr()),
      .ulen = static_cast<int32_t*>(ulen.data_ptr()),
  };
  constexpr auto kernel = union_dedup_kernel<kGroup, kThreads, kLogTable>;
  constexpr std::size_t kSmemBytes = (std::size_t{1} << kLogTable) * sizeof(int32_t);
  const DLDevice dl_device = device.unwrap();
  runtime::set_max_dynamic_smem_per_device<kernel>(dl_device, kSmemBytes);
  LaunchKernel(static_cast<uint32_t>(groups), kThreads, dl_device, kSmemBytes)(kernel, params);
}

}  // namespace sglang
