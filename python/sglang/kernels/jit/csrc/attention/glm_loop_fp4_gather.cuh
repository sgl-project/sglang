#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <limits>
#include <type_traits>

namespace sglang {
namespace device::glm_fp4 {

constexpr unsigned kFullWarp = 0xffffffffu;

__device__ __forceinline__ int depth_above(int rank, int cutoff) {
  return min(12, max(0, (rank - cutoff + 1) >> 1));
}

__device__ __forceinline__ int interval_rank(int code, int exponent) {
  // log-width ranks for the eight E2M1 intervals: -4, -2, -2, -2, -1, 0, 1, 0.
  return 2 * exponent + int((0x45432220u >> (4 * (code & 7))) & 15) - 4;
}

__device__ __forceinline__ float restore(int code, int depth, unsigned index, float scale) {
  // Interval lower bounds and widths in quarter units, packed by magnitude.
  const int mag = code & 7;
  const int lower = (0x140e0a0705030100ull >> (8 * mag)) & 255;
  const int span = (0x46432221u >> (4 * mag)) & 15;
  const float fraction = (index + 0.5f) * __int_as_float((127 - depth) << 23);
  const float value = 0.25f * (lower + span * fraction) * scale;
  return code & 8 ? -value : value;
}

// One warp decodes a 64-channel tile. Each lane owns a pair of adjacent
// channels, so both refinement fields fit in the same unaligned 32-bit window.
__device__ __forceinline__ __nv_bfloat162 decode_pair(const uint32_t* words, int tile, int lane) {
  const auto* bytes = reinterpret_cast<const uint8_t*>(words);
  const int tag = bytes[383], mode = tag >> 6;
  const int exp_bits = mode == 3 ? 8 : mode + 1;
  const int exp_base = mode == 3 ? 0 : 95 + (tag & 63);
  const int bit = (4 * tile + lane / 8) * exp_bits;
  const int field = bytes[256 + bit / 8] | (bytes[257 + bit / 8] << 8);
  const int exponent = exp_base + ((field >> (bit % 8)) & ((1 << exp_bits) - 1));
  const int codes = bytes[tile * 32 + lane];
  const int a = interval_rank(codes, exponent), b = interval_rank(codes >> 4, exponent);
  const int budget = 127 - 4 * exp_bits;
  int cutoff = __reduce_max_sync(kFullWarp, max(a, b)) - 32;
#pragma unroll
  for (int step = 16; step; step >>= 1) {
    const int trial = cutoff + step;
    if (__reduce_add_sync(kFullWarp, depth_above(a, trial - 1) + depth_above(b, trial - 1)) >= budget) cutoff = trial;
  }
  int da = depth_above(a, cutoff), db = depth_above(b, cutoff);
  const int remaining = budget - __reduce_add_sync(kFullWarp, da + db);
  const bool tie_a = da < 12 && a - 2 * da == cutoff, tie_b = db < 12 && b - 2 * db == cutoff;
  const unsigned before = (1u << lane) - 1;
  const int prior = __popc(__ballot_sync(kFullWarp, tie_a) & before) + __popc(__ballot_sync(kFullWarp, tie_b) & before);
  da += tie_a && prior < remaining;
  db += tie_b && prior + int(tie_a) < remaining;

  int end = da + db;
#pragma unroll
  for (int delta = 1; delta <= 16; delta <<= 1) {
    const int prev = __shfl_up_sync(kFullWarp, end, delta);
    if (lane >= delta) end += prev;
  }
  const int start = (256 + 4 * exp_bits) * 8 + tile * budget + end - da - db;
  const unsigned payload = __funnelshift_r(words[start / 32], words[start / 32 + 1], start % 32);
  const unsigned nonempty = __ballot_sync(kFullWarp, (codes & 0x77) != 0);
  const float scale = (nonempty & (255u << (lane & 24))) ? __int_as_float(exponent << 23) : 0.0f;
  return __floats2bfloat162_rn(
      restore(codes, da, payload & ((1u << da) - 1), scale),
      restore(codes >> 4, db, (payload >> da) & ((1u << db) - 1), scale));
}

template <int Rows, int Warps, bool Unique = true, typename Index = int>
__global__ void gather(
    const uint32_t* cache,
    const Index* slots,
    const int* owners,
    int* indices,
    __nv_bfloat16* output,
    int count,
    int width,
    int64_t stride,
    int capacity) {
  __shared__ int source[Rows];
  __shared__ __align__(16) uint32_t packed[Rows][132];
  const int thread = threadIdx.x, lane = thread % 32;
  const int first = blockIdx.x * Rows;
  if constexpr (Unique) {
    if (thread < Rows) {
      const int pos = first + thread;
      const int slot = pos < count ? slots[(pos / width) * stride + pos % width] : -1;
      const int owner = slot > 0 && slot < capacity ? owners[slot] : 0;
      if (pos < count) indices[pos] = slot == -1 ? -1 : owner;
      source[thread] = owner == pos + 1 ? slot : 0;
    }
    if (first == 0) {
      for (int col = thread; col < 576; col += 32 * Warps)
        output[col] = __float2bfloat16(0.0f);
    }
    __syncthreads();
  }
  // A warp copies a 512-byte row in one coalesced 16-byte load per lane.
  for (int i = thread; i < 32 * Rows; i += 32 * Warps) {
    const int row = i / 32;
    auto* dest = reinterpret_cast<uint4*>(packed[row]) + i % 32;
    if constexpr (Unique) {
      if (source[row]) *dest = reinterpret_cast<const uint4*>(cache)[int64_t(source[row]) * 32 + i % 32];
    } else {
      const int64_t slot = first + row < count ? slots[int64_t(first + row) * stride] : 0;
      *dest = slot > 0 && slot < capacity ? reinterpret_cast<const uint4*>(cache)[slot * 32 + i % 32] : uint4{};
    }
  }
  __syncthreads();
  for (int i = thread / 32; i < 8 * Rows; i += Warps) {
    const int row = i / 8, tile = i % 8;
    if constexpr (Unique) {
      if (!source[row]) continue;
    } else if (first + row >= count)
      continue;
    auto* dest = output + int64_t(first + row + int(Unique)) * 576;
    if (tile == 0) reinterpret_cast<uint32_t*>(dest + 512)[lane] = packed[row][96 + lane];
    reinterpret_cast<__nv_bfloat162*>(dest)[tile * 32 + lane] = decode_pair(packed[row], tile, lane);
  }
}
}  // namespace device::glm_fp4

inline void gather_glm_fp4_rows(
    tvm::ffi::TensorView cache,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView owners,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView output) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto capacity = SymbolicSize{"capacity"}, queries = SymbolicSize{"queries"}, keys = SymbolicSize{"keys"};
  TensorMatcher({capacity, 1, 512}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(cache);
  TensorMatcher({capacity}).with_dtype<int32_t>().with_device(device).verify(owners);
  TensorMatcher({queries, keys}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(slots);
  TensorMatcher({queries, keys}).with_dtype<int32_t>().with_device(device).verify(indices);
  const int64_t n = queries.unwrap() * keys.unwrap();
  TensorMatcher({n + 1, 1, 576}).with_dtype<bf16_t>().with_device(device).verify(output);
  RuntimeCheck(n > 0 && n < std::numeric_limits<int>::max() && capacity.unwrap() <= std::numeric_limits<int>::max());
  const bool large = n >= 32768;
  auto kernel = large ? device::glm_fp4::gather<8, 8> : device::glm_fp4::gather<2, 4>;
  LaunchKernel(div_ceil(n, large ? 8L : 2L), large ? 256 : 128, device.unwrap())(
      kernel,
      static_cast<const uint32_t*>(cache.data_ptr()),
      static_cast<const int*>(slots.data_ptr()),
      static_cast<const int*>(owners.data_ptr()),
      static_cast<int*>(indices.data_ptr()),
      static_cast<__nv_bfloat16*>(output.data_ptr()),
      int(n),
      int(keys.unwrap()),
      slots.stride(0),
      int(capacity.unwrap()));
}

inline void gather_glm_fp4_slots(tvm::ffi::TensorView cache, tvm::ffi::TensorView slots, tvm::ffi::TensorView output) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto capacity = SymbolicSize{"capacity"}, n = SymbolicSize{"n"};
  TensorMatcher({capacity, 1, 512}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(cache);
  TensorMatcher({n}).with_strides({-1}).with_dtype<int32_t, int64_t>().with_device(device).verify(slots);
  TensorMatcher({n, 1, 576}).with_dtype<bf16_t>().with_device(device).verify(output);
  RuntimeCheck(
      n.unwrap() > 0 && n.unwrap() < std::numeric_limits<int>::max() &&
      capacity.unwrap() <= std::numeric_limits<int>::max());
  auto launch = [&](auto* ids) {
    using Index = std::remove_const_t<std::remove_pointer_t<decltype(ids)>>;
    LaunchKernel(div_ceil(n.unwrap(), 8), 256, device.unwrap())(
        device::glm_fp4::gather<8, 8, false, Index>,
        static_cast<const uint32_t*>(cache.data_ptr()),
        ids,
        static_cast<const int*>(nullptr),
        static_cast<int*>(nullptr),
        static_cast<__nv_bfloat16*>(output.data_ptr()),
        int(n.unwrap()),
        1,
        slots.stride(0),
        int(capacity.unwrap()));
  };
  if (slots.dtype().bits == 32)
    launch(static_cast<const int32_t*>(slots.data_ptr()));
  else
    launch(static_cast<const int64_t*>(slots.data_ptr()));
}
}  // namespace sglang
