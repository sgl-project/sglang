// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
// The complete notice and contributor list are in kernels/ops/attention/flash_attn/cute/.

#include <cute/tensor.hpp>

#include "norm_gate.cuh"
namespace flash {
using namespace cute;
}
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/numeric_types.h>
#include <flashinfer/attention/hopper/named_barrier.cuh>
#include <flashinfer/attention/hopper/quantization/kernel_traits.cuh>
#include <flashinfer/attention/hopper/utils.cuh>

#include "../sparse_mla_q8kv8_prefill_sm90/dense_fp8_utils.h"
#include <cuda_runtime.h>

namespace sglang::paged_verify {
using namespace cute;
using Byte = cutlass::float_e4m3_t;
using Tensor = tvm::ffi::TensorView;
using Norm = sglang::NormGateKernel<bf16_t, 64, true>;

template <typename T>
inline T* data(Tensor tensor) {
  return static_cast<T*>(tensor.data_ptr());
}

using QLayout = decltype(tile_to_shape(GMMA::Layout_K_SW64_Atom<Byte>{}, Shape<_64, _64>{}));
using KLayout = decltype(tile_to_shape(GMMA::Layout_K_SW64_Atom<Byte>{}, Shape<_128, _64>{}));
struct Transpose : flashinfer::TranposeTraits_64x64<Shape<_64, _128, _64>, Byte, 1> {
  using DTypeKV = Byte;
  static constexpr int NUM_PRODUCER_THREADS = 128;
};
using VLayout = decltype(tile_to_shape(GMMA::Layout_K_SW64_Atom<Byte>{}, Shape<_64, _128>{}));
using QK = decltype(make_tiled_mma(GMMA::MMA_64x128x32_F32E4M3E4M3_RS_TN<>{}));
using PV = decltype(make_tiled_mma(GMMA::MMA_64x64x32_F32E4M3E4M3_RS_TN<>{}));

struct Params {
  const Byte *q, *k, *v;
  const int *table, *lengths, *schedule;
  float *partial, *lse;
  bf16_t* out;
  int batch, table_stride, window;
  float scale_log2;
};

using Barrier = cutlass::arch::ClusterBarrier;

enum Signal { KeyReady, RawReady, RawFree, ValueReady, KeyFree, ValueFree, SignalCount };

template <int Stages>
struct alignas(1024) Storage {
  uint8_t k[Stages][8192], raw_v[Stages][8192], v[Stages][8192];
  uint64_t signal[SignalCount][Stages];
};

template <int Threads, int Stages>
SGL_DEVICE void transpose_tile(Storage<Stages>& smem, int stage) {
  using Op = flashinfer::SmemTransposeFP8_64x64<Transpose>;
  auto raw = as_position_independent_swizzle_tensor(
      make_tensor(make_smem_ptr(((Byte*)(smem.raw_v[stage]))), Transpose::SmemLayoutVTransposeSrc{}));
  auto transposed = as_position_independent_swizzle_tensor(
      make_tensor(make_smem_ptr(((Byte*)(smem.v[stage]))), Transpose::SmemLayoutVtTransposeTgt{}));
  typename Op::TiledCopyLDSM load;
  typename Op::TiledCopySTSM store;
  CUTE_UNROLL
  for (int half = 0; half < 128 / Threads; ++half) {
    int lane = threadIdx.x % Threads + half * Threads;
    CUTE_UNROLL
    for (int t = 0; t < size<1>(raw); ++t) {
      auto src = load.get_slice(lane).partition_S(flatten(raw(_, t, 0, 0)));
      auto dst = store.get_slice(lane).partition_D(flatten(transposed(_, t, 0, 0)));
      auto frag = make_tensor<Byte>(shape(src));
      copy(load, src, frag);
      CUTE_UNROLL
      for (int k = 0; k < size(frag); k += 8) {
        auto pair = ((uint32_t*)(&frag(k)));
        uint32_t a = pair[0], b = pair[1];
        pair[0] = __byte_perm(a, b, 0x6420);
        pair[1] = __byte_perm(a, b, 0x7531);
      }
      copy(store, frag, dst);
    }
  }
}

struct Pages {
  int page[2];
};

template <int Threads, bool Checked>
SGL_DEVICE Pages table_pages(const Params& p, int begin, int length, int b) {
  Pages pages{};
  int id = threadIdx.x % Threads, first = (id % 4) * (Threads / 4) + id / 4;
  const int* table = p.table + b * p.table_stride;
  if constexpr (Threads == 64) {
    int row = begin + 2 * first;
    if ((!Checked || row + 1 < length) && (uintptr_t(table + row) & 7) == 0) {
      int2 pair = *((const int2*)(table + row));
      pages.page[0] = pair.x;
      pages.page[1] = pair.y;
      return pages;
    }
    if (!Checked || row < length) pages.page[0] = table[row];
    if (!Checked || row + 1 < length) pages.page[1] = table[row + 1];
  } else {
    int row = begin + first;
    if (!Checked || row < length) pages.page[0] = table[row];
  }
  return pages;
}

template <int Threads, bool Checked>
SGL_DEVICE void copy_cache(uint8_t* dst, const Byte* cache, const Pages& pages, int head, int valid) {
  auto shared = make_tensor(make_smem_ptr(((Byte*)(dst))), KLayout{});
  int id = threadIdx.x % Threads, d = (id % 4) * 16;
  CUTE_UNROLL
  for (int group = 0; group < 128 / Threads; ++group) {
    const int Span = Threads == 64 ? 32 : Threads / 4;
    int first_row = Threads == 64 ? 2 * (id / 4) + group : id / 4;
    auto first = ((uint4*)(&shared(first_row, d)));
    auto base = reinterpret_cast<uint64_t>(cache + int64_t(pages.page[group]) * 128 + head * 64);
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
      int row = first_row + j * Span;
      auto addr = __shfl_sync(0xffffffffu, base, j, 4);
      auto ptr = ((const uint4*)(addr + d));
      auto out = first + j * Span * 4;
      uint32_t address = cast_smem_ptr_to_uint(out);
      if constexpr (Checked)
        asm volatile(
            "cp.async.cg.shared.global.L2::64B [%0],[%1],16,%2;" ::"r"(address), "l"(ptr), "r"(row < valid ? 16 : 0));
      else
        asm volatile("cp.async.cg.shared.global.L2::64B [%0],[%1],16;" ::"r"(address), "l"(ptr));
    }
  }
}

template <int Threads, int Stages>
SGL_DEVICE void
produce(const Params& p, Storage<Stages>& smem, int low, int high, int start, int length, int b, int head) {
  const int count = high - low;
  if (count <= 0) return;
  const int last = start + (high - 1) * 128;
  Pages pages{};
  if (threadIdx.x < Threads) pages = table_pages<Threads, true>(p, last, length, b);
  auto issue = [&](int i, auto check) {
    int stage = i % Stages, phase = (i / Stages) & 1;
    Pages future{};
    if (i + 1 < count) future = table_pages<Threads, false>(p, last - (i + 1) * 128, length, b);
    int valid = length - last + i * 128;
    if (i >= Stages) Barrier::wait(&smem.signal[RawFree][stage], phase ^ 1);
    copy_cache<Threads, decltype(check)::value>(smem.raw_v[stage], p.v, pages, head, valid);
    cutlass::arch::cpasync_barrier_arrive_noinc(&smem.signal[RawReady][stage]);
    if (i >= Stages) Barrier::wait(&smem.signal[KeyFree][stage], phase ^ 1);
    copy_cache<Threads, decltype(check)::value>(smem.k[stage], p.k, pages, head, valid);
    cutlass::arch::cpasync_barrier_arrive_noinc(&smem.signal[KeyReady][stage]);
    pages = future;
  };
  auto transpose = [&](int i) {
    int stage = i % Stages, phase = (i / Stages) & 1;
    Barrier::wait(&smem.signal[RawReady][stage], phase);
    if (i >= Stages) Barrier::wait(&smem.signal[ValueFree][stage], phase ^ 1);
    transpose_tile<Threads>(smem, stage);
    Barrier::arrive(&smem.signal[RawFree][stage]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    Barrier::arrive(&smem.signal[ValueReady][stage]);
  };
  if constexpr (Threads == 128) {
    issue(0, cute::true_type{});
    for (int i = 1; i < count; ++i) {
      issue(i, cute::false_type{});
      transpose(i - 1);
    }
    transpose(count - 1);
  } else if (threadIdx.x < Threads) {
    issue(0, cute::true_type{});
    for (int i = 1; i < count; ++i)
      issue(i, cute::false_type{});
  } else {
    for (int i = 0; i < count; ++i)
      transpose(i);
  }
}

// Compute the verification attention tile.
template <bool TwoBlocks, int Stages = 3, int Threads = 64>
__global__ __launch_bounds__(
    Threads == 128 ? 512 : 256,
    Threads == 128 ? 1
    : TwoBlocks    ? 2
                   : 1) void paged_main(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char workspace[];
  auto& smem = reinterpret_cast<Storage<Stages>*>(workspace)[Threads == 128 ? threadIdx.y : 0];
  const unsigned mask = 0xffffffffu;
  const int thread = (threadIdx.x + 128) % 256, lane = threadIdx.x % 32;
  asm volatile("griddepcontrol.wait;");
  int b, split, kv_head, count;
  if constexpr (Threads == 128) {
    const int *prefix = p.schedule + 2 * p.batch, total = 2 * prefix[p.batch - 1];
    int rank = blockIdx.x;
    if (threadIdx.y) {
      rank = gridDim.x + (gridDim.x - 1 - blockIdx.x);
      if (rank < int(gridDim.x)) return;
    }
    if (rank >= total) return;
    unsigned before = __ballot_sync(mask, lane < p.batch && 2 * prefix[lane] <= rank);
    int row = __popc(before);
    b = p.schedule[p.batch + row];
    split = rank / 2 - (row ? prefix[row - 1] : 0);
    kv_head = rank % 2;
    count = p.schedule[b];
  } else {
    b = blockIdx.z;
    split = blockIdx.x;
    kv_head = blockIdx.y;
    count = p.schedule[b];
    if (split >= count) {
      if (thread < 64) p.lse[((split * p.batch + b) * 16 + 8 * kv_head + thread / 8) * 8 + thread % 8] = -INFINITY;
      return;
    }
  }
  const int length = p.lengths[b];
  const int start = p.window ? max(0, length - 8 - (p.window - 1)) : 0, tiles = (length - start + 127) / 128,
            per = (tiles + count - 1) / count;
  const int low = per * split, high = min(tiles, low + per);
  if (thread < SignalCount * Stages) {
    int signal = thread / Stages;
    Barrier::init(&smem.signal[signal][thread % Stages], signal < KeyFree ? Threads : 128);
  }
  if constexpr (Threads == 128)
    asm volatile("bar.sync %0,256;" ::"r"(1 + int(threadIdx.y)) : "memory");
  else
    __syncthreads();
  if (thread >= 128) {
    cutlass::arch::warpgroup_reg_dealloc<TwoBlocks || Threads == 128 ? 64 : 128>();
    produce<Threads>(p, smem, low, high, start, length, b, kv_head);
    return;
  }
  cutlass::arch::warpgroup_reg_alloc<TwoBlocks ? 192 : 256>();
  const int row0 = (thread / 32) * 16 + lane / 4, column0 = (lane % 4) * 2;
  auto gq = make_tensor(
      make_gmem_ptr(p.q + b * 8192 + kv_head * 512),
      Layout<Shape<Shape<_8, _8>, _64>, Stride<Stride<_64, _1024>, _1>>{});
  QK qk;
  auto lane_q = qk.get_slice(thread);
  auto qr = lane_q.partition_fragment_A(gq);
  cute::copy(lane_q.partition_A(gq), qr);
  warpgroup_fence_operand(qr);
  // Two-level FP8 accumulation of O += P @ V, as FA3 does it (sgl-fa3, flash::gemm): Hopper's FP8
  // tensor-core accumulator is not a true FP32 accumulator, so each KV block's product is formed in a
  // cleared fragment (`values`) and then added to the running FP32 total (`output`) on the CUDA cores.
  auto values = partition_fragment_C(PV{}, Shape<_64, _64>{});
  auto output = make_fragment_like(values);
  clear(values);
  clear(output);
  float maximum[2] = {-INFINITY, -INFINITY}, sum[2] = {};
  using Scores = decltype(partition_fragment_C(qk, Shape<_64, _128>{}));
  auto prob = make_tensor<Byte>(flash::convert_layout_acc_Aregs<PV>(Scores{}.layout()));
  auto issue_pv = [&](int index) {
    int stage = index % Stages;
    Barrier::wait(&smem.signal[ValueReady][stage], (index / Stages) & 1);
    auto sv = make_tensor(make_smem_ptr(((Byte*)(smem.v[stage]))), VLayout{});
    auto vr = PV{}.get_slice(0).partition_fragment_B(sv);
    PV pv;
    clear(values);
    flashinfer::gemm<false, -1>(pv, prob, vr, values);
  };
  auto step = [&](int tile, auto masked, auto first_tile) {
    constexpr bool first = decltype(first_tile)::value;
    int index = high - 1 - tile, stage = index % Stages, phase = (index / Stages) & 1;
    auto sk = make_tensor(make_smem_ptr(((Byte*)(smem.k[stage]))), KLayout{});
    auto kr = qk.get_slice(0).partition_fragment_B(sk);
    Barrier::wait(&smem.signal[KeyReady][stage], phase);
    Scores scores;
    flashinfer::gemm<true, -1>(qk, qr, kr, scores);
    int previous = (stage + Stages - 1) % Stages;
    if constexpr (!first) {
      issue_pv(index - 1);
      warpgroup_wait<1>();
    } else {
      warpgroup_wait<0>();
    }
    Barrier::arrive(&smem.signal[KeyFree][stage]);
    warpgroup_fence_operand(scores);
    float scales[2];
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r) {
      int pos = length - 8 + (row0 + r * 8) / 8;
      if constexpr (decltype(masked)::value) {
        int relative = pos - (start + tile * 128 + column0);
        auto through = [](int n) { return max(0, min(32, (n >> 3) * 2 + min((n & 7) + 1, 2))); };
        int last = through(relative), first_col = p.window ? through(relative - p.window) : 0;
        if (first_col || last < 32) {
          CUTE_UNROLL
          for (int j = 0; j < 32; ++j)
            if (j < first_col || j >= last) scores((j / 2) * 4 + 2 * r + j % 2) = -INFINITY;
        }
      }
      float m = maximum[r];
      CUTE_UNROLL
      for (int j = 0; j < 32; ++j) {
        int index = (j / 2) * 4 + 2 * r + j % 2;
        m = fmaxf(m, scores(index));
      }
      m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
      m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
      bool empty = (first || decltype(masked)::value) && m == -INFINITY;
      float center = empty ? 0.f : m, rescale = first ? 1.f : exp2f((maximum[r] - center) * p.scale_log2);
      sum[r] *= rescale;
      scales[r] = rescale;
      maximum[r] = m;
      float scaled = empty ? 0.f : m * p.scale_log2 - 8.f;
      CUTE_UNROLL
      for (int j = 0; j < 32; ++j) {
        int index = (j / 2) * 4 + 2 * r + j % 2;
        scores(index) = exp2f(scores(index) * p.scale_log2 - scaled);
        sum[r] += scores(index);
      }
    }
    if constexpr (!first) {
      warpgroup_wait<0>();
      warpgroup_fence_operand(values);
      Barrier::arrive(&smem.signal[ValueFree][previous]);
      CUTE_UNROLL
      for (int r = 0; r < 2; ++r) {
        CUTE_UNROLL
        for (int j = 0; j < 16; ++j) {
          const int index = (j / 2) * 4 + 2 * r + j % 2;
          output(index) = (output(index) + values(index)) * scales[r];
        }
      }
    }
    flash::permute_Cregs_fp8(scores);
    auto native = make_tensor(scores.data(), prob.layout());
    flash::convert_type_out(native, prob);
  };
  int tile = high - 1;
  if (tile >= low) {
    int begin = start + tile * 128;
    if (begin + 127 > length - 8 || (p.window && begin <= length - 1 - p.window))
      step(tile, cute::true_type{}, cute::true_type{});
    else
      step(tile, cute::false_type{}, cute::true_type{});
    --tile;
  }
  for (; tile >= low && start + (tile + 1) * 128 - 1 > length - 8; --tile)
    step(tile, cute::true_type{}, cute::false_type{});
  int interior = low + int(p.window && start + low * 128 <= length - 1 - p.window);
  for (; tile >= interior; --tile)
    step(tile, cute::false_type{}, cute::false_type{});
  if (tile >= low) step(tile, cute::true_type{}, cute::false_type{});
  if (high > low) {
    issue_pv(high - low - 1);
    warpgroup_wait<0>();
    warpgroup_fence_operand(values);
    CUTE_UNROLL
    for (int i = 0; i < size(values); ++i)
      output(i) = output(i) + values(i);
  }
  asm volatile("griddepcontrol.launch_dependents;");
  CUTE_UNROLL
  for (int r = 0; r < 2; ++r) {
    int row = row0 + 8 * r, q = row / 8, head = kv_head * 8 + row % 8;
    float total = sum[r];
    total += __shfl_xor_sync(mask, total, 2);
    total += __shfl_xor_sync(mask, total, 1);
    float inv = total == 0 || isnan(total) ? 0.f : 1.f / total;
    int partial_row = ((split * p.batch + b) * 16 + head) * 8 + q;
    if (lane % 4 == 0) {
      float m = maximum[r] == -INFINITY ? 0.f : maximum[r];
      p.lse[partial_row] =
          total == 0 || isnan(total) ? -INFINITY : m * (p.scale_log2 * float(M_LN2)) + __logf(total * (1.f / 256.f));
    }
    CUTE_UNROLL
    for (int group = 0; group < 8; ++group) {
      int d = group * 8 + column0, index = group * 4 + r * 2;
      float2 pair = make_float2(output(index) * inv, output(index + 1) * inv);
      if (count == 1) {
        auto out = p.out + ((b * 8 + q) * 16 + head) * 64 + d;
        *((bf16x2_t*)(out)) = __floats2bfloat162_rn(pair.x, pair.y);
      } else {
        *((float2*)(p.partial + partial_row * 64 + d)) = pair;
      }
    }
  }
}

inline void initialize() {
  int device;
  CHECK_CUDA(cudaGetDevice(&device));
  for (int batch = 1; batch <= 32; ++batch) {
    for (bool aligned : {false, true}) {
      int cfg = Norm::select_config(batch * 8, 16, aligned, device), vec = Norm::kConfigs[cfg].vec_bytes;
      TVM_FFI_ICHECK(vec == 8 || vec == 16);
    }
  }
  auto configure = [](auto kernel, size_t bytes) {
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  };
  configure(paged_main<true>, sizeof(Storage<3>));
  configure(paged_main<false>, sizeof(Storage<3>));
  configure(paged_main<true, 2, 128>, 2 * sizeof(Storage<2>));
  CHECK_CUDA(cudaFuncSetAttribute(paged_main<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  CHECK_CUDA(cudaFuncSetAttribute((paged_main<true, 2, 128>), cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}

inline void main_loop(
    Tensor q,
    Tensor k,
    Tensor v,
    Tensor table,
    Tensor lengths,
    Tensor schedule,
    Tensor partial,
    Tensor lse,
    Tensor out,
    int64_t window,
    double scale) {
  Params p{
      data<Byte>(q),
      data<Byte>(k),
      data<Byte>(v),
      data<int>(table),
      data<int>(lengths),
      data<int>(schedule),
      data<float>(partial),
      data<float>(lse),
      data<bf16_t>(out),
      int(lengths.size(0)),
      int(table.stride(0)),
      int(window),
      float(float(scale) * M_LOG2E)};
  auto dev = q.device();
  const int sm = host::runtime::get_sm_count(dev.device_id);
  bool two = 2 * p.batch * partial.size(0) > sm, dense = two && !p.window;
  auto kernel = dense ? paged_main<true, 2, 128> : two ? paged_main<true> : paged_main<false>;
  size_t bytes = dense ? 2 * sizeof(Storage<2>) : sizeof(Storage<3>);
  dim3 grid = dense ? dim3(std::max(sm, (sm + 1) / 2 + p.batch)) : dim3(partial.size(0), 2, p.batch);
  host::LaunchKernel(grid, dim3(256, dense ? 2 : 1), dev, bytes).enable_pdl()(kernel, p);
}

struct Combine {
  const float *partial, *lse;
  const int* schedule;
  const bf16_t* gate;
  bf16_t* out;
  int batch, gate_stride, norm_vec;
  float eps;
};

SGL_DEVICE float ng_add(float a, float b) {
  return __fmaf_ieee_rn(a, 1.f, b);
}
SGL_DEVICE float ng_mul(float a, float b) {
  return __fmaf_ieee_rn(a, b, -0.f);
}
SGL_DEVICE float ng_sigmoid(float g) {
  float d = 1.f + __expf(-g), r;
  asm("div.approx.f32 %0,%1,%2;" : "=f"(r) : "f"(1.f), "f"(d));
  return r;
}

template <int Elems>
SGL_DEVICE void norm_gate(const Combine& p, bf16_t* values, int row, int head, int lane) {
  const int Width = 64 / Elems;
  using Packed = cutlass::AlignedArray<bf16_t, Elems, 2 * Elems>;
  const bf16_t* gate = p.gate + int64_t(row) * p.gate_stride + head * 64 + lane * Elems;
  Packed logits = *reinterpret_cast<const Packed*>(gate);
  float squares = 0.f;
  CUTE_UNROLL
  for (int j = 0; j < Elems; ++j) {
    float x = float(values[j]);
    squares = __fmaf_ieee_rn(x, x, squares);
  }
  CUTE_UNROLL
  for (int off = Width / 2; off; off /= 2)
    squares = ng_add(squares, __shfl_xor_sync(__activemask(), squares, off, Width));
  float inv, arg = __fmaf_ieee_rn(squares, 1.f / 64.f, p.eps);
  asm("rsqrt.approx.f32 %0,%1;" : "=f"(inv) : "f"(arg));
  CUTE_UNROLL
  for (int j = 0; j < Elems; ++j)
    values[j] = __float2bfloat16(ng_mul(ng_mul(float(values[j]), inv), ng_sigmoid(float(logits[j]))));
}

// Compute the verification attention tile.
template <int MaxSplits, int Elems>
__global__ void combine(const __grid_constant__ Combine p) {
  asm volatile("griddepcontrol.wait;");
  int b = blockIdx.y, head = blockIdx.x, n = p.schedule[b];
  const int Width = 64 / Elems, Rows = MaxSplits > 16 ? 2 : 8;
  using Vector = cutlass::AlignedArray<float, Elems, 16>;
  using Packed = cutlass::AlignedArray<bf16_t, Elems, 2 * Elems>;
  int q = blockIdx.z * Rows + threadIdx.x / Width, lane = threadIdx.x % Width, row = (b * 16 + head) * 8 + q,
      outrow = (b * 8 + q) * 16 + head;
  Packed val;
  if (n == 1) {
    val = *reinterpret_cast<const Packed*>(p.out + outrow * 64 + lane * Elems);
  } else {
    const int Groups = (MaxSplits + Width - 1) / Width;
    float weight[Groups], mx = -INFINITY;

    const int Strip = MaxSplits <= 16 ? MaxSplits : 16;
    Vector parts[Strip];
    auto fetch = [&](int start) {
      CUTE_UNROLL
      for (int i = 0; i < Strip; ++i) {
        int split = start + i;
        if (split < n)
          parts[i] = *reinterpret_cast<const Vector*>(p.partial + (split * p.batch * 128 + row) * 64 + lane * Elems);
      }
    };
    fetch(0);
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
      int s = g * Width + lane;
      weight[g] = s < n ? p.lse[s * p.batch * 128 + row] : -INFINITY;
      mx = fmaxf(mx, weight[g]);
    }
    CUTE_UNROLL
    for (int off = Width / 2; off; off /= 2)
      mx = fmaxf(mx, __shfl_xor_sync(__activemask(), mx, off, Width));
    if (mx == -INFINITY) mx = 0.f;
    float subtotal[16 / Width] = {};
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g) {
      weight[g] = expf(weight[g] - mx);
      subtotal[g % (16 / Width)] += weight[g];
    }
    float sum = subtotal[0];
    if constexpr (Width == 8) sum += subtotal[1];
    CUTE_UNROLL
    for (int off = Width / 2; off; off /= 2)
      sum += __shfl_xor_sync(__activemask(), sum, off, Width);
    float inv = sum == 0.f || isnan(sum) ? 0.f : 1.f / sum;
    CUTE_UNROLL
    for (int g = 0; g < Groups; ++g)
      weight[g] *= inv;
    float acc[Elems] = {};
    auto accumulate = [&](int s, Vector part) {
      float a = __shfl_sync(__activemask(), weight[s / Width], s % Width, Width);
      if (a > 0.f) {
        CUTE_UNROLL
        for (int j = 0; j < Elems; ++j)
          acc[j] = fmaf(a, part[j], acc[j]);
      }
    };
#pragma unroll 1
    for (int first = 0; first < MaxSplits; first += Strip) {
      if (first >= n) break;
      if (first) fetch(first);
      CUTE_UNROLL
      for (int i = 0; i < Strip; ++i) {
        if (first + i < n) accumulate(first + i, parts[i]);
      }
    }
    CUTE_UNROLL
    for (int j = 0; j < Elems; ++j)
      val[j] = __float2bfloat16(acc[j]);
  }
  norm_gate<Elems>(p, val.data(), b * 8 + q, head, lane);
  *reinterpret_cast<Packed*>(p.out + outrow * 64 + lane * Elems) = val;
}

inline void finish(Tensor partial, Tensor lse, Tensor md, Tensor gate, Tensor out, double eps) {
  auto dev = out.device();
  int b = out.size(0), splits = partial.size(0),
      idx = Norm::select_config(b * 8, 16, uintptr_t(gate.data_ptr()) % 32 == 0, dev.device_id);
  Combine p{
      data<float>(partial),
      data<float>(lse),
      data<int>(md),
      data<bf16_t>(gate),
      data<bf16_t>(out),
      b,
      int(gate.stride(0)),
      Norm::kConfigs[idx].vec_bytes,
      float(eps)};
  auto launch = [&](auto elements) {
    constexpr int E = decltype(elements)::value;
    auto kernel = splits <= 2    ? combine<2, E>
                  : splits <= 4  ? combine<4, E>
                  : splits <= 8  ? combine<8, E>
                  : splits <= 16 ? combine<16, E>
                  : splits <= 32 ? combine<32, E>
                  : splits <= 64 ? combine<64, E>
                                 : combine<128, E>;
    int rows = splits > 16 ? 2 : 8;
    host::LaunchKernel(dim3(16, b, 8 / rows), rows * 64 / E, dev).enable_pdl()(kernel, p);
  };
  if (p.norm_vec == 16)
    launch(Int<8>{});
  else
    launch(Int<4>{});
}
}  // namespace sglang::paged_verify
