#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using DType = bf16_t;
constexpr int64_t kRopeDim = 64;
constexpr uint32_t kBlockSize = 128;
constexpr uint32_t kNumWarps = kBlockSize / device::kWarpThreads;

struct FusedQKRopeParams {
  void* __restrict__ q;
  void* __restrict__ k;
  const float* __restrict__ freqs_cis;
  const void* __restrict__ positions;
  int64_t q_stride_batch;
  int64_t k_stride_batch;
  int64_t q_stride_head;
  int64_t k_stride_head;
  uint32_t num_q_heads;
  uint32_t num_k_heads;
  uint32_t batch_size;
};

template <bool kUsePDL, bool kInverse, typename IndexType>
__global__ __launch_bounds__(kBlockSize, 16)  //
    void deepseek_rope_kernel(const __grid_constant__ FusedQKRopeParams param) {
  using namespace device;
  using DType2 = packed_t<DType>;

  const auto warp_id = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x * kNumWarps + warp_id;

  const auto& [
    q, k, freqs_cis, positions, //
    q_stride_batch, k_stride_batch, q_stride_head, k_stride_head, //
    num_q_heads, num_k_heads, batch_size
  ] = param;

  const auto num_total_heads = num_q_heads + num_k_heads;
  const auto head_id = global_warp_id % num_total_heads;
  const auto batch_id = global_warp_id / num_total_heads;
  if (batch_id >= batch_size) return;

  const auto position = static_cast<const IndexType*>(positions)[batch_id];
  const auto is_q = head_id < num_q_heads;
  const auto local_head = is_q ? head_id : (head_id - num_q_heads);
  const auto stride_batch = is_q ? q_stride_batch : k_stride_batch;
  const auto stride_head = is_q ? q_stride_head : k_stride_head;
  const auto base_ptr = is_q ? q : k;
  const auto input = static_cast<DType2*>(pointer::offset(base_ptr, batch_id * stride_batch, local_head * stride_head));

  const auto freq_ptr = reinterpret_cast<const fp32x2_t*>(freqs_cis + position * kRopeDim);
  const auto [f_real, f_imag] = freq_ptr[lane_id];
  PDLWaitPrimary<kUsePDL>();

  const auto data = input[lane_id];
  const auto [x_real, x_imag] = cast<fp32x2_t>(data);
  fp32x2_t output;
  if constexpr (kInverse) {
    // (a + bi) * (c - di) = (ac + bd) + (bc - ad)i
    output = {
        x_real * f_real + x_imag * f_imag,
        x_imag * f_real - x_real * f_imag,
    };
  } else {
    // (a + bi) * (c + di) = (ac - bd) + (ad + bc)i
    output = {
        x_real * f_real - x_imag * f_imag,
        x_real * f_imag + x_imag * f_real,
    };
  }
  input[lane_id] = cast<DType2>(output);

  PDLTriggerSecondary<kUsePDL>();
}

// Each group of eight lanes processes four BF16 complex pairs per lane.
// Four blocks expose more parallelism on the 128-row tail.
template <bool kUsePDL, typename Index, int kBlocks>
__global__ __launch_bounds__(128, 8) void deepseek_rope_inv64_vec(const __grid_constant__ FusedQKRopeParams p) {
  using namespace device;
  using Pair = packed_t<DType>;
  static_assert(kBlocks == 1 || kBlocks == 4);
  static_assert(kBlockSize == 128 && kRopeDim == 64 && sizeof(Pair) == 4);
  constexpr int kPitch = 512 / 8;  // uint4 vectors per physical head
  constexpr int kVisits = 4 / kBlocks;
  const unsigned token = blockIdx.x / kBlocks;
  const unsigned lane = threadIdx.x % 8;
  const unsigned head = ((blockIdx.x % kBlocks) * 16 + threadIdx.x / 8) * kVisits;
  auto base = static_cast<uint4*>(p.q) + (size_t(token) * 64 + head) * kPitch + lane;

  PDLWaitPrimary<kUsePDL>();
  const auto pos = static_cast<const Index*>(p.positions)[token];
  uint4 data[kVisits];
#pragma unroll
  for (int j = 0; j < kVisits; ++j)
    data[j] = base[j * kPitch];
  const auto f = reinterpret_cast<const float4*>(p.freqs_cis + pos * kRopeDim) + lane * 2;
  const auto lo = f[0];
  const auto hi = f[1];
  const fp32x2_t freq[4] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
  for (int j = 0; j < kVisits; ++j) {
    auto pairs = reinterpret_cast<Pair*>(&data[j]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto [a, b] = cast<fp32x2_t>(pairs[i]);
      const auto [c, d] = freq[i];
      const fp32x2_t out = {a * c + b * d, b * c - a * d};
      pairs[i] = cast<Pair>(out);
    }
    base[j * kPitch] = data[j];
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct FusedQKRopeKernel {
  // 4 kernel variants: {forward, inverse} x {int32, int64}
  static constexpr auto kernel_fwd_i32 = deepseek_rope_kernel<kUsePDL, false, int32_t>;
  static constexpr auto kernel_fwd_i64 = deepseek_rope_kernel<kUsePDL, false, int64_t>;
  static constexpr auto kernel_inv_i32 = deepseek_rope_kernel<kUsePDL, true, int32_t>;
  static constexpr auto kernel_inv_i64 = deepseek_rope_kernel<kUsePDL, true, int64_t>;

  static void forward(
      const tvm::ffi::TensorView q,
      const tvm::ffi::Optional<tvm::ffi::TensorView> k,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      bool inverse) {
    using namespace host;

    auto B = SymbolicSize{"batch_size"};
    auto Q = SymbolicSize{"num_q_heads"};
    auto K = SymbolicSize{"num_k_heads"};
    constexpr auto D = kRopeDim;
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, Q, D})  //
        .with_strides({-1, -1, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(q);
    if (k.has_value()) {
      TensorMatcher({B, K, D})  //
          .with_strides({-1, -1, 1})
          .with_dtype<DType>()
          .with_device(device_)
          .verify(k.value());
    } else {
      K.set_value(0);
    }
    TensorMatcher({-1, D})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(freqs_cis);

    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B})  //
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .with_device(device_)
        .verify(positions);
    const bool pos_i32 = pos_dtype.is_type<int32_t>();

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    if (batch_size == 0) return;

    const auto num_q_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_k_heads = static_cast<uint32_t>(K.unwrap());
    const auto num_total_heads = num_q_heads + num_k_heads;
    const auto total_warps = batch_size * num_total_heads;
    const auto num_blocks = div_ceil(total_warps, kNumWarps);

    const auto elem_size = static_cast<int64_t>(sizeof(DType));
    const auto params = FusedQKRopeParams{
        .q = q.data_ptr(),
        .k = k ? k.value().data_ptr() : nullptr,
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .q_stride_batch = q.stride(0) * elem_size,
        .k_stride_batch = k ? k.value().stride(0) * elem_size : 0,
        .q_stride_head = q.stride(1) * elem_size,
        .k_stride_head = k ? k.value().stride(1) * elem_size : 0,
        .num_q_heads = num_q_heads,
        .num_k_heads = num_k_heads,
        .batch_size = batch_size,
    };

    // dispatch: {inverse} x {pos_i32}
    using KernelType = decltype(kernel_fwd_i32);
    const KernelType kernel =
        inverse ? (pos_i32 ? kernel_inv_i32 : kernel_inv_i64) : (pos_i32 ? kernel_fwd_i32 : kernel_fwd_i64);
    if (inverse && num_q_heads == 64 && num_k_heads == 0 && (batch_size == 128 || batch_size >= 256) &&
        q.stride(0) == 64 * 512 && q.stride(1) == 512 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(freqs_cis.data_ptr()) % 16 == 0) {
      if (batch_size == 128) {
        const KernelType tail =
            pos_i32 ? deepseek_rope_inv64_vec<kUsePDL, int32_t, 4> : deepseek_rope_inv64_vec<kUsePDL, int64_t, 4>;
        LaunchKernel(batch_size * 4, kBlockSize, device_.unwrap()).enable_pdl(kUsePDL)(tail, params);
      } else {
        const KernelType main =
            pos_i32 ? deepseek_rope_inv64_vec<kUsePDL, int32_t, 1> : deepseek_rope_inv64_vec<kUsePDL, int64_t, 1>;
        LaunchKernel(batch_size, kBlockSize, device_.unwrap()).enable_pdl(kUsePDL)(main, params);
      }
      return;
    }
    LaunchKernel(num_blocks, kBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
