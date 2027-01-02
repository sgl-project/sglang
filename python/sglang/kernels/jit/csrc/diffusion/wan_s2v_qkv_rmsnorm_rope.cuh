// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>

namespace sglang {
namespace wan_s2v_qkv_rope {

namespace {

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kVecSize = 8;
constexpr uint32_t kMaxRegVecs = 4;         // Supports hidden_dim <= 256 * 8 * 4 = 8192 in registers
constexpr uint32_t kMaxPairsPerHead = 128;  // Supports head_dim <= 256

using Vec8 = device::AlignedVector<bf16_t, kVecSize>;

SGL_DEVICE float block_reduce_sum(float val, float* smem) {
  constexpr uint32_t kNumWarps = kBlockSize / 32;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
  for (uint32_t offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kNumWarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (uint32_t offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  const float result = smem[0];
  __syncthreads();
  return result;
}

SGL_DEVICE void rotate_pair_fp64(bf16_t a, bf16_t b, double c, double s, bf16_t& out0, bf16_t& out1) {
  const double x1 = static_cast<double>(a);
  const double x2 = static_cast<double>(b);
  const double r0 = __dsub_rn(__dmul_rn(x1, c), __dmul_rn(x2, s));
  const double r1 = __dadd_rn(__dmul_rn(x1, s), __dmul_rn(x2, c));
  out0 = static_cast<bf16_t>(static_cast<float>(r0));
  out1 = static_cast<bf16_t>(static_cast<float>(r1));
}

template <bool MergedQKV>
__global__ void wan_s2v_qkv_rmsnorm_rope_kernel(
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    bf16_t* __restrict__ v_out,
    const bf16_t* __restrict__ q_or_qkv,
    const bf16_t* __restrict__ k_in,
    const bf16_t* __restrict__ w_q,
    const bf16_t* __restrict__ w_k,
    const double* __restrict__ cos_ptr,
    const double* __restrict__ sin_ptr,
    int64_t hidden_dim,
    int64_t head_dim,
    float eps) {
  const int64_t row = MergedQKV ? static_cast<int64_t>(blockIdx.x / 3u) : static_cast<int64_t>(blockIdx.x >> 1);
  const uint32_t kind = MergedQKV ? (blockIdx.x % 3u) : (blockIdx.x & 1u);
  const int64_t num_vecs = hidden_dim / kVecSize;

  if constexpr (MergedQKV) {
    if (kind == 2) {
      const bf16_t* src_v = q_or_qkv + (row * 3 + 2) * hidden_dim;
      bf16_t* dst_v = v_out + row * hidden_dim;
      for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
        Vec8 tmp;
        tmp.load(src_v + v * kVecSize);
        tmp.store(dst_v + v * kVecSize);
      }
      return;
    }
  }

  __shared__ double s_cos[kMaxPairsPerHead];
  __shared__ double s_sin[kMaxPairsPerHead];
  __shared__ float s_reduce[kBlockSize / 32];

  const int64_t pairs_per_head = head_dim >> 1;
  const int64_t rope_row_off = row * pairs_per_head;
  if (threadIdx.x < static_cast<uint32_t>(pairs_per_head)) {
    s_cos[threadIdx.x] = cos_ptr[rope_row_off + threadIdx.x];
    s_sin[threadIdx.x] = sin_ptr[rope_row_off + threadIdx.x];
  }

  const bf16_t* src;
  const bf16_t* weight;
  bf16_t* dst;
  if constexpr (MergedQKV) {
    src = q_or_qkv + (row * 3 + static_cast<int64_t>(kind)) * hidden_dim;
    weight = (kind == 0) ? w_q : w_k;
    dst = ((kind == 0) ? q_out : k_out) + row * hidden_dim;
  } else {
    src = ((kind == 0) ? q_or_qkv : k_in) + row * hidden_dim;
    weight = (kind == 0) ? w_q : w_k;
    dst = ((kind == 0) ? q_out : k_out) + row * hidden_dim;
  }

  Vec8 reg[kMaxRegVecs];
  float sum_sq = 0.0f;
  int count = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    Vec8 vec;
    vec.load(src + v * kVecSize);
#pragma unroll
    for (uint32_t i = 0; i < kVecSize; ++i) {
      const float x = static_cast<float>(vec[i]);
      sum_sq += x * x;
    }
    if (count < static_cast<int>(kMaxRegVecs)) {
      reg[count] = vec;
    }
    ++count;
  }

  const float total_sq = block_reduce_sum(sum_sq, s_reduce);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

  int idx = 0;
  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    Vec8 vec;
    if (idx < static_cast<int>(kMaxRegVecs)) {
      vec = reg[idx];
    } else {
      vec.load(src + v * kVecSize);
    }
    ++idx;

    Vec8 wvec;
    wvec.load(weight + v * kVecSize);

    const int64_t elem_base = v * kVecSize;
    const uint32_t hdim_u = static_cast<uint32_t>(head_dim);
    const uint32_t e_u = static_cast<uint32_t>(elem_base);
    const uint32_t pair_base = (((hdim_u & (hdim_u - 1u)) == 0u) ? (e_u & (hdim_u - 1u)) : (e_u % hdim_u)) >> 1;

    Vec8 out_vec;
#pragma unroll
    for (uint32_t p = 0; p < kVecSize / 2; ++p) {
      const bf16_t n0 = static_cast<bf16_t>(static_cast<float>(vec[2 * p]) * inv_rms * static_cast<float>(wvec[2 * p]));
      const bf16_t n1 =
          static_cast<bf16_t>(static_cast<float>(vec[2 * p + 1]) * inv_rms * static_cast<float>(wvec[2 * p + 1]));
      rotate_pair_fp64(n0, n1, s_cos[pair_base + p], s_sin[pair_base + p], out_vec[2 * p], out_vec[2 * p + 1]);
    }
    out_vec.store(dst + elem_base);
  }
}

__global__ void wan_s2v_rope_fp64_qk_kernel(
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    const bf16_t* __restrict__ q_in,
    const bf16_t* __restrict__ k_in,
    const double* __restrict__ cos_ptr,
    const double* __restrict__ sin_ptr,
    int64_t hidden_dim,
    int64_t head_dim) {
  const int64_t row = static_cast<int64_t>(blockIdx.x >> 1);
  const uint32_t kind = blockIdx.x & 1u;  // 0 = Q, 1 = K
  const int64_t num_vecs = hidden_dim / kVecSize;
  const int64_t pairs_per_head = head_dim >> 1;

  __shared__ double s_cos[kMaxPairsPerHead];
  __shared__ double s_sin[kMaxPairsPerHead];
  const int64_t rope_row_off = row * pairs_per_head;
  if (threadIdx.x < static_cast<uint32_t>(pairs_per_head)) {
    s_cos[threadIdx.x] = cos_ptr[rope_row_off + threadIdx.x];
    s_sin[threadIdx.x] = sin_ptr[rope_row_off + threadIdx.x];
  }
  __syncthreads();

  const bf16_t* src = ((kind == 0) ? q_in : k_in) + row * hidden_dim;
  bf16_t* dst = ((kind == 0) ? q_out : k_out) + row * hidden_dim;

  for (int64_t v = threadIdx.x; v < num_vecs; v += kBlockSize) {
    Vec8 vec;
    vec.load(src + v * kVecSize);
    const int64_t elem_base = v * kVecSize;
    const uint32_t hdim_u = static_cast<uint32_t>(head_dim);
    const uint32_t e_u = static_cast<uint32_t>(elem_base);
    const uint32_t pair_base = (((hdim_u & (hdim_u - 1u)) == 0u) ? (e_u & (hdim_u - 1u)) : (e_u % hdim_u)) >> 1;
    Vec8 out_vec;
#pragma unroll
    for (uint32_t p = 0; p < kVecSize / 2; ++p) {
      rotate_pair_fp64(
          vec[2 * p], vec[2 * p + 1], s_cos[pair_base + p], s_sin[pair_base + p], out_vec[2 * p], out_vec[2 * p + 1]);
    }
    out_vec.store(dst + elem_base);
  }
}

}  // namespace

struct WanS2VQKVRmsNormRopeKernel {
  static void run_qkv(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView v_out,
      tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView w_q,
      tvm::ffi::TensorView w_k,
      tvm::ffi::TensorView cos,
      tvm::ffi::TensorView sin,
      int64_t head_dim,
      double eps) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto D = SymbolicSize{"dim"};
    auto D3 = SymbolicSize{"dim3"};
    auto P = SymbolicSize{"pairs"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N, D3}).with_dtype<bf16_t>().with_device(device).verify(qkv);
    TensorMatcher({N, D}).with_dtype<bf16_t>().with_device(device).verify(q_out).verify(k_out).verify(v_out);
    TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(w_q).verify(w_k);
    TensorMatcher({N, P}).with_dtype<double>().with_device(device).verify(cos).verify(sin);

    const int64_t num_rows = N.unwrap();
    const int64_t hidden_dim = D.unwrap();
    const int64_t pairs = P.unwrap();
    CHECK_HOST(D3.unwrap() == hidden_dim * 3) << "qkv last dim must be 3 * hidden_dim";
    CHECK_HOST(hidden_dim > 0 && hidden_dim % kVecSize == 0) << "hidden_dim must be a multiple of 8";
    CHECK_HOST(head_dim > 0 && head_dim % kVecSize == 0 && hidden_dim % head_dim == 0)
        << "head_dim must divide hidden_dim and be a multiple of 8";
    CHECK_HOST(pairs == head_dim / 2 && pairs <= static_cast<int64_t>(kMaxPairsPerHead))
        << "pairs must equal head_dim / 2 and be <= 128";
    if (num_rows == 0) {
      return;
    }

    dim3 grid(static_cast<uint32_t>(num_rows * 3), 1u, 1u);
    LaunchKernel(grid, kBlockSize, device.unwrap())(
        wan_s2v_qkv_rmsnorm_rope_kernel<true>,
        static_cast<bf16_t*>(q_out.data_ptr()),
        static_cast<bf16_t*>(k_out.data_ptr()),
        static_cast<bf16_t*>(v_out.data_ptr()),
        static_cast<const bf16_t*>(qkv.data_ptr()),
        static_cast<const bf16_t*>(nullptr),
        static_cast<const bf16_t*>(w_q.data_ptr()),
        static_cast<const bf16_t*>(w_k.data_ptr()),
        static_cast<const double*>(cos.data_ptr()),
        static_cast<const double*>(sin.data_ptr()),
        hidden_dim,
        head_dim,
        static_cast<float>(eps));
  }

  static void run_qk(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView q_in,
      tvm::ffi::TensorView k_in,
      tvm::ffi::TensorView w_q,
      tvm::ffi::TensorView w_k,
      tvm::ffi::TensorView cos,
      tvm::ffi::TensorView sin,
      int64_t head_dim,
      double eps) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto D = SymbolicSize{"dim"};
    auto P = SymbolicSize{"pairs"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N, D}).with_dtype<bf16_t>().with_device(device).verify(q_out).verify(k_out).verify(q_in).verify(
        k_in);
    TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(w_q).verify(w_k);
    TensorMatcher({N, P}).with_dtype<double>().with_device(device).verify(cos).verify(sin);

    const int64_t num_rows = N.unwrap();
    const int64_t hidden_dim = D.unwrap();
    const int64_t pairs = P.unwrap();
    CHECK_HOST(hidden_dim > 0 && hidden_dim % kVecSize == 0) << "hidden_dim must be a multiple of 8";
    CHECK_HOST(head_dim > 0 && head_dim % kVecSize == 0 && hidden_dim % head_dim == 0)
        << "head_dim must divide hidden_dim and be a multiple of 8";
    CHECK_HOST(pairs == head_dim / 2 && pairs <= static_cast<int64_t>(kMaxPairsPerHead))
        << "pairs must equal head_dim / 2 and be <= 128";
    if (num_rows == 0) {
      return;
    }

    dim3 grid(static_cast<uint32_t>(num_rows * 2), 1u, 1u);
    LaunchKernel(grid, kBlockSize, device.unwrap())(
        wan_s2v_qkv_rmsnorm_rope_kernel<false>,
        static_cast<bf16_t*>(q_out.data_ptr()),
        static_cast<bf16_t*>(k_out.data_ptr()),
        static_cast<bf16_t*>(nullptr),
        static_cast<const bf16_t*>(q_in.data_ptr()),
        static_cast<const bf16_t*>(k_in.data_ptr()),
        static_cast<const bf16_t*>(w_q.data_ptr()),
        static_cast<const bf16_t*>(w_k.data_ptr()),
        static_cast<const double*>(cos.data_ptr()),
        static_cast<const double*>(sin.data_ptr()),
        hidden_dim,
        head_dim,
        static_cast<float>(eps));
  }

  static void run_rope_qk(
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView k_out,
      tvm::ffi::TensorView q_in,
      tvm::ffi::TensorView k_in,
      tvm::ffi::TensorView cos,
      tvm::ffi::TensorView sin,
      int64_t head_dim) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto D = SymbolicSize{"dim"};
    auto P = SymbolicSize{"pairs"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N, D}).with_dtype<bf16_t>().with_device(device).verify(q_out).verify(k_out).verify(q_in).verify(
        k_in);
    TensorMatcher({N, P}).with_dtype<double>().with_device(device).verify(cos).verify(sin);

    const int64_t num_rows = N.unwrap();
    const int64_t hidden_dim = D.unwrap();
    const int64_t pairs = P.unwrap();
    CHECK_HOST(hidden_dim > 0 && hidden_dim % kVecSize == 0) << "hidden_dim must be a multiple of 8";
    CHECK_HOST(head_dim > 0 && head_dim % kVecSize == 0 && hidden_dim % head_dim == 0)
        << "head_dim must divide hidden_dim and be a multiple of 8";
    CHECK_HOST(pairs == head_dim / 2 && pairs <= static_cast<int64_t>(kMaxPairsPerHead))
        << "pairs must equal head_dim / 2 and be <= 128";
    if (num_rows == 0) {
      return;
    }

    dim3 grid(static_cast<uint32_t>(num_rows * 2), 1u, 1u);
    LaunchKernel(grid, kBlockSize, device.unwrap())(
        wan_s2v_rope_fp64_qk_kernel,
        static_cast<bf16_t*>(q_out.data_ptr()),
        static_cast<bf16_t*>(k_out.data_ptr()),
        static_cast<const bf16_t*>(q_in.data_ptr()),
        static_cast<const bf16_t*>(k_in.data_ptr()),
        static_cast<const double*>(cos.data_ptr()),
        static_cast<const double*>(sin.data_ptr()),
        hidden_dim,
        head_dim);
  }
};

}  // namespace wan_s2v_qkv_rope
}  // namespace sglang
