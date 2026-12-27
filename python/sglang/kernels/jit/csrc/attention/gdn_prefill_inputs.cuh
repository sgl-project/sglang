// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct GdnPrefillInputsParams {
  const bf16_t* __restrict__ proj;         // [T, 2 * HK * 128 + 2 * HV * 128 + 2 * HV] = [q | k | v | z | b | a]
  const fp32_t* __restrict__ conv_weight;  // [2 * HK * 128 + HV * 128, 4], oldest tap first
  const fp32_t* __restrict__ A_log;        // [HV]
  const fp32_t* __restrict__ dt_bias;      // [HV]
  const int32_t* __restrict__ length;      // [1], valid rows of proj
  bf16_t* __restrict__ q;                  // [T, HK, 128]
  bf16_t* __restrict__ k;                  // [T, HK, 128]
  bf16_t* __restrict__ v;                  // [T, HV, 128]
  fp32_t* __restrict__ alpha;              // [T, HV]
  fp32_t* __restrict__ beta;               // [T, HV]
  bf16_t* __restrict__ conv_tail;          // [2 * HK * 128 + HV * 128, 3]
  int64_t stride;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t rows;
  int32_t gate_blocks;
  int32_t channel_blocks;
};

namespace {

constexpr int kHeadDim = 128;
constexpr int kTaps = 4;
constexpr int kVec = 8;
constexpr int kChannelsPerWarp = 32 * kVec;
constexpr int kWarpsPerBlock = 4;
constexpr int kRowsPerConvBlock = 16;
constexpr int kPrefetch = 4;

using BVec = device::AlignedVector<bf16_t, kVec>;
using FVec = device::AlignedVector<fp32_t, 4>;

}  // namespace

// Every lane owns 8 channels, so 16 lanes cover one 128-channel head.
SGL_DEVICE void
gdn_prefill_conv_warp(const GdnPrefillInputsParams& p, const int row_block, const int warp_group, const int lane) {
  using namespace device;
  const int head = warp_group * 2 + (lane >> 4);
  const int channel = head * kHeadDim + (lane & 15) * kVec;
  const bf16_t* in = p.proj + channel;
  const int first = row_block * kRowsPerConvBlock;

  FVec weight[kVec];
#pragma unroll
  for (int c = 0; c < kVec; ++c) {
    weight[c].load(p.conv_weight, channel + c);
  }

  if (row_block == 0) {
    const int length = p.length[0];
    BVec last[kTaps - 1];
#pragma unroll
    for (int j = 0; j < kTaps - 1; ++j) {
      const int row = length - (kTaps - 1) + j;
      if (row >= 0) {
        last[j].load(in + row * p.stride);
      } else {
        last[j].fill(cast<bf16_t>(0.0f));
      }
    }
    BVec packed[kTaps - 1];
#pragma unroll
    for (int e = 0; e < kVec * (kTaps - 1); ++e) {
      packed[e / kVec][e % kVec] = last[e % (kTaps - 1)][e / (kTaps - 1)];
    }
#pragma unroll
    for (int j = 0; j < kTaps - 1; ++j) {
      packed[j].store(p.conv_tail + channel * (kTaps - 1), j);
    }
  }

  // window[0..2] hold the three rows before the current group of rows.
  BVec window[kTaps - 1 + kPrefetch];
  BVec ahead[kPrefetch];
#pragma unroll
  for (int j = 0; j < kTaps - 1; ++j) {
    const int row = first - (kTaps - 1) + j;
    if (row >= 0) {
      window[j].load(in + row * p.stride);
    } else {
      window[j].fill(cast<bf16_t>(0.0f));
    }
  }
#pragma unroll
  for (int j = 0; j < kPrefetch; ++j) {
    ahead[j].load(in + (first + j) * p.stride);
  }

  const bool normalize = head < 2 * p.num_k_heads;
  bf16_t* out = p.v;
  int heads = p.num_v_heads;
  int out_head = head - 2 * p.num_k_heads;
  if (normalize) {
    out = head < p.num_k_heads ? p.q : p.k;
    heads = p.num_k_heads;
    out_head = head % p.num_k_heads;
  }
  const int64_t out_stride = static_cast<int64_t>(heads) * kHeadDim;
  out += first * out_stride + out_head * kHeadDim + (lane & 15) * kVec;

#pragma unroll 1
  for (int base = 0; base < kRowsPerConvBlock; base += kPrefetch) {
#pragma unroll
    for (int j = 0; j < kPrefetch; ++j) {
      window[kTaps - 1 + j] = ahead[j];
    }
    if (base + kPrefetch < kRowsPerConvBlock) {
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        ahead[j].load(in + (first + base + kPrefetch + j) * p.stride);
      }
    }
#pragma unroll
    for (int j = 0; j < kPrefetch; ++j) {
      float acc[kVec];
      float square = 0.0f;
#pragma unroll
      for (int c = 0; c < kVec; ++c) {
        float x = cast<fp32_t>(window[j][c]) * weight[c][0];
        x += cast<fp32_t>(window[j + 1][c]) * weight[c][1];
        x += cast<fp32_t>(window[j + 2][c]) * weight[c][2];
        x += cast<fp32_t>(window[j + 3][c]) * weight[c][3];
        acc[c] = activation::silu(x);
        square += acc[c] * acc[c];
      }
      square = warp::reduce_sum<16>(square);
      const float inv = normalize ? rsqrtf(square + 1e-6f) : 1.0f;
      BVec result;
#pragma unroll
      for (int c = 0; c < kVec; ++c) {
        result[c] = cast<bf16_t>(acc[c] * inv);
      }
      result.store(out + (base + j) * out_stride);
    }
#pragma unroll
    for (int j = 0; j < kTaps - 1; ++j) {
      window[j] = window[kPrefetch + j];
    }
  }
}

// One lane per value head covers one group of 16 rows.
SGL_DEVICE void gdn_prefill_gate_warp(const GdnPrefillInputsParams& p, const int group, const int lane) {
  using namespace device;
  const int first = group * kRowsPerConvBlock;
  if (lane >= p.num_v_heads || first >= p.rows) return;
  const bf16_t* b = p.proj + first * p.stride + (2 * p.num_k_heads + 2 * p.num_v_heads) * kHeadDim + lane;
  const bf16_t* a = b + p.num_v_heads;
  const int64_t out = static_cast<int64_t>(first) * p.num_v_heads + lane;
  const float rate = -expf(p.A_log[lane]);
  const float bias = p.dt_bias[lane];
  bf16_t raw_a[kRowsPerConvBlock], raw_b[kRowsPerConvBlock];
#pragma unroll
  for (int j = 0; j < kRowsPerConvBlock; ++j) {
    raw_a[j] = a[j * p.stride];
    raw_b[j] = b[j * p.stride];
  }
#pragma unroll
  for (int j = 0; j < kRowsPerConvBlock; ++j) {
    p.alpha[out + j * p.num_v_heads] = expf(rate * activation::softplus(cast<fp32_t>(raw_a[j]) + bias));
    p.beta[out + j * p.num_v_heads] = activation::sigmoid(cast<fp32_t>(raw_b[j]));
  }
}

template <bool kUsePDL>
__global__ __launch_bounds__(kWarpsPerBlock * 32) void gdn_prefill_inputs_kernel(
    const GdnPrefillInputsParams __grid_constant__ params) {
  using namespace device;
  const int warp = threadIdx.x / kWarpThreads;
  const int lane = get_lane_id();
  PDLWaitPrimary<kUsePDL>();
  if (blockIdx.x < params.gate_blocks) {
    gdn_prefill_gate_warp(params, blockIdx.x * kWarpsPerBlock + warp, lane);
  } else {
    const int block = blockIdx.x - params.gate_blocks;
    const int group = (block % params.channel_blocks) * kWarpsPerBlock + warp;
    if (group * 2 < 2 * params.num_k_heads + params.num_v_heads) {
      gdn_prefill_conv_warp(params, block / params.channel_blocks, group, lane);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

/// \brief Validate the tensors and launch the conv and gate programs in one grid.
template <bool kUsePDL>
void gdn_prefill_inputs(
    const tvm::ffi::TensorView proj,
    const tvm::ffi::TensorView conv_weight,
    const tvm::ffi::TensorView A_log,
    const tvm::ffi::TensorView dt_bias,
    const tvm::ffi::TensorView length,
    const tvm::ffi::TensorView q,
    const tvm::ffi::TensorView k,
    const tvm::ffi::TensorView v,
    const tvm::ffi::TensorView alpha,
    const tvm::ffi::TensorView beta,
    const tvm::ffi::TensorView conv_tail) {
  using namespace host;
  auto T = SymbolicSize{"rows"};
  auto HK = SymbolicSize{"num_k_heads"};
  auto HV = SymbolicSize{"num_v_heads"};
  auto C = SymbolicSize{"conv_channels"};
  auto P = SymbolicSize{"proj_dim"};
  auto device = SymbolicDevice{};
  TensorMatcher({T, HK, kHeadDim})  //
      .with_dtype<bf16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(q)
      .verify(k);
  TensorMatcher({T, HV, kHeadDim})  //
      .with_dtype<bf16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(v);
  TensorMatcher({T, P})  //
      .with_dtype<bf16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(proj);
  TensorMatcher({C, kTaps})  //
      .with_dtype<fp32_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(conv_weight);
  TensorMatcher({C, kTaps - 1})  //
      .with_dtype<bf16_t>()
      .with_device<kDLGPU>(device)
      .verify(conv_tail);
  TensorMatcher({HV})  //
      .with_dtype<fp32_t>()
      .with_device<kDLGPU>(device)
      .verify(A_log)
      .verify(dt_bias);
  TensorMatcher({1})  //
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device)
      .verify(length);
  TensorMatcher({T, HV})  //
      .with_dtype<fp32_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(alpha)
      .verify(beta);

  const auto rows = static_cast<int32_t>(T.unwrap());
  const auto num_k = static_cast<int32_t>(HK.unwrap());
  const auto num_v = static_cast<int32_t>(HV.unwrap());
  const int32_t conv_heads = 2 * num_k + num_v;
  CHECK_HOST(C.unwrap() == conv_heads * kHeadDim) << "gdn_prefill_inputs: conv channels must be (2 * HK + HV) * 128";
  CHECK_HOST(P.unwrap() == (conv_heads + num_v) * kHeadDim + 2 * num_v) << "gdn_prefill_inputs: unexpected proj width";
  CHECK_HOST(P.unwrap() % kVec == 0) << "gdn_prefill_inputs: rows of proj must be 16-byte aligned";
  CHECK_HOST(num_v <= 32 && conv_heads % 2 == 0) << "gdn_prefill_inputs: at most 32 value heads, even head count";
  // Eight channels of three taps fill 48 bytes, so only the base address needs the alignment.
  CHECK_HOST(reinterpret_cast<uintptr_t>(conv_tail.data_ptr()) % 16 == 0)
      << "gdn_prefill_inputs: conv_tail must be 16-byte aligned";
  CHECK_HOST(rows % kRowsPerConvBlock == 0) << "gdn_prefill_inputs: rows must be a multiple of 16";
  if (rows == 0) return;

  const int32_t channel_blocks = div_ceil(conv_heads * kHeadDim, kChannelsPerWarp * kWarpsPerBlock);
  const int32_t conv_blocks = rows / kRowsPerConvBlock * channel_blocks;
  const int32_t gate_blocks = div_ceil(rows, kRowsPerConvBlock * kWarpsPerBlock);
  const auto params = GdnPrefillInputsParams{
      .proj = static_cast<const bf16_t*>(proj.data_ptr()),
      .conv_weight = static_cast<const fp32_t*>(conv_weight.data_ptr()),
      .A_log = static_cast<const fp32_t*>(A_log.data_ptr()),
      .dt_bias = static_cast<const fp32_t*>(dt_bias.data_ptr()),
      .length = static_cast<const int32_t*>(length.data_ptr()),
      .q = static_cast<bf16_t*>(q.data_ptr()),
      .k = static_cast<bf16_t*>(k.data_ptr()),
      .v = static_cast<bf16_t*>(v.data_ptr()),
      .alpha = static_cast<fp32_t*>(alpha.data_ptr()),
      .beta = static_cast<fp32_t*>(beta.data_ptr()),
      .conv_tail = static_cast<bf16_t*>(conv_tail.data_ptr()),
      .stride = P.unwrap(),
      .num_k_heads = num_k,
      .num_v_heads = num_v,
      .rows = rows,
      .gate_blocks = gate_blocks,
      .channel_blocks = channel_blocks,
  };
  LaunchKernel(static_cast<uint32_t>(conv_blocks + gate_blocks), kWarpsPerBlock * 32, device.unwrap())  //
      .enable_pdl(kUsePDL)(gdn_prefill_inputs_kernel<kUsePDL>, params);
}

}  // namespace sglang
