#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang::hc_combine_norm_sm90 {

constexpr uint32_t kBranches = 4;
constexpr uint32_t kHidden = 2048;
constexpr uint32_t kRowSize = kBranches * kHidden;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kNormThreads = kHidden / 16;
using Storage = device::AlignedVector<bf16x2_t, 4>;

struct Params {
  const bf16_t* block_output;
  const bf16_t* residual;
  const bf16_t* normed_residual;
  const bf16_t* inject_weight;
  const bf16_t* norm_weight;
  bf16_t* combined;
  bf16_t* normalized;
  float eps;
};

SGL_DEVICE float add_squares(float acc, const Storage& v) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto [x, y] = device::cast<fp32x2_t>(v[i]);
    acc += x * x + y * y;
  }
  return acc;
}

template <bool kUsePDL>
__global__ __launch_bounds__(kThreads) void hc_combine_norm_sm90_kernel(const Params __grid_constant__ p) {
  using namespace device;
  const uint32_t tid = threadIdx.x, lane = tid % kWarpThreads, warp_id = tid / kWarpThreads;
  const uint32_t row = blockIdx.x, branch = blockIdx.y, off = (row * kBranches + branch) * kHidden;
  const auto gmem = tile::Memory<Storage>::cta(kThreads);
  __shared__ float gate_part[kThreads / kWarpThreads], norm_part[kNormThreads / kWarpThreads];
  __shared__ Storage upper[kNormThreads];
  PDLWaitPrimary<kUsePDL>();

  Storage n[4], gw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    n[j] = gmem.load(p.normed_residual + row * kRowSize, j);
    gw[j] = gmem.load(p.inject_weight + branch * kRowSize, j);
  }
  const auto r = gmem.load(p.residual + off);
  const auto y = gmem.load(p.block_output + row * kHidden);
  const auto w = gmem.load(p.norm_weight + branch * kHidden);

  // Same per-thread gate sum, XOR reduction and ordered sum of eight warps as HC combine.
  float dot = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto [nx, ny] = cast<fp32x2_t>(n[j][i]);
      const auto [wx, wy] = cast<fp32x2_t>(gw[j][i]);
      dot += nx * wx + ny * wy;
    }
  }
  dot = warp::reduce_sum(dot);
  if (lane == 0) gate_part[warp_id] = dot;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (uint32_t i = 0; i < kThreads / kWarpThreads; ++i)
    total += gate_part[i];
  const float gate = 2.f / (1.f + math::exp(-total / kBranches));
  Storage c;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto [rx, ry] = cast<fp32x2_t>(r[i]);
    const auto [yx, yy] = cast<fp32x2_t>(y[i]);
    c[i] = cast<bf16x2_t>(fp32x2_t{rx + gate * yx, ry + gate * yy});
  }
  gmem.store(p.combined + off, c);

  // Upper lanes pass their actual BF16 vector, NOT a rounded float partial sum.
  // Lower lane t then accumulates vectors t and t+128 in the reference order.
  if (tid >= kNormThreads) upper[tid - kNormThreads] = c;
  __syncthreads();
  if (tid < kNormThreads) {
    float ss = add_squares(0.f, c);
    ss = add_squares(ss, upper[tid]);
    ss = warp::reduce_sum(ss);
    if (lane == 0) norm_part[warp_id] = ss;
  }
  __syncthreads();
  // Each warp duplicates the stock warp-0 tree and picks its logical warp's factor.
  const float ss = warp::reduce_sum(lane < kNormThreads / kWarpThreads ? norm_part[lane] : 0.f);
  const float own = __shfl_sync(0xffffffff, ss, warp_id % (kNormThreads / kWarpThreads));
  const float f = math::rsqrt(own / kHidden + p.eps);
  Storage out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto [x, z] = cast<fp32x2_t>(c[i]);
    const auto [wx, wz] = cast<fp32x2_t>(w[i]);
    out[i] = cast<bf16x2_t>(fp32x2_t{x * f * (1.f + wx), z * f * (1.f + wz)});
  }
  gmem.store(p.normalized + off, out);
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
void run(
    tvm::ffi::TensorView block_output,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView normed_residual,
    tvm::ffi::TensorView inject_weight,
    tvm::ffi::TensorView norm_weight,
    tvm::ffi::TensorView combined,
    tvm::ffi::TensorView normalized,
    float eps) {
  using namespace host;
  SymbolicSize m{"num_tokens"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  TensorMatcher({m, kHidden}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(block_output);
  TensorMatcher({m, kRowSize})
      .with_dtype<bf16_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(residual)
      .verify(normed_residual)
      .verify(combined)
      .verify(normalized);
  TensorMatcher({kBranches, kRowSize}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(inject_weight);
  TensorMatcher({kRowSize}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(norm_weight);
  CHECK_HOST(m.unwrap() <= 8) << "hc_combine_norm_sm90 supports up to 8 rows";
  if (m.unwrap() == 0) return;
  const Params p{
      static_cast<const bf16_t*>(block_output.data_ptr()),
      static_cast<const bf16_t*>(residual.data_ptr()),
      static_cast<const bf16_t*>(normed_residual.data_ptr()),
      static_cast<const bf16_t*>(inject_weight.data_ptr()),
      static_cast<const bf16_t*>(norm_weight.data_ptr()),
      static_cast<bf16_t*>(combined.data_ptr()),
      static_cast<bf16_t*>(normalized.data_ptr()),
      eps};
  LaunchKernel(dim3(m.unwrap(), kBranches), kThreads, dev.unwrap())
      .enable_pdl(kUsePDL)(hc_combine_norm_sm90_kernel<kUsePDL>, p);
}

}  // namespace sglang::hc_combine_norm_sm90
