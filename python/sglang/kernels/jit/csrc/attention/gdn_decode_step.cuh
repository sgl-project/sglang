/**
 * \brief One gated delta rule step for one token, with the output gate and all but the scale of the output norm.
 *
 * proj:  [1, 2 * HK * 128 + 2 * HV * 128 + 2 * HV] bf16, laid out as [q, k, v, z, b, a]. q, k and v are post conv.
 * state: [1, HV, 128, 128] fp32 as [value, key], updated in place.
 * A_log, dt_bias: [HV] fp32. norm_weight: [128] fp32.
 *
 *   q = l2norm(q) / sqrt(128), k = l2norm(k)
 *   S = exp(-exp(A_log) * softplus(a + dt_bias)) * S
 *   S = S + sigmoid(b) * (v - S k) k^T,  o = S q
 *   out = o * norm_weight * silu(z), [1, HV * 128] bf16
 *   squares = sum(o^2) over 8 rows, [HV, 16] fp32, from which the consumer scales out by rsqrt(mean(o^2) + eps)
 *
 * Value rows are independent, so each block owns kWarps * 8 rows of one value head and needs no barrier.
 */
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

struct GdnDecodeStepParams {
  const bf16_t* __restrict__ proj;
  const fp32_t* __restrict__ A_log;
  const fp32_t* __restrict__ dt_bias;
  const fp32_t* __restrict__ norm_weight;
  fp32_t* __restrict__ state;
  bf16_t* __restrict__ out;
  fp32_t* __restrict__ squares;
  uint32_t num_k_heads;
  uint32_t num_v_heads;
};

namespace device::gdn_decode_step {

inline constexpr uint32_t kDim = 128;
inline constexpr uint32_t kRows = 8;  // value rows per warp
using fvec_t = AlignedVector<fp32x2_t, 2>;
using bvec_t = AlignedVector<bf16x2_t, 2>;

}  // namespace device::gdn_decode_step

template <uint32_t kWarps, bool kUsePDL>
__global__ void __launch_bounds__(kWarps* device::kWarpThreads)
    gdn_decode_step_kernel(const __grid_constant__ GdnDecodeStepParams params) {
  using namespace device;
  using namespace device::gdn_decode_step;
  constexpr uint32_t kBlocksPerHead = kDim / kRows / kWarps;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t hv = blockIdx.x / kBlocksPerHead;
  const uint32_t part = blockIdx.x % kBlocksPerHead * kWarps + threadIdx.x / kWarpThreads;
  const uint32_t hk = hv / (params.num_v_heads / params.num_k_heads);

  const float rate = expf(params.A_log[hv]);
  const float bias = params.dt_bias[hv];
  const uint32_t row = part * kRows + lane % kRows;
  const float norm = params.norm_weight[row];
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  fp32_t* state = params.state + static_cast<int64_t>(hv) * kDim * kDim + part * kRows * kDim;
  fvec_t s[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r)
    s[r].load(state + r * kDim, lane);
  const uint32_t k_base = params.num_k_heads * kDim;
  const uint32_t v_base = 2 * k_base;
  const uint32_t z_base = v_base + params.num_v_heads * kDim;
  const uint32_t b_base = z_base + params.num_v_heads * kDim;
  const bf16_t z = params.proj[z_base + hv * kDim + row];
  bvec_t qv, kv;
  qv.load(params.proj + hk * kDim, lane);
  kv.load(params.proj + k_base + hk * kDim, lane);
  AlignedVector<bf16x2_t, 4> vv;
  vv.load(params.proj + v_base + hv * kDim, part);
  const float beta = activation::sigmoid(cast<fp32_t>(params.proj[b_base + hv]));
  const float gate = cast<fp32_t>(params.proj[b_base + params.num_v_heads + hv]) + bias;
  const float decay = expf(-rate * (gate > 20.0f ? gate : log1pf(expf(gate))));

  fp32x2_t q[2], k[2];
  float q_sq = 0.0f, k_sq = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    q[j] = cast<fp32x2_t>(qv[j]);
    k[j] = cast<fp32x2_t>(kv[j]);
    q_sq = fmaf(q[j].y, q[j].y, fmaf(q[j].x, q[j].x, q_sq));
    k_sq = fmaf(k[j].y, k[j].y, fmaf(k[j].x, k[j].x, k_sq));
  }
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
  const float q_inv = kScale / sqrtf(warp::reduce_sum(q_sq) + 1e-6f);
  const float k_inv = 1.0f / sqrtf(warp::reduce_sum(k_sq) + 1e-6f);
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    q[j] = {q[j].x * q_inv, q[j].y * q_inv};
    k[j] = {k[j].x * k_inv, k[j].y * k_inv};
  }

  float acc[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    acc[r] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      s[r][j].x *= decay;
      s[r][j].y *= decay;
      acc[r] = fmaf(s[r][j].y, k[j].y, fmaf(s[r][j].x, k[j].x, acc[r]));
    }
  }
  const float pred = warp::reduce_sum_scatter(acc);
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    const auto v2 = cast<fp32x2_t>(vv[r / 2]);
    const float step = beta * ((r % 2 ? v2.y : v2.x) - warp::broadcast(pred, r));
    acc[r] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      s[r][j].x = fmaf(step, k[j].x, s[r][j].x);
      s[r][j].y = fmaf(step, k[j].y, s[r][j].y);
      acc[r] = fmaf(s[r][j].y, q[j].y, fmaf(s[r][j].x, q[j].x, acc[r]));
    }
    s[r].store(state + r * kDim, lane);
  }
  const float o = warp::reduce_sum_scatter(acc);
  if (lane < kRows) {
    params.out[hv * kDim + row] = cast<bf16_t>(o * norm * activation::silu(cast<fp32_t>(z)));
    const float sum = warp::reduce_sum<kRows>(o * o);
    if (lane == 0) params.squares[hv * (kDim / kRows) + part] = sum;
  }
}

template <uint32_t kWarps, bool kUsePDL>
struct GdnDecodeStepKernel {
  static constexpr uint32_t kPartsPerHead = device::gdn_decode_step::kDim / device::gdn_decode_step::kRows;
  static_assert(kPartsPerHead % kWarps == 0, "blocks split a value head evenly");

  static void
  run(const tvm::ffi::TensorView proj,
      const tvm::ffi::TensorView A_log,
      const tvm::ffi::TensorView dt_bias,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView state,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView squares,
      int64_t num_k_heads) {
    using namespace host;
    constexpr int64_t kDim = device::gdn_decode_step::kDim;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto HV = SymbolicSize{"num_v_heads"};
    TensorMatcher({HV}).with_dtype<fp32_t>().with_device(device).verify(A_log);
    TensorMatcher({HV}).with_dtype<fp32_t>().with_device(device).verify(dt_bias);
    TensorMatcher({1, HV, kDim, kDim}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(state);
    const int64_t hv = HV.unwrap();
    CHECK_HOST(num_k_heads > 0 && hv % num_k_heads == 0) << num_k_heads << " key heads for " << hv << " value heads";
    TensorMatcher({1, 2 * num_k_heads * kDim + 2 * hv * kDim + 2 * hv})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(proj);
    TensorMatcher({kDim}).with_dtype<fp32_t>().with_device(device).verify(norm_weight);
    TensorMatcher({1, hv * kDim}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({hv, int64_t{kPartsPerHead}}).with_dtype<fp32_t>().with_device(device).verify(squares);
    const auto params = GdnDecodeStepParams{
        .proj = static_cast<const bf16_t*>(proj.data_ptr()),
        .A_log = static_cast<const fp32_t*>(A_log.data_ptr()),
        .dt_bias = static_cast<const fp32_t*>(dt_bias.data_ptr()),
        .norm_weight = static_cast<const fp32_t*>(norm_weight.data_ptr()),
        .state = static_cast<fp32_t*>(state.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .squares = static_cast<fp32_t*>(squares.data_ptr()),
        .num_k_heads = static_cast<uint32_t>(num_k_heads),
        .num_v_heads = static_cast<uint32_t>(hv),
    };
    LaunchKernel(static_cast<uint32_t>(hv) * kPartsPerHead / kWarps, kWarps * device::kWarpThreads, device.unwrap())
        .enable_pdl(kUsePDL)(gdn_decode_step_kernel<kWarps, kUsePDL>, params);
  }
};

}  // namespace sglang
