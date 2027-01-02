// Fused Blackwell (SM100+) KDA prefill prologue & intra-chunk injection packer.
//
// 1. kda_prologue_fused_kernel:
//    Replaces the 4-op PyTorch gate activation + Triton kda_prologue in one
//    PDL-enabled pass per (chunk, head) with BT = 64, K = 128:
//      - Optional KDA gate activation: g_act = -exp(A_log[h]) * softplus(g + dt_bias[h, k])
//      - Per-chunk cumsum g_cu and total g_last in registers (8 warps x 8 rows x 4 cols)
//      - Emits only the 4 live tensors (g_cu, kR, kgw, qg), dropping dead kL / qg2 / exp(gml).
// 2. kda_pack_m_inj_kernel:
//    Fuses bf16 cast + strided slice copy of (M_kk, M_qk) [T, Hv, 64] into
//    (kL_inj[:, :, :64], qg2_inj[:, :, :64]) [T, Hv, 128] in one PDL-enabled launch.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {

namespace kda_blackwell_prologue {

inline constexpr int32_t kHeadDim = 128;
inline constexpr int32_t kChunkSize = 64;
inline constexpr int32_t kWarps = 8;
inline constexpr int32_t kRowsPerWarp = kChunkSize / kWarps;  // 8
inline constexpr int32_t kColsPerLane = kHeadDim / 32;        // 4

struct PrologueParams {
  const bf16_t* __restrict__ q;
  const bf16_t* __restrict__ k;
  const void* __restrict__ g;
  const void* __restrict__ a_log;
  const void* __restrict__ dt_bias;
  bf16_t* __restrict__ kR;
  bf16_t* __restrict__ kgw;
  bf16_t* __restrict__ qg;
  float* __restrict__ g_cu;
  const void* __restrict__ cu_seqlens;
  const int32_t* __restrict__ chunk_indices;
  int64_t q_s0, q_s1;
  int64_t k_s0, k_s1;
  int64_t g_s0, g_s1;
  int64_t out_s0, out_s1;
  float scale;
  int32_t num_heads;
  bool a_log_is_bf16;
  bool dt_bias_is_bf16;
};

template <bool kHasGateAct, bool kHasDtBias, bool kGIsFp32, bool kCuIsI64, bool kUsePDL>
__global__ __launch_bounds__(256) void kda_prologue_fused_kernel(const __grid_constant__ PrologueParams p) {
  using namespace device;
  using bf16_v4 = AlignedVector<bf16_t, kColsPerLane>;
  using f32_v4 = AlignedVector<float, kColsPerLane>;

  __shared__ float4 s_warp_sum[kWarps][32];

  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
  const int32_t col4 = lane * kColsPerLane;

  // Prefetch chunk metadata and static gate parameters ahead of PDL wait.
  const int32_t seq_id = p.chunk_indices[chunk * 2 + 0];
  const int32_t chunk_id = p.chunk_indices[chunk * 2 + 1];
  const int64_t bos = kCuIsI64 ? static_cast<const int64_t*>(p.cu_seqlens)[seq_id]
                               : static_cast<int64_t>(static_cast<const int32_t*>(p.cu_seqlens)[seq_id]);
  const int64_t eos = kCuIsI64 ? static_cast<const int64_t*>(p.cu_seqlens)[seq_id + 1]
                               : static_cast<int64_t>(static_cast<const int32_t*>(p.cu_seqlens)[seq_id + 1]);
  const int64_t off_t = bos + static_cast<int64_t>(chunk_id) * kChunkSize;

  float neg_exp_a = 1.0f;
  float b4[kColsPerLane] = {0.f, 0.f, 0.f, 0.f};
  if constexpr (kHasGateAct) {
    const float alog_v = p.a_log_is_bf16 ? static_cast<float>(static_cast<const bf16_t*>(p.a_log)[head])
                                         : static_cast<const float*>(p.a_log)[head];
    neg_exp_a = -expf(alog_v);
    if constexpr (kHasDtBias) {
      const int64_t bias_off = static_cast<int64_t>(head) * kHeadDim + col4;
      if (p.dt_bias_is_bf16) {
        bf16_v4 bv;
        bv.load(static_cast<const bf16_t*>(p.dt_bias) + bias_off, 0);
#pragma unroll
        for (int u = 0; u < kColsPerLane; ++u) {
          b4[u] = static_cast<float>(bv[u]);
        }
      } else {
        f32_v4 bv;
        bv.load(static_cast<const float*>(p.dt_bias) + bias_off, 0);
#pragma unroll
        for (int u = 0; u < kColsPerLane; ++u) {
          b4[u] = bv[u];
        }
      }
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const int64_t t_base = off_t + static_cast<int64_t>(warp) * kRowsPerWarp;
  const int64_t rem_rows = eos - t_base;
  const int32_t valid_rows =
      rem_rows <= 0 ? 0 : (rem_rows >= kRowsPerWarp ? kRowsPerWarp : static_cast<int32_t>(rem_rows));
  const int64_t g_head_col = static_cast<int64_t>(head) * p.g_s1 + col4;

  float4 g_loc[kRowsPerWarp];
  float acc[kColsPerLane] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int32_t i = 0; i < kRowsPerWarp; ++i) {
    if (i < valid_rows) {
      const int64_t g_idx = (t_base + i) * p.g_s0 + g_head_col;
      float gv[kColsPerLane];
      if constexpr (kGIsFp32) {
        f32_v4 g_raw;
        g_raw.load(static_cast<const float*>(p.g) + g_idx, 0);
#pragma unroll
        for (int u = 0; u < kColsPerLane; ++u) {
          gv[u] = g_raw[u];
        }
      } else {
        bf16_v4 g_raw;
        g_raw.load(static_cast<const bf16_t*>(p.g) + g_idx, 0);
#pragma unroll
        for (int u = 0; u < kColsPerLane; ++u) {
          gv[u] = static_cast<float>(g_raw[u]);
        }
      }
#pragma unroll
      for (int u = 0; u < kColsPerLane; ++u) {
        if constexpr (kHasGateAct) {
          const float x = gv[u] + b4[u];
          const float sp = (x > 20.0f) ? x : log1pf(expf(x));
          gv[u] = neg_exp_a * sp;
        }
        acc[u] += gv[u];
      }
    }
    g_loc[i] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  }
  s_warp_sum[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();

  float pref[kColsPerLane] = {0.f, 0.f, 0.f, 0.f};
  float tot[kColsPerLane] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const float4 ws = s_warp_sum[w][lane];
    if (w < warp) {
      pref[0] += ws.x;
      pref[1] += ws.y;
      pref[2] += ws.z;
      pref[3] += ws.w;
    }
    tot[0] += ws.x;
    tot[1] += ws.y;
    tot[2] += ws.z;
    tot[3] += ws.w;
  }

  const int64_t q_head_col = static_cast<int64_t>(head) * p.q_s1 + col4;
  const int64_t k_head_col = static_cast<int64_t>(head) * p.k_s1 + col4;
  const int64_t out_head_col = static_cast<int64_t>(head) * p.out_s1 + col4;

#pragma unroll
  for (int32_t i = 0; i < kRowsPerWarp; ++i) {
    if (i >= valid_rows) break;
    const int64_t row = t_base + i;
    bf16_v4 qv, kv;
    qv.load(p.q + row * p.q_s0 + q_head_col, 0);
    kv.load(p.k + row * p.k_s0 + k_head_col, 0);

    f32_v4 gcu_v;
    bf16_v4 kR_v, kgw_v, qg_v;
    const float gl[kColsPerLane] = {g_loc[i].x, g_loc[i].y, g_loc[i].z, g_loc[i].w};
#pragma unroll
    for (int u = 0; u < kColsPerLane; ++u) {
      const float gcu = pref[u] + gl[u];
      const float e_gcu = expf(gcu);
      const float e_lmg = expf(tot[u] - gcu);
      const float qf = static_cast<float>(qv[u]);
      const float kf = static_cast<float>(kv[u]);
      gcu_v[u] = gcu;
      kR_v[u] = DTypeTrait<bf16_t>::from(kf * e_lmg);
      kgw_v[u] = DTypeTrait<bf16_t>::from(kf * e_gcu);
      qg_v[u] = DTypeTrait<bf16_t>::from(p.scale * qf * e_gcu);
    }
    const int64_t out_idx = row * p.out_s0 + out_head_col;
    gcu_v.store(p.g_cu + out_idx, 0);
    kR_v.store(p.kR + out_idx, 0);
    kgw_v.store(p.kgw + out_idx, 0);
    qg_v.store(p.qg + out_idx, 0);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kMIsFp32, bool kUsePDL>
__global__ __launch_bounds__(256) void kda_pack_m_inj_kernel(
    const void* __restrict__ m_kk,
    const void* __restrict__ m_qk,
    bf16_t* __restrict__ kl_inj,
    bf16_t* __restrict__ qg2_inj,
    int64_t total_rows) {
  using namespace device;
  using f32_v8 = AlignedVector<float, 8>;
  using bf16_v8 = AlignedVector<bf16_t, 8>;

  PDLWaitPrimary<kUsePDL>();

  const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t row = idx8 >> 3;
  const int32_t c8 = static_cast<int32_t>(idx8 & 7);
  if (row < total_rows) {
    const int64_t src_off = row * 64 + c8 * 8;
    const int64_t dst_off = row * 128 + c8 * 8;
    bf16_v8 oa, ob;
    if constexpr (kMIsFp32) {
      f32_v8 a, b;
      a.load(static_cast<const float*>(m_kk) + src_off, 0);
      b.load(static_cast<const float*>(m_qk) + src_off, 0);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        oa[u] = DTypeTrait<bf16_t>::from(a[u]);
        ob[u] = DTypeTrait<bf16_t>::from(b[u]);
      }
    } else {
      oa.load(static_cast<const bf16_t*>(m_kk) + src_off, 0);
      ob.load(static_cast<const bf16_t*>(m_qk) + src_off, 0);
    }
    oa.store(kl_inj + dst_off, 0);
    ob.store(qg2_inj + dst_off, 0);
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace kda_blackwell_prologue

template <bool kUsePDL>
struct KdaBlackwellPrologueKernel {
  static void run_prologue(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView g,
      const tvm::ffi::Optional<tvm::ffi::TensorView> a_log,
      const tvm::ffi::Optional<tvm::ffi::TensorView> dt_bias,
      const tvm::ffi::TensorView kR,
      const tvm::ffi::TensorView kgw,
      const tvm::ffi::TensorView qg,
      const tvm::ffi::TensorView g_cu,
      const tvm::ffi::TensorView cu_seqlens,
      const tvm::ffi::TensorView chunk_indices,
      const float scale,
      const int64_t num_chunks) {
    using namespace host;
    using namespace kda_blackwell_prologue;

    auto T = SymbolicSize{"T"};
    auto Hv = SymbolicSize{"Hv"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, Hv, kHeadDim}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(device_).verify(q);
    TensorMatcher({T, Hv, kHeadDim}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(device_).verify(k);
    auto g_dtype = SymbolicDType{};
    TensorMatcher({T, Hv, kHeadDim})
        .with_strides({-1, -1, 1})
        .with_dtype<float, bf16_t>(g_dtype)
        .with_device(device_)
        .verify(g);
    TensorMatcher({T, Hv, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(kR);
    TensorMatcher({T, Hv, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(kgw);
    TensorMatcher({T, Hv, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(qg);
    TensorMatcher({T, Hv, kHeadDim}).with_dtype<float>().with_device(device_).verify(g_cu);
    auto cu_dtype = SymbolicDType{};
    TensorMatcher({-1}).with_dtype<int32_t, int64_t>(cu_dtype).with_device(device_).verify(cu_seqlens);
    TensorMatcher({-1, 2}).with_dtype<int32_t>().with_device(device_).verify(chunk_indices);

    const bool has_gate_act = a_log.has_value();
    const bool has_dt_bias = has_gate_act && dt_bias.has_value();
    const void* a_log_ptr = nullptr;
    const void* dt_bias_ptr = nullptr;
    bool a_log_is_bf16 = false;
    bool dt_bias_is_bf16 = false;

    if (has_gate_act) {
      auto alog_dt = SymbolicDType{};
      TensorMatcher({Hv}).with_dtype<float, bf16_t>(alog_dt).with_device(device_).verify(a_log.value());
      a_log_ptr = a_log.value().data_ptr();
      a_log_is_bf16 = alog_dt.is_type<bf16_t>();
      if (has_dt_bias) {
        const auto& b = dt_bias.value();
        RuntimeCheck(b.is_contiguous(), "dt_bias must be contiguous");
        RuntimeCheck(b.numel() == Hv.unwrap() * kHeadDim, "dt_bias must have Hv * 128 elements");
        const auto bdt = b.dtype();
        RuntimeCheck(
            (bdt.code == kDLFloat && bdt.bits == 32) || (bdt.code == kDLBfloat && bdt.bits == 16),
            "dt_bias must be float32 or bfloat16");
        dt_bias_ptr = b.data_ptr();
        dt_bias_is_bf16 = (bdt.code == kDLBfloat);
      }
    }

    if (T.unwrap() == 0 || num_chunks <= 0) return;

    const auto aligned8 = [](const void* ptr, int64_t s0, int64_t s1, int64_t elem_bytes) {
      return (reinterpret_cast<uintptr_t>(ptr) % (4 * elem_bytes) == 0) && (s0 % 4 == 0) && (s1 % 4 == 0);
    };
    const int64_t g_eb = g_dtype.is_type<float>() ? 4 : 2;
    RuntimeCheck(aligned8(q.data_ptr(), q.stride(0), q.stride(1), 2), "q must be 8B-aligned for vec4 loads");
    RuntimeCheck(aligned8(k.data_ptr(), k.stride(0), k.stride(1), 2), "k must be 8B-aligned for vec4 loads");
    RuntimeCheck(aligned8(g.data_ptr(), g.stride(0), g.stride(1), g_eb), "g must be aligned for vec4 loads");

    const PrologueParams p{
        .q = static_cast<const bf16_t*>(q.data_ptr()),
        .k = static_cast<const bf16_t*>(k.data_ptr()),
        .g = g.data_ptr(),
        .a_log = a_log_ptr,
        .dt_bias = dt_bias_ptr,
        .kR = static_cast<bf16_t*>(kR.data_ptr()),
        .kgw = static_cast<bf16_t*>(kgw.data_ptr()),
        .qg = static_cast<bf16_t*>(qg.data_ptr()),
        .g_cu = static_cast<float*>(g_cu.data_ptr()),
        .cu_seqlens = cu_seqlens.data_ptr(),
        .chunk_indices = static_cast<const int32_t*>(chunk_indices.data_ptr()),
        .q_s0 = q.stride(0),
        .q_s1 = q.stride(1),
        .k_s0 = k.stride(0),
        .k_s1 = k.stride(1),
        .g_s0 = g.stride(0),
        .g_s1 = g.stride(1),
        .out_s0 = kR.stride(0),
        .out_s1 = kR.stride(1),
        .scale = scale,
        .num_heads = static_cast<int32_t>(Hv.unwrap()),
        .a_log_is_bf16 = a_log_is_bf16,
        .dt_bias_is_bf16 = dt_bias_is_bf16,
    };

    const bool g_fp32 = g_dtype.is_type<float>();
    const bool cu_i64 = cu_dtype.is_type<int64_t>();
    const auto dispatch = [&]<bool kGate, bool kBias, bool kGFp32>() {
      const auto kernel = cu_i64 ? kda_prologue_fused_kernel<kGate, kBias, kGFp32, true, kUsePDL>
                                 : kda_prologue_fused_kernel<kGate, kBias, kGFp32, false, kUsePDL>;
      LaunchKernel({static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(Hv.unwrap())}, 256, device_.unwrap())
          .enable_pdl(kUsePDL)(kernel, p);
    };

    if (has_gate_act) {
      if (has_dt_bias) {
        if (g_fp32) {
          dispatch.template operator()<true, true, true>();
        } else {
          dispatch.template operator()<true, true, false>();
        }
      } else {
        if (g_fp32) {
          dispatch.template operator()<true, false, true>();
        } else {
          dispatch.template operator()<true, false, false>();
        }
      }
    } else {
      if (g_fp32) {
        dispatch.template operator()<false, false, true>();
      } else {
        dispatch.template operator()<false, false, false>();
      }
    }
  }

  static void run_pack_m_inj(
      const tvm::ffi::TensorView m_kk,
      const tvm::ffi::TensorView m_qk,
      const tvm::ffi::TensorView kl_inj,
      const tvm::ffi::TensorView qg2_inj) {
    using namespace host;
    using namespace kda_blackwell_prologue;

    auto T = SymbolicSize{"T"};
    auto Hv = SymbolicSize{"Hv"};
    auto m_dtype = SymbolicDType{};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, Hv, 64}).with_dtype<float, bf16_t>(m_dtype).with_device(device_).verify(m_kk);
    TensorMatcher({T, Hv, 64}).with_dtype<float, bf16_t>(m_dtype).with_device(device_).verify(m_qk);
    TensorMatcher({T, Hv, 128}).with_dtype<bf16_t>().with_device(device_).verify(kl_inj);
    TensorMatcher({T, Hv, 128}).with_dtype<bf16_t>().with_device(device_).verify(qg2_inj);

    const int64_t total_rows = T.unwrap() * Hv.unwrap();
    if (total_rows == 0) return;

    const auto kernel =
        m_dtype.is_type<float>() ? kda_pack_m_inj_kernel<true, kUsePDL> : kda_pack_m_inj_kernel<false, kUsePDL>;
    const uint32_t blocks = static_cast<uint32_t>(div_ceil(total_rows * 8, static_cast<int64_t>(256)));
    LaunchKernel(blocks, 256, device_.unwrap())
        .enable_pdl(kUsePDL)(
            kernel,
            m_kk.data_ptr(),
            m_qk.data_ptr(),
            static_cast<bf16_t*>(kl_inj.data_ptr()),
            static_cast<bf16_t*>(qg2_inj.data_ptr()),
            total_rows);
  }
};

}  // namespace sglang
