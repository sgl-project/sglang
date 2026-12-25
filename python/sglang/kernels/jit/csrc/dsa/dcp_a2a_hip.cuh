// Fused DCP8 XGMI pull all-to-all + LSE combine on ROCm (wave64).
//
// Replaces dcp_pack_a2a_send + RCCL all_to_all_single + dcp_lse_combine_triton
// with one HIP-graph-capturable kernel:
//   1. 64 CTAs x 512 threads (co-residency verified against multiProcessorCount)
//      copy local cp_out + cp_lse slices into local cached IPC memory (self_data).
//   2. One CTA-level release/acquire barrier across the 8 peers using uncached
//      flags in aiter CustomAllreduce's meta buffer tail (all ranks execute on
//      their serialized model-runner stream in lockstep).
//   3. Each wave pulls the 7 remote peers' slices over XGMI in rotated order
//      with pre-normalized LSE weights and zero-weight NaN masking.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <custom_all_reduce.cuh>

#ifndef USE_ROCM
#error "dsa/dcp_a2a_hip.cuh is a wave64 (ROCm) kernel"
#endif

namespace sglang {
namespace dcp_a2a_hip {

inline constexpr int kWorld = 8;
inline constexpr int kWave = 64;
inline constexpr int kThreads = 512;
inline constexpr int kWaves = kThreads / kWave;  // 8 waves per CTA
inline constexpr int kBlocks = 64;
inline constexpr int kMaxSlots = 4608;
inline constexpr int kMaxD = 512;
// Local layout in data[src_rank]: [2 epochs][kWorld dst_ranks][kMaxSlots][kMaxVecsPerSlot]
inline constexpr int kMaxVecsPerSlot = kMaxD / 8 + 1;  // 65 uint4 = 1040 B
inline constexpr int64_t kEpochVecs = int64_t{kWorld} * kMaxSlots * kMaxVecsPerSlot;

struct Params {
  const uint4* __restrict__ cp_out;  // [B, kWorld * H_local, D/8]
  const float* __restrict__ cp_lse;  // [B, kWorld * H_local]
  uint4* __restrict__ out;           // [B, H_local, D/8]
  uint4* data[kWorld];               // cached IPC buffers
  uint4* self_data;
  uint32_t* flags[kWorld];  // uncached IPC flags: [kBlocks][kWorld] uint32
  const uint32_t* self_flags;
  int32_t* __restrict__ epochs;  // [kBlocks], rank-local
  int32_t batch_size;
  int32_t h_local;
  int32_t rank;
};

SGL_DEVICE float sanitize_lse(float v) {
  return (isnan(v) || (isinf(v) && v > 0.0f)) ? -INFINITY : v;
}

SGL_DEVICE uint32_t next_flag(const int32_t* epochs, int bid) {
  const uint32_t f = static_cast<uint32_t>(epochs[bid]) + 1u;
  return f == 0u ? 2u : f;
}

SGL_DEVICE void unpack_bf16x8(uint4 w, float out[8]) {
  const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(ws[i] << 16);
    out[2 * i + 1] = __uint_as_float(ws[i] & 0xFFFF0000u);
  }
}

SGL_DEVICE uint16_t float_to_bf16_rne(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return (u & 0x007FFFFFu) ? static_cast<uint16_t>((u >> 16) | 0x0040u) : static_cast<uint16_t>(u >> 16);
  }
  const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + bias) >> 16);
}

SGL_DEVICE uint4 pack_bf16x8(const float a[8]) {
  uint32_t ws[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = float_to_bf16_rne(a[2 * i]);
    const uint32_t hi = float_to_bf16_rne(a[2 * i + 1]);
    ws[i] = lo | (hi << 16);
  }
  return make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

template <int kHeadDim, bool kIsBaseE>
__global__ __launch_bounds__(kThreads) void dcp_a2a_lse_kernel(const Params p) {
  constexpr int kDataVecs = kHeadDim / 8;  // 16 (D=128) or 64 (D=512)
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int total_slots = p.batch_size * p.h_local;
  const int h_total = kWorld * p.h_local;

  const uint32_t flag = next_flag(p.epochs, bid);
  const int64_t half_off = static_cast<int64_t>(flag & 1u) * kEpochVecs;

  // Phase 1: write local cp_out + cp_lse for remote dst_rank != p.rank into own local IPC buffer.
  for (int slot = bid * kWaves + wave; slot < total_slots; slot += kBlocks * kWaves) {
    const int b = slot / p.h_local;
    const int hl = slot % p.h_local;
#pragma unroll
    for (int dst_rank = 0; dst_rank < kWorld; ++dst_rank) {
      if (dst_rank != p.rank) {
        const int h_global = dst_rank * p.h_local + hl;
        const int64_t in_row = (static_cast<int64_t>(b) * h_total + h_global) * kDataVecs;
        uint4* dst = p.self_data + half_off + (static_cast<int64_t>(dst_rank) * kMaxSlots + slot) * kMaxVecsPerSlot;
        if (lane < kDataVecs) {
          dst[lane] = p.cp_out[in_row + lane];
        }
        if (lane == 0) {
          const float lse_val = p.cp_lse[static_cast<int64_t>(b) * h_total + h_global];
          dst[kDataVecs] = make_uint4(__float_as_uint(lse_val), 0u, 0u, 0u);
        }
      }
    }
  }

  // Synchronize waves in CTA, then release/acquire barrier across 8 peers for CTA `bid`.
  __syncthreads();
  if (tid < kWorld && tid != p.rank) {
    __hip_atomic_store(&p.flags[tid][bid * kWorld + p.rank], flag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint32_t* fp = &p.self_flags[bid * kWorld + tid];
    // 100 MHz gfx950 wall clock -> 60 s bounded wait prevents infinite hang on peer failure.
    constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (static_cast<int32_t>(__hip_atomic_load(fp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - flag) < 0) {
      if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) {
        __builtin_trap();
      }
    }
  }
  __syncthreads();

  // Phase 2: pull 7 remote peers' slices over XGMI in rotated order with pre-normalized LSE weights.
  const int64_t my_dst_off = half_off + static_cast<int64_t>(p.rank) * kMaxSlots * kMaxVecsPerSlot;
  for (int slot = bid * kWaves + wave; slot < total_slots; slot += kBlocks * kWaves) {
    const int b = slot / p.h_local;
    const int hl = slot % p.h_local;
    const int self_h_global = p.rank * p.h_local + hl;
    const int64_t slot_vec_off = my_dst_off + static_cast<int64_t>(slot) * kMaxVecsPerSlot;

    float lse_lane = -INFINITY;
    if (lane < kWorld) {
      if (lane == p.rank) {
        lse_lane = sanitize_lse(p.cp_lse[static_cast<int64_t>(b) * h_total + self_h_global]);
      } else {
        const uint4 hdr = p.data[lane][slot_vec_off + kDataVecs];
        lse_lane = sanitize_lse(__uint_as_float(hdr.x));
      }
    }

    float lse_max = lse_lane;
    lse_max = fmaxf(lse_max, __shfl_xor(lse_max, 1, kWave));
    lse_max = fmaxf(lse_max, __shfl_xor(lse_max, 2, kWave));
    lse_max = fmaxf(lse_max, __shfl_xor(lse_max, 4, kWave));
    lse_max = __shfl(lse_max, 0, kWave);
    if (lse_max == -INFINITY) {
      lse_max = 0.0f;
    }

    // Pure FP32 pre-normalized LSE weights + rotated XGMI pulls (matches Triton LSE combine).
    float w_lane = 0.0f;
    if (lane < kWorld && isfinite(lse_lane)) {
      const float centered = lse_lane - lse_max;
      w_lane = kIsBaseE ? expf(centered) : exp2f(centered);
    }
    float weights[kWorld];
    float weight_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const float wr = __shfl(w_lane, r, kWave);
      weights[r] = wr;
      weight_sum += wr;
    }
    const float inv_denom = 1.0f / fmaxf(weight_sum, 1.0f);
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      weights[r] *= inv_denom;
    }

    if (lane < kDataVecs) {
      const int64_t self_in_row = (static_cast<int64_t>(b) * h_total + self_h_global) * kDataVecs;
      const int64_t out_row = static_cast<int64_t>(slot) * kDataVecs;
      // Issue all 7 remote XGMI pulls + local load into compile-time-indexed VGPRs (zero scratch spill)
      // so all 7 peer links overlap in one round-trip; zero-weight checks mask NaN ranks.
      const uint4 self_val = p.cp_out[self_in_row + lane];
      uint4 rem[kWorld - 1];
#pragma unroll
      for (int step = 1; step < kWorld; ++step) {
        const int r = (p.rank + step) & (kWorld - 1);
        rem[step - 1] = p.data[r][slot_vec_off + lane];
      }
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      {
        const float wr = weights[p.rank];
        if (wr != 0.0f) {
          float vals[8];
          unpack_bf16x8(self_val, vals);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            acc[k] = fmaf(vals[k], wr, acc[k]);
          }
        }
      }
#pragma unroll
      for (int step = 1; step < kWorld; ++step) {
        const int r = (p.rank + step) & (kWorld - 1);
        const float wr = weights[r];
        if (wr != 0.0f) {
          float vals[8];
          unpack_bf16x8(rem[step - 1], vals);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            acc[k] = fmaf(vals[k], wr, acc[k]);
          }
        }
      }
      p.out[out_row + lane] = pack_bf16x8(acc);
    }
  }

  if (tid == 0) {
    p.epochs[bid] = static_cast<int32_t>(flag);
  }
}

struct DcpA2aLseKernel {
  static void
  run(tvm::ffi::TensorView cp_out,
      tvm::ffi::TensorView cp_lse,
      tvm::ffi::TensorView out,
      int64_t comm,
      tvm::ffi::TensorView data_ptrs,
      tvm::ffi::TensorView epochs,
      bool is_lse_base_on_e) {
    using namespace host;
    auto B = SymbolicSize{"B"};
    auto H_total = SymbolicSize{"H_total"};
    auto H_local = SymbolicSize{"H_local"};
    auto D = SymbolicSize{"D"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA, kDLROCM>();

    TensorMatcher({B, H_total, D}).with_dtype<__hip_bfloat16>().with_device(device).verify(cp_out);
    TensorMatcher({B, H_total}).with_dtype<float>().with_device(device).verify(cp_lse);
    TensorMatcher({B, H_local, D}).with_dtype<__hip_bfloat16>().with_device(device).verify(out);
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device<kDLCPU>().verify(data_ptrs);
    TensorMatcher({kBlocks}).with_dtype<int32_t>().with_device(device).verify(epochs);

    const int64_t batch_size = B.unwrap();
    const int64_t h_local = H_local.unwrap();
    const int64_t head_dim = D.unwrap();
    RuntimeCheck(H_total.unwrap() == kWorld * h_local, "H_total must equal 8 * H_local");
    RuntimeCheck(
        batch_size > 0 && h_local > 0 && batch_size * h_local <= kMaxSlots, "B * H_local out of DCP IPC buffer range");
    RuntimeCheck(head_dim == 128 || head_dim == 512, "head_dim must be 128 or 512");
    RuntimeCheck(reinterpret_cast<uintptr_t>(cp_out.data_ptr()) % 16 == 0, "cp_out must be 16B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "out must be 16B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(cp_lse.data_ptr()) % 4 == 0, "cp_lse must be 4B aligned");

    const DLDevice dev = device.unwrap();
    int cu_count = 0;
    RuntimeCheck(
        hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, dev.device_id) == hipSuccess &&
            cu_count >= kBlocks,
        "DCP IPC a2a requires at least kBlocks CUs for co-residency");
    const char* hsa_mask = std::getenv("HSA_CU_MASK");
    RuntimeCheck(
        hsa_mask == nullptr || hsa_mask[0] == '\0',
        "DCP IPC a2a requires unmasked HSA_CU_MASK for 64-block co-residency");
    const auto stream = static_cast<hipStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    const uint32_t mask_words = static_cast<uint32_t>((cu_count + 31) / 32);
    int active_cus = 0;
    if (mask_words <= 32) {
      uint32_t cu_mask[32] = {};
      if (hipExtStreamGetCUMask(stream, mask_words, cu_mask) == hipSuccess) {
        for (uint32_t w = 0; w < mask_words; ++w) {
          uint32_t word = cu_mask[w];
          const int rem = cu_count - static_cast<int>(w * 32);
          if (rem < 32) word &= (1u << rem) - 1u;
          active_cus += __builtin_popcount(word);
        }
      }
    }
    RuntimeCheck(active_cus >= kBlocks, "DCP IPC a2a requires at least kBlocks active CUs on the launch stream");

    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    RuntimeCheck(communicator->world_size_ == kWorld, "DCP IPC a2a requires world_size == 8");

    const auto* dptrs = static_cast<const int64_t*>(data_ptrs.data_ptr());
    Params params{
        .cp_out = static_cast<const uint4*>(cp_out.data_ptr()),
        .cp_lse = static_cast<const float*>(cp_lse.data_ptr()),
        .out = static_cast<uint4*>(out.data_ptr()),
        .data = {},
        .self_data = nullptr,
        .flags = {},
        .self_flags = nullptr,
        .epochs = static_cast<int32_t*>(epochs.data_ptr()),
        .batch_size = static_cast<int32_t>(batch_size),
        .h_local = static_cast<int32_t>(h_local),
        .rank = communicator->rank_,
    };
    for (int i = 0; i < kWorld; ++i) {
      params.data[i] = reinterpret_cast<uint4*>(dptrs[i]);
      params.flags[i] =
          reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(communicator->sg_.signals[i]) + sizeof(aiter::Signal));
    }
    params.self_data = params.data[communicator->rank_];
    params.self_flags = params.flags[communicator->rank_];

    const dim3 grid(kBlocks);
    const dim3 block(kThreads);
    if (head_dim == 128) {
      if (is_lse_base_on_e) {
        LaunchKernel(grid, block, dev)(dcp_a2a_lse_kernel<128, true>, params);
      } else {
        LaunchKernel(grid, block, dev)(dcp_a2a_lse_kernel<128, false>, params);
      }
    } else {
      if (is_lse_base_on_e) {
        LaunchKernel(grid, block, dev)(dcp_a2a_lse_kernel<512, true>, params);
      } else {
        LaunchKernel(grid, block, dev)(dcp_a2a_lse_kernel<512, false>, params);
      }
    }
  }
};

}  // namespace dcp_a2a_hip
}  // namespace sglang
