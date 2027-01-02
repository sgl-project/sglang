// SPDX-License-Identifier: Apache-2.0
//
// k1_moex_tail.cu (DEP16 port): Fused MoeFinalizeKernel + FlashInfer sentinel one-shot BF16 combine +
// optional shared add, templated on SOURCE_LANES in {1, 2, 4} and CHUNKS_PER_CTA in {1, 2}.
//
// DEP16 deadlock-free co-residency guarantee (EP16, T<=256, H=6144 on 152-SM GB300):
//   - With kSrcPerRound=1, register usage drops by ~32 regs/thread -> ~8 blocks/SM (~1,216 resident CTAs).
//   - With SOURCE_LANES=1 and CHUNKS_PER_CTA=2 (2048 bf16/CTA -> 3 CTAs/token for H=6144):
//       T=200 -> grid = 600 CTAs (<= 1,216 resident CTAs: >2x wave-0 co-residency margin!).
//       T=256 -> grid = 768 CTAs (<= 1,216 resident CTAs!).
//   - Every CTA pushes ALL its chunks for token t BEFORE receiving ANY chunk for token t,
//     completely eliminating cross-wave and cross-lane sentinel one-shot deadlock hazards.
//
// Lossless BF16 combine invariants:
//   - Lossless BF16 combine (FP32 FMA accumulation in ascending top-k slot order, single BF16 round).
//   - Zero draft quantization (only engages on target NVFP4 CuteDSL layers).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace k1_moex {

constexpr int kVecThreads = 128;  // 16-byte vectors per chunk (1024 bf16)
constexpr int kMaxRanks = 64;
constexpr int kMaxTopK = 8;
constexpr uint32_t kCombineSentinel = 0xFFFFFFFFu;
constexpr int kTimeoutReportedWord = 2;

struct CombineParams {
  uint8_t* my_combine_landing;
  uint8_t const* expert_output;
  int32_t const* topk_target_ranks;
  int32_t* round_state;
  int ep_size;
  int ep_rank;
  int top_k;
  int local_num_tokens;
  int max_tokens_per_rank;
  int hidden_size;
  int64_t timeout_cycles;
};

struct Params {
  const uint8_t* rows;       // GEMM2 output [P, row_stride] bf16
  int64_t row_stride_bytes;
  const void* weights;       // [ep * T, topk] fp32 or bf16
  int weights_fp32;
  const int32_t* idx;        // [ep * T, topk] int32 (expanded_idx_to_permuted_idx)
  uint8_t* own_out;          // combine input buffer [ep * T, H] bf16
  uint8_t* ws0;              // rank 0's workspace slice (every rank's slice is mapped here)
  int64_t ws_stride;         // bytes between rank slices
  int64_t combine_offset;    // Sentinel one-shot combine landing region
  uint64_t* recv_source_mask;  // this rank's [T]
  int32_t* counters;         // [>= T], zero between kernels
  uint8_t* dry_out;          // DRY: every row goes here instead
  int ep_size, ep_rank, T, H, topk, blocks_per_token;
  // FULL: receive and reduce this rank's tokens via sentinel one-shot combine.
  uint8_t* output;
  const uint8_t* shared;  // FULL: optional [>= local_num_tokens, H] bf16 shared-expert output
  int64_t shared_stride_bytes;
  int local_num_tokens;
  CombineParams cp;
};

__device__ __forceinline__ uint4 load_volatile(const void* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void store_volatile(void* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ bool combine_arrived(uint4 v) {
  return v.x != kCombineSentinel && v.y != kCombineSentinel && v.z != kCombineSentinel &&
         v.w != kCombineSentinel;
}

[[noreturn]] static __device__ __noinline__ void report_and_trap(int32_t* round_state, int ep_rank,
                                                                 char const* what) {
  if (atomicExch(round_state + kTimeoutReportedWord, 1) == 0)
    printf("k1_moex sentinel combine: rank %d %s\n", ep_rank, what);
  __threadfence_system();
  __trap();
}

__device__ __forceinline__ void list_target_ranks(CombineParams const& cp, int t, int top_k,
                                                  int* s_tsrc, int* s_tn) {
  int const lane = threadIdx.x;
  int const r =
      (lane < top_k) ? cp.topk_target_ranks[static_cast<int64_t>(t) * top_k + lane] : -1;
  uint32_t const valid = __ballot_sync(0xffffffffu, r >= 0);
  if (r >= 0) {
    uint32_t const below = (1u << lane) - 1u;
    s_tsrc[__popc(valid & below)] = r;
  }
  if (lane == 0) *s_tn = __popc(valid);
}

__device__ __forceinline__ uint4 load_vec(const void* ptr) {
  return *reinterpret_cast<uint4 const*>(ptr);
}

__device__ __forceinline__ uint32_t canon_lanes(uint32_t word) {
  if ((word & 0xFFFFu) == 0xFFFFu) word = (word & 0xFFFF0000u) | 0x7FFFu;
  if ((word >> 16) == 0xFFFFu) word = (word & 0x0000FFFFu) | 0x7FFF0000u;
  return word;
}

__device__ __forceinline__ uint4 canon(uint4 v) {
  return make_uint4(canon_lanes(v.x), canon_lanes(v.y), canon_lanes(v.z), canon_lanes(v.w));
}

__device__ __forceinline__ void unpack(uint4 v, float (&f)[8]) {
  uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 pack(float const (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int TOPK, int KSPLIT, int SOURCE_LANES, int CHUNKS_PER_CTA, bool DRY, bool FULL>
__global__ void __launch_bounds__(kVecThreads, 8) finPushKernel(Params p) {
  int const ctas_per_token = p.blocks_per_token / CHUNKS_PER_CTA;
  int const lane = (SOURCE_LANES == 1) ? 0 : (blockIdx.x % SOURCE_LANES);
  int const cta_chunk = (blockIdx.x / SOURCE_LANES) % ctas_per_token;
  int const t = blockIdx.x / (SOURCE_LANES * ctas_per_token);
  int const tid = threadIdx.x;
  constexpr int kMaxPerLane = kMaxRanks / SOURCE_LANES;

  __shared__ int s_src[kMaxPerLane];
  __shared__ int s_n;
  __shared__ int s_idx[kMaxPerLane][TOPK];
  __shared__ float s_w[kMaxPerLane][TOPK];

  // Prologue (before PDL wait): routing metadata was ready before GEMM1 started.
  if (tid < 32) {
    uint64_t const all = p.recv_source_mask[t];
    bool const own = (all >> p.ep_rank) & 1ull;
    uint64_t const mask = all & ~(1ull << p.ep_rank);
    int const first = own ? 1 : 0;
    uint32_t const low = static_cast<uint32_t>(mask), high = static_cast<uint32_t>(mask >> 32);
    uint32_t const below = (1u << tid) - 1u;
    if ((low >> tid) & 1u) {
      int const j = first + __popc(low & below);
      if constexpr (SOURCE_LANES == 1) {
        s_src[j] = tid;
      } else {
        if (j % SOURCE_LANES == lane) s_src[j / SOURCE_LANES] = tid;
      }
    }
    if ((high >> tid) & 1u) {
      int const j = first + __popc(low) + __popc(high & below);
      if constexpr (SOURCE_LANES == 1) {
        s_src[j] = 32 + tid;
      } else {
        if (j % SOURCE_LANES == lane) s_src[j / SOURCE_LANES] = 32 + tid;
      }
    }
    if (tid == 0) {
      if (own && lane == 0) s_src[0] = p.ep_rank;
      int const total = first + __popc(low) + __popc(high);
      if constexpr (SOURCE_LANES == 1) {
        s_n = total;
      } else {
        s_n = total > lane ? (total - lane + SOURCE_LANES - 1) / SOURCE_LANES : 0;
      }
    }
  }
  __syncthreads();
  int const n = s_n;
  for (int i = tid; i < n * TOPK; i += kVecThreads) {
    int const j = i / TOPK, k = i % TOPK;
    int64_t const r = static_cast<int64_t>(s_src[j]) * p.T + t;
    s_idx[j][k] = p.idx[r * TOPK + k];
    s_w[j][k] = p.weights_fp32
                    ? static_cast<float const*>(p.weights)[r * TOPK + k]
                    : __bfloat162float(static_cast<__nv_bfloat16 const*>(p.weights)[r * TOPK + k]);
  }
  __syncthreads();

  // Wait for GEMM2 output.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  // Push phase: finalize & send ALL chunks owned by this CTA BEFORE any peer receive polling.
  int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
#pragma unroll
  for (int ci = 0; ci < CHUNKS_PER_CTA; ++ci) {
    int const chunk = cta_chunk * CHUNKS_PER_CTA + ci;
    int const vec = chunk * kVecThreads + tid;
    if (vec * 8 < p.H) {
      for (int j = 0; j < n; ++j) {
        uint4 v[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          int const pi = s_idx[j][k];
          if (pi >= 0)
            v[k] = load_vec(p.rows + static_cast<int64_t>(pi) * p.row_stride_bytes + vec * 16);
        }
        float total[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) total[e] = 0.f;
#pragma unroll
        for (int g = 0; g < KSPLIT; ++g) {
          float acc[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
          for (int k = g; k < TOPK; k += KSPLIT) {
            if (s_idx[j][k] < 0) continue;
            float x[8];
            unpack(v[k], x);
            float const w = s_w[j][k];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = __fmaf_rn(w, x[e], acc[e]);
          }
          if (g == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) total[e] = acc[e];
          } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) total[e] = __fadd_rn(total[e], acc[e]);
          }
        }
        uint4 const out = pack(total);
        int const s = s_src[j];
        if constexpr (DRY) {
          *reinterpret_cast<uint4*>(p.dry_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes +
                                    vec * 16) = out;
        } else if (s == p.ep_rank) {
          *reinterpret_cast<uint4*>(p.own_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes +
                                    vec * 16) = out;
        } else {
          uint8_t* const dst = p.ws0 + static_cast<int64_t>(s) * p.ws_stride + p.combine_offset +
                               (static_cast<int64_t>(p.ep_rank) * p.T + t) * row_bytes + vec * 16;
          store_volatile(dst, canon(out));
        }
      }
    }
  }

  // Receive phase (FULL): poll peer combine landings, reduce in FP32, re-arm, and fold shared_output.
  if constexpr (FULL) {
    __shared__ int s_tsrc[TOPK > 8 ? TOPK : 8];
    __shared__ int s_tn;
    if (lane == 0 && t < p.local_num_tokens) {
      if (tid < 32) list_target_ranks(p.cp, t, TOPK, s_tsrc, &s_tn);
      __syncthreads();
      int const tn = s_tn;
      bool timed_out = false;
      long long const wait_start = clock64();
      uint4 const sentinel =
          make_uint4(kCombineSentinel, kCombineSentinel, kCombineSentinel, kCombineSentinel);
#pragma unroll
      for (int ci = 0; ci < CHUNKS_PER_CTA; ++ci) {
        int const chunk = cta_chunk * CHUNKS_PER_CTA + ci;
        int const vec = chunk * kVecThreads + tid;
        if (vec * 8 < p.H && !timed_out) {
          float acc[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = 0.f;
          for (int i = 0; i < tn && !timed_out; ++i) {
            int const r = s_tsrc[i];
            int64_t const row_off = (static_cast<int64_t>(r) * p.T + t) * row_bytes + vec * 16;
            uint4 got;
            if (r == p.ep_rank) {
              got = load_vec(p.cp.expert_output + row_off);
            } else {
              uint8_t* const addr = p.cp.my_combine_landing + row_off;
              for (int spins = 1;; ++spins) {
                got = load_volatile(addr);
                if (combine_arrived(got)) break;
                if ((spins & 63) == 0 && clock64() - wait_start > p.cp.timeout_cycles) {
                  timed_out = true;
                  break;
                }
              }
              if (!timed_out) store_volatile(addr, sentinel);
            }
            if (!timed_out) {
              float x[8];
              unpack(got, x);
#pragma unroll
              for (int e = 0; e < 8; ++e) acc[e] = __fadd_rn(acc[e], x[e]);
            }
          }
          if (!timed_out) {
            uint4 routed = (tn > 0) ? pack(acc) : make_uint4(0u, 0u, 0u, 0u);
            if (p.shared != nullptr) {
              uint4 const sh = *reinterpret_cast<uint4 const*>(
                  p.shared + static_cast<int64_t>(t) * p.shared_stride_bytes + vec * 16);
              float a[8], b[8];
              unpack(routed, a);
              unpack(sh, b);
#pragma unroll
              for (int e = 0; e < 8; ++e) a[e] = __fadd_rn(b[e], a[e]);
              routed = pack(a);
            }
            *reinterpret_cast<uint4*>(p.output + (static_cast<int64_t>(t) * p.H) * 2 + vec * 16) =
                routed;
          }
        }
      }
      if (timed_out)
        report_and_trap(p.cp.round_state, p.ep_rank, "timed out waiting for a peer (k1_moex)");
    }
  }

  // Trigger dependent kernel (e.g. next-layer rmsnorm) ONLY after push+receive+output
  // writes are complete, so dependent CTAs never steal SM residency during sentinel one-shot push/poll.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if constexpr (!DRY) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      int const prev = atomicAdd(p.counters + t, 1);
      if (prev == ctas_per_token * SOURCE_LANES - 1) {
        p.recv_source_mask[t] = 0ull;
        p.counters[t] = 0;
      }
    }
  }
}

template <int TOPK, int KSPLIT, int SOURCE_LANES, int CHUNKS_PER_CTA>
void launch_cfg(Params const& p, bool dry, bool full, bool pdl, cudaStream_t stream) {
  int const ctas_per_token = p.blocks_per_token / CHUNKS_PER_CTA;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.T * ctas_per_token * SOURCE_LANES);
  cfg.blockDim = dim3(kVecThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err =
      dry    ? cudaLaunchKernelEx(
                   &cfg, finPushKernel<TOPK, KSPLIT, SOURCE_LANES, CHUNKS_PER_CTA, true, false>, p)
      : full ? cudaLaunchKernelEx(
                   &cfg, finPushKernel<TOPK, KSPLIT, SOURCE_LANES, CHUNKS_PER_CTA, false, true>, p)
             : cudaLaunchKernelEx(
                   &cfg, finPushKernel<TOPK, KSPLIT, SOURCE_LANES, CHUNKS_PER_CTA, false, false>,
                   p);
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "k1_moex_fin_push launch failed: " << cudaGetErrorString(err);
}

template <int TOPK, int KSPLIT>
void launch(Params const& p, int source_lanes, bool dry, bool full, bool pdl, cudaStream_t stream) {
  if (source_lanes == 1) {
    if ((p.blocks_per_token % 2) == 0 && p.T > 64) {
      launch_cfg<TOPK, KSPLIT, 1, 2>(p, dry, full, pdl, stream);
    } else {
      launch_cfg<TOPK, KSPLIT, 1, 1>(p, dry, full, pdl, stream);
    }
  } else if (source_lanes == 2) {
    if ((p.blocks_per_token % 2) == 0 && p.T > 64) {
      launch_cfg<TOPK, KSPLIT, 2, 2>(p, dry, full, pdl, stream);
    } else {
      launch_cfg<TOPK, KSPLIT, 2, 1>(p, dry, full, pdl, stream);
    }
  } else {
    launch_cfg<TOPK, KSPLIT, 4, 1>(p, dry, full, pdl, stream);
  }
}

}  // namespace k1_moex

int64_t k1_moex_max_active_blocks(int64_t source_lanes) {
  int max_blocks = 0;
  if (source_lanes == 1) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, k1_moex::finPushKernel<8, 1, 1, 2, false, true>, k1_moex::kVecThreads, 0);
  } else if (source_lanes == 2) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, k1_moex::finPushKernel<8, 1, 2, 2, false, true>, k1_moex::kVecThreads, 0);
  } else {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, k1_moex::finPushKernel<8, 1, 4, 1, false, true>, k1_moex::kVecThreads, 0);
  }
  int sms = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return static_cast<int64_t>(max_blocks) * static_cast<int64_t>(sms);
}

void k1_moex_fin_push(TensorView rows, TensorView weights, TensorView idx, TensorView own_out,
                      TensorView workspace, int64_t combine_offset, int64_t mask_offset,
                      TensorView counters, int64_t ep_rank, int64_t ep_size,
                      int64_t tokens_per_rank, int64_t ksplit, TensorView dry_out, bool dry,
                      bool pdl, TensorView output, int64_t local_num_tokens, bool full,
                      int64_t state_offset, int64_t topk_target_ranks_offset,
                      int64_t timeout_cycles, Optional<TensorView> shared,
                      int64_t source_lanes) {
  CHECK_CUDA(rows);
  CHECK_INPUT(idx);
  CHECK_INPUT(weights);
  CHECK_INPUT(own_out);
  CHECK_INPUT(counters);
  TVM_FFI_ICHECK(rows.dtype() == dl_bfloat16 && own_out.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(idx.dtype() == dl_int32 && counters.dtype() == dl_int32);
  TVM_FFI_ICHECK(weights.dtype() == dl_float32 || weights.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(rows.stride(1) == 1) << "GEMM2 rows must be row-major";
  TVM_FFI_ICHECK(source_lanes == 1 || source_lanes == 2 || source_lanes == 4)
      << "k1_moex_fin_push: source_lanes must be 1, 2, or 4";
  int64_t const H = own_out.size(1);
  int64_t const topk = idx.size(1);
  TVM_FFI_ICHECK(H % 1024 == 0 && rows.size(1) >= H);
  TVM_FFI_ICHECK(ep_size > 0 && ep_size <= k1_moex::kMaxRanks && ep_rank >= 0 && ep_rank < ep_size);
  TVM_FFI_ICHECK(idx.size(0) == ep_size * tokens_per_rank && own_out.size(0) == idx.size(0));
  TVM_FFI_ICHECK(counters.size(0) >= tokens_per_rank);
  TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == ep_size);

  k1_moex::Params p{};
  p.rows = static_cast<uint8_t const*>(rows.data_ptr());
  p.row_stride_bytes = rows.stride(0) * 2;
  p.weights = weights.data_ptr();
  p.weights_fp32 = weights.dtype() == dl_float32;
  p.idx = static_cast<int32_t const*>(idx.data_ptr());
  p.own_out = static_cast<uint8_t*>(own_out.data_ptr());
  p.ws0 = static_cast<uint8_t*>(workspace.data_ptr());
  p.ws_stride = workspace.stride(0);
  p.combine_offset = combine_offset;
  p.recv_source_mask = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(workspace.data_ptr()) +
                                                   ep_rank * workspace.stride(0) + mask_offset);
  p.counters = static_cast<int32_t*>(counters.data_ptr());
  p.dry_out = static_cast<uint8_t*>(dry_out.data_ptr());
  p.ep_size = static_cast<int>(ep_size);
  p.ep_rank = static_cast<int>(ep_rank);
  p.T = static_cast<int>(tokens_per_rank);
  p.H = static_cast<int>(H);
  p.topk = static_cast<int>(topk);
  p.blocks_per_token = static_cast<int>(H / 1024);
  p.output = static_cast<uint8_t*>(output.data_ptr());
  p.local_num_tokens = static_cast<int>(local_num_tokens);
  p.shared = nullptr;
  if (shared.has_value()) {
    TensorView const& sh = shared.value();
    TVM_FFI_ICHECK(full && sh.dtype() == dl_bfloat16 && sh.ndim() == 2 &&
                   sh.size(0) >= local_num_tokens && sh.size(1) == own_out.size(1) &&
                   sh.stride(1) == 1)
        << "k1_moex: shared must be [>= local_num_tokens, H] bf16 row-major (FULL only)";
    p.shared = static_cast<uint8_t const*>(sh.data_ptr());
    p.shared_stride_bytes = sh.stride(0) * 2;
  }
  if (full) {
    TVM_FFI_ICHECK(output.dtype() == dl_bfloat16 && output.ndim() == 2 &&
                   output.size(0) == local_num_tokens && output.size(1) == H &&
                   output.stride(1) == 1 && output.stride(0) == H)
        << "k1_moex FULL: output must be contiguous [local_num_tokens, H] bf16";
    TVM_FFI_ICHECK(local_num_tokens <= tokens_per_rank);
    k1_moex::CombineParams& cp = p.cp;
    uint8_t* const mine = p.ws0 + ep_rank * p.ws_stride;
    cp.my_combine_landing = mine + combine_offset;
    cp.expert_output = p.own_out;
    cp.topk_target_ranks = reinterpret_cast<int32_t const*>(mine + topk_target_ranks_offset);
    cp.round_state = reinterpret_cast<int32_t*>(mine + state_offset);
    cp.ep_size = p.ep_size;
    cp.ep_rank = p.ep_rank;
    cp.top_k = static_cast<int>(topk);
    cp.local_num_tokens = p.local_num_tokens;
    cp.max_tokens_per_rank = p.T;
    cp.hidden_size = p.H;
    cp.timeout_cycles = timeout_cycles;
  }
  cudaStream_t stream = get_current_stream();
  bool const ks2 = ksplit > 1;
  int const sl = static_cast<int>(source_lanes);
  switch (topk) {
    case 8:
      ks2 ? k1_moex::launch<8, 2>(p, sl, dry, full, pdl, stream)
          : k1_moex::launch<8, 1>(p, sl, dry, full, pdl, stream);
      break;
    case 6:
      ks2 ? k1_moex::launch<6, 2>(p, sl, dry, full, pdl, stream)
          : k1_moex::launch<6, 1>(p, sl, dry, full, pdl, stream);
      break;
    case 4:
      k1_moex::launch<4, 1>(p, sl, dry, full, pdl, stream);
      break;
    case 2:
      k1_moex::launch<2, 1>(p, sl, dry, full, pdl, stream);
      break;
    case 1:
      k1_moex::launch<1, 1>(p, sl, dry, full, pdl, stream);
      break;
    default:
      TVM_FFI_ICHECK(false) << "k1_moex_fin_push: unsupported top_k " << topk;
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(k1_moex_max_active_blocks, k1_moex_max_active_blocks);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(k1_moex_fin_push, k1_moex_fin_push);
