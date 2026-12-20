// SPDX-License-Identifier: Apache-2.0
//
// smla_prefill_union_build.cu:
//   Clean TVM-FFI C++17 CUDA kernel `smla_union_build2` for 2-token sparse MLA union
//   index construction on 128-row 2-CTA tcgen05 prefill tiles.
//
// Algorithm (one 256-thread CTA per adjacent token pair (2p, 2p + 1), K <= 2048):
//   Phase A: Insert token 0's valid physical KV row indices into an 8192-slot open-addressing
//            shared-memory hash set (load <= 0.25) via `atomicCAS`; each thread retains its
//            own keys and slots in registers (`v0[8]`, `s0[8]`), deduplicating any repeat.
//   Phase B: Probe token 1's valid indices against `keys[]` (zero insertions):
//              - Hit  -> mark slot with bit 30 (`keys[h] = k | (1 << 30)`).
//              - Miss -> token-1-only key (not in token 0): warp-aggregated emit (`__ballot_sync`
//                        + single lane-0 `atomicAdd` + `__shfl_sync`) with bit 30 set (`k | (1<<30)`).
//   Phase C: Emit token 0's keys from registers with warp-aggregated `atomicAdd`:
//              - Marked (bit 30 set in `keys[s0[m]]`) -> shared key, emit `k`.
//              - Unmarked                             -> token-0-only key, emit `k | (1 << 29)`.
//   Tail:    Pad `out[p, n..cap)` with `-1` and write `ulen[p] = n`.
//
// Membership flag ABI (matches FlashInfer 0.7.4 prims_ts throughput_2cta patch):
//   - bit 30 (`0x40000000`): key NOT in token 0 (masked by CTA rank 0 via `0x40000000 >> 0`)
//   - bit 29 (`0x20000000`): key NOT in token 1 (masked by CTA rank 1 via `0x40000000 >> 1`)
//   - gather decode strips both (`raw & 0x1FFFFFFF`), mapping `-1`/`0x7FFFFFFF` -> `0x1FFFFFFF`
//     (out-of-bounds TMA coordinate -> zero fill).
//
// Index-list builder only (zero quantization, zero cupy dependency,
// zero Hopper/Blackwell-only PTX, MAX_JOBS=8).

#include <cuda_runtime.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

namespace smla_prefill_union {

constexpr int kHashSlots = 8192;
constexpr unsigned kHashMask = kHashSlots - 1u;
constexpr int kFlagNotT0 = 1 << 30;  // 0x40000000
constexpr int kFlagNotT1 = 1 << 29;  // 0x20000000
constexpr int kKeyMask = (1 << 29) - 1;

__global__ void __launch_bounds__(256) smla_union_build2(const int* __restrict__ topk,
                                                          const int* __restrict__ counts,
                                                          const int K,
                                                          const int cap,
                                                          int* __restrict__ out,
                                                          int* __restrict__ ulen) {
  __shared__ int keys[kHashSlots];
  __shared__ int n_out;

  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const long long r0 = 2LL * p;
  const long long r1 = r0 + 1LL;
  const int raw_c0 = counts[r0];
  const int raw_c1 = counts[r1];
  const int c0 = raw_c0 < 0 ? 0 : (raw_c0 < K ? raw_c0 : K);
  const int c1 = raw_c1 < 0 ? 0 : (raw_c1 < K ? raw_c1 : K);

  int v0[8];
  int v1[8];
  int s0[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int i = tid + 256 * m;
    v0[m] = (i < c0) ? __ldg(topk + r0 * K + i) : -1;
    v1[m] = (i < c1) ? __ldg(topk + r1 * K + i) : -1;
  }

  {
    int4* k4 = reinterpret_cast<int4*>(keys);
    for (int i = tid; i < kHashSlots / 4; i += 256) {
      k4[i] = make_int4(-1, -1, -1, -1);
    }
    if (tid == 0) n_out = 0;
  }
  __syncthreads();

  // Phase A: insert token 0's keys into shared hash table; suppress intra-token duplicates.
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int k = v0[m];
    s0[m] = -1;
    if (k < 0) continue;
    unsigned h = (static_cast<unsigned>(k) * 2654435761u) >> 19;
    while (true) {
      const int old = atomicCAS(&keys[h], -1, k);
      if (old == -1) {
        s0[m] = static_cast<int>(h);
        break;
      }
      if (old == k) {
        v0[m] = -1;
        break;
      }
      h = (h + 1u) & kHashMask;
    }
  }
  __syncthreads();

  int* o = out + static_cast<long long>(p) * cap;

  // Phase B: probe token 1's keys; hits mark bit 30 in keys[], misses emit immediately.
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int k = v1[m];
    bool emit = false;
    if (k >= 0) {
      unsigned h = (static_cast<unsigned>(k) * 2654435761u) >> 19;
      while (true) {
        const int cur = keys[h];
        if (cur == -1) {
          emit = true;
          break;
        }
        if ((cur & kKeyMask) == k) {
          keys[h] = k | kFlagNotT0;
          break;
        }
        h = (h + 1u) & kHashMask;
      }
    }
    const unsigned b = __ballot_sync(0xffffffffu, emit);
    if (b) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&n_out, __popc(b));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (emit) {
        const int pos = base + __popc(b & ((1u << lane) - 1u));
        if (pos < cap) o[pos] = k | kFlagNotT0;
      }
    }
  }
  __syncthreads();

  // Phase C: emit token 0's keys from registers with their shared/only flags.
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int k = v0[m];
    const bool emit = (k >= 0);
    const unsigned b = __ballot_sync(0xffffffffu, emit);
    if (b) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&n_out, __popc(b));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (emit) {
        const bool both = (keys[s0[m]] & kFlagNotT0) != 0;
        const int pos = base + __popc(b & ((1u << lane) - 1u));
        if (pos < cap) o[pos] = both ? k : (k | kFlagNotT1);
      }
    }
  }
  __syncthreads();

  const int n = n_out < cap ? n_out : cap;
  for (int i = n + tid; i < cap; i += 256) {
    o[i] = -1;
  }
  if (tid == 0) ulen[p] = n;
}

}  // namespace smla_prefill_union

void smla_union_build2(TensorView topk, TensorView counts, TensorView out, TensorView ulen) {
  TVM_FFI_ICHECK(topk.ndim() == 2) << "smla_union_build2: topk must be 2D [T, K]";
  TVM_FFI_ICHECK(counts.ndim() == 1) << "smla_union_build2: counts must be 1D [T]";
  TVM_FFI_ICHECK(out.ndim() == 2) << "smla_union_build2: out must be 2D [P, cap]";
  TVM_FFI_ICHECK(ulen.ndim() == 1) << "smla_union_build2: ulen must be 1D [P]";

  TVM_FFI_ICHECK(topk.dtype().code == kDLInt && topk.dtype().bits == 32 &&
                 counts.dtype().code == kDLInt && counts.dtype().bits == 32 &&
                 out.dtype().code == kDLInt && out.dtype().bits == 32 &&
                 ulen.dtype().code == kDLInt && ulen.dtype().bits == 32)
      << "smla_union_build2: all tensors must be int32";

  const int64_t T = topk.size(0);
  const int64_t K = topk.size(1);
  const int64_t P = out.size(0);
  const int64_t cap = out.size(1);

  TVM_FFI_ICHECK((T % 2) == 0) << "smla_union_build2: T must be even, got " << T;
  TVM_FFI_ICHECK(P == T / 2 && counts.size(0) == T && ulen.size(0) == P)
      << "smla_union_build2: shape mismatch T=" << T << " P=" << P;
  TVM_FFI_ICHECK(K >= 0 && K <= 2048) << "smla_union_build2: K must be in [0, 2048], got " << K;
  TVM_FFI_ICHECK(cap >= 1) << "smla_union_build2: cap must be >= 1, got " << cap;

  TVM_FFI_ICHECK(topk.stride(1) == 1 && (T <= 1 || topk.stride(0) == K))
      << "smla_union_build2: topk must be contiguous";
  TVM_FFI_ICHECK(counts.stride(0) == 1 && ulen.stride(0) == 1)
      << "smla_union_build2: counts and ulen must be contiguous";
  TVM_FFI_ICHECK(out.stride(1) == 1 && (P <= 1 || out.stride(0) == cap))
      << "smla_union_build2: out must be contiguous";

  if (P == 0) return;

  smla_prefill_union::smla_union_build2<<<static_cast<int>(P), 256, 0, get_current_stream()>>>(
      static_cast<const int*>(topk.data_ptr()),
      static_cast<const int*>(counts.data_ptr()),
      static_cast<int>(K),
      static_cast<int>(cap),
      static_cast<int*>(out.data_ptr()),
      static_cast<int*>(ulen.data_ptr()));
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(smla_union_build2, smla_union_build2);
