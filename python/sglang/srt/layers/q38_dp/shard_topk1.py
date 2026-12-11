# L49 SGLANG_Q38_HEAD_SHARD_TOPK1: one-pass bf16 top-K per row, for the HEAD_SHARD per-shard top-K (rows x <=65536 cols).
# One 512-thread CTA per row reads the row once and stages its order-preserving 16-bit keys in shared memory (128 KB).
# T0 = the K-th largest of the 512 per-thread maxima is a lower bound of the row's K-th largest (the K threads with the
# largest maxima each own one key >= T0). Keys >= T0 go to a 1024-entry list ranked exactly (ties by column, so the
# output is sorted); if the list overflows (a mass of ties), two 8-bit histogram passes find the K-th key and emit unsorted.
import torch
from torch.utils.cpp_extension import load_inline

_CUDA = r"""
#include <cuda_bf16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ uint32_t key16(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u); }

// warp 0: the bin j with count(bins > j) < need <= count(bins >= j); writes bin and count(bins > j)
__device__ __forceinline__ void find_bin(const int* hist, int need, int* out_bin, int* out_above) {
  const int lane = threadIdx.x;
  int c[8], tot = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) { c[j] = hist[lane * 8 + j]; tot += c[j]; }
  int incl = tot;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { int v = __shfl_down_sync(0xffffffffu, incl, o); if (lane + o < 32) incl += v; }
  const int excl = incl - tot;
  if (excl < need && need <= incl) {
    int above = excl;
#pragma unroll
    for (int j = 7; j >= 0; --j) {
      if (above + c[j] >= need) { *out_bin = lane * 8 + j; *out_above = above; break; }
      above += c[j];
    }
  }
}

__device__ __forceinline__ uint32_t key2(uint32_t w) {  // key16 on both bf16 halves of a word
  return w ^ ((((w >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
}

// warp-aggregated histogram add: lanes with the same bin add once
__device__ __forceinline__ void hist_add(int* hist, int bin, bool on) {
  const unsigned act = __ballot_sync(0xffffffffu, on);
  if (!on) return;
  const unsigned peers = __match_any_sync(act, bin);
  if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
}

template <int NT, int NV, int CAP>
__global__ void __launch_bounds__(NT, 1) shard_topk_kernel(const uint4* __restrict__ x, int nvec, long long row_vec,
                                                           int K, float* __restrict__ out_val, int* __restrict__ out_idx) {
  extern __shared__ uint4 row_s[];  // the row as keys, NT * NV vectors (key-0 padded)
  __shared__ int hist[256];
  __shared__ uint32_t cand_key[CAP];
  __shared__ int cand_col[CAP];
  __shared__ int sh_bin, sh_above, sh_cnt;
  const int t = threadIdx.x, row = blockIdx.x;
  const uint4* xr = x + row * row_vec;
  uint4 d[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const int v = i * NT + t;
    d[i] = v < nvec ? __ldcs(xr + v) : make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);  // key 0
  }
  uint32_t m2 = 0;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const uint4 k = make_uint4(key2(d[i].x), key2(d[i].y), key2(d[i].z), key2(d[i].w));
    row_s[i * NT + t] = k;
    m2 = __vmaxu2(m2, __vmaxu2(__vmaxu2(k.x, k.y), __vmaxu2(k.z, k.w)));
  }
  const uint32_t tmax = max(m2 & 0xFFFFu, m2 >> 16);
  // T0 = K-th largest per-thread max: a lower bound of the row's K-th largest key
  for (int i = t; i < 256; i += NT) hist[i] = 0;
  if (t == 0) sh_cnt = 0;
  __syncthreads();
  hist_add(hist, tmax >> 8, true);
  __syncthreads();
  if (t < 32) find_bin(hist, K, &sh_bin, &sh_above);
  __syncthreads();
  const int b0 = sh_bin, rem0 = K - sh_above;
  __syncthreads();
  for (int i = t; i < 256; i += NT) hist[i] = 0;
  __syncthreads();
  hist_add(hist, tmax & 255u, (int)(tmax >> 8) == b0);
  __syncthreads();
  if (t < 32) find_bin(hist, rem0, &sh_bin, &sh_above);
  __syncthreads();
  const uint32_t T0 = (uint32_t(b0) << 8) | uint32_t(sh_bin);
  const uint32_t T0p = T0 | (T0 << 16);
  // candidates: every key >= T0
  for (int v = t; v < NT * NV; v += NT) {
    const uint4 k = row_s[v];
    const uint32_t w[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t ge = __vcmpgeu2(w[c], T0p);
      if (ge) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (ge & (0xFFFFu << (16 * h))) {
            const int s = atomicAdd(&sh_cnt, 1);
            if (s < CAP) { cand_key[s] = (w[c] >> (16 * h)) & 0xFFFFu; cand_col[s] = v * 8 + c * 2 + h; }
          }
        }
      }
    }
  }
  __syncthreads();
  const int n = sh_cnt;
  float* ov = out_val + (long long)row * K;
  int* oi = out_idx + (long long)row * K;
  auto emit = [&](int r, uint32_t key, int col) {  // value from the key: inverse of key16
    const uint32_t bits = (key & 0x8000u) ? (key & 0x7FFFu) : (~key & 0xFFFFu);
    ov[r] = __uint_as_float(bits << 16); oi[r] = col;
  };
  if (n <= CAP) {  // exact rank among candidates, ties by column: sorted descending output
    for (int i = t; i < n; i += NT) {
      const uint32_t ki = cand_key[i]; const int ci = cand_col[i];
      int r = 0;
      for (int j = 0; j < n; ++j) {
        const uint32_t kj = cand_key[j];
        r += (kj > ki) | ((kj == ki) & (cand_col[j] < ci));
      }
      if (r < K) emit(r, ki, ci);
    }
    return;
  }
  // overflow (a mass of ties around the K-th): two 8-bit passes over the keys >= T0, then emit unsorted
  for (int i = t; i < 256; i += NT) hist[i] = 0;
  __syncthreads();
#define FOR_ELEM(BODY)                                                      \
  for (int v = t; v < NT * NV; v += NT) {                                   \
    const uint4 q = row_s[v];                                               \
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};                             \
    _Pragma("unroll") for (int c = 0; c < 8; ++c) {                         \
      const uint32_t key = (c & 1) ? (w[c >> 1] >> 16) : (w[c >> 1] & 0xFFFFu); \
      const int col = v * 8 + c;                                            \
      BODY                                                                  \
    }                                                                       \
  }
  FOR_ELEM(if (key >= T0) atomicAdd(&hist[key >> 8], 1); (void)col;)
  __syncthreads();
  if (t < 32) find_bin(hist, K, &sh_bin, &sh_above);
  __syncthreads();
  const int b1 = sh_bin, rem1 = K - sh_above;
  __syncthreads();
  for (int i = t; i < 256; i += NT) hist[i] = 0;
  if (t == 0) sh_cnt = 0;
  __syncthreads();
  FOR_ELEM(if (key >= T0 && (int)(key >> 8) == b1) atomicAdd(&hist[key & 255u], 1); (void)col;)
  __syncthreads();
  if (t < 32) find_bin(hist, rem1, &sh_bin, &sh_above);
  __syncthreads();
  const uint32_t T = (uint32_t(b1) << 8) | uint32_t(sh_bin);
  FOR_ELEM(if (key > T) emit(atomicAdd(&sh_cnt, 1), key, col);)
  __syncthreads();
  FOR_ELEM(if (key == T) { const int s = atomicAdd(&sh_cnt, 1); if (s < K) emit(s, key, col); })
#undef FOR_ELEM
}

void shard_topk(torch::Tensor x, int64_t k, torch::Tensor val, torch::Tensor idx) {
  const int rows = x.size(0), cols = x.size(1);
  if (rows == 0) return;
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && cols % 8 == 0 && cols <= 512 * 16 * 8 && x.stride(1) == 1 && x.stride(0) % 8 == 0 && k <= 512);
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr int SMEM = 512 * 16 * 16;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(shard_topk_kernel<512, 16, 1024>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  shard_topk_kernel<512, 16, 1024><<<rows, 512, SMEM, st>>>(reinterpret_cast<const uint4*>(x.data_ptr()), cols / 8, x.stride(0) / 8,
                                                    (int)k, val.data_ptr<float>(), idx.data_ptr<int>());
}
"""
_CPP = "void shard_topk(torch::Tensor x, int64_t k, torch::Tensor val, torch::Tensor idx);"
_ext = load_inline("l49_shard_topk1v3", cpp_sources=_CPP, cuda_sources=_CUDA, functions=["shard_topk"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_103a,code=sm_103a"], verbose=False)


def shard_topk(x: torch.Tensor, k: int):
    """Unsorted top-k of bf16 rows: (values fp32 [rows, k], column ids int32 [rows, k])."""
    val = torch.empty((x.shape[0], k), dtype=torch.float32, device=x.device)
    idx = torch.empty((x.shape[0], k), dtype=torch.int32, device=x.device)
    _ext.shard_topk(x, k, val, idx)
    return val, idx
