"""One-CTA-per-row exact top-512 for the QSA decode indexer (LLQSA1 stage 3, TP1 low-latency verify).

``split_topk`` (cluster top-k) splits a row over a 16-CTA cluster and pays a cluster barrier plus DSMEM traffic in
each of its 3 radix rounds and twice more for the output; at verify rows 4 it is latency bound (~7.5 us on VR200
for 23k keys). Here one 1024-thread CTA owns a row: each thread holds a contiguous chunk of the row's keys in
registers (32 per thread; longer chunks re-read the rest from L2), and the same 11/11/10-bit MSD radix select runs
on a shared-memory histogram with __syncthreads only.

Same selection and order as ``split_fast_topk``: keys above the threshold, then ties with the threshold key by
ascending ID; the output is in ascending ID order (the cluster kernel's order when each thread holds one float4,
i.e. width <= 65536). Rows of length <= 512 give 0..len-1 followed by -1.

Status: KILLED for TP1 rows 4 (bitwise equal to split_fast_topk, but 11.9 us vs 7.1-7.5 us for the cluster kernel on
23k keys; one SM's histogram/load rate is the limit). Kept as a reference; not wired into the indexer.
"""

from __future__ import annotations

import hashlib
import os
import pathlib

import torch

from sglang.kernels.jit.utils import KERNEL_PATH, cache_once, is_arch_support_pdl, load_jit, make_cpp_args

_SOURCE = r"""
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include "elementwise/deterministic_topk.cuh"

#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace qsa_row_topk_detail {

constexpr int kTopK = 512;
constexpr int kThreads = 1024;
constexpr int kWarps = kThreads / 32;
constexpr int kBins = 2048;
constexpr int kRegKeys = 32;  // keys per thread kept in registers

struct Params {
  const float* __restrict__ input;      // [B, input_stride]
  const int32_t* __restrict__ lengths;  // [B]
  int32_t* __restrict__ indices;        // [B, kTopK]
  int64_t input_stride;
  int32_t width;
};

SGL_DEVICE uint32_t to_key(float x) {
  return deterministic_topk_detail::ordered_key(x);
}

// Block-wide exclusive prefix sum in thread order; also returns the total. Ends with a barrier, so s_warp is free.
SGL_DEVICE uint32_t block_exclusive(uint32_t v, uint32_t* s_warp, uint32_t& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += t;
  }
  if (lane == 31) s_warp[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t w = s_warp[lane];
    uint32_t wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t t = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += t;
    }
    s_warp[lane] = wi - w;
    if (lane == 31) s_warp[kWarps] = wi;
  }
  __syncthreads();
  const uint32_t ex = s_warp[warp] + inc - v;
  total = s_warp[kWarps];
  __syncthreads();
  return ex;
}

template <bool kUsePDL>
__global__ __launch_bounds__(kThreads, 1) void row_topk_kernel(const Params __grid_constant__ p) {
  __shared__ alignas(16) uint32_t s_hist[kBins];
  __shared__ uint32_t s_warp[kWarps + 1];
  __shared__ uint32_t s_res[3];

  const int tx = threadIdx.x;
  const int row = blockIdx.x;
  s_hist[tx] = 0;
  s_hist[tx + kThreads] = 0;
  __syncthreads();

  device::PDLWaitPrimary<kUsePDL>();
  const int length = min(p.lengths[row], p.width);
  int32_t* out = p.indices + static_cast<int64_t>(row) * kTopK;
  if (length <= kTopK) {
    if (tx < kTopK) out[tx] = (tx < length) ? tx : -1;
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Contiguous 4-aligned chunk per thread, so thread order is ID order.
  const int chunk = ((length + kThreads - 1) / kThreads + 3) & ~3;
  const int beg = tx * chunk;
  const int n = max(0, min(length - beg, chunk));
  const float* src = p.input + static_cast<int64_t>(row) * p.input_stride + beg;

  uint32_t key[kRegKeys];
#pragma unroll
  for (int s = 0; s < kRegKeys / 4; ++s) {
    const int o = 4 * s;
    if (o + 4 <= n) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(src + o));
      key[o + 0] = to_key(v.x);
      key[o + 1] = to_key(v.y);
      key[o + 2] = to_key(v.z);
      key[o + 3] = to_key(v.w);
    } else {
#pragma unroll
      for (int v = 0; v < 4; ++v) key[o + v] = (o + v < n) ? to_key(__ldg(src + o + v)) : 0u;
    }
  }
  // Visit this thread's keys in ID order: registers first, then the rest of a long chunk from L2.
  auto each = [&](auto&& f) {
#pragma unroll
    for (int i = 0; i < kRegKeys; ++i)
      if (i < n) f(i, key[i]);
    for (int i = kRegKeys; i < n; ++i) f(i, to_key(__ldg(src + i)));
  };
  uint32_t prefix = 0, pmask = 0;
  uint32_t rem = kTopK;  // still to select among keys matching the prefix
  uint32_t need = 0;     // keys equal (under pmask) to the prefix that are selected
#pragma unroll 1
  for (int r = 0; r < 3; ++r) {
    const int shift = (r == 0) ? 21 : ((r == 1) ? 10 : 0);
    const uint32_t dmask = (r == 2) ? 0x3FFu : 0x7FFu;
    const int nbins = (r == 2) ? 1024 : 2048;
    each([&](int, uint32_t k) {
      if ((k & pmask) == prefix) atomicAdd(&s_hist[(k >> shift) & dmask], 1u);
    });
    __syncthreads();
    // Thread t owns bins hi = nbins-1-2t and hi-1, so thread order is descending bin order.
    const int hi = nbins - 1 - 2 * tx;
    const uint32_t chi = hi >= 1 ? s_hist[hi] : 0u;
    const uint32_t clo = hi >= 1 ? s_hist[hi - 1] : 0u;
    uint32_t total;
    const uint32_t ex = block_exclusive(chi + clo, s_warp, total);  // keys in bins above hi
    if (hi >= 1) {
      if (ex < rem && ex + chi >= rem) {
        s_res[0] = hi; s_res[1] = ex; s_res[2] = chi;
      } else if (ex + chi < rem && ex + chi + clo >= rem) {
        s_res[0] = hi - 1; s_res[1] = ex + chi; s_res[2] = clo;
      }
      s_hist[hi] = 0;
      s_hist[hi - 1] = 0;
    }
    __syncthreads();
    const uint32_t bin = s_res[0], above = s_res[1], cnt = s_res[2];
    __syncthreads();
    prefix |= bin << shift;
    pmask |= dmask << shift;
    if (above + cnt == rem) {  // the threshold bin is taken whole
      need = cnt;
      break;
    }
    rem -= above;
    need = rem;  // final after round 2: ties with the exact threshold key
  }

  uint32_t na = 0, ne = 0;
  each([&](int, uint32_t k) {
    const uint32_t mk = k & pmask;
    na += mk > prefix;
    ne += mk == prefix;
  });
  uint32_t total;
  const uint32_t ex_e = block_exclusive(ne, s_warp, total);
  const uint32_t take = need > ex_e ? min(ne, need - ex_e) : 0u;  // ties by ascending ID
  const uint32_t slot0 = block_exclusive(na + take, s_warp, total);
  uint32_t slot = slot0, taken = 0;
  each([&](int i, uint32_t k) {
    const uint32_t mk = k & pmask;
    bool sel = mk > prefix;
    if (!sel && mk == prefix && taken < take) {
      sel = true;
      ++taken;
    }
    if (sel) out[slot++] = beg + i;
  });
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace qsa_row_topk_detail

template <bool kUsePDL>
struct QsaRowTopKKernel {
  static constexpr auto kernel = qsa_row_topk_detail::row_topk_kernel<kUsePDL>;

  static void run(const tvm::ffi::TensorView score, const tvm::ffi::TensorView lengths, const tvm::ffi::TensorView indices) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<fp32_t>().with_device(device).verify(score);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(lengths);
    TensorMatcher({B, qsa_row_topk_detail::kTopK}).with_dtype<int32_t>().with_device(device).verify(indices);
    const int64_t width = L.unwrap();
    RuntimeCheck(width >= 1 && width <= (int64_t{1} << 24), "row top-k: width out of range");
    RuntimeCheck(reinterpret_cast<uintptr_t>(score.data_ptr()) % 16 == 0 && S.unwrap() % 4 == 0,
                 "row top-k: needs 16-byte aligned rows");
    const auto params = qsa_row_topk_detail::Params{
        .input = static_cast<const float*>(score.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .input_stride = S.unwrap(),
        .width = static_cast<int32_t>(width),
    };
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), qsa_row_topk_detail::kThreads, device.unwrap(), 0)
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
"""


def _source_path() -> str:
    digest = hashlib.sha256(_SOURCE.encode()).hexdigest()[:16]
    root = pathlib.Path(
        os.environ.get("SGLANG_QSA_SPLIT_TOPK_SRC_DIR")
        or os.path.join(os.path.expanduser("~"), ".cache", "sglang", "qsa_split_topk")
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"qsa_row_topk_{digest}.cuh"
    if not path.exists():
        tmp = root / f".{path.name}.{os.getpid()}"
        tmp.write_text(_SOURCE)
        os.replace(tmp, path)
    return str(path)


@cache_once
def _module(pdl: bool):
    args = make_cpp_args(pdl)
    return load_jit(
        "qsa_row_topk",
        *args,
        cuda_files=[_source_path()],
        extra_include_paths=[str(KERNEL_PATH / "csrc")],
        cuda_wrappers=[("row_topk", f"QsaRowTopKKernel<{args}>::run")],
    )


def row_topk_supported(score: torch.Tensor, topk: int) -> bool:
    return (
        topk == 512
        and score.is_cuda
        and score.dtype == torch.float32
        and score.dim() == 2
        and score.stride(1) == 1
        and score.stride(0) % 4 == 0
        and score.data_ptr() % 16 == 0
        and score.shape[1] <= 65536
    )


def row_topk(score: torch.Tensor, lengths: torch.Tensor, topk: int = 512) -> torch.Tensor:
    """Drop-in for ``split_fast_topk(score, lengths, 512)`` (same set and order for width <= 65536)."""
    indices = score.new_empty((score.shape[0], topk), dtype=torch.int32)
    if score.shape[0] == 0:
        return indices
    _module(is_arch_support_pdl()).row_topk(score, lengths, indices)
    return indices


__all__ = ["row_topk", "row_topk_supported"]
