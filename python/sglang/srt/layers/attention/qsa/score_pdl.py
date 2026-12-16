"""QSA MK score with PDL prefetch (LLQSA1 SP1, TP1 verify rows 4, one request, long rows).

Same math as ``q38_mk_score.score_mk``'s long path, built to give the same bits: mma.sync m16n8k16 BF16->FP32 over
k = 0..127 in 8 ordered steps from a zero accumulator, ReLU, ``(0 + h0) + h1`` per head pair, pair sums added, divided
by ``scale``, compiled with ``--use_fast_math`` like TileLang's fast-math build.

Before ``griddepcontrol.wait`` each CTA reads lengths / request ids / its page-table entries and issues cp.async for
the K pages that hold only positions below ``min(length) - margin`` (written in earlier steps). Pages that the producer
(the index prologue fold) may write this step are loaded after the wait. Dependents are released right after the wait.

Both of score_mk's paths: the long path (all 4 rows one request, longest > 8192: one K load scores all 4 rows) and
the per-row path (256 CTAs per row, all 8 q heads).
"""

from __future__ import annotations

import hashlib
import math
import os
import pathlib

import torch

from sglang.kernels.jit.utils import KERNEL_PATH, cache_once, is_arch_support_pdl, load_jit, make_cpp_args

_SOURCE = r"""
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>

namespace sglang {
namespace qsa_score_pdl_detail {

constexpr int kThreads = 128;
constexpr int kTokens = 64;  // one group = 4 pages of 16
constexpr int kDim = 128;
constexpr int kChunks = kDim * 2 / 16;  // 16-byte chunks per K row

struct Params {
  const __nv_bfloat16* __restrict__ q;  // [4, 8, 128], heads 0..3 used
  const __nv_bfloat16* __restrict__ k;  // [pages, 16, 1, 128]
  const int32_t* __restrict__ table;    // [4, max_pages]
  const int32_t* __restrict__ lengths;  // [4]
  const void* __restrict__ request;     // [4] int32 or int64
  float* __restrict__ logits;           // [4, capacity]
  int32_t max_pages;
  int32_t capacity;
  int32_t pages;
  int32_t margin;
  int32_t request64;
  int32_t long_min;  // score_mk: 8192 (per-row path at or below it); the TP1 verify scorer: 0 (always one group)
  float scale;
};

SGL_DEVICE int64_t req_at(const Params& p, int i) {
  return p.request64 ? static_cast<const int64_t*>(p.request)[i] : static_cast<const int32_t*>(p.request)[i];
}

SGL_DEVICE uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

SGL_DEVICE void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
SGL_DEVICE void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// Row-major [rows][16 chunks of 16 B] with chunk ^= row & 7, so ldmatrix row sets hit distinct banks.
SGL_DEVICE uint32_t swz(int row, int chunk) { return static_cast<uint32_t>(row * 256 + ((chunk ^ (row & 7)) << 4)); }

template <bool kUsePDL>
__global__ __launch_bounds__(kThreads) void score_pdl_kernel(const Params __grid_constant__ p) {
  __shared__ alignas(128) uint8_t s_k[kTokens * 256];
  __shared__ alignas(128) uint8_t s_q[16 * 256];
  const int tx = threadIdx.x;
  const int lane = tx & 31, warp = tx >> 5;

  // Producer-independent state first.
  int len[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) len[r] = p.lengths[r];
  int lr = 0, longest = len[0], shortest = len[0];
#pragma unroll
  for (int r = 1; r < 4; ++r) {
    if (longest < len[r]) { lr = r; longest = len[r]; }
    shortest = min(shortest, len[r]);
  }
  const int64_t r0 = req_at(p, 0);
  const bool ok = p.long_min < longest && r0 != 0 && r0 == req_at(p, 1) && r0 == req_at(p, 2) && r0 == req_at(p, 3);
  if (!ok) {
    // score_mk's per-row path: 256 CTAs per row, the row's own page table, all 8 q heads (one n8 tile).
    const int row = blockIdx.x >> 8, cta = blockIdx.x & 255;
    const int clen = len[row];
    const int num_groups = (clen + kTokens - 1) / kTokens;
    if (!(512 < clen && cta < num_groups)) return;
    const int safe_r = clen - p.margin;
    for (int step = 0; step * 256 + cta < num_groups; ++step) {
      const int group = step * 256 + cta;
      const int base = group * kTokens;
      const __nv_bfloat16* src[8];
      bool early[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int id = tx + kThreads * i;
        const int r = id >> 4, ch = id & 15, sp = r >> 4;
        const int lp = group * 4 + sp;
        const bool want = base + sp * 16 < clen;
        int page = 0;
        if (want && lp < p.max_pages) page = p.table[static_cast<int64_t>(row) * p.max_pages + lp];
        const bool valid = want && page >= 0 && page < p.pages;
        src[i] = valid ? p.k + (static_cast<int64_t>(page) * 16 + (r & 15)) * kDim + ch * 8 : nullptr;
        early[i] = valid && base + (sp + 1) * 16 <= safe_r;
        if (early[i]) cp_async16(smem_u32(s_k) + swz(r, ch), src[i]);
        else if (!valid) *reinterpret_cast<uint4*>(s_k + swz(r, ch)) = make_uint4(0, 0, 0, 0);
      }
      cp_async_commit();
      if (step == 0) {
        device::PDLWaitPrimary<kUsePDL>();
        device::PDLTriggerSecondary<kUsePDL>();
        const int qr = tx >> 4, ch = tx & 15;  // 8 heads x 16 chunks = 128 chunks, 1 per thread
        *reinterpret_cast<uint4*>(s_q + swz(qr, ch)) =
            *reinterpret_cast<const uint4*>(p.q + (row * 8 + qr) * kDim + ch * 8);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (src[i] != nullptr && !early[i]) {
          const int id = tx + kThreads * i;
          cp_async16(smem_u32(s_k) + swz(id >> 4, id & 15), src[i]);
        }
      }
      cp_async_commit();
      cp_async_wait_all();
      __syncthreads();
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      const int m = lane >> 3, rin = lane & 7;
#pragma unroll
      for (int ki = 0; ki < 8; ++ki) {
        uint32_t a[4], b[4];
        {
          const int r = warp * 16 + (m & 1) * 8 + rin, ch = 2 * ki + (m >> 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                       : "r"(smem_u32(s_k) + swz(r, ch)));
        }
        {
          const int ch = 2 * ki + (m & 1);  // matrices 2, 3 repeat 0, 1
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                       : "r"(smem_u32(s_q) + swz(rin, ch)));
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float s = 0.f;
        s = s + fmaxf(acc[2 * h], 0.f);
        s = s + fmaxf(acc[2 * h + 1], 0.f);
        // TileLang AllReduce<Sum, 4, 1>: xor 2, then xor 1.
        s = s + __shfl_xor_sync(0xffffffffu, s, 2);
        s = s + __shfl_xor_sync(0xffffffffu, s, 1);
        const int pos = base + warp * 16 + (lane >> 2) + 8 * h;
        if ((lane & 3) == 0 && pos < clen && pos < p.capacity)
          p.logits[static_cast<int64_t>(row) * p.capacity + pos] = s / p.scale;
      }
      __syncthreads();
    }
    return;
  }
  const int safe = shortest - p.margin;  // positions below this were written before this step

  for (int step = 0; step * 65536 + blockIdx.x * kTokens < longest; ++step) {
    const int group = step * 1024 + blockIdx.x;
    const int base = group * kTokens;
    // 1024 chunks of 16 B, 8 per thread: chunk id = tx + 128 i -> row id / 16, chunk id % 16.
    const __nv_bfloat16* src[8];
    bool early[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int id = tx + kThreads * i;
      const int row = id >> 4, ch = id & 15, sp = row >> 4;
      const int lp = group * 4 + sp;
      const bool want = base + sp * 16 < longest;
      int page = 0;
      if (want && lp < p.max_pages) page = p.table[static_cast<int64_t>(lr) * p.max_pages + lp];
      const bool valid = want && page >= 0 && page < p.pages;
      src[i] = valid ? p.k + (static_cast<int64_t>(page) * 16 + (row & 15)) * kDim + ch * 8 : nullptr;
      early[i] = valid && base + (sp + 1) * 16 <= safe;
      if (early[i]) cp_async16(smem_u32(s_k) + swz(row, ch), src[i]);
      else if (!valid) *reinterpret_cast<uint4*>(s_k + swz(row, ch)) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit();
    if (step == 0) {
      device::PDLWaitPrimary<kUsePDL>();
      device::PDLTriggerSecondary<kUsePDL>();  // after the wait: the top-k's 1024-thread CTAs must not camp beside qkv
      // q rows x heads 0..3 -> s_q row (row * 4 + head); 16 rows x 16 chunks = 256 chunks, 2 per thread.
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int id = tx + kThreads * i;
        const int qr = id >> 4, ch = id & 15;
        const uint4 v = *reinterpret_cast<const uint4*>(p.q + ((qr >> 2) * 8 + (qr & 3)) * kDim + ch * 8);
        *reinterpret_cast<uint4*>(s_q + swz(qr, ch)) = v;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (src[i] != nullptr && !early[i]) {
        const int id = tx + kThreads * i;
        cp_async16(smem_u32(s_k) + swz(id >> 4, id & 15), src[i]);
      }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    // Warp w: tokens [16w, 16w+16) x 16 q columns (two n8 tiles: rows {0,1} and {2,3}, 4 heads each).
    float acc[2][4];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[t][j] = 0.f;
    const int m = lane >> 3, rin = lane & 7;
#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
      uint32_t a[4], b[4];
      {
        const int row = warp * 16 + (m & 1) * 8 + rin, ch = 2 * ki + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                     : "r"(smem_u32(s_k) + swz(row, ch)));
      }
      {
        const int row = (m >> 1) * 8 + rin, ch = 2 * ki + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                     : "r"(smem_u32(s_q) + swz(row, ch)));
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};"
            : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[2 * t]), "r"(b[2 * t + 1]));
      }
    }
    // C fragment: acc[t][0..1] -> token lane/4, q cols 8t + 2(lane%4) + {0,1}; acc[t][2..3] -> token lane/4 + 8.
    // q col c -> row c/4, head c%4: lane%4 even holds heads 0,1 of row 2t + (lane%4)/2, odd holds heads 2,3.
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float s = 0.f;
        s = s + fmaxf(acc[t][2 * h], 0.f);
        s = s + fmaxf(acc[t][2 * h + 1], 0.f);
        const float o = __shfl_xor_sync(0xffffffffu, s, 1);
        const float sum = (lane & 1) ? (o + s) : (s + o);
        const int row = 2 * t + ((lane & 3) >> 1);
        const int pos = base + warp * 16 + (lane >> 2) + 8 * h;
        if ((lane & 1) == 0 && 512 < len[row] && pos < len[row] && pos < p.capacity)
          p.logits[static_cast<int64_t>(row) * p.capacity + pos] = sum / p.scale;
      }
    }
    __syncthreads();
  }
}

}  // namespace qsa_score_pdl_detail

template <bool kUsePDL>
struct QsaScorePdlKernel {
  static constexpr auto kernel = qsa_score_pdl_detail::score_pdl_kernel<kUsePDL>;

  static void run(const tvm::ffi::TensorView q, const tvm::ffi::TensorView k, const tvm::ffi::TensorView table,
                  const tvm::ffi::TensorView lengths, const tvm::ffi::TensorView request,
                  const tvm::ffi::TensorView logits, double scale, int64_t margin, int64_t long_min) {
    using namespace host;
    auto P = SymbolicSize{"pages"};
    auto MP = SymbolicSize{"max_pages"};
    auto C = SymbolicSize{"capacity"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({4, 8, 128}).with_dtype<bf16_t>().with_device(device).verify(q);
    TensorMatcher({P, 16, 1, 128}).with_dtype<bf16_t>().with_device(device).verify(k);
    TensorMatcher({4, MP}).with_dtype<int32_t>().with_device(device).verify(table);
    TensorMatcher({4}).with_dtype<int32_t>().with_device(device).verify(lengths);
    TensorMatcher({4}).with_dtype<int32_t, int64_t>().with_device(device).verify(request);
    TensorMatcher({4, C}).with_dtype<fp32_t>().with_device(device).verify(logits);
    const auto params = qsa_score_pdl_detail::Params{
        .q = static_cast<const __nv_bfloat16*>(q.data_ptr()),
        .k = static_cast<const __nv_bfloat16*>(k.data_ptr()),
        .table = static_cast<const int32_t*>(table.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .request = request.data_ptr(),
        .logits = static_cast<float*>(logits.data_ptr()),
        .max_pages = static_cast<int32_t>(MP.unwrap()),
        .capacity = static_cast<int32_t>(C.unwrap()),
        .pages = static_cast<int32_t>(P.unwrap()),
        .margin = static_cast<int32_t>(margin),
        .request64 = request.dtype().bits == 64 ? 1 : 0,
        .long_min = static_cast<int32_t>(long_min),
        .scale = static_cast<float>(scale),
    };
    LaunchKernel(1024u, qsa_score_pdl_detail::kThreads, device.unwrap(), 0).enable_pdl(kUsePDL)(kernel, params);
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
    path = root / f"qsa_score_pdl_{digest}.cuh"
    if not path.exists():
        tmp = root / f".{path.name}.{os.getpid()}"
        tmp.write_text(_SOURCE)
        os.replace(tmp, path)
    return str(path)


@cache_once
def _module(pdl: bool):
    args = make_cpp_args(pdl)
    return load_jit(
        "qsa_score_pdl",
        *args,
        cuda_files=[_source_path()],
        extra_include_paths=[str(KERNEL_PATH / "csrc")],
        extra_cuda_cflags=["--use_fast_math"],
        cuda_wrappers=[("score_pdl", f"QsaScorePdlKernel<{args}>::run")],
    )


def score_pdl(q, k_cache, page_table, lengths, max_model_len, req_pool_indices, score_scale=None, min_scored_len=512,
              margin=64, out=None, long_min=8192):
    """Drop-in for ``score_mk`` (rows 4); PDL launch. Adds no kernel when the index tensors are already int32."""
    assert min_scored_len == 512 and req_pool_indices.dtype in (torch.int32, torch.int64)
    logits = out if out is not None else torch.empty((4, max_model_len), dtype=torch.float32, device=q.device)
    _module(is_arch_support_pdl()).score_pdl(
        q.contiguous(), k_cache.contiguous(), page_table.to(torch.int32).contiguous(),
        lengths.to(torch.int32).contiguous(), req_pool_indices.contiguous(), logits,
        float(score_scale or math.sqrt(128)), int(margin), int(long_min))
    return logits


__all__ = ["score_pdl"]
