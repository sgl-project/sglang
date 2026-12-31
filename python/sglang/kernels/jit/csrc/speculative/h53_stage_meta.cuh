#pragma once

// H53: per-stage DSA replay metadata in one launch (EAGLE topk-1 spec step, CUDA graph replay).
//
// One kernel writes, for one spec stage (draft decode with all its sibling step backends, target verify, or
// draft extend v2), every buffer the stock replay path writes with ~12-25 launches:
//   * seqlens: cache_seqlens, cu_seqlens_k, dsa_cache_seqlens, dsa_cu_seqlens_k, dsa_seqlens_expanded,
//     paged_mqa_ctx_lens_2d, pooled_cache_seqlens
//     (= _fused_dsa_{decode,target_verify,draft_extend}_metadata_kpool_kernel program 0 + the torch copies);
//   * page tables over each row's live prefix: page_table_1, real_page_table, pooled_real_page_table
//     (= the same kernels' page programs + fused_metadata_copy(_multi) + build_pooled_page_table_64 / floor_divide);
//   * DeepGEMM paged-MQA schedules (= deep_gemm.get_paged_mqa_logits_metadata, legacy SM100 algorithm,
//     sm100_paged_mqa_logits_metadata) for the main, pooled and kpool-plan context lengths;
//   * the KPool write plan (= _update_kpool_write_plan_kernel, effective_n_per_batch copy).
// Integer arithmetic only; each value is computed by the stock formula from the same inputs, so the outputs are
// bitwise equal over every element a consumer reads (page-table tails beyond the live prefix are left untouched;
// the stock path copies uninitialised precompute tails there and every consumer bounds reads by the seqlens).
//
// Roles by blockIdx.x: 0 seqlens; 1 main schedule; 2 pool schedule (decode: pooled; verify/extend: plan);
// 3 kpool write plan; >= 4 page tables (grid-stride over rows x columns).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// Global slots
enum H53Slot : int {
  kMode = 0,  // 0 decode (multi-backend), 1 target verify, 2 draft extend v2
  kBs,
  kNb,         // destination backends (decode siblings), 1..4
  kNextN,      // verify / extend tokens per request
  kRows,       // page-table rows (bs, or bs * next_n)
  kMaxLen,     // page-table scan width (page_table_1 width / max_kv_len)
  kTopk,       // dsa_index_topk
  kKpool,      // dsa_index_kpool
  kPps,        // real_page_span (real page table granularity)
  kIps,        // index_page_size
  kNumSms,     // schedule SM count (rows - 1 of the schedule buffers)
  kSplitMain,  // schedule SPLIT_KV for block_kv 64
  kSplitPool,  // schedule SPLIT_KV for block_kv index_page_size
  kSeqAdd,     // draft_decode_len (chain draft); 0 otherwise
  kSeqPtr,
  kSeqIs64,
  kSeqStride,
  kReqPtr,
  kReqIs64,
  kReqStride,
  kR2tPtr,
  kR2tS0,
  kR2tS1,
  kAccPtr,  // num_accept_tokens (extend: effective_n_per_batch); 0 if absent
  kAccIs64,
  kAccStride,
  kKpOn,
  kKpMaxClosed,
  kKpHasPerQ,
  kKpRptCols,  // real_page_table.shape[1] (kpool plan clamp)
  kPageCtas,
  kB1Stage,
  kGlobalSlots
};

// Per-backend slots, at kBase + j * kPer
enum H53DstSlot : int {
  dCache = 0,
  dCu,
  dPt1,
  dPt1S0,
  dRpt,
  dRptS0,
  dDsa,
  dDsaCu,
  dSexp,
  dSched,
  dCtx,
  dCtxS0,
  dCtxS1,
  dPseq,
  dPrpt,
  dPrptS0,
  dPrptCols,
  dPsched,
  dKReq,
  dKWs,
  dKTls,
  dKWloc,
  dKWlocS0,
  dKPpq,
  dKPq,
  dKPsched,
  dKEffN,
  dSlots
};

constexpr int kH53Base = 32;
constexpr int kH53Per = 32;
constexpr int kH53MaxNb = 4;
constexpr int kH53Slots = kH53Base + kH53MaxNb * kH53Per;
static_assert(kGlobalSlots <= kH53Base, "global slots overflow");
static_assert(dSlots <= kH53Per, "dst slots overflow");

struct H53Params {
  int64_t v[kH53Slots];
};

constexpr int kH53Threads = 256;
constexpr int kH53MaxSchedRows = 4096;
constexpr int kH53MaxBs = 1024;

SGL_DEVICE int64_t h53_g(const H53Params& p, int s) {
  return p.v[s];
}
SGL_DEVICE int64_t h53_d(const H53Params& p, int j, int s) {
  return p.v[kH53Base + j * kH53Per + s];
}
template <typename T>
SGL_DEVICE T* h53_ptr(const H53Params& p, int j, int s) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(h53_d(p, j, s)));
}

SGL_DEVICE int64_t h53_load_int(int64_t ptr, bool is64, int64_t off) {
  return is64 ? reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(ptr))[off]
              : static_cast<int64_t>(reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(ptr))[off]);
}

// seq_lens[b] as the stock kernels read it: tl.load(...).to(tl.int32)
SGL_DEVICE int32_t h53_seq(const H53Params& p, int64_t b) {
  return static_cast<int32_t>(h53_load_int(p.v[kSeqPtr], p.v[kSeqIs64] != 0, b * p.v[kSeqStride]));
}
SGL_DEVICE int64_t h53_req(const H53Params& p, int64_t b) {
  return h53_load_int(p.v[kReqPtr], p.v[kReqIs64] != 0, b * p.v[kReqStride]);
}

// torch floor division (int32 operands, nonzero divisor)
SGL_DEVICE int32_t h53_floordiv(int32_t a, int32_t b) {
  int32_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;
  return q;
}

SGL_DEVICE int32_t h53_dsa_seq(int32_t s, int32_t topk, int32_t kpool) {
  if (kpool <= 1) return s < topk ? s : topk;
  const int32_t full = (s / kpool) * kpool;
  const int32_t sel = full < topk ? full : topk;
  return sel + (s - full);
}

// Context length of request i for a schedule (which: 0 main, 1 pool), stock definitions.
//   decode main: cache_seqlens[b] = seq + add           (ctx 2D [bs, 1])
//   verify main: paged_mqa_ctx_lens_2d = seq + next_n   ([bs, next_n], kIsContextLens2D)
//   extend main: dsa_seqlens_expanded rows              ([bs * next_n, 1])
//   decode pool: max(floor(cache / kpool), 1)           ([bs, 1])
//   verify/extend pool (kpool plan): max(pool_seqlens_per_q, 1) ([bs * next_n, 1])
SGL_DEVICE uint32_t h53_sched_ctx(const H53Params& p, int which, int64_t i) {
  const int mode = static_cast<int>(p.v[kMode]);
  const int32_t n = static_cast<int32_t>(p.v[kNextN]);
  const int32_t kpool = static_cast<int32_t>(p.v[kKpool]);
  int32_t v;
  if (which == 0) {
    if (mode == 0) {
      v = h53_seq(p, i) + static_cast<int32_t>(p.v[kSeqAdd]);
    } else if (mode == 1) {
      v = h53_seq(p, i) + n;
    } else {
      const int64_t b = i / n;
      const int32_t local = static_cast<int32_t>(i - b * n);
      v = h53_seq(p, b) - n + local + 1;
      v = v > 0 ? v : 0;
    }
  } else {
    if (mode == 0) {
      v = h53_floordiv(h53_seq(p, i) + static_cast<int32_t>(p.v[kSeqAdd]), kpool);
    } else {
      const int64_t b = i / n;
      const int32_t k = static_cast<int32_t>(i - b * n);
      const int32_t ws = mode == 1 ? h53_seq(p, b) : h53_seq(p, b) - n;
      v = (ws + k + 1) / kpool;  // triton (C) division, as _update_kpool_write_plan_kernel
    }
    v = v > 1 ? v : 1;  // .clamp(min=1)
  }
  return static_cast<uint32_t>(v);
}

// deep_gemm legacy sm100_paged_mqa_logits_metadata (non-varlen), one CTA. Per-request work in parallel, then a
// sequential inclusive uint32 scan in shared memory (same sums, same order as deep_gemm's prefix).
SGL_DEVICE void h53_schedule(
    const H53Params& p, int which, int64_t num_req, uint32_t next_n, uint32_t split_kv, int32_t* out_ptrs[kH53MaxNb],
    int nb, uint32_t* prefix) {
  const uint32_t tid = threadIdx.x;
  const uint32_t num_sms = static_cast<uint32_t>(p.v[kNumSms]);
  const uint32_t R = static_cast<uint32_t>(num_req);
  for (uint32_t i = tid; i < R; i += blockDim.x) {
    const uint32_t ctx = h53_sched_ctx(p, which, i);
    prefix[i] = ((ctx + split_kv - 1) / split_kv) * next_n;
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0;
    for (uint32_t i = 0; i < R; ++i) {
      acc += prefix[i];
      prefix[i] = acc;
    }
  }
  __syncthreads();
  const uint32_t total = R > 0 ? prefix[R - 1] : 0u;
  const uint32_t q = total / num_sms, rem = total % num_sms;
  for (uint32_t sm = tid; sm <= num_sms; sm += blockDim.x) {
    const uint32_t w = sm * q + (sm < rem ? sm : rem);
    uint32_t lo = 0, hi = R;
    while (lo < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (prefix[mid] <= w)
        lo = mid + 1;
      else
        hi = mid;
    }
    uint32_t qt, ks;
    if (lo < R) {
      const uint32_t w_in = w - (lo == 0 ? 0u : prefix[lo - 1]);
      qt = lo * next_n;
      ks = w_in / next_n;
    } else {
      qt = R * next_n;
      ks = 0;
    }
    for (int j = 0; j < nb; ++j) {
      if (out_ptrs[j] != nullptr) {
        out_ptrs[j][2 * sm] = static_cast<int32_t>(qt);
        out_ptrs[j][2 * sm + 1] = static_cast<int32_t>(ks);
      }
    }
  }
}

__global__ void __launch_bounds__(kH53Threads) h53_stage_meta_kernel(const __grid_constant__ H53Params p) {
  __shared__ uint32_t prefix[kH53MaxSchedRows];
  const int role = blockIdx.x;
  const int mode = static_cast<int>(p.v[kMode]);
  const int64_t bs = p.v[kBs];
  const int nb = static_cast<int>(p.v[kNb]);
  const int32_t n = static_cast<int32_t>(p.v[kNextN]);
  const int32_t topk = static_cast<int32_t>(p.v[kTopk]);
  const int32_t kpool = static_cast<int32_t>(p.v[kKpool]);
  const int32_t add = static_cast<int32_t>(p.v[kSeqAdd]);
  const uint32_t tid = threadIdx.x;

  if (role == 0) {
    // ---- seqlens (program 0 of the fused metadata kernels; torch.cumsum = sequential int32 sum) ----
    __shared__ int32_t s_seq[kH53MaxBs];
    __shared__ uint32_t s_cu[kH53MaxBs + 1];
    uint32_t* s_dcu = prefix;  // [rows + 1]
    const int64_t rows0 = mode == 0 ? bs : bs * n;
    for (int64_t b = tid; b < bs; b += blockDim.x) s_seq[b] = h53_seq(p, b);
    __syncthreads();
    // expanded length of row e (mode 1/2) or cache length of request e (mode 0)
    auto row_len = [&](int64_t e) -> int32_t {
      if (mode == 0) return s_seq[e] + add;
      const int64_t b = e / n;
      const int32_t k = static_cast<int32_t>(e - b * n);
      int32_t ex = mode == 1 ? s_seq[b] + k + 1 : s_seq[b] - n + k + 1;
      if (mode == 2 && ex < 0) ex = 0;
      return ex;
    };
    auto cache_len = [&](int64_t b) -> int32_t {
      const int32_t sb = s_seq[b];
      return mode == 0 ? sb + add : (mode == 1 ? sb + n : sb);
    };
    if (tid == 0) {
      uint32_t cu = 0;
      s_cu[0] = 0;
      for (int64_t b = 0; b < bs; ++b) {
        cu += static_cast<uint32_t>(cache_len(b));
        s_cu[b + 1] = cu;
      }
    } else if (tid == 32) {
      uint32_t dcu = 0;
      s_dcu[0] = 0;
      for (int64_t e = 0; e < rows0; ++e) {
        dcu += static_cast<uint32_t>(h53_dsa_seq(row_len(e), topk, kpool));
        s_dcu[e + 1] = dcu;
      }
    }
    __syncthreads();
    for (int64_t b = tid; b <= bs; b += blockDim.x) {
      const int32_t cache = b < bs ? cache_len(b) : 0;
      for (int j = 0; j < nb; ++j) {
        h53_ptr<int32_t>(p, j, dCu)[b] = static_cast<int32_t>(s_cu[b]);
        if (b == bs) continue;
        h53_ptr<int32_t>(p, j, dCache)[b] = cache;
        if (mode == 0) {
          if (int32_t* ctx = h53_ptr<int32_t>(p, j, dCtx)) ctx[b * h53_d(p, j, dCtxS0)] = cache;
          if (int32_t* ps = h53_ptr<int32_t>(p, j, dPseq)) ps[b] = h53_floordiv(cache, kpool);
        }
      }
    }
    for (int64_t e = tid; e <= rows0; e += blockDim.x) {
      const int32_t len = e < rows0 ? row_len(e) : 0;
      const int32_t d = e < rows0 ? h53_dsa_seq(len, topk, kpool) : 0;
      for (int j = 0; j < nb; ++j) {
        h53_ptr<int32_t>(p, j, dDsaCu)[e] = static_cast<int32_t>(s_dcu[e]);
        if (e == rows0) continue;
        h53_ptr<int32_t>(p, j, dDsa)[e] = d;
        if (mode != 0) {
          h53_ptr<int32_t>(p, j, dSexp)[e] = len;
          if (int32_t* ctx = h53_ptr<int32_t>(p, j, dCtx)) {
            // verify: [bs, next_n] = seq + next_n (fused verify kernel); extend: _to_2d(dsa_seqlens_expanded)
            const int64_t b = e / n;
            const int64_t k = e - b * n;
            const int32_t cv = mode == 1 ? s_seq[b] + n : len;
            ctx[(mode == 1 ? b : e) * h53_d(p, j, dCtxS0) + (mode == 1 ? k * h53_d(p, j, dCtxS1) : 0)] = cv;
          }
        }
      }
    }
    return;
  }

  if (role == 1 || role == 2) {
    int32_t* outs[kH53MaxNb] = {nullptr, nullptr, nullptr, nullptr};
    const int slot = role == 1 ? dSched : (mode == 0 ? dPsched : dKPsched);
    bool any = false;
    for (int j = 0; j < nb; ++j) {
      outs[j] = h53_ptr<int32_t>(p, j, slot);
      any |= outs[j] != nullptr;
    }
    if (!any) return;
    int64_t num_req;
    uint32_t nn;
    if (role == 1) {
      num_req = mode == 2 ? bs * n : bs;
      nn = mode == 1 ? static_cast<uint32_t>(n) : 1u;
    } else {
      num_req = mode == 0 ? bs : bs * n;
      nn = 1u;
    }
    const uint32_t split = static_cast<uint32_t>(role == 1 ? p.v[kSplitMain] : p.v[kSplitPool]);
    h53_schedule(p, role == 1 ? 0 : 1, num_req, nn, split, outs, nb, prefix);
    return;
  }

  if (role == 3) {
    // ---- KPool write plan (_update_kpool_write_plan_kernel; triton int32 C division) ----
    if (p.v[kKpOn] == 0) return;
    const int ips = static_cast<int>(p.v[kIps]);
    const int pps = static_cast<int>(p.v[kPps]);
    const int max_closed = static_cast<int>(p.v[kKpMaxClosed]);
    const int64_t cols = p.v[kKpRptCols];
    const int npq = mode == 0 ? 1 : n;
    const int32_t* r2t = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(p.v[kR2tPtr]));
    auto wstart = [&](int64_t b) -> int32_t {
      const int32_t s = h53_seq(p, b);
      return mode == 0 ? s + add - 1 : (mode == 1 ? s : s - n);
    };
    // per request (and per query) scalars
    for (int64_t b = tid; b < bs; b += blockDim.x) {
      const int32_t ws = wstart(b);
      const int64_t req = h53_req(p, b);
      const int32_t base_pool = ws / kpool;
      const int32_t eff = h53_ptr<int32_t>(p, 0, dKEffN) != nullptr
          ? static_cast<int32_t>(h53_load_int(p.v[kAccPtr], p.v[kAccIs64] != 0, b * p.v[kAccStride]))
          : 0;
      for (int j = 0; j < nb; ++j) {
        if (p.v[kKpHasPerQ]) {
          for (int k = 0; k < npq; ++k) {
            const int64_t row = b * npq + k;
            const int32_t spq = ws + k + 1;
            h53_ptr<int32_t>(p, j, dKPq)[row] = spq;
            h53_ptr<int32_t>(p, j, dKPpq)[row] = spq / kpool;
          }
        }
        h53_ptr<int64_t>(p, j, dKReq)[b] = req;
        h53_ptr<int32_t>(p, j, dKWs)[b] = ws;
        h53_ptr<int32_t>(p, j, dKTls)[b] = base_pool * kpool;
        if (int32_t* e = h53_ptr<int32_t>(p, j, dKEffN)) e[b] = eff;
      }
    }
    // write locations, one (request, closed pool) per thread
    for (int64_t it = tid; it < bs * max_closed; it += blockDim.x) {
      const int64_t b = it / max_closed;
      const int q = static_cast<int>(it - b * max_closed);
      const int32_t ws = wstart(b);
      const int64_t req = h53_req(p, b);
      const int32_t base_pool = ws / kpool;
      const int32_t pool_id = base_pool + q;
      const int32_t group = pool_id / ips;
      int64_t tpr = static_cast<int64_t>(group) * kpool;
      tpr = tpr < 0 ? 0 : tpr;
      tpr = tpr > cols - 1 ? cols - 1 : tpr;
      // real_page_table[b * batch_stride, tpr] as this launch writes it: req_to_token[req, tpr * pps] / pps
      const int32_t tok = r2t[req * p.v[kR2tS0] + tpr * pps * p.v[kR2tS1]];
      const int64_t packed = static_cast<int64_t>(tok / pps) / kpool;
      const int64_t val = packed * ips + (pool_id % ips);
      for (int j = 0; j < nb; ++j) h53_ptr<int64_t>(p, j, dKWloc)[b * h53_d(p, j, dKWlocS0) + q] = val;
    }
    return;
  }

  // ---- page tables over each row's live prefix: CTAs split over rows, 8 independent loads in flight per thread ----
  const int64_t rows = p.v[kRows];
  const int64_t max_len = p.v[kMaxLen];
  const int32_t pps = static_cast<int32_t>(p.v[kPps]);
  const int64_t page_ctas = p.v[kPageCtas];
  const int64_t r2t_s0 = p.v[kR2tS0], r2t_s1 = p.v[kR2tS1];
  const int32_t* r2t = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(p.v[kR2tPtr]));
  // CTAs split over rows (rows are independent; a row's few dependent loads would serialise a per-thread row loop):
  // cpr CTAs per row, each row grid-strided by its CTAs.
  const int64_t prole = role - 4;
  const int64_t cpr = page_ctas >= rows ? page_ctas / rows : 1;
  const int64_t row_step = page_ctas / cpr;
  const int64_t gt = (prole % cpr) * static_cast<int64_t>(kH53Threads) + tid;
  const int64_t gs = cpr * kH53Threads;
  constexpr int kU = 8;  // independent loads in flight per thread
  const int64_t mblocks = (max_len + 127) / 128;
  int32_t* pt1s[kH53MaxNb];
  int32_t* rpts[kH53MaxNb];
  int32_t* prpts[kH53MaxNb];
  int64_t pt1_s0[kH53MaxNb], rpt_s0[kH53MaxNb], prpt_s0[kH53MaxNb], prpt_cols[kH53MaxNb];
#pragma unroll
  for (int j = 0; j < kH53MaxNb; ++j) {
    const bool on = j < nb;
    pt1s[j] = on ? h53_ptr<int32_t>(p, j, dPt1) : nullptr;
    rpts[j] = on ? h53_ptr<int32_t>(p, j, dRpt) : nullptr;
    prpts[j] = on ? h53_ptr<int32_t>(p, j, dPrpt) : nullptr;
    pt1_s0[j] = on ? h53_d(p, j, dPt1S0) : 0;
    rpt_s0[j] = on ? h53_d(p, j, dRptS0) : 0;
    prpt_s0[j] = on ? h53_d(p, j, dPrptS0) : 0;
    prpt_cols[j] = on ? h53_d(p, j, dPrptCols) : 0;
  }
  for (int64_t r = prole / cpr; r < rows; r += row_step) {
    const int64_t b = mode == 0 ? r : r / n;
    const int32_t s = h53_seq(p, b);
    const int32_t kv = mode == 0 ? s + add : (mode == 1 ? s + n : s);
    int64_t blocks = (static_cast<int64_t>(kv) + 127) / 128;  // tl.cdiv on int32 (C division)
    blocks = blocks < mblocks ? blocks : mblocks;
    int64_t live = blocks * 128;
    live = live < max_len ? live : max_len;
    if (live <= 0) continue;
    const int64_t req = h53_req(p, b);
    const int32_t* src = r2t + req * r2t_s0;
    // page_table_1[r, c] = req_to_token[req, c]
    if (pt1s[0] != nullptr) {
      for (int64_t c0 = gt; c0 < live; c0 += kU * gs) {
        int32_t v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
          const int64_t c = c0 + u * gs;
          v[u] = c < live ? __ldg(src + c * r2t_s1) : 0;
        }
#pragma unroll
        for (int j = 0; j < kH53MaxNb; ++j) {
          if (j >= nb) break;
          int32_t* dst = pt1s[j] + r * pt1_s0[j];
#pragma unroll
          for (int u = 0; u < kU; ++u) {
            const int64_t c = c0 + u * gs;
            if (c < live) dst[c] = v[u];
          }
        }
      }
    }
    // real_page_table[r, rc] = req_to_token[req, rc * pps] / pps, rc < cdiv(live, pps)
    const int64_t rlive = (live + pps - 1) / pps;
    for (int64_t rc = gt; rc < rlive; rc += gs) {
      const int32_t rv = __ldg(src + rc * pps * r2t_s1) / pps;
#pragma unroll
      for (int j = 0; j < kH53MaxNb; ++j) {
        if (j >= nb) break;
        rpts[j][r * rpt_s0[j] + rc] = rv;
      }
    }
    // pooled_real_page_table[r, pc] = floor(real_page_table[r, pc * kpool] / kpool), pc < cols
    if (prpts[0] != nullptr) {
      const int64_t plive = (rlive + kpool - 1) / kpool;
      for (int64_t pc = gt; pc < plive; pc += gs) {
        const int32_t rv = __ldg(src + pc * kpool * pps * r2t_s1) / pps;
        const int32_t pv = h53_floordiv(rv, kpool);
#pragma unroll
        for (int j = 0; j < kH53MaxNb; ++j) {
          if (j >= nb) break;
          if (pc < prpt_cols[j]) prpts[j][r * prpt_s0[j] + pc] = pv;
        }
      }
    }
  }
}

// All H53 stages for a single request have one common prefix for every query
// row. Read that prefix once, then fan out to every original destination.
// Never cache across replays. The same slot and length can have a new mapping.
constexpr int kB1RptCtas = 64;

template <int Mode>
__global__ void __launch_bounds__(kH53Threads) h53_b1_stage_meta_kernel(const __grid_constant__ H53Params p) {
  constexpr int rows = Mode == 0 ? 1 : 6;
  const int role = blockIdx.x;
  const int tid = threadIdx.x;
  const int s = h53_seq(p, 0);
  const int cache = Mode == 0 ? s + int(p.v[kSeqAdd]) : (Mode == 1 ? s + rows : s);
  const int ws = cache - rows;

  if (role == 0) {
    if (tid >= 32) return;
    if (tid == 0) {
      h53_ptr<int32_t>(p, 0, dCu)[0] = 0;
      h53_ptr<int32_t>(p, 0, dCu)[1] = cache;
      h53_ptr<int32_t>(p, 0, dCache)[0] = cache;
      h53_ptr<int32_t>(p, 0, dDsaCu)[0] = 0;
      if constexpr (Mode == 0) {
        if (auto* ps = h53_ptr<int32_t>(p, 0, dPseq)) ps[0] = h53_floordiv(cache, 4);
      }
    }
    int len = ws + tid + 1;
    if constexpr (Mode == 2) len = len < 0 ? 0 : len;
    const int d = h53_dsa_seq(len, 2048, 4);
    unsigned sum = d;
#pragma unroll
    for (int off = 1; off < rows; off *= 2) {
      const unsigned a = __shfl_up_sync(0xffffffffu, sum, off);
      if (tid >= off) sum += a;
    }
    if (tid < rows) {
      h53_ptr<int32_t>(p, 0, dDsa)[tid] = d;
      h53_ptr<int32_t>(p, 0, dDsaCu)[tid + 1] = int(sum);
      if constexpr (Mode != 0) h53_ptr<int32_t>(p, 0, dSexp)[tid] = len;
      if (auto* ctx = h53_ptr<int32_t>(p, 0, dCtx)) {
        const int64_t stride = h53_d(p, 0, Mode == 1 ? dCtxS1 : dCtxS0);
        if (tid == 0 || stride) ctx[tid * stride] = Mode == 1 ? cache : len;
      }
    }
    return;
  }

  if (role == 1 || role == 2) {
    // DeepGEMM SM100, split=256. Up to six rows. Compute the same
    // inclusive prefix and upper bound in registers, no CTA barriers.
    const unsigned sm = tid, sms = unsigned(p.v[kNumSms]);
    if (sm > sms) return;
    const bool main = role == 1;
    auto* out = h53_ptr<int32_t>(p, 0, main ? dSched : (Mode == 0 ? dPsched : dKPsched));
    if (!out) return;
    const bool single = Mode == 0 || (Mode == 1 && main);
    const unsigned nn = Mode == 1 && main ? rows : 1;
    const unsigned count = single ? 1 : rows;
    unsigned prefix[rows], total = 0;
#pragma unroll
    for (int i = 0; i < rows; ++i) {
      int ctx = single ? cache : ws + i + 1;
      if (!main) {
        ctx /= 4;
        ctx = ctx < 1 ? 1 : ctx;
      } else if (Mode == 2 && ctx < 0) {
        ctx = 0;
      }
      if (i < count) total += ((unsigned(ctx) + 255u) >> 8) * nn;
      prefix[i] = total;
    }
    const unsigned rem = total % sms;
    const unsigned w = sm * (total / sms) + (sm < rem ? sm : rem);
    unsigned lo = 0, base = 0;
#pragma unroll
    for (int i = 0; i < rows; ++i) {
      if (i < count && prefix[i] <= w) {
        lo = i + 1;
        base = prefix[i];
      }
    }
    out[2 * sm] = int(lo * nn);
    out[2 * sm + 1] = lo < count ? int((w - base) / nn) : 0;
    return;
  }

  const int64_t req = h53_req(p, 0);
  const auto* src = reinterpret_cast<const int32_t*>(p.v[kR2tPtr]) + req * p.v[kR2tS0];
  if (role == 3) {
    if (!p.v[kKpOn]) return;
    const int pool = ws / 4;
    if (tid == 0) {
      h53_ptr<int64_t>(p, 0, dKReq)[0] = req;
      h53_ptr<int32_t>(p, 0, dKWs)[0] = ws;
      h53_ptr<int32_t>(p, 0, dKTls)[0] = pool * 4;
      if (auto* eff = h53_ptr<int32_t>(p, 0, dKEffN))
        eff[0] = int(h53_load_int(p.v[kAccPtr], p.v[kAccIs64] != 0, 0));
    }
    if (tid < rows && p.v[kKpHasPerQ]) {
      h53_ptr<int32_t>(p, 0, dKPq)[tid] = ws + tid + 1;
      h53_ptr<int32_t>(p, 0, dKPpq)[tid] = (ws + tid + 1) / 4;
    }
    if (tid < p.v[kKpMaxClosed]) {
      const int id = pool + tid;
      int col = (id / 64) * 4;
      col = col < 0 ? 0 : col;
      col = col >= p.v[kKpRptCols] ? int(p.v[kKpRptCols]) - 1 : col;
      const int64_t packed = (src[col * 64] / 64) / 4;
      h53_ptr<int64_t>(p, 0, dKWloc)[tid] = packed * 64 + (id % 64);
    }
    return;
  }

  const int end = int(p.v[kMaxLen]);
  const int rounded = ((cache + 127) / 128) * 128;
  const int live = rounded < end ? rounded : end;
  if (live <= 0) return;
  if (role < 4 + kB1RptCtas) {
    auto* rpt = h53_ptr<int32_t>(p, 0, dRpt);
    auto* prpt = h53_ptr<int32_t>(p, 0, dPrpt);
    for (int c = (role - 4) * kH53Threads + tid; c < (live + 63) / 64; c += kB1RptCtas * kH53Threads) {
      const int rv = __ldg(src + c * 64) / 64;
#pragma unroll
      for (int r = 0; r < rows; ++r) rpt[r * h53_d(p, 0, dRptS0) + c] = rv;
      if (prpt && !(c & 3) && c / 4 < h53_d(p, 0, dPrptCols)) {
#pragma unroll
        for (int r = 0; r < rows; ++r) prpt[r * h53_d(p, 0, dPrptS0) + c / 4] = h53_floordiv(rv, 4);
      }
    }
    return;
  }
  auto* dst = h53_ptr<int32_t>(p, 0, dPt1);
  if (!dst) return;
  const int64_t pitch = h53_d(p, 0, dPt1S0);
  const int t = (role - 4 - kB1RptCtas) * kH53Threads + tid;
  const int step = int(p.v[kPageCtas]) * kH53Threads;
  if (((uintptr_t(src) | uintptr_t(dst) | (pitch * sizeof(int))) & 15u) == 0 && !(live & 3)) {
    for (int c = 4 * t; c < live; c += 4 * step) {
      const int4 v = __ldg(reinterpret_cast<const int4*>(src + c));
#pragma unroll
      for (int r = 0; r < rows; ++r) *reinterpret_cast<int4*>(dst + r * pitch + c) = v;
    }
  } else {
    for (int c = t; c < live; c += step) {
      const int v = __ldg(src + c);
#pragma unroll
      for (int r = 0; r < rows; ++r) dst[r * pitch + c] = v;
    }
  }
}

inline bool h53_use_b1(const H53Params& p) {
  const auto& v = p.v;
  const int rows = v[kMode] == 0 ? 1 : 6;
#if SGLANG_GLM53_C1
  return v[kB1Stage] == 1 && v[kMode] >= 0 && v[kMode] <= 2 && v[kBs] == 1 && v[kNb] == 1 &&
#else
  return (v[kB1Stage] & 1) && v[kMode] >= 0 && v[kMode] <= 2 && v[kBs] == 1 && v[kNb] == 1 &&
#endif
         v[kNextN] == rows && v[kRows] == rows && v[kTopk] == 2048 && v[kKpool] == 4 && v[kPps] == 64 &&
         v[kIps] == 64 && v[kSplitMain] == 256 && v[kSplitPool] == 256 && v[kNumSms] > 0 &&
         v[kNumSms] < kH53Threads && v[kKpMaxClosed] <= kH53Threads && v[kKpRptCols] > 0 &&
         v[kMaxLen] > 0 && v[kMaxLen] <= (1 << 26) && v[kR2tS1] == 1 &&
         v[kPageCtas] >= 1 && v[kPageCtas] <= 65536;
}

#if !SGLANG_GLM53_C1
// One CTA per control role. Up to 24 requests x 6 rows fit in a
// 256-thread CTA. All lanes, including inactive ones, enter the scan.
SGL_DEVICE uint32_t h53_cta_prefix(uint32_t value, uint32_t* warps) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 1; off < 32; off *= 2) {
    uint32_t a = __shfl_up_sync(0xffffffffu, value, off);
    if (lane >= off) value += a;
  }
  if (lane == 31) warps[warp] = value;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kH53Threads / 32 - 1; ++w)
    if (w < warp) value += warps[w];
  return value;
}

template <int Mode, int NB>
__global__ void __launch_bounds__(kH53Threads) h53_batch_stage_meta_kernel(const __grid_constant__ H53Params p) {
  constexpr int n = Mode == 0 ? 1 : 6;
  const int bs = int(p.v[kBs]), tid = threadIdx.x, role = blockIdx.x;
  const int b = blockIdx.y;
  const int add = Mode == 0 ? int(p.v[kSeqAdd]) : (Mode == 1 ? 6 : 0);
  const int rows = bs * n;
  if (role < 4 && b > 0) return;
  __shared__ uint32_t warp_prefix[kH53Threads / 32];
  __shared__ uint32_t prefix[kH53Threads];
  if (role == 0) {
    const int b0 = tid / n;
    const int cache = b0 < bs ? h53_seq(p, b0) + add : 0;
    int len = cache - n + (tid % n) + 1;
    if constexpr (Mode == 2) len = len < 0 ? 0 : len;
    const int d = h53_dsa_seq(len, 2048, 4);
    const unsigned dcu = h53_cta_prefix(d, warp_prefix);
    const unsigned cu = h53_cta_prefix(tid % n == 0 ? cache : 0, prefix);
    if (tid >= rows) return;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (tid == 0) {
        h53_ptr<int32_t>(p, j, dCu)[0] = 0;
        h53_ptr<int32_t>(p, j, dDsaCu)[0] = 0;
      }
      if (tid % n == 0) {
        h53_ptr<int32_t>(p, j, dCu)[b0 + 1] = int(cu);
        h53_ptr<int32_t>(p, j, dCache)[b0] = cache;
        if constexpr (Mode == 0) {
          if (auto* ps = h53_ptr<int32_t>(p, j, dPseq)) ps[b0] = h53_floordiv(cache, 4);
        }
      }
      h53_ptr<int32_t>(p, j, dDsa)[tid] = d;
      h53_ptr<int32_t>(p, j, dDsaCu)[tid + 1] = int(dcu);
      if constexpr (Mode != 0) h53_ptr<int32_t>(p, j, dSexp)[tid] = len;
      if (auto* ctx = h53_ptr<int32_t>(p, j, dCtx)) {
        const int64_t off = (Mode == 1 ? b0 : tid) * h53_d(p, j, dCtxS0)
                            + (Mode == 1 ? (tid % n) * h53_d(p, j, dCtxS1) : 0);
        if (Mode != 1 || tid % n == 0 || h53_d(p, j, dCtxS1)) ctx[off] = Mode == 1 ? cache : len;
      }
    }
    return;
  }
  if (role == 1 || role == 2) {
    const bool main = role == 1;
    const unsigned count = Mode == 1 && main ? bs : rows;
    const unsigned nn = Mode == 1 && main ? n : 1;
    const int b0 = Mode == 1 && main ? tid : tid / n;
    int ctx = tid < count ? h53_seq(p, b0) + add : 0;
    if (!(Mode == 1 && main)) ctx += (tid % n) + 1 - n;
    if (!main) {
      ctx /= 4;
      ctx = ctx < 1 ? 1 : ctx;
    } else if (Mode == 2 && ctx < 0) {
      ctx = 0;
    }
    prefix[tid] = h53_cta_prefix(((unsigned(ctx) + 255u) >> 8) * nn, warp_prefix);
    __syncthreads();
    const unsigned sm = tid, sms = unsigned(p.v[kNumSms]);
    if (sm > sms) return;
    const unsigned total = prefix[count - 1];
    const unsigned rem = total % sms;
    const unsigned w = sm * (total / sms) + (sm < rem ? sm : rem);
    unsigned lo = 0, hi = count;
    while (lo < hi) {
      const unsigned mid = (lo + hi) >> 1;
      if (prefix[mid] <= w) lo = mid + 1;
      else hi = mid;
    }
    unsigned base = lo ? prefix[lo - 1] : 0;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      auto* out = h53_ptr<int32_t>(p, j, main ? dSched : (Mode == 0 ? dPsched : dKPsched));
      if (!out) continue;
      out[2 * sm] = int(lo * nn);
      out[2 * sm + 1] = lo < count ? int((w - base) / nn) : 0;
    }
    return;
  }
  const auto* r2t = reinterpret_cast<const int32_t*>(p.v[kR2tPtr]);
  if (role == 3) {
    if (!p.v[kKpOn]) return;
    constexpr int lanes = 8;
    const int b0 = tid / lanes, q = tid % lanes;
    if (b0 >= bs) return;
    const int ws = h53_seq(p, b0) + add - n;
    const int64_t req = h53_req(p, b0);
    const int pool = ws / 4;
    int64_t loc = 0;
    if (q < p.v[kKpMaxClosed]) {
      const int id = pool + q;
      int col = (id / 64) * 4;
      col = col < 0 ? 0 : col;
      col = col >= p.v[kKpRptCols] ? int(p.v[kKpRptCols]) - 1 : col;
      const int64_t packed = (r2t[req * p.v[kR2tS0] + col * 64] / 64) / 4;
      loc = packed * 64 + (id % 64);
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (q == 0) {
        h53_ptr<int64_t>(p, j, dKReq)[b0] = req;
        h53_ptr<int32_t>(p, j, dKWs)[b0] = ws;
        h53_ptr<int32_t>(p, j, dKTls)[b0] = pool * 4;
        if (auto* eff = h53_ptr<int32_t>(p, j, dKEffN))
          eff[b0] = int(h53_load_int(p.v[kAccPtr], p.v[kAccIs64] != 0, b0 * p.v[kAccStride]));
      }
      if (q < n && p.v[kKpHasPerQ]) {
        h53_ptr<int32_t>(p, j, dKPq)[b0 * n + q] = ws + q + 1;
        h53_ptr<int32_t>(p, j, dKPpq)[b0 * n + q] = (ws + q + 1) / 4;
      }
      if (q < p.v[kKpMaxClosed]) h53_ptr<int64_t>(p, j, dKWloc)[b0 * h53_d(p, j, dKWlocS0) + q] = loc;
    }
    return;
  }

  const int cache = h53_seq(p, b) + add;
  const int64_t req = h53_req(p, b);
  const int end = int(p.v[kMaxLen]);
  const int rounded = ((cache + 127) / 128) * 128;
  const int live = rounded < end ? rounded : end;
  if (live <= 0) return;
  const auto* src = r2t + req * p.v[kR2tS0];
  constexpr int rpt_ctas = 32;
  if (role < 4 + rpt_ctas) {
    for (int c = (role - 4) * kH53Threads + tid; c < (live + 63) / 64; c += rpt_ctas * kH53Threads) {
      const int rv = __ldg(src + c * 64) / 64;
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        auto* rpt = h53_ptr<int32_t>(p, j, dRpt);
        auto* prpt = h53_ptr<int32_t>(p, j, dPrpt);
#pragma unroll
        for (int r = 0; r < n; ++r) rpt[(b * n + r) * h53_d(p, j, dRptS0) + c] = rv;
        if (prpt && !(c & 3) && c / 4 < h53_d(p, j, dPrptCols)) {
#pragma unroll
          for (int r = 0; r < n; ++r)
            prpt[(b * n + r) * h53_d(p, j, dPrptS0) + c / 4] = h53_floordiv(rv, 4);
        }
      }
    }
    return;
  }
  if (!h53_ptr<int32_t>(p, 0, dPt1)) return;
  const int start = (role - 4 - rpt_ctas) * kH53Threads + tid;
  const int step = int(p.v[kPageCtas]) * kH53Threads;
  for (int c = start; c < live; c += step) {
    const int v = __ldg(src + c);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      auto* dst = h53_ptr<int32_t>(p, j, dPt1);
#pragma unroll
      for (int r = 0; r < n; ++r) dst[(b * n + r) * h53_d(p, j, dPt1S0) + c] = v;
    }
  }
}

inline bool h53_use_batch(const H53Params& p) {
  const auto& v = p.v;
  const int n = v[kMode] == 0 ? 1 : 6;
  return (v[kB1Stage] & 2) && v[kMode] >= 0 && v[kMode] <= 2 && v[kBs] >= 1 && v[kBs] <= 24 &&
         (v[kMode] == 0 ? v[kNb] == 4 : v[kNb] == 1) &&
         v[kNextN] == n && v[kRows] == v[kBs] * n && v[kTopk] == 2048 && v[kKpool] == 4 &&
         v[kPps] == 64 && v[kIps] == 64 && v[kSplitMain] == 256 && v[kSplitPool] == 256 &&
         v[kNumSms] > 0 && v[kNumSms] < kH53Threads && v[kKpMaxClosed] <= 8 && v[kKpRptCols] > 0 &&
         v[kMaxLen] > 0 && v[kMaxLen] <= (1 << 26) && v[kR2tS1] == 1 &&
         v[kPageCtas] >= 1 && v[kPageCtas] <= 65536;
}

#endif
// Launch from a CPU int64 slot vector (H53Params, built in python/sglang/srt/speculative/h53_glue.py).
// `anchor` is any tensor on the target GPU: it selects the device and its current stream.
inline void h53_stage_meta(tvm::ffi::TensorView slots, tvm::ffi::TensorView anchor) {
  using namespace host;
  RuntimeCheck(slots.device().device_type == kDLCPU, "h53_stage_meta: slots must be a CPU tensor");
  RuntimeCheck(slots.dtype().bits == 64, "h53_stage_meta: slots must be int64");
  RuntimeCheck(slots.numel() == kH53Slots, "h53_stage_meta: slot count ", slots.numel(), " != ", kH53Slots);
  H53Params p{};
  const int64_t* src = static_cast<const int64_t*>(slots.data_ptr());
  for (int i = 0; i < kH53Slots; ++i) p.v[i] = src[i];
  RuntimeCheck(p.v[kNb] >= 1 && p.v[kNb] <= kH53MaxNb, "h53_stage_meta: bad backend count");
  const int64_t bs = p.v[kBs];
  const int64_t sched_rows = p.v[kMode] == 0 ? bs : bs * p.v[kNextN];
  RuntimeCheck(sched_rows < kH53MaxSchedRows, "h53_stage_meta: too many schedule rows");
  RuntimeCheck(bs <= kH53MaxBs, "h53_stage_meta: batch too large");
  if (bs == 0) return;
  const int64_t grid = 4 + p.v[kPageCtas];
  if (h53_use_b1(p)) {
    auto launch = LaunchKernel(static_cast<uint32_t>(grid + kB1RptCtas), kH53Threads, anchor.device());
    if (p.v[kMode] == 0) launch(h53_b1_stage_meta_kernel<0>, p);
    else if (p.v[kMode] == 1) launch(h53_b1_stage_meta_kernel<1>, p);
    else launch(h53_b1_stage_meta_kernel<2>, p);
    return;
  }
#if !SGLANG_GLM53_C1
  if (h53_use_batch(p)) {
    const dim3 dims(static_cast<uint32_t>(grid + 32), static_cast<uint32_t>(bs));
    auto launch = LaunchKernel(dims, kH53Threads, anchor.device());
    if (p.v[kMode] == 0) launch(h53_batch_stage_meta_kernel<0, 4>, p);
    else if (p.v[kMode] == 1) launch(h53_batch_stage_meta_kernel<1, 1>, p);
    else launch(h53_batch_stage_meta_kernel<2, 1>, p);
    return;
  }
#endif
  LaunchKernel(static_cast<uint32_t>(grid), kH53Threads, anchor.device())(h53_stage_meta_kernel, p);
}

}  // namespace sglang
