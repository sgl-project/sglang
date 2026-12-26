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

// deep_gemm legacy sm100_paged_mqa_logits_metadata (non-varlen), one CTA.
SGL_DEVICE void h53_schedule(
    const H53Params& p, int which, int64_t num_req, uint32_t next_n, uint32_t split_kv, int32_t* out_ptrs[kH53MaxNb],
    int nb, uint32_t* prefix) {
  const uint32_t tid = threadIdx.x;
  const uint32_t num_sms = static_cast<uint32_t>(p.v[kNumSms]);
  const uint32_t R = static_cast<uint32_t>(num_req);
  if (tid == 0) {
    uint32_t acc = 0;
    for (uint32_t i = 0; i < R; ++i) {
      const uint32_t ctx = h53_sched_ctx(p, which, i);
      acc += ((ctx + split_kv - 1) / split_kv) * next_n;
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
    // ---- seqlens (program 0 of the fused metadata kernels; torch.cumsum order is a sequential int32 sum) ----
    if (tid == 0) {
      int32_t cu = 0, dcu = 0;
      for (int j = 0; j < nb; ++j) {
        h53_ptr<int32_t>(p, j, dCu)[0] = 0;
        h53_ptr<int32_t>(p, j, dDsaCu)[0] = 0;
      }
      for (int64_t b = 0; b < bs; ++b) {
        const int32_t s = h53_seq(p, b);
        const int32_t cache = mode == 0 ? s + add : (mode == 1 ? s + n : s);
        cu += cache;
        for (int j = 0; j < nb; ++j) {
          h53_ptr<int32_t>(p, j, dCache)[b] = cache;
          h53_ptr<int32_t>(p, j, dCu)[1 + b] = cu;
        }
        if (mode == 0) {
          const int32_t d = h53_dsa_seq(cache, topk, kpool);
          dcu += d;
          for (int j = 0; j < nb; ++j) {
            h53_ptr<int32_t>(p, j, dDsa)[b] = d;
            h53_ptr<int32_t>(p, j, dDsaCu)[1 + b] = dcu;
            if (int32_t* ctx = h53_ptr<int32_t>(p, j, dCtx)) ctx[b * h53_d(p, j, dCtxS0)] = cache;
            if (int32_t* ps = h53_ptr<int32_t>(p, j, dPseq)) ps[b] = h53_floordiv(cache, kpool);
          }
        } else {
          for (int32_t k = 0; k < n; ++k) {
            const int64_t e = b * n + k;
            int32_t ex = mode == 1 ? s + k + 1 : s - n + k + 1;
            if (mode == 2 && ex < 0) ex = 0;
            const int32_t d = h53_dsa_seq(ex, topk, kpool);
            dcu += d;
            for (int j = 0; j < nb; ++j) {
              h53_ptr<int32_t>(p, j, dSexp)[e] = ex;
              h53_ptr<int32_t>(p, j, dDsa)[e] = d;
              h53_ptr<int32_t>(p, j, dDsaCu)[1 + e] = dcu;
              if (int32_t* ctx = h53_ptr<int32_t>(p, j, dCtx)) {
                // verify: [bs, next_n] = seq + next_n (fused verify kernel); extend: _to_2d(dsa_seqlens_expanded)
                const int32_t cv = mode == 1 ? s + n : ex;
                ctx[(mode == 1 ? b : e) * h53_d(p, j, dCtxS0) + (mode == 1 ? k * h53_d(p, j, dCtxS1) : 0)] = cv;
              }
            }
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
    for (int64_t b = tid; b < bs; b += blockDim.x) {
      const int32_t s = h53_seq(p, b);
      const int32_t ws = mode == 0 ? s + add - 1 : (mode == 1 ? s : s - n);
      const int64_t req = h53_req(p, b);
      const int32_t base_pool = ws / kpool;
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
        for (int q = 0; q < max_closed; ++q) {
          const int32_t pool_id = base_pool + q;
          const int32_t group = pool_id / ips;
          int64_t tpr = static_cast<int64_t>(group) * kpool;
          tpr = tpr < 0 ? 0 : tpr;
          tpr = tpr > cols - 1 ? cols - 1 : tpr;
          // real_page_table[b * batch_stride, tpr] as this launch writes it: req_to_token[req, tpr * pps] / pps
          const int32_t tok = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(
              p.v[kR2tPtr]))[req * p.v[kR2tS0] + tpr * pps * p.v[kR2tS1]];
          const int64_t packed = static_cast<int64_t>(tok / pps) / kpool;
          h53_ptr<int64_t>(p, j, dKWloc)[b * h53_d(p, j, dKWlocS0) + q] = packed * ips + (pool_id % ips);
        }
        if (int32_t* eff = h53_ptr<int32_t>(p, j, dKEffN)) {
          eff[b] = static_cast<int32_t>(h53_load_int(p.v[kAccPtr], p.v[kAccIs64] != 0, b * p.v[kAccStride]));
        }
      }
    }
    return;
  }

  // ---- page tables over each row's live prefix ----
  const int64_t rows = p.v[kRows];
  const int64_t max_len = p.v[kMaxLen];
  const int32_t pps = static_cast<int32_t>(p.v[kPps]);
  const int64_t page_ctas = p.v[kPageCtas];
  const int64_t r2t_s0 = p.v[kR2tS0], r2t_s1 = p.v[kR2tS1];
  const int32_t* r2t = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(p.v[kR2tPtr]));
  const int64_t prole = role - 4;
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t b = mode == 0 ? r : r / n;
    const int32_t s = h53_seq(p, b);
    const int32_t kv = mode == 0 ? s + add : (mode == 1 ? s + n : s);
    int64_t blocks = (static_cast<int64_t>(kv) + 127) / 128;  // tl.cdiv on int32 (C division)
    const int64_t mblocks = (max_len + 127) / 128;
    blocks = blocks < mblocks ? blocks : mblocks;
    int64_t live = blocks * 128;
    live = live < max_len ? live : max_len;
    if (live <= 0) continue;
    const int64_t req = h53_req(p, b);
    const int32_t* src = r2t + req * r2t_s0;
    for (int64_t c = prole * kH53Threads + tid; c < live; c += page_ctas * kH53Threads) {
      const int32_t v = src[c * r2t_s1];
      const bool real_col = (c % pps) == 0;
      for (int j = 0; j < nb; ++j) {
        if (int32_t* pt1 = h53_ptr<int32_t>(p, j, dPt1)) pt1[r * h53_d(p, j, dPt1S0) + c] = v;
        if (real_col) {
          const int64_t rc = c / pps;
          const int32_t rv = v / pps;
          h53_ptr<int32_t>(p, j, dRpt)[r * h53_d(p, j, dRptS0) + rc] = rv;
          if (int32_t* prpt = h53_ptr<int32_t>(p, j, dPrpt)) {
            if (rc % kpool == 0 && rc / kpool < h53_d(p, j, dPrptCols)) {
              prpt[r * h53_d(p, j, dPrptS0) + rc / kpool] = h53_floordiv(rv, kpool);
            }
          }
        }
      }
    }
  }
}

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
  RuntimeCheck(sched_rows <= kH53MaxSchedRows, "h53_stage_meta: too many schedule rows");
  if (bs == 0) return;
  const int64_t grid = 4 + p.v[kPageCtas];
  LaunchKernel(static_cast<uint32_t>(grid), kH53Threads, anchor.device())(h53_stage_meta_kernel, p);
}

}  // namespace sglang
