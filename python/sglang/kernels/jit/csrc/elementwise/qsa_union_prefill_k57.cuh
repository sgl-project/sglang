// K57 (PKERN7): K56 with a lean per-(row, block) path: per-row vtc from one ballot pass (2 barriers, not 10), a
// 10-bit mask of rows whose block is whole (one nibble, the common case) computed once and reused in pass 4, the
// general per-token code only for rows flagged partial. Outputs bitwise equal to K53 / K56.
// K56 (PKERN7): the QSA union build from the top-512 BLOCK ids (K19's output) instead of their [rows, 2051] token
// expansion, with outputs bitwise equal to K53 on _k46_expand's output. Per row the expansion is reproduced exactly:
// valid_token_count vtc = min(4 * count(blocks >= 0), 2048); block column c (thread c) gives tokens 4b..4b+3 when
// 4c < vtc and b >= 0 (each token kept while < seq_len); the partial block's tail tokens [tail_start, visible) sit at
// columns vtc .. vtc + 2. K53's row limit (columns < min(topk, ceil16(min(topk, visible)))) and its < words * 32 check
// apply per column. One nibble atomicOr per (row, block) in pass 1; one or two mask-word atomics per (row, block) in
// pass 4. Passes 2-3 (prefix scan, token emission) are K53's code. Mask words cleared only for the group's own tiles.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace qsa_union_prefill_k57_detail {

constexpr int kThreads = 512;  // = top-512 block columns: thread c owns block column c of every group row
constexpr int kWarps = kThreads / 32;
constexpr int kTile = 128;
constexpr int kBlocks = 512;
constexpr int kRatio = 4;
constexpr int kTokenTopk = kBlocks * kRatio;  // 2048
constexpr int kTopk = kTokenTopk + kRatio - 1;  // 2051 expanded columns (K53's p.topk)

struct Params {
  const int32_t* __restrict__ blocks;   // [R, 512] block ids, row stride blk_stride (-1 = none)
  const int32_t* __restrict__ qpos;     // [R] query position (visible = qpos + 1)
  const int32_t* __restrict__ seqlen;   // [R] sequence length (expansion keeps tokens < seqlen)
  const int64_t* __restrict__ cu_q;     // [B + 1] query rows
  const int32_t* __restrict__ kv_lens;  // [B] context length (prefix + extend)
  const int64_t* __restrict__ cu_k;     // [B + 1] first packed K/V row of each request
  int32_t* __restrict__ tok;            // [G, nt]
  uint32_t* __restrict__ mask;          // [G, nt / 128, kRows, 4]
  int32_t* __restrict__ meta;           // [G, 4]
  int64_t blk_stride;
  int32_t batch;
  int32_t groups;
  int32_t nt;
  int32_t words;
  int32_t oob;
};

template <int kRows>
__global__ void __launch_bounds__(kThreads, 2) qsa_union_prefill_build_kernel(const Params p) {
  extern __shared__ uint32_t smem[];
  uint32_t* bitmap = smem;                 // [words]
  uint32_t* prefix = smem + p.words;       // [words]
  uint32_t* mwords = prefix + p.words;     // [nt / 128, kRows, 4]
  __shared__ int s_b, s_row0, s_rows, s_qrel0, s_qlen, s_kvlen;
  __shared__ int64_t s_kstart;
  __shared__ uint32_t s_warp[kWarps];
  __shared__ uint32_t s_total;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = blockIdx.x;
  if (tid == 0) {
    int found = -1, acc = 0;
    for (int b = 0; b < p.batch; ++b) {
      const int64_t q0 = p.cu_q[b], q1 = p.cu_q[b + 1];
      const int qlen = static_cast<int>(q1 - q0);
      const int ng = (qlen + kRows - 1) / kRows;
      if (g < acc + ng) {
        found = b;
        s_qrel0 = (g - acc) * kRows;
        s_row0 = static_cast<int>(q0) + s_qrel0;
        s_rows = min(kRows, qlen - s_qrel0);
        s_qlen = qlen;
        s_kvlen = p.kv_lens[b];
        s_kstart = p.cu_k[b];
        break;
      }
      acc += ng;
    }
    s_b = found;
  }
  __syncthreads();
  int32_t* meta = p.meta + static_cast<int64_t>(g) * 4;
  if (s_b < 0) {  // more CTAs than groups: an empty group
    if (tid == 0) meta[0] = meta[1] = meta[2] = meta[3] = 0;
    return;
  }
  const int row0 = s_row0, rows = s_rows, qrel0 = s_qrel0, qlen = s_qlen, kv_len = s_kvlen;
  const int64_t k_start = s_kstart;
  const int words = min(p.words, (kv_len + 31) >> 5);
  const int tile_cap = p.nt / kTile;

  for (int w = tid; w < words; w += kThreads) bitmap[w] = 0u;

  // per group row: vtc, the column limit, the token cap, the tail; thread tid's block id of each row
  __shared__ int s_vtc[kRows], s_limit[kRows], s_cap[kRows], s_seqlen[kRows], s_tail0[kRows], s_tailn[kRows];
  __shared__ int s_cnt[kRows * kWarps];
  const int span = words << 5;
  int v[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j)
    v[j] = j < rows ? __ldg(p.blocks + static_cast<int64_t>(row0 + j) * p.blk_stride + tid) : -1;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    const uint32_t m = __ballot_sync(0xffffffffu, v[j] >= 0);
    if (lane == 0) s_cnt[j * kWarps + warp] = __popc(m);
  }
  __syncthreads();
  if (tid < rows) {
    const int j = tid;
    int vbc = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) vbc += s_cnt[j * kWarps + w];
    const int visible = qrel0 + j + kv_len - qlen + 1;
    const int seen = min(kTopk, visible);
    const int sl = p.seqlen[row0 + j];
    s_vtc[j] = min(vbc * kRatio, kTokenTopk);
    s_limit[j] = min(kTopk, (seen + 15) / 16 * 16);
    s_seqlen[j] = sl;
    s_cap[j] = min(sl, span);
    const int vis = p.qpos[row0 + j] + 1;
    s_tail0[j] = (vis / kRatio) * kRatio;
    s_tailn[j] = vis - s_tail0[j];
  }
  __syncthreads();

  // rows whose block (column tid) is whole (fm) or partial (pm, rare: cut by seqlen, the limit or the span)
  const int c0 = tid * kRatio;
  uint32_t fm = 0u, pm = 0u;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    const int b = v[j];
    if (b >= 0 && c0 < s_vtc[j] && c0 < s_limit[j] && b * kRatio < s_cap[j]) {
      if (c0 + kRatio <= s_limit[j] && b * kRatio + kRatio <= s_cap[j]) fm |= 1u << j;
      else pm |= 1u << j;
    }
  }
  auto nib_partial = [&](int j, int b) -> uint32_t {
    const int t0 = b * kRatio;
    uint32_t nib = 0u;
#pragma unroll
    for (int o = 0; o < kRatio; ++o) nib |= (t0 + o < s_cap[j] && c0 + o < s_limit[j]) ? (1u << o) : 0u;
    return nib;
  };
  auto tail_of = [&](int j, int k) -> int {
    const int c = s_vtc[j] + k, t = s_tail0[j] + k;
    return (k < kRatio - 1 && k < s_tailn[j] && t < s_seqlen[j] && c < s_limit[j] && t >= 0 && t < span) ? t : -1;
  };

  // 1. the union: one bit per attended context position (one nibble atomic per row and whole block)
#pragma unroll
  for (int j = 0; j < kRows; ++j)
    if (fm & (1u << j)) atomicOr(bitmap + (v[j] >> 3), 0xFu << ((v[j] & 7) * kRatio));
  if (pm) {
    for (int j = 0; j < kRows; ++j)
      if (pm & (1u << j)) atomicOr(bitmap + (v[j] >> 3), nib_partial(j, v[j]) << ((v[j] & 7) * kRatio));
  }
  if (tid < rows) {
    for (int k = 0; k < kRatio - 1; ++k) {
      const int t = tail_of(tid, k);
      if (t >= 0) atomicOr(bitmap + (t >> 5), 1u << (t & 31));
    }
  }
  __syncthreads();

  // 2. exclusive prefix of the word popcounts (each thread owns a run of consecutive words)
  const int per = (words + kThreads - 1) / kThreads;
  const int w0 = min(words, tid * per), w1 = min(words, w0 + per);
  uint32_t sum = 0;
  for (int w = w0; w < w1; ++w) sum += __popc(bitmap[w]);
  uint32_t incl = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) s_warp[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    const uint32_t v = lane < kWarps ? s_warp[lane] : 0u;
    uint32_t vi = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t u = __shfl_up_sync(0xffffffffu, vi, o);
      if (lane >= o) vi += u;
    }
    if (lane < kWarps) s_warp[lane] = vi - v;
    if (lane == 31) s_total = vi;
  }
  __syncthreads();
  uint32_t run = s_warp[warp] + incl - sum;
  for (int w = w0; w < w1; ++w) {
    prefix[w] = run;
    run += __popc(bitmap[w]);
  }
  __syncthreads();
  const int ntok = static_cast<int>(s_total);
  const int tiles = (ntok + kTile - 1) / kTile;
  for (int w = tid; w < tiles * kRows * 4; w += kThreads) mwords[w] = 0u;

  // 3. the union in position order, as packed K/V rows; the last tile's tail reads the zero row (word-strided)
  int32_t* tok = p.tok + static_cast<int64_t>(g) * p.nt;
  for (int w = tid; w < words; w += kThreads) {
    uint32_t bits = bitmap[w];
    uint32_t pos = prefix[w];
    // nibble by nibble (blocks are mostly whole): a full nibble writes its 4 tokens in one step
    uint32_t nz = (bits | (bits >> 1) | (bits >> 2) | (bits >> 3)) & 0x11111111u;
    const int64_t base = k_start + (static_cast<int64_t>(w) << 5);
    while (nz) {
      const int n = __ffs(nz) - 1;
      const uint32_t nib = (bits >> n) & 0xFu;
      if (nib == 0xFu) {
#pragma unroll
        for (int o = 0; o < 4; ++o) tok[pos + o] = static_cast<int32_t>(base + n + o);
        pos += 4;
      } else {
#pragma unroll
        for (int o = 0; o < 4; ++o)
          if (nib & (1u << o)) tok[pos++] = static_cast<int32_t>(base + n + o);
      }
      nz &= nz - 1u;
    }
  }
  for (int i = ntok + tid; i < tiles * kTile; i += kThreads) tok[i] = p.oob;

  // 4. per tile and group row, the tile's tokens that row attends
  __syncthreads();  // mask words cleared
  auto rank_of = [&](int t) -> uint32_t {
    const int w = t >> 5;
    return prefix[w] + __popc(bitmap[w] & ((1u << (t & 31)) - 1u));
  };
  auto mask_or = [&](int j, uint32_t r, uint32_t bits) {  // bits at ranks r, r + 1, ... (within one 32-rank word)
    atomicOr(mwords + ((r >> 7) * kRows + j) * 4 + ((r >> 5) & 3), bits);
  };
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    if (fm & (1u << j)) {
      const int w = v[j] >> 3;
      const uint32_t r = prefix[w] + __popc(bitmap[w] & ((1u << ((v[j] & 7) * kRatio)) - 1u)), b = r & 31u;
      mask_or(j, r, 0xFu << b);
      if (b > 28u) mask_or(j, r + (32u - b), 0xFu >> (32u - b));
    }
  }
  if (pm) {
    for (int j = 0; j < kRows; ++j) {
      if (!(pm & (1u << j))) continue;
      const uint32_t nib = nib_partial(j, v[j]);
      for (int o = 0; o < kRatio; ++o)
        if (nib & (1u << o)) {
          const uint32_t r = rank_of(v[j] * kRatio + o);
          mask_or(j, r, 1u << (r & 31));
        }
    }
  }
  if (tid < rows) {
    for (int k = 0; k < kRatio - 1; ++k) {
      const int t = tail_of(tid, k);
      if (t >= 0) {
        const uint32_t r = rank_of(t);
        mask_or(tid, r, 1u << (r & 31));
      }
    }
  }
  __syncthreads();
  uint32_t* mask = p.mask + static_cast<int64_t>(g) * tile_cap * kRows * 4;
  for (int i = tid; i < tiles * kRows * 4; i += kThreads) mask[i] = mwords[i];
  if (tid == 0) {
    meta[0] = row0;
    meta[1] = rows;
    meta[2] = ntok;
    meta[3] = tiles;
  }
}

}  // namespace qsa_union_prefill_k57_detail

template <int kRows>
struct QsaUnionPrefillBuildK57 {
  static constexpr auto kernel = qsa_union_prefill_k57_detail::qsa_union_prefill_build_kernel<kRows>;

  static void
  run(const tvm::ffi::TensorView blocks,
      const tvm::ffi::TensorView qpos,
      const tvm::ffi::TensorView seqlen,
      const tvm::ffi::TensorView cu_q,
      const tvm::ffi::TensorView kv_lens,
      const tvm::ffi::TensorView cu_k,
      const tvm::ffi::TensorView tok,
      const tvm::ffi::TensorView mask,
      const tvm::ffi::TensorView meta,
      const int64_t groups,
      const int64_t nt,
      const int64_t words,
      const int64_t oob) {
    using namespace host;
    namespace d = qsa_union_prefill_k57_detail;
    auto R = SymbolicSize{"rows"};
    auto S = SymbolicSize{"block_stride"};
    auto B = SymbolicSize{"batch"};
    auto B1 = SymbolicSize{"batch_plus_one"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto NB = SymbolicSize{"block_topk"};
    TensorMatcher({R, NB}).with_strides({S, 1}).with_dtype<int32_t>().with_device(device).verify(blocks);
    RuntimeCheck(NB.unwrap() == d::kBlocks, "K56 takes 512 block ids per row");
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(qpos);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(seqlen);
    TensorMatcher({B1}).with_dtype<int64_t>().with_device(device).verify(cu_q);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(kv_lens);
    TensorMatcher({B1}).with_dtype<int64_t>().with_device(device).verify(cu_k);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(tok);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(mask);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(meta);
    RuntimeCheck(B1.unwrap() == B.unwrap() + 1, "cu_q must have batch + 1 entries");
    RuntimeCheck(nt % d::kTile == 0 && nt >= std::min<int64_t>(kRows * d::kTopk, words * 32), "bad nt");
    RuntimeCheck(tok.size(0) >= groups * nt, "tok too small");
    RuntimeCheck(mask.size(0) >= groups * (nt / d::kTile) * kRows * 4, "mask too small");
    RuntimeCheck(meta.size(0) >= groups * 4, "meta too small");
    if (groups == 0) return;

    const auto params = d::Params{
        .blocks = static_cast<const int32_t*>(blocks.data_ptr()),
        .qpos = static_cast<const int32_t*>(qpos.data_ptr()),
        .seqlen = static_cast<const int32_t*>(seqlen.data_ptr()),
        .cu_q = static_cast<const int64_t*>(cu_q.data_ptr()),
        .kv_lens = static_cast<const int32_t*>(kv_lens.data_ptr()),
        .cu_k = static_cast<const int64_t*>(cu_k.data_ptr()),
        .tok = static_cast<int32_t*>(tok.data_ptr()),
        .mask = static_cast<uint32_t*>(mask.data_ptr()),
        .meta = static_cast<int32_t*>(meta.data_ptr()),
        .blk_stride = S.unwrap(),
        .batch = static_cast<int32_t>(B.unwrap()),
        .groups = static_cast<int32_t>(groups),
        .nt = static_cast<int32_t>(nt),
        .words = static_cast<int32_t>(words),
        .oob = static_cast<int32_t>(oob),
    };
    const size_t smem = sizeof(uint32_t) * (2 * static_cast<size_t>(words) + static_cast<size_t>(nt / d::kTile) * kRows * 4);
    runtime::set_max_dynamic_smem(kernel, smem);
    LaunchKernel(static_cast<uint32_t>(groups), d::kThreads, device.unwrap(), smem)(kernel, params);
  }
};

}  // namespace sglang
