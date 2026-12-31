# SPDX-License-Identifier: Apache-2.0
"""Union build for PAIRATT2 as one JIT CUDA kernel (one 1,024-thread block a pair).

Pairs: two adjacent query rows of one request (positions 0-1, 2-3, ...; a request's odd last row alone),
from cu_seq (request starts, B + 1) and cu_pair (pair starts, B + 1), both int32 on the GPU.
Per pair: both rows' top-k physical ids (-1 = none) as 32-bit keys (id << 1 | token) are bitonic-sorted in
shared memory; equal ids are adjacent, so the union in ascending id order and each union row's two token bits
come from one scan. Output (same layout as the torch reference ``pa2.build_pairs``):
tok [G, NT] int32 (union rows, entries past ``listed`` not written), mask [G, NT / 64, 2, 2] int32 (bit j of
word w of token t: union row 64 tile + 32 w + j was selected by token t), meta [G, 4] int32 = row0, rows,
listed, tiles; listed [G] int32. Physical ids must be < 2^30.

With request offsets (B + 1, host list; a request's ids are its offset + position, position < the row's KV
length, as in the logical plan's scratch rows) and the longest request <= MAX_POS, the union comes from two
bitmaps over the pair's positions in shared memory instead (no sort); same outputs.
"""
import torch
from torch.utils.cpp_extension import load_inline

_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

// 4,096 keys a block, 512 threads x 8 consecutive keys: bitonic stages with partner distance j < 8 in registers,
// 8 <= j < 256 by warp shuffles, j >= 256 through shared memory (10 of the 78 stages).
constexpr int N = 4096, NT_ = 512, E = 8;

__device__ __forceinline__ void cas(unsigned& x, unsigned& y, bool up) {
  const unsigned lo = min(x, y), hi = max(x, y);
  x = up ? lo : hi; y = up ? hi : lo;
}

__global__ void __launch_bounds__(NT_) union_build_kernel(
    const int* __restrict__ phys, int ld, const int* __restrict__ seq_lens, const int* __restrict__ cu_seq, const int* __restrict__ cu_pair, int B,
    int NT, int bits, int* __restrict__ tok, int* __restrict__ mask, int* __restrict__ meta, int* __restrict__ listed) {
  __shared__ unsigned key[N];
  __shared__ unsigned mw[2][N / 32];
  __shared__ int wsum[NT_ / 32];
  const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, wid = t >> 5;
  const unsigned SENT = bits >= 32 ? 0xffffffffu : ((1u << bits) - 1u);
  int lo = 0, hi = B;
  while (hi - lo > 1) { int m = (lo + hi) >> 1; if (cu_pair[m] <= g) lo = m; else hi = m; }
  const int row0 = cu_seq[lo] + 2 * (g - cu_pair[lo]);
  const int rows = (row0 + 1 < cu_seq[lo + 1]) ? 2 : 1;
  unsigned v[E];
  {
    const int i0 = t * E, tk = i0 / 2048;
    // a row's entries past its query's KV length are not selected rows (today's kernel reads min(top-k, seq_len))
    const int lim = (tk < rows) ? (seq_lens ? min(2048, seq_lens[row0 + tk]) : 2048) : 0;
    if (tk < rows) {
      const int4* p = reinterpret_cast<const int4*>(phys + (long)(row0 + tk) * ld + (i0 % 2048));
      const int4 x0 = __ldg(p), x1 = __ldg(p + 1);
      const int xs[E] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int e = 0; e < E; ++e) v[e] = (xs[e] < 0 || (i0 % 2048) + e >= lim) ? SENT : ((unsigned)xs[e] << 1 | (unsigned)tk);
    } else {
#pragma unroll
      for (int e = 0; e < E; ++e) v[e] = SENT;
    }
  }
  for (int i = t; i < 2 * (N / 32); i += NT_) (&mw[0][0])[i] = 0u;
#pragma unroll
  for (int k = 2; k <= N; k <<= 1) {
    if (k >= 512) {
#pragma unroll
      for (int e = 0; e < E; ++e) key[t * E + e] = v[e];
      __syncthreads();
#pragma unroll
      for (int j = k >> 1; j >= 256; j >>= 1) {
#pragma unroll
        for (int r = 0; r < N / 2 / NT_; ++r) {
          const int i = t + r * NT_;
          const int a = 2 * i - (i & (j - 1)), b = a + j;
          unsigned x = key[a], y = key[b];
          cas(x, y, (a & k) == 0);
          key[a] = x; key[b] = y;
        }
        __syncthreads();
      }
#pragma unroll
      for (int e = 0; e < E; ++e) v[e] = key[t * E + e];
      __syncthreads();
    }
#pragma unroll
    for (int j = (k >> 1) < 128 ? (k >> 1) : 128; j >= 8; j >>= 1) {
      const int m = j / E;  // partner thread = t ^ m (same warp)
      const bool lower = (lane & m) == 0;
      const bool up = ((t * E) & k) == 0;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const unsigned o = __shfl_xor_sync(0xffffffffu, v[e], m);
        v[e] = (lower == up) ? min(v[e], o) : max(v[e], o);
      }
    }
#pragma unroll
    for (int j = (k >> 1) < 4 ? (k >> 1) : 4; j >= 1; j >>= 1) {
#pragma unroll
      for (int e = 0; e < E; ++e)
        if ((e & j) == 0) cas(v[e], v[e + j], ((t * E + e) & k) == 0);
    }
  }
#pragma unroll
  for (int e = 0; e < E; ++e) key[t * E + e] = v[e];
  __syncthreads();
  int h[E], c = 0;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int i = t * E + e;
    h[e] = v[e] != SENT && (i == 0 || (key[i - 1] >> 1) != (v[e] >> 1));
    c += h[e];
  }
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
  if (lane == 31) wsum[wid] = incl;
  __syncthreads();
  if (wid == 0) {
    int s = lane < NT_ / 32 ? wsum[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += y; }
    if (lane < NT_ / 32) wsum[lane] = s;
  }
  __syncthreads();
  int idx = incl - c + (wid > 0 ? wsum[wid - 1] : 0) - 1;
  const int total = wsum[NT_ / 32 - 1];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    if (v[e] == SENT) continue;
    if (h[e]) { ++idx; tok[(long)g * NT + idx] = (int)(v[e] >> 1); }
    atomicOr(&mw[v[e] & 1u][idx >> 5], 1u << (idx & 31));
  }
  __syncthreads();
  for (int i = t; i < (NT / 64) * 4; i += NT_) {
    const int tile = i >> 2, tk = (i >> 1) & 1, w = i & 1;
    mask[(long)g * (NT / 16) + i] = (int)mw[tk][2 * tile + w];
  }
  if (t == 0) {
    meta[g * 4 + 0] = row0; meta[g * 4 + 1] = rows; meta[g * 4 + 2] = total; meta[g * 4 + 3] = (total + 63) / 64;
    listed[g] = total;
  }
}

// Bitmap build: one bit a position and token over the request's positions [0, len) in shared memory (dynamic, sized
// per launch by the host). Union index of a selected position = union bits below it: per 32-bit word a prefix of
// popcounts, plus the popcount of the lower bits of its word. tok is staged over the bitmaps, then copied out.
template <int MINB>
__global__ void __launch_bounds__(NT_, MINB) union_bitmap_kernel(
    const int* __restrict__ phys, int ld, const int* __restrict__ seq_lens, const int* __restrict__ cu_seq, const int* __restrict__ cu_pair,
    const int* __restrict__ offs, int B, int NT, int* __restrict__ tok, int* __restrict__ mask, int* __restrict__ meta, int* __restrict__ listed) {
  extern __shared__ uint4 dyn[];
  unsigned* bm = reinterpret_cast<unsigned*>(dyn);  // [2][W4] token bitmaps -> union words, word prefixes -> tok
  __shared__ unsigned mw[2][N / 32];
  __shared__ int wsum[NT_ / 32];
  const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, wid = t >> 5;
  int lo = 0, hi = B;
  while (hi - lo > 1) { int m = (lo + hi) >> 1; if (cu_pair[m] <= g) lo = m; else hi = m; }
  const int row0 = cu_seq[lo] + 2 * (g - cu_pair[lo]);
  const int rows = (row0 + 1 < cu_seq[lo + 1]) ? 2 : 1;
  const int off = offs[lo];
  const int len = offs[lo + 1] - off;  // not seq_lens: the caller clips those to the top-k width
  const int W = (len + 31) >> 5, W4 = (W + 3) & ~3;
  for (int i = t; i < W4 / 2; i += NT_) dyn[i] = make_uint4(0u, 0u, 0u, 0u);
  for (int i = t; i < N / 16; i += NT_) (&mw[0][0])[i] = 0u;
  // v = position (< 2^19), later | union index << 20; ~0 = not selected. Ids outside [off, off + len) are not rows
  // of this pair's request (never in the served path) and are dropped rather than written past the bitmap.
  unsigned v[E];
  const int i0 = t * E, tk = i0 / 2048;
  {
    const int lim = (tk < rows) ? (seq_lens ? min(2048, seq_lens[row0 + tk]) : 2048) : 0;
    if (tk < rows) {
      const int4* p = reinterpret_cast<const int4*>(phys + (long)(row0 + tk) * ld + (i0 % 2048));
      const int4 x0 = __ldg(p), x1 = __ldg(p + 1);
      const int xs[E] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const unsigned q = (unsigned)(xs[e] - off);
        v[e] = (xs[e] < 0 || (i0 % 2048) + e >= lim || q >= (unsigned)len) ? ~0u : q;
      }
    } else {
#pragma unroll
      for (int e = 0; e < E; ++e) v[e] = ~0u;
    }
  }
  __syncthreads();
  {
    // a thread's 8 entries are adjacent top-k slots: OR the bits of one word in registers, one atomic a word
    unsigned* own = bm + tk * W4;
    unsigned cw = 0, cb = 0;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      if (v[e] == ~0u) continue;
      if ((v[e] >> 5) != cw) { if (cb) atomicOr(own + cw, cb); cw = v[e] >> 5; cb = 0; }
      cb |= 1u << (v[e] & 31);
    }
    if (cb) atomicOr(own + cw, cb);
  }
  __syncthreads();
  // each warp scans a contiguous run of words, 32 at a time (lanes read adjacent words: no bank conflicts)
  const int CW = (W + NT_ - 1) / NT_ * 32, wb = min(W, wid * CW), we = min(W, wb + CW);
  int c = 0;
  for (int w = wb + lane; w < we; w += 32) c += __popc(bm[w] | bm[W4 + w]);
#pragma unroll
  for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
  if (lane == 0) wsum[wid] = c;
  __syncthreads();
  if (wid == 0) {
    int s = lane < NT_ / 32 ? wsum[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += y; }
    if (lane < NT_ / 32) wsum[lane] = s;
  }
  __syncthreads();
  const int total = wsum[NT_ / 32 - 1];
  int run = wid > 0 ? wsum[wid - 1] : 0;
  for (int s = wb; s < we; s += 32) {
    const int w = s + lane;
    const unsigned u = w < we ? (bm[w] | bm[W4 + w]) : 0u;
    const int n = __popc(u);
    int x = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (w < we) { bm[w] = u; bm[W4 + w] = (unsigned)(run + x - n); }
    run += __shfl_sync(0xffffffffu, x, 31);
  }
  __syncthreads();
  {
    unsigned cw = 0, cb = 0;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      if (v[e] == ~0u) continue;
      const unsigned w = v[e] >> 5, idx = bm[W4 + w] + __popc(bm[w] & ((1u << (v[e] & 31)) - 1u));
      if ((idx >> 5) != cw) { if (cb) atomicOr(&mw[tk][cw], cb); cw = idx >> 5; cb = 0; }
      cb |= 1u << (idx & 31);
      v[e] |= idx << 20;
    }
    if (cb) atomicOr(&mw[tk][cw], cb);
  }
  __syncthreads();
  // a row selected by both tokens (or twice by one) is written more than once, always with the same id
#pragma unroll
  for (int e = 0; e < E; ++e)
    if (v[e] != ~0u) bm[v[e] >> 20] = (unsigned)off + (v[e] & 0xfffffu);
  __syncthreads();
  for (int i = t; i < total; i += NT_) tok[(long)g * NT + i] = (int)bm[i];
  for (int i = t; i < (NT / 64) * 4; i += NT_) {
    const int tile = i >> 2, tk2 = (i >> 1) & 1, w = i & 1;
    mask[(long)g * (NT / 16) + i] = (int)mw[tk2][2 * tile + w];
  }
  if (t == 0) {
    meta[g * 4 + 0] = row0; meta[g * 4 + 1] = rows; meta[g * 4 + 2] = total; meta[g * 4 + 3] = (total + 63) / 64;
    listed[g] = total;
  }
}

// 4 blocks of 512 threads an SM (the thread limit) need <= 32 registers and <= ~54 KB of shared memory a block.
constexpr int SMEM4 = 52 * 1024;
using BitmapKernel = decltype(&union_bitmap_kernel<4>);

// Sets the shared-memory limit of every variant once, which also loads them all now, not at their first launch.
void init(int64_t max_smem) {
  const BitmapKernel ks[] = {&union_bitmap_kernel<4>, &union_bitmap_kernel<3>};
  for (BitmapKernel k : ks) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)max_smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  }
  cudaFuncAttributes a;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, union_build_kernel));
}

void union_build(torch::Tensor phys, torch::Tensor seq_lens, torch::Tensor cu_seq, torch::Tensor cu_pair, torch::Tensor offs, int64_t smem,
                 torch::Tensor tok, torch::Tensor mask, torch::Tensor meta, torch::Tensor listed, int64_t kv_rows) {
  int bits = 2;
  while ((1ll << (bits - 1)) <= kv_rows) ++bits;  // id << 1 | token < 2^bits - 1 (the sentinel)
  TORCH_CHECK(bits <= 32, "kv rows < 2^31");
  const int G = tok.size(0), NT = tok.size(1), B = cu_seq.size(0) - 1, K = phys.size(1);
  TORCH_CHECK(K == 2048 && NT <= 4096 && NT % 64 == 0 && phys.stride(0) % 4 == 0 && phys.stride(1) == 1, "phys [T, 2048] int32, NT <= 4096");
  TORCH_CHECK(smem == 0 || offs.numel() == B + 1, "offsets: B + 1");
  if (G == 0) return;
  auto st = c10::cuda::getCurrentCUDAStream();
  const int* sl = seq_lens.numel() ? seq_lens.data_ptr<int>() : nullptr;
  if (smem > 0) {
    const BitmapKernel k = smem <= SMEM4 ? &union_bitmap_kernel<4> : &union_bitmap_kernel<3>;
    k<<<G, NT_, smem, st>>>(phys.data_ptr<int>(), phys.stride(0), sl, cu_seq.data_ptr<int>(), cu_pair.data_ptr<int>(), offs.data_ptr<int>(), B, NT,
        tok.data_ptr<int>(), mask.data_ptr<int>(), meta.data_ptr<int>(), listed.data_ptr<int>());
    return;
  }
  union_build_kernel<<<G, NT_, 0, st>>>(phys.data_ptr<int>(), phys.stride(0), sl, cu_seq.data_ptr<int>(), cu_pair.data_ptr<int>(), B, NT, bits,
      tok.data_ptr<int>(), mask.data_ptr<int>(), meta.data_ptr<int>(), listed.data_ptr<int>());
}
"""
_mod = None
# Longest request (KV positions) for the bitmap build: 2 x 64 KB of bitmaps, 1 block an SM; longer ones sort.
MAX_POS = 1 << 19


def _smem(offsets):
    """Dynamic shared memory of the bitmap build for these request offsets, or 0 (the sort)."""
    n = max((b - a for a, b in zip(offsets, offsets[1:])), default=MAX_POS + 1)
    if n > MAX_POS:
        return 0
    return 4 * max(2 * (((n + 31) // 32 + 3) // 4 * 4), 4096)


def _ext():
    global _mod
    if _mod is None:
        _mod = load_inline('pa2_union_build8', cpp_sources='void union_build(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, '
                           'int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t); void init(int64_t);',
                           cuda_sources=_SRC, functions=['union_build', 'init'], extra_cuda_cflags=['-O3'], verbose=False)
        _mod.init(_smem([0, MAX_POS]))
    return _mod


def _sl(seq_lens, dev):
    """Per query row KV length (entries of a top-k row at or past it are ignored), or none."""
    if seq_lens is None:
        return torch.empty(0, dtype=torch.int32, device=dev)
    return seq_lens.to(torch.int32).contiguous()


def build_pairs_jit(phys, cu_seq, n_pairs_per_req, NT=4096, kv_rows=1 << 30, seq_lens=None, offsets=None):
    """phys [T, 2048] int32, cu_seq [B + 1] int32 (GPU), n_pairs_per_req: host list (ceil(len / 2) a request),
    offsets: host list of request offsets (B + 1) or none."""
    dev = phys.device
    cp = [0]
    for n in n_pairs_per_req:
        cp.append(cp[-1] + n)
    G = cp[-1]
    B1, offs = len(cp), offsets or []
    cu_pair = torch.tensor(cp + offs, dtype=torch.int32, device=dev)
    tok = torch.empty(G, NT, dtype=torch.int32, device=dev)
    mask = torch.empty(G, NT // 64, 2, 2, dtype=torch.int32, device=dev)
    meta = torch.empty(G, 4, dtype=torch.int32, device=dev)
    listed = torch.empty(G, dtype=torch.int32, device=dev)
    _ext().union_build(phys, _sl(seq_lens, dev), cu_seq, cu_pair[:B1], cu_pair[B1:], _smem(offs), tok, mask, meta, listed, int(kv_rows))
    return {'tok': tok, 'mask': mask, 'meta': meta, 'listed': listed, 'nt': NT, 'groups': G}


def build_pairs_from_lens(phys, extend_lens, NT=4096, kv_rows=1 << 30, seq_lens=None, offsets=None):
    """Served form: request lengths as a host list; request and pair starts (and request offsets, if given)
    go to the GPU in one pinned non-blocking copy (a pageable copy would wait for the stream every layer)."""
    dev = phys.device
    cs, cp = [0], [0]
    for n in extend_lens:
        cs.append(cs[-1] + n)
        cp.append(cp[-1] + (n + 1) // 2)
    B1, offs = len(cs), offsets or []
    starts = torch.tensor(cs + cp + offs, dtype=torch.int32).pin_memory().to(dev, non_blocking=True)
    G = cp[-1]
    tok = torch.empty(G, NT, dtype=torch.int32, device=dev)
    mask = torch.empty(G, NT // 64, 2, 2, dtype=torch.int32, device=dev)
    meta = torch.empty(G, 4, dtype=torch.int32, device=dev)
    listed = torch.empty(G, dtype=torch.int32, device=dev)
    _ext().union_build(phys, _sl(seq_lens, dev), starts[:B1], starts[B1:2 * B1], starts[2 * B1:], _smem(offs), tok, mask, meta, listed,
                       int(kv_rows))
    return {'tok': tok, 'mask': mask, 'meta': meta, 'listed': listed, 'nt': NT, 'groups': G}


def from_rid(rid):
    """cu_seq and pairs a request from a per-row request id (rows of a request contiguous)."""
    T = rid.numel()
    start = torch.ones(T, dtype=torch.bool, device=rid.device)
    start[1:] = rid[1:] != rid[:-1]
    st = start.nonzero().flatten().tolist() + [T]
    lens = [b - a for a, b in zip(st[:-1], st[1:])]
    return torch.tensor(st, dtype=torch.int32, device=rid.device), [(n + 1) // 2 for n in lens]
