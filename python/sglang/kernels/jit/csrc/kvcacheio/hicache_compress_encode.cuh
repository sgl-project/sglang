// HiCache compressed host tier: write-back encoder (sglang.srt.mem_cache.pool_host.compressed,
// SGLANG_HICACHE_COMPRESS; format in sglang.srt.mem_cache.hicache_compress).
//
// KV: one CTA per page, one warp per block b = 2 * layer + kv ([64 tok][512 B] of one device layer page).
//   1. Size pass: each lane replays the decoder's refill rule on its own code lengths, so the block's word
//      count is the warp sum of the lanes' reserved words (no ballots, no stores).
//   2. A CTA prefix sum places the blocks in the slot (16 B aligned); a page that does not fit is spilled.
//   3. Encode pass: the reference encoder in hicache_compress.py word for word, its words staged in a per-warp
//      shared-memory ring and written to the pinned host slot as whole 128 B lines once every lane has passed
//      them (the minimum of the lanes' oldest pending word). A ring that would wrap over unwritten words
//      (pathological lane skew) abandons the code and spills the page.
//   Spill: raw[0, P) into the slot payload, raw[P, RAW) into the page's reserved tail (block-major raw order).
//   The header is written last; the host sees all of it after this kernel, before the write's finish event.
// Indexer: one warp per page, the page ([13 layers][16][128]) one block; same passes, no CTA prefix.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>

#include <cstdint>

namespace sglang {

namespace device::hicache_compress {

inline constexpr uint32_t kFull = 0xffffffffu;
inline constexpr int kStep = 2;          // symbols per refill check (KSTEP)
inline constexpr int kT = 22;            // refill threshold in bits (2 * LMAX)
inline constexpr int kHdr = 64;          // header bytes
inline constexpr uint32_t kRing = 512;   // words of per-warp output staging (power of two, multiple of 128)
inline constexpr uint32_t kFlags = (0xC4u << 24) | (1u << 16);
inline constexpr uint32_t kSpill = 1u;
inline constexpr uint32_t kNoTail = 0xffffffffu;

inline constexpr int kKvLayers = 13;
inline constexpr int kKvBlocks = 2 * kKvLayers;
inline constexpr int kKvRow = 512;
inline constexpr int kKvRows = 64;
inline constexpr int kKvBlockBytes = kKvRows * kKvRow;
inline constexpr int kKvGroups = 32;
inline constexpr int kIdxLayers = 13;
inline constexpr int kIdxRows = 16;
inline constexpr int kIdxD = 128;
inline constexpr int kIdxItem = kIdxRows * kIdxD;
inline constexpr int kIdxGroups = 16;
inline constexpr int kIdxWarps = 16;

struct EncodeParams {
  const uint64_t* src_a;     // KV: per-layer K bases; indexer: per-layer bases
  const uint64_t* src_b;     // KV: per-layer V bases
  const int64_t* dev_idx;    // per page: KV first token row; indexer page row
  const int64_t* host_page;  // per page: host page id
  const int32_t* tail_id;    // per page: reserved tail entry (-1: none)
  const uint32_t* enc;       // [groups][256] code | len << 16
  const uint8_t* grp;        // KV [26][512] by block, indexer [13 * 128]
  uint8_t* slots;            // pinned host slots
  uint8_t* tails;            // pinned host tails
  uint32_t* stats;           // [0] spilled pages, [1] ring overflows, [2] pages
  int64_t slot_bytes;
  int64_t tail_stride;
  int64_t src_stride;  // KV: device row bytes; indexer: item bytes
  uint32_t num_pages;
  uint32_t table_tag;
};

SGL_DEVICE uint32_t lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

// Source of one block for one lane: address of (row r, quad j), 4 bytes.
struct KvSrc {
  const uint8_t* base;  // block's row 0 + 4 * lane
  int64_t pitch;
  SGL_DEVICE uint32_t operator()(int r, int j) const {
    return __ldg(reinterpret_cast<const uint32_t*>(base + r * pitch + 128 * j));
  }
};

struct IdxSrc {
  const uint64_t* bases;  // per layer: page row base (shared memory, warp broadcast)
  int lane4;
  SGL_DEVICE uint32_t operator()(int r, int j) const {
    return __ldg(reinterpret_cast<const uint32_t*>(bases[j] + r * kIdxD + lane4));
  }
};

// Words the encoder emits for the block: the decoder's refill rule per lane, summed over the warp.
template <int R, int Q, class Src>
SGL_DEVICE uint32_t block_words(const Src& src, const uint32_t* enc_s, const uint8_t* grp_s, int lane) {
  uint32_t kw = 1, cons = 0;
#pragma unroll 1
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int j = 0; j < Q; ++j) {
      const uint32_t q4 = src(r, j);
      const int c0 = 4 * (lane + 32 * j);
#pragma unroll
      for (int h = 0; h < 4 / kStep; ++h) {
        if (static_cast<int>(32u * kw - cons) < kT) ++kw;
#pragma unroll
        for (int t = 0; t < kStep; ++t) {
          const int b = h * kStep + t;
          cons += enc_s[grp_s[c0 + b] * 256 + ((q4 >> (8 * b)) & 0xffu)] >> 16;
        }
      }
    }
  }
  return __reduce_add_sync(kFull, kw);
}

// Write ring words [*flushed, limit) to dst as whole 128 B lines of the absolute address space (the head
// partial line first); words of a line not yet complete stay in the ring.
SGL_DEVICE void flush_lines(uint32_t* dst, const uint32_t* ring, uint32_t head, uint32_t limit, uint32_t& flushed, int lane) {
  if (flushed < head) {
    if (limit < head) return;
    if (static_cast<uint32_t>(lane) < head) dst[lane] = ring[lane];
    flushed = head;
  }
  const uint32_t end = flushed + ((limit - flushed) & ~31u);
  while (end - flushed >= 128) {
    const uint32_t w = flushed + 4 * lane;
    *reinterpret_cast<uint4*>(dst + w) = *reinterpret_cast<const uint4*>(ring + (w & (kRing - 1)));
    flushed += 128;
  }
  while (end - flushed >= 32) {
    const uint32_t w = flushed + lane;
    dst[w] = ring[w & (kRing - 1)];
    flushed += 32;
  }
}

// The reference encoder (hicache_compress.py) for one block, its words written to dst (host, 16 B aligned,
// nwords rounded up to 4 words with zeros). Returns false when the ring would wrap (the caller spills the page).
template <int R, int Q, class Src>
SGL_DEVICE bool encode_block(
    const Src& src, const uint32_t* enc_s, const uint8_t* grp_s, uint32_t* ring, uint32_t* dst, uint32_t nwords, int lane) {
  const uint32_t lt = lanemask_lt();
  // Words before dst's first 128 B line boundary.
  const uint32_t head = (32u - static_cast<uint32_t>((reinterpret_cast<uintptr_t>(dst) >> 2) & 31u)) & 31u;
  uint32_t wp = 32, kw = 1, cons = 0, flushed = 0;
  uint32_t f0 = lane, f1 = 0, f2 = 0, f3 = 0;
  int fn = 1;
  uint64_t acc = 0;
  int na = 0;
#pragma unroll 1
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int j = 0; j < Q; ++j) {
      const uint32_t q4 = src(r, j);
      const int c0 = 4 * (lane + 32 * j);
#pragma unroll
      for (int h = 0; h < 4 / kStep; ++h) {
        const bool need = static_cast<int>(32u * kw - cons) < kT;
        const uint32_t m = __ballot_sync(kFull, need);
        if (need) {
          const uint32_t s = wp + __popc(m & lt);
          if (fn == 0) f0 = s;
          else if (fn == 1) f1 = s;
          else if (fn == 2) f2 = s;
          else f3 = s;
          ++fn;
          ++kw;
        }
        wp += __popc(m);
#pragma unroll
        for (int t = 0; t < kStep; ++t) {
          const int b = h * kStep + t;
          const uint32_t e = enc_s[grp_s[c0 + b] * 256 + ((q4 >> (8 * b)) & 0xffu)];
          const int len = static_cast<int>(e >> 16);
          acc = (acc << len) | (e & 0xffffu);
          na += len;
          cons += len;
          if (na >= 32) {
            na -= 32;
            ring[f0 & (kRing - 1)] = static_cast<uint32_t>(acc >> na);
            f0 = f1;
            f1 = f2;
            f2 = f3;
            --fn;
          }
        }
      }
      // Every word below the lanes' oldest pending word is complete.
      const uint32_t frontier = __reduce_min_sync(kFull, fn > 0 ? f0 : wp);
      __syncwarp();
      flush_lines(dst, ring, head, frontier, flushed, lane);
      __syncwarp();
      // The next quad reserves at most 64 words; they must not wrap onto unwritten ones.
      if (wp + 64 - flushed > kRing) return false;
    }
  }
  if (na > 0) {
    ring[f0 & (kRing - 1)] = static_cast<uint32_t>(acc << (32 - na));
    f0 = f1;
    f1 = f2;
    f2 = f3;
    --fn;
  }
  while (fn > 0) {
    ring[f0 & (kRing - 1)] = 0u;
    f0 = f1;
    f1 = f2;
    f2 = f3;
    --fn;
  }
  __syncwarp();
  if (wp != nwords) __trap();  // the size pass and the encoder disagree: never write a wrong slot
  const uint32_t end = (wp + 3u) & ~3u;
  if (flushed < head) {
    if (static_cast<uint32_t>(lane) < head) dst[lane] = ring[lane];
    flushed = head;
  }
  for (uint32_t w = flushed + lane; w < end; w += 32) dst[w] = w < wp ? ring[w & (kRing - 1)] : 0u;
  __syncwarp();
  return true;
}

SGL_DEVICE void write_header(uint8_t* slot, const uint32_t* off, uint32_t table_tag, bool spill, uint32_t tail, int lane) {
  if (lane >= 16) return;
  uint32_t v;
  if (lane < 13) {
    v = spill ? 0u : (off[2 * lane] | (off[2 * lane + 1] << 16));
  } else if (lane == 13) {
    v = (spill ? 0u : off[26]) | ((table_tag & 0xffffu) << 16);
  } else if (lane == 14) {
    v = kFlags | (spill ? kSpill : 0u);
  } else {
    v = spill ? tail : kNoTail;
  }
  reinterpret_cast<uint32_t*>(slot)[lane] = v;
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads, 1) kv_encode_kernel(const EncodeParams p) {
  static_assert(kThreads == kKvBlocks * 32, "one warp per block");
  extern __shared__ uint4 smem4[];
  uint32_t* enc_s = reinterpret_cast<uint32_t*>(smem4);
  uint8_t* grp_s = reinterpret_cast<uint8_t*>(enc_s + kKvGroups * 256);
  uint32_t* ring_s = reinterpret_cast<uint32_t*>(grp_s + kKvBlocks * kKvRow);
  __shared__ uint32_t nw_s[kKvBlocks];
  __shared__ uint32_t off_s[kKvBlocks + 1];
  __shared__ int spill_s;  // the page does not fit its slot (set before the barrier, read-only after)
  __shared__ int fail_s;   // an encode pass abandoned its block (ring wrap)
  for (int i = threadIdx.x; i < kKvGroups * 256; i += kThreads) enc_s[i] = p.enc[i];
  for (int i = threadIdx.x; i < kKvBlocks * kKvRow / 4; i += kThreads)
    reinterpret_cast<uint32_t*>(grp_s)[i] = reinterpret_cast<const uint32_t*>(p.grp)[i];
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int layer = warp >> 1;
  const uint8_t* grp_b = grp_s + warp * kKvRow;
  uint32_t* ring = ring_s + warp * kRing;
  for (uint32_t page = blockIdx.x; page < p.num_pages; page += gridDim.x) {
    const int64_t tok = p.dev_idx[page];
    uint8_t* slot = p.slots + p.host_page[page] * p.slot_bytes;
    const uint64_t base_addr = ((warp & 1) ? p.src_b : p.src_a)[layer] + static_cast<uint64_t>(tok * p.src_stride);
    const KvSrc src{reinterpret_cast<const uint8_t*>(base_addr) + 4 * lane, p.src_stride};
    const uint32_t nw = block_words<kKvRows, kKvRow / 128>(src, enc_s, grp_b, lane);
    if (lane == 0) nw_s[warp] = nw;
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t off = kHdr / 16;
      off_s[0] = off;
      for (int b = 0; b < kKvBlocks; ++b) {
        off += (4 * nw_s[b] + 15) / 16;
        off_s[b + 1] = off;
      }
      spill_s = static_cast<int64_t>(off) * 16 > p.slot_bytes ? 1 : 0;
      fail_s = 0;
    }
    __syncthreads();
    int spill = spill_s;
    if (!spill) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(slot + off_s[warp] * 16);
      if (!encode_block<kKvRows, kKvRow / 128>(src, enc_s, grp_b, ring, dst, nw_s[warp], lane) && lane == 0) {
        fail_s = 1;
      }
      __syncthreads();
      spill = fail_s ? 2 : 0;
    }
    uint32_t tail = kNoTail;
    if (spill) {
      const int32_t t = p.tail_id[page];
      if (t < 0) __trap();  // every page is given a tail when its host page is allocated
      tail = static_cast<uint32_t>(t);
      const int64_t payload = p.slot_bytes - kHdr;
      uint8_t* tail_ptr = p.tails + static_cast<int64_t>(t) * p.tail_stride;
      for (int64_t o = 16 * static_cast<int64_t>(threadIdx.x); o < kKvBlocks * kKvBlockBytes; o += 16 * kThreads) {
        const int b = static_cast<int>(o >> 15);
        const int w = static_cast<int>(o & (kKvBlockBytes - 1));
        const uint64_t a = ((b & 1) ? p.src_b : p.src_a)[b >> 1] +
                           static_cast<uint64_t>((tok + (w >> 9)) * p.src_stride + (w & (kKvRow - 1)));
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(a));
        *reinterpret_cast<uint4*>(o < payload ? slot + kHdr + o : tail_ptr + (o - payload)) = v;
      }
      if (threadIdx.x == 0) {
        atomicAdd(p.stats + 0, 1u);
        if (spill == 2) atomicAdd(p.stats + 1, 1u);
      }
    }
    if (warp == 0) write_header(slot, off_s, p.table_tag, spill != 0, tail, lane);
    if (threadIdx.x == 0) atomicAdd(p.stats + 2, 1u);
    __syncthreads();  // nw_s / off_s / spill_s / the rings are reused by the next page
  }
}

__global__ void __launch_bounds__(kIdxWarps * 32, 1) idx_encode_kernel(const EncodeParams p) {
  extern __shared__ uint4 smem4[];
  uint32_t* enc_s = reinterpret_cast<uint32_t*>(smem4);
  uint64_t* bases_s = reinterpret_cast<uint64_t*>(enc_s + kIdxGroups * 256);
  uint32_t* ring_s = reinterpret_cast<uint32_t*>(bases_s + kIdxWarps * 16);
  uint8_t* grp_s = reinterpret_cast<uint8_t*>(ring_s + kIdxWarps * kRing);
  for (int i = threadIdx.x; i < kIdxGroups * 256; i += kIdxWarps * 32) enc_s[i] = p.enc[i];
  for (int i = threadIdx.x; i < kIdxLayers * kIdxD; i += kIdxWarps * 32) grp_s[i] = p.grp[i];
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  uint64_t* bases = bases_s + warp * 16;
  uint32_t* ring = ring_s + warp * kRing;
  uint32_t off[kKvBlocks + 1] = {};
  for (uint32_t page = blockIdx.x * kIdxWarps + warp; page < p.num_pages; page += gridDim.x * kIdxWarps) {
    const int64_t row = p.dev_idx[page];
    uint8_t* slot = p.slots + p.host_page[page] * p.slot_bytes;
    if (lane < kIdxLayers) bases[lane] = p.src_a[lane] + static_cast<uint64_t>(row * p.src_stride);
    __syncwarp();
    const IdxSrc src{bases, 4 * lane};
    const uint32_t nw = block_words<kIdxRows, kIdxLayers>(src, enc_s, grp_s, lane);
    off[0] = kHdr / 16;
    off[1] = off[0] + (4 * nw + 15) / 16;
    int spill = static_cast<int64_t>(off[1]) * 16 > p.slot_bytes ? 1 : 0;
    if (!spill &&
        !encode_block<kIdxRows, kIdxLayers>(src, enc_s, grp_s, ring, reinterpret_cast<uint32_t*>(slot + kHdr), nw, lane)) {
      spill = 2;
    }
    uint32_t tail = kNoTail;
    if (spill) {
      const int32_t t = p.tail_id[page];
      if (t < 0) __trap();
      tail = static_cast<uint32_t>(t);
      const int64_t payload = p.slot_bytes - kHdr;
      uint8_t* tail_ptr = p.tails + static_cast<int64_t>(t) * p.tail_stride;
      for (int o = 16 * lane; o < kIdxLayers * kIdxItem; o += 16 * 32) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(bases[o / kIdxItem] + (o % kIdxItem)));
        *reinterpret_cast<uint4*>(o < payload ? slot + kHdr + o : tail_ptr + (o - payload)) = v;
      }
      if (lane == 0) {
        atomicAdd(p.stats + 0, 1u);
        if (spill == 2) atomicAdd(p.stats + 1, 1u);
      }
    }
    write_header(slot, off, p.table_tag, spill != 0, tail, lane);
    if (lane == 0) atomicAdd(p.stats + 2, 1u);
    __syncwarp();  // the bases / ring are reused by the warp's next page
  }
}

}  // namespace device::hicache_compress

struct HiCacheCompressEncode {
  static constexpr int kKvThreads = device::hicache_compress::kKvBlocks * 32;

  static int64_t kv_smem() {
    using namespace device::hicache_compress;
    return kKvGroups * 256 * 4 + kKvBlocks * kKvRow + kKvBlocks * kRing * 4;
  }

  static int64_t idx_smem() {
    using namespace device::hicache_compress;
    return kIdxGroups * 256 * 4 + kIdxWarps * 16 * 8 + kIdxWarps * kRing * 4 + kIdxLayers * kIdxD;
  }

  template <int kTag, typename K>
  static void allow_smem(K kernel, int64_t smem) {
    static bool done = false;  // once per kernel (tag) and process
    if (!done) {
      host::RuntimeDeviceCheck(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      done = true;
    }
  }

  static void check_common(
      const tvm::ffi::TensorView dev_idx,
      const tvm::ffi::TensorView host_page,
      const tvm::ffi::TensorView tail_id,
      const tvm::ffi::TensorView stats,
      int64_t slots,
      int64_t slot_bytes,
      int64_t tails,
      int64_t tail_stride,
      int64_t src_stride,
      host::SymbolicDevice& device_,
      host::SymbolicSize& P) {
    using namespace host;
    TensorMatcher({P}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(dev_idx).verify(host_page);
    TensorMatcher({P}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(tail_id);
    TensorMatcher({-1}).with_dtype<int32_t, uint32_t>().with_device<kDLGPU>(device_).verify(stats);
    RuntimeCheck(stats.size(0) >= 3, "HiCache compress encode: stats needs 3 counters");
    RuntimeCheck(slots % 128 == 0 && slot_bytes % 128 == 0, "HiCache compress encode: slots must be 128 B aligned");
    RuntimeCheck(tails % 16 == 0 && tail_stride % 16 == 0, "HiCache compress encode: tails must be 16 B aligned");
    RuntimeCheck(src_stride % 16 == 0, "HiCache compress encode: device rows must be 16 B aligned");
  }

  // One write-back op of the KV pool: pages (device first-token rows, host page ids, reserved tails) on `stream`.
  static void encode_kv(
      const tvm::ffi::TensorView k_ptrs,
      const tvm::ffi::TensorView v_ptrs,
      const tvm::ffi::TensorView dev_idx,
      const tvm::ffi::TensorView host_page,
      const tvm::ffi::TensorView tail_id,
      const tvm::ffi::TensorView enc,
      const tvm::ffi::TensorView grp,
      const tvm::ffi::TensorView stats,
      const int64_t slots,
      const int64_t slot_bytes,
      const int64_t tails,
      const int64_t tail_stride,
      const int64_t src_stride,
      const int64_t table_tag,
      const int64_t block_quota,
      const int64_t stream) {
    using namespace host;
    using namespace device::hicache_compress;
    auto P = SymbolicSize{"pages"};
    auto device_ = SymbolicDevice{};
    TensorMatcher({kKvLayers}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device_).verify(k_ptrs).verify(v_ptrs);
    TensorMatcher({kKvGroups * 256}).with_dtype<int32_t, uint32_t>().with_device<kDLGPU>(device_).verify(enc);
    TensorMatcher({kKvBlocks * kKvRow}).with_dtype<uint8_t>().with_device<kDLGPU>(device_).verify(grp);
    check_common(dev_idx, host_page, tail_id, stats, slots, slot_bytes, tails, tail_stride, src_stride, device_, P);
    RuntimeCheck(src_stride >= kKvRow, "HiCache compress encode: KV rows are 512 B");
    RuntimeCheck(block_quota > 0, "HiCache compress encode: block quota must be positive");
    const int64_t pages = P.unwrap();
    if (pages == 0) return;
    const EncodeParams params{
        .src_a = static_cast<const uint64_t*>(k_ptrs.data_ptr()),
        .src_b = static_cast<const uint64_t*>(v_ptrs.data_ptr()),
        .dev_idx = static_cast<const int64_t*>(dev_idx.data_ptr()),
        .host_page = static_cast<const int64_t*>(host_page.data_ptr()),
        .tail_id = static_cast<const int32_t*>(tail_id.data_ptr()),
        .enc = static_cast<const uint32_t*>(enc.data_ptr()),
        .grp = static_cast<const uint8_t*>(grp.data_ptr()),
        .slots = reinterpret_cast<uint8_t*>(slots),
        .tails = reinterpret_cast<uint8_t*>(tails),
        .stats = static_cast<uint32_t*>(stats.data_ptr()),
        .slot_bytes = slot_bytes,
        .tail_stride = tail_stride,
        .src_stride = src_stride,
        .num_pages = static_cast<uint32_t>(pages),
        .table_tag = static_cast<uint32_t>(table_tag),
    };
    const auto kernel = kv_encode_kernel<kKvThreads>;
    allow_smem<0>(kernel, kv_smem());
    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(pages, block_quota));
    LaunchKernel(grid, kKvThreads, reinterpret_cast<cudaStream_t>(stream), kv_smem())(kernel, params);
  }

  // One write-back op of the indexer pool: pages (device page rows, host page ids, reserved tails).
  static void encode_idx(
      const tvm::ffi::TensorView layer_ptrs,
      const tvm::ffi::TensorView dev_idx,
      const tvm::ffi::TensorView host_page,
      const tvm::ffi::TensorView tail_id,
      const tvm::ffi::TensorView enc,
      const tvm::ffi::TensorView grp,
      const tvm::ffi::TensorView stats,
      const int64_t slots,
      const int64_t slot_bytes,
      const int64_t tails,
      const int64_t tail_stride,
      const int64_t item_bytes,
      const int64_t table_tag,
      const int64_t block_quota,
      const int64_t stream) {
    using namespace host;
    using namespace device::hicache_compress;
    auto P = SymbolicSize{"pages"};
    auto device_ = SymbolicDevice{};
    TensorMatcher({kIdxLayers}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device_).verify(layer_ptrs);
    TensorMatcher({kIdxGroups * 256}).with_dtype<int32_t, uint32_t>().with_device<kDLGPU>(device_).verify(enc);
    TensorMatcher({kIdxLayers * kIdxD}).with_dtype<uint8_t>().with_device<kDLGPU>(device_).verify(grp);
    check_common(dev_idx, host_page, tail_id, stats, slots, slot_bytes, tails, tail_stride, item_bytes, device_, P);
    RuntimeCheck(item_bytes == kIdxItem, "HiCache compress encode: the indexer page rows must be 2048 B (FP8)");
    RuntimeCheck(block_quota > 0, "HiCache compress encode: block quota must be positive");
    const int64_t pages = P.unwrap();
    if (pages == 0) return;
    const EncodeParams params{
        .src_a = static_cast<const uint64_t*>(layer_ptrs.data_ptr()),
        .src_b = nullptr,
        .dev_idx = static_cast<const int64_t*>(dev_idx.data_ptr()),
        .host_page = static_cast<const int64_t*>(host_page.data_ptr()),
        .tail_id = static_cast<const int32_t*>(tail_id.data_ptr()),
        .enc = static_cast<const uint32_t*>(enc.data_ptr()),
        .grp = static_cast<const uint8_t*>(grp.data_ptr()),
        .slots = reinterpret_cast<uint8_t*>(slots),
        .tails = reinterpret_cast<uint8_t*>(tails),
        .stats = static_cast<uint32_t*>(stats.data_ptr()),
        .slot_bytes = slot_bytes,
        .tail_stride = tail_stride,
        .src_stride = item_bytes,
        .num_pages = static_cast<uint32_t>(pages),
        .table_tag = static_cast<uint32_t>(table_tag),
    };
    const auto kernel = idx_encode_kernel;
    allow_smem<1>(kernel, idx_smem());
    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(div_ceil(pages, int64_t{kIdxWarps}), block_quota));
    LaunchKernel(grid, kIdxWarps * 32, reinterpret_cast<cudaStream_t>(stream), idx_smem())(kernel, params);
  }
};

}  // namespace sglang
