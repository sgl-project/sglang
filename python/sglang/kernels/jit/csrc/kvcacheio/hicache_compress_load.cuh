// HiCache compressed host pool: load-back decoder (C4 read path).
//
// Reads static-Huffman compressed host slots in place (zero-copy, pinned host memory) and writes the decoded bytes
// straight into the device KV / indexer pages, replacing the per-layer copy kernel. Bitstream = C3 prototype
// (c3_codec.cu): one warp per block, lane l owns channel quads l, l+32, ...; 32 lane streams interleaved in 32-bit
// words in decoder order (KSTEP = 2 symbols per refill check, refill when < T = 22 bits buffered); canonical codes,
// MSB-first, length <= 11.
//
// Host bytes reach shared memory through cp.async.bulk: each warp streams its block in kChunkBytes chunks into its
// own kRingChunks-deep smem ring (one mbarrier per ring slot), so many host reads stay in flight per SM without
// registers; the lanes then read stream words from smem (no shuffles). Blocks go to warps warp-major across CTAs so
// a partial last round spreads over every SM; small loads use fewer warps per CTA (one lone warp per SM decodes a
// 32 KiB block in ~100 us). VR200, 100K tokens x 13 layers at 64 CTAs: 3.5 ms (stock copy at quota 8: 3.7 ms).
//
// Slot format (c4/INTERFACE.md): 64 B header at the slot start, then the blocks, each 16 B aligned.
//   header u16 off16[27] at byte 0 (16 B units): block b spans [16 * off16[b], 16 * off16[b + 1]) from the slot base;
//   u16 table tag at byte 54, u32 flags at byte 56 (bit 0: spill), u32 tail id at byte 60.
// Spilled page: raw page bytes (block-major) [0, P) at slot + kHdrBytes, [P, raw) at tail + tail_id * tail_bytes,
// P = slot_bytes - kHdrBytes.
#pragma once

#ifdef C4_STANDALONE
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#define C4_DEVICE __device__ __forceinline__
#else
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>

#include <algorithm>
#include <cstdint>
#define C4_DEVICE __device__ __forceinline__
#endif

namespace c4dec {

constexpr uint32_t kFull = 0xffffffffu;
constexpr int kLmax = 11;
constexpr int kT = 22;  // refill threshold (bits)
constexpr int kHdrBytes = 64;
constexpr int kHdrFlagsWord = 14;  // u32 flags at byte 56: 0xC4 << 24 | version << 16 | SPILL (bit 0)
constexpr int kHdrTailWord = 15;   // u32 tail id at byte 60
constexpr uint32_t kFlagSpill = 1u;
#ifndef C4_PROXY_FENCE
#define C4_PROXY_FENCE 0
#endif

C4_DEVICE uint32_t lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}
C4_DEVICE uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
C4_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count));
}
C4_DEVICE void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
C4_DEVICE void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
C4_DEVICE void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_addr(bar)), "r"(bytes) : "memory");
}
C4_DEVICE void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(smem_addr(bar)),
      "r"(parity)
      : "memory");
}
C4_DEVICE void bulk_g2s(void* dst_smem, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          smem_addr(dst_smem)),
      "l"(src),
      "r"(bytes),
      "r"(smem_addr(bar))
      : "memory");
}

// Geometry of one block: [A][R][D] bytes, channel c = a * D + d, Q = A * D / 128 quads per lane.
struct KvGeom {
  static constexpr int A = 1, R = 64, D = 512, Q = 4, kBlocksPerPage = 26, kRawBlockBytes = 64 * 512;
  static constexpr bool kHoist = true;  // the lane's 16 LUT bases fit in registers
};
struct IdxGeom {
  static constexpr int A = 13, R = 16, D = 128, Q = 13, kBlocksPerPage = 1, kRawBlockBytes = 13 * 16 * 128;
  static constexpr bool kHoist = false;
};

struct LoadParams {
  const uint8_t* slots;      // host-mapped [host_pages][slot_bytes]
  const uint8_t* tail;       // host-mapped [tail_entries][tail_bytes] (spill tails)
  const int64_t* host_idx;   // token indices, one page every `page_size` entries
  const int64_t* dev_idx;
  const uint16_t* lut;       // [G][2^kLmax], sym | len << 8
  const uint8_t* grp;        // KV: [26][512] (block b -> group of channel); IDX: [13 * 128]
  uint8_t* dst_k;            // KV: this layer's device K / V buffers
  uint8_t* dst_v;
  const uint64_t* dst_tab;   // IDX: device array of the 13 indexer layer buffers
  int64_t slot_bytes;
  int64_t tail_bytes;
  int64_t dst_row_stride;    // KV: bytes between token rows; IDX: bytes between page rows
  uint32_t n_pages;
  uint32_t page_shift;       // log2(page_size): page = idx[i << shift] >> shift
  uint32_t layer;            // KV: block pair 2 * layer, 2 * layer + 1
  uint32_t lut_groups;
};

template <class Geo, int kChunkBytes, int kRingChunks>
struct Cfg {
  static constexpr int kChunkWords = kChunkBytes / 4;
  static constexpr int kRingWords = kChunkWords * kRingChunks;
  static_assert((kRingWords & (kRingWords - 1)) == 0, "ring words must be a power of two");
  static constexpr int kRingBytesPerWarp = kRingWords * 4;
};

// Per-warp stream state for one block: chunks [0, nchunks) of the block go through ring slots (seq0 + k) % R.
template <int kChunkBytes, int kRingChunks>
struct Stream {
  static constexpr int CW = kChunkBytes / 4;
  static constexpr int RW = CW * kRingChunks;
  const uint8_t* src;
  uint32_t* ring;
  uint64_t* bars;
  uint32_t seq0;      // global chunk sequence of chunk 0 (slot / parity bookkeeping across blocks)
  uint32_t bytes;     // block bytes (16 B multiple)
  uint32_t nchunks;
  uint32_t issued;    // chunks issued
  uint32_t ready;     // chunks waited
  uint32_t issue_at;  // wp at which the next chunk's slot is free
  uint32_t ready_words;

  C4_DEVICE void issue_one(int lane) {
    const uint32_t k = issued;
    const uint32_t s = (seq0 + k) % kRingChunks;
    const uint32_t nb = min((uint32_t)kChunkBytes, bytes - k * kChunkBytes);
    __syncwarp();
    if (lane == 0) {
#if C4_PROXY_FENCE
      fence_proxy_async_smem();
#endif
      mbar_arrive_expect_tx(&bars[s], nb);
      bulk_g2s(ring + s * CW, src + (size_t)k * kChunkBytes, nb, &bars[s]);
    }
    ++issued;
    issue_at = (issued < nchunks) ? (issued - kRingChunks + 1) * CW : 0xffffffffu;
  }
  C4_DEVICE void start(const uint8_t* src_, uint32_t bytes_, int lane) {
    src = src_;
    bytes = bytes_;
    nchunks = (bytes + kChunkBytes - 1) / kChunkBytes;
    issued = 0;
    ready = 0;
    ready_words = 0;
    const uint32_t first = min(nchunks, (uint32_t)kRingChunks);
    for (uint32_t k = 0; k < first; ++k) issue_one(lane);
    issue_at = (issued < nchunks) ? (issued - kRingChunks + 1) * CW : 0xffffffffu;
  }
  C4_DEVICE void wait_one() {
    const uint32_t q = seq0 + ready;
    mbar_wait_parity(&bars[q % kRingChunks], (q / kRingChunks) & 1u);
    ++ready;
    ready_words = (ready >= nchunks) ? 0xffffffffu : ready * CW;
  }
  // Words [0, upto] readable.
  C4_DEVICE void ensure(uint32_t upto) {
    while (upto >= ready_words) wait_one();
  }
  C4_DEVICE void finish() {  // drain chunks issued but never needed, advance the sequence
    while (ready < issued) wait_one();
    seq0 += issued;
  }
  C4_DEVICE uint32_t word(uint32_t widx) const {
    return ring[(widx + seq0 * CW) & (RW - 1)];
  }
};

// Decode one block from the stream into dst (row r, channel c0: dst_q(r, quad j) receives the u32 of 4 symbols).
template <class Geo, int kChunkBytes, int kRingChunks, class Store>
C4_DEVICE void decode_block(Stream<kChunkBytes, kRingChunks>& st, const uint16_t* lut_s, const uint8_t* grp_row,
                            int lane, Store store) {
  constexpr int R = Geo::R, Q = Geo::Q;
  const uint32_t lt = lanemask_lt();
  uint32_t lb[Geo::kHoist ? Q * 4 : 1];
  if constexpr (Geo::kHoist) {
#pragma unroll
    for (int j = 0; j < Q; ++j) {
      const uint32_t g4 = *reinterpret_cast<const uint32_t*>(grp_row + 4 * (lane + 32 * j));
#pragma unroll
      for (int b = 0; b < 4; ++b) lb[j * 4 + b] = ((g4 >> (8 * b)) & 0xffu) << kLmax;
    }
  }
  st.ensure(31);
  uint64_t buf = (uint64_t)st.word(lane) << 32;
  int nb = 32;
  uint32_t wp = 32;
#pragma unroll 1
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int j = 0; j < Q; ++j) {
      uint32_t q4 = 0;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        st.ensure(wp + 31);
        const bool need = nb < kT;
        const uint32_t m = __ballot_sync(kFull, need);
        if (need) {
          const uint32_t v = st.word(wp + __popc(m & lt));
          buf |= (uint64_t)v << (32 - nb);
          nb += 32;
        }
        wp += __popc(m);
        if (wp >= st.issue_at) st.issue_one(lane);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int b = h * 2 + t;
          uint32_t base;
          if constexpr (Geo::kHoist) {
            base = lb[j * 4 + b];
          } else {
            base = (uint32_t)grp_row[4 * (lane + 32 * j) + b] << kLmax;
          }
          const uint32_t e = lut_s[base | (uint32_t)(buf >> (64 - kLmax))];
          const int len = e >> 8;
          buf <<= len;
          nb -= len;
          q4 |= (e & 0xffu) << (8 * b);
        }
      }
      store(r, j, q4);
    }
  }
}

// Raw copy of one block of a spilled page: raw stream offset `ofs` (bytes), length Geo::kRawBlockBytes.
template <class Geo, class Store16>
C4_DEVICE void copy_spilled_block(const uint8_t* prefix, uint32_t prefix_bytes, const uint8_t* tail, uint32_t ofs,
                                  int lane, Store16 store16) {
  for (uint32_t i = lane * 16; i < (uint32_t)Geo::kRawBlockBytes; i += 32 * 16) {
    const uint32_t o = ofs + i;
    const uint8_t* s = (o < prefix_bytes) ? prefix + o : tail + (o - prefix_bytes);
    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(s));
    store16(i, v);
  }
}

// Shared memory: [LUT G * 2^11 u16][rings nwarps * RingBytes][bars nwarps * kRingChunks u64][grp (IDX only)]
template <class Geo, int kChunkBytes, int kRingChunks>
C4_DEVICE void c4_load_body(const LoadParams& p) {
  using C = Cfg<Geo, kChunkBytes, kRingChunks>;
  constexpr bool kKv = Geo::kBlocksPerPage == 26;
  extern __shared__ __align__(128) uint8_t smem[];
  const int lut_n = (int)p.lut_groups << kLmax;
  const int nwarps = blockDim.x >> 5;
  uint16_t* lut_s = reinterpret_cast<uint16_t*>(smem);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t* ring = reinterpret_cast<uint32_t*>(smem + lut_n * 2) + warp * C::kRingWords;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + lut_n * 2 + nwarps * C::kRingBytesPerWarp) + warp * kRingChunks;
  uint8_t* grp_s = reinterpret_cast<uint8_t*>(smem + lut_n * 2 + nwarps * C::kRingBytesPerWarp + nwarps * kRingChunks * 8);
  if (lane == 0) {
    for (int s = 0; s < kRingChunks; ++s) mbar_init(&bars[s], 1);
    fence_mbar_init();
  }
  __syncwarp();

  const uint32_t nblk = p.n_pages * (kKv ? 2u : 1u);
  // warp-major: consecutive blocks go to different CTAs, so a partial last round spreads over every SM
  const uint32_t gstride = gridDim.x * nwarps;
  Stream<kChunkBytes, kRingChunks> st;
  st.ring = ring;
  st.bars = bars;
  st.seq0 = 0;

  // Block -> (page, which block of the page). KV: blk = 2 * i + kv; IDX: blk = i.
  struct Blk {
    const uint8_t* slot;
    int64_t dp;
    uint32_t b, hw, off0, off1, flags, tail_id;
  };
  auto fetch = [&](uint32_t blk) {  // issue the header load; parse() consumes it (latency overlaps the caller's work)
    Blk x;
    const uint32_t i = kKv ? (blk >> 1) : blk;
    const int64_t hp = p.host_idx[(int64_t)i << p.page_shift] >> p.page_shift;
    x.dp = p.dev_idx[(int64_t)i << p.page_shift] >> p.page_shift;
    x.slot = p.slots + hp * p.slot_bytes;
    x.b = kKv ? 2u * p.layer + (blk & 1u) : 0u;
    x.hw = (lane < 16) ? __ldcg(reinterpret_cast<const unsigned int*>(x.slot) + lane) : 0u;
    return x;
  };
  auto parse = [&](Blk& x) {
    const uint32_t w0 = __shfl_sync(kFull, x.hw, x.b >> 1), w1 = __shfl_sync(kFull, x.hw, (x.b + 1) >> 1);
    x.off0 = (x.b & 1u) ? (w0 >> 16) : (w0 & 0xffffu);
    x.off1 = ((x.b + 1) & 1u) ? (w1 >> 16) : (w1 & 0xffffu);
    x.flags = __shfl_sync(kFull, x.hw, kHdrFlagsWord);
    x.tail_id = __shfl_sync(kFull, x.hw, kHdrTailWord);
  };

  uint32_t blk = warp * gridDim.x + blockIdx.x;
  Blk cur, nxt;
  bool have = blk < nblk;
  if (have) {
    cur = fetch(blk);
    parse(cur);
    if (!(cur.flags & kFlagSpill)) st.start(cur.slot + 16u * cur.off0, 16u * (cur.off1 - cur.off0), lane);
  }
  // LUT (and the non-hoisted channel -> group map) -> smem, overlapping the first block's host reads
  {
    const uint4* src = reinterpret_cast<const uint4*>(p.lut);
    uint4* dst = reinterpret_cast<uint4*>(lut_s);
    for (int i = threadIdx.x; i < lut_n / 8; i += blockDim.x) dst[i] = src[i];
    if constexpr (!Geo::kHoist) {
      for (int i = threadIdx.x; i < Geo::A * Geo::D / 4; i += blockDim.x)
        reinterpret_cast<uint32_t*>(grp_s)[i] = reinterpret_cast<const uint32_t*>(p.grp)[i];
    }
  }
  __syncthreads();

  while (have) {
    const bool have_next = blk + gstride < nblk;
    if (have_next) nxt = fetch(blk + gstride);
    const uint8_t* grp_row = Geo::kHoist ? p.grp + cur.b * Geo::D : grp_s;
    if constexpr (kKv) {
      uint8_t* dpage = ((cur.b & 1u) ? p.dst_v : p.dst_k) + cur.dp * (Geo::R * p.dst_row_stride);
      if (!(cur.flags & kFlagSpill)) {
        decode_block<Geo>(st, lut_s, grp_row, lane, [&](int r, int j, uint32_t q4) {
          *reinterpret_cast<uint32_t*>(dpage + r * p.dst_row_stride + 4 * (lane + 32 * j)) = q4;
        });
        st.finish();
      } else {
        copy_spilled_block<Geo>(cur.slot + kHdrBytes, (uint32_t)(p.slot_bytes - kHdrBytes),
                                p.tail + (int64_t)cur.tail_id * p.tail_bytes, cur.b * Geo::kRawBlockBytes, lane,
                                [&](uint32_t i, uint4 v) {
                                  *reinterpret_cast<uint4*>(dpage + (i / Geo::D) * p.dst_row_stride + i % Geo::D) = v;
                                });
      }
    } else {
      const int64_t dofs = cur.dp * p.dst_row_stride;
      if (!(cur.flags & kFlagSpill)) {
        decode_block<Geo>(st, lut_s, grp_row, lane, [&](int r, int j, uint32_t q4) {
          // quad j covers channels 128 j .. 128 j + 127 = indexer layer j, byte 4 * lane of row r
          *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(p.dst_tab[j]) + dofs + r * Geo::D + 4 * lane) = q4;
        });
        st.finish();
      } else {
        copy_spilled_block<Geo>(cur.slot + kHdrBytes, (uint32_t)(p.slot_bytes - kHdrBytes),
                                p.tail + (int64_t)cur.tail_id * p.tail_bytes, 0u, lane, [&](uint32_t i, uint4 v) {
                                  const uint32_t a = i / (Geo::R * Geo::D);
                                  *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.dst_tab[a]) + dofs +
                                                            (i % (Geo::R * Geo::D))) = v;
                                });
      }
    }
    blk += gstride;
    have = have_next;
    if (have) {
      cur = nxt;
      parse(cur);
      if (!(cur.flags & kFlagSpill)) st.start(cur.slot + 16u * cur.off0, 16u * (cur.off1 - cur.off0), lane);
    }
  }
}

template <class Geo, int kChunkBytes, int kRingChunks>
__global__ void __launch_bounds__(1024, 1) c4_load_kernel(const __grid_constant__ LoadParams p) {
  c4_load_body<Geo, kChunkBytes, kRingChunks>(p);
}

template <class Geo, int kChunkBytes, int kRingChunks>
constexpr int smem_bytes(int lut_groups, int nwarps) {
  return (lut_groups << kLmax) * 2 + nwarps * Cfg<Geo, kChunkBytes, kRingChunks>::kRingBytesPerWarp +
         nwarps * kRingChunks * 8 + (Geo::kHoist ? 0 : Geo::A * Geo::D);
}

}  // namespace c4dec

#ifndef C4_STANDALONE
namespace sglang {

// tvm-ffi entry points. `quota` caps the CTAs (one 1024-thread CTA per SM); small loads spread their blocks over
// up to `quota` CTAs of fewer warps, each with a deeper ring, so the per-layer latency is one lone warp's block time.
struct HiCacheCompressLoad {
  static void plan(uint32_t nblk, uint32_t quota, uint32_t& grid, uint32_t& warps) {
    if (nblk <= quota) {
      grid = nblk;
      warps = 1;
    } else if (nblk <= 32u * quota) {
      grid = quota;
      warps = (nblk + quota - 1) / quota;
    } else {
      grid = quota;
      warps = 32;
    }
  }

  template <class Geo, int CB, int RC>
  static void launch_one(const c4dec::LoadParams& p, uint32_t grid, uint32_t warps, DLDevice device) {
    using namespace host;
    constexpr auto kernel = c4dec::c4_load_kernel<Geo, CB, RC>;
    constexpr uint32_t kMaxWarps = (CB * RC <= 2048) ? 32u : (CB * RC <= 4096 ? 16u : 8u);
    RuntimeCheck(warps <= kMaxWarps, "HiCacheCompressLoad: too many warps for the ring");
    const auto smem_max = static_cast<std::size_t>(c4dec::smem_bytes<Geo, CB, RC>(p.lut_groups, kMaxWarps));
    runtime::set_max_dynamic_smem_per_device<kernel>(device, smem_max);
    const auto smem = static_cast<std::size_t>(c4dec::smem_bytes<Geo, CB, RC>(p.lut_groups, warps));
    LaunchKernel(grid, warps * 32, device, smem)(kernel, p);
  }

  template <class Geo>
  static void dispatch(const c4dec::LoadParams& p, uint32_t nblk, uint32_t quota, DLDevice device) {
    if (nblk == 0) return;
    uint32_t grid = 0, warps = 0;
    plan(nblk, quota, grid, warps);
    if (warps <= 8)
      launch_one<Geo, 1024, 8>(p, grid, warps, device);
    else if (warps <= 16)
      launch_one<Geo, 2048, 2>(p, grid, warps, device);
    else
      launch_one<Geo, 512, 2>(p, grid, warps, device);
  }

  static void fill_common(
      c4dec::LoadParams& p,
      const tvm::ffi::TensorView& slots,
      const tvm::ffi::TensorView& tails,
      const tvm::ffi::TensorView& host_idx,
      const tvm::ffi::TensorView& dev_idx,
      const tvm::ffi::TensorView& lut,
      const tvm::ffi::TensorView& grp,
      int64_t page_size,
      DLDevice& device) {
    using namespace host;
    auto S = SymbolicSize{"slot bytes"};
    auto TB = SymbolicSize{"tail stride"};
    auto L = SymbolicSize{"indices length"};
    auto G = SymbolicSize{"lut groups"};
    auto dev = SymbolicDevice{};
    TensorMatcher({-1, S}).with_dtype<uint8_t>().with_device<kDLGPU, kDLGPUHost, kDLCPU>().verify(slots);
    TensorMatcher({-1, TB}).with_dtype<uint8_t>().with_device<kDLGPU, kDLGPUHost, kDLCPU>().verify(tails);
    TensorMatcher({L}).with_dtype<int64_t>().with_device<kDLGPU>(dev).verify(host_idx).verify(dev_idx);
    TensorMatcher({G, 1 << c4dec::kLmax}).with_dtype<int16_t>().with_device<kDLGPU>().verify(lut);
    RuntimeCheck(page_size > 0 && (page_size & (page_size - 1)) == 0, "page size must be a power of two");
    RuntimeCheck(L.unwrap() % page_size == 0, "HiCacheCompressLoad: indices must be whole pages");
    RuntimeCheck(S.unwrap() % 16 == 0 && TB.unwrap() % 16 == 0, "slot / tail strides must be 16 B multiples");
    device = dev.unwrap();
    p.slots = static_cast<const uint8_t*>(runtime::get_device_accessible_ptr(slots));
    p.tail = static_cast<const uint8_t*>(runtime::get_device_accessible_ptr(tails));
    p.host_idx = static_cast<const int64_t*>(host_idx.data_ptr());
    p.dev_idx = static_cast<const int64_t*>(dev_idx.data_ptr());
    p.lut = static_cast<const uint16_t*>(lut.data_ptr());
    p.grp = static_cast<const uint8_t*>(grp.data_ptr());
    p.slot_bytes = S.unwrap();
    p.tail_bytes = TB.unwrap();
    p.n_pages = static_cast<uint32_t>(L.unwrap() / page_size);
    uint32_t shift = 0;
    while ((int64_t{1} << shift) < page_size) ++shift;
    p.page_shift = shift;
    p.lut_groups = static_cast<uint32_t>(G.unwrap());
  }

  // One layer of K and V: dst_k / dst_v are that layer's device buffers viewed as [rows, 512] uint8.
  static void run_kv(
      const tvm::ffi::TensorView slots,
      const tvm::ffi::TensorView tails,
      const tvm::ffi::TensorView host_idx,
      const tvm::ffi::TensorView dev_idx,
      const tvm::ffi::TensorView lut,
      const tvm::ffi::TensorView grp,
      const tvm::ffi::TensorView dst_k,
      const tvm::ffi::TensorView dst_v,
      int64_t layer,
      int64_t page_size,
      int64_t quota) {
    using namespace host;
    c4dec::LoadParams p{};
    DLDevice device{};
    fill_common(p, slots, tails, host_idx, dev_idx, lut, grp, page_size, device);
    auto M = SymbolicSize{"dst row stride"};
    TensorMatcher({-1, c4dec::KvGeom::D}).with_strides({M, 1}).with_dtype<uint8_t>().with_device<kDLGPU>()
        .verify(dst_k).verify(dst_v);
    TensorMatcher({26, c4dec::KvGeom::D}).with_dtype<uint8_t>().with_device<kDLGPU>().verify(grp);
    RuntimeCheck(p.lut_groups == 32, "KV lut must have 32 groups");
    RuntimeCheck(layer >= 0 && layer < 13 && quota > 0, "HiCacheCompressLoad: bad layer / quota");
    p.dst_k = static_cast<uint8_t*>(dst_k.data_ptr());
    p.dst_v = static_cast<uint8_t*>(dst_v.data_ptr());
    p.dst_row_stride = M.unwrap();
    p.layer = static_cast<uint32_t>(layer);
    dispatch<c4dec::KvGeom>(p, 2u * p.n_pages, static_cast<uint32_t>(quota), device);
  }

  // All 13 indexer layers of each page: dst_tab = uint64 device pointers of the per-layer [pages, row_bytes] rows.
  static void run_idx(
      const tvm::ffi::TensorView slots,
      const tvm::ffi::TensorView tails,
      const tvm::ffi::TensorView host_idx,
      const tvm::ffi::TensorView dev_idx,
      const tvm::ffi::TensorView lut,
      const tvm::ffi::TensorView grp,
      const tvm::ffi::TensorView dst_tab,
      int64_t row_bytes,
      int64_t page_size,
      int64_t quota) {
    using namespace host;
    c4dec::LoadParams p{};
    DLDevice device{};
    fill_common(p, slots, tails, host_idx, dev_idx, lut, grp, page_size, device);
    TensorMatcher({13}).with_dtype<uint64_t>().with_device<kDLGPU>().verify(dst_tab);
    TensorMatcher({c4dec::IdxGeom::A * c4dec::IdxGeom::D}).with_dtype<uint8_t>().with_device<kDLGPU>().verify(grp);
    RuntimeCheck(p.lut_groups == 16, "indexer lut must have 16 groups");
    RuntimeCheck(row_bytes == c4dec::IdxGeom::R * c4dec::IdxGeom::D && quota > 0, "indexer page row must be 2048 B");
    p.dst_tab = static_cast<const uint64_t*>(dst_tab.data_ptr());
    p.dst_row_stride = row_bytes;
    dispatch<c4dec::IdxGeom>(p, p.n_pages, static_cast<uint32_t>(quota), device);
  }
};

}  // namespace sglang
#endif

#ifdef C4_STANDALONE
// cupy entry points (bench): scalar arguments -> LoadParams
#define C4_ENTRY(NAME, GEO, CB, RC)                                                                                   \
  extern "C" __global__ void __launch_bounds__(1024, 1)                                                              \
      NAME(const uint8_t* slots, const uint8_t* tail, const int64_t* host_idx, const int64_t* dev_idx,                \
           const uint16_t* lut, const uint8_t* grp, uint8_t* dst_k, uint8_t* dst_v, const uint64_t* dst_tab,          \
           int64_t slot_bytes, int64_t tail_bytes, int64_t row_stride, uint32_t n_pages, uint32_t page_shift,         \
           uint32_t layer, uint32_t lut_groups) {                                                                     \
    c4dec::LoadParams p;                                                                                              \
    p.slots = slots; p.tail = tail; p.host_idx = host_idx; p.dev_idx = dev_idx; p.lut = lut; p.grp = grp;             \
    p.dst_k = dst_k; p.dst_v = dst_v; p.dst_tab = dst_tab; p.slot_bytes = slot_bytes; p.tail_bytes = tail_bytes;      \
    p.dst_row_stride = row_stride; p.n_pages = n_pages; p.page_shift = page_shift; p.layer = layer;                   \
    p.lut_groups = lut_groups;                                                                                        \
    c4dec::c4_load_body<c4dec::GEO, CB, RC>(p);                                                                       \
  }
C4_ENTRY(c4_kv_c512_r4, KvGeom, 512, 4)
C4_ENTRY(c4_kv_c1024_r2, KvGeom, 1024, 2)
C4_ENTRY(c4_kv_c512_r2, KvGeom, 512, 2)
C4_ENTRY(c4_kv_c1024_r4, KvGeom, 1024, 4)
C4_ENTRY(c4_kv_c1024_r8, KvGeom, 1024, 8)
C4_ENTRY(c4_kv_c2048_r2, KvGeom, 2048, 2)
C4_ENTRY(c4_idx_c1024_r2, IdxGeom, 1024, 2)
C4_ENTRY(c4_idx_c512_r4, IdxGeom, 512, 4)
#endif
