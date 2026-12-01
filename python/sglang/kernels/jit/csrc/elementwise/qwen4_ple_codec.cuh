// Lossless pair-slot codec for the offloaded Qwen4-Exp PLE table (srt/models/qwen4_exp_ple_codec.py).
//
// The table is 160-byte fp8 rows read at random (16 rows per token). Rows 2p and 2p + 1 share one S-byte slot
// (S a multiple of 16), viewed as a stream of 8S bits: bit i is bit 31 - i % 32 of little-endian u32 word i / 32.
// Row A (even) is that stream; row B (odd) is the stream read backwards (B bit j = stream bit 8S - 1 - j, i.e.
// B word k = brev(slot word S / 4 - 1 - k)). In each, bit 0 is the spill flag and canonical Huffman codes of the
// 160 bytes follow from bit 1 (MSB first, one code table, lengths <= 12). A pair whose codes do not fit
// (2 + LA + LB > 8S, or a row longer than the 160-byte window it is read through) is stored raw in a spill pool:
// both flags set and the 31-bit spill index in the word after each flag (slot word 0, and brev of the last word).
//
// gather: one warp per 32 output rows. The warp loads each row's 160-byte window (the first 40 slot words for A,
// the last 40 for B; the same bytes per row as the uncompressed table) into shared memory with 16-byte loads,
// one lane decodes one row there, and the warp converts fp8 -> bf16 and stores the rows coalesced.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace sglang {

namespace device::qwen4_ple_codec {

constexpr int kRowBytes = 160;
constexpr int kWinWords = kRowBytes / 4;    // 40: decode window per row
constexpr int kSmemRowWords = kWinWords + 1;  // padded shared-memory row
constexpr int kMaxCodeLen = 12;
constexpr int kLutEntries = 1 << kMaxCodeLen;
constexpr uint32_t kFull = 0xffffffffu;
constexpr uint32_t kSpillFlag = 0x80000000u;

struct GatherParams {
  const uint32_t* slots;  // [pairs, slot_words], device-accessible host memory
  const uint8_t* spill;   // [spilled pairs, 2, 160]
  const int64_t* ids;     // [n] global row ids
  uint4* out;             // [n, 160] bf16, 20 uint4 per row
  const uint16_t* lut;    // [1 << lmax]: symbol | length << 8
  int64_t n;
  int64_t vocab_start;
  int64_t vocab_end;
  int64_t slot_words;
  int lmax;
};

__device__ __forceinline__ uint4 ld_nc_v4(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// Two fp8 e4m3 bytes (low 16 bits) -> two bf16 (exact: every e4m3 value is a bf16 value).
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint32_t two) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two & 0xffffu), __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 b = __float22bfloat162_rn(f);
  return *reinterpret_cast<const uint32_t*>(&b);
}

template <int kWarps, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32) gather_kernel(const GatherParams p) {
  extern __shared__ uint32_t smem[];
  uint16_t* lut = reinterpret_cast<uint16_t*>(smem);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  uint32_t* cbuf = smem + kLutEntries / 2 + warp * (2 * 32 * kSmemRowWords);
  uint32_t* obuf = cbuf + 32 * kSmemRowWords;

  device::PDLWaitPrimary<kUsePDL>();
  const int lut_n = 1 << p.lmax;
  for (int i = threadIdx.x; i < lut_n; i += blockDim.x) lut[i] = p.lut[i];
  __syncthreads();

  const int64_t tiles = (p.n + 31) >> 5;
  const uint32_t lshift = 64 - p.lmax;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * kWarps + warp; t < tiles;
       t += static_cast<int64_t>(gridDim.x) * kWarps) {
    const int64_t r = (t << 5) + lane;
    int64_t local = -1;
    if (r < p.n) {
      const int64_t id = p.ids[r];
      if (id >= p.vocab_start && id < p.vocab_end) local = id - p.vocab_start;
    }
    // meta bit 0: in this shard; bit 1: odd row (read backwards from the slot end)
    const uint32_t meta = local >= 0 ? (1u | (static_cast<uint32_t>(local & 1) << 1)) : 0u;
    const uint64_t src = local >= 0 ? reinterpret_cast<uint64_t>(
                                          p.slots + (local >> 1) * p.slot_words +
                                          ((local & 1) ? (p.slot_words - kWinWords) : 0))
                                    : 0ull;

    uint4 v[10];
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      const int q = lane + 32 * j;
      const int rr = q / 10;
      const int part = q - rr * 10;
      const uint64_t s = __shfl_sync(kFull, src, rr);
      v[j] = s ? ld_nc_v4(reinterpret_cast<const uint4*>(s) + part) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      const int q = lane + 32 * j;
      const int rr = q / 10;
      const int part = q - rr * 10;
      const uint32_t m = __shfl_sync(kFull, meta, rr);
      uint32_t* row = cbuf + rr * kSmemRowWords;
      if (m & 2u) {
        const int k = kWinWords - 1 - 4 * part;
        row[k] = __brev(v[j].x);
        row[k - 1] = __brev(v[j].y);
        row[k - 2] = __brev(v[j].z);
        row[k - 3] = __brev(v[j].w);
      } else {
        row[4 * part] = v[j].x;
        row[4 * part + 1] = v[j].y;
        row[4 * part + 2] = v[j].z;
        row[4 * part + 3] = v[j].w;
      }
    }
    __syncwarp();

    const uint32_t* my = cbuf + lane * kSmemRowWords;
    uint32_t* mo = obuf + lane * kSmemRowWords;
    if (meta == 0) {
#pragma unroll 8
      for (int k = 0; k < kWinWords; ++k) mo[k] = 0;
    } else {
      const uint32_t w0 = my[0];
      if (w0 & kSpillFlag) {
        const int64_t spill_row = static_cast<int64_t>(w0 & ~kSpillFlag) * 2 + ((meta >> 1) & 1u);
        const uint4* s = reinterpret_cast<const uint4*>(p.spill + spill_row * kRowBytes);
#pragma unroll
        for (int j = 0; j < 10; ++j) {
          const uint4 x = ld_nc_v4(s + j);
          mo[4 * j] = x.x;
          mo[4 * j + 1] = x.y;
          mo[4 * j + 2] = x.z;
          mo[4 * j + 3] = x.w;
        }
      } else {
        // Left-aligned bit buffer holding nb valid bits; skip the flag bit.
        uint64_t buf = ((static_cast<uint64_t>(w0) << 32) | my[1]) << 1;
        int nb = 63;
        int widx = 2;
        for (int k = 0; k < kWinWords; ++k) {
          uint32_t ow = 0;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (nb < 32) {  // two codes need <= 24 bits
              buf |= static_cast<uint64_t>(my[min(widx, kWinWords)]) << (32 - nb);
              nb += 32;
              ++widx;
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
              const uint32_t e = lut[static_cast<uint32_t>(buf >> lshift)];
              const uint32_t len = e >> 8;
              ow |= (e & 0xffu) << (8 * (2 * h + s));
              buf <<= len;
              nb -= static_cast<int>(len);
            }
          }
          mo[k] = ow;
        }
      }
    }
    __syncwarp();

    // 32 rows x 20 uint4 of bf16, rows contiguous in the output.
#pragma unroll 4
    for (int j = 0; j < 20; ++j) {
      const int q = lane + 32 * j;
      const int rr = q / 20;
      const int part = q - rr * 20;
      const int64_t row = (t << 5) + rr;
      if (row < p.n) {
        const uint32_t* o = obuf + rr * kSmemRowWords + 2 * part;
        const uint32_t a = o[0];
        const uint32_t b = o[1];
        uint4 res;
        res.x = fp8x2_to_bf16x2(a);
        res.y = fp8x2_to_bf16x2(a >> 16);
        res.z = fp8x2_to_bf16x2(b);
        res.w = fp8x2_to_bf16x2(b >> 16);
        p.out[row * 20 + part] = res;
      }
    }
    __syncwarp();
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

// Byte histogram of a device buffer (16-byte multiple).
__global__ void hist_kernel(const uint4* __restrict__ src, int64_t n16, unsigned long long* __restrict__ hist) {
  __shared__ uint32_t h[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
  __syncthreads();
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n16;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = src[i];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
      for (int b = 0; b < 4; ++b) atomicAdd(&h[(w[k] >> (8 * b)) & 0xffu], 1u);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (h[i]) atomicAdd(&hist[i], static_cast<unsigned long long>(h[i]));
}

__device__ __forceinline__ uint32_t row_code_bits(const uint8_t* row, const uint32_t* cl) {
  const uint4* r = reinterpret_cast<const uint4*>(row);
  uint32_t bits = 0;
#pragma unroll
  for (int j = 0; j < 10; ++j) {
    const uint4 v = r[j];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
      for (int b = 0; b < 4; ++b) bits += cl[(w[k] >> (8 * b)) & 0xffu] >> 24;
    }
  }
  return bits;
}

// fits[p] = 1 when pair p (rows 2p, 2p + 1 of a pair-aligned chunk) is stored coded in a slot_bits slot.
// stats[0] += code bits of all rows, stats[1] = max code bits of a row.
__global__ void measure_kernel(
    const uint8_t* __restrict__ rows,
    int64_t nrows,
    const uint32_t* __restrict__ code_len,
    int64_t slot_bits,
    uint8_t* __restrict__ fits,
    unsigned long long* __restrict__ stats) {
  __shared__ uint32_t cl[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) cl[i] = code_len[i];
  __syncthreads();
  const int64_t npairs = (nrows + 1) >> 1;
  const int64_t pr = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint32_t total = 0, mx = 0;
  if (pr < npairs) {
    const uint32_t la = row_code_bits(rows + 2 * pr * kRowBytes, cl);
    const uint32_t lb = (2 * pr + 1 < nrows) ? row_code_bits(rows + (2 * pr + 1) * kRowBytes, cl) : 0u;
    const bool ok = 2 + la + lb <= slot_bits && 1 + la <= 8 * kRowBytes && 1 + lb <= 8 * kRowBytes;
    fits[pr] = ok ? 1 : 0;
    total = la + lb;
    mx = max(la, lb);
  }
  for (int o = 16; o > 0; o >>= 1) {
    total += __shfl_xor_sync(kFull, total, o);
    mx = max(mx, __shfl_xor_sync(kFull, mx, o));
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&stats[0], static_cast<unsigned long long>(total));
    atomicMax(&stats[1], static_cast<unsigned long long>(mx));
  }
}

// Append one row's codes to a slot built in shared memory (word stride 1); backwards = row B.
__device__ __forceinline__ void put_row(
    const uint8_t* row, const uint32_t* cl, uint32_t* slot, int slot_words, bool backwards) {
  const uint4* r = reinterpret_cast<const uint4*>(row);
  uint64_t acc = 0;  // pending bits, left-aligned
  int nacc = 1;      // bit 0 (flag) is 0
  int wi = 0;
#pragma unroll 1
  for (int j = 0; j < 10; ++j) {
    const uint4 v = r[j];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint32_t e = cl[(w[k] >> (8 * b)) & 0xffu];
        const int len = static_cast<int>(e >> 24);
        acc |= static_cast<uint64_t>(e & 0xffffffu) << (64 - nacc - len);
        nacc += len;
        if (nacc >= 32) {
          const uint32_t word = static_cast<uint32_t>(acc >> 32);
          if (backwards)
            slot[slot_words - 1 - wi] |= __brev(word);
          else
            slot[wi] |= word;
          ++wi;
          acc <<= 32;
          nacc -= 32;
        }
      }
    }
  }
  if (nacc > 0) {
    const uint32_t word = static_cast<uint32_t>(acc >> 32);
    if (backwards)
      slot[slot_words - 1 - wi] |= __brev(word);
    else
      slot[wi] |= word;
  }
}

// One thread per pair of a pair-aligned chunk; out = [npairs, slot_words] u32. spill_idx[p] >= 0: raw pair.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32) encode_kernel(
    const uint8_t* __restrict__ rows,
    int64_t nrows,
    const uint32_t* __restrict__ code_len,
    const int32_t* __restrict__ spill_idx,
    int slot_words,
    uint32_t* __restrict__ out) {
  extern __shared__ uint32_t smem[];
  uint32_t* cl = smem;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = slot_words + 1;
  uint32_t* sbuf = smem + 256 + warp * 32 * stride;
  for (int i = threadIdx.x; i < 256; i += blockDim.x) cl[i] = code_len[i];
  __syncthreads();
  const int64_t npairs = (nrows + 1) >> 1;
  const int64_t tiles = (npairs + 31) >> 5;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * kWarps + warp; t < tiles;
       t += static_cast<int64_t>(gridDim.x) * kWarps) {
    uint32_t* slot = sbuf + lane * stride;
    for (int w = 0; w < slot_words; ++w) slot[w] = 0;
    const int64_t pr = (t << 5) + lane;
    if (pr < npairs) {
      const int32_t s = spill_idx[pr];
      if (s >= 0) {
        const uint32_t hdr = kSpillFlag | static_cast<uint32_t>(s);
        slot[0] = hdr;
        slot[slot_words - 1] = __brev(hdr);
      } else {
        put_row(rows + 2 * pr * kRowBytes, cl, slot, slot_words, false);
        if (2 * pr + 1 < nrows) put_row(rows + (2 * pr + 1) * kRowBytes, cl, slot, slot_words, true);
      }
    }
    __syncwarp();
    const int64_t base = (t << 5) * slot_words;
    const int64_t limit = (npairs - (t << 5)) * slot_words;
    for (int q = lane; q < 32 * slot_words; q += 32) {
      if (q < limit) {
        const int sl = q / slot_words;
        out[base + q] = sbuf[sl * stride + (q - sl * slot_words)];
      }
    }
    __syncwarp();
  }
}

}  // namespace device::qwen4_ple_codec

struct Qwen4PleCodec {
  static constexpr int kGatherSmemFixed = device::qwen4_ple_codec::kLutEntries * 2;
  static constexpr int kGatherSmemPerWarp = 2 * 32 * device::qwen4_ple_codec::kSmemRowWords * 4;

  template <int kWarps, bool kUsePDL>
  static void launch_gather(
      const device::qwen4_ple_codec::GatherParams& p, uint32_t grid, DLDevice dl_device, cudaStream_t stream) {
    using namespace host;
    constexpr auto kernel = device::qwen4_ple_codec::gather_kernel<kWarps, kUsePDL>;
    constexpr std::size_t smem = kGatherSmemFixed + kWarps * kGatherSmemPerWarp;
    runtime::set_max_dynamic_smem_per_device<kernel>(dl_device, smem);
    LaunchKernel(grid, kWarps * 32, stream, smem).enable_pdl(kUsePDL)(kernel, p);
  }

  // out[i] = bf16(row ids[i] - vocab_start of the compressed table), zero outside [vocab_start, vocab_end).
  static void gather(
      int64_t slots_ptr,
      int64_t spill_ptr,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView lut,
      int64_t vocab_start,
      int64_t vocab_end,
      int64_t slot_words,
      int64_t lmax,
      int64_t ctas,
      int64_t warps,
      bool pdl,
      int64_t stream) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto dev = SymbolicDevice{};
    TensorMatcher({N}).with_dtype<int64_t>().with_device<kDLCUDA>(dev).verify(ids);
    TensorMatcher({N, device::qwen4_ple_codec::kRowBytes})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .verify(out);
    TensorMatcher({-1}).with_dtype<int16_t>().with_device<kDLCUDA>(dev).verify(lut);
    RuntimeCheck(lmax >= 1 && lmax <= device::qwen4_ple_codec::kMaxCodeLen, "qwen4_ple_codec: bad lmax");
    RuntimeCheck(slot_words % 4 == 0 && slot_words >= device::qwen4_ple_codec::kWinWords, "bad slot_words");
    RuntimeCheck((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0, "output must be 16-byte aligned");
    const int64_t n = N.unwrap();
    if (n == 0) return;
    device::qwen4_ple_codec::GatherParams p{};
    p.slots = reinterpret_cast<const uint32_t*>(slots_ptr);
    p.spill = reinterpret_cast<const uint8_t*>(spill_ptr);
    p.ids = static_cast<const int64_t*>(ids.data_ptr());
    p.out = static_cast<uint4*>(out.data_ptr());
    p.lut = static_cast<const uint16_t*>(lut.data_ptr());
    p.n = n;
    p.vocab_start = vocab_start;
    p.vocab_end = vocab_end;
    p.slot_words = slot_words;
    p.lmax = static_cast<int>(lmax);
    const int64_t tiles = (n + 31) / 32;
    const int64_t want = (tiles + warps - 1) / warps;
    const uint32_t grid = static_cast<uint32_t>(want < ctas ? want : ctas);
    const auto s = reinterpret_cast<cudaStream_t>(stream);
    const DLDevice d = dev.unwrap();
    if (warps == 4) {
      pdl ? launch_gather<4, true>(p, grid, d, s) : launch_gather<4, false>(p, grid, d, s);
    } else if (warps == 8) {
      pdl ? launch_gather<8, true>(p, grid, d, s) : launch_gather<8, false>(p, grid, d, s);
    } else {
      RuntimeCheck(warps == 2, "qwen4_ple_codec: warps must be 2, 4 or 8");
      pdl ? launch_gather<2, true>(p, grid, d, s) : launch_gather<2, false>(p, grid, d, s);
    }
  }

  static void hist(tvm::ffi::TensorView src, tvm::ffi::TensorView counts, int64_t stream) {
    using namespace host;
    auto N = SymbolicSize{"bytes"};
    auto dev = SymbolicDevice{};
    TensorMatcher({N}).with_dtype<uint8_t>().with_device<kDLCUDA>(dev).verify(src);
    TensorMatcher({256}).with_dtype<int64_t>().with_device<kDLCUDA>(dev).verify(counts);
    const int64_t n = N.unwrap();
    RuntimeCheck(n % 16 == 0, "hist: byte count must be a multiple of 16");
    if (n == 0) return;
    LaunchKernel(2048, 512, reinterpret_cast<cudaStream_t>(stream))(
        device::qwen4_ple_codec::hist_kernel,
        static_cast<const uint4*>(src.data_ptr()),
        n / 16,
        static_cast<unsigned long long*>(counts.data_ptr()));
  }

  static void measure(
      tvm::ffi::TensorView rows,
      tvm::ffi::TensorView code_len,
      int64_t slot_bytes,
      tvm::ffi::TensorView fits,
      tvm::ffi::TensorView stats,
      int64_t stream) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto P = SymbolicSize{"pairs"};
    auto dev = SymbolicDevice{};
    TensorMatcher({R, device::qwen4_ple_codec::kRowBytes})
        .with_dtype<uint8_t>()
        .with_device<kDLCUDA>(dev)
        .verify(rows);
    TensorMatcher({256}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(code_len);
    TensorMatcher({P}).with_dtype<uint8_t>().with_device<kDLCUDA>(dev).verify(fits);
    TensorMatcher({2}).with_dtype<int64_t>().with_device<kDLCUDA>(dev).verify(stats);
    RuntimeCheck(P.unwrap() == (R.unwrap() + 1) / 2, "measure: fits must have one entry per pair");
    if (P.unwrap() == 0) return;
    LaunchKernel(static_cast<uint32_t>((P.unwrap() + 255) / 256), 256, reinterpret_cast<cudaStream_t>(stream))(
        device::qwen4_ple_codec::measure_kernel,
        static_cast<const uint8_t*>(rows.data_ptr()),
        R.unwrap(),
        static_cast<const uint32_t*>(code_len.data_ptr()),
        slot_bytes * 8,
        static_cast<uint8_t*>(fits.data_ptr()),
        static_cast<unsigned long long*>(stats.data_ptr()));
  }

  static void encode(
      tvm::ffi::TensorView rows,
      tvm::ffi::TensorView code_len,
      tvm::ffi::TensorView spill_idx,
      tvm::ffi::TensorView out,
      int64_t stream) {
    using namespace host;
    constexpr int kWarps = 4;
    auto R = SymbolicSize{"rows"};
    auto P = SymbolicSize{"pairs"};
    auto W = SymbolicSize{"slot words"};
    auto dev = SymbolicDevice{};
    TensorMatcher({R, device::qwen4_ple_codec::kRowBytes})
        .with_dtype<uint8_t>()
        .with_device<kDLCUDA>(dev)
        .verify(rows);
    TensorMatcher({256}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(code_len);
    TensorMatcher({P}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(spill_idx);
    TensorMatcher({P, W}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(out);
    RuntimeCheck(P.unwrap() == (R.unwrap() + 1) / 2, "encode: one spill index per pair");
    RuntimeCheck(W.unwrap() % 4 == 0 && W.unwrap() >= device::qwen4_ple_codec::kWinWords, "bad slot words");
    if (P.unwrap() == 0) return;
    constexpr auto kernel = device::qwen4_ple_codec::encode_kernel<kWarps>;
    const std::size_t smem = (256 + kWarps * 32 * (W.unwrap() + 1)) * 4;
    runtime::set_max_dynamic_smem(kernel, smem);
    const int64_t tiles = (P.unwrap() + 31) / 32;
    LaunchKernel(
        static_cast<uint32_t>((tiles + kWarps - 1) / kWarps), kWarps * 32, reinterpret_cast<cudaStream_t>(stream), smem)(
        kernel,
        static_cast<const uint8_t*>(rows.data_ptr()),
        R.unwrap(),
        static_cast<const uint32_t*>(code_len.data_ptr()),
        static_cast<const int32_t*>(spill_idx.data_ptr()),
        static_cast<int>(W.unwrap()),
        static_cast<uint32_t*>(out.data_ptr()));
  }
};

}  // namespace sglang
