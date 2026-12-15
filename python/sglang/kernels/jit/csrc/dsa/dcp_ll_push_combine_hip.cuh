// DCP decode reduce in one launch on ROCm (wave64): push + LSE combine over tagged LL lines.
//
// Every DCP rank holds the attention partials of ALL heads over its own KV shard ([B, H, 128]
// bf16 with the per-head fp32 LSE) and owns H / N heads of the result. Row R = b * (H / N) + j
// is local head j of batch row b. A workgroup takes three rows and has two waves:
//   wave 0 pushes, for each peer, the partials of the peer's heads into the peer's scratch;
//   wave 1 polls this rank's scratch for the peers' partials of its own heads and combines the
//          N partials by LSE weight in rank order, as dcp_kernels._dcp_lse_combine_kernel does:
//          the result is bitwise the Triton combine's (see kVectorSources).
// The pushing wave issues its local loads before its remote stores and never polls; the polling
// wave issues no remote store, so neither queues one side's traffic behind the other's.
//
// A row travels as kRowLines 16-byte lines, one a lane: its 256 payload bytes and the LSE's 4 cut
// into 14-byte pieces. As in ll_hip.cuh a line is one store and each of its 8-byte halves carries
// the flag, here in its top byte under 7 bytes of payload; a line counts once both halves show
// the row's flag. A row's flag is epochs[row] + 1 (rank-local; every rank launches the same row
// counts, so the flags agree) and a line of the row is rewritten two of the row's epochs later,
// by which point its receiver has consumed it (ll_hip.cuh). So a row's lines only ever hold the
// row's last two flags, one in each epoch half, and a byte of flag tells them apart; the launch
// ends without a barrier, ranks may start at any time, and a replayed graph carries on from the
// epochs in device memory.
//
// Scratch of a rank (uncached device memory mapped by every rank over HIP IPC, the meta buffer
// tail of a dedicated aiter CustomAllreduce):
//   [kFlagLines lines: failure flags, word r written by rank r]
//   [2 epoch halves][N source ranks][max_rows rows][kRowLines lines]
//
// A wait is bounded: every kCheckPolls polls it reads the failure flags and the 100 MHz realtime
// clock, and past the deadline (counted from its first check) it sets the rank's sticky status
// word, flags every rank and stops the launch with a store to the null page, as a wait that sees
// a flag does: a launch never runs on with partials that did not come. kStop = false (tests)
// keeps the launch running after a failed wait, with its output undefined.

#pragma once

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include "../kimi_k3/comm/ll_hip.cuh"
#include <bit>
#include <cmath>
#include <cstdint>
#include <custom_all_reduce.cuh>  // AITER csrc/include: CustomAllreduce, Signal

#ifndef USE_ROCM
#error "dsa/dcp_ll_push_combine_hip.cuh is a wave64 (ROCm) kernel"
#endif

namespace sglang {
namespace dcp_ll_push_combine {

using namespace k3_ll;

inline constexpr int kHeadDim = 128;
inline constexpr int kWave = 64;
inline constexpr int kLineBytes = 14;                      // payload of a line
inline constexpr int kLineVals = kLineBytes / 2;           // bf16 of a line
inline constexpr int kRowBytes = 2 * kHeadDim;             // a row's partial
inline constexpr int kFullLines = kRowBytes / kLineBytes;  // lines of 7 bf16
inline constexpr int kRowLines = kFullLines + 1;           // and the line of the last 2 and the LSE
inline constexpr int kBlockRows = kWave / kRowLines;       // rows of a workgroup, a lane group each
inline constexpr int kThreads = 2 * kWave;
inline constexpr int kFlagLines = 16;
inline constexpr int kCheckPolls = 64;
// status words: the first failed wait of this rank
inline constexpr int32_t kErrDeadline = 1;
inline constexpr int32_t kErrPeer = 2;
static_assert(kFullLines * kLineBytes + 4 == kRowBytes && kRowLines == 19 && kBlockRows == 3, "row layout");

template <int kWorld>
struct Params {
  const uint8_t* __restrict__ v;  // [B, H, 128] bf16, last dim contiguous
  int64_t v_stride_b;             // bytes
  int64_t v_stride_h;
  const float* __restrict__ lse;  // [B, H] fp32
  int64_t lse_stride_b;
  int64_t lse_stride_h;
  const uint8_t* __restrict__ gate;  // optional [B, H / N, 128] bf16, last dim contiguous
  int64_t gate_stride_b;             // bytes
  int64_t gate_stride_h;             // bytes
  uint8_t* __restrict__ out;         // [B, H / N, 128] bf16, contiguous
  // Every remote peer's scratch base and rank in ring-rotated order
  // ((rank + 1 + s) % kWorld) so push_row has zero per-peer branches and zero
  // 7-to-1 xGMI incast. Index peer_scratch with compile-time constants only.
  uint4* peer_scratch[kWorld - 1];
  int32_t peer_rank[kWorld - 1];
  uint4* self_scratch;           // scratch[rank]
  int32_t* __restrict__ epochs;  // [max_rows], rank-local
  int32_t* __restrict__ status;  // [1], rank-local, sticky
  int64_t deadline;              // realtime clock ticks a wait may take
  int32_t max_rows;              // rows a (destination, source) region holds
  int32_t num_rows;              // B * H / N
  int32_t heads_per_rank;
  int32_t rank;
  bool lse_base_e;
};

// The 14 payload bytes of a line, as the low bytes of 16.
struct Piece {
  uint32_t w[4];
};

SGL_DEVICE Piece load_piece(const uint8_t* src) {
  Piece x;
  __builtin_memcpy(&x, src, sizeof(x));
  return x;
}

// {7 bytes, flag byte} twice, in one 16-byte store.
SGL_DEVICE void push_line(uint4* dst, const Piece& x, uint32_t flag) {
  const uint32_t t = flag << 24;
  const llx_v4u v = {
      x.w[0],
      (x.w[1] & 0x00ffffffu) | t,
      (x.w[1] >> 24) | (x.w[2] << 8),
      (x.w[2] >> 24) | ((x.w[3] & 0xffffu) << 8) | t,
  };
  __builtin_nontemporal_store(v, reinterpret_cast<llx_v4u*>(dst));
  asm volatile("" ::: "memory");
}

SGL_DEVICE bool line_ready(const uint4& a, uint32_t flag) {
  return (a.y >> 24) == (flag & 0xffu) && (a.w >> 24) == (flag & 0xffu);
}

SGL_DEVICE Piece line_piece(const uint4& a) {
  return Piece{{a.x, (a.y & 0x00ffffffu) | (a.z << 24), (a.z >> 8) | (a.w << 24), (a.w >> 8) & 0xffffu}};
}

SGL_DEVICE float bf16_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}

SGL_DEVICE float bf16_hi(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}

// fp32 to bf16 as Triton's fptrunc does it (v_cvt_pk_bf16_f32), NaN bits included.
SGL_DEVICE uint32_t bf16_bits(float f) {
  const __bf16 h = static_cast<__bf16>(f);
  uint16_t bits;
  __builtin_memcpy(&bits, &h, sizeof(bits));
  return bits;
}

// The DCP combine treats a NaN or +inf LSE (no local key) as -inf.
SGL_DEVICE float sanitize_lse(float lse) {
  return (lse != lse || lse == INFINITY) ? -INFINITY : lse;
}

// Bitwise parity with dcp_kernels._dcp_lse_combine_kernel needs its instructions, not only its
// operation order. Triton's LLVM vectorizes the first bit_floor(N) sources of a row, and their
// multiplies stay apart from the adds; the scalar code of the others (N = 6: sources 4 and 5)
// fuses each multiply with the add after it. Read off Triton's gfx950 assembly for N = 2, 4, 6, 8.
template <int kWorld>
inline constexpr int kVectorSources = static_cast<int>(std::bit_floor(static_cast<unsigned>(kWorld)));

// A partial's weight from its centered LSE, the instructions Triton emits for tl.exp
// (exp2 of the product with fp32 log2(e)) and tl.exp2 (v_exp_f32).
SGL_DEVICE float lse_weight(float centered, bool base_e) {
#pragma clang fp contract(off)
  return base_e ? __builtin_exp2f(centered * 0x1.715476p+0f) : __builtin_amdgcn_exp2f(centered);
}

// The same for a source of the scalar code: the product fuses with the add of exp2's
// denormal-range offset.
SGL_DEVICE float lse_weight_fused(float centered, bool base_e) {
#pragma clang fp contract(fast)
  return base_e ? __builtin_exp2f(centered * 0x1.715476p+0f) : __builtin_amdgcn_exp2f(centered);
}

// The first line of row `row` that rank `src` sends, in the receiver's scratch.
template <int kWorld>
SGL_DEVICE int64_t row_line(const Params<kWorld>& p, uint32_t flag, int src, int row) {
  return kFlagLines + ((static_cast<int64_t>(flag & 1u) * kWorld + src) * p.max_rows + row) * kRowLines;
}

// Line `line` of the partial at `row_v` with LSE `lse`: 7 bf16, or the last 2 and the LSE.
SGL_DEVICE Piece row_piece(const uint8_t* row_v, const float* lse, int line) {
  if (line < kFullLines) return load_piece(row_v + line * kLineBytes);
  uint32_t tail;
  __builtin_memcpy(&tail, row_v + kFullLines * kLineBytes, sizeof(tail));
  return Piece{{tail, lse != nullptr ? __float_as_uint(*lse) : 0u, 0u, 0u}};
}

// Wave 0: this rank's partials of every peer's heads, into the peer's scratch.
template <int kWorld>
SGL_DEVICE void push_row(const Params<kWorld>& p, uint32_t flag, int row, int line) {
  constexpr int kPeers = kWorld - 1;
  const int b = row / p.heads_per_rank;
  const int j = row - b * p.heads_per_rank;
  const uint8_t* const v_b = p.v + b * p.v_stride_b + j * p.v_stride_h;
  const float* const lse_b = p.lse + b * p.lse_stride_b + j * p.lse_stride_h;
  // Every load before the first store; hoist line < kFullLines out of the peer loop so all
  // kPeers local loads issue back-to-back without per-peer branch divergence / vmcnt waits.
  Piece x[kPeers];
  if (line < kFullLines) {
    const uint8_t* const v_line = v_b + line * kLineBytes;
#pragma unroll
    for (int s = 0; s < kPeers; ++s) {
      const int64_t h_off = static_cast<int64_t>(p.peer_rank[s]) * p.heads_per_rank;
      x[s] = load_piece(v_line + h_off * p.v_stride_h);
    }
  } else {
    const uint8_t* const v_tail = v_b + kFullLines * kLineBytes;
#pragma unroll
    for (int s = 0; s < kPeers; ++s) {
      const int64_t h_off = static_cast<int64_t>(p.peer_rank[s]) * p.heads_per_rank;
      uint32_t tail;
      __builtin_memcpy(&tail, v_tail + h_off * p.v_stride_h, sizeof(tail));
      const float lse_v = lse_b[h_off * p.lse_stride_h];
      x[s] = Piece{{tail, __float_as_uint(lse_v), 0u, 0u}};
    }
  }
  // Pre-pack all kPeers LL lines, then issue all kPeers remote NT stores back-to-back in
  // ring-rotated peer order with zero per-peer branches or barriers (avoids serializing on
  // 7x vmcnt(0) remote-store acks and eliminates 7-to-1 xGMI incast).
  const uint32_t t = flag << 24;
  llx_v4u pkt[kPeers];
#pragma unroll
  for (int s = 0; s < kPeers; ++s) {
    pkt[s] = {
        x[s].w[0],
        (x[s].w[1] & 0x00ffffffu) | t,
        (x[s].w[1] >> 24) | (x[s].w[2] << 8),
        (x[s].w[2] >> 24) | ((x[s].w[3] & 0xffffu) << 8) | t,
    };
  }
  const int64_t dst_off = row_line(p, flag, p.rank, row) + line;
#pragma unroll
  for (int s = 0; s < kPeers; ++s) {
    __builtin_nontemporal_store(pkt[s], reinterpret_cast<llx_v4u*>(p.peer_scratch[s] + dst_off));
  }
  asm volatile("" ::: "memory");
}

// A wait passed its deadline: set the status word, flag every rank, and stop the launch.
template <int kWorld, bool kStop>
__attribute__((cold)) SGL_DEVICE void fail_wait(const Params<kWorld>& p) {
  if (p.status[0] == 0) p.status[0] = kErrDeadline;
  reinterpret_cast<volatile uint32_t*>(p.self_scratch)[p.rank] = 1u;
#pragma unroll
  for (int s = 0; s < kWorld - 1; ++s) {
    reinterpret_cast<volatile uint32_t*>(p.peer_scratch[s])[p.rank] = 1u;
  }
  if constexpr (kStop) {
    __builtin_amdgcn_s_waitcnt(0x0f70);  // vmcnt(0): the flags have landed
    *reinterpret_cast<volatile int*>(0) = 1;
  }
}

// The failure flags in this rank's scratch: bit 0 its own (one of its waits timed out), bit 1
// a peer's.
template <int kWorld>
__attribute__((cold)) SGL_DEVICE uint32_t failure_flags(const Params<kWorld>& p) {
  uint32_t own = 0, peer = 0;
#pragma unroll
  for (int i = 0; i < (kWorld + 3) / 4; ++i) {
    const uint4 f = ll_load(p.self_scratch + i);
    const uint32_t w[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      (4 * i + k == p.rank ? own : peer) |= w[k];
    }
  }
  return (own != 0 ? 1u : 0u) | (peer != 0 ? 2u : 0u);
}

// A wait saw a failure flag: stop the launch; a peer's flag is this rank's status unless one
// of its own waits timed out.
template <int kWorld, bool kStop>
SGL_DEVICE void note_failure(const Params<kWorld>& p, uint32_t flags) {
  if constexpr (kStop) {
    *reinterpret_cast<volatile int*>(0) = 1;
  } else if (flags == 2u && p.status[0] == 0) {
    p.status[0] = kErrPeer;
  }
}

// Repack 19 lanes x 14 bytes (18 full 14-byte lines + 4 tail bytes = 256 bytes =
// 16 x uint4) into 16 lanes x 16 bytes via wave-level shuffles (0 LDS, 0 barrier)
// and emit one 16-byte coalesced uint4 store per lane (line < 16).
// Every lane of the row [row_base, row_base + kRowLines) must be active.
SGL_DEVICE void store_row_coalesced(
    uint8_t* __restrict__ out, int row, int line, int row_base, const uint32_t (&o)[4]) {
  static_assert(kRowBytes == 256 && kLineBytes == 14 && kFullLines == 18, "repack layout");
  // Output uint4 q (bytes [16*q, 16*q+16)) spans exactly two adjacent input lines
  // l_lo = q + q/7 and l_lo + 1, starting at bf16 offset r = q % 7 (byte offset 2*r).
  const int q = line < 16 ? line : 0;
  const int q_div7 = q >= 14 ? 2 : (q >= 7 ? 1 : 0);
  const int r = q - q_div7 * 7;
  const int s0 = row_base + q + q_div7;
  const int s1 = s0 + 1;

  const uint32_t a0 = __shfl(o[0], s0, kWave);
  const uint32_t a1 = __shfl(o[1], s0, kWave);
  const uint32_t a2 = __shfl(o[2], s0, kWave);
  const uint32_t a3 = __shfl(o[3], s0, kWave);
  const uint32_t b0 = __shfl(o[0], s1, kWave);
  const uint32_t b1 = __shfl(o[1], s1, kWave);
  const uint32_t b2 = __shfl(o[2], s1, kWave);
  const uint32_t b3 = __shfl(o[3], s1, kWave);

  if (line < 16) {
    const uint32_t d0 = a0;
    const uint32_t d1 = a1;
    const uint32_t d2 = a2;
    const uint32_t d3 = (a3 & 0xffffu) | (b0 << 16);
    const uint32_t d4 = (b0 >> 16) | (b1 << 16);
    const uint32_t d5 = (b1 >> 16) | (b2 << 16);
    const uint32_t d6 = (b2 >> 16) | (b3 << 16);

    uint32_t u0, u1, u2, u3;
    switch (r) {
      case 0:
        u0 = d0;
        u1 = d1;
        u2 = d2;
        u3 = d3;
        break;
      case 1:
        u0 = (a0 >> 16) | (a1 << 16);
        u1 = (a1 >> 16) | (a2 << 16);
        u2 = (a2 >> 16) | (a3 << 16);
        u3 = b0;
        break;
      case 2:
        u0 = d1;
        u1 = d2;
        u2 = d3;
        u3 = d4;
        break;
      case 3:
        u0 = (a1 >> 16) | (a2 << 16);
        u1 = (a2 >> 16) | (a3 << 16);
        u2 = b0;
        u3 = b1;
        break;
      case 4:
        u0 = d2;
        u1 = d3;
        u2 = d4;
        u3 = d5;
        break;
      case 5:
        u0 = (a2 >> 16) | (a3 << 16);
        u1 = b0;
        u2 = b1;
        u3 = b2;
        break;
      default:  // r == 6
        u0 = d3;
        u1 = d4;
        u2 = d5;
        u3 = d6;
        break;
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * kRowBytes + line * 16) =
        make_uint4(u0, u1, u2, u3);
  }
}

// Wave 1 (and wave 3 in 4-wave mode): the N partials of this rank's own heads, combined by LSE
// weight in rank order. `tail` is the lane of the row's last line, which holds every source's LSE.
// With kGated = true, applies the K3 MLA output gate in registers with the exact double
// bf16 rounding of kimi_k3/mla_output_gate.cuh: bf16(bf16(acc) * bf16(sigmoid(gate))).
template <int kWorld, bool kStop, bool kGated>
SGL_DEVICE void combine_row(const Params<kWorld>& p, uint32_t flag, int row, int line, int tail) {
#pragma clang fp contract(off)
  const int b = row / p.heads_per_rank;
  const int j = row - b * p.heads_per_rank;
  const int64_t h = static_cast<int64_t>(p.rank) * p.heads_per_rank + j;

  const Piece self_x =
      row_piece(p.v + b * p.v_stride_b + h * p.v_stride_h, p.lse + b * p.lse_stride_b + h * p.lse_stride_h, line);
  uint4 a[kWorld];

  uint32_t pending = ((1u << kWorld) - 1u) & ~(1u << p.rank);
  uint32_t polls = 0;
  uint64_t t0 = 0;
  while (pending != 0) {
#pragma unroll
    for (int src = 0; src < kWorld; ++src) {
      if (pending & (1u << src)) a[src] = ll_load(p.self_scratch + row_line(p, flag, src, row) + line);
    }
#pragma unroll
    for (int src = 0; src < kWorld; ++src) {
      if ((pending & (1u << src)) && line_ready(a[src], flag)) pending &= ~(1u << src);
    }
    if (pending != 0) {
      if ((++polls % kCheckPolls) == 0) {
        const uint64_t now = __builtin_amdgcn_s_memrealtime();
        if (polls == kCheckPolls) t0 = now;
        if (static_cast<int64_t>(now - t0) > p.deadline) {
          fail_wait<kWorld, kStop>(p);
          break;
        }
        if (const uint32_t failed = failure_flags(p)) {
          note_failure<kWorld, kStop>(p, failed);
          break;
        }
      }
      __builtin_amdgcn_s_sleep(2);
    }
  }

  // The row's last lane holds every source's LSE: it runs the weights, in the combine's order,
  // and hands them to the row's lanes. Unpack a[src] on the fly to avoid keeping both a[kWorld]
  // and x[kWorld] live simultaneously (~32 VGPRs saved).
  float lse[kWorld];
#pragma unroll
  for (int src = 0; src < kWorld; ++src) {
    const uint32_t lse_bits = (src == p.rank)
                                  ? self_x.w[1]
                                  : ((a[src].y & 0x00ffffffu) | (a[src].z << 24));
    lse[src] = sanitize_lse(__uint_as_float(lse_bits));
  }
  float lse_max = lse[0];
#pragma unroll
  for (int src = 1; src < kWorld; ++src) {
    lse_max = lse[src] > lse_max ? lse[src] : lse_max;
  }
  if (lse_max == -INFINITY) lse_max = 0.f;

  float acc[kLineVals] = {};
  float weight_sum = 0.f;
#pragma unroll
  for (int src = 0; src < kWorld; ++src) {
    const float w = src < kVectorSources<kWorld> ? lse_weight(lse[src] - lse_max, p.lse_base_e)
                                                 : lse_weight_fused(lse[src] - lse_max, p.lse_base_e);
    const float wi = __shfl(w, tail, kWave);
    weight_sum += wi;
    const Piece px = (src == p.rank) ? self_x : line_piece(a[src]);
    const float f[kLineVals] = {
        bf16_lo(px.w[0]),
        bf16_hi(px.w[0]),
        bf16_lo(px.w[1]),
        bf16_hi(px.w[1]),
        bf16_lo(px.w[2]),
        bf16_hi(px.w[2]),
        bf16_lo(px.w[3]),
    };
#pragma unroll
    for (int e = 0; e < kLineVals; ++e) {
      if (src < kVectorSources<kWorld>) {
        acc[e] += f[e] * wi;
      } else {
        acc[e] = __builtin_fmaf(f[e], wi, acc[e]);
      }
    }
  }
  const float denom = fmaxf(weight_sum, 1.f);
#pragma unroll
  for (int e = 0; e < kLineVals; ++e) {
    acc[e] = acc[e] / denom;
  }
  uint32_t o[4];
  if constexpr (kGated) {
    const uint8_t* const gsrc =
        p.gate + static_cast<int64_t>(b) * p.gate_stride_b + static_cast<int64_t>(j) * p.gate_stride_h +
        line * kLineBytes;
    float gv[kLineVals] = {};
    if (line < kFullLines) {
      // 17 * 14 + 16 = 254 <= 256 bytes, strictly inside the row
      const Piece gp = load_piece(gsrc);
      gv[0] = bf16_lo(gp.w[0]);
      gv[1] = bf16_hi(gp.w[0]);
      gv[2] = bf16_lo(gp.w[1]);
      gv[3] = bf16_hi(gp.w[1]);
      gv[4] = bf16_lo(gp.w[2]);
      gv[5] = bf16_hi(gp.w[2]);
      gv[6] = bf16_lo(gp.w[3]);
    } else {
      uint32_t gtail;
      __builtin_memcpy(&gtail, gsrc, sizeof(gtail));
      gv[0] = bf16_lo(gtail);
      gv[1] = bf16_hi(gtail);
    }
    uint32_t ob[kLineVals];
#pragma unroll
    for (int e = 0; e < kLineVals; ++e) {
      const float xf = __uint_as_float(bf16_bits(acc[e]) << 16);
      const float sf = __uint_as_float(bf16_bits(device::activation::sigmoid<false>(gv[e])) << 16);
      ob[e] = bf16_bits(xf * sf);
    }
    o[0] = ob[0] | (ob[1] << 16);
    o[1] = ob[2] | (ob[3] << 16);
    o[2] = ob[4] | (ob[5] << 16);
    o[3] = ob[6];
  } else {
    o[0] = bf16_bits(acc[0]) | (bf16_bits(acc[1]) << 16);
    o[1] = bf16_bits(acc[2]) | (bf16_bits(acc[3]) << 16);
    o[2] = bf16_bits(acc[4]) | (bf16_bits(acc[5]) << 16);
    o[3] = bf16_bits(acc[6]);
  }
  store_row_coalesced(p.out, row, line, tail - kFullLines, o);
}

template <int kWorld, bool kStop, bool kGated, int kWavePairs = 1>
__global__ __launch_bounds__(kWavePairs * kThreads, 4) void push_combine_kernel(
    const Params<kWorld> p, int total_blocks) {
  static_assert(kWavePairs >= 1, "at least one push+combine wave pair");
  constexpr int kRowsPerBlock = kWavePairs * kBlockRows;
  const int wave = static_cast<int>(threadIdx.x) / kWave;
  const int pair = wave >> 1;
  const bool is_push = (wave & 1) == 0;
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int group = lane / kRowLines;
  const int line = lane - group * kRowLines;
  for (int blk = static_cast<int>(blockIdx.x); blk < total_blocks; blk += static_cast<int>(gridDim.x)) {
    const int row = blk * kRowsPerBlock + pair * kBlockRows + group;
    const bool live = group < kBlockRows && row < p.num_rows;
    const uint32_t flag = live ? next_flag(p.epochs, row) : 0u;
    // every wave holds its flags before any combining wave moves the epochs on
    lds_barrier();
    if (live) {
      if (is_push) {
        push_row(p, flag, row, line);
      } else {
        combine_row<kWorld, kStop, kGated>(p, flag, row, line, group * kRowLines + kFullLines);
        if (line == 0) p.epochs[row] = static_cast<int32_t>(flag);
      }
    }
    if (blk + static_cast<int>(gridDim.x) < total_blocks) lds_barrier();
  }
}

template <int kWorld, bool kStop>
struct DcpLLPushCombineKernel {
  template <bool kGated>
  static void launch(
      int64_t comm,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView epochs,
      const tvm::ffi::TensorView status,
      int64_t deadline,
      bool lse_base_e,
      const uint8_t* gate_ptr,
      int64_t gate_stride_b,
      int64_t gate_stride_h) {
    using namespace host;
    static_assert(kWorld == 2 || kWorld == 4 || kWorld == 6 || kWorld == 8, "parity is read off for these");
    auto B = SymbolicSize{"batch"};
    auto H = SymbolicSize{"num_heads"};
    auto HL = SymbolicSize{"local_heads"};
    auto R = SymbolicSize{"max_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLROCM>();
    TensorMatcher({B, H, kHeadDim}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(device).verify(v);
    TensorMatcher({B, H}).with_strides({-1, -1}).with_dtype<float>().with_device(device).verify(lse);
    TensorMatcher({B, HL, kHeadDim}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(epochs);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(status);
    const int64_t hpr = HL.unwrap();
    RuntimeCheck(H.unwrap() == hpr * kWorld, "heads must split evenly over the ranks");
    const int64_t num_rows = B.unwrap() * hpr;
    const int64_t max_rows = R.unwrap();
    if (num_rows == 0) return;
    RuntimeCheck(num_rows <= max_rows, "DCP LL push-combine takes ", max_rows, " rows, got ", num_rows);

    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    RuntimeCheck(communicator->world_size_ == kWorld, "DCP LL push-combine built for ", kWorld, " ranks");
    Params<kWorld> p{};
    p.v = static_cast<const uint8_t*>(v.data_ptr());
    p.v_stride_b = v.stride(0) * 2;
    p.v_stride_h = v.stride(1) * 2;
    p.lse = static_cast<const float*>(lse.data_ptr());
    p.lse_stride_b = lse.stride(0);
    p.lse_stride_h = lse.stride(1);
    p.gate = gate_ptr;
    p.gate_stride_b = gate_stride_b;
    p.gate_stride_h = gate_stride_h;
    p.out = static_cast<uint8_t*>(out.data_ptr());
    RuntimeCheck((reinterpret_cast<uintptr_t>(p.out) & 15) == 0, "DCP LL push-combine requires 16-byte aligned out");
    for (int s = 0; s < kWorld - 1; ++s) {
      const int peer = (communicator->rank_ + 1 + s) % kWorld;
      p.peer_rank[s] = peer;
      p.peer_scratch[s] =
          reinterpret_cast<uint4*>(reinterpret_cast<char*>(communicator->sg_.signals[peer]) + sizeof(aiter::Signal));
    }
    p.self_scratch = reinterpret_cast<uint4*>(
        reinterpret_cast<char*>(communicator->sg_.signals[communicator->rank_]) + sizeof(aiter::Signal));
    p.epochs = static_cast<int32_t*>(epochs.data_ptr());
    p.status = static_cast<int32_t*>(status.data_ptr());
    p.deadline = deadline;
    p.max_rows = static_cast<int32_t>(max_rows);
    p.num_rows = static_cast<int32_t>(num_rows);
    p.heads_per_rank = static_cast<int32_t>(hpr);
    p.rank = communicator->rank_;
    p.lse_base_e = lse_base_e;
    constexpr int kRows1 = kBlockRows;
    constexpr int kRows2 = 2 * kBlockRows;
    const int ncu = host::runtime::get_sm_count(device.unwrap().device_id);
    static const int occ_1 = []() {
      int occ = 0;
      const auto st = hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &occ, push_combine_kernel<kWorld, kStop, kGated, 1>, kThreads, 0);
      return (st == hipSuccess && occ > 0) ? (occ < 4 ? occ : 4) : 4;
    }();
    const int total_blocks_1 = static_cast<int>((num_rows + kRows1 - 1) / kRows1);
    const int max_blocks_1 = ncu > 0 ? ncu * occ_1 : total_blocks_1;
    if (total_blocks_1 <= max_blocks_1) {
      LaunchKernel(total_blocks_1, kThreads, device.unwrap())(
          push_combine_kernel<kWorld, kStop, kGated, 1>, p, total_blocks_1);
    } else {
      // Larger batches (e.g. M=384 -> 4608 rows, M=512 -> 6144 rows on 256 CUs):
      // dispatch 4-wave (256-thread, 6-row) workgroups so up to 16 waves/CU
      // (1024 blocks * 6 rows = 6144 rows) run in a single xGMI round-trip.
      static const int occ_2 = []() {
        int occ = 0;
        const auto st = hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, push_combine_kernel<kWorld, kStop, kGated, 2>, 2 * kThreads, 0);
        return (st == hipSuccess && occ > 0) ? (occ < 4 ? occ : 4) : 4;
      }();
      const int total_blocks_2 = static_cast<int>((num_rows + kRows2 - 1) / kRows2);
      const int max_blocks_2 = ncu > 0 ? ncu * occ_2 : total_blocks_2;
      const int grid_blocks_2 = total_blocks_2 < max_blocks_2 ? total_blocks_2 : max_blocks_2;
      LaunchKernel(grid_blocks_2, 2 * kThreads, device.unwrap())(
          push_combine_kernel<kWorld, kStop, kGated, 2>, p, total_blocks_2);
    }
  }

  // `comm` is the dedicated aiter CustomAllreduce* whose meta buffer tail holds the scratch of
  // `max_rows` rows; `deadline` is a wait's bound in 100 MHz clock ticks.
  static void
  run(int64_t comm,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView epochs,
      const tvm::ffi::TensorView status,
      int64_t deadline,
      bool lse_base_e) {
    launch<false>(comm, v, lse, out, epochs, status, deadline, lse_base_e, nullptr, 0, 0);
  }

  static void run_gated(
      int64_t comm,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView epochs,
      const tvm::ffi::TensorView status,
      int64_t deadline,
      bool lse_base_e) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto HL = SymbolicSize{"local_heads"};
    auto device = SymbolicDevice{};
    device.set_options<kDLROCM>();
    TensorMatcher({B, HL, kHeadDim}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(device).verify(gate);
    RuntimeCheck(B.unwrap() == out.size(0) && HL.unwrap() == out.size(1), "gate shape mismatch with out");
    launch<true>(
        comm,
        v,
        lse,
        out,
        epochs,
        status,
        deadline,
        lse_base_e,
        static_cast<const uint8_t*>(gate.data_ptr()),
        gate.stride(0) * 2,
        gate.stride(1) * 2);
  }
};

}  // namespace dcp_ll_push_combine
}  // namespace sglang
