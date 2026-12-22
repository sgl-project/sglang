// Native MXFP4 DSA prefill indexer top-2048 on gfx950 without the [rows, keys] logits matrix.
//
// Scores MXFP4 queries (Fp4IndexQuery payload [rows, 32, 64] + scale [rows, 1, 4, 16, 4])
// directly against gathered 68-byte MXFP4 keys [n_kv, 68] (64 B payload + 4 B ue8m0 scales)
// using CDNA4 hardware-scaled v_mfma_scale_f32_32x32x64_f8f6f4 (cbsz=4, blgp=4), skipping
// key page staging, dense FP32 logits allocation, and per-request schedules.
//
// 4-pass architecture (matching prefill_filter_topk_hip.cuh):
//   1. score_kernel_fp4<RPW, false>  strided sample of each row's keys
//   2. sample_threshold_kernel       per-row threshold T from sample
//   3. score_kernel_fp4<RPW, true>   full key scan, keeping (pos, score) >= T in slab
//   4. candidate_topk_kernel_fp4     exact radix-256 top-k over kept candidates (or exact repair)

#pragma once

#ifndef USE_ROCM
#error "prefill_filter_topk_fp4_hip.cuh targets gfx950: scaled CDNA4 MFMA and wave64"
#endif

#include "prefill_filter_topk_hip.cuh"

namespace sglang {

namespace prefill_filter_topk_fp4_hip_detail {

using namespace prefill_filter_topk_hip_detail;

constexpr int kFp4RowBytes = 68;   // 64 B e2m1 payload + 4 B ue8m0 scales
constexpr int kQPayloadBytes = 64; // 128 dims / 2
constexpr int kQScaleRowBytes = 256; // [1, 4, 16, 4] ue8m0 per row
constexpr int kFilterGroupChunk = 256;
constexpr uint32_t kFp4BufCfg = 0x00020000u;

struct Fp4RowOperands {
  i32x4 qa[2];
  uint32_t qs_pk;
  uint32_t w_pk[8];
};

__device__ __forceinline__ f32x2 unpack_bf16x2_to_f32x2(uint32_t pk) {
  uint32_t lo, hi;
  // asm volatile prevents LLVM LICM from hoisting the unpack out of the KV tile loop,
  // which would otherwise expand w_pk[8] (8 VGPRs/row) back to 16 VGPRs/row.
  asm volatile(
      "v_lshlrev_b32 %0, 16, %2\n\t"
      "v_and_b32 %1, 0xffff0000, %2"
      : "=&v"(lo), "=v"(hi)
      : "v"(pk));
  return f32x2{__uint_as_float(lo), __uint_as_float(hi)};
}

__device__ __forceinline__ void load_row_fp4(
    Fp4RowOperands& row,
    const uint8_t* __restrict__ q_payload,
    const uint8_t* __restrict__ q_scale,
    const uint16_t* __restrict__ wgt,
    int index,
    int lane) {
  const int n = lane & 31, g = lane >> 5;
  const uint8_t* qp = q_payload + (static_cast<size_t>(index) * kHeads + n) * kQPayloadBytes + g * 16;
  __builtin_memcpy(&row.qa[0], qp, 16);
  __builtin_memcpy(&row.qa[1], qp + 32, 16);

  const uint8_t* qsp = q_scale + static_cast<size_t>(index) * kQScaleRowBytes + (n & 15) * 4 + (n >> 4);
  row.qs_pk = static_cast<uint32_t>(qsp[g * 64]) | (static_cast<uint32_t>(qsp[(2 + g) * 64]) << 8);

  const uint16_t* wp = wgt + static_cast<size_t>(index) * kHeads + g * 4;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    __builtin_memcpy(&row.w_pk[2 * m], wp + m * 8, 8);
  }
}

__device__ __forceinline__ void load_tile_fp4(
    i32x4& b0,
    i32x4& b1,
    uint32_t& ks_u32,
    const uint8_t* __restrict__ kv_rows,
    int tile,
    int stride,
    int n_kv,
    int lane) {
  const int n = lane & 31, g = lane >> 5;
  const int col = min((tile * kTile + n) * stride, n_kv - 1);
  const uint8_t* kp = kv_rows + static_cast<size_t>(col) * kFp4RowBytes;
  __builtin_memcpy(&b0, kp + g * 16, 16);
  __builtin_memcpy(&b1, kp + 32 + g * 16, 16);
  __builtin_memcpy(&ks_u32, kp + 64, 4);
}

template <int OpselA, int OpselB>
__device__ __forceinline__ f32x16 mfma_fp4(i32x4 a4, i32x4 b4, f32x16 c, uint32_t sa, uint32_t sb) {
  const i32x8 av = __builtin_shufflevector(a4, a4, 0, 1, 2, 3, -1, -1, -1, -1);
  const i32x8 bv = __builtin_shufflevector(b4, b4, 0, 1, 2, 3, -1, -1, -1, -1);
  return __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(
      av, bv, c, 4, 4, OpselA, static_cast<int>(sa), OpselB, static_cast<int>(sb));
}

__device__ __forceinline__ f32x2 pk_mul_f32(f32x2 a, f32x2 b) {
  f32x2 r;
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ f32x2 pk_fma_f32(f32x2 a, f32x2 b, f32x2 c) {
  f32x2 r;
  asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}

__device__ __forceinline__ f32x2 pk_add_f32(f32x2 a, f32x2 b) {
  f32x2 r;
  asm("v_pk_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

__device__ __forceinline__ float add_xor32_fp4(float x) {
  // v_permlane32_swap_b32 a, b swaps a[32..63] <-> b[0..31], so with a=b=x
  // every lane 0..63 ends up with a + b == x[lane&31] + x[(lane&31)+32].
  float a = x, b = x;
  asm("s_nop 1\n\tv_permlane32_swap_b32 %0, %1" : "+v"(a), "+v"(b));
  return a + b;
}

__device__ __forceinline__ float lane_score_fp4(const f32x16& acc, const uint32_t* w_pk, float weight_scale) {
  auto relu2 = [](float a, float b) { return f32x2{fmaxf(a, 0.f), fmaxf(b, 0.f)}; };
  f32x2 s0 = pk_mul_f32(relu2(acc[0], acc[1]), unpack_bf16x2_to_f32x2(w_pk[0]));
  f32x2 s1 = pk_mul_f32(relu2(acc[2], acc[3]), unpack_bf16x2_to_f32x2(w_pk[1]));
  s0 = pk_fma_f32(relu2(acc[4], acc[5]), unpack_bf16x2_to_f32x2(w_pk[2]), s0);
  s1 = pk_fma_f32(relu2(acc[6], acc[7]), unpack_bf16x2_to_f32x2(w_pk[3]), s1);
  s0 = pk_fma_f32(relu2(acc[8], acc[9]), unpack_bf16x2_to_f32x2(w_pk[4]), s0);
  s1 = pk_fma_f32(relu2(acc[10], acc[11]), unpack_bf16x2_to_f32x2(w_pk[5]), s1);
  s0 = pk_fma_f32(relu2(acc[12], acc[13]), unpack_bf16x2_to_f32x2(w_pk[6]), s0);
  s1 = pk_fma_f32(relu2(acc[14], acc[15]), unpack_bf16x2_to_f32x2(w_pk[7]), s1);
  const f32x2 st = pk_add_f32(s0, s1);
  return add_xor32_fp4(st[0] + st[1]) * weight_scale;
}

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef short i16x2 __attribute__((ext_vector_type(2)));

// Packed BF16 ReLU (exact via signed int16 max with 0) + native gfx950 v_dot2_f32_bf16:
// preserves full FP32 exponent range (zero overflow/underflow at any scale) and exact bf16 weights,
// cutting score_kernel_fp4 by -7.3ms @ 24K, -16.5ms @ 48K, -38.1ms @ 96K (cos=0.9999985, recall@2048=0.9989).
__device__ __forceinline__ float dot2_bf16_relu(float a, float b, uint32_t w_bf16x2, float acc) {
  const bf16x2 h = __builtin_convertvector(f32x2{a, b}, bf16x2);
  const i16x2 ri = __builtin_elementwise_max(__builtin_bit_cast(i16x2, h), i16x2{0, 0});
  return __builtin_amdgcn_fdot2_f32_bf16(
      __builtin_bit_cast(bf16x2, ri), __builtin_bit_cast(bf16x2, w_bf16x2), acc, false);
}

__device__ __forceinline__ float lane_score_fp4_dot2_lds(
    const f32x16& acc, const u32x4* w4, float weight_scale) {
  const u32x4 wa = w4[0], wb = w4[1];
  float s0 = 0.f, s1 = 0.f;
  s0 = dot2_bf16_relu(acc[0], acc[1], wa[0], s0);
  s1 = dot2_bf16_relu(acc[2], acc[3], wa[1], s1);
  s0 = dot2_bf16_relu(acc[4], acc[5], wa[2], s0);
  s1 = dot2_bf16_relu(acc[6], acc[7], wa[3], s1);
  s0 = dot2_bf16_relu(acc[8], acc[9], wb[0], s0);
  s1 = dot2_bf16_relu(acc[10], acc[11], wb[1], s1);
  s0 = dot2_bf16_relu(acc[12], acc[13], wb[2], s0);
  s1 = dot2_bf16_relu(acc[14], acc[15], wb[3], s1);
  return add_xor32_fp4(s0 + s1) * weight_scale;
}

__device__ __forceinline__ void load_row_fp4_qa_and_lds_w_bf16(
    i32x4 (&qa)[2],
    uint32_t& qs_pk,
    u32x4* s_w_row,
    const uint8_t* __restrict__ q_payload,
    const uint8_t* __restrict__ q_scale,
    const uint16_t* __restrict__ wgt,
    int index,
    int lane) {
  const int n = lane & 31, g = lane >> 5;
  const uint8_t* qp = q_payload + (static_cast<size_t>(index) * kHeads + n) * kQPayloadBytes + g * 16;
  __builtin_memcpy(&qa[0], qp, 16);
  __builtin_memcpy(&qa[1], qp + 32, 16);

  const uint8_t* qsp = q_scale + static_cast<size_t>(index) * kQScaleRowBytes + (n & 15) * 4 + (n >> 4);
  qs_pk = static_cast<uint32_t>(qsp[g * 64]) | (static_cast<uint32_t>(qsp[(2 + g) * 64]) << 8);

  if (n < 8) {
    const int m = n >> 1;
    const int sub = n & 1;
    const uint16_t* wp = wgt + static_cast<size_t>(index) * kHeads + g * 4 + m * 8 + sub * 2;
    uint32_t pk;
    __builtin_memcpy(&pk, wp, 4);
    reinterpret_cast<uint32_t*>(s_w_row)[g * 8 + n] = pk;
  }
}

template <int RPW, bool FILTER>
__global__ __launch_bounds__(64) void score_kernel_fp4(
    const uint8_t* __restrict__ q_payload,
    const uint8_t* __restrict__ q_scale,
    const uint8_t* __restrict__ kv_rows,
    const uint16_t* __restrict__ wgt,
    float weight_scale,
    const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke,
    int rows,
    int n_kv,
    int stride,
    float* __restrict__ sample,
    int64_t sample_stride,
    const float* __restrict__ thr,
    uint64_t* __restrict__ cand,
    uint32_t* __restrict__ cnt_out,
    int splits) {
  __shared__ uint64_t s_stage[FILTER ? RPW * kStage : 1];
  // Half-wave-uniform packed bf16x2 head weights (256 B for RPW=4), loaded via 2x ds_read_b128.
  __shared__ __attribute__((aligned(16))) u32x4 s_w_bf16[RPW * 2 * 2];
  const int lane = threadIdx.x;
  const int n = lane & 31, g = lane >> 5;
  const int groups = (rows + RPW - 1) / RPW;
  int y, grp;
  if constexpr (FILTER) {
    // Process contiguous 256-group chunks across splits so concurrent waves on each XCD
    // share the same hot KV tile range in L2 while maintaining balanced multi-seq scheduling.
    const int chunk = min(groups, kFilterGroupChunk);
    const int bid = static_cast<int>(blockIdx.x);
    const int g_in = bid % chunk;
    const int rem = bid / chunk;
    y = rem % splits;
    const int c = rem / splits;
    grp = c * chunk + g_in;
    if (grp >= groups) return;
  } else {
    y = static_cast<int>(blockIdx.x) % splits;
    grp = groups - 1 - static_cast<int>(blockIdx.x / splits);
    if (grp < 0 || grp >= groups) return;
  }
  const int row0 = grp * RPW;

  int rs[RPW], re[RPW];
  float t_row[RPW];
  int u0 = n_kv, u1 = 0;
  int i0 = 0, i1 = n_kv;
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
    const int row = row0 + r;
    const bool live = row < rows;
    const int rl = live ? row : rows - 1;
    const float tr = FILTER ? thr[rl] : 0.f;
    // sample_threshold_kernel sets thr[row] = +INFINITY when len <= topk (exact repair_row fast path).
    // Note: -INFINITY (0xff800000u) keeps all keys, so exclude only +INFINITY (0x7f800000u).
    const bool active = live && (!FILTER || (__float_as_uint(tr) != 0x7f800000u));
    const int a = active ? max(ks[rl], 0) : 0;
    const int b = active ? min(ke[rl], n_kv) : 0;
    rs[r] = a;
    re[r] = b;
    t_row[r] = active ? tr : INFINITY;
    if (active && a < b) {
      u0 = min(u0, a);
      u1 = max(u1, b);
      i0 = max(i0, a);
      i1 = min(i1, b);
    } else {
      i1 = 0;
    }
  }

  const bool has_work = u0 < u1;
  const int slot_lo = has_work ? (u0 / stride) : 0;
  const int slot_hi = has_work ? ((u1 + stride - 1) / stride) : 0;
  const int tile_lo = slot_lo / kTile;
  const int tiles = has_work ? max((slot_hi + kTile - 1) / kTile - tile_lo, 0) : 0;
  const int per = (tiles + splits - 1) / splits;
  const int ta = tile_lo + y * per;
  const int tb = min(ta + per, tile_lo + tiles);
  if (ta >= tb) return;

  i32x4 qa[RPW][2];
  uint32_t qs_pk[RPW];
  uint32_t cnt[RPW];
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
    const int row = row0 + r;
    const int rl = row < rows ? row : rows - 1;
    load_row_fp4_qa_and_lds_w_bf16(qa[r], qs_pk[r], &s_w_bf16[r * 4], q_payload, q_scale, wgt, rl, lane);
    cnt[r] = 0;
  }
  __syncthreads();

  const auto flush = [&](int r) {
    const uint32_t num = cnt[r];
    uint32_t base = 0;
    if (lane == 0) base = atomicAdd(&cnt_out[row0 + r], num);
    base = __shfl(base, 0, 64);
    uint64_t* __restrict__ slab = cand + static_cast<size_t>(row0 + r) * kCandCap;
    for (uint32_t i = lane; i < num; i += 64) {
      if (base + i < static_cast<uint32_t>(kCandCap)) slab[base + i] = s_stage[r * kStage + i];
    }
    cnt[r] = 0;
  };

  {
    // kv_rows.size(0) < 2^24 guarantees n_kv * 68 < 1.15 GiB < 2 GiB, so 32-bit raw_buffer_load
    // covers the entire KV table with hardware bounds checking (OOB returns 0 safely) whenever
    // the maximum strided tile offset fits in 31 bits.
    const bool use_buf = FILTER || (stride <= 64);
    const uint32_t kv_bytes = static_cast<uint32_t>(static_cast<uint64_t>(n_kv) * kFp4RowBytes);
    const __amdgpu_buffer_rsrc_t kv_rsrc =
        __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(kv_rows), 0, kv_bytes, kFp4BufCfg);
    const uint32_t eff_stride = FILTER ? 1u : static_cast<uint32_t>(stride);
    const uint32_t lane_off_ks = static_cast<uint32_t>(n) * eff_stride * kFp4RowBytes + 64u;
    const uint32_t lane_off_b0 = lane_off_ks - 64u + static_cast<uint32_t>(g * 16);
    const uint32_t tile_step_bytes = static_cast<uint32_t>(kTile) * eff_stride * kFp4RowBytes;

    auto load_buf = [&](uint32_t tile_soff, i32x4& b0, i32x4& b1, uint32_t& ks_u32) {
      b0 = __builtin_bit_cast(i32x4, __builtin_amdgcn_raw_buffer_load_b128(kv_rsrc, lane_off_b0, tile_soff, 0));
      b1 = __builtin_bit_cast(i32x4, __builtin_amdgcn_raw_buffer_load_b128(kv_rsrc, lane_off_b0, tile_soff + 32u, 0));
      ks_u32 = __builtin_amdgcn_raw_buffer_load_b32(kv_rsrc, lane_off_ks, tile_soff, 0);
    };

    i32x4 nb0, nb1;
    uint32_t nks;
    uint32_t soff = static_cast<uint32_t>(ta) * tile_step_bytes;
    if (use_buf) {
      load_buf(soff, nb0, nb1, nks);
    } else {
      load_tile_fp4(nb0, nb1, nks, kv_rows, ta, stride, n_kv, lane);
    }

    auto run_tile = [&](int t, bool interior) {
      const i32x4 b0 = nb0, b1 = nb1;
      const uint32_t ks_sh = nks >> (g * 8);
      soff += tile_step_bytes;
      if (t + 1 < tb) {
        if (use_buf) {
          load_buf(soff, nb0, nb1, nks);
        } else {
          load_tile_fp4(nb0, nb1, nks, kv_rows, t + 1, stride, n_kv, lane);
        }
      }
      const int slot = t * kTile + n;
      const int col = FILTER ? slot : slot * stride;

      auto emit_row = [&](int r, float v) {
        if constexpr (FILTER) {
          const bool in_win = interior || ((col >= rs[r]) & (col < re[r]));
          const bool hit = (g == 0) & in_win & (v >= t_row[r]);
          const uint64_t mask = __ballot(hit);
          if (mask != 0) {
            const uint32_t pos = cnt[r] + __builtin_amdgcn_mbcnt_hi(
                static_cast<uint32_t>(mask >> 32),
                __builtin_amdgcn_mbcnt_lo(static_cast<uint32_t>(mask), 0u));
            if (hit) {
              s_stage[r * kStage + pos] =
                  (static_cast<uint64_t>(__float_as_uint(v)) << 32) | static_cast<uint32_t>(col - rs[r]);
            }
            cnt[r] += static_cast<uint32_t>(__popcll(mask));
            if (cnt[r] > static_cast<uint32_t>(kStage - kTile)) flush(r);
          }
        } else {
          if ((g == 0) & (col >= rs[r]) & (col < re[r])) {
            sample[static_cast<size_t>(row0 + r) * sample_stride + slot] = v;
          }
        }
      };

      // Software-pipelined MFMA / VALU co-issue across RPW rows (caps live accumulators at 32 VGPRs).
      const f32x16 zero = {};
      f32x16 cur = mfma_fp4<0, 0>(qa[0][0], b0, zero, qs_pk[0], ks_sh);
      cur = mfma_fp4<1, 2>(qa[0][1], b1, cur, qs_pk[0], ks_sh);
#pragma unroll
      for (int r = 0; r < RPW - 1; ++r) {
        f32x16 nxt = mfma_fp4<0, 0>(qa[r + 1][0], b0, zero, qs_pk[r + 1], ks_sh);
        nxt = mfma_fp4<1, 2>(qa[r + 1][1], b1, nxt, qs_pk[r + 1], ks_sh);
        emit_row(r, lane_score_fp4_dot2_lds(cur, &s_w_bf16[(r * 2 + g) * 2], weight_scale));
        cur = nxt;
      }
      emit_row(RPW - 1, lane_score_fp4_dot2_lds(cur, &s_w_bf16[((RPW - 1) * 2 + g) * 2], weight_scale));
    };

    const int it_a = FILTER ? max(ta, (i0 + kTile - 1) / kTile) : tb;
    const int it_b = FILTER ? min(tb, i1 / kTile) : ta;
    for (int t = ta; t < tb; ++t) {
      run_tile(t, FILTER && (t >= it_a) && (t < it_b));
    }
  }

  if constexpr (FILTER) {
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      if (cnt[r] != 0) flush(r);
    }
  }
}

struct Fp4ScoreInputs {
  const uint8_t* __restrict__ q_payload;
  const uint8_t* __restrict__ q_scale;
  const uint8_t* __restrict__ kv_rows;
  const uint16_t* __restrict__ wgt;
  float weight_scale;
  const int32_t* __restrict__ ks;
  const int32_t* __restrict__ ke;
  int n_kv;
};

template <int Threads>
__device__ __forceinline__ void
repair_row_fp4(SelectSmem& s, const Fp4ScoreInputs& in, int row, int32_t base, int32_t* __restrict__ o, int topk) {
#pragma clang fp contract(off)
  const int tx = threadIdx.x;
  const int lane = tx & 63, wave = tx >> 6;
  const int rs = max(in.ks[row], 0), re = min(in.ke[row], in.n_kv);
  const int len = max(re - rs, 0);
  if (len <= topk) {
    for (int i = tx; i < topk; i += Threads)
      o[i] = i < len ? i + base : -1;
    return;
  }

  Fp4RowOperands ops;
  load_row_fp4(ops, in.q_payload, in.q_scale, in.wgt, row, lane);
  const auto scan = [&](auto&& op) {
    const int g = lane >> 5;
    for (int t = rs / kTile + wave; t < (re + kTile - 1) / kTile; t += Threads / 64) {
      i32x4 b0, b1;
      uint32_t ks_u32;
      load_tile_fp4(b0, b1, ks_u32, in.kv_rows, t, 1, in.n_kv, lane);
      const uint32_t ks_sh = ks_u32 >> (g * 8);
      const f32x16 zero = {};
      const f32x16 acc = mfma_fp4<1, 2>(
          ops.qa[1],
          b1,
          mfma_fp4<0, 0>(ops.qa[0], b0, zero, ops.qs_pk, ks_sh),
          ops.qs_pk,
          ks_sh);
      const float v = lane_score_fp4(acc, ops.w_pk, in.weight_scale);
      const int col = t * kTile + (lane & 31);
      const uint64_t c = (static_cast<uint64_t>(order_key32(v)) << 32) | static_cast<uint32_t>(~(col - rs));
      op(c, lane < 32 && col >= rs && col < re);
    }
  };

  if (tx == 0) {
    s.cursor = 0;
    s.min_hi = 0xffffffffu;
    s.max_hi = 0u;
  }
  __syncthreads();
  uint32_t k_min = 0xffffffffu, k_max = 0u;
  scan([&](uint64_t c, bool live) {
    if (live) {
      k_min = min(k_min, static_cast<uint32_t>(c >> 32));
      k_max = max(k_max, static_cast<uint32_t>(c >> 32));
    }
  });
  k_min = device::warp::reduce_min<64>(k_min);
  k_max = device::warp::reduce_max<64>(k_max);
  if (lane == 0) {
    atomicMin(&s.min_hi, k_min);
    atomicMax(&s.max_hi, k_max);
  }
  __syncthreads();
  const uint32_t diff = s.min_hi ^ s.max_hi;
  int hi = diff == 0 ? 32 : 64 - __clz(static_cast<int>(diff));
  uint64_t prefix = hi >= 64 ? 0ull : ((static_cast<uint64_t>(s.max_hi) << 32) >> hi) << hi;
  uint32_t want = static_cast<uint32_t>(topk);
  int lo;
  for (;;) {
    lo = max(hi - 8, 0);
    const uint32_t digit_mask = (1u << (hi - lo)) - 1u;
    for (int i = tx; i < kRadix; i += Threads)
      s.hist[i] = 0u;
    __syncthreads();
    scan([&](uint64_t c, bool live) {
      if (live && (hi >= 64 || (c >> hi) == (prefix >> hi))) {
        atomicAdd(&s.hist[static_cast<uint32_t>(c >> lo) & digit_mask], 1u);
      }
    });
    __syncthreads();
    find_bin<(Threads < 256 ? Threads : 256)>(s.hist, s.scratch, want, &s.bin, &s.above);
    __syncthreads();
    const uint32_t bin = s.bin;
    prefix |= static_cast<uint64_t>(bin) << lo;
    want -= s.above;
    if (s.hist[bin] == want || lo == 0) break;
    __syncthreads();
    hi = lo;
  }
  scan([&](uint64_t c, bool live) {
    if (live && (c >> lo) >= (prefix >> lo)) {
      const uint32_t p = atomicAdd(&s.cursor, 1u);
      if (p < static_cast<uint32_t>(topk)) o[p] = static_cast<int32_t>(~static_cast<uint32_t>(c)) + base;
    }
  });
}

template <int kSelThreads>
__global__ __launch_bounds__(kSelThreads) void candidate_topk_kernel_fp4(
    const uint64_t* __restrict__ cand,
    const uint32_t* __restrict__ cnt,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out,
    int topk,
    Fp4ScoreInputs in) {
  __shared__ SelectSmem s;
  const int row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const int32_t base = offsets != nullptr ? offsets[row] : 0;
  int32_t* __restrict__ o = out + static_cast<size_t>(row) * topk;

  const uint32_t total = cnt[row];
  if (needs_repair(total, topk)) {
    repair_row_fp4<kSelThreads>(s, in, row, base, o, topk);
    return;
  }
  if (tx == 0) {
    s.cursor = 0;
    s.min_hi = 0xffffffffu;
    s.max_hi = 0u;
  }
  __syncthreads();
  const uint64_t* __restrict__ slab = cand + static_cast<size_t>(row) * kCandCap;
  const auto composite = [&](uint32_t i, bool low) {
    const uint32_t pos = low ? static_cast<uint32_t>(slab[i]) : 0u;
    return (static_cast<uint64_t>(s.key[i]) << 32) | static_cast<uint32_t>(~pos);
  };
  uint32_t k_min = 0xffffffffu, k_max = 0u;
  for (uint32_t i = tx; i < total; i += kSelThreads) {
    const uint32_t key = order_key32(__uint_as_float(static_cast<uint32_t>(slab[i] >> 32)));
    s.key[i] = key;
    k_min = min(k_min, key);
    k_max = max(k_max, key);
  }
  k_min = device::warp::reduce_min<64>(k_min);
  k_max = device::warp::reduce_max<64>(k_max);
  if ((tx & 63) == 0) {
    atomicMin(&s.min_hi, k_min);
    atomicMax(&s.max_hi, k_max);
  }
  __syncthreads();
  const uint32_t diff = s.min_hi ^ s.max_hi;
  int hi = diff == 0 ? 32 : 64 - __clz(static_cast<int>(diff));
  uint64_t prefix = hi >= 64 ? 0ull : ((static_cast<uint64_t>(s.max_hi) << 32) >> hi) << hi;
  uint32_t want = static_cast<uint32_t>(topk);
  int lo;
  for (;;) {
    lo = max(hi - 8, 0);
    const uint32_t digit_mask = (1u << (hi - lo)) - 1u;
    for (uint32_t i = tx; i < kRadix; i += kSelThreads)
      s.hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = tx; i < total; i += kSelThreads) {
      const uint64_t c = composite(i, lo < 32);
      if (hi >= 64 || (c >> hi) == (prefix >> hi)) {
        atomicAdd(&s.hist[static_cast<uint32_t>(c >> lo) & digit_mask], 1u);
      }
    }
    __syncthreads();
    find_bin<(kSelThreads < 256 ? kSelThreads : 256)>(s.hist, s.scratch, want, &s.bin, &s.above);
    __syncthreads();
    const uint32_t bin = s.bin;
    prefix |= static_cast<uint64_t>(bin) << lo;
    want -= s.above;
    if (s.hist[bin] == want || lo == 0) break;
    __syncthreads();
    hi = lo;
  }

  for (uint32_t i = tx; i < total; i += kSelThreads) {
    const uint32_t pos = static_cast<uint32_t>(slab[i]);
    const uint64_t c = (static_cast<uint64_t>(s.key[i]) << 32) | static_cast<uint32_t>(~pos);
    if ((c >> lo) >= (prefix >> lo)) {
      const uint32_t p = atomicAdd(&s.cursor, 1u);
      if (p < static_cast<uint32_t>(topk)) o[p] = static_cast<int32_t>(pos) + base;
    }
  }
}

inline auto is_bf16(DLDataType dtype) -> bool {
  return dtype.lanes == 1 && dtype.bits == 16 && dtype.code == kDLBfloat;
}

inline auto is_u8(DLDataType dtype) -> bool {
  return dtype.lanes == 1 && dtype.bits == 8 && dtype.code == kDLUInt;
}

}  // namespace prefill_filter_topk_fp4_hip_detail

template <int RPW>
struct PrefillFilterTopkFp4Hip {
  static void check_inputs(
      const tvm::ffi::TensorView q_payload,
      const tvm::ffi::TensorView q_scale,
      const tvm::ffi::TensorView kv_rows,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke) {
    using namespace host;
    using namespace prefill_filter_topk_fp4_hip_detail;
    const int64_t rows = q_payload.size(0);
    RuntimeCheck(
        q_payload.ndim() == 3 && q_payload.size(1) == kHeads && q_payload.size(2) == kQPayloadBytes &&
            q_payload.is_contiguous() && is_u8(q_payload.dtype()),
        "q_payload must be dense uint8 [rows, 32, 64]");
    RuntimeCheck(
        q_scale.size(0) == rows && q_scale.numel() == rows * kQScaleRowBytes &&
            q_scale.is_contiguous() && is_u8(q_scale.dtype()),
        "q_scale must be dense uint8 [rows, 1, 4, 16, 4]");
    RuntimeCheck(
        kv_rows.ndim() == 2 && kv_rows.size(1) == kFp4RowBytes && kv_rows.is_contiguous() && is_u8(kv_rows.dtype()),
        "kv_rows must be dense uint8 [keys, 68]");
    RuntimeCheck(kv_rows.size(0) >= 1 && kv_rows.size(0) < (int64_t{1} << 24), "kv_rows must hold 1..2^24-1 keys");
    RuntimeCheck(
        weights.ndim() == 2 && weights.size(0) == rows && weights.size(1) == kHeads &&
            weights.is_contiguous() && is_bf16(weights.dtype()),
        "weights must be dense bf16 [rows, 32]");
    RuntimeCheck(ks.ndim() == 1 && ks.size(0) == rows && ks.is_contiguous(), "one window start per row");
    RuntimeCheck(ke.ndim() == 1 && ke.size(0) == rows && ke.is_contiguous(), "one window end per row");
  }

  static void sample(
      const tvm::ffi::TensorView q_payload,
      const tvm::ffi::TensorView q_scale,
      const tvm::ffi::TensorView kv_rows,
      const tvm::ffi::TensorView weights,
      const double weight_scale,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView sample,
      const int64_t stride,
      const int64_t splits) {
    using namespace host;
    using namespace prefill_filter_topk_fp4_hip_detail;
    check_inputs(q_payload, q_scale, kv_rows, weights, ks, ke);
    const int64_t rows = q_payload.size(0), n_kv = kv_rows.size(0);
    RuntimeCheck(stride >= 1 && splits >= 1, "stride and splits must be positive");
    RuntimeCheck(
        sample.ndim() == 2 && sample.size(0) == rows && sample.stride(1) == 1 &&
            sample.size(1) >= ((n_kv + stride - 1) / stride + kTile - 1) / kTile * kTile,
        "sample must be [rows, at least the slots of whole tiles]");
    if (rows == 0) return;
    const int64_t groups = (rows + RPW - 1) / RPW;
    LaunchKernel(static_cast<uint32_t>(groups * splits), 64, q_payload.device())(
        score_kernel_fp4<RPW, false>,
        static_cast<const uint8_t*>(q_payload.data_ptr()),
        static_cast<const uint8_t*>(q_scale.data_ptr()),
        static_cast<const uint8_t*>(kv_rows.data_ptr()),
        static_cast<const uint16_t*>(weights.data_ptr()),
        static_cast<float>(weight_scale),
        static_cast<const int32_t*>(ks.data_ptr()),
        static_cast<const int32_t*>(ke.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(n_kv),
        static_cast<int>(stride),
        static_cast<float*>(sample.data_ptr()),
        sample.stride(0),
        static_cast<const float*>(nullptr),
        static_cast<uint64_t*>(nullptr),
        static_cast<uint32_t*>(nullptr),
        static_cast<int>(splits));
  }

  static void filter(
      const tvm::ffi::TensorView q_payload,
      const tvm::ffi::TensorView q_scale,
      const tvm::ffi::TensorView kv_rows,
      const tvm::ffi::TensorView weights,
      const double weight_scale,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView thr,
      const tvm::ffi::TensorView cand,
      const tvm::ffi::TensorView cnt,
      const int64_t splits) {
    using namespace host;
    using namespace prefill_filter_topk_fp4_hip_detail;
    check_inputs(q_payload, q_scale, kv_rows, weights, ks, ke);
    const int64_t rows = q_payload.size(0);
    RuntimeCheck(thr.ndim() == 1 && thr.size(0) == rows && thr.is_contiguous(), "one threshold per row");
    RuntimeCheck(
        cand.ndim() == 2 && cand.size(0) == rows && cand.size(1) == kCandCap && cand.is_contiguous(),
        "cand must be a dense [rows, 8192]");
    RuntimeCheck(cnt.ndim() == 1 && cnt.size(0) == rows && cnt.is_contiguous(), "one count per row");
    RuntimeCheck(splits >= 1, "splits must be positive");
    if (rows == 0) return;
    const int64_t groups = (rows + RPW - 1) / RPW;
    const int64_t chunk = groups < kFilterGroupChunk ? groups : int64_t{kFilterGroupChunk};
    const int64_t padded_groups = ((groups + chunk - 1) / chunk) * chunk;
    LaunchKernel(static_cast<uint32_t>(padded_groups * splits), 64, q_payload.device())(
        score_kernel_fp4<RPW, true>,
        static_cast<const uint8_t*>(q_payload.data_ptr()),
        static_cast<const uint8_t*>(q_scale.data_ptr()),
        static_cast<const uint8_t*>(kv_rows.data_ptr()),
        static_cast<const uint16_t*>(weights.data_ptr()),
        static_cast<float>(weight_scale),
        static_cast<const int32_t*>(ks.data_ptr()),
        static_cast<const int32_t*>(ke.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(kv_rows.size(0)),
        1,
        static_cast<float*>(nullptr),
        int64_t{0},
        static_cast<const float*>(thr.data_ptr()),
        static_cast<uint64_t*>(cand.data_ptr()),
        static_cast<uint32_t*>(cnt.data_ptr()),
        static_cast<int>(splits));
  }
};

template <int THR, int SEL>
struct PrefillFilterTopkFp4SelectHip {
  static void threshold(
      const tvm::ffi::TensorView sample,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView thr,
      const tvm::ffi::TensorView cnt,
      const int64_t n_kv,
      const int64_t stride,
      const int64_t topk,
      const double sigmas) {
    PrefillFilterTopkSelectHip<THR, SEL, false>::threshold(
        sample, ks, ke, thr, cnt, n_kv, stride, topk, sigmas);
  }

  static void select(
      const tvm::ffi::TensorView q_payload,
      const tvm::ffi::TensorView q_scale,
      const tvm::ffi::TensorView kv_rows,
      const tvm::ffi::TensorView weights,
      const double weight_scale,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView cand,
      const tvm::ffi::TensorView cnt,
      const tvm::ffi::Optional<tvm::ffi::TensorView> offsets,
      const tvm::ffi::TensorView out) {
    using namespace host;
    using namespace prefill_filter_topk_fp4_hip_detail;
    PrefillFilterTopkFp4Hip<1>::check_inputs(q_payload, q_scale, kv_rows, weights, ks, ke);
    const int64_t rows = q_payload.size(0);
    RuntimeCheck(
        cand.ndim() == 2 && cand.size(0) == rows && cand.size(1) == kCandCap && cand.is_contiguous(),
        "cand must be a dense [rows, 8192]");
    RuntimeCheck(cnt.ndim() == 1 && cnt.size(0) == rows && cnt.is_contiguous(), "one count per row");
    RuntimeCheck(
        out.ndim() == 2 && out.size(0) == rows && out.is_contiguous() && out.size(1) >= 1 && out.size(1) <= kCandCap,
        "out must be a dense [rows, topk]");
    const int32_t* offsets_ptr = nullptr;
    if (offsets.has_value()) {
      RuntimeCheck(offsets.value().size(0) >= rows && offsets.value().is_contiguous(), "one output offset per row");
      offsets_ptr = static_cast<const int32_t*>(offsets.value().data_ptr());
    }
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(rows), SEL, out.device())(
        candidate_topk_kernel_fp4<SEL>,
        static_cast<const uint64_t*>(cand.data_ptr()),
        static_cast<const uint32_t*>(cnt.data_ptr()),
        offsets_ptr,
        static_cast<int32_t*>(out.data_ptr()),
        static_cast<int>(out.size(1)),
        Fp4ScoreInputs{
            static_cast<const uint8_t*>(q_payload.data_ptr()),
            static_cast<const uint8_t*>(q_scale.data_ptr()),
            static_cast<const uint8_t*>(kv_rows.data_ptr()),
            static_cast<const uint16_t*>(weights.data_ptr()),
            static_cast<float>(weight_scale),
            static_cast<const int32_t*>(ks.data_ptr()),
            static_cast<const int32_t*>(ke.data_ptr()),
            static_cast<int>(kv_rows.size(0))});
  }
};

}  // namespace sglang
