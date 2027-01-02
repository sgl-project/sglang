// Sparse MQA prefill on gfx950 over BF16 cache rows [K (256) | V (256)], 16 or 32 heads, top-2048:
//   out[h] = sum_e softmax_e(scale * q[h] . k[e]) v[e]     e over the slots of the query row
//
// One CTA of one wave per query row. v_mfma_f32_16x16x32_bf16 adds sum_k A[i][k] B[k][j] to C[i][j]. In an operand,
// lane c + 16 g holds row or column c and items 8 g .. 8 g + 7 of k; in the result, column c and rows 4 g .. 4 g + 3.
// A step takes 32 slots e = 16 t + i and all heads h = 16 u + j, u < kU:
//  - scores: A = 32 dims of 16 keys, B = 32 dims of 16 queries. A lane gets slots 16 t + 4 g + r (r < 4) of heads
//    16 u + c;
//  - values: the weights of these scores are B as they are, the lane's eight slots being its eight items of k. A = the
//    values of the same slots; product (p, d) covers dims 128 p + 8 c + d.
// Scores, weights and sums therefore never change lanes. Only the keys and the slot numbers go through LDS.
//
// A load takes 256 consecutive bytes from each of four cache rows: 1 KiB then costs a CU about 17 cycles, against 65
// when every lane reads a row of its own. Keys sit in LDS in 1 KiB blocks, one per load: block 2 r + b holds bytes
// 256 b .. 256 b + 255 of keys 4 g + r, g < 4. For odd g the 64-byte pieces of a pair trade places, which spreads the
// reads of one MFMA operand over all LDS banks.
//
// A weight is 2^(scale * score - ref), cut at 1. ref is 64 above the best score of the first step. Should that be too
// low or too high, the row runs again with a reference taken from its best score.
#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace sparse_mqa_prefill_gfx950 {

typedef uint32_t uintx2 __attribute__((ext_vector_type(2)));
typedef uint32_t uintx4 __attribute__((ext_vector_type(4)));
typedef float floatx2 __attribute__((ext_vector_type(2)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef const __attribute__((address_space(1))) uint8_t global_bytes;
typedef const __attribute__((address_space(1))) uintx4 global_uintx4;
typedef __attribute__((address_space(3))) uint8_t lds_bytes;
typedef __attribute__((address_space(3))) uintx4 lds_uintx4;

constexpr int kDim = 256;
constexpr int kTopk = 2048;
constexpr int kStep = 32;  // slots per step
constexpr int kHeadBytes = kDim * 2;
constexpr int kKvRowBytes = 2 * kHeadBytes;
constexpr int kKeyBytes = 16 * kHeadBytes;  // 16 keys in LDS
constexpr int kSlotBytes = kTopk * 4;

struct Params {
  const uint8_t* q;      // [rows, 16 kU, 256] bf16, rows q_row_bytes apart
  const uint8_t* kv;     // [num_slots, 512] bf16
  const uint8_t* slots;  // [rows, 2048] int32
  const int32_t* lens;   // [rows] or null: slots in use, from the front
  uint8_t* out;          // [rows, 16 kU, 256] bf16
  float* max_logits;     // [rows, 16 kU]
  float* lse;            // [rows, 16 kU]
  int64_t q_row_bytes;
  uint32_t num_slots;
  float scale_log2;
};

SGL_DEVICE uintx4 load_x4(global_bytes* from) {
  return *reinterpret_cast<global_uintx4*>(from);
}

// An unused slot reads cache row 0.
SGL_DEVICE global_bytes* kv_row(global_bytes* base, uint32_t slot) {
  return base + static_cast<int64_t>(max(static_cast<int>(slot), 0)) * kKvRowBytes;
}

SGL_DEVICE floatx4 mfma(bf16x8 a, bf16x8 b, floatx4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0);
}

template <bool kMax>
SGL_DEVICE float join(uintx2 pair) {
  const float a = __uint_as_float(pair[0]), b = __uint_as_float(pair[1]);
  return kMax ? fmaxf(a, b) : a + b;
}

// Maximum or sum over the four lanes that share a head.
template <bool kMax>
SGL_DEVICE float over_groups(float x) {
  x = join<kMax>(__builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true));
  return join<kMax>(__builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true));
}

template <int kU>
struct Lane {
  global_bytes* keys;    // of cache row 0: dims 8 c .., for odd g with the 64-byte pieces of a pair swapped
  global_bytes* values;  // of cache row 0: dims 8 c ..
  uint32_t part[2];      // LDS offset of dims 8 g .. of the lane's key, in even and odd 64-byte pieces
  bf16x8 q[kU][8];
  float scale;
  uint32_t num_slots;
  int len;
  int first;  // slot of each 16: 4 g
};

// The compiler tracks loads into LDS by variable: a read waits only for the loads of its own array.
struct Lds {
  lds_bytes* slots;    // all of the row
  lds_bytes* keys[2];  // of the next step [t]
};

template <int kU>
struct State {
  floatx4 acc[2][8][kU];  // sums [p][d][u]
  floatx4 score[2][kU];   // of this step [t][u]; NaN for an unused slot
  uintx4 v[2][8];         // values of this step [p][4 t + r]
  uintx4 now[2];          // slots of this step [t]
  uintx4 next[2];         // of the next one, whose keys are in LDS
  uintx4 after[2];        // and of the one after that
  uint32_t lowest;        // slot the lane has seen; -1 if it has seen none in use
  floatx2 total[kU];      // sums of the lane's weights
  float top[kU];          // best score the lane has seen
  float ref[kU];
};

SGL_DEVICE void load_slots(const Params& p, int row, uint32_t lane, lds_bytes* slots) {
  const uint8_t* from = p.slots + static_cast<int64_t>(row) * kSlotBytes + 16 * lane;
#pragma unroll
  for (int at = 0; at < kSlotBytes; at += 1024)
    __builtin_amdgcn_global_load_lds((__attribute__((address_space(1))) void*)(from + at), slots + at, 16, 0, 0);
}

// The lane's slots of the step at slot ``at``; -1 past the row's length or outside the cache.
template <int kU>
SGL_DEVICE void read_slots(const Lane<kU>& l, State<kU>& s, uintx4* slots, const lds_bytes* row, int at) {
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int from = min(at, kTopk - kStep) + 16 * t + l.first;
    const uintx4 four = *reinterpret_cast<const lds_uintx4*>(row + 4 * from);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint32_t slot = four[r];
      slots[t][r] = slot < l.num_slots && at + 16 * t + l.first + r < l.len ? slot : ~0u;
      s.lowest = min(s.lowest, static_cast<uint32_t>(slots[t][r]));
    }
  }
}

// The keys of 16 slots: eight loads of 1 KiB. An offset counts for both addresses.
template <int kU>
SGL_DEVICE void load_keys(const Lane<kU>& l, uintx4 slots, lds_bytes* keys) {
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    auto* row = (__attribute__((address_space(1))) void*)kv_row(l.keys, slots[r]);
    __builtin_amdgcn_global_load_lds(row, keys + 2048 * r, 16, 0, 0);
    __builtin_amdgcn_global_load_lds(row, keys + 2048 * r + 1024 - 256, 16, 256, 0);
  }
}

template <int kU>
SGL_DEVICE void load_values(const Lane<kU>& l, uintx4* v, const uintx4* slots, int p) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uintx4 four = slots[e / 4];
    v[e] = load_x4(kv_row(l.values, four[e % 4]) + 256 * p);
  }
}

// The sums start as the slots' bits: -1 is a NaN and makes the slot's scores NaN; a slot in use is far too small a
// float to change a score.
template <int kU>
SGL_DEVICE void start_scores(floatx4 (&score)[2][kU], const uintx4* slots) {
#pragma unroll
  for (int t = 0; t < 2; ++t) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      score[t][u] = __builtin_bit_cast(floatx4, slots[t]);
  }
}

// Dims 32 n + 8 g .. of the lane's key.
template <int kU>
SGL_DEVICE bf16x8 read_key(const Lane<kU>& l, const lds_bytes* keys, int n) {
  return __builtin_bit_cast(
      bf16x8, *reinterpret_cast<const lds_uintx4*>(keys + l.part[n % 2] + 1024 * (n / 4) + 64 * (n % 4 / 2 * 2)));
}

// Value d of eight in each of the lane's eight slots.
SGL_DEVICE bf16x8 value(const uintx4* v, int d) {
  bf16x8 a;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uintx4 four = v[e];
    const uint32_t word = four[d / 2];
    a[e] = __builtin_bit_cast(bf16x2, word)[d % 2];
  }
  return a;
}

// The clamp turns a NaN into 0.
SGL_DEVICE float weight(float x) {
  return fminf(fmaxf(__builtin_amdgcn_exp2f(x), 0.0f), 1.0f);
}

// Weights of this step. The totals add up the rounded BF16 weights that the products use, so that the rounding of a
// dominant weight cancels in the division. They are taken apart as bits, which saves a second rounding.
template <int kU>
SGL_DEVICE void weigh(const Lane<kU>& l, State<kU>& s, bf16x8* weights) {
#pragma unroll
  for (int u = 0; u < kU; ++u) {
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const floatx4 four = s.score[e / 4][u];
      const float x = four[e % 4], y = four[e % 4 + 1];
      s.top[u] = fmaxf(fmaxf(s.top[u], x), y);  // a NaN loses
      const bf16x2 w = {
          static_cast<__bf16>(weight(fmaf(x, l.scale, -s.ref[u]))),
          static_cast<__bf16>(weight(fmaf(y, l.scale, -s.ref[u])))};
      const uint32_t both = __builtin_bit_cast(uint32_t, w);
      s.total[u] += floatx2{__uint_as_float(both << 16), __uint_as_float(both & 0xffff0000u)};
      weights[u][e] = w[0];
      weights[u][e + 1] = w[1];
    }
  }
}

// An unused slot read cache row 0, and a weight of 0 does not cancel a NaN or Inf there.
template <int kU>
SGL_DEVICE void clear_unused(State<kU>& s) {
  bool unused[8], some = false;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uintx4 four = s.now[e / 4];
    unused[e] = four[e % 4] == ~0u;
    some |= unused[e];
  }
  if (__builtin_amdgcn_ballot_w64(some) == 0) return;
#pragma unroll
  for (int e = 0; e < 8; ++e)
    if (unused[e]) s.v[0][e] = s.v[1][e] = uintx4{0, 0, 0, 0};
}

// Keeps the loads before it ahead of those after it. A read of LDS waits for a number of newer loads, and that number
// is small, or the wait long, if the compiler mixes the groups.
SGL_DEVICE void keep_order() {
  __builtin_amdgcn_sched_barrier(0);
}

// Half p of a step: this step's values become sums, the next step's keys become scores. Then registers and LDS take the
// data of one step later.
template <bool kSums, int kU>
SGL_DEVICE void half_step(const Lane<kU>& l, State<kU>& s, const bf16x8* weights, lds_bytes* keys, int p) {
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    if constexpr (kSums) {
      const bf16x8 a = value(s.v[p], n);
#pragma unroll
      for (int u = 0; u < kU; ++u)
        s.acc[p][n][u] = mfma(a, weights[u], s.acc[p][n][u]);
    }
    const bf16x8 key = read_key(l, keys, n);
#pragma unroll
    for (int u = 0; u < kU; ++u)
      s.score[p][u] = mfma(key, l.q[u][n], s.score[p][u]);
  }
  keep_order();
  load_values(l, s.v[p], s.next, p);
  keep_order();
  load_keys(l, s.after[p], keys);
  keep_order();
}

// The step before the first one has no sums: it gets the first scores.
template <bool kSums, int kU>
SGL_DEVICE void step(const Lane<kU>& l, State<kU>& s, int at, const Lds& lds) {
  bf16x8 weights[kU];
  read_slots(l, s, s.after, lds.slots, at + 2 * kStep);
  if constexpr (kSums) {
    clear_unused(s);
    weigh(l, s, weights);
  }
  start_scores(s.score, s.next);
#pragma unroll
  for (int p = 0; p < 2; ++p)
    half_step<kSums>(l, s, weights, lds.keys[p], p);
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    s.now[t] = s.next[t];
    s.next[t] = s.after[t];
  }
}

// All steps of a row. Without a reference yet, it comes from the scores of the first step.
template <int kU>
SGL_DEVICE void attend(const Lane<kU>& l, State<kU>& s, bool has_ref, const Lds& lds) {
  s.lowest = ~0u;
  read_slots(l, s, s.next, lds.slots, 0);
#pragma unroll
  for (int t = 0; t < 2; ++t)
    load_keys(l, s.next[t], lds.keys[t]);
  step<false>(l, s, -kStep, lds);
#pragma unroll
  for (int u = 0; u < kU; ++u) {
    if (!has_ref) {
      float best = s.score[0][u][0];
#pragma unroll
      for (int e = 1; e < 8; ++e) {
        const floatx4 four = s.score[e / 4][u];
        best = fmaxf(best, four[e % 4]);
      }
      best = over_groups<true>(best);
      s.ref[u] = (isnan(best) ? 0.0f : best * l.scale) + 64.0f;
    }
    s.top[u] = __builtin_nanf("");
    s.total[u] = floatx2{0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n)
      s.acc[n / 8][n % 8][u] = floatx4{0.0f, 0.0f, 0.0f, 0.0f};
  }
  for (int at = 0; at < l.len; at += kStep)
    step<true>(l, s, at, lds);
}

template <int kU>
SGL_DEVICE void setup(Lane<kU>& l, const Params& p, int row, uint32_t lane) {
  const uint32_t c = lane % 16, g = lane / 16;
  auto* kv = (global_bytes*)p.kv;
  l.keys = kv + 16 * (c ^ (4 * (g % 2)));
  l.values = kv + kHeadBytes + 16 * c;
  const uint32_t swapped = c / 4 % 2, key = 2048 * (c % 4) + 256 * (c / 4) + 16 * g;
  l.part[0] = key + 64 * swapped;
  l.part[1] = key + 64 * (1 - swapped);
  l.scale = p.scale_log2;
  l.num_slots = p.num_slots;
  l.len = p.lens ? min(p.lens[row], kTopk) : kTopk;
  l.first = 4 * g;
  auto* q = (global_bytes*)p.q + row * p.q_row_bytes + kHeadBytes * c + 16 * g;
#pragma unroll
  for (int u = 0; u < kU; ++u) {
#pragma unroll
    for (int n = 0; n < 8; ++n)
      l.q[u][n] = __builtin_bit_cast(bf16x8, load_x4(q + 16 * kHeadBytes * u + 64 * n));
  }
}

template <int kU>
SGL_DEVICE void store(
    const Lane<kU>& l,
    const State<kU>& s,
    const Params& p,
    int row,
    uint32_t lane,
    const float* sum,
    const float* best) {
  const uint32_t c = lane % 16, g = lane / 16;
  const bool any_slot = __builtin_amdgcn_ballot_w64(s.lowest != ~0u) != 0;
  uint8_t* out = p.out + static_cast<int64_t>(row) * (16 * kU * kHeadBytes) + kHeadBytes * c + 64 * g;
#pragma unroll
  for (int u = 0; u < kU; ++u) {
    // A row without slots gives 0. One whose scores are all NaN gives NaN, as 1 / 0 times the sums of 0.
    const float inv = sum[u] > 0.0f || any_slot ? 1.0f / sum[u] : 0.0f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      bf16x8 x;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const floatx4 four = s.acc[n / 4][d][u];
        x[d] = static_cast<__bf16>(four[n % 4] * inv);
      }
      *reinterpret_cast<bf16x8*>(out + 16 * kHeadBytes * u + 256 * (n / 4) + 16 * (n % 4)) = x;
    }
    if (g == 0) {
      const int64_t at = static_cast<int64_t>(row) * 16 * kU + 16 * u + c;
      p.max_logits[at] = isnan(best[u]) ? -INFINITY : best[u] * l.scale * 0.6931471805599453f;
      p.lse[at] = sum[u] > 0.0f ? (s.ref[u] + log2f(sum[u])) * 0.6931471805599453f : INFINITY;
    }
  }
}

template <int kU>
__global__ __launch_bounds__(64)
    __attribute__((amdgpu_waves_per_eu(1, 1))) void sparse_mqa_prefill_kernel(const Params p) {
  __shared__ __align__(16) uint8_t slots[kSlotBytes];
  __shared__ __align__(16) uint8_t keys0[kKeyBytes];
  __shared__ __align__(16) uint8_t keys1[kKeyBytes];
  Lds lds;
  lds.slots = (lds_bytes*)slots;
  lds.keys[0] = (lds_bytes*)keys0;
  lds.keys[1] = (lds_bytes*)keys1;
  const int row = blockIdx.x;
  const uint32_t lane = __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0));
  Lane<kU> l;
  State<kU> s;
  setup(l, p, row, lane);
  load_slots(p, row, lane, lds.slots);
  float sum[kU], best[kU];
  for (bool again = false;; again = true) {
    attend(l, s, again, lds);
    bool off = false;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      sum[u] = over_groups<false>(s.total[u][0] + s.total[u][1]);
      best[u] = over_groups<true>(s.top[u]);
      // The best score of the first step has a weight of 2^-64, so a smaller sum means that the step had no slot.
      off |= !isnan(best[u]) && !(sum[u] > 0x1p-65f && sum[u] < 1.0f);
    }
    if (again || __builtin_amdgcn_ballot_w64(off) == 0) break;
    // 12 above the best score: 2,048 weights of at most 2^-12 stay below 1.
#pragma unroll
    for (int u = 0; u < kU; ++u)
      s.ref[u] = best[u] * l.scale + 12.0f;
  }
  store(l, s, p, row, lane, sum, best);
}

}  // namespace sparse_mqa_prefill_gfx950

template <int kHeads>
struct SparseMqaPrefillGfx950Kernel {
  static_assert(kHeads == 16 || kHeads == 32);

  static void
  run(const tvm::ffi::TensorView q,                         // [rows, heads, 256] bf16
      const tvm::ffi::TensorView kv,                        // [num_slots, 1, 512] bf16
      const tvm::ffi::TensorView slots,                     // [rows, 1, 2048] int32; outside the cache = unused
      const tvm::ffi::Optional<tvm::ffi::TensorView> lens,  // [rows] int32: slots in use, from the front
      const tvm::ffi::TensorView out,                       // [rows, heads, 256] bf16
      const tvm::ffi::TensorView max_logits,                // [rows, heads] fp32, natural log; -inf without slots
      const tvm::ffi::TensorView lse,                       // [rows, heads] fp32, natural log; +inf without slots
      const double sm_scale) {
    using namespace host;
    namespace k = sparse_mqa_prefill_gfx950;
    constexpr int64_t H = kHeads, D = k::kDim, K = k::kTopk;
    auto rows_ = SymbolicSize{"rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({rows_, H, D}).with_dtype<bf16_t>().with_device(device_).with_strides({-1, D, 1}).verify(q);
    TensorMatcher({rows_, H, D}).with_dtype<bf16_t>().with_device(device_).with_strides({H * D, D, 1}).verify(out);
    TensorMatcher({-1, 1, 2 * D})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .with_strides({2 * D, -1, 1})
        .ensure_alignment(16)
        .verify(kv);
    TensorMatcher({rows_, 1, K}).with_dtype<int32_t>().with_device(device_).with_strides({K, -1, 1}).verify(slots);
    TensorMatcher({rows_, H})
        .with_dtype<fp32_t>()
        .with_device(device_)
        .with_strides({H, 1})
        .verify(max_logits)
        .verify(lse);
    if (lens.has_value())
      TensorMatcher({rows_}).with_dtype<int32_t>().with_device(device_).with_strides({1}).verify(lens.value());

    const k::Params p{
        static_cast<const uint8_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(kv.data_ptr()),
        static_cast<const uint8_t*>(slots.data_ptr()),
        lens.has_value() ? static_cast<const int32_t*>(lens.value().data_ptr()) : nullptr,
        static_cast<uint8_t*>(out.data_ptr()),
        static_cast<float*>(max_logits.data_ptr()),
        static_cast<float*>(lse.data_ptr()),
        q.stride(0) * 2,
        static_cast<uint32_t>(kv.size(0)),
        static_cast<float>(sm_scale * 1.4426950408889634)};
    LaunchKernel(static_cast<uint32_t>(rows_.unwrap()), 64, device_.unwrap())(
        k::sparse_mqa_prefill_kernel<kHeads / 16>, p);
  }
};

}  // namespace sglang
