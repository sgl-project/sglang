// Decode block attention residual of Inkling-2-Small (one query, hidden 4608): one block of 256 threads per token
// row, with every block-wide sum of the row reduced together. It stands in for inkling2_attn_res_1pass_hip's
// _attn_res_1pass_n{N} (one query), whose 4N + 2 serial tl.sum calls become one multi-value reduction of the 2N
// source sums and, with the norm, one reduction of a single sum.
//
// Thread t holds elements [8t, 8t + 8), [2048 + 8t, 2048 + 8t + 8) and [4096 + 2t, 4096 + 2t + 2) of each row. It sums
// x^2 and q.x per source over them (2N partials). A wave halves its 2N values (padded to KP) at each exchange level
// (permlane swaps at lane distances 32 and 16, DPP at 8 to 1), so a lane ends with one value's wave sum; the four
// waves meet in LDS behind one barrier and every thread adds them in wave order. The softmax and the weighted sum
// follow, and with the norm one more block reduction for the output RMS. Math is FP32; the summation order differs
// from the Triton kernel's, so results are not bitwise equal to it.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

// Natural alignment (no padding: 14 pointers, then two 4-byte fields): the kernel reads it with scalar loads.
struct Args {
    const uint16_t* src[9];
    const uint16_t* addend;
    const float* query;
    void* out;
    const uint16_t* norm_w;
    const uint16_t* norm_pw;
    float eps;
    int32_t flags;
};
static_assert(sizeof(Args) == 120, "kernarg ABI drift: keep in sync with _Args in inkling2_attn_res_decode_hip.py");

enum { F_NORMALIZE = 1, F_NORM = 2, F_HAS_W = 4, F_HAS_PW = 8 };

static constexpr int H = 4608, THREADS = 256, WAVES = THREADS / 64, E = 18;

__device__ __forceinline__ float lo16(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi16(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

// the 18 FP32 elements of thread t in a row
__device__ __forceinline__ void load18f(const float* __restrict__ r, int t, float (&x)[E]) {
    const f32x4 a0 = *reinterpret_cast<const f32x4*>(r + 8 * t);
    const f32x4 a1 = *reinterpret_cast<const f32x4*>(r + 8 * t + 4);
    const f32x4 b0 = *reinterpret_cast<const f32x4*>(r + 2048 + 8 * t);
    const f32x4 b1 = *reinterpret_cast<const f32x4*>(r + 2048 + 8 * t + 4);
    const f32x2 c = *reinterpret_cast<const f32x2*>(r + 4096 + 2 * t);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = a0[i];
        x[4 + i] = a1[i];
        x[8 + i] = b0[i];
        x[12 + i] = b1[i];
    }
    x[16] = c[0];
    x[17] = c[1];
}

__device__ __forceinline__ uint32_t bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;  // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

__device__ __forceinline__ void store18_bf16(uint16_t* __restrict__ r, int t, const float (&y)[E]) {
    u32x4 a, b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = bf16_bits(y[2 * i]) | (bf16_bits(y[2 * i + 1]) << 16);
        b[i] = bf16_bits(y[8 + 2 * i]) | (bf16_bits(y[8 + 2 * i + 1]) << 16);
    }
    *reinterpret_cast<u32x4*>(r + 8 * t) = a;
    *reinterpret_cast<u32x4*>(r + 2048 + 8 * t) = b;
    *reinterpret_cast<uint32_t*>(r + 4096 + 2 * t) = bf16_bits(y[16]) | (bf16_bits(y[17]) << 16);
}

__device__ __forceinline__ void store18_f32(float* __restrict__ r, int t, const float (&y)[E]) {
    f32x4 a0, a1, b0, b1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a0[i] = y[i];
        a1[i] = y[4 + i];
        b0[i] = y[8 + i];
        b1[i] = y[12 + i];
    }
    *reinterpret_cast<f32x4*>(r + 8 * t) = a0;
    *reinterpret_cast<f32x4*>(r + 8 * t + 4) = a1;
    *reinterpret_cast<f32x4*>(r + 2048 + 8 * t) = b0;
    *reinterpret_cast<f32x4*>(r + 2048 + 8 * t + 4) = b1;
    f32x2 c;
    c[0] = y[16];
    c[1] = y[17];
    *reinterpret_cast<f32x2*>(r + 4096 + 2 * t) = c;
}

// The value of lane (lane ^ S)'s partner at distance S = 1, 2, 4, 8 inside its row of 16 lanes: DPP quad
// permutations [1,0,3,2] and [2,3,0,1], the half-row and row mirrors (each pairs lanes that differ in bit S).
template <int S>
__device__ __forceinline__ float dpp_partner(float x) {
    constexpr int CTRL = S == 1 ? 0xb1 : S == 2 ? 0x4e : S == 4 ? 0x141 : 0x140;
    static_assert(S == 1 || S == 2 || S == 4 || S == 8, "DPP distances 1-8");
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), CTRL, 0xf, 0xf, false));
}

// v_permlane16_swap / v_permlane32_swap of (a, b) at S = 16 / 32: f + s is, in a lane with bit S clear, a + the
// partner's a; with bit S set, the partner's b + b.
template <int S>
__device__ __forceinline__ float swap_sum(float a, float b) {
    static_assert(S == 16 || S == 32, "permlane swaps at 16 and 32");
    if constexpr (S == 32) {
        const auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(a), __float_as_uint(b), false, false);
        return __uint_as_float(r[0]) + __uint_as_float(r[1]);
    } else {
        const auto r = __builtin_amdgcn_permlane16_swap(__float_as_uint(a), __float_as_uint(b), false, false);
        return __uint_as_float(r[0]) + __uint_as_float(r[1]);
    }
}

// One halving level of the multi-value wave reduction: C values per lane, exchanged at lane distance S. Lanes with
// bit S set keep the upper half; afterwards v[0, C/2) hold the kept half's pairwise sums.
template <int C, int S>
__device__ __forceinline__ void halve(float* v, int lane) {
    if constexpr (S >= 16) {
#pragma unroll
        for (int j = 0; j < C / 2; ++j) v[j] = swap_sum<S>(v[j], v[j + C / 2]);
    } else {
        const bool up = (lane & S) != 0;
#pragma unroll
        for (int j = 0; j < C / 2; ++j) {
            const float keep = up ? v[j + C / 2] : v[j];
            const float send = up ? v[j] : v[j + C / 2];
            v[j] = keep + dpp_partner<S>(send);
        }
    }
}

// Levels at distances S, S/2, ..., 1: halving while C > 1, then plain sums of the one value left.
template <int C, int S>
__device__ __forceinline__ void levels(float* v, int lane) {
    if constexpr (S >= 1) {
        if constexpr (C >= 2) {
            halve<C, S>(v, lane);
        } else if constexpr (S >= 16) {
            v[0] = swap_sum<S>(v[0], v[0]);
        } else {
            v[0] += dpp_partner<S>(v[0]);
        }
        levels<(C >= 2 ? C / 2 : 1), S / 2>(v, lane);
    }
}

// Wave sums of KP (2..32) values: lane `lane` ends with value (lane >> (6 - log2 KP)) & (KP - 1) in v[0].
template <int KP>
__device__ __forceinline__ void wave_multi_sum(float* v, int lane) {
    static_assert(KP >= 2 && KP <= 32 && (KP & (KP - 1)) == 0, "2 to 32 values, a power of two");
    levels<KP, 32>(v, lane);
}

// element i (0..17) of a thread's packed row: words 0-3 hold [8t, 8t + 8), 4-7 [2048 + 8t, ...), 8 the tail pair
__device__ __forceinline__ float elem(const uint32_t* w, int i) { return (i & 1) ? hi16(w[i >> 1]) : lo16(w[i >> 1]); }

__device__ __forceinline__ void load9(const uint16_t* __restrict__ p, int64_t row, int t, uint32_t (&w)[9]) {
    const uint16_t* r = p + row * H;
    const u32x4 a = *reinterpret_cast<const u32x4*>(r + 8 * t);
    const u32x4 b = *reinterpret_cast<const u32x4*>(r + 2048 + 8 * t);
    w[8] = *reinterpret_cast<const uint32_t*>(r + 4096 + 2 * t);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = a[i];
        w[4 + i] = b[i];
    }
}

// Sources 0..N-1 packed bf16; with ADDEND the last one is held in FP32 (source + addend) instead.
template <int N, bool ADDEND>
__device__ __forceinline__ float xval(const uint32_t (&xr)[N][9], const float (&xl)[E], int n, int i) {
    if (ADDEND && n == N - 1) return xl[i];
    return elem(xr[n], i);
}

template <int N, bool ADDEND>
__device__ __forceinline__ void attn_res_decode(const Args& a) {
    constexpr int K = 2 * N;
    constexpr int KP = K <= 8 ? 8 : K <= 16 ? 16 : 32;
    constexpr int SHIFT = KP == 8 ? 3 : KP == 16 ? 2 : 1;
    __shared__ float red[WAVES][KP];
    __shared__ float red2[WAVES];
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int64_t row = blockIdx.x;
    const int flags = a.flags;

    uint32_t xr[N][9];
#pragma unroll
    for (int n = 0; n < N; ++n) load9(a.src[n], row, t, xr[n]);
    float xl[E];
    if constexpr (ADDEND) {
        uint32_t d[9];
        load9(a.addend, row, t, d);
#pragma unroll
        for (int i = 0; i < E; ++i) xl[i] = elem(xr[N - 1], i) + elem(d, i);
    }
    float q[E];
    load18f(a.query, t, q);
    // the norm's weights with the other loads, so a cold call waits for memory once
    uint32_t wr[9], pwr[9];
    if (flags & F_HAS_W) load9(a.norm_w, 0, t, wr);
    if (flags & F_HAS_PW) load9(a.norm_pw, 0, t, pwr);

    // 2N partials: sum x^2 (even slots) and q.x (odd slots) per source
    float v[KP];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float ss = 0.f, qd = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const float xi = xval<N, ADDEND>(xr, xl, n, i);
            ss = __builtin_fmaf(xi, xi, ss);
            qd = __builtin_fmaf(q[i], xi, qd);
        }
        v[2 * n] = ss;
        v[2 * n + 1] = qd;
    }
#pragma unroll
    for (int k = K; k < KP; ++k) v[k] = 0.f;
    wave_multi_sum<KP>(v, lane);
    if ((lane & ((1 << SHIFT) - 1)) == 0) red[wave][(lane >> SHIFT) & (KP - 1)] = v[0];
    __syncthreads();

    float inv[N], l[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        const float ss = ((red[0][2 * n] + red[1][2 * n]) + red[2][2 * n]) + red[3][2 * n];
        const float qd = ((red[0][2 * n + 1] + red[1][2 * n + 1]) + red[2][2 * n + 1]) + red[3][2 * n + 1];
        inv[n] = rsqrtf(ss / (float)H + 1e-6f);
        l[n] = qd * inv[n];
    }
    float m = l[0];
#pragma unroll
    for (int n = 1; n < N; ++n) m = fmaxf(m, l[n]);
    float e[N], s = 0.f;
#pragma unroll
    for (int n = 0; n < N; ++n) {
        e[n] = expf(l[n] - m);
        s += e[n];
    }
    float p[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        p[n] = e[n] / s;
        if (flags & F_NORMALIZE) p[n] *= inv[n];
    }
    float acc[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        float u = p[0] * xval<N, ADDEND>(xr, xl, 0, i);
#pragma unroll
        for (int n = 1; n < N; ++n) u = __builtin_fmaf(p[n], xval<N, ADDEND>(xr, xl, n, i), u);
        acc[i] = u;
    }

    if (!(flags & F_NORM)) {
        store18_f32(reinterpret_cast<float*>(a.out) + row * H, t, acc);
        return;
    }
    if (flags & F_HAS_PW) {
#pragma unroll
        for (int i = 0; i < E; ++i) acc[i] *= elem(pwr, i);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < E; ++i) ss = __builtin_fmaf(acc[i], acc[i], ss);
    levels<1, 32>(&ss, lane);
    if (lane == 0) red2[wave] = ss;
    __syncthreads();
    const float tot = ((red2[0] + red2[1]) + red2[2]) + red2[3];
    const float r = rsqrtf(tot / (float)H + a.eps);
    float y[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        y[i] = acc[i] * r;
        if (flags & F_HAS_W) y[i] *= elem(wr, i);
    }
    store18_bf16(reinterpret_cast<uint16_t*>(a.out) + row * H, t, y);
}

#define DECODE_KERNEL(N) \
    extern "C" __global__ void __launch_bounds__(THREADS) attn_res_decode_n##N(Args a) { attn_res_decode<N, false>(a); } \
    extern "C" __global__ void __launch_bounds__(THREADS) attn_res_decode_n##N##_addend(Args a) { \
        attn_res_decode<N, true>(a); \
    }
DECODE_KERNEL(3)
DECODE_KERNEL(4)
DECODE_KERNEL(5)
DECODE_KERNEL(6)
DECODE_KERNEL(7)
DECODE_KERNEL(8)
DECODE_KERNEL(9)
