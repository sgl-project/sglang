// down_few.hip -- gfx950 FP8 block-scale MoE down stage for prefills of few tokens (hidden 4096, per-rank intermediate 512).
// Built by __init__.py next to this file with hipcc. See that file for the contract.
//   down_rows: per sorted row, copies the activations into the layout the MFMA reads and stores what the results are scaled with. One
//     workgroup per 16 rows.
//   down_strips: a workgroup computes 16 output columns of all tokens and holds their sums in the LDS. So every weight is read by one CU, and
//     only the final sums are written. The sums are fixed point numbers with an exponent per token, so that the order of the additions, which
//     changes from call to call, does not change the result. Each of the 8 waves works on one block of 64 sorted rows per round.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define DEV static __device__ __forceinline__

typedef uint32_t u32;
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef const int __attribute__((address_space(4))) const_int;  // read with scalar loads

struct __attribute__((packed)) Args {
    const uint8_t* a2; const float* a2s; const uint8_t* w2; const float* w2s;
    const int32_t* sid; const float* swt; const int32_t* seid; const int32_t* nvalid;
    uint16_t* out;
    uint8_t* act; f32x4* fac; int32_t* rec; int32_t* blk;
    int32_t tok, nblk, ne, pad;
};
static_assert(sizeof(Args) == 120, "kernarg ABI drift: keep in sync with kernel_args() in __init__.py");

static constexpr int DIM = 4096, INTER = 512, KB = INTER / 128, BM = 64, SLOTS = 9, COLS = 16, WAVES = 8, N = WAVES * 64;
static constexpr int MAX_TOK = 2240, MAX_BLOCKS = 604, MAX_EXPERTS = 289;  // the LDS holds no more; keep in sync with __init__.py
static constexpr int PAD = 0xffff;            // token of a row without one
static constexpr int NONE = -400, BAD = 400;  // exponents of a row of zeros and of one with NaNs or infinities, which its token gets as NaNs
static constexpr int S = MAX_TOK + 2;         // the sums of column n are at n * S: 4 * S is 8 modulo the 32 banks of the LDS, so few lanes collide

DEV int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
DEV i32x8 cat(u32x4 a, u32x4 b) { return i32x8{(int)a.x, (int)a.y, (int)a.z, (int)a.w, (int)b.x, (int)b.y, (int)b.z, (int)b.w}; }
DEV u32 bf2(float a, float b) {
    u32 r;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

// act: 8 KB per 16 rows, 2 KB per MFMA. fac: activation scales * routed weight. rec: token | exponent of the largest factor of the row's
// results << 16. blk: expert | row groups with a token << 16.
extern "C" __global__ void __launch_bounds__(64) down_rows(Args a) {
    const int lane = threadIdx.x, q = lane >> 4, r = lane & 15, g = blockIdx.x, b = g / 4, i = g * 16 + r;
    const int id = a.sid[i], e = ((const_int*)a.seid)[b], n = ((const_int*)a.nvalid)[0];
    const float wt = a.swt[i];
    const const_int* first = (const_int*)a.sid + b * BM;
    const int id1 = first[16], id2 = first[32], id3 = first[48];
    if (g * 16 >= n) return;
    const auto has = [&](int v) { return (v & 0xffffff) < a.tok; };
    if (g % 4 == 0 && lane == 0) a.blk[b] = e | (1 + has(id1) + has(id2) + has(id3)) << 16;
    if (!has(id)) {
        if (q == 0) a.rec[i] = PAD;
        return;
    }
    const int t = id & 0xffffff;
    const size_t row = t * SLOTS + ((u32)id >> 24);
    const u32x4* src = (const u32x4*)(a.a2 + row * INTER + q * 32);
    const f32x4* ws = (const f32x4*)(a.w2s + ((size_t)e * (DIM / 128) + q * 8) * KB);
    const f32x4 f = *(const f32x4*)(a.a2s + row * KB) * wt;
    u32x4 A[8];
    f32x4 s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) A[j] = src[(j >> 1) * 8 + (j & 1)], s[j] = ws[j];
    u32 nan = 0;  // bit 7 of a byte: an activation with the code 0x7f or 0xff
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) nan |= (A[j][k] & 0x7f7f7f7fu) + 0x01010101u;
    float m = (nan & 0x80808080u) || !__builtin_isfinite(f.x + f.y + f.z + f.w) ? __builtin_inff() : 0.f;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        float w = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) w = fmaxf(w, fabsf(s[j][kb]));
        m = fmaxf(m, w * fabsf(f[kb]));
    }
    // over the four quarters of the lanes, which have read the scales of a quarter of the columns each
#pragma unroll
    for (int d = 16; d < 64; d *= 2) m = fmaxf(m, __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ d) * 4, __float_as_int(m))));
    u32x4* dst = (u32x4*)(a.act + (size_t)g * 16 * INTER) + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[j * 64] = A[j];
    if (q == 0) {
        a.rec[i] = (int)((u32)(!__builtin_isfinite(m) ? BAD : m > 0.f ? __builtin_amdgcn_frexp_expf(m) : NONE) << 16) | t;
        a.fac[i] = f;
    }
}

struct Rows { i32x8 A[KB]; f32x4 f; int t; };  // a lane's part of 16 rows
struct Wts { i32x8 B[KB]; };                   // a lane's part of the weights of 16 columns of an expert
template <int V> struct Int { static constexpr int value = V; };

extern "C" __global__ void __launch_bounds__(N) down_strips(Args a) {
    __shared__ __align__(16) int acc[S * COLS];
    __shared__ __align__(16) f32x4 wscale[MAX_EXPERTS];
    __shared__ int ex[MAX_TOK];
    __shared__ int info[MAX_BLOCKS];
    const int id = threadIdx.x, lane = id & 63, wave = uni(id >> 6), q = lane >> 4, r = lane & 15;
    // The XCDs get the workgroups in turns: the 4 strips of a cache line of the output are for one XCD, and its CUs differ in `late`.
    const int x = blockIdx.x & 7, y = uni(blockIdx.x >> 3), strip = uni(((y >> 2) * 8 + x) * 4 + (y & 3)), late = y % WAVES;

    // Each wave has a range of the blocks: it reads the weights of an expert once for all of its blocks in the range. `late` waves begin one
    // round after the others, a different number in different CUs, so that not all CUs wait for memory at the same time.
    const int nb = ((const_int*)a.nvalid)[0] / BM, per = (nb + WAVES - 1) / WAVES, lo = wave * per, hi = lo + per < nb ? lo + per : nb;
    const int rounds = nb ? per + (late > 0) : 0;
    int b = lo - (wave < late);
    auto valid = [&](int bb) { return bb >= lo && bb < hi; };

    // offsets from the middle of the 8 KB, so that they fit the 13 signed bits of the instructions
    const uint8_t* const wbase = a.w2 + strip * (COLS * INTER) + 4096 + q * 512 + r * 16;
    auto load_w = [&](Wts& w, int e) {
        const uint8_t* p = wbase + (size_t)e * (DIM * INTER) - 4096;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb)
            w.B[kb] = cat(__builtin_nontemporal_load((const u32x4*)(p + kb * 2048)), __builtin_nontemporal_load((const u32x4*)(p + kb * 2048 + 256)));
    };
    auto load_rows = [&](Rows& R, int g) {
        const u32x4* p = (const u32x4*)(a.act + 4096 + (size_t)g * 16 * INTER) + lane - 256;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) R.A[kb] = cat(p[kb * 128], p[kb * 128 + 64]);
        R.f = a.fac[g * 16 + r];
        R.t = a.rec[g * 16 + r];
    };
    // A result is below 512 * 448^2 * 2^exponent = 1.03e8 * 2^exponent: 9 of them times 2^(1 - exponent) are below 1.85e9 and fit an int.
    auto add = [&](const Wts& w, f32x4 s, const Rows& R) {
        const int t = R.t & 0xffff;
        if (t == PAD) return;
        const int k = 1 - ex[t];
        f32x4 v = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < KB; ++kb)
            v += __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w.B[kb], R.A[kb], f32x4{0.f, 0.f, 0.f, 0.f}, 0, 0, 0, 0, 0, 0) * (R.f[kb] * s[kb]);
#pragma unroll
        for (int i = 0; i < 4; ++i) atomicAdd(&acc[(q * 4 + i) * S + t], (int)__builtin_amdgcn_ldexpf(v[i], k));
    };

    // all loads of the start at once
    constexpr int NR = (MAX_BLOCKS * (BM / 4) + N - 1) / N, NI = (MAX_BLOCKS + N - 1) / N;
    const int words = nb * (BM / 4), ie = id < a.ne ? id : a.ne - 1;
    u32x4 v[NR];
#pragma unroll
    for (int u = 0; u < NR; ++u)
        if (u * N < words) v[u] = ((const u32x4*)a.rec)[id + u * N < words ? id + u * N : words - 1];
    int in[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) in[u] = a.blk[id + u * N < a.nblk ? id + u * N : a.nblk - 1];
    const f32x4 ws = *(const f32x4*)(a.w2s + ((size_t)ie * (DIM / 128) + (strip >> 3)) * KB);
    Wts w0, w1;
    if (valid(b)) load_w(w0, ((const_int*)a.seid)[b]);

    for (int i = id; i < S * COLS / 4; i += N) *(u32x4 __attribute__((address_space(3)))*)(acc + i * 4) = u32x4{0, 0, 0, 0};
    for (int i = id; i < a.tok; i += N) ex[i] = NONE;
#pragma unroll
    for (int u = 0; u < NI; ++u)
        if (id + u * N < MAX_BLOCKS) info[id + u * N] = in[u];
    if (id < MAX_EXPERTS) wscale[id] = ws;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NR; ++u)
        if (u * N < words)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = v[u][j] & 0xffff;
                if (t != PAD) atomicMax(&ex[t], (int)v[u][j] >> 16);
            }
    __syncthreads();

    // A CU gets the data of its loads in the order of the loads. So the waves first request the activations of the round, which come from the
    // L2, and then, together, the weights of the next round, which come from memory while they compute: an activation behind such a weight
    // would arrive as late. The weights are held back until at most 30 loads of the wave, 3 row groups, are on their way (measured).
    // Each number of loads has a code path of its own: where paths join, the compiler waits for the loads of all of them. The barriers are bare
    // because __syncthreads() would wait for the loads as well; they order the requests only, the sums are read behind a __syncthreads().
    auto step = [&](auto groups, auto load, const Wts& w, Wts& next, int g0, f32x4 s, int e) {
        constexpr int n = decltype(groups)::value;
        Rows R[n + 1];
#pragma unroll
        for (int g = 0; g < n; ++g) load_rows(R[g], g0 + g);
        asm volatile("s_waitcnt vmcnt(30)" ::: "memory");
        __builtin_amdgcn_s_barrier();
        if (decltype(load)::value) load_w(next, e);
        asm volatile("" ::: "memory");
        __builtin_amdgcn_s_barrier();
#pragma unroll
        for (int g = 0; g < n; ++g) add(w, s, R[g]);
        if (!decltype(load)::value) next = w;
    };
    // c, d: expert | row groups << 16 of the wave's block in this round and in the next one, 0: none
    int c = valid(b) ? uni(info[b]) : 0, d = valid(b + 1) ? uni(info[b + 1]) : 0, done = 0;
    auto round = [&](const Wts& w, Wts& next) {
        const int n = c >> 16, e = d & 0xffff, g0 = b * 4;
        const bool more = valid(b + 2);
        const int ahead = info[more ? b + 2 : 0];
        const f32x4 s = wscale[c & 0xffff];
        auto run = [&](auto load) {
            if (n == 1) step(Int<1>(), load, w, next, g0, s, e);
            else if (n == 2) step(Int<2>(), load, w, next, g0, s, e);
            else if (n == 3) step(Int<3>(), load, w, next, g0, s, e);
            else if (n == 4) step(Int<4>(), load, w, next, g0, s, e);
            else step(Int<0>(), load, w, next, g0, s, e);
        };
        if (d && !(c && e == (c & 0xffff))) run(Int<1>());
        else run(Int<0>());
        c = d;
        d = more ? uni(ahead) : 0;
        ++b;
        return ++done < rounds;
    };
    if (rounds)
        while (round(w0, w1) && round(w1, w0)) {}
    __syncthreads();

    for (int i = id; i < a.tok * 2; i += N) {  // half of the columns of a token per lane
        const int t = i >> 1, h = i & 1;
        const float k = ex[t] == BAD ? __int_as_float(0x7fc00000) : __builtin_amdgcn_ldexpf(1.f, ex[t] - 1);
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = (float)acc[(h * 8 + j) * S + t] * k;
        *(u32x4*)(a.out + (size_t)t * DIM + strip * COLS + h * 8) = u32x4{bf2(f[0], f[1]), bf2(f[2], f[3]), bf2(f[4], f[5]), bf2(f[6], f[7])};
    }
}
