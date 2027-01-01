// gfx942 small-M FP8 block-scale linear with aiter's 1x128 activation quant fused in. The output has the bits of
// dynamic_per_group_scaled_quant + CK gemm_a8w8_blockscale_bpreshuffle, so each step repeats their operation order.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint16_t u16x2 __attribute__((ext_vector_type(2)));

struct Args {
    const uint16_t* x;  // [M, lda] bf16
    const uint8_t* w;   // [N, K] e4m3fnuz in aiter shuffle_weight(layout=(16, 16)) order
    const float* ws;    // [ceil(N / 128), K / 128]
    uint16_t* out;      // [M, N] bf16
    int32_t M, N, lda;
};

// CK bf16_convert_rtn: round to nearest even, any NaN to 0x7fc0
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// 4 floats -> 4 fp8 bytes in element order. v_med3_f32 sends a NaN to -240, as it does in aiter's quant.
__device__ __forceinline__ uint32_t cvt4(const float* f, float inv) {
    const float a = __builtin_amdgcn_fmed3f(f[0] * inv, -240.0f, 240.0f);
    const float b = __builtin_amdgcn_fmed3f(f[1] * inv, -240.0f, 240.0f);
    const float c = __builtin_amdgcn_fmed3f(f[2] * inv, -240.0f, 240.0f);
    const float d = __builtin_amdgcn_fmed3f(f[3] * inv, -240.0f, 240.0f);
    const int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
}
__device__ __forceinline__ int64_t pk64(uint32_t lo, uint32_t hi) { return (int64_t)(((uint64_t)hi << 32) | lo); }

// One block: a 16-row m-tile x NT 16-column n-tiles x all K, WAVES waves each owning K / WAVES of k.
// XR: rows the x layout holds. 16 is the MFMA layout, lane = (row l % 16, k chunk l / 16). For M <= XR = 4 or 8
// most of its lanes would quantize rows that do not exist: lane = (row l % XR, chunk l / XR), permuted afterwards.
template <int XR, int NT, int K, int WAVES>
__device__ __forceinline__ void gemm_body(const Args& a) {
    constexpr int STEPS = K / (WAVES * 64), KB = STEPS / 2, KBT = K / 128, OUT = NT * 256;
    constexpr bool DIRECT = XR == 16;
    constexpr int E = 2 * XR, NL = E / 8;
    static_assert(K == WAVES * STEPS * 64 && STEPS % 2 == 0, "a wave owns whole 128-wide scale blocks");
    static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8, "the NT tiles of a block share one w scale row");
    static_assert(XR == 4 || XR == 8 || XR == 16, "x layouts");
    static_assert(WAVES * 64 <= 1024 && sizeof(float) * KBT * (OUT + 16) <= 65536, "block threads and LDS limits");
    __shared__ float s_p[KBT][OUT];  // [kb][t * 256 + r * 64 + l] = p[(l / 16) * 4 + r][(nb + t) * 16 + l % 16][kb]
    __shared__ float s_cs[KBT][16];  // [kb][m] = xs[m, kb] * ws[nb / 8, kb]
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int nb = blockIdx.x * NT, m0 = blockIdx.y * 16, k0 = wave * 64 * STEPS, kb0 = k0 / 128;
    const int row = lane & 15, kc = lane >> 4;
    const int xrow = lane % XR, xch = lane / XR;

    u32x4 xr[KB][NL];  // E bf16 per lane per scale block
    {
        const uint16_t* xp = a.x + (size_t)(m0 + xrow) * a.lda + k0 + (DIRECT ? kc * 16 : xch * E);
        for (int b = 0; b < KB; ++b)
            for (int h = 0; h < NL; ++h) {
                const int off = b * 128 + (DIRECT ? (h >> 1) * 64 + (h & 1) * 8 : h * 8);
                xr[b][h] = m0 + xrow < a.M ? *(const u32x4*)(xp + off) : u32x4{0, 0, 0, 0};
            }
    }
    // w: per 16-row tile, K / 16 chunks of [16 rows x 16 bytes]; lane l loads row l % 16, chunk l / 16 of each step
    const uint8_t* wp = a.w + (size_t)nb * 16 * K + (size_t)k0 * 16 + lane * 16;
    u32x4 wv[NT][STEPS];
    float wsv[KB];
    for (int t = 0; t < NT; ++t)
        for (int s = 0; s < STEPS; ++s)
            wv[t][s] = __builtin_nontemporal_load((const u32x4*)(wp + (size_t)t * 16 * K + s * 1024));
    for (int b = 0; b < KB; ++b) wsv[b] = a.ws[(nb >> 3) * KBT + kb0 + b];

    for (int b = 0; b < KB; ++b) {
        float xf[E];
        for (int j = 0; j < E / 2; ++j) {
            const uint32_t u = xr[b][j >> 2][j & 3];
            xf[2 * j] = __uint_as_float(u << 16);
            xf[2 * j + 1] = __uint_as_float(u & 0xffff0000u);
        }
        // xs = max(amax, 1e-10) * (1 / 240), q = fp8(med3(x * (1 / xs), -240, 240)). The amax skips NaN.
        // bf16 magnitudes order like their bits, NaN above Inf: the 32 values of the 16-row layout take a
        // packed integer max, and the float max only when that finds a NaN.
        bool float_amax = !DIRECT;
        float amax = 1e-10f;
        if (DIRECT) {
            u16x2 mag = {0, 0};
            for (int j = 0; j < E / 2; ++j) {
                const uint32_t pair = xr[b][j >> 2][j & 3] & 0x7fff7fffu;
                mag = __builtin_elementwise_max(mag, __builtin_bit_cast(u16x2, pair));
            }
            const uint32_t top = mag[0] > mag[1] ? mag[0] : mag[1];
            float_amax = top > 0x7f80u;
            amax = fmaxf(amax, __uint_as_float(top << 16));
        }
        if (float_amax) {
            // v_max_f32 drops a quiet NaN but returns a signaling one, so they are quieted first, as AITER
            // d02f9d058 and later do
            amax = 1e-10f;
            for (int j = 0; j < E; ++j) amax = fmaxf(amax, fabsf(__builtin_canonicalizef(xf[j])));
        }
        for (int d = XR; d < 64; d <<= 1) amax = fmaxf(amax, __shfl_xor(amax, d));  // the row's other lanes
        const float scale = amax * (float)(1.0 / 240.0), inv = 1.0f / scale;
        uint32_t qw[E / 4];
        for (int i = 0; i < E / 4; ++i) qw[i] = cvt4(&xf[4 * i], inv);
        // qa[j]: the 8 fp8 this lane feeds MFMA j = step * 2 + half, k = step * 64 + kc * 16 + half * 8 of the block
        uint32_t qa[4][2];
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 2; ++i) {
                if (DIRECT) {
                    qa[j][i] = qw[j * 2 + i];
                } else {
                    // XR 4: chunk (j / 2) * 8 + kc * 2 + j % 2, both words. XR 8: chunk (j / 2) * 4 + kc, half j % 2
                    const int src = (j >> 1) * 32 + kc * 8 + (XR == 4 ? (j & 1) * 4 : 0) + (row & (XR - 1));
                    const int word = XR == 4 ? i : (j & 1) * 2 + i;
                    const uint32_t v = (uint32_t)__builtin_amdgcn_ds_bpermute(src << 2, (int)qw[word]);
                    qa[j][i] = row < XR ? v : 0u;
                }
            }
        // p = sum over the block's k of q * w: four MFMAs chained from 0, per 64-wide step the low 8 bytes of
        // every lane's 16-byte chunk, then the high 8
        f32x4 p[NT] = {};
        for (int t = 0; t < NT; ++t)
            for (int j = 0; j < 4; ++j) {
                const u32x4 w = wv[t][2 * b + (j >> 1)];
                const int64_t wj = pk64(w[(j & 1) * 2], w[(j & 1) * 2 + 1]);
                p[t] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(pk64(qa[j][0], qa[j][1]), wj, p[t], 0, 0, 0);
            }
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < 4; ++r) s_p[kb0 + b][t * 256 + r * 64 + lane] = p[t][r];
        if (lane < XR) s_cs[kb0 + b][lane] = scale * wsv[b];  // lanes 0 .. XR - 1 hold rows 0 .. XR - 1
    }
    __syncthreads();
    // out = bf16(acc), acc = fma(p[kb], xs[kb] * ws[kb], acc) over kb in order from 0: one chain across the
    // waves' k ranges, folded from LDS by one thread per element e = (tile t, row m, column n)
    for (int e = threadIdx.x; e < OUT; e += WAVES * 64) {
        const int t = e >> 8, m = (e >> 4) & 15, n = e & 15;
        if (m0 + m >= a.M) continue;
        const int slot = t * 256 + (m & 3) * 64 + (m >> 2) * 16 + n;
        float v = 0.f;
        for (int kb = 0; kb < KBT; ++kb) v = __builtin_fmaf(s_p[kb][slot], s_cs[kb][m], v);
        // the 16 lanes of a row are consecutive, hence live together: pack 8 columns into one 16-byte store
        const uint32_t h = f2bf(v);
        const uint32_t h01 = h | (__shfl_xor(h, 1) << 16);                  // even n: columns n, n + 1
        const uint32_t h23 = __shfl_xor(h01, 2);                            // n % 4 == 0: columns n + 2, n + 3
        const uint32_t h45 = __shfl_xor(h01, 4), h67 = __shfl_xor(h23, 4);  // n % 8 == 0: columns n + 4 .. n + 7
        if ((n & 7) == 0)
            *(u32x4*)(a.out + (size_t)(m0 + m) * a.N + (nb + t) * 16 + n) = u32x4{h01, h23, h45, h67};
    }
}

// The instances SHAPES in __init__.py dispatches, each with the three x layouts.
#define SMALLM_FP8_BS_XR(XR, NT, K, WAVES)                                                               \
    extern "C" __global__ void __launch_bounds__(WAVES * 64) smallm_fp8_bs_r##XR##_n##NT##_k##K##_w##WAVES( \
        Args a) { gemm_body<XR, NT, K, WAVES>(a); }
#define SMALLM_FP8_BS(NT, K, WAVES) \
    SMALLM_FP8_BS_XR(4, NT, K, WAVES) SMALLM_FP8_BS_XR(8, NT, K, WAVES) SMALLM_FP8_BS_XR(16, NT, K, WAVES)
SMALLM_FP8_BS(1, 2048, 16)
SMALLM_FP8_BS(2, 2048, 16)
SMALLM_FP8_BS(1, 6144, 16)
SMALLM_FP8_BS(2, 1536, 12)
SMALLM_FP8_BS(2, 3072, 12)
SMALLM_FP8_BS(2, 768, 6)
SMALLM_FP8_BS(2, 1024, 8)
SMALLM_FP8_BS(2, 384, 3)
