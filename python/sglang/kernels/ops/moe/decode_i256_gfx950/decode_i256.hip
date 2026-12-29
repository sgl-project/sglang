// decode_i256.hip -- gfx950 FP8 block-scale MoE gate/up GEMM for decode-sized batches at per-rank intermediate 256
// (GLM-5.3-Flash FP8 at TP8: hidden 4096, intermediate 256, top-8 plus the fused shared expert).
// Built by sglang/kernels/ops/moe/decode_i256_gfx950/__init__.py with hipcc at first use. See that file for the contract.
//
//   gate_up_p32_ks{2,4}: one workgroup per (block of 16 sorted rows of one expert, pair of 16-col strips = 32 gate +
//     32 up columns = 8 blocks per expert). Each wave reuses one 16x128 FP8 activation load across 4 MFMAs (2 gate +
//     2 up strips) and software-pipelines kb+1 non-temporal weight loads ahead of kb MFMAs in registers. KS waves
//     (2 or 4) split the 32 K-blocks and sum partial fp32 accumulators in LDS before writing [M * topk, 256] bf16.
//     AITER's own non-temporal CK stage-2 kernel runs the down GEMM.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

static constexpr int DIM = 4096, INTER = 256, BM = 16, KB1 = DIM / 128;
static constexpr int NS_W = 2;                     // 32 gate + 32 up cols per workgroup
static constexpr int NSTRIP_TOT = INTER / 16;      // 16 strips of 16 cols
static constexpr int NBLK_N = NSTRIP_TOT / NS_W;   // 8 blocks per expert along N

struct __attribute__((packed)) G1Args {
    const uint8_t* a1;
    const float* a1s;
    const uint8_t* w1;
    const float* w1s;
    const int32_t* sid;
    const int32_t* seid;
    const int32_t* nvalid;
    uint16_t* out;
    int32_t M, topk, nblk;
    float limit;
};
static_assert(sizeof(G1Args) == 80, "kernarg ABI drift: keep in sync with G1Args in __init__.py");

__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ i32x8 cat(u32x4 a, u32x4 b) {
    return i32x8{(int)a[0], (int)a[1], (int)a[2], (int)a[3], (int)b[0], (int)b[1], (int)b[2], (int)b[3]};
}
#define LDW(p) __builtin_nontemporal_load((const u32x4*)(p))

template <int KS>
__device__ __forceinline__ void gate_up_p32_body(const G1Args& a) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, q = lane >> 4, r = lane & 15;
    const int bi = blockIdx.x / NBLK_N, nb_n = blockIdx.x % NBLK_N;
    if (bi >= a.nblk || bi * BM >= a.nvalid[0]) return;
    const int e = a.seid[bi];
    const int id = a.sid[bi * BM + r];
    const int tok = id & 0xffffff, slot = (unsigned)id >> 24;
    const bool ok = tok < a.M;

    const uint8_t* arow = a.a1 + (size_t)(ok ? tok : 0) * DIM + q * 32;
    const float* asr = a.a1s + (size_t)(ok ? tok : 0) * KB1;
    const uint8_t* eb = a.w1 + (size_t)e * (2 * INTER) * DIM;
    const int s0 = nb_n * NS_W;
    // NS_W=2 divides 8 (128/16), so both strips share one 128x128 weight scale row.
    const float* wsg = a.w1s + ((size_t)e * (2 * INTER / 128) + (s0 >> 3)) * KB1;
    const float* wsu = wsg + (INTER / 128) * KB1;

    constexpr int KB_PER_W = KB1 / KS;
    const int kb0 = wave * KB_PER_W;
    const f32x4 zero = {0.f, 0.f, 0.f, 0.f};
    f32x4 g[NS_W], u[NS_W];
#pragma unroll
    for (int j = 0; j < NS_W; ++j) {
        g[j] = zero;
        u[j] = zero;
    }

    // Software-pipelined preload of kb = kb0.
    i32x8 av_cur = cat(*(const u32x4*)(arow + kb0 * 128), *(const u32x4*)(arow + kb0 * 128 + 16));
    i32x8 gv_cur[NS_W], uv_cur[NS_W];
#pragma unroll
    for (int j = 0; j < NS_W; ++j) {
        const uint8_t* wg = eb + (size_t)(s0 + j) * 16 * DIM + (2 * q) * 256 + r * 16 + kb0 * 2048;
        const uint8_t* wu = eb + (size_t)(NSTRIP_TOT + s0 + j) * 16 * DIM + (2 * q) * 256 + r * 16 + kb0 * 2048;
        gv_cur[j] = cat(LDW(wg), LDW(wg + 256));
        uv_cur[j] = cat(LDW(wu), LDW(wu + 256));
    }

#pragma unroll 2
    for (int k = 0; k < KB_PER_W; ++k) {
        const int kb = kb0 + k;
        const float as = asr[kb];
        const float sg = wsg[kb] * as, su = wsu[kb] * as;

        i32x8 av_nxt;
        i32x8 gv_nxt[NS_W], uv_nxt[NS_W];
        if (k + 1 < KB_PER_W) {
            const int kbn = kb + 1;
            av_nxt = cat(*(const u32x4*)(arow + kbn * 128), *(const u32x4*)(arow + kbn * 128 + 16));
#pragma unroll
            for (int j = 0; j < NS_W; ++j) {
                const uint8_t* wg = eb + (size_t)(s0 + j) * 16 * DIM + (2 * q) * 256 + r * 16 + kbn * 2048;
                const uint8_t* wu = eb + (size_t)(NSTRIP_TOT + s0 + j) * 16 * DIM + (2 * q) * 256 + r * 16 + kbn * 2048;
                gv_nxt[j] = cat(LDW(wg), LDW(wg + 256));
                uv_nxt[j] = cat(LDW(wu), LDW(wu + 256));
            }
        }
#pragma unroll
        for (int j = 0; j < NS_W; ++j) {
            g[j] += __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(gv_cur[j], av_cur, zero, 0, 0, 0, 127, 0, 127) * sg;
            u[j] += __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(uv_cur[j], av_cur, zero, 0, 0, 0, 127, 0, 127) * su;
        }
        if (k + 1 < KB_PER_W) {
            av_cur = av_nxt;
#pragma unroll
            for (int j = 0; j < NS_W; ++j) {
                gv_cur[j] = gv_nxt[j];
                uv_cur[j] = uv_nxt[j];
            }
        }
    }

    __shared__ float smem[KS][64][NS_W * 8];
    if (wave > 0) {
#pragma unroll
        for (int j = 0; j < NS_W; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                smem[wave][lane][j * 8 + i] = g[j][i];
                smem[wave][lane][j * 8 + 4 + i] = u[j][i];
            }
        }
    }
    __syncthreads();
    if (wave != 0 || !ok) return;
#pragma unroll
    for (int w = 1; w < KS; ++w) {
#pragma unroll
        for (int j = 0; j < NS_W; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                g[j][i] += smem[w][lane][j * 8 + i];
                u[j][i] += smem[w][lane][j * 8 + 4 + i];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NS_W; ++j) {
        uint16_t h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float gc = fminf(g[j][i], a.limit);
            const float uc = fminf(fmaxf(u[j][i], -a.limit), a.limit);
            const float sig = 1.f / (1.f + __expf(-gc));
            h[i] = f2bf(gc * sig * uc);
        }
        *(u32x2*)(a.out + ((size_t)tok * a.topk + slot) * INTER + (s0 + j) * 16 + q * 4) =
            u32x2{(unsigned)h[0] | ((unsigned)h[1] << 16), (unsigned)h[2] | ((unsigned)h[3] << 16)};
    }
}

extern "C" __global__ void __launch_bounds__(128) gate_up_p32_ks2(G1Args a) { gate_up_p32_body<2>(a); }
extern "C" __global__ void __launch_bounds__(256) gate_up_p32_ks4(G1Args a) { gate_up_p32_body<4>(a); }
