// down_prefill.hip -- gfx950 FP8 block-scale MoE down GEMM for prefill batches (hidden 4096, per-rank intermediate 512 or 256).
// Built by sglang/kernels/ops/moe/down_prefill_gfx950/__init__.py with hipcc at first use. See that file for the contract.
//   down_gemm: every wave works alone on one block of 64 sorted rows of one expert and a quarter of the output columns.
//     The 64 activation rows (4 row groups x 4 K-blocks) and their scales stay in registers. Per 64 output columns the
//     weights are loaded as 4 permuted 16xINTER tiles (aiter's shuffled layout) so that a lane ends up with 16 consecutive
//     columns of one token; FP8 MFMA 16x16x128 per 128-K block, scaled by (w2 tile scale * activation group scale *
//     routed weight); 32 contiguous bytes per lane go to scratch C[sorted position][n]. Every element is written once:
//     no atomics, no LDS, no barriers. The wave also records pos[token*topk + slot] = sorted position; the caller
//     presets pos to -1, so a slot aiter's sort skipped (expert id -1) stays -1.
//   down_reduce: block = token; out[t][n] = sum of the token's routed scratch rows (zeros for a token with none).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

struct __attribute__((packed)) Args {
    const uint8_t* a2; const float* a2s; const uint8_t* w2; const float* w2s;
    const int32_t* sid; const float* swt; const int32_t* seid; const int32_t* nvalid;
    uint16_t* C; int32_t* pos; uint16_t* out;
    int32_t M, topk, nblk, pad;
};
static_assert(sizeof(Args) == 104, "kernarg ABI drift: keep in sync with Args in __init__.py");
static constexpr int DIM = 4096, BM = 64, NG = BM / 16;
static constexpr int NS = 4, NT4 = DIM / 64 / NS;

__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}

template <int INTER>
__device__ __forceinline__ void down_gemm_body(const Args& a) {
    constexpr int KB = INTER / 128;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, q = lane >> 4, r = lane & 15;
    const int bi = (blockIdx.x / NS) * 4 + wave, s = blockIdx.x % NS;
    if (bi >= a.nblk || bi * BM >= a.nvalid[0]) return;
    const int e = a.seid[bi];
    i32x8 av[NG][KB]; float sc[NG][KB]; int rowi[NG];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int i = bi * BM + g * 16 + r;
        const int id = a.sid[i];
        const int tok = id & 0xffffff, slot = (unsigned)id >> 24;   // aiter's sorted id; padding carries token >= M
        const bool ok = tok < a.M;
        const int row = ok ? tok * a.topk + slot : 0;
        const float wt = ok ? a.swt[i] : 0.f;
        rowi[g] = ok ? i : -1;
        if (ok && s == 0 && q == 0) a.pos[row] = i;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            const u32x4* p = (const u32x4*)(a.a2 + (size_t)row * INTER + kb * 128 + q * 32);
            const u32x4 a0 = p[0], a1 = p[1];
            av[g][kb] = i32x8{(int)a0[0], (int)a0[1], (int)a0[2], (int)a0[3], (int)a1[0], (int)a1[1], (int)a1[2], (int)a1[3]};
            sc[g][kb] = a.a2s[(size_t)row * KB + kb] * wt;
        }
    }
    const uint8_t* ebase = a.w2 + (size_t)e * DIM * INTER;
    const float* wsb = a.w2s + (size_t)e * (DIM / 128) * KB;
    const f32x4 zero = {0.f, 0.f, 0.f, 0.f};
    for (int n4 = s * NT4; n4 < (s + 1) * NT4; ++n4) {
        unsigned o[NG][8];
        float wsc[KB];
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) wsc[kb] = wsb[(n4 >> 1) * KB + kb];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            // MFMA row m = r maps to output column n4*64 + 16*(r/4) + 4*u + r%4: lane (q, token) then holds columns 16q + 4u + i
            const uint8_t* wb = ebase + (size_t)(n4 * 4 + (r >> 2)) * 16 * INTER;
            const int wr = 4 * u + (r & 3);
            i32x8 wv[KB];
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                const uint8_t* cb = wb + (kb * 2 + (q >> 1)) * 1024;
                const u32x4 l0 = *(const u32x4*)(cb + (((q & 1) * 2) * 16 + wr) * 16);
                const u32x4 h0 = *(const u32x4*)(cb + (((q & 1) * 2 + 1) * 16 + wr) * 16);
                wv[kb] = i32x8{(int)l0[0], (int)l0[1], (int)l0[2], (int)l0[3], (int)h0[0], (int)h0[1], (int)h0[2], (int)h0[3]};
            }
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                f32x4 acc = zero;
#pragma unroll
                for (int kb = 0; kb < KB; ++kb)   // format 0 = FP8 E4M3 for both operands, E8M0 scale 127 = x1
                    acc += __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(wv[kb], av[g][kb], zero, 0, 0, 0, 127, 0, 127) * (wsc[kb] * sc[g][kb]);
                o[g][2 * u] = (unsigned)f2bf(acc[0]) | ((unsigned)f2bf(acc[1]) << 16);
                o[g][2 * u + 1] = (unsigned)f2bf(acc[2]) | ((unsigned)f2bf(acc[3]) << 16);
            }
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (rowi[g] < 0) continue;
            u32x4* dst = (u32x4*)(a.C + (size_t)rowi[g] * DIM + n4 * 64 + q * 16);
            __builtin_nontemporal_store(u32x4{o[g][0], o[g][1], o[g][2], o[g][3]}, dst);
            __builtin_nontemporal_store(u32x4{o[g][4], o[g][5], o[g][6], o[g][7]}, dst + 1);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) down_gemm_i512(Args a) { down_gemm_body<512>(a); }
extern "C" __global__ void __launch_bounds__(256) down_gemm_i256(Args a) { down_gemm_body<256>(a); }

template <int SLOTS>
__device__ __forceinline__ void down_reduce_body(const Args& a) {
    const int tid = threadIdx.x, t = blockIdx.x;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    u32x4 v[SLOTS][2];
#pragma unroll
    for (int j = 0; j < SLOTS; ++j) {
        const int p = a.pos[t * SLOTS + j];   // -1: the slot routes to no expert and adds nothing
        const u32x4 z = {0u, 0u, 0u, 0u};
        v[j][0] = z; v[j][1] = z;
        if (p >= 0) {
            const u32x4* src = (const u32x4*)(a.C + (size_t)p * DIM + tid * 16);
            v[j][0] = src[0]; v[j][1] = src[1];
        }
    }
#pragma unroll
    for (int j = 0; j < SLOTS; ++j) {
        const unsigned w[8] = {v[j][0][0], v[j][0][1], v[j][0][2], v[j][0][3], v[j][1][0], v[j][1][1], v[j][1][2], v[j][1][3]};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[2 * i] += __uint_as_float((w[i] & 0xffffu) << 16);
            acc[2 * i + 1] += __uint_as_float(w[i] & 0xffff0000u);
        }
    }
    unsigned o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = (unsigned)f2bf(acc[2 * i]) | ((unsigned)f2bf(acc[2 * i + 1]) << 16);
    u32x4* dst = (u32x4*)(a.out + (size_t)t * DIM + tid * 16);
    dst[0] = u32x4{o[0], o[1], o[2], o[3]}; dst[1] = u32x4{o[4], o[5], o[6], o[7]};
}
extern "C" __global__ void __launch_bounds__(256) down_reduce_s9(Args a) { down_reduce_body<9>(a); }
