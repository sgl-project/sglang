// gfx950 weight-streaming FP8 e4m3 split-K GEMM for small-M QKV projections (TP4 [4608, 8192] & TP8 [2304, 8192]):
//   P[SK, M, N] = split-K FP32 partials of X[M, K] @ W[N, K]^T (FP8 e4m3 inputs, K = 8192).
//
// Why this beats Triton small-M FP8 GEMMs:
//   - Non-power-of-two SK = 7 fills 252 / 256 CUs in a single wave (36 N-blocks x 7 = 252 CTAs), avoiding Triton's
//     SK = 4 (144 CTAs, 44% CUs idle) vs SK = 8 (288 CTAs, 2-wave straggler cliff).
//   - Exact MT = ceil(M / 16) row tiling avoids BM = 128 activation padding at M = 65..112.
//   - Coalesced 256 B row LDS-DMA (nt=1 for W, default L2 for X) with XOR bank-conflict-free swizzle feeds
//     CDNA4 v_mfma_scale_f32_16x16x128_f8f6f4 across 4 N-split consumer waves (zero epilogue LDS / barriers).
//
// Compiled with: hipcc --genco --offload-arch=gfx950 -O3
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

#define SG_SYNC() do { asm volatile("" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); } while (0)
#define SG_LGKM0() __builtin_amdgcn_s_waitcnt(0xC07F)

__device__ __forceinline__ void sg_vm_wait(int n) {
    switch (n) {
#define VW(N) case N: __builtin_amdgcn_s_waitcnt(((N)&15)|(((N)>>4)<<14)|(7<<4)|(15<<8)); break;
        VW(0) VW(1) VW(2) VW(3) VW(4) VW(5) VW(6) VW(7) VW(8) VW(9) VW(10) VW(11) VW(12) VW(13) VW(14) VW(15)
        VW(16) VW(17) VW(18) VW(19) VW(20) VW(21) VW(22) VW(23) VW(24) VW(25) VW(26) VW(27) VW(28) VW(29) VW(30)
#undef VW
        default: __builtin_amdgcn_s_waitcnt(0); break;
    }
}

template <int MT, int BN, int NB, int NPX, int NPW, int SK, int K, int XMAP>
__device__ __forceinline__ void fp8_stream_partials_body(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ P,
    int M, int N
) {
    constexpr int NCW = 4;               // 4 consumer waves split 4-way along N (zero epilogue LDS!)
    constexpr int KC = 256;              // 256 FP8 elements = 256 B/row
    constexpr int TOTAL_CHUNKS = K / KC; // 32 chunks for K = 8192
    constexpr int MP = 16 * MT;
    constexpr int NT = BN / 16;
    static_assert(NT % NCW == 0, "NT must be divisible by 4");
    constexpr int NTW = NT / NCW;
    constexpr int XB = MP * KC;
    constexpr int SB = XB + BN * KC;
    constexpr int LDSB = NB * SB;
    static_assert(LDSB <= 160 * 1024, "LDS limit");
    __shared__ __attribute__((aligned(16))) char lds[LDSB];

    int pn, pk;
    if constexpr (XMAP == 1) {
        const int g0 = gridDim.x;
        const int hw = blockIdx.x + g0 * blockIdx.y;
        const int tot = g0 * SK;
        const int xcd = hw & 7;
        const int idx_in_xcd = hw >> 3;
        const int base_x = tot >> 3, rem_x = tot & 7;
        const int lin = xcd * base_x + (xcd < rem_x ? xcd : rem_x) + idx_in_xcd;
        pk = lin / g0;
        pn = lin - pk * g0;
    } else {
        pn = blockIdx.x;
        pk = blockIdx.y;
    }

    const int base_c = TOTAL_CHUNKS / SK, rem_c = TOTAL_CHUNKS % SK;
    const int c_start = pk * base_c + (pk < rem_c ? pk : rem_c);
    const int c_cnt = base_c + (pk < rem_c ? 1 : 0);

    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int n0 = pn * BN;
    const int mrows = M < MP ? M : MP;

    if (wave >= NCW) {
        const bool isx = wave < NCW + NPX;
        const int pw = isx ? (wave - NCW) : (wave - NCW - NPX);
        const int np = isx ? NPX : NPW;
        const int rows = isx ? mrows : BN;
        const int ni = (isx ? MP : BN) / 4;
        constexpr int PERX = (MP / 4 + NPX - 1) / NPX;
        constexpr int PERW = (BN / 4 + NPW - 1) / NPW;
        constexpr int PER = PERX > PERW ? PERX : PERW;
        const char* base = isx ? (const char*)X : (const char*)(W + (size_t)n0 * K);
        const int soff = isx ? 0 : XB;
        int mine = 0;
        uint32_t goff[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            int i = pw + j * np;
            int row = 4 * i + (lane >> 4);
            int slot = (lane & 15) ^ (row & 15);
            int grow = row < rows ? row : rows - 1;
            goff[j] = (uint32_t)(grow * K + slot * 16);
            mine += (i < ni && 4 * i < rows) ? 1 : 0;
        }
        auto issue = [&](int c_idx) {
            char* dst = lds + (c_idx % NB) * SB + soff;
            const char* src = base + (size_t)(c_start + c_idx) * KC;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                int i = pw + j * np;
                if (i < ni && 4 * i < rows) {
                    if (isx)
                        __builtin_amdgcn_global_load_lds(
                            (__attribute__((address_space(1))) void*)(src + goff[j]),
                            (__attribute__((address_space(3))) void*)(dst + i * 1024), 16, 0, 0);
                    else
                        __builtin_amdgcn_global_load_lds(
                            (__attribute__((address_space(1))) void*)(src + goff[j]),
                            (__attribute__((address_space(3))) void*)(dst + i * 1024), 16, 0, 2);
                }
            }
        };
#pragma unroll
        for (int c = 0; c < NB - 1; ++c) if (c < c_cnt) issue(c);
        for (int c = 0; c < c_cnt; ++c) {
            int after = (c_cnt - 1 - c) < (NB - 2) ? (c_cnt - 1 - c) : (NB - 2);
            sg_vm_wait(after * mine);
            SG_SYNC();
            if (c + NB - 1 < c_cnt) issue(c + NB - 1);
        }
    } else {
        const int ng = wave;
        const int r = lane & 15, g = lane >> 4;
        const int s0a = ((g * 2 + 0) ^ r) * 16, s1a = ((g * 2 + 1) ^ r) * 16;
        const int s0b = ((8 + g * 2 + 0) ^ r) * 16, s1b = ((8 + g * 2 + 1) ^ r) * 16;
        f32x4 acc[MT][NTW];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int t = 0; t < NTW; ++t) acc[mt][t] = f32x4{0.f, 0.f, 0.f, 0.f};

        for (int c = 0; c < c_cnt; ++c) {
            SG_LGKM0();
            SG_SYNC();
            const char* st = lds + (c % NB) * SB;
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int sa = (kh == 0) ? s0a : s0b;
                int sb = (kh == 0) ? s1a : s1b;
                i32x8 xf[MT], wf[NTW];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const char* rowp = st + (mt * 16 + r) * KC;
                    u32x4 v0 = *(const u32x4*)(rowp + sa);
                    u32x4 v1 = *(const u32x4*)(rowp + sb);
                    xf[mt] = i32x8{(int)v0[0],(int)v0[1],(int)v0[2],(int)v0[3],(int)v1[0],(int)v1[1],(int)v1[2],(int)v1[3]};
                }
#pragma unroll
                for (int t = 0; t < NTW; ++t) {
                    const char* rowp = st + XB + ((ng * NTW + t) * 16 + r) * KC;
                    u32x4 v0 = *(const u32x4*)(rowp + sa);
                    u32x4 v1 = *(const u32x4*)(rowp + sb);
                    wf[t] = i32x8{(int)v0[0],(int)v0[1],(int)v0[2],(int)v0[3],(int)v1[0],(int)v1[1],(int)v1[2],(int)v1[3]};
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int t = 0; t < NTW; ++t)
                        acc[mt][t] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                            xf[mt], wf[t], acc[mt][t], 0, 0, 0, 127, 0, 127);
            }
        }
        float* pbase = P + (size_t)pk * M * N;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = mt * 16 + g * 4 + i;
                if (row < M) {
                    float* prow = pbase + (size_t)row * N + n0 + ng * (NTW * 16) + r;
#pragma unroll
                    for (int t = 0; t < NTW; ++t) prow[t * 16] = acc[mt][t][i];
                }
            }
    }
}

#define INST(MT, BN, NB, NPX, NPW, SK, XM) \
extern "C" __global__ void __launch_bounds__((4+NPX+NPW)*64) \
muse_fp8_sg_m##MT##_n##BN##_sk##SK(const uint8_t* X, const uint8_t* W, float* P, int M, int N) { \
    fp8_stream_partials_body<MT, BN, NB, NPX, NPW, SK, 8192, XM>(X, W, P, M, N); \
}

// TP4 QKV [4608, 8192] (BN=128 -> 36 x SK=7 = 252 CTAs) for M = 17..128 (MT = 2..8)
INST(2, 128, 3, 2, 4, 7, 0)
INST(3, 128, 3, 2, 4, 7, 0)
INST(4, 128, 3, 2, 4, 7, 0)
INST(5, 128, 3, 2, 4, 7, 0)
INST(6, 128, 2, 2, 4, 7, 0)
INST(7, 128, 2, 2, 4, 7, 0)
INST(8, 128, 2, 2, 4, 7, 0)

// TP8 QKV [2304, 8192] (BN=64 -> 36 x SK=7 = 252 CTAs) for M = 17..128 (MT = 2..8)
INST(2, 64,  4, 2, 4, 7, 1)
INST(3, 64,  4, 2, 4, 7, 1)
INST(4, 64,  4, 2, 4, 7, 1)
INST(5, 64,  4, 2, 4, 7, 1)
INST(6, 64,  3, 2, 4, 7, 1)
INST(7, 64,  3, 2, 4, 7, 1)
INST(8, 64,  3, 2, 4, 7, 1)
