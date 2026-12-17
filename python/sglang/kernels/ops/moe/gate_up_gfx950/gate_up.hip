// gate_up.hip -- gfx950 FP8 block-scale MoE gate/up GEMM for decode-sized batches (hidden 4096, per-rank
// intermediate 512, SiLU with an optional clamp), on aiter's sorted routes.
//
// One 64-thread workgroup (a single wave) per (block of 16 sorted rows of one expert, strip of 16 gate columns plus the
// matching 16 up columns): no LDS, no barriers, no atomics. Per 128-wide K block the wave loads the 16 x 128 FP8
// weights of its gate strip and of its up strip (aiter's shuffle_weight((16, 16)) layout) and the 16 tokens'
// activations, runs two FP8 MFMA 16x16x128 and accumulates them scaled by (weight tile scale * activation group scale).
// Lane (q, r) ends with gate and up columns 16s + 4q + i (i = 0..3) of sorted row r and stores 4 bf16.
//
// The kernel is bound by the read of the experts' weights (one pass over 2 x 512 x 4096 bytes per expert block), so the
// weight loads are non-temporal. The K loop stays at an unroll of 4: fully unrolled it ran three times slower and
// wrote wrong results on ROCm 7.2.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

struct __attribute__((packed)) Args {
    const uint8_t* a1;      // [M, 4096] FP8 E4M3 activations
    const float* a1s;       // [M, 32] activation scale per 128 columns
    const uint8_t* w1;      // [E, 1024, 4096] FP8 E4M3, gate rows then up rows, aiter's shuffled layout
    const float* w1s;       // [E, 8, 32] weight scale per 128 x 128 tile
    const int32_t* sid;     // sorted ids: token | slot << 24; padding rows carry a token >= M
    const int32_t* seid;    // expert of each block of 16 sorted rows
    const int32_t* nvalid;  // [1] number of valid sorted rows
    uint16_t* out;          // [M * topk, 512] bf16: silu(gate) * up of (token, slot)
    int32_t M, topk, nblk;
    float limit;            // gate = min(gate, limit), up = clamp(up, -limit, limit); +inf for no clamp
};
static_assert(sizeof(Args) == 80, "kernarg ABI drift");
static constexpr int DIM = 4096, INTER = 512, BM = 16, KB = DIM / 128, NSTRIP = INTER / 16;

__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
__device__ __forceinline__ i32x8 cat(u32x4 a, u32x4 b) {
    return i32x8{(int)a[0], (int)a[1], (int)a[2], (int)a[3], (int)b[0], (int)b[1], (int)b[2], (int)b[3]};
}
#define LDW(p) __builtin_nontemporal_load((const u32x4*)(p))

// grid: nblk * NSTRIP workgroups of 64 threads
extern "C" __global__ void __launch_bounds__(64) gate_up_gemm(Args a) {
    const int lane = threadIdx.x, q = lane >> 4, r = lane & 15;
    const int bi = blockIdx.x / NSTRIP, s = blockIdx.x % NSTRIP;
    if (bi >= a.nblk || bi * BM >= a.nvalid[0]) return;
    const int e = a.seid[bi];
    const int id = a.sid[bi * BM + r];
    const int tok = id & 0xffffff, slot = (unsigned)id >> 24;
    const bool ok = tok < a.M;
    const uint8_t* arow = a.a1 + (size_t)(ok ? tok : 0) * DIM + q * 32;
    const float* asr = a.a1s + (size_t)(ok ? tok : 0) * KB;
    const uint8_t* eb = a.w1 + (size_t)e * (2 * INTER) * DIM;
    const uint8_t* wg = eb + (size_t)s * 16 * DIM + (2 * q) * 256 + r * 16;
    const uint8_t* wu = eb + (size_t)(NSTRIP + s) * 16 * DIM + (2 * q) * 256 + r * 16;
    const float* wsg = a.w1s + ((size_t)e * (2 * INTER / 128) + (s >> 3)) * KB;
    const float* wsu = wsg + (INTER / 128) * KB;
    const f32x4 zero = {0.f, 0.f, 0.f, 0.f};
    f32x4 g = zero, u = zero;
#pragma unroll 4
    for (int kb = 0; kb < KB; ++kb) {
        const i32x8 av = cat(*(const u32x4*)(arow + kb * 128), *(const u32x4*)(arow + kb * 128 + 16));
        const i32x8 gv = cat(LDW(wg + kb * 2048), LDW(wg + kb * 2048 + 256));
        const i32x8 uv = cat(LDW(wu + kb * 2048), LDW(wu + kb * 2048 + 256));
        const float as = asr[kb];
        // format 0 = FP8 E4M3 for both operands; E8M0 scale 127 = x1
        g += __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(gv, av, zero, 0, 0, 0, 127, 0, 127) * (wsg[kb] * as);
        u += __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(uv, av, zero, 0, 0, 0, 127, 0, 127) * (wsu[kb] * as);
    }
    if (!ok) return;
    uint16_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gc = fminf(g[i], a.limit), uc = fminf(fmaxf(u[i], -a.limit), a.limit);
        h[i] = f2bf(gc / (1.f + __expf(-gc)) * uc);
    }
    *(u32x2*)(a.out + ((size_t)tok * a.topk + slot) * INTER + s * 16 + q * 4) =
        u32x2{(unsigned)h[0] | ((unsigned)h[1] << 16), (unsigned)h[2] | ((unsigned)h[3] << 16)};
}
