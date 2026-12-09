// Dedicated gfx950 (CDNA4) HIP kernel for Muse Spark cross-layer FFN boundary:
//   post_feedforward_layernorm (input-scale RMSNorm, H=8192)
// + post_feedforward_residual_gate (channel-wise alpha * stream + beta * normed_branch, FP32)
// + next layer pre_attn_norm / final norm (RMSNorm with weight, H=8192)
// + optional per-row OCP FP8 e4m3fn quantization (448 max) for next layer QKV GEMM.
//
// Key gfx950 optimizations:
// - Zero-wait 6-instruction hardware DPP 64-lane warp reductions (no ds_bpermute)
// - Vectorized float4 LDS warp-aggregate reduction (2-4 ds_read_b128, single barrier per reduction)
// - Hardware v_cvt_pk_bf16_f32 and __builtin_amdgcn_cvt_pk_fp8_f32 with [-448, 448] clamp
// - Overlap stream/alpha/beta loads with post-norm reduction and pre_weight loads with pre-norm reduction
//
// Supports BRANCH_SPLITS=1 (BF16 [M, 8192]) and BRANCH_SPLITS=2 (FP32 [2, M, 8192] split-K partials).
// Compiled with: hipcc --genco --offload-arch=gfx950 -O3 -ffp-contract=off
#include <hip/hip_runtime.h>
#include <cstdint>

static constexpr int HID = 8192;
static constexpr float INV_HID = 1.0f / static_cast<float>(HID);  // exact (2^-13)
static constexpr float FP8_MAX = 448.0f;

struct FfnBoundaryArgs {
    const void* branch;        // [M, 8192] bf16 (SPLITS==1) or [2, M, 8192] fp32 (SPLITS==2)
    const float* stream;       // [M, 8192] fp32
    uint4* output;             // [M, 8192] bf16
    float* new_stream_out;     // [M, 8192] fp32
    uint2* out_fp8;            // [M, 8192] fp8 e4m3fn (unused when !HAS_FP8)
    float* out_scale;          // [M] fp32 (unused when !HAS_FP8)
    const uint4* post_weight;  // [8192] bf16
    const uint4* pre_weight;   // [8192] bf16
    const float* alpha;        // [8192] fp32
    const float* beta;         // [8192] fp32
    float post_norm_eps;
    float pre_norm_eps;
    int32_t num_rows;
    int32_t _pad;
};
static_assert(sizeof(FfnBoundaryArgs) == 96, "FfnBoundaryArgs is mirrored by a ctypes struct");

__device__ __forceinline__ float bf2f(uint32_t b16) {
    return __uint_as_float(b16 << 16);
}

__device__ __forceinline__ uint32_t pk_bf16(float a, float b) {
    uint32_t r;
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    out[0] = bf2f(v.x & 0xffffu);
    out[1] = bf2f(v.x >> 16);
    out[2] = bf2f(v.y & 0xffffu);
    out[3] = bf2f(v.y >> 16);
    out[4] = bf2f(v.z & 0xffffu);
    out[5] = bf2f(v.z >> 16);
    out[6] = bf2f(v.w & 0xffffu);
    out[7] = bf2f(v.w >> 16);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float v[8]) {
    return make_uint4(
        pk_bf16(v[0], v[1]),
        pk_bf16(v[2], v[3]),
        pk_bf16(v[4], v[5]),
        pk_bf16(v[6], v[7])
    );
}

__device__ __forceinline__ void round_bf16x8_inplace(float v[8]) {
    uint4 pk = pack_bf16x8(v);
    unpack_bf16x8(pk, v);
}

__device__ __forceinline__ uint2 pack_fp8x8(const float v[8], float inv_scale) {
    float q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        q[k] = fminf(fmaxf(v[k] * inv_scale, -FP8_MAX), FP8_MAX);
    }
    uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(q[0], q[1], 0u, false);
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(q[2], q[3], p0, true);
    uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(q[4], q[5], 0u, false);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(q[6], q[7], p1, true);
    return make_uint2(p0, p1);
}

// 6-step DPP wave64 sum reduction using native LLVM intrinsic (compiler tracks gfx950 DPP hazards); result in lane 63.
__device__ __forceinline__ float dpp_warp_sum64(float v) {
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x111, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x112, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x114, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x118, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x142, 0xa, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x143, 0xc, 0xf, true));
    return v;
}

// 6-step DPP wave64 max reduction (for non-negative values); result in lane 63.
__device__ __forceinline__ float dpp_warp_max64(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x111, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x112, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x114, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x118, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x142, 0xa, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x143, 0xc, 0xf, true)));
    return v;
}

template <int NUM_WARPS>
__device__ __forceinline__ void block_sum_store(float v, float* smem_slot) {
    v = dpp_warp_sum64(v);
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    if (lid == 63) smem_slot[wid] = v;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_sum_finish(const float* smem_slot) {
    const float4* s4 = reinterpret_cast<const float4*>(smem_slot);
    float4 a = s4[0];
    float s = (a.x + a.y) + (a.z + a.w);
    if constexpr (NUM_WARPS >= 8) {
        float4 b = s4[1];
        s += (b.x + b.y) + (b.z + b.w);
    }
    if constexpr (NUM_WARPS >= 16) {
        float4 c = s4[2];
        float4 d = s4[3];
        s += ((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w));
    }
    return s;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_max(float v, float* smem_slot) {
    v = dpp_warp_max64(v);
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    if (lid == 63) smem_slot[wid] = v;
    __syncthreads();
    const float4* s4 = reinterpret_cast<const float4*>(smem_slot);
    float4 a = s4[0];
    float m = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
    if constexpr (NUM_WARPS >= 8) {
        float4 b = s4[1];
        m = fmaxf(m, fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
    }
    if constexpr (NUM_WARPS >= 16) {
        float4 c = s4[2];
        float4 d = s4[3];
        m = fmaxf(m, fmaxf(fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)),
                           fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w))));
    }
    return m;
}

template <int BLOCK, int PRE_NORM_BF16, int HAS_FP8, int BRANCH_SPLITS>
__device__ __forceinline__ void ffn_boundary_impl(const FfnBoundaryArgs a) {
    static constexpr int NUM_WARPS = BLOCK / 64;
    static constexpr int VEC_PER_ROW = HID / 8;  // 1024 uint4 / float4x2 chunks
    static constexpr int ITERS = VEC_PER_ROW / BLOCK;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t row_off_vec = static_cast<size_t>(row) * VEC_PER_ROW;
    const size_t row_off_f4 = static_cast<size_t>(row) * (HID / 4);

    // 16-byte aligned disjoint LDS slots (192 bytes total) -> zero WAR hazards between barriers.
    __shared__ __align__(16) float smem[48];

    const float4* stream_row = reinterpret_cast<const float4*>(a.stream) + row_off_f4;
    const float4* alpha_f4 = reinterpret_cast<const float4*>(a.alpha);
    const float4* beta_f4 = reinterpret_cast<const float4*>(a.beta);
    float4* new_stream_row = reinterpret_cast<float4*>(a.new_stream_out) + row_off_f4;

    // Issue stream/alpha/beta loads early when ITERS==1 (BLOCK==1024) to overlap with branch load + post-norm barrier.
    float4 pf_st0, pf_st1, pf_al0, pf_al1, pf_bt0, pf_bt1;
    uint4 pf_prew;

    uint4 post_pk[ITERS];
    float post_sum_sq = 0.0f;

    // Stage 1: Load branch (+ sum split-K partials if BRANCH_SPLITS==2) and post_weight.
    if constexpr (BRANCH_SPLITS == 1) {
        const uint4* branch_row = reinterpret_cast<const uint4*>(a.branch) + row_off_vec;
        uint4 b_raw[ITERS], pw_raw[ITERS];
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int vidx = tid + it * BLOCK;
            b_raw[it] = branch_row[vidx];
            pw_raw[it] = a.post_weight[vidx];
        }
        if constexpr (ITERS == 1) {
            const int f4_idx = tid * 2;
            pf_st0 = stream_row[f4_idx];
            pf_st1 = stream_row[f4_idx + 1];
            pf_al0 = alpha_f4[f4_idx];
            pf_al1 = alpha_f4[f4_idx + 1];
            pf_bt0 = beta_f4[f4_idx];
            pf_bt1 = beta_f4[f4_idx + 1];
        }
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            float b[8], pw[8], pi[8];
            unpack_bf16x8(b_raw[it], b);
            unpack_bf16x8(pw_raw[it], pw);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                pi[k] = b[k] * pw[k];
            }
            uint4 pk = pack_bf16x8(pi);
            post_pk[it] = pk;
            unpack_bf16x8(pk, pi);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                post_sum_sq += pi[k] * pi[k];
            }
        }
    } else {
        const size_t split_stride_f4 = static_cast<size_t>(a.num_rows) * (HID / 4);
        const float4* s0_row = reinterpret_cast<const float4*>(a.branch) + row_off_f4;
        const float4* s1_row = s0_row + split_stride_f4;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int vidx = tid + it * BLOCK;
            const int f4_idx = vidx * 2;
            float4 p0a = s0_row[f4_idx];
            float4 p0b = s0_row[f4_idx + 1];
            float4 p1a = s1_row[f4_idx];
            float4 p1b = s1_row[f4_idx + 1];
            float b[8] = {
                p0a.x + p1a.x, p0a.y + p1a.y, p0a.z + p1a.z, p0a.w + p1a.w,
                p0b.x + p1b.x, p0b.y + p1b.y, p0b.z + p1b.z, p0b.w + p1b.w,
            };
            round_bf16x8_inplace(b);
            float pw[8], pi[8];
            unpack_bf16x8(a.post_weight[vidx], pw);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                pi[k] = b[k] * pw[k];
            }
            uint4 pk = pack_bf16x8(pi);
            post_pk[it] = pk;
            unpack_bf16x8(pk, pi);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                post_sum_sq += pi[k] * pi[k];
            }
        }
        if constexpr (ITERS == 1) {
            const int f4_idx = tid * 2;
            pf_st0 = stream_row[f4_idx];
            pf_st1 = stream_row[f4_idx + 1];
            pf_al0 = alpha_f4[f4_idx];
            pf_al1 = alpha_f4[f4_idx + 1];
            pf_bt0 = beta_f4[f4_idx];
            pf_bt1 = beta_f4[f4_idx + 1];
        }
    }

    block_sum_store<NUM_WARPS>(post_sum_sq, smem);
    __syncthreads();
    const float total_post_sq = block_sum_finish<NUM_WARPS>(smem);
    const float post_rstd = 1.0f / __builtin_amdgcn_sqrtf(total_post_sq * INV_HID + a.post_norm_eps);

    // Stage 2: Normalize branch (bf16 round-trip), gated residual add, store new_stream, accumulate pre_sum_sq.
    float reg[ITERS][8];
    float pre_sum_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int vidx = tid + it * BLOCK;
        const int f4_idx = vidx * 2;
        float4 st0, st1, al0, al1, bt0, bt1;
        if constexpr (ITERS == 1) {
            st0 = pf_st0; st1 = pf_st1;
            al0 = pf_al0; al1 = pf_al1;
            bt0 = pf_bt0; bt1 = pf_bt1;
        } else {
            st0 = stream_row[f4_idx];
            st1 = stream_row[f4_idx + 1];
            al0 = alpha_f4[f4_idx];
            al1 = alpha_f4[f4_idx + 1];
            bt0 = beta_f4[f4_idx];
            bt1 = beta_f4[f4_idx + 1];
        }

        const float st[8] = {st0.x, st0.y, st0.z, st0.w, st1.x, st1.y, st1.z, st1.w};
        const float al[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
        const float bt[8] = {bt0.x, bt0.y, bt0.z, bt0.w, bt1.x, bt1.y, bt1.z, bt1.w};

        float pi[8], nb[8];
        unpack_bf16x8(post_pk[it], pi);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            nb[k] = pi[k] * post_rstd;
        }
        round_bf16x8_inplace(nb);

        float ns[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ns[k] = al[k] * st[k] + bt[k] * nb[k];
        }
        new_stream_row[f4_idx]     = make_float4(ns[0], ns[1], ns[2], ns[3]);
        new_stream_row[f4_idx + 1] = make_float4(ns[4], ns[5], ns[6], ns[7]);

        if constexpr (PRE_NORM_BF16) {
            round_bf16x8_inplace(ns);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            reg[it][k] = ns[k];
            pre_sum_sq += ns[k] * ns[k];
        }
    }

    // Prefetch pre_weight before pre-norm reduction barrier when ITERS == 1.
    if constexpr (ITERS == 1) {
        pf_prew = a.pre_weight[tid];
    }

    block_sum_store<NUM_WARPS>(pre_sum_sq, smem + 16);
    __syncthreads();
    const float total_pre_sq = block_sum_finish<NUM_WARPS>(smem + 16);
    const float pre_rstd = 1.0f / __builtin_amdgcn_sqrtf(total_pre_sq * INV_HID + a.pre_norm_eps);

    uint4* out_row = a.output + row_off_vec;

    if constexpr (!HAS_FP8) {
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int vidx = tid + it * BLOCK;
            float prew[8];
            unpack_bf16x8((ITERS == 1) ? pf_prew : a.pre_weight[vidx], prew);
            float normed[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                normed[k] = (reg[it][k] * pre_rstd) * prew[k];
            }
            out_row[vidx] = pack_bf16x8(normed);
        }
    } else {
        float local_amax = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int vidx = tid + it * BLOCK;
            float prew[8];
            unpack_bf16x8((ITERS == 1) ? pf_prew : a.pre_weight[vidx], prew);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                reg[it][k] = (reg[it][k] * pre_rstd) * prew[k];
            }
            if constexpr (PRE_NORM_BF16) {
                round_bf16x8_inplace(reg[it]);
            }
            out_row[vidx] = pack_bf16x8(reg[it]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                local_amax = fmaxf(local_amax, fabsf(reg[it][k]));
            }
        }

        const float row_amax = block_max<NUM_WARPS>(local_amax, smem + 32);
        const float clamped_amax = fmaxf(row_amax, 1e-20f);
        const float scale = clamped_amax / FP8_MAX;
        const float inv_scale = 1.0f / scale;
        if (tid == 0) {
            a.out_scale[row] = scale;
        }
        uint2* fp8_row = a.out_fp8 + row_off_vec;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int vidx = tid + it * BLOCK;
            fp8_row[vidx] = pack_fp8x8(reg[it], inv_scale);
        }
    }
}

#define DEFINE_FFN_BOUNDARY(BLK, PBF16, FP8, SPL)                                                  \
    extern "C" __global__ __launch_bounds__(BLK) void                                              \
    muse_ffn_boundary_b##BLK##_p##PBF16##_f##FP8##_s##SPL(FfnBoundaryArgs a) {                     \
        ffn_boundary_impl<BLK, PBF16, FP8, SPL>(a);                                                \
    }

// Block 1024
DEFINE_FFN_BOUNDARY(1024, 0, 0, 1)
DEFINE_FFN_BOUNDARY(1024, 0, 1, 1)
DEFINE_FFN_BOUNDARY(1024, 1, 0, 1)
DEFINE_FFN_BOUNDARY(1024, 0, 0, 2)
DEFINE_FFN_BOUNDARY(1024, 0, 1, 2)
DEFINE_FFN_BOUNDARY(1024, 1, 0, 2)

// Block 512
DEFINE_FFN_BOUNDARY(512, 0, 0, 1)
DEFINE_FFN_BOUNDARY(512, 0, 1, 1)
DEFINE_FFN_BOUNDARY(512, 1, 0, 1)
DEFINE_FFN_BOUNDARY(512, 0, 0, 2)
DEFINE_FFN_BOUNDARY(512, 0, 1, 2)
DEFINE_FFN_BOUNDARY(512, 1, 0, 2)

