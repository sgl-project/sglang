// Coalesced single-pass online-softmax segmented reduce for Muse Spark full-layer
// target-verify attention on MI355X (gfx950 / CDNA4).
//
// 2D-parallel architecture:
//   - 16 threads per head along head_dim=64 (float4 = 16 B/thread, 100% coalesced 256 B/head)
//   - S_PAR in {1, 2, 4, 16, 32} parallel segment-lanes per head:
//       * S_PAR == 1:  4 heads/wave64, zero LDS, zero __syncthreads (small cnt / large bs)
//       * S_PAR == 2:  2 heads/wave64, 2 segment-lanes merged via 1 __shfl_xor(16) (zero LDS)
//       * S_PAR == 4:  1 head/wave64,  4 segment-lanes merged via 2 __shfl_xor(32,16) (zero LDS)
//       * S_PAR >= 16: (S_PAR/4) waves/head, in-wave register merge + tiny LDS wave merge
//   - H_PER_CTA contiguous heads per CTA so MAXIMUM / DENOM coalesce into shared cache lines
//   - Request-local grid order (h_blk, t, req) keeps all heads/tokens of a request on one XCD
//   - Exact epilogue: BF16 RNE round-trip (v_cvt_pk_bf16_f32), weightless per-head RMSNorm
//     via 16-lane sub-wave shuffle, optional sigmoid(o_gate) supporting flat 2D & grouped 3D.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

static constexpr float LOG2E = 1.44269504088896340736f;

struct SegReduceArgs {
    const float*   __restrict__ partial;    // [segs+1, 8, H, 64]
    const float*   __restrict__ maximum;    // [segs+1, 8, H]
    const float*   __restrict__ denom;      // [segs+1, 8, H]
    const int32_t* __restrict__ seg_start;  // [num_seqs]
    const int32_t* __restrict__ seg_count;  // [num_seqs]
    const float*   __restrict__ v_scale;    // [1] or nullptr
    const __bf16*  __restrict__ gate;       // [T, ...] BF16 or nullptr
    __bf16*        __restrict__ out;        // [T, ...] BF16
    int64_t        y_stride_t;
    int64_t        y_stride_h;
    int64_t        g_stride_0;
    int64_t        g_stride_1;
    int32_t        num_seqs;
    int32_t        heads;
    int32_t        heads_per_group;
    float          eps;
};

static_assert(sizeof(SegReduceArgs) == 112, "SegReduceArgs size mismatch");

__device__ __forceinline__ float hw_exp2(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float exact_rsqrt(float x) {
    float y;
    asm("v_rsq_f32 %0, %1" : "=v"(y) : "v"(x));
    return y * fmaf(-0.5f * x, y * y, 1.5f);
}

__device__ __forceinline__ float exact_rcp(float x) {
    float y;
    asm("v_rcp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y * fmaf(-x, y, 2.0f);
}

__device__ __forceinline__ uint32_t cvt_pk_bf16_f32_rne(float a, float b) {
    uint32_t res;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(res) : "v"(a), "v"(b));
    return res;
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t pk) {
    return __uint_as_float(pk << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t pk) {
    return __uint_as_float(pk & 0xFFFF0000u);
}

__device__ __forceinline__ float fast_sigmoid(float g) {
    if (g < -88.0f) return 0.0f;
    return exact_rcp(1.0f + hw_exp2(-g * LOG2E));
}

__device__ __forceinline__ void online_update(
    float& m_run, float& l_run,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float m, float l, float p0, float p1, float p2, float p3
) {
    if (l > 0.0f) {
        if (l_run == 0.0f) {
            m_run = m;
            l_run = l;
            acc0 = p0;
            acc1 = p1;
            acc2 = p2;
            acc3 = p3;
        } else {
            float new_m = fmaxf(m_run, m);
            float alpha = hw_exp2(m_run - new_m);
            float beta  = hw_exp2(m - new_m);
            l_run = fmaf(l_run, alpha, l * beta);
            acc0  = fmaf(acc0, alpha, p0 * beta);
            acc1  = fmaf(acc1, alpha, p1 * beta);
            acc2  = fmaf(acc2, alpha, p2 * beta);
            acc3  = fmaf(acc3, alpha, p3 * beta);
            m_run = new_m;
        }
    }
}

__device__ __forceinline__ void online_merge_shfl(
    float& m_run, float& l_run,
    float& acc0, float& acc1, float& acc2, float& acc3,
    int xor_mask, int width
) {
    float om = __shfl_xor(m_run, xor_mask, width);
    float ol = __shfl_xor(l_run, xor_mask, width);
    float o0 = __shfl_xor(acc0,  xor_mask, width);
    float o1 = __shfl_xor(acc1,  xor_mask, width);
    float o2 = __shfl_xor(acc2,  xor_mask, width);
    float o3 = __shfl_xor(acc3,  xor_mask, width);
    online_update(m_run, l_run, acc0, acc1, acc2, acc3, om, ol, o0, o1, o2, o3);
}

template <int NORM, int HAS_GATE>
__device__ __forceinline__ void epilogue_store(
    const SegReduceArgs& args,
    int tok_id, int h, int d4,
    float l_run, float acc0, float acc1, float acc2, float acc3
) {
    float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    if (args.v_scale != nullptr) {
        inv *= args.v_scale[0];
    }

    float x0 = acc0 * inv;
    float x1 = acc1 * inv;
    float x2 = acc2 * inv;
    float x3 = acc3 * inv;

    if constexpr (NORM) {
        uint32_t pk01 = cvt_pk_bf16_f32_rne(x0, x1);
        uint32_t pk23 = cvt_pk_bf16_f32_rne(x2, x3);
        x0 = bf16_lo_to_f32(pk01);
        x1 = bf16_hi_to_f32(pk01);
        x2 = bf16_lo_to_f32(pk23);
        x3 = bf16_hi_to_f32(pk23);

        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss += __shfl_xor(ss, 8, 16);
        ss += __shfl_xor(ss, 4, 16);
        ss += __shfl_xor(ss, 2, 16);
        ss += __shfl_xor(ss, 1, 16);
        float rstd = exact_rsqrt(ss * (1.0f / 64.0f) + args.eps);
        x0 *= rstd;
        x1 *= rstd;
        x2 *= rstd;
        x3 *= rstd;

        if constexpr (HAS_GATE) {
            const int grp = h / args.heads_per_group;
            const int hig = h - grp * args.heads_per_group;
            const int64_t g_off = (int64_t)tok_id * args.g_stride_0
                                + (int64_t)grp * args.g_stride_1
                                + (int64_t)hig * 64 + d4 * 4;
            uint2 g_raw = *reinterpret_cast<const uint2*>(args.gate + g_off);
            x0 *= fast_sigmoid(bf16_lo_to_f32(g_raw.x));
            x1 *= fast_sigmoid(bf16_hi_to_f32(g_raw.x));
            x2 *= fast_sigmoid(bf16_lo_to_f32(g_raw.y));
            x3 *= fast_sigmoid(bf16_hi_to_f32(g_raw.y));
        }
    }

    uint2 out_pk;
    out_pk.x = cvt_pk_bf16_f32_rne(x0, x1);
    out_pk.y = cvt_pk_bf16_f32_rne(x2, x3);
    const int64_t y_off = (int64_t)tok_id * args.y_stride_t
                        + (int64_t)h * args.y_stride_h + d4 * 4;
    *reinterpret_cast<uint2*>(args.out + y_off) = out_pk;
}

template <int H_PER_CTA, int S_PAR, int NORM, int HAS_GATE>
__device__ __forceinline__ void seg_reduce_2d_impl(SegReduceArgs args) {
    const int tid = threadIdx.x;
    const int d4 = tid & 15;                          // 0..15 (float4 in D=64)
    const int head_in_cta = tid / (S_PAR * 16);       // 0..H_PER_CTA-1
    const int s_lane = (tid >> 4) & (S_PAR - 1);      // 0..S_PAR-1

    const int H = args.heads;
    const int h_blocks = H / H_PER_CTA;
    const int bid = blockIdx.x;
    // Request-local grid order: h_blk fastest, then t (0..7), then req
    const int h_blk = bid % h_blocks;
    const int tok_id = bid / h_blocks;
    const int req = tok_id >> 3;
    const int t   = tok_id & 7;
    const int h   = h_blk * H_PER_CTA + head_in_cta;

    const int s0  = args.seg_start[req];
    const int cnt = args.seg_count[req];

    const int64_t step_ml = (int64_t)8 * H;
    const int64_t base_ml = ((int64_t)s0 * 8 + t) * H + h;

    const float*  __restrict__ m_ptr = args.maximum + base_ml;
    const float*  __restrict__ l_ptr = args.denom + base_ml;
    const float4* __restrict__ p_ptr = reinterpret_cast<const float4*>(args.partial) + base_ml * 16 + d4;
    const int64_t step_p4 = step_ml * 16;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int k = s_lane;
    const int64_t sml1 = (int64_t)S_PAR * step_ml;
    const int64_t sp1  = (int64_t)S_PAR * step_p4;

    if constexpr (S_PAR == 1) {
        for (; k + 3 < cnt; k += 4) {
            const int64_t oml0 = (int64_t)k * step_ml;
            const int64_t op0  = (int64_t)k * step_p4;
            float m0 = m_ptr[oml0];            float l0 = l_ptr[oml0];            float4 p0 = p_ptr[op0];
            float m1 = m_ptr[oml0 + sml1];     float l1 = l_ptr[oml0 + sml1];     float4 p1 = p_ptr[op0 + sp1];
            float m2 = m_ptr[oml0 + 2 * sml1]; float l2 = l_ptr[oml0 + 2 * sml1]; float4 p2 = p_ptr[op0 + 2 * sp1];
            float m3 = m_ptr[oml0 + 3 * sml1]; float l3 = l_ptr[oml0 + 3 * sml1]; float4 p3 = p_ptr[op0 + 3 * sp1];
            online_update(m_run, l_run, acc0, acc1, acc2, acc3, m0, l0, p0.x, p0.y, p0.z, p0.w);
            online_update(m_run, l_run, acc0, acc1, acc2, acc3, m1, l1, p1.x, p1.y, p1.z, p1.w);
            online_update(m_run, l_run, acc0, acc1, acc2, acc3, m2, l2, p2.x, p2.y, p2.z, p2.w);
            online_update(m_run, l_run, acc0, acc1, acc2, acc3, m3, l3, p3.x, p3.y, p3.z, p3.w);
        }
    }
    for (; k + S_PAR < cnt; k += 2 * S_PAR) {
        const int64_t oml0 = (int64_t)k * step_ml;
        const int64_t op0  = (int64_t)k * step_p4;
        float m0 = m_ptr[oml0];        float l0 = l_ptr[oml0];        float4 p0 = p_ptr[op0];
        float m1 = m_ptr[oml0 + sml1]; float l1 = l_ptr[oml0 + sml1]; float4 p1 = p_ptr[op0 + sp1];
        online_update(m_run, l_run, acc0, acc1, acc2, acc3, m0, l0, p0.x, p0.y, p0.z, p0.w);
        online_update(m_run, l_run, acc0, acc1, acc2, acc3, m1, l1, p1.x, p1.y, p1.z, p1.w);
    }
    if (k < cnt) {
        const int64_t oml = (int64_t)k * step_ml;
        const int64_t op  = (int64_t)k * step_p4;
        float m0 = m_ptr[oml];
        float l0 = l_ptr[oml];
        float4 p0 = p_ptr[op];
        online_update(m_run, l_run, acc0, acc1, acc2, acc3, m0, l0, p0.x, p0.y, p0.z, p0.w);
    }

    if constexpr (S_PAR == 1) {
        epilogue_store<NORM, HAS_GATE>(args, tok_id, h, d4, l_run, acc0, acc1, acc2, acc3);
    } else if constexpr (S_PAR == 2) {
        online_merge_shfl(m_run, l_run, acc0, acc1, acc2, acc3, 16, 32);
        if (s_lane == 0) {
            epilogue_store<NORM, HAS_GATE>(args, tok_id, h, d4, l_run, acc0, acc1, acc2, acc3);
        }
    } else if constexpr (S_PAR == 4) {
        online_merge_shfl(m_run, l_run, acc0, acc1, acc2, acc3, 32, 64);
        online_merge_shfl(m_run, l_run, acc0, acc1, acc2, acc3, 16, 64);
        if (s_lane == 0) {
            epilogue_store<NORM, HAS_GATE>(args, tok_id, h, d4, l_run, acc0, acc1, acc2, acc3);
        }
    } else {
        online_merge_shfl(m_run, l_run, acc0, acc1, acc2, acc3, 32, 64);
        online_merge_shfl(m_run, l_run, acc0, acc1, acc2, acc3, 16, 64);

        constexpr int WPH = S_PAR / 4;
        const int w_in_head = s_lane >> 2;
        const int sub_lane  = s_lane & 3;

        __shared__ float smem_o[H_PER_CTA * WPH * 64];
        __shared__ float smem_m[H_PER_CTA * WPH];
        __shared__ float smem_l[H_PER_CTA * WPH];

        if (sub_lane == 0) {
            const int slot = head_in_cta * WPH + w_in_head;
            *reinterpret_cast<float4*>(smem_o + slot * 64 + d4 * 4) = make_float4(acc0, acc1, acc2, acc3);
            if (d4 == 0) {
                smem_m[slot] = m_run;
                smem_l[slot] = l_run;
            }
        }
        __syncthreads();

        if (w_in_head == 0 && sub_lane == 0) {
            const int base_slot = head_in_cta * WPH;
            #pragma unroll
            for (int w = 1; w < WPH; ++w) {
                const int slot = base_slot + w;
                float om = smem_m[slot];
                float ol = smem_l[slot];
                float4 op = *reinterpret_cast<const float4*>(smem_o + slot * 64 + d4 * 4);
                online_update(m_run, l_run, acc0, acc1, acc2, acc3, om, ol, op.x, op.y, op.z, op.w);
            }
            epilogue_store<NORM, HAS_GATE>(args, tok_id, h, d4, l_run, acc0, acc1, acc2, acc3);
        }
    }
}

#define DEFINE_2D_KERNEL(H_PER_CTA, S_PAR, NORM, HAS_GATE) \
extern "C" __global__ __launch_bounds__((H_PER_CTA) * (S_PAR) * 16) \
void muse_seg_reduce_h##H_PER_CTA##_s##S_PAR##_n##NORM##_g##HAS_GATE(SegReduceArgs args) { \
    seg_reduce_2d_impl<H_PER_CTA, S_PAR, NORM, HAS_GATE>(args); \
}

#define DEFINE_CFG(H_PER_CTA, S_PAR) \
    DEFINE_2D_KERNEL(H_PER_CTA, S_PAR, 0, 0) \
    DEFINE_2D_KERNEL(H_PER_CTA, S_PAR, 1, 0) \
    DEFINE_2D_KERNEL(H_PER_CTA, S_PAR, 1, 1)

DEFINE_CFG(8,  1)
DEFINE_CFG(8,  2)
DEFINE_CFG(4,  4)
DEFINE_CFG(8,  4)
DEFINE_CFG(1, 16)
DEFINE_CFG(1, 32)
