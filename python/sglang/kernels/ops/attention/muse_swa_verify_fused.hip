// Single-kernel fused SWA target-verify attention for Muse Spark on MI355X (gfx950 / CDNA4).
//
// Exact BF16 QK / PV math (zero precision sacrifice):
//   - Q: BF16 [T, num_q_heads, 64] (T = bs * 8, GQA = 8, head_dim = 64)
//   - K, V: FP8 e4m3fn [num_pages, page_size, kvh, 64] upcast to BF16 via v_cvt_scalef32_pk_bf16_fp8
//   - Softmax: exact FP32 online softmax (v_pk_fma_f32 + 1-cycle hardware v_exp_f32, lazy rescale thr 8.0) + exact BF16 P
//   - Interleaved per-M_TILE QK MFMA + EXP2 softmax (cuts QG=1 VGPRs -> 0 spills at W=8, 2 waves/SIMD!)
//   - Cooperative WG page-table preload into LDS (zero global page-table loads inside KV loop)
//   - XCD-aware seq-grouped grid swizzle so all (kvh, qg) of a request land on the same XCD
//   - 2-slot unrolled ring-buffer VMEM prefetch with mid-compute refill (vmcnt(4..5), 2 chunks always in flight)
//   - Two single-launch cooperative split-K modes:
//       1) S == 1: in-WG split-K across W waves (zero global partials)
//       2) S > 1:  cross-WG split-K across S WGs with parallel non-serialized SC1=1 MALL-coherent stores/loads,
//          parallel LDS preload of slot_ml, s_waitcnt vmcnt(0), and device-scope atomic_add (ZERO L2 flushes!)
//   - Fused epilogue: exact BF16 RNE round-trip + weightless per-head RMSNorm (exact_rsqrt) + optional sigmoid(o_gate)

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16   bf16x2 __attribute__((ext_vector_type(2)));
typedef __bf16   bf16x8 __attribute__((ext_vector_type(8)));
typedef float    fp32x2 __attribute__((ext_vector_type(2)));
typedef float    fp32x4 __attribute__((ext_vector_type(4)));
typedef int32_t  i32x2  __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4  __attribute__((ext_vector_type(4)));

static constexpr float LOG2E  = 1.44269504088896340736f;
static constexpr float M_INIT = -1.0e30f;
static constexpr float LAZY_RESCALE_THR = 8.0f;

struct FusedSwaArgs {
    const __bf16*  __restrict__ q;
    const uint8_t* __restrict__ k;
    const uint8_t* __restrict__ v;
    const int32_t* __restrict__ table;
    const void*    __restrict__ seqused_k;
    const float*   __restrict__ k_scale;
    const float*   __restrict__ v_scale;
    const __bf16*  __restrict__ gate;
    __bf16*        __restrict__ out;
    float*         __restrict__ ws_o;    // [max_slots, S, 16, 64] FP32 (for S > 1 cross-WG mode)
    float*         __restrict__ ws_ml;   // [max_slots, S, 2, 16] FP32 (m then l)
    int32_t*       __restrict__ ws_cnt;  // [max_slots] int32 self-resetting atomic counter
    int64_t        q_s0;
    int64_t        q_s1;
    int64_t        k_s0;
    int64_t        k_s1;
    int64_t        k_s2;
    int64_t        v_s0;
    int64_t        v_s1;
    int64_t        v_s2;
    int64_t        out_s0;
    int64_t        out_s1;
    int64_t        g_s0;
    int64_t        g_s1;
    int32_t        table_stride;
    int32_t        num_seqs;
    int32_t        num_kv_heads;
    int32_t        window;
    int32_t        page_shift;
    int32_t        heads_per_group;
    float          softmax_scale;
    float          eps;
    int32_t        seqlen_is_i64;
    int32_t        grid_mode;
};

static_assert(sizeof(FusedSwaArgs) == 232, "FusedSwaArgs size mismatch");

__device__ __forceinline__ float hw_exp2(float x) {
    float r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float exact_rsqrt(float x) {
    float y;
    asm volatile("v_rsq_f32 %0, %1" : "=v"(y) : "v"(x));
    return y * fmaf(-0.5f * x, y * y, 1.5f);
}

__device__ __forceinline__ float exact_rcp(float x) {
    float y;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y * fmaf(-x, y, 2.0f);
}

// Non-serialized SC1=1 MALL-coherent global load/store (CDNA4: bypasses L1+L2, hits MALL directly,
// allows LLVM to overlap ALL S loads/stores in parallel without per-access vmcnt(0)!)
__device__ __forceinline__ void store_f32_mall_async(float* p, float v) {
    asm volatile("global_store_dword %0, %1, off sc1" :: "v"(p), "v"(v) : "memory");
}

__device__ __forceinline__ float load_f32_mall_async(const float* p) {
    float r;
    asm volatile("global_load_dword %0, %1, off sc1" : "=v"(r) : "v"(p));
    return r;
}

__device__ __forceinline__ bf16x8 cvt_fp8x8_to_bf16x8(uint32_t w0, uint32_t w1) {
    bf16x2 b0 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w0, 1.0f, false);
    bf16x2 b1 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w0, 1.0f, true);
    bf16x2 b2 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w1, 1.0f, false);
    bf16x2 b3 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w1, 1.0f, true);
    bf16x8 out;
    out[0] = b0[0]; out[1] = b0[1];
    out[2] = b1[0]; out[3] = b1[1];
    out[4] = b2[0]; out[5] = b2[1];
    out[6] = b3[0]; out[7] = b3[1];
    return out;
}

__device__ __forceinline__ uint32_t cvt_pk_bf16_f32_rne(float a, float b) {
    uint32_t res;
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(res) : "v"(a), "v"(b));
    return res;
}

__device__ __forceinline__ __bf16 f32_to_bf16_rne(float a) {
    uint32_t pk = cvt_pk_bf16_f32_rne(a, 0.0f);
    uint16_t lo = static_cast<uint16_t>(pk & 0xFFFFu);
    __bf16 out;
    __builtin_memcpy(&out, &lo, sizeof(out));
    return out;
}

__device__ __forceinline__ bf16x8 pack_8f32_to_bf16x8(
    float p0, float p1, float p2, float p3,
    float p4, float p5, float p6, float p7)
{
    u32x4 packed;
    packed[0] = cvt_pk_bf16_f32_rne(p0, p1);
    packed[1] = cvt_pk_bf16_f32_rne(p2, p3);
    packed[2] = cvt_pk_bf16_f32_rne(p4, p5);
    packed[3] = cvt_pk_bf16_f32_rne(p6, p7);
    return __builtin_bit_cast(bf16x8, packed);
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    uint32_t b = __float_as_uint(v);
    auto s16 = __builtin_amdgcn_permlane16_swap(b, b, false, false);
    float m = fmaxf(__uint_as_float(s16[0]), __uint_as_float(s16[1]));
    uint32_t bm = __float_as_uint(m);
    auto s32 = __builtin_amdgcn_permlane32_swap(bm, bm, false, false);
    return fmaxf(__uint_as_float(s32[0]), __uint_as_float(s32[1]));
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
    uint32_t b = __float_as_uint(v);
    auto s16 = __builtin_amdgcn_permlane16_swap(b, b, false, false);
    float s = __uint_as_float(s16[0]) + __uint_as_float(s16[1]);
    uint32_t bs = __float_as_uint(s);
    auto s32 = __builtin_amdgcn_permlane32_swap(bs, bs, false, false);
    return __uint_as_float(s32[0]) + __uint_as_float(s32[1]);
}

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64);
    return quad_reduce_sum(v);
}

__device__ __forceinline__ int xcd_swizzle_pid(int pid, int total_wgs) {
    const int xcd = pid & 7;
    const int loc = pid >> 3;
    const int q   = total_wgs >> 3;
    const int r   = total_wgs & 7;
    const int base = xcd * q + (xcd < r ? xcd : r);
    return base + loc;
}

struct ChunkKV {
    uint4 k0;
    uint4 k1;
    uint4 v0;
    uint4 v1;
};

template <int QG, int W, int S, int PAGE_GE32, int FUSE_NG>
__device__ __forceinline__ void swa_verify_fused_impl(const FusedSwaArgs& args) {
    static constexpr int M_TILES = 4 / QG;          // 16-row Q tiles per WG (1, 2, or 4)
    static constexpr int TOKENS_PER_WG = 8 / QG;    // query tokens per WG (2, 4, or 8)
    static constexpr int O_LDS_STRIDE = 68;         // padded float stride to avoid bank conflicts
    static constexpr int MAX_WIN_PAGES = 144;       // >= ceil(2055 / 16) + 2 = 131

    static constexpr int V_LDS_BYTES  = W * 2048;
    static constexpr int P1_LDS_BYTES = V_LDS_BYTES + MAX_WIN_PAGES * (int)sizeof(int32_t);
    static constexpr int P2_LDS_BYTES = (W * 16 * O_LDS_STRIDE + W * 16 * 2) * (int)sizeof(float);
    static constexpr int ML_LDS_BYTES = S * 32 * (int)sizeof(float);
    static constexpr int TMP_LDS      = (P1_LDS_BYTES > P2_LDS_BYTES) ? P1_LDS_BYTES : P2_LDS_BYTES;
    static constexpr int TOTAL_LDS_BYTES = (TMP_LDS > ML_LDS_BYTES) ? TMP_LDS : ML_LDS_BYTES;

    __shared__ __align__(16) uint8_t smem[TOTAL_LDS_BYTES];

    const int tid  = threadIdx.x;
    const int wid  = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int g    = lane >> 4;
    const int li   = lane & 15;

    const int num_slots = args.num_seqs * args.num_kv_heads * QG;
    const int total_wgs = num_slots * S;
    int pid = blockIdx.x;

    int seq, kvh, qg, split_id;
    if constexpr (S == 1) {
        split_id = 0;
        if (args.grid_mode == 0) {
            int lin = xcd_swizzle_pid(pid, total_wgs);
            if constexpr (QG == 1) {
                qg = 0;
                seq = lin / args.num_kv_heads;
                kvh = lin - seq * args.num_kv_heads;
            } else {
                int sk = lin / QG;
                qg = lin - sk * QG;
                seq = sk / args.num_kv_heads;
                kvh = sk - seq * args.num_kv_heads;
            }
        } else {
            const int total_sk = args.num_seqs * args.num_kv_heads;
            int sk;
            if constexpr (QG == 1) {
                sk = pid; qg = 0;
            } else {
                qg = pid / total_sk;
                sk = pid - qg * total_sk;
            }
            seq = sk / args.num_kv_heads;
            kvh = sk - seq * args.num_kv_heads;
        }
    } else {
        if (args.grid_mode == 0) {
            split_id = pid / num_slots;
            int slot_raw = pid - split_id * num_slots;
            int slot = xcd_swizzle_pid(slot_raw, num_slots);
            qg = slot % QG;
            int sk = slot / QG;
            seq = sk / args.num_kv_heads;
            kvh = sk - seq * args.num_kv_heads;
        } else {
            int lin = xcd_swizzle_pid(pid, total_wgs);
            qg = lin % QG;
            int rem = lin / QG;
            split_id = rem % S;
            int sk = rem / S;
            seq = sk / args.num_kv_heads;
            kvh = sk - seq * args.num_kv_heads;
        }
    }
    const int slot_id = (seq * args.num_kv_heads + kvh) * QG + qg;

    const int kvlen = args.seqlen_is_i64
        ? static_cast<int>(reinterpret_cast<const int64_t*>(args.seqused_k)[seq])
        : reinterpret_cast<const int32_t*>(args.seqused_k)[seq];
    const int context = kvlen - 8;

    const int q_tok_start = qg * TOKENS_PER_WG;
    const int q_tok_end   = q_tok_start + TOKENS_PER_WG - 1;

    int low = context + q_tok_start - args.window + 1;
    if (low < 0) low = 0;
    int high = context + q_tok_end + 1;
    if (high > kvlen) high = kvlen;
    if (high < 0) high = 0;

    const int chunk_start = low >> 5;
    const int chunk_stop  = (high + 31) >> 5;
    const int num_chunks  = (chunk_stop > chunk_start) ? (chunk_stop - chunk_start) : 0;

    int wg_begin, wg_end;
    if constexpr (S == 1) {
        wg_begin = chunk_start;
        wg_end   = chunk_stop;
    } else {
        const int base_s = num_chunks / S;
        const int rem_s  = num_chunks - base_s * S;
        const int s_cnt  = base_s + (split_id < rem_s ? 1 : 0);
        const int s_off  = split_id * base_s + (split_id < rem_s ? split_id : rem_s);
        wg_begin = chunk_start + s_off;
        wg_end   = wg_begin + s_cnt;
    }
    const int wg_chunks = wg_end - wg_begin;

    const int sub_shift  = args.page_shift - 4;
    const int sub_mask   = (1 << sub_shift) - 1;
    const int last_sub   = (kvlen > 0) ? ((kvlen - 1) >> 4) : 0;
    const int first_page = (wg_chunks > 0) ? ((wg_begin * 2) >> sub_shift) : 0;
    const int last_page  = (wg_chunks > 0)
        ? (((wg_end * 2 - 1) <= last_sub ? (wg_end * 2 - 1) : last_sub) >> sub_shift)
        : 0;
    const int num_win_pages = (wg_chunks > 0) ? (last_page - first_page + 1) : 0;

    int32_t* s_pages = reinterpret_cast<int32_t*>(smem + V_LDS_BYTES);
    const int32_t* tbl_row = args.table + (int64_t)seq * args.table_stride;
    for (int i = tid; i < num_win_pages; i += W * 64) {
        s_pages[i] = tbl_row[first_page + i];
    }

    const float k_sc = (args.k_scale != nullptr) ? args.k_scale[0] : 1.0f;
    const float v_sc = (args.v_scale != nullptr) ? args.v_scale[0] : 1.0f;
    const float scale = args.softmax_scale * k_sc * LOG2E;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    const fp32x2 scale_v2 = {scale, scale};

    bf16x8 q_reg[M_TILES][2];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int row_in_wg = mt * 16 + li;
        const int qrel  = q_tok_start + (row_in_wg >> 3);
        const int qhead = kvh * 8 + (li & 7);
        const int qrow  = seq * 8 + qrel;
        const __bf16* q_ptr = args.q + (int64_t)qrow * args.q_s0 + (int64_t)qhead * args.q_s1 + g * 16;
        uint4 q0 = *reinterpret_cast<const uint4*>(q_ptr);
        uint4 q1 = *reinterpret_cast<const uint4*>(q_ptr + 8);
        q_reg[mt][0] = __builtin_bit_cast(bf16x8, q0);
        q_reg[mt][1] = __builtin_bit_cast(bf16x8, q1);
    }

    __syncthreads();

    const int unmasked_lo_pos = context + q_tok_end - args.window + 1;
    const int unmasked_first  = (unmasked_lo_pos <= 0) ? 0 : ((unmasked_lo_pos + 31) >> 5);
    const int unmasked_hi_pos = context + q_tok_start;
    const int unmasked_stop   = (unmasked_hi_pos >= 31) ? ((unmasked_hi_pos + 1) >> 5) : 0;

    const int base_per_w = wg_chunks / W;
    const int rem_w      = wg_chunks - base_per_w * W;
    const int w_chunks   = base_per_w + (wid < rem_w ? 1 : 0);
    const int w_offset   = wid * base_per_w + (wid < rem_w ? wid : rem_w);
    const int w_begin    = wg_begin + w_offset;
    const int w_end      = w_begin + w_chunks;

    fp32x4 o_acc[M_TILES][4];
    float neg_m[M_TILES];
    float thr_unscaled[M_TILES];
    float l_local[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[mt][dt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
        neg_m[mt]        = -M_INIT;
        thr_unscaled[mt] = (M_INIT + LAZY_RESCALE_THR) * inv_scale;
        l_local[mt]      = 0.0f;
    }

    const uint8_t* k_head_base = args.k + (int64_t)kvh * args.k_s2;
    const uint8_t* v_head_base = args.v + (int64_t)kvh * args.v_s2;
    const uint32_t k_lane_off  = static_cast<uint32_t>(li) * static_cast<uint32_t>(args.k_s1) + static_cast<uint32_t>(g * 16);

    int v_key[2];
    uint32_t v_lane_off[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int kp = (lane >> 2) + 16 * u;
        const int gp = kp >> 3;
        const int ip = kp & 7;
        const int key = (ip < 4) ? (gp * 4 + ip) : (gp * 4 + ip + 12);
        const int log_chunk = (lane & 3) ^ ((kp >> 2) & 3);
        v_key[u] = key;
        if constexpr (PAGE_GE32) {
            v_lane_off[u] = static_cast<uint32_t>(key) * static_cast<uint32_t>(args.v_s1) + static_cast<uint32_t>(log_chunk * 16);
        } else {
            v_lane_off[u] = static_cast<uint32_t>(key & 15) * static_cast<uint32_t>(args.v_s1) + static_cast<uint32_t>(log_chunk * 16);
        }
    }
    const bool v_in_sub0 = ((g & 1) == 0);

    uint8_t* v_lds_wave = smem + wid * 2048;
    const uint32_t kp_r = static_cast<uint32_t>(g * 8 + (li >> 1));
    const uint32_t swz_r = (kp_r >> 2) & 3u;
    const uint32_t v_tr_base_off = kp_r * 64u + static_cast<uint32_t>((li & 1) * 8);

    auto load_chunk = [&](int c) -> ChunkKV {
        ChunkKV ck;
        const int sub0 = c * 2;
        if constexpr (PAGE_GE32) {
            const int32_t phys_page = __builtin_amdgcn_readfirstlane(s_pages[(sub0 >> sub_shift) - first_page]);
            const int slot0 = (sub0 & sub_mask) * 16;
            const uint8_t* k_base0 = k_head_base + (int64_t)phys_page * args.k_s0 + (int64_t)slot0 * args.k_s1;
            const uint8_t* k_base1 = k_base0 + (int64_t)16 * args.k_s1;
            const uint8_t* v_base0 = v_head_base + (int64_t)phys_page * args.v_s0 + (int64_t)slot0 * args.v_s1;
            ck.k0 = *reinterpret_cast<const uint4*>(k_base0 + k_lane_off);
            ck.k1 = *reinterpret_cast<const uint4*>(k_base1 + k_lane_off);
            ck.v0 = *reinterpret_cast<const uint4*>(v_base0 + v_lane_off[0]);
            ck.v1 = *reinterpret_cast<const uint4*>(v_base0 + v_lane_off[1]);
        } else {
            const int sub1 = (sub0 + 1 <= last_sub) ? (sub0 + 1) : last_sub;
            const int32_t p0 = __builtin_amdgcn_readfirstlane(s_pages[sub0 - first_page]);
            const int32_t p1 = __builtin_amdgcn_readfirstlane(s_pages[sub1 - first_page]);
            const uint8_t* k_base0 = k_head_base + (int64_t)p0 * args.k_s0;
            const uint8_t* k_base1 = k_head_base + (int64_t)p1 * args.k_s0;
            const uint8_t* v_base0 = v_head_base + (int64_t)p0 * args.v_s0;
            const uint8_t* v_base1 = v_head_base + (int64_t)p1 * args.v_s0;
            ck.k0 = *reinterpret_cast<const uint4*>(k_base0 + k_lane_off);
            ck.k1 = *reinterpret_cast<const uint4*>(k_base1 + k_lane_off);
            const uint8_t* vp = v_in_sub0 ? v_base0 : v_base1;
            ck.v0 = *reinterpret_cast<const uint4*>(vp + v_lane_off[0]);
            ck.v1 = *reinterpret_cast<const uint4*>(vp + v_lane_off[1]);
        }
        return ck;
    };

    auto compute_unmasked = [&](ChunkKV& ck, bool do_refill, int refill_c) {
        *reinterpret_cast<uint4*>(v_lds_wave + lane * 16)        = ck.v0;
        *reinterpret_cast<uint4*>(v_lds_wave + 1024 + lane * 16) = ck.v1;

        const bf16x8 k0_0 = cvt_fp8x8_to_bf16x8(ck.k0.x, ck.k0.y);
        const bf16x8 k0_1 = cvt_fp8x8_to_bf16x8(ck.k0.z, ck.k0.w);
        const bf16x8 k1_0 = cvt_fp8x8_to_bf16x8(ck.k1.x, ck.k1.y);
        const bf16x8 k1_1 = cvt_fp8x8_to_bf16x8(ck.k1.z, ck.k1.w);

        if (do_refill) {
            ck = load_chunk(refill_c);
        }

        bf16x8 pf[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            fp32x4 z = {0.0f, 0.0f, 0.0f, 0.0f};
            fp32x4 s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_0, q_reg[mt][0], z, 0, 0, 0);
            fp32x4 s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_0, q_reg[mt][0], z, 0, 0, 0);
            s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_1, q_reg[mt][1], s0, 0, 0, 0);
            s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_1, q_reg[mt][1], s1, 0, 0, 0);

            float m0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
            float m1 = fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3]));
            float mx_local = fmaxf(m0, m1);

            if (__ballot(mx_local > thr_unscaled[mt]) != 0) {
                float mx_q = quad_reduce_max(mx_local) * scale;
                float m_old = -neg_m[mt];
                if (mx_q > m_old) {
                    float alpha = hw_exp2(m_old - mx_q);
                    neg_m[mt]  = -mx_q;
                    thr_unscaled[mt] = (mx_q + LAZY_RESCALE_THR) * inv_scale;
                    l_local[mt] *= alpha;
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        o_acc[mt][dt][0] *= alpha;
                        o_acc[mt][dt][1] *= alpha;
                        o_acc[mt][dt][2] *= alpha;
                        o_acc[mt][dt][3] *= alpha;
                    }
                }
            }

            const float nm = neg_m[mt];
            const fp32x2 nm_v2 = {nm, nm};
            fp32x2 z0 = fp32x2{s0[0], s0[1]} * scale_v2 + nm_v2;
            fp32x2 z1 = fp32x2{s0[2], s0[3]} * scale_v2 + nm_v2;
            fp32x2 z2 = fp32x2{s1[0], s1[1]} * scale_v2 + nm_v2;
            fp32x2 z3 = fp32x2{s1[2], s1[3]} * scale_v2 + nm_v2;
            float p0 = hw_exp2(z0[0]);
            float p1 = hw_exp2(z0[1]);
            float p2 = hw_exp2(z1[0]);
            float p3 = hw_exp2(z1[1]);
            float p4 = hw_exp2(z2[0]);
            float p5 = hw_exp2(z2[1]);
            float p6 = hw_exp2(z3[0]);
            float p7 = hw_exp2(z3[1]);
            fp32x2 ps = (fp32x2{p0, p1} + fp32x2{p2, p3}) + (fp32x2{p4, p5} + fp32x2{p6, p7});
            l_local[mt] += ps[0] + ps[1];
            pf[mt] = pack_8f32_to_bf16x8(p0, p1, p2, p3, p4, p5, p6, p7);
        }

        __builtin_amdgcn_s_waitcnt(0xc07f); // lgkmcnt(0) ONLY
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const uint32_t phys = static_cast<uint32_t>(dt) ^ swz_r;
            i32x2 raw = __builtin_amdgcn_ds_read_tr8_b64_v2i32(
                reinterpret_cast<i32x2*>(v_lds_wave + v_tr_base_off + phys * 16u));
            bf16x8 vf = cvt_fp8x8_to_bf16x8(static_cast<uint32_t>(raw[0]), static_cast<uint32_t>(raw[1]));
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                o_acc[mt][dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(vf, pf[mt], o_acc[mt][dt], 0, 0, 0);
            }
        }
    };

    const int u_begin = (w_begin > unmasked_first) ? w_begin : unmasked_first;
    const int u_end   = (w_end   < unmasked_stop)  ? w_end   : unmasked_stop;

    if (w_begin < w_end) {
        if (u_begin < u_end) {
            int c = u_begin;
            if (u_end - u_begin >= 2) {
                ChunkKV buf0 = load_chunk(c);
                ChunkKV buf1 = load_chunk(c + 1);
                for (; c + 3 < u_end; c += 2) {
                    compute_unmasked(buf0, true, c + 2);
                    compute_unmasked(buf1, true, c + 3);
                }
                const bool has_third = (c + 2 < u_end);
                compute_unmasked(buf0, has_third, c + 2);
                compute_unmasked(buf1, false, 0);
                if (has_third) {
                    compute_unmasked(buf0, false, 0);
                }
            } else {
                ChunkKV b0 = load_chunk(c);
                compute_unmasked(b0, false, 0);
            }
        }

        for (int phase = 0; phase < 2; ++phase) {
            int m_beg, m_end;
            if (phase == 0) {
                m_beg = w_begin;
                m_end = (u_begin < u_end) ? u_begin : w_end;
            } else {
                m_beg = (u_begin < u_end) ? u_end : w_end;
                m_end = w_end;
            }
            for (int c = m_beg; c < m_end; ++c) {
                ChunkKV ck = load_chunk(c);
                uint4 v0_w = ck.v0;
                uint4 v1_w = ck.v1;
                const int pos0 = c * 32 + v_key[0];
                const int pos1 = c * 32 + v_key[1];
                if (pos0 < low || pos0 >= high) v0_w = make_uint4(0, 0, 0, 0);
                if (pos1 < low || pos1 >= high) v1_w = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(v_lds_wave + lane * 16)        = v0_w;
                *reinterpret_cast<uint4*>(v_lds_wave + 1024 + lane * 16) = v1_w;

                const bf16x8 k0_0 = cvt_fp8x8_to_bf16x8(ck.k0.x, ck.k0.y);
                const bf16x8 k0_1 = cvt_fp8x8_to_bf16x8(ck.k0.z, ck.k0.w);
                const bf16x8 k1_0 = cvt_fp8x8_to_bf16x8(ck.k1.x, ck.k1.y);
                const bf16x8 k1_1 = cvt_fp8x8_to_bf16x8(ck.k1.z, ck.k1.w);

                bf16x8 pf[M_TILES];
                const int base0 = c * 32 + g * 4;
                const int base1 = base0 + 16;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    fp32x4 z = {0.0f, 0.0f, 0.0f, 0.0f};
                    fp32x4 s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_0, q_reg[mt][0], z, 0, 0, 0);
                    fp32x4 s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_0, q_reg[mt][0], z, 0, 0, 0);
                    s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_1, q_reg[mt][1], s0, 0, 0, 0);
                    s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_1, q_reg[mt][1], s1, 0, 0, 0);

                    const int qrel = q_tok_start + ((mt * 16 + li) >> 3);
                    const int aq   = context + qrel;
                    const int wl   = (aq - args.window + 1 > 0) ? (aq - args.window + 1) : 0;
                    float sc0[4], sc1[4];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int kpos0 = base0 + v;
                        const int kpos1 = base1 + v;
                        const bool ok0 = (kpos0 >= wl) && (kpos0 <= aq) && (kpos0 < kvlen);
                        const bool ok1 = (kpos1 >= wl) && (kpos1 <= aq) && (kpos1 < kvlen);
                        sc0[v] = ok0 ? (s0[v] * scale) : -INFINITY;
                        sc1[v] = ok1 ? (s1[v] * scale) : -INFINITY;
                    }
                    float m0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
                    float m1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
                    float mx_q = quad_reduce_max(fmaxf(m0, m1));
                    float m_old = -neg_m[mt];
                    if (mx_q > m_old) {
                        float alpha = hw_exp2(m_old - mx_q);
                        neg_m[mt]  = -mx_q;
                        thr_unscaled[mt] = (mx_q + LAZY_RESCALE_THR) * inv_scale;
                        l_local[mt] *= alpha;
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            o_acc[mt][dt][0] *= alpha;
                            o_acc[mt][dt][1] *= alpha;
                            o_acc[mt][dt][2] *= alpha;
                            o_acc[mt][dt][3] *= alpha;
                        }
                    }
                    const float nm = neg_m[mt];
                    float p0 = hw_exp2(sc0[0] + nm);
                    float p1 = hw_exp2(sc0[1] + nm);
                    float p2 = hw_exp2(sc0[2] + nm);
                    float p3 = hw_exp2(sc0[3] + nm);
                    float p4 = hw_exp2(sc1[0] + nm);
                    float p5 = hw_exp2(sc1[1] + nm);
                    float p6 = hw_exp2(sc1[2] + nm);
                    float p7 = hw_exp2(sc1[3] + nm);
                    l_local[mt] += (p0 + p1 + p2 + p3) + (p4 + p5 + p6 + p7);
                    pf[mt] = pack_8f32_to_bf16x8(p0, p1, p2, p3, p4, p5, p6, p7);
                }

                __builtin_amdgcn_s_waitcnt(0xc07f);
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint32_t phys = static_cast<uint32_t>(dt) ^ swz_r;
                    i32x2 raw = __builtin_amdgcn_ds_read_tr8_b64_v2i32(
                        reinterpret_cast<i32x2*>(v_lds_wave + v_tr_base_off + phys * 16u));
                    bf16x8 vf = cvt_fp8x8_to_bf16x8(static_cast<uint32_t>(raw[0]), static_cast<uint32_t>(raw[1]));
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        o_acc[mt][dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(vf, pf[mt], o_acc[mt][dt], 0, 0, 0);
                    }
                }
            }
        }
    }

    float l_wave[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        l_wave[mt] = quad_reduce_sum(l_local[mt]);
    }

    float* lds_o = reinterpret_cast<float*>(smem);
    float* lds_m = lds_o + W * 16 * O_LDS_STRIDE;
    float* lds_l = lds_m + W * 16;

    __syncthreads();

    auto finalize_and_store = [&](float out_val, int mt, int r, int d) {
        const int row_in_wg = mt * 16 + r;
        const int qrel  = q_tok_start + (row_in_wg >> 3);
        const int qhead = kvh * 8 + (r & 7);
        const int token = seq * 8 + qrel;

        if constexpr (FUSE_NG) {
            __bf16 x_bf = f32_to_bf16_rne(out_val);
            float x = static_cast<float>(x_bf);

            float sq_sum = wave64_reduce_sum(x * x);
            float rstd = exact_rsqrt(sq_sum * (1.0f / 64.0f) + args.eps);
            x = x * rstd;

            if (args.gate != nullptr) {
                const int grp  = qhead / args.heads_per_group;
                const int hig  = qhead - grp * args.heads_per_group;
                const int64_t g_off = (int64_t)token * args.g_s0
                                    + (int64_t)grp * args.g_s1
                                    + (int64_t)hig * 64 + d;
                float g_val = static_cast<float>(args.gate[g_off]);
                x = x * exact_rcp(1.0f + hw_exp2(-g_val * LOG2E));
            }
            out_val = x;
        }

        args.out[(int64_t)token * args.out_s0 + (int64_t)qhead * args.out_s1 + d] =
            f32_to_bf16_rne(out_val);
    };

    if constexpr (S == 1) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt > 0) __syncthreads();

            if (g == 0) {
                lds_m[wid * 16 + li] = (l_wave[mt] > 0.0f) ? (-neg_m[mt]) : -INFINITY;
                lds_l[wid * 16 + li] = l_wave[mt];
            }
            float* row_o = lds_o + (wid * 16 + li) * O_LDS_STRIDE;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d0 = dt * 16 + g * 4;
                float4 v4 = make_float4(o_acc[mt][dt][0], o_acc[mt][dt][1], o_acc[mt][dt][2], o_acc[mt][dt][3]);
                *reinterpret_cast<float4*>(row_o + d0) = v4;
            }

            __syncthreads();

            const int d = lane;
            for (int r = wid; r < 16; r += W) {
                float g_max = -INFINITY;
                float m_w[W];
                float l_w[W];
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    m_w[w] = lds_m[w * 16 + r];
                    l_w[w] = lds_l[w * 16 + r];
                    if (l_w[w] > 0.0f) g_max = fmaxf(g_max, m_w[w]);
                }
                if (!(g_max > -INFINITY)) g_max = 0.0f;

                float total = 0.0f;
                float acc_d = 0.0f;
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    float wt = (l_w[w] > 0.0f) ? hw_exp2(m_w[w] - g_max) : 0.0f;
                    total += l_w[w] * wt;
                    acc_d += lds_o[(w * 16 + r) * O_LDS_STRIDE + d] * wt;
                }
                const float inv = (total > 0.0f) ? (v_sc * exact_rcp(total)) : 0.0f;
                finalize_and_store(acc_d * inv, mt, r, d);
            }
        }
    } else {
        // S > 1 (M_TILES == 1, 16 rows): parallel non-serialized SC1=1 MALL stores/loads!
        static_assert(M_TILES == 1, "Cross-WG split-K requires QG == 4 (M_TILES == 1)");
        float* my_o  = args.ws_o  + ((int64_t)slot_id * S + split_id) * (16 * 64);
        float* my_ml = args.ws_ml + ((int64_t)slot_id * S + split_id) * 32;

        if constexpr (W == 1) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d0 = dt * 16 + g * 4;
                store_f32_mall_async(&my_o[li * 64 + d0 + 0], o_acc[0][dt][0]);
                store_f32_mall_async(&my_o[li * 64 + d0 + 1], o_acc[0][dt][1]);
                store_f32_mall_async(&my_o[li * 64 + d0 + 2], o_acc[0][dt][2]);
                store_f32_mall_async(&my_o[li * 64 + d0 + 3], o_acc[0][dt][3]);
            }
            if (g == 0) {
                store_f32_mall_async(&my_ml[li],      (l_wave[0] > 0.0f) ? (-neg_m[0]) : -INFINITY);
                store_f32_mall_async(&my_ml[16 + li], l_wave[0]);
            }
        } else {
            if (g == 0) {
                lds_m[wid * 16 + li] = (l_wave[0] > 0.0f) ? (-neg_m[0]) : -INFINITY;
                lds_l[wid * 16 + li] = l_wave[0];
            }
            float* row_o = lds_o + (wid * 16 + li) * O_LDS_STRIDE;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d0 = dt * 16 + g * 4;
                float4 v4 = make_float4(o_acc[0][dt][0], o_acc[0][dt][1], o_acc[0][dt][2], o_acc[0][dt][3]);
                *reinterpret_cast<float4*>(row_o + d0) = v4;
            }
            __syncthreads();

            const int d = lane;
            for (int r = wid; r < 16; r += W) {
                float g_max = -INFINITY;
                float m_w[W];
                float l_w[W];
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    m_w[w] = lds_m[w * 16 + r];
                    l_w[w] = lds_l[w * 16 + r];
                    if (l_w[w] > 0.0f) g_max = fmaxf(g_max, m_w[w]);
                }
                if (!(g_max > -INFINITY)) g_max = 0.0f;
                float total = 0.0f;
                float acc_d = 0.0f;
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    float wt = (l_w[w] > 0.0f) ? hw_exp2(m_w[w] - g_max) : 0.0f;
                    total += l_w[w] * wt;
                    acc_d += lds_o[(w * 16 + r) * O_LDS_STRIDE + d] * wt;
                }
                store_f32_mall_async(&my_o[r * 64 + d], acc_d);
                if (d == 0) {
                    store_f32_mall_async(&my_ml[r],      (total > 0.0f) ? g_max : -INFINITY);
                    store_f32_mall_async(&my_ml[16 + r], total);
                }
            }
        }

        // Wait for ALL SC1=1 MALL stores in this WG to complete before atomic arrival!
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if constexpr (W > 1) __syncthreads();

        __shared__ int is_last;
        if (tid == 0) {
            int old = __hip_atomic_fetch_add(&args.ws_cnt[slot_id], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            is_last = (old == S - 1) ? 1 : 0;
            if (is_last) {
                __hip_atomic_store(&args.ws_cnt[slot_id], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if constexpr (W > 1) __syncthreads();
        const int last_flag = (W == 1) ? __builtin_amdgcn_readfirstlane(is_last) : is_last;
        if (!last_flag) return;

        // Winner WG: preload ALL S*32 slot_ml floats into LDS in ONE parallel burst!
        const float* slot_o  = args.ws_o  + (int64_t)slot_id * S * (16 * 64);
        const float* slot_ml = args.ws_ml + (int64_t)slot_id * S * 32;
        float* s_ml = reinterpret_cast<float*>(smem);
        for (int i = tid; i < S * 32; i += W * 64) {
            float v = load_f32_mall_async(&slot_ml[i]);
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(v) :: "memory");
            s_ml[i] = v;
        }
        if constexpr (W > 1) __syncthreads();

        const int d = lane;
        for (int r = wid; r < 16; r += W) {
            // Fire ALL S MALL loads for row `r` IN PARALLEL first!
            float ov[S];
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                ov[s] = load_f32_mall_async(&slot_o[(s * 16 + r) * 64 + d]);
            }

            // Compute weights from LDS while ov[0..S-1] fly in parallel from MALL!
            float g_max = -INFINITY;
            float m_s[S];
            float l_s[S];
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                m_s[s] = s_ml[s * 32 + r];
                l_s[s] = s_ml[s * 32 + 16 + r];
                if (l_s[s] > 0.0f) g_max = fmaxf(g_max, m_s[s]);
            }
            if (!(g_max > -INFINITY)) g_max = 0.0f;

            float wt[S];
            float total = 0.0f;
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                wt[s] = (l_s[s] > 0.0f) ? hw_exp2(m_s[s] - g_max) : 0.0f;
                total += l_s[s] * wt[s];
            }

            // Wait once for all S MALL loads of row r, then reduce!
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            float acc_d = 0.0f;
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                float v = ov[s];
                asm volatile("" : "+v"(v));
                acc_d += v * wt[s];
            }
            const float inv = (total > 0.0f) ? (v_sc * exact_rcp(total)) : 0.0f;
            finalize_and_store(acc_d * inv, 0, r, d);
        }
    }
}

#define DEFINE_KERNEL(QG, W, S, PG, NG)                                                           \
    extern "C" __global__ __launch_bounds__(W * 64) void                                          \
    muse_swa_verify_qg##QG##_w##W##_s##S##_pg##PG##_ng##NG(FusedSwaArgs args) {                   \
        swa_verify_fused_impl<QG, W, S, PG, NG>(args);                                            \
    }

#define DEFINE_FOR_QGWS(QG, W, S) \
    DEFINE_KERNEL(QG, W, S, 0, 0) \
    DEFINE_KERNEL(QG, W, S, 0, 1) \
    DEFINE_KERNEL(QG, W, S, 1, 0) \
    DEFINE_KERNEL(QG, W, S, 1, 1)

// Pure in-WG split-K (S=1, zero global partials)
DEFINE_FOR_QGWS(4, 8, 1)
DEFINE_FOR_QGWS(2, 4, 1)
DEFINE_FOR_QGWS(2, 8, 1)
DEFINE_FOR_QGWS(1, 4, 1)
DEFINE_FOR_QGWS(1, 8, 1)

// Cross-WG split-K with parallel non-serialized SC1=1 MALL reduction (1 launch!)
DEFINE_FOR_QGWS(4, 16, 2)
DEFINE_FOR_QGWS(4, 16, 4)
DEFINE_FOR_QGWS(4, 8, 8)
