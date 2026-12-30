// mhc_prefill_2l.hip -- gfx950 two-launch register-resident hc_fn prefill kernels
// for mHC sublayer boundaries (hc_mult=4, hidden_size=4096, bf16, 2048 <= M <= 16384).
//
// Kernel 1 (k1_g8_w8_a1): G=8 column parts (512 cols/WG, 8 waves x 64 cols/wave).
//   Each wave loads its 1/64 slice of hc_fn ONCE into 64 VGPRs and streams 16-row
//   tiles with coalesced 1024 B/row global_load_lds (sc0) DMAs, bit-exact write_back,
//   NT stores of res_out, and 16x16x32 BF16 MFMA dots + Gram partials written
//   contiguously to partials[part, row, 36]. Zero cross-WG sync, zero register spills.
//
// Kernel 2 (k2_g8_r4): 4 rows/WG (256 threads). Preloads norm_w once into VGPRs,
//   reduces the 8 partials per row, runs 20-iter Sinkhorn for post_mix & comb_mix,
//   and streams res_out -> collapsed RMSNorm -> NT store layer_input at ~5.6 TB/s.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define DEV_M __device__ __forceinline__
#define DEV static DEV_M

typedef uint32_t u32;
typedef uint64_t u64;
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));

static constexpr int H = 4096, HC = 4, MIX = 24;
static constexpr int STRIDE_SUM = 36;
static constexpr int QUADS_ROW = 9;

struct Args1 {
    const uint16_t* x;
    const uint16_t* res;
    const float* h_post;
    const float* h_res;
    const uint16_t* fn;  // [G=8, W=8, KCHUNKS=2, 2, HC=4, 64, 8] bf16
    uint16_t* res_out;
    float* partials;     // [G=8, M, 36]
    int32_t m, n_strips;
};
static_assert(sizeof(Args1) == 64, "Args1 ABI drift");

struct Args2 {
    const uint16_t* res_out;
    const float* partials;  // [G=8, M, 36]
    const float* scale;
    const float* base;
    const uint16_t* norm_w;
    uint16_t* layer_input;
    float* post_mix;
    float* comb_mix;
    int32_t m, iters;
    float rms_eps, hc_eps, norm_eps, post_mult;
};
static_assert(sizeof(Args2) == 88, "Args2 ABI drift");

template <int N = 0> DEV void wait_vm() { asm volatile("s_waitcnt vmcnt(%0)" :: "n"(N) : "memory"); }
DEV void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}
DEV f32x2 unpack(u32 v) { return f32x2{__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)}; }
DEV u32 pack(f32x2 v) {
    u32 r;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(v.x), "v"(v.y));
    return r;
}
DEV f32x2 fma2(f32x2 a, float b, f32x2 c) { return __builtin_elementwise_fma(a, f32x2{b, b}, c); }
DEV float rcp(float x) { return __builtin_amdgcn_rcpf(x); }
DEV float rsqrt(float x) { return __builtin_amdgcn_rsqf(x); }
DEV float sigmoid(float x) { return rcp(1.0f + __expf(-x)); }

template <int CTRL> DEV float dpp(float x) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(x), CTRL, 0xf, 0xf, true));
}
template <int D> DEV float rot(float x) { return dpp<(D == 1 ? 0x39 : D == 2 ? 0x4e : 0x93)>(x); }
DEV float sum_quad(float x) { x += rot<2>(x); return x + rot<1>(x); }
template <int L> DEV float swap_sum(float a) {
    if constexpr (L == 32) {
        const auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(a), __float_as_uint(a), false, false);
        return __uint_as_float(r[0]) + __uint_as_float(r[1]);
    } else {
        const auto r = __builtin_amdgcn_permlane16_swap(__float_as_uint(a), __float_as_uint(a), false, false);
        return __uint_as_float(r[0]) + __uint_as_float(r[1]);
    }
}

#define ROT_DOT(s, x, k0, k1, k2, k3) \
    "s_nop 0\n\tv_mul_f32_e32 " s ", " x ", " k0 "\n\t" \
    "v_fmac_f32_dpp " s ", " x ", " k1 " quad_perm:[1,2,3,0] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp " s ", " x ", " k2 " quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp " s ", " x ", " k3 " quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf\n\t"

DEV void sinkhorn_scale(const float (&r)[HC], const float (&c)[HC], int n, float& u, float& v) {
#pragma unroll 4
    for (int i = 0; i < n; ++i)
        asm(ROT_DOT("%0", "%1", "%2", "%3", "%4", "%5") "v_rcp_f32_e32 %0, %0\n\t"
            ROT_DOT("%1", "%0", "%6", "%7", "%8", "%9") "v_rcp_f32_e32 %1, %1"
            : "=&v"(u), "+&v"(v)
            : "v"(r[0]), "v"(r[1]), "v"(r[2]), "v"(r[3]), "v"(c[0]), "v"(c[1]), "v"(c[2]), "v"(c[3]));
    asm("s_nop 1" : "+v"(u), "+v"(v));
}

DEV void dma16_sc0(const void* src, void* dst) {
    __builtin_amdgcn_global_load_lds((void*)src, dst, 16, 0, 1);
}

static constexpr int GRAM_IDX[4][4] = {
    {0, 1, 2, 3}, {1, 4, 5, 6}, {2, 5, 7, 8}, {3, 6, 8, 9},
};

DEV void write_back8(const float (&post)[HC], const float (&comb)[HC][HC], u32x4 x, const u32x4 (&res)[HC], u32x4 (&s)[HC]) {
#pragma clang fp contract(off)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const f32x2 xf = unpack(x[j]);
        f32x2 rf[HC];
#pragma unroll
        for (int h = 0; h < HC; ++h) rf[h] = unpack(res[h][j]);
#pragma unroll
        for (int w = 0; w < HC; ++w) {
            f32x2 acc = fma2(xf, post[w], rf[0] * comb[0][w]);
#pragma unroll
            for (int h = 1; h < HC; ++h) acc = fma2(rf[h], comb[h][w], acc);
            s[w][j] = pack(acc);
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) k1_g8_w8_a1(Args1 a) {
    static constexpr int G = 8, W = 8;
    static constexpr int COL_WG = H / G;         // 512
    static constexpr int COL_W = COL_WG / W;     // 64
    static constexpr int KCHUNKS = COL_W / 32;   // 2
    static constexpr int U4_WG = COL_WG / 8;     // 64
    static constexpr int IO_PASSES = 16 / W;     // 2
    static constexpr int NTHREADS = W * 64;      // 512

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int strip = blockIdx.x % a.n_strips;
    const int part = blockIdx.x / a.n_strips;
    const int wg_col0 = part * COL_WG;

    const int io_c_u4 = lane;
    const int io_col = wg_col0 + io_c_u4 * 8;
    const int m_lane = lane & 15;
    const int k_grp = lane >> 4;
    const int mfma_u4_base = wave * (KCHUNKS * 4);

    struct Lds {
        union {
            u32x4 s[HC][16][U4_WG];
            float part_sum[W][16][STRIDE_SUM];
            f32x4 part_q[W][16][QUADS_ROW];
        };
        f32x4 hp[16];
        f32x4 hr[16][HC];
    };
    __shared__ __align__(16) Lds lds;

    bf16x8 w_reg[KCHUNKS][2][HC];
    const size_t fn_base = (((size_t)part * W + wave) * KCHUNKS) * (2 * HC * 64);
    const u32x4* fn_ptr = (const u32x4*)a.fn + fn_base;
#pragma unroll
    for (int kc = 0; kc < KCHUNKS; ++kc)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                u32x4 v = fn_ptr[((kc * 2 + nt) * HC + h) * 64 + lane];
                w_reg[kc][nt][h] = __builtin_bit_cast(bf16x8, v);
            }

    const int total_tiles = (a.m + 15) >> 4;
    const int t_per = (total_tiles + a.n_strips - 1) / a.n_strips;
    const int t0 = strip * t_per;
    int t1 = t0 + t_per;
    if (t1 > total_tiles) t1 = total_tiles;

    f32x4* part_out_base = (f32x4*)(a.partials + (size_t)part * a.m * STRIDE_SUM);

    for (int t = t0; t < t1; ++t) {
        const int row0 = t * 16;

        if (threadIdx.x < 16 * 5) {
            const int r = threadIdx.x / 5, k = threadIdx.x % 5;
            const int rc = (row0 + r < a.m) ? (row0 + r) : (a.m - 1);
            if (k == 0)
                lds.hp[r] = *(const f32x4*)(a.h_post + rc * HC);
            else
                lds.hr[r][k - 1] = *(const f32x4*)(a.h_res + (rc * HC + (k - 1)) * HC);
        }

        u32x4 xv_all[IO_PASSES];
#pragma unroll
        for (int p = 0; p < IO_PASSES; ++p) {
            const int r16 = p * W + wave;
            const int rc = (row0 + r16 < a.m) ? (row0 + r16) : (a.m - 1);
#pragma unroll
            for (int h = 0; h < HC; ++h)
                dma16_sc0(a.res + ((size_t)rc * HC + h) * H + io_col, &lds.s[h][r16][0]);
            xv_all[p] = *(const u32x4*)(a.x + (size_t)rc * H + io_col);
        }
        wait_vm<0>();
        lds_barrier();

#pragma unroll
        for (int p = 0; p < IO_PASSES; ++p) {
            const int r16 = p * W + wave;
            const int row = row0 + r16;
            float post[HC], comb[HC][HC];
            const f32x4 hp_v = lds.hp[r16];
#pragma unroll
            for (int h = 0; h < HC; ++h) post[h] = hp_v[h];
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                const f32x4 hr_v = lds.hr[r16][h];
#pragma unroll
                for (int w = 0; w < HC; ++w) comb[h][w] = hr_v[w];
            }
            u32x4 rv[HC];
#pragma unroll
            for (int h = 0; h < HC; ++h) rv[h] = lds.s[h][r16][io_c_u4];
            u32x4 sv[HC];
            write_back8(post, comb, xv_all[p], rv, sv);
            const int sw_c = io_c_u4 ^ (r16 & 7);
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                lds.s[h][r16][sw_c] = sv[h];
                if (row < a.m) {
                    __builtin_nontemporal_store(sv[h], (u32x4*)(a.res_out + ((size_t)row * HC + h) * H + io_col));
                }
            }
        }
        lds_barrier();

        f32x4 dot0 = {0.f, 0.f, 0.f, 0.f}, dot1 = {0.f, 0.f, 0.f, 0.f};
        float gram[10] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kc = 0; kc < KCHUNKS; ++kc) {
            const int c_u4 = (mfma_u4_base + kc * 4 + k_grp) ^ (m_lane & 7);
            u32x4 sv[HC];
#pragma unroll
            for (int h = 0; h < HC; ++h) sv[h] = lds.s[h][m_lane][c_u4];
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                bf16x8 sa = __builtin_bit_cast(bf16x8, sv[h]);
                dot0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(sa, w_reg[kc][0][h], dot0, 0, 0, 0);
                dot1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(sa, w_reg[kc][1][h], dot1, 0, 0, 0);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f32x2 sf[HC];
#pragma unroll
                for (int h = 0; h < HC; ++h) sf[h] = unpack(sv[h][j]);
                int gi = 0;
#pragma unroll
                for (int g = 0; g < HC; ++g)
#pragma unroll
                    for (int h = g; h < HC; ++h, ++gi) {
                        gram[gi] = __builtin_fmaf(sf[g].x, sf[h].x, gram[gi]);
                        gram[gi] = __builtin_fmaf(sf[g].y, sf[h].y, gram[gi]);
                    }
            }
        }
#pragma unroll
        for (int gi = 0; gi < 10; ++gi) gram[gi] = swap_sum<32>(swap_sum<16>(gram[gi]));

        lds_barrier();
        {
            const int dcol = lane & 15, drow0 = (lane >> 4) * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                lds.part_sum[wave][drow0 + r][dcol] = dot0[r];
                if (dcol < 8) lds.part_sum[wave][drow0 + r][16 + dcol] = dot1[r];
            }
            if (lane < 16)
#pragma unroll
                for (int gi = 0; gi < 10; ++gi) lds.part_sum[wave][lane][24 + gi] = gram[gi];
        }
        lds_barrier();

        for (int idx = threadIdx.x; idx < 16 * QUADS_ROW; idx += NTHREADS) {
            const int r = idx / QUADS_ROW, q = idx % QUADS_ROW;
            const int row = row0 + r;
            if (row < a.m) {
                f32x4 v = lds.part_q[0][r][q];
#pragma unroll
                for (int w = 1; w < W; ++w) v += lds.part_q[w][r][q];
                part_out_base[(size_t)row * QUADS_ROW + q] = v;
            }
        }
        lds_barrier();
    }
}

extern "C" __global__ void __launch_bounds__(256) k2_g8_r4(Args2 a) {
    static constexpr int G = 8, R_WG = 4;
    const int row0 = blockIdx.x * R_WG;
    if (row0 >= a.m) return;
    const int tid = threadIdx.x;

    __shared__ union {
        float tot[R_WG][STRIDE_SUM];
        f32x4 tot_q[R_WG][QUADS_ROW];
    } s;
    __shared__ float s_pre[R_WG][HC];
    __shared__ float s_norm[R_WG];
    __shared__ float s_base[MIX];
    __shared__ float s_scale[3];

    if (tid < MIX) s_base[tid] = a.base[tid];
    if (tid < 3) s_scale[tid] = a.scale[tid];

    const u32x4* nw = (const u32x4*)a.norm_w;
    const u32x4 nw0 = nw[tid];
    const u32x4 nw1 = nw[tid + 256];

    if (tid < R_WG * QUADS_ROW) {
        const int r = tid / QUADS_ROW, q = tid % QUADS_ROW;
        const int row = row0 + r;
        if (row < a.m) {
            const f32x4* base_p = (const f32x4*)a.partials + (size_t)row * QUADS_ROW + q;
            const size_t stride_p = (size_t)a.m * QUADS_ROW;
            f32x4 acc = base_p[0];
#pragma unroll
            for (int p = 1; p < G; ++p) acc += base_p[p * stride_p];
            s.tot_q[r][q] = acc;
        }
    }
    lds_barrier();

    if (tid < R_WG * 4) {
        const int r = tid >> 2, k = tid & 3;
        const int row = row0 + r;
        if (row < a.m) {
            const float* tot = s.tot[r];
            const float diag_sum = tot[24 + 0] + tot[24 + 4] + tot[24 + 7] + tot[24 + 9];
            const float rms = rsqrt(diag_sum * (1.f / (HC * H)) + a.rms_eps);
            const float p = sigmoid(tot[k] * rms * s_scale[0] + s_base[k]) + a.hc_eps;
            s_pre[r][k] = p;
            float p_vec[4];
            p_vec[k] = p;
            p_vec[(k + 1) & 3] = rot<1>(p);
            p_vec[(k + 2) & 3] = rot<2>(p);
            p_vec[(k + 3) & 3] = rot<3>(p);
            float t = 0.f;
#pragma unroll
            for (int h = 0; h < HC; ++h) t += tot[24 + GRAM_IDX[h][k]] * p_vec[h];
            const float qsum = sum_quad(p * t);
            if (k == 0) s_norm[r] = rsqrt(qsum * (1.f / H) + a.norm_eps);

            const float post_v = sigmoid(tot[HC + k] * rms * s_scale[1] + s_base[HC + k]) * a.post_mult;
            float ar[HC], top = -INFINITY;
#pragma unroll
            for (int d = 0; d < HC; ++d) {
                const int m_idx = 2 * HC + HC * k + ((k + d) & 3);
                ar[d] = tot[m_idx] * rms * s_scale[2] + s_base[m_idx];
                top = fmaxf(top, ar[d]);
            }
#pragma unroll
            for (int d = 0; d < HC; ++d) ar[d] = __expf(ar[d] - top);
            const float s_inv = rcp((ar[0] + ar[1]) + (ar[2] + ar[3]));
#pragma unroll
            for (int d = 0; d < HC; ++d) ar[d] = ar[d] * s_inv + a.hc_eps;
            const float ac[HC] = {ar[0], rot<1>(ar[3]), rot<2>(ar[2]), rot<3>(ar[1])};
            float u = 1.f, v = rcp((ac[0] + ac[1]) + (ac[2] + ac[3]) + a.hc_eps);
            sinkhorn_scale(ar, ac, a.iters - 1, u, v);
            a.post_mix[row * HC + k] = post_v;
            float* o = a.comb_mix + (row * HC + k) * HC;
            o[k] = ar[0] * v * u;
            o[(k + 1) & 3] = ar[1] * rot<1>(v) * u;
            o[(k + 2) & 3] = ar[2] * rot<2>(v) * u;
            o[(k + 3) & 3] = ar[3] * rot<3>(v) * u;
        }
    }
    lds_barrier();

#pragma unroll
    for (int r = 0; r < R_WG; ++r) {
        const int row = row0 + r;
        if (row >= a.m) break;
        const float p0 = s_pre[r][0], p1 = s_pre[r][1], p2 = s_pre[r][2], p3 = s_pre[r][3], nm = s_norm[r];
        const u32x4* r0 = (const u32x4*)(a.res_out + ((size_t)row * HC + 0) * H);
        const u32x4* r1 = (const u32x4*)(a.res_out + ((size_t)row * HC + 1) * H);
        const u32x4* r2 = (const u32x4*)(a.res_out + ((size_t)row * HC + 2) * H);
        const u32x4* r3 = (const u32x4*)(a.res_out + ((size_t)row * HC + 3) * H);
        u32x4* out = (u32x4*)(a.layer_input + (size_t)row * H);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const u32x4 s0 = __builtin_nontemporal_load(r0 + idx);
            const u32x4 s1 = __builtin_nontemporal_load(r1 + idx);
            const u32x4 s2 = __builtin_nontemporal_load(r2 + idx);
            const u32x4 s3 = __builtin_nontemporal_load(r3 + idx);
            const u32x4 wv = (i == 0) ? nw0 : nw1;
            u32x4 ov;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f32x2 y = unpack(s0[j]) * p0;
                y = fma2(unpack(s1[j]), p1, y);
                y = fma2(unpack(s2[j]), p2, y);
                y = fma2(unpack(s3[j]), p3, y);
                ov[j] = pack(unpack(pack(y)) * unpack(wv[j]) * nm);
            }
            __builtin_nontemporal_store(ov, out + idx);
        }
    }
}
