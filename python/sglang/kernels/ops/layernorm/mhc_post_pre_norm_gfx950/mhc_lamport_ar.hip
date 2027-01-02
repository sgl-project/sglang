// mhc_lamport_ar.hip -- gfx950 fused TP8 Lamport All-Reduce + mHC sublayer boundary
// (hc_mult=4, hidden_size=4096, bf16, 1 <= M <= 256).
//
// Fuses 8-GPU lossless BF16 Lamport All-Reduce (one-shot for M<=3, two-shot for 4<=M<=256)
// with hc_post + hc_pre + Sinkhorn + RMSNorm in a single HIP kernel:
//   - Pushes x_partial to remote peers' uncached Lamport inboxes at cycle 0.
//   - Overlaps non-blocking hc_fn VGPR preload, global_load_lds res/coef/norm_w DMAs,
//     and XCD-L2 flag preload behind xGMI flight time.
//   - Sums 8 ranks in exact rank order 0..7 -> single BF16 round (bit-exact to AITER
//     lamportAllReduce) and runs bit-exact write_back -> swizzled LDS (zero bank conflicts).
//   - Computes 24 mixing dots + 4x4 Gram matrix with 4x4x4 BF16 MFMA, incremental XCD-L2
//     trade (2-word launch key), overlapped Lamport sentinel re-arm & res_out NT stores,
//     and parallel collapse || 20-iteration Sinkhorn mixes.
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
typedef short i16x4 __attribute__((ext_vector_type(4)));

static constexpr int H = 4096, HC = 4, MIX = 24, SET = 4;
static constexpr int NGPUS = 8, LAMPORT_BUFS = 3;
static constexpr int SUM_QUADS = 10;
static constexpr int SUM_FLOATS = 40;

struct Args {
    const uint16_t* x_partial;
    const uint16_t* res;
    const float* h_post;
    const float* h_res;
    const uint16_t* fn;  // [256, 3, 64, 8] bf16 (G-independent flat 4x4x4 layout!)
    const float* scale;
    const float* base;
    const uint16_t* norm_w;
    uint16_t* res_out;
    uint16_t* layer_input;
    float* post_mix;
    float* comb_mix;
    float* box;          // [MAX_TEAMS, G, 4 * 40]
    u64* flags;          // [MAX_TEAMS, G, 2] (2-word key per part)
    u32* round_counter;  // [MAX_TEAMS * G]
    u64 peer_inboxes[8];
    int32_t m, n_teams, iters, rank, max_slot_packs;
    float rms_eps, hc_eps, norm_eps, post_mult;
};
static_assert(sizeof(Args) == 224, "Args ABI drift");

DEV void fence() {
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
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
template <int D> DEV float rot_quads(float x) { return dpp<0x120 + 16 - 4 * D>(x); }
DEV float sum_quad(float x) { x += rot<2>(x); return x + rot<1>(x); }
DEV float sum_quads(float x) { x += rot_quads<2>(x); return x + rot_quads<1>(x); }

template <int L> DEV float swap_sum_ab(float a, float b) {
    if constexpr (L == 32) {
        const auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(a), __float_as_uint(b), false, false);
        return __uint_as_float(r[0]) + __uint_as_float(r[1]);
    } else {
        const auto r = __builtin_amdgcn_permlane16_swap(__float_as_uint(a), __float_as_uint(b), false, false);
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

DEV f32x4 mfma4(u32x2 a, u32x2 b, f32x4 c) {
    return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(i16x4, a), __builtin_bit_cast(i16x4, b), c, 0, 0, 0);
}

DEV u32 lamport_sentinel_mask(u32 w) {
    const u32 x = ~w;
    const u32 tmp = ((x & 0x7fff7fffu) + 0x7fff7fffu) | x;
    return (tmp & 0x80008000u) ^ 0x80008000u;
}
DEV u32 lamport_canon(u32 w) { return w ^ lamport_sentinel_mask(w); }
DEV u32x4 lamport_poll(const u32x4* ptr) {
    u32x4 v;
    u32 mask;
    do {
        asm volatile("" ::: "memory");
        v = __builtin_nontemporal_load(ptr);
        mask = lamport_sentinel_mask(v[0]) | lamport_sentinel_mask(v[1]) |
               lamport_sentinel_mask(v[2]) | lamport_sentinel_mask(v[3]);
    } while (mask != 0);
    return v;
}

extern "C" __device__ uint64_t dispatch_id() __asm__("llvm.amdgcn.dispatch.id");

// Exact 2-word launch key from mhc_post_pre_norm.hip: uniquely identifies every
// dispatch on every queue & XCD (including across HIP graph replays).
DEV u64 launch_key_word(int word) {
    int xcd;
    asm("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcd));
    return word ? ((u64)__builtin_amdgcn_queue_ptr() | (u64)(xcd & 15)) : dispatch_id();
}

DEV u64 load_l2_u64(const u64* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
DEV f32x4 load_l2_f32x4(const f32x4* p) {
    const u64* q = (const u64*)p;
    const f32x2 a = __builtin_bit_cast(f32x2, load_l2_u64(q));
    const f32x2 b = __builtin_bit_cast(f32x2, load_l2_u64(q + 1));
    return f32x4{a.x, a.y, b.x, b.y};
}
DEV void dma16(const void* src, void* dst) {
    __builtin_amdgcn_global_load_lds((void*)src, dst, 16, 0, 0);
}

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

template <int G, bool TWO_SHOT>
DEV void fused_lamport_mhc_impl(Args a) {
    static constexpr int W = 8;
    static constexpr int COLS_WG = H / G;                   // 256 (G=16), 512 (G=8), 1024 (G=4)
    static constexpr int PACKS_ROW = COLS_WG / 8;           // 32  (G=16), 64  (G=8), 128  (G=4)
    static constexpr int TOTAL_PACKS = SET * PACKS_ROW;     // 128 (G=16), 256 (G=8), 512  (G=4)
    static constexpr int CHUNK_PACKS = TOTAL_PACKS / NGPUS; // 16  (G=16), 32  (G=8), 64   (G=4)
    static constexpr int P_LANE = TOTAL_PACKS / 64;         // 2   (G=16), 4   (G=8), 8    (G=4)
    static constexpr int COL_W = COLS_WG / W;
    static constexpr int CHUNKS_W = COL_W / 16;

    const int team = blockIdx.x % a.n_teams;
    const int part = blockIdx.x / a.n_teams;
    const int row0 = team * SET;
    if (row0 >= a.m) return;

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int peer = (a.rank + wave) & 7;
    const int wg_col0 = part * COLS_WG;
    const int bid = team * G + part;
    const int n_valid = (a.m - row0 < SET) ? (a.m - row0) : SET;

    const u32 round = a.round_counter[bid];
    const u32 rearm = (round + 2u) % LAMPORT_BUFS;
    const size_t buf_packs = (size_t)NGPUS * a.max_slot_packs;
    const size_t inbox_packs = (size_t)LAMPORT_BUFS * buf_packs;
    const size_t my_slot_base = (size_t)bid * (TWO_SHOT ? CHUNK_PACKS : TOTAL_PACKS);

    u32x4* self_rs = (u32x4*)a.peer_inboxes[a.rank];
    u32x4* peer_rs = (u32x4*)a.peer_inboxes[peer];
    u32x4* self_ag = self_rs + inbox_packs;
    u32x4* peer_ag = peer_rs + inbox_packs;

    const auto sw_u4 = [](int r, int h, int c_u4) -> int {
        return c_u4 ^ (((r * 4 + h) & 7) & (PACKS_ROW - 1));
    };
    const auto sw_u2 = [](int r, int h, int c_u2) -> int {
        const int c4 = c_u2 >> 1, lo = c_u2 & 1;
        return ((c4 ^ (((r * 4 + h) & 7) & (PACKS_ROW - 1))) << 1) | lo;
    };

    struct Lds {
        union {
            u32x4 x_ranks[NGPUS][P_LANE][64];
            struct {
                u32x4 rs_data[NGPUS][CHUNK_PACKS];
                u32x4 x_out[TOTAL_PACKS];
            } ts;
        } xbuf;
        u32x4 res_in[SET][HC][PACKS_ROW];
        u32x4 s_out[SET][HC][PACKS_ROW];
        u32x4 norm_w[PACKS_ROW];
        f32x4 hp[SET];
        f32x4 hr[SET][HC];
        union {
            float part_sum[W][SET][SUM_FLOATS];
            f32x4 part_q[W][SET][SUM_QUADS];
        };
        union {
            float total[SET][SUM_FLOATS];
            f32x4 total_q[SET][SUM_QUADS];
        };
        float pre[SET][HC];
        float norm[SET];
        float base[MIX];
        float scale[3];
        char unused[1024];
    };
    __shared__ __align__(16) Lds lds;

    // ========== STEP 1: IMMEDIATE xGMI PUSH ==========
    if constexpr (!TWO_SHOT) {
#pragma unroll
        for (int p = 0; p < P_LANE; ++p) {
            const int pl = p * 64 + lane, r_loc = pl / PACKS_ROW, c_u4 = pl % PACKS_ROW;
            if (row0 + r_loc < a.m) {
                u32x4 pv = *(const u32x4*)(a.x_partial + (size_t)(row0 + r_loc) * H + wg_col0 + c_u4 * 8);
#pragma unroll
                for (int j = 0; j < 4; ++j) pv[j] = lamport_canon(pv[j]);
                if (wave != 0)
                    __builtin_nontemporal_store(pv, peer_rs + (size_t)round * buf_packs + (size_t)a.rank * a.max_slot_packs + my_slot_base + pl);
                else
                    lds.xbuf.x_ranks[a.rank][p][lane] = pv;
            }
        }
    } else {
        if (lane < CHUNK_PACKS) {
            const int pl = peer * CHUNK_PACKS + lane, r_loc = pl / PACKS_ROW, c_u4 = pl % PACKS_ROW;
            const int rc = (row0 + r_loc < a.m) ? (row0 + r_loc) : (a.m - 1);
            u32x4 pv = *(const u32x4*)(a.x_partial + (size_t)rc * H + wg_col0 + c_u4 * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) pv[j] = lamport_canon(pv[j]);
            if (wave != 0)
                __builtin_nontemporal_store(pv, peer_rs + (size_t)round * buf_packs + (size_t)a.rank * a.max_slot_packs + my_slot_base + lane);
            else
                lds.xbuf.ts.rs_data[a.rank][lane] = pv;
        }
    }

    // ========== STEP 2: NON-BLOCKING PRELOAD (hc_fn, res DMA, coefs, norm_w, L2 flags) ==========
    u32x4 w_reg[CHUNKS_W][3];
    const u32x4* fn_ptr = (const u32x4*)a.fn + ((((size_t)part * W + wave) * CHUNKS_W) * 3) * 64;
#pragma unroll
    for (int cw = 0; cw < CHUNKS_W; ++cw)
#pragma unroll
        for (int u = 0; u < 3; ++u)
            w_reg[cw][u] = fn_ptr[(cw * 3 + u) * 64 + lane];

    {
        constexpr int RES_DMAS = (SET * HC * PACKS_ROW) / 64;
        constexpr int DMAS_PER_WAVE = (RES_DMAS + W - 1) / W;
#pragma unroll
        for (int d = 0; d < DMAS_PER_WAVE; ++d) {
            const int blk64 = d * W + wave;
            if (blk64 < RES_DMAS) {
                const int idx = blk64 * 64 + lane;
                const int r_loc = idx / (HC * PACKS_ROW), rem = idx % (HC * PACKS_ROW);
                const int h = rem / PACKS_ROW, c_u4 = rem % PACKS_ROW;
                const int rc = (row0 + r_loc < a.m) ? (row0 + r_loc) : (a.m - 1);
                dma16(a.res + ((size_t)rc * HC + h) * H + wg_col0 + c_u4 * 8, ((u32x4*)lds.res_in) + blk64 * 64);
            }
        }
        if (wave == 0 && lane < SET) {
            dma16(a.h_post + ((row0 + lane < a.m) ? (row0 + lane) : (a.m - 1)) * HC, lds.hp);
        } else if (wave == 1 && lane < SET * HC) {
            const int r_loc = lane >> 2, h = lane & 3;
            dma16(a.h_res + (((row0 + r_loc < a.m) ? (row0 + r_loc) : (a.m - 1)) * HC + h) * HC, lds.hr);
        } else if (wave == 2) {
            if (lane < PACKS_ROW) dma16(a.norm_w + wg_col0 + lane * 8, lds.norm_w);
            if constexpr (PACKS_ROW > 64) dma16(a.norm_w + wg_col0 + (64 + lane) * 8, lds.norm_w + 64);
        } else if (wave == 3 && lane < MIX + 3) {
            __builtin_amdgcn_global_load_lds((void*)(lane < MIX ? a.base + lane : a.scale + (lane - MIX)), (void*)lds.base, 4, 0, 0);
        } else if (wave == 4 && lane < 2 * G) {
            __builtin_amdgcn_global_load_lds((void*)(a.flags + (size_t)team * G * 2 + lane), (void*)lds.unused, 4, 0, 0);
        }
    }
    fence();

    // ========== STEP 3: xGMI POLL (+ AG HOP FOR TWO-SHOT) ==========
    if constexpr (!TWO_SHOT) {
        if (wave != 0) {
#pragma unroll
            for (int p = 0; p < P_LANE; ++p) {
                const int pl = p * 64 + lane;
                if (row0 + pl / PACKS_ROW < a.m)
                    lds.xbuf.x_ranks[peer][p][lane] = lamport_poll(
                        self_rs + (size_t)round * buf_packs + (size_t)peer * a.max_slot_packs + my_slot_base + pl);
            }
        }
        wait_vm<0>();
        lds_barrier();
    } else {
        if (wave != 0 && lane < CHUNK_PACKS)
            lds.xbuf.ts.rs_data[peer][lane] = lamport_poll(
                self_rs + (size_t)round * buf_packs + (size_t)peer * a.max_slot_packs + my_slot_base + lane);
        lds_barrier();

        if (lane < CHUNK_PACKS) {
            f32x2 acc[4];
            {
                const u32x4 r0 = lds.xbuf.ts.rs_data[0][lane];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] = unpack(r0[j]);
            }
#pragma unroll
            for (int rk = 1; rk < NGPUS; ++rk) {
                const u32x4 rr = lds.xbuf.ts.rs_data[rk][lane];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] += unpack(rr[j]);
            }
            u32x4 sum_v;
#pragma unroll
            for (int j = 0; j < 4; ++j) sum_v[j] = pack(acc[j]);
            if (wave == 0) {
                lds.xbuf.ts.x_out[a.rank * CHUNK_PACKS + lane] = sum_v;
            } else {
                u32x4 send_v;
#pragma unroll
                for (int j = 0; j < 4; ++j) send_v[j] = lamport_canon(sum_v[j]);
                __builtin_nontemporal_store(send_v, peer_ag + (size_t)round * buf_packs + (size_t)a.rank * a.max_slot_packs + my_slot_base + lane);
                lds.xbuf.ts.x_out[peer * CHUNK_PACKS + lane] = lamport_poll(
                    self_ag + (size_t)round * buf_packs + (size_t)peer * a.max_slot_packs + my_slot_base + lane);
            }
        }
        wait_vm<0>();
        lds_barrier();
    }

    // ========== STEP 4: BIT-EXACT write_back -> SWIZZLED lds.s_out ==========
    if (wave < P_LANE) {
        const int p = wave, pl = p * 64 + lane, r_loc = pl / PACKS_ROW, c_u4 = pl % PACKS_ROW;
        if (row0 + r_loc < a.m) {
            u32x4 x_sum;
            if constexpr (!TWO_SHOT) {
                f32x2 acc[4];
                {
                    const u32x4 r0 = lds.xbuf.x_ranks[0][p][lane];
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] = unpack(r0[j]);
                }
#pragma unroll
                for (int rk = 1; rk < NGPUS; ++rk) {
                    const u32x4 rr = lds.xbuf.x_ranks[rk][p][lane];
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += unpack(rr[j]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) x_sum[j] = pack(acc[j]);
            } else {
                x_sum = lds.xbuf.ts.x_out[pl];
            }
            float post[HC], comb[HC][HC];
            const f32x4 hp_v = lds.hp[r_loc];
#pragma unroll
            for (int h = 0; h < HC; ++h) post[h] = hp_v[h];
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                const f32x4 hr_v = lds.hr[r_loc][h];
#pragma unroll
                for (int w = 0; w < HC; ++w) comb[h][w] = hr_v[w];
            }
            u32x4 rv[HC];
#pragma unroll
            for (int h = 0; h < HC; ++h) rv[h] = lds.res_in[r_loc][h][c_u4];
            u32x4 sv[HC];
            write_back8(post, comb, x_sum, rv, sv);
#pragma unroll
            for (int h = 0; h < HC; ++h) lds.s_out[r_loc][h][sw_u4(r_loc, h, c_u4)] = sv[h];
        }
    }
    lds_barrier();

    // ========== STEP 5: ZERO-CONFLICT REGISTER-RESIDENT 4x4x4 MFMA (DOTS + GRAM) ==========
    {
        const int r = lane & 3, blk = lane >> 2, h_m = blk >> 2, c4 = blk & 3;
        const int r_g = lane >> 4, c4_g = (lane >> 2) & 3, h_g = lane & 3;
        f32x4 dot[6] = {};
        f32x4 gram = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
        for (int cw = 0; cw < CHUNKS_W; ++cw) {
            const int c_u2_base = (wave * COL_W + cw * 16) >> 2;
            const u32x2 xv = ((const u32x2*)lds.s_out[r][h_m])[sw_u2(r, h_m, c_u2_base + c4)];
            const u32x2 gv = ((const u32x2*)lds.s_out[r_g][h_g])[sw_u2(r_g, h_g, c_u2_base + c4_g)];
            gram = mfma4(gv, gv, gram);
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                dot[2 * u] = mfma4(xv, w_reg[cw][u].xy, dot[2 * u]);
                dot[2 * u + 1] = mfma4(xv, w_reg[cw][u].zw, dot[2 * u + 1]);
            }
        }

        float u_dot[6], u_gr[4];
#pragma unroll
        for (int q = 0; q < 6; ++q) {
            u_dot[q] = swap_sum_ab<16>(swap_sum_ab<32>(dot[q][0], dot[q][2]),
                                       swap_sum_ab<32>(dot[q][1], dot[q][3]));
            u_dot[q] = sum_quads(u_dot[q]);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) u_gr[g] = sum_quads(gram[g]);

        if ((lane & 12) == 0) {
            const int rr = lane >> 4, mj = lane & 3;
#pragma unroll
            for (int q = 0; q < 6; ++q) lds.part_sum[wave][rr][q * 4 + mj] = u_dot[q];
#pragma unroll
            for (int g = 0; g < 4; ++g) lds.part_sum[wave][rr][24 + g * 4 + mj] = u_gr[g];
        }
    }
    lds_barrier();

    // ========== STEP 6: INCREMENTAL XCD-LOCAL L2 TRADE (2-WORD KEY) + OVERLAPPED RE-ARM & res_out ==========
    f32x4* team_box_q = (f32x4*)(a.box + ((size_t)team * G) * (SET * SUM_FLOATS));
    f32x4* my_box_q = team_box_q + (size_t)part * (SET * SUM_QUADS);
    f32x4 own_q = {0.f, 0.f, 0.f, 0.f};
    if (wave == 0 && lane < n_valid * SUM_QUADS) {
        const int r = lane / SUM_QUADS, q = lane % SUM_QUADS;
        own_q = (lds.part_q[0][r][q] + lds.part_q[1][r][q]) +
                (lds.part_q[2][r][q] + lds.part_q[3][r][q]) +
                (lds.part_q[4][r][q] + lds.part_q[5][r][q]) +
                (lds.part_q[6][r][q] + lds.part_q[7][r][q]);
        my_box_q[r * SUM_QUADS + q] = own_q;
    }

    const u64 key_w = launch_key_word(lane & 1);
    u64* team_flags = a.flags + (size_t)team * G * 2;
    if (wave == 0) {
        wait_vm<0>();
        if (lane < 2) team_flags[part * 2 + lane] = key_w;
        if (lane == 0) a.round_counter[bid] = (round + 1u) % LAMPORT_BUFS;
    }

    // Overlapped sentinel re-arm + res_out NT stores (waves 1..7) while wave 0 runs incremental trade!
    if (wave != 0) {
        const u32x4 sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
        if constexpr (!TWO_SHOT) {
#pragma unroll
            for (int p = 0; p < P_LANE; ++p) {
                const int pl = p * 64 + lane;
                __builtin_nontemporal_store(sentinel,
                    self_rs + (size_t)rearm * buf_packs + (size_t)peer * a.max_slot_packs + my_slot_base + pl);
            }
        } else if (lane < CHUNK_PACKS) {
            const size_t roff = (size_t)rearm * buf_packs + (size_t)peer * a.max_slot_packs + my_slot_base + lane;
            __builtin_nontemporal_store(sentinel, self_rs + roff);
            __builtin_nontemporal_store(sentinel, self_ag + roff);
        }
#pragma unroll
        for (int p = wave - 1; p < P_LANE; p += W - 1) {
            const int pl = p * 64 + lane, r_loc = pl / PACKS_ROW, c_u4 = pl % PACKS_ROW;
            const int row = row0 + r_loc;
            if (row < a.m) {
#pragma unroll
                for (int h = 0; h < HC; ++h)
                    __builtin_nontemporal_store(lds.s_out[r_loc][h][sw_u4(r_loc, h, c_u4)],
                        (u32x4*)(a.res_out + ((size_t)row * HC + h) * H + wg_col0 + c_u4 * 8));
            }
        }
    }

    if (wave == 0) {
        asm volatile("s_setprio 3");
        f32x4 vals[G];
#pragma unroll
        for (int q = 0; q < G; ++q) vals[q] = own_q;
        constexpr u32 ALL_EVEN = 0x55555555u >> (32 - 2 * G);
        u32 have = 1u << (2 * part);
        const u64* fp = team_flags + ((lane >> 1) % G) * 2 + (lane & 1);
        const int my_off = (lane < n_valid * SUM_QUADS) ? lane : 0;
        while (have != ALL_EVEN) {
            const u32 same = (u32)__builtin_amdgcn_ballot_w64(load_l2_u64(fp) == key_w);
            const u32 seen = same & (same >> 1) & ALL_EVEN & ~have;
            if (seen) {
#pragma unroll
                for (int q = 0; q < G; ++q) {
                    if ((seen >> (2 * q)) & 1u)
                        vals[q] = load_l2_f32x4(team_box_q + (size_t)q * (SET * SUM_QUADS) + my_off);
                }
                have |= seen;
            }
        }
        if (lane < n_valid * SUM_QUADS) {
            f32x4 acc = vals[0];
#pragma unroll
            for (int q = 1; q < G; ++q) acc += vals[q];
            lds.total_q[lane / SUM_QUADS][lane % SUM_QUADS] = acc;
        }
        fence();
        if (lane < n_valid * HC) {
            const int r = lane >> 2, k = lane & 3;
            const float* tot = lds.total[r];
            const float diag_sum = tot[24 + 0] + tot[24 + 5] + tot[24 + 10] + tot[24 + 15];
            const float rms = rsqrt(diag_sum * (1.f / (HC * H)) + a.rms_eps);
            const float p = sigmoid(tot[k] * rms * lds.scale[0] + lds.base[k]) + a.hc_eps;
            lds.pre[r][k] = p;
            float p_vec[4];
            p_vec[k] = p;
            p_vec[(k + 1) & 3] = rot<1>(p);
            p_vec[(k + 2) & 3] = rot<2>(p);
            p_vec[(k + 3) & 3] = rot<3>(p);
            float t = 0.f;
#pragma unroll
            for (int h = 0; h < HC; ++h) t += tot[24 + h * 4 + k] * p_vec[h];
            const float qsum = sum_quad(p * t);
            if (k == 0) lds.norm[r] = rsqrt(qsum * (1.f / H) + a.norm_eps);
        }
    }
    lds_barrier();

    // ========== STEP 7: COLLAPSE || PARALLEL SINKHORN MIXES ==========
    if (wave < P_LANE) {
        const int pl = wave * 64 + lane, r_loc = pl / PACKS_ROW, c_u4 = pl % PACKS_ROW;
        const int row = row0 + r_loc;
        if (row < a.m) {
            const float p0 = lds.pre[r_loc][0], p1 = lds.pre[r_loc][1], p2 = lds.pre[r_loc][2], p3 = lds.pre[r_loc][3];
            const float nm = lds.norm[r_loc];
            const u32x4 s0 = lds.s_out[r_loc][0][sw_u4(r_loc, 0, c_u4)];
            const u32x4 s1 = lds.s_out[r_loc][1][sw_u4(r_loc, 1, c_u4)];
            const u32x4 s2 = lds.s_out[r_loc][2][sw_u4(r_loc, 2, c_u4)];
            const u32x4 s3 = lds.s_out[r_loc][3][sw_u4(r_loc, 3, c_u4)];
            const u32x4 nw = lds.norm_w[c_u4];
            u32x4 ov;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f32x2 y = unpack(s0[j]) * p0;
                y = fma2(unpack(s1[j]), p1, y);
                y = fma2(unpack(s2[j]), p2, y);
                y = fma2(unpack(s3[j]), p3, y);
                ov[j] = pack(unpack(pack(y)) * unpack(nw[j]) * nm);
            }
            __builtin_nontemporal_store(ov, (u32x4*)(a.layer_input + (size_t)row * H + wg_col0 + c_u4 * 8));
        }
    }
    if ((P_LANE == W ? (wave == 0) : (wave == P_LANE)) && part == 0 && lane < n_valid * HC) {
        const int r = lane >> 2, k = lane & 3;
        const int row = row0 + r;
        const float* tot = lds.total[r];
        const float diag_sum = tot[24 + 0] + tot[24 + 5] + tot[24 + 10] + tot[24 + 15];
        const float rms = rsqrt(diag_sum * (1.f / (HC * H)) + a.rms_eps);
        const float post_v = sigmoid(tot[HC + k] * rms * lds.scale[1] + lds.base[HC + k]) * a.post_mult;
        float ar[HC], top = -INFINITY;
#pragma unroll
        for (int d = 0; d < HC; ++d) {
            const int m_idx = 2 * HC + HC * k + ((k + d) & 3);
            ar[d] = tot[m_idx] * rms * lds.scale[2] + lds.base[m_idx];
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

extern "C" __global__ void __launch_bounds__(512, 1) mhc_lamport_1s_g16(Args a) { fused_lamport_mhc_impl<16, false>(a); }
extern "C" __global__ void __launch_bounds__(512, 1) mhc_lamport_2s_g16(Args a) { fused_lamport_mhc_impl<16, true>(a); }
extern "C" __global__ void __launch_bounds__(512, 1) mhc_lamport_2s_g8(Args a)  { fused_lamport_mhc_impl<8, true>(a); }
extern "C" __global__ void __launch_bounds__(512, 1) mhc_lamport_2s_g4(Args a)  { fused_lamport_mhc_impl<4, true>(a); }
