// mhc_post_pre_norm.hip -- gfx950 mHC sublayer boundary for hc_mult 4 and hidden size 4096 in one launch: hc_post of a sublayer output onto
// the 4 residual streams, then hc_pre of the next sublayer input (24 mixing dots, sinkhorn, collapse) and its RMSNorm.
//   A team of G workgroups (parts) of one XCD owns S sets of 4 rows. A part owns 64 / G blocks of 64 columns: it writes their new streams,
//   keeps them in LDS, takes their share of the dots and of the 4x4 Gram matrix of the streams, and collapses and normalizes them.
//   The Gram matrix gives the norm of the collapsed row before the row exists: one reduction is enough for everything.
//   Waves 0..W-1 own blocks. Wave W adds up the shares of the waves, trades them with the other parts and runs the sinkhorn (part 0).
//   The trade is an optimization, not a dependency: a part takes the share of another part from its message if that arrives in time and
//   computes it from the inputs otherwise. So a workgroup waits for a bounded time and finishes whichever others are resident.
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

struct Args {
    const uint16_t* x;       // [M, H] bf16
    const uint16_t* res;     // [M, HC, H] bf16
    const float* h_post;     // [M, HC]
    const float* h_res;      // [M, HC, HC]
    const uint16_t* fn;      // [BLOCKS, HC, 3, 64, 8] bf16, see pack_hc_fn() in __init__.py
    const float* scale;      // [3]
    const float* base;       // [MIX]
    const uint16_t* norm_w;  // [H] bf16
    uint16_t* res_out;       // [M, HC, H] bf16
    uint16_t* layer_input;   // [M, H] bf16
    float* post_mix;         // [M, HC]
    float* comb_mix;         // [M, HC, HC]
    char* box;               // scratch [teams, G, S * BOX] bytes: the messages
    int32_t m, teams, iters;  // teams: with G > 1 rounded up to a multiple of 8, so that the parts of a team are on one XCD
    float rms_eps, hc_eps, norm_eps, post_mult;
};
static_assert(sizeof(Args) == 136, "kernarg ABI drift: keep in sync with _Args in __init__.py");

static constexpr int H = 4096, HC = 4, MIX = 24, COLS = 64, BLOCKS = H / COLS;
static constexpr int SET = 4;          // rows of a matrix product
static constexpr int LINE = COLS * 2;  // bytes of a block in a row
static constexpr int SUMS = 12;        // floats per row and lane of a quad: 6 dots, 4 elements of the Gram matrix, 2 unused
static constexpr int QUADS = SET * HC * SUMS / 4;  // of the sums of a set of rows
static constexpr int BOX = 1024;       // bytes of a message per set of rows; the two words of its flag follow the sums
static constexpr int POLLS = 64;       // reads of the flags of the other parts before a part computes a missing share itself

DEV void fence() { asm volatile("" ::: "memory"); __builtin_amdgcn_sched_barrier(0); }
template <int N = 0> DEV void wait_vm() { asm volatile("s_waitcnt vmcnt(%0)" :: "n"(N) : "memory"); }
// __syncthreads() would also wait for the stores of the streams
DEV void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

DEV f32x2 unpack(u32 v) { return f32x2{__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)}; }
// Round to nearest even, as torch's fp32 -> bf16 cast
DEV u32 pack(f32x2 v) {
    u32 r;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(v.x), "v"(v.y));
    return r;
}
// One fp32 instruction per value. The compiler would make packed ones, with op_sel:[0,1] where b is in an odd register. gfx950 can get their
// low half wrong (ROCm/TheRock#10109), in our tests when an MFMA with wide operands followed, also one of another stream or process. The
// single instructions can go once the compiler of every supported image has LLVM pull request 233970, which avoids that form.
DEV float mul1(float a, float b) {
    float r;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
DEV float fma1(float a, float b, float c) {
    float r;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}
DEV f32x2 mul2(f32x2 a, float b) { return f32x2{mul1(a.x, b), mul1(a.y, b)}; }
DEV f32x2 fma2(f32x2 a, float b, f32x2 c) { return f32x2{fma1(a.x, b, c.x), fma1(a.y, b, c.y)}; }
DEV float rcp(float x) { return __builtin_amdgcn_rcpf(x); }
DEV float rsqrt(float x) { return __builtin_amdgcn_rsqf(x); }
DEV float sigmoid(float x) { return rcp(1.0f + __expf(-x)); }

template <int CTRL> DEV float dpp(float x) { return __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(x), CTRL, 0xf, 0xf, true)); }
// x of lane (lane + D) % 4 of the quad, and of lane (lane + 4 D) % 16 of the row
template <int D> DEV float rot(float x) { return dpp<(D == 1 ? 0x39 : D == 2 ? 0x4e : 0x93)>(x); }
template <int D> DEV float rot_quads(float x) { return dpp<0x120 + 16 - 4 * D>(x); }
DEV float sum_quad(float x) { x += rot<2>(x); return x + rot<1>(x); }
DEV float sum_quads(float x) { x += rot_quads<2>(x); return x + rot_quads<1>(x); }
// Lanes with the bit L clear get a summed over the lanes L apart, the others b.
template <int L> DEV float swap_sum(float a, float b) {
    if constexpr (L == 32) {
        const auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(a), __float_as_uint(b), false, false);
        return __uint_as_float(r[0]) + __uint_as_float(r[1]);
    } else {
        const auto r = __builtin_amdgcn_permlane16_swap(__float_as_uint(a), __float_as_uint(b), false, false);
        return __uint_as_float(r[0]) + __uint_as_float(r[1]);
    }
}

// s = sum over d of k[d] * rot<d>(x). The compiler does not fold the rotations into the products, nor does it know what is in an asm: the
// first two instructions are the 2 wait states between the write of x and its use with DPP (and the one behind a v_rcp that wrote it), and
// the two moves those between the write of s and its use in an instruction with DPP.
#define ROT_DOT(s, t0, t1, x, k0, k1, k2, k3) \
    "s_nop 0\n\tv_mul_f32_e32 " s ", " x ", " k0 "\n\t" \
    "v_mov_b32_dpp " t0 ", " x " quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t" \
    "v_mov_b32_dpp " t1 ", " x " quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp " s ", " x ", " k1 " quad_perm:[1,2,3,0] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_e32 " s ", " t0 ", " k2 "\n\tv_fmac_f32_e32 " s ", " t1 ", " k3 "\n\t"
// n times u = 1 / sum of r[d] * rot<d>(v), v = 1 / sum of c[d] * rot<d>(u)
DEV void scale(const float (&r)[HC], const float (&c)[HC], int n, float& u, float& v) {
    float t[2];
#pragma unroll 4
    for (int i = 0; i < n; ++i)
        asm(ROT_DOT("%0", "%2", "%3", "%1", "%4", "%5", "%6", "%7") "v_rcp_f32_e32 %0, %0\n\t"
            ROT_DOT("%1", "%2", "%3", "%0", "%8", "%9", "%10", "%11") "v_rcp_f32_e32 %1, %1"
            : "=&v"(u), "+&v"(v), "=&v"(t[0]), "=&v"(t[1])
            : "v"(r[0]), "v"(r[1]), "v"(r[2]), "v"(r[3]), "v"(c[0]), "v"(c[1]), "v"(c[2]), "v"(c[3]));
    asm("s_nop 1" : "+v"(u), "+v"(v));  // the same wait states for the code behind
}

// 4x4x4 products of 16 independent blocks of 4 lanes: a lane gives row lane % 4 of a and column lane % 4 of b, and gets that column.
DEV f32x4 mfma(u32x2 a, u32x2 b, f32x4 c) {
    return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(i16x4, a), __builtin_bit_cast(i16x4, b), c, 0, 0, 0);
}

// In LDS a block of columns is a line of 128 bytes per row r and stream h (x: h = 0), rotated by 32 bytes per row and stream: 16 lanes that
// access LDS together hit 32 different banks, both for 4 rows of a stream and for 4 streams of a row.
DEV int turn(int r, int h) { return ((r + h) & 3) * 32; }
DEV int place(int r, int h, int c) { return (h * SET + r) * LINE + ((c * 8 + turn(r, h)) & (LINE - 1)); }  // of the columns 4c .. 4c + 3
// The sums of a row r: mixing dot m, and element (g, h) of the Gram matrix of its streams
DEV int at_dot(int r, int m) { return (r * HC + m % HC) * SUMS + m / HC; }
DEV int at_gram(int r, int g, int h) { return (r * HC + h) * SUMS + MIX / HC + g; }

struct Coef { f32x4 post, comb[HC]; };

// The new streams of 4 columns, rounded: bitwise those of the unfused hc_post, whose build contracts x * post + sum_h res_h * comb_h
// into fma(x, post, res_0 * comb_0) and one fma per further stream.
DEV void write_back(const Coef& c, u32x2 x, const u32x2 (&res)[HC], u32x2 (&s)[HC]) {
#pragma clang fp contract(off)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const f32x2 xf = unpack(x[j]);
        f32x2 rf[HC];
#pragma unroll
        for (int h = 0; h < HC; ++h) rf[h] = unpack(res[h][j]);
#pragma unroll
        for (int w = 0; w < HC; ++w) {
            f32x2 acc = fma2(xf, c.post[w], mul2(rf[0], c.comb[0][w]));
#pragma unroll
            for (int h = 1; h < HC; ++h) acc = fma2(rf[h], c.comb[h][w], acc);
            s[w][j] = pack(acc);
        }
    }
}

struct Sums {
    f32x4 dot[MIX / HC];  // lane j of a quad: dot[q][r] = mixing dot 4q + j of row r
    f32x4 gram;           // lane 16r + 4c + h: element (g, h) of row r
};
// Sums over the lanes of a wave, to LDS as at_dot() and at_gram() have it
DEV void reduce_wave(const Sums& t, int lane, f32x4* out) {
    constexpr int DOTS = MIX / HC;
    float u[DOTS + HC];
#pragma unroll
    for (int q = 0; q < DOTS; ++q) u[q] = swap_sum<16>(swap_sum<32>(t.dot[q][0], t.dot[q][2]), swap_sum<32>(t.dot[q][1], t.dot[q][3]));
#pragma unroll
    for (int g = 0; g < HC; ++g) u[DOTS + g] = t.gram[g];
#pragma unroll
    for (int k = 0; k < DOTS + HC; ++k) u[k] = sum_quads(u[k]);
    if ((lane & 12) == 0) {
        f32x4* o = out + ((lane >> 4) * HC + (lane & 3)) * (SUMS / 4);
        o[0] = f32x4{u[0], u[1], u[2], u[3]};
        o[1] = f32x4{u[4], u[5], u[6], u[7]};
        o[2] = f32x4{u[8], u[9], 0.f, 0.f};
    }
}

extern "C" __device__ uint64_t dispatch_id() __asm__("llvm.amdgcn.dispatch.id");
// The two words of a flag (by lane % 2) tell this launch from all others: the packets of a queue are numbered, and the queue has an
// address. With the XCD in it, a part takes only messages written through its own L2.
DEV u64 launch_key(int lane) {
    int xcd;
    asm("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcd));
    return lane & 1 ? (u64)__builtin_amdgcn_queue_ptr() | (xcd & 15) : dispatch_id();
}
// Loads that the L1 does not serve
DEV u64 load_l2(const void* p) { return __hip_atomic_load((const u64*)p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
DEV f32x4 load_l2_quad(const char* p) {
    const f32x2 u = __builtin_bit_cast(f32x2, load_l2(p)), v = __builtin_bit_cast(f32x2, load_l2(p + 8));
    return f32x4{u.x, u.y, v.x, v.y};
}

// S: sets of 4 rows of a team. G: its parts. W: waves with blocks. SERVICE: there is a wave W for the sums and the sinkhorn; wave 0 does
// its work otherwise. WG: groups of weights, one per block and stream, in registers or on their way.
template <int S, int G, int W, bool SERVICE, int WG> struct Boundary {
    static constexpr int ROWS = S * SET;
    static constexpr int STEP = G * W, NB = (BLOCKS + STEP - 1) / STEP;  // distance between the blocks of a wave, and their number
    static constexpr int GROUPS = NB * HC, WINDOW = GROUPS < WG ? GROUPS : WG;
    static constexpr int XB = NB > 4 ? 2 : NB;  // blocks of x in LDS
    static_assert(XB == NB || XB * HC >= WINDOW);  // see wait_block()
    struct Lds {
        char s[W][NB][S][HC * SET * LINE], x[W][XB][S][SET * LINE];
        f32x4 part[W][S][QUADS], total[S][QUADS];  // part: by slot, so that every team adds in the same order
        f32x4 coef[W][S][(1 + HC) * SET];  // h_post, then h_res by stream and row
        f32x4 pre[W][ROWS];
        float base[MIX], scale[3];
        char norm_w[W][NB][LINE], unused[1024];
        int need;  // part whose sums the waves have to compute, -1: total is complete
    };
    struct Share { f32x4 v[S]; };  // of the lanes < QUADS
    const Args& a;
    Lds& lds;
    int lane, wave, slot, team, part, row0;

    DEV_M Boundary(const Args& a, Lds& lds) : a(a), lds(lds) {
        lane = threadIdx.x & 63; wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
        team = blockIdx.x % a.teams; part = blockIdx.x / a.teams;
        row0 = (a.teams - 1 - team) * ROWS;  // teams without rows come first and leave CUs of XCD 0 free: one-workgroup launches run there
        slot = (wave + team / 8) % W;  // the teams of an XCD start with different weights: they fill its L2 together
    }
    DEV_M int clamp_row(int row) const { return row < a.m ? row : a.m - 1; }  // rows past M read row M - 1 and store nothing
    // With G = 3 some waves have a block less: they load the last one instead and skip it.
    DEV_M static int block(int first, int i) { return first + i * STEP < BLOCKS ? first + i * STEP : BLOCKS - 1; }
    DEV_M static bool exists(int first, int i) { return BLOCKS % STEP == 0 || i < NB - 1 || first + i * STEP < BLOCKS; }

    // Lines move between memory and LDS with 8 lanes each: lane 32h + 8r + p has the 16 bytes at position p of row r and stream h or h + 2.
    // Loads and stores with a row per lane, as the products want them, would take the L1 four times as long.
    struct Lines { u32 x[S], s[S][2]; bool valid[S]; };  // offsets in memory
    DEV_M Lines lines() const {
        const int r = lane >> 3 & 3, h = lane >> 5;
        const auto chunk = [&](int h) { return ((lane & 7) * 16 - turn(r, h)) & (LINE - 1); };
        Lines l;
#pragma unroll
        for (int k = 0; k < S; ++k) {
            const int row = clamp_row(row0 + k * SET + r);
            l.x[k] = row * (H * 2) + chunk(0);
            l.s[k][0] = (row * HC + h) * (H * 2) + chunk(h);
            l.s[k][1] = (row * HC + h + 2) * (H * 2) + chunk(h + 2);
            l.valid[k] = row0 + k * SET + r < a.m;
        }
        return l;
    }
    DEV_M static void dma(const void* base, u32 off, void* to) {
        __builtin_amdgcn_global_load_lds((void*)((const char*)base + off), to, 16, 0, 0);
    }
    DEV_M void dma_streams(const uint16_t* from, const Lines& l, int first, int i) const {
#pragma unroll
        for (int k = 0; k < S; ++k)
#pragma unroll
            for (int p = 0; p < 2; ++p) dma(from + block(first, i) * COLS, l.s[k][p], lds.s[wave][i][k] + p * 2 * SET * LINE);
    }
    DEV_M void dma_x(const Lines& l, int first, int i) const {
        if (lane < SET * 8)
#pragma unroll
            for (int k = 0; k < S; ++k) dma(a.x + block(first, i) * COLS, l.x[k], lds.x[wave][i % XB][k]);
    }
    // Until the DMAs of block i are in LDS. Loads return in order: it is enough to have fewer loads on their way than were issued behind
    // them. Behind the first DMAs of block i those are the ones of the next blocks and the first window of weights. Behind a later one of x
    // those are at least the groups of weights that are not used yet, as they were loaded within the last WINDOW groups.
    template <int I> DEV_M static void wait_block() {
        constexpr int LEFT = GROUPS - I * HC < WINDOW ? GROUPS - I * HC : WINDOW;
        fence();
        wait_vm<I < XB ? S * (2 * (NB - 1 - I) + (XB - 1 - I)) + 3 * WINDOW : 3 * LEFT>();
    }

    // What the last steps read comes to LDS (or, for the messages, to the L2) while the first ones run: a miss there would hold up everything.
    DEV_M void preload() const {
        if (lane < MIX + 3) __builtin_amdgcn_global_load_lds((void*)(lane < MIX ? a.base + lane : a.scale + (lane - MIX)), (void*)lds.base, 4, 0, 0);
        if constexpr (G > 1)
#pragma unroll
            for (int i = 0; i < G * S; ++i) dma(a.box + ((size_t)team * G * S + i) * BOX, lane * 16, lds.unused);
    }

    // The share of part q in the sums; leaves its new streams in LDS. Those of the own part go to memory as well.
    DEV_M void share(int q) const {
        const int first = slot * G + q;
        const Lines l = lines();
        if (lane < (1 + HC) * SET) {
            const int h = (lane - SET) >> 2;
#pragma unroll
            for (int k = 0; k < S; ++k) {
                const int row = clamp_row(row0 + k * SET + (lane & 3));
                dma(lane < SET ? a.h_post + row * HC : a.h_res + (row * HC + h) * HC, 0, lds.coef[wave][k]);
            }
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            dma_streams(a.res, l, first, i);
            if (i < XB) dma_x(l, first, i);
        }
        if (G > 1) lds_barrier();  // the misses of all waves are on their way before the weights, which mostly hit the L2
        fence();
        u32x4 w[WINDOW][3];
        const auto load_weights = [&](int g) {
            const u32x4* p = (const u32x4*)a.fn + (block(first, g / HC) * HC + g % HC) * (3 * 64) + lane;
#pragma unroll
            for (int k = 0; k < 3; ++k) w[g % WINDOW][k] = p[k * 64];
        };
#pragma unroll
        for (int g = 0; g < WINDOW; ++g) load_weights(g);
        Sums t[S] = {};
        blocks<0>(q, first, l, w, load_weights, t);
#pragma unroll
        for (int k = 0; k < S; ++k) reduce_wave(t[k], lane, lds.part[slot][k]);
    }
    template <int I, typename F> DEV_M void blocks(int q, int first, const Lines& l, u32x4 (&w)[WINDOW][3], const F& load_weights, Sums (&t)[S]) const {
        if constexpr (I < NB) {
            if (!exists(first, I)) return;
            const int r = lane & 3;
            wait_block<I>();
            u32x2 s[S][HC];
#pragma unroll
            for (int k = 0; k < S; ++k) {
                fence();
                char* const at = lds.s[wave][I][k];
                Coef c;
                c.post = lds.coef[wave][k][r];
#pragma unroll
                for (int h = 0; h < HC; ++h) c.comb[h] = lds.coef[wave][k][(1 + h) * SET + r];
                u32x2 res[HC];
#pragma unroll
                for (int h = 0; h < HC; ++h) res[h] = *(const u32x2*)(at + place(r, h, lane >> 2));
                write_back(c, *(const u32x2*)(lds.x[wave][I % XB][k] + place(r, 0, lane >> 2)), res, s[k]);
#pragma unroll
                for (int h = 0; h < HC; ++h) *(u32x2*)(at + place(r, h, lane >> 2)) = s[k][h];
                fence();
                if (q == part && l.valid[k])
#pragma unroll
                    for (int p = 0; p < 2; ++p)
                        *(u32x4*)((char*)(a.res_out + (first + I * STEP) * COLS) + l.s[k][p]) = *(const u32x4*)(at + p * 2 * SET * LINE + lane * 16);
                fence();
            }
            if (I + XB < NB) dma_x(l, first, I + XB);
            fence();
#pragma unroll
            for (int k = 0; k < S; ++k)
#pragma unroll
                for (int j = 0; j < 4; ++j) {  // lane 16r + 4c + h
                    const u32x2 g = *(const u32x2*)(lds.s[wave][I][k] + place(lane >> 4, lane & 3, 4 * j + (lane >> 2 & 3)));
                    t[k].gram = mfma(g, g, t[k].gram);
                }
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                const int g = I * HC + h;
#pragma unroll
                for (int k = 0; k < S; ++k) {
                    const u32x2 x = S == 1 ? s[k][h] : *(const u32x2*)(lds.s[wave][I][k] + place(r, h, lane >> 2));  // short of registers
#pragma unroll
                    for (int u = 0; u < 3; ++u) {
                        t[k].dot[2 * u] = mfma(x, w[g % WINDOW][u].xy, t[k].dot[2 * u]);
                        t[k].dot[2 * u + 1] = mfma(x, w[g % WINDOW][u].zw, t[k].dot[2 * u + 1]);
                    }
                }
                if (S > 1) fence();
                if (g + WINDOW < GROUPS) { fence(); load_weights(g + WINDOW); fence(); }
            }
            blocks<I + 1>(q, first, l, w, load_weights, t);
        }
    }

    DEV_M Share add_waves() const {
        Share sum = {};
        if (lane < QUADS)
#pragma unroll
            for (int k = 0; k < S; ++k) {
                sum.v[k] = lds.part[0][k][lane];
#pragma unroll
                for (int s = 1; s < W; ++s) sum.v[k] += lds.part[s][k][lane];
            }
        return sum;
    }

    // The sums of the team. A part that is not here in time is computed by the waves of this workgroup. held: the part whose streams a
    // wave with blocks has in LDS.
    DEV_M Share trade(const Share& own, int& held) const {
        const auto box = [&](int q) { return a.box + ((size_t)team * G + q) * (S * BOX); };
        constexpr int FLAG = S * QUADS * 16;
        const u64 key = launch_key(lane);
        if (lane < QUADS)
#pragma unroll
            for (int k = 0; k < S; ++k) *(f32x4*)(box(part) + (k * QUADS + lane) * 16) = own.v[k];
        wait_vm<0>();  // the flag must not reach the L2 before the sums
        if (lane < 2) *(u64*)(box(part) + FLAG + lane * 8) = key;
        Share v[G];
#pragma unroll
        for (int q = 0; q < G; ++q) v[q] = own;
        constexpr u32 ALL = 0x55555555u >> (32 - 2 * G);  // bit 2q: part q
        u32 have = 1u << 2 * part;
        const char* flag = box((lane >> 1) % G) + FLAG + (lane & 1) * 8;
        for (int n = 0; have != ALL; ++n) {
            const u32 same = (u32)__builtin_amdgcn_ballot_w64(load_l2(flag) == key), seen = same & same >> 1 & ALL & ~have;
#pragma unroll
            for (int q = 0; q < G; ++q)
                if (seen >> 2 * q & 1)
#pragma unroll
                    for (int k = 0; k < S; ++k) v[q].v[k] = load_l2_quad(box(q) + (k * QUADS + (lane < QUADS ? lane : 0)) * 16);
            have |= seen;
            if (have != ALL && n >= POLLS) {
                const int q = __builtin_ctz(ALL & ~have) >> 1;
                if (lane == 0) lds.need = q;
                lds_barrier();
                if (SERVICE) lds_barrier();  // the one in share()
                else share(held = q);
                lds_barrier();
                const Share x = add_waves();
#pragma unroll
                for (int i = 0; i < G; ++i)
                    if (i == q) v[i] = x;
                have |= 1u << 2 * q;
            }
        }
        Share sum = v[0];
#pragma unroll
        for (int q = 1; q < G; ++q)
#pragma unroll
            for (int k = 0; k < S; ++k) sum.v[k] += v[q].v[k];
        return sum;
    }

    // Adds up the shares; the waves of the blocks wait at a barrier before and behind.
    DEV_M void collect(int& held) const {
        asm volatile("s_setprio 3");  // everyone waits for this wave
        Share sum = add_waves();
        wait_vm<0>();  // preload()
        if constexpr (G > 1) {
            sum = trade(sum, held);
            if (lane == 0) lds.need = -1;
        }
        if (lane < QUADS)
#pragma unroll
            for (int k = 0; k < S; ++k) lds.total[k][lane] = sum.v[k];
    }
    DEV_M float dots_factor(float square_sum) const { return rsqrt(square_sum * (1.f / (HC * H)) + a.rms_eps); }

    // post_mix and comb_mix. The sinkhorn runs on lane 4r + k in the scaling form K -> diag(u) K diag(v), without hc_eps in the
    // normalizations behind the first two: every sum it divides by is at least 1/4 (the other axis of the 4x4 matrix was just normalized), so
    // that moves the result by a few eps, relative. ar[d] = K[k][(k + d) % 4], ac[d] = K[(k + d) % 4][k].
    DEV_M void mixes() const {
        if (lane >= ROWS * HC) return;
        const float* total = (const float*)lds.total;
        const int r = lane >> 2, k = lane & 3, row = row0 + r;
        const float rms = dots_factor(sum_quad(total[at_gram(r, k, k)]));
        const float post = sigmoid(total[at_dot(r, HC + k)] * rms * lds.scale[1] + lds.base[HC + k]) * a.post_mult;
        float ar[HC], top = -INFINITY;
#pragma unroll
        for (int d = 0; d < HC; ++d) {
            const int m = 2 * HC + HC * k + ((k + d) & 3);
            ar[d] = fma1(total[at_dot(r, m)] * rms, lds.scale[2], lds.base[m]);
            top = fmaxf(top, ar[d]);
        }
#pragma unroll
        for (int d = 0; d < HC; ++d) ar[d] = __expf(ar[d] - top);
        const float s = rcp((ar[0] + ar[1]) + (ar[2] + ar[3]));
#pragma unroll
        for (int d = 0; d < HC; ++d) ar[d] = ar[d] * s + a.hc_eps;
        const float ac[HC] = {ar[0], rot<1>(ar[3]), rot<2>(ar[2]), rot<3>(ar[1])};
        float u = 1.f, v = rcp((ac[0] + ac[1]) + (ac[2] + ac[3]) + a.hc_eps);
        scale(ar, ac, a.iters - 1, u, v);
        if (row >= a.m) return;
        a.post_mix[row * HC + k] = post;
        float* o = a.comb_mix + (row * HC + k) * HC;
        o[k] = ar[0] * v * u;
        o[(k + 1) & 3] = ar[1] * rot<1>(v) * u;
        o[(k + 2) & 3] = ar[2] * rot<2>(v) * u;
        o[(k + 3) & 3] = ar[3] * rot<3>(v) * u;
    }

    // The collapsed and normalized rows of the own blocks, from the streams in LDS
    DEV_M void collapse() const {
        const float* total = (const float*)lds.total;
        const int r = lane & 3, c = lane >> 2, k = c & 3, first = slot * G + part;
        f32x4 pre[S];   // factors of the streams; a lane computes that of stream k
        float norm[S];  // factor of the RMSNorm; the square sum of the collapsed row is pre * Gram matrix * pre
#pragma unroll
        for (int n = 0; n < S; ++n) {
            const int row = n * SET + r;
            const float rms = dots_factor(sum_quads(total[at_gram(row, k, k)]));
            const float p = sigmoid(total[at_dot(row, k)] * rms * lds.scale[0] + lds.base[k]) + a.hc_eps;
            ((float*)&lds.pre[wave][row])[k] = p;
            fence();
            pre[n] = lds.pre[wave][row];
            float t = 0.f;
#pragma unroll
            for (int h = 0; h < HC; ++h) t += total[at_gram(row, h, k)] * pre[n][h];
            norm[n] = rsqrt(fmaxf(sum_quads(p * t), 0.f) * (1.f / H) + a.norm_eps);  // rounding can leave it below 0 where the streams cancel
            asm("s_nop 0" : "+v"(norm[n]));  // the wait state before an asm that reads it: the compiler adds none there
        }
        const Lines l = lines();
#pragma unroll
        for (int e = 0; e < NB; e += XB) {
#pragma unroll
            for (int i = e; i < e + XB; ++i)
#pragma unroll
                for (int n = 0; n < S; ++n) {
                    const u32x2 nw = *(const u32x2*)(lds.norm_w[wave][i] + c * 8);
                    u32x2 s[HC], o;
#pragma unroll
                    for (int h = 0; h < HC; ++h) s[h] = *(const u32x2*)(lds.s[wave][i][n] + place(r, h, c));
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        f32x2 y = mul2(unpack(s[0][j]), pre[n][0]);
#pragma unroll
                        for (int h = 1; h < HC; ++h) y = fma2(unpack(s[h][j]), pre[n][h], y);
                        const f32x2 yr = unpack(pack(y)), wf = unpack(nw[j]);
                        o[j] = pack(mul2(f32x2{mul1(yr.x, wf.x), mul1(yr.y, wf.y)}, norm[n]));
                    }
                    *(u32x2*)(lds.x[wave][i % XB][n] + place(r, 0, c)) = o;
                }
            fence();
#pragma unroll
            for (int i = e; i < e + XB; ++i)
#pragma unroll
                for (int n = 0; n < S; ++n)
                    if (lane < SET * 8 && l.valid[n] && exists(first, i))
                        *(u32x4*)((char*)(a.layer_input + (first + i * STEP) * COLS) + l.x[n]) = *(const u32x4*)(lds.x[wave][i % XB][n] + lane * 16);
            fence();
        }
    }

    DEV_M void run() const {
        int q = part;
        if (wave == (SERVICE ? W : 0)) preload();
        if (wave == W) {
            lds_barrier();  // the one in share()
            lds_barrier();
            collect(q);
            lds_barrier();
            if (part == 0) mixes();
            return;
        }
        const int first = slot * G + part;
        if (lane < 8 * NB) dma(a.norm_w + block(first, lane >> 3) * COLS, (lane & 7) * 16, lds.norm_w[wave]);
        while (true) {
            share(q);
            lds_barrier();
            if (!SERVICE && wave == 0) collect(q);
            lds_barrier();
            if (G == 1) break;
            const int need = __builtin_amdgcn_readfirstlane(lds.need);
            if (need < 0) break;
            q = need;
        }
        if (q != part) {  // the own streams, back from memory
            const Lines l = lines();
            wait_vm<0>();
#pragma unroll
            for (int i = 0; i < NB; ++i) dma_streams(a.res_out, l, first, i);
            wait_vm<0>();
        }
        collapse();
        if (!SERVICE && wave == 0) mixes();
    }
};

// At most 3 waves share a SIMD with a service wave: 168 VGPRs for each
#define BOUNDARY(S, G, W, SERVICE, WG) \
    extern "C" __global__ void __launch_bounds__(64 * (W + SERVICE)) boundary_s##S##_g##G(Args a) { \
        typedef Boundary<S, G, W, SERVICE, WG> B; \
        __shared__ __align__(16) char lds[sizeof(typename B::Lds)]; \
        const B b(a, *(typename B::Lds*)lds); \
        if (b.row0 < a.m) b.run(); \
    }
BOUNDARY(1, 1, 8, false, 8)
BOUNDARY(1, 2, 8, true, 4)
BOUNDARY(1, 3, 8, true, 4)
BOUNDARY(1, 4, 8, true, 6)
BOUNDARY(1, 8, 8, true, 4)
BOUNDARY(1, 16, 4, true, 4)
BOUNDARY(2, 3, 8, false, 4)
