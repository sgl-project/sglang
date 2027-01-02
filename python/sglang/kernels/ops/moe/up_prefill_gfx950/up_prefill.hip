// up_prefill.hip -- gfx950 FP8 block-scale MoE up stage (gate + up GEMM, SiLU product, FP8 quantisation) for prefill batches
// (hidden 4096, per-rank intermediate 512). Built by __init__.py with hipcc. Operands in aiter's layouts: weights shuffled (16, 16),
// gate rows before up rows, fp32 scales per 128x128 of the weights and per 1x128 of the activations, sorted ids in 64-row blocks.
//   up_groups: lists the runs of up to 4 consecutive blocks of one expert ("groups") from seid and nvalid, and cuts the list into
//     8 ranges of equal cost, one queue per XCD.
//   up_gemm  : one workgroup of 8 waves per CU. It takes tiles from the queue of its XCD, then from the other queues, until none
//     is left. Tile = one group (64 to 256 token rows) x 128 gate + 128 up rows of the weights x K 4096.
//     Waves: G = wave / 4 owns the token rows 32G..32G+31 of every block, wn = wave % 4 the columns 32wn..32wn+31 of the tile.
//     A K stage is 128 wide and has one phase per block: 8 FP8 MFMA 16x16x128 (4 column strips, 2 of them gate, x 2 row strips).
//     The two wave groups run in antiphase: between two barriers one computes, the other reads LDS and issues the DMAs of later
//     stages. All operands go from memory to LDS by DMA, into a ring of NBUF stages. The DMAs are inline asm, so the compiler
//     knows neither their M0 nor their completion: every wait for them is explicit (vmcnt counts in issue order).
//     A lane ends up with gate and up of the same (row, column), so the product needs no exchange. The next tile is taken from
//     the queue inside the K loop, and its first DMAs run while the current one is activated, quantised and stored.
// The K loop uses nearly all 256 registers. A compiler that spills some or puts operands of the loop into scratch memory makes the
// kernel ten times slower, so load_gfx950_kernels() refuses a build with a private segment. It also refuses one with spilled SGPRs: a
// DMA right behind the reload of its descriptor would read the old one, as the compiler inserts no wait states ahead of inline asm.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define DEV_M __device__ __forceinline__
#define DEV static DEV_M

typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32;

struct Args {
    const uint8_t* a1; const float* a1s; const uint8_t* w13; const float* w13s;
    const int32_t* sid; const int32_t* seid; const int32_t* nvalid;
    int32_t* list;  // scratch, see the offsets below
    uint8_t* a2; float* a2s;
    int32_t tok, nblk; float limit; int32_t pad;  // nblk: size of seid, at most MAXBLK
};
static_assert(sizeof(Args) == 96, "kernarg ABI drift: keep in sync with kernel_args() in __init__.py");

static constexpr int BM = 64, SLOTS = 9, NCOL = 512, KST = 32, MAXE = 512, MAXBLK = 4096, NQ = 8;
// list: [Q_END + q] end of queue q, [Q_CTR + 16 q] next entry of queue q (both in tiles = 4 x group + column tile),
// [Q_GRP + g] group g: first block | (blocks - 1) << 12 | expert << 14
static constexpr int Q_END = 0, Q_CTR = 16, Q_GRP = 256;
// LDS above the operand ring: row maxima, sorted ids of two tiles, two ints from wave 0 to all
static constexpr u32 LDS_RING = 152 * 1024, L_MAX = LDS_RING, L_SID = L_MAX + 4096, L_MSG = L_SID + 2048, LDS_BYTES = L_MSG + 256;

// ---------------------------------------------------------------- group list
extern "C" __global__ void __launch_bounds__(512) up_groups(Args a) {
    __shared__ int cnt[MAXE], first[MAXE], pre[MAXE], qn[NQ];
    const int i = threadIdx.x;  // expert, and first of the blocks i, i + 512, ..
    static_assert(MAXE == 512, "one lane per expert");
    constexpr int R = MAXBLK / 512;
    cnt[i] = 0; first[i] = 1 << 30;
    if (i < NQ) qn[i] = 0;
    int e[R];
#pragma unroll
    for (int j = 0; j < R; ++j) e[j] = i + 512 * j < a.nblk ? a.seid[i + 512 * j] : 0;
    const int nblk = a.nvalid[0] / BM;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < R; ++j)
        if (i + 512 * j < nblk) {
            atomicAdd(&cnt[e[j]], 1);
            atomicMin(&first[e[j]], i + 512 * j);
        }
    __syncthreads();
    // prefix sums over the experts of (groups | blocks << 16)
    const int c = cnt[i], f = first[i], n = (c + 3) >> 2 | c << 16;
    pre[i] = n;
#pragma unroll
    for (int d = 1; d < MAXE; d *= 2) {
        __syncthreads();
        const int t = i >= d ? pre[i - d] : 0;
        __syncthreads();
        pre[i] += t;
    }
    __syncthreads();
    // cost of a group: blocks + 1/2
    const int before = pre[i] - n, sum = pre[MAXE - 1], total = 2 * (sum >> 16) + (sum & 0xffff);
    for (int j = 0; j * 4 < c; ++j) {
        const int g = (before & 0xffff) + j, left = c - 4 * j;
        a.list[Q_GRP + g] = (f + 4 * j) | ((left < 4 ? left : 4) - 1) << 12 | i << 14;
        atomicAdd(&qn[(2 * ((before >> 16) + 4 * j) + g) * NQ / total], 1);
    }
    __syncthreads();
    if (i < NQ) {
        int s = 0;
        for (int j = 0; j < i; ++j) s += qn[j];
        a.list[Q_CTR + 16 * i] = 4 * s;
        a.list[Q_END + i] = 4 * (s + qn[i]);
    }
}

// ---------------------------------------------------------------- LDS, DMA, waits
typedef const u32x4 __attribute__((address_space(3))) lds_u4;
typedef const f32x4 __attribute__((address_space(3))) lds_f4;
typedef float __attribute__((address_space(3))) lds_f1;
typedef int __attribute__((address_space(3))) lds_i1;
typedef const float __attribute__((address_space(4))) const_f1;
typedef const int __attribute__((address_space(4))) const_i1;

DEV int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
DEV u32x4 ld16(u32 p) { return *(lds_u4*)p; }
DEV i32x8 ld32(u32 p0, u32 p1) {
    const u32x4 a = ld16(p0), b = ld16(p1);
    return i32x8{(int)a.x, (int)a.y, (int)a.z, (int)a.w, (int)b.x, (int)b.y, (int)b.z, (int)b.w};
}
// raw buffer of n bytes: lanes whose VGPR offset is n or more get zeros without a memory access
DEV i32x4 rsrc(const void* p, u32 n) {
    const uint64_t a = (uint64_t)p;
    return i32x4{(int)(u32)a, (int)((a >> 32) & 0xffff), (int)n, 0x00020000};
}
// 16 bytes per lane from rs + voff + soff + C1 to LDS m + C0 + 16 * lane. The load needs one wait state behind the write of M0.
template <int C0, int C1> DEV void dma16(u32 m, i32x4 rs, u32 voff, u32 soff) {
    u32 x;
    asm volatile("s_add_i32 m0, %1, %2\n\ts_add_i32 %0, %3, %4\n\tbuffer_load_dwordx4 %5, %6, %0 offen lds"  // codespell:ignore offen
                 : "=&s"(x) : "s"(m), "n"(C0), "s"(soff), "n"(C1), "v"(voff), "s"(rs) : "memory", "m0", "scc");
}
// The *_if0 functions act if v == 0. The jump is inside the asm, so the K loop stays free of branches for the compiler's scheduler; v is
// an integer because a bool would come in a VGPR.
DEV void dma16_if0(int v, u32 m, i32x4 rs, u32 voff, u32 soff) {
    asm volatile("s_cmp_lg_u32 %0, 0\n\ts_cbranch_scc1 .Lskip%=\n\ts_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %2, %3, %4 offen lds\n.Lskip%=:"  // codespell:ignore offen
                 :: "s"(v), "s"(m), "v"(voff), "s"(rs), "s"(soff) : "memory", "m0", "scc");
}
template <int N> DEV void wait_vm() { asm volatile("s_waitcnt vmcnt(%0)" :: "n"(N) : "memory"); }
template <int N> DEV void wait_vm_if0(int v) {
    asm volatile("s_cmp_lg_u32 %1, 0\n\ts_cbranch_scc1 .Lskip%=\n\ts_waitcnt vmcnt(%0)\n.Lskip%=:" :: "n"(N), "s"(v) : "memory", "scc");
}
template <int N = 0> DEV void wait_lds() { asm volatile("s_waitcnt lgkmcnt(%0)" :: "n"(N) : "memory"); }
// The operands make the compiler put the wait for these two scalar loads here as well, not where it uses them.
DEV void wait_lds(float& x, float& y) { asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(x), "+s"(y) :: "memory"); }
// lane 0 does r = (*p)++; the compiler does not know that r is pending until the next vmcnt(0)
DEV void take_if0(int v, int* p, int& r) {
    asm volatile("s_cmp_lg_u32 %1, 0\n\ts_cbranch_scc1 .Lskip%=\n\ts_mov_b64 exec, 1\n\tglobal_atomic_add %0, %3, %4, %2 sc0\n\ts_mov_b64 exec, -1\n.Lskip%=:"
                 : "+&v"(r) : "s"(v), "s"(p), "v"(0), "v"(1) : "memory", "scc");
}
// lane 0 loads the list entry of tile id, pending likewise
DEV void open_if0(int v, const int* list, int id, int& ent) {
    asm volatile("s_cmp_lg_u32 %1, 0\n\ts_cbranch_scc1 .Lskip%=\n\ts_mov_b64 exec, 1\n\tv_and_b32_e32 %0, -4, %3\n\tglobal_load_dword %0, %0, %2 offset:%4\n\ts_mov_b64 exec, -1\n.Lskip%=:"
                 : "+&v"(ent) : "s"(v), "s"(list), "v"(id), "n"(Q_GRP * 4) : "memory", "scc");
}
DEV void send_if0(int v, u32 addr, int x, int y) {  // lane 0 writes x, y to LDS
    asm volatile("s_cmp_lg_u32 %0, 0\n\ts_cbranch_scc1 .Lskip%=\n\ts_mov_b64 exec, 1\n\tds_write2_b32 %1, %2, %3 offset1:1\n\ts_mov_b64 exec, -1\n.Lskip%=:"
                 :: "s"(v), "v"(addr), "v"(x), "v"(y) : "memory", "scc");
}
DEV void fence() { __builtin_amdgcn_sched_barrier(0); }
DEV void barrier() { fence(); asm volatile("s_barrier" ::: "memory"); fence(); }
DEV int xcd() {
    int x;
    asm volatile("s_getreg_b32 %0, hwreg(20)" : "=s"(x));  // XCC_ID; only a hint for locality
    return x & (NQ - 1);
}

template <typename T> DEV void keep(T& v) { asm volatile("" : "+v"(v)); }  // v is computed before and its registers are in use here
// 32-bit encodings in asm: the compiler may form v_pk_mul_f32 or v_pk_fma_f32, which cannot be issued while an MFMA runs
DEV float mul(float s, float v) {
    float r;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "s"(s), "v"(v));
    return r;
}
DEV float mulv(float x, float v) {
    float r;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(x), "v"(v));
    return r;
}
// c += p * sc, or c = p * sc
template <bool FIRST> DEV void fmac(float& c, float p, float sc) {
    if (FIRST) asm volatile("v_mul_f32_e32 %0, %1, %2" : "=v"(c) : "v"(p), "v"(sc));
    else asm volatile("v_fmac_f32_e32 %0, %1, %2" : "+v"(c) : "v"(p), "v"(sc));
}
// p = 16x16x128 product of 128-wide weight and activation rows
DEV void mfma(f32x4& p, i32x8 w, i32x8 a) {
#if __has_builtin(__builtin_amdgcn_mfma_f32_16x16x128_fp8_fp8)
    p = __builtin_amdgcn_mfma_f32_16x16x128_fp8_fp8(w, a, f32x4{0.f, 0.f, 0.f, 0.f}, 0, 0, 0);
#else
    p = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w, a, f32x4{0.f, 0.f, 0.f, 0.f}, 0, 0, 0, 0, 0, 0);  // scales 0: the unscaled form
#endif
    keep(p);
}
// K chunk (16 bytes) at LDS position p of activation row r is p ^ swz(r): 16 lanes that read together hit 64 different banks
DEV u32 swz(u32 r) { return (0x32765410u >> (((r >> 1) & 7) * 4)) & 7; }

// ---------------------------------------------------------------- a tile
// Schedule. Slots lie between two barriers. In slot 2n group 0 is in the read phase R of phase n = k * NB + b (stage k, block b) and
// group 1 in the MFMA phase C of phase n - 1; in slot 2n + 1 it is C(n) and R(n). R(k, b) starts the LDS reads of what C(k, b) needs
// (A of block b, weights of the stage), then issues DMAs.
// DMAs: a buffer is loaded again NBUF stages later, after a barrier that follows the wait for its last reads. R(k, 1) issues weight
// strips 0..NB1-1 of stage k + NBUF and A[0], R(k, 2) the other strips and A[1], R(k, 3) A[2], R(k + 1, 0) A[LAST]; with one block
// R(k + 1, 0) issues all of them. The stages 0..NBUF-1 are issued before the loop, in the same order.
// Weights in registers: LDS reads slow the MFMAs of their own wave. 3 and 4 blocks (BD) have two register sets for strips 0 and 1:
// those of stage k + 1 are read in R(k, LAST), strips 2 and 3 in R(k + 1, 0). With 1 and 2 blocks strips 0..2 of stage k + 1 are read
// in C(k, LAST), as soon as the registers of the same strip of stage k are free, and strip 3 in R(k + 1, 0).
template <int NB> struct Lay {
    static constexpr bool BD = NB > 2;
    static constexpr int NBUF = BD ? 2 : 3, NB1 = BD ? 2 : 4, OPS = NB + 4, LAST = NB - 1;
    static constexpr int ROUNDS = (KST - 2 * NBUF) / NBUF, TAIL = NBUF + ROUNDS * NBUF;  // rounds of the K loop, first stage behind it
    // Wave 0 takes the next tile in R(TAKE, 0), loads its list entry in R(OPEN, 0) and its sorted ids in R(TAIL, 0): what is issued in
    // R(k, 0) is back in R(k + NBUF, 0), after the wait for A[0] of that stage.
    static constexpr int OPEN = TAIL - 3, TAKE = OPEN - NBUF;
    static_assert(TAKE % NBUF == OPEN % NBUF && TAIL - OPEN >= NBUF, "steps");
    static constexpr u32 ASTG = NB * 8192, BSTG = 32768, SBUF = NB * 2048;
    static constexpr u32 LA = 0, LB = NBUF * ASTG, LS = LB + NBUF * BSTG;
    static_assert(LS + 2 * SBUF <= LDS_RING, "LDS");
    static constexpr int breg(int s, int i) { return BD && i < 2 && (s & 1) ? 4 + i : i; }  // registers of weight strip i of stage s
    // number of the DMA (from 1, without those of the activation scales) that loads A[b], weight strip 1 or the last one of stage s
    static constexpr int seq_a(int s, int b) { return s * OPS + (b == 0 ? NB1 + 1 : 5 + b); }
    static constexpr int seq_b1(int s) { return s * OPS + 2; }
    static constexpr int seq_b(int s) { return s * OPS + (BD ? 5 : 4); }
    // DMAs issued up to the end of R(k, b)
    static constexpr int issued(int k, int b) {
        const int n = (k + NBUF) * OPS + (b == 0 ? 0 : (b == 1 ? NB1 : 4) + b);
        return n < KST * OPS ? n : KST * OPS;
    }
    // DMAs that may still run in slot (k, b) once A of the next phase, or the weights of stage s, are in LDS
    static constexpr int left_a(int k, int b) { return b < LAST ? issued(k, b) - seq_a(k, b + 1) : k + 1 < KST ? issued(k, b) - seq_a(k + 1, 0) : 63; }
    static constexpr int left_b1(int k, int b, int s) { return s < KST ? issued(k, b) - seq_b1(s) : 63; }
    static constexpr int left_b(int k, int b, int s) { return s < KST ? issued(k, b) - seq_b(s) : 63; }
};

struct Wave {  // constants of a wave and its lanes
    u32 base;
    int lane, r, q, wave, G, wn;
    i32x4 rA, rS;
    // Called again before each part of the main loop: the compiler would keep all addresses it derives from these alive in registers
    DEV_M void set() {
        asm volatile("" : "+v"(lane)); asm volatile("" : "+s"(wave));
        r = lane & 15; q = lane >> 4; G = wave >> 2; wn = wave & 3;
    }
};
struct Tile {
    int b0, nb, e, ct, sb;  // first block, blocks, expert, column tile, LDS buffer of the sorted ids
    u32 va[4], vs;          // memory offsets of the lane's 16 bytes: activations of block b, activation scales
    float sbg, sbu;         // weight scales (gate, up) of stage 0
    int empty;              // the wave's 32 rows of the last block are all padding
};

DEV int sid_of(const Wave& w, const Tile& t, int row) { return *(const lds_i1*)(w.base + L_SID + t.sb * 1024 + row * 4); }

// the offsets need the sorted ids in LDS; those of a padding row are out of the range of the buffers
DEV void offsets(const Args& a, const Wave& w, Tile& t) {
    const int row_a = 32 * w.G + 8 * w.wn + (w.lane >> 3), row_s = 32 * w.G + (w.lane >> 1);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const u32 k = sid_of(w, t, b * BM + row_a) & 0xffffff;
        t.va[b] = (k < (u32)a.tok ? k : a.tok) * 4096 + (((w.lane & 7) ^ swz(row_a)) << 4);
    }
    t.empty = uni((sid_of(w, t, (t.nb - 1) * BM + 32 * w.G) & 0xffffff) >= a.tok);  // padding is at the end of the block
    const int sb = t.nb == 3 ? (w.wn == 3 ? 0 : w.wn) : w.wn & (t.nb - 1);  // wn % nb
    const u32 k = sid_of(w, t, sb * BM + row_s) & 0xffffff;
    t.vs = (k < (u32)a.tok ? k : a.tok) * 128 + (w.lane & 1) * 16;
}

template <int NB> struct Dma {  // the DMAs of one wave
    typedef Lay<NB> L;
    i32x4 rA, rS, rB;
    u32 mA, mB, mS, sB, vb, va[NB], vs;
    DEV_M Dma(const Args& a, const Wave& w, const Tile& t) {
        rA = w.rA; rS = w.rS; rB = rsrc(a.w13 + (size_t)t.e * (1024 * 4096), 1024 * 4096);
        mA = w.base + L::LA + (32 * w.G + 8 * w.wn) * 128;
        mB = w.base + L::LB + w.wn * 4096 + w.G * 1024;
        mS = w.base + L::LS + (w.G * NB + w.wn % NB) * 1024;
        sB = (8 * t.ct + 2 * w.wn) * 65536 + w.G * 1024;
        vb = w.lane * 16; vs = t.vs;
#pragma unroll
        for (int b = 0; b < NB; ++b) va[b] = t.va[b];
    }
    // A[b] or weight strip i of stage k + DK to buffer T
    template <int T, int DK, int b> DEV_M void A(int k) const { dma16<T * (int)L::ASTG + b * 8192, DK * 128>(mA, rA, va[b], k * 128); }
    template <int T, int DK, int i> DEV_M void B(u32 off) const {  // off = sB + k * 2048
        dma16<T * (int)L::BSTG + (i >> 1) * 16384 + (i & 1) * 2048, DK * 2048 + (i >> 1) * (32 * 65536) + (i & 1) * 65536>(mB, rB, vb, off);
    }
    // activation scales of stages 8j..8j+7 if v == 0
    DEV_M void S(int j, int v) const { dma16_if0(v, mS + (j & 1) * L::SBUF, rS, vs, j * 32); }
    template <int K> DEV_M void stage() const {
        B<K, K, 0>(sB); B<K, K, 1>(sB);
        if (L::NB1 == 4) { B<K, K, 2>(sB); B<K, K, 3>(sB); }
        A<K, K, 0>(0);
        if (L::NB1 == 2) { B<K, K, 2>(sB); B<K, K, 3>(sB); }
        if (NB > 1) A<K, K, (NB > 1 ? 1 : 0)>(0);
        if (NB > 2) A<K, K, (NB > 2 ? 2 : 0)>(0);
        if (NB > 3) A<K, K, (NB > 3 ? 3 : 0)>(0);
    }
    DEV_M void first(int part) const {  // stage 0, or the stages 1..NBUF-1
        if (part == 0) { S(0, 0); stage<0>(); }
        else { stage<1>(); if (L::NBUF > 2) stage<2>(); }
    }
};

struct Acc { f32x2 v[4][4][2][2]; };  // block, column strip (2 gate, 2 up), row strip, column pair

DEV void zero(Acc& acc, int from) {  // blocks from..3: no register has to keep their old sums through the K loop
#pragma unroll
    for (int i = 0; i < 64; ++i)
        if (i >> 4 >= from) acc.v[i >> 4][(i >> 2) & 3][(i >> 1) & 1][i & 1] = f32x2{0.f, 0.f};
}

static constexpr float LOG2E = 1.44269504f, LN2 = 0.69314718f;
DEV float scaled(float s) {  // s * -log2(e) in a VGPR
    float r;
    asm("v_mov_b32_e32 %0, %1\n\tv_mul_f32_e32 %0, %2, %0" : "=&v"(r) : "s"(s), "i"(0xbfb8aa3b));
    return r;
}

struct Run {  // state of the K loop
    f32x4 P[4];                  // results of the last 4 MFMAs
    i32x8 A[2], B[6];
    float sa[2];                 // activation scales of the phase
    float su[2];                 // up scales x activation scales of the phase before
    float sbg, sbu, sbg1, sbu1;  // weight scales (gate, up) of this stage and the next one
    float gl, gl1;               // gate scales * -log2(e)
    u32 pa0, pa1, pb, ps, ks;    // LDS addresses of the lane's operands in buffer 0; ks: scales of the stage
};

struct Next { int* list; int* ctr; const int* sid; int nblk, sb; int id, ent; };  // the next tile; id and ent only in lane 0 of wave 0

// MFMA i of a phase = column strip i / 2 x row strip rstrip(i): one operand changes at a time. A lane gets 4 values from each, so a
// phase has the values 0..31 to scale and add. Values 0..19 (MFMAs 0..4) are added behind the MFMAs 3..6, late(i) being the first one
// behind MFMA i, and 20..31 behind the first three MFMAs of the next phase. So 4 results are alive at a time, at least 12 instructions
// lie between an MFMA and the first use of its result, as the hardware requires, and nothing is left to add behind the barrier.
DEV constexpr int rstrip(int i) { return (i ^ i >> 1) & 1; }
static constexpr int NEXT = 20;
DEV constexpr int late(int i) { return i < 4 ? 0 : i < 7 ? 5 * i - 16 : NEXT; }
// Adds value v to the sums of block b. The gate sums are kept as -log2(e) * gate, the argument of the exponential in the sigmoid.
template <bool FIRST> DEV void add(Acc& acc, const Run& r, int b, int v, const float* gate, const float* up) {
    const int j = v >> 2, c = v & 3, s = rstrip(j);
    float x = acc.v[b][j >> 1][s][c >> 1][c & 1];
    fmac<FIRST>(x, r.P[j & 3][c], (j < 4 ? gate : up)[s]);
    acc.v[b][j >> 1][s][c >> 1][c & 1] = x;
}
// LDS reads
template <int NB> DEV void read_a(Run& r, int t, int b) {
    typedef Lay<NB> L;
#pragma unroll
    for (int s = 0; s < 2; ++s) r.A[s] = ld32(r.pa0 + t * L::ASTG + b * 8192 + s * 2048, r.pa1 + t * L::ASTG + b * 8192 + s * 2048);
#pragma unroll
    for (int s = 0; s < 2; ++s) r.sa[s] = *(lds_f1*)(r.ks + b * 1024 + s * 512);
}
template <int NB> DEV void read_b(Run& r, int s, int i) {  // of a stage s, or any other that uses the same buffer and registers
    const u32 p = r.pb + s % Lay<NB>::NBUF * Lay<NB>::BSTG + (i >> 1) * 16384 + (i & 1) * 2048;
    r.B[Lay<NB>::breg(s, i)] = ld32(p, p + 256);
}
template <int NB> DEV u32 scales_at(const Run& r, int k) { return r.ps + (k & 7) * 4 + ((k >> 3) & 1) * Lay<NB>::SBUF; }

// Phase b of stage k = K, or any k = K mod NBUF with 0 < K, k and K + NBUF, k + NBUF < KST, from the DMAs of its read phase to the LDS
// reads of the next one. EM: the wave has only padding in the last block and computes nothing for it.
template <int NB, bool EM, int K, int b>
DEV void phase(const Wave& w, const Dma<NB>& dma, const_f1* wg, int k, Acc& acc, Run& r, Next& nx) {
    typedef Lay<NB> L;
    constexpr int NF = L::NBUF, T0 = K % NF, T1 = (K + 1) % NF, TP = (K + NF - 1) % NF;
    constexpr bool last = b == L::LAST, end = last && K == KST - 1;
    constexpr bool start = b == 0 && K == 0, prev0 = (b == 0 ? K - 1 : K) == 0;  // the first phase; the phase before is of stage 0
    constexpr int PB = b ? b - 1 : L::LAST, SB = last ? 0 : b + 1;               // blocks of the phases before and after
    constexpr bool loads = b == (NB == 1 ? 0 : 1) && K + 1 < KST;                // the weight scales of the next stage
    const u32 ob = dma.sB + k * 2048;

    // read phase
    if (b == 0) { r.sbg = r.sbg1; r.sbu = r.sbu1; r.gl = r.gl1; }
    if (loads) { r.sbg1 = wg[(u32)(k + 1)]; r.sbu1 = wg[(u32)(k + 1 + 4 * KST)]; fence(); }
    if (b == 0 && K > 0 && K - 1 + NF < KST) {
        if (NB == 1) { dma.template B<TP, NF - 1, 0>(ob); dma.template B<TP, NF - 1, 1>(ob); dma.template B<TP, NF - 1, 2>(ob); dma.template B<TP, NF - 1, 3>(ob); }
        dma.template A<TP, NF - 1, L::LAST>(k);
    }
    if (b > 0 && K + NF < KST) {
        if (b == 1) { dma.template B<T0, NF, 0>(ob); dma.template B<T0, NF, 1>(ob); }
        if (b == (L::NB1 == 4 ? 1 : 2)) { dma.template B<T0, NF, 2>(ob); dma.template B<T0, NF, 3>(ob); }
        dma.template A<T0, NF, PB>(k);
    }
    if (b == 0 && K + NF < KST) {
        if (NF == 3 || (K & 1) == 0) dma.S((k >> 3) + 1, (k & 7) | (k >> 3 & k >> 4));  // k = 0, 8, 16
        if (K >= NF && K % NF == L::TAKE % NF) {
            take_if0((k ^ L::TAKE) | w.wave, nx.ctr, nx.id);
            open_if0((k ^ L::OPEN) | w.wave, nx.list, nx.id, nx.ent);
        }
    }
    if (b == 0 && K == L::TAIL)  // past the end of the queue the entry may be anything: the range of the buffer keeps the DMA harmless
        dma16_if0(w.wave, w.base + L_SID + nx.sb * 1024, rsrc(nx.sid, nx.nblk * BM * 4), (uni(nx.ent) & 0xfff) * (BM * 4) + w.lane * 16, 0);
    if (end) send_if0(w.wave, w.base + L_MSG, nx.id, nx.ent);  // the wait at the end of the last MFMA phase was vmcnt(0)
    if (last && !end) { r.ks = scales_at<NB>(r, k + 1); keep(r.ks); }
    if (loads) wait_lds(r.sbg1, r.sbu1);
    else if (L::BD && (b == 0 || (last && !end))) wait_lds<4>();  // weight strips 2 and 3, or 0 and 1 of the next stage, may be on their way
    else wait_lds();
    if (L::BD && b == L::LAST - 1) wait_vm<L::left_b1(K, b, K + 1)>();
    if (L::BD && last) wait_vm<L::left_b(K, b, K + 1)>();
    else if (last) wait_vm_if0<L::left_b(K, b, K + 1)>(w.G);
    barrier();

    // MFMA phase. The SIMD has room for 5 VALU instructions beside an MFMA: they all go to the wave that issues the MFMAs, because those of
    // the wave in the read phase would only get the slots it leaves, and the barrier would wait for them.
    float su[2];
    if constexpr (!(EM && last)) {
        float sg[2];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (L::BD && b == 0 && i == 4) wait_lds();
            mfma(r.P[i & 3], r.B[L::breg(K, i >> 1)], r.A[rstrip(i)]);
            if (i == 7 && end) {
                if (w.G == 0) barrier();  // group 1 is in its last read phase; nobody waits for its last MFMA phase
            } else if (i == 7) {
                if (!L::BD && b == (NB > 1 ? NB - 2 : 0)) wait_vm_if0<L::left_b(K, b, K + (NB > 1 ? 1 : 2))>(w.G ^ 1);
                wait_vm<L::left_a(K, b)>();
                barrier();
            }
            if (i == 3 && start) asm volatile("s_nop 7");  // no values of a phase before to add: the 12 wait states
            if (i < 3 && !start) {
#pragma unroll
                for (int v = 0; v < 4; ++v) add<prev0>(acc, r, PB, NEXT + 4 * i + v, r.su, r.su);
            }
#pragma unroll
            for (int v = 0; v < NEXT; ++v)
                if (v >= late(i) && v < late(i + 1)) add<K == 0>(acc, r, b, v, sg, su);
            if (i < 2) { fence(); sg[i] = mulv(r.gl, r.sa[i]); fence(); }
            else if (i < 4) { fence(); su[i - 2] = mul(r.sbu, r.sa[i - 2]); fence(); }
            if (!L::BD && last && !end && (i & 1) && i < 7) { fence(); read_b<NB>(r, K + 1, i >> 1); fence(); }
        }
    } else {  // only what the other waves and the blocks before need; the scales 0 make the additions in the next phase add 0
        asm volatile("s_nop 7");
        if (!start) {
#pragma unroll
            for (int v = NEXT; v < 32; ++v) add<prev0>(acc, r, PB, v, r.su, r.su);
        }
        su[0] = su[1] = 0.f;
        if (K == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc.v[b][i >> 2][(i >> 1) & 1][i & 1] = f32x2{0.f, 0.f};
        if (!L::BD && !end)
#pragma unroll
            for (int i = 0; i < 3; ++i) read_b<NB>(r, K + 1, i);
        if (NB == 1 && !end) wait_vm_if0<L::left_b(K, b, K + 2)>(w.G ^ 1);
        if (!end) wait_vm<L::left_a(K, b)>();
        if (!end || w.G == 0) barrier();
    }
    if (loads) { fence(); r.gl1 = scaled(r.sbg1); fence(); }
    r.su[0] = su[0]; r.su[1] = su[1];

    // LDS reads of the next phase
    if (end) {
        asm volatile("s_nop 5");  // with the additions of MFMAs 5 and 6 the 12 wait states behind the last MFMA
    } else {
        fence();
        if (!(EM && SB == L::LAST)) read_a<NB>(r, last ? T1 : T0, SB);
        if (L::BD && SB == L::LAST && K + 1 < KST) { fence(); read_b<NB>(r, K + 1, 0); read_b<NB>(r, K + 1, 1); }
        if (L::BD && last) { fence(); read_b<NB>(r, K + 1, 2); }
        if (last) { fence(); read_b<NB>(r, K + 1, 3); }
        fence();
    }
}

template <int NB, bool EM, int K> DEV void stage(const Wave& w, const Dma<NB>& dma, const_f1* wg, int k, Acc& acc, Run& r, Next& nx) {
    phase<NB, EM, K, 0>(w, dma, wg, k, acc, r, nx);
    if constexpr (NB > 1) phase<NB, EM, K, 1>(w, dma, wg, k, acc, r, nx);
    if constexpr (NB > 2) phase<NB, EM, K, 2>(w, dma, wg, k, acc, r, nx);
    if constexpr (NB > 3) phase<NB, EM, K, 3>(w, dma, wg, k, acc, r, nx);
}

// K loop of a tile whose first DMAs are issued. Wave 0 takes the next tile of the queue on the way and leaves its number and its list
// entry at L_MSG, its sorted ids in the other id buffer.
template <int NB, bool EM>
DEV void gemm(const Args& a, const Wave& w, const Tile& T, Acc& acc, Next& nx) {
    typedef Lay<NB> L;
    const Dma<NB> dma(a, w, T);
    const_f1* wg = (const_f1*)(a.w13s + T.e * 8 * KST + T.ct * KST);  // gate; up is 4 * KST further
    Run r;
    r.pa0 = w.base + L::LA + (32 * w.G + w.r) * 128 + (((2 * w.q) ^ swz(w.r)) << 4);
    r.pa1 = w.base + L::LA + (32 * w.G + w.r) * 128 + (((2 * w.q + 1) ^ swz(w.r)) << 4);
    r.pb = w.base + L::LB + w.wn * 4096 + w.q * 512 + w.r * 16;
    r.ps = w.base + L::LS + w.G * NB * 1024 + w.r * 32;
    r.ks = r.ps;
    r.su[0] = r.su[1] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.P[i] = f32x4{0.f, 0.f, 0.f, 0.f};
    if (L::BD) r.B[4] = r.B[5] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    r.sbg1 = T.sbg; r.sbu1 = T.sbu; r.gl1 = scaled(T.sbg);
    wait_vm<L::issued(0, 0) - (L::seq_a(0, 0) > L::seq_b(0) ? L::seq_a(0, 0) : L::seq_b(0))>();
    barrier();
    if (w.G) {
        if (NB == 1) wait_vm<L::left_b(0, 0, 1)>();
        barrier();
    }
    read_a<NB>(r, 0, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) read_b<NB>(r, 0, i);
    // stages: NBUF first ones, the loop, for NBUF = 3 two more, and NBUF last ones without DMAs
    constexpr int NF = L::NBUF;
    stage<NB, EM, 0>(w, dma, wg, 0, acc, r, nx);
    stage<NB, EM, 1>(w, dma, wg, 1, acc, r, nx);
    if constexpr (NF > 2) stage<NB, EM, 2>(w, dma, wg, 2, acc, r, nx);
    for (int k = NF; k < L::TAIL; k += NF) {
        stage<NB, EM, NF>(w, dma, wg, k, acc, r, nx);
        stage<NB, EM, NF + 1>(w, dma, wg, k + 1, acc, r, nx);
        if constexpr (NF > 2) stage<NB, EM, NF + 2>(w, dma, wg, k + 2, acc, r, nx);
    }
    static_assert(L::TAIL == (NF > 2 ? 27 : 30), "stages");
    if constexpr (NF > 2) {
        stage<NB, EM, 27>(w, dma, wg, 27, acc, r, nx);
        stage<NB, EM, 28>(w, dma, wg, 28, acc, r, nx);
        stage<NB, EM, 29>(w, dma, wg, 29, acc, r, nx);
    }
    stage<NB, EM, 30>(w, dma, wg, 30, acc, r, nx);
    stage<NB, EM, 31>(w, dma, wg, 31, acc, r, nx);
#pragma unroll
    for (int v = NEXT; v < 32; ++v) add<false>(acc, r, NB - 1, v, r.su, r.su);
    zero(acc, NB);
}

// y = min(gate, limit) * sigmoid(.) * clamp(up) of block b, times -log2(e), in place of gate; max |y| of the lane per row strip to m
DEV void activate(Acc& c, int b, float limit, float* m) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        m[s] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const f32x2 g0 = c.v[b][i >> 1][s][i & 1], u0 = c.v[b][2 + (i >> 1)][s][i & 1];
            // at a gate of -45 |y| is below 2e-17, 0 at any scale (>= 1e-10 / 448): the bound keeps the exponentials and all products
            // that matter finite
            const float lo = -LOG2E * limit, hi = LOG2E * 45.f;
            const f32x2 g = {__builtin_amdgcn_fmed3f(g0.x, lo, hi), __builtin_amdgcn_fmed3f(g0.y, lo, hi)};
            const f32x2 u = {__builtin_amdgcn_fmed3f(u0.x, -limit, limit), __builtin_amdgcn_fmed3f(u0.y, -limit, limit)};
            const f32x2 e = f32x2{__builtin_amdgcn_exp2f(g.x), __builtin_amdgcn_exp2f(g.y)} + 1.f;
            const f32x2 y = g * u * (f32x2{e.y, e.x} * __builtin_amdgcn_rcpf(e.x * e.y));  // one reciprocal for two sigmoids
            c.v[b][i >> 1][s][i & 1] = y;
            asm("v_max3_f32 %0, %0, |%1|, |%2|" : "+v"(m[s]) : "v"(y.x), "v"(y.y));  // fmaxf would quiet its operands first
        }
    }
}
DEV float max2(float x, float y) {
    float r;
    asm("v_max_f32_e32 %0, %1, %2" : "=v"(r) : "v"(x), "v"(y));
    return r;
}
// Lane swap of two values that inline asm computed. V_PERMLANE*_SWAP needs 2 wait states after a VALU instruction writes its operands, and the
// compiler inserts them only behind its own instructions.
template <int LANES> DEV f32x2 swap_lanes(float x, float y) {
    asm("s_nop 1" : "+v"(x), "+v"(y));
    const u32 a = __float_as_uint(x), b = __float_as_uint(y);
    const u32x2 r = LANES == 32 ? __builtin_amdgcn_permlane32_swap(a, b, false, true) : __builtin_amdgcn_permlane16_swap(a, b, false, true);
    return f32x2{__uint_as_float(r[0]), __uint_as_float(r[1])};
}
// The maxima of blocks b0, b0 + 1 (row strips 0, 1 each), reduced over the 4 lanes of a row, to LDS: lane q ends up with those of strip
// q / 2 of block q % 2.
DEV void maxima(const Wave& w, int b0, const float* m0, const float* m1) {
    f32x2 x = swap_lanes<32>(m0[0], m0[1]);
    const f32x2 y = swap_lanes<32>(m1[0], m1[1]);
    x = swap_lanes<16>(max2(x[0], x[1]), max2(y[0], y[1]));
    *(lds_f1*)(w.base + L_MAX + w.G * 2048 + ((b0 + (w.q & 1)) * 2 + (w.q >> 1)) * 256 + w.r * 16 + w.wn * 4) = max2(x[0], x[1]);
}

struct Quant { f32x4 m[2]; int id; };  // maxima of the 4 waves for the lane's row of row strips 0, 1; sorted id of the row it stores
DEV void fetch_quant(const Wave& w, const Tile& t, Quant* q) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        q[b].id = sid_of(w, t, b * BM + 32 * w.G + 16 * (w.q >> 1) + w.r);
#pragma unroll
        for (int s = 0; s < 2; ++s) q[b].m[s] = *(lds_f4*)(w.base + L_MAX + w.G * 2048 + (b * 2 + s) * 256 + w.r * 16);
    }
}
template <bool HI> DEV u32 cvt2(f32x2 v, u32 old) { return __builtin_amdgcn_cvt_pk_fp8_f32(v.x, v.y, old, HI); }
DEV void store(const Args& a, const Wave& w, const Tile& t, const Acc& c, int b, const Quant& q) {
    float sc[2];
    u32 d[4];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        // |y| <= 448 * (1 + rounding) in units of the scale: no clamp
        sc[s] = fmaxf(max2(max2(q.m[s].x, q.m[s].y), max2(q.m[s].z, q.m[s].w)) * LN2, 1e-10f) * (float)(1.0 / 448);
        const float inv = __builtin_amdgcn_rcpf(sc[s]) * -LN2;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            u32 x;
            asm("" : "=v"(x));
            d[s * 2 + n] = cvt2<true>(c.v[b][n][s][1] * inv, cvt2<false>(c.v[b][n][s][0] * inv, x));
        }
    }
    // 4x4 transposition over the lanes of a row: lane q gets the 16 columns 16 * (q % 2).. of row strip q / 2
    u32x2 x = __builtin_amdgcn_permlane32_swap(d[0], d[2], false, true); d[0] = x[0]; d[2] = x[1];
    x = __builtin_amdgcn_permlane32_swap(d[1], d[3], false, true); d[1] = x[0]; d[3] = x[1];
    x = __builtin_amdgcn_permlane16_swap(d[0], d[1], false, true); d[0] = x[0]; d[1] = x[1];
    x = __builtin_amdgcn_permlane16_swap(d[2], d[3], false, true); d[2] = x[0]; d[3] = x[1];
    const u32 tk = q.id & 0xffffff, row = tk * SLOTS + ((u32)q.id >> 24);  // row * 512 < 2^32
    if (tk < (u32)a.tok) {
        *(u32x4*)(a.a2 + (t.ct * 128 + w.wn * 32) + (size_t)(row * NCOL + (w.q & 1) * 16)) = u32x4{d[0], d[1], d[2], d[3]};
        if (w.wn == 0) *(float*)((uint8_t*)(a.a2s + t.ct) + (size_t)(row * 16)) = w.q >> 1 ? sc[1] : sc[0];  // two lanes write the same
    }
}

DEV int share(const Wave& w, int v) {  // v of lane 0 of wave 0 to every wave
    if (threadIdx.x == 0) *(lds_i1*)(w.base + L_MSG) = v;
    wait_lds();
    barrier();
    return uni(*(const lds_i1*)(w.base + L_MSG));
}
DEV int entry(const Args& a, int id) { return ((const_i1*)a.list)[Q_GRP + (id >> 2)]; }
DEV void open(const Args& a, Tile& t, int id, int ent, int sb) {
    t.sb = sb; t.ct = id & 3; t.b0 = ent & 0xfff; t.nb = ((ent >> 12) & 3) + 1; t.e = ent >> 14;
    const_f1* wg = (const_f1*)(a.w13s + t.e * 8 * KST + t.ct * KST);
    t.sbg = wg[0]; t.sbu = wg[4 * KST];
    asm volatile("" :: "s"(wg[16]), "s"(wg[4 * KST + 16]));  // only to have their cache lines before the K loop needs them
}
DEV void first_dmas(const Args& a, const Wave& w, const Tile& t, int part) {
    if (t.nb == 4) Dma<4>(a, w, t).first(part);
    else if (t.nb == 3) Dma<3>(a, w, t).first(part);
    else if (t.nb == 2) Dma<2>(a, w, t).first(part);
    else Dma<1>(a, w, t).first(part);
}
// The next tile for the workgroup or -1. Lane 0 of wave 0 works the queues: that of its own XCD first, then the others.
struct Queue { int q, tried; };
DEV int queue_end(const Args& a, int q) { return ((const_i1*)a.list)[Q_END + q]; }
DEV int take(const Args& a, const Wave& w, Queue& qu) {
    int msg = -1;  // tile | queue << 16 | queues tried << 20
    if (threadIdx.x == 0)
        for (int i = qu.tried; i < NQ; ++i) {
            const int q = (qu.q + i - qu.tried) & (NQ - 1), id = atomicAdd(&a.list[Q_CTR + 16 * q], 1);
            if (id < a.list[Q_END + q]) { msg = id | q << 16 | i << 20; break; }
        }
    msg = share(w, msg);
    if (msg < 0) return -1;
    qu.q = (msg >> 16) & 15; qu.tried = msg >> 20;
    return msg & 0xffff;
}

extern "C" __global__ void __launch_bounds__(512) up_gemm(Args a) {
    __shared__ __align__(1024) uint8_t lds[LDS_BYTES];
    Wave w;
    w.base = (u32)(uintptr_t)(__attribute__((address_space(3))) uint8_t*)lds;
    w.lane = threadIdx.x & 63; w.wave = uni(threadIdx.x >> 6);
    w.rA = rsrc(a.a1, a.tok * 4096); w.rS = rsrc(a.a1s, a.tok * 128);

    Queue qu = {xcd(), 0};
    Tile cur, nxt;
    Acc acc;
    bool done = false;  // acc holds the sums of tile cur
    int id = take(a, w, qu), ent = 0;
    for (;;) {
        w.set();
        // the end of tile cur and the first DMAs of tile id, either of which may not exist
        if (id >= 0) {
            if (!done) ent = entry(a, id);
            open(a, nxt, id, ent, done ? cur.sb ^ 1 : 0);
            if (!done) {
                dma16_if0(w.wave, w.base + L_SID + nxt.sb * 1024, rsrc(a.sid + nxt.b0 * BM, nxt.nb * BM * 4), w.lane * 16, 0);
                wait_vm<0>();
                barrier();
            }
            offsets(a, w, nxt);  // the K loop of tile cur has left its LDS buffers to the next tile
            first_dmas(a, w, nxt, 0);
        } else if (!done) return;
        float m[4][2] = {};
        if (done) activate(acc, 0, a.limit, m[0]);
        if (id >= 0) first_dmas(a, w, nxt, 1);
        if (done) {
            if (cur.nb > 1) activate(acc, 1, a.limit, m[1]);
            maxima(w, 0, m[0], m[1]);
            if (cur.nb > 2) {
                activate(acc, 2, a.limit, m[2]);
                if (cur.nb > 3) activate(acc, 3, a.limit, m[3]);
                maxima(w, 2, m[2], m[3]);
            }
            wait_lds();
            barrier();
            Quant q[4];
            fetch_quant(w, cur, q);
            store(a, w, cur, acc, 0, q[0]);
            if (cur.nb > 1) store(a, w, cur, acc, 1, q[1]);
            if (cur.nb > 2) store(a, w, cur, acc, 2, q[2]);
            if (cur.nb > 3) store(a, w, cur, acc, 3, q[3]);
        }
        if (id < 0) { id = take(a, w, qu); done = false; zero(acc, 0); continue; }

        cur = nxt; done = true;
        w.set();
        int qe = queue_end(a, qu.q);
        asm volatile("" : "+s"(qe));  // loaded here, not where it is used
        Next nx = {a.list, a.list + Q_CTR + 16 * qu.q, a.sid, a.nblk, cur.sb ^ 1, 0, 0};
        if (cur.nb == 4) { if (cur.empty) gemm<4, true>(a, w, cur, acc, nx); else gemm<4, false>(a, w, cur, acc, nx); }
        else if (cur.nb == 3) { if (cur.empty) gemm<3, true>(a, w, cur, acc, nx); else gemm<3, false>(a, w, cur, acc, nx); }
        else if (cur.nb == 2) { if (cur.empty) gemm<2, true>(a, w, cur, acc, nx); else gemm<2, false>(a, w, cur, acc, nx); }
        else { if (cur.empty) gemm<1, true>(a, w, cur, acc, nx); else gemm<1, false>(a, w, cur, acc, nx); }
        id = uni(((const lds_i1*)(w.base + L_MSG))[0]);
        ent = uni(((const lds_i1*)(w.base + L_MSG))[1]);
        if (id >= qe) { id = -1; qu.q = (qu.q + 1) & (NQ - 1); ++qu.tried; }
    }
}
