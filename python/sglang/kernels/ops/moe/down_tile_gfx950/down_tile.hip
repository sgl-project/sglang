// down_tile.hip -- gfx950 FP8 block-scale MoE down stage for prefill batches (hidden 4096, per-rank intermediate 512): the GEMM of every
// routed slot and the sum over a token's slots in one launch. Built by __init__.py next to this file with hipcc. See that file for the
// contract.
//   Workgroups of 8 waves, one per CU but for one CU of every XCD, run until everything is done. There are two kinds of work:
//   tile: up to 6 blocks of one routed expert x 256 output columns (a part: 1/16 of the columns). The weights stream through a ring of
//     four 32 KB buffers in LDS by async DMA, three buffers ahead of the MFMAs. The activation rows stay in registers for all tiles of the
//     blocks. The results go to scratch, 12 bits each, and pos[token * 9 + slot] tells the row.
//   part: once all tiles of a part are done, every wave sums up 16 tokens x 256 columns at a time: the routed slots from scratch, and the
//     shared expert, which every token uses, is computed on the way.
//   Memory traffic limits both. The scratch rows are written and read in whole cache lines of 128 bytes.
//   Results pass from XCD to XCD as in smallm_router.hip: agent-scope stores go past the L2 (sc1), a wave's memory operations complete in
//   order, and a tile is counted when the stores of all waves are complete. The reader sees the count and drops its cached lines.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define DEV_M __device__ __forceinline__
#define DEV static DEV_M

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x3 __attribute__((ext_vector_type(3)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32;
typedef __amdgpu_buffer_rsrc_t rsrc_t;

struct Args {
    const uint8_t* a2; const float* a2s; const uint8_t* w2; const float* w2s;
    const int32_t* sid; const float* swt; const int32_t* seid; const int32_t* nvalid;
    int32_t* state; u32* pos; uint8_t* C; uint16_t* out;
    int32_t tok, nblk, ne, nw;
};
static_assert(sizeof(Args) == 112, "kernarg ABI drift: keep in sync with kernel_args() in __init__.py");

static constexpr int BM = 64, SLOTS = 9, DIM = 4096, INTER = 512, KB = INTER / 128, MAXE = 512, MAXBLK = 3200, MAXQ = 512, MAXG = 1024;
// A line is 64 output columns: 32 KB of weights. A part is L lines: 384 bytes of a scratch row. A group is 1..GB blocks, a tile group x part.
static constexpr int L = 4, CH = 64 / L, NBUF = 4, PIECE = 384, GB = 6, NG = GB / 2;  // NG: row groups of a wave
static constexpr u32 LINE = 64 * INTER;
static constexpr u32 NOWHERE = 1u << 31;  // an offset out of bounds, also with the offset of any part added
static_assert((uint64_t)MAXBLK * BM * PIECE * CH < NOWHERE, "scratch is smaller");
static constexpr int NT = 2, SC1 = 16;  // cache policies: not worth a place in the L2; agent scope, past the XCD's L2
// pos[token * SLOTS + slot]: sorted row | (E_BIAS + exponent of the row) << 18, or sorted row | SHARED for the shared expert
static constexpr int E_BIAS = 192, E_MAX = 511 - E_BIAS;  // E_MAX: a NaN or an infinity in the row, whose token gets infinities
static constexpr u32 SHARED = 1u << 31, ROWS = (1u << 18) - 1;
static_assert(MAXBLK * BM <= ROWS + 1, "a sorted row fits its field");
// state, all zeros between two calls: [q * QSTEP] tiles taken from queue q; for part p, from p * PSTEP on: [S_DONE] finished tiles, [S_AT]
// workgroups that went there to reduce, [S_NEXT] next item of the reduction; finished pieces of the shared expert's rows; workgroups that are
// through. Counters that many workgroups use have a cache line of their own: atomics on one line run one after the other.
static constexpr int QSTEP = 16, PSTEP = 64, S_DONE = MAXQ * QSTEP, S_AT = S_DONE + 8, S_NEXT = S_DONE + 32;
static constexpr int S_SHD = S_DONE + CH * PSTEP, S_EXIT = S_SHD + 32, S_SIZE = S_SHD + 512;
static_assert(S_SIZE % 512 == 0, "cleared by 512 lanes");

struct Lds {
    uint8_t ring[NBUF * LINE];
    int grp[MAXG];     // group g: first block | (blocks - 1) << 12 | expert << 15 | split << 24
    int at[MAXG];      // cost of the groups before group g
    int qs[MAXQ + 1];  // first tile of queue q (tile = CH x group + k)
    int first[MAXE], last[MAXE], sum[8], msg[4];
};
enum { M_TAKEN, M_TILES, M_PART, M_REST };  // msg

// ---------------------------------------------------------------- LDS, DMA, waits
typedef const u32x4 __attribute__((address_space(3))) lds_u4;
typedef void __attribute__((address_space(3))) lds_v;
typedef const float __attribute__((address_space(4))) const_f1;
typedef const int __attribute__((address_space(4))) const_i1;

DEV int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
DEV i32x8 cat(u32x4 a, u32x4 b) { return i32x8{(int)a.x, (int)a.y, (int)a.z, (int)a.w, (int)b.x, (int)b.y, (int)b.z, (int)b.w}; }
DEV rsrc_t rsrc(const void* p, u32 n) { return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, (int)n, 0x00020000); }
DEV u32 load1(rsrc_t r, u32 v) { return __builtin_amdgcn_raw_buffer_load_b32(r, v, 0, 0); }
DEV u32x4 load4(rsrc_t r, u32 v, u32 s = 0) { return __builtin_amdgcn_raw_buffer_load_b128(r, v, s, 0); }
DEV void fence() { __builtin_amdgcn_sched_barrier(0); }
// A store of 16 bytes reads its data registers late: a VALU write to them right behind it reaches memory (seen on gfx950 also with an SGPR
// offset, for which the compiler inserts no wait states).
template <int CPOL> DEV void store4(rsrc_t r, u32 v, u32 s, u32x4 x) {
    __builtin_amdgcn_raw_buffer_store_b128(x, r, v, s, CPOL);
    fence();
    asm volatile("s_nop 1" ::: "memory");
    fence();
}
DEV void wait_lds() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); }
DEV void barrier() { fence(); asm volatile("s_barrier" ::: "memory"); fence(); }
template <typename T> DEV void keep(T& v) { asm volatile("" : "+v"(v)); }
DEV f32x4 mfma(i32x8 w, i32x8 a) {  // 16x16x128, format 0 = FP8 E4M3 for both operands; scales 0: the unscaled form
    return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w, a, f32x4{0.f, 0.f, 0.f, 0.f}, 0, 0, 0, 0, 0, 0);
}
DEV u32 bf2(float a, float b) {
    u32 r;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
// Exchanges b of the rows 0..7 with a of the rows 8..15. Of a cache line of every row, a holds the first half and b the second: afterwards a
// holds whole lines, those of the rows 0..7, and b those of the rows 8..15.
DEV void swap8(u32& a, u32& b) {
    constexpr int ROR8 = 0x128;  // row_ror:8
    const u32 x = __builtin_amdgcn_update_dpp(a, b, ROR8, 0xf, 0xc, 0), y = __builtin_amdgcn_update_dpp(b, a, ROR8, 0xf, 0x3, 0);
    a = x; b = y;
}

DEV void acquire() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
DEV int peek(const int* p) { return __scoped_atomic_load_n(p, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); }
DEV void put(u32* p, u32 v) { __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); }
DEV void add(int* p, int n) { __scoped_atomic_fetch_add(p, n, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); }
// The next number of a counter, for lane 0. The address is hidden in a VGPR: for a uniform one the compiler adds up what the lanes ask for and
// waits for the result at once.
DEV int take(int* p) {
    u32 z = 0; keep(z);
    return atomicAdd(p + z, 1);
}

struct Wave {
    u32 base, pb[2], vb;  // LDS addresses of the lane's weights for even and odd column strips; its offset in a DMA
    int lane, r, q, wave;
};
// The number of the lane, hidden from the compiler: what is computed from it is not kept in registers across the main loop.
DEV int lane_id() { int i = threadIdx.x; keep(i); return i; }
DEV Wave lanes(void* lds) {
    Wave w;
    const int i = lane_id();
    w.base = (u32)(uintptr_t)(__attribute__((address_space(3))) uint8_t*)lds;
    w.lane = i & 63; w.wave = uni(i >> 6); w.r = w.lane & 15; w.q = w.lane >> 4;
    w.vb = (w.lane ^ ((w.wave & 2) << 1)) * 16;
#pragma unroll
    for (int h = 0; h < 2; ++h) w.pb[h] = w.base + (w.r >> 3) * 8192 + w.q * 512 + (((w.r & 4) << 1) + (w.r & 3) + 4 * (h ^ (w.r >> 3))) * 16;
    return w;
}
// A line of weights is 4 column strips x 32 K chunks x 16 columns x 16 bytes in memory. In LDS the halves of every 16 columns of the
// odd strips are exchanged: MFMA u takes the columns 32 (u / 2) + 4 (u % 2) + {0..3, 8..11, 16..19, 24..27}, and with the exchange its 16
// lanes read 64 different LDS banks at a time.
template <int CPOL> DEV void dma_line(const Wave& w, rsrc_t rB, int buf, int line) {
    const u32 m = w.base + buf * LINE + w.wave * 4096, s = line * LINE + w.wave * 4096;
#pragma unroll
    for (int j = 0; j < 4; ++j) __builtin_amdgcn_raw_ptr_buffer_load_async_lds(rB, (lds_v*)(uintptr_t)(m + j * 1024), 16, w.vb, s + j * 1024, 0, CPOL);
    fence();
}
// Waits until at most N of the wave's vector memory operations (loads, stores and DMAs, which complete in the order of their issue) are
// under way. The waits for DMAs are written out: nothing else makes the code wait for one.
template <int N> DEV void wait_mem() {
    static_assert(N < 63, "a full counter means no wait");
    fence();
    asm volatile("s_waitcnt vmcnt(%0)" ::"i"(N) : "memory");
    fence();
}
// Point between two lines: the DMAs of the next line, which at least LEFT operations follow, are done, and so are all reads of the last one,
// whose buffer is free now.
template <int LEFT> DEV void point() {
    wait_mem<LEFT>();
    wait_lds();
    barrier();
}
DEV i32x8 read_b(const Wave& w, u32 buf, int i) {  // the lane's weights for step i: MFMA column strip i / KB, 128-column block i % KB of K
    const u32 p = w.pb[i / KB & 1] + buf + i / KB / 2 * 16384 + i % KB * 2048;
    return cat(*(lds_u4*)p, *(lds_u4*)(p + 256));
}

// ---------------------------------------------------------------- scratch: [part][sorted row][PIECE bytes]
// A value is a bf16 with 4 bits of exponent: 8 values in 12 bytes. The values of a row are scaled by 2^-e, which makes them smaller than 1,
// and by 2^-111, after which the upper 4 bits of a bf16 exponent are zero. They have the precision of bf16 down to 2^-15 of the row's bound
// 2^e and an absolute error of 2^-23 of it below. The zero bits of the first three pairs hold the fourth.
DEV u32 part_at(int part, int nblk) { return part * nblk * (BM * PIECE); }
DEV u32 half2(float a, float b) {
    a *= 0x1p-111f; keep(a);
    b *= 0x1p-111f; keep(b);
    return bf2(a, b);
}
DEV u32 rotr(u32 x, int n) { return __builtin_rotateright32(x, n); }
DEV void pack(u32* d, const u32* p, const u32* q) {  // the 12 bits of a value of the last pair, cyclically: 15, 0..10
    d[0] = p[0] | (rotr(q[1], 4) & 0x78007800u);
    d[1] = p[1] | (q[1] << 8 & 0x78007800u);
    d[2] = q[0] | (q[1] << 4 & 0x78007800u);
}
DEV void add_unpacked(float* c, u32x3 v, float f) {
    const u32 p3 = (rotr(v.x, 28) & 0x80078007u) | (v.y >> 8 & 0x00780078u) | (v.z >> 4 & 0x07800780u);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        c[2 * i] = __builtin_fmaf(__uint_as_float(v[i] << 16 & 0x87ff0000u), f, c[2 * i]);
        c[2 * i + 1] = __builtin_fmaf(__uint_as_float(v[i] & 0x87ff0000u), f, c[2 * i + 1]);
    }
    c[6] = __builtin_fmaf(__uint_as_float(p3 << 16), f, c[6]);
    c[7] = __builtin_fmaf(__uint_as_float(p3 & 0xffff0000u), f, c[7]);
}

// ---------------------------------------------------------------- plan
struct Plan { int groups, pieces, s0, s1, items; };  // pieces of 512 rows of the shared expert, its sorted rows s0..s1-1; items of 16 tokens

// The sum of v over the lanes 0..lane of the wave.
DEV int scan(int v) {
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, 0);  // row_shr:1
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, 0);
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, 0);
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, 0);
    const int row = threadIdx.x >> 4 & 3;
    const int a = __builtin_amdgcn_readlane(v, 15), b = __builtin_amdgcn_readlane(v, 31), c = __builtin_amdgcn_readlane(v, 47);
    return v + (row > 0 ? a : 0) + (row > 1 ? b : 0) + (row > 2 ? c : 0);
}
// Every workgroup makes the list of groups and queues from the experts of the blocks. There is a queue per workgroup.
DEV Plan plan(const Args& a, Lds& m) {
    const int i = threadIdx.x, lane = i & 63, wave = uni(i >> 6);  // i: expert, first of the groups i, i + 512, .., first of the blocks i, ..
    static_assert(MAXE == 512, "one lane per expert");
    constexpr int R = (MAXBLK + 511) / 512;
    m.first[i] = 0; m.last[i] = -1;
    int e[R], nx[R];  // experts of a block and of the one behind it
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int b = i + 512 * j;
        e[j] = b < a.nblk ? a.seid[b] : 0; nx[j] = b + 1 < a.nblk ? a.seid[b + 1] : 0;
    }
    const int nblk = a.nvalid[0] / BM;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int b = i + 512 * j;
        if (b == nblk - 1 || (b < nblk && nx[j] != e[j])) m.last[e[j]] = b;
        if (b < nblk - 1 && nx[j] != e[j]) m.first[nx[j]] = b + 1;
    }
    if (i == 0 && nblk > 0) m.first[e[0]] = 0;
    __syncthreads();
    // sums over the routed experts of (groups | blocks << 16)
    const int sh = a.ne - 1, f = m.first[i], c = i == sh ? 0 : m.last[i] - f + 1, ng = (c + GB - 1) / GB, n = ng | c << 16;
    Plan p;
    p.s0 = uni(m.first[sh] * BM); p.s1 = uni((m.last[sh] + 1) * BM);
    int before = scan(n) - n;
    if (lane == 63) m.sum[wave] = before + n;
    __syncthreads();
    const int s = scan(lane < 8 ? m.sum[lane] : 0), sum = __builtin_amdgcn_readlane(s, 7), groups = sum & 0xffff;
    before += wave ? __builtin_amdgcn_readlane(s, wave - 1) : 0;
    constexpr int CW = 5;  // cost of a line of a group: 32 KB of weights and 6 KB of results per block
    const int total = ((sum >> 16) + CW * groups) * CH;
    const int least = c / (ng ? ng : 1), more = c - ng * least;  // blocks of a group; the first groups have one more
    for (int j = 0; j < ng; ++j) {
        const int g = (before & 0xffff) + j, b = least * j + (j < more ? j : more), nb = least + (j < more);
        m.grp[g] = (f + b) | (nb - 1) << 12 | i << 15;
        m.at[g] = ((before >> 16) + b + CW * g) * CH;
    }
    __syncthreads();
    const float ft = (float)total, per = 1.f / (float)a.nw, inv = 1.f / ft;
    auto start = [&](int q) __attribute__((always_inline)) { return (int)(ft * ((float)q * per)); };  // cost before queue q: all are alike
    for (int g = i; g < groups; g += 512) {  // the queues that begin in group g
        const int ent = m.grp[g], from = m.at[g], cost = (ent >> 12 & 7) + 1 + CW, rcp = (int)(65536.f * __builtin_amdgcn_rcpf((float)cost)) + 1;
        int q = (int)__builtin_ceilf((float)from * inv * (float)a.nw - 0.01f), split = 0;  // start(q) >= from, or the queue before that one
        while (q < a.nw && start(q) < from) ++q;
        for (; q < a.nw; ++q) {
            const int d = start(q) - from;
            if (d >= cost * CH) break;
            const int k = (d + cost - 1) * rcp >> 16;  // d / cost, rounded up
            m.qs[q] = g * CH + k;
            if (split == 0) split = k & (CH - 1);
        }
        if (split) m.grp[g] = ent | split << 24;
    }
    if (groups == 0 && i < a.nw) m.qs[i] = 0;
    if (i == 0) m.qs[a.nw] = groups * CH;
    __syncthreads();
    p.groups = groups; p.pieces = (p.s1 - p.s0 + 511) / 512; p.items = (a.tok + 15) / 16;
    return p;
}
// pos of the shared expert's rows, by the first workgroups: they are dispatched before the others, which may wait for them.
DEV void shared_rows(const Args& a, const Plan& p) {
    if ((int)blockIdx.x >= p.pieces) return;
    for (int k = blockIdx.x; k < p.pieces; k += a.nw) {
        const int i = p.s0 + k * 512 + threadIdx.x;
        if (i < p.s1) {
            const int id = a.sid[i], tk = id & 0xffffff;
            if (tk < a.tok) put(&a.pos[tk * SLOTS + ((u32)id >> 24)], i | SHARED);
        }
    }
    wait_mem<0>();
    barrier();
    if (threadIdx.x == 0) add(&a.state[S_SHD], (p.pieces - blockIdx.x + a.nw - 1) / a.nw);
}

// ---------------------------------------------------------------- a tile
struct Tile { int id, g, b0, nb, e, part; rsrc_t rB; };
DEV Tile open(const Args& a, const Lds& m, int id, bool ok) {
    const int ent = uni(m.grp[ok ? id / CH : 0]);
    Tile t;
    // A group shared by two queues begins, for the second one, at part 0: the last tiles of every queue are of the last parts, so that the
    // reduction of the first parts can start while they are computed.
    t.id = id; t.g = id / CH; t.part = (id - (ent >> 24)) & (CH - 1); t.b0 = ent & 0xfff; t.nb = ((ent >> 12) & 7) + 1; t.e = (ent >> 15) & 511;
    t.rB = rsrc(a.w2 + (size_t)t.e * (DIM * INTER), ok ? DIM * INTER : 0);  // without a tile the DMAs touch no memory
    return t;
}

struct Rows {
    i32x8 A[NG][KB]; float sc[NG][KB];  // activations of the row groups, activation scale x routed weight x 2^-e
    u32 vo[NG][2];                      // where the lane's two stores of a cache line go, NOWHERE for a padding row
};
struct Ids { int id[NG]; float wt[NG]; };  // sid and swt of the lane's rows
DEV float row_max(float m) {               // over the lanes q = 0..3 of a row
    u32x2 p = __builtin_amdgcn_permlane16_swap(__float_as_uint(m), __float_as_uint(m), 0, 0);
    m = __builtin_fmaxf(__uint_as_float(p.x), __uint_as_float(p.y));
    p = __builtin_amdgcn_permlane32_swap(__float_as_uint(m), __float_as_uint(m), 0, 0);
    return __builtin_fmaxf(__uint_as_float(p.x), __uint_as_float(p.y));
}
DEV int row_index(const Wave& w, const Tile& t, int g) {  // row group g of the wave
    const int rg = w.wave + 8 * g;
    return (t.b0 + (rg >> 2)) * BM + (rg & 3) * 16 + w.r;
}
DEV void load_ids(const Args& a, const Wave& w, const Tile& t, Ids& d) {
    const rsrc_t rI = rsrc(a.sid, a.nblk * BM * 4), rW = rsrc(a.swt, a.nblk * BM * 4);
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const u32 i = row_index(w, t, g) * 4;
        d.id[g] = load1(rI, i); d.wt[g] = __uint_as_float(load1(rW, i));
    }
}
template <int NGR> DEV void load_rows(const Args& a, const Wave& w, const Tile& t, const Ids& d, Rows& R) {
    const rsrc_t rA = rsrc(a.a2, a.tok * SLOTS * INTER), rS = rsrc(a.a2s, a.tok * SLOTS * 16);
    f32x4 sw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) sw[k] = ((const f32x4*)a.w2s)[t.e * (DIM / 128) + w.q * 8 + k];
#pragma unroll
    for (int g = 0; g < NGR; ++g) {
        const int i = row_index(w, t, g), tk = d.id[g] & 0xffffff, row = tk * SLOTS + ((u32)d.id[g] >> 24);
        const bool ok = tk < a.tok;
        const u32 va = ok ? row * INTER + w.q * 32 : NOWHERE;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) R.A[g][kb] = cat(load4(rA, va + kb * 128), load4(rA, va + kb * 128 + 16));
        const u32x4 s = load4(rS, ok ? row * 16 : NOWHERE);
        float sc[KB], sum[KB], m = 0.f;
        // 2^e: above every |result| of the row, which is at most sum |act| x the largest FP8 weight, 448. The sums are MFMAs with weights of 1.
        // keep(): no v_pk_mul_f32 or v_pk_fma_f32 with op_sel, whose low half gfx950 can get wrong beside MFMAs of another wave, as the ones
        // here (ROCm/TheRock#10109).
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            sc[kb] = __uint_as_float(s[kb]) * d.wt[g];
            keep(sc[kb]);
            sum[kb] = mfma(i32x8(0x38383838), R.A[g][kb] & 0x7f7f7f7f)[0] * __builtin_fabsf(sc[kb]);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float b = 0.f;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                b = __builtin_fmaf(sum[kb], sw[k][kb], b);
                keep(b);
            }
            m = __builtin_fmaxf(m, b);
        }
        const int e = __builtin_isfinite(sum[0] + sum[1] + sum[2] + sum[3]) ? __builtin_amdgcn_frexp_expf(row_max(m) * (1.01f * 448.f)) : E_MAX;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) R.sc[g][kb] = __builtin_amdgcn_ldexpf(sc[kb], -e);
        R.vo[g][0] = ok ? i * PIECE + w.q * 16 : NOWHERE;
        R.vo[g][1] = R.vo[g][0] + 64;
        swap8(R.vo[g][0], R.vo[g][1]);
        if (w.q == 0 && ok) put(&a.pos[row], i | (e + E_BIAS) << 18);
    }
}

// The lane (q, r) ends up with the columns 32 s + 8 q + 4 h + i of its row r (s = u / 2, h = u % 2, i: element of the MFMA result): 6 words.
// Four lines make 24 words per lane, 384 bytes per row, which are stored in whole cache lines: smaller pieces cost much more memory time.
template <int NGR> DEV void compute(const Wave& w, const Rows& R, const float (&s)[NG][KB], u32 so, int l, rsrc_t rC, u32 (*D)[24]) {
    // 16 steps (u, kb) of NGR MFMAs. RB steps of weights are in registers or on their way, a result is added up LAG MFMAs later.
    constexpr int RB = NGR == 3 ? 3 : 6, LAG = 3, N = 4 * KB * NGR;
    const u32 buf = l * LINE;
    i32x8 B[RB];
    f32x4 P[N];
    float c[4][NGR][4];
    u32 o[4][NGR][2];
#pragma unroll
    for (int i = 0; i < RB; ++i) B[i] = read_b(w, buf, i);
    fence();
#pragma unroll
    for (int j = 0; j < N + LAG; ++j) {
        if (j < N) {
            const int i = j / NGR;
            P[j] = mfma(B[i % RB], R.A[j % NGR][i % KB]);
            fence();
            if (j % NGR == NGR - 1 && i + RB < 4 * KB) B[i % RB] = read_b(w, buf, i + RB);
        }
        if (j >= LAG) {
            const int k = j - LAG, g = k % NGR, kb = k / NGR % KB, u = k / NGR / KB;
            float* x = c[u][g];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = kb == 0 ? P[k][i] * s[g][0] : __builtin_fmaf(P[k][i], s[g][kb], x[i]);
                keep(x[i]);  // no v_pk_fma_f32, which cannot be issued while an MFMA runs
            }
            if (kb == KB - 1) {
                o[u][g][0] = half2(x[0], x[1]);
                o[u][g][1] = half2(x[2], x[3]);
                if (u & 1) pack(D[g] + l * 6 + u / 2 * 3, o[u - 1][g], o[u][g]);
            }
        }
        fence();
    }
    if (l == 0) return;
#pragma unroll
    for (int g = 0; g < NGR; ++g) {
        u32* d = D[g] + (l - 1) * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) swap8(d[i], d[i + 4]);
#pragma unroll
        for (int k = 0; k < 2; ++k) store4<SC1>(rC, R.vo[g][k], so + (l - 1) * 128, u32x4{d[4 * k], d[4 * k + 1], d[4 * k + 2], d[4 * k + 3]});
    }
}

// What is under way between two tiles.
struct Pipe {
    int taken;  // in lane 0: the next number from the queue. An atomic completes behind all DMAs that are older: it is asked for a tile ahead
    int done;   // part of the last tile, whose results are not counted yet, or -1
    Ids ids;    // of the next group
};
DEV void count(const Args& a, Pipe& p) {  // the results of the last tile are in memory
    if (threadIdx.x == 0 && p.done >= 0) add(&a.state[S_DONE + p.done * PSTEP], 1);
    p.done = -1;
}
// All lines of tile t, whose lines 0..NBUF-2 are on their way. Starts the first DMAs of the next tile of queue q and returns it in t; false if
// the queue is empty.
template <int NGR> DEV bool run(const Args& a, const Wave& w, Lds& m, Tile& t, int q, const Rows& R, Pipe& p) {
    const rsrc_t rC = rsrc(a.C, (u32)a.nblk * BM * PIECE * CH);
    const_f1* ws = (const_f1*)(a.w2s + (t.e * 64 + t.part * L) / 2 * KB);
    const u32 so = uni(part_at(t.part, a.nblk));
    Tile nx;
    bool more = false;
    float s[NG][KB];
    u32 D[NG][24];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        // after the DMAs of line l: those of two lines and the stores of three lines, or the more numerous loads of load_rows
        static_assert(NBUF == 4 && L == 4, "counts of the waits");
        if (l == 0) point<2 * 4 + 6 * NGR>();
        else point<2 * 4 + 4 * NGR>();
        if (l == 0 && threadIdx.x == 0) {
            m.msg[M_TAKEN] = p.taken;
            p.taken = take(&a.state[q * QSTEP]);
        }
        if (l == 1) {
            const int id = uni(m.qs[q] + m.msg[M_TAKEN]);
            more = id < uni(m.qs[q + 1]);
            nx = open(a, m, id, more);
            if (more && nx.g != t.g) load_ids(a, w, nx, p.ids);
        }
        if (l == 3) {  // the DMAs of this line are younger than all stores of the last tile
            count(a, p);
            p.done = t.part;
        }
        if (l == 0) dma_line<NT>(w, t.rB, NBUF - 1, t.part * L + NBUF - 1);
        else dma_line<NT>(w, nx.rB, l - 1, nx.part * L + l - 1);
        if constexpr (NGR > 0) {
            if (l % 2 == 0)
#pragma unroll
                for (int j = 0; j < NGR * KB; ++j) s[j / KB][j % KB] = R.sc[j / KB][j % KB] * ws[l / 2 * KB + j % KB];
            compute<NGR>(w, R, s, so, l, rC, D);
        }
    }
    t = nx;
    return more;
}
// The tiles up to the next group: the rows stay in registers.
template <int NGR> DEV bool rows_and_run(const Args& a, const Wave& w, Lds& m, Tile& t, int q, Pipe& p) {
    Rows R;
    if constexpr (NGR > 0) load_rows<NGR>(a, w, t, p.ids, R);
    const int g = t.g;
    bool more;
    do more = run<NGR>(a, w, m, t, q, R, p); while (more && t.g == g);
    return more;
}

// ---------------------------------------------------------------- reduction
// An item is 16 tokens x a part for one wave. What it asks for as soon as it has its number: pos of the 9 slots and the activations of the
// shared expert's rows.
struct Item { u32x4 p0, p1; u32 p8; u32x4 A[KB][2], as; };
// Items of a part until there are none left. The shared expert's weights for the part stay in LDS. A slot counts if the sorted row it points
// to is its own, so that pos needs no initialisation.
DEV void reduce(const Args& a, Lds& m, int part, int items) {
    const Wave w = lanes(m.ring);
    constexpr int RS = SLOTS - 1, NS = 3;  // NS slots are in registers or on their way
    const rsrc_t rP = rsrc(a.pos, a.tok * SLOTS * 4), rI = rsrc(a.sid, a.nblk * BM * 4), rC = rsrc(a.C, (u32)a.nblk * BM * PIECE * CH);
    const rsrc_t rA = rsrc(a.a2, a.tok * SLOTS * INTER), rS = rsrc(a.a2s, a.tok * SLOTS * 16), rW = rsrc(a.swt, a.nblk * BM * 4);
    const rsrc_t rB = rsrc(a.w2 + (size_t)(a.ne - 1) * (DIM * INTER), DIM * INTER), rO = rsrc(a.out, (u32)a.tok * DIM * 2);
    const rsrc_t rN = rsrc(a.state + S_NEXT + part * PSTEP, 4);
    const_f1* ws = (const_f1*)(a.w2s + ((a.ne - 1) * 32 + part * (L / 2)) * KB);
    const int nv = ((const_i1*)a.nvalid)[0];
    const u32 cs = uni(part_at(part, a.nblk)), os = part * L * 128;
    // The next number for lane 0. The other lanes are out of bounds: a branch around the atomic costs many registers.
    auto number = [&]() __attribute__((always_inline)) { return __builtin_amdgcn_raw_ptr_buffer_atomic_add_i32(1, rN, w.lane * 4, 0, 0); };
    auto ask = [&](int it) __attribute__((always_inline)) {
        const u32 t = it * 16 + w.r, va = (t * SLOTS + 8) * INTER + w.q * 32;
        Item n;
        n.p0 = load4(rP, t * 36); n.p1 = load4(rP, t * 36 + 16); n.p8 = load1(rP, t * 36 + 32);
#pragma unroll
        for (int k = 0; k < 2 * KB; ++k) n.A[k / 2][k % 2] = load4(rA, va + k / 2 * 128 + k % 2 * 16);
        n.as = load4(rS, (t * SLOTS + 8) * 16);
        return n;
    };

    int nx = number();
#pragma unroll
    for (int l = 0; l < L; ++l) dma_line<0>(w, rB, l, part * L + l);
    bool first = true;  // the DMAs are under way
    int it = uni(nx);
    Item n = ask(it);
    while (it < items) {
        const int t = it * 16 + w.r;
        u32 p[SLOTS], vo[RS], id[SLOTS];
        p[8] = n.p8;
#pragma unroll
        for (int j = 0; j < RS; ++j) {
            p[j] = j < 4 ? n.p0[j & 3] : n.p1[j & 3];
            vo[j] = p[j] & SHARED ? NOWHERE : (p[j] & ROWS) * PIECE + w.q * 16;
        }
#pragma unroll
        for (int j = 0; j < SLOTS; ++j) id[j] = load1(rI, (p[j] & ROWS) * 4);
        const float wt = __uint_as_float(load1(rW, (p[8] & ROWS) * 4));
        // A row's 384 bytes in one go: 24 words per lane. The first ones are asked for before it is known if the rows are the right ones: any
        // bits are finite numbers.
        u32x4 V[NS][6];
        auto load = [&](int j) __attribute__((always_inline)) {
#pragma unroll
            for (int k = 0; k < 6; ++k) V[j % NS][k] = load4(rC, vo[j], cs + k * 64);
        };
#pragma unroll
        for (int j = 0; j < NS; ++j) load(j);
        int e[RS], em = -64;
#pragma unroll
        for (int j = 0; j < RS; ++j) {
            const bool ok = (p[j] & ROWS) < (u32)nv && id[j] == (u32)(j << 24 | t) && !(p[j] & SHARED);
            vo[j] = ok ? vo[j] : NOWHERE;
            e[j] = ok ? (int)(p[j] >> 18 & 511) - E_BIAS : -(1 << 20);
            em = em > e[j] ? em : e[j];
        }
        float f[RS];
#pragma unroll
        for (int j = 0; j < RS; ++j) f[j] = __builtin_amdgcn_ldexpf(1.f, e[j] - em + 111);  // the sum is computed in units of 2^em
        float c[L * 16];
        {   // the shared expert; the row of a token without a valid slot can hold anything
            const bool sh = (p[8] & ROWS) < (u32)nv && id[8] == (u32)(8 << 24 | t) && (p[8] & SHARED);
            const u32 on = sh ? ~0u : 0u;
            i32x8 A[KB];
            float sa[KB], s[KB];
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                A[kb] = cat(n.A[kb][0] & on, n.A[kb][1] & on);
                sa[kb] = sh ? __builtin_amdgcn_ldexpf(__uint_as_float(n.as[kb]) * wt, -em) : 0.f;
            }
            if (first) point<24>();  // the DMAs of all waves, which the loads of the item follow
            first = false;
            // 64 MFMAs, whose weights are read RB ahead and whose results are added up LAG later
            constexpr int RB = 2, LAG = 1, N = L * 4 * KB;
            i32x8 B[RB];
            f32x4 P[N];
            auto weights = [&](int j) __attribute__((always_inline)) { return read_b(w, j / (4 * KB) * LINE, j % (4 * KB)); };
#pragma unroll
            for (int i = 0; i < RB; ++i) B[i] = weights(i);
#pragma unroll
            for (int j = 0; j < N + LAG; ++j) {
                if (j < N) {
                    P[j] = mfma(B[j % RB], A[j % KB]);
                    fence();
                    if (j + RB < N) B[j % RB] = weights(j + RB);
                }
                if (j >= LAG) {
                    const int k = j - LAG, kb = k % KB;
                    if (k % (8 * KB) == 0)
#pragma unroll
                        for (int i = 0; i < KB; ++i) s[i] = sa[i] * ws[k / (8 * KB) * KB + i];
                    float* x = c + k / KB * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) x[i] = kb == 0 ? P[k][i] * s[0] : __builtin_fmaf(P[k][i], s[kb], x[i]);
                }
                fence();
            }
        }
        // The next number is taken behind the loads of slot TAKE + NS, and the next item is asked for as soon as these have come back.
        constexpr int TAKE = 2;
#pragma unroll
        for (int j = 0; j < RS; ++j) {
#pragma unroll
            for (int h = 0; h < 2 * L; ++h) {
                const int d = 3 * h;
                add_unpacked(c + 8 * h, u32x3{V[j % NS][d / 4][d % 4], V[j % NS][(d + 1) / 4][(d + 1) % 4], V[j % NS][(d + 2) / 4][(d + 2) % 4]}, f[j]);
                fence();
            }
            if (j + NS < RS) load(j + NS);
            if (j == TAKE) nx = number();
            if (j == TAKE + NS) {
                it = uni(nx);
                n = ask(it);
            }
            fence();
        }
        u32 v0 = t * (DIM * 2) + w.q * 16, v1 = v0 + 64;
        swap8(v0, v1);
#pragma unroll
        for (int l = 0; l < L; ++l) {
            u32 y[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = bf2(__builtin_amdgcn_ldexpf(c[16 * l + 2 * i], em), __builtin_amdgcn_ldexpf(c[16 * l + 2 * i + 1], em));
#pragma unroll
            for (int i = 0; i < 4; ++i) swap8(y[i], y[i + 4]);
            store4<NT>(rO, v0, os + l * 128, u32x4{y[0], y[1], y[2], y[3]});
            store4<NT>(rO, v1, os + l * 128, u32x4{y[4], y[5], y[6], y[7]});
        }
    }
    if (first) point<0>();
    wait_lds();
    barrier();
}

// ---------------------------------------------------------------- kernel
static constexpr int NONE = 1 << 30;
// What to do next: a tile (>= 0) of queue q, ~part to reduce, or NONE. The tiles of the own queue come first, then a part that is complete, then
// the tiles of others. A workgroup only waits for tiles that running workgroups work on.
DEV int next(const Args& a, Lds& m, const Plan& p, int& q, bool own, int taken) {
    for (;; own = false) {
        if (!own) {
            if (threadIdx.x == 0) m.msg[M_TILES] = m.msg[M_PART] = m.msg[M_REST] = 0;
            __syncthreads();
            const int v = lane_id();
            if (v < a.nw) {
                const int left = m.qs[v + 1] - m.qs[v] - peek(&a.state[v * QSTEP]);
                // most tiles left, among equals the next queue
                if (left > 0) atomicMax(&m.msg[M_TILES], (left < 1023 ? left : 1023) << 18 | (MAXQ - 1 - ((v - q) & (MAXQ - 1))) << 9 | v);
            }
            if (v < CH) {
                const int* c = a.state + v * PSTEP;
                const int rest = p.items - peek(c + S_NEXT), done = peek(c + S_DONE), shd = peek(&a.state[S_SHD]), at = peek(c + S_AT);
                if (rest > 0) {
                    atomicMax(&m.msg[M_REST], 1);
                    // Most items per workgroup, among equals the next part. The later parts, written last and partly still in the infinity cache, get
                    // up to twice as many workgroups.
                    const int score = rest * (CH + v) * 64 / (at + 1) + 1;
                    if (done == p.groups && shd == p.pieces) atomicMax(&m.msg[M_PART], score << 4 | ((v - (int)blockIdx.x) & (CH - 1)));
                }
                acquire();  // the results of the tiles whose number was just read are visible from here on
            }
            __syncthreads();
            const int tiles = uni(m.msg[M_TILES]), rest = uni(m.msg[M_REST]), part = uni(m.msg[M_PART]);
            __syncthreads();
            if (part) {
                const int r = ((part & (CH - 1)) + blockIdx.x) & (CH - 1);
                if (threadIdx.x == 0) add(&a.state[S_AT + r * PSTEP], 1);
                return ~r;
            }
            if (!tiles) {
                if (!rest) return NONE;
                __builtin_amdgcn_s_sleep(4);
                continue;
            }
            q = tiles & (MAXQ - 1);
        }
        if (threadIdx.x == 0) m.msg[M_TAKEN] = own ? taken : atomicAdd(&a.state[q * QSTEP], 1);
        __syncthreads();
        const int id = uni(m.qs[q] + m.msg[M_TAKEN]), end = uni(m.qs[q + 1]);
        __syncthreads();
        if (id < end) return id;
    }
}

extern "C" __global__ void __launch_bounds__(512) down_tile(Args a) {
    __shared__ __align__(1024) Lds m;
    const Wave w = lanes(m.ring);
    int q = blockIdx.x;
    Pipe pipe;
    pipe.taken = threadIdx.x == 0 ? take(&a.state[q * QSTEP]) : 0;
    pipe.done = -1;
    const Plan p = plan(a, m);
    shared_rows(a, p);
    for (bool own = true;; own = false) {
        const int id = next(a, m, p, q, own, pipe.taken);
        if (id == NONE) break;
        if (id < 0) {
            reduce(a, m, ~id, p.items);
            continue;
        }
        Tile t = open(a, m, id, true);
        if (threadIdx.x == 0) pipe.taken = take(&a.state[q * QSTEP]);
        load_ids(a, w, t, pipe.ids);
#pragma unroll
        for (int l = 0; l < NBUF - 1; ++l) dma_line<NT>(w, t.rB, l, t.part * L + l);
        for (bool more = true; more;) {
            const int ng = (4 * t.nb + 7 - w.wave) >> 3;
            if (ng == 3) more = rows_and_run<3>(a, w, m, t, q, pipe);
            else if (ng == 2) more = rows_and_run<2>(a, w, m, t, q, pipe);
            else if (ng == 1) more = rows_and_run<1>(a, w, m, t, q, pipe);
            else more = rows_and_run<0>(a, w, m, t, q, pipe);
        }
        point<0>();  // the stores of the last tile, the zeros of the DMAs without a tile
        count(a, pipe);
    }
    // the last workgroup clears the state for the next call
    wait_mem<0>();
    if (threadIdx.x == 0) m.msg[M_TAKEN] = atomicAdd(&a.state[S_EXIT], 1);
    __syncthreads();
    if (m.msg[M_TAKEN] == a.nw - 1)
        for (int i = threadIdx.x; i < S_SIZE; i += 512) a.state[i] = 0;
}
