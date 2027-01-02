// Muse Spark MoE finalize fused with the TP8 all-reduce of its output, column-split two-shot form (gfx950, xGMI
// peers), for the batches between the one-shot and two-stage forms of finalize_allreduce.hip (16-88 rows).
//
// Grid M x 8 / spb blocks of 256 threads; block b handles row r = b % M and column slices g0 .. g0 + spb - 1,
// g0 = (b / M) * spb (so the slices of a row land on the same XCD: b % 8 == r % 8 for M % 8 == 0). The launcher picks
// spb so the grid stays <= 256 blocks; the row's loads and sums of squares are shared by the block's slices.
// Slice s = the 16 columns held by each of threads [32 s, 32 s + 32) in the FlyDSL thread mapping (thread t holds
// columns t*4 + c*1024 + j, c, j in 0..3), i.e. 4 chunks of 128 columns; its owner is rank s (two-shot
// reduce-scatter / all-gather).
//   1. every block computes each local slot's sum of squares over the whole row with the FlyDSL reduction order
//      (thread: c then j; wave xor shuffle 32..1; waves 0..3 in order), no FMA contraction. The row chunks are loaded
//      once (COLS_G local slots per round trip, buffer loads) and kept in registers for step 2;
//   2. the slice's 32 threads build the finalized partial of their 16 columns (route-weighted sum in slot order) and
//      push it (1 KB, two 16-byte packs per thread) to the owner's stage-1 inbox;
//   3. the owner block sums the 8 partials in RANK ORDER 0..7 in fp32 with one bf16 rounding (bitwise what aiter's
//      lamportAllReduceTwoShotWaveSplit does) and pushes the sum to the 7 other ranks' stage-2 inbox; every rank
//      writes the slice of the row to `out`.
// Lamport: data is its own flag (bf16 -0.0 sentinel, senders map -0.0 to +0.0); every (row, slice) position has a
// call counter advanced identically on all ranks; call c uses inbox slot c % 3 and re-arms slot (c + 2) % 3 records
// in this rank's inbox (the owner its 7 stage-1 records, the others their stage-2 record). Inbox accesses are raw
// buffer ops with the sc0|sc1 cache policy on coarse-grained IPC memory; readers poll with volatile loads.
#include <hip/hip_runtime.h>
#include <cstdint>

#define MAX_NR 8
#define NS 8
#define HID 4096
#define TOPK 8
#define COLS_G 2  // local slots loaded per round trip
#define REC_BYTES 1024
#define REC_PACKS 64
#define SENT2 0x80008000u

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;
#define CPOL_SYS 17  // sc0 | sc1: system-coherent stores to the peers' inboxes

struct Peers {
    uint8_t* inbox[MAX_NR];
};

struct Args {
    const uint16_t* y;
    const uint16_t* gamma;
    const float* scores;
    const int32_t* ids;
    uint16_t* out;
    Peers peers;
    int32_t* state;          // [max_rows * 8] call counter per (row, slice)
    int32_t local_start;
    int32_t num_local;
    float eps;
    float gain;
    int32_t rank;
    int32_t rows;
    uint32_t max_rows;
    uint32_t spb;            // column slices per block (1, 2, 4 or 8); grid = rows * 8 / spb
};
static_assert(sizeof(Args) == 144, "Args is mirrored by a ctypes struct");
static_assert(offsetof(Args, state) == 104 && offsetof(Args, local_start) == 112 && offsetof(Args, spb) == 140,
              "Args is mirrored by _ColsArgs in finalize_allreduce.py");

__device__ __forceinline__ rsrc_t make_rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc((void*)base, 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ void bst_x4(rsrc_t r, uint32_t off, uint4 v) {
    u32x4 t = {v.x, v.y, v.z, v.w};
    __builtin_amdgcn_raw_buffer_store_b128(t, r, off, 0, CPOL_SYS);
}
__device__ __forceinline__ uint4 bld_x4(rsrc_t r, uint32_t off) {
    u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, 17 | (1u << 31));
    asm volatile("" ::: "memory");
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float bf2f(uint32_t b16) { return __uint_as_float(b16 << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ uint32_t no_neg_zero(uint32_t b16) { return b16 == 0x8000u ? 0u : b16; }
__device__ __forceinline__ bool has_sentinel(uint4 v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    bool hit = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) hit |= ((w[i] & 0xffffu) == 0x8000u) | ((w[i] >> 16) == 0x8000u);
    return hit;
}
__device__ __forceinline__ uint4 poll(rsrc_t r, uint32_t off) {
    uint4 t = bld_x4(r, off);
    while (has_sentinel(t)) t = bld_x4(r, off);
    return t;
}
__device__ __forceinline__ uint32_t pk2(float lo, float hi) {
    return no_neg_zero(f2bf(lo)) | (no_neg_zero(f2bf(hi)) << 16);
}

// Inbox of rank R: stage-1 [3 slots][8 senders][max_rows] records of slice R, then stage-2 [3][max_rows][8 slices].
__device__ __forceinline__ uint32_t s1_off(const Args& a, uint32_t slot, int sender, int row) {
    return ((slot * NS + sender) * a.max_rows + row) * REC_BYTES;
}
__device__ __forceinline__ uint32_t s2_off(const Args& a, uint32_t slot, int row, int slice) {
    return (3u * NS * a.max_rows + (slot * a.max_rows + row) * NS + slice) * REC_BYTES;
}

// record position p (0..63) of slice s: thread i = p / 2 of the slice, packs k = 8h..8h+7 (h = p % 2) of its 16
// values, i.e. columns (32 s + i) * 4 + (2h + q) * 1024 + j, q in 0..1, j in 0..3.
__device__ __forceinline__ void write_out(uint16_t* outrow, int s, int p, uint4 v) {
    const int col = (32 * s + (p >> 1)) * 4 + (p & 1) * 2048;
    *(uint2*)(outrow + col) = make_uint2(v.x, v.y);
    *(uint2*)(outrow + col + 1024) = make_uint2(v.z, v.w);
}

// ~102 VGPRs uncapped; a cap of 8 waves (64 VGPRs) spills and loses 5 us (MI355X).
#define COLS_WPE 4
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(COLS_WPE)))
muse_finalize_allreduce_cols(Args a) {
    const int M = a.rows;
    const int spb = (int)a.spb;
    const int r = blockIdx.x % M, g0 = (blockIdx.x / M) * spb;  // this block's slices: g0 .. g0 + spb - 1
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int posn = r * NS + g0;  // every slice of a row advances its counter on every call: all equal
    const uint32_t call = (uint32_t)a.state[posn];
    const uint32_t slot = call % 3u, prev = (call + 2u) % 3u;
    const bool owner = (a.rank >= g0 && a.rank < g0 + spb);  // the block holds the slice this rank owns
    __shared__ float sums[TOPK * 4];
    __shared__ uint4 part[NS][REC_PACKS];

    uint32_t mask = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int e = a.ids[r * TOPK + k];
        mask |= (e >= a.local_start && e < a.local_start + a.num_local) ? (1u << k) : 0u;
    }
    // The route weights and push targets are read with the ids, off the critical path after the barrier.
    float scr[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) scr[k] = a.scores[r * TOPK + k];
    const int ts = tid >> 5;  // the slice this thread's 16 columns belong to
    uint8_t* const push_dst = a.peers.inbox[ts];
    uint8_t* const bc_dst0 = a.peers.inbox[2 * wave];
    uint8_t* const bc_dst1 = a.peers.inbox[2 * wave + 1];
    float scl[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint2 g = *(const uint2*)(a.gamma + tid * 4 + c * 1024);
        const uint32_t gw[4] = {g.x & 0xffffu, g.x >> 16, g.y & 0xffffu, g.y >> 16};
#pragma unroll
        for (int j = 0; j < 4; ++j) scl[c * 4 + j] = bf2f(f2bf(bf2f(gw[j]) + a.gain));
    }
    // Each local slot's row chunks are loaded once per block, COLS_G slots per round trip, and kept in registers for
    // both the sum of squares (FlyDSL order) and the slice's finalize (route-weighted sum in ascending slot order).
    const rsrc_t my = make_rsrc(a.peers.inbox[a.rank]);
    const bool slicer = ts >= g0 && ts < g0 + spb;
    float st[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) st[q] = 0.f;
    for (uint32_t m = mask; m;) {
        int ks[COLS_G];
        bool vk[COLS_G];
        uint2 raw[COLS_G][4];
#pragma unroll
        for (int g = 0; g < COLS_G; ++g) {
            vk[g] = m != 0u;
            ks[g] = vk[g] ? __builtin_ctz(m) : 0;
            m &= m - 1u;
            // an empty batch entry: num_records 0, the loads return 0 without touching memory
            const rsrc_t yr = __builtin_amdgcn_make_buffer_rsrc((void*)(a.y + (size_t)(r * TOPK + ks[g]) * HID), 0,
                                                               vk[g] ? HID * 2 : 0, 0x00020000);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(yr, (tid * 4 + c * 1024) * 2, 0, 0);
                raw[g][c] = make_uint2(v[0], v[1]);
            }
        }
#pragma unroll
        for (int g = 0; g < COLS_G; ++g) {
            if (!vk[g]) continue;
            float ss = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t yw[4] = {raw[g][c].x & 0xffffu, raw[g][c].x >> 16, raw[g][c].y & 0xffffu, raw[g][c].y >> 16};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float val = bf2f(f2bf(bf2f(yw[j]) * scl[c * 4 + j]));
                    ss = ss + val * val;
                }
            }
#pragma unroll
            for (int sh = 32; sh >= 1; sh >>= 1) ss = ss + __shfl_xor(ss, sh, 64);
            if (lane == 0) sums[ks[g] * 4 + wave] = ss;
        }
        __syncthreads();
        if (slicer) {
#pragma unroll
            for (int g = 0; g < COLS_G; ++g) {
                if (!vk[g]) continue;
                const int k = ks[g];
                float total = 0.f;
#pragma unroll
                for (int w = 0; w < 4; ++w) total = total + sums[k * 4 + w];
                const float mean = total * (1.0f / HID) + a.eps;
                float wk = scr[0];
#pragma unroll
                for (int kk = 1; kk < TOPK; ++kk) wk = k == kk ? scr[kk] : wk;
                const float sc = wk * (1.0f / MUSE_SQRT(mean));
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t yw[4] = {raw[g][c].x & 0xffffu, raw[g][c].x >> 16, raw[g][c].y & 0xffffu, raw[g][c].y >> 16};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float val = bf2f(f2bf(bf2f(yw[j]) * scl[c * 4 + j]));
                        st[c * 4 + j] = st[c * 4 + j] + sc * val;
                    }
                }
            }
        }
    }
    if (slicer) {
        const int i = tid & 31;
        const uint4 p0 = make_uint4(pk2(st[0], st[1]), pk2(st[2], st[3]), pk2(st[4], st[5]), pk2(st[6], st[7]));
        const uint4 p1 = make_uint4(pk2(st[8], st[9]), pk2(st[10], st[11]), pk2(st[12], st[13]), pk2(st[14], st[15]));
        if (ts == a.rank) {
            part[a.rank][2 * i] = p0;
            part[a.rank][2 * i + 1] = p1;
        } else {
            const rsrc_t dst = make_rsrc(push_dst);
            const uint32_t base = s1_off(a, slot, a.rank, r);
            bst_x4(dst, base + (2 * i) * 16, p0);
            bst_x4(dst, base + (2 * i + 1) * 16, p1);
        }
    }
    uint16_t* outrow = a.out + (size_t)r * HID;
    const uint4 sent = make_uint4(SENT2, SENT2, SENT2, SENT2);
    if (owner) {
        const int s = a.rank;
        // wave w polls senders 2w, 2w + 1 at position `lane`
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int src = 2 * wave + h;
            if (src != a.rank) part[src][lane] = poll(my, s1_off(a, slot, src, r) + lane * 16);
        }
        __syncthreads();
        float acc[8];
#pragma unroll
        for (int src = 0; src < NS; ++src) {
            const uint4 v = part[src][lane];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = bf2f(w[q] & 0xffffu), hi = bf2f(w[q] >> 16);
                acc[2 * q] = src == 0 ? lo : acc[2 * q] + lo;
                acc[2 * q + 1] = src == 0 ? hi : acc[2 * q + 1] + hi;
            }
        }
        const uint4 sum = make_uint4(pk2(acc[0], acc[1]), pk2(acc[2], acc[3]), pk2(acc[4], acc[5]), pk2(acc[6], acc[7]));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int d = 2 * wave + h;
            if (d != a.rank) bst_x4(make_rsrc(h ? bc_dst1 : bc_dst0), s2_off(a, slot, r, s) + lane * 16, sum);
            else write_out(outrow, s, lane, sum);
        }
        // re-arm the previous call's stage-1 records of this position
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int src = 2 * wave + h;
            if (src != a.rank) bst_x4(my, s1_off(a, prev, src, r) + lane * 16, sent);
        }
    }
    // the block's other slices: wave (i % 4) takes the all-gathered sum of slice g0 + i from its owner
    for (int i = wave; i < spb; i += 4) {
        const int s = g0 + i;
        if (s == a.rank) continue;
        const uint4 v = poll(my, s2_off(a, slot, r, s) + lane * 16);
        write_out(outrow, s, lane, v);
        bst_x4(my, s2_off(a, prev, r, s) + lane * 16, sent);
    }
    __syncthreads();
    if (tid < spb) a.state[posn + tid] = (int32_t)(call + 1u);
}

struct FillArgs {
    uint4* p;
    uint64_t n16;
};
extern "C" __global__ void muse_finalize_allreduce_cols_fill(FillArgs a) {
    const uint4 s = make_uint4(SENT2, SENT2, SENT2, SENT2);
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < a.n16; i += (uint64_t)gridDim.x * blockDim.x)
        a.p[i] = s;
}
