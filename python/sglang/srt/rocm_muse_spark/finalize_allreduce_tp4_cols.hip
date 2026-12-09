// Muse Spark MoE finalize fused with TP4 column-split all-reduce (gfx950, xGMI peers, NR = 4).
//
// Every token row r (hidden 4096, top-8) is split into 4 contiguous 1024-BF16 (2 KiB) column slices s in {0..3},
// statically owned by rank s. Every row exercises all 3 xGMI links concurrently in both stages, at every M (1..1024),
// eliminating contiguous row-owner wave imbalance and per-row straggler amplification.
//
// Two dispatch regimes (bitwise identical to each other and to FlyDSL muse_moe_finalize_vector_flydsl + FP32
// rank-order 0..3 sum with a single BF16 RNE rounding, up to -0.0 -> +0.0 sentinel masking):
//   - M <= 32:  muse_tp4_1s_spb2 (one-shot, 2 slices/block, grid = 2*M, block = 256).
//   - M >  32:  muse_tp4_2s_coop (two-stage 2+2 cooperative column-split, grid = M, block = 256):
//               waves 0..1 (128 threads, 1 uint4/thread) own slice `rank` (poll 3 peers, sum 0..3, broadcast);
//               waves 2..3 (128 threads, 1 uint4/thread/slice) push the 3 non-owner slices & poll Stage 2.
//
// Lamport protocol: inbox records start as BF16 -0.0 (0x8000); senders map -0.0 -> +0.0; readers spin with
// cache-bypassing volatile raw buffer loads (sc0|sc1). Per-(row, slice) state tracks (call, prev_mode) so arbitrary
// mixed-M / mixed-mode sequences (including HIP graphs) re-arm slot prev = (call + 2) % 3 race-free before polling.
#include <hip/hip_runtime.h>
#include <cstdint>

#define NR 4
#define NS 4
#define HID 4096
#define TOPK 8
#define SLICE_ELEMS 1024
#define SLICE_BYTES 2048
#define PACKS_PER_SLICE 128
#define PACKS_PER_ROW 512
#define SENT2 0x80008000u
#define ONESHOT_MAX_ROWS 32

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;
#define CPOL_SYS 17
#define CPOL_SYS_VOL (17 | (1u << 31))

struct Peers4 {
    uint8_t* inbox[NR];
};

struct Tp4ColsArgs {
    const uint16_t* y;       // [M * 8, 4096] bf16 per-slot expert rows (only local slots are read)
    const uint16_t* gamma;   // [4096] bf16 post-expert norm weight
    const float* scores;     // [M, 8]
    const int32_t* ids;      // [M, 8] global expert ids
    uint4* out;              // [M, 4096] bf16
    Peers4 peers;            // 4 peer inbox bases
    int32_t* slice_state;    // [max_rows * 4][2]: (call, prev_mode: -1=none, 0=2stage, 1=1shot)
    int32_t local_start;
    int32_t num_local;
    float eps;
    float gain;
    int32_t rank;
    int32_t rows;
    uint32_t max_rows;
    uint32_t _pad;
};
static_assert(sizeof(Tp4ColsArgs) == 112, "Tp4ColsArgs is mirrored by a ctypes struct");

__device__ __forceinline__ rsrc_t make_rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc((void*)base, 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ void bst_x4(rsrc_t r, uint32_t off, uint4 v) {
    u32x4 t = {v.x, v.y, v.z, v.w};
    __builtin_amdgcn_raw_buffer_store_b128(t, r, off, 0, CPOL_SYS);
}
__device__ __forceinline__ uint4 bld_x4(rsrc_t r, uint32_t off) {
    u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, CPOL_SYS_VOL);
    asm volatile("" ::: "memory");
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void wg_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ float bf2f(uint32_t b16) { return __uint_as_float(b16 << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ uint32_t no_neg_zero(uint32_t b16) { return b16 == 0x8000u ? 0u : b16; }

__device__ __forceinline__ uint32_t sent_mask(uint32_t x) {
    const uint32_t y = x ^ SENT2;
    return (y - 0x00010001u) & ~y & SENT2;
}
__device__ __forceinline__ bool has_sentinel(uint4 v) {
    return (sent_mask(v.x) | sent_mask(v.y) | sent_mask(v.z) | sent_mask(v.w)) != 0u;
}

__device__ __forceinline__ void add_pack(uint4 v, float* acc, bool first) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = bf2f(w[i] & 0xffffu), hi = bf2f(w[i] >> 16);
        acc[2 * i] = first ? lo : acc[2 * i] + lo;
        acc[2 * i + 1] = first ? hi : acc[2 * i + 1] + hi;
    }
}
__device__ __forceinline__ uint4 pack_acc(const float* acc) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = no_neg_zero(f2bf(acc[2 * i])) | (no_neg_zero(f2bf(acc[2 * i + 1])) << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint4 reduce_rank_order_4(int rank, uint4 mine, uint4 v1, uint4 v2, uint4 v3) {
    // v1 = (rank+1)&3, v2 = (rank+2)&3, v3 = (rank+3)&3 -> sum in fixed rank order 0, 1, 2, 3.
    uint4 r0, r1, r2, r3;
    if (rank == 0) {
        r0 = mine; r1 = v1; r2 = v2; r3 = v3;
    } else if (rank == 1) {
        r0 = v3; r1 = mine; r2 = v1; r3 = v2;
    } else if (rank == 2) {
        r0 = v2; r1 = v3; r2 = mine; r3 = v1;
    } else {
        r0 = v1; r1 = v2; r2 = v3; r3 = mine;
    }
    float acc[8];
    add_pack(r0, acc, true);
    add_pack(r1, acc, false);
    add_pack(r2, acc, false);
    add_pack(r3, acc, false);
    return pack_acc(acc);
}

// Compact inbox layout per rank (48 MiB for 2-stage @ max_rows=1024, + 3 MiB for 1-shot @ M<=32 = 51 MiB):
//   Stage 1 (2-stage): [3 slots][4 senders][max_rows][SLICE_BYTES]            (24 MiB)
//   Stage 2 (2-stage): [3 slots][4 slices][max_rows][SLICE_BYTES]             (24 MiB)
//   One-shot:          [3 slots][4 senders][ONESHOT_MAX_ROWS][4][SLICE_BYTES] ( 3 MiB)
__device__ __forceinline__ uint32_t s1_off(const Tp4ColsArgs& a, uint32_t slot, int sender, int row) {
    return ((slot * 4u + (uint32_t)sender) * a.max_rows + (uint32_t)row) * SLICE_BYTES;
}
__device__ __forceinline__ uint32_t s2_off(const Tp4ColsArgs& a, uint32_t slot, int slice, int row) {
    return (12u * a.max_rows + (slot * 4u + (uint32_t)slice) * a.max_rows + (uint32_t)row) * SLICE_BYTES;
}
__device__ __forceinline__ uint32_t os_off(const Tp4ColsArgs& a, uint32_t slot, int sender, int row, int slice) {
    return (24u * a.max_rows + (((slot * 4u + (uint32_t)sender) * ONESHOT_MAX_ROWS + (uint32_t)row) * 4u + (uint32_t)slice)) * SLICE_BYTES;
}

__device__ __forceinline__ uint2 load_gamma_scaled_bf(const uint16_t* gamma, int off, float gain) {
    const uint2 g = *(const uint2*)(gamma + off);
    const uint32_t s0 = f2bf(bf2f(g.x & 0xffffu) + gain);
    const uint32_t s1 = f2bf(bf2f(g.x >> 16) + gain);
    const uint32_t s2 = f2bf(bf2f(g.y & 0xffffu) + gain);
    const uint32_t s3 = f2bf(bf2f(g.y >> 16) + gain);
    return make_uint2(s0 | (s1 << 16), s2 | (s3 << 16));
}
__device__ __forceinline__ uint2 mul_bf_and_sq(uint2 raw, uint2 scl_bf, float& ss) {
    const uint32_t b0 = f2bf(bf2f(raw.x & 0xffffu) * bf2f(scl_bf.x & 0xffffu));
    const uint32_t b1 = f2bf(bf2f(raw.x >> 16) * bf2f(scl_bf.x >> 16));
    const uint32_t b2 = f2bf(bf2f(raw.y & 0xffffu) * bf2f(scl_bf.y & 0xffffu));
    const uint32_t b3 = f2bf(bf2f(raw.y >> 16) * bf2f(scl_bf.y >> 16));
    const float v0 = bf2f(b0), v1 = bf2f(b1), v2 = bf2f(b2), v3 = bf2f(b3);
    ss = ss + v0 * v0;
    ss = ss + v1 * v1;
    ss = ss + v2 * v2;
    ss = ss + v3 * v3;
    return make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
}
__device__ __forceinline__ void fma_bf_chunk(uint2 vbf, float sc, float* st4) {
    st4[0] = st4[0] + sc * bf2f(vbf.x & 0xffffu);
    st4[1] = st4[1] + sc * bf2f(vbf.x >> 16);
    st4[2] = st4[2] + sc * bf2f(vbf.y & 0xffffu);
    st4[3] = st4[3] + sc * bf2f(vbf.y >> 16);
}
__device__ __forceinline__ uint2 pack_st4(const float* st4) {
    return make_uint2(
        no_neg_zero(f2bf(st4[0])) | (no_neg_zero(f2bf(st4[1])) << 16),
        no_neg_zero(f2bf(st4[2])) | (no_neg_zero(f2bf(st4[3])) << 16)
    );
}
__device__ __forceinline__ float wave_reduce_sum(float ss) {
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) ss = ss + __shfl_xor(ss, sh, 64);
    return ss;
}

// Finalize for blockDim.x == 256, computing SPB slices [s_base .. s_base + SPB) into rowbuf[SPB * SLICE_ELEMS].
// Exact FlyDSL muse_moe_finalize_vector_flydsl numerics, zero scratch, n_loc == 0 fast-skip.
template <int SPB, int BATCH2>
__device__ __forceinline__ bool finalize_256(
    const Tp4ColsArgs& a,
    int r,
    int s_base,
    int tid,
    int lane,
    int wave,
    float* sums,
    uint16_t* rowbuf
) {
    const int row_slot0 = r * TOPK;
    uint32_t loc_mask = 0u;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
        const int e = a.ids[row_slot0 + s];
        if (e >= a.local_start && e < a.local_start + a.num_local) loc_mask |= (1u << s);
    }
    if (loc_mask == 0u) return false;

    uint2 scl_bf[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) scl_bf[c] = load_gamma_scaled_bf(a.gamma, tid * 4 + c * 1024, a.gain);

    float st[SPB * 4];
#pragma unroll
    for (int k = 0; k < SPB * 4; ++k) st[k] = 0.f;

    int k = 0;
    while (loc_mask != 0u) {
        const int s0 = __ffs(loc_mask) - 1;
        loc_mask &= loc_mask - 1u;
        if constexpr (BATCH2) {
            if (loc_mask != 0u) {
                const int s1 = __ffs(loc_mask) - 1;
                loc_mask &= loc_mask - 1u;
                const uint16_t* y0 = a.y + (size_t)(row_slot0 + s0) * HID + tid * 4;
                const uint16_t* y1 = a.y + (size_t)(row_slot0 + s1) * HID + tid * 4;
                uint2 r0_0 = *(const uint2*)(y0 + 0 * 1024);
                uint2 r0_1 = *(const uint2*)(y0 + 1 * 1024);
                uint2 r0_2 = *(const uint2*)(y0 + 2 * 1024);
                uint2 r0_3 = *(const uint2*)(y0 + 3 * 1024);
                uint2 r1_0 = *(const uint2*)(y1 + 0 * 1024);
                uint2 r1_1 = *(const uint2*)(y1 + 1 * 1024);
                uint2 r1_2 = *(const uint2*)(y1 + 2 * 1024);
                uint2 r1_3 = *(const uint2*)(y1 + 3 * 1024);

                float ss0 = 0.f, ss1 = 0.f;
                r0_0 = mul_bf_and_sq(r0_0, scl_bf[0], ss0);
                r0_1 = mul_bf_and_sq(r0_1, scl_bf[1], ss0);
                r0_2 = mul_bf_and_sq(r0_2, scl_bf[2], ss0);
                r0_3 = mul_bf_and_sq(r0_3, scl_bf[3], ss0);
                r1_0 = mul_bf_and_sq(r1_0, scl_bf[0], ss1);
                r1_1 = mul_bf_and_sq(r1_1, scl_bf[1], ss1);
                r1_2 = mul_bf_and_sq(r1_2, scl_bf[2], ss1);
                r1_3 = mul_bf_and_sq(r1_3, scl_bf[3], ss1);

                ss0 = wave_reduce_sum(ss0);
                ss1 = wave_reduce_sum(ss1);
                if (lane == 0) {
                    sums[k * 4 + wave] = ss0;
                    sums[(k + 1) * 4 + wave] = ss1;
                }
                __syncthreads();
                float t0 = 0.f, t1 = 0.f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    t0 = t0 + sums[k * 4 + w];
                    t1 = t1 + sums[(k + 1) * 4 + w];
                }
                const float sc0 = a.scores[row_slot0 + s0] * (1.0f / MUSE_SQRT(t0 * (1.0f / HID) + a.eps));
                const float sc1 = a.scores[row_slot0 + s1] * (1.0f / MUSE_SQRT(t1 * (1.0f / HID) + a.eps));
                if constexpr (SPB == 4) {
                    fma_bf_chunk(r0_0, sc0, st + 0);  fma_bf_chunk(r1_0, sc1, st + 0);
                    fma_bf_chunk(r0_1, sc0, st + 4);  fma_bf_chunk(r1_1, sc1, st + 4);
                    fma_bf_chunk(r0_2, sc0, st + 8);  fma_bf_chunk(r1_2, sc1, st + 8);
                    fma_bf_chunk(r0_3, sc0, st + 12); fma_bf_chunk(r1_3, sc1, st + 12);
                } else {
                    const uint2 v0a = (s_base == 0) ? r0_0 : r0_2;
                    const uint2 v0b = (s_base == 0) ? r0_1 : r0_3;
                    const uint2 v1a = (s_base == 0) ? r1_0 : r1_2;
                    const uint2 v1b = (s_base == 0) ? r1_1 : r1_3;
                    fma_bf_chunk(v0a, sc0, st + 0); fma_bf_chunk(v1a, sc1, st + 0);
                    fma_bf_chunk(v0b, sc0, st + 4); fma_bf_chunk(v1b, sc1, st + 4);
                }
                k += 2;
                continue;
            }
        }
        const uint16_t* y0 = a.y + (size_t)(row_slot0 + s0) * HID + tid * 4;
        uint2 r0 = *(const uint2*)(y0 + 0 * 1024);
        uint2 r1 = *(const uint2*)(y0 + 1 * 1024);
        uint2 r2 = *(const uint2*)(y0 + 2 * 1024);
        uint2 r3 = *(const uint2*)(y0 + 3 * 1024);
        float ss = 0.f;
        r0 = mul_bf_and_sq(r0, scl_bf[0], ss);
        r1 = mul_bf_and_sq(r1, scl_bf[1], ss);
        r2 = mul_bf_and_sq(r2, scl_bf[2], ss);
        r3 = mul_bf_and_sq(r3, scl_bf[3], ss);
        ss = wave_reduce_sum(ss);
        if (lane == 0) sums[k * 4 + wave] = ss;
        __syncthreads();
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) total = total + sums[k * 4 + w];
        const float sc = a.scores[row_slot0 + s0] * (1.0f / MUSE_SQRT(total * (1.0f / HID) + a.eps));
        if constexpr (SPB == 4) {
            fma_bf_chunk(r0, sc, st + 0);
            fma_bf_chunk(r1, sc, st + 4);
            fma_bf_chunk(r2, sc, st + 8);
            fma_bf_chunk(r3, sc, st + 12);
        } else {
            const uint2 v0a = (s_base == 0) ? r0 : r2;
            const uint2 v0b = (s_base == 0) ? r1 : r3;
            fma_bf_chunk(v0a, sc, st + 0);
            fma_bf_chunk(v0b, sc, st + 4);
        }
        ++k;
    }

#pragma unroll
    for (int c = 0; c < SPB; ++c) {
        *(uint2*)(rowbuf + c * SLICE_ELEMS + tid * 4) = pack_st4(st + c * 4);
    }
    __syncthreads();
    return true;
}

// ============================================================================
// 1) One-shot column-split, SPB = 2 (M <= 32, grid = 2*M, block = 256)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) muse_tp4_1s_spb2(Tp4ColsArgs a) {
    const int r = blockIdx.x >> 1;
    const int s_base = (blockIdx.x & 1) << 1;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int wp = wave >> 1;
    const int s = s_base + wp;
    const int p = ((wave & 1) << 6) | lane;
    const int st_idx = (r * 4 + s) * 2;
    const uint32_t call = (uint32_t)a.slice_state[st_idx];
    const int prev_mode = a.slice_state[st_idx + 1];
    const uint32_t slot = call % 3u, prev = (call + 2u) % 3u;

    __shared__ float sums[TOPK * 4];
    __shared__ uint16_t rowbuf[2 * SLICE_ELEMS];

    uint4 mine = make_uint4(0, 0, 0, 0);
    if (finalize_256<2, 1>(a, r, s_base, tid, lane, wave, sums, rowbuf)) {
        mine = ((const uint4*)rowbuf)[wp * PACKS_PER_SLICE + p];
    }

    const rsrc_t my = make_rsrc(a.peers.inbox[a.rank]);
    const uint32_t p_off = (uint32_t)p * 16u;
    const int s1 = (a.rank + 1) & 3;
    const int s2 = (a.rank + 2) & 3;
    const int s3 = (a.rank + 3) & 3;

    const uint32_t woff = os_off(a, slot, a.rank, r, s) + p_off;
    bst_x4(make_rsrc(a.peers.inbox[s1]), woff, mine);
    bst_x4(make_rsrc(a.peers.inbox[s2]), woff, mine);
    bst_x4(make_rsrc(a.peers.inbox[s3]), woff, mine);

    // Hide prev-slot inbox re-arm behind the xGMI one-shot hop.
    const uint4 sent = make_uint4(SENT2, SENT2, SENT2, SENT2);
    if (prev_mode == 1) {
        bst_x4(my, os_off(a, prev, s1, r, s) + p_off, sent);
        bst_x4(my, os_off(a, prev, s2, r, s) + p_off, sent);
        bst_x4(my, os_off(a, prev, s3, r, s) + p_off, sent);
    } else if (prev_mode == 0) {
        if (s == a.rank) {
            bst_x4(my, s1_off(a, prev, s1, r) + p_off, sent);
            bst_x4(my, s1_off(a, prev, s2, r) + p_off, sent);
            bst_x4(my, s1_off(a, prev, s3, r) + p_off, sent);
        } else {
            bst_x4(my, s2_off(a, prev, s, r) + p_off, sent);
        }
    }

    const uint32_t o1 = os_off(a, slot, s1, r, s) + p_off;
    const uint32_t o2 = os_off(a, slot, s2, r, s) + p_off;
    const uint32_t o3 = os_off(a, slot, s3, r, s) + p_off;
    uint4 v1 = bld_x4(my, o1), v2 = bld_x4(my, o2), v3 = bld_x4(my, o3);
    while (has_sentinel(v1) | has_sentinel(v2) | has_sentinel(v3)) {
        if (has_sentinel(v1)) v1 = bld_x4(my, o1);
        if (has_sentinel(v2)) v2 = bld_x4(my, o2);
        if (has_sentinel(v3)) v3 = bld_x4(my, o3);
    }
    a.out[(size_t)r * PACKS_PER_ROW + s * PACKS_PER_SLICE + p] = reduce_rank_order_4(a.rank, mine, v1, v2, v3);

    wg_barrier();
    if (p == 0) {
        a.slice_state[st_idx] = (int32_t)(call + 1u);
        a.slice_state[st_idx + 1] = 1;
    }
}

// ============================================================================
// 2) Two-stage 2+2 cooperative column-split (M > 32, grid = M, block = 256)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) muse_tp4_2s_coop(Tp4ColsArgs a) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int st_base = (r * 4) * 2;
    const uint32_t call = (uint32_t)a.slice_state[st_base];
    const int prev_mode = a.slice_state[st_base + 1];
    const uint32_t slot = call % 3u, prev = (call + 2u) % 3u;

    __shared__ float sums[TOPK * 4];
    __shared__ uint16_t rowbuf[HID];

    const bool has_local = finalize_256<4, 0>(a, r, 0, tid, lane, wave, sums, rowbuf);
    const rsrc_t my = make_rsrc(a.peers.inbox[a.rank]);
    const uint4 sent = make_uint4(SENT2, SENT2, SENT2, SENT2);
    const int s1 = (a.rank + 1) & 3;
    const int s2 = (a.rank + 2) & 3;
    const int s3 = (a.rank + 3) & 3;

    if (tid < 128) {
        // Waves 0..1 (128 threads, 1 uint4/thread): own slice `rank`.
        const int p = tid;
        const uint32_t p_off = (uint32_t)p * 16u;
        const uint4 mine = has_local ? ((const uint4*)rowbuf)[a.rank * PACKS_PER_SLICE + p] : make_uint4(0, 0, 0, 0);

        if (prev_mode == 0) {
            bst_x4(my, s1_off(a, prev, s1, r) + p_off, sent);
            bst_x4(my, s1_off(a, prev, s2, r) + p_off, sent);
            bst_x4(my, s1_off(a, prev, s3, r) + p_off, sent);
        } else if (prev_mode == 1) {
            bst_x4(my, os_off(a, prev, s1, r, a.rank) + p_off, sent);
            bst_x4(my, os_off(a, prev, s2, r, a.rank) + p_off, sent);
            bst_x4(my, os_off(a, prev, s3, r, a.rank) + p_off, sent);
        }

        const uint32_t o1 = s1_off(a, slot, s1, r) + p_off;
        const uint32_t o2 = s1_off(a, slot, s2, r) + p_off;
        const uint32_t o3 = s1_off(a, slot, s3, r) + p_off;
        uint4 v1 = bld_x4(my, o1), v2 = bld_x4(my, o2), v3 = bld_x4(my, o3);
        while (has_sentinel(v1) | has_sentinel(v2) | has_sentinel(v3)) {
            if (has_sentinel(v1)) v1 = bld_x4(my, o1);
            if (has_sentinel(v2)) v2 = bld_x4(my, o2);
            if (has_sentinel(v3)) v3 = bld_x4(my, o3);
        }
        const uint4 sum = reduce_rank_order_4(a.rank, mine, v1, v2, v3);
        const uint32_t woff = s2_off(a, slot, a.rank, r) + p_off;
        bst_x4(make_rsrc(a.peers.inbox[s1]), woff, sum);
        bst_x4(make_rsrc(a.peers.inbox[s2]), woff, sum);
        bst_x4(make_rsrc(a.peers.inbox[s3]), woff, sum);
        a.out[(size_t)r * PACKS_PER_ROW + a.rank * PACKS_PER_SLICE + p] = sum;
    } else {
        // Waves 2..3 (128 threads, 1 uint4/thread/slice): push non-owner slices & poll Stage 2.
        const int p = tid - 128;
        const uint32_t p_off = (uint32_t)p * 16u;
        const uint4 m1 = has_local ? ((const uint4*)rowbuf)[s1 * PACKS_PER_SLICE + p] : make_uint4(0, 0, 0, 0);
        const uint4 m2 = has_local ? ((const uint4*)rowbuf)[s2 * PACKS_PER_SLICE + p] : make_uint4(0, 0, 0, 0);
        const uint4 m3 = has_local ? ((const uint4*)rowbuf)[s3 * PACKS_PER_SLICE + p] : make_uint4(0, 0, 0, 0);

        const uint32_t woff = s1_off(a, slot, a.rank, r) + p_off;
        bst_x4(make_rsrc(a.peers.inbox[s1]), woff, m1);
        bst_x4(make_rsrc(a.peers.inbox[s2]), woff, m2);
        bst_x4(make_rsrc(a.peers.inbox[s3]), woff, m3);

        if (prev_mode == 0) {
            bst_x4(my, s2_off(a, prev, s1, r) + p_off, sent);
            bst_x4(my, s2_off(a, prev, s2, r) + p_off, sent);
            bst_x4(my, s2_off(a, prev, s3, r) + p_off, sent);
        } else if (prev_mode == 1) {
            // Rare transition from 1-shot (r < ONESHOT_MAX_ROWS) -> 2-stage: re-arm the 9 non-owner 1-shot slices.
            bst_x4(my, os_off(a, prev, s1, r, s1) + p_off, sent);
            bst_x4(my, os_off(a, prev, s2, r, s1) + p_off, sent);
            bst_x4(my, os_off(a, prev, s3, r, s1) + p_off, sent);
            bst_x4(my, os_off(a, prev, s1, r, s2) + p_off, sent);
            bst_x4(my, os_off(a, prev, s2, r, s2) + p_off, sent);
            bst_x4(my, os_off(a, prev, s3, r, s2) + p_off, sent);
            bst_x4(my, os_off(a, prev, s1, r, s3) + p_off, sent);
            bst_x4(my, os_off(a, prev, s2, r, s3) + p_off, sent);
            bst_x4(my, os_off(a, prev, s3, r, s3) + p_off, sent);
        }

        const uint32_t o1 = s2_off(a, slot, s1, r) + p_off;
        const uint32_t o2 = s2_off(a, slot, s2, r) + p_off;
        const uint32_t o3 = s2_off(a, slot, s3, r) + p_off;
        uint4 v1 = bld_x4(my, o1), v2 = bld_x4(my, o2), v3 = bld_x4(my, o3);
        while (has_sentinel(v1) | has_sentinel(v2) | has_sentinel(v3)) {
            if (has_sentinel(v1)) v1 = bld_x4(my, o1);
            if (has_sentinel(v2)) v2 = bld_x4(my, o2);
            if (has_sentinel(v3)) v3 = bld_x4(my, o3);
        }
        uint4* outrow = a.out + (size_t)r * PACKS_PER_ROW;
        outrow[s1 * PACKS_PER_SLICE + p] = v1;
        outrow[s2 * PACKS_PER_SLICE + p] = v2;
        outrow[s3 * PACKS_PER_SLICE + p] = v3;
    }

    wg_barrier();
    if (tid < 4) {
        a.slice_state[st_base + tid * 2] = (int32_t)(call + 1u);
        a.slice_state[st_base + tid * 2 + 1] = 0;
    }
}

struct FillArgs {
    uint4* p;
    uint64_t n16;
};
static_assert(sizeof(FillArgs) == 16, "FillArgs is mirrored by a ctypes struct");
extern "C" __global__ void muse_tp4_cols_fill(FillArgs a) {
    const uint4 s = make_uint4(SENT2, SENT2, SENT2, SENT2);
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < a.n16;
         i += (uint64_t)gridDim.x * blockDim.x) {
        a.p[i] = s;
    }
}
