// Muse Spark MoE finalize fused with TP8 column-split all-reduce (gfx950, xGMI peers, NR = 8).
//
// Every token row r (hidden 4096, top-8) is split into 8 contiguous 512-BF16 (1 KiB = 64 uint4 packs = 1 wave64)
// column slices s in {0..7}, statically owned by rank s. Every row exercises all 7 xGMI links concurrently in both
// stages, across every M in 1..max_rows (1024), eliminating row-owner wave imbalance and closing the M=16..127 gap.
//
// Kernel: muse_tp8_2s_coop512 (grid = M, block = 512 = 8 waves):
//   - Finalize on threads 0..255 (2-slot batched exact FlyDSL muse_moe_finalize_vector_flydsl numerics -> rowbuf[4096])
//   - Wave 0 owns slice `rank` (re-arms prev Stage 1, polls 7 peers, sums 0..7 in FP32 with one BF16 RNE rounding,
//     broadcasts Stage 2 to 7 peers, writes out[r, rank])
//   - Waves 1..7 each own one non-owner slice `peer = (rank + wave) & 7` (pushes Stage 1, re-arms prev Stage 2,
//     polls Stage 2, writes out[r, peer])
//
// Bitwise identical to FlyDSL muse_moe_finalize_vector_flydsl + FP32 rank-order 0..7 sum, up to -0.0 -> +0.0.
#include <hip/hip_runtime.h>
#include <cstdint>

#ifndef NR
#define NR 8
#endif
#define HID 4096
#define TOPK 8
#define SLICE_BYTES 1024
#define PACKS_PER_SLICE 64
#define PACKS_PER_ROW 512
#define SENT2 0x80008000u

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;
#define CPOL_SYS 17
#define CPOL_SYS_VOL (17 | (1u << 31))

#ifndef MUSE_SQRT
#define MUSE_SQRT __builtin_amdgcn_sqrtf
#endif

struct Peers8 {
    uint8_t* inbox[8];
};

struct Tp8ColsArgs {
    const uint16_t* y;       // [M * 8, 4096] bf16 per-slot expert rows
    const uint16_t* gamma;   // [4096] bf16 post-expert norm weight
    const float* scores;     // [M, 8]
    const int32_t* ids;      // [M, 8] global expert ids
    uint4* out;              // [M, 4096] bf16
    Peers8 peers;            // 8 peer inbox bases
    int32_t* slice_state;    // [max_rows]: call count per row
    int32_t local_start;
    int32_t num_local;
    float eps;
    float gain;
    int32_t rank;
    int32_t rows;
    uint32_t max_rows;
    uint32_t _pad;
};
static_assert(sizeof(Tp8ColsArgs) == 144, "Tp8ColsArgs is mirrored by a ctypes struct");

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
__device__ __forceinline__ uint4 reduce_rank_order_8(const uint4 vals[8]) {
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) add_pack(vals[r], acc, r == 0);
    return pack_acc(acc);
}

// Inbox layout (per rank): 48 * max_rows * 1024 B (48 MiB at max_rows = 1024).
//   Stage 1: [slot 0..2][sender 0..7][row 0..max_rows-1][1024 B]
//   Stage 2: [slot 0..2][owner  0..7][row 0..max_rows-1][1024 B]
__device__ __forceinline__ uint32_t s1_off(const Tp8ColsArgs& a, uint32_t slot, int sender, int r) {
    return ((slot * 8u + (uint32_t)sender) * a.max_rows + (uint32_t)r) * SLICE_BYTES;
}
__device__ __forceinline__ uint32_t s2_off(const Tp8ColsArgs& a, uint32_t slot, int owner, int r) {
    return ((24u + slot * 8u + (uint32_t)owner) * a.max_rows + (uint32_t)r) * SLICE_BYTES;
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

__device__ __forceinline__ bool finalize_row_full_512(
    const Tp8ColsArgs& a,
    int r,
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
    float st[16];
    if (tid < 256) {
#pragma unroll
        for (int c = 0; c < 4; ++c) scl_bf[c] = load_gamma_scaled_bf(a.gamma, tid * 4 + c * 1024, a.gain);
#pragma unroll
        for (int k = 0; k < 16; ++k) st[k] = 0.f;
    }

    int k = 0;
    while (loc_mask != 0u) {
        const int s0 = __ffs(loc_mask) - 1;
        loc_mask &= loc_mask - 1u;
        if (loc_mask != 0u) {
            const int s1 = __ffs(loc_mask) - 1;
            loc_mask &= loc_mask - 1u;
            uint2 r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3;
            if (tid < 256) {
                const uint16_t* y0 = a.y + (size_t)(row_slot0 + s0) * HID + tid * 4;
                const uint16_t* y1 = a.y + (size_t)(row_slot0 + s1) * HID + tid * 4;
                r0_0 = *(const uint2*)(y0 + 0 * 1024); r0_1 = *(const uint2*)(y0 + 1 * 1024);
                r0_2 = *(const uint2*)(y0 + 2 * 1024); r0_3 = *(const uint2*)(y0 + 3 * 1024);
                r1_0 = *(const uint2*)(y1 + 0 * 1024); r1_1 = *(const uint2*)(y1 + 1 * 1024);
                r1_2 = *(const uint2*)(y1 + 2 * 1024); r1_3 = *(const uint2*)(y1 + 3 * 1024);
                float ss0 = 0.f, ss1 = 0.f;
                r0_0 = mul_bf_and_sq(r0_0, scl_bf[0], ss0); r0_1 = mul_bf_and_sq(r0_1, scl_bf[1], ss0);
                r0_2 = mul_bf_and_sq(r0_2, scl_bf[2], ss0); r0_3 = mul_bf_and_sq(r0_3, scl_bf[3], ss0);
                r1_0 = mul_bf_and_sq(r1_0, scl_bf[0], ss1); r1_1 = mul_bf_and_sq(r1_1, scl_bf[1], ss1);
                r1_2 = mul_bf_and_sq(r1_2, scl_bf[2], ss1); r1_3 = mul_bf_and_sq(r1_3, scl_bf[3], ss1);
                ss0 = wave_reduce_sum(ss0); ss1 = wave_reduce_sum(ss1);
                if (lane == 0) { sums[k * 4 + wave] = ss0; sums[(k + 1) * 4 + wave] = ss1; }
            }
            __syncthreads();
            if (tid < 256) {
                float t0 = 0.f, t1 = 0.f;
#pragma unroll
                for (int w = 0; w < 4; ++w) { t0 = t0 + sums[k * 4 + w]; t1 = t1 + sums[(k + 1) * 4 + w]; }
                const float sc0 = a.scores[row_slot0 + s0] * (1.0f / MUSE_SQRT(t0 * (1.0f / HID) + a.eps));
                const float sc1 = a.scores[row_slot0 + s1] * (1.0f / MUSE_SQRT(t1 * (1.0f / HID) + a.eps));
                fma_bf_chunk(r0_0, sc0, st + 0);  fma_bf_chunk(r1_0, sc1, st + 0);
                fma_bf_chunk(r0_1, sc0, st + 4);  fma_bf_chunk(r1_1, sc1, st + 4);
                fma_bf_chunk(r0_2, sc0, st + 8);  fma_bf_chunk(r1_2, sc1, st + 8);
                fma_bf_chunk(r0_3, sc0, st + 12); fma_bf_chunk(r1_3, sc1, st + 12);
            }
            k += 2;
            continue;
        }
        uint2 r0, r1, r2, r3;
        if (tid < 256) {
            const uint16_t* y0 = a.y + (size_t)(row_slot0 + s0) * HID + tid * 4;
            r0 = *(const uint2*)(y0 + 0 * 1024); r1 = *(const uint2*)(y0 + 1 * 1024);
            r2 = *(const uint2*)(y0 + 2 * 1024); r3 = *(const uint2*)(y0 + 3 * 1024);
            float ss = 0.f;
            r0 = mul_bf_and_sq(r0, scl_bf[0], ss); r1 = mul_bf_and_sq(r1, scl_bf[1], ss);
            r2 = mul_bf_and_sq(r2, scl_bf[2], ss); r3 = mul_bf_and_sq(r3, scl_bf[3], ss);
            ss = wave_reduce_sum(ss);
            if (lane == 0) sums[k * 4 + wave] = ss;
        }
        __syncthreads();
        if (tid < 256) {
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) total = total + sums[k * 4 + w];
            const float sc = a.scores[row_slot0 + s0] * (1.0f / MUSE_SQRT(total * (1.0f / HID) + a.eps));
            fma_bf_chunk(r0, sc, st + 0); fma_bf_chunk(r1, sc, st + 4);
            fma_bf_chunk(r2, sc, st + 8); fma_bf_chunk(r3, sc, st + 12);
        }
        ++k;
    }
    if (tid < 256) {
#pragma unroll
        for (int c = 0; c < 4; ++c) *(uint2*)(rowbuf + c * 1024 + tid * 4) = pack_st4(st + c * 4);
    }
    __syncthreads();
    return true;
}

extern "C" __global__ void __launch_bounds__(512) muse_tp8_2s_coop512(Tp8ColsArgs a) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const uint32_t call = (uint32_t)a.slice_state[r];
    const uint32_t slot = call % 3u, prev = (call + 2u) % 3u;

    __shared__ float sums[TOPK * 4];
    __shared__ uint16_t rowbuf[HID];

    const bool has_local = finalize_row_full_512(a, r, tid, lane, wave, sums, rowbuf);
    const rsrc_t my = make_rsrc(a.peers.inbox[a.rank]);
    const uint4 sent = make_uint4(SENT2, SENT2, SENT2, SENT2);
    const uint32_t p_off = (uint32_t)lane * 16u;

    if (wave == 0) {
        uint4 vals[8];
        vals[a.rank] = has_local ? ((const uint4*)rowbuf)[a.rank * PACKS_PER_SLICE + lane] : make_uint4(0, 0, 0, 0);
        if (call > 0u) {
#pragma unroll
            for (int k = 1; k < 8; ++k) bst_x4(my, s1_off(a, prev, (a.rank + k) & 7, r) + p_off, sent);
        }
        uint32_t offs[8];
        uint32_t pending = 0u;
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            const int peer = (a.rank + k) & 7;
            offs[peer] = s1_off(a, slot, peer, r) + p_off;
            vals[peer] = bld_x4(my, offs[peer]);
            if (has_sentinel(vals[peer])) pending |= (1u << peer);
        }
        while (pending != 0u) {
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                const int peer = (a.rank + k) & 7;
                if (pending & (1u << peer)) {
                    vals[peer] = bld_x4(my, offs[peer]);
                    if (!has_sentinel(vals[peer])) pending &= ~(1u << peer);
                }
            }
        }
        const uint4 sum = reduce_rank_order_8(vals);
        const uint32_t woff = s2_off(a, slot, a.rank, r) + p_off;
#pragma unroll
        for (int k = 1; k < 8; ++k) bst_x4(make_rsrc(a.peers.inbox[(a.rank + k) & 7]), woff, sum);
        a.out[(size_t)r * PACKS_PER_ROW + a.rank * PACKS_PER_SLICE + lane] = sum;
    } else {
        const int peer = (a.rank + wave) & 7;
        const uint4 m_peer = has_local ? ((const uint4*)rowbuf)[peer * PACKS_PER_SLICE + lane] : make_uint4(0, 0, 0, 0);
        bst_x4(make_rsrc(a.peers.inbox[peer]), s1_off(a, slot, a.rank, r) + p_off, m_peer);
        if (call > 0u) {
            bst_x4(my, s2_off(a, prev, peer, r) + p_off, sent);
        }
        const uint32_t o2 = s2_off(a, slot, peer, r) + p_off;
        uint4 v = bld_x4(my, o2);
        while (has_sentinel(v)) v = bld_x4(my, o2);
        a.out[(size_t)r * PACKS_PER_ROW + peer * PACKS_PER_SLICE + lane] = v;
    }

    wg_barrier();
    if (tid == 0) {
        a.slice_state[r] = (int32_t)(call + 1u);
    }
}

struct FillArgs {
    uint4* p;
    uint64_t n16;
};
static_assert(sizeof(FillArgs) == 16, "FillArgs is mirrored by a ctypes struct");
extern "C" __global__ void muse_tp8_cols_fill(FillArgs a) {
    const uint4 s = make_uint4(SENT2, SENT2, SENT2, SENT2);
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < a.n16;
         i += (uint64_t)gridDim.x * blockDim.x) {
        a.p[i] = s;
    }
}
