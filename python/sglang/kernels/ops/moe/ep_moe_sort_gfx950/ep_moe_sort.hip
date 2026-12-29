// ep_moe_sort.hip -- gfx950 one-launch replacement of aiter's moe_sorting with an expert_mask (EP), plus the
// per-1x128 e4m3 quant of the MoE input that aiter's 1-stage block-FP8 kernel reads. Built by ep_moe_sort_gfx950/__init__.py.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

static constexpr int NLOC_MAX = 64;     // local experts (one wave scans their block counts)
static constexpr int NMASK_MAX = 512;   // expert_mask entries

// Writes what aiter's moe_sorting (opus, expert_mask, zero-token experts skipped) writes for its 1-stage / 2-stage MoE
// kernels, in one launch: block 0 sorts, the next zero_blocks zero moe_buf, the rest quantize x.
//   local id of a pair = prefix count of expert_mask below its global id (-1: not local); per local expert in id
//   order ceil(cnt / BM) blocks of BM rows: sorted_ids = (slot << 24) | token (any order within an expert), padded with
//   (topk << 24) | M (weight 0); sorted_expert_ids[block] = local id; num_valid = [blocks * BM, M].
struct __attribute__((packed)) SortArgs {
    const int32_t* ids; const float* wts; const int32_t* emask;
    int32_t* sorted_ids; float* sorted_w; int32_t* sorted_eids; int32_t* num_valid; u32x4* moe_buf;
    const uint16_t* x; uint8_t* xq; float* xs;   // optional per-1x128 e4m3 quant of x (scale stored [dim / 128][tok])
    // optional dp-attention MAX_LEN padding: token t is real iff t % dp_max_len < dp_counts[t / dp_max_len]; pad rows'
    // pairs are dropped like non-local ones (what mask_dp_pad_moe_topk_ids does with a separate launch)
    const int32_t* dp_counts;
    int32_t tok, topk, nmask, bm, dim, zero_blocks, dp_max_len, pad_;
    int64_t buf_vec16;   // moe_buf size in 16-byte vectors
};
static_assert(sizeof(SortArgs) == 136, "kernarg ABI drift: keep in sync with SortArgs in __init__.py");
// 512 threads beat 1024 by ~0.3 us; keep THREADS in __init__.py in sync
static constexpr int SORT_THREADS = 512, SORT_MAX_PAIRS = 2048, SORT_MIN_BM = 16, SORT_PPT = SORT_MAX_PAIRS / SORT_THREADS;
static_assert(SORT_THREADS >= NMASK_MAX, "one mask entry per thread");
static constexpr int SORT_MAX_BLOCKS = SORT_MAX_PAIRS / SORT_MIN_BM + NLOC_MAX;   // sum of ceil(cnt / bm)

// fp32 -> e4m3fn with round-to-nearest-even on the fp32 value (v_cvt_pk_fp8_f32 differs on near-ties), |v| <= 448
__device__ __forceinline__ uint32_t f32_to_e4m3_rne(float v) {
    const uint32_t sign = (__float_as_uint(v) >> 24) & 0x80u;
    const float av = fabsf(v);
    uint32_t code;
    if (av < 0.015625f) {   // subnormal step 2^-9; rounding up to 8 steps gives the smallest normal (code 8)
        code = (uint32_t)__builtin_rintf(av * 512.f);
    } else {
        int ex = (int)((__float_as_uint(av) >> 23) & 0xffu) - 127;
        const float mant = __uint_as_float((__float_as_uint(av) & 0x007fffffu) | 0x3f800000u);   // [1, 2)
        uint32_t mm = (uint32_t)__builtin_rintf((mant - 1.f) * 8.f);
        if (mm == 8) { mm = 0; ++ex; }
        code = ((uint32_t)(ex + 7) << 3) | mm;
        code = code > 0x7eu ? 0x7eu : code;
    }
    return sign | code;
}

__device__ __forceinline__ void ep_aiter_sort_body(const SortArgs& a) {
    const int tid = threadIdx.x;
    if (blockIdx.x > a.zero_blocks) {   // x quant, as aiter's dynamic_per_group_scaled_quant (transposed scale)
        // 16 lanes per 128-value group: q = x / (amax / 448) rounded to e4m3
        const int ngr = a.dim / 128, grp = (blockIdx.x - 1 - a.zero_blocks) * (SORT_THREADS / 16) + tid / 16;
        if (grp >= a.tok * ngr) return;
        const int m = grp / ngr, g = grp % ngr, l16 = tid & 15;
        const u32x4 v = *(const u32x4*)(a.x + (size_t)m * a.dim + g * 128 + l16 * 8);
        float f[8], amax = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { f[2 * i] = __uint_as_float(v[i] << 16); f[2 * i + 1] = __uint_as_float(v[i] & 0xffff0000u); }
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 16));
        // aiter: scale = max(amax, 1e-10) / 448, q = x * (1 / scale), both correctly rounded (the fp32 reciprocal via
        // double: the single-precision one is approximate), so the fp8 bytes match aiter's quant bit for bit
        const float sc = fmaxf(amax, 1e-10f) * (1.f / 448.f);
        const float inv = (float)(1.0 / (double)sc);
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] *= inv;
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { lo |= f32_to_e4m3_rne(f[i]) << (8 * i); hi |= f32_to_e4m3_rne(f[4 + i]) << (8 * i); }
        *(uint2*)(a.xq + (size_t)m * a.dim + g * 128 + l16 * 8) = make_uint2(lo, hi);
        if (l16 == 0) a.xs[(size_t)g * a.tok + m] = sc;
        return;
    }
    if (blockIdx.x > 0) {   // zero moe_buf
        const int64_t n = a.buf_vec16, stride = (int64_t)a.zero_blocks * SORT_THREADS;
        const u32x4 z = {0u, 0u, 0u, 0u};
        for (int64_t i = (int64_t)(blockIdx.x - 1) * SORT_THREADS + tid; i < n; i += stride) a.moe_buf[i] = z;
        return;
    }
    __shared__ int s_map[NMASK_MAX];
    __shared__ int s_wc[SORT_THREADS / 64];
    __shared__ int s_cnt[NLOC_MAX], s_fill[NLOC_MAX], s_eoff[NLOC_MAX];
    __shared__ int s_beid[SORT_MAX_BLOCKS];   // block -> local expert
    __shared__ int s_total;
    const int lane = tid & 63, wave = tid >> 6;
    const int tok = a.tok, topk = a.topk, np = tok * topk, nmask = a.nmask, bm = a.bm, dml = a.dp_max_len;
    // every global input is loaded up front (one round trip): ids, weights, mask, dp counts
    int id[SORT_PPT], live[SORT_PPT];
    float w[SORT_PPT];
#pragma unroll
    for (int k = 0; k < SORT_PPT; ++k) {
        const int i = tid + SORT_THREADS * k, t = i / topk;
        id[k] = i < np ? a.ids[i] : -1;
        w[k] = i < np ? a.wts[i] : 0.f;
        live[k] = i < np && (dml <= 0 || t % dml < a.dp_counts[t / dml]);
    }
    const bool m = tid < nmask && a.emask[tid] != 0;
    if (tid < NLOC_MAX) { s_cnt[tid] = 0; s_fill[tid] = 0; }
    {   // local ids: prefix count of the mask (nmask <= 512 < SORT_THREADS)
        const uint64_t bal = __ballot(m);
        if (lane == 0) s_wc[wave] = __popcll(bal);
        __syncthreads();
        int off = 0;
        for (int wv = 0; wv < wave; ++wv) off += s_wc[wv];
        if (tid < nmask) s_map[tid] = m ? off + __popcll(bal & ((1ull << lane) - 1ull)) : -1;
        __syncthreads();
    }
    int le[SORT_PPT];
#pragma unroll
    for (int k = 0; k < SORT_PPT; ++k) {
        le[k] = (live[k] && id[k] >= 0 && id[k] < nmask) ? s_map[id[k]] : -1;
        if (le[k] >= 0) atomicAdd(&s_cnt[le[k]], 1);
    }
    __syncthreads();
    if (wave == 0) {   // expert block offsets: wave-wide scan of the block counts
        const int blocks = (s_cnt[lane] + bm - 1) / bm;
        int incl = blocks;
        for (int o = 1; o < 64; o <<= 1) { const int v = __shfl_up(incl, o); if (lane >= o) incl += v; }
        const int b0 = incl - blocks;
        s_eoff[lane] = b0 * bm;
        for (int j = 0; j < blocks; ++j) { a.sorted_eids[b0 + j] = lane; s_beid[b0 + j] = lane; }
        if (lane == 63) { s_total = incl * bm; a.num_valid[0] = incl * bm; a.num_valid[1] = tok; }
    }
    __syncthreads();
    // rows within an expert land in arbitrary order (aiter: token order); the MoE kernels treat rows independently
    const int total = s_total, pad = (int)(((uint32_t)topk << 24) | (uint32_t)tok);
#pragma unroll
    for (int k = 0; k < SORT_PPT; ++k) {
        if (le[k] < 0) continue;
        const int i = tid + SORT_THREADS * k, pos = s_eoff[le[k]] + atomicAdd(&s_fill[le[k]], 1);
        a.sorted_ids[pos] = (int)(((uint32_t)(i % topk) << 24) | (uint32_t)(i / topk));
        a.sorted_w[pos] = w[k];
    }
    for (int i = tid; i < total; i += SORT_THREADS) {   // pads: each expert's rows past its count
        const int e = s_beid[i / bm];
        if (i - s_eoff[e] >= s_cnt[e]) { a.sorted_ids[i] = pad; a.sorted_w[i] = 0.f; }
    }
}

extern "C" __global__ void __launch_bounds__(SORT_THREADS) ep_moe_sort(SortArgs a) { ep_aiter_sort_body(a); }
