// Sparse-q speculative sampling (block verification & chain verification)
// for AMD CDNA3/CDNA4 (gfx942 / gfx950).
//
// Eliminates the O(B * gamma * V) dense `draft_probs` allocation/scatter and
// replaces the full-vocabulary residual-mass scan `_block_split_mass_kernel`
// with the exact sparse-q identity over the deduplicated support S (|S| <= K):
//
//   sum_{v=0}^{V-1} max(r * p_v - q_v, 0)
//     = r * (sum_v p_v) - sum_{v in S} min(r * p_v, q_v)
//
// where sum_v p_v = 1 for normalized target probability rows.
//
// Residual / bonus sampling scans ONLY the single selected row `cur_row` of
// `target_probs` (O(B * V) instead of O(B * L * V)) and patches only the
// sparse entries falling inside each tile in LDS, with fixed-order FP64
// prefix sums for 100% bitwise determinism across TP ranks.
//
// Duplicate q_ids (e.g., Domino corrector unary slots repeating a point-mass
// pick K times with q=1.0) are deduplicated with exact last-wins `scatter_`
// semantics.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kBlock = 256;
constexpr int kWave = 64;
constexpr int kNumWaves = kBlock / kWave;  // 4
constexpr int kMaxK = 4096;
constexpr int kBlockV = 4096;              // 16 elements per thread for kBlock=256
constexpr int kElemsPerThread = kBlockV / kBlock;  // 16
constexpr unsigned long long kSentinel = 0xFFFFFFFFFFFFFFFFULL;

__device__ __forceinline__ float clean_q(float q) {
    return (q >= 0.0f && q <= 1.0f) ? q : 0.0f;
}

__device__ __forceinline__ bool is_valid_pos_q(float q) {
    return (q > 0.0f && q <= 1.0f);
}

__device__ __forceinline__ int block_reduce_max_i32(int val, int tid, int* s_buf) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        val = max(val, __shfl_xor(val, off));
    }
    if (lane == 0) s_buf[wave] = val;
    __syncthreads();
    if (wave == 0) {
        int res = (lane < kNumWaves) ? s_buf[lane] : -1;
        #pragma unroll
        for (int off = kNumWaves / 2; off > 0; off >>= 1) {
            res = max(res, __shfl_xor(res, off));
        }
        if (lane == 0) s_buf[0] = res;
    }
    __syncthreads();
    int out = s_buf[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ double block_reduce_sum_f64(
    double val, int tid, double* s_buf) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        val += __shfl_xor(val, off);
    }
    if (lane == 0) s_buf[wave] = val;
    __syncthreads();
    if (wave == 0) {
        double res = (lane < kNumWaves) ? s_buf[lane] : 0.0;
        #pragma unroll
        for (int off = kNumWaves / 2; off > 0; off >>= 1) {
            res += __shfl_xor(res, off);
        }
        if (lane == 0) s_buf[0] = res;
    }
    __syncthreads();
    double out = s_buf[0];
    __syncthreads();
    return out;
}

// Fixed-order inclusive scan of double across kBlock=256 threads.
__device__ __forceinline__ double block_scan_inclusive_f64(
    double val, int tid, double* s_wave_totals) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    #pragma unroll
    for (int off = 1; off < kWave; off <<= 1) {
        double up = __shfl_up(val, off);
        if (lane >= off) val += up;
    }
    if (lane == kWave - 1) s_wave_totals[wave] = val;
    __syncthreads();
    if (wave == 0 && lane < kNumWaves) {
        double wv = s_wave_totals[lane];
        #pragma unroll
        for (int off = 1; off < kNumWaves; off <<= 1) {
            double up = __shfl_up(wv, off);
            if (lane >= off) wv += up;
        }
        s_wave_totals[lane] = wv;
    }
    __syncthreads();
    double base = (wave > 0) ? s_wave_totals[wave - 1] : 0.0;
    double inc = base + val;
    __syncthreads();
    return inc;
}

// Fixed-order exclusive scan of uint32_t across kBlock=256 threads.
__device__ __forceinline__ uint32_t block_scan_exclusive_u32(
    uint32_t val, int tid, uint32_t* s_wave_totals, uint32_t* total_out) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    uint32_t inc = val;
    #pragma unroll
    for (int off = 1; off < kWave; off <<= 1) {
        uint32_t up = __shfl_up(inc, off);
        if (lane >= off) inc += up;
    }
    if (lane == kWave - 1) s_wave_totals[wave] = inc;
    __syncthreads();
    if (wave == 0 && lane < kNumWaves) {
        uint32_t wv = s_wave_totals[lane];
        #pragma unroll
        for (int off = 1; off < kNumWaves; off <<= 1) {
            uint32_t up = __shfl_up(wv, off);
            if (lane >= off) wv += up;
        }
        s_wave_totals[lane] = wv;
    }
    __syncthreads();
    uint32_t base = (wave > 0) ? s_wave_totals[wave - 1] : 0u;
    *total_out = s_wave_totals[kNumWaves - 1];
    uint32_t exc = base + (inc - val);
    __syncthreads();
    return exc;
}

// Lookup last occurrence of `token` in q_ids[pid, step, 0..K-1] (matches scatter_).
__device__ __forceinline__ float lookup_sparse_q(
    const int64_t* __restrict__ q_ids,
    const float* __restrict__ q_vals,
    int64_t row_ids_off,
    int64_t row_vals_off,
    int64_t stride_qi_k,
    int64_t stride_qv_k,
    int K,
    int64_t token,
    int tid,
    int* s_i32_buf) {
    int best_k = -1;
    for (int k = tid; k < K; k += kBlock) {
        if (q_ids[row_ids_off + (int64_t)k * stride_qi_k] == token) {
            best_k = k;
        }
    }
    int winner = block_reduce_max_i32(best_k, tid, s_i32_buf);
    if (winner >= 0) {
        return q_vals[row_vals_off + (int64_t)winner * stride_qv_k];
    }
    return 0.0f;
}

// Sort (id << 32 | k) ascending in LDS `s_packed[0..pow2_k-1]`.
// Invalid / out-of-range ids are packed as kSentinel (sort last).
__device__ __forceinline__ void load_and_sort_sparse_row(
    const int64_t* __restrict__ q_ids,
    int64_t row_ids_off,
    int64_t stride_qi_k,
    int K,
    int pow2_k,
    int V,
    int tid,
    unsigned long long* s_packed) {
    for (int k = tid; k < pow2_k; k += kBlock) {
        unsigned long long pk = kSentinel;
        if (k < K) {
            int64_t id = q_ids[row_ids_off + (int64_t)k * stride_qi_k];
            if (id >= 0 && id < (int64_t)V) {
                pk = ((unsigned long long)(uint32_t)id << 32) | (unsigned long long)(uint32_t)k;
            }
        }
        s_packed[k] = pk;
    }
    __syncthreads();

    int half = pow2_k >> 1;
    for (int size = 2; size <= pow2_k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int p = tid; p < half; p += kBlock) {
                int i = ((p & ~mask) << 1) | (p & mask);
                int j = i | stride;
                unsigned long long a = s_packed[i];
                unsigned long long b = s_packed[j];
                bool asc = ((i & size) == 0);
                if ((a > b) == asc) {
                    s_packed[i] = b;
                    s_packed[j] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Compact sorted `s_packed[0..pow2_k-1]` (keeping only the last occurrence of each
// distinct valid token id) into global `dedup_ids[pid, 0..n-1]` and `dedup_vals[pid, 0..n-1]`.
__device__ __forceinline__ int compact_sorted_to_global(
    const unsigned long long* s_packed,
    const float* __restrict__ q_vals,
    int64_t row_vals_off,
    int64_t stride_qv_k,
    int pow2_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int tid,
    uint32_t* s_wave_u32) {
    int total_written = 0;
    for (int base = 0; base < pow2_k; base += kBlock) {
        int i = base + tid;
        bool keep = false;
        uint32_t id = 0u;
        uint32_t orig_k = 0u;
        if (i < pow2_k) {
            unsigned long long pk = s_packed[i];
            if (pk != kSentinel) {
                id = (uint32_t)(pk >> 32);
                orig_k = (uint32_t)(pk & 0xFFFFFFFFULL);
                if (i == pow2_k - 1) {
                    keep = true;
                } else {
                    unsigned long long nxt = s_packed[i + 1];
                    keep = (nxt == kSentinel) || ((uint32_t)(nxt >> 32) != id);
                }
            }
        }
        uint32_t chunk_cnt = 0u;
        uint32_t pos = block_scan_exclusive_u32(
            keep ? 1u : 0u, tid, s_wave_u32, &chunk_cnt);
        if (keep) {
            float qv = clean_q(q_vals[row_vals_off + (int64_t)orig_k * stride_qv_k]);
            out_ids[total_written + (int)pos] = (int32_t)id;
            out_vals[total_written + (int)pos] = qv;
        }
        total_written += (int)chunk_cnt;
    }
    return total_written;
}

// Binary search: smallest index in [0, n) with arr[idx] >= target (or n).
__device__ __forceinline__ int lower_bound_i32(
    const int32_t* __restrict__ arr, int n, int32_t target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Load one kBlockV=4096 tile of residual weights into s_val[0..4095],
// patching only the sorted deduplicated sparse q entries falling in [v_start, v_end).
__device__ __forceinline__ void load_sparse_residual_tile(
    const float* __restrict__ target_probs,
    int64_t tp_row_off,
    int64_t stride_tp_v,
    int V,
    int v_start,
    bool all_accepted,
    float residual_scale,
    const int32_t* __restrict__ row_dedup_ids,
    const float* __restrict__ row_dedup_vals,
    int n_q,
    int tid,
    float* s_val) {
    const float scale = all_accepted ? 1.0f : residual_scale;
    const int v_end = min(v_start + kBlockV, V);
    const int tile_len = v_end - v_start;

    const float* row_ptr = target_probs + tp_row_off + (int64_t)v_start * stride_tp_v;
    const bool vec4_ok = (stride_tp_v == 1) && ((tile_len & 3) == 0) &&
                         (((uintptr_t)row_ptr & 15u) == 0u);

    if (vec4_ok) {
        const int n4 = tile_len >> 2;
        const float4* ptr4 = reinterpret_cast<const float4*>(row_ptr);
        float4* s_val4 = reinterpret_cast<float4*>(s_val);
        const int total4 = kBlockV >> 2;
        for (int i = tid; i < total4; i += kBlock) {
            if (i < n4) {
                float4 v = ptr4[i];
                v.x *= scale;
                v.y *= scale;
                v.z *= scale;
                v.w *= scale;
                s_val4[i] = v;
            } else {
                s_val4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        for (int i = tid; i < kBlockV; i += kBlock) {
            float val = (i < tile_len) ? (row_ptr[(int64_t)i * stride_tp_v] * scale) : 0.0f;
            s_val[i] = val;
        }
    }
    __syncthreads();

    if (!all_accepted && n_q > 0) {
        int lo = lower_bound_i32(row_dedup_ids, n_q, (int32_t)v_start);
        int hi = lower_bound_i32(row_dedup_ids, n_q, (int32_t)v_end);
        if (lo < hi) {
            for (int j = lo + tid; j < hi; j += kBlock) {
                int local_idx = (int)row_dedup_ids[j] - v_start;
                float qv = row_dedup_vals[j];
                float diff = s_val[local_idx] - qv;
                s_val[local_idx] = (diff > 0.0f) ? diff : 0.0f;
            }
            __syncthreads();
        }
    }
}

}  // namespace

// =============================================================================
// Kernel 1: Accept/reject decision (block or chain) + sparse q dedup/sort
// Grid: (batch_size,), Block: (256,)
// =============================================================================
extern "C" __global__ __launch_bounds__(kBlock) void sparse_accept_kernel(
    int32_t* __restrict__ predicts,
    int32_t* __restrict__ accept_index,
    int32_t* __restrict__ accept_token_num,
    const int64_t* __restrict__ candidates,
    const int64_t* __restrict__ retrive_index,
    const float* __restrict__ uniform_samples,
    const float* __restrict__ target_probs,
    const int64_t* __restrict__ q_ids,
    const float* __restrict__ q_vals,
    // Outputs for Kernel 2 & 3:
    int32_t* __restrict__ sel_row_out,
    float* __restrict__ res_scale_out,
    int64_t* __restrict__ last_idx_out,
    int32_t* __restrict__ dedup_ids_out,   // [B, K_cap]
    float* __restrict__ dedup_vals_out,    // [B, K_cap]
    int32_t* __restrict__ dedup_n_out,     // [B]
    // Strides:
    int64_t stride_cand_b,
    int64_t stride_cand_s,
    int64_t stride_idx_b,
    int64_t stride_idx_s,
    int64_t stride_ai_b,
    int64_t stride_ai_s,
    int64_t stride_uni_b,
    int64_t stride_uni_s,
    int64_t stride_tp_b,
    int64_t stride_tp_s,
    int64_t stride_tp_v,
    int64_t stride_qi_b,
    int64_t stride_qi_s,
    int64_t stride_qi_k,
    int64_t stride_qv_b,
    int64_t stride_qv_s,
    int64_t stride_qv_k,
    // Shapes / flags:
    int batch_size,
    int num_slots,
    int vocab_size,
    int K,
    int pow2_k,
    int block_verification) {
    int pid = (int)blockIdx.x;
    if (pid >= batch_size) return;
    int tid = (int)threadIdx.x;

    // 32 KB LDS for sorting up to kMaxK=4096 entries.
    __shared__ unsigned long long s_packed[kMaxK];
    __shared__ int s_i32_buf[kNumWaves];
    __shared__ double s_f64_buf[kNumWaves];
    __shared__ uint32_t s_u32_buf[kNumWaves];
    __shared__ float s_prefix_probs[64];  // supports up to 64 draft slots

    const int64_t cand_base = (int64_t)pid * stride_cand_b;
    const int64_t idx_base = (int64_t)pid * stride_idx_b;
    const int64_t ai_base = (int64_t)pid * stride_ai_b;
    const int64_t uni_base = (int64_t)pid * stride_uni_b;
    const int64_t tp_base = (int64_t)pid * stride_tp_b;
    const int64_t qi_base = (int64_t)pid * stride_qi_b;
    const int64_t qv_base = (int64_t)pid * stride_qv_b;

    int num_accept = 0;
    float residual_scale = 1.0f;
    bool sorted_row_is_selected = false;

    if (num_slots > 1) {
        if (block_verification) {
            // Algorithm 2 (https://arxiv.org/abs/2403.10444):
            // 1) Forward recurrence for r_1 .. r_{L-1}.
            float prefix_prob = 1.0f;
            for (int step = 1; step < num_slots; ++step) {
                int64_t tok = candidates[cand_base + (int64_t)step * stride_cand_s];
                float p = target_probs[tp_base + (int64_t)(step - 1) * stride_tp_s +
                                       tok * stride_tp_v];
                float q = (K > 0) ? lookup_sparse_q(
                    q_ids, q_vals,
                    qi_base + (int64_t)(step - 1) * stride_qi_s,
                    qv_base + (int64_t)(step - 1) * stride_qv_s,
                    stride_qi_k, stride_qv_k, K, tok, tid, s_i32_buf) : 0.0f;
                prefix_prob = is_valid_pos_q(q)
                    ? fminf(prefix_prob * p / q, 1.0f)
                    : 0.0f;
                if (tid == 0) {
                    s_prefix_probs[step - 1] = prefix_prob;
                }
            }
            __syncthreads();

            // 2) Descending prefix selection: first step from L-1 down to 1 accepted.
            for (int step = num_slots - 1; step >= 1; --step) {
                if (num_accept == 0) {
                    float r = s_prefix_probs[step - 1];
                    float coin = uniform_samples[uni_base + (int64_t)(step - 1) * stride_uni_s];
                    if (coin < r) {
                        double accept_prob = (double)r;
                        bool just_sorted = false;
                        if (step < num_slots - 1 && r > 0.0f && r < 1.0f) {
                            double sum_min = 0.0;
                            if (K > 0) {
                                int64_t s_qi_off = qi_base + (int64_t)step * stride_qi_s;
                                int64_t s_qv_off = qv_base + (int64_t)step * stride_qv_s;
                                int64_t s_tp_off = tp_base + (int64_t)step * stride_tp_s;
                                load_and_sort_sparse_row(
                                    q_ids, s_qi_off, stride_qi_k, K, pow2_k,
                                    vocab_size, tid, s_packed);
                                just_sorted = true;

                                double local_sum = 0.0;
                                for (int i = tid; i < pow2_k; i += kBlock) {
                                    unsigned long long pk = s_packed[i];
                                    if (pk != kSentinel) {
                                        uint32_t id = (uint32_t)(pk >> 32);
                                        bool is_last = (i == pow2_k - 1) ||
                                                       (s_packed[i + 1] == kSentinel) ||
                                                       ((uint32_t)(s_packed[i + 1] >> 32) != id);
                                        if (is_last) {
                                            uint32_t orig_k = (uint32_t)(pk & 0xFFFFFFFFULL);
                                            float qv = clean_q(q_vals[s_qv_off + (int64_t)orig_k * stride_qv_k]);
                                            float pv = target_probs[s_tp_off + (int64_t)id * stride_tp_v];
                                            double rp = (double)r * (double)pv;
                                            double qd = (double)qv;
                                            local_sum += (rp < qd) ? rp : qd;
                                        }
                                    }
                                }
                                sum_min = block_reduce_sum_f64(local_sum, tid, s_f64_buf);
                            }
                            double residual_mass = fmax(0.0, (double)r - sum_min);
                            accept_prob = residual_mass / (residual_mass + 1.0 - (double)r);
                        }
                        if ((double)coin < accept_prob) {
                            num_accept = step;
                            residual_scale = r;
                            sorted_row_is_selected = just_sorted;
                        }
                    }
                }
            }
        } else {
            // Standard chain verification (block_verification = False).
            for (int step = 1; step < num_slots; ++step) {
                int64_t tok = candidates[cand_base + (int64_t)step * stride_cand_s];
                float p = target_probs[tp_base + (int64_t)(step - 1) * stride_tp_s +
                                       tok * stride_tp_v];
                float q = (K > 0) ? lookup_sparse_q(
                    q_ids, q_vals,
                    qi_base + (int64_t)(step - 1) * stride_qi_s,
                    qv_base + (int64_t)(step - 1) * stride_qv_s,
                    stride_qi_k, stride_qv_k, K, tok, tid, s_i32_buf) : 0.0f;
                float coin = uniform_samples[uni_base + (int64_t)(step - 1) * stride_uni_s];
                if (is_valid_pos_q(q) && (coin * q < p)) {
                    num_accept = step;
                } else {
                    break;
                }
            }
        }
    }

    // Write AcceptIndex, accepted Predicts, and AcceptTokenNum (thread 0).
    if (tid == 0) {
        int64_t last_idx = retrive_index[idx_base];
        accept_index[ai_base] = (int32_t)last_idx;
        for (int step = 1; step <= num_accept; ++step) {
            int64_t tok = candidates[cand_base + (int64_t)step * stride_cand_s];
            predicts[last_idx] = (int32_t)tok;
            last_idx = retrive_index[idx_base + (int64_t)step * stride_idx_s];
            accept_index[ai_base + (int64_t)step * stride_ai_s] = (int32_t)last_idx;
        }
        accept_token_num[pid] = num_accept;
        sel_row_out[pid] = num_accept;
        res_scale_out[pid] = residual_scale;
        last_idx_out[pid] = last_idx;
    }

    // Prepare sorted, deduplicated sparse q for the selected row (only on rejection!).
    bool all_accepted = (num_accept == num_slots - 1);
    if (all_accepted || K <= 0) {
        if (tid == 0) dedup_n_out[pid] = 0;
    } else {
        int64_t s_qi_off = qi_base + (int64_t)num_accept * stride_qi_s;
        int64_t s_qv_off = qv_base + (int64_t)num_accept * stride_qv_s;
        if (!sorted_row_is_selected) {
            load_and_sort_sparse_row(
                q_ids, s_qi_off, stride_qi_k, K, pow2_k,
                vocab_size, tid, s_packed);
        }
        int n_dedup = compact_sorted_to_global(
            s_packed, q_vals, s_qv_off, stride_qv_k, pow2_k,
            dedup_ids_out + (int64_t)pid * K,
            dedup_vals_out + (int64_t)pid * K,
            tid, s_u32_buf);
        if (tid == 0) dedup_n_out[pid] = n_dedup;
    }
}

// =============================================================================
// Kernel 2: Per-tile residual sum (ONLY scans 1 row of TargetProbs per request!)
// Direct register streaming (0 bytes s_val LDS!) using exact tile identity:
//   sum_{v in tile} max(r*p_v - q_v, 0) = sum_{v in tile} (r*p_v) - sum_{j in [lo,hi)} min(r*p[id_j], q_j)
// Grid: (batch_size * num_tiles,), Block: (256,)
// =============================================================================
extern "C" __global__ __launch_bounds__(kBlock) void sparse_tile_sum_kernel(
    const float* __restrict__ target_probs,
    const int32_t* __restrict__ sel_row,
    const float* __restrict__ res_scale,
    const int32_t* __restrict__ dedup_ids,
    const float* __restrict__ dedup_vals,
    const int32_t* __restrict__ dedup_n,
    double* __restrict__ tile_sums,
    int64_t stride_tp_b,
    int64_t stride_tp_s,
    int64_t stride_tp_v,
    int batch_size,
    int num_slots,
    int vocab_size,
    int K,
    int num_tiles) {
    int bid = (int)blockIdx.x;
    int pid = bid / num_tiles;
    int tile = bid % num_tiles;
    if (pid >= batch_size) return;
    int tid = (int)threadIdx.x;

    __shared__ double s_f64_buf[kNumWaves];

    int cur_row = sel_row[pid];
    bool all_accepted = (cur_row == num_slots - 1);
    float scale = all_accepted ? 1.0f : res_scale[pid];
    int n_q = dedup_n[pid];

    const int v_start = tile * kBlockV;
    const int v_end = min(v_start + kBlockV, vocab_size);
    const int tile_len = v_end - v_start;
    const int64_t tp_row_off = (int64_t)pid * stride_tp_b + (int64_t)cur_row * stride_tp_s;
    const float* row_ptr = target_probs + tp_row_off + (int64_t)v_start * stride_tp_v;

    const bool vec4_ok = (stride_tp_v == 1) && ((tile_len & 3) == 0) &&
                         (((uintptr_t)row_ptr & 15u) == 0u);

    double local_p_sum = 0.0;
    if (vec4_ok) {
        const int n4 = tile_len >> 2;
        const float4* ptr4 = reinterpret_cast<const float4*>(row_ptr);
        for (int i = tid; i < n4; i += kBlock) {
            float4 v = ptr4[i];
            local_p_sum += (double)(v.x * scale) + (double)(v.y * scale) +
                           (double)(v.z * scale) + (double)(v.w * scale);
        }
    } else {
        for (int i = tid; i < tile_len; i += kBlock) {
            local_p_sum += (double)(row_ptr[(int64_t)i * stride_tp_v] * scale);
        }
    }

    if (!all_accepted && n_q > 0) {
        const int32_t* row_ids = dedup_ids + (int64_t)pid * K;
        const float* row_vals = dedup_vals + (int64_t)pid * K;
        int lo = lower_bound_i32(row_ids, n_q, (int32_t)v_start);
        int hi = lower_bound_i32(row_ids, n_q, (int32_t)v_end);
        for (int j = lo + tid; j < hi; j += kBlock) {
            int local_idx = (int)row_ids[j] - v_start;
            float rp = row_ptr[(int64_t)local_idx * stride_tp_v] * scale;
            float qv = row_vals[j];
            local_p_sum -= (double)(rp < qv ? rp : qv);
        }
    }

    double tsum = block_reduce_sum_f64(local_p_sum, tid, s_f64_buf);
    if (tid == 0) {
        tile_sums[(int64_t)pid * num_tiles + tile] = fmax(0.0, tsum);
    }
}

// =============================================================================
// Kernel 3: Final CDF sampling (re-reads ONLY the 1 winning 16 KB tile!)
// Grid: (batch_size,), Block: (256,)
// =============================================================================
extern "C" __global__ __launch_bounds__(kBlock) void sparse_final_sample_kernel(
    int32_t* __restrict__ predicts,
    const float* __restrict__ uniform_samples_final,
    const float* __restrict__ target_probs,
    const int32_t* __restrict__ sel_row,
    const float* __restrict__ res_scale,
    const int64_t* __restrict__ last_idx,
    const int32_t* __restrict__ dedup_ids,
    const float* __restrict__ dedup_vals,
    const int32_t* __restrict__ dedup_n,
    const double* __restrict__ tile_sums,
    int64_t stride_tp_b,
    int64_t stride_tp_s,
    int64_t stride_tp_v,
    int batch_size,
    int num_slots,
    int vocab_size,
    int K,
    int num_tiles) {
    int pid = (int)blockIdx.x;
    if (pid >= batch_size) return;
    int tid = (int)threadIdx.x;

    __shared__ float s_val[kBlockV];
    __shared__ double s_wave_f64[kNumWaves];
    __shared__ double s_thread_inc[kBlock];
    __shared__ int s_match_tile;
    __shared__ double s_match_base;
    __shared__ double s_target_u;
    __shared__ int s_match_thread;

    if (tid == 0) {
        const double* ts = tile_sums + (int64_t)pid * num_tiles;
        double norm_sum = 0.0;
        for (int t = 0; t < num_tiles; ++t) {
            norm_sum += ts[t];
        }
        double target_u = (double)uniform_samples_final[pid] * norm_sum;
        double cum = 0.0;
        int mt = -1;
        double mb = 0.0;
        for (int t = 0; t < num_tiles; ++t) {
            double nxt = cum + ts[t];
            if (mt < 0 && nxt > target_u) {
                mt = t;
                mb = cum;
            }
            cum = nxt;
        }
        s_match_tile = mt;
        s_match_base = mb;
        s_target_u = target_u;
        s_match_thread = kBlock;
    }
    __syncthreads();

    int match_tile = s_match_tile;
    if (match_tile < 0) {
        if (tid == 0) {
            predicts[last_idx[pid]] = vocab_size - 1;
        }
        return;
    }

    int cur_row = sel_row[pid];
    bool all_accepted = (cur_row == num_slots - 1);
    float r = res_scale[pid];
    int n_q = dedup_n[pid];

    load_sparse_residual_tile(
        target_probs,
        (int64_t)pid * stride_tp_b + (int64_t)cur_row * stride_tp_s,
        stride_tp_v, vocab_size, match_tile * kBlockV,
        all_accepted, r,
        dedup_ids + (int64_t)pid * K,
        dedup_vals + (int64_t)pid * K,
        n_q, tid, s_val);

    double t_sum = 0.0;
    int base = tid * kElemsPerThread;
    #pragma unroll
    for (int j = 0; j < kElemsPerThread; ++j) {
        t_sum += (double)s_val[base + j];
    }
    double inc = block_scan_inclusive_f64(t_sum, tid, s_wave_f64);
    s_thread_inc[tid] = inc;
    __syncthreads();

    double match_base = s_match_base;
    double target_u = s_target_u;
    double prev_inc = (tid > 0) ? s_thread_inc[tid - 1] : 0.0;
    if (match_base + prev_inc <= target_u && match_base + inc > target_u) {
        s_match_thread = tid;
    }
    __syncthreads();

    if (tid == 0) {
        int mt_tid = s_match_thread;
        int final_token = vocab_size - 1;
        if (mt_tid < kBlock) {
            double run = match_base + ((mt_tid > 0) ? s_thread_inc[mt_tid - 1] : 0.0);
            int elem_base = mt_tid * kElemsPerThread;
            for (int j = 0; j < kElemsPerThread; ++j) {
                run += (double)s_val[elem_base + j];
                if (run > target_u) {
                    final_token = match_tile * kBlockV + elem_base + j;
                    break;
                }
            }
            if (final_token >= vocab_size) {
                final_token = vocab_size - 1;
            }
        } else {
            // Guard 1-ULP FP64 difference between Kernel 2's sum and Kernel 3's scan
            // right at the top of match_tile: pick the last positive-mass token in match_tile.
            int tile_len = min(kBlockV, vocab_size - match_tile * kBlockV);
            for (int i = tile_len - 1; i >= 0; --i) {
                if (s_val[i] > 0.0f) {
                    final_token = match_tile * kBlockV + i;
                    break;
                }
            }
        }
        predicts[last_idx[pid]] = final_token;
    }
}
