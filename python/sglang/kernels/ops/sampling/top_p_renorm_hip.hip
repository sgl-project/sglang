// Ultra-fast deterministic radix-histogram top-p probability renormalization
// for AMD CDNA3/CDNA4 (gfx942 / gfx950).
//
// Exact semantics (matching FlashInfer / renorm_triton.py):
//   Find the smallest probability pivot v such that sum(p <= v) >= 1 - top_p,
//   retain all elements with p >= v (including all ties at v), and divide by
//   the exact sum of retained elements.
//
// Key insight (Exact Significand-Sum Theorem):
//   In IEEE-754 fp32, all elements falling into a 2048-bin coarse bucket
//   `b = key >> 19` (7-bit exponent + top 4 mantissa bits) share the EXACT same
//   exponent `e = b >> 4`. Summing their exact 24-bit significands
//   `sig = (key & 0x7FFFFF) | 0x800000` in `uint64_t` requires:
//     * ONE uint64_t atomic per element (no separate count array, no fixed-point
//       shifting or FP64 conversion in the hot loop!);
//     * Exact mass: `(double)S * 2^(e - 150)` to full FP64 precision (exact for
//       all normal fp32 probabilities down to 1.175e-38);
//     * Exact single-element detection: `(S >> 23) == 1` iff `cnt == 1` (and
//       the exact 30-bit key is `(e << 23) | (S & 0x7FFFFF)` for free!);
//     * Guaranteed upper bound `cnt <= (S >> 23)` for LDS gather eligibility.
//
// Determinism:
//   All histogram accumulations are integer `uint64_t` additions (strictly
//   commutative & associative), and all scans/reductions use fixed tree order.
//   Outputs are 100% bitwise deterministic across repeated runs and TP ranks.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kBlock = 1024;
constexpr int kWave = 64;
constexpr int kNumWaves = kBlock / kWave;  // 16
constexpr int kMaxGatherKeys = 4096;

__device__ __forceinline__ uint32_t prob_to_key(float p) {
    return (p > 0.0f) ? __float_as_uint(p) : 0u;
}

__device__ __forceinline__ double exp_to_scale(int exp_val) {
    // Exact 2^(exp_val - 150) as IEEE-754 double (exp_val in [1, 127]).
    uint64_t bits = (uint64_t)(exp_val + 873) << 52;
    return __longlong_as_double((long long)bits);
}

// Fixed-order inclusive scan of double across a 64-lane wavefront.
__device__ __forceinline__ double wave_scan_inclusive_f64(double val, int lane) {
    #pragma unroll
    for (int offset = 1; offset < kWave; offset <<= 1) {
        double up = __shfl_up(val, offset);
        if (lane >= offset) {
            val += up;
        }
    }
    return val;
}

// Fixed-order exclusive scan of double across kBlock=1024 threads.
__device__ __forceinline__ double block_scan_exclusive_f64(
    double val, int tid, double* s_wave_totals, double* total_out) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    double inc = wave_scan_inclusive_f64(val, lane);
    if (lane == kWave - 1) {
        s_wave_totals[wave] = inc;
    }
    __syncthreads();

    if (wave == 0 && lane < kNumWaves) {
        double wv = s_wave_totals[lane];
        #pragma unroll
        for (int offset = 1; offset < kNumWaves; offset <<= 1) {
            double up = __shfl_up(wv, offset);
            if (lane >= offset) {
                wv += up;
            }
        }
        s_wave_totals[lane] = wv;
    }
    __syncthreads();

    double wave_base = (wave > 0) ? s_wave_totals[wave - 1] : 0.0;
    *total_out = s_wave_totals[kNumWaves - 1];
    return wave_base + (inc - val);
}

// Fixed-order inclusive scan of uint64_t across a 64-lane wavefront.
__device__ __forceinline__ unsigned long long wave_scan_inclusive_u64(
    unsigned long long val, int lane) {
    #pragma unroll
    for (int offset = 1; offset < kWave; offset <<= 1) {
        unsigned long long up = __shfl_up(val, offset);
        if (lane >= offset) {
            val += up;
        }
    }
    return val;
}

// Fixed-order exclusive scan of uint64_t across kBlock=1024 threads.
__device__ __forceinline__ unsigned long long block_scan_exclusive_u64(
    unsigned long long val,
    int tid,
    unsigned long long* s_wave_totals,
    unsigned long long* total_out) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    unsigned long long inc = wave_scan_inclusive_u64(val, lane);
    if (lane == kWave - 1) {
        s_wave_totals[wave] = inc;
    }
    __syncthreads();

    if (wave == 0 && lane < kNumWaves) {
        unsigned long long wv = s_wave_totals[lane];
        #pragma unroll
        for (int offset = 1; offset < kNumWaves; offset <<= 1) {
            unsigned long long up = __shfl_up(wv, offset);
            if (lane >= offset) {
                wv += up;
            }
        }
        s_wave_totals[lane] = wv;
    }
    __syncthreads();

    unsigned long long wave_base = (wave > 0) ? s_wave_totals[wave - 1] : 0ULL;
    *total_out = s_wave_totals[kNumWaves - 1];
    return wave_base + (inc - val);
}

__device__ __forceinline__ uint32_t block_reduce_max_u32(
    uint32_t val, int tid, uint32_t* s_buf) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        val = max(val, __shfl_xor(val, off));
    }
    if (lane == 0) s_buf[wave] = val;
    __syncthreads();
    if (wave == 0) {
        uint32_t res = (lane < kNumWaves) ? s_buf[lane] : 0u;
        #pragma unroll
        for (int off = kNumWaves / 2; off > 0; off >>= 1) {
            res = max(res, __shfl_xor(res, off));
        }
        if (lane == 0) s_buf[0] = res;
    }
    __syncthreads();
    uint32_t out_val = s_buf[0];
    __syncthreads();
    return out_val;
}

__device__ __forceinline__ uint32_t block_reduce_min_u32(
    uint32_t val, int tid, uint32_t* s_buf) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        val = min(val, __shfl_xor(val, off));
    }
    if (lane == 0) s_buf[wave] = val;
    __syncthreads();
    if (wave == 0) {
        uint32_t res = (lane < kNumWaves) ? s_buf[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = kNumWaves / 2; off > 0; off >>= 1) {
            res = min(res, __shfl_xor(res, off));
        }
        if (lane == 0) s_buf[0] = res;
    }
    __syncthreads();
    uint32_t out_val = s_buf[0];
    __syncthreads();
    return out_val;
}

// Deterministic block-wide double sum (fixed tree order).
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
    double out_val = s_buf[0];
    __syncthreads();
    return out_val;
}

// Find winning bin in an exact-integer significand histogram `hist[0..NBINS-1]`
// where every bin shares the same scale `scale` (so `mass(b) = hist[b] * scale`).
// Guarantees `hist[win] > 0` whenever `total > 0`, handling 1-ULP FP64 boundary
// rounding by falling back to the last non-empty bin.
template <int NBINS>
__device__ __forceinline__ void find_winning_bin_u64(
    const unsigned long long* __restrict__ hist,
    double rem_target,
    double scale,
    int tid,
    unsigned long long* s_wave_u64,
    uint32_t* s_u32_buf,
    uint32_t* s_win_bin,
    double* s_next_rem_target,
    unsigned long long* s_added_suffix_sig,
    unsigned long long* s_win_sig) {
    unsigned long long v = (tid < NBINS) ? hist[tid] : 0ULL;
    unsigned long long total = 0ULL;
    unsigned long long pref = block_scan_exclusive_u64(v, tid, s_wave_u64, &total);

    if (tid == 0) {
        *s_win_bin = 0xFFFFFFFFu;
    }
    __syncthreads();

    uint32_t my_nonempty = (tid < NBINS && v > 0ULL) ? (uint32_t)tid : 0u;
    uint32_t last_nonempty = block_reduce_max_u32(my_nonempty, tid, s_u32_buf);

    if (tid < NBINS && v > 0ULL) {
        double pref_m = (double)pref * scale;
        double next_m = (double)(pref + v) * scale;
        if (pref_m < rem_target && next_m >= rem_target) {
            *s_win_bin = (uint32_t)tid;
            *s_next_rem_target = rem_target - pref_m;
            *s_added_suffix_sig = total - (pref + v);
            *s_win_sig = v;
        }
    }
    __syncthreads();

    // Guard 1-ULP FP64 rounding at either end of the interval:
    if (tid == 0 && *s_win_bin == 0xFFFFFFFFu) {
        if (rem_target <= 0.0) {
            // Find first non-empty bin? Only possible if rem_target <= 0 (already handled).
            *s_win_bin = 0u;
            *s_next_rem_target = 0.0;
            *s_added_suffix_sig = total - hist[0];
            *s_win_sig = hist[0];
        } else {
            // (double)total * scale rounded 1 ULP below rem_target -> pick last non-empty bin.
            *s_win_bin = last_nonempty;
            *s_win_sig = hist[last_nonempty];
            *s_next_rem_target = (double)hist[last_nonempty] * scale;
            *s_added_suffix_sig = 0ULL;
        }
    }
    __syncthreads();
}

}  // namespace

extern "C" __global__ __launch_bounds__(kBlock) void top_p_renorm_row_kernel(
    const float* __restrict__ probs,
    const float* __restrict__ top_ps,
    float* __restrict__ out,
    int M,
    int V) {
    int row = (int)blockIdx.x;
    if (row >= M) return;
    int tid = (int)threadIdx.x;
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;

    // 24 KB total primary LDS (fits 6 blocks/CU on gfx950, 2 blocks/CU on gfx942).
    __shared__ union {
        unsigned long long hist1[2048];   // Pass 1 (16 KB) & Subcase B Pass 2/3
        uint32_t keys[kMaxGatherKeys];    // Subcase A gathered keys (16 KB)
    } smem_a;
    __shared__ unsigned long long s_hist2[1024];  // Subcase A LDS-only refinement (8 KB)

    __shared__ double s_wave_f64[kNumWaves];
    __shared__ unsigned long long s_wave_u64[kNumWaves];
    __shared__ uint32_t s_u32_buf[kNumWaves];

    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_b3;
    __shared__ uint32_t s_pivot_key;
    __shared__ uint32_t s_n_keys;
    __shared__ uint32_t s_mode;  // 0=DONE, 1=GATHER, 2=HIST2, 3=SUM_GE_PIVOT
    __shared__ double s_rem_target;
    __shared__ double s_suffix_mass;
    __shared__ unsigned long long s_win_sig;
    __shared__ unsigned long long s_added_suf_sig;
    __shared__ unsigned long long s_kept_sig_in_b1;
    __shared__ float s_kept_sum;

    const float* row_probs = probs + (int64_t)row * (int64_t)V;
    float* row_out = out + (int64_t)row * (int64_t)V;
    const float top_p = top_ps[row];
    const double target = (top_p < 1.0f) ? (1.0 - (double)top_p) : 0.0;

    const bool vec4_ok = ((V & 3) == 0) &&
                         ((((uintptr_t)row_probs | (uintptr_t)row_out) & 15u) == 0u);
    const float4* row_probs4 = reinterpret_cast<const float4*>(row_probs);
    float4* row_out4 = reinterpret_cast<float4*>(row_out);
    const int n4 = V >> 2;

    // -------------------------------------------------------------------------
    // Fast path for top_p >= 1.0: 1 read pass (sum) + 1 write pass, 0 atomics
    // -------------------------------------------------------------------------
    if (target <= 0.0) {
        double local_sum = 0.0;
        if (vec4_ok) {
            for (int i = tid; i < n4; i += kBlock) {
                float4 v = row_probs4[i];
                if (v.x > 0.0f) local_sum += (double)v.x;
                if (v.y > 0.0f) local_sum += (double)v.y;
                if (v.z > 0.0f) local_sum += (double)v.z;
                if (v.w > 0.0f) local_sum += (double)v.w;
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                float p = row_probs[i];
                if (p > 0.0f) local_sum += (double)p;
            }
        }
        float ks = (float)block_reduce_sum_f64(local_sum, tid, s_wave_f64);
        if (vec4_ok) {
            for (int i = tid; i < n4; i += kBlock) {
                float4 v = row_probs4[i];
                float4 o;
                o.x = (v.x > 0.0f) ? (v.x / ks) : 0.0f;
                o.y = (v.y > 0.0f) ? (v.y / ks) : 0.0f;
                o.z = (v.z > 0.0f) ? (v.z / ks) : 0.0f;
                o.w = (v.w > 0.0f) ? (v.w / ks) : 0.0f;
                row_out4[i] = o;
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                float p = row_probs[i];
                row_out[i] = (p > 0.0f) ? (p / ks) : 0.0f;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Pass 1: 11-bit significand histogram (2048 bins, 1 atomic/elem, no cnt!)
    // -------------------------------------------------------------------------
    smem_a.hist1[tid] = 0ULL;
    smem_a.hist1[tid + kBlock] = 0ULL;
    __syncthreads();

    uint32_t t_max_key = 0u;
    if (vec4_ok) {
        for (int base = wave * kWave; base < n4; base += kBlock) {
            int i = base + lane;
            bool valid = (i < n4);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (valid) {
                float4 v = row_probs4[i];
                k0 = prob_to_key(v.x);
                k1 = prob_to_key(v.y);
                k2 = prob_to_key(v.z);
                k3 = prob_to_key(v.w);
                t_max_key = max(t_max_key, max(max(k0, k1), max(k2, k3)));
            }
            uint32_t b0 = min(k0 >> 19, 2047u);
            uint32_t b1 = min(k1 >> 19, 2047u);
            uint32_t b2 = min(k2 >> 19, 2047u);
            uint32_t b3 = min(k3 >> 19, 2047u);
            unsigned long long s0 = (k0 >= 0x00800000u) ? (unsigned long long)((k0 & 0x7FFFFFu) | 0x800000u) : 0ULL;
            unsigned long long s1 = (k1 >= 0x00800000u) ? (unsigned long long)((k1 & 0x7FFFFFu) | 0x800000u) : 0ULL;
            unsigned long long s2 = (k2 >= 0x00800000u) ? (unsigned long long)((k2 & 0x7FFFFFu) | 0x800000u) : 0ULL;
            unsigned long long s3 = (k3 >= 0x00800000u) ? (unsigned long long)((k3 & 0x7FFFFFu) | 0x800000u) : 0ULL;

            bool same4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
            uint32_t b_ref = __shfl(b0, 0);
            if (__all(valid && same4 && (b0 == b_ref))) {
                unsigned long long ss = s0 + s1 + s2 + s3;
                if (__any(ss != 0ULL)) {
                    #pragma unroll
                    for (int off = 32; off > 0; off >>= 1) {
                        ss += __shfl_xor(ss, off);
                    }
                    if (lane == 0) {
                        atomicAdd(&smem_a.hist1[b_ref], ss);
                    }
                }
            } else if (valid) {
                if (same4) {
                    unsigned long long ss = s0 + s1 + s2 + s3;
                    if (ss) atomicAdd(&smem_a.hist1[b0], ss);
                } else {
                    if (s0) atomicAdd(&smem_a.hist1[b0], s0);
                    if (s1) atomicAdd(&smem_a.hist1[b1], s1);
                    if (s2) atomicAdd(&smem_a.hist1[b2], s2);
                    if (s3) atomicAdd(&smem_a.hist1[b3], s3);
                }
            }
        }
    } else {
        for (int i = tid; i < V; i += kBlock) {
            uint32_t k = prob_to_key(row_probs[i]);
            t_max_key = max(t_max_key, k);
            if (k >= 0x00800000u) {
                uint32_t b = min(k >> 19, 2047u);
                unsigned long long s = (unsigned long long)((k & 0x7FFFFFu) | 0x800000u);
                atomicAdd(&smem_a.hist1[b], s);
            }
        }
    }
    __syncthreads();

    uint32_t max_key = block_reduce_max_u32(t_max_key, tid, s_u32_buf);

    // Parallel fixed-order FP64 scan of the 2048 bins (2 bins per thread).
    int bin_lo = tid * 2;
    int bin_hi = bin_lo + 1;
    unsigned long long sig_lo = smem_a.hist1[bin_lo];
    unsigned long long sig_hi = smem_a.hist1[bin_hi];
    double m_lo = (bin_lo >= 16 && sig_lo > 0ULL) ? ((double)sig_lo * exp_to_scale(bin_lo >> 4)) : 0.0;
    double m_hi = (bin_hi >= 16 && sig_hi > 0ULL) ? ((double)sig_hi * exp_to_scale(bin_hi >> 4)) : 0.0;

    double total_mass = 0.0;
    double pair_sum = m_lo + m_hi;
    double raw_pref = block_scan_exclusive_f64(pair_sum, tid, s_wave_f64, &total_mass);
    // Publish inclusive endpoints so adjacent threads share bit-identical boundaries
    // (eliminates any 1-ULP FP64 non-associativity gap between threads/waves).
    double* s_inc_f64 = reinterpret_cast<double*>(s_hist2);
    double my_inc = raw_pref + pair_sum;
    s_inc_f64[tid] = my_inc;
    if (tid == 0) {
        s_b1 = 0xFFFFFFFFu;
    }
    __syncthreads();

    double p0 = (tid > 0) ? s_inc_f64[tid - 1] : 0.0;
    double p2 = my_inc;
    // Clamp p1 inside [p0, p2] to guarantee strict monotonicity p0 <= p1 <= p2.
    double p1 = fmin(p0 + m_lo, p2);
    double exact_total = s_inc_f64[kBlock - 1];
    if (exact_total >= target) {
        if (p0 < target && p1 >= target && sig_lo > 0ULL) {
            s_b1 = (uint32_t)bin_lo;
            s_rem_target = target - p0;
            s_win_sig = sig_lo;
        } else if (p1 < target && p2 >= target && sig_hi > 0ULL) {
            s_b1 = (uint32_t)bin_hi;
            s_rem_target = target - p1;
            s_win_sig = sig_hi;
        } else if (p0 < target && p2 >= target) {
            // Only possible if a 1-ULP rounding occurred on an empty half; pick the non-empty half.
            if (sig_hi > 0ULL) {
                s_b1 = (uint32_t)bin_hi;
                s_rem_target = fmax(0.0, target - p1);
                s_win_sig = sig_hi;
            } else if (sig_lo > 0ULL) {
                s_b1 = (uint32_t)bin_lo;
                s_rem_target = fmax(0.0, target - p0);
                s_win_sig = sig_lo;
            }
        }
    }
    __syncthreads();

    uint32_t win_b1 = s_b1;
    // Direct suffix sum over strictly larger bins (zero catastrophic cancellation!).
    double my_suf = 0.0;
    if (win_b1 != 0xFFFFFFFFu) {
        if ((uint32_t)bin_lo > win_b1) my_suf += m_lo;
        if ((uint32_t)bin_hi > win_b1) my_suf += m_hi;
    }
    double suffix_mass = block_reduce_sum_f64(my_suf, tid, s_wave_f64);

    if (tid == 0) {
        s_suffix_mass = suffix_mass;
        if (win_b1 == 0xFFFFFFFFu) {
            // Total mass < target: clamp pivot to max_key (keep max + ties).
            s_pivot_key = max_key;
            uint32_t mb = min(max_key >> 19, 2047u);
            unsigned long long ms = (mb >= 16u) ? smem_a.hist1[mb] : 0ULL;
            if ((ms >> 23) == 1ULL && max_key >= 0x00800000u) {
                s_kept_sum = __uint_as_float(max_key);
                s_mode = 0u;
            } else {
                s_mode = 3u;  // SUM_GE_PIVOT
            }
        } else {
            unsigned long long ws = s_win_sig;
            unsigned long long max_cnt = ws >> 23;  // exact upper bound on count!
            if (max_cnt == 1ULL) {
                // Single element in bin win_b1 -> exact 30-bit key & exact kept_sum!
                uint32_t e1 = win_b1 >> 4;
                s_pivot_key = (e1 << 23) | ((uint32_t)ws & 0x7FFFFFu);
                s_kept_sum = (float)((double)ws * exp_to_scale((int)e1) + suffix_mass);
                s_mode = 0u;  // DONE in 1 read pass!
            } else if (max_cnt <= (unsigned long long)kMaxGatherKeys) {
                s_n_keys = 0u;
                s_mode = 1u;  // Pass 2 gather <= 4096 keys -> refine in LDS!
            } else {
                s_mode = 2u;  // Pass 2 10-bit hist2 (+ optional Pass 3 9-bit)
            }
        }
    }
    __syncthreads();

    uint32_t mode = s_mode;

    // -------------------------------------------------------------------------
    // Pass 2, Subcase A: cnt[b1] <= 4096 -> gather into LDS, refine 19 bits in LDS
    // -------------------------------------------------------------------------
    if (mode == 1u) {
        uint32_t tb1 = s_b1;
        if (vec4_ok) {
            for (int i = tid; i < n4; i += kBlock) {
                float4 v = row_probs4[i];
                uint32_t k0 = prob_to_key(v.x);
                uint32_t k1 = prob_to_key(v.y);
                uint32_t k2 = prob_to_key(v.z);
                uint32_t k3 = prob_to_key(v.w);
                if (k0 >= 0x00800000u && min(k0 >> 19, 2047u) == tb1) {
                    uint32_t p = atomicAdd(&s_n_keys, 1u);
                    if (p < (uint32_t)kMaxGatherKeys) smem_a.keys[p] = k0;
                }
                if (k1 >= 0x00800000u && min(k1 >> 19, 2047u) == tb1) {
                    uint32_t p = atomicAdd(&s_n_keys, 1u);
                    if (p < (uint32_t)kMaxGatherKeys) smem_a.keys[p] = k1;
                }
                if (k2 >= 0x00800000u && min(k2 >> 19, 2047u) == tb1) {
                    uint32_t p = atomicAdd(&s_n_keys, 1u);
                    if (p < (uint32_t)kMaxGatherKeys) smem_a.keys[p] = k2;
                }
                if (k3 >= 0x00800000u && min(k3 >> 19, 2047u) == tb1) {
                    uint32_t p = atomicAdd(&s_n_keys, 1u);
                    if (p < (uint32_t)kMaxGatherKeys) smem_a.keys[p] = k3;
                }
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                uint32_t k = prob_to_key(row_probs[i]);
                if (k >= 0x00800000u && min(k >> 19, 2047u) == tb1) {
                    uint32_t p = atomicAdd(&s_n_keys, 1u);
                    if (p < (uint32_t)kMaxGatherKeys) smem_a.keys[p] = k;
                }
            }
        }
        __syncthreads();

        uint32_t n = min(s_n_keys, (uint32_t)kMaxGatherKeys);
        double scale = exp_to_scale((int)(tb1 >> 4));

        // LDS Stage 2a: 10-bit hist on bits 18..9 (1024 bins)
        s_hist2[tid] = 0ULL;
        __syncthreads();
        for (uint32_t i = (uint32_t)tid; i < n; i += (uint32_t)kBlock) {
            uint32_t k = smem_a.keys[i];
            atomicAdd(&s_hist2[(k >> 9) & 0x3FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
        }
        __syncthreads();

        find_winning_bin_u64<1024>(
            s_hist2, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
            &s_b2, &s_rem_target, &s_added_suf_sig, &s_win_sig);

        if (tid == 0) {
            s_kept_sig_in_b1 = s_added_suf_sig;
        }
        __syncthreads();

        // LDS Stage 2b: 9-bit exact hist on bits 8..0 (512 bins)
        if (tid < 512) s_hist2[tid] = 0ULL;
        __syncthreads();

        uint32_t pref19 = (tb1 << 10) | s_b2;
        for (uint32_t i = (uint32_t)tid; i < n; i += (uint32_t)kBlock) {
            uint32_t k = smem_a.keys[i];
            if ((k >> 9) == pref19) {
                atomicAdd(&s_hist2[k & 0x1FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
            }
        }
        __syncthreads();

        find_winning_bin_u64<512>(
            s_hist2, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
            &s_b3, &s_rem_target, &s_added_suf_sig, &s_win_sig);

        if (tid == 0) {
            s_pivot_key = (pref19 << 9) | s_b3;
            unsigned long long kept_b1_sig = s_win_sig + s_added_suf_sig + s_kept_sig_in_b1;
            s_kept_sum = (float)((double)kept_b1_sig * scale + s_suffix_mass);
            s_mode = 0u;
        }
        __syncthreads();
    }
    // -------------------------------------------------------------------------
    // Pass 2, Subcase B: cnt[b1] > 4096 -> 10-bit hist2 (+ optional Pass 3 9-bit)
    // -------------------------------------------------------------------------
    else if (mode == 2u) {
        uint32_t tb1 = s_b1;
        unsigned long long b1_sig = s_win_sig;
        double scale = exp_to_scale((int)(tb1 >> 4));

        smem_a.hist1[tid] = 0ULL;
        __syncthreads();

        uint32_t t_min_k = 0xFFFFFFFFu;
        uint32_t t_max_k = 0u;

        if (vec4_ok) {
            for (int base = wave * kWave; base < n4; base += kBlock) {
                int i = base + lane;
                bool valid = (i < n4);
                uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                bool m0 = false, m1 = false, m2 = false, m3 = false;
                if (valid) {
                    float4 v = row_probs4[i];
                    k0 = prob_to_key(v.x);
                    k1 = prob_to_key(v.y);
                    k2 = prob_to_key(v.z);
                    k3 = prob_to_key(v.w);
                    m0 = (k0 >= 0x00800000u) && (min(k0 >> 19, 2047u) == tb1);
                    m1 = (k1 >= 0x00800000u) && (min(k1 >> 19, 2047u) == tb1);
                    m2 = (k2 >= 0x00800000u) && (min(k2 >> 19, 2047u) == tb1);
                    m3 = (k3 >= 0x00800000u) && (min(k3 >> 19, 2047u) == tb1);
                    if (m0) { t_min_k = min(t_min_k, k0); t_max_k = max(t_max_k, k0); }
                    if (m1) { t_min_k = min(t_min_k, k1); t_max_k = max(t_max_k, k1); }
                    if (m2) { t_min_k = min(t_min_k, k2); t_max_k = max(t_max_k, k2); }
                    if (m3) { t_min_k = min(t_min_k, k3); t_max_k = max(t_max_k, k3); }
                }
                uint32_t s0 = (k0 >> 9) & 0x3FFu;
                uint32_t s1 = (k1 >> 9) & 0x3FFu;
                uint32_t s2 = (k2 >> 9) & 0x3FFu;
                uint32_t s3 = (k3 >> 9) & 0x3FFu;
                bool all4 = valid && m0 && m1 && m2 && m3 &&
                            (s0 == s1) && (s0 == s2) && (s0 == s3);
                uint32_t s_ref = __shfl(s0, 0);
                if (__all(all4 && (s0 == s_ref))) {
                    unsigned long long ss =
                        (unsigned long long)((k0 & 0x7FFFFFu) | 0x800000u) +
                        (unsigned long long)((k1 & 0x7FFFFFu) | 0x800000u) +
                        (unsigned long long)((k2 & 0x7FFFFFu) | 0x800000u) +
                        (unsigned long long)((k3 & 0x7FFFFFu) | 0x800000u);
                    #pragma unroll
                    for (int off = 32; off > 0; off >>= 1) {
                        ss += __shfl_xor(ss, off);
                    }
                    if (lane == 0) atomicAdd(&smem_a.hist1[s_ref], ss);
                } else if (valid) {
                    if (m0) atomicAdd(&smem_a.hist1[s0], (unsigned long long)((k0 & 0x7FFFFFu) | 0x800000u));
                    if (m1) atomicAdd(&smem_a.hist1[s1], (unsigned long long)((k1 & 0x7FFFFFu) | 0x800000u));
                    if (m2) atomicAdd(&smem_a.hist1[s2], (unsigned long long)((k2 & 0x7FFFFFu) | 0x800000u));
                    if (m3) atomicAdd(&smem_a.hist1[s3], (unsigned long long)((k3 & 0x7FFFFFu) | 0x800000u));
                }
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                uint32_t k = prob_to_key(row_probs[i]);
                if (k >= 0x00800000u && min(k >> 19, 2047u) == tb1) {
                    t_min_k = min(t_min_k, k);
                    t_max_k = max(t_max_k, k);
                    atomicAdd(&smem_a.hist1[(k >> 9) & 0x3FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
                }
            }
        }
        __syncthreads();

        uint32_t min_k = block_reduce_min_u32(t_min_k, tid, s_u32_buf);
        uint32_t max_k = block_reduce_max_u32(t_max_k, tid, s_u32_buf);

        if (min_k == max_k) {
            if (tid == 0) {
                s_pivot_key = min_k;
                s_kept_sum = (float)((double)b1_sig * scale + s_suffix_mass);
                s_mode = 0u;
            }
            __syncthreads();
        } else {
            find_winning_bin_u64<1024>(
                smem_a.hist1, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
                &s_b2, &s_rem_target, &s_added_suf_sig, &s_win_sig);

            if (tid == 0) {
                s_kept_sig_in_b1 = s_added_suf_sig;
                if ((s_win_sig >> 23) == 1ULL) {
                    uint32_t e1 = tb1 >> 4;
                    s_pivot_key = (e1 << 23) | ((uint32_t)s_win_sig & 0x7FFFFFu);
                    s_kept_sum = (float)((double)(s_win_sig + s_added_suf_sig) * scale + s_suffix_mass);
                    s_mode = 0u;
                }
            }
            __syncthreads();

            if (s_mode != 0u) {
                // Pass 3: 9-bit exact histogram (bits 8..0, 512 bins)
                if (tid < 512) smem_a.hist1[tid] = 0ULL;
                __syncthreads();

                uint32_t pref19 = (tb1 << 10) | s_b2;
                if (vec4_ok) {
                    for (int i = tid; i < n4; i += kBlock) {
                        float4 v = row_probs4[i];
                        uint32_t k0 = prob_to_key(v.x);
                        uint32_t k1 = prob_to_key(v.y);
                        uint32_t k2 = prob_to_key(v.z);
                        uint32_t k3 = prob_to_key(v.w);
                        if (k0 && (k0 >> 9) == pref19) atomicAdd(&smem_a.hist1[k0 & 0x1FFu], (unsigned long long)((k0 & 0x7FFFFFu) | 0x800000u));
                        if (k1 && (k1 >> 9) == pref19) atomicAdd(&smem_a.hist1[k1 & 0x1FFu], (unsigned long long)((k1 & 0x7FFFFFu) | 0x800000u));
                        if (k2 && (k2 >> 9) == pref19) atomicAdd(&smem_a.hist1[k2 & 0x1FFu], (unsigned long long)((k2 & 0x7FFFFFu) | 0x800000u));
                        if (k3 && (k3 >> 9) == pref19) atomicAdd(&smem_a.hist1[k3 & 0x1FFu], (unsigned long long)((k3 & 0x7FFFFFu) | 0x800000u));
                    }
                } else {
                    for (int i = tid; i < V; i += kBlock) {
                        uint32_t k = prob_to_key(row_probs[i]);
                        if (k && (k >> 9) == pref19) {
                            atomicAdd(&smem_a.hist1[k & 0x1FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
                        }
                    }
                }
                __syncthreads();

                find_winning_bin_u64<512>(
                    smem_a.hist1, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
                    &s_b3, &s_rem_target, &s_added_suf_sig, &s_win_sig);

                if (tid == 0) {
                    s_pivot_key = (pref19 << 9) | s_b3;
                    unsigned long long kept_b1_sig = s_win_sig + s_added_suf_sig + s_kept_sig_in_b1;
                    s_kept_sum = (float)((double)kept_b1_sig * scale + s_suffix_mass);
                    s_mode = 0u;
                }
                __syncthreads();
            }
        }
    }

    // -------------------------------------------------------------------------
    // Fallback sum (only for total_mass < target with ties at max, or subnormals)
    // -------------------------------------------------------------------------
    uint32_t pivot_key = s_pivot_key;
    if (s_mode == 3u) {
        double local_sum = 0.0;
        if (vec4_ok) {
            for (int i = tid; i < n4; i += kBlock) {
                float4 v = row_probs4[i];
                if (v.x > 0.0f && __float_as_uint(v.x) >= pivot_key) local_sum += (double)v.x;
                if (v.y > 0.0f && __float_as_uint(v.y) >= pivot_key) local_sum += (double)v.y;
                if (v.z > 0.0f && __float_as_uint(v.z) >= pivot_key) local_sum += (double)v.z;
                if (v.w > 0.0f && __float_as_uint(v.w) >= pivot_key) local_sum += (double)v.w;
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                float p = row_probs[i];
                if (p > 0.0f && __float_as_uint(p) >= pivot_key) local_sum += (double)p;
            }
        }
        float ks_fb = (float)block_reduce_sum_f64(local_sum, tid, s_wave_f64);
        if (tid == 0) s_kept_sum = ks_fb;
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Write Pass: mask (key >= pivot_key) and renormalize by kept_sum
    // -------------------------------------------------------------------------
    float ks = s_kept_sum;
    if (vec4_ok) {
        for (int i = tid; i < n4; i += kBlock) {
            float4 v = row_probs4[i];
            float4 o;
            o.x = (v.x > 0.0f && __float_as_uint(v.x) >= pivot_key) ? (v.x / ks) : 0.0f;
            o.y = (v.y > 0.0f && __float_as_uint(v.y) >= pivot_key) ? (v.y / ks) : 0.0f;
            o.z = (v.z > 0.0f && __float_as_uint(v.z) >= pivot_key) ? (v.z / ks) : 0.0f;
            o.w = (v.w > 0.0f && __float_as_uint(v.w) >= pivot_key) ? (v.w / ks) : 0.0f;
            row_out4[i] = o;
        }
    } else {
        for (int i = tid; i < V; i += kBlock) {
            float p = row_probs[i];
            row_out[i] = (p > 0.0f && __float_as_uint(p) >= pivot_key) ? (p / ks) : 0.0f;
        }
    }
}

namespace {

__device__ __forceinline__ float block_reduce_max_f32(
    float val, int tid, float* s_buf) {
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor(val, off));
    }
    if (lane == 0) s_buf[wave] = val;
    __syncthreads();
    if (wave == 0) {
        float res = (lane < kNumWaves) ? s_buf[lane] : -INFINITY;
        #pragma unroll
        for (int off = kNumWaves / 2; off > 0; off >>= 1) {
            res = fmaxf(res, __shfl_xor(res, off));
        }
        if (lane == 0) s_buf[0] = res;
    }
    __syncthreads();
    float out = s_buf[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float scaled_exp_prob(
    float logit, float inv_temp, float row_max, float inv_sum_exp) {
    if (logit <= -INFINITY) return 0.0f;
    return __expf((logit - row_max) * inv_temp) * inv_sum_exp;
}

struct F32Tag {};
struct BF16Tag {};
struct F16Tag {};

template <typename Tag>
struct LogitLoader;

template <>
struct LogitLoader<F32Tag> {
    using Elem = float;
    static constexpr size_t kVecAlign = 16;
    __device__ __forceinline__ static float load1(const float* p, int idx) {
        return p[idx];
    }
    __device__ __forceinline__ static float4 load4(const float* p, int idx4) {
        return reinterpret_cast<const float4*>(p)[idx4];
    }
};

template <>
struct LogitLoader<BF16Tag> {
    using Elem = uint16_t;
    static constexpr size_t kVecAlign = 8;
    __device__ __forceinline__ static float load1(const uint16_t* p, int idx) {
        return __uint_as_float((uint32_t)p[idx] << 16);
    }
    __device__ __forceinline__ static float4 load4(const uint16_t* p, int idx4) {
        ushort4 raw = reinterpret_cast<const ushort4*>(p)[idx4];
        return make_float4(
            __uint_as_float((uint32_t)raw.x << 16),
            __uint_as_float((uint32_t)raw.y << 16),
            __uint_as_float((uint32_t)raw.z << 16),
            __uint_as_float((uint32_t)raw.w << 16));
    }
};

template <>
struct LogitLoader<F16Tag> {
    using Elem = __half;
    static constexpr size_t kVecAlign = 8;
    __device__ __forceinline__ static float load1(const __half* p, int idx) {
        return __half2float(p[idx]);
    }
    __device__ __forceinline__ static float4 load4(const __half* p, int idx4) {
        ushort4 raw = reinterpret_cast<const ushort4*>(p)[idx4];
        __half h0 = *reinterpret_cast<const __half*>(&raw.x);
        __half h1 = *reinterpret_cast<const __half*>(&raw.y);
        __half h2 = *reinterpret_cast<const __half*>(&raw.z);
        __half h3 = *reinterpret_cast<const __half*>(&raw.w);
        return make_float4(__half2float(h0), __half2float(h1), __half2float(h2), __half2float(h3));
    }
};

}  // namespace

// =============================================================================
// Fused deterministic softmax(logits / temperature) + top_p_renorm in ONE launch!
// Eliminates BOTH intermediate [M, V] tensors (`logits / temp` and un-renormed
// `probs`, saving 503 MB of HBM allocations & 1.5 GB of HBM traffic at M=384!).
// Supports fp32, bf16, and fp16 logits via Tag specialization.
// =============================================================================
template <typename Tag>
__device__ __forceinline__ void softmax_temp_top_p_renorm_impl(
    const typename LogitLoader<Tag>::Elem* __restrict__ logits,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    float* __restrict__ out,
    int64_t logits_row_stride,
    int M,
    int V,
    int rows_per_request) {
    using Loader = LogitLoader<Tag>;
    int row = (int)blockIdx.x;
    if (row >= M) return;
    int tid = (int)threadIdx.x;
    int lane = tid & (kWave - 1);
    int wave = tid >> 6;

    __shared__ union {
        unsigned long long hist1[2048];
        uint32_t keys[kMaxGatherKeys];
    } smem_a;
    __shared__ unsigned long long s_hist2[1024];
    __shared__ double s_wave_f64[kNumWaves];
    __shared__ unsigned long long s_wave_u64[kNumWaves];
    __shared__ uint32_t s_u32_buf[kNumWaves];
    __shared__ float s_f32_buf[kNumWaves];

    __shared__ uint32_t s_b1, s_b2, s_b3, s_pivot_key, s_n_keys, s_mode;
    __shared__ double s_rem_target, s_suffix_mass;
    __shared__ unsigned long long s_win_sig, s_added_suf_sig, s_kept_sig_in_b1;
    __shared__ float s_kept_sum;

    const int req = row / rows_per_request;
    const float temp = temperatures[req];
    const float top_p = top_ps[req];
    const double target = (top_p < 1.0f) ? (1.0 - (double)top_p) : 0.0;

    const typename Loader::Elem* row_logits = logits + (int64_t)row * logits_row_stride;
    float* row_out = out + (int64_t)row * (int64_t)V;

    const bool vec4_in = ((V & 3) == 0) && (((uintptr_t)row_logits & (Loader::kVecAlign - 1)) == 0u);
    const bool vec4_out = ((V & 3) == 0) && (((uintptr_t)row_out & 15u) == 0u);
    float4* row_out4 = reinterpret_cast<float4*>(row_out);
    const int n4 = V >> 2;

    // -------------------------------------------------------------------------
    // Pass 1: Online max & sum_exp of (logits / temp) using single-instruction
    // hardware __expf (v_exp_f32), subtracting raw max before scaling so
    // small temperatures (e.g. greedy rows at T=1e-5) stay exact.
    // -------------------------------------------------------------------------
    const float inv_temp = 1.0f / temp;
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    if (vec4_in) {
        for (int i = tid; i < n4; i += kBlock) {
            float4 v = Loader::load4(row_logits, i);
            float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            if (m4 > -INFINITY) {
                float new_m = fmaxf(local_max, m4);
                if (local_max > -INFINITY && new_m > local_max) {
                    local_sum *= __expf((local_max - new_m) * inv_temp);
                }
                local_max = new_m;
                float e0 = (v.x > -INFINITY) ? __expf((v.x - new_m) * inv_temp) : 0.0f;
                float e1 = (v.y > -INFINITY) ? __expf((v.y - new_m) * inv_temp) : 0.0f;
                float e2 = (v.z > -INFINITY) ? __expf((v.z - new_m) * inv_temp) : 0.0f;
                float e3 = (v.w > -INFINITY) ? __expf((v.w - new_m) * inv_temp) : 0.0f;
                local_sum += (e0 + e1) + (e2 + e3);
            }
        }
    } else {
        for (int i = tid; i < V; i += kBlock) {
            float x = Loader::load1(row_logits, i);
            if (x > -INFINITY) {
                float new_m = fmaxf(local_max, x);
                if (local_max > -INFINITY && new_m > local_max) {
                    local_sum *= __expf((local_max - new_m) * inv_temp);
                }
                local_max = new_m;
                local_sum += __expf((x - new_m) * inv_temp);
            }
        }
    }

    float row_max = block_reduce_max_f32(local_max, tid, s_f32_buf);
    double rescaled_sum = (local_max > -INFINITY && row_max > -INFINITY)
        ? ((double)local_sum * (double)__expf((local_max - row_max) * inv_temp))
        : 0.0;
    double total_exp = block_reduce_sum_f64(rescaled_sum, tid, s_wave_f64);
    float inv_sum_exp = (total_exp > 0.0) ? (float)(1.0 / total_exp) : 0.0f;

    // Fast path for top_p >= 1.0: straight to Write Pass (2 passes total!).
    if (target <= 0.0) {
        if (vec4_in && vec4_out) {
            for (int i = tid; i < n4; i += kBlock) {
                float4 v = Loader::load4(row_logits, i);
                float4 o;
                o.x = scaled_exp_prob(v.x, inv_temp, row_max, inv_sum_exp);
                o.y = scaled_exp_prob(v.y, inv_temp, row_max, inv_sum_exp);
                o.z = scaled_exp_prob(v.z, inv_temp, row_max, inv_sum_exp);
                o.w = scaled_exp_prob(v.w, inv_temp, row_max, inv_sum_exp);
                row_out4[i] = o;
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                row_out[i] = scaled_exp_prob(Loader::load1(row_logits, i), inv_temp, row_max, inv_sum_exp);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Pass 2: Compute probs on the fly (from MALL-hot logits) -> 2048-bin sig24 hist!
    // -------------------------------------------------------------------------
    smem_a.hist1[tid] = 0ULL;
    smem_a.hist1[tid + kBlock] = 0ULL;
    __syncthreads();

    uint32_t t_max_key = 0u;
    if (vec4_in) {
        for (int base = wave * kWave; base < n4; base += kBlock) {
            int i = base + lane;
            bool valid = (i < n4);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (valid) {
                float4 v = Loader::load4(row_logits, i);
                k0 = prob_to_key(scaled_exp_prob(v.x, inv_temp, row_max, inv_sum_exp));
                k1 = prob_to_key(scaled_exp_prob(v.y, inv_temp, row_max, inv_sum_exp));
                k2 = prob_to_key(scaled_exp_prob(v.z, inv_temp, row_max, inv_sum_exp));
                k3 = prob_to_key(scaled_exp_prob(v.w, inv_temp, row_max, inv_sum_exp));
                t_max_key = max(t_max_key, max(max(k0, k1), max(k2, k3)));
            }
            uint32_t b0 = min(k0 >> 19, 2047u);
            uint32_t b1 = min(k1 >> 19, 2047u);
            uint32_t b2 = min(k2 >> 19, 2047u);
            uint32_t b3 = min(k3 >> 19, 2047u);
            unsigned long long s0 = (k0 >= 0x00800000u) ? (unsigned long long)((k0 & 0x7FFFFFu) | 0x800000u) : 0ULL;
            unsigned long long s1 = (k1 >= 0x00800000u) ? (unsigned long long)((k1 & 0x7FFFFFu) | 0x800000u) : 0ULL;
            unsigned long long s2 = (k2 >= 0x00800000u) ? (unsigned long long)((k2 & 0x7FFFFFu) | 0x800000u) : 0ULL;
            unsigned long long s3 = (k3 >= 0x00800000u) ? (unsigned long long)((k3 & 0x7FFFFFu) | 0x800000u) : 0ULL;

            bool same4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
            uint32_t b_ref = __shfl(b0, 0);
            if (__all(valid && same4 && (b0 == b_ref))) {
                unsigned long long ss = s0 + s1 + s2 + s3;
                if (__any(ss != 0ULL)) {
                    #pragma unroll
                    for (int off = 32; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
                    if (lane == 0) atomicAdd(&smem_a.hist1[b_ref], ss);
                }
            } else if (valid) {
                if (same4) {
                    unsigned long long ss = s0 + s1 + s2 + s3;
                    if (ss) atomicAdd(&smem_a.hist1[b0], ss);
                } else {
                    if (s0) atomicAdd(&smem_a.hist1[b0], s0);
                    if (s1) atomicAdd(&smem_a.hist1[b1], s1);
                    if (s2) atomicAdd(&smem_a.hist1[b2], s2);
                    if (s3) atomicAdd(&smem_a.hist1[b3], s3);
                }
            }
        }
    } else {
        for (int i = tid; i < V; i += kBlock) {
            uint32_t k = prob_to_key(scaled_exp_prob(Loader::load1(row_logits, i), inv_temp, row_max, inv_sum_exp));
            t_max_key = max(t_max_key, k);
            if (k >= 0x00800000u) {
                atomicAdd(&smem_a.hist1[min(k >> 19, 2047u)], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
            }
        }
    }
    __syncthreads();

    uint32_t max_key = block_reduce_max_u32(t_max_key, tid, s_u32_buf);

    int bin_lo = tid * 2;
    int bin_hi = bin_lo + 1;
    unsigned long long sig_lo = smem_a.hist1[bin_lo];
    unsigned long long sig_hi = smem_a.hist1[bin_hi];
    double m_lo = (bin_lo >= 16 && sig_lo > 0ULL) ? ((double)sig_lo * exp_to_scale(bin_lo >> 4)) : 0.0;
    double m_hi = (bin_hi >= 16 && sig_hi > 0ULL) ? ((double)sig_hi * exp_to_scale(bin_hi >> 4)) : 0.0;

    double total_mass = 0.0;
    double pair_sum = m_lo + m_hi;
    double raw_pref = block_scan_exclusive_f64(pair_sum, tid, s_wave_f64, &total_mass);
    double* s_inc_f64 = reinterpret_cast<double*>(s_hist2);
    double my_inc = raw_pref + pair_sum;
    s_inc_f64[tid] = my_inc;
    if (tid == 0) s_b1 = 0xFFFFFFFFu;
    __syncthreads();

    double p0 = (tid > 0) ? s_inc_f64[tid - 1] : 0.0;
    double p2 = my_inc;
    double p1 = fmin(p0 + m_lo, p2);
    double exact_total = s_inc_f64[kBlock - 1];
    if (exact_total >= target) {
        if (p0 < target && p1 >= target && sig_lo > 0ULL) {
            s_b1 = (uint32_t)bin_lo; s_rem_target = target - p0; s_win_sig = sig_lo;
        } else if (p1 < target && p2 >= target && sig_hi > 0ULL) {
            s_b1 = (uint32_t)bin_hi; s_rem_target = target - p1; s_win_sig = sig_hi;
        } else if (p0 < target && p2 >= target) {
            if (sig_hi > 0ULL) { s_b1 = (uint32_t)bin_hi; s_rem_target = fmax(0.0, target - p1); s_win_sig = sig_hi; }
            else if (sig_lo > 0ULL) { s_b1 = (uint32_t)bin_lo; s_rem_target = fmax(0.0, target - p0); s_win_sig = sig_lo; }
        }
    }
    __syncthreads();

    uint32_t win_b1 = s_b1;
    double my_suf = 0.0;
    if (win_b1 != 0xFFFFFFFFu) {
        if ((uint32_t)bin_lo > win_b1) my_suf += m_lo;
        if ((uint32_t)bin_hi > win_b1) my_suf += m_hi;
    }
    double suffix_mass = block_reduce_sum_f64(my_suf, tid, s_wave_f64);

    if (tid == 0) {
        s_suffix_mass = suffix_mass;
        if (win_b1 == 0xFFFFFFFFu) {
            s_pivot_key = max_key;
            uint32_t mb = min(max_key >> 19, 2047u);
            unsigned long long ms = (mb >= 16u) ? smem_a.hist1[mb] : 0ULL;
            if ((ms >> 23) == 1ULL && max_key >= 0x00800000u) {
                s_kept_sum = __uint_as_float(max_key);
                s_mode = 0u;
            } else {
                s_mode = 3u;
            }
        } else {
            unsigned long long ws = s_win_sig;
            unsigned long long max_cnt = ws >> 23;
            if (max_cnt == 1ULL) {
                uint32_t e1 = win_b1 >> 4;
                s_pivot_key = (e1 << 23) | ((uint32_t)ws & 0x7FFFFFu);
                s_kept_sum = (float)((double)ws * exp_to_scale((int)e1) + suffix_mass);
                s_mode = 0u;
            } else if (max_cnt <= (unsigned long long)kMaxGatherKeys) {
                s_n_keys = 0u;
                s_mode = 1u;
            } else {
                s_mode = 2u;
            }
        }
    }
    __syncthreads();

    uint32_t mode = s_mode;

    // Subcase A: cnt[b1] <= 4096 -> gather matching keys from logits -> refine in LDS
    if (mode == 1u) {
        uint32_t tb1 = s_b1;
        if (vec4_in) {
            for (int i = tid; i < n4; i += kBlock) {
                float4 v = Loader::load4(row_logits, i);
                uint32_t k0 = prob_to_key(scaled_exp_prob(v.x, inv_temp, row_max, inv_sum_exp));
                uint32_t k1 = prob_to_key(scaled_exp_prob(v.y, inv_temp, row_max, inv_sum_exp));
                uint32_t k2 = prob_to_key(scaled_exp_prob(v.z, inv_temp, row_max, inv_sum_exp));
                uint32_t k3 = prob_to_key(scaled_exp_prob(v.w, inv_temp, row_max, inv_sum_exp));
                if (k0 >= 0x00800000u && min(k0 >> 19, 2047u) == tb1) { uint32_t p = atomicAdd(&s_n_keys, 1u); if (p < kMaxGatherKeys) smem_a.keys[p] = k0; }
                if (k1 >= 0x00800000u && min(k1 >> 19, 2047u) == tb1) { uint32_t p = atomicAdd(&s_n_keys, 1u); if (p < kMaxGatherKeys) smem_a.keys[p] = k1; }
                if (k2 >= 0x00800000u && min(k2 >> 19, 2047u) == tb1) { uint32_t p = atomicAdd(&s_n_keys, 1u); if (p < kMaxGatherKeys) smem_a.keys[p] = k2; }
                if (k3 >= 0x00800000u && min(k3 >> 19, 2047u) == tb1) { uint32_t p = atomicAdd(&s_n_keys, 1u); if (p < kMaxGatherKeys) smem_a.keys[p] = k3; }
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                uint32_t k = prob_to_key(scaled_exp_prob(Loader::load1(row_logits, i), inv_temp, row_max, inv_sum_exp));
                if (k >= 0x00800000u && min(k >> 19, 2047u) == tb1) { uint32_t p = atomicAdd(&s_n_keys, 1u); if (p < kMaxGatherKeys) smem_a.keys[p] = k; }
            }
        }
        __syncthreads();

        uint32_t n = min(s_n_keys, (uint32_t)kMaxGatherKeys);
        double scale = exp_to_scale((int)(tb1 >> 4));

        s_hist2[tid] = 0ULL;
        __syncthreads();
        for (uint32_t i = (uint32_t)tid; i < n; i += (uint32_t)kBlock) {
            uint32_t k = smem_a.keys[i];
            atomicAdd(&s_hist2[(k >> 9) & 0x3FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
        }
        __syncthreads();

        find_winning_bin_u64<1024>(
            s_hist2, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
            &s_b2, &s_rem_target, &s_added_suf_sig, &s_win_sig);
        if (tid == 0) s_kept_sig_in_b1 = s_added_suf_sig;
        __syncthreads();

        if (tid < 512) s_hist2[tid] = 0ULL;
        __syncthreads();
        uint32_t pref19 = (tb1 << 10) | s_b2;
        for (uint32_t i = (uint32_t)tid; i < n; i += (uint32_t)kBlock) {
            uint32_t k = smem_a.keys[i];
            if ((k >> 9) == pref19)
                atomicAdd(&s_hist2[k & 0x1FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
        }
        __syncthreads();

        find_winning_bin_u64<512>(
            s_hist2, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
            &s_b3, &s_rem_target, &s_added_suf_sig, &s_win_sig);
        if (tid == 0) {
            s_pivot_key = (pref19 << 9) | s_b3;
            unsigned long long kept_b1_sig = s_win_sig + s_added_suf_sig + s_kept_sig_in_b1;
            s_kept_sum = (float)((double)kept_b1_sig * scale + s_suffix_mass);
            s_mode = 0u;
        }
        __syncthreads();
    }
    // Subcase B: cnt[b1] > 4096 -> 10-bit hist2 (+ optional 9-bit Pass 3)
    else if (mode == 2u) {
        uint32_t tb1 = s_b1;
        unsigned long long b1_sig = s_win_sig;
        double scale = exp_to_scale((int)(tb1 >> 4));
        smem_a.hist1[tid] = 0ULL;
        __syncthreads();
        uint32_t t_min_k = 0xFFFFFFFFu, t_max_k = 0u;

        if (vec4_in) {
            for (int base = wave * kWave; base < n4; base += kBlock) {
                int i = base + lane;
                bool valid = (i < n4);
                uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                bool m0 = false, m1 = false, m2 = false, m3 = false;
                if (valid) {
                    float4 v = Loader::load4(row_logits, i);
                    k0 = prob_to_key(scaled_exp_prob(v.x, inv_temp, row_max, inv_sum_exp));
                    k1 = prob_to_key(scaled_exp_prob(v.y, inv_temp, row_max, inv_sum_exp));
                    k2 = prob_to_key(scaled_exp_prob(v.z, inv_temp, row_max, inv_sum_exp));
                    k3 = prob_to_key(scaled_exp_prob(v.w, inv_temp, row_max, inv_sum_exp));
                    m0 = (k0 >= 0x00800000u) && (min(k0 >> 19, 2047u) == tb1);
                    m1 = (k1 >= 0x00800000u) && (min(k1 >> 19, 2047u) == tb1);
                    m2 = (k2 >= 0x00800000u) && (min(k2 >> 19, 2047u) == tb1);
                    m3 = (k3 >= 0x00800000u) && (min(k3 >> 19, 2047u) == tb1);
                    if (m0) { t_min_k = min(t_min_k, k0); t_max_k = max(t_max_k, k0); }
                    if (m1) { t_min_k = min(t_min_k, k1); t_max_k = max(t_max_k, k1); }
                    if (m2) { t_min_k = min(t_min_k, k2); t_max_k = max(t_max_k, k2); }
                    if (m3) { t_min_k = min(t_min_k, k3); t_max_k = max(t_max_k, k3); }
                }
                uint32_t s0 = (k0 >> 9) & 0x3FFu, s1 = (k1 >> 9) & 0x3FFu;
                uint32_t s2 = (k2 >> 9) & 0x3FFu, s3 = (k3 >> 9) & 0x3FFu;
                bool all4 = valid && m0 && m1 && m2 && m3 && (s0 == s1) && (s0 == s2) && (s0 == s3);
                uint32_t s_ref = __shfl(s0, 0);
                if (__all(all4 && (s0 == s_ref))) {
                    unsigned long long ss =
                        (unsigned long long)((k0 & 0x7FFFFFu) | 0x800000u) +
                        (unsigned long long)((k1 & 0x7FFFFFu) | 0x800000u) +
                        (unsigned long long)((k2 & 0x7FFFFFu) | 0x800000u) +
                        (unsigned long long)((k3 & 0x7FFFFFu) | 0x800000u);
                    #pragma unroll
                    for (int off = 32; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
                    if (lane == 0) atomicAdd(&smem_a.hist1[s_ref], ss);
                } else if (valid) {
                    if (m0) atomicAdd(&smem_a.hist1[s0], (unsigned long long)((k0 & 0x7FFFFFu) | 0x800000u));
                    if (m1) atomicAdd(&smem_a.hist1[s1], (unsigned long long)((k1 & 0x7FFFFFu) | 0x800000u));
                    if (m2) atomicAdd(&smem_a.hist1[s2], (unsigned long long)((k2 & 0x7FFFFFu) | 0x800000u));
                    if (m3) atomicAdd(&smem_a.hist1[s3], (unsigned long long)((k3 & 0x7FFFFFu) | 0x800000u));
                }
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                uint32_t k = prob_to_key(scaled_exp_prob(Loader::load1(row_logits, i), inv_temp, row_max, inv_sum_exp));
                if (k >= 0x00800000u && min(k >> 19, 2047u) == tb1) {
                    t_min_k = min(t_min_k, k); t_max_k = max(t_max_k, k);
                    atomicAdd(&smem_a.hist1[(k >> 9) & 0x3FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
                }
            }
        }
        __syncthreads();

        uint32_t min_k = block_reduce_min_u32(t_min_k, tid, s_u32_buf);
        uint32_t max_k = block_reduce_max_u32(t_max_k, tid, s_u32_buf);
        if (min_k == max_k) {
            if (tid == 0) {
                s_pivot_key = min_k;
                s_kept_sum = (float)((double)b1_sig * scale + s_suffix_mass);
                s_mode = 0u;
            }
            __syncthreads();
        } else {
            find_winning_bin_u64<1024>(
                smem_a.hist1, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
                &s_b2, &s_rem_target, &s_added_suf_sig, &s_win_sig);
            if (tid == 0) {
                s_kept_sig_in_b1 = s_added_suf_sig;
                if ((s_win_sig >> 23) == 1ULL) {
                    uint32_t e1 = tb1 >> 4;
                    s_pivot_key = (e1 << 23) | ((uint32_t)s_win_sig & 0x7FFFFFu);
                    s_kept_sum = (float)((double)(s_win_sig + s_added_suf_sig) * scale + s_suffix_mass);
                    s_mode = 0u;
                }
            }
            __syncthreads();
            if (s_mode != 0u) {
                if (tid < 512) smem_a.hist1[tid] = 0ULL;
                __syncthreads();
                uint32_t pref19 = (tb1 << 10) | s_b2;
                for (int i = tid; i < V; i += kBlock) {
                    uint32_t k = prob_to_key(scaled_exp_prob(Loader::load1(row_logits, i), inv_temp, row_max, inv_sum_exp));
                    if (k && (k >> 9) == pref19)
                        atomicAdd(&smem_a.hist1[k & 0x1FFu], (unsigned long long)((k & 0x7FFFFFu) | 0x800000u));
                }
                __syncthreads();
                find_winning_bin_u64<512>(
                    smem_a.hist1, s_rem_target, scale, tid, s_wave_u64, s_u32_buf,
                    &s_b3, &s_rem_target, &s_added_suf_sig, &s_win_sig);
                if (tid == 0) {
                    s_pivot_key = (pref19 << 9) | s_b3;
                    unsigned long long kept_b1_sig = s_win_sig + s_added_suf_sig + s_kept_sig_in_b1;
                    s_kept_sum = (float)((double)kept_b1_sig * scale + s_suffix_mass);
                    s_mode = 0u;
                }
                __syncthreads();
            }
        }
    }

    uint32_t pivot_key = s_pivot_key;
    if (s_mode == 3u) {
        double lsum = 0.0;
        for (int i = tid; i < V; i += kBlock) {
            float p = scaled_exp_prob(Loader::load1(row_logits, i), inv_temp, row_max, inv_sum_exp);
            if (p > 0.0f && __float_as_uint(p) >= pivot_key) lsum += (double)p;
        }
        float ks_fb = (float)block_reduce_sum_f64(lsum, tid, s_wave_f64);
        if (tid == 0) s_kept_sum = ks_fb;
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Write Pass: compute p from MALL-hot logits, mask & renormalize in ONE write!
    // -------------------------------------------------------------------------
    float ks = s_kept_sum;
    float pivot_p = __uint_as_float(pivot_key);
    float raw_logit_cut = (pivot_p > 0.0f && total_exp > 0.0 && row_max > -INFINITY)
        ? (float)((double)row_max + (double)temp * (log((double)pivot_p * total_exp) - 1e-2))
        : -INFINITY;

    if (vec4_in && vec4_out) {
        for (int i = tid; i < n4; i += kBlock) {
            float4 v = Loader::load4(row_logits, i);
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (v.x > -INFINITY && v.x >= raw_logit_cut) { float p = scaled_exp_prob(v.x, inv_temp, row_max, inv_sum_exp); if (p > 0.0f && __float_as_uint(p) >= pivot_key) o.x = p / ks; }
            if (v.y > -INFINITY && v.y >= raw_logit_cut) { float p = scaled_exp_prob(v.y, inv_temp, row_max, inv_sum_exp); if (p > 0.0f && __float_as_uint(p) >= pivot_key) o.y = p / ks; }
            if (v.z > -INFINITY && v.z >= raw_logit_cut) { float p = scaled_exp_prob(v.z, inv_temp, row_max, inv_sum_exp); if (p > 0.0f && __float_as_uint(p) >= pivot_key) o.z = p / ks; }
            if (v.w > -INFINITY && v.w >= raw_logit_cut) { float p = scaled_exp_prob(v.w, inv_temp, row_max, inv_sum_exp); if (p > 0.0f && __float_as_uint(p) >= pivot_key) o.w = p / ks; }
            row_out4[i] = o;
        }
    } else {
        for (int i = tid; i < V; i += kBlock) {
            float x = Loader::load1(row_logits, i);
            float out_v = 0.0f;
            if (x > -INFINITY && x >= raw_logit_cut) {
                float p = scaled_exp_prob(x, inv_temp, row_max, inv_sum_exp);
                if (p > 0.0f && __float_as_uint(p) >= pivot_key) out_v = p / ks;
            }
            row_out[i] = out_v;
        }
    }
}

extern "C" __global__ __launch_bounds__(kBlock) void softmax_temp_top_p_renorm_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    float* __restrict__ out,
    int64_t logits_row_stride,
    int M,
    int V,
    int rows_per_request) {
    softmax_temp_top_p_renorm_impl<F32Tag>(
        logits, temperatures, top_ps, out, logits_row_stride, M, V, rows_per_request);
}

extern "C" __global__ __launch_bounds__(kBlock) void softmax_temp_top_p_renorm_bf16_kernel(
    const uint16_t* __restrict__ logits,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    float* __restrict__ out,
    int64_t logits_row_stride,
    int M,
    int V,
    int rows_per_request) {
    softmax_temp_top_p_renorm_impl<BF16Tag>(
        logits, temperatures, top_ps, out, logits_row_stride, M, V, rows_per_request);
}

extern "C" __global__ __launch_bounds__(kBlock) void softmax_temp_top_p_renorm_f16_kernel(
    const __half* __restrict__ logits,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    float* __restrict__ out,
    int64_t logits_row_stride,
    int M,
    int V,
    int rows_per_request) {
    softmax_temp_top_p_renorm_impl<F16Tag>(
        logits, temperatures, top_ps, out, logits_row_stride, M, V, rows_per_request);
}
