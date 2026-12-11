// SGLang Apple Silicon Metal kernels: Paged Decode Attention over MlxAttentionKVPool.
//
// Pool layout: [pool_size, num_kv_heads, head_dim] (row-contiguous).
// Query layout: [batch_size, num_qo_heads, head_dim] (row-contiguous).

#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

constant uint HEAD_DIM     [[function_constant(0)]];
constant uint NUM_QO_HEADS [[function_constant(1)]];
constant uint NUM_KV_HEADS [[function_constant(2)]];
constant uint Q_PER_SG     [[function_constant(3)]];
constant uint NUM_SG       [[function_constant(4)]];
constant bool HAS_SINKS    [[function_constant(5)]];

constant uint SIMD_SIZE        = 32u;
constant uint ELEMS_PER_LANE   = HEAD_DIM / SIMD_SIZE;
constant uint GQA_FACTOR       = NUM_QO_HEADS / NUM_KV_HEADS;
constant uint QUANT_GROUP_SIZE = 64u;

constant constexpr uint MAX_Q_PER_SG = 4u;
constant constexpr uint MAX_ELEMS    = 8u;
constant constexpr uint MAX_NUM_SG   = 8u;

// Seam for R3.5 quantized KV pools: loading one lane's slice of (slot, kv_head)
// lives in these helpers so float and 8-bit/4-bit dequantized reads share the
// exact same 1-pass and 2-pass attention loops.
template <typename T>
inline void load_pool_slot_lane(
    const device T* pool,
    int32_t         slot,
    uint            kv_head,
    uint            lane,
    thread float*   dst
) {
    const size_t base =
        (size_t(slot) * size_t(NUM_KV_HEADS) + size_t(kv_head)) * size_t(HEAD_DIM) +
        size_t(lane) * size_t(ELEMS_PER_LANE);
    const device T* ptr = pool + base;
    for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
        dst[i] = float(ptr[i]);
    }
}

template <typename T, uint BITS>
inline void load_pool_slot_lane_quant(
    const device uint32_t* pool_q,
    const device T*        scales,
    const device T*        biases,
    int32_t                slot,
    uint                   kv_head,
    uint                   lane,
    thread float*          dst
) {
    constexpr uint EL_PER_INT = 32u / BITS;
    constexpr uint MASK       = (1u << BITS) - 1u;
    const uint packed_dim     = HEAD_DIM / EL_PER_INT;
    const uint num_groups     = HEAD_DIM / QUANT_GROUP_SIZE;
    const uint dim_start      = lane * ELEMS_PER_LANE;
    const uint group_idx      = dim_start / QUANT_GROUP_SIZE;

    const size_t slot_head = size_t(slot) * size_t(NUM_KV_HEADS) + size_t(kv_head);
    const size_t meta_idx  = slot_head * size_t(num_groups) + size_t(group_idx);
    const float  sc        = float(scales[meta_idx]);
    const float  bi        = float(biases[meta_idx]);

    const device uint32_t* q_ptr = pool_q + slot_head * size_t(packed_dim);
    const uint elem_offset       = dim_start % EL_PER_INT;
    const uint word_base         = dim_start / EL_PER_INT;
    if (ELEMS_PER_LANE <= EL_PER_INT) {
        const uint32_t word   = q_ptr[word_base];
        const uint     shift0 = BITS * elem_offset;
        for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
            const uint q_val = (word >> (shift0 + BITS * i)) & MASK;
            dst[i] = float(q_val) * sc + bi;
        }
    } else {
        // Reached only for BITS == 8, HEAD_DIM == 256 (ELEMS_PER_LANE == 8, EL_PER_INT == 4).
        const uint32_t w0 = q_ptr[word_base];
        const uint32_t w1 = q_ptr[word_base + 1u];
        for (uint i = 0; i < EL_PER_INT; ++i) {
            dst[i]              = float((w0 >> (BITS * i)) & MASK) * sc + bi;
            dst[EL_PER_INT + i] = float((w1 >> (BITS * i)) & MASK) * sc + bi;
        }
    }
}

template <typename T>
struct FloatPoolReader {
    const device T* ptr;
    inline void load_slot_lane(
        int32_t slot, uint kv_head, uint lane, thread float* dst
    ) const thread {
        load_pool_slot_lane<T>(ptr, slot, kv_head, lane, dst);
    }
};

template <typename T, uint BITS>
struct QuantPoolReader {
    const device uint32_t* q;
    const device T*        scales;
    const device T*        biases;
    inline void load_slot_lane(
        int32_t slot, uint kv_head, uint lane, thread float* dst
    ) const thread {
        load_pool_slot_lane_quant<T, BITS>(q, scales, biases, slot, kv_head, lane, dst);
    }
};

template <typename T, uint BITS>
inline void quantize_pack_group(
    const device T*  src,
    device uint32_t* dst_q,
    device T*        dst_scales,
    device T*        dst_biases,
    size_t           src_group_base,
    size_t           dst_q_group_base,
    size_t           dst_meta_idx,
    uint             lane
) {
    constexpr float N_BINS = float((1u << BITS) - 1u);

    const float v0 = float(src[src_group_base + size_t(lane) * 2u]);
    const float v1 = float(src[src_group_base + size_t(lane) * 2u + 1u]);

    const float g_min = simd_min(min(v0, v1));
    const float g_max = simd_max(max(v0, v1));

    const T     bias_t    = static_cast<T>(g_min);
    const float bias_f    = float(bias_t);
    const float raw_scale = (g_max == g_min || g_max <= bias_f) ? 0.0f : ((g_max - bias_f) / N_BINS);
    const T     scale_t   = static_cast<T>(raw_scale);
    const float scale_f   = float(scale_t);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    if (lane == 0u) {
        dst_scales[dst_meta_idx] = scale_t;
        dst_biases[dst_meta_idx] = bias_t;
    }

    const uint32_t q0 = uint32_t(clamp(rint((v0 - bias_f) * inv_scale), 0.0f, N_BINS));
    const uint32_t q1 = uint32_t(clamp(rint((v1 - bias_f) * inv_scale), 0.0f, N_BINS));

    if (BITS == 8u) {
        const uint32_t pair = q0 | (q1 << 8u);
        const uint32_t hi   = simd_shuffle_down(pair, 1u);
        if ((lane & 1u) == 0u) {
            dst_q[dst_q_group_base + size_t(lane >> 1u)] = pair | (hi << 16u);
        }
    } else {
        // BITS == 4u: 8 nibbles packed little-endian across 4 consecutive lanes.
        const uint32_t pair = q0 | (q1 << 4u);
        const uint32_t n1   = simd_shuffle_down(pair, 1u);
        const uint32_t n2   = simd_shuffle_down(pair, 2u);
        const uint32_t n3   = simd_shuffle_down(pair, 3u);
        if ((lane & 3u) == 0u) {
            dst_q[dst_q_group_base + size_t(lane >> 2u)] =
                pair | (n1 << 8u) | (n2 << 16u) | (n3 << 24u);
        }
    }
}

template <typename T, uint BITS>
inline void kv_pool_scatter_quant_impl(
    const device T*       k_new,
    const device T*       v_new,
    device uint32_t*      k_pool_q,
    device T*             k_scales,
    device T*             k_biases,
    device uint32_t*      v_pool_q,
    device T*             v_scales,
    device T*             v_biases,
    const device int32_t* write_slots,
    uint3                 tg_pos,
    uint                  lane
) {
    const uint group_idx  = tg_pos.x;
    const uint batch_idx  = tg_pos.y;
    const uint kv_head    = tg_pos.z;
    const uint num_groups = HEAD_DIM / QUANT_GROUP_SIZE;
    if (group_idx >= num_groups || kv_head >= NUM_KV_HEADS) {
        return;
    }

    const int32_t slot = write_slots[batch_idx];
    if (slot < 0) {
        return;
    }

    constexpr uint EL_PER_INT    = 32u / BITS;
    constexpr uint WORDS_PER_GRP = QUANT_GROUP_SIZE / EL_PER_INT;
    const uint     packed_dim    = HEAD_DIM / EL_PER_INT;

    const size_t src_group_base =
        (size_t(batch_idx) * size_t(NUM_KV_HEADS) + size_t(kv_head)) * size_t(HEAD_DIM) +
        size_t(group_idx) * size_t(QUANT_GROUP_SIZE);
    const size_t dst_head_idx = size_t(slot) * size_t(NUM_KV_HEADS) + size_t(kv_head);
    const size_t dst_q_group_base =
        dst_head_idx * size_t(packed_dim) + size_t(group_idx) * size_t(WORDS_PER_GRP);
    const size_t dst_meta_idx =
        dst_head_idx * size_t(num_groups) + size_t(group_idx);

    quantize_pack_group<T, BITS>(
        k_new, k_pool_q, k_scales, k_biases, src_group_base, dst_q_group_base, dst_meta_idx, lane);
    quantize_pack_group<T, BITS>(
        v_new, v_pool_q, v_scales, v_biases, src_group_base, dst_q_group_base, dst_meta_idx, lane);
}

// ----------------------------------------------------------------------
// Kernel 0: Scatter current-step K and V into MlxAttentionKVPool slots
//   grid: (HEAD_DIM, B, NUM_KV_HEADS)
//   write_slots[b] < 0 skips the write for that request.
// ----------------------------------------------------------------------
template <typename T>
inline void kv_pool_scatter_impl(
    const device T*       k_new,
    const device T*       v_new,
    device T*             k_pool,
    device T*             v_pool,
    const device int32_t* write_slots,
    uint3                 pos
) {
    const uint dim_idx   = pos.x;
    const uint batch_idx = pos.y;
    const uint kv_head   = pos.z;
    if (dim_idx >= HEAD_DIM || kv_head >= NUM_KV_HEADS) {
        return;
    }

    const int32_t slot = write_slots[batch_idx];
    if (slot < 0) {
        return;
    }

    const size_t src =
        (size_t(batch_idx) * size_t(NUM_KV_HEADS) + size_t(kv_head)) * size_t(HEAD_DIM) +
        size_t(dim_idx);
    const size_t dst =
        (size_t(slot) * size_t(NUM_KV_HEADS) + size_t(kv_head)) * size_t(HEAD_DIM) +
        size_t(dim_idx);
    k_pool[dst] = k_new[src];
    v_pool[dst] = v_new[src];
}

// ----------------------------------------------------------------------
// Kernel 1: Single-pass paged decode attention (short/medium contexts)
//   Threadgroup: (32, NUM_SG, 1)
//   Grid (threadgroups): (NUM_QO_HEADS / Q_PER_SG, B, 1)
// ----------------------------------------------------------------------
template <typename T, typename PoolReader>
inline void paged_decode_attn_1pass_impl(
    const device T*       q_in,
    PoolReader            k_pool,
    PoolReader            v_pool,
    device T*             out,
    const device int32_t* page_table,
    const device int32_t* seq_lens,
    int32_t               max_table_len,
    float                 scale,
    const device float*   sinks,
    threadgroup float*    tg_o,
    threadgroup float*    tg_max,
    threadgroup float*    tg_sum,
    uint3                 tg_pos,
    uint                  sg_id,
    uint                  lane
) {
    const uint q_head_base = tg_pos.x * Q_PER_SG;
    const uint kv_head     = q_head_base / GQA_FACTOR;
    const uint b           = tg_pos.y;

    const int raw_seq_len = seq_lens[b];
    const int seq_len     = (raw_seq_len <= 0) ? 0 : min(raw_seq_len, max_table_len);

    float q_reg[MAX_Q_PER_SG][MAX_ELEMS];
    float o_acc[MAX_Q_PER_SG][MAX_ELEMS];
    float max_score[MAX_Q_PER_SG];
    float sum_exp[MAX_Q_PER_SG];

    for (uint q = 0; q < Q_PER_SG; ++q) {
        const size_t q_base =
            (size_t(b) * size_t(NUM_QO_HEADS) + size_t(q_head_base + q)) * size_t(HEAD_DIM) +
            size_t(lane) * size_t(ELEMS_PER_LANE);
        const device T* qp = q_in + q_base;
        for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
            q_reg[q][i] = float(qp[i]) * scale;
            o_acc[q][i] = 0.0f;
        }
        max_score[q] = -FLT_MAX;
        sum_exp[q]   = 0.0f;
    }

    if (HAS_SINKS && sg_id == 0) {
        for (uint q = 0; q < Q_PER_SG; ++q) {
            max_score[q] = sinks[q_head_base + q];
            sum_exp[q]   = 1.0f;
        }
    }

    const device int32_t* row_ptr = page_table + size_t(b) * size_t(max_table_len);

    for (int t = int(sg_id); t < seq_len; t += int(NUM_SG)) {
        const int32_t slot = row_ptr[t];
        if (slot < 0) {
            continue;
        }

        float k_reg[MAX_ELEMS];
        float v_reg[MAX_ELEMS];
        k_pool.load_slot_lane(slot, kv_head, lane, k_reg);
        v_pool.load_slot_lane(slot, kv_head, lane, v_reg);

        for (uint q = 0; q < Q_PER_SG; ++q) {
            float score = 0.0f;
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                score += q_reg[q][i] * k_reg[i];
            }
            score = simd_sum(score);

            const float new_max   = max(max_score[q], score);
            const float factor    = (sum_exp[q] > 0.0f) ? metal::fast::exp(max_score[q] - new_max) : 0.0f;
            const float exp_score = metal::fast::exp(score - new_max);
            max_score[q]          = new_max;
            sum_exp[q]            = sum_exp[q] * factor + exp_score;
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                o_acc[q][i] = o_acc[q][i] * factor + exp_score * v_reg[i];
            }
        }
    }

    if (lane == 0) {
        for (uint q = 0; q < Q_PER_SG; ++q) {
            tg_max[sg_id * MAX_Q_PER_SG + q] = max_score[q];
            tg_sum[sg_id * MAX_Q_PER_SG + q] = sum_exp[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0; q < Q_PER_SG; ++q) {
        if (q > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const size_t tg_idx = size_t(sg_id) * size_t(HEAD_DIM) + size_t(lane) * size_t(ELEMS_PER_LANE);
        for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
            tg_o[tg_idx + i] = o_acc[q][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0) {
            float global_max = -FLT_MAX;
            for (uint s = 0; s < NUM_SG; ++s) {
                if (tg_sum[s * MAX_Q_PER_SG + q] > 0.0f) {
                    global_max = max(global_max, tg_max[s * MAX_Q_PER_SG + q]);
                }
            }

            float total_sum = 0.0f;
            float out_val[MAX_ELEMS];
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                out_val[i] = 0.0f;
            }
            for (uint s = 0; s < NUM_SG; ++s) {
                const float s_sum = tg_sum[s * MAX_Q_PER_SG + q];
                if (s_sum > 0.0f) {
                    const float factor = metal::fast::exp(tg_max[s * MAX_Q_PER_SG + q] - global_max);
                    total_sum += s_sum * factor;
                    const size_t src_tg =
                        size_t(s) * size_t(HEAD_DIM) + size_t(lane) * size_t(ELEMS_PER_LANE);
                    for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                        out_val[i] += tg_o[src_tg + i] * factor;
                    }
                }
            }

            const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
            const size_t o_base =
                (size_t(b) * size_t(NUM_QO_HEADS) + size_t(q_head_base + q)) * size_t(HEAD_DIM) +
                size_t(lane) * size_t(ELEMS_PER_LANE);
            device T* op = out + o_base;
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                op[i] = static_cast<T>(out_val[i] * inv_sum);
            }
        }
    }
}

// ----------------------------------------------------------------------
// Kernel 2a: Two-pass Split-KV Pass 1 (partial attention per partition)
//   Threadgroup: (32, NUM_SG, 1)
//   Grid (threadgroups): (NUM_QO_HEADS / Q_PER_SG, B, num_partitions)
// ----------------------------------------------------------------------
template <typename T, typename PoolReader>
inline void paged_decode_attn_2pass_part1_impl(
    const device T*       q_in,
    PoolReader            k_pool,
    PoolReader            v_pool,
    device float*         partials,
    device float*         maxs,
    device float*         sums,
    const device int32_t* page_table,
    const device int32_t* seq_lens,
    int32_t               max_table_len,
    float                 scale,
    uint32_t              part_size,
    uint32_t              num_partitions,
    const device float*   sinks,
    threadgroup float*    tg_o,
    threadgroup float*    tg_max,
    threadgroup float*    tg_sum,
    uint3                 tg_pos,
    uint                  sg_id,
    uint                  lane
) {
    const uint q_head_base = tg_pos.x * Q_PER_SG;
    const uint kv_head     = q_head_base / GQA_FACTOR;
    const uint b           = tg_pos.y;
    const uint part_idx    = tg_pos.z;

    const int raw_seq_len = seq_lens[b];
    const int seq_len     = (raw_seq_len <= 0) ? 0 : min(raw_seq_len, max_table_len);
    const int part_start  = int(part_idx * part_size);
    const int part_end    = min(seq_len, part_start + int(part_size));

    if (part_start >= part_end) {
        const bool emit_sink = HAS_SINKS && (part_idx == 0);
        if (sg_id == 0) {
            for (uint q = 0; q < Q_PER_SG; ++q) {
                const uint q_head = q_head_base + q;
                const size_t stat_idx =
                    (size_t(b) * size_t(NUM_QO_HEADS) + size_t(q_head)) * size_t(num_partitions) +
                    size_t(part_idx);
                if (lane == 0) {
                    maxs[stat_idx] = emit_sink ? sinks[q_head] : -FLT_MAX;
                    sums[stat_idx] = emit_sink ? 1.0f : 0.0f;
                }
                device float* p_out =
                    partials + stat_idx * size_t(HEAD_DIM) + size_t(lane) * size_t(ELEMS_PER_LANE);
                for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                    p_out[i] = 0.0f;
                }
            }
        }
        return;
    }

    float q_reg[MAX_Q_PER_SG][MAX_ELEMS];
    float o_acc[MAX_Q_PER_SG][MAX_ELEMS];
    float max_score[MAX_Q_PER_SG];
    float sum_exp[MAX_Q_PER_SG];

    for (uint q = 0; q < Q_PER_SG; ++q) {
        const size_t q_base =
            (size_t(b) * size_t(NUM_QO_HEADS) + size_t(q_head_base + q)) * size_t(HEAD_DIM) +
            size_t(lane) * size_t(ELEMS_PER_LANE);
        const device T* qp = q_in + q_base;
        for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
            q_reg[q][i] = float(qp[i]) * scale;
            o_acc[q][i] = 0.0f;
        }
        max_score[q] = -FLT_MAX;
        sum_exp[q]   = 0.0f;
    }

    if (HAS_SINKS && part_idx == 0 && sg_id == 0) {
        for (uint q = 0; q < Q_PER_SG; ++q) {
            max_score[q] = sinks[q_head_base + q];
            sum_exp[q]   = 1.0f;
        }
    }

    const device int32_t* row_ptr = page_table + size_t(b) * size_t(max_table_len);

    for (int t = part_start + int(sg_id); t < part_end; t += int(NUM_SG)) {
        const int32_t slot = row_ptr[t];
        if (slot < 0) {
            continue;
        }

        float k_reg[MAX_ELEMS];
        float v_reg[MAX_ELEMS];
        k_pool.load_slot_lane(slot, kv_head, lane, k_reg);
        v_pool.load_slot_lane(slot, kv_head, lane, v_reg);

        for (uint q = 0; q < Q_PER_SG; ++q) {
            float score = 0.0f;
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                score += q_reg[q][i] * k_reg[i];
            }
            score = simd_sum(score);

            const float new_max   = max(max_score[q], score);
            const float factor    = (sum_exp[q] > 0.0f) ? metal::fast::exp(max_score[q] - new_max) : 0.0f;
            const float exp_score = metal::fast::exp(score - new_max);
            max_score[q]          = new_max;
            sum_exp[q]            = sum_exp[q] * factor + exp_score;
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                o_acc[q][i] = o_acc[q][i] * factor + exp_score * v_reg[i];
            }
        }
    }

    if (lane == 0) {
        for (uint q = 0; q < Q_PER_SG; ++q) {
            tg_max[sg_id * MAX_Q_PER_SG + q] = max_score[q];
            tg_sum[sg_id * MAX_Q_PER_SG + q] = sum_exp[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0; q < Q_PER_SG; ++q) {
        if (q > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const size_t tg_idx = size_t(sg_id) * size_t(HEAD_DIM) + size_t(lane) * size_t(ELEMS_PER_LANE);
        for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
            tg_o[tg_idx + i] = o_acc[q][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0) {
            float global_max = -FLT_MAX;
            for (uint s = 0; s < NUM_SG; ++s) {
                if (tg_sum[s * MAX_Q_PER_SG + q] > 0.0f) {
                    global_max = max(global_max, tg_max[s * MAX_Q_PER_SG + q]);
                }
            }

            float total_sum = 0.0f;
            float out_val[MAX_ELEMS];
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                out_val[i] = 0.0f;
            }
            for (uint s = 0; s < NUM_SG; ++s) {
                const float s_sum = tg_sum[s * MAX_Q_PER_SG + q];
                if (s_sum > 0.0f) {
                    const float factor = metal::fast::exp(tg_max[s * MAX_Q_PER_SG + q] - global_max);
                    total_sum += s_sum * factor;
                    const size_t src_tg =
                        size_t(s) * size_t(HEAD_DIM) + size_t(lane) * size_t(ELEMS_PER_LANE);
                    for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                        out_val[i] += tg_o[src_tg + i] * factor;
                    }
                }
            }

            const size_t stat_idx =
                (size_t(b) * size_t(NUM_QO_HEADS) + size_t(q_head_base + q)) * size_t(num_partitions) +
                size_t(part_idx);
            if (lane == 0) {
                maxs[stat_idx] = global_max;
                sums[stat_idx] = total_sum;
            }
            device float* p_out =
                partials + stat_idx * size_t(HEAD_DIM) + size_t(lane) * size_t(ELEMS_PER_LANE);
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                p_out[i] = out_val[i];
            }
        }
    }
}

// ----------------------------------------------------------------------
// Kernel 2b: Two-pass Split-KV Pass 2 (cross-partition reduction, <= 32 parts)
//   Threadgroup: (32, 1, 1)
//   Grid (threadgroups): (NUM_QO_HEADS, B, 1)
// ----------------------------------------------------------------------
template <typename T>
inline void paged_decode_attn_2pass_reduce_impl(
    const device float* partials,
    const device float* maxs,
    const device float* sums,
    device T*           out,
    uint32_t            num_partitions,
    uint3               tg_pos,
    uint                lane
) {
    const uint q_head = tg_pos.x;
    const uint b      = tg_pos.y;

    const size_t stat_base =
        (size_t(b) * size_t(NUM_QO_HEADS) + size_t(q_head)) * size_t(num_partitions);

    const float local_sum_p = (lane < num_partitions) ? sums[stat_base + lane] : 0.0f;
    const float local_max   = (local_sum_p > 0.0f) ? maxs[stat_base + lane] : -FLT_MAX;
    const float global_max  = simd_max(local_max);

    const float local_factor =
        (local_sum_p > 0.0f) ? metal::fast::exp(local_max - global_max) : 0.0f;
    const float total_sum = simd_sum(local_sum_p * local_factor);

    float out_val[MAX_ELEMS];
    for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
        out_val[i] = 0.0f;
    }

    for (uint p = 0; p < num_partitions; ++p) {
        const float p_factor = simd_shuffle(local_factor, ushort(p));
        if (p_factor > 0.0f) {
            const device float* part_ptr =
                partials +
                (stat_base + size_t(p)) * size_t(HEAD_DIM) +
                size_t(lane) * size_t(ELEMS_PER_LANE);
            for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
                out_val[i] += part_ptr[i] * p_factor;
            }
        }
    }

    const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    device T* op =
        out +
        (size_t(b) * size_t(NUM_QO_HEADS) + size_t(q_head)) * size_t(HEAD_DIM) +
        size_t(lane) * size_t(ELEMS_PER_LANE);
    for (uint i = 0; i < ELEMS_PER_LANE; ++i) {
        op[i] = static_cast<T>(out_val[i] * inv_sum);
    }
}

// ----------------------------------------------------------------------
// dtype-specialized entry points
// ----------------------------------------------------------------------
#define INSTANTIATE_PAGED_ATTN(NAME, T)                                              \
    [[host_name("kv_pool_scatter_" #NAME)]] [[kernel]] void kv_pool_scatter_##NAME(  \
        const device T*       k_new       [[buffer(0)]],                             \
        const device T*       v_new       [[buffer(1)]],                             \
        device T*             k_pool      [[buffer(2)]],                             \
        device T*             v_pool      [[buffer(3)]],                             \
        const device int32_t* write_slots [[buffer(4)]],                             \
        uint3                 pos         [[thread_position_in_grid]]                \
    ) {                                                                              \
        kv_pool_scatter_impl<T>(k_new, v_new, k_pool, v_pool, write_slots, pos);     \
    }                                                                                \
    [[host_name("paged_decode_attn_1pass_" #NAME)]] [[kernel]] void                  \
    paged_decode_attn_1pass_##NAME(                                                  \
        const device T*       q_in          [[buffer(0)]],                           \
        const device T*       k_pool        [[buffer(1)]],                           \
        const device T*       v_pool        [[buffer(2)]],                           \
        device T*             out           [[buffer(3)]],                           \
        const device int32_t* page_table    [[buffer(4)]],                           \
        const device int32_t* seq_lens      [[buffer(5)]],                           \
        constant int32_t&     max_table_len [[buffer(6)]],                           \
        constant float&       scale         [[buffer(7)]],                           \
        const device float*   sinks         [[buffer(8), function_constant(HAS_SINKS)]], \
        threadgroup float*    tg_o          [[threadgroup(0)]],                      \
        uint3                 tg_pos        [[threadgroup_position_in_grid]],        \
        uint                  sg_id         [[simdgroup_index_in_threadgroup]],      \
        uint                  lane          [[thread_index_in_simdgroup]]            \
    ) {                                                                              \
        threadgroup float tg_max[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        threadgroup float tg_sum[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        paged_decode_attn_1pass_impl<T>(                                             \
            q_in, FloatPoolReader<T>{k_pool}, FloatPoolReader<T>{v_pool}, out,         \
            page_table, seq_lens, max_table_len, scale,                              \
            sinks, tg_o, tg_max, tg_sum, tg_pos, sg_id, lane);                       \
    }                                                                                \
    [[host_name("paged_decode_attn_2pass_part1_" #NAME)]] [[kernel]] void            \
    paged_decode_attn_2pass_part1_##NAME(                                            \
        const device T*       q_in           [[buffer(0)]],                          \
        const device T*       k_pool         [[buffer(1)]],                          \
        const device T*       v_pool         [[buffer(2)]],                          \
        device float*         partials       [[buffer(3)]],                          \
        device float*         maxs           [[buffer(4)]],                          \
        device float*         sums           [[buffer(5)]],                          \
        const device int32_t* page_table     [[buffer(6)]],                          \
        const device int32_t* seq_lens       [[buffer(7)]],                          \
        constant int32_t&     max_table_len  [[buffer(8)]],                          \
        constant float&       scale          [[buffer(9)]],                          \
        constant uint32_t&    part_size      [[buffer(10)]],                         \
        constant uint32_t&    num_partitions [[buffer(11)]],                         \
        const device float*   sinks          [[buffer(12), function_constant(HAS_SINKS)]], \
        threadgroup float*    tg_o           [[threadgroup(0)]],                     \
        uint3                 tg_pos         [[threadgroup_position_in_grid]],       \
        uint                  sg_id          [[simdgroup_index_in_threadgroup]],     \
        uint                  lane           [[thread_index_in_simdgroup]]           \
    ) {                                                                              \
        threadgroup float tg_max[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        threadgroup float tg_sum[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        paged_decode_attn_2pass_part1_impl<T>(                                       \
            q_in, FloatPoolReader<T>{k_pool}, FloatPoolReader<T>{v_pool}, partials,    \
            maxs, sums, page_table, seq_lens,                                        \
            max_table_len, scale, part_size, num_partitions, sinks, tg_o, tg_max,    \
            tg_sum, tg_pos, sg_id, lane);                                            \
    }                                                                                \
    [[host_name("paged_decode_attn_2pass_reduce_" #NAME)]] [[kernel]] void           \
    paged_decode_attn_2pass_reduce_##NAME(                                           \
        const device float* partials       [[buffer(0)]],                            \
        const device float* maxs           [[buffer(1)]],                            \
        const device float* sums           [[buffer(2)]],                            \
        device T*           out            [[buffer(3)]],                            \
        constant uint32_t&  num_partitions [[buffer(4)]],                            \
        uint3               tg_pos         [[threadgroup_position_in_grid]],         \
        uint                lane           [[thread_index_in_simdgroup]]             \
    ) {                                                                              \
        paged_decode_attn_2pass_reduce_impl<T>(                                      \
            partials, maxs, sums, out, num_partitions, tg_pos, lane);                \
    }

INSTANTIATE_PAGED_ATTN(f16,  half)
INSTANTIATE_PAGED_ATTN(bf16, bfloat)
INSTANTIATE_PAGED_ATTN(f32,  float)

#define INSTANTIATE_PAGED_ATTN_QUANT(QNAME, BITS, NAME, T)                           \
    [[host_name("kv_pool_scatter_quant_" #QNAME "_" #NAME)]] [[kernel]] void         \
    kv_pool_scatter_quant_##QNAME##_##NAME(                                          \
        const device T*       k_new       [[buffer(0)]],                             \
        const device T*       v_new       [[buffer(1)]],                             \
        device uint32_t*      k_pool_q    [[buffer(2)]],                             \
        device T*             k_scales    [[buffer(3)]],                             \
        device T*             k_biases    [[buffer(4)]],                             \
        device uint32_t*      v_pool_q    [[buffer(5)]],                             \
        device T*             v_scales    [[buffer(6)]],                             \
        device T*             v_biases    [[buffer(7)]],                             \
        const device int32_t* write_slots [[buffer(8)]],                             \
        uint3                 tg_pos      [[threadgroup_position_in_grid]],          \
        uint                  lane        [[thread_index_in_simdgroup]]              \
    ) {                                                                              \
        kv_pool_scatter_quant_impl<T, BITS>(                                         \
            k_new, v_new, k_pool_q, k_scales, k_biases,                              \
            v_pool_q, v_scales, v_biases, write_slots, tg_pos, lane);                \
    }                                                                                \
    [[host_name("paged_decode_attn_1pass_quant_" #QNAME "_" #NAME)]] [[kernel]] void \
    paged_decode_attn_1pass_quant_##QNAME##_##NAME(                                  \
        const device T*        q_in          [[buffer(0)]],                          \
        const device uint32_t* k_pool_q      [[buffer(1)]],                          \
        const device T*        k_scales      [[buffer(2)]],                          \
        const device T*        k_biases      [[buffer(3)]],                          \
        const device uint32_t* v_pool_q      [[buffer(4)]],                          \
        const device T*        v_scales      [[buffer(5)]],                          \
        const device T*        v_biases      [[buffer(6)]],                          \
        device T*              out           [[buffer(7)]],                          \
        const device int32_t*  page_table    [[buffer(8)]],                          \
        const device int32_t*  seq_lens      [[buffer(9)]],                          \
        constant int32_t&      max_table_len [[buffer(10)]],                         \
        constant float&        scale         [[buffer(11)]],                         \
        const device float*    sinks         [[buffer(12), function_constant(HAS_SINKS)]], \
        threadgroup float*     tg_o          [[threadgroup(0)]],                     \
        uint3                  tg_pos        [[threadgroup_position_in_grid]],       \
        uint                   sg_id         [[simdgroup_index_in_threadgroup]],     \
        uint                   lane          [[thread_index_in_simdgroup]]           \
    ) {                                                                              \
        threadgroup float tg_max[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        threadgroup float tg_sum[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        paged_decode_attn_1pass_impl<T>(                                             \
            q_in,                                                                    \
            QuantPoolReader<T, BITS>{k_pool_q, k_scales, k_biases},                  \
            QuantPoolReader<T, BITS>{v_pool_q, v_scales, v_biases},                  \
            out, page_table, seq_lens, max_table_len, scale,                         \
            sinks, tg_o, tg_max, tg_sum, tg_pos, sg_id, lane);                       \
    }                                                                                \
    [[host_name("paged_decode_attn_2pass_part1_quant_" #QNAME "_" #NAME)]] [[kernel]] void \
    paged_decode_attn_2pass_part1_quant_##QNAME##_##NAME(                            \
        const device T*        q_in           [[buffer(0)]],                         \
        const device uint32_t* k_pool_q       [[buffer(1)]],                         \
        const device T*        k_scales       [[buffer(2)]],                         \
        const device T*        k_biases       [[buffer(3)]],                         \
        const device uint32_t* v_pool_q       [[buffer(4)]],                         \
        const device T*        v_scales       [[buffer(5)]],                         \
        const device T*        v_biases       [[buffer(6)]],                         \
        device float*          partials       [[buffer(7)]],                         \
        device float*          maxs           [[buffer(8)]],                         \
        device float*          sums           [[buffer(9)]],                         \
        const device int32_t*  page_table     [[buffer(10)]],                        \
        const device int32_t*  seq_lens       [[buffer(11)]],                        \
        constant int32_t&      max_table_len  [[buffer(12)]],                        \
        constant float&        scale          [[buffer(13)]],                        \
        constant uint32_t&     part_size      [[buffer(14)]],                        \
        constant uint32_t&     num_partitions [[buffer(15)]],                        \
        const device float*    sinks          [[buffer(16), function_constant(HAS_SINKS)]], \
        threadgroup float*     tg_o           [[threadgroup(0)]],                    \
        uint3                  tg_pos         [[threadgroup_position_in_grid]],      \
        uint                   sg_id          [[simdgroup_index_in_threadgroup]],    \
        uint                   lane           [[thread_index_in_simdgroup]]          \
    ) {                                                                              \
        threadgroup float tg_max[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        threadgroup float tg_sum[MAX_NUM_SG * MAX_Q_PER_SG];                         \
        paged_decode_attn_2pass_part1_impl<T>(                                       \
            q_in,                                                                    \
            QuantPoolReader<T, BITS>{k_pool_q, k_scales, k_biases},                  \
            QuantPoolReader<T, BITS>{v_pool_q, v_scales, v_biases},                  \
            partials, maxs, sums, page_table, seq_lens,                              \
            max_table_len, scale, part_size, num_partitions, sinks, tg_o, tg_max,    \
            tg_sum, tg_pos, sg_id, lane);                                            \
    }

INSTANTIATE_PAGED_ATTN_QUANT(q8, 8u, f16,  half)
INSTANTIATE_PAGED_ATTN_QUANT(q8, 8u, bf16, bfloat)
INSTANTIATE_PAGED_ATTN_QUANT(q8, 8u, f32,  float)
INSTANTIATE_PAGED_ATTN_QUANT(q4, 4u, f16,  half)
INSTANTIATE_PAGED_ATTN_QUANT(q4, 4u, bf16, bfloat)
INSTANTIATE_PAGED_ATTN_QUANT(q4, 4u, f32,  float)
