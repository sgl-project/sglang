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

constant uint SIMD_SIZE      = 32u;
constant uint ELEMS_PER_LANE = HEAD_DIM / SIMD_SIZE;
constant uint GQA_FACTOR     = NUM_QO_HEADS / NUM_KV_HEADS;

constant constexpr uint MAX_Q_PER_SG = 4u;
constant constexpr uint MAX_ELEMS    = 8u;
constant constexpr uint MAX_NUM_SG   = 8u;

// Seam for R3.5 quantized KV pools: loading one lane's slice of (slot, kv_head)
// lives in this helper so 8-bit/4-bit dequantization can plug in cleanly.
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
template <typename T>
inline void paged_decode_attn_1pass_impl(
    const device T*       q_in,
    const device T*       k_pool,
    const device T*       v_pool,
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
        load_pool_slot_lane(k_pool, slot, kv_head, lane, k_reg);
        load_pool_slot_lane(v_pool, slot, kv_head, lane, v_reg);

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
template <typename T>
inline void paged_decode_attn_2pass_part1_impl(
    const device T*       q_in,
    const device T*       k_pool,
    const device T*       v_pool,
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
        load_pool_slot_lane(k_pool, slot, kv_head, lane, k_reg);
        load_pool_slot_lane(v_pool, slot, kv_head, lane, v_reg);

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
            q_in, k_pool, v_pool, out, page_table, seq_lens, max_table_len, scale,   \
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
            q_in, k_pool, v_pool, partials, maxs, sums, page_table, seq_lens,        \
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
