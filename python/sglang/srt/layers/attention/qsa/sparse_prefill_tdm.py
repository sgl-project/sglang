"""Chunk-prefill sparse attention with tensor-data-mover gathers (Gluon, gfx1250).

Same contract as ``_sparse_gqa_chunk_prefill`` with ``SLOT_INDICES`` (rows of
the KV pool, -1 = none) and the same numerics at BLOCK_N 32: one program (one
wave) per query row x KV head. The selected K/V rows of a tile are gathered
into a ring of LDS buffers by the TDM, without per-lane addresses, one tile
ahead of the WMMAs. An invalid slot is replaced by an out-of-bounds row, which
the TDM zero-fills without a memory access, and masked to -inf in the scores.
The q, K, V and accumulator tiles take about 460 VGPRs, so the launch asks for
two waves per SIMD; deeper rings or more waves per SIMD run out of LDS or spill.

``FRESH`` is the contract of ``_sparse_gqa_prefill``: the K/V rows are the prompts' own,
not yet written to the pool, and the slots are token positions of the row's prompt.
"""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna5

_BLOCK_N = 32
_NUM_STAGES = 2
_WAVES_PER_EU = 2


@gluon.jit
def _mark_invalid(rows, num_slots):
    """``rows`` with -1 replaced by the out-of-bounds row, and their minimum before."""
    lowest = gl.min(rows, 0)
    if lowest < 0:
        rows = gl.where(rows >= 0, rows, num_slots)
    return rows, lowest


@gluon.jit
def _load_slots(idx_row, cols, topk, PARTIAL: gl.constexpr):
    """``PARTIAL``: the row can end inside its last tile."""
    if PARTIAL:
        return gl.load(idx_row + cols, mask=cols < topk, other=-1)
    return gl.load(idx_row + cols)


# The rows of a batch of fresh prompts and the alignment of its bounds: a build for each
# kind of value would compile while serving.
@gluon.jit(
    do_not_specialize=["num_slots"],
    do_not_specialize_on_alignment=["cu_q", "kv_lens"],
)
def _sparse_prefill_tdm_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    slots_ptr,
    cu_q,
    kv_lens,
    scale,
    topk,
    num_slots,
    sq_m,
    sq_h,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    so_m,
    so_h,
    ss_m,
    NUM_KV_HEADS: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    TILES: gl.constexpr,
    FRESH: gl.constexpr,
):
    qk_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        3, transposed=True, warp_bases=[], instr_shape=[16, 16, 32]
    )
    pv_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        3, transposed=True, warp_bases=[], instr_shape=[16, 16, 32]
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_layout, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_layout, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_layout, 8)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_layout, 8)
    k_smem: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM, 16]], [BLOCK_N, HEAD_DIM], [1, 0]
    )
    v_smem: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM, 16]], [BLOCK_N, HEAD_DIM], [1, 0]
    )
    idx_layout: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([BLOCK_N, 1], [1, 32], [1, 1], [1, 0])
    )
    col_layout: gl.constexpr = gl.SliceLayout(0, qk_layout)

    query_relative = gl.program_id(0)
    batch_group = gl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = gl.load(cu_q + batch)
    q_end = gl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(gl.int64)
    if query < q_end:
        visible = query_relative + 1
        if not FRESH:
            visible += gl.load(kv_lens + batch) - (q_end - q_start)
        row_topk = gl.minimum(topk, visible)
        # int32 whatever the dtype of cu_q / kv_lens: buffer_load offsets
        # derive from the tile index.
        n_tiles = ((row_topk + BLOCK_N - 1) // BLOCK_N).to(gl.int32)

        offs_h = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
        offs_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
        q_mask = (offs_h < GROUP_SIZE)[:, None] & (offs_d < HEAD_DIM)[None, :]
        q = cdna5.buffer_load(
            q_ptr + query * sq_m + group * GROUP_SIZE * sq_h,
            offs_h[:, None] * sq_h + offs_d[None, :],
            mask=q_mask,
            other=0.0,
        )
        q = (q * scale * 1.4426950408).to(q_ptr.dtype.element_ty)

        k_base = k_ptr + group * sk_h
        v_base = v_ptr + group * sv_h
        if FRESH:
            k_base += q_start.to(gl.int64) * sk_n
            v_base += q_start.to(gl.int64) * sv_n
        k_desc = cdna5.tdm.make_tensor_descriptor(
            base=k_base,
            shape=(num_slots, HEAD_DIM),
            strides=(sk_n, 1),
            block_shape=(BLOCK_N, HEAD_DIM),
            layout=k_smem,
        )
        v_desc = cdna5.tdm.make_tensor_descriptor(
            base=v_base,
            shape=(num_slots, HEAD_DIM),
            strides=(sv_n, 1),
            block_shape=(BLOCK_N, HEAD_DIM),
            layout=v_smem,
        )
        k_desc = cdna5.tdm.update_tensor_descriptor(k_desc, add_offsets=[0, 0])
        v_desc = cdna5.tdm.update_tensor_descriptor(v_desc, add_offsets=[0, 0])
        k_buf = gl.allocate_shared_memory(
            k_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_N, HEAD_DIM], k_smem
        )
        v_buf = gl.allocate_shared_memory(
            v_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_N, HEAD_DIM], v_smem
        )

        idx_row = slots_ptr + query * ss_m
        offs_g = gl.arange(0, BLOCK_N, layout=idx_layout)
        # Gathers are issued past the row's last tile too, so that every iteration
        # has the same number of TDM ops in flight for async_wait to count: tiles
        # without a valid slot (no memory read), or the slots' last tile again.
        # lowest: the smallest slot of the tile computed next. One value is kept, for one
        # tile ahead; another ring depth needs one per tile on its way.
        gl.static_assert(NUM_STAGES == 2, "lowest is kept for one tile ahead")
        lowest = 0
        for s in gl.static_range(NUM_STAGES - 1):
            rows = _load_slots(
                idx_row, min(s, TILES - 1) * BLOCK_N + offs_g, topk, FRESH
            )
            rows, lowest = _mark_invalid(rows, num_slots)
            cdna5.tdm.async_gather(k_desc, rows, k_buf.index(s))
            cdna5.tdm.async_gather(v_desc, rows, v_buf.index(s))
        # The slots of a tile are loaded one tile before its gathers need them.
        rows = _load_slots(
            idx_row, min(NUM_STAGES - 1, TILES - 1) * BLOCK_N + offs_g, topk, FRESH
        )

        m_i = gl.full(
            [BLOCK_M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, qk_layout)
        )
        l_i = gl.zeros([BLOCK_M], gl.float32, layout=gl.SliceLayout(1, pv_layout))
        acc = gl.zeros([BLOCK_M, HEAD_DIM], gl.float32, layout=pv_layout)
        offs_c = gl.arange(0, BLOCK_N, layout=col_layout)
        for t in range(0, n_tiles):
            # Refills the buffer of tile t - 1, whose LDS reads this wave has
            # finished.
            buf = (t + NUM_STAGES - 1) % NUM_STAGES
            rows, next_lowest = _mark_invalid(rows, num_slots)
            cdna5.tdm.async_gather(k_desc, rows, k_buf.index(buf))
            cdna5.tdm.async_gather(v_desc, rows, v_buf.index(buf))
            ahead = gl.minimum(t + NUM_STAGES, TILES - 1)
            rows = _load_slots(idx_row, ahead * BLOCK_N + offs_g, topk, FRESH)

            cur = t % NUM_STAGES
            cdna5.tdm.async_wait(2 * (NUM_STAGES - 1))
            k = k_buf.index(cur).permute([1, 0]).load(layout=k_layout).to(q.dtype)
            scores = cdna5.wmma(
                q, k, gl.zeros([BLOCK_M, BLOCK_N], gl.float32, layout=qk_layout)
            )
            if lowest < 0:
                valid = _load_slots(idx_row, t * BLOCK_N + offs_c, topk, FRESH) >= 0
                scores = gl.where(valid[None, :], scores, float("-inf"))
            lowest = next_lowest
            next_max = gl.maximum(m_i, gl.max(scores, 1))
            # Read ahead of the exponentials, which do not wait for it.
            v = v_buf.index(cur).load(layout=v_layout)
            p = gl.exp2(scores - next_max[:, None])
            p_sum = gl.convert_layout(gl.sum(p, 1), gl.SliceLayout(1, pv_layout))
            # Rescaling by exp2(0) changes no bit: skip it while no maximum moves.
            if gl.max(next_max - m_i, 0) > 0.0:
                alpha = gl.exp2(m_i - next_max)
                alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, pv_layout))
                acc = acc * alpha_pv[:, None]
                # Fused, as the Triton kernel's multiply and add are.
                l_i = gl.fma(l_i, alpha_pv, p_sum)
            else:
                l_i = l_i + p_sum
            pb = gl.convert_layout(p.to(q.dtype), p_layout)
            acc = cdna5.wmma(pb, v.to(q.dtype), acc)
            m_i = next_max
        # No TDM write may land in LDS after the program ends.
        cdna5.tdm.async_wait(0)

        # acc / l_i, correctly rounded without the full division: l_i is in [1, topk].
        inverse = gl.fdiv(1.0, l_i)[:, None]
        out = acc * inverse
        out = gl.fma(gl.fma(-out, l_i[:, None], acc), inverse, out)
        offs_ho = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pv_layout))
        offs_do = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, pv_layout))
        o_offs = (
            query * so_m
            + (group * GROUP_SIZE + offs_ho[:, None]) * so_h
            + offs_do[None, :]
        )
        gl.store(
            out_ptr + o_offs,
            out.to(out_ptr.dtype.element_ty),
            mask=(offs_ho < GROUP_SIZE)[:, None],
        )


def sparse_prefill_tdm_supported(
    q, k_cache, v_cache, out, slots, *, fresh: bool = False
) -> bool:
    """The shapes, dtypes and layouts the kernel was built and checked for (the
    caller checks the GPU)."""
    kv_dtype = torch.bfloat16 if fresh else torch.float8_e4m3fn
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    return (
        q.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype == kv_dtype
        and slots.dtype == torch.int32
        and head_dim == 256
        and k_cache.shape[1:] == v_cache.shape[1:] == (num_kv_heads, head_dim)
        and num_q_heads % num_kv_heads == 0
        and num_q_heads // num_kv_heads <= 16
        and k_cache.shape[0] == v_cache.shape[0]
        # int32 TDM row coordinates, row num_slots included (it marks "none").
        and k_cache.shape[0] < 2**31
        and out.shape == q.shape
        and out.dtype == q.dtype
        and slots.shape[0] == total_q
        # Whole tiles of slots are read from the pool's table.
        and (fresh or slots.shape[1] % _BLOCK_N == 0)
        and q.stride(2) == 1
        and k_cache.stride(2) == 1
        and v_cache.stride(2) == 1
        and out.stride(2) == 1
        and slots.stride(1) == 1
    )


def sparse_prefill_tdm(q, k_cache, v_cache, out, slots, cu_q, kv_lens, scale, *, max_q):
    """``out`` = sparse attention of ``q`` over the pool rows ``slots`` (-1 =
    none), entries per ``cu_q`` / ``kv_lens``; see ``sparse_gqa_paged_prefill_triton``.
    ``kv_lens`` None: fresh prompts, see ``sparse_gqa_fwd_interface_triton``."""
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    num_entries = cu_q.shape[0] - 1
    _sparse_prefill_tdm_kernel[(max_q, num_entries * num_kv_heads)](
        q,
        k_cache,
        v_cache,
        out,
        slots,
        cu_q,
        kv_lens,
        scale,
        slots.shape[1],
        k_cache.shape[0],
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        out.stride(0),
        out.stride(1),
        slots.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=_BLOCK_N,
        HEAD_DIM=head_dim,
        NUM_STAGES=_NUM_STAGES,
        TILES=triton.cdiv(slots.shape[1], _BLOCK_N),
        FRESH=kv_lens is None,
        num_warps=1,
        waves_per_eu=_WAVES_PER_EU,
    )
    return out
