"""State recurrence of ``chunk_delta_h`` for gfx1250, in Gluon.

The chunks of a sequence form a serial chain, so the time of one chunk step decides. The
warps of a program split the value columns: a column needs all of the chunk's w and k but
no other column, so nothing is exchanged between warps. w, k, v and g of the next chunks
stream into a ring in LDS through the Tensor Data Mover (TDM), and the states and new
values leave through it as whole tiles instead of partly written cache lines.

Covers bf16 k / w / u with a scalar fp32 gate; same bits as the Triton kernel.
"""

from functools import lru_cache
from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

# Value columns and warps of a program.
BLOCK_V, NUM_WARPS = 32, 2
LOADS_PER_CHUNK, STORES_PER_CHUNK = 4, 2


def supports(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: Optional[torch.Tensor],
    gk: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
) -> bool:
    return (
        k.dtype == w.dtype == u.dtype == torch.bfloat16
        and g is not None
        and g.dtype == torch.float32
        and gk is None
        and initial_state is not None
        and cu_seqlens is not None
        and k.shape[-1] in (32, 64, 128)
        and u.shape[-1] % BLOCK_V == 0
    )


@gluon.jit
def _load_chunk(
    i_t,
    slot,
    NT,
    w_desc,
    k_desc,
    v_desc,
    g_desc,
    w_in,
    k_in,
    v_in,
    g_in,
    BT: ttgl.constexpr,
):
    # Past the last chunk the copies are issued disabled: async_wait counts them.
    row = i_t * BT
    valid = i_t < NT
    cdna5.tdm.async_load(w_desc, [row, 0], w_in.index(slot), pred=valid)
    cdna5.tdm.async_load(k_desc, [row, 0], k_in.index(slot), pred=valid)
    cdna5.tdm.async_load(v_desc, [row, 0], v_in.index(slot), pred=valid)
    cdna5.tdm.async_load(g_desc, [row, 0], g_in.index(slot), pred=valid)


@gluon.jit
def _step(
    b_h,
    rows,
    w_s,
    k_s,
    v_s,
    g_s,
    h_out,
    v_out,
    K: ttgl.constexpr,
    BT: ttgl.constexpr,
    BV: ttgl.constexpr,
    ACC_V: ttgl.constexpr,
    ACC_H: ttgl.constexpr,
):
    """One chunk: keeps the state it starts from, its new values, and returns the next state."""
    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, ACC_V)
    KEYS: ttgl.constexpr = ttgl.SliceLayout(1, ACC_H)
    dt: ttgl.constexpr = w_s.dtype
    b_hs = b_h.to(dt)
    h_out.permute([1, 0]).store(b_hs)
    # Independent of the state: read here, they overlap the first product.
    b_w = w_s.load(layout=ttgl.DotOperandLayout(0, ACC_V, 8))
    b_k = k_s.permute([1, 0]).load(layout=ttgl.DotOperandLayout(0, ACC_H, 8))
    last = min(BT, rows) - 1
    g_last = g_s.gather(ttgl.full([BT], last, ttgl.int32, ROWS), axis=0)
    d = g_last - g_s.load(layout=ROWS)
    gate = ttgl.exp(ttgl.where(d <= 0, d, -float("inf")))
    decay = ttgl.exp(g_s.gather(ttgl.full([K], last, ttgl.int32, KEYS), axis=0))

    b_hs = ttgl.convert_layout(b_hs, ttgl.DotOperandLayout(1, ACC_V, 8))
    b_v = v_s.load(layout=ACC_V).to(ttgl.float32) - cdna5.wmma(
        b_w, b_hs, ttgl.zeros([BT, BV], ttgl.float32, ACC_V)
    )
    v_out.store(b_v.to(dt))

    b_vs = (b_v * gate[:, None]).to(dt)
    b_vs = ttgl.convert_layout(b_vs, ttgl.DotOperandLayout(1, ACC_H, 8))
    b_kv = cdna5.wmma(b_k, b_vs, ttgl.zeros([K, BV], ttgl.float32, ACC_H))
    return b_h * decay[:, None] + b_kv


@gluon.jit
def _state_recurrence_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    stride_track_state,
    H: ttgl.constexpr,
    Hg: ttgl.constexpr,
    K: ttgl.constexpr,
    V: ttgl.constexpr,
    BT: ttgl.constexpr,
    BV: ttgl.constexpr,
    IN: ttgl.constexpr,
    OUT: ttgl.constexpr,
    WAIT: ttgl.constexpr,
    INPLACE_UPDATE: ttgl.constexpr,
    TRACK_STATE: ttgl.constexpr,
):
    # Layouts are built here and not passed in: each launch would hash them again.
    KEY_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [BT, K], [1, 0]
    )
    VALUE_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[BV, 8]], [BT, BV], [1, 0]
    )
    STATE_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [1, BV, K], [2, 1, 0]
    )
    GATE_SMEM: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # Two warps, half of the value columns each.
    ACC_V: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [[0, 1]], [], [16, 16, 32])
    ACC_H: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, False, [[0, 1]], [], [16, 16, 32])
    dt: ttgl.constexpr = k.dtype.element_ty
    i_nh, i_v = ttgl.program_id(0), ttgl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = ttgl.load(cu_seqlens + i_n).to(ttgl.int32)
    T = ttgl.load(cu_seqlens + i_n + 1).to(ttgl.int32) - bos
    # The padded sequences of a captured prefill graph are empty.
    if T <= 0:
        return
    NT = ttgl.cdiv(T, BT)
    # Widen before the products: casting afterwards only widens a wrapped int32.
    bos = bos.to(ttgl.int64)
    boh = ttgl.load(chunk_offsets + i_n).to(ttgl.int64)
    v0 = i_v * BV

    w_desc = cdna5.tdm.make_tensor_descriptor(
        base=w + (bos * H + i_h) * K,
        shape=(T, K),
        strides=(H * K, 1),
        block_shape=(BT, K),
        layout=KEY_SMEM,
    )
    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k + (bos * Hg + i_h // (H // Hg)) * K,
        shape=(T, K),
        strides=(Hg * K, 1),
        block_shape=(BT, K),
        layout=KEY_SMEM,
    )
    v_desc = cdna5.tdm.make_tensor_descriptor(
        base=v + (bos * H + i_h) * V + v0,
        shape=(T, BV),
        strides=(H * V, 1),
        block_shape=(BT, BV),
        layout=VALUE_SMEM,
    )
    g_desc = cdna5.tdm.make_tensor_descriptor(
        base=g + bos * H + i_h,
        shape=(T, 1),
        strides=(H, 1),
        block_shape=(BT, 1),
        layout=GATE_SMEM,
    )
    h_desc = cdna5.tdm.make_tensor_descriptor(
        base=h + ((boh * H + i_h) * V + v0) * K,
        shape=(NT, BV, K),
        strides=(H * V * K, K, 1),
        block_shape=(1, BV, K),
        layout=STATE_SMEM,
    )
    v_new_desc = cdna5.tdm.make_tensor_descriptor(
        base=v_new + (bos * H + i_h) * V + v0,
        shape=(T, BV),
        strides=(H * V, 1),
        block_shape=(BT, BV),
        layout=VALUE_SMEM,
    )
    w_in = ttgl.allocate_shared_memory(dt, [IN, BT, K], KEY_SMEM)
    k_in = ttgl.allocate_shared_memory(dt, [IN, BT, K], KEY_SMEM)
    v_in = ttgl.allocate_shared_memory(dt, [IN, BT, BV], VALUE_SMEM)
    g_in = ttgl.allocate_shared_memory(ttgl.float32, [IN, BT, 1], GATE_SMEM)
    h_out = ttgl.allocate_shared_memory(dt, [OUT, 1, BV, K], STATE_SMEM)
    v_out = ttgl.allocate_shared_memory(dt, [OUT, BT, BV], VALUE_SMEM)
    for i in ttgl.static_range(IN):
        _load_chunk(
            i,
            i,
            NT,
            w_desc,
            k_desc,
            v_desc,
            g_desc,
            w_in,
            k_in,
            v_in,
            g_in,
            BT,
        )

    # The state is [K, BV] in registers, a value column is a row of memory. Stride of the
    # slots as the caller gives it: the pool may be an envelope-strided view.
    o_k = ttgl.arange(0, K, layout=ttgl.SliceLayout(1, ACC_H))
    o_v = v0 + ttgl.arange(0, BV, layout=ttgl.SliceLayout(0, ACC_H))
    o_state = i_h * V * K + o_v[None, :] * K + o_k[:, None]
    index = ttgl.load(initial_state_indices + i_n).to(ttgl.int64)
    p_state = initial_state + index * stride_init_state + o_state
    b_h = ttgl.load(p_state, mask=index >= 0, other=0.0).to(ttgl.float32)
    if TRACK_STATE:
        i_track = ttgl.load(track_chunk_idx + i_n).to(ttgl.int32)
        p_track = track_state + i_n.to(ttgl.int64) * stride_track_state + o_state

    i_in = 0
    i_out = 0
    for i_t in range(NT):
        cdna5.tdm.async_wait(WAIT)
        if TRACK_STATE:
            if i_t == i_track:
                ttgl.store(p_track, b_h)
        h_slot = h_out.index(i_out)
        v_slot = v_out.index(i_out)
        b_h = _step(
            b_h,
            T - i_t * BT,
            w_in.index(i_in),
            k_in.index(i_in),
            v_in.index(i_in),
            g_in.index(i_in).reshape([BT]),
            h_slot.reshape([BV, K]),
            v_slot,
            K,
            BT,
            BV,
            ACC_V,
            ACC_H,
        )
        cdna5.tdm.async_store(h_desc, [i_t, 0, 0], h_slot)
        cdna5.tdm.async_store(v_new_desc, [i_t * BT, 0], v_slot)
        _load_chunk(
            i_t + IN,
            i_in,
            NT,
            w_desc,
            k_desc,
            v_desc,
            g_desc,
            w_in,
            k_in,
            v_in,
            g_in,
            BT,
        )
        i_in = ttgl.where(i_in == IN - 1, 0, i_in + 1)
        i_out = ttgl.where(i_out == OUT - 1, 0, i_out + 1)
    cdna5.tdm.async_wait(0)
    if INPLACE_UPDATE:
        ttgl.store(p_state, b_h.to(initial_state.dtype.element_ty), mask=index >= 0)


@lru_cache
def _num_cus(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _ring_slots(
    *,
    num_chunks: int,
    num_seqs: int,
    num_programs: int,
    num_cus: int,
    padded_tables: bool,
) -> tuple[int, int]:
    """Chunks whose inputs / outputs LDS holds. A program that has a CU for itself loads
    further ahead; sequences of one or two chunks have nothing to load ahead and many
    programs, and with less LDS each more of them share a CU. The counts of padded tables
    say nothing about the batch: they get the ring that fits two or more sequences."""
    if padded_tables:
        return 3, 2
    if num_chunks <= 2 * num_seqs:
        return 2, 1
    return (4, 3) if num_programs <= num_cus else (3, 2)


def _outstanding_copies(*, in_slots: int, out_slots: int) -> int:
    """TDM copies that may still run when a chunk starts. Copies complete in order: those of
    this chunk's inputs, and of the outputs that were in the slots it fills, must be done."""
    behind_inputs = LOADS_PER_CHUNK * (in_slots - 1)
    per_chunk = LOADS_PER_CHUNK + STORES_PER_CHUNK
    return min(behind_inputs, per_chunk * (out_slots - 1) + LOADS_PER_CHUNK)


def launch(
    *,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    track_state: Optional[torch.Tensor],
    track_chunk_idx: Optional[torch.Tensor],
    inplace_update: bool,
    chunk_size: int,
    padded_tables: bool = False,
) -> None:
    """``padded_tables``: cu_seqlens and chunk_offsets are a captured prefill graph's, with
    empty sequences behind the batch's."""
    Hg, K = k.shape[-2:]
    H, V = u.shape[-2:]
    num_seqs = cu_seqlens.shape[0] - 1
    in_slots, out_slots = _ring_slots(
        num_chunks=h.shape[1],
        num_seqs=num_seqs,
        num_programs=num_seqs * H * (V // BLOCK_V),
        num_cus=_num_cus(k.device),
        padded_tables=padded_tables,
    )
    _state_recurrence_kernel[(num_seqs * H, V // BLOCK_V)](
        k,
        u,
        w,
        v_new,
        g,
        h,
        initial_state,
        initial_state_indices,
        initial_state.stride(0),
        cu_seqlens,
        chunk_offsets,
        track_state,
        track_chunk_idx,
        track_state.stride(0) if track_state is not None else 0,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=chunk_size,
        BV=BLOCK_V,
        IN=in_slots,
        OUT=out_slots,
        WAIT=_outstanding_copies(in_slots=in_slots, out_slots=out_slots),
        INPLACE_UPDATE=inplace_update,
        TRACK_STATE=track_state is not None,
        num_warps=NUM_WARPS,
    )
