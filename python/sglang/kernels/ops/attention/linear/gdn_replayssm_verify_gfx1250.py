"""ReplaySSM verify of GDN for gfx1250, in Gluon: ``gdn_replayssm_spec_circular_kernel``,
on request with the causal convolution of q / k / v in front of it.

One wave a (request, value head). Its checkpoint tile streams into LDS through the Tensor
Data Mover while the wave normalizes q / k and inverts the window's 4 x 4 system. The keys,
their low parts and the queries form one 16-row block, so one WMMA chain projects the state
on all of them.

Covers full windows of four tokens, bf16 states of 128 x 128 a head and 16-record rings
with low parts. The committed history, at most 8 records between two folds, is added in
fp32 from the high parts of the ring; the Triton kernel adds it in bf16.

With the convolution, a wave filters the channels of its own heads and stores the verify
window, but leaves the conv state to the commit: the value heads of a key head read the
same channels.
"""

from typing import NamedTuple, Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

from sglang.kernels.ops.mamba.causal_conv1d_gfx1250 import WIDTH as CONV_WIDTH
from sglang.kernels.ops.mamba.causal_conv1d_gfx1250 import (
    filter_token,
    load_columns,
    store_columns,
)

WINDOW = 4
RING = 16
HEAD_DIM = 128


def supports(
    *,
    q: torch.Tensor,
    v: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    d_low_cache: Optional[torch.Tensor],
    k_low_cache: Optional[torch.Tensor],
    beta_cache: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    max_spec_len: int,
    use_qk_l2norm_in_kernel: bool,
) -> bool:
    return (
        # As many tokens as the windows can hold: every window is full.
        max_spec_len == WINDOW
        and q.shape[0] == (query_start_loc.shape[0] - 1) * WINDOW
        and v.shape[1] % q.shape[1] == 0
        and q.dtype == checkpoint_state.dtype == torch.bfloat16
        and checkpoint_state.shape[-2:] == (HEAD_DIM, HEAD_DIM)
        and d_cache.shape[-2] == RING
        and d_cache.dtype == k_cache.dtype == torch.bfloat16
        and d_low_cache is not None
        and k_low_cache is not None
        and beta_cache is None
        and use_qk_l2norm_in_kernel
    )


@gluon.jit
def _column(x, i, axis: ttgl.constexpr):
    """Row or column ``i`` of a matrix whose ``axis`` lies within a thread."""
    idx = ttgl.arange(
        0, x.shape[axis], layout=ttgl.SliceLayout(1 - axis, x.type.layout)
    )
    picked = idx[:, None] == i if axis == 0 else idx[None, :] == i
    return ttgl.sum(ttgl.where(picked, x, 0.0), axis=axis)


@gluon.jit
def _gram(m_buf, rows, S: ttgl.constexpr, SMALL: ttgl.constexpr):
    """k . k^T and k . q^T from the products of the [k high, q, k low] block."""
    hi = m_buf.slice(rows, S)
    lo = m_buf.slice(rows + 2 * S, S)
    k_hi = hi.slice(0, S, dim=1).load(layout=SMALL)
    k_mid = hi.slice(2 * S, S, dim=1).load(layout=SMALL)
    k_mid += lo.slice(0, S, dim=1).load(layout=SMALL)
    k_lo = lo.slice(2 * S, S, dim=1).load(layout=SMALL)
    kq = hi.slice(S, S, dim=1).load(layout=SMALL)
    kq += lo.slice(S, S, dim=1).load(layout=SMALL)
    return k_hi + (k_mid + k_lo), kq


@gluon.jit
def _projections(buf, S: ttgl.constexpr, ROWS: ttgl.constexpr):
    """The products with k (both parts) and with q, token rows first."""
    hw_k = buf.slice(0, S, dim=1).permute([1, 0]).load(layout=ROWS)
    hw_k += buf.slice(2 * S, S, dim=1).permute([1, 0]).load(layout=ROWS)
    return hw_k, buf.slice(S, S, dim=1).permute([1, 0]).load(layout=ROWS)


@gluon.jit
def _project_history(
    records,
    record_decay,
    scores,
    N: ttgl.constexpr,
    S: ttgl.constexpr,
    P: ttgl.constexpr,
    ACC_F32: ttgl.constexpr,
    ROWS: ttgl.constexpr,
):
    """sum over the records of update x decay x (key . k, key . q), in fp32."""
    PLAIN: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    f32: ttgl.constexpr = ttgl.float32
    rows_buf = ttgl.allocate_shared_memory(f32, [P, N], PLAIN)
    rows_buf.store(records.to(f32) * record_decay[:, None])
    acc = cdna5.wmma(
        rows_buf.permute([1, 0]).load(layout=ttgl.DotOperandLayout(0, ACC_F32, 2)),
        scores.slice(0, P).load(layout=ttgl.DotOperandLayout(1, ACC_F32, 2)),
        ttgl.zeros([N, scores.shape[1]], f32, ACC_F32),
    )
    projected = ttgl.allocate_shared_memory(f32, acc.shape, PLAIN)
    projected.store(acc)
    return _projections(projected, S, ROWS)


@gluon.jit
def _load_window(p, stride: ttgl.constexpr):
    return (
        ttgl.load(p),
        ttgl.load(p + stride),
        ttgl.load(p + 2 * stride),
        ttgl.load(p + 3 * stride),
    )


@gluon.jit
def _convolve(
    x,
    states,
    weight,
    stride_x: ttgl.constexpr,
    W: ttgl.constexpr,
    N: ttgl.constexpr,
    CHANNELS: ttgl.constexpr,
    VEC: ttgl.constexpr,
):
    """The four tokens of ``N`` channels after the convolution, and their history. The
    pointers address the first channel."""
    G: ttgl.constexpr = N // 4
    o_g = ttgl.arange(0, G, layout=ttgl.SliceLayout(1, CHANNELS))
    o_c = ttgl.arange(0, 4, layout=ttgl.SliceLayout(0, CHANNELS))
    x = _load_window(x + o_g[:, None] * 4 + o_c[None, :], stride_x)
    history = load_columns(states, W - 1, G, CHANNELS) + x
    b_w = load_columns(weight, W, G, CHANNELS)
    out = ()
    for t in ttgl.static_range(4):
        y = filter_token(history, b_w, t, W, CHANNELS).to(x[0].dtype)
        out += (ttgl.convert_layout(ttgl.reshape(y, [N]), VEC),)
    return out, history


@gluon.jit
def _rnorm(x):
    return 1.0 / ttgl.sqrt(ttgl.sum(x * x, axis=0) + 1e-6)


@gluon.jit
def _replayssm_verify_kernel(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    d_cache,
    k_cache,
    g_cache,
    d_low_cache,
    k_low_cache,
    query_start_loc,
    state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush,
    conv_weight,
    conv_states,
    conv_window,
    window_indices,
    scale,
    stride_q: ttgl.constexpr,
    stride_k: ttgl.constexpr,
    stride_v: ttgl.constexpr,
    stride_a: ttgl.constexpr,
    stride_b: ttgl.constexpr,
    stride_o: ttgl.constexpr,
    stride_state: ttgl.constexpr,
    stride_d: ttgl.constexpr,
    stride_k_cache: ttgl.constexpr,
    stride_g: ttgl.constexpr,
    stride_d_low: ttgl.constexpr,
    stride_k_low: ttgl.constexpr,
    stride_query_start: ttgl.constexpr,
    stride_indices: ttgl.constexpr,
    stride_replay_indices: ttgl.constexpr,
    stride_write_pos: ttgl.constexpr,
    stride_cache_base: ttgl.constexpr,
    stride_is_flush: ttgl.constexpr,
    stride_conv: ttgl.constexpr,
    stride_window: ttgl.constexpr,
    stride_window_indices: ttgl.constexpr,
    CONV: ttgl.constexpr,
    CW: ttgl.constexpr,
    H: ttgl.constexpr,
    R: ttgl.constexpr,
    N: ttgl.constexpr,
    S: ttgl.constexpr,
    L: ttgl.constexpr,
    SOFTPLUS_THRESHOLD: ttgl.constexpr,
    NULL_BLOCK_ID: ttgl.constexpr,
):
    # Layouts are built here and not passed in: each launch would hash them again.
    f32: ttgl.constexpr = ttgl.float32
    dt: ttgl.constexpr = h0.dtype.element_ty
    HALF: ttgl.constexpr = N // 2
    # The commit folds a ring that could not take two more windows.
    P: ttgl.constexpr = L - 2 * S
    BLOCK: ttgl.constexpr = 16
    PLAIN: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    STATE_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[N, 8]], [N, N], [1, 0]
    )
    ACC: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 32])
    ACC_F32: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, False, [], [], [16, 16, 4])
    LHS: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    RHS: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    # A thread holds four channels of every token, and the whole small matrices.
    VEC: ttgl.constexpr = ttgl.SliceLayout(
        0, ttgl.BlockedLayout([1, 4], [1, 32], [1, 1], [1, 0])
    )
    CHANNELS: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [1, 1], [1, 0])
    ROWS: ttgl.constexpr = ttgl.BlockedLayout([S, 4], [1, 32], [1, 1], [1, 0])
    RECORDS: ttgl.constexpr = ttgl.BlockedLayout([P, 4], [1, 32], [1, 1], [1, 0])
    SMALL: ttgl.constexpr = ttgl.BlockedLayout([S, S], [1, 32], [1, 1], [1, 0])
    TOKEN: ttgl.constexpr = ttgl.SliceLayout(1, ROWS)
    SMALL_ROW: ttgl.constexpr = ttgl.SliceLayout(1, SMALL)
    SMALL_COL: ttgl.constexpr = ttgl.SliceLayout(0, SMALL)

    i_n = ttgl.program_id(0)
    i_hv = ttgl.program_id(1)
    i_h = i_hv // R
    bos = ttgl.load(query_start_loc + i_n * stride_query_start).to(ttgl.int64)
    state_idx = ttgl.load(state_indices + i_n * stride_indices).to(ttgl.int64)
    replay_idx = ttgl.load(replay_indices + i_n * stride_replay_indices).to(ttgl.int64)
    token = bos + ttgl.arange(0, S, layout=TOKEN)
    o_v = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, ROWS))
    p_o = o + (token * stride_o + i_hv * N)[:, None] + o_v[None, :]
    if state_idx <= NULL_BLOCK_ID:
        ttgl.store(p_o, ttgl.zeros([S, N], o.dtype.element_ty, ROWS))
        return

    p_state = h0 + state_idx * stride_state + i_hv * N * N
    state_desc = cdna5.tdm.make_tensor_descriptor(
        base=p_state,
        shape=(N, N),
        strides=(N, 1),
        block_shape=(N, N),
        layout=STATE_SMEM,
    )
    state_buf = ttgl.allocate_shared_memory(dt, [N, N], STATE_SMEM)
    cdna5.tdm.async_load(state_desc, [0, 0], state_buf)
    # Read here, used at the stores: a branch would hold back the loads below.
    pending = ttgl.load(is_flush + replay_idx * stride_is_flush) != 0
    n_history = ttgl.load(write_pos + replay_idx * stride_write_pos).to(ttgl.int32)
    base = ttgl.load(cache_base + replay_idx * stride_cache_base).to(ttgl.int32)

    o_k = ttgl.arange(0, N, layout=VEC)
    # First channels of the wave's heads in the packed q / k / v projection.
    c_q = i_h * N
    c_k = (H + i_h) * N
    c_v = (2 * H + i_hv) * N
    if CONV:
        window_idx = ttgl.load(window_indices + i_n * stride_window_indices)
        p_window = conv_window + window_idx.to(ttgl.int64) * stride_window
        p_x = q + bos * stride_q
        p_c = conv_states + state_idx * stride_conv
        qs, q_history = _convolve(
            p_x + c_q,
            p_c + c_q * (CW - 1),
            conv_weight + c_q * CW,
            stride_q,
            CW,
            N,
            CHANNELS,
            VEC,
        )
        ks, k_history = _convolve(
            p_x + c_k,
            p_c + c_k * (CW - 1),
            conv_weight + c_k * CW,
            stride_q,
            CW,
            N,
            CHANNELS,
            VEC,
        )
        vs, v_history = _convolve(
            p_x + c_v,
            p_c + c_v * (CW - 1),
            conv_weight + c_v * CW,
            stride_q,
            CW,
            N,
            CHANNELS,
            VEC,
        )
    else:
        qs = _load_window(q + bos * stride_q + c_q + o_k, stride_q)
        ks = _load_window(k + bos * stride_k + c_q + o_k, stride_k)
        vs = _load_window(v + bos * stride_v + i_hv * N + o_k, stride_v)
    b_a = ttgl.load(a + token * stride_a + i_hv).to(f32)
    b_b = ttgl.load(b + token * stride_b + i_hv).to(f32)
    b_A = ttgl.load(A_log + i_hv).to(f32)
    b_dt = ttgl.load(dt_bias + i_hv).to(f32)

    # Rows [k high, q, k low, unused]; the last ones reach no result.
    keys = ttgl.allocate_shared_memory(dt, [BLOCK, N], PLAIN)
    b_v = ttgl.zeros([S, N], f32, ROWS)
    o_s = ttgl.arange(0, S, layout=TOKEN)
    k_hi = ()
    k_lo = ()
    for t in ttgl.static_range(S):
        q_t = qs[t].to(f32)
        k_t = ks[t].to(f32)
        k_t *= _rnorm(k_t)
        k_hi += (k_t.to(dt),)
        k_lo += ((k_t - k_hi[t].to(f32)).to(dt),)
        q_t *= _rnorm(q_t) * scale
        keys.slice(t, 1).store(k_hi[t][None, :])
        keys.slice(S + t, 1).store(q_t.to(dt)[None, :])
        keys.slice(2 * S + t, 1).store(k_lo[t][None, :])
        v_t = ttgl.convert_layout(vs[t].to(f32), ttgl.SliceLayout(0, ROWS))
        b_v = ttgl.where((o_s == t)[:, None], v_t[None, :], b_v)
    products = ttgl.allocate_shared_memory(f32, [BLOCK, BLOCK], PLAIN)
    acc = ttgl.zeros([BLOCK, BLOCK], f32, ACC)
    for i in ttgl.static_range(2):
        rhs = keys.slice(i * HALF, HALF, dim=1).permute([1, 0]).load(layout=RHS)
        acc = cdna5.wmma(keys.slice(i * HALF, HALF, dim=1).load(layout=LHS), rhs, acc)
    products.store(acc)

    # Gates of the window and (I + A)^-1, A strictly lower.
    x = b_a + b_dt
    softplus = ttgl.where(x <= SOFTPLUS_THRESHOLD, ttgl.log(1.0 + ttgl.exp(x)), x)
    g = -ttgl.exp(b_A) * softplus
    beta = 1.0 / (1.0 + ttgl.exp(-b_b))
    G = ttgl.zeros([S], f32, TOKEN)
    for j in ttgl.static_range(S):
        G = ttgl.where(o_s >= j, G + ttgl.sum(ttgl.where(o_s == j, g, 0.0), axis=0), G)
    exp_G = ttgl.exp(G)
    row = ttgl.arange(0, S, layout=SMALL_ROW)
    col = ttgl.arange(0, S, layout=SMALL_COL)
    kk, kq = _gram(products, 0, S, SMALL)
    G_row = ttgl.convert_layout(G, SMALL_ROW)[:, None]
    G_col = ttgl.convert_layout(G, SMALL_COL)[None, :]
    beta_row = ttgl.convert_layout(beta, SMALL_ROW)[:, None]
    neg_A = -ttgl.where(
        row[:, None] > col[None, :], beta_row * ttgl.exp(G_row - G_col) * kk, 0.0
    )
    inv = neg_A
    for i in ttgl.static_range(2, S):
        x_i = ttgl.where(col < i, _column(neg_A, i, 0), 0.0)
        x_r = ttgl.convert_layout(x_i, SMALL_ROW)[:, None]
        x_i += ttgl.sum(x_r * ttgl.where((row < i)[:, None], inv, 0.0), axis=0)
        inv = ttgl.where((row == i)[:, None], x_i[None, :], inv)
    inv += (row[:, None] == col[None, :]).to(f32)
    F = ttgl.where(row[:, None] <= col[None, :], ttgl.exp(G_col - G_row) * kq, 0.0)

    # The committed history, records in logical order: those past it are read but not used.
    records = ttgl.zeros([P, N], dt, RECORDS)
    record_decay = ttgl.zeros([P], f32, ttgl.SliceLayout(1, RECORDS))
    decay = ttgl.zeros([], f32)
    scores = ttgl.allocate_shared_memory(f32, [BLOCK, BLOCK], PLAIN)
    if n_history > 0:
        rec = ttgl.arange(0, BLOCK, layout=ttgl.SliceLayout(1, LHS)) & (P - 1)
        rec_k = ttgl.arange(0, HALF, layout=ttgl.SliceLayout(0, LHS))
        off_k = ((i_h * L + ((base + rec) & (L - 1))) * N)[:, None] + rec_k[None, :]
        p_past = k_cache + replay_idx * stride_k_cache + off_k
        past_k = (ttgl.load(p_past), ttgl.load(p_past + HALF))
        rec = ttgl.arange(0, P, layout=ttgl.SliceLayout(1, RECORDS))
        rec_v = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, RECORDS))
        slot = i_hv * L + ((base + rec) & (L - 1))
        records = ttgl.load(
            d_cache + replay_idx * stride_d + (slot * N)[:, None] + rec_v[None, :]
        )
        past_g = ttgl.load(g_cache + replay_idx * stride_g + slot)
        past_g = ttgl.where(rec < n_history, past_g, 0.0)
        log_decay = ttgl.zeros([P], f32, ttgl.SliceLayout(1, RECORDS))
        for i in ttgl.static_range(P - 1, -1, -1):
            log_decay = ttgl.where(rec == i, decay, log_decay)
            decay += ttgl.sum(ttgl.where(rec == i, past_g, 0.0), axis=0)
        decay = ttgl.exp(decay)
        record_decay = ttgl.exp(log_decay)
        records = ttgl.where((rec < n_history)[:, None], records, 0.0)
        acc = ttgl.zeros([BLOCK, BLOCK], f32, ACC)
        for i in ttgl.static_range(2):
            rhs = keys.slice(i * HALF, HALF, dim=1).permute([1, 0]).load(layout=RHS)
            acc = cdna5.wmma(past_k[i], rhs, acc)
        used = ttgl.arange(0, BLOCK, layout=ttgl.SliceLayout(1, ACC)) < n_history
        scores.store(ttgl.where(used[:, None], acc, 0.0))

    cdna5.tdm.async_wait(0)
    acc = ttgl.zeros([N, BLOCK], f32, ACC)
    for i in ttgl.static_range(2):
        rhs = keys.slice(i * HALF, HALF, dim=1).permute([1, 0]).load(layout=RHS)
        lhs = state_buf.slice(i * HALF, HALF, dim=1).load(layout=LHS)
        acc = cdna5.wmma(lhs, rhs, acc)
    projected = ttgl.allocate_shared_memory(f32, [N, BLOCK], PLAIN)
    projected.store(acc)
    hw_k, hw_q = _projections(projected, S, ROWS)
    if n_history > 0:
        add_k, add_q = _project_history(
            records, record_decay, scores, N, S, P, ACC_F32, ROWS
        )
        hw_k = decay * hw_k + add_k
        hw_q = decay * hw_q + add_q

    r = beta[:, None] * (b_v - exp_G[:, None] * hw_k)
    d = ttgl.zeros([S, N], f32, ROWS)
    out = ttgl.zeros([S, N], f32, ROWS)
    for j in ttgl.static_range(S):
        inv_j = ttgl.convert_layout(_column(inv, j, 1), TOKEN)[:, None]
        r_j = _column(r, j, 0)[None, :]
        d = ttgl.where((o_s >= j)[:, None], ttgl.fma(r_j, inv_j, d), d)
    for j in ttgl.static_range(S):
        F_j = ttgl.convert_layout(_column(F, j, 0), TOKEN)[:, None]
        d_j = _column(d, j, 0)[None, :]
        out = ttgl.where((o_s >= j)[:, None], ttgl.fma(d_j, F_j, out), out)
    out += exp_G[:, None] * hw_q

    # No masks from here on: a masked store waits for the address of the one before.
    d_hi = d.to(dt)
    d_lo = (d - d_hi.to(f32)).to(dt)
    slot = i_hv * L + ((base + n_history + o_s) & (L - 1))
    off_v = (slot * N)[:, None] + o_v[None, :]
    p_d = d_cache + replay_idx * stride_d + off_v
    p_d_low = d_low_cache + replay_idx * stride_d_low + off_v
    p_g = g_cache + replay_idx * stride_g + slot
    p_hi = k_cache + replay_idx * stride_k_cache + i_h * L * N + o_k
    p_lo = k_low_cache + replay_idx * stride_k_low + i_h * L * N + o_k
    # A row with a fold pending is left alone. The commit folds early enough
    # for the window to fit.
    if pending == 0:
        ttgl.store(p_o, out.to(o.dtype.element_ty))
        if n_history + S <= L:
            ttgl.store(p_d, d_hi)
            ttgl.store(p_d_low, d_lo)
            ttgl.store(p_g, g)
            if i_hv == i_h * R:
                for t in ttgl.static_range(S):
                    at = ((base + n_history + t) & (L - 1)) * N
                    ttgl.store(p_hi + at, k_hi[t])
                    ttgl.store(p_lo + at, k_lo[t])
        if CONV:
            # Step t's window is columns t + 1 .. t + 3 of the history: one row holds them all.
            columns: ttgl.constexpr = S + CW - 2
            store_columns(p_window + c_v * columns, v_history, 1, columns, CHANNELS)
            if i_hv == i_h * R:
                store_columns(p_window + c_q * columns, q_history, 1, columns, CHANNELS)
                store_columns(p_window + c_k * columns, k_history, 1, columns, CHANNELS)


class ConvInputs(NamedTuple):
    """The causal convolution for the verify to run on its q / k / v itself."""

    weight: torch.Tensor  # [dim, width]
    states: torch.Tensor  # [slots, dim, width - 1], read at the SSM state's slots
    window: torch.Tensor  # [rows, tokens, dim, width - 1], deduplicated view
    window_indices: torch.Tensor


def launch(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    d_low_cache: torch.Tensor,
    k_low_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    scale: float,
    null_block_id: int,
    conv: Optional[ConvInputs] = None,
) -> None:
    """With ``conv``, q / k / v are neighbouring views of one packed projection from before
    the convolution."""
    value_heads = v.shape[1]
    _replayssm_verify_kernel[(query_start_loc.shape[0] - 1, value_heads)](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        d_low_cache,
        k_low_cache,
        query_start_loc,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        *(conv or (None, None, None, None)),
        scale,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        a.stride(0),
        b.stride(0),
        out.stride(0),
        checkpoint_state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        d_low_cache.stride(0),
        k_low_cache.stride(0),
        query_start_loc.stride(0),
        ssm_state_indices.stride(0),
        replay_indices.stride(0),
        write_pos.stride(0),
        cache_base.stride(0),
        is_flush.stride(0),
        0 if conv is None else conv.states.stride(0),
        0 if conv is None else conv.window.stride(0),
        0 if conv is None else conv.window_indices.stride(0),
        CONV=conv is not None,
        CW=CONV_WIDTH,
        H=k.shape[1],
        R=value_heads // k.shape[1],
        N=HEAD_DIM,
        S=WINDOW,
        L=RING,
        SOFTPLUS_THRESHOLD=20.0,
        NULL_BLOCK_ID=null_block_id,
        num_warps=1,
    )
