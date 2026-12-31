"""``causal_conv1d_update`` of a speculative verify for gfx1250, in Gluon.

The conv state, the weight and the verify window interleave their columns by channel. A
thread reads and writes them as whole 8-byte words and picks the columns in registers, so
a wave issues all its loads at once. Same bits as ``_causal_conv1d_update_kernel``.

Covers width 4, windows of four tokens in a linear chain, the deduplicated verify window
and packed channels, without a bias.
"""

from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl

WIDTH = 4
TOKENS = 4
THREADS = 32
CHANNELS_PER_THREAD = 4


def supports(
    *,
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation: Optional[str],
    conv_state_indices: Optional[torch.Tensor],
    num_accept_tokens: Optional[torch.Tensor],
    window: torch.Tensor,
    window_indices: Optional[torch.Tensor],
) -> bool:
    return (
        x.shape[2] == TOKENS
        and weight.shape[1] == WIDTH
        and x.shape[1] % (THREADS * CHANNELS_PER_THREAD) == 0
        and x.dtype == conv_state.dtype == window.dtype == torch.bfloat16
        and bias is None
        and activation in ("silu", "swish")
        and conv_state_indices is not None
        and window_indices is not None
        and num_accept_tokens is None
        and x.stride(1) == 1
        and weight.stride() == (WIDTH, 1)
        and conv_state.stride()[1:] == (WIDTH - 1, 1)
        and window.stride()[1:] == (1, TOKENS + WIDTH - 2, 1)
    )


@gluon.jit
def load_columns(p, n: ttgl.constexpr, G: ttgl.constexpr, TILE: ttgl.constexpr):
    """``n`` interleaved columns of G x C channels, one [G, C] tile each."""
    C: ttgl.constexpr = TILE.size_per_thread[1]
    o_g = ttgl.arange(0, G, layout=ttgl.SliceLayout(1, TILE))
    o_c = ttgl.arange(0, C, layout=ttgl.SliceLayout(0, TILE))
    p += (o_g * (n * C))[:, None] + o_c[None, :]
    if n == 3:
        words = (ttgl.load(p), ttgl.load(p + C), ttgl.load(p + 2 * C))
        return (
            _column(words, 0, n, C, TILE),
            _column(words, 1, n, C, TILE),
            _column(words, 2, n, C, TILE),
        )
    else:
        ttgl.static_assert(n == 4)
        words = (
            ttgl.load(p),
            ttgl.load(p + C),
            ttgl.load(p + 2 * C),
            ttgl.load(p + 3 * C),
        )
        return (
            _column(words, 0, n, C, TILE),
            _column(words, 1, n, C, TILE),
            _column(words, 2, n, C, TILE),
            _column(words, 3, n, C, TILE),
        )


@gluon.jit
def _column(
    words, k: ttgl.constexpr, n: ttgl.constexpr, C: ttgl.constexpr, TILE: ttgl.constexpr
):
    """Column ``k`` of ``n``: element (g, c * n + k) of the concatenated words."""
    o_c = ttgl.arange(0, C, layout=ttgl.SliceLayout(0, TILE))
    at = ttgl.zeros(words[0].shape, ttgl.int32, TILE) + (o_c * n + k)[None, :]
    x = words[0].gather(at % C, axis=1)
    for i in ttgl.static_range(1, n):
        x = ttgl.where(at // C == i, words[i].gather(at % C, axis=1), x)
    return x


@gluon.jit
def store_columns(
    p, columns, first: ttgl.constexpr, n: ttgl.constexpr, TILE: ttgl.constexpr
):
    """Interleave ``n`` of the columns from ``first`` on: the inverse of load_columns."""
    G: ttgl.constexpr = columns[0].shape[0]
    C: ttgl.constexpr = columns[0].shape[1]
    o_g = ttgl.arange(0, G, layout=ttgl.SliceLayout(1, TILE))
    o_c = ttgl.arange(0, C, layout=ttgl.SliceLayout(0, TILE))
    p += (o_g * (n * C))[:, None] + o_c[None, :]
    for i in ttgl.static_range(n):
        at = ttgl.zeros([G, C], ttgl.int32, TILE) + (o_c + i * C)[None, :]
        word = columns[first].gather(at // n, axis=1)
        for k in ttgl.static_range(1, n):
            column = columns[first + k].gather(at // n, axis=1)
            word = ttgl.where(at % n == k, column, word)
        ttgl.store(p + i * C, word)


@gluon.jit
def filter_token(
    history, b_w, t: ttgl.constexpr, W: ttgl.constexpr, TILE: ttgl.constexpr
):
    """Token ``t`` from columns t .. t + W - 1 of the history (state, then inputs)."""
    acc = ttgl.zeros(history[t].shape, ttgl.float32, TILE)
    for j in ttgl.static_range(W):
        acc += history[t + j] * b_w[j]
    return acc / (1 + ttgl.exp(-acc))


@gluon.jit
def _conv_update_kernel(
    x,
    weight,
    conv_state,
    state_indices,
    window,
    window_indices,
    o,
    stride_x: ttgl.constexpr,
    stride_x_token: ttgl.constexpr,
    stride_state: ttgl.constexpr,
    stride_window: ttgl.constexpr,
    stride_o: ttgl.constexpr,
    stride_o_token: ttgl.constexpr,
    stride_state_indices: ttgl.constexpr,
    stride_window_indices: ttgl.constexpr,
    pad_slot_id: ttgl.constexpr,
    S: ttgl.constexpr,
    W: ttgl.constexpr,
    G: ttgl.constexpr,
    C: ttgl.constexpr,
):
    TILE: ttgl.constexpr = ttgl.BlockedLayout([1, C], [G, 1], [1, 1], [1, 0])
    i_n = ttgl.program_id(0)
    channel = ttgl.program_id(1) * (G * C)
    slot = ttgl.load(state_indices + i_n * stride_state_indices).to(ttgl.int64)
    if slot == pad_slot_id:
        return
    row = ttgl.load(window_indices + i_n * stride_window_indices).to(ttgl.int64)
    o_g = ttgl.arange(0, G, layout=ttgl.SliceLayout(1, TILE))
    o_c = ttgl.arange(0, C, layout=ttgl.SliceLayout(0, TILE))
    channels = channel + o_g[:, None] * C + o_c[None, :]
    p_x = x + i_n * stride_x + channels
    p_state = conv_state + slot * stride_state + channel * (W - 1)
    x_0 = ttgl.load(p_x)
    x_1 = ttgl.load(p_x + stride_x_token)
    x_2 = ttgl.load(p_x + 2 * stride_x_token)
    x_3 = ttgl.load(p_x + 3 * stride_x_token)
    past = load_columns(p_state, W - 1, G, TILE)
    b_w = load_columns(weight + channel * W, W, G, TILE)
    history = (past[0], past[1], past[2], x_0, x_1, x_2, x_3)

    p_o = o + i_n * stride_o + channels
    for t in ttgl.static_range(S):
        y = filter_token(history, b_w, t, W, TILE)
        ttgl.store(p_o + t * stride_o_token, y.to(o.dtype.element_ty))
    # Step t's window is columns t + 1 .. t + 3 of the history: one row holds them all.
    p_window = window + row * stride_window + channel * (S + W - 2)
    store_columns(p_window, history, 1, S + W - 2, TILE)
    store_columns(p_state, history, S, W - 1, TILE)


def launch(
    *,
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    conv_state_indices: torch.Tensor,
    window: torch.Tensor,
    window_indices: torch.Tensor,
    out: torch.Tensor,
    pad_slot_id: int,
) -> None:
    batch, dim, tokens = x.shape
    _conv_update_kernel[(batch, dim // (THREADS * CHANNELS_PER_THREAD))](
        x,
        weight,
        conv_state,
        conv_state_indices,
        window,
        window_indices,
        out,
        x.stride(0),
        x.stride(2),
        conv_state.stride(0),
        window.stride(0),
        out.stride(0),
        out.stride(2),
        conv_state_indices.stride(0),
        window_indices.stride(0),
        pad_slot_id=pad_slot_id,
        S=tokens,
        W=WIDTH,
        G=THREADS,
        C=CHANNELS_PER_THREAD,
        num_warps=1,
    )
