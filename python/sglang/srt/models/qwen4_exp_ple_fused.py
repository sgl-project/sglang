"""Qwen4 PLE prefill fast path (default off, bit-identical to stock).

``SGLANG_PLE_FUSED_EXTEND_CONV=1``: the extend short conv of ``Qwen4ExpPLELayer`` in
one Triton launch over the pass's token rows, instead of stock's padded layout
(``new_zeros`` [B, W, C], ``index_put``, ``cat`` into [B, C, S + W], the native
depthwise ``F.conv1d`` over B x W columns, and the ``[req, offset]`` gather back).
Each output reads its four taps straight from ``x`` and the selected state copy.
Why the bytes are stock's: for a contiguous, dilated depthwise input that is 32-bit
indexable, stock F.conv1d runs ``conv_depthwise2d_forward_kernel_generic`` (torch
``DepthwiseConv2d.cu``), where one thread computes one output as an FP32 sum from
zero over the taps in order 0..K-1 (``value += w * x``) and rounds once to BF16.
BF16 x BF16 products are exact in FP32, so a fused multiply-add and a multiply then
add give the same sum; this kernel does the same four ``fma.rn.f32`` from zero, in
tap order, on the same tap values (state columns where the tap falls before the
chunk, else the token row ``t + k * dilation - state_len`` of the same sequence),
then one round-to-nearest-even cast. SiLU stays stock ``F.silu`` on the same [T, C]
values. The state snapshots (next and track) are copies of the same columns. A pass
whose padded stock input is not 32-bit indexable keeps the stock code (stock F.conv1d
hands that shape to cuDNN), as does every non-EXTEND/MIXED pass, stream capture,
non-CUDA tensors and host lengths that disagree with the pass.

``SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES=1`` (default off; only with the switch above):
the fused conv also takes those cuDNN-shape passes when they hold at most 128 sequences and
the longest is at most 32768 tokens (the same key with ``_MAX_SEQS`` / ``_MAX_ROW``
appended overrides either limit). Stock there materializes the padded input three times
(``new_zeros`` [B, W, C], the ``cat`` [B, C, S + W] and the conv output [B, C, W]: 22.8 GiB
for 15 sequences with a 26,606-token longest at C 10240), which is the prefill OOM this
removes; the fused path needs the [T, C] rows. Over that envelope, cuDNN's conv
(``conv2d_grouped_direct_kernel``, torch 2.15.0+cu134 / cuDNN 9.26) was measured byte-equal
to the native kernel's forward tap order on crafted tap-order, random, signed-zero and
subnormal data, and this kernel computes that order, so the outputs are stock's bytes.
17-128 sequences (C 10240, kernel 4, dilation 3, longest 2048-14656) were measured byte-equal
on Rubin (SM107): a TEP4 B128 prefill admitted 17 sequences to a 14656-token longest, and
stock's 4.75 GiB padded input OOMed. Passes outside the envelope keep the stock code, as
without the switch.

It logs one INFO line the first time it engages (logger
``sglang.srt.models.qwen4_exp_ple_fused``) and one per decline reason.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

logger = logging.getLogger(__name__)


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true")


CONV_ENV = "SGLANG_PLE_FUSED_EXTEND_CONV"
CONV_ENABLED = _flag(CONV_ENV)
CUDNN_SHAPES_ENV = "SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES"
CUDNN_SHAPES_ENABLED = _flag(CUDNN_SHAPES_ENV)


# ATen canUse32BitIndexMath on a contiguous tensor: numel < INT32_MAX.
_INT32_MAX = 2**31 - 1
_MAX_STATE_LEN = 16
# The cuDNN-shape envelope whose stock bytes were measured equal to the forward tap order.
# _MAX_ROW 65536 covers 64K prefill chunks (measured byte-equal up to 16 x 65,521 rows);
# outside the envelope, stock's padded temporaries can OOM prefill.
_CUDNN_SHAPES_MAX_SEQS = int(os.environ.get(CUDNN_SHAPES_ENV + "_MAX_SEQS") or 128)
_CUDNN_SHAPES_MAX_ROW = int(os.environ.get(CUDNN_SHAPES_ENV + "_MAX_ROW") or 32768)

STATS = {
    "conv_fused": 0,
    "conv_declined": 0,
    "conv_stock_cudnn_shape": 0,
    "conv_fused_cudnn_shape": 0,
}
_noted = set()


def _note_once(key: str, fmt: str, *args) -> None:
    if key not in _noted:
        _noted.add(key)
        logger.info(fmt, *args)


# ----------------------------------------------------------------------------- conv


def native_depthwise(num_seqs: int, channels: int, columns: int) -> bool:
    """Whether stock F.conv1d runs a contiguous ``[num_seqs, channels, columns]``
    dilated depthwise input on the native kernel rather than cuDNN."""
    return num_seqs * channels * columns < _INT32_MAX


def _conv_decline_reason(x, batch, extend_seq_lens_cpu, weight, conv_state, channels, state_len):
    if batch.use_decode_fast_path:
        return "decode fast path"
    if not 0 < state_len <= _MAX_STATE_LEN:
        return f"state length {state_len}"
    if extend_seq_lens_cpu is None:
        return "no host extend lengths"
    if not x.is_cuda or torch.version.hip is not None:
        return "not a CUDA tensor"
    if torch.cuda.is_current_stream_capturing():
        return "stream capture"
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        return f"x {x.dtype} {tuple(x.shape)} contiguous={x.is_contiguous()}"
    if x.shape[1] != channels:
        return "channel count"
    if conv_state.dim() != 3 or tuple(conv_state.shape[1:]) != (channels, state_len):
        return f"conv state shape {tuple(conv_state.shape)}"
    if (
        weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (channels, 1, weight.shape[2])
        or not weight.is_contiguous()
    ):
        return f"weight {weight.dtype} {tuple(weight.shape)}"
    num_seqs, tokens = batch.lengths.shape[0], x.shape[0]
    lens = [int(n) for n in extend_seq_lens_cpu]
    if len(lens) != num_seqs or sum(lens) != tokens or min(lens, default=0) < 0:
        return "host extend lengths disagree with the pass"
    if batch.row_width != max(lens, default=0):
        return "row width is not the longest host length"
    if tokens * channels >= _INT32_MAX * 4:
        return "pass too large"
    return None


def conv_engages(
    x: torch.Tensor,
    batch,
    extend_seq_lens_cpu: Optional[Sequence[int]],
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    channels: int,
    state_len: int,
) -> bool:
    """Host-only decision for one pass of the stock general path (no device sync)."""
    if not CONV_ENABLED:
        return False
    mode_name = batch.mode.name
    if mode_name not in ("EXTEND", "MIXED"):
        return False
    num_seqs, tokens = batch.lengths.shape[0], x.shape[0]
    reason = _conv_decline_reason(
        x, batch, extend_seq_lens_cpu, weight, conv_state, channels, state_len
    )
    if reason is not None:
        STATS["conv_declined"] += 1
        _note_once(
            "conv-decline:" + reason,
            "%s: declined a pass (mode %s), stock code ran (%s): seqs=%d tokens=%d; "
            "later passes declined for this reason are counted only",
            CONV_ENV, mode_name, reason, num_seqs, tokens,
        )
        return False
    if not native_depthwise(num_seqs, channels, state_len + batch.row_width):
        if not CUDNN_SHAPES_ENABLED:
            STATS["conv_stock_cudnn_shape"] += 1
            _note_once(
                "conv-cudnn",
                "%s: kept stock for a pass stock F.conv1d hands to cuDNN "
                "(seqs=%d tokens=%d longest=%d); later such passes are counted only",
                CONV_ENV, num_seqs, tokens, batch.row_width,
            )
            return False
        if (
            num_seqs > _CUDNN_SHAPES_MAX_SEQS
            or batch.row_width > _CUDNN_SHAPES_MAX_ROW
        ):
            STATS["conv_stock_cudnn_shape"] += 1
            _note_once(
                "conv-cudnn-outside",
                "%s: kept stock for a pass stock F.conv1d hands to cuDNN outside the "
                "envelope (seqs=%d tokens=%d longest=%d; envelope seqs <= %d, longest "
                "<= %d); later such passes are counted only",
                CUDNN_SHAPES_ENV, num_seqs, tokens, batch.row_width,
                _CUDNN_SHAPES_MAX_SEQS, _CUDNN_SHAPES_MAX_ROW,
            )
            return False
        STATS["conv_fused_cudnn_shape"] += 1
        _note_once(
            "conv-cudnn-fused",
            "%s: fused a pass stock F.conv1d hands to cuDNN (seqs=%d tokens=%d "
            "longest=%d; stock's padded temporaries about %.2f GiB); later such passes "
            "are counted only",
            CUDNN_SHAPES_ENV, num_seqs, tokens, batch.row_width,
            num_seqs * (3 * batch.row_width + state_len) * channels * 2 / 2**30,
        )
    STATS["conv_fused"] += 1
    _note_once(
        "conv-on",
        "%s: on: fused PLE extend short conv, first pass seqs=%d tokens=%d longest=%d "
        "(stock would run %d padded columns)",
        CONV_ENV, num_seqs, tokens, batch.row_width,
        num_seqs * (state_len + batch.row_width),
    )
    return True


@triton.jit
def _fma_rn_f32(a, b, c):
    return tl.inline_asm_elementwise(
        asm="fma.rn.f32 $0, $1, $2, $3;",
        constraints="=f,f,f,f",
        args=[a, b, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _ple_extend_conv_kernel(
    x_ptr,
    state_ptr,
    weight_ptr,
    req_ptr,
    offset_ptr,
    out_ptr,
    num_tokens,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    KSIZE: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # out[t, c] = sum_k w[c, k] * in[req(t), c, offset(t) + k * DILATION], where the
    # stock conv input column j is state[req, c, j] for j < STATE_LEN, else token row
    # (sequence start + j - STATE_LEN) = t + j - offset(t) - STATE_LEN.
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = t < num_tokens
    c_mask = c < CHANNELS
    mask = t_mask[:, None] & c_mask[None, :]
    req = tl.load(req_ptr + t, mask=t_mask, other=0).to(tl.int64)
    offset = tl.load(offset_ptr + t, mask=t_mask, other=0).to(tl.int64)
    t64 = t.to(tl.int64)
    c64 = c.to(tl.int64)
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for k in tl.static_range(KSIZE):
        col = offset + k * DILATION
        from_state = (col < STATE_LEN)[:, None]
        state_off = (req * (CHANNELS * STATE_LEN) + col)[:, None] + (c64 * STATE_LEN)[None, :]
        token_off = ((t64 + (k * DILATION - STATE_LEN)) * CHANNELS)[:, None] + c64[None, :]
        v_state = tl.load(state_ptr + state_off, mask=mask & from_state, other=0.0)
        v_token = tl.load(x_ptr + token_off, mask=mask & (~from_state), other=0.0)
        v = tl.where(from_state, v_state, v_token).to(tl.float32)
        w = tl.load(weight_ptr + c64 * KSIZE + k, mask=c_mask, other=0.0).to(tl.float32)
        acc = _fma_rn_f32(tl.broadcast_to(w[None, :], (BLOCK_T, BLOCK_C)), v, acc)
    tl.store(
        out_ptr + (t64 * CHANNELS)[:, None] + c64[None, :],
        acc.to(tl.bfloat16),
        mask=mask,
    )


@triton.jit
def _ple_extend_state_kernel(
    x_ptr,
    state_ptr,
    start_ptr,
    offset_ptr,
    out_ptr,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # out[b, c, j] = stock conv_input[b, c, offset[b] + j] for j < STATE_LEN.
    b = tl.program_id(0).to(tl.int64)
    c = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    j = tl.arange(0, BLOCK_S).to(tl.int64)
    c_mask = (c < CHANNELS)[:, None]
    j_mask = (j < STATE_LEN)[None, :]
    start = tl.load(start_ptr + b).to(tl.int64)
    offset = tl.load(offset_ptr + b).to(tl.int64)
    col = offset + j  # [BLOCK_S]
    from_state = (col < STATE_LEN)[None, :]
    v_state = tl.load(
        state_ptr + b * (CHANNELS * STATE_LEN) + (c * STATE_LEN)[:, None] + col[None, :],
        mask=c_mask & j_mask & from_state,
        other=0.0,
    )
    v_token = tl.load(
        x_ptr + ((start + col - STATE_LEN) * CHANNELS)[None, :] + c[:, None],
        mask=c_mask & j_mask & (~from_state),
        other=0.0,
    )
    tl.store(
        out_ptr + b * (CHANNELS * STATE_LEN) + (c * STATE_LEN)[:, None] + j[None, :],
        tl.where(from_state, v_state, v_token),
        mask=c_mask & j_mask,
    )


# BLOCK_T x BLOCK_C per program, warps (measured on VR200: mb-h532).
_CONV_TILE = tuple(
    int(v)
    for v in (os.environ.get(CONV_ENV + "_TILE", "") or "16,256,4").split(",")
)


def fused_extend_conv(
    x: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    dilation: int,
) -> torch.Tensor:
    """Stock's pre-SiLU ``conv_output[req_indices, token_offsets]``, [T, C] BF16.

    ``x`` [T, C] BF16 (rows of a sequence contiguous and in order), ``state`` [B, C, S]
    BF16 (the selected state copy), ``weight`` [C, 1, K] BF16."""
    tokens, channels = x.shape
    state_len = state.shape[2]
    ksize = weight.shape[2]
    assert state_len == (ksize - 1) * dilation
    out = torch.empty((tokens, channels), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    block_t, block_c, warps = _CONV_TILE
    _ple_extend_conv_kernel[(triton.cdiv(tokens, block_t), triton.cdiv(channels, block_c))](
        x,
        state.contiguous(),
        weight,
        req_indices,
        token_offsets,
        out,
        tokens,
        CHANNELS=channels,
        STATE_LEN=state_len,
        KSIZE=ksize,
        DILATION=dilation,
        BLOCK_T=block_t,
        BLOCK_C=block_c,
        num_warps=warps,
    )
    return out


# SGLANG_Q38_PLE_CONV_TAIL=1 (default off, read per call; Rubin PD prefill turns it on): the conv above, F.silu and
# the K46 tail (out = hidden + where(live, bf16(gated + silu), 0)) as one pass; every BF16 rounding of the three
# kernels is kept (bitwise).
CONV_TAIL_ENV = "SGLANG_Q38_PLE_CONV_TAIL"


@triton.jit
def _silu_bf16(x):
    # torch's CUDA silu on BF16: opmath x / (1 + expf(-x)) (IEEE div), rounded once to BF16.
    return tl.math.div_rn(x, 1.0 + libdevice.exp(-x)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ple_conv_tail_kernel(
    x_ptr,
    state_ptr,
    weight_ptr,
    req_ptr,
    offset_ptr,
    h_ptr,
    gv_ptr,
    valid_ptr,
    out_ptr,
    num_tokens,
    total_rows,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    KSIZE: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_VALID: tl.constexpr,
    I32: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = t < total_rows
    t_mask = t < num_tokens
    c_mask = c < CHANNELS
    live = t_mask
    if HAS_VALID:
        live = live & (tl.load(valid_ptr + t, mask=t_mask, other=0) != 0)
    mask = t_mask[:, None] & c_mask[None, :]
    offset_raw = tl.load(offset_ptr + t, mask=t_mask, other=STATE_LEN)
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    if I32 and tl.min(offset_raw, axis=0) >= STATE_LEN:
        # No row of this tile reads the state (every tap is a token row of its own sequence): int32 offsets.
        for k in tl.static_range(KSIZE):
            off32 = ((t + (k * DILATION - STATE_LEN)) * CHANNELS)[:, None] + c[None, :]
            v32 = tl.load(x_ptr + off32, mask=mask, other=0.0).to(tl.float32)
            w32 = tl.load(weight_ptr + c * KSIZE + k, mask=c_mask, other=0.0).to(tl.float32)
            acc = _fma_rn_f32(tl.broadcast_to(w32[None, :], (BLOCK_T, BLOCK_C)), v32, acc)
    else:
        req = tl.load(req_ptr + t, mask=t_mask, other=0).to(tl.int64)
        offset = offset_raw.to(tl.int64)
        t64 = t.to(tl.int64)
        c64 = c.to(tl.int64)
        for k in tl.static_range(KSIZE):
            col = offset + k * DILATION
            from_state = (col < STATE_LEN)[:, None]
            state_off = (req * (CHANNELS * STATE_LEN) + col)[:, None] + (c64 * STATE_LEN)[None, :]
            token_off = ((t64 + (k * DILATION - STATE_LEN)) * CHANNELS)[:, None] + c64[None, :]
            v_state = tl.load(state_ptr + state_off, mask=mask & from_state, other=0.0)
            v_token = tl.load(x_ptr + token_off, mask=mask & (~from_state), other=0.0)
            v = tl.where(from_state, v_state, v_token).to(tl.float32)
            w = tl.load(weight_ptr + c64 * KSIZE + k, mask=c_mask, other=0.0).to(tl.float32)
            acc = _fma_rn_f32(tl.broadcast_to(w[None, :], (BLOCK_T, BLOCK_C)), v, acc)
    conv = acc.to(tl.bfloat16).to(tl.float32)
    lm = live[:, None] & c_mask[None, :]
    if I32:
        off = (t * CHANNELS)[:, None] + c[None, :]
    else:
        off = (t.to(tl.int64) * CHANNELS)[:, None] + c.to(tl.int64)[None, :]
    g = tl.load(gv_ptr + off, mask=lm, other=0.0).to(tl.float32)
    s = (g + _silu_bf16(conv)).to(tl.bfloat16).to(tl.float32)
    s = tl.where(lm, s, 0.0)
    om = row_mask[:, None] & c_mask[None, :]
    h = tl.load(h_ptr + off, mask=om, other=0.0).to(tl.float32)
    tl.store(out_ptr + off, (h + s).to(tl.bfloat16), mask=om)


# (BLOCK_T, BLOCK_C, warps): 374 / 378 / 419 us on one 32K-row pass vs 718 / 767 / 700 for the three kernels.
_CONV_TAIL_TILE = (16, 128, 4)


def conv_tail_on() -> bool:
    return os.environ.get(CONV_TAIL_ENV, "0") == "1"


def fused_extend_conv_tail(x, state, weight, req_indices, token_offsets, dilation, hidden, gated, valid, out):
    """out = hidden + pad(where(valid, bf16(gated + silu(conv)), 0)), conv = fused_extend_conv's rows; bitwise to
    fused_extend_conv + F.silu + qwen4_exp._k46_ple_tail. hidden/out [R, C] with R >= T = x rows."""
    tokens, channels = x.shape
    state_len = state.shape[2]
    ksize = weight.shape[2]
    assert state_len == (ksize - 1) * dilation
    total = hidden.shape[0]
    if total == 0:
        return
    block_t, block_c, warps = _CONV_TAIL_TILE
    _ple_conv_tail_kernel[(triton.cdiv(total, block_t), triton.cdiv(channels, block_c))](
        x, state.contiguous(), weight, req_indices, token_offsets, hidden, gated,
        valid.view(torch.uint8) if valid is not None else hidden, out, tokens, total,
        CHANNELS=channels, STATE_LEN=state_len, KSIZE=ksize, DILATION=dilation,
        BLOCK_T=block_t, BLOCK_C=block_c, HAS_VALID=valid is not None,
        I32=(total + block_t) * channels < 2**31, num_warps=warps,
    )


def extend_state_at(
    x: torch.Tensor,
    state: torch.Tensor,
    starts: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Stock ``_gather_at(offsets)``: ``conv_input[b, :, offsets[b] + j]`` for
    ``j < S``, [B, C, S] in x's dtype. ``starts[b]`` is sequence b's first token row."""
    num_seqs, channels, state_len = state.shape
    out = torch.empty((num_seqs, channels, state_len), dtype=x.dtype, device=x.device)
    if num_seqs == 0:
        return out
    block_c = 128
    _ple_extend_state_kernel[(num_seqs, triton.cdiv(channels, block_c))](
        x,
        state.contiguous(),
        starts.contiguous(),
        offsets.contiguous(),
        out,
        CHANNELS=channels,
        STATE_LEN=state_len,
        BLOCK_S=triton.next_power_of_2(state_len),
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def fused_short_conv_extend_tail(x, state, weight, batch, *, dilation, state_offsets, hidden, gated, valid, out):
    """fused_short_conv_extend with SiLU and the K46 tail in the conv pass: writes ``out``, returns the snapshots."""
    lengths = batch.lengths
    starts = torch.cumsum(lengths, dim=0) - lengths
    fused_extend_conv_tail(x, state, weight, batch.req_indices, batch.token_offsets, dilation, hidden, gated, valid, out)
    _note_once("conv-tail-on", "%s: on: conv + SiLU + K46 tail in one pass, first tokens=%d rows=%d",
               CONV_TAIL_ENV, x.shape[0], hidden.shape[0])
    return tuple(extend_state_at(x, state, starts, o) for o in state_offsets)


def fused_short_conv_extend(x, state, weight, batch, *, dilation, state_offsets):
    """(pre-SiLU conv rows [T, C], one [B, C, S] state snapshot per ``state_offsets``)."""
    lengths = batch.lengths
    starts = torch.cumsum(lengths, dim=0) - lengths
    conv = fused_extend_conv(
        x, state, weight, batch.req_indices, batch.token_offsets, dilation
    )
    snaps = tuple(extend_state_at(x, state, starts, o) for o in state_offsets)
    return conv, snaps


# SGLANG_Q38_PLE_GATE_CHAIN=1 (default off, read per call; Rubin PD prefill turns it on): norm_key, norm_query,
# key*query, the per-stream sum, the gate post chain and norm_conv as one pass per (token, stream). The three grouped
# Gemma RMSNorms keep the CUDA kernel's order (16 contiguous elements per thread, 32-lane xor butterfly, 5-warp
# combine); only the gate sum order differs from torch's reduction (Q2).
GATE_CHAIN_ENV = "SGLANG_Q38_PLE_GATE_CHAIN"
_GROUP = 2560


@triton.jit
def _gemma_ss(x):
    """x [8, 32, 16]: (warp, lane, element) of grouped_gemma_rmsnorm's 160-thread CTA, warps 5..7 zero."""
    xe, xo = tl.split(tl.reshape(x, [8, 32, 8, 2]))
    t = _fma_rn_f32(xe, xe, xo * xo)
    e, o = tl.split(tl.reshape(t, [8, 32, 2, 2, 2]))
    e0, e1 = tl.split(e)
    o0, o1 = tl.split(o)
    p0, p4 = tl.split(e0)
    p2, p6 = tl.split(e1)
    p1, p5 = tl.split(o0)
    p3, p7 = tl.split(o1)
    s = p0 + p1
    s = s + p2
    s = s + p3
    s = s + p4
    s = s + p5
    s = s + p6
    s = s + p7
    s = tl.sum(tl.reshape(s, [8, 2, 16]), axis=1)
    s = tl.sum(tl.reshape(s, [8, 2, 8]), axis=1)
    s = tl.sum(tl.reshape(s, [8, 2, 4]), axis=1)
    s = tl.sum(tl.reshape(s, [8, 2, 2]), axis=1)
    s = tl.sum(tl.reshape(s, [8, 2, 1]), axis=1)
    s = tl.reshape(s, [8])
    s = tl.sum(tl.reshape(s, [2, 4]), axis=0)
    s = tl.sum(tl.reshape(s, [2, 2]), axis=0)
    return tl.sum(s, axis=0)


@triton.jit
def _gemma_norm(x, w, eps):
    ss = _gemma_ss(x)
    r = libdevice.rsqrt(tl.math.div_rn(ss, 2560.0) + eps)
    return ((x * r) * (1.0 + w)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gemma_norm_test_kernel(x_ptr, w_ptr, out_ptr, eps, NUM_GROUPS: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    wi = tl.arange(0, 8)[:, None, None]
    li = tl.arange(0, 32)[None, :, None]
    ki = tl.arange(0, 16)[None, None, :]
    idx = wi * 512 + li * 16 + ki
    m = wi < 5
    x = tl.load(x_ptr + pid * 2560 + idx, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + (pid % NUM_GROUPS) * 2560 + idx, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid * 2560 + idx, _gemma_norm(x, w, eps).to(tl.bfloat16), mask=m)


@triton.jit
def _bf16r(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ple_gate_chain_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    wk_ptr,
    wq_ptr,
    wc_ptr,
    gv_ptr,
    x_ptr,
    eps,
    scale,
    lower,
    key_stride,
    query_stride,
    value_stride,
    HC: tl.constexpr,
    DIVIDE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // HC
    h = pid % HC
    wi = tl.arange(0, 8)[:, None, None]
    li = tl.arange(0, 32)[None, :, None]
    ki = tl.arange(0, 16)[None, None, :]
    idx = wi * 512 + li * 16 + ki
    m = wi < 5
    col = h * 2560 + idx
    k = tl.load(key_ptr + tok * key_stride + col, mask=m, other=0.0).to(tl.float32)
    q = tl.load(query_ptr + tok * query_stride + col, mask=m, other=0.0).to(tl.float32)
    kn = _gemma_norm(k, tl.load(wk_ptr + col, mask=m, other=0.0).to(tl.float32), eps)
    qn = _gemma_norm(q, tl.load(wq_ptr + col, mask=m, other=0.0).to(tl.float32), eps)
    prod = (kn * qn).to(tl.bfloat16).to(tl.float32)
    g = tl.sum(tl.reshape(prod, [4096]), axis=0).to(tl.bfloat16).to(tl.float32)
    # _qwen4_gate_post_kernel's scalar chain, unchanged.
    if DIVIDE:
        g = _bf16r(tl.div_rn(g, scale))
    else:
        g = _bf16r(g * scale)
    a = tl.abs(g)
    mm = _bf16r(tl.where(a != a, a, tl.maximum(a, lower)))
    r = _bf16r(tl.sqrt_rn(mm))
    sgn = (g > 0.0).to(tl.float32) - (g < 0.0).to(tl.float32)
    t = _bf16r(r * sgn)
    sg = _bf16r(tl.div_rn(1.0, 1.0 + libdevice.exp(-t)))
    v = tl.load(value_ptr + tok * value_stride + idx, mask=m, other=0.0).to(tl.float32)
    gv = (sg * v).to(tl.bfloat16).to(tl.float32)
    out = tok * (HC * 2560) + col
    tl.store(gv_ptr + out, gv.to(tl.bfloat16), mask=m)
    xn = _gemma_norm(gv, tl.load(wc_ptr + col, mask=m, other=0.0).to(tl.float32), eps)
    tl.store(x_ptr + out, xn.to(tl.bfloat16), mask=m)


_GATE_CHAIN_WARPS = 1  # 478 us per 32K rows at 1 warp, 613 at 4, 1073 at 8


def gate_chain_on() -> bool:
    return os.environ.get(GATE_CHAIN_ENV, "0") == "1"


def gemma_norm_test(x, weight, eps):
    """grouped_gemma_rmsnorm(x, weight, 2560, eps) through this module's order (for the bitwise self-check)."""
    rows = x.numel() // _GROUP
    out = torch.empty_like(x)
    _gemma_norm_test_kernel[(rows,)](
        x, weight, out, eps, NUM_GROUPS=weight.numel() // _GROUP, num_warps=_GATE_CHAIN_WARPS, enable_fp_fusion=False,
    )
    return out


def fused_gate_chain(key, query, value, wk, wq, wc, eps, divide, scale, lower):
    """key, query [T, HC*2560] (row-strided), value [T, 2560] -> (gated_value, its norm_conv) as [T, HC*2560] each."""
    tokens, width = key.shape
    hc = width // _GROUP
    gv = torch.empty((tokens, width), dtype=key.dtype, device=key.device)
    xn = torch.empty_like(gv)
    if tokens:
        _ple_gate_chain_kernel[(tokens * hc,)](
            key, query, value, wk, wq, wc, gv, xn, eps, scale, lower,
            key.stride(0), query.stride(0), value.stride(0),
            HC=hc, DIVIDE=divide, num_warps=_GATE_CHAIN_WARPS, enable_fp_fusion=False,
        )
    return gv, xn
