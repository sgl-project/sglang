# SPDX-License-Identifier: Apache-2.0
"""KDA speculative verify on TensorRT-LLM's Rubin kernel (SM107), lagged-state protocol.

The verify kernel (``rubin_kda_mtp``) replays the previous round's accepted drafts, verifies the
``1 + num_spec`` new rows and commits the recurrent state and the conv window after row 0. Rows
``1..num_spec`` stay pending in per-slot caches; ``pending[slot]`` says how many of them the next
verify replays. Between rounds ``temporal[slot]`` and ``conv[slot]`` therefore lag the request by
``pending[slot]`` tokens. The commit only records ``pending`` and, for extra_buffer tracking,
materializes the state after the tracked row into the track slot.

The pending caches are views into the ReplaySSM ring of the same pool (unused on this path):
    rawk  [L, S, H, R, K] bf16 -> k_cache [L, S, M, H*K]  + ct_q [L, S, H*K, M]
    rawv  [L, S, H, R, V] bf16 -> v_cache [L, S, M, H*V]  + ct_k [L, S, H*K, M]
    g     [L, S, H, R, K] fp32 -> g_cache [L, S, M, H*K]  + (as bf16) ct_v, beta [L, S, M, H]
which fits when the ring length R >= 2 * M.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class RubinPendingCaches(NamedTuple):
    k_cache: torch.Tensor  # [L, S, M, H*K] bf16, normalized k
    g_cache: torch.Tensor  # [L, S, M, H*K] fp32, log-decay gate
    v_cache: torch.Tensor  # [L, S, M, H*V] bf16, SiLU'd conv v
    beta_cache: torch.Tensor  # [L, S, M, H] bf16, sigmoid beta
    ct_q: torch.Tensor  # [L, S, H*K, M] bf16, raw conv inputs
    ct_k: torch.Tensor
    ct_v: torch.Tensor

    def layer(self, i: int) -> "RubinPendingCaches":
        return RubinPendingCaches(*(t[i] for t in self))


def _view(base: torch.Tensor, size, inner_stride, offset: int) -> torch.Tensor:
    layers, slots = base.shape[:2]
    return base.as_strided(
        (layers, slots) + tuple(size),
        (base.stride(0), base.stride(1)) + tuple(inner_stride),
        base.storage_offset() + offset,
    )


def rubin_pending_caches(
    rawk: torch.Tensor, rawv: torch.Tensor, ring_g: torch.Tensor, num_spec: int
) -> RubinPendingCaches:
    """Alias the TRT-format pending caches onto the ReplaySSM ring tensors (see module doc)."""
    _, _, H, R, K = rawk.shape
    M, D = num_spec, H * K
    for t, dtype in ((rawk, torch.bfloat16), (rawv, torch.bfloat16), (ring_g, torch.float32)):
        if t.dtype != dtype or t.shape[2:] != (H, R, K) or not t.is_contiguous():
            raise ValueError(f"unexpected ring {tuple(t.shape)} {t.dtype}")
    h_pad = (H + 7) // 8 * 8
    if 2 * M * D > H * R * K or 3 * M * D + M * h_pad > 2 * H * R * K:
        raise ValueError(f"ReplaySSM ring length {R} too short for {M} pending drafts")
    g16 = ring_g.view(torch.bfloat16)
    return RubinPendingCaches(
        k_cache=_view(rawk, (M, D), (D, 1), 0),
        g_cache=_view(ring_g, (M, D), (D, 1), 0),
        v_cache=_view(rawv, (M, D), (D, 1), 0),
        beta_cache=_view(g16, (M, H), (h_pad, 1), 3 * M * D),
        ct_q=_view(rawk, (D, M), (1, D), M * D),
        ct_k=_view(rawv, (D, M), (1, D), M * D),
        ct_v=_view(g16, (D, M), (1, D), 2 * M * D),
    )


def rubin_kda_verify(
    *,
    x_q, x_k, x_v, w_q, w_k, w_v, conv_state, g, beta, A_log, dt_bias, recurrent_state,
    caches: RubinPendingCaches, slots, pending, num_spec, lower_bound, scale,
    onorm_gate, onorm_weight, onorm_eps,
):
    """One layer's verify. ``conv_state`` is the packed ``[S, W-1, q|k|v]`` pool view;
    ``slots`` int32 per request; the kernel runs padded rows (-1) on the padding slot 0, ``pending[0] == 0``."""
    from sglang.kernels.ops.attention.linear.rubin_kda_mtp.rubin_kda_mtp_ops import (
        kda_mtp_decode_impl,
    )

    dq, dk = w_q.shape[0], w_k.shape[0]
    cs_q, cs_k, cs_v = conv_state.split([dq, dk, w_v.shape[0]], dim=-1)
    return kda_mtp_decode_impl(
        x_q=x_q, x_k=x_k, x_v=x_v, w_q=w_q, w_k=w_k, w_v=w_v,
        cs_q=cs_q.transpose(1, 2), cs_k=cs_k.transpose(1, 2), cs_v=cs_v.transpose(1, 2),
        ct_q=caches.ct_q, ct_k=caches.ct_k, ct_v=caches.ct_v,
        g=g, beta=beta, A_log=A_log, dt_bias=dt_bias, recurrent_state=recurrent_state,
        k_cache=caches.k_cache, g_cache=caches.g_cache, v_cache=caches.v_cache,
        beta_cache=caches.beta_cache, ssm_state_indices=slots, num_spec=num_spec,
        num_accepted_tokens=pending, lower_bound=lower_bound, scale=scale,
        onorm_g=onorm_gate, onorm_weight=onorm_weight, onorm_eps=onorm_eps,
        quantize_output=False,
    )


@triton.jit
def _track_state_kernel(
    state, k_cache, g_cache, v_cache, beta_cache,
    slots, track_slots, track_steps,
    s_lay, s_slot, k_lay, k_slot, k_row, g_lay, g_slot, g_row,
    v_lay, v_slot, v_row, b_lay, b_slot, b_row,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
):
    i_n = tl.program_id(0)
    i_lh = tl.program_id(1)
    ts = tl.load(track_steps + i_n).to(tl.int32)
    dst = tl.load(track_slots + i_n).to(tl.int64)
    if ts < 0 or dst < 0:
        return
    slot = tl.load(slots + i_n).to(tl.int64)
    lay = (i_lh // H).to(tl.int64)
    h = i_lh % H
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    p_s = state + lay * s_lay + h * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_s + slot * s_slot)
    # Pending row t is window row t + 1; the state after window row ts replays rows 0..ts-1.
    for t in range(ts):
        b_k = tl.load(k_cache + lay * k_lay + slot * k_slot + t * k_row + h * K + o_k).to(tl.float32)
        b_g = tl.load(g_cache + lay * g_lay + slot * g_slot + t * g_row + h * K + o_k)
        b_v = tl.load(v_cache + lay * v_lay + slot * v_slot + t * v_row + h * V + o_v).to(tl.float32)
        b_beta = tl.load(beta_cache + lay * b_lay + slot * b_slot + t * b_row + h).to(tl.float32)
        b_h *= tl.exp(b_g)[None, :]
        b_v = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))
        b_h += b_v[:, None] * b_k[None, :]
    tl.store(p_s + dst * s_slot, b_h)


@triton.jit
def _track_conv_kernel(
    conv, ct_q, ct_k, ct_v, slots, track_slots, track_steps,
    c_lay, c_slot, c_col, t_lay, t_slot, tv_lay, tv_slot, t_col,
    DQ: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, WIN: tl.constexpr, BLOCK: tl.constexpr,
):
    i_n = tl.program_id(0)
    lay = tl.program_id(1).to(tl.int64)
    i_b = tl.program_id(2)
    ts = tl.load(track_steps + i_n).to(tl.int32)
    dst = tl.load(track_slots + i_n).to(tl.int64)
    if ts < 0 or dst < 0:
        return
    slot = tl.load(slots + i_n).to(tl.int64)
    o = i_b * BLOCK + tl.arange(0, BLOCK)
    mask = o < DQ + DK + DV
    oq = tl.where(o < DQ, o, 0)
    ok = tl.where((o >= DQ) & (o < DQ + DK), o - DQ, 0)
    ov = tl.where(o >= DQ + DK, o - DQ - DK, 0)
    for w in tl.static_range(WIN):
        src = ts + w
        if src < WIN:
            x = tl.load(conv + lay * c_lay + slot * c_slot + src * c_col + o, mask=mask)
        else:
            col = (src - WIN) * t_col
            tail = lay * t_lay + slot * t_slot + col
            xq = tl.load(ct_q + tail + oq, mask=mask & (o < DQ))
            xk = tl.load(ct_k + tail + ok, mask=mask & (o >= DQ) & (o < DQ + DK))
            xv = tl.load(ct_v + lay * tv_lay + slot * tv_slot + col + ov, mask=mask & (o >= DQ + DK))
            x = tl.where(o < DQ, xq, tl.where(o < DQ + DK, xk, xv))
        tl.store(conv + lay * c_lay + dst * c_slot + w * c_col + o, x, mask=mask)


def commit_kda_rubin_after_verify(
    *,
    temporal: torch.Tensor,  # [L, S, H, V, K] fp32
    conv: torch.Tensor,  # [L, S, W-1, q|k|v]
    caches: RubinPendingCaches,  # all-layer views
    pending: torch.Tensor,  # [S + 1] int32, slot-indexed; [-1] is a dummy for slot -1
    state_batch_indices: torch.Tensor,  # [B] slot per request (-1 = none)
    accept_lens: torch.Tensor,  # [B] accepted rows incl. row 0
    mamba_track_indices: torch.Tensor | None = None,  # [B] track slot (-1 = none)
    mamba_steps_to_track: torch.Tensor | None = None,  # [B] window row to snapshot (-1 = none)
) -> None:
    """Record each request's pending drafts; snapshot tracked rows into their track slots."""
    if mamba_track_indices is not None and mamba_steps_to_track is not None:
        L, _, H, V, K = temporal.shape
        B = state_batch_indices.shape[0]
        kc, gc, vc, bc = caches.k_cache, caches.g_cache, caches.v_cache, caches.beta_cache
        _track_state_kernel[(B, L * H)](
            temporal, kc, gc, vc, bc,
            state_batch_indices, mamba_track_indices, mamba_steps_to_track,
            temporal.stride(0), temporal.stride(1),
            kc.stride(0), kc.stride(1), kc.stride(2),
            gc.stride(0), gc.stride(1), gc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            bc.stride(0), bc.stride(1), bc.stride(2),
            H=H, K=K, V=V, num_warps=8,
        )
        win, dim = conv.shape[-2:]
        dq, dk = caches.ct_q.shape[2], caches.ct_k.shape[2]
        block = 1024
        _track_conv_kernel[(B, L, triton.cdiv(dim, block))](
            conv, caches.ct_q, caches.ct_k, caches.ct_v,
            state_batch_indices, mamba_track_indices, mamba_steps_to_track,
            conv.stride(0), conv.stride(1), conv.stride(2),
            caches.ct_q.stride(0), caches.ct_q.stride(1),
            caches.ct_v.stride(0), caches.ct_v.stride(1), caches.ct_q.stride(3),
            DQ=dq, DK=dk, DV=dim - dq - dk, WIN=win, BLOCK=block,
        )
    pending[state_batch_indices.long()] = (accept_lens - 1).to(torch.int32)
