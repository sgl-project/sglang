"""Jet recurrence with one indexed prefix snapshot per prefill sequence."""

# Adapted from the FLA gated delta rule recurrence.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_update,
)
from sglang.kernels.ops.attention.fla.op import exp
from sglang.kernels.ops.attention.fla.utils import custom_device_ctx


@triton.jit
def _jet_recurrent_prefill(
    query,
    key,
    value,
    decay,
    beta,
    output,
    state_pool,
    state_slots,
    starts,
    snapshot,
    chunk_indices,
    pool_stride: tl.constexpr,
    chunk_size: tl.constexpr,
    scale: tl.constexpr,
    heads: tl.constexpr,
    key_dim: tl.constexpr,
    value_dim: tl.constexpr,
    key_block: tl.constexpr,
    value_block: tl.constexpr,
    normalize_qk: tl.constexpr,
):
    row_head = tl.program_id(1)
    row, head = row_head // heads, row_head % heads
    start = tl.load(starts + row).to(tl.int64)
    end = tl.load(starts + row + 1).to(tl.int64)
    slot = tl.load(state_slots + row).to(tl.int64)
    track_step = tl.load(chunk_indices + row) * chunk_size

    keys = tl.arange(0, key_block)
    values = tl.program_id(0) * value_block + tl.arange(0, value_block)
    key_mask, value_mask = keys < key_dim, values < value_dim
    state_mask = value_mask[:, None] & key_mask[None, :]
    offsets = values[:, None] * key_dim + keys[None, :]
    pool_offsets = slot * pool_stride + head * value_dim * key_dim + offsets
    snapshot_offsets = row_head.to(tl.int64) * value_dim * key_dim + offsets

    state = tl.load(state_pool + pool_offsets, mask=state_mask & (slot >= 0), other=0)
    state = state.to(tl.float32)
    if track_step == 0:
        tl.store(snapshot + snapshot_offsets, state, mask=state_mask)

    for step in range(end - start):
        token_head = (start + step) * heads + head
        key_offsets = token_head * key_dim + keys
        value_offsets = token_head * value_dim + values
        q = tl.load(query + key_offsets, mask=key_mask, other=0).to(tl.float32)
        k = tl.load(key + key_offsets, mask=key_mask, other=0).to(tl.float32)
        v = tl.load(value + value_offsets, mask=value_mask, other=0).to(tl.float32)
        g = tl.load(decay + token_head).to(tl.float32)
        b = tl.load(beta + token_head).to(tl.float32)
        if normalize_qk:
            q = q / tl.sqrt(tl.sum(q * q) + 1e-6)
            k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
        q = q * scale
        state *= exp(g)
        v -= tl.sum(state * k[None, :], 1)
        v *= b
        state += v[:, None] * k[None, :]
        tl.store(output + value_offsets, tl.sum(state * q[None, :], 1), mask=value_mask)

        if step + 1 == track_step:
            tl.store(snapshot + snapshot_offsets, state, mask=state_mask)

    tl.store(state_pool + pool_offsets, state, mask=state_mask & (slot >= 0))


def jet_recurrent_update(
    q,
    k,
    v,
    g,
    beta,
    *,
    initial_state_source,
    initial_state_indices,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=True,
    h_track_buf=None,
    track_chunk_idx=None,
    track_chunk_size=64,
):
    """Update Jet state and optionally store a chunk-boundary state per row."""
    if (h_track_buf is None) != (track_chunk_idx is None):
        raise ValueError("The state snapshot buffer and chunk indices must be paired.")
    if h_track_buf is None:
        return fused_recurrent_gated_delta_rule_update(
            q,
            k,
            v,
            g,
            beta,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    if cu_seqlens is None:
        raise ValueError("Jet prefix snapshots require prefill sequence offsets.")
    num_seqs = len(cu_seqlens) - 1
    heads, key_dim = k.shape[-2:]
    value_dim = v.shape[-1]
    output = torch.empty_like(v, memory_format=torch.contiguous_format)
    value_block = min(triton.next_power_of_2(value_dim), 8)
    grid = (triton.cdiv(value_dim, value_block), num_seqs * heads)
    with custom_device_ctx(q.device.index):
        _jet_recurrent_prefill[grid](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.contiguous(),
            beta.contiguous(),
            output,
            initial_state_source,
            initial_state_indices.contiguous(),
            cu_seqlens.contiguous(),
            h_track_buf,
            track_chunk_idx.contiguous(),
            initial_state_source.stride(0),
            track_chunk_size,
            key_dim**-0.5,
            heads,
            key_dim,
            value_dim,
            triton.next_power_of_2(key_dim),
            value_block,
            use_qk_l2norm_in_kernel,
            num_warps=1,
            num_stages=3,
        )
    return output
