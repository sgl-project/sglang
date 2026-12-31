# SPDX-License-Identifier: Apache-2.0
"""ReplaySSM speculative verify for Mamba2 SSD mixers (linear draft chain).

FlashInfer's checkpointing SSU computes the verify outputs from the committed
state and appends each draft token's post-conv x, B and processed dt to a ring
on the request's mamba slot; the commit replays the accepted prefix into the
state with ``replayssm_materialize``. Every commit folds, so the ring is empty
before each verify and ``ring_start`` / ``prev_num_accepted_tokens`` stay zero.

Coverage: CUDA with FlashInfer Mamba, BF16 activations, ``dt``/``A``/
``dt_bias``/``D`` tied across head_dim, at most 8 draft tokens (the ring holds
two windows and FlashInfer caps the replay window at 16).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_DRAFT_TOKENS = 8
_pointer_tables: dict[tuple, tuple] = {}


def mamba2_replayssm_ring_len(num_draft_tokens: int) -> int:
    if not 0 < num_draft_tokens <= MAX_DRAFT_TOKENS:
        raise ValueError(
            "Mamba2 ReplaySSM supports 1 to "
            f"{MAX_DRAFT_TOKENS} draft tokens, got {num_draft_tokens}."
        )
    return 2 * num_draft_tokens


def verify_mamba2_replayssm_spec(
    *,
    state: torch.Tensor,
    x_ring: torch.Tensor,
    b_ring: torch.Tensor,
    dt_ring: torch.Tensor,
    cursor: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    out: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    state_batch_indices: torch.Tensor,
) -> None:
    """One layer's verify: ``x`` [reqs, T, HV, V], rings of at least ``2 * T`` rows.

    ``cursor`` is a zero int32 [slots] tensor: the ring start and the count of
    pending accepted rows, both always zero under fold-every-commit.
    """
    from flashinfer.mamba import checkpointing_ssu

    assert x.dtype == torch.bfloat16, x.dtype
    assert 2 * x.shape[1] <= x_ring.shape[2], (x.shape, x_ring.shape)
    checkpointing_ssu(
        state,
        x_ring,
        b_ring,
        dt_ring,
        cursor,
        cursor,
        x,
        dt,
        A,
        B,
        C,
        out,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=True,
        state_batch_indices=state_batch_indices,
        pad_slot_id=-1,
    )


def _layer_table(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    step = t.stride(0) * t.element_size()
    ptrs = [t.data_ptr() + i * step for i in range(t.shape[0])]
    return (
        torch.tensor(ptrs, dtype=torch.int64, device=t.device),
        torch.full((t.shape[0],), t.stride(1), dtype=torch.int64, device=t.device),
    )


def _pointer_tables_for(
    temporal: torch.Tensor,
    x_ring: torch.Tensor,
    b_ring: torch.Tensor,
    dt_ring: torch.Tensor,
    A_by_layer: list[torch.Tensor],
) -> tuple:
    key = tuple(
        (t.data_ptr(), t.dtype, tuple(t.shape), t.stride())
        for t in (temporal, x_ring, b_ring, dt_ring)
    ) + tuple(a.data_ptr() for a in A_by_layer)
    tables = _pointer_tables.get(key)
    if tables is None:
        assert len(A_by_layer) == temporal.shape[0]
        assert all(a.dtype == torch.float32 and a.is_contiguous() for a in A_by_layer)
        a_ptrs = torch.tensor(
            [a.data_ptr() for a in A_by_layer],
            dtype=torch.int64,
            device=temporal.device,
        )
        no_scale = torch.zeros_like(a_ptrs)
        tables = (
            *_layer_table(temporal),
            *_layer_table(x_ring),
            *_layer_table(b_ring),
            *_layer_table(dt_ring),
            a_ptrs,
            no_scale,
            no_scale,
        )
        _pointer_tables[key] = tables
    return tables


def _fold(
    *,
    temporal: torch.Tensor,
    x_ring: torch.Tensor,
    b_ring: torch.Tensor,
    dt_ring: torch.Tensor,
    A_by_layer: list[torch.Tensor],
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    replay_len: torch.Tensor,
    request_indices: torch.Tensor,
) -> None:
    """Write ``src`` advanced by its first ``replay_len`` ring rows into ``dst``.

    All layers in one launch. ``temporal`` [L, slots, HV, V, K]; rings
    [L, slots, HV, R, V], [L, slots, G, R, K] and [L, slots, HV, R];
    ``A_by_layer`` holds each layer's fp32 [HV] ``A``. ``src_slots`` and
    ``dst_slots`` are contiguous int32 [L, reqs]; ``ring_start``,
    ``replay_len`` (at most ``R // 2``) and ``request_indices`` are int32
    [reqs]. A ``dst`` slot of -1 skips the request; ``src`` and ``dst`` may be
    the same slot.
    """
    from flashinfer.mamba import replayssm_materialize

    num_layers, _, num_heads, dim, dstate = temporal.shape
    ring_len = x_ring.shape[3]
    replayssm_materialize(
        *_pointer_tables_for(temporal, x_ring, b_ring, dt_ring, A_by_layer),
        src_slots,
        dst_slots,
        ring_start,
        replay_len,
        request_indices,
        state_dtype=temporal.dtype,
        input_dtype=x_ring.dtype,
        matrixA_dtype=torch.float32,
        dim=dim,
        dstate=dstate,
        num_heads=num_heads,
        heads_per_group=num_heads // b_ring.shape[2],
        max_window=ring_len // 2,
        ring_buffer_len=ring_len,
        dependency_inputs=[x_ring, b_ring, dt_ring],
        dependency_outputs=[temporal],
    )


@triton.jit
def _commit_fold_args_kernel(
    slots_ptr,
    last_ptr,
    track_ptr,
    steps_ptr,
    args_ptr,
    num_reqs,
    num_layers,
    max_window,
    HAS_TRACK: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    req = tl.program_id(0)
    layers = tl.arange(0, BLOCK_L)
    in_layer = layers < num_layers
    tail = args_ptr + 2 * num_layers * num_reqs
    last = tl.load(last_ptr + req).to(tl.int32)
    working = tl.where(last >= 0, tl.load(slots_ptr + req).to(tl.int32), -1)
    tl.store(args_ptr + layers * num_reqs + req, working, mask=in_layer)
    tl.store(tail + req, tl.minimum(tl.maximum(last + 1, 0), max_window))
    tl.store(tail + 2 * num_reqs + req, 0)
    tl.store(tail + 3 * num_reqs + req, req)
    if HAS_TRACK:
        steps = tl.load(steps_ptr + req).to(tl.int32)
        tracked = (working >= 0) & (steps >= 0) & (steps <= last)
        track = tl.where(tracked, tl.load(track_ptr + req).to(tl.int32), -1)
        tl.store(
            args_ptr + (num_layers + layers) * num_reqs + req, track, mask=in_layer
        )
        tl.store(
            tail + num_reqs + req, tl.minimum(tl.maximum(steps + 1, 0), max_window)
        )
        tl.store(tail + 4 * num_reqs + req, tl.where(tracked, steps, -1))


def commit_mamba2_replayssm_after_verify(
    *,
    spec_state,
    A_by_layer: list[torch.Tensor],
    state_batch_indices: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
) -> None:
    """Fold the accepted SSM steps and roll back conv from the verify windows.

    A track slot receives the SSM state and conv window after
    ``mamba_steps_to_track`` when that step was accepted for a live slot; the
    SSM state is replayed from the pre-commit working state.
    """
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        scatter_conv_windows_after_mtp_verify,
    )

    num_reqs = state_batch_indices.shape[0]
    if num_reqs == 0:
        return
    temporal = spec_state.temporal
    num_layers = temporal.shape[0]
    has_track = mamba_track_indices is not None
    assert not has_track or mamba_steps_to_track is not None
    args = torch.empty(
        (2 * num_layers + 5, num_reqs), dtype=torch.int32, device=temporal.device
    )
    slots = state_batch_indices.contiguous()
    last = last_correct_step_indices.contiguous()
    _commit_fold_args_kernel[(num_reqs,)](
        slots,
        last,
        mamba_track_indices.contiguous() if has_track else slots,
        mamba_steps_to_track.contiguous() if has_track else last,
        args,
        num_reqs,
        num_layers,
        spec_state.replayssm_rawv.shape[3] // 2,
        HAS_TRACK=has_track,
        BLOCK_L=triton.next_power_of_2(num_layers),
    )
    working, track_dst = args[:num_layers], args[num_layers : 2 * num_layers]
    working_len, track_len, ring_start, request_indices, track_steps = args[
        2 * num_layers :
    ]
    rings = dict(
        temporal=temporal,
        x_ring=spec_state.replayssm_rawv,
        b_ring=spec_state.replayssm_rawk,
        dt_ring=spec_state.replayssm_g,
        A_by_layer=A_by_layer,
        ring_start=ring_start,
        request_indices=request_indices,
    )
    if has_track:
        _fold(**rings, src_slots=working, dst_slots=track_dst, replay_len=track_len)
    _fold(**rings, src_slots=working, dst_slots=working, replay_len=working_len)
    scatter_conv_windows_after_mtp_verify(
        spec_state,
        slots,
        last,
        mamba_track_indices,
        track_steps if has_track else None,
    )
