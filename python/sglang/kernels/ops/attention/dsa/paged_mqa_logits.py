# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable

import torch


def _restore_row_stride(logits: torch.Tensor) -> torch.Tensor:
    """Undo PyTorch's DLPack stride normalization on single-row DeepGEMM logits.

    DeepGEMM returns paged-MQA logits as a row-padded view:
    ``torch.empty(num_rows, aligned_len)[:, :max_len]`` with ``aligned_len``
    256-element (1024-byte) aligned. tvm-ffi builds of DeepGEMM (sgl-deep-gemm
    >= 0.1.x) round-trip that view through DLPack on return, and PyTorch's
    DLPack *exporter* rewrites the stride of every size<2 dim to 1 whenever it
    differs from the packed expectation (pytorch/pytorch#83158). A one-row
    result whose row is actually padded (``max_len % 256 != 0``, e.g. any
    ``model context_len + 4`` page-table width at bs=1 decode capture) therefore
    arrives with ``stride() == (1, 1)`` instead of ``(aligned_len, 1)``, which
    violates the fused top-k v2 kernel ABI (``score_stride % 4 == 0``, enforced
    both in ``dsa_topk_backend._topk_transform_v2_paged`` and by the kernel's
    own RuntimeCheck).

    For ``num_rows <= 1`` the row stride is semantically arbitrary (row 0 is
    the only row ever addressed and ``(num_rows - 1) * stride(0)`` contributes
    nothing to the storage extent), so restoring a 16-byte-aligned value is a
    pure metadata rewrite: same storage, same data pointer, no copy and no
    kernel launch -- trivially CUDA-graph-capture-safe. Multi-row results keep
    their true strides through DLPack (no size<2 dim) and pass through
    untouched.
    """
    if logits.shape[0] <= 1 and logits.stride(0) % 4 != 0:
        width = logits.shape[1]
        logits = logits.as_strided((logits.shape[0], width), ((width + 3) // 4 * 4, 1))
    return logits


def deepgemm_paged_mqa_logits_native(
    fp8_paged_mqa_logits_fn: Callable[..., torch.Tensor],
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    ctx_lens_2d: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_seq_len: int,
    *,
    q_offset: int,
    B: int,
    next_n: int,
) -> torch.Tensor:
    # block_tables[::next_n] de-expands the caller's repeat_interleave without a
    # copy (DeepGEMM only checks `stride(1) == 1`).
    logits = fp8_paged_mqa_logits_fn(
        q_fp8[:q_offset].view(B, next_n, q_fp8.shape[1], q_fp8.shape[2]),
        kv_cache_fp8,
        weights[:q_offset],
        ctx_lens_2d,
        block_tables[::next_n],
        schedule_metadata,
        max_seq_len,
        clean_logits=False,
    )
    return _restore_row_stride(logits)


def deepgemm_paged_mqa_logits_split(
    fp8_paged_mqa_logits_fn: Callable[..., torch.Tensor],
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    ctx_lens_2d: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_seq_len: int,
    *,
    q_offset: int,
) -> torch.Tensor:
    q_fp8 = q_fp8.unsqueeze(1)
    logits = fp8_paged_mqa_logits_fn(
        q_fp8[:q_offset],
        kv_cache_fp8,
        weights[:q_offset],
        ctx_lens_2d,
        block_tables,
        schedule_metadata,
        max_seq_len,
        clean_logits=False,
    )
    return _restore_row_stride(logits)


def aiter_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_seq_len: int,
    *,
    preshuffle: bool,
    kv_block_size: int,
    persistent_schedule: torch.Tensor | None = None,
    next_n: int = 1,
    waves_per_eu: int | None = None,
) -> torch.Tensor:
    """With ``next_n > 1``, rows ``b * next_n + j`` form request ``b``:
    ``seq_lens[b]`` and ``block_tables[b]`` are per request, and row ``j``
    scores columns ``<= seq_lens[b] - next_n + j``. ``waves_per_eu`` overrides
    aiter's workgroups per CU; it only applies with ``persistent_schedule``."""
    from aiter.ops.triton.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

    q_fp8 = q_fp8.view(-1, next_n, q_fp8.shape[1], q_fp8.shape[2])
    batch_size, next_n, _, _ = q_fp8.shape
    logits = torch.empty(
        (batch_size * next_n, max_seq_len),
        device=q_fp8.device,
        dtype=torch.float32,
    )
    deepgemm_fp8_paged_mqa_logits(
        q_fp8,
        kv_cache_fp8,
        weights,
        logits,
        seq_lens,
        block_tables,
        max_seq_len,
        Preshuffle=preshuffle,
        KVBlockSize=kv_block_size,
        # older aiter pins (the gfx1151 image's) have no PersistentSchedule
        **(
            {}
            if persistent_schedule is None
            else {"PersistentSchedule": persistent_schedule}
        ),
        **(
            {}
            if persistent_schedule is None or waves_per_eu is None
            else {"WavePerEU": waves_per_eu}
        ),
    )
    return logits


def aiter_paged_mqa_logits_persistent_schedule(
    seq_lens: torch.Tensor, max_seq_len: int
) -> torch.Tensor:
    """Work table that splits every row's chunks evenly over the grid by its real length
    (one query row per entry of seq_lens); built on the device, so graph-safe."""
    from aiter.ops.triton.pa_mqa_logits import (
        deepgemm_fp8_paged_mqa_logits_persistent_schedule,
    )

    return deepgemm_fp8_paged_mqa_logits_persistent_schedule(
        seq_lens.shape[0], 1, seq_lens, max_seq_len
    )


# gfx950 (MI355X): 256 CUs; workgroup i runs on die (XCD) i % 8.
_GFX950_CUS = 256
_GFX950_DIES = 8
# The grouped work table is measured for 6 draft rows per request, up to 80
# requests, launched at 4 workgroups per CU.
_GROUPED_SCHEDULE_NEXT_N = 6
_GROUPED_SCHEDULE_MAX_REQUESTS = 80
_GROUPED_SCHEDULE_WAVES_PER_EU = 4
# Resident rounds of workgroups that the table's key ranges fill.
_GROUPED_SCHEDULE_ROUNDS = 2


def can_use_aiter_paged_mqa_logits_grouped_schedule(
    num_requests: int, next_n: int
) -> bool:
    """Whether a gfx950 ``next_n`` batch is in the grouped work table's measured
    cells; other batches keep aiter's even split."""
    return (
        next_n == _GROUPED_SCHEDULE_NEXT_N
        and num_requests <= _GROUPED_SCHEDULE_MAX_REQUESTS
    )


def _grouped_schedule_slots(next_n: int) -> int:
    """Key ranges in the grouped work table: its resident rounds of workgroups at
    ``next_n`` rows per range, rounded up to whole dies."""
    workgroups = _GROUPED_SCHEDULE_ROUNDS * _GFX950_CUS * _GROUPED_SCHEDULE_WAVES_PER_EU
    return -(-workgroups // (next_n * _GFX950_DIES)) * _GFX950_DIES


def aiter_paged_mqa_logits_grouped_schedule(
    request_lens: torch.Tensor, max_seq_len: int, next_n: int
) -> tuple[torch.Tensor, int]:
    """Work table for ``aiter_paged_mqa_logits`` with ``next_n > 1`` (gfx950), and the
    ``waves_per_eu`` to launch it with: each request's keys are split by its real
    length, and the ``next_n`` rows that score one key range run on one die, where
    they read the same index-K pages. Call it where
    ``can_use_aiter_paged_mqa_logits_grouped_schedule`` holds.

    aiter's builder balances the ranges but lays the table out range by range, which
    puts the rows of a range on ``next_n`` different dies; the table is regrouped
    here die by die. Built on the device from ``request_lens``, so graph-safe."""
    from aiter.ops.triton.pa_mqa_logits import (
        deepgemm_fp8_paged_mqa_logits_persistent_schedule,
    )

    slots = _grouped_schedule_slots(next_n)
    table = deepgemm_fp8_paged_mqa_logits_persistent_schedule(
        request_lens.shape[0],
        next_n,
        request_lens,
        max_seq_len,
        NumCTAs=slots * next_n,
    )
    # entry [range, row] moves to workgroup ((range // 8) * next_n + row) * 8 + range % 8
    table = (
        table.view(slots // _GFX950_DIES, _GFX950_DIES, next_n, 4)
        .transpose(1, 2)
        .contiguous()
        .view(-1, 4)
    )
    return table, _GROUPED_SCHEDULE_WAVES_PER_EU


def aiter_paged_mqa_logits_verify(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    request_lens: torch.Tensor,
    request_block_tables: torch.Tensor,
    max_seq_len: int,
    *,
    q_offset: int,
    B: int,
    next_n: int,
    kv_block_size: int,
) -> torch.Tensor:
    """Target-verify logits with Q as [B, next_n] rows, so a request's draft rows share
    one pass over its index-K pages.

    Row n of a request scores keys up to its last row's length - next_n + n; the top-k
    bounds every row by its own length."""
    from aiter.ops.triton.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

    logits = torch.empty(
        (q_offset, max_seq_len), device=q_fp8.device, dtype=torch.float32
    )
    deepgemm_fp8_paged_mqa_logits(
        q_fp8[:q_offset].view(B, next_n, q_fp8.shape[1], q_fp8.shape[2]),
        kv_cache_fp8,
        weights[:q_offset],
        logits,
        request_lens,
        request_block_tables,
        max_seq_len,
        Preshuffle=True,
        KVBlockSize=kv_block_size,
        # 4 waves/EU beat the default 2 on MI350X verify; the kernel fits 128 VGPRs
        WavePerEU=4,
    )
    return logits


def cutedsl_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    ctx_lens_1d: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor | None,
    max_seq_len: int,
    *,
    q_offset: int,
    B: int,
    next_n: int,
    is_target_verify: bool,
    dsl_expand_factor: int,
    dsl_atom: int,
    blocksize: int,
    sm_count: int,
    get_paged_mqa_logits_metadata_fn: Callable[..., torch.Tensor],
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsa.cutedsl_paged_mqa_logits import (
        CuteDSLPagedMQALogitsRunner,
    )

    dsl_atom_split = dsl_expand_factor > 1 and next_n == dsl_expand_factor * dsl_atom
    if is_target_verify and dsl_atom_split:
        exp_B = B * dsl_expand_factor
        q_dsl = q_fp8[:q_offset].view(exp_B, dsl_atom, q_fp8.shape[1], q_fp8.shape[2])
        ctx_lens_1d = ctx_lens_1d.repeat_interleave(dsl_expand_factor)
        block_tables_dsl = block_tables[::next_n].repeat_interleave(
            dsl_expand_factor, dim=0
        )
        schedule_metadata = get_paged_mqa_logits_metadata_fn(
            ctx_lens_1d.unsqueeze(-1), blocksize, sm_count
        )
    elif is_target_verify and next_n >= 2:
        # Native single-launch: one task per batch entry (the kernel iterates
        # next_n internally), so the schedule must be built from B-length
        # context lens, not the caller's [B, next_n] or per-token layout.
        q_dsl = q_fp8[:q_offset].view(B, next_n, q_fp8.shape[1], q_fp8.shape[2])
        block_tables_dsl = block_tables[::next_n]
        schedule_metadata = get_paged_mqa_logits_metadata_fn(
            ctx_lens_1d.unsqueeze(-1), blocksize, sm_count
        )
    else:
        q_dsl = q_fp8[:q_offset].unsqueeze(1)
        block_tables_dsl = block_tables[:B]

    return CuteDSLPagedMQALogitsRunner.forward(
        q_dsl,
        kv_cache_fp8.view(torch.uint8),
        weights[:q_offset],
        ctx_lens_1d,
        block_tables_dsl,
        schedule_metadata,
        max_seq_len,
    )
