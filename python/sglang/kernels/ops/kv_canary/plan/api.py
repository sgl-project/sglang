from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.kv_canary._dispatch import use_torch_reference
from sglang.kernels.ops.kv_canary.plan.entries_kernel import (
    launch_plan_entries_kernel,
)
from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
    _PLAN_BS_BLOCK_SIZE,
    launch_plan_offsets_kernel,
)
from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.kernels.ops.kv_canary.write import WritePlan


def launch_canary_plan_kernels(
    *,
    verify_plan_out: VerifyPlan,
    write_plan_out: WritePlan,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    out_cache_loc: torch.Tensor,
    write_rows_out: torch.Tensor,
    swa_window_size: int,
    id_table: Optional[torch.Tensor],
    id_table_unit: int,
    num_label_rows: int,
    verify_capacity: int,
    req_to_verify_expected_tokens: Optional[torch.Tensor],
    req_to_verify_expected_tokens_valid_lens: Optional[torch.Tensor],
    kv_token_id_vs_position_offset: int,
) -> None:
    """Resolve one band's rows for a forward: fill verify_plan_out, write_plan_out and write_rows_out
    from normalized canary plan inputs. The head, tail and canary info read these, never the request
    or id table, so a scheduler that rewrites those tables after this returns cannot change what they
    check.

    **Resolving an id.** A request-table id names this band's label row
    ``id_table[id // id_table_unit] * id_table_unit + id % id_table_unit`` (the id itself when
    ``id_table`` is None). An id outside the table, a table entry <= 0 (the padding row: a window's
    evicted rows, a page map's sink) or a row outside ``[1, num_label_rows)`` resolves to none.

    For each req r with req_pool_indices[r] != 0 (0 = padding sentinel):

    - **Verify entries**: one per pos in [window_start, prefix_lens[r]), where window_start = max(0,
      prefix_lens[r] - swa_window_size) if SWA else 0. slot_idx = the row of
      req_to_token[req_pool_indices[r], pos], or UNBOUND_ROW when it resolves to none, which the verify
      kernel reports. prev_slot_idx = the row of req_to_token[req_pool_indices[r], pos-1] for pos > 0
      (SWA windows do NOT reset the chain), 0 when it resolves to none (the evicted row before a window,
      or a required row its own entry reports; the chain check is skipped), -1 at pos 0 (the anchor).
      Expected-token gather: when ``req_to_verify_expected_tokens`` is supplied, ``expected_input_id =
      req_to_verify_expected_tokens[rp, pos + kv_token_id_vs_position_offset]`` when ``0 <= pos +
      kv_token_id_vs_position_offset < req_to_verify_expected_tokens_valid_lens[r]``, else the ``-1``
      sentinel (which the verify kernel treats as "skip token-id check").
    - **Write metadata** (when extend_seq_lens[r] > 0): contribute extend_seq_lens[r] to the per-req
      write count (for write_offsets cumsum). Per-req chain seed = the row of
      req_to_token[req_pool_indices[r], prefix_lens[r]-1] (UNBOUND_ROW when it resolves to none, which
      the head's write kernel reports), or -1 if prefix_lens[r] == 0. Token ids and positions are NOT
      materialized here — launch_canary_write_kernel reads them from the forward's inputs via
      write_offsets.
    - **New rows**: write_rows_out[i] = the row of out_cache_loc[i] for every write entry i, or
      UNBOUND_ROW, which the head reports and neither pass writes.

    Args:
        verify_plan_out: Pre-allocated VerifyPlan; filled in-place.
        write_plan_out: Pre-allocated WritePlan; filled in-place.
        req_pool_indices: Per-row ReqToTokenPool row index, shape [bs], int64. 0 is the padding sentinel.
        prefix_lens: Per-req prefix length already written before this step, shape [bs], int64.
        extend_seq_lens: Per-req tokens being written this step, shape [bs], int64.
        req_to_token: ReqToTokenPool.req_to_token; request-table ids, shape [max_reqs, max_seq_len], int32.
        out_cache_loc: Request-table ids of the rows this forward writes, flattened across reqs in
            write_offsets order, shape [num_tokens], int64.
        write_rows_out: Output label row per write entry, shape [>= num_tokens], int64.
        swa_window_size: 0 for the FULL canary group; positive window length for the SWA group.
        id_table: The band's id table, shape [table_len], int64, or None when its rows are the ids.
            Required (non-None) iff swa_window_size > 0.
        id_table_unit: Request-table ids per table entry: 1 for a window table, the page size for a
            page map.
        num_label_rows: The band's label rows; a resolved row must fall in [1, num_label_rows).
        verify_capacity: Length of verify_plan_out.verify_*; on overflow the offsets kernel clears
            verify_enable and plan_entries skips the scatter.
        req_to_verify_expected_tokens: Optional source-of-truth token pool, shape [max_reqs, max_context_len],
            int32. When supplied, the plan kernel gathers expected_input_id for each verify entry from
            ``[rp, pos + kv_token_id_vs_position_offset]``; when None, every entry gets the ``-1`` sentinel.
        req_to_verify_expected_tokens_valid_lens: Per-req snapshot length on ``req_to_verify_expected_tokens``,
            shape [bs], int64. Required iff ``req_to_verify_expected_tokens`` is set. Reads past
            ``valid_lens[r]`` skip the gather (emit ``-1``) — this is what makes the plan kernel correct in the
            presence of EAGLE draft / verify positions written past the committed history, and across pool
            rows recycled from a longer previous owner whose stale tail still lives at high indices.
        kv_token_id_vs_position_offset: Per-buffer-group logical-position offset applied to ``pos`` before
            indexing ``req_to_verify_expected_tokens``. 0 for target pools; +1 for EAGLE draft.

    Implementation:
        - Two sub-kernels launched in sequence:
          1. Triton ``_plan_offsets_kernel`` (1-D grid ``(1,)``, single program over all ``bs`` reqs):
             computes verify_count = (prefix_lens - window_start) and write_count = extend_seq_lens (both
             0 if rp == 0 padding), resolves each req's seed row, runs block-level cumsum
             (``tl.cumsum``) to produce verify_offsets[_PLAN_BS_BLOCK_SIZE + 1] and
             write_plan_out.write_offsets[write_req_capacity + 1] in-place; scatters write_seed slots;
             writes scalar totals ``verify_plan_out.verify_num_valid`` and
             ``write_plan_out.write_num_valid_reqs``.
          2. CUDA ``plan_entries_persistent_kernel`` (1-D persistent grid sized to ``num_sms *
             kBlocksPerSm`` blocks of ``kBlockSize`` threads), wrapped by Python
             ``launch_plan_entries_kernel``: grid-strides over the write entries, resolving each new
             row, then over ``tid ∈ [0, total_verify)``, locating each entry's req via ``find_req_id``
             (binary search on verify_offsets) and resolving its row and predecessor.
        - All output tensors are addressed at addresses baked into the cuda-graph capture.

    Calling contract:
        - Pure side-effect; no host work, no D2H.
        - Safe in cuda-graph capture; caller refills all input tensors in-place before replay.
          The reference path is not (host work, D2H) and must not be launched under capture.
        - The wrapper launches the plan sub-kernels needed to fill both plans end-to-end.
        - Padding rows contribute zero entries.

    Pinned by Python reference
    :func:`sglang.kernels.ops.kv_canary.plan_ref.launch_canary_plan_kernels_torch_reference`; both the Triton
    offsets kernel and the CUDA JIT entries kernel must match byte-for-byte.
    """
    # SWA plans are meaningless without the window's id table (entries would carry
    # full-pool ids), so this is a cross-backend contract, not a CUDA-only guard.
    # Enforce it before dispatching: the torch reference does not re-check, so
    # leaving it below the early-return would silently skip it.
    if swa_window_size > 0 and id_table is None:
        raise ValueError(
            "kv-canary: launch_canary_plan_kernels requires id_table when swa_window_size > 0"
        )
    if int(write_rows_out.shape[0]) < int(out_cache_loc.shape[0]):
        raise ValueError(
            f"kv-canary: write_rows_out holds {int(write_rows_out.shape[0])} rows for "
            f"{int(out_cache_loc.shape[0])} tokens"
        )

    if use_torch_reference(verify_plan_out.verify_slot_indices.device):
        from sglang.kernels.ops.kv_canary.plan_ref import (
            launch_canary_plan_kernels_torch_reference,
        )

        launch_canary_plan_kernels_torch_reference(
            verify_plan_out=verify_plan_out,
            write_plan_out=write_plan_out,
            req_pool_indices=req_pool_indices,
            prefix_lens=prefix_lens,
            extend_seq_lens=extend_seq_lens,
            req_to_token=req_to_token,
            out_cache_loc=out_cache_loc,
            write_rows_out=write_rows_out,
            swa_window_size=swa_window_size,
            id_table=id_table,
            id_table_unit=id_table_unit,
            num_label_rows=num_label_rows,
            verify_capacity=verify_capacity,
            req_to_verify_expected_tokens=req_to_verify_expected_tokens,
            req_to_verify_expected_tokens_valid_lens=req_to_verify_expected_tokens_valid_lens,
            kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
        )
        return

    bs = int(req_pool_indices.shape[0])
    if bs > _PLAN_BS_BLOCK_SIZE:
        raise ValueError(
            f"kv-canary: launch_canary_plan_kernels supports at most bs={_PLAN_BS_BLOCK_SIZE} reqs per launch, "
            f"got bs={bs}. Bump _PLAN_BS_BLOCK_SIZE if real workloads need this."
        )
    device = verify_plan_out.verify_slot_indices.device
    verify_offsets_scratch = verify_plan_out.offsets
    if verify_offsets_scratch is None:
        verify_offsets_scratch = torch.empty(bs + 1, dtype=torch.int64, device=device)

    plan_verify_capacity = int(verify_plan_out.verify_slot_indices.shape[0])
    if verify_capacity != plan_verify_capacity:
        raise ValueError(
            f"kv-canary: launch_canary_plan_kernels verify_capacity={verify_capacity} does not match "
            f"verify_plan_out.verify_slot_indices.shape[0]={plan_verify_capacity}"
        )

    if write_plan_out.write_offsets.shape[0] > bs + 1:
        write_plan_out.write_offsets[bs + 1 :].zero_()

    launch_plan_offsets_kernel(
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        extend_seq_lens=extend_seq_lens,
        req_to_token=req_to_token,
        id_table=id_table,
        id_table_unit=id_table_unit,
        num_label_rows=num_label_rows,
        out_verify_offsets_scratch=verify_offsets_scratch,
        out_write_offsets=write_plan_out.write_offsets,
        out_write_seed_slot_indices=write_plan_out.write_seed_slot_indices,
        out_verify_num_valid=verify_plan_out.verify_num_valid,
        out_verify_enable=verify_plan_out.enable,
        out_write_num_valid_reqs=write_plan_out.write_num_valid_reqs,
        observations=write_plan_out.observations,
        num_tokens=int(out_cache_loc.numel()),
        swa_window_size=int(swa_window_size),
        verify_capacity=verify_capacity,
    )

    launch_plan_entries_kernel(
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        req_to_token=req_to_token,
        id_table=id_table,
        id_table_unit=id_table_unit,
        num_label_rows=num_label_rows,
        verify_offsets_scratch=verify_offsets_scratch,
        verify_enable=verify_plan_out.enable,
        req_to_verify_expected_tokens=req_to_verify_expected_tokens,
        req_to_verify_expected_tokens_valid_lens=req_to_verify_expected_tokens_valid_lens,
        write_offsets=write_plan_out.write_offsets,
        out_cache_loc=out_cache_loc,
        out_verify_slot_indices=verify_plan_out.verify_slot_indices,
        out_verify_expected_tokens=verify_plan_out.verify_expected_tokens,
        out_verify_expected_positions=verify_plan_out.verify_expected_positions,
        out_verify_prev_slot_indices=verify_plan_out.verify_prev_slot_indices,
        out_write_rows=write_rows_out,
        kv_token_id_vs_position_offset=int(kv_token_id_vs_position_offset),
        swa_window_size=int(swa_window_size),
    )
