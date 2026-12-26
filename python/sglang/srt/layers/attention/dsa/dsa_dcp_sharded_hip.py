"""DSA under DCP on ROCm: the indexer top-k as the exact merge of
``dsa_dcp_sharded`` over the group all-gather, without multicast or the v2 plan,
and the prefill gather of every request's cache rows."""

from typing import Optional

import torch
import triton

from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
    _candidates_to_slots_kernel,
    _gather_candidates_kernel,
    _pack_candidates_kernel,
    dcp_global_slots_localized_hip,
    dcp_local_candidates_hip,
    supports_dcp_topk_hip,
)
from sglang.srt.runtime_context import get_parallel


def _local_candidates(
    logits: torch.Tensor, local_lens: torch.Tensor, topk: int
) -> torch.Tensor:
    # sgl-kernel's HIP top-k emits local positions (-1 padded); ties resolve in
    # its own order rather than by position as the CUDA v2 kernel does.
    from sgl_kernel import fast_topk_v2

    parallel = get_parallel()
    rows = local_lens.shape[0]
    out = torch.empty((rows, topk, 2), dtype=torch.int32, device=local_lens.device)
    if rows == 0:
        return out
    if logits.shape[1] == 0:
        out[..., 1] = -1
        return out
    local_idx = fast_topk_v2(logits, local_lens.to(torch.int32), topk)
    _pack_candidates_kernel[(rows,)](
        logits,
        logits.stride(0),
        local_idx,
        out,
        WORLD=parallel.attn_dcp_size,
        RANK=parallel.attn_dcp_rank,
        TOPK=topk,
    )
    return out


class DcpTopKHip:
    """ROCm's DCP top-k in ``dsa_dcp_sharded``'s fused top-k slot: local select,
    exchange and exact merge, then this rank's slots compacted with their counts,
    as ``DcpFusedTopK`` returns them. Any row count and context length."""

    def __init__(self, page_size: int):
        self.page_size = page_size

    def usable(self, rows: int) -> bool:
        return True

    def __call__(
        self,
        logits: torch.Tensor,
        local_lens: torch.Tensor,
        global_lens: torch.Tensor,
        page_table: torch.Tensor,
        slots: torch.Tensor,
        out_len: torch.Tensor,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
            dcp_localize_compact,
        )

        parallel = get_parallel()
        world = parallel.attn_dcp_size
        span = self.page_size * world
        global_lens = global_lens.to(torch.int32)
        if (
            supports_dcp_topk_hip(slots.shape[1], world)
            and out_len.dtype == torch.int32
        ):
            # only the scores travel: every rank selects the same winners from them and
            # compacts its own into slots in the same launch
            scores, positions = dcp_local_candidates_hip(
                logits, local_lens, world=world, rank=parallel.attn_dcp_rank
            )
            return dcp_global_slots_localized_hip(
                parallel.dcp_group.all_gather(scores, dim=0),
                positions,
                global_lens,
                page_table,
                slots,
                out_len,
                span=span,
                world=world,
                rank=parallel.attn_dcp_rank,
            )
        dcp_global_topk(logits, local_lens, global_lens, page_table, slots, span)
        return dcp_localize_compact(slots, out_len)[0]


def dcp_global_topk(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    span: int,
) -> torch.Tensor:
    """``dsa_dcp_sharded.dcp_global_topk`` into ``out`` for non-empty rows.

    The global top-k is the top-k of the ranks' local top-k candidates, so it selects
    over those (WORLD * topk per row) instead of a context-wide dense buffer."""
    from sgl_kernel import fast_topk_v2

    parallel = get_parallel()
    world = parallel.attn_dcp_size
    rows, topk = out.shape
    candidates = _local_candidates(logits, local_lens, topk)
    # AITER's custom all-gather takes float dtypes only; the int32 (score bits,
    # position) pairs travel bit-exact as float32, else they would go to RCCL.
    gathered = parallel.dcp_group.all_gather(candidates.view(torch.float32), dim=0)
    gathered = gathered.view(torch.int32)
    num_candidates = world * topk
    scores = torch.empty(
        (rows, num_candidates), dtype=torch.float32, device=logits.device
    )
    positions = torch.empty_like(scores, dtype=torch.int32)
    lengths = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    block = 1024
    _gather_candidates_kernel[(gathered.shape[0], triton.cdiv(topk, block))](
        gathered,
        rows,
        global_lens,
        scores,
        positions,
        lengths,
        WORLD=world,
        TOPK=topk,
        BLOCK=block,
    )
    selected = fast_topk_v2(scores, lengths, topk)
    _candidates_to_slots_kernel[(rows,)](
        selected,
        positions,
        page_table,
        page_table.stride(0),
        out,
        span,
        NUM_CANDIDATES=num_candidates,
        TOPK=topk,
    )
    return out


# (seq_lens, dcp_size, dcp_rank, device) -> plan; every layer of a batch reuses its batch's plan
_REQUEST_ROWS_PLAN: dict = {}


def request_rows_plan(
    seq_lens_cpu: torch.Tensor, dcp_size: int, dcp_rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Index maps of the DCP prefill gather (positions from 0, one-token interleave).

    Every rank sends ceil(seq_len / dcp_size) slots per request. Returns
    ``send``: this rank's local row for each slot (pad slots read row 0),
    ``recv``: the all-gathered row of each request position, request after
    request, and the slot count per rank.
    """
    key = (tuple(seq_lens_cpu.tolist()), dcp_size, dcp_rank, device)
    plan = _REQUEST_ROWS_PLAN.get(key)
    if plan is not None:
        return plan
    plan = _build_request_rows_plan(
        lens=seq_lens_cpu.to(torch.int64),
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        device=device,
    )
    _REQUEST_ROWS_PLAN.clear()
    _REQUEST_ROWS_PLAN[key] = plan
    return plan


def _as_words(rows: torch.Tensor) -> torch.Tensor:
    # index_select moves whole rows faster as 8- or 4-byte words than as bytes
    width = rows.shape[-1]
    stride0 = rows.stride(0)
    offset_bytes = rows.storage_offset() * rows.element_size()
    for dtype, size in ((torch.int64, 8), (torch.int32, 4)):
        if (
            rows.is_contiguous()
            and width % size == 0
            and stride0 % size == 0
            and offset_bytes % size == 0
        ):
            return rows.view(dtype)
    return rows


# Target cap on the transient all_gather staging buffer for multi-request
# batches (e.g. ~7M total context rows across 48 requests = ~4.5 GiB). Single-
# request batches and individual requests larger than the cap run in one chunk.
_GATHER_CHUNK_MAX_BYTES = 512 << 20


def dcp_gather_plans(metadata) -> Optional[dict]:
    """Batch-owned gather plan cache on DSAMetadata; freed when metadata drops."""
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
        DSAIndexerMetadata,
    )
    from sglang.srt.layers.attention.dsa_backend import DSAMetadata

    if isinstance(metadata, DSAMetadata):
        return metadata.dcp_gather_plans
    if isinstance(metadata, DSAIndexerMetadata) and isinstance(
        metadata.attn_metadata, DSAMetadata
    ):
        return metadata.attn_metadata.dcp_gather_plans
    return None


def _build_request_rows_plan(
    *, lens: torch.Tensor, dcp_size: int, dcp_rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    slots = (lens + dcp_size - 1) // dcp_size
    owned = (lens - dcp_rank + dcp_size - 1) // dcp_size
    num_slots, num_rows = int(slots.sum()), int(lens.sum())

    def starts(x: torch.Tensor) -> torch.Tensor:
        return (torch.cumsum(x, 0) - x).to(device)

    reqs = torch.arange(len(lens), device=device)
    lens_d, slots_d, owned_d = lens.to(device), slots.to(device), owned.to(device)
    req = torch.repeat_interleave(reqs, slots_d, output_size=num_slots)
    j = torch.arange(num_slots, device=device) - starts(slots)[req]
    send = torch.where(j < owned_d[req], starts(owned)[req] + j, 0)
    req = torch.repeat_interleave(reqs, lens_d, output_size=num_rows)
    pos = torch.arange(num_rows, device=device) - starts(lens)[req]
    recv = (pos % dcp_size) * num_slots + starts(slots)[req] + pos // dcp_size
    return send, recv, num_slots


def _chunked_rows_plan(
    *,
    seq_lens_cpu: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    device: torch.device,
    max_chunk_rows: int,
    by_width: Optional[dict],
) -> list[tuple[torch.Tensor, torch.Tensor, int, int, int, int, int]]:
    if by_width is not None:
        cached = by_width.get(max_chunk_rows)
        if cached is not None:
            return cached
    lens_tuple = tuple(seq_lens_cpu.tolist())
    lens = seq_lens_cpu.to(torch.int64)
    chunks: list[tuple[torch.Tensor, torch.Tensor, int, int, int, int, int]] = []
    req_start = 0
    owned_off = 0
    out_off = 0
    n_reqs = len(lens_tuple)

    def padded_rows(seq_len: int) -> int:
        return ((seq_len + dcp_size - 1) // dcp_size) * dcp_size

    while req_start < n_reqs:
        # An oversized request is never split across chunks.
        req_end = req_start + 1
        chunk_rows = lens_tuple[req_start]
        chunk_padded = padded_rows(lens_tuple[req_start])
        while (
            req_end < n_reqs
            and chunk_padded + padded_rows(lens_tuple[req_end]) <= max_chunk_rows
        ):
            chunk_rows += lens_tuple[req_end]
            chunk_padded += padded_rows(lens_tuple[req_end])
            req_end += 1
        sub_lens = lens[req_start:req_end]
        sub_owned = int(((sub_lens - dcp_rank + dcp_size - 1) // dcp_size).sum())
        send_idx, recv_idx, num_slots = _build_request_rows_plan(
            lens=sub_lens,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            device=device,
        )
        chunks.append(
            (
                send_idx,
                recv_idx,
                num_slots,
                owned_off,
                owned_off + sub_owned,
                out_off,
                out_off + chunk_rows,
            )
        )
        owned_off += sub_owned
        out_off += chunk_rows
        req_start = req_end
    if by_width is not None:
        by_width[max_chunk_rows] = chunks
    return chunks


def _gather_chunk_into(
    *,
    local_rows: torch.Tensor,
    row_ids: Optional[torch.Tensor],
    send_idx: torch.Tensor,
    recv_idx: torch.Tensor,
    num_slots: int,
    out_slice: torch.Tensor,
    dcp_size: int,
    dcp_group,
) -> None:
    width = local_rows.shape[1]
    owned = local_rows.shape[0] if row_ids is None else row_ids.shape[0]
    if owned == 0:  # every slot of this rank is padding
        send = local_rows.new_empty((num_slots, width))
    else:
        src = send_idx if row_ids is None else row_ids[send_idx]
        send = _as_words(local_rows).index_select(0, src).view(torch.uint8)
    gathered = local_rows.new_empty((dcp_size * num_slots, width))
    dcp_group.all_gather_into_tensor(gathered, send.view(torch.uint8))
    del send
    torch.index_select(_as_words(gathered), 0, recv_idx, out=_as_words(out_slice))


def dcp_gather_request_rows(
    local_rows: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    *,
    row_ids: Optional[torch.Tensor] = None,
    page_size: int = 1,
    plans: Optional[dict] = None,
) -> torch.Tensor:
    """Prefill: every request's cache rows from all ranks, in position order.

    ``local_rows``: [sum of this rank's shares, W] uint8, request by request
    in local position order; with ``row_ids``, the whole cache, of which this
    rank's rows are ``local_rows[row_ids]``. Returns [sum(seq_lens), W]:
    request after request, the rows of positions 0..seq_len-1 (the layout of
    the ragged top-k indices), zero-padded to whole ``page_size`` pages.
    """
    parallel = get_parallel()
    width = local_rows.shape[1]
    if seq_lens_cpu.numel() > 1:
        batch_key = (
            tuple(seq_lens_cpu.tolist()),
            parallel.dcp_size,
            parallel.dcp_rank,
            local_rows.device,
        )
        entry = None if plans is None else plans.get(batch_key)
        if entry is None:
            lens_i64 = seq_lens_cpu.to(torch.int64)
            total_rows = int(lens_i64.sum())
            total_padded_rows = (
                int(((lens_i64 + parallel.dcp_size - 1) // parallel.dcp_size).sum())
                * parallel.dcp_size
            )
            by_width = {} if plans is not None else None
            if plans is not None:
                plans[batch_key] = (total_rows, total_padded_rows, by_width)
        else:
            total_rows, total_padded_rows, by_width = entry
        max_chunk_rows = max(1, _GATHER_CHUNK_MAX_BYTES // max(width, 1))
        if total_padded_rows > max_chunk_rows:
            out = local_rows.new_empty((total_rows + (-total_rows % page_size), width))
            for (
                send_idx,
                recv_idx,
                num_slots,
                owned_start,
                owned_end,
                out_start,
                out_end,
            ) in _chunked_rows_plan(
                seq_lens_cpu=seq_lens_cpu,
                dcp_size=parallel.dcp_size,
                dcp_rank=parallel.dcp_rank,
                device=local_rows.device,
                max_chunk_rows=max_chunk_rows,
                by_width=by_width,
            ):
                sub_local = (
                    local_rows[owned_start:owned_end] if row_ids is None else local_rows
                )
                sub_ids = None if row_ids is None else row_ids[owned_start:owned_end]
                _gather_chunk_into(
                    local_rows=sub_local,
                    row_ids=sub_ids,
                    send_idx=send_idx,
                    recv_idx=recv_idx,
                    num_slots=num_slots,
                    out_slice=out[out_start:out_end],
                    dcp_size=parallel.dcp_size,
                    dcp_group=parallel.dcp_group,
                )
            out[total_rows:].zero_()
            return out

    if plans is not None:
        single_key = (
            "single",
            tuple(seq_lens_cpu.tolist()),
            parallel.dcp_size,
            parallel.dcp_rank,
            local_rows.device,
        )
        single_plan = plans.get(single_key)
        if single_plan is None:
            single_plan = _build_request_rows_plan(
                lens=seq_lens_cpu.to(torch.int64),
                dcp_size=parallel.dcp_size,
                dcp_rank=parallel.dcp_rank,
                device=local_rows.device,
            )
            plans[single_key] = single_plan
        send_idx, recv_idx, num_slots = single_plan
    else:
        send_idx, recv_idx, num_slots = request_rows_plan(
            seq_lens_cpu, parallel.dcp_size, parallel.dcp_rank, local_rows.device
        )
    owned = local_rows.shape[0] if row_ids is None else row_ids.shape[0]
    if owned == 0:  # every slot of this rank is padding
        send = local_rows.new_empty((num_slots, width))
    else:
        src = send_idx if row_ids is None else row_ids[send_idx]
        send = _as_words(local_rows).index_select(0, src).view(torch.uint8)
    gathered = local_rows.new_empty((parallel.dcp_size * num_slots, width))
    parallel.dcp_group.all_gather_into_tensor(gathered, send.view(torch.uint8))
    del send
    num_rows = recv_idx.shape[0]
    out = local_rows.new_empty((num_rows + (-num_rows % page_size), width))
    torch.index_select(_as_words(gathered), 0, recv_idx, out=_as_words(out)[:num_rows])
    out[num_rows:].zero_()
    return out


def fill_capture_slots_by_dcp_owner(model_runner, capture_seq_lens) -> None:
    """Write slot p % dcp_size at each capture request's position p. Sharded DSA
    picks a rank's KV rows by slot owner (slot % dcp_size) but sizes its gather by
    position; these slots keep the two consistent and only touch each rank's
    padding row 0."""
    dcp_size = get_parallel().attn_dcp_size
    if dcp_size <= 1:
        return
    req_to_token = model_runner.req_to_token_pool.req_to_token
    for row, seq_len in enumerate(capture_seq_lens):
        req_to_token[row, :seq_len] = (
            torch.arange(seq_len, device=req_to_token.device, dtype=req_to_token.dtype)
            % dcp_size
        )
