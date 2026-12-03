"""Replay a retracted request's routed experts in its re-prefill.

The capturer's host cache is written by KV slot. Retraction releases the request's
slots and the resumed request re-prefills into new ones with freshly selected
experts, so the response would carry rows its earlier tokens were not sampled with.
Just before the release the request pins its rows in the host cache and keeps
their row ids; the re-prefill's gates replay them (routed_experts_replay_forward.py),
so the rebuilt KV and the returned rows are both the ones the tokens were sampled
with.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.srt.runtime_context import get_exec, get_resources
from sglang.srt.state_capturer.routed_experts_replay_forward import (
    ReplayBatch,
    build_replay_batch,
)
from sglang.srt.utils.common import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.state_capturer.base import PinnableHostCache

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return get_exec().features.enable_replay_routed_experts_on_retraction


def completed_len(req: Req) -> int:
    """Positions whose forward result has been processed, so whose row is written.

    The forward at position p yields token p + 1 and output_ids only grows when a
    result is processed; kv_committed_len advances at allocation, ahead of that,
    but bounds a prefill that has run only some of its chunks.
    """
    return max(
        0,
        min(
            req.kv.kv_committed_len,
            len(req.origin_input_ids) + len(req.output_ids) - 1,
        ),
    )


def _captures(req: Req) -> bool:
    capturer = get_resources().experts_capturer
    return (
        req.return_routed_experts and capturer is not None and capturer.has_host_cache
    )


def _host_cache() -> PinnableHostCache:
    return get_resources().experts_capturer.host_cache


def pin_replay_rows_before_release(
    *, req: Req, req_to_token_pool: ReqToTokenPool
) -> None:
    """Pin the rows the request's KV slots point at; call before the slots are released."""
    if not enabled() or not _captures(req) or not req.kv.holds_kv:
        return
    if req.input_embeds is not None:
        # This retraction discards the generated tokens and restarts generation.
        unpin_replay_rows(req)
        return
    row_ids = req.routed_experts_replay_row_ids
    have = 0 if row_ids is None else row_ids.shape[0]
    done = completed_len(req)
    # Append only: rows below `have` were re-prefilled since the last retraction, on
    # slots the cache may have rebound to another request's KV.
    if done > have:
        slots = req_to_token_pool.req_to_token[req.kv.req_pool_idx, have:done].cpu()
        new = _host_cache().pin(slots)
        if new is None:
            logger.warning(
                "Request %s was retracted with %d routed-experts rows the host cache "
                "has no spare rows to pin; the re-prefill selects them again.",
                req.rid,
                done - have,
            )
            return
        req.routed_experts_replay_row_ids = (
            new if row_ids is None else torch.cat([row_ids, new])
        )
    # Rows below len(origin_input_ids) - 1 sample no token: a prefill that has
    # not reached them yet has lost nothing.
    known = len(req.origin_input_ids) + len(req.output_ids) - 1
    unwritten = known - max(done, have, len(req.origin_input_ids) - 1)
    if unwritten > 0:
        logger.warning(
            "Request %s was retracted with %d sampled tokens whose routed experts "
            "were not captured yet; the re-prefill selects them again.",
            req.rid,
            unwritten,
        )


def unpin_replay_rows(req: Req) -> None:
    """Give back the rows the request pinned; call once it will not replay them."""
    if req.routed_experts_replay_row_ids is None:
        return
    _host_cache().unpin(req.routed_experts_replay_row_ids)
    req.routed_experts_replay_row_ids = None


def build_extend_replay(
    *, reqs: Sequence[Req], prefix_lens: Sequence[int], extend_lens: Sequence[int]
) -> Optional[ReplayBatch]:
    """The replay rows an extend batch recomputes, or None if it recomputes none."""
    if not enabled():
        return None
    row_ids = [req.routed_experts_replay_row_ids for req in reqs]
    if all(ids is None for ids in row_ids):
        return None
    return build_replay_batch(
        row_ids=row_ids,
        rows=_host_cache().buffer,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
        pin_memory=is_pin_memory_available(),
    )


def _rows_differing(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    differing = (a != b).flatten(1).any(dim=1)
    rows = differing.nonzero(as_tuple=True)[0]
    if rows.numel():
        # A gate keeps its own column order for a row it already agrees with.
        differing[rows] = (
            (a[rows].sort(dim=-1).values != b[rows].sort(dim=-1).values)
            .flatten(1)
            .any(dim=1)
        )
    return differing


def check_replayed_extend(
    *,
    reqs: Sequence[Req],
    prefix_lens: Sequence[int],
    extend_lens: Sequence[int],
    captured: torch.Tensor,
) -> None:
    """Compare a replayed extend's captured rows with the rows it replayed.

    captured is the forward's own [tokens, layers, top_k] capture in forward row
    order: the cache may already have rebound a chunked request's slots to
    another request's KV, so the slot table cannot locate these rows.
    """
    offset = 0
    for req, prefix_len, extend_len in zip(reqs, prefix_lens, extend_lens, strict=True):
        row_ids = req.routed_experts_replay_row_ids
        num_replayed = (
            0
            if row_ids is None
            else min(prefix_len + extend_len, row_ids.shape[0]) - prefix_len
        )
        if num_replayed > 0:
            replayed = _host_cache().buffer[
                row_ids[prefix_len : prefix_len + num_replayed]
            ]
            mismatched = int(
                _rows_differing(
                    captured[offset : offset + num_replayed], replayed
                ).sum()
            )
            if mismatched:
                logger.error(
                    "routed-experts replay: %d of the %d rows of request %s replayed "
                    "from position %d were captured with other experts",
                    mismatched,
                    num_replayed,
                    req.rid,
                    prefix_len,
                )
        offset += extend_len


def overlay_replay_rows(
    *, req: Req, rows: Optional[torch.Tensor], start_len: int
) -> Optional[torch.Tensor]:
    """Put the replay rows back over rows [start_len, start_len + len(rows)).

    The slot table no longer finds all of them: the cache rebinds a request's slots
    to an identical prefix another request inserted first.
    """
    row_ids = req.routed_experts_replay_row_ids
    if row_ids is None or rows is None:
        return rows
    n = min(row_ids.shape[0] - start_len, rows.shape[0])
    if n > 0:
        rows[:n] = _host_cache().buffer[row_ids[start_len : start_len + n]]
    return rows
