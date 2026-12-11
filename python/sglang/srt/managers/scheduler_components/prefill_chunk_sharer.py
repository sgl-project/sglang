from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional

from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


class PrefillChunkSharer:
    """Lets waiting requests share a prefill pass with a prompt prefilled in
    chunks. The chunk is capped to leave room for the requests whose uncached
    prefill fits, in queue order, passing over longer ones; the chunked prompt
    keeps at least `min_tokens` of each pass."""

    def __init__(
        self,
        *,
        min_tokens: int,
        match_prefix: Callable[[Req], None],
        prefill_work: Callable[[Req], int],
        chunk_charge: Callable[[Req, int], int],
        scan_limit: int,
    ):
        self._min_tokens = min_tokens
        self._match_prefix = match_prefix
        self._prefill_work = prefill_work
        # Pass tokens admission charges a request beside the chunk, given the page size.
        self._chunk_charge = chunk_charge
        self._scan_limit = scan_limit

    def chunk_limit(
        self,
        *,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        prefix_matched: bool,
        join_slots: int,
        kv_admits: Callable[[List[Req]], bool],
    ) -> Optional[int]:
        """Cap for the continuing chunk this pass, or None to leave it uncapped.
        `kv_admits(reqs)` is whether those requests still fit the KV once the
        capped chunk commits its unfinished rest."""
        if join_slots <= 0:
            return None
        candidates = list(waiting_queue)[: self._scan_limit]
        if not prefix_matched:
            # Fit is judged by uncached length. Head last, as in SchedulePolicy's
            # _touch_waiting_prefixes, so LRU evicts in reverse queue order.
            for req in reversed(candidates):
                self._match_prefix(req)
        keep = ceil_div(self._min_tokens, page_size) * page_size
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        reserved = 0
        joiners: List[Req] = []
        # Queue order, passing over a request that is not shorter than the
        # chunked prompt's rest or does not fit; it waits for a later pass.
        for req in candidates:
            charge = self._chunk_charge(req, page_size)
            if (
                self._prefill_work(req) >= remaining
                or reserved + charge > budget - keep
            ):
                continue
            if not kv_admits([*joiners, req]):
                # Admission ends at the first request the KV refuses, too.
                break
            reserved += charge
            joiners.append(req)
            if len(joiners) == join_slots:
                break
        if not reserved:
            return None
        return (budget - reserved) // page_size * page_size

    def can_join(
        self, *, req: Req, rem_chunk_tokens: Optional[int], page_size: int
    ) -> bool:
        """Whether req may join a pass beside the continuing chunk: only when its
        charge fits what the pass has left, so a longer request keeps its queue place."""
        return (
            rem_chunk_tokens is None
            or self._chunk_charge(req, page_size) <= rem_chunk_tokens
        )
