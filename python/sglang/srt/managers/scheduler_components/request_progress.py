"""Rank-local observations for the Rust listener's opt-in request status RPC."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from sglang.srt.managers.scheduler_components.request_list import ListKind

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch


@dataclass(slots=True)
class PrefillProgress:
    attempt: int
    first_step: int
    cached: int
    completed: int = 0
    last_step: int | None = None


class RequestProgressTracker:
    def __init__(self):
        # Never extend request lifetime or scan the waiting queue on a poll.
        self.requests: WeakValueDictionary[str, Req] = WeakValueDictionary()

    def track(self, req: Req) -> None:
        self.requests[req.rid] = req

    def launch(self, batch: ScheduleBatch) -> None:
        # prefix_lens includes earlier chunks. Only the first launch of a
        # prefill attempt identifies the prompt reused from the cache.
        if batch.is_dllm() or batch.model_config.is_encoder_decoder:
            return
        batch.progress_prefill_rows = batch.num_prefill_rows()
        for i in range(batch.progress_prefill_rows):
            req = batch.reqs[i]
            progress = req.prefill_progress
            if progress is None or progress.attempt != req.retraction_count:
                req.prefill_progress = PrefillProgress(
                    req.retraction_count,
                    batch.forward_iter,
                    min(batch.prefix_lens[i], len(req.origin_input_ids)),
                )

    def processed(self, batch: ScheduleBatch) -> None:
        # The scheduler can launch the next chunk before processing this
        # result. Read this step's frozen lengths, never the live KV length.
        rows = batch.progress_prefill_rows if batch.forward_mode.is_extend() else 0
        for i, req in enumerate(batch.launched_reqs):
            progress = req.prefill_progress
            if (
                progress is None
                or progress.attempt != req.retraction_count
                or batch.forward_iter < progress.first_step
                or (
                    progress.last_step is not None
                    and batch.forward_iter <= progress.last_step
                )
            ):
                continue
            if i < rows:
                end = min(
                    len(req.origin_input_ids),
                    batch.prefix_lens[i] + batch.extend_lens[i],
                )
                progress.completed = max(0, end - progress.cached)
            progress.last_step = batch.forward_iter

    def sample(self, rids: list[str]) -> dict:
        now = time.time()
        samples = {}
        for rid in rids:
            req = self.requests.get(rid)
            if req is None or req.owner_list is None:
                continue
            kind = req.owner_list.kind
            stage = kind.name.lower()
            if req.is_retracted or kind == ListKind.PD_RETRACTED:
                stage = "retracted"
            elif kind in (ListKind.WAITING, ListKind.GRAMMAR):
                stage = "queued"
            elif kind in (ListKind.CHUNKED, ListKind.PREFILL_LAUNCHED):
                stage = "prefill"
            elif kind == ListKind.DECODING:
                stage = "decode"
            sample = {"stage": stage, "sampled_at_unix_seconds": now}
            progress = req.prefill_progress
            if (
                progress is not None
                and progress.attempt == req.retraction_count
                and stage not in ("retracted", "queued")
            ):
                sample.update(
                    cached_prefix_tokens=progress.cached,
                    prefill_completed_tokens=progress.completed,
                    prefill_remaining_tokens=len(req.origin_input_ids)
                    - progress.cached
                    - progress.completed,
                    last_progress_step=progress.last_step,
                )
            samples[rid] = sample
        return samples
