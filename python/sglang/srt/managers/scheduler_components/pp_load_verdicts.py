"""PD prefill results that wait for every PP stage's verdict on an external KV load."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Deque, List, NamedTuple, Optional, Sequence, Tuple

from sglang.srt.disaggregation.utils import all_reduce_attn_tp_cp, pp_sync_polls
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow

if TYPE_CHECKING:
    from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata
    from sglang.srt.managers.utils import GenerationBatchResult

# A verdict is one integer of the consensus store, with a bit for each row.
MAX_VERDICT_ROWS = 63

_PENDING, _FAILED, _LANDED = -1, 0, 1


class HeldResult(NamedTuple):
    batch: ScheduleBatch
    result: GenerationBatchResult
    metadata: PPBatchMetadata

    @property
    def verdict_reqs(self) -> Tuple[Req, ...]:
        """The rows of the verdict it waits for; none if it only keeps its place."""
        return (
            self.metadata.linker_load_reqs if self.metadata.awaits_load_verdict else ()
        )


class PPLoadVerdicts:
    """Results held on every stage until all stages know whether the loads landed.

    KV of a failed load may not enter the tree, reach decode or be continued on any
    stage, so such a result has to wait for the last stage. On the output ring the
    first stage waits with it, and reads no request until the result is back. Here
    the last stage publishes the verdict when it launches the micro-batch. The first
    stage then names, once per loop iteration, how many of the oldest held results
    are settled, so every stage processes the same ones in the same iteration.

    A result that shares a request with a held one, a later chunk's, is held too:
    a request's results are processed in the order of its chunks.
    """

    def __init__(
        self,
        store: PPConsensusStore,
        *,
        pp_group,
        pp_rank: int,
        pp_size: int,
        attn_cp_cpu_group,
        attn_tp_cpu_group,
        send_window: PPSyncSendWindow,
    ):
        self._store = store
        self._pp_group = pp_group
        self._pp_rank = pp_rank
        self._pp_size = pp_size
        self._attn_cp_cpu_group = attn_cp_cpu_group
        self._attn_tp_cpu_group = attn_tp_cpu_group
        self._send_window = send_window
        self._held: Deque[HeldResult] = deque()
        # Verdicts are published, held for and settled in launch order.
        self._num_published = 0
        self._num_settled = 0

    def publish(self, reqs: Sequence[Req], failed_rids: Sequence[str]) -> None:
        """Last stage: the verdict of the micro-batch it just launched, which the
        verdicts of the stages before it have reached."""
        assert len(reqs) <= MAX_VERDICT_ROWS
        self._store[self._key(self._num_published)] = sum(
            1 << row for row, req in enumerate(reqs) if req.rid in failed_rids
        )
        self._num_published += 1

    def must_hold(self, batch: ScheduleBatch, metadata: PPBatchMetadata) -> bool:
        if metadata.awaits_load_verdict:
            return True
        held = {id(req) for result in self._held for req in result.batch.reqs}
        return any(id(req) in held for req in batch.reqs)

    def awaits(self, req: Req) -> bool:
        """Whether a held result still waits for a verdict that covers ``req``."""
        return any(req is row for held in self._held for row in held.verdict_reqs)

    def hold(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        metadata: PPBatchMetadata,
    ) -> None:
        self._held.append(HeldResult(batch, result, metadata))

    def settle(self) -> List[Tuple[HeldResult, Tuple[str, ...]]]:
        """The held results to process now, oldest first, each with the rids whose
        load failed. Every stage calls this in the same iterations."""
        if not self._held:
            return []
        verdicts = pp_sync_polls(
            self._known_verdicts() if self._pp_rank == 0 else None,
            self._pp_group,
            self._pp_rank,
            self._pp_size,
            self._send_window,
            P2PTag.LINKER_VERDICT_PP_SYNC,
        )
        settled = []
        for failed_rids in verdicts:
            held = self._held.popleft()
            if held.verdict_reqs:
                self._store.pop(self._key(self._num_settled), None)
                self._num_settled += 1
            settled.append((held, failed_rids))
        return settled

    @staticmethod
    def _key(index: int) -> str:
        # The linker's offloads own the store's integer keys.
        return f"load-verdict-{index}"

    def _known_verdicts(self) -> List[Tuple[str, ...]]:
        """First stage: the failed rids of each leading held result that waits for
        no verdict, or whose verdict has arrived on all this stage's ranks."""
        rows = [held.verdict_reqs for held in self._held]
        states: List[int] = []
        for index, reqs in enumerate(filter(None, rows), self._num_settled):
            failed: Optional[int] = self._store.collect(self._key(index))[-1]
            states += [
                _PENDING
                if failed is None
                else _FAILED
                if failed >> row & 1
                else _LANDED
                for row in range(len(reqs))
            ]
        states = all_reduce_attn_tp_cp(
            states, self._attn_cp_cpu_group, self._attn_tp_cpu_group
        )
        verdicts = []
        remaining = iter(states)
        for reqs in rows:
            batch_states = [next(remaining) for _ in reqs]
            if _PENDING in batch_states:
                break
            verdicts.append(
                tuple(
                    req.rid
                    for req, state in zip(reqs, batch_states, strict=True)
                    if state == _FAILED
                )
            )
        return verdicts
