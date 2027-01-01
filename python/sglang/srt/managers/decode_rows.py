"""The decode preparation a running batch reuses while its membership is unchanged."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, List

from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool, SamplingRows

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch


@dataclasses.dataclass(frozen=True, eq=False)
class DecodeRows:
    """What a decode step reads from its requests' slots. The next decode step
    of the same requests, in the same order and each in the same slot, reuses
    it. A beam tail's member rows follow the requests' rows and stay outside
    the key."""

    reqs: List[Req]
    slots: List[int]
    sampling_rows: SamplingRows

    @classmethod
    def build(
        cls, batch: ScheduleBatch, sampling_params_pool: SamplingParamsPool
    ) -> DecodeRows:
        num_reqs = len(batch.reqs)
        req_pool_indices_cpu = batch.req_pool_indices_cpu[:num_reqs]
        return cls(
            reqs=list(batch.reqs),
            slots=req_pool_indices_cpu.tolist(),
            sampling_rows=sampling_params_pool.gather(
                batch.req_pool_indices[:num_reqs], req_pool_indices_cpu
            ),
        )

    def matches(self, batch: ScheduleBatch) -> bool:
        return (
            self.reqs == batch.reqs
            and self.slots == batch.req_pool_indices_cpu[: len(batch.reqs)].tolist()
        )
