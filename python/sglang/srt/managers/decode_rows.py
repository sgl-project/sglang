"""The decode preparation a running batch reuses while its membership is unchanged."""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import msgspec

from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class DecodeRows(msgspec.Struct, frozen=True, eq=False):
    """What a decode step reads from its requests' slots. The next decode step
    of the same requests, in the same order and each in the same slot, reuses
    its cached `SamplingBatchInfo`. A beam tail's member rows follow the
    requests' rows and stay outside the key."""

    reqs: List[Req]
    slots: List[int]
    sampling_info: SamplingBatchInfo

    @classmethod
    def build(
        cls,
        batch: ScheduleBatch,
        sampling_params_pool: SamplingParamsPool,
    ) -> DecodeRows:
        num_reqs = len(batch.reqs)
        req_pool_indices_cpu = batch.req_pool_indices_cpu[:num_reqs]
        rows = sampling_params_pool.gather(
            batch.req_pool_indices[:num_reqs], req_pool_indices_cpu
        )
        return cls(
            reqs=list(batch.reqs),
            slots=req_pool_indices_cpu.tolist(),
            sampling_info=SamplingBatchInfo.for_launch(
                batch.reqs,
                rows,
                vocab_size=batch.model_config.vocab_size,
                device=batch.device,
                num_prefill_rows=0,
            ),
        )

    def matches(self, batch: ScheduleBatch) -> bool:
        return (
            self.reqs == batch.reqs
            and self.slots == batch.req_pool_indices_cpu[: len(batch.reqs)].tolist()
        )
