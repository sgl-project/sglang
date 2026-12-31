"""The decode preparation a running batch reuses while its membership is unchanged."""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import msgspec
import torch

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
    # CPU slot tensor at build time; ScheduleBatch never mutates
    # req_pool_indices_cpu in place, so identity hits in O(1) on steady decode.
    slots: torch.Tensor
    sampling_info: SamplingBatchInfo

    @classmethod
    def build(
        cls,
        batch: ScheduleBatch,
        sampling_params_pool: SamplingParamsPool,
    ) -> DecodeRows:
        num_reqs = len(batch.reqs)
        idx_cpu = batch.req_pool_indices_cpu
        req_pool_indices_cpu = (
            idx_cpu if idx_cpu.shape[0] == num_reqs else idx_cpu[:num_reqs]
        )
        idx_dev = batch.req_pool_indices
        req_pool_indices = (
            idx_dev if idx_dev.shape[0] == num_reqs else idx_dev[:num_reqs]
        )
        return cls(
            reqs=list(batch.reqs),
            slots=req_pool_indices_cpu,
            sampling_info=sampling_params_pool.gather(
                batch.reqs,
                req_pool_indices,
                req_pool_indices_cpu,
            ),
        )

    def matches(self, batch: ScheduleBatch) -> bool:
        if self.reqs != batch.reqs:
            return False
        idx_cpu = batch.req_pool_indices_cpu
        if self.slots is idx_cpu:
            return True
        num_reqs = len(batch.reqs)
        if idx_cpu.shape[0] != num_reqs:
            idx_cpu = idx_cpu[:num_reqs]
        return torch.equal(self.slots, idx_cpu)
