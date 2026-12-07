from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqOutput
from sglang.srt.observability.profile_utils import ProfileManager

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class SchedulerProfilerManager:
    def __init__(self, *, get_forward_ct: Callable[[], int]):
        # Capture the group before a scoped override can change it during a batch.
        self._profile_manager = ProfileManager(
            cpu_group=get_dp_tp_group().cpu_group, get_forward_ct=get_forward_ct
        )

    def _profile_batch_predicate(self, batch: ScheduleBatch):
        self._profile_manager.step(batch.forward_mode, batch.batch_size)

    def _profile(self, recv_req: ProfileReq) -> ProfileReqOutput:
        return self._profile_manager.handle_request(recv_req)
