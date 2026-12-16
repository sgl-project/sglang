"""Start, stop and dump the expert-distribution record on every rank at once.

The dump all-reduces the counts over WORLD, and with the balancedness report
on, every recorded forward reduces them too, so a rank must not start, stop or
dump alone. With attention DP and local control broadcast, each DP group pulls
a control request from its own socket in its own step. A rank that runs the
dump on receipt queues its all-reduce while its peers run that step's forward
collectives, and each waits on the other.

Where the MLP-sync gather can carry a vote, each rank therefore queues the
requests it receives, and every rank applies, after the same gather, those that
every rank holds. Requests received while the engine is paused wait for the
first gather after it resumes.
"""

from collections import deque
from typing import Callable, Deque, Optional

from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.managers.io_struct import (
    ExpertDistributionReq,
    ExpertDistributionReqOutput,
    ExpertDistributionReqType,
)


class ExpertDistributionControl:
    def __init__(
        self,
        *,
        agree_through_gather: bool,
        wait_for_launched_forward: Callable[[], None],
        send_output: Callable[
            [ExpertDistributionReqOutput, ExpertDistributionReq], None
        ],
    ) -> None:
        self._agree_through_gather = agree_through_gather
        self._wait_for_launched_forward = wait_for_launched_forward
        # Answers a queued request through the scheduler's control-reply path.
        self._send_output = send_output
        # Received and not yet applied, in arrival order: the same on every rank.
        self._pending: Deque[ExpertDistributionReq] = deque()

    def dp_vote_callbacks(self) -> dict:
        """SchedulerDPAttnAdapter callbacks that apply the requests every rank
        holds after the same gather; none when requests apply on receipt."""
        if not self._agree_through_gather:
            return {}
        return dict(
            get_num_pending_expert_distribution_reqs=self._num_pending,
            on_expert_distribution_agreed=self._apply_agreed,
        )

    def handle(
        self, recv_req: ExpertDistributionReq
    ) -> Optional[ExpertDistributionReqOutput]:
        if not self._agree_through_gather:
            return _apply(recv_req)
        self._pending.append(recv_req)
        return None

    def _num_pending(self) -> int:
        return len(self._pending)

    def _apply_agreed(self, num_agreed: int) -> None:
        # The dump's all-reduce must not share the GPU with the launched
        # forward's a2a kernels, whose blocks wait on each other and on peers.
        self._wait_for_launched_forward()
        for _ in range(num_agreed):
            recv_req = self._pending.popleft()
            self._send_output(_apply(recv_req), recv_req)


def _apply(recv_req: ExpertDistributionReq) -> ExpertDistributionReqOutput:
    recorder = get_global_expert_distribution_recorder()
    action = recv_req.action
    if action == ExpertDistributionReqType.START_RECORD:
        recorder.start_record()
    elif action == ExpertDistributionReqType.STOP_RECORD:
        recorder.stop_record()
    elif action == ExpertDistributionReqType.DUMP_RECORD:
        recorder.dump_record()
    else:
        raise ValueError(f"Unrecognized ExpertDistributionReq value: {recv_req=}")
    return ExpertDistributionReqOutput()
