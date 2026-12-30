from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import traceback
import uuid
from typing import Callable, Dict, List, Optional

from sglang.srt.elastic_ep.topology import attn_replica_size
from sglang.srt.fault_tolerance.constants import (
    FT_OPERATION_PAUSE,
    FT_OPERATION_RETRY_PREPARE,
    FT_OPERATION_SCALE_DOWN,
    FT_OPERATION_SCALE_DOWN_PREPARE,
)
from sglang.srt.fault_tolerance.ft_state import FaultToleranceState
from sglang.srt.fault_tolerance.protocol import FaultToleranceApplyRequest
from sglang.srt.managers.io_struct import (
    ActiveRanksOutput,
    ElasticScaleUpdateReq,
    FaultToleranceCommandReqInput,
    FaultToleranceCommandReqOutput,
    FaultToleranceDPExitOutput,
    FaultToleranceDPRecoveredOutput,
    FaultToleranceRankFaultOutput,
    RouteUpdateAckOutput,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.common import TypeBasedDispatcher

logger = logging.getLogger(__name__)

FT_REQUEST_ACCEPTED_MESSAGE = (
    "Request accepted; poll /v1/fault_tolerance/status for updates."
)


@dataclasses.dataclass
class PendingFTCommand:
    command: str
    remaining_ranks: set[int]
    future: asyncio.Future
    error: Optional[str] = None

    def acknowledge(self, rank: int, error: Optional[str]) -> None:
        self.error = self.error or error
        self.remaining_ranks.discard(rank)
        if not self.remaining_ranks and not self.future.done():
            self.future.set_result(self.error)


class FaultToleranceManager:
    def __init__(
        self,
        *,
        send_to_scheduler,
        get_dp_size: Callable[[], int],
        on_route_committed: Callable[[Optional[ActiveRanksOutput]], None],
    ):
        self.send_to_scheduler = send_to_scheduler
        self._get_dp_size = get_dp_size
        self.on_route_committed = on_route_committed
        parallel = get_parallel()
        self.state = FaultToleranceState(
            dp_size=get_dp_size(),
            strategy=get_exec().features.fault_tolerance_on_error_strategy,
            max_world_size=parallel.max_world_size,
            attn_replica_size=attn_replica_size(),
        )
        self.asyncio_tasks: set[asyncio.Task] = set()
        self._pending_commands: Dict[str, PendingFTCommand] = {}
        self._pending_active_rank_updates: Dict[str, asyncio.Future] = {}
        self._route_dp_mask = self.state.expected_dp_mask.copy()
        self._last_ft_request_id: Optional[str] = None
        self._ft_error: Optional[str] = None
        self._recovery_task: Optional[asyncio.Task] = None
        self._deferred_faults: Optional[list[FaultToleranceRankFaultOutput]] = None

    @property
    def recovery_in_progress(self) -> bool:
        return self._recovery_task is not None and not self._recovery_task.done()

    def is_paused_or_recovering(self) -> bool:
        return self.state.cluster_paused or self.recovery_in_progress

    def init_request_dispatcher(self) -> TypeBasedDispatcher:
        return TypeBasedDispatcher(
            [
                (RouteUpdateAckOutput, self.handle_route_update_ack),
                (FaultToleranceCommandReqOutput, self.handle_command_output),
                (FaultToleranceRankFaultOutput, self.handle_rank_fault),
                (FaultToleranceDPExitOutput, self.handle_dp_exit),
                (FaultToleranceDPRecoveredOutput, self.handle_dp_recovery),
            ]
        )

    def status(self) -> tuple[int, dict]:
        body = self.state.status_response(self._get_dp_size())
        if self._last_ft_request_id is not None:
            body["last_ft_request_id"] = self._last_ft_request_id
            if self.recovery_in_progress:
                body["ft_state"] = "recovering"
            elif self._ft_error is not None:
                body["ft_state"] = "failed"
                body["ft_error"] = self._ft_error
        return 200, body

    def observe_elastic_scale(self, update: ElasticScaleUpdateReq) -> None:
        st = self.state
        active = update.direction == "grow"
        end = update.slot_offset + update.slot_count
        for rank in range(update.slot_offset, end):
            if active and st.expected_dp_mask[rank]:
                continue
            st.expected_dp_mask[rank] = active
            st.runtime_active_dp_mask[rank] = active
            self._route_dp_mask[rank] = active
            st.exited_dp_ranks.discard(rank)

    def submit(self, request: FaultToleranceApplyRequest) -> tuple[int, dict]:
        st = self.state
        command = request.instruction
        if (
            command in (FT_OPERATION_PAUSE, FT_OPERATION_SCALE_DOWN)
            and st.strategy != "pause"
        ):
            return 400, {"message": f"{command} requires the FT pause strategy."}
        if command == FT_OPERATION_SCALE_DOWN and any(
            rank >= self._get_dp_size() for rank in request.params.removed_dp_ranks
        ):
            return 400, {"message": "'removed_dp_ranks' contains a rank out of range."}
        if command == FT_OPERATION_PAUSE:
            targets = set(st.expected_dp_ranks()) - st.exited_dp_ranks
            if request.params.target_dp_ranks is not None:
                requested = set(request.params.target_dp_ranks)
                if not requested.issubset(targets):
                    return 400, {
                        "message": "'target_dp_ranks' must contain only live expected DP ranks."
                    }
                targets = requested
            targets -= st.unhealthy_dp_ranks | st.diagnosing_dp_ranks

        if self.recovery_in_progress:
            logger.warning(
                "FT request %s rejected: recovery %s is in progress",
                request.request_id,
                self._last_ft_request_id,
            )
        elif command == FT_OPERATION_PAUSE:
            if targets:
                st.diagnosing_dp_ranks.update(targets)
                self._create_task(
                    self.send_to_scheduler(
                        FaultToleranceCommandReqInput(
                            command=command,
                            request_id=request.request_id,
                            target_ranks=sorted(targets),
                        )
                    )
                )
        else:
            self._last_ft_request_id = request.request_id
            self._ft_error = None
            self._recovery_task = self._create_task(self._run_submitted_apply(request))
        return 202, {
            "message": FT_REQUEST_ACCEPTED_MESSAGE,
            "request_id": request.request_id,
        }

    async def _run_submitted_apply(self, request: FaultToleranceApplyRequest) -> None:
        self._ft_error = await self._recover(request)

    async def _recover(self, request: FaultToleranceApplyRequest) -> Optional[str]:
        command = request.instruction
        removed = set()
        if command == FT_OPERATION_SCALE_DOWN:
            removed = set(request.params.removed_dp_ranks)
        mask = self.state.expected_dp_mask.copy()
        for rank in removed:
            mask[rank] = False
        targets = [rank for rank, active in enumerate(mask) if active]
        if error := self._validate_recovery(command, removed, targets):
            return error

        # A resumed DP may report its next fault before the last execution ACK.
        self._deferred_faults = []
        try:
            if error := await self._prepare_and_execute(command, targets, mask):
                return error
            for rank in targets:
                self.state.clear_fault(rank)
        finally:
            faults, self._deferred_faults = self._deferred_faults, None
            for event in faults:
                self.handle_rank_fault(event)

        await self._commit_routes(mask, removed)
        return None

    def _validate_recovery(
        self, command: str, removed: set[int], targets: list[int]
    ) -> Optional[str]:
        st = self.state
        if command == FT_OPERATION_SCALE_DOWN:
            if not removed:
                return "scale_down_requires_ranks"
            if any(not st.expected_dp_mask[rank] for rank in removed):
                return "scale_down_requires_expected_ranks"
            required = "scale_down_requires_remaining"
        else:
            required = "retry_requires_all_expected"
        if not targets:
            return "cannot_scale_down_all_expected_ranks"
        if st.exited_dp_ranks.intersection(targets):
            return f"{required}_processes_alive"
        if not st.unhealthy_dp_ranks.issuperset(targets):
            return f"{required}_dp_paused"
        return None

    async def _prepare_and_execute(
        self, command: str, targets: list[int], mask: list[bool]
    ) -> Optional[str]:
        scale_down = command == FT_OPERATION_SCALE_DOWN
        prepare = (
            FT_OPERATION_SCALE_DOWN_PREPARE
            if scale_down
            else FT_OPERATION_RETRY_PREPARE
        )
        request_id = uuid.uuid4().hex
        timeout = get_exec().features.fault_tolerance_timeout
        try:
            error = await self._send_command_collect(
                command=prepare,
                target_ranks=targets,
                timeout_sec=timeout,
                request_id=request_id,
                active_global_rank_mask=(
                    self.state.expand_dp_mask_to_global_rank_mask(mask)
                    if scale_down
                    else None
                ),
            )
        except TimeoutError:
            return f"{prepare}_timeout"
        if error:
            return error
        await self._send_command_collect(
            command=command,
            target_ranks=targets,
            timeout_sec=timeout,
            request_id=request_id,
        )
        return None

    async def _commit_routes(self, mask: list[bool], removed: set[int]) -> None:
        route = mask.copy()
        for rank in self.state.exited_dp_ranks:
            route[rank] = False
        await self._publish_route_dp_mask(
            route, get_exec().features.fault_tolerance_timeout
        )
        for rank in removed:
            self.state.expected_dp_mask[rank] = False
            self.state.clear_fault(rank)
        update = self._refresh_route_dp_mask()
        if removed or update is not None:
            self.on_route_committed(update)

    def routed_dp_ranks(self) -> frozenset[int]:
        return frozenset(
            rank
            for rank, active in enumerate(self._route_dp_mask[: self._get_dp_size()])
            if active
        )

    def admission_error(self, routed_dp_rank: Optional[int]) -> Optional[str]:
        if routed_dp_rank is not None and not self._route_dp_mask[routed_dp_rank]:
            return f"routed_dp_rank={routed_dp_rank} is not active"
        if self.is_paused_or_recovering() or not any(self._route_dp_mask):
            return "fault_tolerance_paused"
        return None

    def _refresh_route_dp_mask(self) -> Optional[ActiveRanksOutput]:
        # Keep recording exits, but do not publish the old membership over the pending route.
        if self._pending_active_rank_updates:
            return None
        st = self.state
        route_dp_mask = [
            expected
            and dp_rank not in st.exited_dp_ranks
            and (st.strategy != "continue" or st.runtime_active_dp_mask[dp_rank])
            for dp_rank, expected in enumerate(st.expected_dp_mask)
        ]
        if route_dp_mask == self._route_dp_mask:
            return None
        self._route_dp_mask = list(route_dp_mask)
        return ActiveRanksOutput(status=route_dp_mask)

    def _update_route_after_observation(self) -> None:
        if (update := self._refresh_route_dp_mask()) is not None:
            self.on_route_committed(update)

    def observe_active_ranks(self, ranks: ActiveRanksOutput) -> None:
        st = self.state
        st.runtime_active_dp_mask = list(ranks.status)
        # Native rejoin can restore an original slot after FT scale-down commits.
        for dp_rank, active in enumerate(ranks.status[: self._get_dp_size()]):
            if active and not st.expected_dp_mask[dp_rank]:
                st.exited_dp_ranks.discard(dp_rank)
                st.expected_dp_mask[dp_rank] = True
        self._update_route_after_observation()

    def handle_dp_exit(self, event: FaultToleranceDPExitOutput) -> None:
        self.state.exited_dp_ranks.add(event.dp_rank)
        self._update_route_after_observation()

    def handle_dp_recovery(self, event: FaultToleranceDPRecoveredOutput) -> None:
        # An ordinary active mask can predate the exit. Only a completed native
        # rejoin clears it, and routing still requires the whole DP to be active.
        self.state.exited_dp_ranks.difference_update(event.dp_ranks)
        self._update_route_after_observation()

    def handle_command_output(self, output: FaultToleranceCommandReqOutput) -> None:
        pending = self._pending_commands.get(output.request_id)
        if (
            pending is None
            or pending.command != output.command
            or output.rank not in pending.remaining_ranks
        ):
            return
        pending.acknowledge(output.rank, output.error)

    def handle_route_update_ack(self, output: RouteUpdateAckOutput) -> None:
        future = self._pending_active_rank_updates.get(output.request_id)
        if future is None or future.done():
            return
        future.set_result(None)

    def handle_rank_fault(self, event: FaultToleranceRankFaultOutput) -> None:
        if self._deferred_faults is not None:
            self._deferred_faults.append(event)
            return
        if event.diagnosing:
            if self.state.expected_dp_mask[event.rank]:
                self.state.diagnosing_dp_ranks.add(event.rank)
            return
        self.state.observe_rank_fault(event.rank, event.message, event.mask)
        logger.warning(
            "FT observed scheduler exception on rank %s: %s", event.rank, event.message
        )

    def _create_task(self, coro):
        task = asyncio.create_task(self._fatal_task_wrapper(coro))
        self.asyncio_tasks.add(task)
        task.add_done_callback(self.asyncio_tasks.discard)
        return task

    async def _fatal_task_wrapper(self, coro):
        try:
            await coro
        except Exception:
            self._failstop(
                f"FaultToleranceManager hit an exception: {traceback.format_exc()}"
            )

    async def _publish_route_dp_mask(
        self, route_dp_mask: List[bool], timeout_sec: int
    ) -> None:
        request_id = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._pending_active_rank_updates[request_id] = future
        try:
            await self.send_to_scheduler(
                ActiveRanksOutput(status=list(route_dp_mask), request_id=request_id)
            )
            await asyncio.wait_for(future, timeout=timeout_sec)
            self._route_dp_mask = list(route_dp_mask)
        finally:
            self._pending_active_rank_updates.pop(request_id, None)

    async def _send_command_collect(
        self,
        *,
        command: str,
        target_ranks: List[int],
        timeout_sec: int,
        request_id: str,
        active_global_rank_mask: Optional[List[bool]] = None,
    ) -> Optional[str]:
        targets = set(target_ranks)
        pending = PendingFTCommand(
            command=command,
            remaining_ranks=targets,
            future=asyncio.get_running_loop().create_future(),
        )
        self._pending_commands[request_id] = pending
        req = FaultToleranceCommandReqInput(
            request_id=request_id,
            command=command,
            target_ranks=sorted(targets),
            # This command is consumed by per-scheduler Elastic EP control, so
            # its active_mask remains a physical scheduler/global-rank mask.
            active_mask=active_global_rank_mask,
        )
        try:
            await self.send_to_scheduler(req)
            return await asyncio.wait_for(pending.future, timeout=timeout_sec)
        finally:
            self._pending_commands.pop(request_id, None)

    @staticmethod
    def _failstop(message: str) -> None:
        logger.error(message)
        kill_process_tree(os.getpid(), include_parent=True)
        raise RuntimeError(message)
