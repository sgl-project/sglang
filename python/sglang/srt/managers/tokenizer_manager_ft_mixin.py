from typing import Optional

import fastapi

from sglang.srt.fault_tolerance.manager import FaultToleranceManager
from sglang.srt.fault_tolerance.protocol import FaultToleranceApplyRequest
from sglang.srt.fault_tolerance.utils import is_fault_tolerance_enabled
from sglang.srt.managers.io_struct import ActiveRanksOutput, GenerateReqInput


class TokenizerManagerFaultToleranceMixin:
    def init_fault_tolerance(self):
        self.fault_tolerance: Optional[FaultToleranceManager] = None
        if not is_fault_tolerance_enabled():
            return

        # Scheduler commands reuse the primary DPC and its scheduler connections.
        self.fault_tolerance = FaultToleranceManager(
            send_to_scheduler=self._async_dispatch_to_scheduler,
            get_dp_size=lambda: self.elastic_worker_count,
            on_route_committed=self._commit_ft_routes,
        )

    def _validate_ft_admission(self, obj) -> None:
        rank = obj.routed_dp_rank if isinstance(obj, GenerateReqInput) else None
        if error := self.fault_tolerance.admission_error(rank):
            raise fastapi.HTTPException(status_code=503, detail=error)

    def fault_tolerance_status(self):
        if self.fault_tolerance is None:
            return 503, {"message": "fault_tolerance_disabled"}
        return self.fault_tolerance.status()

    def fault_tolerance_apply(self, obj: FaultToleranceApplyRequest):
        if self.fault_tolerance is None:
            return 503, {"message": "fault_tolerance_disabled"}
        return self.fault_tolerance.submit(obj)

    def _commit_ft_routes(self, update: Optional[ActiveRanksOutput]) -> None:
        self._set_control_communicator_fan_out(self.fault_tolerance.routed_dp_ranks())
        if update is not None:
            self._dispatch_to_scheduler(update)
