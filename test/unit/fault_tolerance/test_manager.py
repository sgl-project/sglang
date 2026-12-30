import asyncio
from unittest.mock import Mock

import pytest

from sglang.srt.fault_tolerance.manager import FaultToleranceManager
from sglang.srt.managers import io_struct as io
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize("exited", [False, True])
def test_scale_down_keeps_new_fault_and_exit(exited):
    async def send(req):
        rid = req.request_id
        if isinstance(req, io.ActiveRanksOutput):
            assert req.status == [True, False, True]
            assert ft.routed_dp_ranks() == {0, 1, 2}
            if exited:
                dispatch(io.FaultToleranceDPExitOutput(dp_rank=2))
                assert ft.state.exited_dp_ranks == {2}
            ft.on_route_committed.assert_not_called()
            dispatch(io.RouteUpdateAckOutput(request_id=rid))
            return
        ack = io.FaultToleranceCommandReqOutput
        for rank in req.target_ranks:
            dispatch(ack(request_id=rid, command=req.command, rank=rank))
            if rank == 0 and req.command == "scale_down":
                dispatch(io.FaultToleranceRankFaultOutput(rank=0, message="NewFault"))

    with get_context().override_server_args(tp_size=3, attn_dp_size=3):
        ft = FaultToleranceManager(
            send_to_scheduler=send, get_dp_size=lambda: 3, on_route_committed=Mock()
        )
        dispatch = ft.init_request_dispatcher()
        ft.state.unhealthy_dp_ranks.update([0, 2])
        req = Mock(instruction="scale_down", params=Mock(removed_dp_ranks=[1]))
        assert asyncio.run(ft._recover(req)) is None
        assert ft.status()[1]["engines"][0]["fault_info"] == "NewFault"
        assert ft.routed_dp_ranks() == ({0} if exited else {0, 2})
        expected = io.ActiveRanksOutput(status=[True, False, False]) if exited else None
        ft.on_route_committed.assert_called_once_with(expected)
        assert ft.admission_error(None) == "fault_tolerance_paused"
