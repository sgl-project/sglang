import asyncio

from sglang.srt.fault_tolerance.manager import FaultToleranceManager
from sglang.srt.managers.io_struct import RouteUpdateAckOutput
from sglang.srt.runtime_context import get_context


def test_ft_manager_commits_route_on_ack():
    async def send(update):
        manager.handle_route_update_ack(
            RouteUpdateAckOutput(request_id=update.request_id)
        )
        assert manager.routed_dp_ranks(2) == {0, 1}

    async def apply():
        manager.bind_event_loop(asyncio.get_running_loop())
        await manager._publish_route_dp_mask([True, False], timeout_sec=1)

    with get_context().override_server_args(tp_size=2, attn_dp_size=2):
        manager = FaultToleranceManager(
            send_to_scheduler=send, on_scale_down_committed=lambda: None
        )
        asyncio.run(apply())
        assert manager.routed_dp_ranks(2) == {0}
