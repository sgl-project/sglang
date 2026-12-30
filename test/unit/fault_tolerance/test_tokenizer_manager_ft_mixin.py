import asyncio
from unittest.mock import AsyncMock, MagicMock, Mock, call

import pytest

from sglang.srt.managers import io_struct as io
from sglang.srt.managers import tokenizer_manager as tokenizer
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize("enabled", [False, True])
def test_active_ranks_and_ft_routing(enabled):
    tm = object.__new__(tokenizer.TokenizerManager)
    tm.elastic_worker_count = 3
    tm.init_communicators = Mock()
    tm._dispatch_to_scheduler = send = Mock()
    tm._set_control_communicator_fan_out = fan_out = Mock()
    topology = dict(tp_size=3, attn_dp_size=3, enable_fault_tolerance=enabled)
    with get_context().override_server_args(
        **topology, fault_tolerance_on_error_strategy="continue"
    ):
        tm.init_fault_tolerance()
        if not enabled:
            del tm.fault_tolerance
        tm.init_request_dispatcher()

        full = io.ActiveRanksOutput(status=[True, True, True])
        partial = io.ActiveRanksOutput(status=[True, False, True])
        if not enabled:
            tm._result_dispatcher(partial)
            send.assert_called_once_with(partial)
            return
        tm._result_dispatcher(io.FaultToleranceDPExitOutput(dp_rank=1))
        tm._result_dispatcher(full)
        fan_out.assert_called_once_with({0, 2})
        send.assert_called_once_with(partial)
        tm._result_dispatcher(io.FaultToleranceDPRecoveredOutput(dp_ranks=[1]))
        tm._result_dispatcher(partial)
        assert fan_out.call_args_list == [call({0, 2}), call({0, 1, 2}), call({0, 2})]
        assert send.call_args_list == [call(partial), call(full), call(partial)]


def test_watchdog_heartbeat_is_not_inference_progress(monkeypatch):
    tm = MagicMock(last_receive_tstamp=0)
    beat = io.FaultToleranceWatchdogHeartbeatOutput(first_global_rank=2, dp_ranks=[1])
    recv = AsyncMock(side_effect=[beat, asyncio.CancelledError()])
    monkeypatch.setattr(tokenizer, "async_sock_recv", recv)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(tokenizer.TokenizerManager.handle_loop(tm))
    tm.fault_tolerance.state.observe_watchdog_heartbeat.assert_called_once_with(2, [1])
    assert tm.last_receive_tstamp == 0
