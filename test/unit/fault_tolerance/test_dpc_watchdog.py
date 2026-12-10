from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from sglang.srt.fault_tolerance import dpc_watchdog as watchdog
from sglang.srt.managers.io_struct import FaultToleranceDPExitOutput


def test_watchdog_reports_dead_dp_once(monkeypatch):
    send = Mock()
    monkeypatch.setattr(watchdog, "get_zmq_socket", lambda *args: MagicMock())
    monkeypatch.setattr(watchdog, "zmq_connect", Mock())
    monkeypatch.setattr(watchdog, "sock_send", send)
    monitor = watchdog.DPCFaultToleranceWatchdog(
        context=MagicMock(),
        tokenizer_endpoint="tcp://127.0.0.1:1",
        first_global_rank=4,
        processes=[SimpleNamespace(pid=11, exitcode=-9)],
        process_dp_ranks=[3],
    )
    monitor._stop_event.wait = Mock(side_effect=[False, False, True])
    monitor._monitor_loop()
    assert [
        call.args[1].dp_rank
        for call in send.call_args_list
        if isinstance(call.args[1], FaultToleranceDPExitOutput)
    ] == [3]
