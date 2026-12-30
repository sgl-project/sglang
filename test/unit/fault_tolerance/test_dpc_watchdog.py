from unittest.mock import MagicMock, Mock

from sglang.srt.fault_tolerance import dpc_watchdog as watchdog


def test_heartbeat_failure_does_not_block_exit_report(monkeypatch):
    send = Mock(side_effect=[watchdog.zmq.Again(), None])
    monkeypatch.setattr(watchdog, "get_zmq_socket", MagicMock())
    monkeypatch.setattr(watchdog, "sock_send", send)
    monkeypatch.setattr(watchdog, "wait", Mock(side_effect=[[], [13]]))
    watchdog.DPCFaultToleranceWatchdog(
        context=MagicMock(),
        first_global_rank=0,
        tokenizer_endpoint="ipc://test",
        processes=[Mock(sentinel=13, exitcode=-9)],
        process_dp_ranks=[3],
    )._monitor_loop()
    heartbeat, exit_report = send.call_args_list
    assert heartbeat.kwargs["flags"] == watchdog.zmq.NOBLOCK
    assert exit_report.args[1] == watchdog.FaultToleranceDPExitOutput(dp_rank=3)
