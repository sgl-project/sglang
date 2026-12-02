from unittest.mock import Mock

from sglang.srt.managers import data_parallel_controller as dpc
from sglang.srt.managers.io_struct import ActiveRanksOutput, RouteUpdateAckOutput
from sglang.srt.runtime_context import get_context


def test_dpc_updates_active_workers_before_ack(monkeypatch):
    controller = dpc.DataParallelController.__new__(dpc.DataParallelController)
    controller.max_dp_size = 3
    controller.dp_active = [True] * 3
    controller.send_to_tokenizer = object()

    def send(socket, ack):
        assert controller._active_workers == [0, 2]

    sender = Mock(side_effect=send)
    monkeypatch.setattr(dpc, "sock_send", sender)
    with get_context().override_server_args(
        enable_fault_tolerance=True, elastic_ep_backend="mooncake"
    ):
        controller.update_active_ranks(
            ActiveRanksOutput(status=[True, False, True], request_id="route")
        )
    sender.assert_called_once_with(
        controller.send_to_tokenizer, RouteUpdateAckOutput(request_id="route")
    )


def test_disconnected_worker_rejects_request_without_blocking(monkeypatch):
    controller = dpc.DataParallelController.__new__(dpc.DataParallelController)
    controller.workers = [object()]
    controller._active_workers = [0]
    controller._draining_slots = set()
    controller.round_robin_counter = 0
    controller.send_to_tokenizer = object()
    req = Mock(spec=dpc.TokenizedGenerateReqInput, rid="r", routed_dp_rank=None)
    sender = Mock(side_effect=[dpc.zmq.Again(), None])
    monkeypatch.setattr(dpc, "sock_send", sender)
    with get_context().override_server_args(enable_fault_tolerance=True):
        controller.round_robin_scheduler(req)
    send, reject = sender.call_args_list
    assert send.kwargs["flags"] == dpc.zmq.NOBLOCK
    assert reject.args[1].finished_reason["status_code"] == 503
