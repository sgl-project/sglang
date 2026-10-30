from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq

from sglang.multimodal_gen.runtime.disaggregation import orchestrator
from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
    SchedulerDisaggMixin,
)
from sglang.multimodal_gen.runtime.utils.common import get_zmq_socket
from sglang.srt.utils import network


def _bind_any(context: zmq.Context) -> tuple[zmq.Socket, str]:
    sock = context.socket(zmq.ROUTER)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    return sock, f"tcp://127.0.0.1:{port}"


def test_same_port_bind_fails_instead_of_moving_to_another_port():
    # A peer that connects to the configured endpoint would reach whoever holds it.
    context = zmq.Context()
    holder, endpoint = _bind_any(context)
    try:
        with pytest.raises(zmq.ZMQError) as exc:
            get_zmq_socket(
                context, zmq.ROUTER, endpoint, True, max_bind_retries=2, same_port=True
            )
        assert exc.value.errno == zmq.EADDRINUSE
    finally:
        holder.close(linger=0)
        context.destroy(linger=0)


def test_same_port_bind_succeeds_once_port_is_free():
    context = zmq.Context()
    holder, endpoint = _bind_any(context)
    holder.close(linger=0)
    try:
        sock, actual = get_zmq_socket(
            context, zmq.ROUTER, endpoint, True, max_bind_retries=2, same_port=True
        )
        assert actual == endpoint
        sock.close(linger=0)
    finally:
        context.destroy(linger=0)


def test_scheduler_ingress_binds_configured_port_only(monkeypatch):
    from sglang.multimodal_gen.runtime.managers import scheduler as scheduler_module

    class _Stop(Exception):
        pass

    calls = []

    def _record(context, socket_type, endpoint, bind, **kwargs):
        calls.append((endpoint, bind, kwargs))
        raise _Stop

    monkeypatch.setattr(scheduler_module, "set_global_server_args", lambda **_: None)
    monkeypatch.setattr(scheduler_module, "configure_media_url_policy", lambda _: None)
    monkeypatch.setattr(scheduler_module, "get_zmq_socket", _record)
    server_args = SimpleNamespace(
        num_gpus=1,
        dp_size=1,
        scheduler_endpoint_for=lambda replica: "tcp://127.0.0.1:5555",
    )
    with pytest.raises(_Stop):
        scheduler_module.Scheduler(server_args, gpu_id=0, port_args=None)
    assert calls == [("tcp://127.0.0.1:5555", True, {"same_port": True})]


def test_scheduler_ingress_reports_the_port_it_bound(monkeypatch):
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.managers import scheduler as scheduler_module

    class _Stop(Exception):
        pass

    def _stop(**_):
        raise _Stop

    bound = []

    def _bind(*args, **kwargs):
        bound.append(get_zmq_socket(*args, **kwargs))
        return bound[-1]

    monkeypatch.setattr(scheduler_module, "set_global_server_args", lambda **_: None)
    monkeypatch.setattr(scheduler_module, "get_zmq_socket", _bind)
    monkeypatch.setattr(scheduler_module, "GPUWorker", _stop)
    monkeypatch.setattr(scheduler_module, "CPUWorker", _stop)
    server_args = SimpleNamespace(
        num_gpus=1,
        dp_size=1,
        scheduler_ports=[0],
        progress_endpoint=None,
        cancel_endpoint=None,
        scheduler_endpoint_for=lambda replica: "tcp://127.0.0.1:0",
    )
    with pytest.raises(_Stop):
        scheduler_module.Scheduler(
            server_args, gpu_id=0, port_args=SimpleNamespace(master_port=None)
        )
    socket, returned_endpoint = bound[0]
    try:
        # The bind helper echoes port 0; clients need the port the OS assigned.
        assert returned_endpoint == "tcp://127.0.0.1:0"
        bound_port = int(socket.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1])
        assert bound_port > 0
        assert server_args.scheduler_ports == [bound_port]
    finally:
        socket.close(linger=0)
        socket.context.destroy(linger=0)


@pytest.mark.parametrize(
    "occupied", [None, "frontend", "encoder", "denoiser", "decoder"]
)
def test_orchestrator_fixed_endpoints_and_startup_failure(monkeypatch, occupied):
    context = zmq.Context()
    holder, endpoint = _bind_any(context)
    endpoints = {
        name: endpoint if name == occupied else f"inproc://test-{name}"
        for name in ("frontend", "encoder", "denoiser", "decoder")
    }
    calls = []

    def bind_socket(context, socket_type, endpoint, bind, **kwargs):
        if bind:
            calls.append((endpoint, kwargs))
        return get_zmq_socket(
            context, socket_type, endpoint, bind, max_bind_retries=1, **kwargs
        )

    monkeypatch.setattr(orchestrator, "get_zmq_socket", bind_socket)
    server = orchestrator.DiffusionServer(
        frontend_endpoint=endpoints["frontend"],
        encoder_work_endpoints=[],
        denoiser_work_endpoints=["inproc://test-worker"],
        decoder_work_endpoints=[],
        encoder_result_endpoint=endpoints["encoder"],
        denoiser_result_endpoint=endpoints["denoiser"],
        decoder_result_endpoint=endpoints["decoder"],
    )
    try:
        server.start()
        thread = server._thread
        if occupied is None:
            assert server.wait_ready(timeout=5)
            assert [ep for ep, _ in calls] == list(endpoints.values())
        else:
            with pytest.raises(RuntimeError, match="failed to bind sockets") as exc:
                server.wait_ready(timeout=5)
            assert isinstance(exc.value.__cause__, zmq.ZMQError)
            assert exc.value.__cause__.errno == zmq.EADDRINUSE
            assert calls[-1][0] == endpoint
            assert server._context.closed
        assert calls[0][1] == {"same_port": True}
        assert all(
            kwargs == {"same_port": True, "use_peer_policy": True}
            for _, kwargs in calls[1:]
        )
    finally:
        server.stop()
        holder.close(linger=0)
        context.destroy(linger=0)
    assert not thread.is_alive()
    assert server._context.closed


@pytest.mark.parametrize("host", ["0.0.0.0", "[::]", "[::ffff:0.0.0.0]", "*"])
def test_pool_work_rejects_wildcard_before_opening_socket(host):
    worker = SchedulerDisaggMixin()
    worker.gpu_id = 0
    worker.context = Mock()
    worker.server_args = SimpleNamespace(pool_work_endpoint=f"tcp://{host}:1234")
    with pytest.raises(ValueError, match="concrete address"):
        worker._init_disagg_sockets()
    worker.context.socket.assert_not_called()


def test_pool_reapplies_peer_policy_on_bind_retry(monkeypatch):
    context = Mock()
    first, retry, outbound = Mock(), Mock(), Mock()
    context.socket.side_effect = [first, retry, outbound]
    first.bind.side_effect = zmq.ZMQError(zmq.EADDRINUSE)
    events = []
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(
        network, "restrict_zmq_peers", lambda ctx, sock: events.append(sock)
    )
    monkeypatch.setattr(network, "zmq_connect", Mock())
    retry.bind.side_effect = lambda _: events.append("bound")
    worker = SchedulerDisaggMixin()
    worker.gpu_id = 0
    worker.context = context
    worker._disagg_role = SimpleNamespace(value="encoder")
    worker.server_args = SimpleNamespace(
        pool_work_endpoint="tcp://127.0.0.1:1234",
        pool_result_endpoint="tcp://127.0.0.1:1235",
    )
    worker._init_disagg_sockets()
    assert events == [first, retry, "bound"]
    retry.bind.assert_called_once_with(worker.server_args.pool_work_endpoint)
    network.zmq_connect.assert_called_once_with(
        outbound, worker.server_args.pool_result_endpoint
    )
