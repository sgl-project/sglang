"""The HTTP server binds host:port only after the model is loaded, so until then
the kernel may hand that port out as the ephemeral source port of an outbound
connection of this process or a child. launch_server binds the port before the
load and serves on that socket, without listening early, and leaves the port to
the launch paths that bind it themselves.
"""

import errno
import logging
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import uvicorn
from fastapi import FastAPI

from sglang.srt.entrypoints import http_server
from sglang.srt.runtime_context import create_context, use_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import get_free_port
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

HOST = "127.0.0.1"


class _LoadFailed(Exception):
    """Ends launch_server inside the model load."""


def _bind_error(host, port):
    # A plain bind, as any socket without SO_REUSEADDR (and bind(0)) performs it.
    with socket.socket() as probe:
        try:
            probe.bind((host, port))
        except OSError as error:
            return error
    return None


def _connect_error(host, port):
    with socket.socket() as client:
        client.settimeout(5)
        try:
            client.connect((host, port))
        except OSError as error:
            return error
    return None


def _close(reserved_socket):
    if reserved_socket is not None:
        reserved_socket.close()


def _launch(monkeypatch, server_args, during_load, http_server_func):
    # The real launch_server, with the model load and the serving replaced.
    def launch_subprocesses(**kwargs):
        during_load()
        return (
            None,
            None,
            None,
            SimpleNamespace(scheduler_infos=[], reserved_metrics_socket=None),
            None,
            [],
        )

    monkeypatch.setattr(http_server.Engine, "_launch_subprocesses", launch_subprocesses)
    monkeypatch.setattr(
        http_server, "get_parallel", lambda: SimpleNamespace(node_rank=0)
    )
    monkeypatch.setattr(http_server, "_setup_and_run_http_server", http_server_func)
    http_server.launch_server(server_args)


@pytest.fixture
def uvicorn_errors(monkeypatch):
    # uvicorn.Config re-runs dictConfig, which drops handlers added to its loggers.
    messages = []
    monkeypatch.setattr(
        logging.getLogger("uvicorn.error"),
        "error",
        lambda message, *args, **kwargs: messages.append(str(message)),
    )
    return messages


@pytest.fixture(autouse=True)
def no_rust_server(monkeypatch):
    monkeypatch.delenv("SGLANG_RUST_SERVER", raising=False)


def test_http_port_stays_taken_while_the_model_loads(monkeypatch):
    """During the load the port cannot be bound, and clients are refused at
    once rather than accepted by a socket nobody serves yet."""
    port = get_free_port()
    probe = {}

    def during_load():
        probe["bind"] = _bind_error(HOST, port)
        probe["connect"] = _connect_error(HOST, port)

    def run_http_server(*args, **kwargs):
        reserved_socket = kwargs["reserved_socket"]
        probe["inheritable"] = reserved_socket.get_inheritable()
        _close(reserved_socket)

    _launch(
        monkeypatch,
        ServerArgs(model_path="dummy", host=HOST, port=port),
        during_load,
        run_http_server,
    )
    assert probe["bind"] is not None and probe["bind"].errno == errno.EADDRINUSE
    assert isinstance(probe["connect"], ConnectionRefusedError)
    assert probe["inheritable"] is False


def test_port_is_released_when_the_load_fails(monkeypatch):
    port = get_free_port()

    def during_load():
        raise _LoadFailed

    with pytest.raises(_LoadFailed):
        _launch(
            monkeypatch,
            ServerArgs(model_path="dummy", host=HOST, port=port),
            during_load,
            lambda *args, **kwargs: None,
        )
    assert _bind_error(HOST, port) is None


def test_busy_port_falls_back_to_the_servers_own_bind(monkeypatch):
    """A port in use at launch may free up during the load, so the launch goes on."""
    received = {}
    with socket.socket() as holder:
        holder.bind((HOST, 0))
        holder.listen()
        port = holder.getsockname()[1]

        def run_http_server(*args, **kwargs):
            received["reserved_socket"] = kwargs["reserved_socket"]

        _launch(
            monkeypatch,
            ServerArgs(model_path="dummy", host=HOST, port=port),
            lambda: None,
            run_http_server,
        )
    assert received["reserved_socket"] is None


@pytest.mark.parametrize("reserve_port", [True, False])
def test_port_conflict_aborts_before_warmup(monkeypatch, uvicorn_errors, reserve_port):
    """A launch that loses the port must fail before warming up the other server."""
    monkeypatch.setattr(http_server, "app", FastAPI(lifespan=http_server.lifespan))
    monkeypatch.setattr(http_server, "_global_state", None)
    # A regression must not leave the test running a listenerless server.
    monkeypatch.setattr(uvicorn.Server, "main_loop", AsyncMock())
    warmed_up = threading.Event()

    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind((HOST, 0))
        args = ServerArgs(model_path="dummy", host=HOST, port=other.getsockname()[1])
        reserved = http_server._reserve_http_socket(args) if reserve_port else None
        try:
            if reserve_port:
                assert reserved is not None
            other.listen()
            with (
                use_context(create_context(args, role="tokenizer")),
                pytest.raises(SystemExit) as exc,
            ):
                http_server._setup_and_run_http_server(
                    args,
                    tokenizer_manager=MagicMock(),
                    template_manager=MagicMock(),
                    port_args=None,
                    scheduler_infos=[{}],
                    subprocess_watchdog=None,
                    execute_warmup_func=lambda _: warmed_up.set(),
                    reserved_socket=reserved,
                )
        finally:
            _close(reserved)

    assert exc.value.code != 0
    assert f"[Errno {errno.EADDRINUSE}]" in "\n".join(uvicorn_errors)
    assert not warmed_up.is_set()


def test_uvicorn_serves_on_a_bound_socket_it_did_not_listen_on():
    port = get_free_port()
    reserved_socket = http_server._reserve_http_socket(
        ServerArgs(model_path="dummy", host=HOST, port=port)
    )
    config = uvicorn.Config(
        "starlette.applications:Starlette",
        host=HOST,
        port=port,
        factory=True,
        lifespan="off",
        log_level="error",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [reserved_socket]})
    thread.start()
    try:
        deadline = time.monotonic() + 60
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        with socket.create_connection((HOST, port), timeout=60) as connection:
            connection.sendall(b"GET /openapi.json HTTP/1.0\r\n\r\n")
            response = connection.recv(1024)
    finally:
        server.should_exit = True
        thread.join(timeout=60)
        reserved_socket.close()
    assert b"404 Not Found" in response


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
