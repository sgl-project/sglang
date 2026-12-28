"""With --enable-http-worker-reuseport every uvicorn worker must own a private
SO_REUSEPORT listener on the configured address, a replaced worker must get a
fresh one, and a second server on the same fixed host:port must still fail to
start instead of silently joining the first server's reuseport group.
"""

import signal
import socket
import sys

import pytest
import uvicorn
from uvicorn.supervisors.multiprocess import SIGNALS

from sglang.srt.entrypoints import http_server
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cpu_ci(est_time=12, stage="nightly", runner_config="cpu-intel-ut")


@pytest.fixture(autouse=True)
def restore_signal_handlers():
    # Multiprocess.__init__ replaces process-wide signal handlers.
    handlers = {sig: signal.getsignal(sig) for sig in SIGNALS}
    yield
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


@pytest.fixture
def config(free_tcp_port_factory):
    return uvicorn.Config(
        "starlette.applications:Starlette",
        host="127.0.0.1",
        port=free_tcp_port_factory(socket.AF_INET),
        workers=4,
        factory=True,
        lifespan="off",
        log_level="error",
    )


def test_real_uvicorn_worker_accepts_on_private_listener(config):
    config.workers = 1
    supervisor = http_server._ReusePortMultiprocess(config)
    supervisor.init_processes()
    try:
        assert supervisor._reserved_socket is None and not supervisor._handed_out
        # The listener accepts at once; the reply waits for the spawned worker,
        # which re-imports this module and its server imports before serving.
        with socket.create_connection(
            (config.host, config.port), timeout=120
        ) as connection:
            connection.sendall(b"GET /openapi.json HTTP/1.0\r\n\r\n")
            assert b"404 Not Found" in connection.recv(1024)
    finally:
        supervisor.terminate_all()
        supervisor.join_all()


def test_supervisor_forwards_sigquit_to_handler_installed_before_it(config):
    """uvicorn's supervisor must not swallow a failed child's SIGQUIT, or the
    server keeps serving after its schedulers die."""
    received = []
    signal.signal(signal.SIGQUIT, lambda signum, frame: received.append(signum))
    supervisor = http_server._SigquitForwardingMultiprocess(config, sockets=[])

    signal.raise_signal(signal.SIGQUIT)
    assert received == []  # uvicorn's own handler only queues it
    supervisor.handle_signals()

    assert received == [signal.SIGQUIT]
    assert issubclass(
        http_server._ReusePortMultiprocess, http_server._SigquitForwardingMultiprocess
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
