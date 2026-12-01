"""Exercise Linux process ownership and the bounded native Shutdown exit."""

import multiprocessing as mp
import os
import signal
import socket
import time

import pytest

from sglang.srt.rust_server import shutdown
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="extra-test-cpu-intel")


def _listener(ready, send, reported, name):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
    if not send.wait(30):
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        for data in (b"rpc-started", b"rpc-drained"):
            sock.sendto(data, "\0" + name)
    reported.set()
    time.sleep(60)


def test_owned_rpc_drain_bounds_and_reports_wedged_scheduler(monkeypatch):
    monkeypatch.setattr(shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 0)
    ctx = mp.get_context("fork")
    ready, send, reported = ctx.Event(), ctx.Event(), ctx.Event()
    name = f"sglang-launcher-{os.getpid()}-{time.monotonic_ns()}"
    child = ctx.Process(target=_listener, args=(ready, send, reported, name))
    drain = shutdown.RustServerSigtermDrain([child], [child], None, name)
    child.start()
    try:
        assert ready.wait(30)
        send.set()
        assert reported.wait(30)
        drain._poll_notify()
        assert drain._adopted_listener_drain and drain._drain_ended
        with pytest.raises(SystemExit) as error:
            drain.wait()
        assert error.value.code == os.EX_TEMPFAIL
        assert child.exitcode == -signal.SIGKILL
    finally:
        if child.is_alive():
            child.kill()
        child.join(10)
        drain._notify.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
