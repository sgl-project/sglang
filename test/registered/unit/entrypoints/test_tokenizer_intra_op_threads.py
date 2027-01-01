import sys
from types import ModuleType

import pytest
import torch

from sglang.srt.entrypoints import http_server
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Started(Exception):
    pass


def _run_http_launcher(monkeypatch, record):
    monkeypatch.setattr(http_server.Engine, "_launch_subprocesses", record)
    http_server.launch_server(server_args=None)


def _run_ray_launcher(monkeypatch, record):
    # The real module imports ray, which the CPU suite does not install.
    ray_engine = ModuleType("sglang.srt.ray.engine")
    ray_engine.RayEngine = type(
        "RayEngine",
        (),
        {
            "_launch_subprocesses": record,
            "_stop_subprocesses": staticmethod(lambda *args: None),
        },
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.ray.engine", ray_engine)
    from sglang.srt.ray.http_server import launch_server

    launch_server(server_args=None)


@pytest.mark.parametrize("launcher", [_run_http_launcher, _run_ray_launcher])
def test_http_launchers_size_the_tokenizer_threads_before_the_engine(
    monkeypatch, launcher
):
    """`sglang serve --use-ray` must get the same tokenizer thread count as the
    default HTTP server: capped by the CPUs and at 48, never above torch's default."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.setattr(http_server, "_reserve_http_socket", lambda server_args: None)
    seen = []

    def record(*args, **kwargs):
        seen.append(torch.get_num_threads())
        raise _Started

    original = torch.get_num_threads()
    try:
        for default, cpus in ((64, 8), (64, 96), (4, 96)):
            monkeypatch.setattr(http_server, "available_cpu_count", lambda: cpus)
            torch.set_num_threads(default)
            with pytest.raises(_Started):
                launcher(monkeypatch, staticmethod(record))
    finally:
        torch.set_num_threads(original)
    assert seen == [8, 48, 4]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
