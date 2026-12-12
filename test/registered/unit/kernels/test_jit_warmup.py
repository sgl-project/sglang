import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier, Event, get_ident, local

import pytest
import torch

from sglang.kernels.jit import warmup
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def cuda(monkeypatch):
    caller = get_ident()
    device = local()
    device.index = 0

    def set_device(index):
        assert get_ident() != caller
        device.index = index

    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device.index)
    yield device
    warmup.join()


def test_submit_sets_device_on_each_worker(cuda):
    ready = Barrier(2)
    seen = {}

    def build(expected):
        seen[expected] = (get_ident(), torch.cuda.current_device())
        ready.wait(timeout=5)

    for index in (2, 5):
        cuda.index = index
        warmup.submit(partial(build, index))
    warmup.join()

    assert {key: index for key, (_, index) in seen.items()} == {2: 2, 5: 5}
    assert seen[2][0] != seen[5][0]


def test_submit_bounds_workers_and_deduplicates_callable(cuda):
    occupied = Barrier(5)
    release = Event()
    queued = Event()
    builds = []

    def hold(index):
        builds.append(index)
        occupied.wait(timeout=5)
        assert release.wait(5)

    try:
        for index in range(4):
            builder = partial(hold, index)
            warmup.submit(builder)
            warmup.submit(builder)
        occupied.wait(timeout=5)
        warmup.submit(queued.set)
        assert not queued.wait(0.1)
    finally:
        release.set()
    warmup.join()

    assert queued.is_set()
    assert sorted(builds) == [0, 1, 2, 3]
    warmup.join()


def test_join_drains_builds_before_propagating_error(cuda):
    failed = Event()
    release = Event()
    drained = Event()

    def fail():
        failed.set()
        raise ValueError("build failed")

    def finish():
        assert release.wait(5)
        drained.set()

    warmup.submit(fail)
    warmup.submit(finish)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            joining = pool.submit(warmup.join)
            assert failed.wait(5)
            assert not joining.done()
        finally:
            release.set()
        with pytest.raises(ValueError, match="build failed"):
            joining.result(timeout=5)
    assert drained.is_set()
    warmup.join()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
