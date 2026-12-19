# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import gc
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.model_executor.runner import base_cuda_graph_runner
from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Cycle:
    finalized = 0

    def __init__(self) -> None:
        self.self_ref = self

    def __del__(self) -> None:
        _Cycle.finalized += 1


@pytest.fixture(autouse=True)
def _restore_gc_state():
    threshold = gc.get_threshold()
    enabled = gc.isenabled()
    _Cycle.finalized = 0
    yield
    gc.set_threshold(*threshold)
    if enabled:
        gc.enable()
    else:
        gc.disable()


def test_cyclic_garbage_is_not_collected_until_capture_ends() -> None:
    with freeze_gc(enable_cudagraph_gc=False):
        gc.set_threshold(1)
        for _ in range(100):
            _Cycle()
        assert _Cycle.finalized == 0
    assert _Cycle.finalized == 100
    assert gc.isenabled()


def test_gc_disabled_by_the_caller_stays_disabled() -> None:
    gc.disable()
    with freeze_gc(enable_cudagraph_gc=False):
        pass
    assert not gc.isenabled()


@pytest.mark.parametrize("persistence", [True, False])
def test_exit_collect_only_without_persistence(
    monkeypatch: pytest.MonkeyPatch, persistence: bool
) -> None:
    """Under graph persistence the exit collects nothing (the heap stays frozen,
    the loop's garbage is left to the collector); without it the heap is
    unfrozen and collected, so frozen cyclic garbage is freed too."""
    monkeypatch.setattr(
        base_cuda_graph_runner,
        "get_foundry_adapter",
        lambda: SimpleNamespace(enabled=persistence),
    )
    old = _Cycle()  # alive at entry, so frozen; becomes garbage inside the loop
    try:
        with freeze_gc(enable_cudagraph_gc=False):
            del old
            _Cycle()  # created inside the loop, never frozen
        assert _Cycle.finalized == (0 if persistence else 2)
    finally:
        gc.unfreeze()
        gc.collect()


def test_persistence_does_not_count_the_frozen_heap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The count walks every frozen object; persistence never reads it."""
    monkeypatch.setattr(
        base_cuda_graph_runner,
        "get_foundry_adapter",
        lambda: SimpleNamespace(enabled=True),
    )

    def count():
        raise AssertionError("gc.get_freeze_count walks the frozen heap")

    monkeypatch.setattr(base_cuda_graph_runner.gc, "get_freeze_count", count)
    try:
        with freeze_gc(enable_cudagraph_gc=False):
            pass
    finally:
        gc.unfreeze()
        gc.collect()


@pytest.mark.parametrize("persistence", [True, False])
def test_an_exception_raised_by_the_loop_propagates(
    monkeypatch: pytest.MonkeyPatch, persistence: bool
) -> None:
    """A capture that raises inside the loop is not swallowed on exit, so a
    persistence SAVE cannot report success with graphs missing."""
    monkeypatch.setattr(
        base_cuda_graph_runner,
        "get_foundry_adapter",
        lambda: SimpleNamespace(enabled=persistence),
    )
    try:
        with pytest.raises(RuntimeError, match="capture failed"):
            with freeze_gc(enable_cudagraph_gc=False):
                raise RuntimeError("capture failed")
        assert gc.isenabled()
    finally:
        gc.unfreeze()
        gc.collect()


@pytest.mark.parametrize("persistence", [True, False])
def test_no_collection_under_persistence(
    monkeypatch: pytest.MonkeyPatch, persistence: bool
) -> None:
    """Graph persistence runs no collection at a loop's entry or exit: SAVE and
    LOAD reach each loop with the same heap, garbage included."""
    monkeypatch.setattr(
        base_cuda_graph_runner,
        "get_foundry_adapter",
        lambda: SimpleNamespace(enabled=persistence),
    )
    calls = []
    collect = gc.collect

    def counting_collect(*args):
        calls.append("collect")
        return collect(*args)

    monkeypatch.setattr(base_cuda_graph_runner.gc, "collect", counting_collect)
    gc.disable()  # no automatic collection frees the cycle first (the fixture restores)
    garbage = _Cycle()
    del garbage  # cyclic garbage alive at entry
    try:
        with freeze_gc(enable_cudagraph_gc=False):
            assert _Cycle.finalized == (0 if persistence else 1)
    finally:
        gc.unfreeze()
        collect()
    # Entry + exit without persistence, none under it.
    assert len(calls) == (0 if persistence else 2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
