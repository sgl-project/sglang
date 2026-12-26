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
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest

from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
    freeze_gc,
    startup_capture_gc_sequence,
)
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
    gc.enable()
    with freeze_gc(enable_cudagraph_gc=False):
        gc.set_threshold(1)
        for _ in range(100):
            _Cycle()
        assert not gc.isenabled()
        assert _Cycle.finalized == 0
        for enable_cudagraph_gc in (False, True):
            with freeze_gc(enable_cudagraph_gc):
                assert not gc.isenabled()
                assert _Cycle.finalized == 0
        assert not gc.isenabled()
        assert _Cycle.finalized == 0
    assert gc.isenabled()
    assert _Cycle.finalized == 100


def test_gc_disabled_by_the_caller_stays_disabled() -> None:
    gc.disable()
    _Cycle()
    for enable_cudagraph_gc in (False, True):
        with freeze_gc(enable_cudagraph_gc):
            assert not gc.isenabled()
            assert _Cycle.finalized == 0
        assert not gc.isenabled()
        assert _Cycle.finalized == 0
    gc.collect()
    assert _Cycle.finalized == 1


def test_capture_gc_opt_in_and_exception_restoration() -> None:
    gc.enable()
    gc.set_threshold(0)
    _Cycle()
    with freeze_gc(enable_cudagraph_gc=True):
        assert gc.isenabled()
        assert _Cycle.finalized == 1
        _Cycle()
    assert gc.isenabled()
    assert _Cycle.finalized == 1
    with pytest.raises(RuntimeError, match="capture failed"):
        with freeze_gc(enable_cudagraph_gc=False):
            assert not gc.isenabled()
            raise RuntimeError("capture failed")
    assert gc.isenabled()
    assert _Cycle.finalized == 2


def test_capture_preserves_permanent_generation() -> None:
    script = dedent(
        """
        import gc
        import weakref
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
            freeze_gc,
        )

        class Cycle:
            def __init__(self):
                self.ref = self

        gc.enable()
        gc.unfreeze()
        gc.collect()
        # Startup: no application-level heap freeze.
        with freeze_gc(enable_cudagraph_gc=False):
            live = Cycle()
            live_ref = weakref.ref(live)
        del live
        gc.collect()
        assert live_ref() is None

        # Recapture: an existing serving heap freeze.
        existing = Cycle()
        existing_ref = weakref.ref(existing)
        gc.freeze()
        del existing
        with freeze_gc(enable_cudagraph_gc=False):
            assert existing_ref() is not None
            new = Cycle()
            new_ref = weakref.ref(new)
        del new
        gc.collect()
        assert existing_ref() is not None
        assert new_ref() is None
        gc.unfreeze()
        gc.collect()
        assert existing_ref() is None
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_startup_gc_reuse_is_one_shot() -> None:
    gc.enable()
    gc.set_threshold(0)
    with patch.object(gc, "collect", wraps=gc.collect) as collect:
        with startup_capture_gc_sequence() as sequence:
            with freeze_gc(False):
                old_cycle = _Cycle()
            assert sequence.full_cleanup_completed
            assert collect.call_args_list == [call(), call()]
            del old_cycle
            assert _Cycle.finalized == 0
            collect.reset_mock()

            sequence.reuse_next_entry = sequence.full_cleanup_completed
            with freeze_gc(False):
                assert not gc.isenabled()
                assert _Cycle.finalized == 0
            assert gc.isenabled()
            assert _Cycle.finalized == 1
            assert collect.call_args_list == [call(0), call()]
            collect.reset_mock()

            with freeze_gc(False):
                pass
            assert collect.call_args_list == [call(), call()]
            collect.reset_mock()

        with freeze_gc(False):
            pass
        assert collect.call_args_list == [call(), call()]
        collect.reset_mock()

        with pytest.raises(RuntimeError, match="startup failed"):
            with startup_capture_gc_sequence() as sequence:
                sequence.reuse_next_entry = True
                raise RuntimeError("startup failed")
        with freeze_gc(False):
            pass
        assert collect.call_args_list == [call(), call()]


@pytest.mark.parametrize(
    "is_cuda,prefill_mode,expected_decode_entry",
    [
        (True, "normal", 0),
        (True, "skipped", 2),
        (True, "caller_disabled", 2),
        (True, "opt_in", 2),
        (False, "normal", 2),
    ],
)
def test_startup_gc_reuse_orchestration(
    monkeypatch, is_cuda: bool, prefill_mode: str, expected_decode_entry: int
) -> None:
    gc.enable()
    gc.set_threshold(0)
    eager_runner = SimpleNamespace()
    intermediate_generations = []
    decode_generations = []

    def result(phase):
        return cuda_graph_setup.GraphCapture(
            runner=None, memory_phase=phase, memory_usage_gb=0, capture_time=0
        )

    with patch.object(gc, "collect", wraps=gc.collect) as collect:

        def generations_since(start):
            return [
                invocation.args[0] if invocation.args else 2
                for invocation in collect.call_args_list[start:]
            ]

        def capture_prefill_graph(**kwargs):
            if prefill_mode == "normal":
                with freeze_gc(False):
                    pass
            elif prefill_mode == "caller_disabled":
                gc.disable()
                try:
                    with freeze_gc(False):
                        assert not gc.isenabled()
                finally:
                    gc.enable()
            elif prefill_mode == "opt_in":
                with freeze_gc(True):
                    pass
            return result("prefill")

        def maybe_init_uocr_greedy_graph():
            start = len(collect.call_args_list)
            with freeze_gc(False):
                pass
            intermediate_generations.extend(generations_since(start))

        def capture_decode_graph(**kwargs):
            start = len(collect.call_args_list)
            with freeze_gc(False):
                assert not gc.isenabled()
            decode_generations.extend(generations_since(start))
            return result("decode")

        model_runner = SimpleNamespace(
            device="cuda",
            is_draft_worker=False,
            maybe_init_uocr_greedy_graph=maybe_init_uocr_greedy_graph,
        )
        platform = SimpleNamespace(
            capabilities=SimpleNamespace(graph_capture=True), is_cuda=lambda: is_cuda
        )
        monkeypatch.setattr(cuda_graph_setup, "current_platform", platform)
        monkeypatch.setattr(
            cuda_graph_setup,
            "GraphSharedOutput",
            SimpleNamespace(create_for_model_runner=lambda runner: None),
        )
        monkeypatch.setattr(
            cuda_graph_setup, "EagerRunner", lambda *a, **kw: eager_runner
        )
        monkeypatch.setattr(
            cuda_graph_setup,
            "refresh_deep_gemm_layout_memory_budget",
            lambda runner: None,
        )
        monkeypatch.setattr(
            cuda_graph_setup, "finalize_cuda_graph_capture", lambda runner: None
        )
        monkeypatch.setattr(
            cuda_graph_setup, "capture_prefill_graph", capture_prefill_graph
        )
        monkeypatch.setattr(
            cuda_graph_setup, "capture_decode_graph", capture_decode_graph
        )
        cuda_graph_setup.capture_cuda_graphs(model_runner=model_runner)
        assert gc.isenabled()
        assert intermediate_generations == [2, 2]
        assert decode_generations == [expected_decode_entry, 2]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
