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
from unittest.mock import call, patch

import pytest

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
    with patch.object(gc, "collect", wraps=gc.collect) as collect:
        with startup_capture_gc_sequence() as sequence:
            with freeze_gc(False):
                pass
            assert sequence.full_cleanup_completed
            assert collect.call_args_list == [call(), call()]
            collect.reset_mock()

            sequence.reuse_next_entry = sequence.full_cleanup_completed
            with freeze_gc(False):
                pass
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


@pytest.mark.parametrize("prefill", ["skipped", "caller_disabled", "opt_in"])
def test_startup_gc_without_completed_prefill_uses_full_entry(prefill: str) -> None:
    gc.enable()
    with patch.object(gc, "collect", wraps=gc.collect) as collect:
        with startup_capture_gc_sequence() as sequence:
            if prefill == "caller_disabled":
                gc.disable()
                try:
                    with freeze_gc(False):
                        pass
                finally:
                    gc.enable()
            elif prefill == "opt_in":
                with freeze_gc(True):
                    pass
            assert not sequence.full_cleanup_completed
            collect.reset_mock()

            sequence.reuse_next_entry = sequence.full_cleanup_completed
            with freeze_gc(False):
                pass
            assert collect.call_args_list == [call(), call()]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
