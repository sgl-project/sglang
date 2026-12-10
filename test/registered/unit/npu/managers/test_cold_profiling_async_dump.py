"""CPU regressions for the cold NPU profiling dump handler and its wiring.

Mid-run dumps (idle timeout, batch cap, or the profiler schedule completing
inside ``prof.step()``) must parse in the background: parsing one request's
worth of data takes ~70 s (3.6 GB) and runs on the scheduler thread, so an
inline parse stalls every queued request.  Only the shutdown dump may parse
inline, because the process is about to exit and a background parser would be
killed before it finishes.

Run directly:
    python -m pytest test/registered/unit/npu/managers/test_cold_profiling_async_dump.py
"""

import ast
import importlib.util
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from sglang.srt.managers.scheduler_pp_mixin import (
    SchedulerPPMixin,
    _cold_prof_trace_handler,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV_ASYNC_DUMP = "PROFILING_ASYNC_DUMP"
PROF_PATH = "/tmp/cold-prof"
FACTORY = "_cold_prof_trace_handler"
MID_RUN_REASONS = ("idle-timeout", "batch-cap", "schedule-complete")
COLD_PROF_MODULES = (
    "sglang.srt.managers.scheduler_pp_mixin",
    "sglang.srt.disaggregation.prefill",
    "sglang.srt.managers.scheduler",
)


class _FakeTorchNpu:
    """Stand-in for the ``torch_npu`` module that the factory imports lazily."""

    def __init__(self):
        self.original_handler = Mock(name="original_handler")
        self.tensorboard_trace_handler = Mock(
            name="tensorboard_trace_handler", return_value=self.original_handler
        )
        self.profiler = SimpleNamespace(
            tensorboard_trace_handler=self.tensorboard_trace_handler
        )


def _make_owner(**overrides):
    attrs = {"_cold_prof_sync_dump": False}
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _dump(handler):
    """Fire ``on_trace_ready`` once and return the mocked ``analyse``."""
    prof_inst = SimpleNamespace(prof_if=SimpleNamespace(analyse=Mock()))
    handler(prof_inst)
    return prof_inst.prof_if.analyse


def _make_scheduler(prof, **overrides):
    attrs = {
        "_cold_prof": prof,
        "_cold_prof_started": True,
        "_cold_prof_stepped": 0,
        "_cold_prof_total_steps": 2,
        "_cold_prof_cnt": 3,
        "_cold_prof_sync_dump": False,
    }
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _module_source(module_name):
    """Read a module's source without importing it (``scheduler.py`` is heavy)."""
    origin = importlib.util.find_spec(module_name).origin
    with open(origin, encoding="utf-8") as f:
        return f.read()


def _factory_def(tree):
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == FACTORY
    )


def _assigns(func, attr, value):
    """Whether ``func`` contains ``self.<attr> = <value>``."""
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == attr
            and ast.unparse(node.value) == repr(value)
        ):
            return True
    return False


class TestColdProfTraceHandler(CustomTestCase):
    def setUp(self):
        self.fake_npu = _FakeTorchNpu()
        self._npu_patch = patch.dict(sys.modules, {"torch_npu": self.fake_npu})
        self._npu_patch.start()
        self.addCleanup(self._npu_patch.stop)

    def test_mid_run_dump_parses_in_background(self):
        analyse = _dump(_cold_prof_trace_handler(_make_owner(), PROF_PATH))
        analyse.assert_called_once_with(async_mode=True)

    def test_shutdown_dump_parses_inline(self):
        owner = _make_owner(_cold_prof_sync_dump=True)
        analyse = _dump(_cold_prof_trace_handler(owner, PROF_PATH))
        analyse.assert_called_once_with(async_mode=False)

    def test_env_zero_forces_inline_dump(self):
        for sync_flag in (False, True):
            with self.subTest(sync_flag=sync_flag):
                owner = _make_owner(_cold_prof_sync_dump=sync_flag)
                with patch.dict(os.environ, {ENV_ASYNC_DUMP: "0"}):
                    analyse = _dump(_cold_prof_trace_handler(owner, PROF_PATH))
                analyse.assert_called_once_with(async_mode=False)

    def test_env_one_keeps_background_dump(self):
        with patch.dict(os.environ, {ENV_ASYNC_DUMP: "1"}):
            analyse = _dump(_cold_prof_trace_handler(_make_owner(), PROF_PATH))
        analyse.assert_called_once_with(async_mode=True)

    def test_env_unset_defaults_to_background_dump(self):
        with patch.dict(os.environ):
            os.environ.pop(ENV_ASYNC_DUMP, None)
            analyse = _dump(_cold_prof_trace_handler(_make_owner(), PROF_PATH))
        analyse.assert_called_once_with(async_mode=True)

    def test_env_other_values_keep_background_dump(self):
        for value in ("", "00", "false", "no", "true"):
            with self.subTest(value=value):
                with patch.dict(os.environ, {ENV_ASYNC_DUMP: value}):
                    analyse = _dump(_cold_prof_trace_handler(_make_owner(), PROF_PATH))
                analyse.assert_called_once_with(async_mode=True)

    def test_flag_is_read_when_the_dump_fires(self):
        owner = _make_owner()
        handler = _cold_prof_trace_handler(owner, PROF_PATH)
        prof_inst = SimpleNamespace(prof_if=SimpleNamespace(analyse=Mock()))
        handler(prof_inst)
        owner._cold_prof_sync_dump = True
        handler(prof_inst)
        self.assertEqual(
            prof_inst.prof_if.analyse.call_args_list,
            [call(async_mode=True), call(async_mode=False)],
        )

    def test_owner_without_flag_defaults_to_background_dump(self):
        analyse = _dump(_cold_prof_trace_handler(SimpleNamespace(), PROF_PATH))
        analyse.assert_called_once_with(async_mode=True)

    def test_only_path_initialisation_is_delegated(self):
        handler = _cold_prof_trace_handler(_make_owner(), PROF_PATH)
        _dump(handler)
        _dump(handler)
        self.fake_npu.tensorboard_trace_handler.assert_called_once_with(PROF_PATH)
        self.fake_npu.original_handler.assert_not_called()

    def test_dump_decision_is_logged(self):
        with self.assertLogs(
            "sglang.srt.managers.scheduler_pp_mixin", level="INFO"
        ) as logs:
            _dump(_cold_prof_trace_handler(_make_owner(), PROF_PATH))
        self.assertIn("background", logs.output[0])

        with self.assertLogs(
            "sglang.srt.managers.scheduler_pp_mixin", level="INFO"
        ) as logs:
            _dump(
                _cold_prof_trace_handler(
                    _make_owner(_cold_prof_sync_dump=True), PROF_PATH
                )
            )
        self.assertIn("synchronously", logs.output[0])


class TestColdProfilingFinish(CustomTestCase):
    """``_cold_profiling_finish`` must pick the dump mode before it pads steps."""

    def _finish(self, scheduler, reason):
        with patch.object(
            torch, "npu", SimpleNamespace(synchronize=Mock()), create=True
        ):
            SchedulerPPMixin._cold_profiling_finish(scheduler, reason)

    def test_shutdown_marks_inline_dump_before_padding(self):
        seen = []
        prof = Mock()
        scheduler = _make_scheduler(prof)
        prof.step.side_effect = lambda: seen.append(scheduler._cold_prof_sync_dump)
        self._finish(scheduler, "shutdown")
        self.assertEqual(seen, [True, True])
        self.assertTrue(scheduler._cold_prof_sync_dump)
        prof.stop.assert_called_once_with()

    def test_mid_run_reasons_keep_the_background_dump(self):
        for reason in MID_RUN_REASONS:
            with self.subTest(reason=reason):
                seen = []
                prof = Mock()
                scheduler = _make_scheduler(prof)
                prof.step.side_effect = lambda: seen.append(
                    scheduler._cold_prof_sync_dump
                )
                self._finish(scheduler, reason)
                self.assertEqual(seen, [False, False])
                self.assertFalse(scheduler._cold_prof_sync_dump)

    def test_padding_completes_the_schedule_before_stopping(self):
        prof = Mock()
        scheduler = _make_scheduler(
            prof, _cold_prof_stepped=1, _cold_prof_total_steps=3
        )
        self._finish(scheduler, "batch-cap")
        self.assertEqual(prof.step.call_count, 2)
        self.assertEqual(scheduler._cold_prof_stepped, 3)
        prof.stop.assert_called_once_with()
        self.assertIsNone(scheduler._cold_prof)

    def test_never_started_profiler_is_dropped_without_a_dump(self):
        prof = Mock()
        scheduler = _make_scheduler(prof, _cold_prof_started=False)
        self._finish(scheduler, "shutdown")
        prof.step.assert_not_called()
        prof.stop.assert_not_called()
        self.assertIsNone(scheduler._cold_prof)
        self.assertFalse(scheduler._cold_prof_sync_dump)

    def test_missing_profiler_is_a_noop(self):
        scheduler = _make_scheduler(None)
        self._finish(scheduler, "shutdown")
        self.assertFalse(scheduler._cold_prof_sync_dump)


class TestColdProfWiring(CustomTestCase):
    """The cold-profiler construction sites must share one dump policy."""

    def test_every_trace_ready_site_uses_the_shared_handler(self):
        for module_name in COLD_PROF_MODULES:
            with self.subTest(module=module_name):
                tree = ast.parse(_module_source(module_name))
                sites = [
                    kw.value
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    for kw in node.keywords
                    if kw.arg == "on_trace_ready"
                ]
                self.assertGreaterEqual(len(sites), 1)
                for handler in sites:
                    self.assertIsInstance(handler, ast.Call)
                    self.assertEqual(ast.unparse(handler.func), FACTORY)
                    self.assertEqual(len(handler.args), 2)
                    self.assertEqual(handler.keywords, [])

    def test_trace_handler_is_only_used_for_path_initialisation(self):
        for module_name in COLD_PROF_MODULES:
            with self.subTest(module=module_name):
                tree = ast.parse(_module_source(module_name))
                calls = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and ast.unparse(node.func).endswith("tensorboard_trace_handler")
                ]
                if module_name.endswith("scheduler_pp_mixin"):
                    self.assertEqual(len(calls), 1)
                    self.assertTrue(
                        any(node is calls[0] for node in ast.walk(_factory_def(tree)))
                    )
                else:
                    self.assertEqual(calls, [])

    def test_torch_npu_import_stays_inside_the_factory(self):
        tree = ast.parse(_module_source("sglang.srt.managers.scheduler_pp_mixin"))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.assertNotIn("torch_npu", [alias.name for alias in node.names])
        imports = [
            node
            for node in ast.walk(_factory_def(tree))
            if isinstance(node, ast.Import)
            and any(alias.name == "torch_npu" for alias in node.names)
        ]
        self.assertEqual(len(imports), 1)

    def test_dump_flag_is_reset_with_the_profiler_state(self):
        for module_name in (
            "sglang.srt.managers.scheduler_pp_mixin",
            "sglang.srt.disaggregation.prefill",
        ):
            with self.subTest(module=module_name):
                tree = ast.parse(_module_source(module_name))
                inits = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef)
                    and _assigns(node, "_cold_prof_started", False)
                ]
                self.assertEqual(len(inits), 1)
                self.assertTrue(_assigns(inits[0], "_cold_prof_sync_dump", False))


if __name__ == "__main__":
    unittest.main()
