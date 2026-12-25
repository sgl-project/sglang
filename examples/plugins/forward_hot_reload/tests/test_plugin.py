"""CPU-only tests for an upstream-compatible HookRegistry control-RPC shim.

These tests validate the control-plane adapter and do not claim GPU correctness;
run the original plugin's two-rank/GPU tests on real SGLang after transplant.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

# This file also runs without an installed SGLang via stubbed plugin registry.
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import sglang_forward_hot_reload as plugin  # noqa: E402


class FakeRequest:
    def __init__(self, method: str, parameters: dict | None = None):
        self.method, self.parameters = method, parameters


class FakeResult:
    def __init__(self, success: bool, message: str):
        self.success, self.message = success, message


def make_sglang_stubs(collective):
    modules = {}
    for name in ["sglang", "sglang.srt", "sglang.srt.managers", "sglang.srt.plugins"]:
        mod = types.ModuleType(name)
        mod.__path__ = []
        modules[name] = mod
    managers = modules["sglang.srt.managers"]
    control_mod = types.ModuleType("sglang.srt.managers.scheduler")
    control_mod.control_request_all_gather_object = collective
    io_mod = types.ModuleType("sglang.srt.managers.io_struct")
    io_mod.RpcReqOutput = FakeResult
    hook_mod = types.ModuleType("sglang.srt.plugins.hook_registry")
    hook_mod.HookRegistry = types.SimpleNamespace(register=Mock())
    hook_mod.HookType = types.SimpleNamespace(AROUND="around")
    managers.scheduler = control_mod
    modules.update(
        {
            "sglang.srt.managers.scheduler": control_mod,
            "sglang.srt.managers.io_struct": io_mod,
            "sglang.srt.plugins.hook_registry": hook_mod,
        }
    )
    return modules, hook_mod


class TestRegistration(unittest.TestCase):
    def tearDown(self):
        plugin._registered = False

    def test_disabled_no_core_change(self):
        mods, hooks = make_sglang_stubs(lambda err: [err])
        with patch.dict(sys.modules, mods), patch.dict(os.environ):
            os.environ.pop(plugin.ENABLE_ENV, None)
            plugin._registered = False
            plugin.register()
            hooks.HookRegistry.register.assert_not_called()

    def test_hook_registered_only_once(self):
        mods, hooks = make_sglang_stubs(lambda err: [err])
        with (
            patch.dict(sys.modules, mods),
            patch.dict(os.environ, {plugin.ENABLE_ENV: "1", plugin.SOCKET_ENV: ""}),
        ):
            plugin._registered = False
            plugin.register()
            plugin.register()
            hooks.HookRegistry.register.assert_called_once_with(
                plugin.HOOK_TARGET, plugin._rpc_hook, "around"
            )


class TestRpcHook(unittest.TestCase):
    def test_other_rpc_delegates(self):
        original = Mock(return_value="from-core")
        self.assertEqual(
            plugin._rpc_hook(original, object(), FakeRequest("save_remote_model")),
            "from-core",
        )
        original.assert_called_once()

    def test_hot_reload_calls_plugin_and_control_collective(self):
        calls = []

        def gather(error):
            calls.append(error)
            return [error]

        mods, hooks = make_sglang_stubs(gather)
        forward = types.SimpleNamespace(
            hot_reload_forward=Mock(return_value='{"active":"hash"}'),
            restore_forward=Mock(),
        )
        recv = FakeRequest(
            "plugin_forward_hot_reload",
            {"path": "/a.py", "sha256": "abc", "status_dir": "/tmp/status"},
        )
        sched = object()
        with (
            patch.dict(sys.modules, mods),
            patch.object(plugin, "forward_hot_reload", forward, create=True),
        ):
            result = plugin._rpc_hook(
                Mock(side_effect=AssertionError("upstream handler must not run")),
                sched,
                recv,
            )
        self.assertTrue(result.success)
        self.assertEqual(result.message, "")
        forward.hot_reload_forward.assert_called_once_with(
            sched, path="/a.py", sha256="abc", status_dir="/tmp/status"
        )
        self.assertEqual(calls, [None])

    def test_failure_aggregates_across_workers(self):
        mods, _ = make_sglang_stubs(lambda error: [error, "peer failed"])
        forward = types.SimpleNamespace(
            hot_reload_forward=Mock(side_effect=ValueError("bad hash")),
            restore_forward=Mock(),
        )
        with (
            patch.dict(sys.modules, mods),
            patch.object(plugin, "forward_hot_reload", forward, create=True),
        ):
            result = plugin._rpc_hook(
                Mock(), object(), FakeRequest("plugin_forward_hot_reload")
            )
        self.assertFalse(result.success)
        self.assertIn("ValueError: bad hash", result.message)
        self.assertIn("peer failed", result.message)

    def test_fail_stop_is_not_caught(self):
        mods, _ = make_sglang_stubs(lambda error: [error])
        forward = types.SimpleNamespace(
            hot_reload_forward=Mock(side_effect=SystemExit("fatal rollback")),
            restore_forward=Mock(),
        )
        with (
            patch.dict(sys.modules, mods),
            patch.object(plugin, "forward_hot_reload", forward, create=True),
        ):
            with self.assertRaises(SystemExit):
                plugin._rpc_hook(
                    Mock(), object(), FakeRequest("plugin_forward_hot_reload")
                )


class FakeEngine:
    def __init__(self, failures=()):
        self.calls = []
        self.failures = list(failures)

    def collective_rpc(self, method, **kwargs):
        self.calls.append((method, kwargs))
        if self.failures:
            raise self.failures.pop(0)
        (Path(kwargs["status_dir"]) / "rank-0.json").write_text(
            json.dumps({"active": "abc", "method": method})
        )


def _refused_while_serving():
    return RuntimeError(
        "collective_rpc 'plugin_restore_forward' failed: RuntimeError: rank checks "
        f"failed: [(None, 'RuntimeError: {plugin.BUSY_REFUSAL}')]"
    )


class TestPublicHelpers(unittest.TestCase):
    def test_pins_candidate_hash_and_preserves_api(self):
        engine = FakeEngine()
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "candidate.py"
            p.write_bytes(b"def make_forward(original):\n    return original\n")
            value = plugin.hot_reload_forward(engine, str(p))
            self.assertEqual(value["active"], "abc")
            method, kwargs = engine.calls[-1]
            self.assertEqual(method, "plugin_forward_hot_reload")
            self.assertEqual(
                kwargs["sha256"], hashlib.sha256(p.read_bytes()).hexdigest()
            )
            self.assertEqual(kwargs["path"], str(p.resolve()))

    def test_restore_uses_namespaced_method(self):
        engine = FakeEngine()
        value = plugin.restore_forward(engine)
        self.assertEqual(value["method"], "plugin_restore_forward")

    def test_a_refusal_while_serving_is_retried_until_the_engine_is_idle(self):
        """The Scheduler counts a request that has just returned as running until
        its next loop iteration, so a call right after one was refused."""
        engine = FakeEngine(
            failures=[_refused_while_serving(), _refused_while_serving()]
        )
        with patch.object(plugin.time, "sleep") as sleep:
            value = plugin.restore_forward(engine)
        self.assertEqual(value["method"], "plugin_restore_forward")
        self.assertEqual(len(engine.calls), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_other_failures_and_a_lasting_refusal_are_raised(self):
        for name, failure, wait_s in (
            ("another failure", RuntimeError("rank checks failed: sha256"), 10.0),
            ("serving past the wait", _refused_while_serving(), 0.0),
        ):
            with self.subTest(name):
                engine = FakeEngine(failures=[failure, failure])
                with (
                    patch.object(plugin, "BUSY_WAIT_S", wait_s),
                    patch.object(plugin.time, "sleep"),
                    self.assertRaises(RuntimeError),
                ):
                    plugin.restore_forward(engine)
                self.assertEqual(len(engine.calls), 1)

    def test_every_helper_sends_a_method_the_hook_routes(self):
        """A helper whose method the hook does not route would reach Core's
        handle_rpc_request, which knows no such method."""
        from sglang_forward_hot_reload import forward_hot_reload

        engine = FakeEngine()
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "candidate.py"
            p.write_bytes(b"def make_forward(original):\n    return original\n")
            plugin.hot_reload_forward(engine, str(p))
        plugin.restore_forward(engine)
        plugin.set_recapture_shapes(engine, decode_bs=(8, 1), prefill_tokens=(256,))
        sent = {method for method, _ in engine.calls}
        self.assertEqual(sent, set(plugin.RPC_METHOD_TO_HANDLER))
        for method in sent:
            handler = plugin.RPC_METHOD_TO_HANDLER[method]
            self.assertTrue(callable(getattr(forward_hot_reload, handler)), method)


if __name__ == "__main__":
    unittest.main()
