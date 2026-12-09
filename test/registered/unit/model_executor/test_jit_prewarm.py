import functools
import os
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor import jit_prewarm
from sglang.srt.model_executor.jit_prewarm import JitPrewarm, JitPrewarmInputs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_INPUTS = JitPrewarmInputs(model_config=SimpleNamespace())
_MODULE = __name__


def _provider(inputs):
    return _BUILDERS


_BUILDERS = []
_PATH = f"{_MODULE}:_provider"


class TestJitPrewarm(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.dict(os.environ, {"SGLANG_JIT_PREWARM": "1"}),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "set_device"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        _BUILDERS.clear()

    def _start(self, **kwargs):
        kwargs.setdefault("gpu_id", None)
        return JitPrewarm.start(_INPUTS, providers=(_PATH,), **kwargs)

    def test_builds_in_side_thread_on_device(self):
        seen = []
        _BUILDERS.append(lambda: seen.append(threading.current_thread().name))
        prewarm = self._start(gpu_id=3)
        prewarm.wait()
        torch.cuda.set_device.assert_called_once_with(3)
        self.assertEqual(seen, ["jit-prewarm"])

    def test_off_by_env_or_platform(self):
        build = mock.Mock()
        _BUILDERS.append(build)
        for env, hip in (({"SGLANG_JIT_PREWARM": "0"}, None), ({}, "6.0")):
            with (
                self.subTest(env=env, hip=hip),
                mock.patch.dict(os.environ, env),
                mock.patch.object(torch.version, "hip", hip),
            ):
                prewarm = self._start()
                self.assertIsNone(prewarm._thread)
                prewarm.wait()
        build.assert_not_called()

    def test_skips_provider_collection_when_runtime_compile_is_forbidden(self):
        with (
            mock.patch.dict(os.environ, {"SGLANG_CRASH_ON_JIT_COMPILE": "1"}),
            mock.patch.object(jit_prewarm, "collect_builders") as collect,
        ):
            self._start().wait()
        collect.assert_not_called()

    def test_builders_set_device_in_each_worker(self):
        device = threading.local()
        ready = threading.Barrier(2)
        seen = []

        def build():
            seen.append((threading.current_thread().name, torch.cuda.current_device()))
            ready.wait(timeout=5)

        _BUILDERS.extend([build, build])
        with (
            mock.patch.dict(os.environ, {"SGLANG_JIT_PREWARM_MAX_WORKERS": "2"}),
            mock.patch.object(
                torch.cuda.set_device,
                "side_effect",
                lambda gpu_id: setattr(device, "index", gpu_id),
            ),
            mock.patch.object(
                torch.cuda, "current_device", lambda: getattr(device, "index", 0)
            ),
        ):
            self._start(gpu_id=3).wait()

        self.assertEqual(len(seen), 2)
        self.assertEqual(len({name for name, _ in seen}), 2)
        self.assertTrue(all(name.startswith("jit-build") for name, _ in seen))
        self.assertEqual([gpu_id for _, gpu_id in seen], [3, 3])

    def test_failed_build_only_warns_and_others_run(self):
        done = []

        def boom():
            raise RuntimeError("nvcc failed")

        _BUILDERS.extend([boom, lambda: done.append(True)])
        with self.assertLogs(jit_prewarm.logger, "WARNING") as logs:
            self._start().wait()
        self.assertEqual(done, [True])
        self.assertIn("JIT prewarm of", "\n".join(logs.output))

    def test_failed_provider_only_warns(self):
        with self.assertLogs(jit_prewarm.logger, "WARNING") as logs:
            builders = jit_prewarm.collect_builders(
                _INPUTS, (f"{_MODULE}:missing", _PATH)
            )
        self.assertEqual(builders, [])
        self.assertIn("provider", "\n".join(logs.output))

    def test_ranks_start_on_different_keys(self):
        order = []
        _BUILDERS.extend(functools.partial(order.append, i) for i in range(3))
        with mock.patch.dict(os.environ, {"SGLANG_JIT_PREWARM_MAX_WORKERS": "1"}):
            self._start(tp_rank=4).wait()
        self.assertEqual(order, [1, 2, 0])

    def test_wait_blocks_until_builds_end(self):
        release, done = threading.Event(), []
        _BUILDERS.append(lambda: (release.wait(5), done.append(True)))
        prewarm = self._start()
        threading.Timer(0.1, release.set).start()
        prewarm.wait()
        self.assertEqual(done, [True])
        prewarm.wait()

    def test_providers_resolve(self):
        for path in jit_prewarm.PROVIDERS:
            module_name, _, attr = path.partition(":")
            with self.subTest(path=path):
                module = __import__(module_name, fromlist=[attr])
                self.assertTrue(callable(getattr(module, attr)))


if __name__ == "__main__":
    unittest.main()
