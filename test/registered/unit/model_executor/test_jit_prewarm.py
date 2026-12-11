import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.srt.model_executor import jit_prewarm
from sglang.srt.model_executor.jit_prewarm import JitPrewarm, JitPrewarmInputs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_INPUTS = JitPrewarmInputs(model_config=SimpleNamespace())
_MODULE = __name__


def _provider(inputs):
    return _BUILDERS


_BUILDERS = []
_PROVIDER = jit_prewarm.Provider(f"{_MODULE}:_provider", weight=1)


class TestJitPrewarm(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.dict(os.environ, {"SGLANG_JIT_PREWARM": "1"}),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "set_device"),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "get_device_properties"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        _BUILDERS.clear()

    def _start(self, **kwargs):
        kwargs.setdefault("gpu_id", None)
        return JitPrewarm.start(_INPUTS, providers=(_PROVIDER,), **kwargs)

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
                _INPUTS,
                (jit_prewarm.Provider(f"{_MODULE}:missing", weight=1), _PROVIDER),
            )
        self.assertEqual(builders, [])
        self.assertIn("provider", "\n".join(logs.output))

    def test_node_budget_and_disjoint_partitions(self):
        builders = [mock.Mock() for _ in range(7)]
        _BUILDERS.extend(builders)
        with (
            mock.patch.dict(os.environ, {"SGLANG_JIT_PREWARM_MAX_WORKERS": "5"}),
            mock.patch.object(jit_prewarm, "_build_all") as build,
        ):
            for rank in range(3):
                self._start(local_rank=rank, local_world_size=3).wait()
            self.assertEqual(
                build.call_args_list,
                [
                    mock.call(builders[rank::3], None, cap)
                    for rank, cap in enumerate((2, 2, 1))
                ],
            )
            build.reset_mock()
            for rank in range(8):
                self._start(local_rank=rank, local_world_size=8).wait()
            self.assertEqual(
                build.call_args_list,
                [mock.call(builders[rank::5], None, 1) for rank in range(5)],
            )

    def test_longer_compiles_are_collected_first(self):
        first, second = mock.Mock(), mock.Mock()
        slow = jit_prewarm.Provider(f"{_MODULE}:slow", weight=40)
        fast = jit_prewarm.Provider(f"{_MODULE}:fast", weight=5)
        with mock.patch.multiple(
            _MODULE, slow=lambda _: [first], fast=lambda _: [second], create=True
        ):
            self.assertEqual(
                jit_prewarm.collect_builders(_INPUTS, (fast, slow)), [first, second]
            )

    def test_disabled_provider_is_not_imported(self):
        with (
            mock.patch(
                "sglang.srt.runtime_context.get_memory",
                return_value=SimpleNamespace(
                    enable_hierarchical_cache=True,
                    hicache_io_backend="direct",
                    enable_hisparse=False,
                ),
            ),
            mock.patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=False
            ),
            mock.patch.object(jit_prewarm.importlib, "import_module") as load,
        ):
            self.assertEqual(jit_prewarm.collect_builders(_INPUTS), [])
        load.assert_not_called()

    def test_wait_blocks_until_builds_end(self):
        release, done = threading.Event(), []
        _BUILDERS.append(lambda: (release.wait(5), done.append(True)))
        prewarm = self._start()
        threading.Timer(0.1, release.set).start()
        prewarm.wait()
        self.assertEqual(done, [True])
        prewarm.wait()

    def test_cache_once_does_not_build_same_key_twice(self):
        started = threading.Event()
        release = threading.Event()

        def build_module(_):
            started.set()
            release.wait(5)
            return object()

        build = mock.Mock(side_effect=build_module)
        cached = cache_once(build)
        contender_started = threading.Event()
        results = []

        def contend():
            contender_started.set()
            results.append(cached(1))

        first = threading.Thread(target=lambda: results.append(cached(1)))
        second = threading.Thread(target=contend)
        first.start()
        try:
            self.assertTrue(started.wait(5))
            second.start()
            self.assertTrue(contender_started.wait(5))
            second.join(timeout=0.1)
        finally:
            release.set()
            first.join(timeout=5)
            if second.ident is not None:
                second.join(timeout=5)
        build.assert_called_once_with(1)
        self.assertIs(results[0], results[1])

    def test_cache_once_builds_distinct_keys_concurrently(self):
        first_started = threading.Event()
        second_started = threading.Event()
        duplicate_started = threading.Event()
        release = threading.Event()

        def build_module(key):
            if key == 1:
                first_started.set()
                if not release.wait(10):
                    raise TimeoutError("test did not release the first build")
            else:
                second_started.set()
            return object()

        build = mock.Mock(side_effect=build_module)
        cached = cache_once(build)

        def duplicate():
            duplicate_started.set()
            return cached(1)

        with ThreadPoolExecutor(max_workers=3) as executor:
            first = executor.submit(cached, 1)
            try:
                self.assertTrue(first_started.wait(5))
                same_key = executor.submit(duplicate)
                self.assertTrue(duplicate_started.wait(5))
                other_key = executor.submit(cached, 2)
                self.assertTrue(second_started.wait(5))
                self.assertFalse(same_key.done())
            finally:
                release.set()
            self.assertIs(first.result(), same_key.result())
            self.assertIsNot(first.result(), other_key.result())
        self.assertEqual(build.call_args_list, [mock.call(1), mock.call(2)])

    def test_cold_cache_once_can_be_traced(self):
        @cache_once
        def constant(value):
            return value + 1

        def forward(x):
            return x + constant(2)

        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(
                torch.compile(forward, backend="eager", fullgraph=True)(torch.ones(1)),
                torch.tensor([4.0]),
            )

    def test_providers_resolve(self):
        for entry in jit_prewarm.PROVIDERS:
            path = entry.path
            module_name, _, attr = path.partition(":")
            with self.subTest(path=path):
                module = __import__(module_name, fromlist=[attr])
                self.assertTrue(callable(getattr(module, attr)))


if __name__ == "__main__":
    unittest.main()
