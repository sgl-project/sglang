import os
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PREWARM = "sglang.kernels.ops.kvcache.hicache.prewarm_hicache_jit_kernels"
_ARGS = SimpleNamespace(enable_hierarchical_cache=True)


class TestHicacheJitPrewarm(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.dict(os.environ, {"SGLANG_HICACHE_JIT_PREWARM": "1"}),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.version, "hip", None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        host_common.wait_hicache_jit_prewarm()

    def test_prewarm_runs_in_side_thread_on_device(self):
        seen = {}
        with (
            mock.patch(
                _PREWARM, lambda *_: seen.update(t=threading.current_thread().name)
            ),
            mock.patch.object(torch.cuda, "set_device") as set_device,
        ):
            host_common.start_hicache_jit_prewarm(_ARGS, 3)
            host_common.wait_hicache_jit_prewarm()
        set_device.assert_called_once_with(3)
        self.assertEqual(seen["t"], "hicache-jit-prewarm")
        self.assertIsNone(host_common._hicache_jit_prewarm)

    def test_off_by_flag_or_hicache(self):
        for env, args in (
            ({"SGLANG_HICACHE_JIT_PREWARM": "0"}, _ARGS),
            ({}, SimpleNamespace(enable_hierarchical_cache=False)),
        ):
            with (
                self.subTest(env=env),
                mock.patch.dict(os.environ, env),
                mock.patch(_PREWARM) as build,
            ):
                host_common.start_hicache_jit_prewarm(args, None)
                self.assertIsNone(host_common._hicache_jit_prewarm)
                build.assert_not_called()

    def test_failed_prewarm_only_warns(self):
        def boom(*_):
            raise RuntimeError("nvcc failed")

        with (
            mock.patch(_PREWARM, boom),
            self.assertLogs(host_common.logger, "WARNING") as logs,
        ):
            host_common.start_hicache_jit_prewarm(_ARGS, None)
            host_common.wait_hicache_jit_prewarm()
        self.assertIn("prewarm failed", "\n".join(logs.output))

    def test_wait_blocks_until_build_ends(self):
        release, done = threading.Event(), []

        def slow(*_):
            release.wait(5)
            done.append(True)

        with mock.patch(_PREWARM, slow):
            host_common.start_hicache_jit_prewarm(_ARGS, None)
            threading.Timer(0.1, release.set).start()
            host_common.wait_hicache_jit_prewarm()
        self.assertEqual(done, [True])

    def test_wait_without_start_is_noop(self):
        host_common.wait_hicache_jit_prewarm()

    def test_prewarm_builds_tma_module_only_on_sm90_plus(self):
        from sglang.kernels.ops.kvcache import hicache

        with (
            mock.patch.object(hicache, "_is_hip", False),
            mock.patch.object(hicache, "current_arch") as arch,
            mock.patch.object(hicache, "_jit_hicache_tma_module") as build,
        ):
            arch.return_value.is_sm_at_least.return_value = False
            hicache.prewarm_hicache_jit_kernels()
            build.assert_not_called()
            arch.return_value.is_sm_at_least.return_value = True
            hicache.prewarm_hicache_jit_kernels()
            build.assert_called_once_with(block_quota=hicache.TMA_BLOCK_QUOTA)


if __name__ == "__main__":
    unittest.main()
