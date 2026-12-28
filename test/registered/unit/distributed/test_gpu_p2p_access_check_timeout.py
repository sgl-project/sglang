"""CPU tests for the GPU P2P access check timeouts (no GPU needed)."""

import os
import pickle
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as caru
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ProbeEnvMixin:
    def setUp(self):
        super().setUp()
        self.cache_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}))
        self.enterContext(envs.SGLANG_CACHE_DIR.override(self.cache_dir))
        self.enterContext(patch.object(caru, "_gpu_p2p_access_cache", None))
        self.enterContext(patch.object(caru.dist, "is_initialized", return_value=False))
        self.enterContext(patch.object(caru.torch.cuda, "device_count", return_value=2))

    def cache_files(self):
        return [n for n in os.listdir(self.cache_dir) if n.startswith("gpu_p2p")]


class TestGpuP2pAccessCheckTimeout(_ProbeEnvMixin, CustomTestCase):
    def test_probe_subprocess_gets_finite_timeout(self):
        seen = {}

        def fake_run(cmd, **kwargs):
            seen.update(kwargs)
            _, _, output_file = pickle.loads(kwargs["input"])
            with open(output_file, "wb") as f:
                f.write(pickle.dumps([True, True, True, True]))
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with patch.object(caru.subprocess, "run", side_effect=fake_run):
            self.assertTrue(caru.gpu_p2p_access_check(0, 1))

        timeout = seen.get("timeout")
        self.assertIsNotNone(timeout, "subprocess.run was called without a timeout")
        self.assertGreater(timeout, 0)
        self.assertLess(timeout, float("inf"))

    def test_probe_timeout_raises_clear_error(self):
        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout") or 0)

        with patch.object(caru.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(RuntimeError) as cm:
                caru.gpu_p2p_access_check(0, 1)
        msg = str(cm.exception)
        self.assertIn("timed out", msg)
        self.assertIn("SGLANG_SKIP_P2P_CHECK", msg)
        self.assertIsInstance(cm.exception.__cause__, subprocess.TimeoutExpired)
        # A timed-out probe must not be cached as a result.
        self.assertEqual(self.cache_files(), [])
        self.assertIsNone(caru._gpu_p2p_access_cache)

    def test_success_path_unchanged(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            batch_src, batch_tgt, output_file = pickle.loads(kwargs["input"])
            self.assertEqual(list(batch_src), [0, 0, 1, 1])
            self.assertEqual(list(batch_tgt), [0, 1, 0, 1])
            # 0->1 True, 1->0 False
            with open(output_file, "wb") as f:
                f.write(pickle.dumps([True, True, False, True]))
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with patch.object(caru.subprocess, "run", side_effect=fake_run):
            self.assertTrue(caru.gpu_p2p_access_check(0, 1))
            self.assertFalse(caru.gpu_p2p_access_check(1, 0))
            self.assertTrue(caru.gpu_p2p_access_check(1, 1))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(self.cache_files()), 1)

    def test_probe_failure_still_reports_stderr(self):
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, b"", b"boom")

        with patch.object(caru.subprocess, "run", side_effect=fake_run):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                caru.gpu_p2p_access_check(0, 1)


class _FakeQueue:
    def __init__(self, items=()):
        self.items = list(items)

    def get(self):
        return self.items.pop(0)


class _FakeProcess:
    """multiprocessing.Process stand-in. ``hang`` keeps it alive forever."""

    def __init__(self, hang):
        self.hang = hang
        self.started = False
        self.terminated = False
        self.killed = False
        self.pid = 4242
        self.join_timeouts = []
        self.exitcode = None

    def start(self):
        self.started = True

    def join(self, timeout=None):
        self.join_timeouts.append(timeout)
        if self.is_alive():
            if timeout is None:
                raise AssertionError("join() without a timeout would hang forever")
            return
        self.exitcode = 0

    def is_alive(self):
        if self.killed:
            return False
        return self.hang and not self.terminated

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class _FakeContext:
    def __init__(self, hang_flags, results):
        self.procs = [_FakeProcess(h) for h in hang_flags]
        self.queues = [_FakeQueue(), _FakeQueue(), _FakeQueue(results)]
        self._proc_iter = iter(self.procs)
        self._queue_iter = iter(self.queues)

    def Queue(self):
        return next(self._queue_iter)

    def Process(self, target, args):
        return next(self._proc_iter)


class TestCanActuallyP2pWorkerTimeout(CustomTestCase):
    def _run(self, hang_flags, results=()):
        ctx = _FakeContext(hang_flags, results)
        with patch.object(caru.mp, "get_context", return_value=ctx):
            return ctx, caru.can_actually_p2p([0, 1], [1, 0])

    def test_hung_workers_are_stopped_and_raise(self):
        ctx = _FakeContext([True, True], [])
        start = time.monotonic()
        with patch.object(caru.mp, "get_context", return_value=ctx):
            with self.assertRaises(RuntimeError) as cm:
                caru.can_actually_p2p([0, 1], [1, 0])
        self.assertLess(time.monotonic() - start, 60)
        self.assertIn("SGLANG_SKIP_P2P_CHECK", str(cm.exception))
        for p in ctx.procs:
            self.assertTrue(p.started)
            self.assertTrue(all(t is not None for t in p.join_timeouts))
            self.assertTrue(p.terminated or p.killed)

    def test_one_hung_worker_stops_both(self):
        ctx = _FakeContext([False, True], [])
        with patch.object(caru.mp, "get_context", return_value=ctx):
            with self.assertRaises(RuntimeError):
                caru.can_actually_p2p([0, 1], [1, 0])
        self.assertTrue(ctx.procs[1].terminated or ctx.procs[1].killed)

    def test_worker_ignoring_sigterm_is_killed(self):
        ctx = _FakeContext([True, False], [])
        stubborn = ctx.procs[0]
        stubborn.terminate = lambda: None  # ignores SIGTERM
        with patch.object(caru.mp, "get_context", return_value=ctx):
            with self.assertRaises(RuntimeError):
                caru.can_actually_p2p([0, 1], [1, 0])
        self.assertTrue(stubborn.killed)

    def test_normal_workers_return_results(self):
        # pairs (0,1) and (1,0); each contributes two results that must agree
        ctx, result = self._run([False, False], [True, True, False, True])
        self.assertEqual(list(result), [True, False])
        for p in ctx.procs:
            self.assertFalse(p.terminated or p.killed)


if __name__ == "__main__":
    unittest.main()
