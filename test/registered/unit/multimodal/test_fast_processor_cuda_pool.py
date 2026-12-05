"""Fast-processor CUDA pools outlive a call and are freed once idle.

A pool per call paid cudaMalloc and cudaFree on every request, and a pool kept
forever pins the processor's high-water mark on the serving GPU. Two threads in
one pool, or a pool freed while a thread is inside one, abort the allocator.
"""

import threading
import unittest
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.multimodal import multimodal_processor_mixin as mixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Pool:
    pass


class TestFastProcessorCudaPool(CustomTestCase):
    def setUp(self):
        self.now = 100.0
        self.timers = []
        self.created = []
        self.inside = set()
        test = self

        class Timer:
            def __init__(self, delay_s, fn):
                self.fn = fn

            def start(self):
                test.timers.append(self)

        def mem_pool():
            pool = _Pool()
            self.created.append(weakref.ref(pool))
            return pool

        @contextmanager
        def use_mem_pool(pool, device):
            # torch rejects a second thread entering a pool that is in use.
            if pool in self.inside:
                raise RuntimeError("already recording to mempool_id")
            self.inside.add(pool)
            try:
                yield
            finally:
                self.inside.discard(pool)

        for target, name, value in (
            (torch.cuda, "device", lambda device: nullcontext()),
            (torch.cuda, "MemPool", mem_pool),
            (torch.cuda, "use_mem_pool", use_mem_pool),
            (mixin, "time", SimpleNamespace(monotonic=lambda: self.now)),
            (mixin, "threading", SimpleNamespace(Lock=threading.Lock, Timer=Timer)),
        ):
            self.enterContext(patch.object(target, name, value))
        self.enterContext(
            patch.object(
                mixin,
                "_fast_processor_cuda_pools",
                mixin._FastProcessorCudaPools(idle_release_s=1.0),
            )
        )
        self.processor = mixin.MultimodalProcessorMixin()

    def _call(self):
        with self.processor._temporary_fast_processor_cuda_pool("cuda:0"):
            pass

    def _fire_timer(self):
        self.assertEqual(len(self.timers), 1)
        self.timers.pop().fn()

    def _live_pools(self):
        return [ref for ref in self.created if ref() is not None]

    def test_calls_reuse_one_pool_and_free_it_once_idle(self):
        for _ in range(3):
            self._call()
            self.now += 0.5
        self.assertEqual(len(self.created), 1)

        self._fire_timer()
        self.assertEqual(len(self._live_pools()), 1)

        self.now += 1
        self._fire_timer()
        self.assertEqual(self._live_pools(), [])
        self.assertEqual(self.timers, [])

        self._call()
        self.assertEqual(len(self.created), 2)

    def test_concurrent_calls_get_own_pools_and_block_the_release(self):
        entered, leave = threading.Event(), threading.Event()

        def hold_a_pool():
            with self.processor._temporary_fast_processor_cuda_pool("cuda:0"):
                entered.set()
                leave.wait(timeout=30)

        # The holder takes this idle pool; the next call must not share it.
        self._call()
        holder = threading.Thread(target=hold_a_pool)
        holder.start()
        self.assertTrue(entered.wait(timeout=30))
        try:
            self._call()
            self.now += 10
            self._fire_timer()
            self.assertEqual(len(self._live_pools()), 2)
        finally:
            leave.set()
            holder.join(timeout=30)

        self.now += 1
        self._fire_timer()
        self.assertEqual(self._live_pools(), [])

    def test_failed_call_frees_its_pool_and_idle_pools(self):
        entered, leave = threading.Event(), threading.Event()

        def hold_a_pool():
            with self.processor._temporary_fast_processor_cuda_pool("cuda:0"):
                entered.set()
                leave.wait(timeout=30)

        # Leave two idle pools.
        holder = threading.Thread(target=hold_a_pool)
        holder.start()
        self.assertTrue(entered.wait(timeout=30))
        self._call()
        leave.set()
        holder.join(timeout=30)
        self.assertEqual(len(self._live_pools()), 2)

        with self.assertRaises(torch.OutOfMemoryError):
            with self.processor._temporary_fast_processor_cuda_pool("cuda:0"):
                raise torch.OutOfMemoryError("CUDA out of memory")

        # Nothing is left cached for the CPU retry to compete with.
        self.assertEqual(self._live_pools(), [])
        self._call()
        self.assertEqual(len(self.created), 3)


if __name__ == "__main__":
    unittest.main()
