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
        self.freed_with_calls_inside = []
        test = self

        class Timer:
            def __init__(self, delay_s, fn):
                self.fn = fn

            def start(self):
                test.timers.append(self)

        def mem_pool():
            pool = _Pool()
            self.created.append(weakref.ref(pool))
            weakref.finalize(
                pool, lambda: self.freed_with_calls_inside.append(len(self.inside))
            )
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

    @contextmanager
    def _holding(self, count, device="cuda:0"):
        """Keep `count` calls inside pools until the block ends."""
        entered, leave = threading.Barrier(count + 1), threading.Event()

        def hold():
            with self.processor._temporary_fast_processor_cuda_pool(device):
                entered.wait(timeout=30)
                leave.wait(timeout=30)

        threads = [threading.Thread(target=hold) for _ in range(count)]
        for thread in threads:
            thread.start()
        entered.wait(timeout=30)
        try:
            yield
        finally:
            leave.set()
            for thread in threads:
                thread.join(timeout=30)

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

    def test_armed_timer_handles_release_after_successful_calls(self):
        self._call()
        pools = mixin._fast_processor_cuda_pools
        with patch.object(
            pools, "_release_due_pools", wraps=pools._release_due_pools
        ) as sweep:
            self._call()
            sweep.assert_not_called()
            self.now += 2
            self._fire_timer()
            sweep.assert_called_once_with()
        self.assertEqual(self._live_pools(), [])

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

    def test_a_failed_call_frees_no_pool_until_the_last_call_leaves(self):
        """With another worker inside a pool, a failed call must destroy no pool,
        its own included; all of the device's pools go when that worker leaves."""
        with self._holding(3):
            pass
        with self._holding(1):
            with self.assertRaises(torch.OutOfMemoryError):
                with self.processor._temporary_fast_processor_cuda_pool("cuda:0"):
                    raise torch.OutOfMemoryError("CUDA out of memory")
            self.assertEqual(len(self._live_pools()), 3)

        self.assertEqual(self._live_pools(), [])
        self.assertEqual(self.freed_with_calls_inside, [0, 0, 0])

    def test_an_unused_sibling_pool_expires_while_calls_continue(self):
        """After two concurrent calls, serial calls every half second keep reusing
        one pool; the other must be freed once it has been idle for 1 s."""
        with self._holding(2):
            pass
        for _ in range(4):
            self.now += 0.5
            self._call()
            self._fire_timer()

        self.assertEqual(len(self.created), 2)
        self.assertEqual(len(self._live_pools()), 1)

    def test_a_failed_call_frees_the_idle_pools_on_their_device(self):
        """A failed call on cuda:1 must free cuda:1's idle pools on cuda:1, not on
        the device of the worker thread that made the call."""
        with self._holding(3, device="cuda:1"):
            pass
        current, freed_on = [0], []

        @contextmanager
        def device(device):
            previous, current[0] = current[0], torch.device(device).index
            try:
                yield
            finally:
                current[0] = previous

        for ref in self._live_pools():
            weakref.finalize(ref(), lambda: freed_on.append(current[0]))
        with patch.object(torch.cuda, "device", device):
            with self.assertRaises(torch.OutOfMemoryError):
                with self.processor._temporary_fast_processor_cuda_pool("cuda:1"):
                    raise torch.OutOfMemoryError("CUDA out of memory")

        self.assertEqual(self._live_pools(), [])
        self.assertEqual(freed_on, [1, 1, 1])

    def test_a_busy_device_does_not_keep_another_devices_pools(self):
        """Video calls on cuda:1 every half second must not keep the last image
        pool on cuda:0 past its idle window."""
        self._call()
        image_pool = self.created[0]
        for _ in range(4):
            self.now += 0.5
            with self.processor._temporary_fast_processor_cuda_pool("cuda:1"):
                pass
            self._fire_timer()

        self.assertIsNone(image_pool())
        self.assertEqual(len(self._live_pools()), 1)

    def test_expired_image_pool_is_freed_when_the_last_video_call_leaves(self):
        self._call()
        image_pool = self.created[0]
        with self.processor._temporary_fast_processor_cuda_pool("cuda:1"):
            self.now += 2
            self._fire_timer()
            self.assertIsNotNone(image_pool())
        self.assertIsNone(image_pool())
        self.assertEqual(len(self._live_pools()), 1)

    def test_bare_cuda_pool_is_freed_on_the_device_it_was_made_on(self):
        """A pool made for a bare "cuda" on a thread bound to cuda:1 must be
        freed on cuda:1, not on the timer thread's cuda:0."""
        entered = []

        def device(device):
            entered.append(torch.device(device).index)
            return nullcontext()

        with (
            patch.object(torch.cuda, "device", device),
            patch.object(torch.cuda, "current_device", return_value=1),
        ):
            with self.processor._temporary_fast_processor_cuda_pool("cuda"):
                pass
            self.now += 1
            self._fire_timer()

        self.assertEqual(self._live_pools(), [])
        self.assertEqual(set(entered), {1})


if __name__ == "__main__":
    unittest.main()
