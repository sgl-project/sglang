"""Unit tests for the lifecycle of the shared CUDA graph memory pool — CPU-only."""

import gc
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.model_executor.runner_utils.pool import (
    get_global_graph_memory_pool,
    get_or_create_global_graph_memory_pool,
    release_global_graph_memory_pool,
    set_global_graph_memory_pool,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Backend:
    """A graph backend, as far as the pool can tell."""


def _device_module(*handles):
    return SimpleNamespace(graph_pool_handle=mock.Mock(side_effect=list(handles)))


class TestSharedGraphMemoryPoolRelease(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.object(pool, "is_cuda_alike", return_value=True)
        self.is_cuda_alike = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        set_global_graph_memory_pool(None)

    def test_pool_is_kept_until_its_last_holder_releases_it(self):
        """Recapturing one phase keeps the pool the other phase's graphs still
        use; once no backend holds graphs in it, the next capture gets a fresh
        pool, since torch asserts on capturing into a pool whose graphs were all
        reset while a block allocated from it is alive."""
        device_module = _device_module((1, 1), (2, 2))
        decode, prefill = _Backend(), _Backend()
        pool_handle = get_or_create_global_graph_memory_pool(
            device_module, holder=decode
        )
        get_or_create_global_graph_memory_pool(device_module, holder=prefill)

        release_global_graph_memory_pool(pool_handle, holder=prefill)
        self.assertEqual(
            get_or_create_global_graph_memory_pool(device_module, holder=prefill),
            pool_handle,
        )

        release_global_graph_memory_pool(pool_handle, holder=prefill)
        release_global_graph_memory_pool(pool_handle, holder=decode)
        self.assertEqual(
            get_or_create_global_graph_memory_pool(device_module, holder=decode),
            (2, 2),
        )

    def test_pool_is_kept_without_a_holder_and_off_cuda_like_devices(self):
        """Graph runners that never release the pool keep it, and so does every
        backend on devices this lifecycle is unverified on."""
        for cuda_like, holderless_caller in ((True, True), (False, False)):
            with self.subTest(cuda_like=cuda_like):
                set_global_graph_memory_pool(None)
                self.is_cuda_alike.return_value = cuda_like
                device_module = _device_module((1, 1), (2, 2))
                backend = _Backend()
                pool_handle = get_or_create_global_graph_memory_pool(
                    device_module, holder=backend
                )
                if holderless_caller:
                    get_or_create_global_graph_memory_pool(device_module)

                release_global_graph_memory_pool(pool_handle, holder=backend)

                self.assertEqual(get_global_graph_memory_pool(), pool_handle)

    def test_a_backend_collected_without_cleanup_leaves_a_fresh_pool(self):
        """Its graphs may have been the pool's last, and nothing released it."""
        device_module = _device_module((1, 1), (2, 2))
        collected = _Backend()
        get_or_create_global_graph_memory_pool(device_module, holder=collected)
        del collected
        gc.collect()

        # Borrowers can read the pool before another backend captures.
        self.assertIsNone(get_global_graph_memory_pool())
        self.assertEqual(
            get_or_create_global_graph_memory_pool(device_module, holder=_Backend()),
            (2, 2),
        )

    def test_last_release_retires_only_borrows_backed_by_the_graph_pool(self):
        device_module = _device_module((0, 1), (0, 2))
        decode, prefill = _Backend(), _Backend()
        for static_runs in (None, [(4096, 8192)]):
            state = pool.GraphPoolBorrowState(static_runs=static_runs)
            with (
                self.subTest(static_runs=static_runs),
                pool.get_resources().override(graph_pool_borrow=state),
                mock.patch.object(pool.torch.cuda, "synchronize"),
                mock.patch.object(pool.torch, "empty"),
            ):
                handle = get_or_create_global_graph_memory_pool(
                    device_module, holder=decode
                )
                get_or_create_global_graph_memory_pool(device_module, holder=prefill)
                arena = state.mem_pool = mock.Mock()

                release_global_graph_memory_pool(handle, holder=prefill)
                self.assertIs(state.mem_pool, arena)
                release_global_graph_memory_pool(handle, holder=decode)
                self.assertIs(state.mem_pool, None if static_runs is None else arena)


if __name__ == "__main__":
    unittest.main()
