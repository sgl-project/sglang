"""CUDA IPC multimodal feature transport regression tests.

This covers the production path where a tokenizer worker places a feature in
the bounded pool and the scheduler process opens the shared CUDA allocation.
CPU-only policy tests intentionally cannot exercise this cross-process handle.
"""

import gc
import multiprocessing as mp
import queue
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport.cuda_ipc import (
    CudaIpcTensorTransportProxy,
    MmItemMemoryPool,
    _pool_handle_cache_clear,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=54, stage="base-b", runner_config="1-gpu-small")


def _produce_pooled_tensor(proxy_queue, consumer_done, result_queue):
    """Create a tokenizer-worker-like CUDA IPC pool in a spawned producer."""
    pool = source = proxy = None
    try:
        torch.cuda.set_device(0)
        pool = MmItemMemoryPool(
            memory_size=1 << 20,
            recycle_interval=0.01,
            base_gpu_id=0,
            consumer_count=1,
        )
        source = torch.arange(35, dtype=torch.float32, device="cuda").reshape(5, 7)
        expected = torch.arange(35, dtype=torch.float32).reshape(5, 7).tolist()
        proxy = pool.wrap_tensor(
            source,
            use_pool_handle_cache=True,
        )
        if proxy is None:
            raise RuntimeError("test tensor did not fit in the CUDA IPC pool")
        # Intentionally do not synchronize the producer. The consumer stream
        # wait must order its copy after the producer-ready write.
        proxy_queue.put((proxy, expected))
        if not consumer_done.wait(timeout=60):
            raise TimeoutError("consumer did not release the CUDA IPC tensor")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if pool.active_lease_count == 0:
                break
            time.sleep(0.01)
        else:
            raise TimeoutError("pool did not observe the stream-ordered consumer ack")
    except Exception as exc:  # pragma: no cover - returned to the parent
        result_queue.put(("error", repr(exc)))
        return
    finally:
        del proxy, source
        if pool is not None:
            pool.shutdown()
            del pool
        gc.collect()
        torch.cuda.ipc_collect()
    result_queue.put(("ok", None))


def _produce_two_pooled_tensors(proxy_queue, consumer_done, result_queue):
    """Wrap two tensors in a spawned producer pool so the consumer opens IPC cross-process."""
    pool = first = second = p1 = p2 = None
    try:
        torch.cuda.set_device(0)
        pool = MmItemMemoryPool(
            memory_size=1 << 20,
            recycle_interval=0.01,
            base_gpu_id=0,
            consumer_count=1,
        )
        first = torch.arange(64, dtype=torch.float32, device="cuda").reshape(8, 8)
        second = (first + 100).contiguous()
        p1 = pool.wrap_tensor(first, use_pool_handle_cache=True)
        p2 = pool.wrap_tensor(second, use_pool_handle_cache=True)
        if p1 is None or p2 is None:
            raise RuntimeError("test tensors did not fit in the CUDA IPC pool")
        proxy_queue.put((p1, first.cpu().tolist(), p2, second.cpu().tolist()))
        if not consumer_done.wait(timeout=60):
            raise TimeoutError("consumer did not release the CUDA IPC tensors")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if pool.active_lease_count == 0:
                break
            time.sleep(0.01)
        else:
            raise TimeoutError("pool did not observe both consumer acks")
    except Exception as exc:  # pragma: no cover - returned to the parent
        result_queue.put(("error", repr(exc)))
        return
    finally:
        del p1, p2, first, second
        if pool is not None:
            pool.shutdown()
            del pool
        gc.collect()
        torch.cuda.ipc_collect()
    result_queue.put(("ok", None))


class TestCudaIpcTransport(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required")

    def test_pooled_tensor_reconstructs_in_spawned_process(self):
        """Consumer releases the pool mapping before the producer tears down."""
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_pooled_tensor,
            args=(proxy_queue, consumer_done, producer_results),
        )
        producer.start()
        proxy = reconstructed = None
        producer_result = None
        try:
            try:
                proxy, expected = proxy_queue.get(timeout=60)
            except queue.Empty:
                producer_result = producer_results.get(timeout=5)
                _status, payload = producer_result
                self.fail(
                    f"CUDA IPC producer failed before sending its proxy: {payload}"
                )

            reconstructed = proxy.reconstruct_on_target_device(0)
            torch.cuda.synchronize()
            self.assertEqual(reconstructed.cpu().tolist(), expected)
        finally:
            # The scheduler retains this cache for its lifetime. The test's
            # consumer exits quickly, so it must close the mapping before the
            # producer destroys the shared allocation.
            del reconstructed, proxy
            _pool_handle_cache_clear()
            gc.collect()
            torch.cuda.ipc_collect()
            consumer_done.set()
            producer.join(timeout=60)
            try:
                if producer_result is None:
                    producer_result = producer_results.get(timeout=5)
                status, payload = producer_result
                self.assertEqual(status, "ok", payload)
            finally:
                if producer.is_alive():
                    producer.terminate()
                    producer.join(timeout=10)
            self.assertEqual(producer.exitcode, 0)

    def test_borrowed_tensor_keeps_lease_until_explicit_release(self):
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_pooled_tensor,
            args=(proxy_queue, consumer_done, producer_results),
        )
        producer.start()
        proxy = borrowed = consumed = None
        producer_result = None
        try:
            try:
                proxy, expected = proxy_queue.get(timeout=60)
            except queue.Empty:
                producer_result = producer_results.get(timeout=5)
                _status, payload = producer_result
                self.fail(
                    f"CUDA IPC producer failed before sending its proxy: {payload}"
                )

            borrowed = proxy.borrow_on_target_device(0)
            self.assertIsNotNone(borrowed)
            consumed = borrowed + 1
            torch.cuda.synchronize()

            self.assertFalse(proxy._consumer_acknowledged)
            proxy.release_without_reconstruction()
            torch.cuda.synchronize()

            self.assertEqual(
                consumed.cpu().tolist(),
                (torch.tensor(expected) + 1).tolist(),
            )
            self.assertTrue(proxy._consumer_acknowledged)
            self.assertIsNone(proxy._borrowed_storage)
        finally:
            del consumed, borrowed, proxy
            _pool_handle_cache_clear()
            gc.collect()
            torch.cuda.ipc_collect()
            consumer_done.set()
            producer.join(timeout=60)
            try:
                if producer_result is None:
                    producer_result = producer_results.get(timeout=5)
                status, payload = producer_result
                self.assertEqual(status, "ok", payload)
            finally:
                if producer.is_alive():
                    producer.terminate()
                    producer.join(timeout=10)
            self.assertEqual(producer.exitcode, 0)

    def test_failed_reconstruction_releases_pooled_tensor(self):
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_pooled_tensor,
            args=(proxy_queue, consumer_done, producer_results),
        )
        producer.start()
        proxy = None
        producer_result = None
        original_empty = torch.empty
        try:
            try:
                proxy, _expected = proxy_queue.get(timeout=60)
            except queue.Empty:
                producer_result = producer_results.get(timeout=5)
                _status, payload = producer_result
                self.fail(
                    f"CUDA IPC producer failed before sending its proxy: {payload}"
                )

            output_shape = proxy.proxy_state["ipc_extra"]["recons_shape"]

            def fail_destination_allocation(size, *args, **kwargs):
                if isinstance(size, (tuple, torch.Size)) and tuple(size) == tuple(
                    output_shape
                ):
                    raise RuntimeError("forced reconstruction failure")
                return original_empty(size, *args, **kwargs)

            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                hash=1,
                pad_value=1,
                feature=proxy,
            )
            output = MultimodalProcessorOutput(input_ids=[1], mm_items=[item])
            with (
                patch(
                    "sglang.srt.multimodal.transport.cuda_ipc.torch.empty",
                    side_effect=fail_destination_allocation,
                ),
                self.assertRaisesRegex(RuntimeError, "forced reconstruction failure"),
            ):
                MultimodalInputs.from_processor_output(output)

            torch.cuda.synchronize()
            self.assertTrue(proxy._consumer_acknowledged)
        finally:
            del proxy
            _pool_handle_cache_clear()
            gc.collect()
            torch.cuda.ipc_collect()
            consumer_done.set()
            producer.join(timeout=60)
            try:
                if producer_result is None:
                    producer_result = producer_results.get(timeout=5)
                status, payload = producer_result
                self.assertEqual(status, "ok", payload)
            finally:
                if producer.is_alive():
                    producer.terminate()
                    producer.join(timeout=10)
            self.assertEqual(producer.exitcode, 0)

    def test_uncached_mapping_waits_before_proxy_release(self):
        proxy = object.__new__(CudaIpcTensorTransportProxy)
        proxy.proxy_state = {"ipc_extra": {"use_pool_handle_cache": False}}
        proxy._pool_storage = None
        stream = Mock()

        with patch(
            "sglang.srt.multimodal.transport.cuda_ipc.torch.cuda.current_stream",
            return_value=stream,
        ):
            proxy._retain_storage_until_stream_completes(object(), 0)

        stream.synchronize.assert_called_once_with()
        self.assertIsNone(proxy._pool_storage)

    def test_failed_item_batch_releases_undispatched_pool_slice(self):
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.feature_transport import (
            MultimodalFeatureTransport,
        )

        pool = MmItemMemoryPool(
            memory_size=1 << 20,
            recycle_interval=0.01,
            base_gpu_id=0,
            consumer_count=4,
        )
        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        transport.use_ipc_pool_handle_cache = True
        transport.cudaipc_mmfeature_pool = pool
        features = [
            torch.ones(16, device="cuda"),
            torch.empty(0, device="cuda"),
        ]
        items = [
            MultimodalDataItem(modality=Modality.IMAGE, feature=feature)
            for feature in features
        ]

        try:
            with self.assertRaisesRegex(ValueError, "empty tensor"):
                transport.prepare_mm_items_for_transport(items)

            deadline = time.monotonic() + 5
            while pool.active_lease_count and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(pool.active_lease_count, 0)
            self.assertIs(items[0].feature, features[0])
            self.assertIs(items[1].feature, features[1])
        finally:
            pool.shutdown()

    def test_host_copy_in_new_thread_waits_for_producer_and_returns_lease(self):
        pool = MmItemMemoryPool(
            memory_size=1 << 20,
            recycle_interval=0.01,
            base_gpu_id=0,
            consumer_count=1,
        )
        try:
            source = torch.randn(64, 64, device="cuda")
            producer = torch.cuda.Stream()
            producer.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(producer):
                # Delay the producer; a copy without the ready wait reads stale bytes.
                torch.cuda._sleep(200_000_000)
                proxy = pool.wrap_tensor(source, use_pool_handle_cache=True)

            # The tokenizer copies in an executor thread, which has no CUDA context.
            with ThreadPoolExecutor(max_workers=1) as executor:
                host = executor.submit(pool.move_proxy_to_host, proxy).result()

            self.assertFalse(host.is_cuda)
            self.assertTrue(torch.equal(host, source.cpu()))
            deadline = time.monotonic() + 5
            while pool.active_lease_count and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(pool.active_lease_count, 0)
        finally:
            pool.shutdown()

    def test_rejected_request_releases_unconsumed_pool_slice(self):
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_pooled_tensor,
            args=(proxy_queue, consumer_done, producer_results),
        )
        producer.start()
        proxy = None
        producer_result = None
        try:
            proxy, _ = proxy_queue.get(timeout=60)
            item = MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)
            mm_inputs = MultimodalInputs(mm_items=[item])

            mm_inputs.release_features()
            torch.cuda.synchronize()

            self.assertIsNone(item.feature)
        finally:
            del proxy
            _pool_handle_cache_clear()
            gc.collect()
            torch.cuda.ipc_collect()
            consumer_done.set()
            producer.join(timeout=60)
            try:
                producer_result = producer_results.get(timeout=5)
                status, payload = producer_result
                self.assertEqual(status, "ok", payload)
            finally:
                if producer.is_alive():
                    producer.terminate()
                    producer.join(timeout=10)
            self.assertEqual(producer.exitcode, 0)

    def test_pooled_tensor_stages_to_pinned_host_and_releases_lease(self):
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_pooled_tensor,
            args=(proxy_queue, consumer_done, producer_results),
        )
        producer.start()
        proxy = view = staged = None
        producer_result = None
        try:
            try:
                proxy, expected = proxy_queue.get(timeout=60)
            except queue.Empty:
                producer_result = producer_results.get(timeout=5)
                _status, payload = producer_result
                self.fail(
                    f"CUDA IPC producer failed before sending its proxy: {payload}"
                )

            view = proxy.mapped_view(0)
            self.assertTrue(view.is_cuda)
            self.assertEqual(view.cpu().tolist(), expected)
            self.assertEqual(proxy.data_nbytes, view.numel() * view.element_size())

            staged = proxy.reconstruct_on_target_device(0, to_host=True)
            torch.cuda.synchronize()
            self.assertEqual(staged.device.type, "cpu")
            self.assertTrue(staged.is_pinned())
            self.assertEqual(staged.tolist(), expected)
            self.assertTrue(proxy._consumer_acknowledged)
        finally:
            del staged, view, proxy
            _pool_handle_cache_clear()
            gc.collect()
            torch.cuda.ipc_collect()
            consumer_done.set()
            producer.join(timeout=60)
            try:
                if producer_result is None:
                    producer_result = producer_results.get(timeout=5)
                status, payload = producer_result
                self.assertEqual(status, "ok", payload)
            finally:
                if producer.is_alive():
                    producer.terminate()
                    producer.join(timeout=10)
            self.assertEqual(producer.exitcode, 0)

    def test_receive_budget_stages_cuda_ipc_overflow_to_pinned_host(self):
        from sglang.srt.multimodal.transport.receive_budget import ReceiveFeatureBudget

        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_two_pooled_tensors,
            args=(proxy_queue, consumer_done, producer_results),
        )
        producer.start()
        first_proxy = second_proxy = first_inputs = second_inputs = None
        producer_result = None
        try:
            try:
                first_proxy, first_expected, second_proxy, second_expected = (
                    proxy_queue.get(timeout=60)
                )
            except queue.Empty:
                producer_result = producer_results.get(timeout=5)
                _status, payload = producer_result
                self.fail(
                    f"CUDA IPC producer failed before sending its proxies: {payload}"
                )

            # Budget fits one tensor on GPU; the second overflows to pinned host.
            budget = ReceiveFeatureBudget(
                device_index=0, gpu_budget_bytes=first_proxy.data_nbytes
            )
            first_out = MultimodalProcessorOutput(
                input_ids=[1],
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        hash=101,
                        pad_value=101,
                        feature=first_proxy,
                    )
                ],
            )
            second_out = MultimodalProcessorOutput(
                input_ids=[2],
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        hash=102,
                        pad_value=102,
                        feature=second_proxy,
                    )
                ],
            )

            first_inputs = budget.materialize(
                first_out, requires_mm_token_modalities=False
            )
            first_feat = first_inputs.mm_items[0].feature
            self.assertTrue(first_feat.is_cuda)
            self.assertEqual(first_feat.cpu().tolist(), first_expected)
            gpu_bytes_after_first = budget.live_gpu_bytes
            self.assertGreaterEqual(gpu_bytes_after_first, first_proxy.data_nbytes)

            second_inputs = budget.materialize(
                second_out, requires_mm_token_modalities=False
            )
            staged = second_inputs.mm_items[0].feature
            self.assertEqual(staged.device.type, "cpu")
            self.assertTrue(staged.is_pinned())
            self.assertEqual(staged.tolist(), second_expected)
            self.assertEqual(budget.live_gpu_bytes, gpu_bytes_after_first)
            torch.cuda.synchronize()
        finally:
            del first_inputs, second_inputs, first_proxy, second_proxy
            _pool_handle_cache_clear()
            gc.collect()
            torch.cuda.ipc_collect()
            consumer_done.set()
            producer.join(timeout=60)
            try:
                if producer_result is None:
                    producer_result = producer_results.get(timeout=5)
                status, payload = producer_result
                self.assertEqual(status, "ok", payload)
            finally:
                if producer.is_alive():
                    producer.terminate()
                    producer.join(timeout=10)
            self.assertEqual(producer.exitcode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
