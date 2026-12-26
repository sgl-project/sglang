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
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.transformers import TransformersMultiModalForCausalLM
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    has_packed_pixel_patches,
    make_packed_pixel_spec,
    unpack_pixel_patches,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    BORROW_CUDA_IPC_FEATURE_KEY,
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
    MmItemMemoryPool,
    _pool_handle_cache_clear,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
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


def _produce_pooled_uint8_patches(proxy_queue, consumer_done, result_queue, count=1):
    """Wrap ``count`` real uint8 packed pixel tensors in a spawned CUDA IPC pool."""
    pool = sources = proxies = None
    try:
        torch.cuda.set_device(0)
        pool = MmItemMemoryPool(
            memory_size=4 << 20,
            recycle_interval=0.01,
            base_gpu_id=0,
            consumer_count=1,
        )
        base_cpu = (
            (torch.arange(16 * 3 * 256, dtype=torch.int64) % 256)
            .to(torch.uint8)
            .reshape(16, 3 * 256)
        )
        sources = []
        proxies = []
        for idx in range(count):
            src = ((base_cpu.to(torch.int64) + idx * 17) % 256).to(torch.uint8).cuda()
            proxy = pool.wrap_tensor(src, use_pool_handle_cache=True)
            if proxy is None:
                raise RuntimeError("packed uint8 tensor did not fit in CUDA IPC pool")
            sources.append(src)
            proxies.append((proxy, src.cpu().numpy().tobytes(), tuple(src.shape)))
        proxy_queue.put(proxies)
        if not consumer_done.wait(timeout=60):
            raise TimeoutError("consumer did not release packed CUDA IPC tensor")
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
        del proxies, sources
        if pool is not None:
            pool.shutdown()
            del pool
        gc.collect()
        torch.cuda.ipc_collect()
    result_queue.put(("ok", None))


class _CudaQwen3VLHarness(Qwen3VLForConditionalGeneration):
    def __init__(self, visual):
        torch.nn.Module.__init__(self)
        self.visual = visual
        self.use_data_parallel = False


class _CudaTransformersHarness(TransformersMultiModalForCausalLM):
    def __init__(self, encoder):
        torch.nn.Module.__init__(self)
        self.model = torch.nn.Linear(4, 4, device="cuda:0", dtype=torch.bfloat16)
        self._mm_feature_kwarg = {"image": "pixel_values"}
        self._encoder = encoder

    def _get_modality_encoder(self, _name):
        return self._encoder

    def _get_modality_dtype_device(self, _name):
        return torch.bfloat16, torch.device("cuda:0")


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

    def _run_with_spawned_producer(self, target, consumer_fn):
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=target,
            args=(proxy_queue, consumer_done, producer_results),
        )
        producer.start()
        payload_item = None
        producer_result = None
        try:
            try:
                payload_item = proxy_queue.get(timeout=60)
            except queue.Empty:
                producer_result = producer_results.get(timeout=5)
                _status, payload = producer_result
                self.fail(
                    f"CUDA IPC producer failed before sending its proxy: {payload}"
                )
            consumer_fn(payload_item)
        finally:
            del payload_item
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

    def test_pooled_tensor_stages_to_pinned_host_and_releases_lease(self):
        def consume(payload_item):
            proxy, expected = payload_item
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

        self._run_with_spawned_producer(_produce_pooled_tensor, consume)

    def test_receive_budget_stages_cuda_ipc_overflow_to_pinned_host(self):
        from sglang.srt.multimodal.transport.receive_budget import ReceiveFeatureBudget

        def consume(payload_item):
            first_proxy, first_expected, second_proxy, second_expected = payload_item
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

        self._run_with_spawned_producer(_produce_two_pooled_tensors, consume)

    @staticmethod
    def _make_packed_spec():
        lut = torch.stack(
            [
                (torch.arange(256, dtype=torch.float32) / 255.0 - m) / s
                for m, s in (
                    (0.48145466, 0.26862954),
                    (0.4578275, 0.26130258),
                    (0.40821073, 0.27577711),
                )
            ],
            dim=0,
        ).to(torch.bfloat16)
        return make_packed_pixel_spec(
            lut, channels=3, temporal_repeat=2, patch_elems=256
        )

    @contextmanager
    def _spawn_packed_ipc_proxies(self, count: int):
        ctx = mp.get_context("spawn")
        proxy_queue = ctx.Queue()
        producer_results = ctx.Queue()
        consumer_done = ctx.Event()
        producer = ctx.Process(
            target=_produce_pooled_uint8_patches,
            args=(proxy_queue, consumer_done, producer_results, count),
        )
        producer.start()
        entries = None
        producer_result = None
        try:
            try:
                entries = proxy_queue.get(timeout=60)
            except queue.Empty:
                producer_result = producer_results.get(timeout=5)
                self.fail(f"CUDA IPC producer failed: {producer_result[1]}")
            yield entries
        finally:
            entries = None
            torch.cuda.synchronize()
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

    def test_qwen3_vl_borrowed_packed_ipc_receive_and_reprefill(self):
        """Real CUDA IPC borrow, GPU unpack, copy-stream host offload, and re-prefill."""
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")
        spec = self._make_packed_spec()

        class _CudaVisual:
            device = torch.device("cuda:0")
            dtype = torch.bfloat16

            def __call__(self, pixel_values, *, grid_thw):
                return pixel_values.clone()

        with self._spawn_packed_ipc_proxies(1) as [(proxy, raw_bytes, shape)]:
            packed_cpu = torch.frombuffer(
                bytearray(raw_bytes), dtype=torch.uint8
            ).reshape(shape)
            expected = unpack_pixel_patches(
                packed_cpu, spec, device=torch.device("cpu"), dtype=torch.bfloat16
            )

            model = _CudaQwen3VLHarness(_CudaVisual())
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=proxy,
                hash=31,
                pad_value=31,
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    BORROW_CUDA_IPC_FEATURE_KEY: True,
                    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True,
                    PACKED_PIXEL_PATCHES_KEY: spec,
                },
            )
            item.set_identity(b"\x31" * 32)

            first = model.get_image_feature([item])
            self.assertTrue(first.is_cuda)
            self.assertEqual(first.dtype, torch.bfloat16)
            self.assertFalse(has_packed_pixel_patches(item))
            self.assertIsInstance(item.feature, torch.Tensor)
            self.assertTrue(item.feature.is_cpu)
            self.assertTrue(torch.equal(first.cpu(), expected))

            # Re-prefill waits on the real host-copy CUDA event and reads the host copy.
            second = model.get_image_feature([item])
            self.assertTrue(second.is_cuda)
            self.assertTrue(torch.equal(second.cpu(), expected))

            MultimodalInputs(mm_items=[item]).release_features()
            self.assertIsNone(item.feature)
            self.assertNotIn(CUDA_IPC_FEATURE_COPY_EVENT_KEY, item.model_specific_data)
            del first, second, item, proxy

    def test_transformers_deferred_packed_ipc_offloads_to_host_and_reprefills(self):
        """Real CUDA IPC deferred proxy on Transformers offloads to host after prefill,
        keeps packed metadata for re-prefill, and leaves pre-existing tensors untouched."""
        spec = self._make_packed_spec()
        with self._spawn_packed_ipc_proxies(2) as entries:
            (
                (proxy_collect, bytes_collect, shape_collect),
                (
                    proxy_encode,
                    bytes_encode,
                    shape_encode,
                ),
            ) = entries
            expected_collect = unpack_pixel_patches(
                torch.frombuffer(bytearray(bytes_collect), dtype=torch.uint8).reshape(
                    shape_collect
                ),
                spec,
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
            )
            expected_encode = unpack_pixel_patches(
                torch.frombuffer(bytearray(bytes_encode), dtype=torch.uint8).reshape(
                    shape_encode
                ),
                spec,
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
            )

            # 1. _collect_mm_kwargs reconstructs, unpacks on CUDA, offloads packed uint8 to CPU.
            item_collect = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=proxy_collect,
                hash=41,
                pad_value=41,
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True,
                    PACKED_PIXEL_PATCHES_KEY: spec,
                },
            )
            item_collect.set_identity(b"\x41" * 32)
            mm_inputs = MultimodalInputs.from_processor_output(
                MultimodalProcessorOutput(input_ids=[1], mm_items=[item_collect])
            )
            self.assertIs(mm_inputs.mm_items[0].feature, proxy_collect)

            tf_model = _CudaTransformersHarness(
                lambda pixel_values, **_kw: pixel_values
            )
            forward_batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_decode=lambda: False),
                contains_mm_inputs=lambda: True,
                mm_inputs=[mm_inputs],
            )
            mm_kwargs = tf_model._collect_mm_kwargs(forward_batch)
            self.assertTrue(mm_kwargs["pixel_values"].is_cuda)
            self.assertTrue(
                torch.equal(mm_kwargs["pixel_values"].cpu(), expected_collect)
            )
            self.assertNotIn(PACKED_PIXEL_PATCHES_KEY, mm_kwargs)
            self.assertNotIn(CUDA_IPC_FEATURE_COPY_EVENT_KEY, mm_kwargs)
            self.assertTrue(item_collect.feature.is_cpu)
            self.assertEqual(item_collect.feature.dtype, torch.uint8)
            self.assertTrue(has_packed_pixel_patches(item_collect))
            self.assertIn(
                CUDA_IPC_FEATURE_COPY_EVENT_KEY, item_collect.model_specific_data
            )

            # Re-prefill waits on the host-copy event and unpacks bit-for-bit identically.
            mm_kwargs_reprefill = tf_model._collect_mm_kwargs(forward_batch)
            self.assertTrue(mm_kwargs_reprefill["pixel_values"].is_cuda)
            self.assertTrue(
                torch.equal(mm_kwargs_reprefill["pixel_values"].cpu(), expected_collect)
            )
            self.assertTrue(item_collect.feature.is_cpu)
            self.assertNotIn(
                CUDA_IPC_FEATURE_COPY_EVENT_KEY, item_collect.model_specific_data
            )

            # 2. _encode_modality_items also offloads newly reconstructed proxy to host.
            item_encode = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=proxy_encode,
                hash=42,
                pad_value=42,
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True,
                    PACKED_PIXEL_PATCHES_KEY: spec,
                },
            )
            item_encode.set_identity(b"\x42" * 32)
            out1 = tf_model.get_image_feature([item_encode])
            self.assertTrue(out1.is_cuda)
            self.assertTrue(torch.equal(out1.cpu(), expected_encode))
            self.assertTrue(item_encode.feature.is_cpu)
            self.assertEqual(item_encode.feature.dtype, torch.uint8)
            self.assertTrue(has_packed_pixel_patches(item_encode))
            out2 = tf_model.get_image_feature([item_encode])
            self.assertTrue(torch.equal(out2.cpu(), expected_encode))

            # 3. Pre-existing CUDA tensors (not reconstructed by this path) stay on GPU.
            owned_cuda = torch.ones((2, 6), device="cuda:0", dtype=torch.bfloat16)
            item_owned = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=owned_cuda,
                model_specific_data={},
            )
            owned_batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_decode=lambda: False),
                contains_mm_inputs=lambda: True,
                mm_inputs=[SimpleNamespace(mm_items=[item_owned])],
            )
            tf_model._collect_mm_kwargs(owned_batch)
            self.assertIs(item_owned.feature, owned_cuda)
            self.assertTrue(item_owned.feature.is_cuda)

            mm_inputs.release_features()
            MultimodalInputs(mm_items=[item_encode]).release_features()
            del (
                entries,
                proxy_collect,
                proxy_encode,
                mm_inputs,
                item_collect,
                item_encode,
                mm_kwargs,
                mm_kwargs_reprefill,
                out1,
                out2,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
