import asyncio
import concurrent.futures
import pickle
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import grpc
import numpy as np
import torch

import sglang.srt.disaggregation.encoder.server as encoder_server
from sglang.encoder.v1 import encoder_pb2
from sglang.srt.disaggregation.encoder import preprocessor as encoder_preprocessor
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder.grpc_server import SGLangEncoderServer
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
    preprocess_images_on_device,
)
from sglang.srt.disaggregation.encoder.receiver import EmbeddingData
from sglang.srt.disaggregation.encoder.runtime import (
    _DP_RELEASE_AFTER_ENCODE,
    DPDispatcher,
    EncoderScheduler,
    _retire_abandoned_encode,
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import (
    EncodeContext,
    EncoderMetaRegistry,
    MMEncoder,
    MMError,
    meta_registry,
)
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import unwrap_from_pickle
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.multimodal.encoder_preprocessing import EncoderMediaProcessorConfig
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.serialization import safe_pickle_loads
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestEncoderDPErrorHandling(CustomTestCase):
    @staticmethod
    async def _run_registration_error(error):
        encoder = SimpleNamespace(
            register_embedding_destinations=AsyncMock(side_effect=error)
        )
        send = AsyncMock()
        request = {
            "req_id": "req",
            "receive_count": 1,
            "receive_url": "tcp://127.0.0.1:1",
        }
        with patch.object(encoder_runtime, "async_sock_send", send):
            await encoder_runtime._dp_worker_handle_request(
                encoder,
                None,
                object(),
                asyncio.Lock(),
                0,
                request,
                "register_destinations",
            )
        return unwrap_from_pickle(send.await_args.args[1])

    def test_worker_reports_third_party_exception_with_callable_code(self):
        class RpcLikeError(Exception):
            def code(self):
                return "INTERNAL"

        envelope = asyncio.run(
            self._run_registration_error(RpcLikeError("registration failed"))
        )
        self.assertEqual(envelope["_error"], "registration failed")
        self.assertEqual(envelope["_error_code"], 500)

    def test_worker_preserves_mm_error_status(self):
        envelope = asyncio.run(
            self._run_registration_error(MMError("bad destination", code=400))
        )
        self.assertEqual(envelope["_error_code"], 400)

    def test_dispatcher_drops_malformed_result_without_stopping_listener(self):
        async def run():
            dispatcher = encoder_runtime.DPDispatcher(
                dp_size=1,
                dispatch_sockets=[object()],
                release_sockets=[object()],
                result_socket=object(),
                worker_processes=[],
            )
            future = asyncio.get_running_loop().create_future()
            dispatcher.pending_futures[0]["req"] = future
            dispatcher.req_id_to_rank["req"] = 0
            valid = {"req_id": "req", "_dp_type": "encode", "content": None}
            recv = AsyncMock(
                side_effect=[
                    ["not", "an", "envelope"],
                    valid,
                    asyncio.CancelledError(),
                ]
            )

            with patch.object(encoder_runtime, "async_sock_recv", recv):
                listener = asyncio.create_task(dispatcher._result_listener())
                await asyncio.wait_for(future, timeout=1)
                listener.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await listener

            self.assertEqual(future.result(), valid)

        asyncio.run(run())


class TestVideoDecoderCleanup(CustomTestCase):
    def test_a_failed_qwen_decode_still_closes_the_reader(self):
        preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        preprocessor.model_type = "qwen3_vl"
        preprocessor.vision_config = {}
        reader = SimpleNamespace(close=Mock())
        loaded = concurrent.futures.Future()
        loaded.set_result(reader)
        preprocessor._submit_data_loading_tasks = lambda items, modalities: (
            [loaded],
            None,
        )

        async def failing_preprocess(video, video_config):
            raise RuntimeError("decode failed")

        with patch(
            "sglang.srt.disaggregation.encoder.preprocessor.preprocess_video",
            failing_preprocess,
        ):
            with self.assertRaises(RuntimeError):
                asyncio.run(preprocessor._flatten_and_load_videos([reader]))
        reader.close.assert_called_once_with()


class TestEncodeRequestInputEdges(CustomTestCase):
    def test_scalar_hashes_are_rejected_before_dispatch(self):
        request = {
            "req_id": "r",
            "modality": "image",
            "mm_items": ["x"],
            "num_parts": 1,
            "part_idx": 0,
            "hashes": 5,
        }
        self.assertIsNotNone(validate_encode_request(request))

    def test_nested_empty_mm_items_are_rejected_before_dispatch(self):
        request = {
            "req_id": "r",
            "modality": "image",
            "mm_items": [[]],
            "num_parts": 1,
            "part_idx": 0,
        }
        self.assertIsNotNone(validate_encode_request(request))


class TestGrpcSend(CustomTestCase):
    def test_send_without_a_staged_embedding_reports_an_error(self):
        servicer = SGLangEncoderServer.__new__(SGLangEncoderServer)
        servicer.encoder = SimpleNamespace(
            send=AsyncMock(return_value=False), release_request=AsyncMock()
        )
        context = Mock()
        request = encoder_pb2.SendRequest(
            req_id="r", prefill_host="h", embedding_port=1
        )

        asyncio.run(servicer.Send(request, context))

        context.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)
        servicer.encoder.release_request.assert_not_called()


class TestEncoderCacheIdentity(CustomTestCase):
    def test_a_cached_image_is_not_encoded_again_beside_new_images(self):
        """The embedding cache is keyed per image: an image seen before is not
        re-encoded when it comes back in a different part, beside a new image."""

        async def run():
            encoder = MMEncoder.__new__(MMEncoder)
            encoder.model_type = "qwen3_vl"
            encoder.cache_namespace = "sha256:" + "12" * 32
            encoder.preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
            encoder.preprocessor.model_type = encoder.model_type
            encoder.mm_cache = MultiModalStaticCache(4096)
            encoder.mm_cache_lock = asyncio.Lock()
            encoder.forward_executor = concurrent.futures.ThreadPoolExecutor(1)
            self.addCleanup(encoder.forward_executor.shutdown)
            grids = torch.tensor([[1, 2, 4], [1, 4, 2]])
            # Two rows per image: every fourth patch of its eight.
            forward = Mock(
                side_effect=lambda items: torch.cat([i.feature[::4] for i in items])
            )

            def ctx(features):
                return EncodeContext(
                    req_id="cache-key-test",
                    modality=Modality.IMAGE,
                    preprocess_result=EncoderPreprocessResult(
                        mm_inputs={"pixel_values": features, "image_grid_thw": grids},
                        grid_thw=grids,
                        token_counts=[2, 2],
                    ),
                    get_feature_fn=forward,
                    mm_feature=features,
                    num_items=2,
                    items_per_req=[2],
                    aux_data={},
                    str_mm_hashes=None,
                    use_global_cache=False,
                    is_health_check=False,
                )

            first = torch.arange(32, dtype=torch.float32).reshape(16, 2)
            second = torch.cat([first[:8], first[8:] + 100])
            for features in (first, second):
                actual = await encoder._compute_direct_embedding(
                    ctx(features), keep_on_gpu=False
                )
                torch.testing.assert_close(actual, features[::4])
            self.assertEqual(forward.call_count, 2)
            self.assertEqual(
                forward.call_args.args[0][0].feature.tolist(), second[8:].tolist()
            )
            self.assertEqual(len(encoder.mm_cache), 3)

        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(enable_prefix_mm_cache=True)
        override.install()
        try:
            asyncio.run(run())
        finally:
            override.restore()

    def test_grid_content_and_namespace_identify_each_embedding(self):
        encoder = MMEncoder.__new__(MMEncoder)
        encoder.model_type = "qwen3_vl"
        encoder.cache_namespace = "sha256:" + "12" * 32
        encoder.preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        encoder.preprocessor.model_type = encoder.model_type
        features = torch.zeros(16, 2)
        grids = torch.tensor([[1, 2, 4], [1, 4, 2]])
        result = EncoderPreprocessResult(
            mm_inputs={"pixel_values": features, "image_grid_thw": grids},
            grid_thw=grids,
            token_counts=[2, 2],
        )

        def keys():
            return encoder._calculate_hashes_from_features(
                features, result, Modality.IMAGE
            )

        original = keys()
        self.assertEqual([len(key) for key in original], [32, 32])
        self.assertNotEqual(original[0], original[1])
        self.assertEqual(original, keys())
        features[-1] = 1
        changed = keys()
        self.assertEqual(original[0], changed[0])
        self.assertNotEqual(original[1], changed[1])
        encoder.cache_namespace = "sha256:" + "34" * 32
        self.assertTrue(all(a != b for a, b in zip(changed, keys())))


class TestEncoderMetaRegistry(CustomTestCase):
    def test_stale_releases_do_not_block_each_other(self):
        async def run():
            registry = EncoderMetaRegistry(wait_timeout=1, sweep_timeout=1)
            blocked_started = asyncio.Event()
            unblock = asyncio.Event()
            fast_released = asyncio.Event()

            async def release(req_id):
                if req_id == "blocked":
                    blocked_started.set()
                    await unblock.wait()
                else:
                    fast_released.set()

            registry.on_release = release
            registry._pending_at.update(blocked=0, fast=0)

            blocked_task = registry._schedule_stale_release("blocked")
            await asyncio.wait_for(blocked_started.wait(), timeout=1)
            fast_task = registry._schedule_stale_release("fast")
            await asyncio.wait_for(fast_released.wait(), timeout=1)
            await fast_task

            self.assertIn("blocked", registry._pending_at)
            self.assertNotIn("fast", registry._pending_at)

            unblock.set()
            await blocked_task
            self.assertNotIn("blocked", registry._pending_at)

        asyncio.run(run())

    def test_failed_stale_release_is_retried(self):
        async def run():
            registry = EncoderMetaRegistry(wait_timeout=1, sweep_timeout=1)
            attempts = 0

            async def release(_req_id):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("transient cleanup failure")

            registry.on_release = release
            registry._pending_at["req"] = 0

            await registry._release_stale("req")
            self.assertIn("req", registry._pending_at)
            retry_at = registry._pending_at["req"]
            self.assertGreater(retry_at, 0)

            await registry._release_stale("req")
            self.assertNotIn("req", registry._pending_at)
            self.assertEqual(attempts, 2)

        asyncio.run(run())

    def test_send_retries_do_not_release_before_all_destinations_finish(self):
        async def run():
            registry = EncoderMetaRegistry(wait_timeout=1, sweep_timeout=1)
            released = AsyncMock()
            registry.on_release = released

            await registry.note_send_done("req", 2, "10.0.0.1:5000")
            await registry.note_send_done("req", 2, "10.0.0.1:5000")
            released.assert_not_awaited()

            await registry.note_send_done("req", 2, "10.0.0.2:5000")
            released.assert_awaited_once_with("req")

        asyncio.run(run())

    def test_dp_send_counts_the_normalized_destination(self):
        async def run():
            encoder = SimpleNamespace(send=AsyncMock(return_value=True))
            note_send_done = AsyncMock()
            request = {
                "req_id": "req",
                "prefill_host": "127.0.0.1",
                "embedding_port": 5000,
                "session_id": "session",
                "buffer_address": 1234,
                "receive_count": 2,
            }
            with (
                patch.object(encoder_runtime, "async_sock_send", AsyncMock()),
                patch.object(
                    encoder_server.meta_registry,
                    "note_send_done",
                    note_send_done,
                ),
            ):
                await encoder_runtime._dp_worker_handle_request(
                    encoder,
                    None,
                    object(),
                    asyncio.Lock(),
                    0,
                    request,
                    "send",
                )

            note_send_done.assert_awaited_once_with("req", 2, "127.0.0.1:5000")

        asyncio.run(run())


class TestEncoderPreprocessorKimiGrid(CustomTestCase):
    @staticmethod
    def _make_preprocessor(model_type="kimi_vl"):
        preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        preprocessor.model_type = model_type
        preprocessor.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
            )
        )
        preprocessor.image_processor = SimpleNamespace(merge_size=2)
        preprocessor._model_preprocessor = None
        return preprocessor

    @staticmethod
    def _make_encoder():
        return MMEncoder.__new__(MMEncoder)

    def test_grid_metadata_is_safe_to_deserialize(self):
        grid = self._make_preprocessor()._get_mm_grid_dim(
            {"image_grid_hws": np.array([[40, 60]], dtype=np.int64)},
            Modality.IMAGE,
        )
        embedding_data = EmbeddingData(
            req_id="test-request",
            num_parts=1,
            part_idx=0,
            grid_dim=grid,
            modality=Modality.IMAGE,
            embedding=torch.zeros((600, 4)),
        )

        restored = safe_pickle_loads(
            pickle.dumps(embedding_data.copy_without_embedding())
        )

        torch.testing.assert_close(restored.grid_dim, torch.tensor([[40, 60]]))


class TestEncoderHealth(CustomTestCase):
    def test_a_busy_encoder_answers_health_at_once(self):
        """/health on an encoder in the middle of a long encode answers at once,
        so a prefill's health check does not evict a working encoder."""
        from sglang.srt.disaggregation.encoder import http_server

        async def run():
            lock = asyncio.Lock()
            await lock.acquire()
            encoder = SimpleNamespace(
                encode_dispatch_lock=lock,
                has_pending_embeddings=lambda: False,
                supports_modality=lambda modality: True,
            )
            with (
                patch.object(http_server, "dp_dispatcher", None),
                patch.object(http_server, "encoder", encoder),
            ):
                return await asyncio.wait_for(http_server.health_generate(), 1)

        self.assertEqual(asyncio.run(run()).status_code, 200)


class TestEncoderPreprocessDevice(CustomTestCase):
    def test_images_preprocess_where_colocated_serving_does(self):
        """Unless overridden, a fast HF image processor runs on the encoder GPU,
        as in colocated serving, so both give the same embeddings; models with
        their own encoder preprocessing keep it."""
        from transformers import Qwen2VLImageProcessor

        processor = Qwen2VLImageProcessor()
        with patch.object(
            encoder_preprocessor.current_platform, "is_cuda_alike", return_value=True
        ):
            self.assertTrue(preprocess_images_on_device(processor, None))
            self.assertFalse(preprocess_images_on_device(processor, Mock()))
            with envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(False):
                self.assertFalse(preprocess_images_on_device(processor, None))

    def test_a_model_hook_preprocesses_where_its_model_says(self):
        """A model with its own preprocessing hook declares where colocated
        serving runs it; the environment variable still overrides."""
        on_device = EncoderMediaProcessorConfig(preprocess_on_device=True)
        self.assertTrue(preprocess_images_on_device(None, Mock(), on_device))
        self.assertFalse(
            preprocess_images_on_device(None, Mock(), EncoderMediaProcessorConfig())
        )
        with envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.override(False):
            self.assertFalse(preprocess_images_on_device(None, Mock(), on_device))


def _image_request(req_id):
    return {
        "req_id": req_id,
        "modality": "IMAGE",
        "mm_items": ["data:image/png;base64,"],
        "num_parts": 1,
        "part_idx": 0,
    }


class TestEncoderSchedulerPipeline(CustomTestCase):
    """The scheduler overlaps batches: the next one loads and preprocesses while
    the previous one is on the device."""

    def _run(self, send_sockets, pipeline_depth):
        async def run():
            started, finish = [], asyncio.Event()

            async def batch_encode(requests, modality):
                started.append([r["req_id"] for r in requests])
                await finish.wait()
                return [(0, 0, 0, None, None)] * len(requests)

            encoder = SimpleNamespace(
                encode_dispatch_lock=asyncio.Lock(),
                batch_encode=batch_encode,
                release_request=AsyncMock(),
            )
            scheduler = EncoderScheduler(
                encoder,
                send_sockets,
                max_batch_size=1,
                pipeline_depth=pipeline_depth,
            )
            scheduler.start()
            with patch.object(encoder_runtime, "sock_send"):
                submits = [
                    asyncio.create_task(scheduler.submit(_image_request(f"r{i}")))
                    for i in range(3)
                ]
                for _ in range(20):
                    await asyncio.sleep(0)
                overlapped = list(started)
                finish.set()
                results = await asyncio.gather(*submits)
            await scheduler.stop()
            return scheduler.pipeline_depth, overlapped, results

        return asyncio.run(run())

    def test_a_single_rank_encoder_overlaps_batches(self):
        depth, overlapped, results = self._run([], pipeline_depth=2)
        self.assertEqual(depth, 2)
        # Two batches in flight; the third waits for a slot.
        self.assertEqual(overlapped, [["r0"], ["r1"]])
        self.assertEqual(len(results), 3)

    def test_tp_followers_keep_batches_in_order(self):
        """TP followers replay batches one at a time, so rank 0 does too."""
        depth, overlapped, results = self._run([Mock()], pipeline_depth=2)
        self.assertEqual(depth, 1)
        self.assertEqual(overlapped, [["r0"]])
        self.assertEqual(len(results), 3)

    def test_depth_one_keeps_batches_in_order(self):
        depth, overlapped, _ = self._run([], pipeline_depth=1)
        self.assertEqual(depth, 1)
        self.assertEqual(overlapped, [["r0"]])


class TestEncoderLoadBalancing(CustomTestCase):
    def test_dp_dispatch_goes_to_the_rank_with_the_fewest_pixels(self):
        """A rank busy with one large image is avoided even though another rank
        runs more, smaller requests."""

        async def run():
            dispatcher = DPDispatcher(
                dp_size=2,
                dispatch_sockets=[object(), object()],
                release_sockets=[object(), object()],
                result_socket=object(),
                worker_processes=[],
            )
            dispatcher.inflight_pixels = [4096 * 4096, 3 * 512 * 512]
            dispatcher.pending_futures = [
                {"big": None},
                {"a": None, "b": None, "c": None},
            ]
            sent = []

            async def send(socket, payload):
                sent.append(socket)
                dispatcher.pending_futures[dispatcher.dispatch_sockets.index(socket)][
                    "small"
                ].set_result({"content": None})

            image = _png_data_url(64, 64)
            with patch.object(encoder_runtime, "async_sock_send", side_effect=send):
                await dispatcher.dispatch(
                    {"req_id": "small", "modality": "image", "mm_items": [image]}
                )
            self.assertEqual(sent, [dispatcher.dispatch_sockets[1]])
            self.assertEqual(dispatcher.inflight_pixels, [4096 * 4096, 3 * 512 * 512])

        asyncio.run(run())


def _png_data_url(width, height):
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class TestEncoderDPAbandonedRequest(CustomTestCase):
    @staticmethod
    def _make_dispatcher():
        return DPDispatcher(
            dp_size=1,
            dispatch_sockets=[object()],
            release_sockets=[object()],
            result_socket=object(),
            worker_processes=[],
        )

    def test_dispatch_timeout_notifies_worker_to_release(self):
        async def run():
            dispatcher = self._make_dispatcher()
            sent = []
            release_sent = asyncio.Event()

            async def send(socket, payload):
                message = unwrap_from_pickle(payload)
                sent.append((socket, message))
                if message.get("_dp_type") == _DP_RELEASE_AFTER_ENCODE:
                    release_sent.set()

            request = {"req_id": "timed-out", "modality": "image", "mm_items": []}
            with (
                patch(
                    "sglang.srt.disaggregation.encoder.runtime.async_sock_send",
                    side_effect=send,
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.runtime.server_module.ENCODER_REQ_TIMEOUT",
                    0.01,
                ),
            ):
                result = await dispatcher.dispatch(request)
                await asyncio.wait_for(release_sent.wait(), timeout=1)

            self.assertEqual(result["_error_type"], "TimeoutError")
            self.assertIs(sent[0][0], dispatcher.dispatch_sockets[0])
            self.assertEqual(sent[0][1], request)
            self.assertIs(sent[1][0], dispatcher.release_sockets[0])
            self.assertEqual(
                sent[1][1],
                {
                    "_dp_type": _DP_RELEASE_AFTER_ENCODE,
                    "req_id": "timed-out",
                },
            )
            self.assertEqual(dispatcher.pending_counts, [0])
            self.assertNotIn("timed-out", dispatcher.req_id_to_rank)

        asyncio.run(run())

    def test_dispatch_cancellation_notifies_worker_to_release(self):
        async def run():
            dispatcher = self._make_dispatcher()
            encode_sent = asyncio.Event()
            release_sent = asyncio.Event()

            async def send(_socket, payload):
                message = unwrap_from_pickle(payload)
                if message.get("_dp_type") == _DP_RELEASE_AFTER_ENCODE:
                    release_sent.set()
                else:
                    encode_sent.set()

            with patch(
                "sglang.srt.disaggregation.encoder.runtime.async_sock_send",
                side_effect=send,
            ):
                task = asyncio.create_task(
                    dispatcher.dispatch(
                        {"req_id": "cancelled", "modality": "image", "mm_items": []}
                    )
                )
                await encode_sent.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                await asyncio.wait_for(release_sent.wait(), timeout=1)

            self.assertEqual(dispatcher.pending_counts, [0])
            self.assertNotIn("cancelled", dispatcher.req_id_to_rank)

        asyncio.run(run())

    def test_worker_marks_running_encode_abandoned(self):
        async def run():
            async def encode():
                await asyncio.Event().wait()

            encode_task = asyncio.create_task(encode())
            encoder = SimpleNamespace(
                abandon_request=AsyncMock(),
                release_request=AsyncMock(),
            )
            await _retire_abandoned_encode(encoder, encode_task, "abandoned")

            encoder.abandon_request.assert_awaited_once_with("abandoned")
            encoder.release_request.assert_not_awaited()
            encode_task.cancel()
            await asyncio.gather(encode_task, return_exceptions=True)

        asyncio.run(run())

    def test_worker_preserves_release_before_encode_task_exists(self):
        async def run():
            encoder = MMEncoder.__new__(MMEncoder)
            encoder.rank = 0
            encoder.req_states = {}
            encoder.abandoned_req_ids = set()
            encoder.delivery = SimpleNamespace(release=AsyncMock())

            await _retire_abandoned_encode(encoder, None, "abandoned")
            self.assertIn("abandoned", encoder.abandoned_req_ids)

            state = encoder._acquire_encode_ref("abandoned")
            self.assertTrue(state.release_requested)
            with patch.object(meta_registry, "discard", AsyncMock()):
                await encoder._release_encode_ref(state)

            encoder.delivery.release.assert_awaited_once_with(state)
            self.assertNotIn("abandoned", encoder.req_states)

        asyncio.run(run())

    def test_worker_release_survives_encode_failure(self):
        async def run():
            async def encode():
                raise RuntimeError("bad image")

            encode_task = asyncio.create_task(encode())
            await asyncio.sleep(0)
            encoder = SimpleNamespace(
                abandon_request=AsyncMock(),
                release_request=AsyncMock(),
            )
            await _retire_abandoned_encode(
                encoder,
                encode_task,
                "failed",
            )

            encoder.release_request.assert_awaited_once_with("failed")
            encoder.abandon_request.assert_not_awaited()
            await asyncio.gather(encode_task, return_exceptions=True)

        asyncio.run(run())


class TestMooncakeTransferShutdown(CustomTestCase):
    def test_shutdown_keeps_registration_until_transfer_finishes(self):
        """Cancelling all event-loop tasks must drain an in-flight RDMA write."""

        async def run():
            loop = asyncio.get_running_loop()
            started = asyncio.Event()
            release_transfer = threading.Event()
            transfer_finished = threading.Event()
            deregistration = []

            def transfer_sync(*_args):
                loop.call_soon_threadsafe(started.set)
                if not release_transfer.wait(timeout=5):
                    raise TimeoutError("test did not release the transfer")
                transfer_finished.set()
                return 0

            encoder = MMEncoder.__new__(MMEncoder)
            encoder._element_size = 2
            encoder.engine = SimpleNamespace(
                register=lambda _address, _nbytes: None,
                transfer_sync=transfer_sync,
                deregister=lambda address: deregistration.append(
                    (address, transfer_finished.is_set())
                ),
            )
            embedding = torch.zeros((1, 2), dtype=torch.bfloat16)
            data = SimpleNamespace(req_id="req", shape=embedding.shape, _mr_ptr=None)
            with patch.object(
                encoder_server,
                "get_disagg",
                return_value=SimpleNamespace(encoder_transfer_backend="mooncake"),
            ):
                send = asyncio.create_task(
                    encoder._send(embedding, data, "session", 1234)
                )
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    tasks = asyncio.all_tasks() - {asyncio.current_task()}
                    for task in tasks:
                        task.cancel()
                    # Let cancelled child tasks settle while the worker is blocked.
                    await asyncio.gather(*(tasks - {send}), return_exceptions=True)
                    done, _ = await asyncio.wait({send}, timeout=0.1)
                    self.assertFalse(done)
                    self.assertEqual(deregistration, [])
                finally:
                    release_transfer.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await send

            self.assertEqual(deregistration, [(embedding.data_ptr(), True)])

        asyncio.run(run())


class TestMooncakeRegistration(CustomTestCase):
    def setUp(self):
        self.engine = MooncakeTransferEngine.__new__(MooncakeTransferEngine)
        self.engine.engine = unittest.mock.Mock()
        self.engine.ib_device = "mlx5_0"

    def test_deregister_preserves_backend_failure(self):
        backend_error = OSError("backend failed")
        self.engine.engine.unregister_memory.side_effect = backend_error

        with self.assertRaisesRegex(RuntimeError, "deregistration failed") as ctx:
            self.engine.deregister(1234)

        self.assertIs(ctx.exception.__cause__, backend_error)


if __name__ == "__main__":
    unittest.main()
