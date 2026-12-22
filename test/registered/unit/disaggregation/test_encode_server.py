import asyncio
import concurrent.futures
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import numpy as np
import torch
import zmq

import sglang.srt.disaggregation.encoder.server as encoder_server
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder import wire
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
)
from sglang.srt.disaggregation.encoder.receiver import EmbeddingData
from sglang.srt.disaggregation.encoder.runtime import (
    _DP_RELEASE_AFTER_ENCODE,
    DPDispatcher,
    _retire_abandoned_encode,
    execute_encode_pipeline,
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import (
    EncodeContext,
    EncoderDelivery,
    EncoderMetaRegistry,
    InternalError,
    MMEncoder,
    MMError,
    MooncakeDelivery,
    ReqState,
    SendDestination,
    ZmqDelivery,
    meta_registry,
    rid_to_cond,
    rid_to_receive_count,
    rid_to_receive_endpoint,
)
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.media_wire import MediaDecoder, encode_media
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestEncoderMessagePack(CustomTestCase):
    def test_auxiliary_audio_and_error(self):
        with (
            patch("pickle.dumps", side_effect=AssertionError),
            patch("pickle.loads", side_effect=AssertionError),
        ):
            part = EmbeddingData(
                "r",
                1,
                0,
                torch.tensor([[1, 2, 3]]),
                Modality.VIDEO,
                embedding=torch.ones(6, 4),
                video_audio_embedding=torch.arange(8).reshape(2, 4),
            )
            part._mr_ptr = 123
            part.local_state = object()
            frame = zmq.Frame(part.encode_metadata())
            decoded = EmbeddingData.decode_metadata(frame)
            self.assertIsNone(decoded.embedding)
            self.assertIsNone(decoded._mr_ptr)
            self.assertNotIn("local_state", vars(decoded))
            self.assertEqual(decoded.shape, [6, 4])
            self.assertEqual(decoded.dtype, torch.float32)
            self.assertTrue(
                torch.equal(decoded.video_audio_embedding, part.video_audio_embedding)
            )
            error = EmbeddingData(
                "r", 1, 0, None, Modality.IMAGE, error_msg="missing", error_code=400
            )
            restored = EmbeddingData.decode_metadata(error.encode_metadata())
            self.assertEqual(
                (restored.error_msg, restored.error_code), ("missing", 400)
            )

    def test_reject_bad_metadata(self):
        part = EmbeddingData(
            "r", 1, 0, None, Modality.IMAGE, embedding=torch.ones(6, 4)
        )
        fields = MediaDecoder((Modality,)).decode(part.encode_metadata())
        for change in (
            {"part_idx": 1},
            {"_mr_ptr": 123},
            {"embedding": None},
            {"shape": [-1, 4]},
            {"shape": [True, 4]},
            {"shape": {4, 6}},
            {"num_parts": True},
            {"modality": Modality.IMAGE.value},
            {"error_code": 500},
            {"error_msg": "failed", "error_code": 500},
            {"error_msg": 42, "shape": None, "dtype": None},
            {"grid_dim": "1,2,3"},
            {"original_image_sizes": [(640,)]},
            {"video_timestamps": [["1.5"]]},
            {"video_audio_embedding": [1, 2]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                EmbeddingData.decode_metadata(encode_media({**fields, **change}))
        with self.assertRaises(ValueError):
            EmbeddingData.decode_metadata(encode_media({}))
        with self.assertRaises(msgspec.DecodeError):
            EmbeddingData.decode_metadata(b"not a message")

    def test_encoder_grid_formats(self):
        for grid in ([[2, 3]], np.array([[2, 3]]), torch.tensor([[2, 3]])):
            with self.subTest(grid=type(grid)):
                part = EmbeddingData(
                    "r", 1, 0, grid, Modality.IMAGE, embedding=torch.ones(6, 4)
                )
                decoded = EmbeddingData.decode_metadata(part.encode_metadata())
                torch.testing.assert_close(decoded.grid_dim, torch.tensor([[2, 3]]))

    def test_model_metadata_round_trip(self):
        for modality, extra in (
            (Modality.IMAGE, {"original_image_sizes": [[32, 64]]}),
            (Modality.VIDEO, {"video_timestamps": [[0.25, 0.75], None]}),
            (Modality.VIDEO, {"second_per_grid_ts": torch.tensor([0.5])}),
            (
                Modality.VIDEO,
                {
                    "video_timestamps": [0.25, 0.75],
                    "video_audio_feature_lens": torch.tensor([3]),
                    "video_audio_segment_lens_flat": [1, 2],
                    "video_audio_per_video_num_units": [2],
                    "video_audio_embedding": torch.ones(3, 4),
                },
            ),
        ):
            with self.subTest(fields=tuple(extra)):
                part = EmbeddingData(
                    "r",
                    2,
                    1,
                    torch.tensor([[1, 2, 3]]),
                    modality,
                    embedding=torch.ones(6, 4),
                    **extra,
                )
                restored = EmbeddingData.decode_metadata(part.encode_metadata())
                for key, value in extra.items():
                    torch.testing.assert_close(vars(restored)[key], value)

    def test_profile_dispatch(self):
        sock = Mock()
        wire.sock_send(sock, {"profile_req": ProfileReq(num_steps=2)})
        sock.recv = AsyncMock(return_value=sock.send.call_args.args[0])
        req = asyncio.run(wire.async_sock_recv(sock))["profile_req"]
        self.assertIsInstance(req, ProfileReq)
        self.assertEqual(req.req_type, ProfileReqType.START_PROFILE)
        self.assertEqual(req.num_steps, 2)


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
        return send.await_args.args[1]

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


class TestEncoderCacheIdentity(CustomTestCase):
    def test_direct_embedding_reuses_combined_identity(self):
        """A prefix-cache hit returns the embedding without re-encoding or rebuilding its key."""

        async def run():
            encoder = MMEncoder.__new__(MMEncoder)
            encoder.model_type = "qwen3_vl"
            encoder.cache_namespace = "sha256:" + "12" * 32
            encoder.preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
            encoder.preprocessor.model_type = encoder.model_type
            encoder.mm_cache = MultiModalStaticCache(4096)
            encoder.mm_cache_lock = asyncio.Lock()
            features = torch.arange(32, dtype=torch.float32).reshape(16, 2)
            grids = torch.tensor([[1, 2, 4], [1, 4, 2]])
            expected = torch.arange(8, dtype=torch.float32).reshape(4, 2)
            forward = Mock(return_value=expected)
            ctx = EncodeContext(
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
            with patch.object(
                MultiModalStaticCache,
                "combine_hashes",
                wraps=MultiModalStaticCache.combine_hashes,
            ) as combine:
                for _ in range(2):
                    actual = await encoder._compute_direct_embedding(
                        ctx, keep_on_gpu=False
                    )
                    torch.testing.assert_close(actual, expected)
                self.assertEqual(combine.call_count, 2)
            forward.assert_called_once()
            self.assertEqual(len(encoder.mm_cache), 1)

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

    def test_kimi_vl_prefers_and_normalizes_hw_grid(self):
        mm_inputs = {
            "image_grid_hws": np.array([[40, 60]], dtype=np.int64),
            "image_grid_thw": torch.tensor([[1, 20, 30]]),
            "grid_thws": torch.tensor([[1, 10, 15]]),
        }

        grid = self._make_preprocessor()._get_mm_grid_dim(mm_inputs, Modality.IMAGE)

        self.assertIsInstance(grid, torch.Tensor)
        torch.testing.assert_close(grid, torch.tensor([[40, 60]]))

    def test_kimi_k25_keeps_thw_grid_preference(self):
        mm_inputs = {
            "image_grid_hws": np.array([[40, 60]], dtype=np.int64),
            "grid_thws": np.array([[1, 10, 15]], dtype=np.int64),
        }

        grid = self._make_preprocessor("kimi_k25")._get_mm_grid_dim(
            mm_inputs, Modality.IMAGE
        )

        torch.testing.assert_close(grid, torch.tensor([[1, 10, 15]]))

    def test_kimi_vl_2d_grid_counting_and_slicing(self):
        preprocessor = self._make_preprocessor()
        encoder = self._make_encoder()
        grids = torch.tensor([[40, 60], [20, 40]])
        embedding = torch.arange(800 * 2).reshape(800, 2)

        self.assertEqual(
            preprocessor.get_num_patches(grids[0], Modality.IMAGE),
            2400,
        )
        self.assertEqual(
            preprocessor.get_num_tokens(grids[0], Modality.IMAGE),
            600,
        )

        slices = encoder.slice_embedding(embedding, [600, 200])

        self.assertEqual([item.shape for item in slices], [(600, 2), (200, 2)])
        torch.testing.assert_close(slices[0], embedding[:600])
        torch.testing.assert_close(slices[1], embedding[600:])

    def test_kimi_3d_grid_remains_supported(self):
        preprocessor = self._make_preprocessor()
        grid = torch.tensor([1, 40, 60])

        self.assertEqual(preprocessor.get_num_patches(grid, Modality.IMAGE), 2400)
        self.assertEqual(preprocessor.get_num_tokens(grid, Modality.IMAGE), 600)

    def test_kimi_k25_3d_patch_counting_is_unchanged(self):
        preprocessor = self._make_preprocessor("kimi_k25")
        grid = torch.tensor([2, 12, 16])

        self.assertEqual(preprocessor.get_num_patches(grid, Modality.IMAGE), 384)
        self.assertEqual(preprocessor.get_num_tokens(grid, Modality.IMAGE), 48)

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

        restored = EmbeddingData.decode_metadata(embedding_data.encode_metadata())

        torch.testing.assert_close(restored.grid_dim, torch.tensor([[40, 60]]))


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
                message = payload
                sent.append((socket, message))
                if message.get("_dp_type") == _DP_RELEASE_AFTER_ENCODE:
                    release_sent.set()

            request = {"req_id": "timed-out", "modality": "image"}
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
                message = payload
                if message.get("_dp_type") == _DP_RELEASE_AFTER_ENCODE:
                    release_sent.set()
                else:
                    encode_sent.set()

            with patch(
                "sglang.srt.disaggregation.encoder.runtime.async_sock_send",
                side_effect=send,
            ):
                task = asyncio.create_task(
                    dispatcher.dispatch({"req_id": "cancelled", "modality": "image"})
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


class _FakeCudaEmbedding:
    def __init__(self, shape=(2, 4), dtype=torch.float16, nbytes=16):
        self.shape = shape
        self.dtype = dtype
        self.nbytes = nbytes
        self.is_cuda = True
        self.device = torch.device("cuda", 0)

    def __getitem__(self, _key):
        return self


class _HarnessMMEncoder(MMEncoder):
    def __init__(self, **kwargs):
        self.abandoned_req_ids = set()
        self.__dict__.update(kwargs)


class TestEncoderDelivery(CustomTestCase):
    def test_zmq_delivery_pipeline_ordering_and_cleanup(self):
        self.assertEqual(EncoderDelivery.__abstractmethods__, {"send", "release"})
        self.assertTrue(
            {MooncakeDelivery, ZmqDelivery}.issubset(
                set(EncoderDelivery.__subclasses__())
            )
        )

        async def run():
            events, finish_encode = [], asyncio.Event()
            encoder = _HarnessMMEncoder(transfer_backend="zmq_to_tokenizer")

            async def _encode(**_kw):
                events.append("meta")
                await finish_encode.wait()
                events.append("encoded")
                return 16, 2, 4, None, None

            encoder.encode = AsyncMock(side_effect=_encode)
            encoder.send = AsyncMock(
                side_effect=lambda **_k: events.append("send") or True
            )
            encoder.release_request = AsyncMock(
                side_effect=lambda *a, **k: events.append("release")
            )
            req = dict(
                req_id="req",
                mm_items=["x"],
                modality="image",
                num_parts=1,
                part_idx=0,
                prefill_host="127.0.0.1",
                embedding_port=1234,
            )
            with patch.object(meta_registry, "publish", AsyncMock()) as publish_mock:
                task = asyncio.create_task(execute_encode_pipeline(encoder, None, req))
                await asyncio.sleep(0)
                self.assertEqual(events, ["meta"])
                encoder.send.assert_not_awaited()
                finish_encode.set()
                self.assertIsNone(await task)
            self.assertEqual(events, ["meta", "encoded", "send", "release"])
            publish_mock.assert_awaited_once_with("req", 16, 2, 4)

            rid = "test-zmq-cleanup"
            rid_to_receive_endpoint[rid] = {"127.0.0.1:1"}
            rid_to_receive_count[rid], rid_to_cond[rid] = 1, asyncio.Condition()
            state = ReqState(rid)
            await ZmqDelivery(SimpleNamespace(), cleanup_receive_state=False).release(
                state
            )
            self.assertIn(rid, rid_to_receive_endpoint)
            await ZmqDelivery(SimpleNamespace(), cleanup_receive_state=True).release(
                state
            )
            self.assertNotIn(rid, rid_to_receive_endpoint)
            self.assertNotIn(rid, rid_to_receive_count)
            self.assertNotIn(rid, rid_to_cond)

        asyncio.run(run())

    def test_encode_send_release_lifecycle_and_cuda_sync(self):
        sync_events = []
        sync_encoder = _HarnessMMEncoder(
            rank=0,
            _stage_embedding_batch=lambda _b: sync_events.append("ready"),
        )
        ctx = SimpleNamespace(
            req_id="r",
            modality=Modality.IMAGE,
            items_per_req=[1],
            aux_data={},
            use_global_cache=True,
            preprocess_result=SimpleNamespace(token_counts=[2], grid_thw=[[1, 2, 3]]),
        )
        with patch.object(
            encoder_server.current_platform,
            "synchronize",
            side_effect=lambda: sync_events.append("sync"),
        ):
            sync_encoder._stage_embeddings(
                ctx,
                [{"req_id": "r", "num_parts": 1, "part_idx": 0}],
                _FakeCudaEmbedding(),
                keep_on_gpu=True,
            )
        self.assertEqual(sync_events, ["sync", "ready"])

        async def run():
            encoder = _HarnessMMEncoder(
                rank=0,
                req_states={},
                _embedding_dims={Modality.IMAGE: 8},
                _embedding_dtype=torch.float16,
                _element_size=2,
            )

            def _emb_data(rid, emb):
                return EmbeddingData(rid, 1, 0, None, Modality.IMAGE, embedding=emb)

            with self.assertRaises(InternalError):
                encoder._stage_embedding(_emb_data("missing", torch.ones((1, 1))))

            encoder.req_states["idle"] = ReqState("idle")
            with self.assertRaises(InternalError):
                encoder._stage_embedding(_emb_data("idle", torch.ones((1, 1))))
            encoder.req_states.pop("idle", None)

            state = encoder._acquire_encode_ref("r0")
            with patch.object(meta_registry, "publish", AsyncMock()) as publish_mock:
                await encoder._publish_preprocess_metadata(
                    SimpleNamespace(
                        req_id="r0",
                        modality=Modality.IMAGE,
                        items_per_req=[1],
                        preprocess_result=SimpleNamespace(
                            token_counts=[2], grid_thw=[[1, 2, 3]]
                        ),
                    ),
                    [{"req_id": "r0", "num_parts": 1, "part_idx": 0}],
                )
            publish_mock.assert_awaited_once_with("r0", 32, 2, 8)
            self.assertFalse(state.embedding_ready.is_set())

            send_started, finish_send, received = asyncio.Event(), asyncio.Event(), []

            async def _send(cur, _dest):
                received.append(await encoder._wait_for_embedding(cur))
                send_started.set()
                await finish_send.wait()

            encoder.delivery = SimpleNamespace(
                send=AsyncMock(side_effect=_send), release=AsyncMock()
            )
            send_task = asyncio.create_task(
                encoder.send_to_destination(state, SendDestination("127.0.0.1:1"))
            )
            await asyncio.sleep(0)
            self.assertFalse(send_task.done())

            with patch.object(meta_registry, "discard", AsyncMock()) as discard_mock:
                await encoder.release_request("r0")
                self.assertTrue(state.release_requested)
                encoder.delivery.release.assert_not_awaited()
                emb = torch.ones((2, 8), dtype=torch.float16)
                encoder._stage_embedding(_emb_data("r0", emb))
                release_task = asyncio.create_task(encoder._release_encode_ref(state))
                await send_started.wait()
                await asyncio.sleep(0)
                encoder.delivery.release.assert_not_awaited()
                finish_send.set()
                await asyncio.gather(send_task, release_task)

            self.assertIs(received[0].embedding, emb)
            encoder.delivery.release.assert_awaited_once_with(state)
            discard_mock.assert_awaited_once_with("r0")
            self.assertNotIn("r0", encoder.req_states)

        asyncio.run(run())


class TestEncoderSingleTierAndCacheOnly(CustomTestCase):
    def test_validate_encode_request_allows_stateless_cache_only_without_parts(self):
        self.assertIsNone(
            validate_encode_request(
                {
                    "req_id": "r_cache_only",
                    "modality": "image",
                    "mm_items": ["img://0"],
                    "cache_only": True,
                }
            )
        )
        self.assertIsNotNone(
            validate_encode_request(
                {
                    "req_id": "r_push",
                    "modality": "image",
                    "mm_items": ["img://0"],
                }
            )
        )
        self.assertIsNotNone(
            validate_encode_request(
                {
                    "req_id": "r_bad_parts",
                    "modality": "image",
                    "mm_items": ["img://0"],
                    "cache_only": True,
                    "num_parts": 0,
                    "part_idx": 0,
                }
            )
        )

    def test_dp_dispatcher_drops_cache_only_mapping_and_http_skips_admission(self):
        from sglang.srt.disaggregation.encoder import http_server

        async def run():
            dispatcher = DPDispatcher(
                dp_size=1,
                dispatch_sockets=[object()],
                release_sockets=[object()],
                result_socket=object(),
                worker_processes=[],
            )
            fut_co = asyncio.get_running_loop().create_future()
            fut_st = asyncio.get_running_loop().create_future()
            dispatcher.pending_futures[0]["co"] = fut_co
            dispatcher.pending_futures[0]["st"] = fut_st
            dispatcher.req_id_to_rank["co"] = 0
            dispatcher.req_id_to_rank["st"] = 0
            recv = AsyncMock(
                side_effect=[
                    {
                        "req_id": "co",
                        "_dp_type": "encode",
                        "content": {"req_id": "co", "cache_only": True},
                    },
                    {
                        "req_id": "st",
                        "_dp_type": "encode",
                        "content": {"req_id": "st", "embedding_size": 16},
                    },
                    asyncio.CancelledError(),
                ]
            )
            with patch.object(encoder_runtime, "async_sock_recv", recv):
                listener = asyncio.create_task(dispatcher._result_listener())
                await asyncio.wait_for(
                    asyncio.gather(fut_co, fut_st),
                    timeout=1.0,
                )
                listener.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await listener

            self.assertNotIn("co", dispatcher.req_id_to_rank)
            self.assertNotIn("co", dispatcher._pending_send_at)
            self.assertEqual(dispatcher.req_id_to_rank.get("st"), 0)
            self.assertIn("st", dispatcher._pending_send_at)

            # Non-DP HTTP /encode bypasses admit_request for cache_only=True.
            admit_mock = AsyncMock()
            fake_enc = SimpleNamespace(
                admit_request=admit_mock,
                transfer_backend="mooncake",
                encode_cache_only_pipelined=AsyncMock(
                    return_value=(32, 1, 16, None, None)
                ),
            )
            with (
                patch.object(http_server, "dp_dispatcher", None),
                patch.object(http_server, "encoder", fake_enc),
                patch.object(http_server, "encoder_scheduler", None),
                patch.object(http_server, "send_sockets", None),
            ):
                resp = await http_server.handle_encode_request(
                    {
                        "req_id": "co_http",
                        "modality": "image",
                        "mm_items": ["img://0"],
                        "cache_only": True,
                    }
                )
            self.assertEqual(resp.status_code, 200)
            admit_mock.assert_not_awaited()

        asyncio.run(run())

    def test_init_global_cache_selects_single_tier_staging_ring_and_mounts_vram(self):
        from sglang.srt.disaggregation.encoder.gpu_staging_ring import (
            EncoderGpuStagingRing,
        )
        from sglang.srt.mem_cache.embedding_store import EmbeddingStoreFactory

        mounted = []
        fake_store = SimpleNamespace(
            register_buffer=lambda _t: None,
            unregister_buffer=lambda _t: None,
            close=lambda: None,
            mount_gpu_segment=lambda device=None: mounted.append(device) or 0,
        )
        enc = _HarnessMMEncoder(
            rank=0,
            tp_size=1,
            use_mooncake=True,
            identity_processor=object(),
            _identity_processor_checked=True,
            _embedding_dims={Modality.IMAGE: 16},
            _embedding_dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )

        created_kwargs = []
        with (
            patch.dict("os.environ", {"SGLANG_EPD_PULL_CACHE": "1"}, clear=False),
            patch.object(
                encoder_server,
                "get_mm",
                return_value=SimpleNamespace(
                    enable_mm_global_cache=True,
                    mm_global_cache_backend="mooncake",
                ),
            ),
            patch.object(
                encoder_server,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_ib_device="mlx5_0"),
            ),
            patch.object(
                EmbeddingStoreFactory,
                "create_backend",
                side_effect=lambda name, **kw: (
                    created_kwargs.append((name, kw)) or fake_store
                ),
            ),
        ):
            enc._init_global_cache()
        try:
            self.assertTrue(enc.use_pull_cache)
            self.assertIs(enc.embedding_store, fake_store)
            self.assertIsInstance(enc.staging_ring, EncoderGpuStagingRing)
            self.assertIsNone(enc.mm_global_cache)
            self.assertEqual(created_kwargs, [("mooncake", {"device_name": "mlx5_0"})])
            self.assertEqual(mounted, [torch.device("cpu")])
        finally:
            enc.close()


if __name__ == "__main__":
    unittest.main()
