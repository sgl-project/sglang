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
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import (
    EncodeContext,
    EncoderMetaRegistry,
    MMEncoder,
    MMError,
    meta_registry,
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


class TestQwenCpuVideoLimit(CustomTestCase):
    def test_qwen_cpu_video_limit_is_global_across_different_io_pools(self):
        """A queued narrow job leaves one shared CPU slot available to wide work."""
        from sglang.srt.multimodal.processors import qwen_vl

        async def run(single_io_executor, wide_io_executor):
            loop = asyncio.get_running_loop()
            started = asyncio.Queue()
            release = threading.Event()

            def decode(reader, **kwargs):
                loop.call_soon_threadsafe(started.put_nowait, reader.name)
                if not release.wait(timeout=5):
                    raise TimeoutError("timed out waiting to release fake decoder")
                return reader.name

            narrow = [
                SimpleNamespace(name=f"narrow-{i}", decodes_on_cuda=False)
                for i in range(2)
            ]
            wide = [
                SimpleNamespace(name=f"wide-{i}", decodes_on_cuda=False)
                for i in range(2)
            ]
            with (
                patch.object(qwen_vl, "VideoDecoderWrapper", SimpleNamespace),
                patch.object(qwen_vl, "preprocess_video_sync", decode),
            ):
                narrow_batch = asyncio.create_task(
                    qwen_vl.preprocess_video(
                        narrow, single_io_executor, video_config={}
                    )
                )
                wide_batch = None
                try:
                    self.assertEqual(
                        await asyncio.wait_for(started.get(), timeout=3), "narrow-0"
                    )
                    await asyncio.sleep(0)
                    wide_batch = asyncio.create_task(
                        qwen_vl.preprocess_video(
                            wide, wide_io_executor, video_config={}
                        )
                    )
                    self.assertEqual(
                        await asyncio.wait_for(started.get(), timeout=3), "wide-0"
                    )
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(started.get(), timeout=0.1)
                finally:
                    release.set()
                    if wide_batch is None:
                        await narrow_batch
                    else:
                        narrow_result, wide_result = await asyncio.gather(
                            narrow_batch, wide_batch
                        )
            self.assertEqual(narrow_result, ["narrow-0", "narrow-1"])
            self.assertEqual(wide_result, ["wide-0", "wide-1"])

        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as single_io_executor,
            concurrent.futures.ThreadPoolExecutor(max_workers=6) as wide_io_executor,
        ):
            asyncio.run(run(single_io_executor, wide_io_executor))

    def test_qwen_cpu_video_limit_respects_single_io_worker(self):
        """Concurrent batches cannot outnumber a one-worker I/O pool."""
        from sglang.srt.multimodal.processors import qwen_vl

        async def run(io_executor):
            loop = asyncio.get_running_loop()
            started = asyncio.Queue()
            release = threading.Event()

            def decode(reader, **kwargs):
                loop.call_soon_threadsafe(started.put_nowait, reader.index)
                if not release.wait(timeout=5):
                    raise TimeoutError("timed out waiting to release fake decoder")
                return reader.index

            readers = [
                SimpleNamespace(index=i, decodes_on_cuda=False) for i in range(2)
            ]
            with (
                patch.object(qwen_vl, "VideoDecoderWrapper", SimpleNamespace),
                patch.object(qwen_vl, "preprocess_video_sync", decode),
            ):
                batches = asyncio.gather(
                    qwen_vl.preprocess_video(readers[:1], io_executor, video_config={}),
                    qwen_vl.preprocess_video(readers[1:], io_executor, video_config={}),
                )
                try:
                    self.assertIn(
                        await asyncio.wait_for(started.get(), timeout=3), (0, 1)
                    )
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(started.get(), timeout=0.1)
                finally:
                    release.set()
                    results = await batches
            self.assertEqual(results, [[0], [1]])

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as io_executor:
            asyncio.run(run(io_executor))

    def test_qwen_cpu_video_limit_is_shared_across_requests(self):
        """Two batches share two CPU workers even if the I/O pool is wider."""
        from sglang.srt.multimodal.processors import qwen_vl

        async def run(io_executor):
            loop = asyncio.get_running_loop()
            started = asyncio.Queue()
            release = threading.Event()

            def decode(reader, **kwargs):
                loop.call_soon_threadsafe(started.put_nowait, reader.index)
                if not release.wait(timeout=5):
                    raise TimeoutError("timed out waiting to release fake decoder")
                return reader.index

            readers = [
                SimpleNamespace(index=i, decodes_on_cuda=False) for i in range(6)
            ]
            with (
                patch.object(qwen_vl, "VideoDecoderWrapper", SimpleNamespace),
                patch.object(qwen_vl, "preprocess_video_sync", decode),
            ):
                batches = asyncio.gather(
                    qwen_vl.preprocess_video(readers[:3], io_executor, video_config={}),
                    qwen_vl.preprocess_video(readers[3:], io_executor, video_config={}),
                )
                try:
                    for _ in range(2):
                        await asyncio.wait_for(started.get(), timeout=3)
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(started.get(), timeout=0.1)
                finally:
                    release.set()
                    results = await batches
            self.assertEqual(results, [[0, 1, 2], [3, 4, 5]])

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as io_executor:
            asyncio.run(run(io_executor))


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


class TestEncoderAsyncPipeline(CustomTestCase):
    @staticmethod
    def _make_encoder(
        *,
        transfer_backend: str = "zmq_to_scheduler",
        preprocess_fn=None,
        forward_fn=None,
        device: str = "cpu",
        gpu_id: int = 0,
    ) -> MMEncoder:
        encoder = MMEncoder.__new__(MMEncoder)
        encoder.rank = 0
        encoder.model_type = "qwen3_vl"
        encoder.device = device
        encoder.gpu_id = gpu_id
        encoder.transfer_backend = transfer_backend
        encoder.use_mooncake = transfer_backend == "mooncake"
        encoder.mm_global_cache_enabled = False
        encoder.mm_global_cache = None
        encoder.cache_namespace = "sha256:" + "ab" * 32
        encoder._embedding_dtype = torch.float32
        encoder._element_size = 4
        encoder._embedding_dims = {
            Modality.IMAGE: 2,
            Modality.VIDEO: 2,
            Modality.AUDIO: 2,
        }
        encoder.req_states = {}
        encoder.abandoned_req_ids = set()
        encoder.encode_dispatch_lock = asyncio.Lock()
        encoder.mm_cache = MultiModalStaticCache(4096)
        encoder.mm_cache_lock = asyncio.Lock()
        encoder.background_tasks = set()
        encoder.profiler = encoder_server.EncoderProfiler(0)
        encoder._gpu_executor = None
        encoder._closed = False
        encoder.delivery = (
            encoder_server.MooncakeDelivery(encoder)
            if transfer_backend == "mooncake"
            else encoder_server.ZmqDelivery(
                encoder,
                cleanup_receive_state=(transfer_backend == "zmq_to_scheduler"),
            )
        )
        encoder._send = AsyncMock()
        encoder.send_timeout = 1.0
        encoder.engine = SimpleNamespace(register=Mock(), deregister=Mock())

        preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        preprocessor.model_type = "qwen3_vl"
        preprocessor.use_image_processor_gpu = False
        preprocessor.vision_config = {}
        preprocessor._mm_process_config = {}

        async def _default_preprocess(requests, modality):
            feats, grids, token_counts = [], [], []
            for req in requests:
                marker = float(req.get("marker", 1.0))
                ntok = int(req.get("ntok", 2))
                feats.append(torch.full((ntok * 4, 2), marker, dtype=torch.float32))
                grids.append([1, 2, ntok * 2])
                token_counts.append(ntok)
            grid_t = torch.tensor(grids)
            return (
                EncoderPreprocessResult(
                    mm_inputs={
                        "pixel_values": torch.cat(feats, dim=0),
                        "image_grid_thw": grid_t,
                    },
                    grid_thw=grid_t,
                    token_counts=token_counts,
                ),
                [1] * len(requests),
            )

        preprocessor.process_batch_mm_items = preprocess_fn or _default_preprocess
        encoder.preprocessor = preprocessor

        def _default_forward(mm_items):
            # Preserve per-item marker values so slice-offset regressions fail loudly.
            pv = mm_items[0].feature
            rows = []
            offset = 0
            grid_t = (
                mm_items[0].video_grid_thw
                if mm_items[0].modality == Modality.VIDEO
                else mm_items[0].image_grid_thw
            )
            for t, h, w in grid_t.tolist():
                ntok = (t * h * w) // 4
                val = pv[offset, 0].item()
                rows.append(torch.full((ntok, 2), val, dtype=torch.float32))
                offset += t * h * w
            return torch.cat(rows, dim=0)

        fn = forward_fn or _default_forward
        encoder.model = SimpleNamespace(get_image_feature=fn)
        return encoder

    @staticmethod
    def _make_request(req_id: str, *, marker: float = 1.0, ntok: int = 2) -> dict:
        return {
            "req_id": req_id,
            "modality": "image",
            "mm_items": [f"item-{req_id}"],
            "num_parts": 1,
            "part_idx": 0,
            "marker": marker,
            "ntok": ntok,
        }

    @staticmethod
    def _tp_patch(tp_size: int = 1):
        tp_group = SimpleNamespace(world_size=tp_size)
        return patch.object(
            encoder_server,
            "get_parallel",
            return_value=SimpleNamespace(tp_size=tp_size, tp_group=tp_group),
        )

    def test_pipeline_overlap_bounded_coalescing_and_slice_identity(self):
        async def run():
            loop = asyncio.get_running_loop()
            gpu_started = asyncio.Event()
            release_gpu = threading.Event()
            prep_r2_done = asyncio.Event()
            batch_sizes = []
            gpu_threads = []

            encoder = self._make_encoder()
            orig_prep = encoder.preprocessor.process_batch_mm_items
            orig_fwd = encoder.model.get_image_feature

            async def tracked_prep(requests, modality):
                batch_sizes.append(len(requests))
                res = await orig_prep(requests, modality)
                if any(r["req_id"] == "r2" for r in requests):
                    prep_r2_done.set()
                return res

            def tracked_fwd(mm_items):
                gpu_threads.append(threading.current_thread().name)
                if len(gpu_threads) == 1:
                    loop.call_soon_threadsafe(gpu_started.set)
                    if not release_gpu.wait(timeout=5):
                        raise TimeoutError("GPU stage not released")
                return orig_fwd(mm_items)

            encoder.preprocessor.process_batch_mm_items = tracked_prep
            encoder.model.get_image_feature = tracked_fwd

            sched = encoder_runtime.EncoderScheduler(
                encoder=encoder, send_sockets=[], max_batch_size=4
            )
            with (
                self._tp_patch(1),
                patch.object(
                    encoder_server,
                    "get_mm",
                    return_value=SimpleNamespace(enable_prefix_mm_cache=False),
                ),
            ):
                sched.start()
                try:
                    t1 = asyncio.create_task(
                        sched.submit(self._make_request("r1", marker=1.0, ntok=2))
                    )
                    await asyncio.wait_for(gpu_started.wait(), timeout=5)

                    # r2 overlaps CPU Stage 1 while r1 runs in GPU Stage 2.
                    t2 = asyncio.create_task(
                        sched.submit(self._make_request("r2", marker=2.0, ntok=3))
                    )
                    await asyncio.wait_for(prep_r2_done.wait(), timeout=5)

                    # Arrivals during back-pressure stay in pending_queue and coalesce
                    # into one fused batch instead of fragmenting into [1, 2].
                    t3 = asyncio.create_task(
                        sched.submit(self._make_request("r3", marker=3.0, ntok=1))
                    )
                    await asyncio.sleep(0.02)
                    t4 = asyncio.create_task(
                        sched.submit(self._make_request("r4", marker=4.0, ntok=3))
                    )
                    t5 = asyncio.create_task(
                        sched.submit(self._make_request("r5", marker=5.0, ntok=2))
                    )
                    await asyncio.sleep(0.02)
                    self.assertEqual(batch_sizes, [1, 1])

                    release_gpu.set()
                    await asyncio.wait_for(
                        asyncio.gather(t1, t2, t3, t4, t5), timeout=5
                    )
                    self.assertEqual(batch_sizes, [1, 1, 3])
                    self.assertTrue(
                        all(name.startswith("mm-encoder-gpu-0") for name in gpu_threads)
                    )
                    # Verify per-request sliced values and shapes match distinct inputs.
                    for rid, marker, ntok in (
                        ("r3", 3.0, 1),
                        ("r4", 4.0, 3),
                        ("r5", 5.0, 2),
                    ):
                        emb = encoder.req_states[rid].embedding_data.embedding
                        self.assertEqual(list(emb.shape), [ntok, 2])
                        self.assertTrue(torch.equal(emb, torch.full((ntok, 2), marker)))
                finally:
                    release_gpu.set()
                    await sched.stop()
                    for rid in ("r1", "r2", "r3", "r4", "r5"):
                        await encoder.release_request(rid)
                    encoder.close()
                self.assertIsNone(encoder._gpu_executor)
                with self.assertRaisesRegex(RuntimeError, "MMEncoder is closed"):
                    await encoder._run_on_gpu_thread(lambda: None, use_gpu_thread=True)

        asyncio.run(run())

    def test_pipeline_gating_and_profiler_main_thread_fallback(self):
        prep = EncoderPreprocessor.__new__(EncoderPreprocessor)
        prep.model_type = "minimax_m3_vl"
        prep.device = "cuda"
        prep.use_image_processor_gpu = False
        prep._build_vision_config({"vision_config": {"image": {"device": "cpu:0"}}})
        self.assertTrue(prep.supports_async_cpu_pipeline())
        prep._build_vision_config({"vision_config": {"image": {"device": "cuda"}}})
        self.assertFalse(prep.supports_async_cpu_pipeline())

        encoder = self._make_encoder()
        with self._tp_patch(1):
            self.assertTrue(
                encoder_runtime.EncoderScheduler(encoder, [], 2)._use_async_pipeline()
            )
            self.assertFalse(
                encoder_runtime.EncoderScheduler(
                    encoder, [object()], 2
                )._use_async_pipeline()
            )
            encoder.use_mooncake = True
            self.assertTrue(encoder.supports_async_cpu_pipeline())
            encoder.mm_global_cache_enabled = True
            self.assertTrue(encoder.supports_async_cpu_pipeline())
            encoder.use_mooncake = False
            encoder.mm_global_cache_enabled = False
        with self._tp_patch(2):
            self.assertFalse(encoder.supports_async_cpu_pipeline())

        async def run_profiler_check():
            main_tid = threading.get_ident()
            seen_tids = []
            # Active profiler keeps GPU forward on the main event-loop thread.
            encoder.profiler.profiler = object()
            await encoder._run_on_gpu_thread(
                lambda: seen_tids.append(threading.get_ident()), use_gpu_thread=True
            )
            self.assertEqual(seen_tids, [main_tid])
            encoder.profiler.profiler = None
            await encoder._run_on_gpu_thread(
                lambda: seen_tids.append(threading.get_ident()), use_gpu_thread=True
            )
            self.assertNotEqual(seen_tids[1], main_tid)
            encoder.close()

        asyncio.run(run_profiler_check())

    def test_stop_drain_and_bad_request_retry_preserves_zmq_urls(self):
        async def run():
            loop = asyncio.get_running_loop()
            gpu_entered = asyncio.Event()
            release_gpu = threading.Event()
            prep_r2_done = asyncio.Event()

            encoder = self._make_encoder(transfer_backend="zmq_to_scheduler")
            orig_prep = encoder.preprocessor.process_batch_mm_items
            orig_fwd = encoder.model.get_image_feature

            async def tracked_prep(requests, modality):
                if any(r["req_id"] == "bad" for r in requests):
                    raise ValueError("corrupt image")
                res = await orig_prep(requests, modality)
                if any(r["req_id"] == "r2" for r in requests):
                    prep_r2_done.set()
                return res

            def blocking_fwd(mm_items):
                if not gpu_entered.is_set():
                    loop.call_soon_threadsafe(gpu_entered.set)
                    if not release_gpu.wait(timeout=5):
                        raise TimeoutError("GPU stage not released")
                return orig_fwd(mm_items)

            encoder.preprocessor.process_batch_mm_items = tracked_prep
            encoder.model.get_image_feature = blocking_fwd

            sched = encoder_runtime.EncoderScheduler(
                encoder=encoder,
                send_sockets=[],
                max_batch_size=2,
                coalesce_same_turn=True,
            )
            with (
                self._tp_patch(1),
                patch.object(
                    encoder_server,
                    "get_mm",
                    return_value=SimpleNamespace(enable_prefix_mm_cache=False),
                ),
            ):
                sched.start()
                try:
                    # 1) sched.stop() holds encode_dispatch_lock until Stage 2 drains and clears r1/r2.
                    t1 = asyncio.create_task(sched.submit(self._make_request("r1")))
                    await asyncio.wait_for(gpu_entered.wait(), timeout=5)
                    t2 = asyncio.create_task(sched.submit(self._make_request("r2")))
                    await asyncio.wait_for(prep_r2_done.wait(), timeout=5)

                    stop_task = asyncio.create_task(sched.stop())
                    await asyncio.sleep(0.03)
                    self.assertFalse(stop_task.done())
                    self.assertTrue(encoder.encode_dispatch_lock.locked())
                    release_gpu.set()
                    await asyncio.wait_for(stop_task, timeout=5)
                    self.assertFalse(encoder.encode_dispatch_lock.locked())
                    self.assertEqual(encoder.req_states, {})
                    for t in (t1, t2):
                        with self.assertRaises(RuntimeError):
                            await t

                    # 2) Failed 400 batch retries individually, keeps registered ZMQ
                    # host:port, and blocks external duplicate req_ids during retry.
                    bad_retry_entered = asyncio.Event()
                    release_bad_retry = asyncio.Event()
                    orig_tracked_prep = encoder.preprocessor.process_batch_mm_items

                    async def retry_gating_prep(requests, modality):
                        if len(requests) == 1 and requests[0]["req_id"] == "bad":
                            bad_retry_entered.set()
                            await asyncio.wait_for(release_bad_retry.wait(), timeout=5)
                        return await orig_tracked_prep(requests, modality)

                    encoder.preprocessor.process_batch_mm_items = retry_gating_prep
                    sched.start()
                    t_bad = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(
                            encoder, sched, self._make_request("bad")
                        )
                    )
                    t_good = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(
                            encoder, sched, self._make_request("z-good", marker=7.0)
                        )
                    )
                    await encoder.register_embedding_destinations(
                        "z-good", 1, ["127.0.0.1:9999"]
                    )
                    await asyncio.wait_for(bad_retry_entered.wait(), timeout=5)
                    # External duplicate arriving while [bad, z-good] retries must be
                    # rejected instead of hijacking z-good's ReqState or ZMQ destination.
                    with self.assertRaises(encoder_server.DuplicateReqIdError):
                        await asyncio.wait_for(
                            encoder_runtime.execute_encode_pipeline(
                                encoder,
                                sched,
                                self._make_request("z-good", marker=99.0),
                            ),
                            timeout=5,
                        )
                    release_bad_retry.set()
                    await asyncio.wait_for(t_good, timeout=5)
                    with self.assertRaises(MMError) as bad_ctx:
                        await asyncio.wait_for(t_bad, timeout=5)
                    self.assertEqual(bad_ctx.exception.code, 400)
                    sent_urls = [
                        c.kwargs.get("url") for c in encoder._send.await_args_list
                    ]
                    self.assertIn("127.0.0.1:9999", sent_urls)
                    sent_emb = encoder._send.await_args_list[0].args[0]
                    self.assertTrue(torch.equal(sent_emb, torch.full((2, 2), 7.0)))
                    self.assertNotIn("z-good", encoder.req_states)
                    self.assertEqual(sched._inflight_req_ids, set())

                    # 3) Cancellation landing after _release_encode_ref still drains req_states.
                    encoder.preprocessor.process_batch_mm_items = orig_tracked_prep
                    orig_exec = encoder.execute_prepared_batch_encode
                    late_cancel_item = await sched._prepare_group(
                        [
                            encoder_runtime.PendingRequest(
                                self._make_request("late-cancel"), loop
                            )
                        ],
                        Modality.IMAGE,
                    )

                    async def finish_then_cancel(prepared, **kwargs):
                        res = await orig_exec(prepared, **kwargs)
                        exec_task.cancel()
                        return res

                    with patch.object(
                        encoder,
                        "execute_prepared_batch_encode",
                        side_effect=finish_then_cancel,
                    ):
                        exec_task = asyncio.create_task(
                            sched._execute_work_item(late_cancel_item)
                        )
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(exec_task, timeout=5)
                    self.assertNotIn("late-cancel", encoder.req_states)
                    self.assertEqual(sched._inflight_req_ids, set())
                finally:
                    release_gpu.set()
                    await sched.stop()
                    for rid in ("r1", "r2", "z-good", "bad", "late-cancel"):
                        await encoder.release_request(rid)
                    encoder.close()

        asyncio.run(run())

    def test_dp_video_serialization_duplicate_isolation_and_tp_cancel_parity(self):
        async def run():
            loop = asyncio.get_running_loop()
            gpu_entered = asyncio.Event()
            release_gpu = threading.Event()
            in_forward = 0
            overlap_detected = False

            encoder = self._make_encoder(transfer_backend="zmq_to_tokenizer")
            orig_fwd = encoder.model.get_image_feature

            def guarded_fwd(mm_items):
                nonlocal in_forward, overlap_detected
                in_forward += 1
                if in_forward > 1:
                    overlap_detected = True
                try:
                    if not gpu_entered.is_set():
                        loop.call_soon_threadsafe(gpu_entered.set)
                        if not release_gpu.wait(timeout=5):
                            raise TimeoutError("GPU stage not released")
                    return orig_fwd(mm_items)
                finally:
                    in_forward -= 1

            encoder.model.get_image_feature = guarded_fwd
            encoder.model.get_video_feature = guarded_fwd
            orig_prep = encoder.preprocessor.process_batch_mm_items

            async def multi_prep(requests, modality):
                res, counts = await orig_prep(requests, modality)
                if modality == Modality.VIDEO:
                    res.mm_inputs["pixel_values_videos"] = res.mm_inputs.pop(
                        "pixel_values"
                    )
                    res.mm_inputs["video_grid_thw"] = res.mm_inputs.pop(
                        "image_grid_thw"
                    )
                return res, counts

            encoder.preprocessor.process_batch_mm_items = multi_prep
            sched = encoder_runtime.EncoderScheduler(
                encoder=encoder, send_sockets=[], max_batch_size=2
            )
            with (
                self._tp_patch(1),
                patch.object(
                    encoder_server,
                    "get_mm",
                    return_value=SimpleNamespace(enable_prefix_mm_cache=False),
                ),
            ):
                sched.start()
                try:
                    img_req = {
                        **self._make_request("live-1", marker=4.0),
                        "prefill_host": "127.0.0.1",
                        "embedding_port": 9999,
                    }
                    vid_req = {
                        **self._make_request("vid-1", marker=6.0),
                        "modality": "video",
                        "prefill_host": "127.0.0.1",
                        "embedding_port": 9999,
                    }
                    t_img = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(encoder, sched, img_req)
                    )
                    await asyncio.wait_for(gpu_entered.wait(), timeout=5)
                    # 1) DP video bypass (send_sockets=None) must serialize behind GPU thread.
                    t_vid = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(encoder, sched, vid_req)
                    )
                    # 2) Duplicate active req_id fails without releasing the live owner.
                    dup_req = {**img_req, "marker": 9.0}
                    with self.assertRaises(encoder_server.DuplicateReqIdError):
                        await asyncio.wait_for(
                            encoder_runtime.execute_encode_pipeline(
                                encoder, sched, dup_req
                            ),
                            timeout=5,
                        )
                    self.assertFalse(encoder.req_states["live-1"].release_requested)

                    release_gpu.set()
                    await asyncio.wait_for(asyncio.gather(t_img, t_vid), timeout=5)
                    self.assertFalse(overlap_detected)
                finally:
                    release_gpu.set()
                    await sched.stop()
                    for rid in ("live-1", "vid-1"):
                        await encoder.release_request(rid)
                    encoder.close()

            # 3) TP>1 serial batch_encode must NOT skip forward when rank-0 is released.
            tp_fwd_calls = 0
            tp_enc = self._make_encoder(transfer_backend="zmq_to_tokenizer")
            orig_tp_fwd = tp_enc.model.get_image_feature

            def count_tp_fwd(mm_items):
                nonlocal tp_fwd_calls
                tp_fwd_calls += 1
                return orig_tp_fwd(mm_items)

            tp_enc.model.get_image_feature = count_tp_fwd
            with (
                self._tp_patch(2),
                patch.object(
                    encoder_server,
                    "get_mm",
                    return_value=SimpleNamespace(enable_prefix_mm_cache=False),
                ),
                patch.object(
                    tp_enc,
                    "_sync_tp_prepare_status",
                    side_effect=lambda *_a, **_kw: (
                        [torch.tensor([0, 0, 1, 1], dtype=torch.int64)] * 2
                    ),
                ),
            ):
                prep = await tp_enc.prepare_batch_encode(
                    [self._make_request("tp-1")], Modality.IMAGE
                )
                await tp_enc.release_request("tp-1")
                await tp_enc.execute_prepared_batch_encode(prep, use_gpu_thread=False)
                self.assertEqual(tp_fwd_calls, 1)
                tp_enc.close()

        asyncio.run(run())

    def test_mooncake_defers_metadata_until_stage2_and_cleans_shared_mr(self):
        async def run():
            loop = asyncio.get_running_loop()
            gpu_entered = asyncio.Event()
            release_gpu = threading.Event()
            seen_sync_threads = []

            encoder = self._make_encoder(
                transfer_backend="mooncake", device="cuda", gpu_id=1
            )
            orig_fwd = encoder.model.get_image_feature

            def blocking_fwd(mm_items):
                if not gpu_entered.is_set():
                    loop.call_soon_threadsafe(gpu_entered.set)
                    if not release_gpu.wait(timeout=5):
                        raise TimeoutError("GPU stage not released")
                return orig_fwd(mm_items)

            encoder.model.get_image_feature = blocking_fwd
            sched = encoder_runtime.EncoderScheduler(
                encoder=encoder,
                send_sockets=[],
                max_batch_size=2,
                coalesce_same_turn=True,
            )
            with (
                self._tp_patch(1),
                patch.object(
                    encoder_server,
                    "get_mm",
                    return_value=SimpleNamespace(enable_prefix_mm_cache=False),
                ),
                patch.object(encoder_server, "is_epd_accelerator", return_value=True),
                patch.object(
                    encoder_server.current_platform, "set_device"
                ) as mock_set_device,
                patch.object(
                    encoder_server.current_platform,
                    "synchronize",
                    side_effect=lambda: seen_sync_threads.append(
                        threading.current_thread().name
                    ),
                ),
            ):
                sched.start()
                try:
                    t1 = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(
                            encoder,
                            sched,
                            self._make_request("m1", marker=3.0, ntok=2),
                        )
                    )
                    t2 = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(
                            encoder,
                            sched,
                            self._make_request("m2", marker=5.0, ntok=3),
                        )
                    )
                    await asyncio.wait_for(gpu_entered.wait(), timeout=5)
                    # Metadata stays unpublished while GPU forward is in flight so /send
                    # never enters embedding_ready.wait() across Stage 2.
                    self.assertNotIn("m1", meta_registry._rid_to_meta)
                    self.assertNotIn("m2", meta_registry._rid_to_meta)

                    release_gpu.set()
                    out1, out2 = await asyncio.wait_for(
                        asyncio.gather(t1, t2), timeout=5
                    )
                    self.assertEqual(out1["embedding_len"], 2)
                    self.assertEqual(out2["embedding_len"], 3)
                    self.assertIn("m1", meta_registry._rid_to_meta)
                    self.assertIn("m2", meta_registry._rid_to_meta)
                    mock_set_device.assert_any_call(torch.device("cuda", 1))
                    self.assertEqual(encoder.engine.register.call_count, 2)
                    self.assertTrue(
                        any(t.startswith("mm-encoder-gpu-0") for t in seen_sync_threads)
                    )
                    self.assertTrue(
                        torch.equal(
                            encoder.req_states["m1"].embedding_data.embedding,
                            torch.full((2, 2), 3.0),
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            encoder.req_states["m2"].embedding_data.embedding,
                            torch.full((3, 2), 5.0),
                        )
                    )
                    # Stale error metadata from an earlier failed attempt is cleared
                    # before Stage 2 so pull-first waiters wait for fresh metadata and
                    # queued sweeps from the prior timestamp do not abort the retry.
                    await meta_registry.publish("m-retry", 0, 0, 0, error="old boom")
                    old_ts = meta_registry._pending_at["m-retry"]
                    gpu_entered.clear()
                    release_gpu.clear()
                    t_retry = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(
                            encoder,
                            sched,
                            self._make_request("m-retry", marker=8.0, ntok=2),
                        )
                    )
                    await asyncio.wait_for(gpu_entered.wait(), timeout=5)
                    self.assertNotIn("m-retry", meta_registry._rid_to_meta)
                    self.assertNotIn("m-retry", meta_registry._pending_at)
                    await meta_registry._release_stale("m-retry", expected_ts=old_ts)
                    self.assertIn("m-retry", encoder.req_states)
                    self.assertFalse(encoder.req_states["m-retry"].release_requested)
                    wait_retry = asyncio.create_task(meta_registry.wait("m-retry"))
                    await asyncio.sleep(0.02)
                    self.assertFalse(wait_retry.done())
                    release_gpu.set()
                    await asyncio.wait_for(t_retry, timeout=5)
                    retry_meta = await asyncio.wait_for(wait_retry, timeout=5)
                    self.assertEqual(retry_meta["embedding_len"], 2)
                    await meta_registry._release_stale("m-retry", expected_ts=old_ts)
                    self.assertIn("m-retry", encoder.req_states)

                    # Cancelling /encode during Stage 2 publishes a terminal error so
                    # waiting /scheduler_receive_meta_data callers fail fast.
                    gpu_entered.clear()
                    release_gpu.clear()
                    wait_cancel = asyncio.create_task(meta_registry.wait("m-cancel"))
                    t_cancel = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(
                            encoder,
                            sched,
                            self._make_request("m-cancel", marker=6.0, ntok=2),
                        )
                    )
                    await asyncio.wait_for(gpu_entered.wait(), timeout=5)
                    t_cancel.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(t_cancel, timeout=5)
                    cancel_meta = await asyncio.wait_for(wait_cancel, timeout=5)
                    self.assertIn("error", cancel_meta)
                    release_gpu.set()
                    await asyncio.wait_for(sched.stop(), timeout=5)
                    self.assertNotIn("m-cancel", encoder.req_states)
                finally:
                    release_gpu.set()
                    await sched.stop()
                    for rid in ("m1", "m2", "m-retry", "m-cancel"):
                        await encoder.release_request(rid)
                        await meta_registry.discard(rid)
                    self.assertEqual(
                        encoder.engine.register.call_count,
                        encoder.engine.deregister.call_count,
                    )
                    self.assertGreaterEqual(encoder.engine.register.call_count, 3)
                    encoder.close()

        asyncio.run(run())

    def test_global_cache_d2h_handles_drain_on_error_and_cancel(self):
        async def run():
            encoder = self._make_encoder(transfer_backend="mooncake")
            encoder.mm_global_cache_enabled = True
            wait_calls, insert_calls = [], []
            encoder.mm_global_cache = SimpleNamespace(
                batch_is_exist=AsyncMock(return_value=[False]),
                store_to_pool_async=Mock(return_value=["handle-1"]),
                wait_store_to_pool=lambda handles: wait_calls.append(list(handles)),
                insert_batch=lambda hashes, mod: insert_calls.append(
                    (list(hashes), mod)
                ),
            )
            features = torch.ones((8, 2), dtype=torch.float32)
            grids = torch.tensor([[1, 2, 4]])
            ctx = EncodeContext(
                req_id="gc-err",
                modality=Modality.IMAGE,
                preprocess_result=EncoderPreprocessResult(
                    mm_inputs={"pixel_values": features, "image_grid_thw": grids},
                    grid_thw=grids,
                    token_counts=[2],
                ),
                get_feature_fn=lambda _items: torch.ones((2, 2), dtype=torch.float32),
                mm_feature=features,
                num_items=1,
                items_per_req=[1],
                aux_data={},
                str_mm_hashes=["h1"],
                use_global_cache=True,
                is_health_check=False,
            )
            with (
                self._tp_patch(1),
                patch.object(
                    encoder,
                    "_assemble_global_cache_gpu",
                    side_effect=encoder_server.InternalError("assembly boom"),
                ),
            ):
                with self.assertRaises(encoder_server.InternalError):
                    await encoder._compute_global_cache_embedding(
                        ctx, keep_on_gpu=True, use_gpu_thread=True
                    )
                await asyncio.gather(*list(encoder.background_tasks))
                self.assertEqual(wait_calls, [["handle-1"]])
                self.assertEqual(insert_calls, [(["h1"], Modality.IMAGE)])

                wait_calls.clear()
                insert_calls.clear()
                prefetch_entered = asyncio.Event()

                async def blocking_wait_prefetch(*_args, **_kwargs):
                    prefetch_entered.set()
                    await asyncio.Event().wait()

                with patch.object(
                    encoder,
                    "_wait_global_cache_prefetch",
                    side_effect=blocking_wait_prefetch,
                ):
                    cancel_task = asyncio.create_task(
                        encoder._compute_global_cache_embedding(
                            ctx, keep_on_gpu=False, use_gpu_thread=True
                        )
                    )
                    await asyncio.wait_for(prefetch_entered.wait(), timeout=5)
                    cancel_task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await cancel_task
                await asyncio.gather(*list(encoder.background_tasks))
                self.assertEqual(wait_calls, [["handle-1"]])
                self.assertEqual(insert_calls, [(["h1"], Modality.IMAGE)])
            encoder.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
