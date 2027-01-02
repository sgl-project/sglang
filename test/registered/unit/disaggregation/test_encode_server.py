import asyncio
import concurrent.futures
import contextlib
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


class TestGlmDPShardedVideoPreprocessor(CustomTestCase):
    @staticmethod
    @contextlib.contextmanager
    def _make_glm_preprocessor(video_processor, *, vision_video_config=None):
        from sglang.srt.multimodal.encoder_preprocessing import (
            EncoderMediaProcessorConfig,
        )
        from sglang.srt.runtime_context import get_context

        mm_process_config = (
            {"vision_config": {"video": dict(vision_video_config)}}
            if vision_video_config
            else None
        )
        override = get_context().override_server_args(
            mm_process_config=mm_process_config,
            image_processor_backend="pil",
        )
        override.install()
        preprocessor = None
        try:
            with (
                patch(
                    "transformers.AutoImageProcessor.from_pretrained",
                    return_value=SimpleNamespace(merge_size=2),
                ),
                patch(
                    "transformers.AutoVideoProcessor.from_pretrained",
                    return_value=video_processor,
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.preprocessor.AutoProcessor.from_pretrained",
                    return_value=SimpleNamespace(),
                ),
            ):
                preprocessor = EncoderPreprocessor(
                    server_args=SimpleNamespace(mm_enable_dp_encoder=True),
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(model_type="glm5_next")
                    ),
                    encoder_media_processor_config=EncoderMediaProcessorConfig(
                        audio_sample_rate=16000
                    ),
                )
            yield preprocessor
        finally:
            if preprocessor is not None:
                preprocessor.preproc_executor.shutdown(wait=True)
                preprocessor.io_executor.shutdown(wait=True)
            override.restore()

    @classmethod
    def _run_rank_preprocess(
        cls,
        tp_rank: int,
        tp_size: int,
        num_sampled_frames: int,
        temporal_patch_size: int = 2,
        return_tensor: bool = False,
    ):
        decoded_indices_log: list[list[int]] = []
        decoded_budget_counts: list[int | None] = []
        processor_frame_batches: list = []
        processor_kwargs_log: list[dict] = []

        class _FakeVideoReader:
            avg_fps = 24.0
            frame_shape = (8, 8)

            def __len__(self):
                return num_sampled_frames * 12

            def close(self):
                pass

        class _FakeVideoProcessor:
            max_image_tokens = 16384

            def __init__(self, t_patch: int):
                self.temporal_patch_size = t_patch

            def __call__(self, videos, **kwargs):
                assert "_dp_meta" not in kwargs
                frames = videos[0]
                processor_frame_batches.append(frames)
                processor_kwargs_log.append(dict(kwargs))
                assert int(frames.shape[0]) % self.temporal_patch_size == 0
                local_t = int(frames.shape[0]) // self.temporal_patch_size
                return {
                    "pixel_values_videos": torch.arange(
                        local_t * 16 * 3, dtype=torch.float32
                    ).reshape(local_t * 16, 3),
                    "video_grid_thw": torch.tensor([[local_t, 4, 4]], dtype=torch.long),
                }

        def _fake_decode(vr, indices, cfg, **kw):
            decoded_indices_log.append(list(indices))
            decoded_budget_counts.append(kw.get("budget_frame_count"))
            # Encode each frame index in pixel[0, 0, 0] so tail padding is observable.
            arr = np.zeros((len(indices), 8, 8, 3), dtype=np.uint8)
            for pos, frame_idx in enumerate(indices):
                arr[pos, 0, 0, 0] = frame_idx % 256
            return torch.from_numpy(arr) if return_tensor else arr

        async def _run():
            sampled = [idx * 12 for idx in range(num_sampled_frames)]
            cpu_group = object()
            fake_parallel = SimpleNamespace(
                attn_tp_rank=tp_rank,
                attn_tp_size=tp_size,
                attn_tp_group=SimpleNamespace(cpu_group=cpu_group),
            )

            with (
                cls._make_glm_preprocessor(
                    _FakeVideoProcessor(temporal_patch_size)
                ) as preprocessor,
                patch(
                    "sglang.srt.disaggregation.encoder.preprocessor.get_parallel",
                    return_value=fake_parallel,
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.preprocessor.glm_sample_frame_indices",
                    return_value=sampled,
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.preprocessor.glm_decode_frames_at",
                    side_effect=_fake_decode,
                ),
                patch("torch.distributed.all_reduce"),
            ):
                preprocessor._load_single_item = lambda data, modality, **kw: (
                    _FakeVideoReader()
                )
                res = await preprocessor.process_mm_items(["clip.mp4"], Modality.VIDEO)
                res._test_decoded_indices = decoded_indices_log
                res._test_decoded_budget_counts = decoded_budget_counts
                res._test_processor_frames = processor_frame_batches
                res._test_processor_kwargs = processor_kwargs_log
                return res

        return asyncio.run(_run())

    def test_dp_sharded_video_carries_shard_offset_and_publishes_gathered_timestamps(
        self,
    ):
        rank0 = self._run_rank_preprocess(tp_rank=0, tp_size=2, num_sampled_frames=32)
        rank1 = self._run_rank_preprocess(tp_rank=1, tp_size=2, num_sampled_frames=32)

        # Rank 0 decoded patches 0..7; rank 1 decoded patches 8..15.
        self.assertEqual(rank0.mm_inputs["dp_meta"]["shard_offset"], 0)
        self.assertEqual(rank1.mm_inputs["dp_meta"]["shard_offset"], 8)
        self.assertEqual(
            rank0.mm_inputs["dp_meta"]["local_timestamps"],
            [float(i) for i in range(8)],
        )
        self.assertEqual(
            rank1.mm_inputs["dp_meta"]["local_timestamps"],
            [float(i) for i in range(8, 16)],
        )

        # Published grid, token counts, and timestamps reflect the 16-unit gathered order.
        expected_timestamps = [[float(i) for i in range(16)]]
        self.assertEqual(rank0.mm_inputs["video_timestamps"], expected_timestamps)
        self.assertEqual(rank1.mm_inputs["video_timestamps"], expected_timestamps)
        self.assertTrue(
            torch.equal(rank0.grid_thw, torch.tensor([[16, 4, 4]], dtype=torch.long))
        )
        self.assertTrue(
            torch.equal(rank1.grid_thw, torch.tensor([[16, 4, 4]], dtype=torch.long))
        )
        self.assertEqual(rank0.token_counts, [64])
        self.assertEqual(rank1.token_counts, [64])

        # Model-facing MultimodalDataItem keeps each rank's local shard grid & features.
        with self._make_glm_preprocessor(None) as preprocessor:
            for rank_res in (rank0, rank1):
                items = encoder_server._build_model_mm_items(
                    rank_res.mm_inputs["pixel_values_videos"],
                    rank_res,
                    [0],
                    Modality.VIDEO,
                    model_type="glm5_next",
                    cache_namespace="sha256:" + "ab" * 32,
                    get_num_patches=preprocessor.get_num_patches,
                )
                self.assertEqual(len(items), 1)
                self.assertTrue(items[0].dp_decode_sharded)
                self.assertTrue(
                    torch.equal(
                        items[0].video_grid_thw,
                        torch.tensor([[8, 4, 4]], dtype=torch.long),
                    )
                )
                self.assertEqual(tuple(items[0].feature.shape), (8 * 16, 3))

    def test_dp_sharded_video_uneven_ranks_agree_on_global_layout(self):
        rank0 = self._run_rank_preprocess(tp_rank=0, tp_size=2, num_sampled_frames=34)
        rank1 = self._run_rank_preprocess(tp_rank=1, tp_size=2, num_sampled_frames=34)

        self.assertEqual(
            rank0.mm_inputs["dp_meta"]["local_timestamps"],
            [float(i) for i in range(9)],
        )
        self.assertEqual(
            rank1.mm_inputs["dp_meta"]["local_timestamps"],
            [float(i) for i in range(9, 17)],
        )
        self.assertEqual(
            rank0.mm_inputs["video_timestamps"], [[float(i) for i in range(17)]]
        )
        ctx0 = EncodeContext(
            req_id="r",
            modality=Modality.VIDEO,
            preprocess_result=rank0,
            get_feature_fn=None,
            mm_feature=rank0.mm_inputs["pixel_values_videos"],
            num_items=1,
            items_per_req=[1],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=False,
        )
        ctx1 = EncodeContext(
            req_id="r",
            modality=Modality.VIDEO,
            preprocess_result=rank1,
            get_feature_fn=None,
            mm_feature=rank1.mm_inputs["pixel_values_videos"],
            num_items=1,
            items_per_req=[1],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=False,
        )
        self.assertEqual(
            encoder_server._preprocess_layout_digest(ctx0),
            encoder_server._preprocess_layout_digest(ctx1),
        )

    def test_dp_sharded_video_pads_tail_patch_when_not_divisible_by_temporal_patch_size(
        self,
    ):
        # 34 sampled frames with temporal_patch_size=4 -> ceil(34 / 4) = 9 patches
        # (rank 0: 5 patches / frames 0..19, rank 1: 4 patches / frames 20..33 + 2 repeats of frame 33).
        for return_tensor in (False, True):
            rank0 = self._run_rank_preprocess(
                tp_rank=0,
                tp_size=2,
                num_sampled_frames=34,
                temporal_patch_size=4,
                return_tensor=return_tensor,
            )
            rank1 = self._run_rank_preprocess(
                tp_rank=1,
                tp_size=2,
                num_sampled_frames=34,
                temporal_patch_size=4,
                return_tensor=return_tensor,
            )

            # Rank 0 decodes frames 0..19; rank 1 decodes frames 20..33 (including 32 and 33).
            self.assertEqual(rank0._test_decoded_indices, [[i * 12 for i in range(20)]])
            self.assertEqual(
                rank1._test_decoded_indices, [[i * 12 for i in range(20, 34)]]
            )

            # Rank 1's video tensor/array is padded to 16 frames by repeating frame 33 twice.
            r1_frames = rank1._test_processor_frames[0]
            self.assertEqual(r1_frames.shape[0], 16)
            last_marker = (33 * 12) % 256
            self.assertEqual(int(r1_frames[12, 0, 0, 0]), (32 * 12) % 256)
            self.assertEqual(int(r1_frames[13, 0, 0, 0]), last_marker)
            self.assertEqual(int(r1_frames[14, 0, 0, 0]), last_marker)
            self.assertEqual(int(r1_frames[15, 0, 0, 0]), last_marker)

            # Both ranks decode with the padded 36-frame clip budget and disable
            # per-shard processor resize so spatial grids stay identical.
            self.assertEqual(rank0._test_decoded_budget_counts, [36])
            self.assertEqual(rank1._test_decoded_budget_counts, [36])
            self.assertIs(rank0._test_processor_kwargs[0]["do_resize"], False)
            self.assertIs(rank1._test_processor_kwargs[0]["do_resize"], False)
            self.assertNotIn("max_image_tokens", rank0._test_processor_kwargs[0])
            self.assertNotIn("max_image_tokens", rank1._test_processor_kwargs[0])

            # Shard offsets, local timestamps, gathered timestamps, and global grid all cover all 9 patches.
            self.assertEqual(rank0.mm_inputs["dp_meta"]["shard_offset"], 0)
            self.assertEqual(rank1.mm_inputs["dp_meta"]["shard_offset"], 5)
            self.assertEqual(
                rank0.mm_inputs["dp_meta"]["local_timestamps"],
                [float(i * 2) for i in range(5)],
            )
            self.assertEqual(
                rank1.mm_inputs["dp_meta"]["local_timestamps"],
                [float(i * 2) for i in range(5, 9)],
            )
            expected_ts = [[float(i * 2) for i in range(9)]]
            self.assertEqual(rank0.mm_inputs["video_timestamps"], expected_ts)
            self.assertEqual(rank1.mm_inputs["video_timestamps"], expected_ts)
            self.assertTrue(
                torch.equal(rank0.grid_thw, torch.tensor([[9, 4, 4]], dtype=torch.long))
            )
            self.assertTrue(
                torch.equal(rank1.grid_thw, torch.tensor([[9, 4, 4]], dtype=torch.long))
            )
            self.assertTrue(
                torch.equal(
                    rank0.mm_inputs["local_video_grid_thw"],
                    torch.tensor([[5, 4, 4]], dtype=torch.long),
                )
            )
            self.assertTrue(
                torch.equal(
                    rank1.mm_inputs["local_video_grid_thw"],
                    torch.tensor([[4, 4, 4]], dtype=torch.long),
                )
            )

    def test_dp_sharded_video_uses_single_padded_clip_canvas_across_uneven_ranks(self):
        """Regression: 34 frames at 448x672 (tp=4, budget=1536) and 1080x1920 (budget=8192)
        with a 20/14 split must choose one resize canvas from the padded 36-frame clip
        so both ranks emit identical spatial grids and layout digests."""
        from sglang.srt.multimodal.processors.glm4v import (
            glm_decode_frames_at,
            glm_processor_video_config,
        )

        class _SyntheticVideoReader:
            avg_fps = 24.0

            def __init__(self, num_frames: int, height: int, width: int):
                self._num_frames = num_frames
                self.frame_shape = (height, width)

            def __len__(self):
                return self._num_frames * 12

            def get_frames_as_tensor(self, indices):
                h, w = self.frame_shape
                out = torch.zeros((len(indices), h, w, 3), dtype=torch.uint8)
                for pos, idx in enumerate(indices):
                    out[pos, :, :, 0] = (idx * 7) % 256
                    out[pos, :, :, 1] = (idx * 13 + 31) % 256
                    out[pos, :, :, 2] = (idx * 19 + 73) % 256
                return out

            def close(self):
                pass

        class _PatchifyVideoProcessor:
            def __init__(
                self,
                *,
                temporal_patch_size: int = 4,
                patch_size: int = 14,
                merge_size: int = 2,
                max_image_tokens: int | None = None,
                min_image_tokens: int = 16,
                size: dict | None = None,
            ):
                self.temporal_patch_size = temporal_patch_size
                self.patch_size = patch_size
                self.merge_size = merge_size
                self.patch_expand_factor = 1
                self.max_image_tokens = max_image_tokens
                self.min_image_tokens = min_image_tokens
                self.size = size
                self.do_resize = True

            def __call__(self, videos, **kwargs):
                assert kwargs.get("do_resize") is False
                frames = videos[0]
                t_len, h, w, _ = frames.shape
                assert t_len % self.temporal_patch_size == 0
                assert h % (self.patch_size * self.merge_size) == 0
                assert w % (self.patch_size * self.merge_size) == 0
                grid_t = t_len // self.temporal_patch_size
                grid_h = h // self.patch_size
                grid_w = w // self.patch_size
                return {
                    "pixel_values_videos": frames.to(torch.float32),
                    "video_grid_thw": torch.tensor(
                        [[grid_t, grid_h, grid_w]], dtype=torch.long
                    ),
                }

        cases = [
            # Token-budgeted Glm5Next path: exact review reproducer (34f, 448x672, tp=4, budget=1536)
            (
                "glm5_next_448x672_1536",
                448,
                672,
                _PatchifyVideoProcessor(max_image_tokens=1536),
                (280, 420),
            ),
            # Token-budgeted Glm5Next path: 1080x1920, budget=8192 (previously diverged 616x1120 vs 644x1092)
            (
                "glm5_next_1080x1920_8192",
                1080,
                1920,
                _PatchifyVideoProcessor(max_image_tokens=8192),
                (616, 1120),
            ),
            # Size-budgeted Glm4v path (no max_image_tokens, uses size.shortest_edge/longest_edge)
            (
                "glm4v_size_448x672_1536",
                448,
                672,
                _PatchifyVideoProcessor(
                    max_image_tokens=None,
                    size={
                        "shortest_edge": 112 * 112,
                        "longest_edge": 1536 * 4 * 28 * 28,
                    },
                ),
                (280, 448),
            ),
        ]

        sampled = [idx * 12 for idx in range(34)]
        for label, height, width, vp, (exp_h, exp_w) in cases:
            with self.subTest(case=label):
                results = []
                for tp_rank in (0, 1):
                    fake_parallel = SimpleNamespace(
                        attn_tp_rank=tp_rank,
                        attn_tp_size=2,
                        attn_tp_group=SimpleNamespace(cpu_group=object()),
                    )

                    async def _run(video_proc=vp, par=fake_parallel, h=height, w=width):
                        with (
                            self._make_glm_preprocessor(video_proc) as prep,
                            patch(
                                "sglang.srt.disaggregation.encoder.preprocessor.get_parallel",
                                return_value=par,
                            ),
                            patch(
                                "sglang.srt.disaggregation.encoder.preprocessor.glm_sample_frame_indices",
                                return_value=sampled,
                            ),
                            patch("torch.distributed.all_reduce"),
                        ):
                            prep._load_single_item = (
                                lambda data, modality, h=h, w=w, **kw: (
                                    _SyntheticVideoReader(34, h, w)
                                )
                            )
                            return await prep.process_mm_items(
                                ["clip.mp4"], Modality.VIDEO
                            )

                    results.append(asyncio.run(_run()))

                rank0, rank1 = results
                exp_grid_h, exp_grid_w = exp_h // 14, exp_w // 14
                self.assertTrue(
                    torch.equal(
                        rank0.grid_thw,
                        torch.tensor([[9, exp_grid_h, exp_grid_w]], dtype=torch.long),
                    )
                )
                self.assertTrue(torch.equal(rank0.grid_thw, rank1.grid_thw))
                self.assertTrue(
                    torch.equal(
                        rank0.mm_inputs["local_video_grid_thw"],
                        torch.tensor([[5, exp_grid_h, exp_grid_w]], dtype=torch.long),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        rank1.mm_inputs["local_video_grid_thw"],
                        torch.tensor([[4, exp_grid_h, exp_grid_w]], dtype=torch.long),
                    )
                )

                # Encoder layout digest must match across ranks so request is never rejected.
                def _ctx(res):
                    return EncodeContext(
                        req_id="r",
                        modality=Modality.VIDEO,
                        preprocess_result=res,
                        get_feature_fn=None,
                        mm_feature=res.mm_inputs["pixel_values_videos"],
                        num_items=1,
                        items_per_req=[1],
                        aux_data={},
                        str_mm_hashes=None,
                        use_global_cache=False,
                        is_health_check=False,
                    )

                self.assertEqual(
                    encoder_server._preprocess_layout_digest(_ctx(rank0)),
                    encoder_server._preprocess_layout_digest(_ctx(rank1)),
                )

                # For token-budgeted Glm5Next, concatenated sharded frames match unsharded padded clip bit-for-bit.
                if vp.max_image_tokens is not None:
                    full_cfg = glm_processor_video_config(vp)
                    full_vr = _SyntheticVideoReader(34, height, width)
                    full_frames = glm_decode_frames_at(
                        full_vr,
                        sampled + [sampled[-1], sampled[-1]],
                        full_cfg,
                        budget_frame_count=36,
                    ).to(torch.float32)
                    sharded_frames = torch.cat(
                        [
                            rank0.mm_inputs["pixel_values_videos"],
                            rank1.mm_inputs["pixel_values_videos"],
                        ],
                        dim=0,
                    )
                    self.assertTrue(torch.equal(sharded_frames, full_frames))

    def test_dp_sharded_video_applies_clip_budget_after_server_per_frame_cap(self):
        """Regression: a server max_tokens_per_frame cap (e.g. 512) must not bypass
        the clip max_image_tokens / size budget when DP sharding sets do_resize=False."""

        class _SyntheticVideoReader:
            avg_fps = 24.0
            frame_shape = (448, 672)

            def __len__(self):
                return 32 * 12

            def get_frames_as_tensor(self, indices):
                out = torch.zeros((len(indices), 448, 672, 3), dtype=torch.uint8)
                for pos, idx in enumerate(indices):
                    out[pos, :, :, 0] = (idx * 7) % 256
                return out

            def close(self):
                pass

        class _PatchifyVideoProcessor:
            def __init__(self, *, max_image_tokens=None, size=None):
                self.temporal_patch_size = 2
                self.patch_size = 14
                self.merge_size = 2
                self.patch_expand_factor = 1
                self.max_image_tokens = max_image_tokens
                self.min_image_tokens = 16
                self.size = size
                self.do_resize = True

            def __call__(self, videos, **kwargs):
                assert kwargs.get("do_resize") is False
                frames = videos[0]
                t_len, h, w, _ = frames.shape
                grid_t = t_len // self.temporal_patch_size
                grid_h = h // self.patch_size
                grid_w = w // self.patch_size
                return {
                    "pixel_values_videos": frames.to(torch.float32),
                    "video_grid_thw": torch.tensor(
                        [[grid_t, grid_h, grid_w]], dtype=torch.long
                    ),
                }

        sampled = [idx * 12 for idx in range(32)]
        cases = [
            # Exact review reproducer: server cap 512 + clip budget 1536 on 32f 448x672 -> 224x336 (1536 tok, not 6144)
            (
                "glm5_server_512_clamped_to_1536",
                512,
                _PatchifyVideoProcessor(max_image_tokens=1536),
                (16, 24),
                1536,
            ),
            # Size-budgeted Glm4v: server cap 512 + longest_edge=1536*2*28^2 -> 224x336 (1536 tok, not 6144)
            (
                "glm4v_server_512_clamped_to_1536",
                512,
                _PatchifyVideoProcessor(
                    max_image_tokens=None,
                    size={
                        "shortest_edge": 112 * 112,
                        "longest_edge": 1536 * 2 * 28 * 28,
                    },
                ),
                (16, 24),
                1536,
            ),
            # Tighter server cap (64 tok/frame -> 112x224 -> 512 tok <= 1536) is preserved
            (
                "glm5_server_64_preserved",
                64,
                _PatchifyVideoProcessor(max_image_tokens=1536),
                (8, 16),
                512,
            ),
        ]

        for label, server_cap, vp, (exp_gh, exp_gw), exp_tokens in cases:
            with self.subTest(case=label):
                results = []
                for tp_rank in (0, 1):
                    fake_parallel = SimpleNamespace(
                        attn_tp_rank=tp_rank,
                        attn_tp_size=2,
                        attn_tp_group=SimpleNamespace(cpu_group=object()),
                    )

                    async def _run(video_proc=vp, cap=server_cap, par=fake_parallel):
                        with (
                            self._make_glm_preprocessor(
                                video_proc,
                                vision_video_config={"max_tokens_per_frame": cap},
                            ) as prep,
                            patch(
                                "sglang.srt.disaggregation.encoder.preprocessor.get_parallel",
                                return_value=par,
                            ),
                            patch(
                                "sglang.srt.disaggregation.encoder.preprocessor.glm_sample_frame_indices",
                                return_value=sampled,
                            ),
                            patch("torch.distributed.all_reduce"),
                        ):
                            prep._load_single_item = lambda data, modality, **kw: (
                                _SyntheticVideoReader()
                            )
                            return await prep.process_mm_items(
                                ["clip.mp4"], Modality.VIDEO
                            )

                    results.append(asyncio.run(_run()))

                rank0, rank1 = results
                self.assertTrue(
                    torch.equal(
                        rank0.grid_thw,
                        torch.tensor([[16, exp_gh, exp_gw]], dtype=torch.long),
                    )
                )
                self.assertTrue(torch.equal(rank0.grid_thw, rank1.grid_thw))
                self.assertEqual(rank0.token_counts, [exp_tokens])
                self.assertEqual(rank1.token_counts, [exp_tokens])

    def test_single_image_dp_encoder_broadcasts_on_vision_device_not_cpu_input_device(
        self,
    ):
        from sglang.srt.multimodal.mm_utils import run_dp_sharded_mrope_vision_model

        broadcast_tensors = []
        fake_group = SimpleNamespace(
            broadcast=lambda tensor, src: broadcast_tensors.append((tensor, src))
        )
        fake_parallel = SimpleNamespace(
            attn_tp_size=2,
            attn_tp_rank=1,
            attn_tp_group=fake_group,
        )
        # Simulate encoder-only mode where pixel_values stay on CPU (meta stands in
        # for a distinct non-CPU model device without requiring multiple GPUs).
        vision_model = SimpleNamespace(
            device=torch.device("meta"),
            spatial_merge_size=2,
            out_hidden_size=8,
            config=SimpleNamespace(hidden_size=8),
        )
        cpu_pixels = torch.zeros((4, 12), dtype=torch.bfloat16, device="cpu")
        with patch(
            "sglang.srt.multimodal.mm_utils.get_parallel", return_value=fake_parallel
        ):
            out = run_dp_sharded_mrope_vision_model(
                vision_model, cpu_pixels, [[1, 2, 2]], rope_type="rope_3d"
            )

        self.assertEqual(len(broadcast_tensors), 1)
        self.assertEqual(out.device.type, "meta")
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(tuple(out.shape), (1, 8))


if __name__ == "__main__":
    unittest.main()
