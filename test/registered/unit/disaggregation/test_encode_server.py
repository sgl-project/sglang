import asyncio
import concurrent.futures
import contextlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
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


class _HarnessMMEncoder(MMEncoder):
    def __init__(self, **kwargs):
        self.abandoned_req_ids = set()
        self.__dict__.update(kwargs)


class _SubprocWorkerAdapter:
    """Real OS subprocess wrapper matching multiprocessing.Process stop API."""

    def __init__(self, popen: subprocess.Popen):
        self._popen = popen
        self.pid = popen.pid

    def is_alive(self) -> bool:
        return self._popen.poll() is None

    def terminate(self) -> None:
        self._popen.terminate()

    def kill(self) -> None:
        self._popen.kill()

    def join(self, timeout: float | None = None) -> None:
        try:
            self._popen.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass

    @property
    def exitcode(self) -> int | None:
        return self._popen.poll()


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@patch.dict(os.environ, {}, clear=False)
def _install_fast_donor_worker_module(tmpdir: str):
    mod_name = f"_tmp_enc_donor_{os.getpid()}_{int(time.time() * 1e6)}"
    mod_path = os.path.join(tmpdir, f"{mod_name}.py")
    with open(mod_path, "w", encoding="utf-8") as f:
        f.write(
            "import json, os, signal, threading, time\n"
            "def donor_worker(cfg, parent_pid, ready_conn):\n"
            "    if os.getppid() != parent_pid:\n"
            "        ready_conn.close()\n"
            "        return\n"
            "    stop_ev = threading.Event()\n"
            "    sigterm_ts = []\n"
            "    def _on_term(_s, _f):\n"
            "        sigterm_ts.append(time.time())\n"
            "        stop_ev.set()\n"
            "    signal.signal(signal.SIGTERM, _on_term)\n"
            "    ready_conn.send({\n"
            "        'ok': True,\n"
            "        'segment_name': f'test-donor:{os.getpid()}',\n"
            "        'segment_bytes': cfg.segment_bytes,\n"
            "        'pid': os.getpid(),\n"
            "        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),\n"
            "    })\n"
            "    ready_conn.close()\n"
            "    stop_ev.wait(timeout=30.0)\n"
            "    marker = os.environ.get('_TEST_ENCODER_DONOR_MARKER')\n"
            "    if marker:\n"
            "        with open(marker, 'w', encoding='utf-8') as mf:\n"
            "            json.dump({\n"
            "                'donor_pid': os.getpid(),\n"
            "                'donor_sigterm_ts': sigterm_ts[0] if sigterm_ts else time.time(),\n"
            "            }, mf)\n"
        )
    sys.path.insert(0, tmpdir)
    mod = importlib.import_module(mod_name)
    py_path = os.pathsep.join(
        [p for p in (tmpdir, os.environ.get("PYTHONPATH", "")) if p]
    )
    return mod, mod_name, py_path


class TestEncoderGlobalCacheWiring(CustomTestCase):
    def _make_fake_store(self):
        return SimpleNamespace(
            register_buffer=lambda _t: None,
            unregister_buffer=lambda _t: True,
            export_client_config=lambda: {
                "master_server_address": "10.0.0.1:50051",
                "protocol": "rdma",
            },
            close=lambda: True,
        )

    def test_init_global_cache_cli_env_precedence_extra_config_and_no_pull_pipeline(
        self,
    ):
        from sglang.srt.mem_cache.embedding_cache_controller import (
            EmbeddingCacheController,
        )
        from sglang.srt.mem_cache.embedding_store import EmbeddingStoreFactory
        from sglang.srt.runtime_context import get_context

        self.assertNotIn("sglang.srt.disaggregation.encoder.pull_pipeline", sys.modules)

        created_calls = []
        fake_store = self._make_fake_store()

        def _create_backend(name, **kwargs):
            created_calls.append((name, kwargs))
            return fake_store

        # 1) CLI-only + extra_config per-GPU ib_device + zero_global_segment=False
        cli_args = SimpleNamespace(
            tp_size=1,
            enable_mm_global_cache=True,
            mm_global_cache_backend="mooncake",
            mm_global_cache_mooncake_master="10.0.1.10:50051",
            mm_global_cache_backend_extra_config=json.dumps(
                {
                    "protocol": "rdma",
                    "metadata_server": "http://10.0.1.10:8080/metadata",
                    "ib_device": {"0": "mlx5_0", "1": "mlx5_1"},
                    "tenant_id": "enc_cli",
                }
            ),
            disaggregation_ib_device="mlx5_fallback",
            host="10.0.1.25",
        )
        enc = _HarnessMMEncoder(
            server_args=cli_args,
            rank=0,
            gpu_id=1,
            tp_size=1,
            _embedding_dims={Modality.IMAGE: 16},
            _embedding_dtype=torch.bfloat16,
        )
        override = get_context().override_server_args(
            enable_mm_global_cache=True,
            mm_global_cache_backend="mooncake",
        )
        override.install()
        try:
            with (
                patch.dict(
                    os.environ,
                    {
                        "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER": "10.0.9.9:50051",
                        "SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG": '{"protocol": "tcp"}',
                        "MOONCAKE_MASTER": "10.0.8.8:50051",
                    },
                    clear=False,
                ),
                patch.object(
                    EmbeddingStoreFactory,
                    "create_backend",
                    side_effect=_create_backend,
                ),
            ):
                enc._init_global_cache(cli_args)
                self.assertIsInstance(enc.mm_global_cache, EmbeddingCacheController)
                self.assertEqual(
                    enc.export_mooncake_store_config(),
                    {
                        "master_server_address": "10.0.0.1:50051",
                        "protocol": "rdma",
                    },
                )
        finally:
            enc.close()
            override.restore()

        self.assertIsNone(enc.mm_global_cache)
        self.assertEqual(len(created_calls), 1)
        name, kw = created_calls[0]
        self.assertEqual(name, "mooncake")
        scfg = kw["storage_config"]
        self.assertEqual(scfg["master_server_address"], "10.0.1.10:50051")
        self.assertEqual(scfg["protocol"], "rdma")
        self.assertEqual(scfg["metadata_server"], "http://10.0.1.10:8080/metadata")
        self.assertEqual(scfg["device_name"], "mlx5_1")
        self.assertEqual(scfg["tenant_id"], "enc_cli")
        self.assertEqual(scfg["local_hostname"], "10.0.1.25")
        self.assertEqual(scfg["global_segment_size"], 0)
        self.assertNotIn("sglang.srt.disaggregation.encoder.pull_pipeline", sys.modules)

        # 2) Env-only configuration (CLI master/extra unset, fallback to disaggregation_ib_device disabled on tcp)
        created_calls.clear()
        env_args = SimpleNamespace(
            tp_size=1,
            enable_mm_global_cache=True,
            mm_global_cache_backend="mooncake",
            mm_global_cache_mooncake_master=None,
            mm_global_cache_backend_extra_config=None,
            disaggregation_ib_device="mlx5_0",
            host="0.0.0.0",
        )
        enc_env = _HarnessMMEncoder(
            server_args=env_args,
            rank=0,
            gpu_id=0,
            tp_size=1,
            _embedding_dims={Modality.IMAGE: 16},
            _embedding_dtype=torch.float16,
        )
        override2 = get_context().override_server_args(
            enable_mm_global_cache=True,
            mm_global_cache_backend="mooncake",
        )
        override2.install()
        try:
            with (
                patch.dict(
                    os.environ,
                    {
                        "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER": "10.0.2.20:50051",
                        "SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG": json.dumps(
                            {"protocol": "tcp", "tenant_id": "env_t"}
                        ),
                        "MOONCAKE_MASTER": "10.0.8.8:50051",
                    },
                    clear=False,
                ),
                patch.object(
                    EmbeddingStoreFactory,
                    "create_backend",
                    side_effect=_create_backend,
                ),
            ):
                enc_env._init_global_cache(env_args)
                self.assertIsNotNone(enc_env.mm_global_cache)
        finally:
            enc_env.close()
            override2.restore()

        self.assertEqual(len(created_calls), 1)
        scfg_env = created_calls[0][1]["storage_config"]
        self.assertEqual(scfg_env["master_server_address"], "10.0.2.20:50051")
        self.assertEqual(scfg_env["protocol"], "tcp")
        self.assertEqual(scfg_env["device_name"], "")
        self.assertEqual(scfg_env["tenant_id"], "env_t")
        self.assertNotIn("local_hostname", scfg_env)

    def test_init_global_cache_tp_gt_1_and_warned_legacy_fallback(self):
        from sglang.srt.mem_cache.embedding_cache_controller import (
            EmbeddingCacheController,
        )
        from sglang.srt.mem_cache.embedding_store import EmbeddingStoreFactory
        from sglang.srt.runtime_context import get_context

        created_calls = []
        fake_store = self._make_fake_store()
        fake_tp_group = SimpleNamespace(cpu_group="dummy_cpu_pg")

        sa_tp2 = SimpleNamespace(
            tp_size=2,
            enable_mm_global_cache=True,
            mm_global_cache_backend="mooncake",
            mm_global_cache_mooncake_master="10.0.3.30:50051",
            mm_global_cache_backend_extra_config=None,
            disaggregation_ib_device="mlx5_2",
            host="0.0.0.0",
        )

        override = get_context().override_server_args(
            enable_mm_global_cache=True,
            mm_global_cache_backend="mooncake",
            tp_size=2,
        )
        override.install()
        try:
            with (
                patch.object(
                    encoder_server,
                    "get_parallel",
                    return_value=SimpleNamespace(tp_size=2, tp_group=fake_tp_group),
                ),
                patch.object(
                    torch.distributed,
                    "get_process_group_ranks",
                    return_value=[0, 1],
                ),
                patch.object(
                    encoder_server,
                    "create_custom_parallel_group",
                    return_value="custom_gloo_group",
                ),
                patch.object(
                    EmbeddingStoreFactory,
                    "create_backend",
                    side_effect=lambda name, **kw: (
                        created_calls.append((name, kw)) or fake_store
                    ),
                ),
            ):
                enc_r0 = _HarnessMMEncoder(
                    server_args=sa_tp2,
                    rank=0,
                    gpu_id=0,
                    tp_size=2,
                    _embedding_dims={Modality.IMAGE: 16},
                    _embedding_dtype=torch.bfloat16,
                )
                enc_r1 = _HarnessMMEncoder(
                    server_args=sa_tp2,
                    rank=1,
                    gpu_id=1,
                    tp_size=2,
                    _embedding_dims={Modality.IMAGE: 16},
                    _embedding_dtype=torch.bfloat16,
                )
                try:
                    enc_r0._init_global_cache(sa_tp2)
                    enc_r1._init_global_cache(sa_tp2)
                    self.assertEqual(enc_r0.global_cache_tp_group, "custom_gloo_group")
                    self.assertEqual(enc_r1.global_cache_tp_group, "custom_gloo_group")
                    self.assertIsInstance(
                        enc_r0.mm_global_cache, EmbeddingCacheController
                    )
                    self.assertIsNone(enc_r1.mm_global_cache)
                    self.assertEqual(len(created_calls), 1)
                finally:
                    enc_r0.close()
                    enc_r1.close()

            # Warned legacy fallback on standalone encoder when only MOONCAKE_MASTER is set
            created_calls.clear()
            sa_legacy = SimpleNamespace(
                tp_size=1,
                encoder_only=True,
                enable_mm_global_cache=True,
                mm_global_cache_backend="mooncake",
                mm_global_cache_mooncake_master=None,
                mm_global_cache_dram_size=None,
                mm_global_cache_backend_extra_config=None,
                enable_hierarchical_cache=False,
                hicache_storage_backend=None,
                enable_unified_cache_external_linker=False,
                unified_cache_external_linker_backend=None,
                disaggregation_ib_device="mlx5_0",
                host="0.0.0.0",
            )
            enc_leg = _HarnessMMEncoder(
                server_args=sa_legacy,
                rank=0,
                gpu_id=0,
                tp_size=1,
                _embedding_dims={Modality.IMAGE: 16},
                _embedding_dtype=torch.bfloat16,
            )
            try:
                with (
                    patch.dict(
                        os.environ,
                        {
                            "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER": "",
                            "SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE": "",
                            "SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG": "",
                            "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": "",
                            "MOONCAKE_MASTER": "10.0.4.40:50051",
                            "MOONCAKE_PROTOCOL": "rdma",
                        },
                        clear=False,
                    ),
                    patch.object(
                        EmbeddingStoreFactory,
                        "create_backend",
                        side_effect=lambda name, **kw: (
                            created_calls.append((name, kw)) or fake_store
                        ),
                    ),
                    warnings.catch_warnings(record=True) as caught,
                ):
                    warnings.simplefilter("always")
                    os.environ.pop("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", None)
                    enc_leg._init_global_cache(sa_legacy)
                dep_warnings = [
                    w for w in caught if issubclass(w.category, DeprecationWarning)
                ]
                self.assertEqual(len(dep_warnings), 1)
                self.assertEqual(len(created_calls), 1)
                legacy_cfg = created_calls[0][1]["storage_config"]
                self.assertEqual(legacy_cfg.master_server_address, "10.0.4.40:50051")
                self.assertEqual(legacy_cfg.device_name, "mlx5_0")
            finally:
                enc_leg.close()
        finally:
            override.restore()


class TestEncoderAndDonorShutdownOrdering(CustomTestCase):
    def _spawn_test_worker(
        self, *, ignore_sigterm: bool, status_path: str, donor_pid_env: str
    ):
        code = (
            "import json, os, signal, time\n"
            f"status_path = {status_path!r}\n"
            f"donor_pid = int({donor_pid_env!r})\n"
            "def _alive(p):\n"
            "    try:\n"
            "        os.kill(p, 0)\n"
            "        return True\n"
            "    except OSError:\n"
            "        return False\n"
            "if " + repr(ignore_sigterm) + ":\n"
            "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "else:\n"
            "    def _on_term(_s, _f):\n"
            "        time.sleep(0.04)\n"
            "        with open(status_path, 'w', encoding='utf-8') as f:\n"
            "            json.dump({'exit_ts': time.time(), 'donor_alive': _alive(donor_pid)}, f)\n"
            "        raise SystemExit(0)\n"
            "    signal.signal(signal.SIGTERM, _on_term)\n"
            "with open(status_path + '.ready', 'w', encoding='utf-8') as f:\n"
            "    f.write('ready')\n"
            "while True:\n"
            "    time.sleep(0.05)\n"
        )
        popen = subprocess.Popen([sys.executable, "-u", "-c", code])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if os.path.isfile(status_path + ".ready"):
                break
            time.sleep(0.01)
        return _SubprocWorkerAdapter(popen)

    def test_single_instance_http_and_grpc_shutdown_quiesces_cache_before_donor_teardown(
        self,
    ):
        from sglang.srt.disaggregation.encoder import grpc_server as encoder_grpc
        from sglang.srt.disaggregation.encoder import http_server as encoder_http
        from sglang.srt.disaggregation.encoder.runtime import (
            EncoderRuntime,
            EncoderScheduler,
        )
        from sglang.srt.mem_cache.embedding_cache_controller import (
            EmbeddingCacheController,
        )
        from sglang.srt.mem_cache.storage.mooncake_store import segment_donor as sd_mod
        from sglang.srt.mem_cache.storage.mooncake_store.segment_donor import (
            maybe_launch_mm_dram_donor,
            maybe_launch_mm_dram_donor_async,
        )
        from sglang.srt.server_args import ServerArgs

        with tempfile.TemporaryDirectory() as tmpdir:
            worker_mod, worker_mod_name, py_path = _install_fast_donor_worker_module(
                tmpdir
            )
            try:
                donor_marker = os.path.join(tmpdir, "donor_single.json")
                tp_status = os.path.join(tmpdir, "tp_follower.json")
                io_started = threading.Event()
                cache_closed_state = {}
                donor_handle_box = []

                class _SlowPutStore:
                    def register_buffer(self, _t: torch.Tensor) -> None:
                        return None

                    def unregister_buffer(self, _t: torch.Tensor) -> bool:
                        return True

                    def batch_put_from_multi_buffers(
                        self, keys, _ptrs, _sizes, *, skip_exist_check=False
                    ):
                        io_started.set()
                        time.sleep(0.08)
                        return [True] * len(keys)

                    def close(self) -> bool:
                        donor_h = donor_handle_box[0]
                        cache_closed_state["donor_alive_at_cache_close"] = (
                            donor_h.is_alive() and _pid_is_alive(donor_h.pid)
                        )
                        cache_closed_state["cache_close_ts"] = time.time()
                        return True

                ctrl = EmbeddingCacheController(
                    tp_rank=0,
                    tp_size=1,
                    embedding_store=_SlowPutStore(),
                    max_pool_size_gb=0.002,
                    hidden_dims={Modality.IMAGE: 16},
                    all_rank_get=False,
                    dtype=torch.float32,
                )
                pool = ctrl.vision_pool
                runs = pool.allocator.allocate(2, pool.page_size)
                from sglang.srt.mem_cache.embedding_cache_controller import (
                    EmbeddingCacheEntry,
                    EntryState,
                )

                ctrl.entries["h_put"] = EmbeddingCacheEntry(
                    hash="h_put",
                    modality=Modality.IMAGE,
                    num_tokens=2,
                    dim=16,
                    page_runs=runs,
                    state=EntryState.READY,
                )
                enc = _HarnessMMEncoder(
                    mm_global_cache=ctrl,
                    _embedding_store=ctrl.embedding_store,
                )
                sched = EncoderScheduler(encoder=enc, send_sockets=[], max_batch_size=1)
                follower_holder = []

                orig_maybe_donor = maybe_launch_mm_dram_donor
                orig_maybe_donor_async = maybe_launch_mm_dram_donor_async

                @contextlib.contextmanager
                def _capturing_donor(s_args):
                    with orig_maybe_donor(
                        s_args, worker_target=worker_mod.donor_worker
                    ) as h:
                        donor_handle_box.append(h)
                        yield h

                def _run_single_http():
                    sa = ServerArgs(
                        model_path="dummy",
                        encoder_only=True,
                        mm_global_cache_mooncake_master="10.0.0.1:50051",
                        mm_global_cache_dram_size="16mb",
                        mm_global_cache_backend_extra_config='{"protocol": "tcp"}',
                    )

                    def _launch_local(_sa):
                        donor_h = donor_handle_box[0]
                        tp_worker = self._spawn_test_worker(
                            ignore_sigterm=False,
                            status_path=tp_status,
                            donor_pid_env=str(donor_h.pid),
                        )
                        follower_holder.append(tp_worker)
                        return EncoderRuntime(
                            encoder=enc,
                            scheduler=sched,
                            send_sockets=[],
                            zmq_context=None,
                            tp_processes=[tp_worker],
                            stop_grace_timeout=1.0,
                            stop_kill_timeout=1.0,
                        )

                    def _fake_uvicorn_run(app_obj, **_kw):
                        async def _drive_lifespan():
                            async with encoder_http._lifespan(app_obj):
                                ctrl.insert_batch(["h_put"], Modality.IMAGE)
                                self.assertTrue(io_started.wait(timeout=2.0))

                        asyncio.run(_drive_lifespan())

                    with (
                        patch.dict(
                            os.environ,
                            {
                                "_TEST_ENCODER_DONOR_MARKER": donor_marker,
                                "PYTHONPATH": py_path,
                            },
                            clear=False,
                        ),
                        patch.object(
                            sd_mod,
                            "maybe_launch_mm_dram_donor",
                            _capturing_donor,
                        ),
                        patch.object(
                            encoder_http, "configure_logger", lambda *_a, **_k: None
                        ),
                        patch.object(encoder_http, "publish", lambda *_a, **_k: None),
                        patch.object(
                            encoder_http,
                            "get_parallel",
                            return_value=SimpleNamespace(dp_size=1, num_dp_ranks=1),
                        ),
                        patch.object(
                            encoder_http,
                            "get_observability",
                            return_value=SimpleNamespace(enable_metrics=False),
                        ),
                        patch.object(
                            encoder_http,
                            "get_disagg",
                            return_value=SimpleNamespace(encoder_register_urls=None),
                        ),
                        patch.object(
                            encoder_http,
                            "get_serving",
                            return_value=SimpleNamespace(host="127.0.0.1", port=30001),
                        ),
                        patch.object(
                            encoder_http,
                            "launch_local_runtime",
                            side_effect=_launch_local,
                        ),
                        patch.object(
                            encoder_http.uvicorn, "run", side_effect=_fake_uvicorn_run
                        ),
                    ):
                        encoder_http.launch_server(sa)

                _run_single_http()

                self.assertEqual(len(donor_handle_box), 1)
                self.assertFalse(donor_handle_box[0].is_alive())
                self.assertFalse(follower_holder[0].is_alive())
                self.assertTrue(cache_closed_state.get("donor_alive_at_cache_close"))
                self.assertTrue(ctrl._destroyed)
                self.assertIsNone(enc.mm_global_cache)
                with open(tp_status, encoding="utf-8") as f:
                    tp_info = json.load(f)
                with open(donor_marker, encoding="utf-8") as f:
                    donor_info = json.load(f)
                self.assertTrue(tp_info["donor_alive"])
                self.assertLessEqual(tp_info["exit_ts"], donor_info["donor_sigterm_ts"])
                self.assertLessEqual(
                    cache_closed_state["cache_close_ts"],
                    donor_info["donor_sigterm_ts"],
                )

                # Also verify gRPC encoder shutdown closes MMEncoder.mm_global_cache before donor exit.
                grpc_donor_marker = os.path.join(tmpdir, "donor_grpc.json")
                grpc_donor_box = []
                grpc_cache_closed_while_donor_alive = []

                class _GrpcStore:
                    def register_buffer(self, _t: torch.Tensor) -> None:
                        return None

                    def unregister_buffer(self, _t: torch.Tensor) -> bool:
                        return True

                    def close(self) -> bool:
                        dh = grpc_donor_box[0]
                        grpc_cache_closed_while_donor_alive.append(
                            dh.is_alive() and _pid_is_alive(dh.pid)
                        )
                        return True

                grpc_ctrl = EmbeddingCacheController(
                    tp_rank=0,
                    tp_size=1,
                    embedding_store=_GrpcStore(),
                    max_pool_size_gb=0.002,
                    hidden_dims={Modality.IMAGE: 16},
                    all_rank_get=False,
                    dtype=torch.float32,
                )
                grpc_enc = _HarnessMMEncoder(
                    mm_global_cache=grpc_ctrl,
                    _embedding_store=grpc_ctrl.embedding_store,
                )
                fake_grpc_server = SimpleNamespace(
                    add_insecure_port=lambda _addr: 30002,
                    start=AsyncMock(),
                    wait_for_termination=AsyncMock(side_effect=KeyboardInterrupt()),
                    stop=AsyncMock(),
                )
                sa_grpc = ServerArgs(
                    model_path="dummy",
                    encoder_only=True,
                    grpc_mode=True,
                    mm_global_cache_mooncake_master="10.0.0.1:50051",
                    mm_global_cache_dram_size="16mb",
                    mm_global_cache_backend_extra_config='{"protocol": "tcp"}',
                )

                @contextlib.asynccontextmanager
                async def _capturing_donor_async(s_args):
                    async with orig_maybe_donor_async(
                        s_args, worker_target=worker_mod.donor_worker
                    ) as h:
                        grpc_donor_box.append(h)
                        yield h

                with (
                    patch.dict(
                        os.environ,
                        {
                            "_TEST_ENCODER_DONOR_MARKER": grpc_donor_marker,
                            "PYTHONPATH": py_path,
                        },
                        clear=False,
                    ),
                    patch.object(
                        sd_mod,
                        "maybe_launch_mm_dram_donor_async",
                        _capturing_donor_async,
                    ),
                    patch.object(encoder_grpc, "publish", lambda *_a, **_k: None),
                    patch.object(
                        encoder_grpc.PortArgs,
                        "init_new",
                        return_value=SimpleNamespace(nccl_port=29501),
                    ),
                    patch.object(
                        encoder_grpc,
                        "get_parallel",
                        return_value=SimpleNamespace(dist_init_addr=None, tp_size=1),
                    ),
                    patch.object(
                        encoder_grpc,
                        "get_serving",
                        return_value=SimpleNamespace(host="127.0.0.1", port=30002),
                    ),
                    patch.object(
                        encoder_grpc,
                        "MMEncoder",
                        side_effect=lambda *_a, **_k: grpc_enc,
                    ),
                    patch.object(
                        encoder_grpc.grpc.aio, "server", return_value=fake_grpc_server
                    ),
                    patch.object(
                        encoder_grpc.health_pb2_grpc,
                        "add_HealthServicer_to_server",
                        lambda *_a, **_k: None,
                    ),
                    patch.object(
                        encoder_grpc,
                        "add_SGLangEncoderServicer_to_server",
                        lambda *_a, **_k: None,
                    ),
                    patch.object(
                        encoder_grpc.reflection,
                        "enable_server_reflection",
                        lambda *_a, **_k: None,
                    ),
                ):
                    asyncio.run(encoder_grpc.serve_grpc_encoder(sa_grpc))

                self.assertEqual(grpc_cache_closed_while_donor_alive, [True])
                self.assertTrue(grpc_ctrl._destroyed)
                self.assertIsNone(grpc_enc.mm_global_cache)
                self.assertFalse(grpc_donor_box[0].is_alive())
            finally:
                sys.modules.pop(worker_mod_name, None)
                if tmpdir in sys.path:
                    sys.path.remove(tmpdir)

    def test_dp_shutdown_graceful_and_forced_kill_escalation_before_donor_teardown(
        self,
    ):
        from sglang.srt.disaggregation.encoder import http_server as encoder_http
        from sglang.srt.mem_cache.storage.mooncake_store import segment_donor as sd_mod
        from sglang.srt.mem_cache.storage.mooncake_store.segment_donor import (
            maybe_launch_mm_dram_donor,
        )
        from sglang.srt.server_args import ServerArgs

        orig_maybe_donor = maybe_launch_mm_dram_donor

        for mode_label, ignore_sigterm in (
            ("graceful_sigterm", False),
            ("wedged_sigkill_escalation", True),
        ):
            with self.subTest(dp_shutdown_mode=mode_label):
                with tempfile.TemporaryDirectory() as tmpdir:
                    worker_mod, worker_mod_name, py_path = (
                        _install_fast_donor_worker_module(tmpdir)
                    )
                    try:
                        donor_marker = os.path.join(tmpdir, "donor_dp.json")
                        w0_status = os.path.join(tmpdir, "w0.json")
                        w1_status = os.path.join(tmpdir, "w1.json")
                        donor_box = []
                        workers_box = []
                        reaped_while_donor_alive = []

                        sa = ServerArgs(
                            model_path="dummy",
                            encoder_only=True,
                            dp_size=2,
                            mm_global_cache_mooncake_master="10.0.0.1:50051",
                            mm_global_cache_dram_size="16mb",
                            mm_global_cache_backend_extra_config='{"protocol": "tcp"}',
                        )

                        @contextlib.contextmanager
                        def _capturing_dp_donor(s_args):
                            with orig_maybe_donor(
                                s_args, worker_target=worker_mod.donor_worker
                            ) as h:
                                donor_box.append(h)
                                yield h

                        def _launch_dp(_sa):
                            donor_h = donor_box[0]
                            w0 = self._spawn_test_worker(
                                ignore_sigterm=False,
                                status_path=w0_status,
                                donor_pid_env=str(donor_h.pid),
                            )
                            w1 = self._spawn_test_worker(
                                ignore_sigterm=ignore_sigterm,
                                status_path=w1_status,
                                donor_pid_env=str(donor_h.pid),
                            )
                            workers_box.extend([w0, w1])
                            return DPDispatcher(
                                dp_size=2,
                                dispatch_sockets=[],
                                release_sockets=[],
                                result_socket=None,
                                worker_processes=[w0, w1],
                                stop_grace_timeout=0.15,
                                stop_kill_timeout=2.0,
                            )

                        def _fake_uvicorn_run(app_obj, **_kw):
                            async def _drive_dp_lifespan():
                                with patch.object(
                                    DPDispatcher,
                                    "_result_listener",
                                    AsyncMock(return_value=None),
                                ):
                                    async with encoder_http._lifespan(app_obj):
                                        self.assertTrue(
                                            all(w.is_alive() for w in workers_box)
                                        )
                                dh = donor_box[0]
                                reaped_while_donor_alive.append(
                                    (
                                        all(not w.is_alive() for w in workers_box),
                                        dh.is_alive() and _pid_is_alive(dh.pid),
                                        time.time(),
                                    )
                                )

                            asyncio.run(_drive_dp_lifespan())

                        with (
                            patch.dict(
                                os.environ,
                                {
                                    "_TEST_ENCODER_DONOR_MARKER": donor_marker,
                                    "PYTHONPATH": py_path,
                                },
                                clear=False,
                            ),
                            patch.object(
                                sd_mod,
                                "maybe_launch_mm_dram_donor",
                                _capturing_dp_donor,
                            ),
                            patch.object(
                                encoder_http,
                                "configure_logger",
                                lambda *_a, **_k: None,
                            ),
                            patch.object(
                                encoder_http, "publish", lambda *_a, **_k: None
                            ),
                            patch.object(
                                encoder_http,
                                "get_parallel",
                                return_value=SimpleNamespace(dp_size=2, num_dp_ranks=2),
                            ),
                            patch.object(
                                encoder_http,
                                "get_observability",
                                return_value=SimpleNamespace(enable_metrics=False),
                            ),
                            patch.object(
                                encoder_http,
                                "get_disagg",
                                return_value=SimpleNamespace(
                                    encoder_register_urls=None
                                ),
                            ),
                            patch.object(
                                encoder_http,
                                "get_serving",
                                return_value=SimpleNamespace(
                                    host="127.0.0.1", port=30003
                                ),
                            ),
                            patch.object(
                                encoder_http,
                                "launch_dp_runtime",
                                side_effect=_launch_dp,
                            ),
                            patch.object(
                                encoder_http.uvicorn,
                                "run",
                                side_effect=_fake_uvicorn_run,
                            ),
                        ):
                            encoder_http.launch_server(sa)

                        self.assertEqual(len(reaped_while_donor_alive), 1)
                        all_workers_dead, donor_still_alive, reaped_ts = (
                            reaped_while_donor_alive[0]
                        )
                        self.assertTrue(all_workers_dead)
                        self.assertTrue(donor_still_alive)
                        self.assertFalse(donor_box[0].is_alive())
                        with open(w0_status, encoding="utf-8") as f:
                            w0_info = json.load(f)
                        with open(donor_marker, encoding="utf-8") as f:
                            donor_info = json.load(f)
                        self.assertTrue(w0_info["donor_alive"])
                        self.assertLessEqual(reaped_ts, donor_info["donor_sigterm_ts"])
                        if ignore_sigterm:
                            self.assertNotEqual(workers_box[1].exitcode, 0)
                        else:
                            self.assertEqual(workers_box[1].exitcode, 0)
                    finally:
                        sys.modules.pop(worker_mod_name, None)
                        if tmpdir in sys.path:
                            sys.path.remove(tmpdir)


if __name__ == "__main__":
    unittest.main()
