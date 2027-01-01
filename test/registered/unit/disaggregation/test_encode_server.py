import asyncio
import concurrent.futures
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import grpc
import msgspec
import numpy as np
import torch
import zmq

import sglang.srt.disaggregation.encoder.server as encoder_server
from sglang.encoder.v1 import encoder_pb2
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder import wire
from sglang.srt.disaggregation.encoder.grpc_server import SGLangEncoderServer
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


class TestEncoderImageBudget(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.encoder = MMEncoder.__new__(MMEncoder)
        self.encoder.rank = 0
        self.encoder.use_mooncake = False
        self.encoder._embedding_dims = {Modality.IMAGE: 2}
        self.encoder._embedding_dtype = torch.float32
        self.encoder._element_size = 4
        self.encoder.model_type = "qwen3_vl"
        self.encoder.cache_namespace = "sha256:" + "12" * 32
        self.encoder.preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        self.encoder.preprocessor.model_type = self.encoder.model_type
        grids = torch.tensor([[1, 2, 4], [1, 2, 2], [1, 2, 4]])
        features = torch.arange(40, dtype=torch.float32).reshape(20, 2)
        self.ctx = EncodeContext(
            req_id="budget",
            modality=Modality.IMAGE,
            preprocess_result=EncoderPreprocessResult(
                mm_inputs={"pixel_values": features, "image_grid_thw": grids},
                grid_thw=grids,
                token_counts=[2, 1, 2],
            ),
            get_feature_fn=Mock(side_effect=lambda items: items[0].feature[::4]),
            mm_feature=features,
            num_items=3,
            items_per_req=[1, 2],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=False,
        )

    def plan(self, patches=0, output_bytes=0, prefix_cache=False):
        env = encoder_server.envs
        with (
            env.SGLANG_ENCODER_MAX_IMAGE_PATCHES_PER_FORWARD.override(patches),
            env.SGLANG_ENCODER_MAX_IMAGE_OUTPUT_BYTES_PER_FORWARD.override(
                output_bytes
            ),
            patch.object(
                encoder_server,
                "get_mm",
                return_value=SimpleNamespace(enable_prefix_mm_cache=prefix_cache),
            ),
        ):
            return self.encoder._plan_image_forwards(self.ctx)

    def test_budget_preflight_and_layout_agreement(self):
        self.assertEqual(self.plan(patches=12), (2, 3))
        self.assertEqual(self.plan(output_bytes=24), (2, 3))
        self.assertEqual(self.plan(patches=12, output_bytes=23), (1, 2, 3))
        self.ctx.image_forward_ends = self.plan(patches=12)
        digest = encoder_server._preprocess_layout_digest(self.ctx)
        self.ctx.image_forward_ends = self.plan(output_bytes=23)
        self.assertNotEqual(encoder_server._preprocess_layout_digest(self.ctx), digest)
        for limits in (dict(patches=7), dict(output_bytes=15), dict(output_bytes=1)):
            with self.assertRaises(encoder_server.BadRequestError):
                self.plan(**limits)
        self.ctx.get_feature_fn.assert_not_called()

    def test_late_oversize_item_rejected_before_metadata_or_forward(self):
        self.ctx.preprocess_result.token_counts[-1] = 4
        self.encoder._prepare_encode_context = AsyncMock(return_value=self.ctx)
        self.encoder._publish_preprocess_metadata = AsyncMock()
        with (
            encoder_server.envs.SGLANG_ENCODER_MAX_IMAGE_OUTPUT_BYTES_PER_FORWARD.override(
                24
            ),
            patch.object(
                encoder_server,
                "get_mm",
                return_value=SimpleNamespace(enable_prefix_mm_cache=False),
            ),
            patch.object(
                encoder_server,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=SimpleNamespace(world_size=1)),
            ),
            self.assertRaisesRegex(encoder_server.BadRequestError, "Image 2 needs 32"),
        ):
            asyncio.run(
                self.encoder._prepare_encode_context_on_all_ranks(
                    [], Modality.IMAGE, use_global_cache=False
                )
            )
        self.encoder._publish_preprocess_metadata.assert_not_awaited()
        self.ctx.get_feature_fn.assert_not_called()

    def test_ineligible_paths_keep_fused_forward(self):
        self.assertEqual(self.plan(), ())
        self.assertEqual(self.plan(patches=12, prefix_cache=True), ())
        for attr, value in (
            ("is_health_check", True),
            ("use_global_cache", True),
            ("modality", Modality.VIDEO),
        ):
            with patch.object(self.ctx, attr, value):
                self.assertEqual(self.plan(patches=12), ())
        self.encoder.use_mooncake = True
        self.assertEqual(self.plan(patches=12), ())

    @patch.object(
        encoder_server, "get_parallel", return_value=SimpleNamespace(tp_size=1)
    )
    def test_batches_keep_rows_in_order_across_request_boundaries(self, _):
        self.ctx.image_forward_ends = self.plan(output_bytes=24)
        result = asyncio.run(
            self.encoder._compute_embedding(self.ctx, keep_on_gpu=False)
        )
        torch.testing.assert_close(result, self.ctx.mm_feature[::4])
        self.assertEqual(self.ctx.get_feature_fn.call_count, 2)
        self.encoder.rank = 1
        self.assertIsNone(self.encoder._encode_image_ranges(self.ctx))

    @patch.object(
        encoder_server, "get_parallel", return_value=SimpleNamespace(tp_size=1)
    )
    def test_invalid_projection_and_oom_stop_before_next_forward(self, _):
        self.ctx.image_forward_ends = self.plan(patches=12)
        for output in (torch.ones(2, 2), torch.ones(3, 1), torch.ones(3, 2).half()):
            self.ctx.get_feature_fn = Mock(return_value=output)
            with self.assertRaises(encoder_server.InternalError):
                self.encoder._encode_image_ranges(self.ctx)
            self.ctx.get_feature_fn.assert_called_once()
        self.ctx.get_feature_fn = Mock(side_effect=torch.OutOfMemoryError())
        with self.assertRaises(MMError) as failure:
            self.encoder._encode_image_ranges(self.ctx)
        self.assertEqual(failure.exception.code, 429)

    def test_peer_staging_failure_stops_next_forward(self):
        self.ctx.image_forward_ends = self.plan(patches=12)
        group = SimpleNamespace(world_size=2, cpu_group=None)
        parallel = SimpleNamespace(tp_size=2, tp_group=group)

        def gather(statuses, local, group):
            for status in statuses:
                status.copy_(local)
            if local[1].item() == encoder_server._EncodePhase.STAGE_IMAGES:
                statuses[1][0] = 429

        with (
            patch.object(encoder_server, "get_parallel", return_value=parallel),
            patch.object(torch.distributed, "all_gather", side_effect=gather),
            patch.object(encoder_server, "gather_errors", return_value=[None, "oom"]),
            self.assertRaisesRegex(MMError, "TP rank 1") as failure,
        ):
            self.encoder._encode_image_ranges(self.ctx)
        self.assertEqual(failure.exception.code, 429)
        self.ctx.get_feature_fn.assert_called_once()

    def test_grpc_distinguishes_oversize_and_oom(self):
        for code, expected in (
            (400, grpc.StatusCode.INVALID_ARGUMENT),
            (429, grpc.StatusCode.RESOURCE_EXHAUSTED),
            (500, grpc.StatusCode.INTERNAL),
        ):
            encoder = SimpleNamespace(
                encode_dispatch_lock=asyncio.Lock(),
                encode_request=AsyncMock(return_value=(0, 0, 0, "failed", code)),
                release_request=AsyncMock(),
            )
            context = Mock()
            request = encoder_pb2.EncodeRequest(
                req_id="r", num_parts=1, mm_items=["image"]
            )
            asyncio.run(SGLangEncoderServer(encoder, []).Encode(request, context))
            context.set_code.assert_called_once_with(expected)
            encoder.release_request.assert_awaited_once_with("r")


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


if __name__ == "__main__":
    unittest.main()
