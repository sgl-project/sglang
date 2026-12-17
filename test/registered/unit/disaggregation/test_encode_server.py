import asyncio
import concurrent.futures
import tempfile
import threading
import unittest
from contextlib import nullcontext
from datetime import timedelta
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
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_mm, get_parallel
from sglang.srt.utils.media_wire import MediaDecoder, encode_media
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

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


def _make_prefix_cache_encoder(rank=0, max_size=4096):
    encoder = MMEncoder.__new__(MMEncoder)
    encoder.rank = rank
    encoder.model_type = "qwen3_vl"
    encoder.cache_namespace = "sha256:" + "12" * 32
    encoder.preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
    encoder.preprocessor.model_type = encoder.model_type
    encoder.mm_cache = MultiModalStaticCache(max_size)
    encoder.mm_cache_lock = asyncio.Lock()
    return encoder


def _prefix_cache_forward(items):
    # Four patches per output token, with distinguishable image contents.
    return torch.cat([item.feature[::4] for item in items])


def _make_prefix_cache_context(images, items_per_req=None, modality=Modality.IMAGE):
    features = torch.cat([torch.full((4 * image, 2), float(image)) for image in images])
    grids = torch.tensor([[1, 2, 2 * image] for image in images])
    feature_attr, grid_attr = (
        ("pixel_values", "image_grid_thw")
        if modality == Modality.IMAGE
        else ("pixel_values_videos", "video_grid_thw")
    )
    return EncodeContext(
        req_id="prefix-cache-test",
        modality=modality,
        preprocess_result=EncoderPreprocessResult(
            mm_inputs={feature_attr: features, grid_attr: grids},
            grid_thw=grids,
            token_counts=list(images),
        ),
        get_feature_fn=Mock(side_effect=_prefix_cache_forward),
        mm_feature=features,
        num_items=len(images),
        items_per_req=items_per_req if items_per_req is not None else [len(images)],
        aux_data={},
        str_mm_hashes=None,
        use_global_cache=False,
        is_health_check=False,
    )


def _prefix_cache_key(encoder, ctx, index):
    return encoder._build_model_mm_items(
        ctx.mm_feature, ctx.preprocess_result, [index], ctx.modality
    )[0].cache_key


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
    def test_direct_embedding_reuses_per_item_identity(self):
        """Each image retains its full identity when cached from one request."""

        async def run():
            encoder = MMEncoder.__new__(MMEncoder)
            encoder.rank = 0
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
            for _ in range(2):
                actual = await encoder._compute_direct_embedding(ctx, keep_on_gpu=False)
                torch.testing.assert_close(actual, expected)
            forward.assert_called_once()
            self.assertEqual(len(encoder.mm_cache), 2)
            for index in range(2):
                cached = encoder.mm_cache.get_single(
                    _prefix_cache_key(encoder, ctx, index)
                )
                torch.testing.assert_close(
                    cached.embedding, expected[index * 2 : (index + 1) * 2]
                )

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


class TestEncoderPrefixCache(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            enable_prefix_mm_cache=True, device="cpu"
        )
        override.install()
        self.addCleanup(override.restore)
        self.encoder = _make_prefix_cache_encoder()
        self.metrics = Mock()
        metrics_patch = patch.object(
            encoder_server, "encoder_metrics_collector", self.metrics
        )
        metrics_patch.start()
        self.addCleanup(metrics_patch.stop)

    def _compute(self, ctx):
        actual = asyncio.run(
            self.encoder._compute_direct_embedding(ctx, keep_on_gpu=False)
        )
        torch.testing.assert_close(actual, ctx.mm_feature[::4])
        return actual

    def test_fused_batch_all_hits_preserves_order(self):
        self._compute(_make_prefix_cache_context([1, 2, 3], [1, 2]))
        ctx = _make_prefix_cache_context([3, 1, 2, 1], [2, 2])
        ctx.get_feature_fn.side_effect = AssertionError("all-hit batch ran forward")
        self._compute(ctx)
        self.assertEqual(len(self.encoder.mm_cache), 3)
        self.metrics.record_cache_tokens.assert_called_with(7, 7, modality="image")
        self.metrics.record_cache_files.assert_called_with(4, 4, modality="image")

    def test_partial_hits_and_duplicate_misses_count_input_occurrences(self):
        self._compute(_make_prefix_cache_context([2]))
        ctx = _make_prefix_cache_context([1, 2, 1, 3, 2], [2, 3])
        self._compute(ctx)
        inputs = ctx.get_feature_fn.call_args.args[0]
        torch.testing.assert_close(
            _prefix_cache_forward(inputs), torch.tensor([[1.0, 1.0]] + [[3.0, 3.0]] * 3)
        )
        self.assertEqual(ctx.get_feature_fn.call_count, 1)
        self.assertEqual(len(self.encoder.mm_cache), 3)
        self.metrics.record_cache_tokens.assert_called_with(4, 9, modality="image")
        self.metrics.record_cache_files.assert_called_with(2, 5, modality="image")

    def test_cold_batch_deduplicates_equal_images(self):
        ctx = _make_prefix_cache_context([2, 1, 2, 1], [1, 3])
        self._compute(ctx)
        inputs = ctx.get_feature_fn.call_args.args[0]
        torch.testing.assert_close(
            _prefix_cache_forward(inputs), torch.tensor([[2.0, 2.0]] * 2 + [[1.0, 1.0]])
        )
        self.assertEqual(len(self.encoder.mm_cache), 2)
        self.metrics.record_cache_tokens.assert_called_with(0, 6, modality="image")
        self.metrics.record_cache_files.assert_called_with(0, 4, modality="image")

    def _check_audio_batch(self, frame_counts, expected_forward_indices):
        self.encoder.model_type = "qwen3_omni_moe"
        self.encoder.preprocessor.model_type = self.encoder.model_type
        raw = torch.tensor(frame_counts)
        lengths = self.encoder.preprocessor._get_feat_extract_output_lengths(raw)
        # Fixed padding keeps a clip's features identical across different batches.
        mask = torch.arange(24)[None, :] < raw[:, None]
        features = (raw[:, None, None] * mask[:, None, :]).float()

        def forward(items):
            (item,) = items
            # Qwen3-Omni indexes [batch, frames, channels] with the frame mask.
            frames = item.feature.transpose(1, 2)[item.feature_attention_mask.bool()]
            expected = expected_forward_indices
            torch.testing.assert_close(item.feature, features[expected])
            torch.testing.assert_close(item.feature_attention_mask, mask[expected])
            torch.testing.assert_close(item.audio_feature_lens_raw, raw[expected])
            torch.testing.assert_close(item.audio_feature_lens, lengths[expected])
            clips = frames.split(item.audio_feature_lens_raw.tolist())
            counts = item.audio_feature_lens.tolist()
            return torch.cat([clip[:n] for clip, n in zip(clips, counts, strict=True)])

        ctx = EncodeContext(
            req_id="audio-prefix-cache-test",
            modality=Modality.AUDIO,
            preprocess_result=EncoderPreprocessResult(
                mm_inputs={
                    "input_features": features,
                    "feature_attention_mask": mask,
                    "audio_feature_lens_raw": raw,
                    "audio_feature_lens": lengths,
                },
                grid_thw=raw,
                token_counts=lengths.tolist(),
            ),
            get_feature_fn=Mock(side_effect=forward),
            mm_feature=features,
            num_items=len(frame_counts),
            items_per_req=[1] * len(frame_counts),
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=False,
        )
        actual = asyncio.run(
            self.encoder._compute_direct_embedding(ctx, keep_on_gpu=False)
        )
        ctx.get_feature_fn.assert_called_once()
        torch.testing.assert_close(
            actual, raw.float().repeat_interleave(lengths).unsqueeze(1)
        )

    def test_audio_partial_hit_slices_metadata_for_noncontiguous_misses(self):
        self._check_audio_batch([9], [0])
        self._check_audio_batch([17, 9, 5], [0, 2])
        self.metrics.record_cache_files.assert_called_with(1, 3, modality="audio")

    def test_cold_batch_deduplicates_audio_and_restores_order(self):
        self._check_audio_batch([9, 9, 5, 9], [0, 2])
        self.assertEqual(len(self.encoder.mm_cache), 2)
        self.metrics.record_cache_files.assert_called_with(0, 4, modality="audio")

    def test_changing_image_combinations_reuses_unchanged_images(self):
        self._compute(_make_prefix_cache_context([1, 2]))
        changed = _make_prefix_cache_context([1, 3])
        self._compute(changed)
        torch.testing.assert_close(
            _prefix_cache_forward(changed.get_feature_fn.call_args.args[0]),
            torch.full((3, 2), 3.0),
        )
        reordered = _make_prefix_cache_context([2, 1], [1, 1])
        reordered.get_feature_fn.side_effect = AssertionError("lost per-image hits")
        self._compute(reordered)
        self.assertEqual(len(self.encoder.mm_cache), 3)

    def test_itemwise_processor_output_preserves_cache_hits_and_deduplication(self):
        def context(images, layout):
            ctx = _make_prefix_cache_context(images, layout)
            items, offset = [], 0
            for index, image in enumerate(images):
                end = offset + 4 * image
                items.append(
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=ctx.mm_feature[offset:end],
                        model_specific_data={
                            "image_grid_thw": ctx.preprocess_result.grid_thw[
                                index : index + 1
                            ],
                        },
                    )
                )
                offset = end
            ctx.preprocess_result.mm_inputs = EncoderPreprocessOutput(
                ctx.preprocess_result.mm_inputs, mm_items=items
            )
            return ctx

        self._compute(context([1, 2], [1, 1]))
        ctx = context([2, 3, 3, 1], [2, 2])
        self._compute(ctx)
        inputs = ctx.get_feature_fn.call_args.args[0]
        self.assertEqual(len(inputs), 1)
        torch.testing.assert_close(inputs[0].feature, torch.full((12, 2), 3.0))
        self.assertEqual(len(self.encoder.mm_cache), 3)

    def test_malformed_slices_are_evicted_and_recomputed(self):
        for bad_embedding in (torch.zeros(3, 2), torch.zeros(2)):
            with self.subTest(shape=bad_embedding.shape):
                self.encoder.mm_cache.clear()
                warm = _make_prefix_cache_context([1, 2])
                self._compute(warm)
                key = _prefix_cache_key(self.encoder, warm, 0)
                self.encoder.mm_cache.free(key, None)
                self.encoder.mm_cache.set(key, EmbeddingResult(embedding=bad_embedding))
                ctx = _make_prefix_cache_context([1, 2, 1], [1, 2])
                self._compute(ctx)
                torch.testing.assert_close(
                    _prefix_cache_forward(ctx.get_feature_fn.call_args.args[0]),
                    torch.ones(1, 2),
                )
                torch.testing.assert_close(
                    self.encoder.mm_cache.get_single(key).embedding, torch.ones(1, 2)
                )
                self.assertEqual(self.encoder.mm_cache.current_size, 3 * 2 * 4)

    def test_legacy_token_counts_keep_only_single_request_caching(self):
        for counts in (
            None,
            [],
            4,
            [4],
            [0, 4],
            [-1, 5],
            [True, 3],
            [np.bool_(True), 3],
            [1.0, 3],
        ):
            with self.subTest(counts=counts):
                self.encoder.mm_cache.clear()
                ctx = _make_prefix_cache_context([1, 3])
                ctx.preprocess_result.token_counts = counts
                self._compute(ctx)
                self._compute(ctx)
                self.assertEqual(ctx.get_feature_fn.call_count, 1)
                self.assertEqual(len(self.encoder.mm_cache), 1)
                self.assertTrue(
                    all(isinstance(k, tuple) for k in self.encoder.mm_cache.mm_cache)
                )
                ctx.items_per_req = [1, 1]
                self._compute(ctx)
                self._compute(ctx)
                self.assertEqual(ctx.get_feature_fn.call_count, 3)
                self.assertEqual(len(self.encoder.mm_cache), 1)

    def test_missing_token_counts_uses_combined_request_key(self):
        ctx = _make_prefix_cache_context([1, 2])
        del ctx.preprocess_result.token_counts
        self._compute(ctx)
        self._compute(ctx)
        self.assertEqual(ctx.get_feature_fn.call_count, 1)
        items = self.encoder._build_model_mm_items(
            ctx.mm_feature, ctx.preprocess_result, [0, 1], ctx.modality
        )
        cached = self.encoder.mm_cache.get([item.cache_key for item in items])
        torch.testing.assert_close(cached.embedding, ctx.mm_feature[::4])

    def test_legacy_combined_cache_entry_self_heals(self):
        ctx = _make_prefix_cache_context([1, 2])
        ctx.preprocess_result.token_counts = [3]
        items = self.encoder._build_model_mm_items(
            ctx.mm_feature, ctx.preprocess_result, [0, 1], ctx.modality
        )
        key = MultiModalStaticCache.combine_hashes([item.cache_key for item in items])
        self.encoder.mm_cache.set(key, EmbeddingResult(embedding=torch.zeros(2, 2)))
        self._compute(ctx)
        self._compute(ctx)
        self.assertEqual(ctx.get_feature_fn.call_count, 1)
        self.assertEqual(len(self.encoder.mm_cache), 1)
        self.assertEqual(self.encoder.mm_cache.current_size, 3 * 2 * 4)

    def test_numpy_integer_token_counts_enable_per_item_caching(self):
        ctx = _make_prefix_cache_context([1, 2], [1, 1])
        ctx.preprocess_result.token_counts = np.array([1, 2], dtype=np.int64)
        self._compute(ctx)
        self._compute(ctx)
        self.assertEqual(ctx.get_feature_fn.call_count, 1)
        self.assertEqual(len(self.encoder.mm_cache), 2)

    def test_inconsistent_duplicate_token_counts_fail_before_forward(self):
        ctx = _make_prefix_cache_context([1, 1], [1, 1])
        ctx.preprocess_result.token_counts = [1, 2]
        with self.assertRaisesRegex(
            encoder_server.InternalError, "inconsistent token counts"
        ):
            self._compute(ctx)
        self.assertEqual(ctx.get_feature_fn.call_count, 0)
        self.assertEqual(len(self.encoder.mm_cache), 0)

    def test_wrong_forward_token_count_is_not_admitted(self):
        for counts in ([1, 2], [3]):
            with self.subTest(counts=counts):
                self.encoder.mm_cache.clear()
                ctx = _make_prefix_cache_context([1, 2])
                ctx.preprocess_result.token_counts = counts
                ctx.get_feature_fn.side_effect = lambda _items: torch.zeros(2, 2)
                with self.assertRaisesRegex(encoder_server.InternalError, "expected 3"):
                    self._compute(ctx)
                self.assertEqual(len(self.encoder.mm_cache), 0)
                ctx.get_feature_fn.side_effect = _prefix_cache_forward
                self._compute(ctx)

    def test_admitted_slices_do_not_retain_or_alias_forward_batch_storage(self):
        ctx = _make_prefix_cache_context([1, 2, 3], [1, 2])
        batch = ctx.mm_feature[::4].clone()
        ctx.get_feature_fn.side_effect = None
        ctx.get_feature_fn.return_value = batch
        self._compute(ctx)
        for index, tokens in enumerate([1, 2, 3]):
            cached = self.encoder.mm_cache.get_single(
                _prefix_cache_key(self.encoder, ctx, index)
            ).embedding
            self.assertEqual(cached.untyped_storage().nbytes(), tokens * 2 * 4)
            self.assertNotEqual(
                cached.untyped_storage().data_ptr(), batch.untyped_storage().data_ptr()
            )
        self.assertEqual(self.encoder.mm_cache.current_size, batch.nbytes)
        batch.zero_()
        ctx.get_feature_fn.side_effect = AssertionError("cached slice was lost")
        self._compute(ctx)

    def test_hits_remain_pinned_while_new_slices_evict_lru_entries(self):
        self.encoder = _make_prefix_cache_encoder(max_size=3 * 2 * 4)
        self._compute(_make_prefix_cache_context([1, 2]))
        ctx = _make_prefix_cache_context([1, 3, 2], [1, 2])
        self._compute(ctx)
        self.assertEqual(len(self.encoder.mm_cache), 1)
        self.assertIsNotNone(
            self.encoder.mm_cache.get_single(_prefix_cache_key(self.encoder, ctx, 1))
        )
        self.metrics.inc_cache_evictions.assert_called_with(modality="image", count=2)

    def test_disabled_cache_health_checks_and_gpu_output_always_forward(self):
        for enabled, health_check, keep_on_gpu in (
            (False, False, False),
            (True, True, False),
            (True, False, True),
        ):
            with self.subTest(
                enabled=enabled, health_check=health_check, gpu=keep_on_gpu
            ):
                self.encoder.mm_cache.clear()
                ctx = _make_prefix_cache_context([1, 2], [1, 1])
                self._compute(ctx)
                ctx.is_health_check = health_check
                ctx.get_feature_fn.reset_mock()
                with get_mm().override(enable_prefix_mm_cache=enabled):
                    for _ in range(2):
                        actual = asyncio.run(
                            self.encoder._compute_direct_embedding(
                                ctx, keep_on_gpu=keep_on_gpu
                            )
                        )
                        torch.testing.assert_close(actual, ctx.mm_feature[::4])
                self.assertEqual(ctx.get_feature_fn.call_count, 2)
                self.assertEqual(len(self.encoder.mm_cache), 2)


def _run_prefix_cache_tp(rank, rendezvous):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    # Use the real coordinator's object collectives over the CPU world group.
    group = GroupCoordinator.__new__(GroupCoordinator)
    group.cpu_group = torch.distributed.group.WORLD
    group.ranks = [0, 1]
    group.world_size = 2

    async def run():
        encoder = _make_prefix_cache_encoder(rank)
        forwards, audio_forwards = [], []
        fault = None

        def forward(items):
            embedding = _prefix_cache_forward(items)
            signatures = [None, None]
            torch.distributed.all_gather_object(
                signatures, embedding.tolist(), group=group.cpu_group
            )
            assert signatures[0] == signatures[1], signatures
            forwards.append(embedding.tolist())
            if rank == 1 and fault == "forward":
                raise RuntimeError("forward failure")
            if rank == 1 and fault == "tokens":
                return embedding[:-1]
            return embedding

        def encode_video_audio(_inputs):
            # A later model collective must never run if cache resolution failed.
            token = torch.tensor(1)
            torch.distributed.all_reduce(token, group=group.cpu_group)
            assert token.item() == 2
            audio_forwards.append(True)
            return torch.ones(1, 2)

        encoder.model = SimpleNamespace(encode_video_audio=encode_video_audio)

        def context(images, layout, modality=Modality.IMAGE):
            ctx = _make_prefix_cache_context(images, layout, modality)
            ctx.get_feature_fn = forward
            if modality == Modality.VIDEO:
                ctx.preprocess_result.mm_inputs["video_audio_features"] = [True]
            return ctx

        async def compute(ctx):
            actual = await encoder._compute_direct_embedding(ctx, keep_on_gpu=False)
            if rank == 0:
                torch.testing.assert_close(actual, ctx.mm_feature[::4])
            else:
                assert actual is None

        cold = context([1, 2, 1], [1, 2])
        if rank == 1:
            # Deliberately disagree with rank 0's LRU: it alone owns the plan.
            encoder.mm_cache.set(
                _prefix_cache_key(encoder, cold, 0),
                EmbeddingResult(embedding=torch.full((1, 2), -1.0)),
            )
        await compute(cold)
        assert forwards == [[[1.0, 1.0], [2.0, 2.0], [2.0, 2.0]]], forwards
        await compute(context([2, 1, 2], [2, 1]))
        assert len(forwards) == 1  # All ranks skip the all-hit forward.
        await compute(context([2, 3, 1, 3], [1, 3]))
        assert forwards[-1] == [[3.0, 3.0]] * 3, forwards

        poisoned = context([2, 1, 2], [1, 2])
        if rank == 0:
            key = _prefix_cache_key(encoder, poisoned, 0)
            encoder.mm_cache.free(key, None)
            encoder.mm_cache.set(key, EmbeddingResult(embedding=torch.zeros(1, 2)))
        await compute(poisoned)
        assert forwards[-1] == [[2.0, 2.0]] * 2, forwards

        for image, stage in enumerate(
            ("lookup", "inputs", "forward", "tokens", "assembly", "admission"),
            start=4,
        ):
            ctx = context([image, image], [1, 1], Modality.VIDEO)
            key = _prefix_cache_key(encoder, ctx, 0)
            patcher = nullcontext()
            if stage == "lookup" and rank == 0:
                patcher = patch.object(
                    encoder.mm_cache,
                    "get_single",
                    side_effect=RuntimeError("lookup failure"),
                )
            elif stage == "inputs" and rank == 1:
                patcher = patch.object(
                    encoder,
                    "_build_model_mm_items",
                    side_effect=RuntimeError("input failure"),
                )
            elif stage == "assembly" and rank == 0:
                patcher = patch.object(
                    encoder,
                    "_validate_embedding_token_count",
                    side_effect=RuntimeError("assembly failure"),
                )
            elif stage == "admission" and rank == 0:
                patcher = patch.object(
                    encoder.mm_cache,
                    "set",
                    side_effect=RuntimeError("admission failure"),
                )
            fault = stage
            before_forward, before_audio = len(forwards), len(audio_forwards)
            with patcher:
                try:
                    await encoder._compute_direct_embedding(ctx, keep_on_gpu=False)
                except encoder_server.InternalError as exc:
                    message = str(exc)
                else:
                    raise AssertionError(f"rank {rank} did not fail during {stage}")
            messages = [None, None]
            torch.distributed.all_gather_object(
                messages, message, group=group.cpu_group
            )
            assert messages[0] == messages[1], messages
            expected = {
                "inputs": "input failure",
                "tokens": f"expected {image}",
            }.get(stage, f"{stage} failure")
            assert expected in message, message
            assert len(audio_forwards) == before_audio, stage
            if stage in ("lookup", "inputs"):
                assert len(forwards) == before_forward, stage
            if rank == 0:
                assert not encoder.mm_cache.has(key), stage
            fault = None
            await compute(ctx)
            assert len(audio_forwards) == before_audio + 1, stage
            before_hit = len(forwards)
            await compute(ctx)
            assert len(forwards) == before_hit, stage
        if rank == 1:
            assert len(encoder.mm_cache) == 1  # Its stale LRU was never changed.

    try:
        with (
            get_context().override_server_args(
                enable_prefix_mm_cache=True, device="cpu", tp_size=2
            ),
            get_parallel().override(tp_group=group, tp_rank=rank, attn_tp_rank=rank),
        ):
            asyncio.run(run())
    finally:
        torch.distributed.destroy_process_group()


class TestEncoderPrefixCacheTP(CustomTestCase):
    def test_two_gloo_ranks_share_plans_and_recover_from_stage_errors(self):
        """Divergent LRUs and one-rank failures must preserve collective order."""
        with tempfile.TemporaryDirectory() as directory:
            fork_ranks(_run_prefix_cache_tp, args=(f"{directory}/gloo",), nprocs=2)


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
