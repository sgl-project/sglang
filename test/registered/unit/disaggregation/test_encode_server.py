import asyncio
import concurrent.futures
import pickle
import tempfile
import threading
import unittest
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import grpc
import numpy as np
import torch

import sglang.srt.disaggregation.encoder.server as encoder_server
from sglang.encoder.v1 import encoder_pb2
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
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
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.managers.io_struct import unwrap_from_pickle
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_mm, get_parallel
from sglang.srt.utils.serialization import safe_pickle_loads
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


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


if __name__ == "__main__":
    unittest.main()
