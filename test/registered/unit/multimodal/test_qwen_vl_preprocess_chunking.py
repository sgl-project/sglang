"""Unit tests for Qwen-VL image preprocessing (GPU chunking), the pixel transport dtype
and where the prompt of an image request is tokenized."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

import asyncio
import re
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from sglang.srt.managers import multimodal_processor
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.mm_utils import materialize_multimodal_features
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import base_processor, kimi_k3, qwen_vl
from sglang.srt.multimodal.processors.base_processor import (
    _pixel_values_transport_dtype,
)
from sglang.srt.multimodal.processors.qwen_vl import (
    QwenVLImageProcessor,
    _chunk_by_byte_budget,
)
from sglang.test.test_utils import CustomTestCase


class TestChunkByByteBudget(CustomTestCase):
    def test_packs_in_order_under_budget(self):
        groups = _chunk_by_byte_budget([4, 4, 4, 4, 4], budget=10)
        self.assertEqual(groups, [([0, 1], False), ([2, 3], False), ([4], False)])

    def test_oversized_image_isolated(self):
        groups = _chunk_by_byte_budget([3, 50, 3], budget=10)
        self.assertEqual(groups, [([0], False), ([1], True), ([2], False)])


class _GpuFeature(torch.Tensor):
    """Stands in for a CUDA tensor on a CPU runner: cpu() gives a plain tensor."""

    def cpu(self):
        return self.as_subclass(torch.Tensor)


class TestChunkedRun(CustomTestCase):
    def _make(self, fail_on_gpu=False, gpu_error=None, gpu_pool_bytes=None):
        proc = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        proc._spatial_merge_size = 2
        # A GPU feature transport (and no preprocess cache) when gpu_pool_bytes is set.
        proc.mm_preprocess_cache = SimpleNamespace(enabled=gpu_pool_bytes is None)
        proc._feature_transport = SimpleNamespace(
            keep_mm_features_on_device=gpu_pool_bytes is not None,
            device_feature_budget_bytes=lambda: gpu_pool_bytes,
        )
        proc.mm_feature_transport = "default"
        proc.precompute_hash_before_cpu_transfer = False
        proc._temporary_fast_processor_cuda_pool = lambda d: __import__(
            "contextlib"
        ).nullcontext()
        calls = []
        if fail_on_gpu and gpu_error is None:
            gpu_error = lambda: torch.cuda.OutOfMemoryError("oom")  # noqa: E731

        def fake_run(processor, entries, kwargs, device):
            calls.append((len(entries), device))
            if gpu_error is not None and device != "cpu":
                raise gpu_error()
            n = len(entries)
            features = torch.arange(n, dtype=torch.float32).repeat_interleave(4)
            if device != "cpu":
                features = features.as_subclass(_GpuFeature)
            return features.view(-1, 1), torch.tensor([[1, 2, 2]] * n)

        proc._run_image_processor = fake_run
        return proc, calls

    def _entries(self, n):
        return [SimpleNamespace(media=Image.new("RGB", (64, 64))) for _ in range(n)]

    def _processor(self):
        return SimpleNamespace(image_processor=SimpleNamespace(size={}))

    def test_oversized_images_run_on_cpu_individually(self):
        proc, calls = self._make()
        with patch.object(qwen_vl, "_PREPROCESS_GPU_BUDGET_BYTES", 1):
            # budget 1 => every image oversized => each runs on CPU individually
            f, g, statuses = proc._run_image_processor_chunked(
                self._processor(), self._entries(3), {}, "cuda:0"
            )
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(d == "cpu" for _, d in calls))
        self.assertEqual(g.shape, (3, 3))
        self.assertEqual([feature.shape[0] for feature in f], [4, 4, 4])
        self.assertEqual(statuses, [("cpu", False)] * 3)

    def test_multi_chunk_on_gpu_returns_a_cpu_feature_per_image(self):
        proc, calls = self._make()
        per = qwen_vl._estimate_preprocess_bytes(
            Image.new("RGB", (64, 64)),
            factor=28,
            min_pixels=4 * 28 * 28,
            max_pixels=qwen_vl.MAX_PIXELS,
        )
        with patch.object(qwen_vl, "_PREPROCESS_GPU_BUDGET_BYTES", per * 2):
            f, g, statuses = proc._run_image_processor_chunked(
                self._processor(), self._entries(5), {}, "cuda:0"
            )
        self.assertEqual([n for n, _ in calls], [2, 2, 1])
        self.assertEqual(g.shape, (5, 3))
        self.assertEqual([feature.device.type for feature in f], ["cpu"] * 5)
        self.assertEqual([feature[0, 0].item() for feature in f], [0, 1, 0, 1, 0])
        self.assertEqual(statuses, [("gpu", False)] * 5)

    def _run_five_images_in_three_chunks(self, gpu_pool_bytes):
        proc, calls = self._make(gpu_pool_bytes=gpu_pool_bytes)
        per = qwen_vl._estimate_preprocess_bytes(
            Image.new("RGB", (64, 64)),
            factor=28,
            min_pixels=4 * 28 * 28,
            max_pixels=qwen_vl.MAX_PIXELS,
        )
        with patch.object(qwen_vl, "_PREPROCESS_GPU_BUDGET_BYTES", per * 2):
            f, _, statuses = proc._run_image_processor_chunked(
                self._processor(), self._entries(5), {}, "cuda:0"
            )
        self.assertEqual(calls, [(2, "cuda:0"), (2, "cuda:0"), (1, "cuda:0")])
        self.assertEqual(statuses, [("gpu", False)] * 5)
        return [isinstance(feature, _GpuFeature) for feature in f]

    def test_multi_chunk_outputs_stay_on_gpu_for_a_gpu_feature_transport(self):
        """A request that needs several chunks keeps its features on GPU as a
        one-chunk request does; on CPU they leave the GPU transport for good."""
        on_gpu = self._run_five_images_in_three_chunks(gpu_pool_bytes=1 << 20)
        self.assertEqual(on_gpu, [True] * 5)

    def test_multi_chunk_outputs_stay_or_move_by_whole_chunk(self):
        """A chunk past the transport pool moves to CPU whole:
        one image kept on GPU is a view that holds the whole chunk's output."""
        # Each fake feature is 4 float32 rows, 16 bytes: chunks of 32, 32 and 16.
        on_gpu = self._run_five_images_in_three_chunks(gpu_pool_bytes=48)
        self.assertEqual(on_gpu, [True, True, False, False, True])

    def test_oom_falls_back_to_cpu(self):
        proc, calls = self._make(fail_on_gpu=True)
        f, g, statuses = proc._run_image_processor_chunked(
            self._processor(), self._entries(2), {}, "cuda:0"
        )
        self.assertEqual([d for _, d in calls], ["cuda:0", "cpu"])
        self.assertEqual(g.shape, (2, 3))
        self.assertEqual(statuses, [("cpu", True)] * 2)

    def test_mixed_chunk_gpu_success_and_oom_retry_records_per_item_statuses(self):
        proc, _ = self._make()
        gpu_calls = 0
        orig_run = proc._run_image_processor

        def fail_second_gpu_chunk(processor, entries, kwargs, device):
            nonlocal gpu_calls
            if device != "cpu":
                gpu_calls += 1
                if gpu_calls == 2:
                    raise torch.cuda.OutOfMemoryError("oom")
            return orig_run(processor, entries, kwargs, device)

        proc._run_image_processor = fail_second_gpu_chunk
        per = qwen_vl._estimate_preprocess_bytes(
            Image.new("RGB", (64, 64)),
            factor=28,
            min_pixels=4 * 28 * 28,
            max_pixels=qwen_vl.MAX_PIXELS,
        )
        with (
            patch.object(qwen_vl, "_PREPROCESS_GPU_BUDGET_BYTES", per * 2),
            patch.object(torch.cuda, "empty_cache"),
        ):
            f, g, statuses = proc._run_image_processor_chunked(
                self._processor(), self._entries(5), {}, "cuda:0"
            )
        self.assertEqual(len(f), 5)
        self.assertEqual(g.shape, (5, 3))
        self.assertEqual(
            statuses,
            [
                ("gpu", False),
                ("gpu", False),
                ("cpu", True),
                ("cpu", True),
                ("gpu", False),
            ],
        )

    def test_cuda_call_oom_falls_back_to_cpu_per_chunk(self):
        """An OOM from a CUDA call, not the allocator, is a RuntimeError; both
        the single-call and the per-chunk path must fall back on it."""
        per = qwen_vl._estimate_preprocess_bytes(
            Image.new("RGB", (64, 64)),
            factor=28,
            min_pixels=4 * 28 * 28,
            max_pixels=qwen_vl.MAX_PIXELS,
        )
        error = lambda: RuntimeError("CUDA error: out of memory")  # noqa: E731
        for name, budget, expected in [
            ("single call", None, ["cuda:0", "cpu"]),
            ("per chunk", per * 2, ["cuda:0", "cpu", "cuda:0", "cpu"]),
        ]:
            with self.subTest(name):
                proc, calls = self._make(gpu_error=error)
                with patch.object(
                    qwen_vl,
                    "_PREPROCESS_GPU_BUDGET_BYTES",
                    budget or qwen_vl._PREPROCESS_GPU_BUDGET_BYTES,
                ):
                    f, g, statuses = proc._run_image_processor_chunked(
                        self._processor(), self._entries(4), {}, "cuda:0"
                    )
                self.assertEqual([d for _, d in calls], expected)
                self.assertEqual(g.shape, (4, 3))
                self.assertEqual(statuses, [("cpu", True)] * 4)

    def test_non_oom_cuda_error_is_raised(self):
        proc, calls = self._make(
            gpu_error=lambda: RuntimeError("an illegal memory access")
        )
        with self.assertRaises(RuntimeError):
            proc._run_image_processor_chunked(
                self._processor(), self._entries(2), {}, "cuda:0"
            )
        self.assertEqual([d for _, d in calls], ["cuda:0"])


class TestPixelValuesTransportDtype(CustomTestCase):
    def _make(self, model_dtype):
        proc = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        proc._pixel_values_dtype = _pixel_values_transport_dtype(model_dtype)
        proc._feature_transport = SimpleNamespace(keep_mm_features_on_device=False)
        proc.precompute_hash_before_cpu_transfer = False
        proc.FEATURE_NAMES = ["pixel_values", "pixel_values_videos", "input_features"]
        proc.processor_fingerprint = "test"
        return proc

    @staticmethod
    def _pixels():
        # Normalized 8-bit pixels, as the image processor emits; most are not
        # representable in 16 bits, so the cast must round.
        u8 = torch.randint(
            0, 256, (64, 1536), generator=torch.Generator().manual_seed(0)
        )
        return (u8.to(torch.float32) / 255.0 - 0.5) / 0.5

    def test_early_cast_matches_the_vision_tower_cast(self):
        """Pixels cast before transport must reach the vision tower with the
        bits the scheduler-side cast to the model dtype would have produced."""
        pixels = self._pixels()
        for dtype in (torch.bfloat16, torch.float16):
            expected = materialize_multimodal_features(
                [pixels], device=torch.device("cpu"), dtype=dtype
            )
            proc = self._make(dtype)
            processor = SimpleNamespace(
                image_processor=lambda **_: {
                    "pixel_values": pixels,
                    "image_grid_thw": torch.tensor([[1, 8, 8]]),
                }
            )
            artifact_pixels, _ = proc._run_image_processor(processor, [], {}, None)
            output = {
                "pixel_values": pixels,
                "pixel_values_videos": pixels,
                "input_features": pixels,
            }
            proc._move_processor_output_to_cpu(output)
            self.assertIs(output["input_features"], pixels)
            items = [
                MultimodalDataItem(modality=modality, feature=pixels)
                for modality in (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO)
            ]
            image, video, audio = proc._postprocess_mm_items_before_transport(
                items, images=None
            )
            for sent in (
                artifact_pixels,
                output["pixel_values"],
                output["pixel_values_videos"],
                image.feature,
                video.feature,
            ):
                with self.subTest(dtype=dtype):
                    self.assertEqual(sent.dtype, dtype)
                    received = materialize_multimodal_features(
                        [sent], device=torch.device("cpu"), dtype=dtype
                    )
                    self.assertTrue(
                        torch.equal(
                            received.view(torch.int16), expected.view(torch.int16)
                        )
                    )
            self.assertIs(audio.feature, pixels)

    def test_full_precision_model_keeps_fp32_pixels(self):
        pixels = self._pixels()
        for model_dtype in (torch.float32, None):
            proc = self._make(model_dtype)
            (item,) = proc._postprocess_mm_items_before_transport(
                [MultimodalDataItem(modality=Modality.IMAGE, feature=pixels)],
                images=None,
            )
            self.assertIs(item.feature, pixels)

    @staticmethod
    def _bind(base_gpu_id, device_sms):
        """Build a processor through get_mm_processor on visible GPUs with these
        compute capabilities; an ordinal past the last one is not a device."""

        class ExplicitConstructor(QwenVLImageProcessor):
            def __init__(self, hf_config, server_args, _processor, transport_mode):
                pass

        with (
            patch.object(
                multimodal_processor,
                "get_mm_processor_cls",
                return_value=ExplicitConstructor,
            ),
            patch.object(base_processor, "is_cuda", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=len(device_sms)),
            patch.object(
                base_processor, "get_device_sm", side_effect=device_sms.__getitem__
            ),
        ):
            return multimodal_processor.get_mm_processor(
                hf_config=None,
                server_args=SimpleNamespace(base_gpu_id=base_gpu_id),
                processor=None,
                transport_mode=None,
                model_config=SimpleNamespace(dtype=torch.bfloat16),
            )

    def test_get_mm_processor_binds_model_dtype_after_construction(self):
        """A processor whose constructor takes no extra keyword arguments still
        builds, and without the model dtype it silently keeps sending fp32."""
        proc = self._bind(base_gpu_id=1, device_sms=[90, 80])
        self.assertIs(proc._pixel_values_dtype, torch.bfloat16)

    @staticmethod
    def _kimi_processor():
        proc = kimi_k3.KimiK3ImageProcessor.__new__(kimi_k3.KimiK3ImageProcessor)
        proc._feature_transport = SimpleNamespace(mm_feature_transport="cpu")
        proc._processor = SimpleNamespace(
            preprocess_config=SimpleNamespace(
                patch_size=14,
                merge_kernel_size=2,
                in_patch_limit=450,
                patch_limit_on_one_side=512,
                fixed_output_tokens=None,
            )
        )
        return proc

    def test_kimi_deferral_ignores_the_transport_dtype(self):
        """Which images Kimi-K3 defers to the scheduler stays as before the
        cast: the cutoff counts fp32 pixel values whatever dtype they travel in."""
        proc = self._kimi_processor()
        # Both resize to 296x296 and pad to 308x308, 1.1 MB of fp32 pixel values.
        # The RGB image's raw 0.9 MB is smaller, the palette image's 12 MB larger.
        images = {
            "RGB": Image.new("RGB", (560, 560)),
            "P": Image.new("P", (2000, 2000)),
        }
        with patch.object(kimi_k3, "is_cuda", return_value=True):
            for dtype in (None, torch.bfloat16, torch.float16):
                proc._pixel_values_dtype = dtype
                for mode, image in images.items():
                    with self.subTest(dtype=dtype, mode=mode):
                        self.assertIs(
                            proc._should_defer_gpu_preprocessing([image]), mode == "RGB"
                        )

    def test_fp16_transport_needs_no_device_probe(self):
        with patch.object(base_processor, "is_cuda", side_effect=AssertionError):
            self.assertIs(_pixel_values_transport_dtype(torch.float16), torch.float16)

    def test_any_pre_sm80_gpu_keeps_fp32_pixels_for_bf16_model(self):
        """Below sm80 the runner computes a bf16 checkpoint in fp16, so pixels
        rounded to bf16 first would reach its vision tower with other bits. A
        request may reach any visible GPU, e.g. a T4 behind a second DP replica;
        an idle one costs only the fp32 transport the processor used before."""
        for base_gpu_id in (0, 1):
            with (
                self.subTest(base_gpu_id=base_gpu_id),
                self.assertLogs(base_processor.logger, "INFO"),
            ):
                proc = self._bind(base_gpu_id, device_sms=[80, 75])
                self.assertIsNone(proc._pixel_values_dtype)

    def test_receiver_with_one_visible_gpu_ignores_base_gpu_id(self):
        """A scheduler-side receiver started with one visible device per process
        sees only cuda:0, whatever --base-gpu-id says."""
        proc = self._bind(base_gpu_id=1, device_sms=[90])
        self.assertIs(proc._pixel_values_dtype, torch.bfloat16)


IMAGE_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"


class TestImagePromptTokenization(CustomTestCase):
    @staticmethod
    def _make(encode):
        processor = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        processor.mm_preprocess_cache = SimpleNamespace(enabled=False)
        processor.uses_media_artifacts_without_cache = True
        processor._image_prompt_tokenizer = SimpleNamespace(encode=encode)
        processor.mm_tokens = SimpleNamespace(
            image_token=IMAGE_TOKEN,
            image_token_regex=re.compile(re.escape(IMAGE_TOKEN) + "|<image>"),
        )
        processor.io_executor = ThreadPoolExecutor(max_workers=1)
        return processor

    @staticmethod
    def _process(processor):
        return processor.process_mm_data_async(
            image_data=["image"],
            input_text=f"look {IMAGE_TOKEN}",
            request_obj=SimpleNamespace(
                video_data=None, audio_data=None, mm_content_hashes=None
            ),
        )

    def _encodes_after_request_ends_early(self, prepare, expected_error, cancel):
        """Run one request whose tokenization is still queued behind other work
        when the request ends, and return the prompts encoded afterwards."""
        encoded = []
        pool_released = threading.Event()

        async def run():
            processor = self._make(lambda text: encoded.append(text) or [7])
            processor.io_executor.submit(pool_released.wait, 5)
            try:
                with patch.object(
                    processor, "prepare_media_artifacts_without_cache", prepare
                ):
                    request = asyncio.ensure_future(self._process(processor))
                    if cancel:
                        await asyncio.sleep(0)
                        request.cancel()
                    with self.assertRaises(expected_error):
                        await request
            finally:
                pool_released.set()
                processor.io_executor.shutdown(wait=True)

        asyncio.run(run())
        return encoded

    def test_queued_tokenization_is_dropped_when_image_preparation_fails(self):
        async def prepare(image_data, *, content_hashes=None):
            raise ValueError("bad image")

        self.assertEqual(
            self._encodes_after_request_ends_early(prepare, ValueError, cancel=False),
            [],
        )

    def test_queued_tokenization_is_dropped_when_the_request_is_cancelled(self):
        async def prepare(image_data, *, content_hashes=None):
            await asyncio.Event().wait()

        self.assertEqual(
            self._encodes_after_request_ends_early(
                prepare, asyncio.CancelledError, cancel=True
            ),
            [],
        )

    def test_prompt_is_tokenized_in_a_thread_while_images_are_prepared(self):
        """A long prompt takes tens of milliseconds to tokenize:
        on the event loop, after the image work, every request waits that long."""
        loop_threads = []
        encode_threads = []
        encoded_during_image_work = []
        composed_prompts = []

        async def run():
            loop = asyncio.get_running_loop()
            loop_threads.append(threading.current_thread())
            encode_started = asyncio.Event()
            image_work_running = threading.Event()

            def encode(text):
                encode_threads.append(threading.current_thread())
                loop.call_soon_threadsafe(encode_started.set)
                encoded_during_image_work.append(image_work_running.wait(timeout=5))
                return [7, 8, 9]

            async def prepare(image_data, *, content_hashes=None):
                await asyncio.wait_for(encode_started.wait(), timeout=5)
                image_work_running.set()
                return ["artifact"]

            def compose(prompt, artifacts):
                composed_prompts.append(prompt)
                return "composed"

            processor = self._make(encode)
            try:
                with (
                    patch.object(
                        processor, "prepare_media_artifacts_without_cache", prepare
                    ),
                    patch.object(processor, "compose_image_artifacts", compose),
                ):
                    return await self._process(processor)
            finally:
                processor.io_executor.shutdown(wait=False)

        self.assertEqual(asyncio.run(run()), "composed")
        self.assertEqual(len(encode_threads), 1)
        self.assertIsNot(encode_threads[0], loop_threads[0])
        self.assertEqual(encoded_during_image_work, [True])
        self.assertEqual(composed_prompts, [[7, 8, 9]])


class TestQwenVLCudaIpcMixedTransport(CustomTestCase):
    def test_mixed_hit_and_miss_uses_cpu_for_hit_and_cuda_ipc_for_miss(self):
        """With cuda_ipc and the preprocess cache on, a cached hit stays on CPU
        (via cache_value) while a fresh GPU miss is wrapped into a deferred
        CUDA IPC proxy."""
        from sglang.srt.multimodal.processors.qwen_vl import (
            QwenVLImagePreprocessArtifact,
        )
        from sglang.srt.multimodal.transport.cuda_ipc import (
            DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
            CudaIpcTensorTransportProxy,
        )
        from sglang.srt.multimodal.transport.feature_transport import (
            MultimodalFeatureTransport,
        )

        class _FakeCudaFeature(torch.Tensor):
            @property
            def is_cuda(self):
                return True

            @property
            def device(self):
                return torch.device("cuda:0")

        class _FakeProxy(CudaIpcTensorTransportProxy):
            def __init__(self, source):
                self.source = source

        processor = TestImagePromptTokenization._make(lambda text: [1, 2])
        processor.model_type = "qwen3_vl"
        processor.vision_start_token_id = 10
        processor.vision_end_token_id = 11
        processor.mm_tokens = SimpleNamespace(
            image_token_id=99, video_token_id=98, audio_token_id=97
        )
        processor._build_image_prompt_template = lambda prompt_ids, grid_key: (
            [99, 99, 99, 99],
            [(0, 1), (2, 3)],
            None,
            None,
        )
        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        wrapped_sources = []

        def fake_wrap(tensor, *, use_pool_handle_cache):
            wrapped_sources.append(tensor)
            return _FakeProxy(tensor)

        transport.cudaipc_mmfeature_pool = SimpleNamespace(wrap_tensor=fake_wrap)
        processor._feature_transport = transport

        hit_cpu_feature = torch.ones((4, 8), dtype=torch.bfloat16)
        hit_artifact = QwenVLImagePreprocessArtifact(
            content_digest="sha256:" + "1" * 64,
            artifact_key="k-hit",
            feature_hash=101,
            feature=hit_cpu_feature,
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        ).cache_value()
        miss_gpu_feature = torch.zeros((4, 8), dtype=torch.bfloat16).as_subclass(
            _FakeCudaFeature
        )
        miss_artifact = QwenVLImagePreprocessArtifact(
            content_digest="sha256:" + "2" * 64,
            artifact_key="k-miss",
            feature_hash=202,
            feature=miss_gpu_feature,
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
            cache_feature=torch.zeros((4, 8), dtype=torch.bfloat16),
        )
        try:
            with (
                patch(
                    "sglang.srt.multimodal.processors.qwen_vl.get_mm",
                    return_value=SimpleNamespace(mm_enable_dp_encoder=False),
                ),
                patch(
                    "sglang.srt.multimodal.processors.qwen_vl.get_parallel",
                    return_value=SimpleNamespace(tp_size=1),
                ),
            ):
                output = processor.compose_image_artifacts(
                    [99, 99], [hit_artifact, miss_artifact]
                )

            self.assertEqual(len(wrapped_sources), 1)
            self.assertIs(wrapped_sources[0], miss_gpu_feature)
            # Hit remains a plain CPU tensor; fresh miss becomes a deferred IPC proxy.
            self.assertIs(output.mm_items[0].feature, hit_cpu_feature)
            self.assertIsInstance(output.mm_items[1].feature, _FakeProxy)
            self.assertTrue(
                output.mm_items[1].model_specific_data[
                    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY
                ]
            )
            self.assertTrue(
                output.mm_items[1].can_defer_cuda_ipc_feature_reconstruction()
            )
            self.assertFalse(
                output.mm_items[0].can_defer_cuda_ipc_feature_reconstruction()
            )
        finally:
            processor.io_executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
