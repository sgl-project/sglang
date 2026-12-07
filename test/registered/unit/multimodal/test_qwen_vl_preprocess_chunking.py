"""Unit tests for Qwen-VL image preprocessing (GPU chunking) and the pixel transport dtype."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

import unittest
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


class TestChunkedRun(CustomTestCase):
    def _make(self, fail_on_gpu=False, gpu_error=None):
        proc = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        proc._spatial_merge_size = 2
        proc.mm_preprocess_cache = SimpleNamespace(enabled=True)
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
            return torch.arange(n, dtype=torch.float32).repeat_interleave(4).view(
                -1, 1
            ), torch.tensor([[1, 2, 2]] * n)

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
            f, g = proc._run_image_processor_chunked(
                self._processor(), self._entries(3), {}, "cuda:0"
            )
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(d == "cpu" for _, d in calls))
        self.assertEqual(g.shape, (3, 3))
        self.assertEqual(f.shape[0], 12)

    def test_multi_chunk_on_gpu_joined_on_cpu(self):
        proc, calls = self._make()
        per = qwen_vl._estimate_preprocess_bytes(
            Image.new("RGB", (64, 64)),
            factor=28,
            min_pixels=4 * 28 * 28,
            max_pixels=qwen_vl.MAX_PIXELS,
        )
        with patch.object(qwen_vl, "_PREPROCESS_GPU_BUDGET_BYTES", per * 2):
            f, g = proc._run_image_processor_chunked(
                self._processor(), self._entries(5), {}, "cuda:0"
            )
        self.assertEqual([n for n, _ in calls], [2, 2, 1])
        self.assertEqual(g.shape, (5, 3))
        self.assertEqual(f.device.type, "cpu")

    def test_oom_falls_back_to_cpu(self):
        proc, calls = self._make(fail_on_gpu=True)
        f, g = proc._run_image_processor_chunked(
            self._processor(), self._entries(2), {}, "cuda:0"
        )
        self.assertEqual([d for _, d in calls], ["cuda:0", "cpu"])
        self.assertEqual(g.shape, (2, 3))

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
                    f, g = proc._run_image_processor_chunked(
                        self._processor(), self._entries(4), {}, "cuda:0"
                    )
                self.assertEqual([d for _, d in calls], expected)
                self.assertEqual(g.shape, (4, 3))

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
    def _bind(
        device_sms,
        base_gpu_id=0,
        gpu_id_step=1,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        nnodes=1,
    ):
        """Build a processor through get_mm_processor on visible GPUs with these
        compute capabilities, for a server placed by these arguments; an
        ordinal past the last one is not a device."""

        class ExplicitConstructor(QwenVLImageProcessor):
            def __init__(self, hf_config, server_args, _processor, transport_mode):
                pass

        parallel = SimpleNamespace(
            tp_size=tp_size, pp_size=pp_size, dp_size=dp_size, nnodes=nnodes
        )
        device = SimpleNamespace(base_gpu_id=base_gpu_id, gpu_id_step=gpu_id_step)
        with (
            patch.object(
                multimodal_processor,
                "get_mm_processor_cls",
                return_value=ExplicitConstructor,
            ),
            patch.object(base_processor, "is_cuda", return_value=True),
            patch.object(base_processor, "get_parallel", return_value=parallel),
            patch.object(base_processor, "get_device", return_value=device),
            patch.object(torch.cuda, "device_count", return_value=len(device_sms)),
            patch.object(
                base_processor, "get_device_sm", side_effect=device_sms.__getitem__
            ),
        ):
            return multimodal_processor.get_mm_processor(
                hf_config=None,
                server_args=None,
                processor=None,
                transport_mode=None,
                model_config=SimpleNamespace(dtype=torch.bfloat16),
            )

    def test_get_mm_processor_binds_model_dtype_after_construction(self):
        """A processor whose constructor takes no extra keyword arguments still
        builds, and without the model dtype it silently keeps sending fp32."""
        proc = self._bind(device_sms=[90, 80], base_gpu_id=1)
        self.assertIs(proc._pixel_values_dtype, torch.bfloat16)

    def test_kimi_defers_by_the_size_it_would_send(self):
        """Kimi-K3 sends the raw image only when it is no larger than the pixel
        values it would send instead, which the cast halves."""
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
        # Resized to 296x296 and padded to 308x308: the raw image is smaller
        # than its fp32 pixel values and larger than its bf16 ones.
        image = Image.new("RGB", (560, 560))
        with patch.object(kimi_k3, "is_cuda", return_value=True):
            for dtype, defer in ((None, True), (torch.bfloat16, False)):
                proc._pixel_values_dtype = dtype
                with self.subTest(dtype=dtype):
                    self.assertIs(proc._should_defer_gpu_preprocessing([image]), defer)

    def test_pre_sm80_model_gpu_keeps_fp32_pixels(self):
        """Below sm80 the runner computes a bf16 checkpoint in fp16, so pixels
        rounded to bf16 first would reach its vision tower with other bits."""
        cases = {
            "base GPU": dict(base_gpu_id=1),
            "second TP rank": dict(tp_size=2),
            "second PP stage": dict(pp_size=2),
            "second DP replica": dict(dp_size=2),
        }
        for name, placement in cases.items():
            with self.subTest(name), self.assertLogs(base_processor.logger, "INFO"):
                proc = self._bind(device_sms=[80, 75], **placement)
                self.assertIsNone(proc._pixel_values_dtype)

    def test_pre_sm80_gpu_outside_the_model_keeps_model_dtype(self):
        """A visible GPU no rank runs on does not decide what the model's GPUs
        receive."""
        cases = {
            "after the model": (dict(), [80, 75]),
            "before the base GPU": (dict(base_gpu_id=1), [75, 80]),
            "between stepped ranks": (dict(tp_size=2, gpu_id_step=2), [80, 75, 80]),
        }
        for name, (placement, device_sms) in cases.items():
            with self.subTest(name):
                proc = self._bind(device_sms=device_sms, **placement)
                self.assertIs(proc._pixel_values_dtype, torch.bfloat16)

    def test_process_with_one_visible_gpu_checks_that_gpu(self):
        """A scheduler-side receiver started with one visible device per process
        sees only its own GPU, as cuda:0, whatever --base-gpu-id says."""
        for device_sm, dtype in ((90, torch.bfloat16), (75, None)):
            with self.subTest(device_sm=device_sm):
                proc = self._bind(device_sms=[device_sm], base_gpu_id=1, tp_size=2)
                self.assertIs(proc._pixel_values_dtype, dtype)


if __name__ == "__main__":
    unittest.main()
