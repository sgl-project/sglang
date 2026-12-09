"""Unit tests for byte-bounded GPU chunking of Qwen-VL image preprocessing."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from sglang.srt.multimodal.processors import qwen_vl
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
            f, g = proc._run_image_processor_chunked(
                self._processor(), self._entries(3), {}, "cuda:0"
            )
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(d == "cpu" for _, d in calls))
        self.assertEqual(g.shape, (3, 3))
        self.assertEqual([feature.shape[0] for feature in f], [4, 4, 4])

    def test_multi_chunk_on_gpu_returns_a_cpu_feature_per_image(self):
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
        self.assertEqual([feature.device.type for feature in f], ["cpu"] * 5)
        self.assertEqual([feature[0, 0].item() for feature in f], [0, 1, 0, 1, 0])

    def _run_five_images_in_three_chunks(self, gpu_pool_bytes):
        proc, calls = self._make(gpu_pool_bytes=gpu_pool_bytes)
        per = qwen_vl._estimate_preprocess_bytes(
            Image.new("RGB", (64, 64)),
            factor=28,
            min_pixels=4 * 28 * 28,
            max_pixels=qwen_vl.MAX_PIXELS,
        )
        with patch.object(qwen_vl, "_PREPROCESS_GPU_BUDGET_BYTES", per * 2):
            f, _ = proc._run_image_processor_chunked(
                self._processor(), self._entries(5), {}, "cuda:0"
            )
        self.assertEqual(calls, [(2, "cuda:0"), (2, "cuda:0"), (1, "cuda:0")])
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


if __name__ == "__main__":
    unittest.main()
