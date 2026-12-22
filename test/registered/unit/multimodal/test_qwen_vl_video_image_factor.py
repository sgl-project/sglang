"""Unit tests for Qwen video spatial resize factor alignment (sgl-project/sglang#59950).

`preprocess_videos_sync` previously omitted `image_factor` when calling
`preprocess_video_sync`, defaulting to `IMAGE_FACTOR = 28`. For Qwen3-VL /
Qwen3.5 / Qwen3.8 models (`patch_size=16, merge_size=2`, factor 32), that
resized frames to multiples of 28 before the HF video processor resized them
again to multiples of 32 (and could shrink dimensions such as 1920x1088 to
1920x1056). Passing `patch_size * merge_size` keeps pre-resize aligned with the
HF video processor while preserving factor 28 for Qwen2-VL / Qwen2.5-VL.
"""

import asyncio
import concurrent.futures
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLConfig,
    Qwen2VLImageProcessor,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
    Qwen3OmniMoeConfig,
    Qwen3VLConfig,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.image_utils import SizeDict

from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
from sglang.srt.multimodal.encoder_preprocessing import EncoderMediaProcessorConfig
from sglang.srt.multimodal.media_artifacts.base import MediaArtifactInput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import qwen_vl
from sglang.srt.multimodal.processors.qwen_vl import (
    QwenVLImageProcessor,
    preprocess_videos_sync,
)
from sglang.srt.multimodal.qwen_vl_media_processing import (
    IMAGE_FACTOR,
    DeferredVideoRetry,
    resolve_video_image_factor,
)
from sglang.srt.multimodal.token_space_mm_process.models import (
    qwen_vl as token_space_qwen_vl,
)
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
)
from sglang.srt.runtime_context import get_resources, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _InMemoryVideo(VideoDecoderWrapper):
    def __init__(self, frames: np.ndarray, fps: float = 2.0):
        self._frames = frames
        self._fps = fps

    def __len__(self):
        return len(self._frames)

    def __getitem__(self, idx):
        return self._frames[idx]

    @property
    def avg_fps(self) -> float:
        return self._fps

    def get_frames_at(self, indices):
        return self._frames[indices]

    def get_frames_as_tensor(self, indices):
        return torch.from_numpy(self._frames[indices])


def _make_tokenizer():
    tokens = [
        "[UNK]",
        "[PAD]",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel(
                {token: index for index, token in enumerate(tokens)},
                unk_token="[UNK]",
            )
        ),
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=tokens[2:],
    )


def _make_qwen3_vl_processor():
    return Qwen3VLProcessor(
        tokenizer=_make_tokenizer(),
        image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2),
        video_processor=Qwen3VLVideoProcessor(patch_size=16, merge_size=2),
    )


def _make_qwen2_vl_processor():
    return Qwen2VLProcessor(
        tokenizer=_make_tokenizer(),
        image_processor=Qwen2VLImageProcessor(patch_size=14, merge_size=2),
        video_processor=Qwen2VLVideoProcessor(patch_size=14, merge_size=2),
    )


class TestQwenVLVideoImageFactor(CustomTestCase):
    def _make_legacy_processor(self, hf_config, hf_processor, video_config=None):
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={"video": video_config} if video_config else {},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        processor = QwenVLImageProcessor(hf_config, server_args, hf_processor, None)
        self.addCleanup(processor.shutdown)
        return processor

    def test_resolve_video_image_factor_precedence_and_fallbacks(self):
        # Video processor takes priority over image processor and config.
        self.assertEqual(resolve_video_image_factor(_make_qwen3_vl_processor()), 32)
        self.assertEqual(resolve_video_image_factor(_make_qwen2_vl_processor()), 28)

        # Falls back to image_processor when video_processor is missing.
        image_only = SimpleNamespace(
            image_processor=SimpleNamespace(patch_size=16, merge_size=2)
        )
        self.assertEqual(resolve_video_image_factor(image_only), 32)

        # Falls back to hf_config.vision_config / thinker_config.vision_config.
        self.assertEqual(resolve_video_image_factor(None, Qwen3VLConfig()), 32)
        self.assertEqual(resolve_video_image_factor(None, Qwen3OmniMoeConfig()), 32)
        self.assertEqual(resolve_video_image_factor(None, Qwen2VLConfig()), 28)

        # Ignores non-int/boolean/non-positive attributes and falls back safely.
        bad = SimpleNamespace(
            video_processor=SimpleNamespace(patch_size=True, merge_size=2),
            image_processor=SimpleNamespace(patch_size="16", merge_size=0),
        )
        self.assertEqual(resolve_video_image_factor(bad, None), IMAGE_FACTOR)

    def test_legacy_qwen3_vl_video_preprocess_avoids_factor28_double_resize(self):
        """Legacy Qwen3-VL video preprocessing aligns directly to factor 32 so
        HF's Qwen3VLVideoProcessor.resize performs no second resize."""
        hf_processor = _make_qwen3_vl_processor()
        video_config = {
            "nframes": 4,
            "min_pixels": 4096,
            "max_pixels": 2088960,
            "total_pixels": 300_000_000,
        }
        processor = self._make_legacy_processor(
            Qwen3VLConfig(), hf_processor, video_config=video_config
        )

        for height, width in ((736, 1312), (1088, 1920)):
            with self.subTest(size=(height, width)):
                frames = np.zeros((4, height, width, 3), dtype=np.uint8)
                video = _InMemoryVideo(frames, fps=2.0)

                [(resized, metadata)] = asyncio.run(
                    processor._preprocess_videos([video])
                )

                self.assertEqual(tuple(resized.shape[-2:]), (height, width))
                self.assertIsNotNone(metadata)

                # Feeding the pre-resized video into HF Qwen3VLVideoProcessor.resize
                # with factor=32 preserves the exact dimensions and tensor storage.
                hf_out = hf_processor.video_processor.resize(
                    videos=resized.unsqueeze(0),
                    size=SizeDict(shortest_edge=4096, longest_edge=300_000_000),
                    resample=hf_processor.video_processor.resample,
                    factor=32,
                    temporal_factor=2,
                )
                self.assertEqual(tuple(hf_out.shape[-2:]), (height, width))
                self.assertTrue(torch.equal(hf_out, resized.unsqueeze(0)))

    def test_legacy_qwen2_vl_video_preprocess_keeps_factor28(self):
        hf_processor = _make_qwen2_vl_processor()
        video_config = {
            "nframes": 4,
            "min_pixels": 4096,
            "max_pixels": 2088960,
            "total_pixels": 300_000_000,
        }
        processor = self._make_legacy_processor(
            Qwen2VLConfig(), hf_processor, video_config=video_config
        )
        video = _InMemoryVideo(np.zeros((4, 736, 1312, 3), dtype=np.uint8), fps=2.0)

        [(resized, _)] = asyncio.run(processor._preprocess_videos([video]))
        self.assertEqual(tuple(resized.shape[-2:]), (728, 1316))

    def test_cached_video_artifact_batch_forwards_image_factor_and_fingerprint(self):
        video_config = {
            "nframes": 4,
            "min_pixels": 4096,
            "max_pixels": 2088960,
            "total_pixels": 300_000_000,
        }
        for hf_config, hf_processor, expected_factor, expected_hw in (
            (Qwen3VLConfig(), _make_qwen3_vl_processor(), 32, (736, 1312)),
            (Qwen2VLConfig(), _make_qwen2_vl_processor(), 28, (728, 1316)),
        ):
            with self.subTest(model_type=hf_config.model_type):
                processor = self._make_legacy_processor(
                    hf_config, hf_processor, video_config=video_config
                )
                self.assertEqual(
                    processor.preprocess_fingerprint_payload()["video_image_factor"],
                    expected_factor,
                )

                seen_factors = []
                seen_shapes = []
                orig_preprocess = qwen_vl.preprocess_video_sync

                def spy_preprocess(*args, **kwargs):
                    seen_factors.append(kwargs.get("image_factor"))
                    frames, meta = orig_preprocess(*args, **kwargs)
                    seen_shapes.append(tuple(frames.shape[-2:]))
                    return frames, meta

                entry = MediaArtifactInput(
                    content_digest="sha256:" + "0" * 64,
                    artifact_key="sha256:" + "1" * 64,
                    modality=Modality.VIDEO,
                    media=_InMemoryVideo(
                        np.zeros((4, 736, 1312, 3), dtype=np.uint8), fps=2.0
                    ),
                )
                with patch.object(qwen_vl, "preprocess_video_sync", spy_preprocess):
                    artifacts = processor._prepare_video_artifact_batch(
                        [entry], hf_processor
                    )

                self.assertEqual(len(artifacts), 1)
                self.assertEqual(seen_factors, [expected_factor])
                self.assertEqual(seen_shapes, [expected_hw])

    def test_preprocess_videos_sync_forwards_image_factor(self):
        seen = []

        def fake_preprocess(
            video,
            *,
            image_factor=IMAGE_FACTOR,
            video_config=None,
            retry_on_cpu_after_gpu_oom=False,
        ):
            seen.append((video, image_factor, video_config, retry_on_cpu_after_gpu_oom))
            return video, None

        with patch.object(qwen_vl, "preprocess_video_sync", fake_preprocess):
            preprocess_videos_sync(["v1"], {"nframes": 4}, True, image_factor=32)

        self.assertEqual(seen, [("v1", 32, {"nframes": 4}, True)])

    def test_preprocess_video_forwards_image_factor_including_deferred_retry(self):
        seen = []

        def fake_preprocess(
            video,
            *,
            image_factor=IMAGE_FACTOR,
            video_config=None,
            retry_on_cpu_after_gpu_oom=False,
            defer_cpu_retry=False,
        ):
            seen.append(
                (
                    video,
                    image_factor,
                    video_config,
                    retry_on_cpu_after_gpu_oom,
                    defer_cpu_retry,
                )
            )
            if video == "v1":
                return DeferredVideoRetry(
                    reader="v1_retry",
                    indices=np.array([0]),
                    total_frames=1,
                    fps=2.0,
                )
            return video, {"fps": 2.0}

        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as io_executor,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as cpu_executor,
            get_resources().override(cpu_video_executor=cpu_executor),
            patch.object(qwen_vl, "preprocess_video_sync", fake_preprocess),
        ):
            out = asyncio.run(
                qwen_vl.preprocess_video(
                    ["v1", "v2"],
                    io_executor,
                    image_factor=32,
                    video_config={"nframes": 4},
                    retry_on_cpu_after_gpu_oom=True,
                )
            )

        self.assertEqual(
            [
                item[0].reader if isinstance(item[0], DeferredVideoRetry) else item[0]
                for item in out
            ],
            ["v1_retry", "v2"],
        )
        self.assertEqual([entry[1] for entry in seen], [32, 32, 32])
        self.assertTrue(all(entry[4] for entry in seen))

    def test_token_space_non_qwen3_vl_route_resolves_image_factor(self):
        """Token-space fallback (e.g. Qwen3-Omni-MoE vs Qwen2-VL) passes the
        resolved image_factor to preprocess_video_sync instead of hardcoded 28."""

        class _StopAfterPreprocess(Exception):
            pass

        omni_cfg = Qwen3OmniMoeConfig()
        omni_cfg.thinker_config.vision_start_token_id = 2
        omni_cfg.thinker_config.vision_end_token_id = 3
        for hf_config, hf_processor, expected_factor in (
            (omni_cfg, _make_qwen3_vl_processor(), 32),
            (Qwen2VLConfig(), _make_qwen2_vl_processor(), 28),
        ):
            with self.subTest(model_type=hf_config.model_type):
                strategy = QwenTokenSpaceProcessStrategy(hf_config, hf_processor)
                seen_factors = []

                def stop_after_preprocess(
                    video,
                    *,
                    image_factor=IMAGE_FACTOR,
                    video_config=None,
                    retry_on_cpu_after_gpu_oom=False,
                ):
                    seen_factors.append(image_factor)
                    raise _StopAfterPreprocess

                with patch.object(
                    token_space_qwen_vl,
                    "preprocess_video_sync",
                    stop_after_preprocess,
                ):
                    with self.assertRaises(_StopAfterPreprocess):
                        strategy.process_video(
                            _InMemoryVideo(np.zeros((4, 64, 64, 3), dtype=np.uint8)),
                            hf_processor,
                            {},
                        )

                self.assertEqual(seen_factors, [expected_factor])

    def test_encoder_preprocessor_passes_resolved_image_factor_for_qwen(self):
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")

        for hf_config, video_processor, expected_factor in (
            (Qwen3VLConfig(), Qwen3VLVideoProcessor(patch_size=16, merge_size=2), 32),
            (Qwen2VLConfig(), Qwen2VLVideoProcessor(patch_size=14, merge_size=2), 28),
        ):
            with self.subTest(model_type=hf_config.model_type):
                model_config = SimpleNamespace(hf_config=hf_config)

                def fake_load(self_obj):
                    self_obj.image_processor = None
                    self_obj.video_processor = video_processor
                    self_obj.audio_processor = None

                with patch.object(EncoderPreprocessor, "_load_mm_processor", fake_load):
                    preprocessor = EncoderPreprocessor(
                        server_args,
                        model_config,
                        EncoderMediaProcessorConfig(),
                    )
                self.addCleanup(preprocessor.preproc_executor.shutdown, wait=True)
                self.addCleanup(preprocessor.io_executor.shutdown, wait=True)

                seen_factors = []

                async def fake_preprocess_video(
                    videos,
                    io_executor,
                    *,
                    image_factor=IMAGE_FACTOR,
                    video_config=None,
                ):
                    self.assertIs(io_executor, preprocessor.io_executor)
                    seen_factors.append(image_factor)
                    return [(v, {"fps": 2.0}) for v in videos]

                video = _InMemoryVideo(np.zeros((4, 64, 64, 3), dtype=np.uint8))

                async def run_with_cf():
                    cf = concurrent.futures.Future()
                    cf.set_result(video)
                    with (
                        patch.object(
                            preprocessor,
                            "_submit_data_loading_tasks",
                            return_value=([cf], []),
                        ),
                        patch(
                            "sglang.srt.disaggregation.encoder.preprocessor.preprocess_video",
                            fake_preprocess_video,
                        ),
                    ):
                        return await preprocessor._flatten_and_load_videos(
                            ["dummy.mp4"]
                        )

                asyncio.run(run_with_cf())
                self.assertEqual(seen_factors, [expected_factor])


if __name__ == "__main__":
    unittest.main()
