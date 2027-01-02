"""Unit tests for multi-turn video preprocess caching via MediaArtifactCacheMixin."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import asyncio
import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

try:
    import av
except ImportError:
    av = None
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2_5_VLProcessor,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.mm_schedule import _frame_group_item
from sglang.srt.managers.mm_utils import (
    plan_shm_feature_bytes,
    wrap_cached_shm_features,
)
from sglang.srt.multimodal.cache import preprocess_cache as cache_module
from sglang.srt.multimodal.cache import (
    snapshot_media,
)
from sglang.srt.multimodal.media_artifacts import base as media_artifacts_base
from sglang.srt.multimodal.media_artifacts.base import _ClaimedMiss
from sglang.srt.multimodal.media_io import VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    has_packed_pixel_patches,
    materialize_pixel_features,
)
from sglang.srt.multimodal.processors import qwen_vl as qwen_vl_module
from sglang.srt.multimodal.processors.qwen_vl import (
    QwenVLImagePreprocessArtifact,
    QwenVLImageProcessor,
)
from sglang.srt.multimodal.transport.paired_shm_cache import (
    CachedShmFeatureRef,
    ShmFeatureReceiverCache,
    ShmFeatureSenderCache,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import video_decoder
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_packed_pixel_cache import (  # noqa: E402
    _QWEN2_MEAN,
    _QWEN2_STD,
    _QWEN3_MEAN,
    _QWEN3_STD,
    _CaptureVisual,
    _Qwen2VLHarness,
    _Qwen3VLHarness,
    _Qwen25VLHarness,
    _TransformersHarness,
)


def _make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "<|endoftext|>": 0,
        "<|vision_start|>": 1,
        "<|vision_end|>": 2,
        "<|image_pad|>": 3,
        "<|video_pad|>": 4,
        "Describe": 5,
        "video": 6,
        "and": 7,
        "image": 8,
        "Followup": 9,
        "question": 10,
    }
    for i in range(0, 60):
        vocab[f"<{i / 10:.1f} seconds>"] = 20 + i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    fast.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|video_pad|>",
            ]
        }
    )
    return fast


def _make_qwen_config(model_type: str, patch_size: int) -> SimpleNamespace:
    arch = (
        "Qwen2_5_VLForConditionalGeneration"
        if model_type == "qwen2_5_vl"
        else "Qwen3VLForConditionalGeneration"
    )
    vision = SimpleNamespace(
        patch_size=patch_size,
        spatial_merge_size=2,
        temporal_patch_size=2,
        tokens_per_second=2,
        hidden_size=128,
        embed_dim=128,
    )
    values = {
        "model_type": model_type,
        "architectures": [arch],
        "vision_start_token_id": 1,
        "vision_end_token_id": 2,
        "image_token_id": 3,
        "video_token_id": 4,
        "vision_config": vars(vision),
    }
    return SimpleNamespace(
        model_type=model_type,
        architectures=values["architectures"],
        vision_start_token_id=1,
        vision_end_token_id=2,
        image_token_id=3,
        video_token_id=4,
        vision_config=vision,
        to_dict=lambda: values,
    )


def _make_hf_qwen_processor(
    *, model_type: str, patch_size: int, mean: list[float], std: list[float]
):
    tokenizer = _make_tokenizer()
    qwen3 = model_type.startswith("qwen3")
    factor = patch_size * 2
    ip = Qwen2VLImageProcessor(
        patch_size=patch_size,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=mean,
        image_std=std,
        size={"shortest_edge": 4 * factor**2, "longest_edge": 16384 * 28 * 28},
    )
    vp_cls = Qwen3VLVideoProcessor if qwen3 else Qwen2VLVideoProcessor
    vp = vp_cls(
        patch_size=patch_size,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=mean,
        image_std=std,
    )
    if qwen3:
        return Qwen3VLProcessor(
            image_processor=ip, tokenizer=tokenizer, video_processor=vp
        )
    if model_type == "qwen2_5_vl":
        return Qwen2_5_VLProcessor(
            image_processor=ip, tokenizer=tokenizer, video_processor=vp
        )
    return Qwen2VLProcessor(image_processor=ip, tokenizer=tokenizer, video_processor=vp)


def _make_mp4_bytes(
    *,
    num_frames: int = 24,
    height: int = 96,
    width: int = 128,
    fps: int = 8,
    seed: int = 0,
) -> bytes:
    """Create a real encoded MP4 in memory via PyAV or ffmpeg."""
    if av is not None:
        buf = io.BytesIO()
        rows, cols = np.mgrid[0:height, 0:width]
        with av.open(buf, "w", format="mp4") as container:
            stream = container.add_stream("mpeg4", rate=fps)
            stream.height, stream.width, stream.pix_fmt = height, width, "yuv420p"
            for idx in range(num_frames):
                frame = np.stack(
                    [
                        (rows * 2 + idx * 7 + seed * 13) % 256,
                        (cols * 3 + idx * 5 + seed * 17) % 256,
                        (rows + cols + idx * 11 + seed * 19) % 256,
                    ],
                    axis=-1,
                ).astype(np.uint8)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, "rgb24")))
            container.mux(stream.encode())
        return buf.getvalue()

    if shutil.which("ffmpeg") is None:
        raise unittest.SkipTest("Neither PyAV nor ffmpeg is available")
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "clip.mp4"
        duration = max(1, num_frames // fps)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration={duration}:size={width}x{height}:rate={fps}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(out),
            ],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out.read_bytes()


def _make_jpeg_bytes(seed: int = 0) -> bytes:
    arr = np.zeros((96, 96, 3), dtype=np.uint8)
    arr[:, :, 0] = (np.arange(96)[:, None] * 2 + seed * 11) % 256
    arr[:, :, 1] = (np.arange(96)[None, :] * 2 + seed * 17) % 256
    arr[:, :, 2] = (seed * 37) % 256
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _assert_bitwise_equal(tc: unittest.TestCase, a: torch.Tensor, b: torch.Tensor):
    tc.assertEqual(a.shape, b.shape)
    tc.assertEqual(a.dtype, b.dtype)
    tc.assertTrue(
        torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


class _InMemoryVideo(VideoDecoderWrapper):
    def __init__(self, frames: np.ndarray, fps: float = 8.0):
        self._frames = frames
        self._fps = fps
        self.closed = False

    def __len__(self):
        return len(self._frames)

    def __getitem__(self, idx):
        return self._frames[idx]

    @property
    def avg_fps(self) -> float:
        return self._fps

    @property
    def decodes_on_cuda(self) -> bool:
        return False

    def get_frames_as_tensor(self, indices):
        return torch.from_numpy(self._frames[indices].copy())

    def close(self):
        self.closed = True


class _PyAVVideoDecoder(_InMemoryVideo):
    """decode real mp4 bytes/paths via pyav when libtorchcodec is unavailable on cpu ci"""

    def __init__(self, source, device: str = "cpu", num_decode_threads: int = 0):
        del device, num_decode_threads
        stream_src = io.BytesIO(source) if isinstance(source, bytes) else source
        with av.open(stream_src) as container:
            vstream = container.streams.video[0]
            fps = float(vstream.average_rate or 8.0)
            frames = np.stack(
                [f.to_ndarray(format="rgb24") for f in container.decode(video=0)],
                axis=0,
            )
        super().__init__(frames, fps=fps)


class TestVideoPreprocessCache(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.mp4_a = _make_mp4_bytes(num_frames=24, height=96, width=128, fps=8, seed=1)
        cls.mp4_b = _make_mp4_bytes(num_frames=24, height=96, width=128, fps=8, seed=2)
        cls.jpeg_a = _make_jpeg_bytes(seed=3)
        cls._native_decoder_available = False
        try:
            with VideoDecoderWrapper(cls.mp4_a, device="cpu") as probe:
                _ = len(probe)
            cls._native_decoder_available = True
        except Exception:
            cls._native_decoder_available = False

    def setUp(self):
        super().setUp()
        if not self._native_decoder_available:
            if av is None:
                self.skipTest(
                    "Neither native VideoDecoderWrapper nor PyAV is available"
                )
            p = patch(
                "sglang.srt.multimodal.media_io.VideoDecoderWrapper",
                _PyAVVideoDecoder,
            )
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        reset_context()

    def _build_processor(
        self,
        *,
        model_type: str = "qwen3_vl",
        patch_size: int = 16,
        mean: list[float] = _QWEN3_MEAN,
        std: list[float] = _QWEN3_STD,
        cache_mb: int = 64,
        admission: str = "reuse",
        video_config: dict | None = None,
        model_dtype: torch.dtype = torch.bfloat16,
        mm_decode_slots: int = 2,
    ) -> QwenVLImageProcessor:
        reset_context()
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={"video": dict(video_config)} if video_config else {},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=cache_mb,
            mm_preprocess_cache_admission=admission,
            mm_preprocessing_device="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
            mm_decode_slots=mm_decode_slots,
        )
        publish(server_args, role="test")
        hf = _make_hf_qwen_processor(
            model_type=model_type,
            patch_size=patch_size,
            mean=mean,
            std=std,
        )
        proc = QwenVLImageProcessor(
            _make_qwen_config(model_type, patch_size),
            server_args,
            hf,
            None,
            skip_mm_pool=True,
        )
        self.addCleanup(proc.shutdown)
        with patch(
            "sglang.srt.multimodal.processors.base_processor.is_cuda",
            return_value=False,
        ):
            proc.bind_model_dtype(model_dtype)
        return proc

    def test_video_snapshot_identity_across_forms_and_mutated_file(self):
        payload = self.mp4_a
        data_url = "data:video/mp4;base64," + base64.b64encode(payload).decode()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "clip.mp4"
            path.write_bytes(payload)
            snaps = [
                snapshot_media(payload, modality=Modality.VIDEO),
                snapshot_media(data_url, modality=Modality.VIDEO),
                snapshot_media(str(path), modality=Modality.VIDEO),
                snapshot_media(f"file://{path}", modality=Modality.VIDEO),
                snapshot_media(VideoData(url=str(path)), modality=Modality.VIDEO),
                snapshot_media({"video": str(path)}, modality=Modality.VIDEO),
            ]
            self.assertEqual(len({s.content_digest for s in snaps}), 1)
            path.write_bytes(self.mp4_b)
            mutated = snapshot_media(str(path), modality=Modality.VIDEO)
            self.assertNotEqual(mutated.content_digest, snaps[0].content_digest)

        # Pre-decoded frame sequences and tensors commit to content, shape, and dtype.
        f1 = [Image.new("RGB", (8, 8), (1, 2, 3)), Image.new("RGB", (8, 8), (4, 5, 6))]
        f2 = [Image.new("RGB", (8, 8), (1, 2, 3)), Image.new("RGB", (8, 8), (4, 5, 7))]
        self.assertNotEqual(
            snapshot_media(f1, modality=Modality.VIDEO).content_digest,
            snapshot_media(f2, modality=Modality.VIDEO).content_digest,
        )

    def test_video_artifact_key_completeness_prevents_silent_collisions(self):
        proc = self._build_processor(
            cache_mb=64, video_config={"fps": 2.0, "max_frames": 16}
        )
        digest = snapshot_media(self.mp4_a, modality=Modality.VIDEO).content_digest
        base = proc._artifact_key(digest, self.mp4_a, modality=Modality.VIDEO)

        # Image and video modalities with identical bytes never share a key.
        self.assertNotEqual(
            base, proc._artifact_key(digest, self.mp4_a, modality=Modality.IMAGE)
        )

        # Every video-affecting knob must produce a distinct key.
        for knob in (
            {"fps": 4.0},
            {"max_frames": 8},
            {"min_frames": 6},
            {"nframes": 8},
            {"total_pixels": 64 * 28 * 28},
            {"min_pixels": 16 * 28 * 28},
            {"max_pixels": 256 * 28 * 28},
            {"resized_height": 112, "resized_width": 112},
        ):
            with self.subTest(knob=knob):
                vd = VideoData(url="clip.mp4", preprocess_kwargs=knob)
                self.assertNotEqual(
                    base, proc._artifact_key(digest, vd, modality=Modality.VIDEO)
                )

        # Mutating video_config or switching decoder backend changes the key.
        proc.video_config = {"fps": 4.0, "max_frames": 16}
        self.assertNotEqual(
            base, proc._artifact_key(digest, self.mp4_a, modality=Modality.VIDEO)
        )
        proc.video_config = {"fps": 2.0, "max_frames": 16}
        alt_backend = (
            "decord" if video_decoder._BACKEND == "torchcodec" else "torchcodec"
        )
        with patch.object(video_decoder, "_BACKEND", alt_backend):
            self.assertNotEqual(
                base, proc._artifact_key(digest, self.mp4_a, modality=Modality.VIDEO)
            )

    def test_multiturn_mp4_hits_cache_and_matches_uncached_bitwise_across_models(self):
        prompt1 = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        prompt2 = "Followup <|vision_start|><|video_pad|><|vision_end|> question"
        video_cfg = {"fps": 2.0, "max_frames": 6, "max_pixels": 64 * 28 * 28}
        cases = [
            ("qwen2_vl", 14, _QWEN2_MEAN, _QWEN2_STD, torch.bfloat16, _Qwen2VLHarness),
            (
                "qwen2_5_vl",
                14,
                _QWEN2_MEAN,
                _QWEN2_STD,
                torch.bfloat16,
                _Qwen25VLHarness,
            ),
            ("qwen3_vl", 16, _QWEN3_MEAN, _QWEN3_STD, torch.bfloat16, _Qwen3VLHarness),
            (
                "qwen3_5_moe",
                16,
                _QWEN3_MEAN,
                _QWEN3_STD,
                torch.float32,
                _Qwen3VLHarness,
            ),
        ]
        for model_type, patch_size, mean, std, model_dtype, model_cls in cases:
            with self.subTest(model_type=model_type, dtype=model_dtype):
                uncached = self._build_processor(
                    model_type=model_type,
                    patch_size=patch_size,
                    mean=mean,
                    std=std,
                    cache_mb=0,
                    video_config=video_cfg,
                    model_dtype=model_dtype,
                )
                ref1 = asyncio.run(
                    uncached.process_mm_data_async(
                        [],
                        prompt1,
                        GenerateReqInput(text=prompt1, video_data=[self.mp4_a]),
                    )
                )

                cached = self._build_processor(
                    model_type=model_type,
                    patch_size=patch_size,
                    mean=mean,
                    std=std,
                    cache_mb=64,
                    admission="all",
                    video_config=video_cfg,
                    model_dtype=model_dtype,
                )
                with patch.object(
                    qwen_vl_module,
                    "preprocess_video_sync",
                    wraps=qwen_vl_module.preprocess_video_sync,
                ) as decode_spy:
                    turn1 = asyncio.run(
                        cached.process_mm_data_async(
                            [],
                            prompt1,
                            GenerateReqInput(text=prompt1, video_data=[self.mp4_a]),
                        )
                    )
                    turn2 = asyncio.run(
                        cached.process_mm_data_async(
                            [],
                            prompt2,
                            GenerateReqInput(text=prompt2, video_data=[self.mp4_a]),
                        )
                    )

                # MP4 decoded exactly once across both turns.
                self.assertEqual(decode_spy.call_count, 1)
                self.assertEqual(cached.mm_preprocess_cache.hits, 1)
                self.assertEqual(cached.mm_preprocess_cache.misses, 1)

                # Structural parity with uncached output.
                self.assertEqual(turn1.input_ids, ref1.input_ids)
                self.assertEqual(turn1.causal_media_prefix, ref1.causal_media_prefix)
                self.assertEqual(len(turn1.mm_items), 1)
                self.assertEqual(turn1.mm_items[0].offsets, ref1.mm_items[0].offsets)
                self.assertTrue(
                    torch.equal(
                        turn1.mm_items[0].model_specific_data["video_grid_thw"],
                        ref1.mm_items[0].model_specific_data["video_grid_thw"],
                    )
                )
                self.assertTrue(
                    torch.equal(turn1.mrope_positions, ref1.mrope_positions)
                )
                self.assertTrue(
                    torch.equal(turn1.mrope_position_delta, ref1.mrope_position_delta)
                )
                if model_type == "qwen2_5_vl":
                    self.assertTrue(
                        torch.equal(
                            turn1.mm_items[0].model_specific_data["second_per_grid_ts"],
                            ref1.mm_items[0].model_specific_data["second_per_grid_ts"],
                        )
                    )

                # Compact uint8 storage: 2x smaller than BF16, 4x smaller than FP32.
                item1, item2 = turn1.mm_items[0], turn2.mm_items[0]
                self.assertEqual(item1.feature.dtype, torch.uint8)
                self.assertTrue(has_packed_pixel_patches(item1))
                expected_ratio = 4 if model_dtype == torch.float32 else 2
                self.assertEqual(
                    ref1.mm_items[0].feature.nbytes // item1.feature.nbytes,
                    expected_ratio,
                )

                # Multi-turn hit preserves exact identity, grid, and pixels.
                self.assertEqual(item1.identity, item2.identity)
                self.assertEqual(item1.pad_values, item2.pad_values)
                _assert_bitwise_equal(self, item1.feature, item2.feature)

                # Unpacking through both materialize_pixel_features and real model
                # consumers matches uncached BF16/FP32 bit-for-bit.
                unpacked = materialize_pixel_features(
                    [item1], device=torch.device("cpu"), dtype=model_dtype
                )
                _assert_bitwise_equal(self, unpacked, ref1.mm_items[0].feature)
                if model_dtype == torch.bfloat16:
                    model_out = model_cls(_CaptureVisual()).get_video_feature([item2])
                    _assert_bitwise_equal(self, model_out, ref1.mm_items[0].feature)

        # Also verify TransformersMultiModalForCausalLM strips internal keys on video.
        captured_kwargs: dict = {}

        def _capture_video_encoder(pixel_values_videos, **kwargs):
            captured_kwargs.update(kwargs)
            return pixel_values_videos

        tf_harness = _TransformersHarness(_capture_video_encoder)
        q3 = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config=video_cfg,
            model_dtype=torch.bfloat16,
        )
        q3_out = asyncio.run(
            q3.process_mm_data_async(
                [], prompt1, GenerateReqInput(text=prompt1, video_data=[self.mp4_a])
            )
        )
        tf_out = tf_harness.get_video_feature(q3_out.mm_items)
        self.assertEqual(tf_out.dtype, torch.bfloat16)
        self.assertNotIn(PACKED_PIXEL_PATCHES_KEY, captured_kwargs)
        self.assertIn("video_grid_thw", captured_kwargs)

    def test_changing_fps_and_max_frames_misses_cleanly(self):
        prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        low_cfg = {"fps": 1.0, "max_frames": 4, "max_pixels": 64 * 28 * 28}
        high_cfg = {"fps": 4.0, "max_frames": 12, "max_pixels": 64 * 28 * 28}
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config=dict(low_cfg),
        )
        with patch.object(
            qwen_vl_module,
            "preprocess_video_sync",
            wraps=qwen_vl_module.preprocess_video_sync,
        ) as decode_spy:
            out_low = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            proc.video_config = dict(high_cfg)
            out_high = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            proc.video_config = dict(low_cfg)
            out_low_hit = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            # Per-item request kwargs also produce distinct cache keys (no collision).
            req_kw = VideoData(
                url=self.mp4_a, preprocess_kwargs={"fps": 1.0, "max_frames": 4}
            )
            out_req_kw = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[req_kw])
                )
            )

        self.assertEqual(decode_spy.call_count, 3)
        self.assertEqual(len(proc.mm_preprocess_cache), 3)
        self.assertNotEqual(out_low.input_ids, out_high.input_ids)
        self.assertNotEqual(out_low.mm_items[0].identity, out_high.mm_items[0].identity)
        self.assertEqual(out_low.mm_items[0].identity, out_low_hit.mm_items[0].identity)
        self.assertEqual(out_low.input_ids, out_low_hit.input_ids)
        self.assertNotEqual(
            out_low.mm_items[0].identity, out_req_kw.mm_items[0].identity
        )

    def test_zero_hit_single_turn_video_retains_zero_bytes_under_reuse(self):
        prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="reuse",
            video_config={"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28},
        )
        with patch.object(
            qwen_vl_module,
            "preprocess_video_sync",
            wraps=qwen_vl_module.preprocess_video_sync,
        ) as decode_spy:
            t1_a = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            t1_b = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_b])
                )
            )
            self.assertEqual(proc.mm_preprocess_cache.current_size_bytes, 0)
            self.assertEqual(len(proc.mm_preprocess_cache), 0)
            self.assertEqual(proc.mm_preprocess_cache.declined, 2)
            self.assertEqual(t1_a.mm_items[0].feature.dtype, torch.uint8)
            self.assertEqual(t1_b.mm_items[0].feature.dtype, torch.uint8)

            # Second sight of mp4_a retains it; third sight hits with 0 decodes.
            t2_a = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            self.assertEqual(len(proc.mm_preprocess_cache), 1)
            self.assertEqual(decode_spy.call_count, 3)

            t3_a = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            self.assertEqual(decode_spy.call_count, 3)
            self.assertEqual(proc.mm_preprocess_cache.hits, 1)
            self.assertEqual(t1_a.mm_items[0].identity, t2_a.mm_items[0].identity)
            self.assertEqual(t2_a.mm_items[0].identity, t3_a.mm_items[0].identity)

    def test_oversized_video_skips_cleanly_without_evicting_live_entries(self):
        prompt_img = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        prompt_vid = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=1,
            admission="all",
            video_config={"nframes": 8, "max_pixels": 256 * 28 * 28},
        )
        # Seed a live image entry in the cache.
        img_out = asyncio.run(
            proc.process_mm_data_async(
                [self.jpeg_a],
                prompt_img,
                GenerateReqInput(text=prompt_img, image_data=[self.jpeg_a]),
            )
        )
        self.assertEqual(len(proc.mm_preprocess_cache), 1)
        seeded_bytes = proc.mm_preprocess_cache.current_size_bytes
        seeded_key = next(iter(proc.mm_preprocess_cache._entries))

        # Tight budget: live image fits, and video falls in (50%, 100%) of budget so it
        # must skip cleanly in BOTH preprocess cache and paired SHM sender without eviction.
        tight_budget = max(seeded_bytes * 4, 3 * 1024 * 1024)
        proc.mm_preprocess_cache.max_size_bytes = tight_budget
        frames = np.full((8, 128, 128, 3), 120, dtype=np.uint8)
        with patch(
            "sglang.srt.multimodal.media_artifacts.base.load_video",
            return_value=_InMemoryVideo(frames, fps=8.0),
        ):
            out = asyncio.run(
                proc.process_mm_data_async(
                    [],
                    prompt_vid,
                    GenerateReqInput(text=prompt_vid, video_data=[b"big-video"]),
                )
            )
        video_nbytes = out.mm_items[0].feature.nbytes
        self.assertGreater(video_nbytes, proc.max_artifact_cache_bytes(Modality.VIDEO))
        self.assertLess(video_nbytes, tight_budget)
        self.assertEqual(proc.mm_preprocess_cache.evictions, 0)
        self.assertIn(seeded_key, proc.mm_preprocess_cache)
        self.assertEqual(len(proc.mm_preprocess_cache), 1)

        with tempfile.TemporaryDirectory() as shm_dir:
            sender = ShmFeatureSenderCache(
                max_budget_bytes=tight_budget,
                admission="all",
                preprocess_cache=proc.mm_preprocess_cache,
                shm_dir=shm_dir,
                min_tensor_bytes=1,
                async_remove=False,
                run_startup_reclaim=False,
            )
            self.addCleanup(sender.shutdown)
            with patch(
                "sglang.srt.managers.mm_utils._uses_shm_transport", return_value=True
            ):
                img_leases = []
                wrap_cached_shm_features(
                    SimpleNamespace(mm_inputs=img_out),
                    shm_cache_sender=sender,
                    shm_cache_leases=img_leases,
                )
                for lease in img_leases:
                    lease.release()
                self.assertEqual(sender.stats()["entries"], 1)
                self.assertEqual(sender.stats()["promotions"], 1)

                # Planner must not assume the oversized video promotes across a batch.
                assumed_promoted: dict = {}
                assumed_seen: set = set()
                planned1 = plan_shm_feature_bytes(
                    SimpleNamespace(mm_inputs=out),
                    shm_cache_sender=sender,
                    assumed_promoted=assumed_promoted,
                    assumed_seen=assumed_seen,
                )
                planned2 = plan_shm_feature_bytes(
                    SimpleNamespace(mm_inputs=out),
                    shm_cache_sender=sender,
                    assumed_promoted=assumed_promoted,
                    assumed_seen=assumed_seen,
                )
                self.assertEqual(planned1, video_nbytes)
                self.assertEqual(planned2, video_nbytes)
                self.assertEqual(assumed_promoted, {})

                # Sender skips promoting the oversized video and preserves the live image.
                vid_leases = []
                wrap_cached_shm_features(
                    SimpleNamespace(mm_inputs=out),
                    shm_cache_sender=sender,
                    shm_cache_leases=vid_leases,
                )
                self.assertEqual(vid_leases, [])
                self.assertIsInstance(out.mm_items[0].feature, torch.Tensor)
                self.assertEqual(sender.stats()["evictions"], 0)
                self.assertEqual(sender.stats()["entries"], 1)
                self.assertGreaterEqual(sender.stats()["skips_over_budget"], 1)

        # Oversized CUDA feature must yield cache_value() is None (no featureless stub).
        class _FakeCudaTensor(torch.Tensor):
            @property
            def device(self):
                return torch.device("cuda", 0)

        fake_cuda = torch.zeros((4, 8), dtype=torch.uint8).as_subclass(_FakeCudaTensor)
        art = QwenVLImagePreprocessArtifact(
            content_digest="sha256:" + "0" * 64,
            artifact_key="k",
            feature_hash=1,
            feature=fake_cuda,
            model_specific_data={"video_grid_thw": torch.tensor([[1, 2, 2]])},
            cache_feature=None,
        )
        self.assertIsNone(art.cache_value())

    def test_mixed_image_and_video_multiturn_caches_both_and_matches_uncached(self):
        prompt = (
            "Describe <|vision_start|><|image_pad|><|vision_end|> and "
            "<|vision_start|><|video_pad|><|vision_end|>"
        )
        video_cfg = {"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28}
        uncached = self._build_processor(
            model_type="qwen3_vl", cache_mb=0, video_config=video_cfg
        )
        ref = asyncio.run(
            uncached.process_mm_data_async(
                [self.jpeg_a],
                prompt,
                GenerateReqInput(
                    text=prompt, image_data=[self.jpeg_a], video_data=[self.mp4_a]
                ),
            )
        )
        cached = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config=video_cfg,
        )
        with patch.object(
            qwen_vl_module,
            "preprocess_video_sync",
            wraps=qwen_vl_module.preprocess_video_sync,
        ) as decode_spy:
            t1 = asyncio.run(
                cached.process_mm_data_async(
                    [self.jpeg_a],
                    prompt,
                    GenerateReqInput(
                        text=prompt, image_data=[self.jpeg_a], video_data=[self.mp4_a]
                    ),
                )
            )
            t2 = asyncio.run(
                cached.process_mm_data_async(
                    [self.jpeg_a],
                    prompt,
                    GenerateReqInput(
                        text=prompt, image_data=[self.jpeg_a], video_data=[self.mp4_a]
                    ),
                )
            )

        self.assertEqual(decode_spy.call_count, 1)
        self.assertEqual(len(cached.mm_preprocess_cache), 2)
        self.assertEqual(cached.mm_preprocess_cache.hits, 2)
        self.assertEqual(t1.input_ids, ref.input_ids)
        self.assertEqual(t1.input_ids, t2.input_ids)
        self.assertTrue(torch.equal(t1.mrope_positions, ref.mrope_positions))
        self.assertEqual(
            [it.identity for it in t1.mm_items], [it.identity for it in t2.mm_items]
        )

    def test_concurrent_singleflight_and_decoder_cleanup_on_failure(self):
        prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config={"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28},
            mm_decode_slots=1,
        )
        both_probed = threading.Barrier(2, timeout=10)
        orig_snapshot = proc.snapshot_media_source
        decoders_created: list[_InMemoryVideo] = []
        decode_count = 0

        def synced_snapshot(source, modality):
            both_probed.wait()
            return orig_snapshot(source, modality)

        def fake_load_video(data, use_gpu=False):
            nonlocal decode_count
            if data == b"corrupt-video":
                raise ValueError("corrupt mp4")
            decode_count += 1
            vid = _InMemoryVideo(np.full((8, 64, 64, 3), 42, dtype=np.uint8), fps=4.0)
            decoders_created.append(vid)
            return vid

        async def run_concurrent():
            return await asyncio.gather(
                proc.process_mm_data_async(
                    [],
                    prompt,
                    GenerateReqInput(text=prompt, video_data=[b"shared-mp4"]),
                ),
                proc.process_mm_data_async(
                    [],
                    prompt,
                    GenerateReqInput(text=prompt, video_data=[b"shared-mp4"]),
                ),
            )

        with (
            patch.object(proc, "snapshot_media_source", synced_snapshot),
            patch(
                "sglang.srt.multimodal.media_artifacts.base.load_video",
                side_effect=fake_load_video,
            ),
        ):
            r1, r2 = asyncio.run(run_concurrent())

        self.assertEqual(decode_count, 1)
        self.assertEqual(proc.mm_preprocess_cache.singleflight_joins, 1)
        self.assertEqual(r1.mm_items[0].identity, r2.mm_items[0].identity)
        self.assertTrue(all(d.closed for d in decoders_created))
        self.assertFalse(proc.media_decode_slots.locked())

        # A failing sibling video closes opened decoders and leaves decode slots free.
        prompt2 = (
            "Describe <|vision_start|><|video_pad|><|vision_end|> and "
            "<|vision_start|><|video_pad|><|vision_end|>"
        )
        decoders_created.clear()
        with (
            patch(
                "sglang.srt.multimodal.media_artifacts.base.load_video",
                side_effect=fake_load_video,
            ),
            self.assertRaisesRegex(ValueError, "Could not decode video"),
        ):
            asyncio.run(
                proc.process_mm_data_async(
                    [],
                    prompt2,
                    GenerateReqInput(
                        text=prompt2, video_data=[b"ok-mp4", b"corrupt-video"]
                    ),
                )
            )
        self.assertTrue(all(d.closed for d in decoders_created))
        self.assertFalse(proc.media_decode_slots.locked())
        self.assertEqual(proc.mm_preprocess_cache.stats()["inflight"], 0)

    def test_flush_cache_and_paired_shm_cache_video_reuse(self):
        prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="reuse",
            video_config={"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28},
        )
        with tempfile.TemporaryDirectory() as shm_dir:
            sender = ShmFeatureSenderCache(
                max_budget_bytes=32 << 20,
                admission="reuse",
                preprocess_cache=proc.mm_preprocess_cache,
                shm_dir=shm_dir,
                min_tensor_bytes=1,
                async_remove=False,
                run_startup_reclaim=False,
            )
            self.addCleanup(sender.shutdown)
            proc.mm_preprocess_cache.register_clear_hook(
                lambda: sender.clear(drain=True)
            )
            receiver = ShmFeatureReceiverCache(
                max_bytes=32 << 20, shm_dir=shm_dir, async_remove=False
            )
            self.addCleanup(receiver.clear)

            def dispatch(out):
                leases = []
                obj = SimpleNamespace(mm_inputs=out)
                with patch(
                    "sglang.srt.managers.mm_utils._uses_shm_transport",
                    return_value=True,
                ):
                    wrap_cached_shm_features(
                        obj, shm_cache_sender=sender, shm_cache_leases=leases
                    )
                return leases

            # Turn 1 (reuse): 0 bytes retained, 0 SHM promotions.
            t1 = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            ref_pixels = t1.mm_items[0].feature.clone()
            l1 = dispatch(t1)
            self.assertEqual(len(proc.mm_preprocess_cache), 0)
            self.assertEqual(sender.stats()["promotions"], 0)
            self.assertIsInstance(t1.mm_items[0].feature, torch.Tensor)
            for lease in l1:
                lease.release()

            # Turn 2 (reuse): retained in preprocess cache and promoted once to /dev/shm.
            t2 = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            l2 = dispatch(t2)
            self.assertEqual(len(proc.mm_preprocess_cache), 1)
            self.assertEqual(sender.stats()["promotions"], 1)
            self.assertIsInstance(t2.mm_items[0].feature, CachedShmFeatureRef)
            resolved2 = receiver.resolve(t2.mm_items[0].feature)
            _assert_bitwise_equal(self, resolved2, ref_pixels)
            for lease in l2:
                lease.release()

            # Turn 3: preprocess cache hit AND paired /dev/shm hit (0 new writes).
            t3 = asyncio.run(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            l3 = dispatch(t3)
            self.assertEqual(proc.mm_preprocess_cache.hits, 1)
            self.assertEqual(sender.stats()["hits"], 1)
            self.assertEqual(sender.stats()["promotions"], 1)
            self.assertIsInstance(t3.mm_items[0].feature, CachedShmFeatureRef)
            resolved3 = receiver.resolve(t3.mm_items[0].feature)
            _assert_bitwise_equal(self, resolved3, ref_pixels)
            self.assertEqual(receiver.stats()["hits"], 1)
            for lease in l3:
                lease.release()

            # /flush_cache clears preprocess cache, trims host heap, and unlinks SHM files.
            with patch.object(cache_module, "_trim_host_heap") as trim_spy:
                proc.clear_preprocess_cache()
            trim_spy.assert_called_once_with(blocking=True)
            self.assertEqual(proc.mm_preprocess_cache.current_size_bytes, 0)
            self.assertEqual(len(proc.mm_preprocess_cache), 0)
            self.assertEqual(sender.stats()["entries"], 0)
            self.assertEqual(os.listdir(shm_dir), [])

    def test_chunked_video_frame_group_preserves_packed_lut_and_matches_whole_clip(
        self,
    ):
        prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        video_cfg = {"nframes": 8, "max_pixels": 64 * 28 * 28}
        uncached = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=0,
            video_config=video_cfg,
            model_dtype=torch.bfloat16,
        )
        cached = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config=video_cfg,
            model_dtype=torch.bfloat16,
        )
        ref = asyncio.run(
            uncached.process_mm_data_async(
                [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
            )
        )
        out = asyncio.run(
            cached.process_mm_data_async(
                [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
            )
        )
        item = out.mm_items[0]
        self.assertTrue(has_packed_pixel_patches(item))
        t = int(item.model_specific_data["video_grid_thw"][0, 0])
        self.assertEqual(t, 4)

        groups = [_frame_group_item(item, 0, 2), _frame_group_item(item, 2, 2)]
        for group in groups:
            self.assertTrue(has_packed_pixel_patches(group))
            self.assertIs(
                group.model_specific_data[PACKED_PIXEL_PATCHES_KEY],
                item.model_specific_data[PACKED_PIXEL_PATCHES_KEY],
            )

        harness = _Qwen3VLHarness(_CaptureVisual())
        whole_bf16 = harness.get_video_feature([item])
        chunked_bf16 = torch.cat(
            [harness.get_video_feature([g]) for g in groups], dim=0
        )
        _assert_bitwise_equal(self, whole_bf16, ref.mm_items[0].feature)
        _assert_bitwise_equal(self, chunked_bf16, whole_bf16)

    def test_single_worker_video_preprocess_runs_off_event_loop(self):
        prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config={"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28},
        )
        self.assertIsNone(proc.mm_processor_executor)
        decode_started = threading.Event()
        release_decode = threading.Event()
        decode_threads: list[threading.Thread] = []
        orig_preprocess = qwen_vl_module.preprocess_video_sync

        def blocking_preprocess(*args, **kwargs):
            decode_threads.append(threading.current_thread())
            decode_started.set()
            assert release_decode.wait(timeout=5)
            return orig_preprocess(*args, **kwargs)

        async def run():
            loop_thread = threading.current_thread()
            video_task = asyncio.create_task(
                proc.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[self.mp4_a])
                )
            )
            # Event loop must stay responsive while single-worker video decode blocks.
            ticks = 0
            while not decode_started.is_set():
                await asyncio.sleep(0.005)
                ticks += 1
                if ticks > 400:
                    raise TimeoutError("preprocess_video_sync never started")
            release_decode.set()
            result = await video_task
            return loop_thread, result

        with patch.object(
            qwen_vl_module, "preprocess_video_sync", side_effect=blocking_preprocess
        ):
            loop_thread, result = asyncio.run(run())

        self.assertEqual(len(decode_threads), 1)
        self.assertIsNot(decode_threads[0], loop_thread)
        self.assertEqual(len(result.mm_items), 1)

    def test_late_finishing_video_decoders_closed_on_probe_and_retry_failure(self):
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config={"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28},
        )

        def make_tracked_video(
            fill: int, done_event: threading.Event, sink: list[_InMemoryVideo]
        ) -> _InMemoryVideo:
            vid = _InMemoryVideo(np.full((4, 64, 64, 3), fill, dtype=np.uint8), fps=4.0)
            orig_close = vid.close

            def tracked_close():
                orig_close()
                done_event.set()

            vid.close = tracked_close
            sink.append(vid)
            return vid

        # 1. Probe path: video 0 fails while video 1 is still inside load_video.
        slow_entered, allow_slow_finish, slow_done = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        late_probe_decoders: list[_InMemoryVideo] = []

        def fake_load_video(data, use_gpu=False):
            if data == b"fail-fast":
                assert slow_entered.wait(timeout=5)
                raise ValueError("broken mp4")
            slow_entered.set()
            assert allow_slow_finish.wait(timeout=5)
            return make_tracked_video(10, slow_done, late_probe_decoders)

        with (
            patch(
                "sglang.srt.multimodal.media_artifacts.base.load_video",
                side_effect=fake_load_video,
            ),
            self.assertRaisesRegex(ValueError, "Could not decode video"),
        ):
            asyncio.run(
                proc.prepare_media_artifacts(
                    [b"fail-fast", b"slow-late"], modality=Modality.VIDEO
                )
            )
        allow_slow_finish.set()
        self.assertTrue(slow_done.wait(timeout=5))
        self.assertEqual(len(late_probe_decoders), 1)
        self.assertTrue(late_probe_decoders[0].closed)

        # 2. Retry-decode path (_compute_claimed_misses): claim 0 fails while claim 1 runs.
        retry_entered, allow_retry_finish, retry_done = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        late_retry_decoders: list[_InMemoryVideo] = []

        def fake_decode_snapshot(snapshot, modality):
            if snapshot.data == b"retry-fail":
                assert retry_entered.wait(timeout=5)
                raise ValueError("retry decode failed")
            retry_entered.set()
            assert allow_retry_finish.wait(timeout=5)
            return make_tracked_video(20, retry_done, late_retry_decoders)

        snap0 = snapshot_media(b"retry-fail", modality=Modality.VIDEO)
        snap1 = snapshot_media(b"retry-slow", modality=Modality.VIDEO)
        m0, m1 = proc.mm_preprocess_cache.lookup_or_claim_many(
            ["retry-k0", "retry-k1"], record_seen=False
        )
        claimed = [
            _ClaimedMiss(miss=m0, snapshot=snap0, media=None, retain=False),
            _ClaimedMiss(miss=m1, snapshot=snap1, media=None, retain=False),
        ]
        with (
            patch.object(
                proc, "decode_media_snapshot", side_effect=fake_decode_snapshot
            ),
            self.assertRaisesRegex(ValueError, "retry decode failed"),
        ):
            asyncio.run(proc._compute_cache_misses(claimed, {}, Modality.VIDEO))
        allow_retry_finish.set()
        self.assertTrue(retry_done.wait(timeout=5))
        self.assertEqual(len(late_retry_decoders), 1)
        self.assertTrue(late_retry_decoders[0].closed)

    def test_mixed_request_cancels_and_drains_video_when_image_fails(self):
        prompt = (
            "Describe <|vision_start|><|image_pad|><|vision_end|> and "
            "<|vision_start|><|video_pad|><|vision_end|>"
        )
        proc = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config={"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28},
        )
        video_started = asyncio.Event()
        video_cancelled = False
        video_drained = False
        video_preprocessed = False

        async def fake_prepare(media_data, *, modality=None, content_hashes=None):
            nonlocal video_cancelled, video_drained, video_preprocessed
            if modality == Modality.VIDEO:
                video_started.set()
                try:
                    await asyncio.sleep(60)
                    video_preprocessed = True
                except asyncio.CancelledError:
                    video_cancelled = True
                    # Yield once during cleanup to ensure the caller drains us.
                    await asyncio.sleep(0)
                    video_drained = True
                    raise
                return []
            await video_started.wait()
            raise ValueError("image fetch failed")

        async def run_and_verify_before_loop_shutdown():
            with self.assertRaisesRegex(ValueError, "image fetch failed"):
                await proc.process_mm_data_async(
                    [self.jpeg_a],
                    prompt,
                    GenerateReqInput(
                        text=prompt, image_data=[self.jpeg_a], video_data=[self.mp4_a]
                    ),
                )
            # Assert inside the running loop so asyncio.run() teardown cannot
            # mask an uncancelled or undrained sibling video task.
            self.assertTrue(video_cancelled)
            self.assertTrue(video_drained)
            self.assertFalse(video_preprocessed)

        with patch.object(proc, "prepare_media_artifacts", side_effect=fake_prepare):
            asyncio.run(run_and_verify_before_loop_shutdown())

    def test_frame_sequence_video_decodes_bytes_rgba_and_hits_cache(self):
        """Cached video frame sequences decode bytes/PIL modes on CPU and hit on reuse."""
        prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        cached = self._build_processor(
            model_type="qwen3_vl", cache_mb=64, admission="all"
        )
        cached.gpu_image_decode = True
        uncached = self._build_processor(model_type="qwen3_vl", cache_mb=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            frame_paths = []
            pil_frames = []
            for seed in range(4):
                jpeg = _make_jpeg_bytes(seed=seed)
                p = Path(tmpdir) / f"frame_{seed}.jpg"
                p.write_bytes(jpeg)
                frame_paths.append(str(p))
                with Image.open(io.BytesIO(jpeg)) as img:
                    pil_frames.append(img.convert("RGB"))

            ref = asyncio.run(
                uncached.process_mm_data_async(
                    [], prompt, GenerateReqInput(text=prompt, video_data=[pil_frames])
                )
            )
            seen_gpu_flags = []
            orig_load_image = media_artifacts_base.load_image

            def recording_load_image(data, gpu_image_decode=True, **kw):
                seen_gpu_flags.append(gpu_image_decode)
                return orig_load_image(data, gpu_image_decode=gpu_image_decode, **kw)

            with patch.object(
                media_artifacts_base, "load_image", side_effect=recording_load_image
            ):
                t1 = asyncio.run(
                    cached.process_mm_data_async(
                        [],
                        prompt,
                        GenerateReqInput(text=prompt, video_data=[frame_paths]),
                    )
                )
                t2 = asyncio.run(
                    cached.process_mm_data_async(
                        [],
                        prompt,
                        GenerateReqInput(text=prompt, video_data=[frame_paths]),
                    )
                )

        self.assertEqual(seen_gpu_flags, [False] * 4)
        self.assertEqual(cached.mm_preprocess_cache.misses, 1)
        self.assertEqual(cached.mm_preprocess_cache.hits, 1)
        self.assertEqual(t1.input_ids, ref.input_ids)
        self.assertEqual(t2.input_ids, ref.input_ids)
        self.assertTrue(
            torch.equal(
                t1.mm_items[0].model_specific_data["video_grid_thw"],
                ref.mm_items[0].model_specific_data["video_grid_thw"],
            )
        )
        _assert_bitwise_equal(self, t1.mm_items[0].feature, t2.mm_items[0].feature)
        unpacked = materialize_pixel_features(
            [t1.mm_items[0]], device=torch.device("cpu"), dtype=torch.bfloat16
        )
        _assert_bitwise_equal(self, unpacked, ref.mm_items[0].feature)

        with self.assertRaises(ValueError):
            cached.decode_media_snapshot(
                media_artifacts_base.MediaSnapshot(
                    data=[], content_digest="empty", size_bytes=0, source="test"
                ),
                Modality.VIDEO,
            )

        for mode, color in (
            ("RGBA", (80, 120, 160, 128)),
            ("LA", (110, 128)),
            ("L", 140),
            ("P", 7),
        ):
            with self.subTest(mode=mode):
                frames = [Image.new(mode, (96, 96), color) for _ in range(4)]
                expected_rgb = [cached._ensure_rgb_image(f) for f in frames]
                mode_ref = asyncio.run(
                    uncached.process_mm_data_async(
                        [],
                        prompt,
                        GenerateReqInput(text=prompt, video_data=[expected_rgb]),
                    )
                )
                mode_out = asyncio.run(
                    cached.process_mm_data_async(
                        [], prompt, GenerateReqInput(text=prompt, video_data=[frames])
                    )
                )
                self.assertEqual(mode_out.input_ids, mode_ref.input_ids)
                mode_unpacked = materialize_pixel_features(
                    [mode_out.mm_items[0]],
                    device=torch.device("cpu"),
                    dtype=torch.bfloat16,
                )
                _assert_bitwise_equal(self, mode_unpacked, mode_ref.mm_items[0].feature)

                uncached_mode_out = asyncio.run(
                    uncached.process_mm_data_async(
                        [], prompt, GenerateReqInput(text=prompt, video_data=[frames])
                    )
                )
                self.assertEqual(uncached_mode_out.input_ids, mode_ref.input_ids)
                _assert_bitwise_equal(
                    self,
                    uncached_mode_out.mm_items[0].feature,
                    mode_ref.mm_items[0].feature,
                )

    def test_uncached_qwen3_vl_predecoded_and_mixed_videos(self):
        """Uncached Qwen3-VL matches cached outputs for pre-decoded and mixed video batches."""
        single_prompt = "Describe <|vision_start|><|video_pad|><|vision_end|>"
        mixed_prompt = (
            "Describe <|vision_start|><|video_pad|><|vision_end|> and "
            "<|vision_start|><|video_pad|><|vision_end|>"
        )
        video_cfg = {"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28}
        uncached = self._build_processor(
            model_type="qwen3_vl", cache_mb=0, video_config=video_cfg
        )
        cached = self._build_processor(
            model_type="qwen3_vl",
            cache_mb=64,
            admission="all",
            video_config=video_cfg,
        )

        pil_frames = [Image.new("RGB", (96, 96), (i * 40, 20, 30)) for i in range(4)]
        tensor_tchw = torch.randint(
            0,
            255,
            (4, 3, 96, 96),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(0),
        )
        tensor_nhwc = tensor_tchw.permute(0, 2, 3, 1).contiguous()
        tensor_24 = torch.randint(
            0,
            255,
            (24, 3, 96, 96),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(1),
        )

        for name, video in (
            ("pil_frames", pil_frames),
            ("tensor_tchw", tensor_tchw),
            ("tensor_nhwc", tensor_nhwc),
            ("tensor_24", tensor_24),
        ):
            with self.subTest(single=name):
                u_out = asyncio.run(
                    uncached.process_mm_data_async(
                        [],
                        single_prompt,
                        GenerateReqInput(text=single_prompt, video_data=[video]),
                    )
                )
                c_out = asyncio.run(
                    cached.process_mm_data_async(
                        [],
                        single_prompt,
                        GenerateReqInput(text=single_prompt, video_data=[video]),
                    )
                )
                self.assertEqual(u_out.input_ids, c_out.input_ids)
                self.assertTrue(
                    torch.equal(
                        u_out.mm_items[0].model_specific_data["video_grid_thw"],
                        c_out.mm_items[0].model_specific_data["video_grid_thw"],
                    )
                )
                unpacked = materialize_pixel_features(
                    [c_out.mm_items[0]],
                    device=torch.device("cpu"),
                    dtype=torch.bfloat16,
                )
                _assert_bitwise_equal(self, u_out.mm_items[0].feature, unpacked)

        for name, batch in (
            ("mp4_pil", [self.mp4_a, pil_frames]),
            ("pil_mp4", [pil_frames, self.mp4_a]),
            ("mp4_nhwc", [self.mp4_a, tensor_nhwc]),
            ("nhwc_mp4", [tensor_nhwc, self.mp4_a]),
            ("mp4_tensor24", [self.mp4_a, tensor_24]),
            ("tchw_pil", [tensor_tchw, pil_frames]),
            ("pil_tchw", [pil_frames, tensor_tchw]),
            ("tchw_nhwc", [tensor_tchw, tensor_nhwc]),
            ("nhwc_tchw", [tensor_nhwc, tensor_tchw]),
        ):
            with self.subTest(mixed=name):
                u_out = asyncio.run(
                    uncached.process_mm_data_async(
                        [],
                        mixed_prompt,
                        GenerateReqInput(text=mixed_prompt, video_data=batch),
                    )
                )
                c_out = asyncio.run(
                    cached.process_mm_data_async(
                        [],
                        mixed_prompt,
                        GenerateReqInput(text=mixed_prompt, video_data=batch),
                    )
                )
                self.assertEqual(u_out.input_ids, c_out.input_ids)
                self.assertEqual(len(u_out.mm_items), 2)
                for u_item, c_item in zip(u_out.mm_items, c_out.mm_items):
                    self.assertTrue(
                        torch.equal(
                            u_item.model_specific_data["video_grid_thw"],
                            c_item.model_specific_data["video_grid_thw"],
                        )
                    )
                    unpacked = materialize_pixel_features(
                        [c_item], device=torch.device("cpu"), dtype=torch.bfloat16
                    )
                    _assert_bitwise_equal(self, u_item.feature, unpacked)

        big_pil = [Image.new("RGB", (560, 560), (i * 40, 20, 30)) for i in range(4)]
        for model_type in ("qwen2_vl", "qwen2_5_vl"):
            for cfg_name, q2_cfg in (
                (
                    "max_pixels",
                    {"fps": 2.0, "max_frames": 4, "max_pixels": 64 * 28 * 28},
                ),
                (
                    "do_sample_frames",
                    {
                        "num_frames": 4,
                        "max_pixels": 64 * 28 * 28,
                        "do_sample_frames": True,
                    },
                ),
            ):
                q2_uncached = self._build_processor(
                    model_type=model_type,
                    patch_size=14,
                    cache_mb=0,
                    video_config=q2_cfg,
                )
                q2_cached = self._build_processor(
                    model_type=model_type,
                    patch_size=14,
                    cache_mb=64,
                    admission="all",
                    video_config=q2_cfg,
                )
                for name, batch in (
                    ("mp4_big_pil", [self.mp4_a, big_pil]),
                    ("big_pil_mp4", [big_pil, self.mp4_a]),
                    ("tchw_pil", [tensor_tchw, pil_frames]),
                ):
                    with self.subTest(model_type=model_type, cfg=cfg_name, mixed=name):
                        u_out = asyncio.run(
                            q2_uncached.process_mm_data_async(
                                [],
                                mixed_prompt,
                                GenerateReqInput(text=mixed_prompt, video_data=batch),
                            )
                        )
                        c_out = asyncio.run(
                            q2_cached.process_mm_data_async(
                                [],
                                mixed_prompt,
                                GenerateReqInput(text=mixed_prompt, video_data=batch),
                            )
                        )
                        self.assertEqual(u_out.input_ids, c_out.input_ids)
                        u_grids = torch.cat(
                            [
                                item.model_specific_data["video_grid_thw"]
                                for item in u_out.mm_items
                            ],
                            dim=0,
                        )
                        c_grids = torch.cat(
                            [
                                item.model_specific_data["video_grid_thw"]
                                for item in c_out.mm_items
                            ],
                            dim=0,
                        )
                        self.assertEqual(u_grids.shape[0], 2)
                        self.assertTrue(torch.equal(u_grids, c_grids))
                        u_feat = torch.cat(
                            [item.feature for item in u_out.mm_items], dim=0
                        )
                        c_feat = materialize_pixel_features(
                            c_out.mm_items,
                            device=torch.device("cpu"),
                            dtype=torch.bfloat16,
                        )
                        _assert_bitwise_equal(self, u_feat, c_feat)


if __name__ == "__main__":
    unittest.main()
