"""Unit tests for multi-turn video preprocess caching via MediaArtifactCacheMixin."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import asyncio
import base64
import io
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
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
from sglang.srt.managers.mm_utils import wrap_cached_shm_features
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from sglang.srt.models.qwen2_vl import Qwen2VLForConditionalGeneration
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.transformers import TransformersMultiModalForCausalLM
from sglang.srt.multimodal.cache import preprocess_cache as cache_module
from sglang.srt.multimodal.cache import (
    snapshot_media,
)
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

_QWEN2_MEAN = [0.48145466, 0.4578275, 0.40821073]
_QWEN2_STD = [0.26862954, 0.26130258, 0.27577711]
_QWEN3_MEAN = [0.5, 0.5, 0.5]
_QWEN3_STD = [0.5, 0.5, 0.5]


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
    try:
        import av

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
    except ImportError:
        pass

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


class _CaptureVisual:
    device = torch.device("cpu")
    dtype = torch.bfloat16
    embed_dim = 2048

    def __call__(self, pixel_values, *, grid_thw):
        return pixel_values


class _Qwen2VLHarness(Qwen2VLForConditionalGeneration):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.visual = _CaptureVisual()


class _Qwen25VLHarness(Qwen2_5_VLForConditionalGeneration):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.visual = _CaptureVisual()
        self.use_data_parallel = False


class _Qwen3VLHarness(Qwen3VLForConditionalGeneration):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.visual = _CaptureVisual()
        self.use_data_parallel = False


class _TransformersVideoHarness(TransformersMultiModalForCausalLM):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.model = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
        self._mm_feature_kwarg = {"video": "pixel_values_videos"}
        self.captured_kwargs = {}

    def _get_modality_encoder(self, _name):
        def _enc(pixel_values_videos, **kwargs):
            self.captured_kwargs.update(kwargs)
            return pixel_values_videos

        return _enc

    def _get_modality_dtype_device(self, _name):
        return torch.bfloat16, torch.device("cpu")


class TestVideoPreprocessCache(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.mp4_a = _make_mp4_bytes(num_frames=24, height=96, width=128, fps=8, seed=1)
        cls.mp4_b = _make_mp4_bytes(num_frames=24, height=96, width=128, fps=8, seed=2)
        cls.jpeg_a = _make_jpeg_bytes(seed=3)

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
                    model_out = model_cls().get_video_feature([item2])
                    _assert_bitwise_equal(self, model_out, ref1.mm_items[0].feature)

        # Also verify TransformersMultiModalForCausalLM strips internal keys on video.
        tf_harness = _TransformersVideoHarness()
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
        self.assertNotIn(PACKED_PIXEL_PATCHES_KEY, tf_harness.captured_kwargs)
        self.assertIn("video_grid_thw", tf_harness.captured_kwargs)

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
        asyncio.run(
            proc.process_mm_data_async(
                [self.jpeg_a],
                prompt_img,
                GenerateReqInput(text=prompt_img, image_data=[self.jpeg_a]),
            )
        )
        self.assertEqual(len(proc.mm_preprocess_cache), 1)
        seeded_bytes = proc.mm_preprocess_cache.current_size_bytes
        seeded_key = next(iter(proc.mm_preprocess_cache._entries))

        # Tight budget: live image fits, but a video larger than 50% of budget must
        # skip cleanly without evicting the seeded live entry.
        proc.mm_preprocess_cache.max_size_bytes = max(seeded_bytes * 4, 256 * 1024)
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
        self.assertGreater(
            out.mm_items[0].feature.nbytes,
            proc.max_artifact_cache_bytes(Modality.VIDEO),
        )
        self.assertEqual(proc.mm_preprocess_cache.evictions, 0)
        self.assertIn(seeded_key, proc.mm_preprocess_cache)
        self.assertEqual(len(proc.mm_preprocess_cache), 1)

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


if __name__ == "__main__":
    unittest.main()
