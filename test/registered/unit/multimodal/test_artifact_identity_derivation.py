"""Unit tests for eliminating redundant multimodal double-hashing across VLM processors."""

from __future__ import annotations

import asyncio
import hashlib
import io
import tempfile
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import ExifTags, Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from sglang.srt.environ import envs
from sglang.srt.managers import mm_utils as mm_utils_mod
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.multimodal.cache import (
    derive_artifact_feature_hash,
    derive_artifact_feature_identity,
)
from sglang.srt.multimodal.cache import digest as digest_mod
from sglang.srt.multimodal.cache import (
    snapshot_media,
)
from sglang.srt.multimodal.cache.identity import _canonicalize
from sglang.srt.multimodal.inkling2 import Inkling2ImageProcessor
from sglang.srt.multimodal.inkling2.processor import Inkling2MultimodalProcessor
from sglang.srt.multimodal.media_artifacts.base import MediaArtifactInput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import muse_spark_omni as muse_spark_omni_mod
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.processors.kimi_common import kimi_image_identity
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
from sglang.srt.multimodal.processors.minicpmv4_6 import (
    MiniCPMV4_6ImageProcessor,
    MiniCPMV4_6MultimodalProcessor,
)
from sglang.srt.multimodal.processors.muse_spark_omni import (
    MuseSpark1xOmniMultimodalProcessor,
)
from sglang.srt.multimodal.processors.nemotron_parse import NemotronParseProcessor
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
    QwenTokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.parser.inkling_tokenizer import IMAGE_TOKEN_ID
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_START, _IMAGE, _END, _VIDEO = 10, 11, 12, 13


def _jpeg_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_wordlevel_tokenizer(
    vocab: dict[str, int], special_tokens: list[str]
) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=special_tokens,
    )


def _asymmetric_pil_with_exif(
    orientation: int, *, in_memory_exif: bool = False
) -> Image.Image:
    """Build an asymmetric square RGB PIL image whose 180-degree rotation keeps
    exact dimensions/grid while changing pixel contents."""
    arr = np.full((64, 64, 3), [20, 40, 200], dtype=np.uint8)
    arr[:24, :24] = [230, 30, 30]
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[ExifTags.Base.Orientation] = orientation
    if in_memory_exif:
        return img
    img.info["exif"] = exif.tobytes()
    return img


def _make_qwen3_hf_processor(patch_size: int = 16) -> Qwen3VLProcessor:
    vocab = {
        "[UNK]": 0,
        "describe": 1,
        "image": 2,
        "and": 3,
        "<|vision_start|>": _START,
        "<|image_pad|>": _IMAGE,
        "<|vision_end|>": _END,
        "<|video_pad|>": _VIDEO,
    }
    tokenizer = _make_wordlevel_tokenizer(
        vocab,
        ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"],
    )
    image_processor = Qwen2VLImageProcessor(
        size={"shortest_edge": 256, "longest_edge": 16384},
        patch_size=patch_size,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    return Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(patch_size=patch_size, merge_size=2),
    )


def _make_qwen3_config(patch_size: int = 16) -> SimpleNamespace:
    vision = SimpleNamespace(
        spatial_merge_size=2,
        patch_size=patch_size,
        temporal_patch_size=2,
        tokens_per_second=2,
    )
    return SimpleNamespace(
        model_type="qwen3_vl",
        architectures=["Qwen3VLForConditionalGeneration"],
        vision_start_token_id=_START,
        vision_end_token_id=_END,
        image_token_id=_IMAGE,
        video_token_id=_VIDEO,
        vision_config=vision,
        to_dict=lambda: {
            "model_type": "qwen3_vl",
            "architectures": ["Qwen3VLForConditionalGeneration"],
        },
    )


def _count_hashed_tensors(value, min_numel: int = 17) -> int:
    """Count dense tensors larger than tiny grid metadata inside a digest payload."""
    if isinstance(value, torch.Tensor):
        return int(value.numel() >= min_numel)
    if isinstance(value, (list, tuple)):
        return sum(_count_hashed_tensors(child, min_numel) for child in value)
    if isinstance(value, dict):
        return sum(_count_hashed_tensors(child, min_numel) for child in value.values())
    return 0


class _RecordingDigests:
    """Wrap structured_digests everywhere to record batch count and hashed pixel tensors."""

    def __init__(self):
        self.calls: int = 0
        self.large_tensor_count: int = 0
        self._orig = digest_mod.structured_digests

    def __call__(self, values):
        self.calls += 1
        for value in values:
            self.large_tensor_count += _count_hashed_tensors(value)
        return self._orig(values)

    @contextmanager
    def patch(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(digest_mod, "structured_digests", self))
            stack.enter_context(patch.object(mm_utils_mod, "structured_digests", self))
            yield self


class TestDerivedArtifactIdentityContract(CustomTestCase):
    def test_derive_artifact_feature_identity_separates_all_inputs(self):
        key_a = "sha256:" + "aa" * 32
        key_b = "sha256:" + "bb" * 32
        base = derive_artifact_feature_identity(
            key_a, modality="image", metadata=((1, 4, 4), "torch.uint8", (16, 768))
        )
        self.assertEqual(len(base), 32)
        self.assertEqual(
            derive_artifact_feature_hash(
                key_a, modality="image", metadata=((1, 4, 4), "torch.uint8", (16, 768))
            ),
            int.from_bytes(base, "big"),
        )
        variants = [
            base,
            derive_artifact_feature_identity(
                key_b, modality="image", metadata=((1, 4, 4), "torch.uint8", (16, 768))
            ),
            derive_artifact_feature_identity(
                key_a, modality="video", metadata=((1, 4, 4), "torch.uint8", (16, 768))
            ),
            derive_artifact_feature_identity(
                key_a, modality="image", metadata=((1, 2, 8), "torch.uint8", (16, 768))
            ),
            derive_artifact_feature_identity(
                key_a,
                modality="image",
                metadata=((1, 4, 4), "torch.uint8", (16, 768)),
                variant="gpu:gpu",
            ),
            derive_artifact_feature_identity(
                key_a,
                modality="image",
                metadata=((1, 4, 4), "torch.uint8", (16, 768)),
                variant="pil:cpu",
            ),
            derive_artifact_feature_identity(
                key_a,
                modality="image",
                metadata=((1, 4, 4), "torch.uint8", (16, 768)),
                variant="gpu:cpu:oom_retry",
            ),
        ]
        self.assertEqual(len(set(variants)), len(variants))
        self.assertEqual(
            kimi_image_identity(key_a, [1, 4, 4]),
            derive_artifact_feature_identity(
                key_a, modality="image", metadata=(1, 4, 4)
            ),
        )
        self.assertEqual(
            kimi_image_identity(key_a, [1, 4, 4], checkpoint_retry=True),
            derive_artifact_feature_identity(
                key_a,
                modality="image",
                metadata=(1, 4, 4),
                variant="checkpoint-resize",
            ),
        )
        with self.assertRaises(ValueError):
            derive_artifact_feature_identity(None, modality="image")
        with self.assertRaises(ValueError):
            derive_artifact_feature_identity("not-a-hash", modality="image")

    def test_snapshot_tensor_and_ndarray_zero_copy_digest_parity(self):
        tensors = [
            torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4).transpose(1, 2),
            torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).reshape(4, 4),
            torch.tensor([1.5, -2.5], dtype=torch.bfloat16),
            torch.tensor(7, dtype=torch.int64),
            torch.empty((0, 3), dtype=torch.float32),
        ]
        for tensor in tensors:
            original = tensor.clone()
            snap = snapshot_media(tensor)
            # mutating source after snapshot must not change snap.data
            if tensor.numel() > 0:
                tensor.zero_()
            self.assertTrue(torch.equal(snap.data, original))
            expected_bytes = (
                original.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            )
            self.assertEqual(snap.size_bytes, len(expected_bytes))
            self.assertEqual(
                _canonicalize(original)["digest"],
                "sha256:" + hashlib.sha256(expected_bytes).hexdigest(),
            )

        arrays = [
            np.arange(24, dtype=np.uint8).reshape(2, 3, 4).transpose(0, 2, 1),
            np.array([3.25], dtype=np.float32),
            np.empty((0, 4), dtype=np.int32),
        ]
        for arr in arrays:
            original = arr.copy()
            snap = snapshot_media(arr)
            if arr.size > 0:
                arr.fill(0)
            self.assertTrue(np.array_equal(snap.data, original))
            expected_bytes = np.ascontiguousarray(original).tobytes()
            self.assertEqual(snap.size_bytes, len(expected_bytes))
            self.assertEqual(
                _canonicalize(original)["digest"],
                "sha256:" + hashlib.sha256(expected_bytes).hexdigest(),
            )
        # 0-d scalar array is promoted to 1-D by np.ascontiguousarray and still hashes cleanly
        scalar = np.array(3.25, dtype=np.float32)
        scalar_snap = snapshot_media(scalar)
        self.assertEqual(scalar_snap.size_bytes, 4)
        self.assertEqual(
            _canonicalize(scalar)["digest"],
            "sha256:"
            + hashlib.sha256(np.ascontiguousarray(scalar).tobytes()).hexdigest(),
        )


class TestArtifactProcessorsSkipRedundantTensorHashing(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _publish(self, **overrides) -> ServerArgs:
        kwargs = dict(
            model_path="dummy",
            disable_radix_cache=False,
            mm_preprocess_cache_size_mb=32,
            mm_preprocess_cache_admission="reuse",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        kwargs.update(overrides)
        args = ServerArgs(**kwargs)
        publish(args, role="test")
        return args

    def test_qwen_vl_cached_miss_and_hit_skip_tensor_hashing_and_guard_oom(self):
        args = self._publish()
        hf = _make_qwen3_hf_processor(16)
        proc = QwenVLImageProcessor(
            _make_qwen3_config(16), args, hf, None, skip_mm_pool=True
        )
        self.addCleanup(proc.shutdown)

        img_a = _jpeg_bytes(64, 64, (200, 40, 40))
        img_b = _jpeg_bytes(64, 64, (40, 40, 200))
        prompt1 = "describe <|vision_start|><|image_pad|><|vision_end|>"
        prompt2 = (
            "describe <|vision_start|><|image_pad|><|vision_end|> "
            "and <|vision_start|><|image_pad|><|vision_end|>"
        )

        recorder = _RecordingDigests()
        with recorder.patch():
            # Turn 1 (miss, not retained under reuse), Turn 2 (miss + admit), Turn 3 (hit)
            out1 = asyncio.run(
                proc.process_mm_data_async([img_a], prompt1, GenerateReqInput())
            )
            out2 = asyncio.run(
                proc.process_mm_data_async([img_a, img_b], prompt2, GenerateReqInput())
            )
            out3 = asyncio.run(
                proc.process_mm_data_async([img_a, img_b], prompt2, GenerateReqInput())
            )

        self.assertEqual(recorder.large_tensor_count, 0)
        self.assertEqual(out1.mm_items[0].identity, out2.mm_items[0].identity)
        self.assertEqual(out2.mm_items[0].identity, out3.mm_items[0].identity)
        self.assertEqual(out2.mm_items[1].identity, out3.mm_items[1].identity)
        self.assertNotEqual(out2.mm_items[0].identity, out2.mm_items[1].identity)

        # explicit SGLANG_MM_SKIP_COMPUTE_HASH=1 emits fresh unique ids even on cache hit
        with (
            envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True),
            recorder.patch(),
        ):
            skip1 = asyncio.run(
                proc.process_mm_data_async([img_a], prompt1, GenerateReqInput())
            )
            skip2 = asyncio.run(
                proc.process_mm_data_async([img_a], prompt1, GenerateReqInput())
            )
        self.assertEqual(recorder.large_tensor_count, 0)
        self.assertNotEqual(skip1.mm_items[0].identity, skip2.mm_items[0].identity)

        # GPU OOM -> CPU retry under admission="all": verify the coordinator truly
        # rejects cache retention via cache_value() is None, produces a distinct
        # feature_hash from both normal GPU and normal CPU baselines, and lets the
        # next successful request preprocess again and get admitted.
        args_all = self._publish(mm_preprocess_cache_admission="all")
        proc_all = QwenVLImageProcessor(
            _make_qwen3_config(16), args_all, hf, None, skip_mm_pool=True
        )
        self.addCleanup(proc_all.shutdown)
        orig_run = proc_all._run_image_processor
        run_calls = []

        def fake_gpu_or_oom(should_oom: bool):
            def _run(processor, entries, kwargs, device):
                run_calls.append(device)
                if device != "cpu":
                    if should_oom:
                        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
                    return orig_run(
                        processor, entries, {**kwargs, "device": "cpu"}, "cpu"
                    )
                return orig_run(processor, entries, kwargs, device)

            return _run

        with (
            patch.object(
                proc_all, "_fast_image_processor_device", return_value="cuda:0"
            ),
            patch.object(
                proc_all,
                "_temporary_fast_processor_cuda_pool",
                side_effect=lambda _dev: nullcontext(),
            ),
            patch.object(torch.cuda, "empty_cache"),
        ):
            with patch.object(
                proc_all, "_run_image_processor", side_effect=fake_gpu_or_oom(True)
            ):
                (oom_artifact,) = asyncio.run(proc_all.prepare_media_artifacts([img_a]))
            self.assertTrue(oom_artifact.cpu_oom_fallback)
            self.assertIsNone(oom_artifact.cache_value())
            self.assertEqual(len(proc_all.mm_preprocess_cache), 0)
            self.assertEqual(run_calls, ["cuda:0", "cpu"])

            run_calls.clear()
            with patch.object(
                proc_all, "_run_image_processor", side_effect=fake_gpu_or_oom(False)
            ):
                (ok_artifact,) = asyncio.run(proc_all.prepare_media_artifacts([img_a]))
                # subsequent request hits the newly admitted cache entry without running processor
                (hit_artifact,) = asyncio.run(proc_all.prepare_media_artifacts([img_a]))

        self.assertFalse(ok_artifact.cpu_oom_fallback)
        self.assertEqual(len(proc_all.mm_preprocess_cache), 1)
        self.assertEqual(run_calls, ["cuda:0"])
        self.assertEqual(ok_artifact.feature_hash, hit_artifact.feature_hash)
        # OOM retry hash differs from both normal GPU baseline and normal CPU baseline
        self.assertNotEqual(oom_artifact.feature_hash, ok_artifact.feature_hash)
        self.assertNotEqual(
            oom_artifact.feature_hash, int.from_bytes(out1.mm_items[0].identity, "big")
        )

    def test_pil_exif_orientation_1_vs_3_reuse_admission_produces_distinct_tensors_and_identities(
        self,
    ):
        """Two asymmetric PIL images with identical stored RGB pixels but EXIF
        orientations 1 vs 3 preserve dimensions/grid under 180-degree rotation.
        Under reuse admission both preprocess independently and must produce
        distinct tensors and distinct derived identities."""
        for in_memory_exif in (False, True):
            with self.subTest(in_memory_exif=in_memory_exif):
                ori1 = _asymmetric_pil_with_exif(1, in_memory_exif=in_memory_exif)
                ori3 = _asymmetric_pil_with_exif(3, in_memory_exif=in_memory_exif)
                self.assertEqual(ori1.tobytes(), ori3.tobytes())
                self.assertNotEqual(
                    snapshot_media(ori1, apply_exif_orientation=True).content_digest,
                    snapshot_media(ori3, apply_exif_orientation=True).content_digest,
                )
                self.assertEqual(
                    snapshot_media(ori1, apply_exif_orientation=False).content_digest,
                    snapshot_media(ori3, apply_exif_orientation=False).content_digest,
                )

        # Qwen-VL under reuse admission (first miss unretained, second miss rotates)
        args = self._publish(
            mm_preprocess_cache_size_mb=32, mm_preprocess_cache_admission="reuse"
        )
        hf = _make_qwen3_hf_processor(16)
        qwen = QwenVLImageProcessor(
            _make_qwen3_config(16), args, hf, None, skip_mm_pool=True
        )
        self.addCleanup(qwen.shutdown)
        prompt = "describe <|vision_start|><|image_pad|><|vision_end|>"
        ori1 = _asymmetric_pil_with_exif(1)
        ori3 = _asymmetric_pil_with_exif(3)
        ori3_in_memory = _asymmetric_pil_with_exif(3, in_memory_exif=True)
        ori3_reset_to_1 = _asymmetric_pil_with_exif(3)
        ori3_reset_to_1.getexif()[ExifTags.Base.Orientation] = 1

        # verify decoded pixels match across serialized/in-memory orientation 3 and reset-to-1
        dec1 = qwen.decode_media_snapshot(snapshot_media(ori1), Modality.IMAGE)
        dec3 = qwen.decode_media_snapshot(snapshot_media(ori3), Modality.IMAGE)
        dec3_mem = qwen.decode_media_snapshot(
            snapshot_media(ori3_in_memory), Modality.IMAGE
        )
        dec_reset1 = qwen.decode_media_snapshot(
            snapshot_media(ori3_reset_to_1), Modality.IMAGE
        )
        self.assertEqual(dec3.tobytes(), dec3_mem.tobytes())
        self.assertEqual(dec1.tobytes(), dec_reset1.tobytes())
        self.assertNotEqual(dec1.tobytes(), dec3.tobytes())

        recorder = _RecordingDigests()
        with recorder.patch():
            out1 = asyncio.run(
                qwen.process_mm_data_async([ori1], prompt, GenerateReqInput())
            )
            out3 = asyncio.run(
                qwen.process_mm_data_async([ori3], prompt, GenerateReqInput())
            )
            # fresh cache so ori3_in_memory genuinely preprocesses independently
            qwen.clear_preprocess_cache()
            out3_mem = asyncio.run(
                qwen.process_mm_data_async([ori3_in_memory], prompt, GenerateReqInput())
            )
            out_reset1 = asyncio.run(
                qwen.process_mm_data_async(
                    [ori3_reset_to_1], prompt, GenerateReqInput()
                )
            )
            out3_repeat = asyncio.run(
                qwen.process_mm_data_async([ori3], prompt, GenerateReqInput())
            )
        self.assertEqual(recorder.large_tensor_count, 0)
        self.assertEqual(out1.mm_items[0].feature.shape, out3.mm_items[0].feature.shape)
        self.assertFalse(
            torch.equal(out1.mm_items[0].feature, out3.mm_items[0].feature)
        )
        self.assertNotEqual(out1.mm_items[0].identity, out3.mm_items[0].identity)
        self.assertTrue(
            torch.equal(out3.mm_items[0].feature, out3_mem.mm_items[0].feature)
        )
        self.assertEqual(out3.mm_items[0].identity, out3_mem.mm_items[0].identity)
        self.assertTrue(
            torch.equal(out1.mm_items[0].feature, out_reset1.mm_items[0].feature)
        )
        self.assertEqual(out1.mm_items[0].identity, out_reset1.mm_items[0].identity)
        self.assertEqual(out3.mm_items[0].identity, out3_repeat.mm_items[0].identity)

        # Muse-Spark under reuse admission (serialized, in-memory, and reset-to-1)
        muse = self._make_muse_spark(args)
        muse_recorder = _RecordingDigests()
        with muse_recorder.patch():
            m1 = asyncio.run(
                muse.process_mm_data_async(
                    image_data=[ori1],
                    input_text="look <image>",
                    request_obj=GenerateReqInput(),
                )
            )
            m3 = asyncio.run(
                muse.process_mm_data_async(
                    image_data=[ori3],
                    input_text="look <image>",
                    request_obj=GenerateReqInput(),
                )
            )
            muse.clear_preprocess_cache()
            m3_mem = asyncio.run(
                muse.process_mm_data_async(
                    image_data=[ori3_in_memory],
                    input_text="look <image>",
                    request_obj=GenerateReqInput(),
                )
            )
            m_reset1 = asyncio.run(
                muse.process_mm_data_async(
                    image_data=[ori3_reset_to_1],
                    input_text="look <image>",
                    request_obj=GenerateReqInput(),
                )
            )
        self.assertEqual(muse_recorder.large_tensor_count, 0)
        self.assertEqual(m1.mm_items[0].feature.shape, m3.mm_items[0].feature.shape)
        self.assertFalse(torch.equal(m1.mm_items[0].feature, m3.mm_items[0].feature))
        self.assertNotEqual(m1.mm_items[0].identity, m3.mm_items[0].identity)
        self.assertTrue(torch.equal(m3.mm_items[0].feature, m3_mem.mm_items[0].feature))
        self.assertEqual(m3.mm_items[0].identity, m3_mem.mm_items[0].identity)
        self.assertTrue(
            torch.equal(m1.mm_items[0].feature, m_reset1.mm_items[0].feature)
        )
        self.assertEqual(m1.mm_items[0].identity, m_reset1.mm_items[0].identity)

        # Processors with apply_exif_orientation=False (e.g. Kimi-K3) keep ignoring EXIF
        kimi = self._make_kimi_k3(args)
        self.assertFalse(kimi.apply_exif_orientation)
        self.assertEqual(
            kimi.snapshot_media_source(ori1, Modality.IMAGE).content_digest,
            kimi.snapshot_media_source(ori3, Modality.IMAGE).content_digest,
        )

    def test_qwen_vl_uncached_with_content_hashes_never_collides(self):
        """prepare_media_artifacts_without_cache uses _uncached_image_artifact_key
        (not content-bound); two distinct images with mm_content_hashes must still
        hash features and produce distinct identities."""
        args = self._publish(mm_preprocess_cache_size_mb=0)
        hf = _make_qwen3_hf_processor(16)
        proc = QwenVLImageProcessor(
            _make_qwen3_config(16), args, hf, None, skip_mm_pool=True
        )
        self.addCleanup(proc.shutdown)

        img_a = _jpeg_bytes(64, 64, (220, 20, 20))
        img_b = _jpeg_bytes(64, 64, (20, 220, 20))
        hash_a = "sha256:" + hashlib.sha256(img_a).hexdigest()
        hash_b = "sha256:" + hashlib.sha256(img_b).hexdigest()

        artifacts = asyncio.run(
            proc.prepare_media_artifacts_without_cache(
                [img_a, img_b], content_hashes=[hash_a, hash_b]
            )
        )
        self.assertEqual(artifacts[0].artifact_key, artifacts[1].artifact_key)
        self.assertNotEqual(artifacts[0].feature_hash, artifacts[1].feature_hash)

    def _make_kimi_k3(self, args: ServerArgs) -> KimiK3ImageProcessor:
        class _StubMediaProc:
            media_proc_cfg = {
                "patch_size": 14,
                "merge_kernel_size": 2,
                "in_patch_limit": 450,
                "patch_limit_on_one_side": 512,
                "fixed_output_tokens": None,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "transparent_bg_config": None,
            }

            def preprocess(self, medias, return_tensors="pt"):
                return {
                    "pixel_values": torch.ones(8 * len(medias), 588),
                    "grid_thws": torch.tensor([[1, 2, 4]] * len(medias)),
                }

        class _StubTok:
            def encode(self, text, **kwargs):
                return [99]

        hf = SimpleNamespace(
            media_processor=_StubMediaProc(),
            image_processor=None,
            tokenizer=_StubTok(),
        )
        cfg = SimpleNamespace(
            media_placeholder_token_id=42,
            architectures=["KimiK3ForConditionalGeneration"],
            vision_config=SimpleNamespace(merge_kernel_size=(2, 2)),
            to_dict=lambda: {"model_type": "kimi_k3"},
        )
        proc = KimiK3ImageProcessor(cfg, args, hf, transport_mode=None)
        self.addCleanup(proc.shutdown)
        return proc

    def _make_muse_spark(self, args: ServerArgs) -> MuseSpark1xOmniMultimodalProcessor:
        vocab = {
            "[UNK]": 0,
            "look": 1,
            "<image>": 2,
            "<video>": 3,
            "<audio>": 4,
            "<|image_start|>": 5,
            "<|image_end|>": 6,
            "<|patch|>": 7,
            "<|vid_start|>": 8,
            "<|vid_end|>": 9,
            "<|vid_frame_separator|>": 10,
            "<|video|>": 11,
            "<|audio|>": 12,
        }
        tok = _make_wordlevel_tokenizer(vocab, [k for k in vocab if k.startswith("<")])
        cfg = SimpleNamespace(
            architectures=["MuseSparkForConditionalGeneration"],
            vision_config=SimpleNamespace(
                patch_size=14, patch_temporal=2, merge_size=2
            ),
            audio_config=SimpleNamespace(patch_sizes=[2, 2]),
            to_dict=lambda: {"model_type": "muse_spark"},
        )
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        with patch.object(
            muse_spark_omni_mod,
            "get_model",
            return_value=SimpleNamespace(model_path=tmpdir.name, revision=None),
        ):
            proc = MuseSpark1xOmniMultimodalProcessor(
                cfg, args, tok, None, skip_mm_pool=True
            )
        self.addCleanup(proc.shutdown)
        return proc

    def test_kimi_k3_artifact_skips_dead_tensor_hash_and_matches_identity(self):
        args = self._publish(mm_preprocess_cache_size_mb=8)
        img_a = _png_bytes(56, 28, (10, 20, 30))
        img_b = _png_bytes(56, 28, (40, 50, 60))
        proc = self._make_kimi_k3(args)

        recorder = _RecordingDigests()
        with (
            patch.object(proc, "_should_defer_gpu_preprocessing", return_value=False),
            recorder.patch(),
        ):
            artifacts = asyncio.run(proc.prepare_media_artifacts([img_a, img_b]))
            out = proc.compose_request([1, 42, 2, 42, 3], artifacts)
            # also verify skip-hash opt-out emits fresh unique ids without tensor scan
            with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True):
                skip1 = proc.compose_request([1, 42, 2], [artifacts[0]])
                skip2 = proc.compose_request([1, 42, 2], [artifacts[0]])

        self.assertEqual(recorder.large_tensor_count, 0)
        for art, item in zip(artifacts, out.mm_items):
            expected = kimi_image_identity(art.artifact_key, art.grid_thw)
            self.assertEqual(art.feature_hash, int.from_bytes(expected, "big"))
            self.assertEqual(item.identity, expected)
        self.assertNotEqual(out.mm_items[0].identity, out.mm_items[1].identity)
        self.assertNotEqual(skip1.mm_items[0].identity, skip2.mm_items[0].identity)

    def test_muse_spark_cached_artifacts_skip_tensor_hashing(self):
        args = self._publish(
            mm_preprocess_cache_size_mb=32, mm_preprocess_cache_admission="all"
        )
        proc = self._make_muse_spark(args)

        img_a = _png_bytes(56, 56, (100, 150, 200))
        img_b = _png_bytes(56, 56, (200, 150, 100))
        recorder = _RecordingDigests()
        with recorder.patch():
            out1 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[img_a],
                    input_text="look <image>",
                    request_obj=GenerateReqInput(),
                )
            )
            out2 = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[img_a],
                    input_text="look <image>",
                    request_obj=GenerateReqInput(),
                )
            )
            out_b = asyncio.run(
                proc.process_mm_data_async(
                    image_data=[img_b],
                    input_text="look <image>",
                    request_obj=GenerateReqInput(),
                )
            )
            with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True):
                skip1 = asyncio.run(
                    proc.process_mm_data_async(
                        image_data=[img_a],
                        input_text="look <image>",
                        request_obj=GenerateReqInput(),
                    )
                )
                skip2 = asyncio.run(
                    proc.process_mm_data_async(
                        image_data=[img_a],
                        input_text="look <image>",
                        request_obj=GenerateReqInput(),
                    )
                )

        self.assertEqual(recorder.large_tensor_count, 0)
        self.assertEqual(out1.mm_items[0].identity, out2.mm_items[0].identity)
        self.assertNotEqual(out1.mm_items[0].identity, out_b.mm_items[0].identity)
        self.assertNotEqual(skip1.mm_items[0].identity, skip2.mm_items[0].identity)

    def test_deepseek_v41_unifies_packed_and_unpacked_without_tensor_hashing(self):
        args = self._publish(
            image_processor_backend="pil", mm_preprocess_cache_size_mb=32
        )
        tok = SimpleNamespace(convert_ids_to_tokens=lambda _id: "<image>")
        cfg = SimpleNamespace(
            image_token_id=7,
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=1024,
            vision_min_pixels=295936,
            vision_max_wh_ratio=None,
            to_dict=lambda: {"model_type": "deepseek_v4"},
        )
        proc = DeepseekV41ImageProcessor(cfg, args, tok, None, skip_mm_pool=True)
        self.addCleanup(proc.shutdown)

        img = Image.new("RGB", (280, 280), (10, 120, 200))
        digest = "sha256:" + "11" * 32
        key = "sha256:" + "22" * 32
        e_unpacked = MediaArtifactInput(
            digest,
            key,
            Modality.IMAGE,
            img,
            retain=False,
            artifact_key_binds_content=True,
        )
        e_packed = MediaArtifactInput(
            digest,
            key,
            Modality.IMAGE,
            img,
            retain=True,
            artifact_key_binds_content=True,
        )
        recorder = _RecordingDigests()
        with recorder.patch():
            (art_unpacked,) = proc.prepare_artifact_batch([e_unpacked])
            (art_packed,) = proc.prepare_artifact_batch([e_packed])

        self.assertEqual(recorder.large_tensor_count, 0)
        self.assertEqual(art_unpacked.feature.dtype, torch.bfloat16)
        self.assertEqual(art_packed.feature.dtype, torch.uint8)
        self.assertEqual(art_unpacked.feature_hash, art_packed.feature_hash)


class TestSinglePassProcessorsEliminateDoubleHash(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.server_args = ServerArgs(
            model_path="dummy",
            disable_radix_cache=False,
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(self.server_args, role="test")

    def test_minicpmv4_6_hashes_each_patch_once(self):
        vocab = {
            "[UNK]": 0,
            "<|image_pad|>": 9,
            "<|video_pad|>": 10,
            "<image>": 11,
            "</image>": 12,
            "<slice>": 13,
            "</slice>": 14,
        }
        tok = _make_wordlevel_tokenizer(vocab, list(vocab.keys())[1:])
        cfg = SimpleNamespace(
            image_token_id=9,
            video_token_id=10,
            vision_config=SimpleNamespace(patch_size=14),
            downsample_mode="16x",
            to_dict=lambda: {"model_type": "minicpmv4_6"},
        )
        proc = MiniCPMV4_6MultimodalProcessor(
            cfg, self.server_args, tok, None, skip_mm_pool=True
        )
        self.addCleanup(proc.shutdown)

        ip = MiniCPMV4_6ImageProcessor(max_slice_nums=4, scale_resolution=224)
        pv1 = torch.randn(3, 14, 64)
        pv2 = torch.randn(3, 14, 64)
        input_ids = torch.tensor([1, 9, 9, 2, 9, 9, 3], dtype=torch.long)

        recorder = _RecordingDigests()
        with recorder.patch():
            items = proc._build_items(
                input_ids,
                pad_token_id=9,
                media=[([pv1, pv2], [[4, 4], [4, 4]], [[1, 1]])],
                modality=Modality.IMAGE,
                image_processor=ip,
            )

        # 2 patches hashed once total in one batched pass (was 4 hashes before!)
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(recorder.large_tensor_count, 2)
        self.assertEqual(len(items), 2)
        self.assertIsNotNone(items[0].identity)
        self.assertIsNotNone(items[1].identity)
        self.assertNotEqual(items[0].identity, items[1].identity)

    def test_inkling2_hashes_each_image_once(self):
        cfg = SimpleNamespace(
            vision_config=SimpleNamespace(patch_size=16),
            to_dict=lambda: {"model_type": "inkling2"},
        )
        hf = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text, **kw: [1]),
            image_processor=Inkling2ImageProcessor(),
        )
        proc = Inkling2MultimodalProcessor(
            cfg, self.server_args, hf, None, skip_mm_pool=True
        )
        self.addCleanup(proc.shutdown)

        images = [
            Image.new("RGB", (41, 39), (10, 20, 30)),
            Image.new("RGB", (41, 39), (30, 20, 10)),
        ]
        recorder = _RecordingDigests()
        with recorder.patch():
            out = proc.assemble([5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, 7], images)

        # 2 images hashed once total in one batched pass (was 4 hashes before!)
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(recorder.large_tensor_count, 2)
        self.assertEqual(len(out.mm_items), 2)
        self.assertNotEqual(out.mm_items[0].identity, out.mm_items[1].identity)

    def test_nemotron_parse_hashes_feature_once(self):
        vocab = {"[UNK]": 0, "parse": 1, "<pad>": 9}
        tok = _make_wordlevel_tokenizer(vocab, ["<pad>"])
        hf = SimpleNamespace(
            tokenizer=tok,
            image_processor=lambda images, return_tensors: {
                "pixel_values": torch.randn(1, 3, 32, 64),
                "image_sizes": torch.tensor([[32, 64]]),
                "content_sizes": torch.tensor([[30, 60]]),
            },
        )
        cfg = SimpleNamespace(
            image_token_index=9,
            encoder=SimpleNamespace(patch_size=16),
            to_dict=lambda: {"model_type": "nemotron_parse"},
        )
        proc = NemotronParseProcessor(
            cfg, self.server_args, hf, None, skip_mm_pool=True
        )
        self.addCleanup(proc.shutdown)

        img_bytes = _png_bytes(32, 64, (10, 20, 30))
        recorder = _RecordingDigests()
        with recorder.patch():
            out = asyncio.run(proc.process_mm_data_async([img_bytes], "parse"))
            # calling set_pad_value again must not hash a second time
            out.mm_items[0].set_pad_value()

        self.assertEqual(recorder.calls, 1)
        self.assertEqual(recorder.large_tensor_count, 1)
        self.assertIsNotNone(out.mm_items[0].identity)


class TestTokenSpaceCacheIdentityDerivation(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _build_serving(self, cache_mb: int):
        args = ServerArgs(
            model_path="dummy",
            disable_radix_cache=False,
            mm_preprocess_cache_size_mb=cache_mb,
            mm_process_config={},
            mm_feature_transport="cpu",
            image_processor_backend="pil",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(args, role="test")
        hf = _make_qwen3_hf_processor(16)
        cfg = _make_qwen3_config(16)
        proc_cls = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            QwenTokenSpaceProcessStrategy, QwenTokenSpaceServingSpec
        )
        proc = proc_cls(cfg, args, hf, skip_mm_pool=True)
        self.addCleanup(proc.shutdown)
        return proc

    def test_token_space_cached_miss_and_hit_skip_pixel_hashing_and_guard_fallback(
        self,
    ):
        proc = self._build_serving(cache_mb=32)
        img_a = _jpeg_bytes(64, 64, (200, 40, 40))
        img_b = _jpeg_bytes(64, 64, (40, 200, 40))
        ids1 = [1, _START, _IMAGE, _END, 2]
        ids2 = [1, _START, _IMAGE, _END, 3, _START, _IMAGE, _END, 2]

        recorder = _RecordingDigests()
        with recorder.patch():
            out_miss = asyncio.run(
                proc.process_mm_data_async(image_data=[img_a], input_ids=ids1)
            )
            out_hit = asyncio.run(
                proc.process_mm_data_async(image_data=[img_a], input_ids=ids1)
            )
            out_two = asyncio.run(
                proc.process_mm_data_async(image_data=[img_a, img_b], input_ids=ids2)
            )

        self.assertEqual(recorder.large_tensor_count, 0)
        self.assertEqual(out_miss.mm_items[0].identity, out_hit.mm_items[0].identity)
        self.assertEqual(out_miss.mm_items[0].identity, out_two.mm_items[0].identity)
        self.assertNotEqual(out_two.mm_items[0].identity, out_two.mm_items[1].identity)

        # trainer path (package_output=None) never leaks internal _sglang_image_cache_keys
        trainer_out = asyncio.run(
            proc._core.process(image_data=[img_a], input_ids=ids1, package_output=None)
        )
        self.assertNotIn("_sglang_image_cache_keys", trainer_out)

        # uncached multi-image batches GPU/CPU feature digests into one call
        uncached = self._build_serving(cache_mb=0)
        uncached_recorder = _RecordingDigests()
        with uncached_recorder.patch():
            out_uncached = asyncio.run(
                uncached.process_mm_data_async(
                    image_data=[img_a, img_b], input_ids=ids2
                )
            )
        self.assertEqual(uncached_recorder.calls, 1)
        self.assertEqual(uncached_recorder.large_tensor_count, 2)
        self.assertNotEqual(
            out_uncached.mm_items[0].identity, out_uncached.mm_items[1].identity
        )

        # fallback (retain=False) falls back to hashing actual pixel_values
        proc.clear_preprocess_cache()
        fallback_recorder = _RecordingDigests()
        orig_process_item = proc._core._process_item

        def mark_unretained(*args, **kwargs):
            claim = kwargs.get("image_claim")
            if claim is not None:
                claim.retain = False
            return orig_process_item(*args, **kwargs)

        with (
            patch.object(proc._core, "_process_item", side_effect=mark_unretained),
            fallback_recorder.patch(),
        ):
            out_fb = asyncio.run(
                proc.process_mm_data_async(image_data=[img_a], input_ids=ids1)
            )
        self.assertEqual(fallback_recorder.large_tensor_count, 1)
        self.assertNotEqual(out_fb.mm_items[0].identity, out_miss.mm_items[0].identity)


if __name__ == "__main__":
    unittest.main()
