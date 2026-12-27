"""Unit tests for the unified deferred GPU image preprocessing protocol."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import asyncio
import io
import unittest
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    Glm4vProcessor,
    Glm4vVideoProcessor,
    PreTrainedTokenizerFast,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.models.glm4v.image_processing_glm4v import (
    Glm4vImageProcessor as HfGlm4vImageProcessor,
)
from transformers.models.glm5_next.image_processing_glm5_next import (
    Glm5NextImageProcessor as HfGlm5NextImageProcessor,
)
from transformers.models.glm46v.image_processing_glm46v import (
    Glm46VImageProcessor as HfGlm46VImageProcessor,
)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor as HfQwen2VLImageProcessor,
)

from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.models.glm4v import Glm4vForConditionalGeneration
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.transformers import TransformersMultiModalForCausalLM
from sglang.srt.multimodal.cache.preprocess_cache import estimate_cache_size_bytes
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    materialize_image_gpu,
    prepare_image_gpu,
)
from sglang.srt.multimodal.deferred_image_preprocess import (
    DEFERRED_IMAGE_PREPROCESS_KEY,
    DeferredDeepseekV41ResizeSpec,
    DeferredTorchvisionResizeSpec,
    _decode_lut_cpu,
    encode_lut_bytes,
    get_deferred_image_spec,
    has_deferred_image_preprocess,
    should_defer_gpu_image_preprocess,
)
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    plan_deferred_exact_gpu_images,
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.kimi_k3_image_processing import KimiK3DeferredPreprocessing
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    has_packed_pixel_patches,
    make_packed_pixel_spec,
    materialize_pixel_features,
    materialized_pixel_row_count,
)
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.processors.paddleocr_vlm import PaddleOCRVLImageProcessor
from sglang.srt.multimodal.processors.points_v15_chat import POINTSV15ChatProcessor
from sglang.srt.multimodal.processors.qwen_vl import (
    QwenVLImagePreprocessArtifact,
    QwenVLImageProcessor,
)
from sglang.srt.multimodal.wire import (
    LocalDecoder,
    LocalEncoder,
    RingDecoder,
    RingEncoder,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


def _ramp_image(height: int, width: int, mode: str = "RGB") -> Image.Image:
    yy = np.linspace(0, 255, height, dtype=np.int32)[:, None]
    xx = np.linspace(0, 255, width, dtype=np.int32)[None, :]
    r = ((yy + xx) % 256).astype(np.uint8)
    g = ((yy * 2 + xx) % 256).astype(np.uint8)
    b = ((yy + xx * 3) % 256).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    if mode == "RGB":
        return Image.fromarray(rgb, mode="RGB")
    if mode == "RGBA":
        a = ((yy + xx * 2) % 256).astype(np.uint8)
        return Image.fromarray(np.dstack([rgb, a]), mode="RGBA")
    if mode == "L":
        return Image.fromarray(r, mode="L")
    if mode == "LA":
        a = ((yy + xx * 2) % 256).astype(np.uint8)
        return Image.fromarray(np.dstack([r, a]), mode="LA")
    if mode == "P":
        return Image.fromarray(rgb, mode="RGB").quantize(64)
    raise ValueError(mode)


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_qwen_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "<|endoftext|>": 0,
        "<|vision_start|>": 1,
        "<|vision_end|>": 2,
        "<|image_pad|>": 3,
        "<|video_pad|>": 4,
        "Describe": 5,
        "and": 6,
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>"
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
        "architectures": ["Qwen3VLForConditionalGeneration"],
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


def _make_glm_hf_processor(image_processor_cls=HfGlm4vImageProcessor, **ip_kwargs):
    words = ["[UNK]", "[PAD]", "describe", "and", "click"]
    backend = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|image|>",
                "<|video|>",
                "<|begin_of_image|>",
                "<|end_of_image|>",
                "<|begin_of_video|>",
                "<|end_of_video|>",
            ]
        }
    )
    return Glm4vProcessor(
        image_processor=image_processor_cls(**ip_kwargs),
        tokenizer=tokenizer,
        video_processor=Glm4vVideoProcessor(),
    )


class TestDeferredGuardAndWire(CustomTestCase):
    def test_should_defer_guard_truth_table(self):
        cases = [
            (True, 100, 400, "cpu", "cuda:0", True),
            (True, 400, 400, "cpu", "cuda:0", True),
            (False, 401, 400, "cpu", "cuda:0", True),
            (False, 100, 400, "cuda_ipc", "cuda:0", True),
            (False, 100, 400, "cuda_vmm", "cuda:0", True),
            # --mm-preprocessing-device cpu must never defer to GPU.
            (False, 100, 400, "cpu", "cpu", True),
            (False, 100, 400, "cpu", "cuda:0", False),
            (False, 0, 400, "cpu", "cuda:0", True),
        ]
        for expected, raw, proc, transport, dev, cuda_ok in cases:
            self.assertEqual(
                should_defer_gpu_image_preprocess(
                    raw_bytes=raw,
                    processed_bytes=proc,
                    mm_feature_transport=transport,
                    processor_device=dev,
                    is_cuda_available=cuda_ok,
                ),
                expected,
            )

    def test_lut_bytes_round_trip_and_preprocess_cache_accounting(self):
        """Compact/per-channel LUT round-trip and cache-size accounting."""
        shared = (
            ((torch.arange(256, dtype=torch.float32) / 255.0 - 0.5) / 0.5)
            .expand(3, 256)
            .contiguous()
        )
        shared_bytes = encode_lut_bytes(shared)
        self.assertEqual(len(shared_bytes), 256 * 4)
        self.assertTrue(torch.equal(_decode_lut_cpu(shared_bytes), shared))

        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1)
        per_ch = (
            torch.arange(256, dtype=torch.float32).view(1, 256) / 255.0 - mean
        ) / std
        per_ch_bytes = encode_lut_bytes(per_ch)
        self.assertEqual(len(per_ch_bytes), 3 * 256 * 4)
        self.assertTrue(torch.equal(_decode_lut_cpu(per_ch_bytes), per_ch))
        self.assertIsNone(encode_lut_bytes(None))
        self.assertIsNone(_decode_lut_cpu(None))

        raw = torch.zeros((56, 56, 3), dtype=torch.uint8)

        def _artifact_size(lut_bytes: bytes | None) -> int:
            spec = DeferredTorchvisionResizeSpec(
                height=56,
                width=56,
                resample_filter="bicubic",
                patch_size=14,
                merge_size=2,
                temporal_patch_size=2,
                lut_bytes=lut_bytes,
            )
            art = QwenVLImagePreprocessArtifact(
                content_digest="a" * 64,
                artifact_key="k",
                feature_hash=1,
                feature=raw.clone(),
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    DEFERRED_IMAGE_PREPROCESS_KEY: spec,
                },
            )
            size = estimate_cache_size_bytes(art)
            self.assertIsNotNone(size)
            return size

        none_size = _artifact_size(None)
        shared_size = _artifact_size(shared_bytes)
        per_ch_size = _artifact_size(per_ch_bytes)
        self.assertGreaterEqual(shared_size - none_size, 1024 - 64)
        self.assertEqual(per_ch_size - shared_size, 2048)

    def test_wire_round_trip_local_and_ring_for_all_specs(self):
        lut_bytes = encode_lut_bytes(
            torch.arange(256, dtype=torch.float32).expand(3, 256).contiguous()
        )
        specs = [
            DeferredTorchvisionResizeSpec(
                height=112,
                width=140,
                resample_filter="bicubic",
                patch_size=14,
                merge_size=2,
                temporal_patch_size=2,
                pad_bottom=0,
                pad_right=28,
                lut_bytes=lut_bytes,
                layout="hwc",
            ),
            DeferredTorchvisionResizeSpec(
                height=64,
                width=64,
                resample_filter="bilinear",
                patch_size=16,
                merge_size=2,
                temporal_patch_size=2,
                lut_bytes=None,
                layout="chw",
            ),
            DeferredDeepseekV41ResizeSpec(
                height=224,
                width=224,
                resize_h=168,
                resize_w=224,
                top=28,
                left=0,
                patch_size=14,
            ),
            KimiK3DeferredPreprocessing(
                backend="gpu",
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5],
                transparent_bg_config=None,
                resize_config={"num_tokens": 4},
            ),
        ]
        for spec in specs:
            with self.subTest(spec=type(spec).__name__):
                payload = LocalEncoder().encode(spec)
                self.assertEqual(LocalDecoder().decode(payload), spec)

                item = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.zeros((32, 32, 3), dtype=torch.uint8),
                    offsets=[(0, 3)],
                    model_specific_data={DEFERRED_IMAGE_PREPROCESS_KEY: spec},
                )
                ring_enc = RingEncoder()
                ring_payload = ring_enc.encode(item)
                decoded = RingDecoder(ring_enc.buffers).decode(ring_payload)
                self.assertEqual(get_deferred_image_spec(decoded), spec)
                self.assertEqual(decoded.feature.dtype, torch.uint8)

    def test_identity_commits_to_deferred_spec_fields(self):
        raw = (
            torch.arange(32 * 32 * 3, dtype=torch.int64)
            .remainder(256)
            .to(torch.uint8)
            .view(32, 32, 3)
        )
        base_spec = DeferredTorchvisionResizeSpec(
            height=32,
            width=32,
            resample_filter="bicubic",
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
            lut_bytes=None,
        )
        item_a = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=raw,
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                DEFERRED_IMAGE_PREPROCESS_KEY: base_spec,
            },
        )
        item_same = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=raw.clone(),
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                DEFERRED_IMAGE_PREPROCESS_KEY: replace(base_spec),
            },
        )
        self.assertEqual(item_a.cache_key, item_same.cache_key)

        for changed in (
            replace(base_spec, resample_filter="bilinear"),
            replace(base_spec, version=base_spec.version + 1),
            replace(base_spec, pad_bottom=32),
            replace(base_spec, layout="chw"),
        ):
            item_diff = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=raw.clone(),
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 2, 2]]),
                    DEFERRED_IMAGE_PREPROCESS_KEY: changed,
                },
            )
            self.assertNotEqual(item_a.cache_key, item_diff.cache_key)

    def test_mm_buffer_skips_deferred_uint8_items(self):
        raw = torch.zeros((32, 32, 3), dtype=torch.uint8)
        spec = DeferredTorchvisionResizeSpec(
            height=32,
            width=32,
            resample_filter="bicubic",
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
        )
        deferred_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=raw,
            offsets=[(0, 0)],
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                DEFERRED_IMAGE_PREPROCESS_KEY: spec,
            },
        )
        out = MultimodalProcessorOutput(input_ids=[3], mm_items=[deferred_item])
        added = []
        with (
            patch.object(envs.SGLANG_MM_BUFFER_SIZE_MB, "get", return_value=16),
            patch(
                "sglang.srt.managers.mm_utils.try_add_to_buffer",
                side_effect=lambda t: added.append(t) or t,
            ),
        ):
            mm_inputs = MultimodalInputs.from_processor_output(out)
        self.assertEqual(added, [])
        self.assertEqual(mm_inputs.mm_items[0].feature.dtype, torch.uint8)
        self.assertIsNotNone(mm_inputs.mm_items[0].identity)


class TestQwenVLDeferredPreprocess(CustomTestCase):
    def tearDown(self):
        reset_context()

    def _build_processor(
        self,
        *,
        model_type: str = "qwen3_5_moe",
        patch_size: int = 16,
        cache_mb: int = 0,
        admission: str = "reuse",
        transport: str = "cpu",
        mm_preprocessing_device: str = "auto",
        model_dtype: torch.dtype = torch.bfloat16,
        ip_kwargs: dict | None = None,
    ) -> QwenVLImageProcessor:
        reset_context()
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport=transport,
            mm_preprocessing_device=mm_preprocessing_device,
            mm_preprocess_cache_size_mb=cache_mb,
            mm_preprocess_cache_admission=admission,
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(server_args, role="test")
        ip_cfg = dict(
            patch_size=patch_size,
            temporal_patch_size=2,
            merge_size=2,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            size={"shortest_edge": 64 * 64, "longest_edge": 2048 * 2048},
        )
        if ip_kwargs:
            ip_cfg.update(ip_kwargs)
        ip = HfQwen2VLImageProcessor(**ip_cfg)
        tok = _make_qwen_tokenizer()
        cls = Qwen3VLProcessor if model_type.startswith("qwen3") else Qwen2VLProcessor
        vid = (
            Qwen3VLVideoProcessor()
            if model_type.startswith("qwen3")
            else Qwen2VLVideoProcessor()
        )
        hf = cls(image_processor=ip, tokenizer=tok, video_processor=vid)
        with (
            patch("sglang.srt.multimodal.processors.qwen_vl._is_cuda", True),
            patch(
                "sglang.srt.multimodal.processors.base_processor.is_cuda",
                return_value=False,
            ),
            patch(
                "sglang.srt.multimodal.transport.feature_transport._create_cuda_context"
            ),
        ):
            proc = QwenVLImageProcessor(
                _make_qwen_config(model_type, patch_size),
                server_args,
                hf,
                None,
                skip_mm_pool=True,
            )
            proc.bind_model_dtype(model_dtype)
        self.addCleanup(proc.shutdown)
        return proc

    def test_cache_off_defers_and_skips_tokenizer_gpu_preprocess(self):
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        img = _png_bytes(_ramp_image(128, 192))
        proc = self._build_processor(cache_mb=0, transport="cpu")

        with (
            patch(
                "sglang.srt.multimodal.deferred_image_preprocess.is_cuda",
                return_value=True,
            ),
            patch.object(proc, "_fast_image_processor_device", return_value="cuda:0"),
            patch.object(
                proc,
                "_run_image_processor_chunked",
                side_effect=AssertionError("eager preprocess must not run"),
            ),
        ):
            out = asyncio.run(
                proc.process_mm_data_async(
                    [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
                )
            )
        self.assertEqual(len(out.mm_items), 1)
        item = out.mm_items[0]
        self.assertTrue(has_deferred_image_preprocess(item))
        self.assertFalse(has_packed_pixel_patches(item))
        self.assertEqual(item.feature.dtype, torch.uint8)
        self.assertEqual(tuple(item.feature.shape), (128, 192, 3))
        spec = get_deferred_image_spec(item)
        self.assertIsInstance(spec, DeferredTorchvisionResizeSpec)
        self.assertEqual(spec.layout, "hwc")
        self.assertEqual(spec.grid_thw, (1, 8, 12))
        self.assertTrue(torch.equal(item.image_grid_thw, torch.tensor([[1, 8, 12]])))

    def test_respects_mm_preprocessing_device_cpu_and_cuda_ipc(self):
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        img = _png_bytes(_ramp_image(64, 64))

        # --mm-preprocessing-device cpu MUST stay on CPU (never defer to GPU).
        proc_cpu = self._build_processor(
            cache_mb=0, transport="cpu", mm_preprocessing_device="cpu"
        )
        with patch(
            "sglang.srt.multimodal.deferred_image_preprocess.is_cuda", return_value=True
        ):
            out_cpu = asyncio.run(
                proc_cpu.process_mm_data_async(
                    [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
                )
            )
        self.assertFalse(has_deferred_image_preprocess(out_cpu.mm_items[0]))
        self.assertEqual(out_cpu.mm_items[0].feature.dtype, torch.bfloat16)

        # --mm-feature-transport cuda_ipc keeps features on device (never defer).
        proc_ipc = self._build_processor(cache_mb=0, transport="cuda_ipc")
        with (
            patch(
                "sglang.srt.multimodal.deferred_image_preprocess.is_cuda",
                return_value=True,
            ),
            patch.object(
                proc_ipc, "_fast_image_processor_device", return_value="cuda:0"
            ),
            patch.object(
                proc_ipc,
                "_run_image_processor_chunked",
                return_value=(
                    [torch.zeros((16, 1536), dtype=torch.bfloat16)],
                    torch.tensor([[1, 4, 4]]),
                ),
            ),
            patch.object(
                proc_ipc, "_prepare_mm_items_for_transport", side_effect=lambda xs: xs
            ),
        ):
            out_ipc = asyncio.run(
                proc_ipc.process_mm_data_async(
                    [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
                )
            )
        self.assertFalse(has_deferred_image_preprocess(out_ipc.mm_items[0]))

    def test_packed_cache_byte_guard_defers_small_and_packs_downscaled(self):
        """With preprocess cache ON, compare raw_bytes against packed uint8 bytes."""
        prompt = (
            "Describe <|vision_start|><|image_pad|><|vision_end|> and "
            "<|vision_start|><|image_pad|><|vision_end|>"
        )
        # Max pixels = 128*128 = 16384:
        # - small (96x128 -> 96x128): raw 36864 == packed 36864 -> DEFERRED
        # - large (512x512 -> 128x128): raw 786432 > packed 49152 -> PACKED (#61137)
        small = _png_bytes(_ramp_image(96, 128))
        large = _png_bytes(_ramp_image(512, 512))
        proc = self._build_processor(
            cache_mb=64,
            admission="reuse",
            transport="cpu",
            ip_kwargs={"size": {"shortest_edge": 64 * 64, "longest_edge": 128 * 128}},
        )

        # Simulate CPU execution of the eager image while deferring on CUDA check.
        orig_chunked = proc._run_image_processor_chunked

        def cpu_backed_chunked(processor, entries, image_kwargs, processor_device):
            return orig_chunked(
                processor, entries, {**image_kwargs, "device": "cpu"}, "cpu"
            )

        with (
            patch(
                "sglang.srt.multimodal.deferred_image_preprocess.is_cuda",
                return_value=True,
            ),
            patch.object(proc, "_fast_image_processor_device", return_value="cuda:0"),
            patch.object(
                proc, "_run_image_processor_chunked", side_effect=cpu_backed_chunked
            ),
        ):
            turns = [
                asyncio.run(
                    proc.process_mm_data_async(
                        [small, large],
                        prompt,
                        GenerateReqInput(text=prompt, image_data=[small, large]),
                    )
                )
                for _ in range(3)
            ]

        for out in turns:
            self.assertTrue(has_deferred_image_preprocess(out.mm_items[0]))
            self.assertFalse(has_packed_pixel_patches(out.mm_items[0]))
            self.assertFalse(has_deferred_image_preprocess(out.mm_items[1]))
            self.assertTrue(has_packed_pixel_patches(out.mm_items[1]))
            self.assertEqual(out.mm_items[0].feature.dtype, torch.uint8)
            self.assertEqual(out.mm_items[1].feature.dtype, torch.uint8)

        # Prefix identity MUST stay identical across Turn 1, Turn 2, and Turn 3.
        for idx in (0, 1):
            self.assertEqual(
                turns[0].mm_items[idx].identity, turns[1].mm_items[idx].identity
            )
            self.assertEqual(
                turns[1].mm_items[idx].identity, turns[2].mm_items[idx].identity
            )

    def test_exact_planner_handles_modes_options_and_inexact_fallbacks(self):
        exact_ip = with_exact_gpu_image_preprocess(
            SimpleNamespace(image_processor=HfQwen2VLImageProcessor())
        ).image_processor
        with patch(
            "sglang.srt.multimodal.deferred_image_preprocess.is_cuda", return_value=True
        ):
            images = [
                _ramp_image(64, 96, "RGB"),
                _ramp_image(64, 96, "RGBA"),
                _ramp_image(64, 96, "L"),
                _ramp_image(64, 96, "LA"),
                _ramp_image(64, 96, "P"),
                torch.randint(0, 256, (3, 64, 96), dtype=torch.uint8),
                torch.linspace(0, 1, 3 * 64 * 96).view(3, 64, 96),  # non-uint8
            ]

            def plan(imgs, kw):
                return plan_deferred_exact_gpu_images(
                    exact_ip,
                    imgs,
                    kw,
                    mm_feature_transport="cpu",
                    processor_device="cuda:0",
                    transport_dtype=torch.bfloat16,
                )

            planned = plan(images, {})
            for idx in range(5):
                self.assertIsNotNone(planned[idx])
                tensor, _, spec = planned[idx]
                self.assertEqual(tensor.dtype, torch.uint8)
                self.assertEqual(tuple(tensor.shape), (64, 96, 3))
                self.assertEqual(spec.layout, "hwc")
            self.assertIsNotNone(planned[5])
            self.assertEqual(planned[5][2].layout, "chw")
            self.assertIsNone(planned[6])
            self.assertEqual(
                plan(images[:1], {"resample": Image.Resampling.LANCZOS}), [None]
            )
            no_norm = plan(images[:1], {"do_rescale": False, "do_normalize": False})
            self.assertIsNotNone(no_norm[0])
            self.assertIsNone(no_norm[0][2].lut_bytes)

        # Subclasses with custom vision consumers opt out cleanly.
        self.assertFalse(PaddleOCRVLImageProcessor.supports_deferred_image_preprocess)
        self.assertFalse(POINTSV15ChatProcessor.supports_deferred_image_preprocess)


class TestGlm4vDeferredPreprocess(CustomTestCase):
    def tearDown(self):
        reset_context()

    def _build_glm_processor(
        self,
        image_processor_cls,
        *,
        mm_preprocessing_device: str = "auto",
        ip_kwargs: dict | None = None,
    ):
        reset_context()
        server_args = ServerArgs(
            model_path="dummy",
            mm_feature_transport="cpu",
            mm_preprocessing_device=mm_preprocessing_device,
            mm_process_config={},
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(server_args, role="test")
        hf = _make_glm_hf_processor(image_processor_cls, **(ip_kwargs or {}))
        tok = hf.tokenizer
        hf_config = SimpleNamespace(
            model_type="glm4v",
            architectures=["Glm4vForConditionalGeneration"],
            image_token_id=tok.convert_tokens_to_ids("<|image|>"),
            video_token_id=tok.convert_tokens_to_ids("<|video|>"),
            image_start_token_id=tok.convert_tokens_to_ids("<|begin_of_image|>"),
            image_end_token_id=tok.convert_tokens_to_ids("<|end_of_image|>"),
            video_start_token_id=tok.convert_tokens_to_ids("<|begin_of_video|>"),
            video_end_token_id=tok.convert_tokens_to_ids("<|end_of_video|>"),
            to_dict=lambda: {"model_type": "glm4v"},
        )
        with (
            patch("sglang.srt.multimodal.processors.glm4v._is_cuda", True),
            patch(
                "sglang.srt.multimodal.processors.base_processor.is_cuda",
                return_value=False,
            ),
            patch(
                "sglang.srt.multimodal.transport.feature_transport._create_cuda_context"
            ),
        ):
            proc = Glm4vImageProcessor(
                hf_config, server_args, hf, None, skip_mm_pool=True
            )
            proc.bind_model_dtype(torch.bfloat16)
        self.addCleanup(proc.shutdown)
        return proc

    def test_glm4v_glm46v_glm5next_defer_and_preserve_canvas_padding(self):
        prompt = "describe <|begin_of_image|><|image|><|end_of_image|> and <|begin_of_image|><|image|><|end_of_image|>"
        img_a = _ramp_image(140, 196)
        img_b = _ramp_image(100, 175)

        for cls, ip_kwargs, expect_pad in (
            (HfGlm4vImageProcessor, {}, False),
            (HfGlm46VImageProcessor, {}, False),
            (
                HfGlm5NextImageProcessor,
                {"min_image_tokens": 16, "max_image_tokens": 8000},
                True,
            ),
        ):
            with self.subTest(cls=cls.__name__):
                proc = self._build_glm_processor(cls, ip_kwargs=ip_kwargs)
                future = Future()
                future.set_result(proc._encode_image_prompt(prompt))
                base_output = BaseMultiModalProcessorOutput(
                    input_text=prompt,
                    images=[img_a, img_b],
                )
                with (
                    patch(
                        "sglang.srt.multimodal.deferred_image_preprocess.is_cuda",
                        return_value=True,
                    ),
                    patch.object(proc, "_processor_call_device", return_value="cuda:0"),
                ):
                    mm_items, input_ids, ret = proc.process_and_combine_mm_data(
                        base_output, proc.mm_tokens, prompt_ids_future=future
                    )
                self.assertEqual(len(mm_items), 2)
                for item in mm_items:
                    self.assertTrue(has_deferred_image_preprocess(item))
                    self.assertEqual(item.feature.dtype, torch.uint8)
                self.assertEqual(tuple(ret.image_grid_thw.shape), (2, 3))
                self.assertEqual(ret.attention_mask.shape[-1], input_ids.numel())
                if expect_pad:
                    spec_b = get_deferred_image_spec(mm_items[1])
                    self.assertGreater(spec_b.pad_bottom + spec_b.pad_right, 0)

    def test_glm4v_respects_mm_preprocessing_device_cpu(self):
        prompt = "describe <|begin_of_image|><|image|><|end_of_image|>"
        proc = self._build_glm_processor(
            HfGlm4vImageProcessor, mm_preprocessing_device="cpu"
        )
        base_output = BaseMultiModalProcessorOutput(
            input_text=prompt, images=[_ramp_image(112, 112)]
        )
        with patch(
            "sglang.srt.multimodal.deferred_image_preprocess.is_cuda", return_value=True
        ):
            mm_items, _, _ = proc.process_and_combine_mm_data(
                base_output, proc.mm_tokens
            )
        self.assertEqual(len(mm_items), 1)
        self.assertFalse(has_deferred_image_preprocess(mm_items[0]))
        self.assertEqual(mm_items[0].feature.dtype, torch.bfloat16)


class TestModelConsumersAndVisionDP(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_mixed_deferred_packed_and_plain_batch_materialization(self):
        lut_bytes = encode_lut_bytes(
            torch.arange(256, dtype=torch.float32).expand(3, 256).contiguous()
        )
        spec_def = DeferredTorchvisionResizeSpec(
            height=32,
            width=32,
            resample_filter="bicubic",
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
            lut_bytes=lut_bytes,
            layout="hwc",
        )
        deferred_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.full((32, 32, 3), 7, dtype=torch.uint8),
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                DEFERRED_IMAGE_PREPROCESS_KEY: spec_def,
            },
        )
        packed_lut = torch.arange(256, dtype=torch.bfloat16).expand(3, 256).contiguous()
        packed_spec = make_packed_pixel_spec(
            packed_lut, channels=3, temporal_repeat=2, patch_elems=16 * 16
        )
        packed_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.full((4, 3 * 256), 9, dtype=torch.uint8),
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                PACKED_PIXEL_PATCHES_KEY: packed_spec,
            },
        )
        plain_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.full((4, 1536), 11.0, dtype=torch.bfloat16),
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        )

        self.assertEqual(
            materialized_pixel_row_count(deferred_item, deferred_item.feature), 4
        )
        self.assertEqual(
            materialized_pixel_row_count(packed_item, packed_item.feature), 4
        )
        self.assertEqual(
            materialized_pixel_row_count(plain_item, plain_item.feature), 4
        )

        def fake_materialize_into(raw, spec, *, out):
            out.fill_(float(raw[0, 0, 0].item()))

        with patch(
            "sglang.srt.multimodal.packed_pixels.materialize_deferred_torchvision_into",
            side_effect=fake_materialize_into,
        ):
            combined = materialize_pixel_features(
                [deferred_item, packed_item, plain_item],
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
            )
        self.assertEqual(tuple(combined.shape), (12, 1536))
        self.assertTrue(torch.all(combined[:4] == 7.0))
        self.assertTrue(torch.all(combined[4:8] == 9.0))
        self.assertTrue(torch.all(combined[8:12] == 11.0))

    @staticmethod
    def _make_dp_model_factories():
        class _DeterministicVisual:
            device = torch.device("cpu")
            dtype = torch.bfloat16
            spatial_merge_size = 2
            out_hidden_size = 4
            embed_dim = 4

            def __call__(self, pixel_values, grid_thw):
                rows = pixel_values.shape[0]
                return (
                    pixel_values.reshape(rows // 4, 4, -1)[:, :, :4]
                    .float()
                    .mean(dim=1)
                    .to(self.dtype)
                )

        class _Qwen3VLDP(Qwen3VLForConditionalGeneration):
            def __init__(self, dp: bool):
                torch.nn.Module.__init__(self)
                self.visual = _DeterministicVisual()
                self.use_data_parallel = dp

        class _Qwen25VLDP(Qwen2_5_VLForConditionalGeneration):
            def __init__(self, dp: bool):
                torch.nn.Module.__init__(self)
                self.visual = _DeterministicVisual()
                self.use_data_parallel = dp
                self.config = SimpleNamespace(
                    vision_config=SimpleNamespace(hidden_size=4, embed_dim=4)
                )

        class _Glm4vDP(Glm4vForConditionalGeneration):
            def __init__(self, dp: bool):
                torch.nn.Module.__init__(self)
                self.visual = _DeterministicVisual()
                self.use_data_parallel = dp

        class _Glm5NextDP(Glm5NextForConditionalGeneration):
            def __init__(self, dp: bool):
                torch.nn.Module.__init__(self)
                self.visual = _DeterministicVisual()
                self.use_data_parallel = dp

        return (
            ("Qwen3VLForConditionalGeneration", _Qwen3VLDP),
            ("Qwen2_5_VLForConditionalGeneration", _Qwen25VLDP),
            ("Glm4vForConditionalGeneration", _Glm4vDP),
            ("Glm5NextForConditionalGeneration", _Glm5NextDP),
        )

    @staticmethod
    def _run_two_pass_dp(run_rank):
        """Run world_size=2 rank functions in two passes with a real all_gather buffer."""
        rank_buffers: list[torch.Tensor] = []

        def record_gather(local, dim=0):
            rank_buffers.append(local.clone())
            return torch.cat([local, local], dim=dim)

        def replay_gather(local, dim=0):
            return torch.cat(rank_buffers, dim=dim)

        fake_mm = SimpleNamespace(mm_feature_transport="cpu")
        final_outputs = []
        for pass_idx, pass_gather in enumerate((record_gather, replay_gather)):
            pass_out = []
            for rank in (0, 1):
                fake_parallel = SimpleNamespace(
                    attn_tp_size=2,
                    attn_tp_rank=rank,
                    tp_size=2,
                    attn_tp_group=SimpleNamespace(all_gather=pass_gather),
                )
                with (
                    patch(
                        "sglang.srt.multimodal.mm_utils.get_parallel",
                        return_value=fake_parallel,
                    ),
                    patch(
                        "sglang.srt.multimodal.mm_utils.get_mm",
                        return_value=fake_mm,
                    ),
                    patch(
                        "sglang.srt.models.qwen3_vl.get_parallel",
                        return_value=fake_parallel,
                    ),
                ):
                    pass_out.append(run_rank(rank, pass_idx))
            if pass_idx == 1:
                final_outputs = pass_out
        return final_outputs

    def test_bundled_multi_grid_encoder_item_dp_matches_unsharded(self):
        """Encoder-only DP requests bundling 2 grids into 1 item must not crash or misorder."""
        patch_dim = 1176
        # Unequal grids: grid 0 has 4 patches (1 token), grid 1 has 8 patches (2 tokens).
        grids = torch.tensor([[1, 2, 2], [1, 2, 4]], dtype=torch.long)
        patches_0 = (
            torch.arange(1, 4 * patch_dim + 1, dtype=torch.float32).reshape(
                4, patch_dim
            )
            / 1000.0
        )
        patches_1 = (
            torch.arange(1, 8 * patch_dim + 1, dtype=torch.float32).reshape(
                8, patch_dim
            )
            / 1000.0
            + 50.0
        )
        bundled_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.cat([patches_0, patches_1], dim=0).to(torch.bfloat16),
            model_specific_data={"image_grid_thw": grids},
        )

        for name, cls in self._make_dp_model_factories():
            with self.subTest(model=name):
                expected = cls(dp=False).get_image_feature([bundled_item])
                dp_model = cls(dp=True)
                outputs = self._run_two_pass_dp(
                    lambda _rank, _p: dp_model.get_image_feature([bundled_item])
                )
                for rank_out in outputs:
                    self.assertTrue(torch.equal(rank_out, expected))

    def test_scheduler_encode_miss_chunk_dp_transfers_only_local_deferred_images(self):
        """Scheduler `_encode_miss_chunk` keeps deferred images on CPU until DP rank selection."""
        # 3 unequal-sized deferred images exercise DP load-balancer reordering:
        # img 0: 32x32 (1 token), img 1: 32x64 (2 tokens), img 2: 64x64 (4 tokens).
        specs_and_shapes = [
            ((32, 32), (1, 2, 2), 1, 11),
            ((32, 64), (1, 2, 4), 2, 23),
            ((64, 64), (1, 4, 4), 4, 37),
        ]
        token_counts = [toks for _, _, toks, _ in specs_and_shapes]

        def _make_items() -> list[MultimodalDataItem]:
            return [
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.full((h, w, 3), fill, dtype=torch.uint8),
                    model_specific_data={
                        "image_grid_thw": torch.tensor([grid], dtype=torch.long),
                        DEFERRED_IMAGE_PREPROCESS_KEY: DeferredTorchvisionResizeSpec(
                            height=h,
                            width=w,
                            resample_filter="bicubic",
                            patch_size=16,
                            merge_size=2,
                            temporal_patch_size=2,
                        ),
                    },
                )
                for (h, w), grid, _, fill in specs_and_shapes
            ]

        def _fill_from_raw(raw: torch.Tensor, spec, *, out: torch.Tensor) -> None:
            base = float(raw[0, 0, 0].item())
            row_ids = torch.arange(
                out.shape[0], device=out.device, dtype=torch.float32
            ).unsqueeze(1)
            out.copy_((base + row_ids * 0.25).expand_as(out).to(out.dtype))

        for name, cls in self._make_dp_model_factories():
            with self.subTest(model=name):
                with patch(
                    "sglang.srt.multimodal.packed_pixels.materialize_deferred_torchvision_into",
                    side_effect=_fill_from_raw,
                ):
                    expected = mm_schedule._encode_miss_chunk(
                        cls(dp=False).get_image_feature,
                        _make_items(),
                        token_counts,
                        device=torch.device("cpu"),
                    )

                # Verify _move_items_to_device leaves deferred CPU items untouched on a
                # non-CPU target device while still synchronizing host_offload_event.
                dp_model = cls(dp=True)
                probe_items = _make_items()
                synced, pre_embed_uploads = [], []
                fake_event = SimpleNamespace(
                    synchronize=lambda: synced.append("sync"), wait=lambda: None
                )
                orig_to = torch.Tensor.to
                with (
                    patch.object(mm_schedule, "host_offload_event", fake_event),
                    patch.object(
                        torch.Tensor,
                        "to",
                        lambda t, *a, **kw: (
                            pre_embed_uploads.append(tuple(t.shape)),
                            orig_to(t, *a, **kw),
                        )[1],
                    ),
                ):
                    mm_schedule._move_items_to_device(
                        probe_items, torch.device("meta"), dp_model.get_image_feature
                    )
                self.assertEqual(pre_embed_uploads, [])
                self.assertEqual(synced, ["sync"])
                self.assertTrue(all(it.feature.is_cpu for it in probe_items))

                transfers_by_rank: dict[int, list[int]] = {0: [], 1: []}

                def _run_rank(rank: int, pass_idx: int):
                    rank_items = _make_items()

                    def _tracked(raw, spec, *, out):
                        if pass_idx == 0:
                            transfers_by_rank[rank].append(int(raw[0, 0, 0].item()))
                        _fill_from_raw(raw, spec, out=out)

                    with patch(
                        "sglang.srt.multimodal.packed_pixels.materialize_deferred_torchvision_into",
                        side_effect=_tracked,
                    ):
                        rank_embeds = mm_schedule._encode_miss_chunk(
                            dp_model.get_image_feature,
                            rank_items,
                            token_counts,
                            device=torch.device("cpu"),
                        )
                    self.assertTrue(all(it.feature.is_cpu for it in rank_items))
                    return rank_embeds

                for rank_embeds in self._run_two_pass_dp(_run_rank):
                    self.assertEqual(len(rank_embeds), len(expected))
                    for actual_emb, exp_emb in zip(rank_embeds, expected):
                        self.assertTrue(torch.equal(actual_emb, exp_emb))

                # Strictly disjoint rank-local materialization covering all 3 images.
                self.assertEqual(
                    set(transfers_by_rank[0]) & set(transfers_by_rank[1]), set()
                )
                self.assertEqual(
                    set(transfers_by_rank[0]) | set(transfers_by_rank[1]), {11, 23, 37}
                )
                self.assertGreater(len(transfers_by_rank[0]), 0)
                self.assertGreater(len(transfers_by_rank[1]), 0)

    def test_transformers_multimodal_consumer_materializes_and_strips_internal_key(
        self,
    ):
        spec = DeferredTorchvisionResizeSpec(
            height=32,
            width=32,
            resample_filter="bicubic",
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
        )
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros((32, 32, 3), dtype=torch.uint8),
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                DEFERRED_IMAGE_PREPROCESS_KEY: spec,
            },
        )
        expected = torch.full((4, 1536), 3.0, dtype=torch.bfloat16)
        captured = {}

        def fake_encoder(pixel_values, **kwargs):
            captured.update(kwargs)
            return pixel_values

        class _TransformersHarness(TransformersMultiModalForCausalLM):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.model = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
                self._mm_feature_kwarg = {"image": "pixel_values"}

            def _get_modality_encoder(self, _m):
                return fake_encoder

            def _get_modality_dtype_device(self, _m):
                return torch.bfloat16, torch.device("cpu")

            def _prepare_mm_item(self, _item, _dev):
                return False

            def _to_tensor_output(self, x):
                return x

        model = _TransformersHarness()

        with patch(
            "sglang.srt.models.transformers.materialize_deferred_image_feature",
            return_value=expected,
        ):
            out = model.get_image_feature([item])
            forward_batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_decode=lambda: False),
                contains_mm_inputs=lambda: True,
                mm_inputs=[SimpleNamespace(mm_items=[item])],
            )
            mm_kwargs = model._collect_mm_kwargs(forward_batch)

        self.assertTrue(torch.equal(out, expected))
        self.assertNotIn(DEFERRED_IMAGE_PREPROCESS_KEY, captured)
        self.assertNotIn(DEFERRED_IMAGE_PREPROCESS_KEY, mm_kwargs)
        self.assertTrue(torch.equal(mm_kwargs["pixel_values"], expected))

    def test_deepseek_v41_unified_and_legacy_deferred_spec_parity(self):
        cfg = SimpleNamespace(
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=1024,
            vision_min_pixels=295936,
            vision_max_wh_ratio=None,
            hidden_size=8,
        )
        img = _ramp_image(128, 192)
        pixels, plan, _, _ = prepare_image_gpu(img, cfg)
        h = plan["height"] // plan["patch_size"]
        w = plan["width"] // plan["patch_size"]

        unified_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=pixels,
            model_specific_data={
                "n_vit_h": h,
                "n_vit_w": w,
                DEFERRED_IMAGE_PREPROCESS_KEY: DeferredDeepseekV41ResizeSpec.from_plan(
                    plan
                ),
            },
        )
        legacy_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=pixels,
            model_specific_data={"n_vit_h": h, "n_vit_w": w, GPU_PLAN_KEY: dict(plan)},
        )

        seen = []

        class _StubDS:
            config = cfg
            use_data_parallel = False
            image_start = torch.zeros(8, dtype=torch.bfloat16)
            image_newline = torch.zeros(8, dtype=torch.bfloat16)
            image_end = torch.zeros(8, dtype=torch.bfloat16)
            _encode_spans = DeepseekV4ForCausalLM._encode_spans

            def vision(self, patches, vh, vw):
                seen.append(patches)
                return patches

            def aligner(self, x, vh, vw):
                r = self.config.vision_downsample_ratio
                return torch.zeros(
                    (((vh + r - 1) // r) * ((vw + r - 1) // r), 8), dtype=x.dtype
                )

        stub = _StubDS()
        DeepseekV4ForCausalLM.get_image_feature(stub, [unified_item])
        DeepseekV4ForCausalLM.get_image_feature(stub, [legacy_item])
        ref = materialize_image_gpu(pixels, plan).to(torch.bfloat16)
        self.assertEqual(len(seen), 2)
        self.assertTrue(torch.equal(seen[0], ref))
        self.assertTrue(torch.equal(seen[1], ref))


if __name__ == "__main__":
    unittest.main()
