"""Unit tests for the unified deferred GPU image preprocessing protocol."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import asyncio
import gc
import io
import unittest
from concurrent.futures import Future
from contextlib import ExitStack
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
    rgb = np.stack(
        [
            r,
            ((yy * 2 + xx) % 256).astype(np.uint8),
            ((yy + xx * 3) % 256).astype(np.uint8),
        ],
        axis=-1,
    )
    a = ((yy + xx * 2) % 256).astype(np.uint8)
    builders = {
        "RGB": lambda: Image.fromarray(rgb, mode="RGB"),
        "RGBA": lambda: Image.fromarray(np.dstack([rgb, a]), mode="RGBA"),
        "L": lambda: Image.fromarray(r, mode="L"),
        "LA": lambda: Image.fromarray(np.dstack([r, a]), mode="LA"),
        "P": lambda: Image.fromarray(rgb, mode="RGB").quantize(64),
    }
    if mode not in builders:
        raise ValueError(mode)
    return builders[mode]()


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_tv_spec(**overrides) -> DeferredTorchvisionResizeSpec:
    return DeferredTorchvisionResizeSpec(
        **{
            "height": 32,
            "width": 32,
            "resample_filter": "bicubic",
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "lut_bytes": None,
            "layout": "hwc",
            **overrides,
        }
    )


def _make_mm_item(
    feature: torch.Tensor,
    *,
    grid=None,
    spec=None,
    offsets=None,
    extra=None,
    modality: Modality = Modality.IMAGE,
) -> MultimodalDataItem:
    msd = dict(extra or {})
    if grid is not None:
        msd["image_grid_thw"] = grid
    if spec is not None:
        msd[DEFERRED_IMAGE_PREPROCESS_KEY] = spec
    return MultimodalDataItem(
        modality=modality,
        feature=feature,
        offsets=offsets,
        model_specific_data=msd,
    )


def _make_word_tokenizer(
    vocab: dict[str, int], specials: list[str], unk: str, **kwargs
) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token=unk))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, **kwargs)
    fast.add_special_tokens({"additional_special_tokens": specials})
    return fast


def _init_test_processor(
    testcase: CustomTestCase,
    proc_cls,
    cuda_flag_target: str,
    hf_config,
    hf,
    *,
    dtype: torch.dtype = torch.bfloat16,
    **server_arg_overrides,
):
    reset_context()
    server_args = ServerArgs(
        model_path="dummy",
        mm_process_config={},
        mm_processor_worker_num=1,
        mm_io_worker_num=2,
        **{"mm_feature_transport": "cpu", **server_arg_overrides},
    )
    publish(server_args, role="test")
    with (
        patch(cuda_flag_target, True),
        patch(
            "sglang.srt.multimodal.processors.base_processor.is_cuda",
            return_value=False,
        ),
        patch("sglang.srt.multimodal.transport.feature_transport._create_cuda_context"),
    ):
        proc = proc_cls(hf_config, server_args, hf, None, skip_mm_pool=True)
        proc.bind_model_dtype(dtype)
    testcase.addCleanup(proc.shutdown)
    return proc


def _make_qwen_config(model_type: str, patch_size: int) -> SimpleNamespace:
    vision = SimpleNamespace(
        patch_size=patch_size,
        spatial_merge_size=2,
        temporal_patch_size=2,
        tokens_per_second=2,
        hidden_size=128,
        embed_dim=128,
    )
    cfg = dict(
        model_type=model_type,
        architectures=["Qwen3VLForConditionalGeneration"],
        vision_start_token_id=1,
        vision_end_token_id=2,
        image_token_id=3,
        video_token_id=4,
    )
    return SimpleNamespace(
        **cfg,
        vision_config=vision,
        to_dict=lambda: {**cfg, "vision_config": vars(vision)},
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
        keys = (
            "raw_bytes",
            "processed_bytes",
            "mm_feature_transport",
            "processor_device",
            "is_cuda_available",
        )
        for expected, *vals in cases:
            self.assertEqual(
                should_defer_gpu_image_preprocess(**dict(zip(keys, vals))), expected
            )

    def test_lut_bytes_round_trip_and_preprocess_cache_accounting(self):
        """Compact/per-channel LUT round-trip and cache-size accounting."""
        x = torch.arange(256, dtype=torch.float32) / 255.0
        shared = ((x - 0.5) / 0.5).expand(3, 256).contiguous()
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1)
        per_ch = (x.view(1, 256) - mean) / std
        shared_bytes, per_ch_bytes = encode_lut_bytes(shared), encode_lut_bytes(per_ch)
        self.assertEqual((len(shared_bytes), len(per_ch_bytes)), (1024, 3072))
        self.assertTrue(torch.equal(_decode_lut_cpu(shared_bytes), shared))
        self.assertTrue(torch.equal(_decode_lut_cpu(per_ch_bytes), per_ch))
        self.assertIsNone(encode_lut_bytes(None))
        self.assertIsNone(_decode_lut_cpu(None))

        raw = torch.zeros((56, 56, 3), dtype=torch.uint8)

        def _artifact_size(lut_bytes: bytes | None) -> int:
            art = QwenVLImagePreprocessArtifact(
                content_digest="a" * 64,
                artifact_key="k",
                feature_hash=1,
                feature=raw.clone(),
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    DEFERRED_IMAGE_PREPROCESS_KEY: _make_tv_spec(
                        height=56, width=56, patch_size=14, lut_bytes=lut_bytes
                    ),
                },
            )
            size = estimate_cache_size_bytes(art)
            self.assertIsNotNone(size)
            return size

        none_size, shared_size, per_ch_size = (
            _artifact_size(None),
            _artifact_size(shared_bytes),
            _artifact_size(per_ch_bytes),
        )
        self.assertGreaterEqual(shared_size - none_size, 1024 - 64)
        self.assertEqual(per_ch_size - shared_size, 2048)

    def test_wire_round_trip_local_and_ring_for_all_specs(self):
        lut_bytes = encode_lut_bytes(
            torch.arange(256, dtype=torch.float32).expand(3, 256).contiguous()
        )
        specs = [
            _make_tv_spec(
                height=112, width=140, patch_size=14, pad_right=28, lut_bytes=lut_bytes
            ),
            _make_tv_spec(
                height=64, width=64, resample_filter="bilinear", layout="chw"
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
                self.assertEqual(
                    LocalDecoder().decode(LocalEncoder().encode(spec)), spec
                )
                item = _make_mm_item(
                    torch.zeros((32, 32, 3), dtype=torch.uint8),
                    offsets=[(0, 3)],
                    spec=spec,
                )
                ring_enc = RingEncoder()
                decoded = RingDecoder(ring_enc.buffers).decode(ring_enc.encode(item))
                self.assertEqual(get_deferred_image_spec(decoded), spec)
                self.assertEqual(decoded.feature.dtype, torch.uint8)

    def test_identity_commits_to_deferred_spec_fields(self):
        raw = (
            torch.arange(32 * 32 * 3, dtype=torch.int64)
            .remainder(256)
            .to(torch.uint8)
            .view(32, 32, 3)
        )
        base_spec, grid = _make_tv_spec(), torch.tensor([[1, 2, 2]])
        item_a = _make_mm_item(raw, grid=grid, spec=base_spec)
        self.assertEqual(
            item_a.cache_key,
            _make_mm_item(raw.clone(), grid=grid, spec=replace(base_spec)).cache_key,
        )
        for changed in (
            replace(base_spec, resample_filter="bilinear"),
            replace(base_spec, version=base_spec.version + 1),
            replace(base_spec, pad_bottom=32),
            replace(base_spec, layout="chw"),
        ):
            self.assertNotEqual(
                item_a.cache_key,
                _make_mm_item(raw.clone(), grid=grid, spec=changed).cache_key,
            )

    def test_mm_buffer_skips_deferred_uint8_items(self):
        deferred_item = _make_mm_item(
            torch.zeros((32, 32, 3), dtype=torch.uint8),
            grid=torch.tensor([[1, 2, 2]]),
            spec=_make_tv_spec(),
            offsets=[(0, 0)],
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
        ip_cfg = {
            "patch_size": patch_size,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "size": {"shortest_edge": 64 * 64, "longest_edge": 2048 * 2048},
            **(ip_kwargs or {}),
        }
        specials = [
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ]
        tok = _make_word_tokenizer(
            {
                "<|endoftext|>": 0,
                **{t: i + 1 for i, t in enumerate(specials)},
                "Describe": 5,
                "and": 6,
            },
            specials,
            "<|endoftext|>",
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
        )
        is_q3 = model_type.startswith("qwen3")
        hf = (Qwen3VLProcessor if is_q3 else Qwen2VLProcessor)(
            image_processor=HfQwen2VLImageProcessor(**ip_cfg),
            tokenizer=tok,
            video_processor=(
                Qwen3VLVideoProcessor if is_q3 else Qwen2VLVideoProcessor
            )(),
        )
        return _init_test_processor(
            self,
            QwenVLImageProcessor,
            "sglang.srt.multimodal.processors.qwen_vl._is_cuda",
            _make_qwen_config(model_type, patch_size),
            hf,
            dtype=model_dtype,
            model_impl="sglang",
            mm_feature_transport=transport,
            mm_preprocessing_device=mm_preprocessing_device,
            mm_preprocess_cache_size_mb=cache_mb,
            mm_preprocess_cache_admission=admission,
        )

    @staticmethod
    def _run_async(
        proc, imgs, prompt, *, cpu_chunked=False, cuda_device=True, extra_patches=()
    ):
        orig_chunked = proc._run_image_processor_chunked
        stack = [
            patch(
                "sglang.srt.multimodal.deferred_image_preprocess.is_cuda",
                return_value=True,
            ),
            *extra_patches,
        ]
        if cuda_device:
            stack.append(
                patch.object(
                    proc, "_fast_image_processor_device", return_value="cuda:0"
                )
            )
        if cpu_chunked:
            stack.append(
                patch.object(
                    proc,
                    "_run_image_processor_chunked",
                    side_effect=lambda p, e, kw, _d: orig_chunked(
                        p, e, {**kw, "device": "cpu"}, "cpu"
                    ),
                )
            )
        with ExitStack() as es:
            for cm in stack:
                es.enter_context(cm)
            return asyncio.run(
                proc.process_mm_data_async(
                    imgs, prompt, GenerateReqInput(text=prompt, image_data=imgs)
                )
            )

    def test_cache_off_defers_and_skips_tokenizer_gpu_preprocess(self):
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        img = _png_bytes(_ramp_image(128, 192))
        proc = self._build_processor(cache_mb=0, transport="cpu")
        out = self._run_async(
            proc,
            [img],
            prompt,
            extra_patches=(
                patch.object(
                    proc,
                    "_run_image_processor_chunked",
                    side_effect=AssertionError("eager preprocess must not run"),
                ),
            ),
        )
        self.assertEqual(len(out.mm_items), 1)
        item = out.mm_items[0]
        self.assertTrue(has_deferred_image_preprocess(item))
        self.assertFalse(has_packed_pixel_patches(item))
        self.assertEqual(item.feature.dtype, torch.uint8)
        self.assertEqual(tuple(item.feature.shape), (128, 192, 3))
        spec = get_deferred_image_spec(item)
        self.assertIsInstance(spec, DeferredTorchvisionResizeSpec)
        self.assertEqual((spec.layout, spec.grid_thw), ("hwc", (1, 8, 12)))
        self.assertTrue(torch.equal(item.image_grid_thw, torch.tensor([[1, 8, 12]])))

    def test_respects_mm_preprocessing_device_cpu_and_cuda_ipc(self):
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        img = _png_bytes(_ramp_image(64, 64))

        # --mm-preprocessing-device cpu MUST stay on CPU (never defer to GPU).
        proc_cpu = self._build_processor(
            cache_mb=0, transport="cpu", mm_preprocessing_device="cpu"
        )
        out_cpu = self._run_async(proc_cpu, [img], prompt, cuda_device=False)
        self.assertFalse(has_deferred_image_preprocess(out_cpu.mm_items[0]))
        self.assertEqual(out_cpu.mm_items[0].feature.dtype, torch.bfloat16)

        # --mm-feature-transport cuda_ipc keeps features on device (never defer).
        proc_ipc = self._build_processor(cache_mb=0, transport="cuda_ipc")
        out_ipc = self._run_async(
            proc_ipc,
            [img],
            prompt,
            extra_patches=(
                patch.object(
                    proc_ipc,
                    "_run_image_processor_chunked",
                    return_value=(
                        [torch.zeros((16, 1536), dtype=torch.bfloat16)],
                        torch.tensor([[1, 4, 4]]),
                        [("gpu", False)],
                    ),
                ),
                patch.object(
                    proc_ipc,
                    "_prepare_mm_items_for_transport",
                    side_effect=lambda xs: xs,
                ),
            ),
        )
        self.assertFalse(has_deferred_image_preprocess(out_ipc.mm_items[0]))

    def test_packed_cache_keeps_packed_uint8_and_defers_without_packing(self):
        """With preprocess cache packing active, keep packed uint8; otherwise defer under byte guard."""
        prompt = (
            "Describe <|vision_start|><|image_pad|><|vision_end|> and "
            "<|vision_start|><|image_pad|><|vision_end|>"
        )
        # Max pixels = 128*128: small (96x128) defers when cache off; large (512x512) stays eager.
        small, large = (
            _png_bytes(_ramp_image(96, 128)),
            _png_bytes(_ramp_image(512, 512)),
        )
        size_kw = {"size": {"shortest_edge": 64 * 64, "longest_edge": 128 * 128}}
        proc = self._build_processor(cache_mb=64, admission="reuse", ip_kwargs=size_kw)
        turns = [
            self._run_async(proc, [small, large], prompt, cpu_chunked=True)
            for _ in range(3)
        ]
        for out in turns:
            for idx in (0, 1):
                self.assertFalse(has_deferred_image_preprocess(out.mm_items[idx]))
                self.assertTrue(has_packed_pixel_patches(out.mm_items[idx]))
                self.assertEqual(out.mm_items[idx].feature.dtype, torch.uint8)
        for idx in (0, 1):
            self.assertEqual(
                turns[0].mm_items[idx].identity, turns[1].mm_items[idx].identity
            )
            self.assertEqual(
                turns[1].mm_items[idx].identity, turns[2].mm_items[idx].identity
            )

        proc_off = self._build_processor(cache_mb=0, ip_kwargs=size_kw)
        out_off = self._run_async(proc_off, [small, large], prompt, cpu_chunked=True)
        self.assertTrue(has_deferred_image_preprocess(out_off.mm_items[0]))
        self.assertFalse(has_deferred_image_preprocess(out_off.mm_items[1]))

    def test_exact_planner_handles_modes_options_and_inexact_fallbacks(self):
        exact_ip = with_exact_gpu_image_preprocess(
            SimpleNamespace(image_processor=HfQwen2VLImageProcessor())
        ).image_processor

        def plan(imgs, kw):
            return plan_deferred_exact_gpu_images(
                exact_ip,
                imgs,
                kw,
                mm_feature_transport="cpu",
                processor_device="cuda:0",
                transport_dtype=torch.bfloat16,
            )

        with patch(
            "sglang.srt.multimodal.deferred_image_preprocess.is_cuda", return_value=True
        ):
            images = [
                *(_ramp_image(64, 96, m) for m in ("RGB", "RGBA", "L", "LA", "P")),
                torch.randint(0, 256, (3, 64, 96), dtype=torch.uint8),
                torch.linspace(0, 1, 3 * 64 * 96).view(3, 64, 96),
            ]
            planned = plan(images, {})
            for idx in range(5):
                tensor, _, spec = planned[idx]
                self.assertEqual(
                    (tensor.dtype, tuple(tensor.shape), spec.layout),
                    (torch.uint8, (64, 96, 3), "hwc"),
                )
            self.assertEqual(planned[5][2].layout, "chw")
            self.assertIsNone(planned[6])
            self.assertEqual(
                plan(images[:1], {"resample": Image.Resampling.LANCZOS}), [None]
            )
            self.assertIsNone(
                plan(images[:1], {"do_rescale": False, "do_normalize": False})[0][
                    2
                ].lut_bytes
            )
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
        tok = _make_word_tokenizer(
            {
                w: i
                for i, w in enumerate(["[UNK]", "[PAD]", "describe", "and", "click"])
            },
            [
                "<|image|>",
                "<|video|>",
                "<|begin_of_image|>",
                "<|end_of_image|>",
                "<|begin_of_video|>",
                "<|end_of_video|>",
            ],
            "[UNK]",
            unk_token="[UNK]",
            pad_token="[PAD]",
        )
        hf = Glm4vProcessor(
            image_processor=image_processor_cls(**(ip_kwargs or {})),
            tokenizer=tok,
            video_processor=Glm4vVideoProcessor(),
        )
        tid = tok.convert_tokens_to_ids
        hf_config = SimpleNamespace(
            model_type="glm4v",
            architectures=["Glm4vForConditionalGeneration"],
            image_token_id=tid("<|image|>"),
            video_token_id=tid("<|video|>"),
            image_start_token_id=tid("<|begin_of_image|>"),
            image_end_token_id=tid("<|end_of_image|>"),
            video_start_token_id=tid("<|begin_of_video|>"),
            video_end_token_id=tid("<|end_of_video|>"),
            to_dict=lambda: {"model_type": "glm4v"},
        )
        return _init_test_processor(
            self,
            Glm4vImageProcessor,
            "sglang.srt.multimodal.processors.glm4v._is_cuda",
            hf_config,
            hf,
            mm_preprocessing_device=mm_preprocessing_device,
        )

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
        grid = torch.tensor([[1, 2, 2]])
        deferred_item = _make_mm_item(
            torch.full((32, 32, 3), 7, dtype=torch.uint8),
            grid=grid,
            spec=_make_tv_spec(lut_bytes=lut_bytes),
        )
        packed_lut = torch.arange(256, dtype=torch.bfloat16).expand(3, 256).contiguous()
        packed_spec = make_packed_pixel_spec(
            packed_lut, channels=3, temporal_repeat=2, patch_elems=16 * 16
        )
        packed_item = _make_mm_item(
            torch.full((4, 3 * 256), 9, dtype=torch.uint8),
            grid=grid,
            extra={PACKED_PIXEL_PATCHES_KEY: packed_spec},
        )
        plain_item = _make_mm_item(
            torch.full((4, 1536), 11.0, dtype=torch.bfloat16), grid=grid
        )
        for it in (deferred_item, packed_item, plain_item):
            self.assertEqual(materialized_pixel_row_count(it, it.feature), 4)

        with patch(
            "sglang.srt.multimodal.packed_pixels.materialize_deferred_torchvision_into",
            side_effect=lambda raw, _s, *, out: out.fill_(float(raw[0, 0, 0].item())),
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
            device, dtype, spatial_merge_size, out_hidden_size, embed_dim = (
                torch.device("cpu"),
                torch.bfloat16,
                2,
                4,
                4,
            )

            def __call__(self, pixel_values, grid_thw):
                rows = pixel_values.shape[0]
                return (
                    pixel_values.reshape(rows // 4, 4, -1)[:, :, :4]
                    .float()
                    .mean(dim=1)
                    .to(self.dtype)
                )

        def _make_cls(base):
            def _init(self, dp: bool):
                torch.nn.Module.__init__(self)
                self.visual = _DeterministicVisual()
                self.use_data_parallel = dp
                self.config = SimpleNamespace(
                    vision_config=SimpleNamespace(hidden_size=4, embed_dim=4)
                )

            return type(base.__name__, (base,), {"__init__": _init})

        return tuple(
            (base.__name__, _make_cls(base))
            for base in (
                Qwen3VLForConditionalGeneration,
                Qwen2_5_VLForConditionalGeneration,
                Glm4vForConditionalGeneration,
                Glm5NextForConditionalGeneration,
            )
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
        p0 = (
            torch.arange(1, 4 * patch_dim + 1, dtype=torch.float32).view(4, patch_dim)
            / 1000.0
        )
        p1 = (
            torch.arange(1, 8 * patch_dim + 1, dtype=torch.float32).view(8, patch_dim)
            / 1000.0
            + 50.0
        )
        bundled_item = _make_mm_item(
            torch.cat([p0, p1], dim=0).to(torch.bfloat16), grid=grids
        )
        for name, cls in self._make_dp_model_factories():
            with self.subTest(model=name):
                expected = cls(dp=False).get_image_feature([bundled_item])
                dp_model = cls(dp=True)
                for rank_out in self._run_two_pass_dp(
                    lambda _rank, _p: dp_model.get_image_feature([bundled_item])
                ):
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
                _make_mm_item(
                    torch.full((h, w, 3), fill, dtype=torch.uint8),
                    grid=torch.tensor([grid], dtype=torch.long),
                    spec=_make_tv_spec(height=h, width=w),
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

                # Verify _move_items_to_device skips pre-embed uploads AND skips
                # unrelated host_offload_event.synchronize() for fresh deferred images,
                # uses stream.wait_event for offloaded non-deferred CUDA uploads, and
                # synchronizes when an offloaded tensor is read on CPU.
                dp_model = cls(dp=True)
                probe_items = _make_items()
                unrelated_video_cpu = torch.zeros((4, 8), dtype=torch.bfloat16)
                synced, waited, pre_embed_uploads = [], [], []
                fake_event = SimpleNamespace(
                    synchronize=lambda: synced.append("sync"), wait=lambda: None
                )
                fake_stream = SimpleNamespace(wait_event=lambda ev: waited.append(ev))
                orig_to = torch.Tensor.to
                mm_schedule.record_host_offload_event(
                    fake_event, (unrelated_video_cpu,)
                )
                try:
                    with patch.object(
                        torch.Tensor,
                        "to",
                        lambda t, *a, **kw: (
                            pre_embed_uploads.append(tuple(t.shape)),
                            orig_to(t, *a, **kw),
                        )[1],
                    ):
                        mm_schedule._move_items_to_device(
                            probe_items,
                            torch.device("meta"),
                            dp_model.get_image_feature,
                        )
                    self.assertEqual(pre_embed_uploads, [])
                    self.assertEqual(synced, [])
                    self.assertTrue(all(it.feature.is_cpu for it in probe_items))

                    # Offloaded non-deferred CUDA upload uses stream.wait_event without host sync.
                    if not mm_schedule._can_skip_pre_embed_feature_move(
                        dp_model.get_image_feature
                    ):
                        cuda_item = MultimodalDataItem(
                            modality=Modality.VIDEO, feature=unrelated_video_cpu
                        )
                        with (
                            patch(
                                "sglang.srt.managers.mm_schedule.torch.cuda.current_stream",
                                return_value=fake_stream,
                            ),
                            patch.object(torch.Tensor, "to", lambda t, *a, **kw: t),
                        ):
                            mm_schedule._move_items_to_device(
                                [cuda_item],
                                torch.device("cuda", 0),
                                dp_model.get_image_feature,
                            )
                        self.assertEqual(waited, [fake_event])
                        self.assertEqual(synced, [])

                    # Genuinely offloaded buffer read on CPU MUST synchronize once.
                    mm_schedule._move_items_to_device(
                        [
                            MultimodalDataItem(
                                modality=Modality.VIDEO, feature=unrelated_video_cpu
                            )
                        ],
                        torch.device("cpu"),
                        dp_model.get_image_feature,
                    )
                    self.assertEqual(synced, ["sync"])
                    self.assertIsNone(mm_schedule.host_offload_event)

                    # Releasing the last tracked offloaded tensor clears host_offload_event.
                    temp_offload = torch.zeros((2, 2), dtype=torch.bfloat16)
                    mm_schedule.record_host_offload_event(fake_event, (temp_offload,))
                    self.assertIs(mm_schedule.host_offload_event, fake_event)
                    del temp_offload
                    gc.collect()
                    self.assertIsNone(mm_schedule.host_offload_event)
                finally:
                    mm_schedule.host_offload_event = None
                    mm_schedule._host_offload_tracked_event = None
                    mm_schedule._host_offload_pending.clear()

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

                self.assertEqual(
                    set(transfers_by_rank[0]) & set(transfers_by_rank[1]), set()
                )
                self.assertEqual(
                    set(transfers_by_rank[0]) | set(transfers_by_rank[1]), {11, 23, 37}
                )
                self.assertTrue(transfers_by_rank[0] and transfers_by_rank[1])

    def test_transformers_multimodal_consumer_materializes_and_strips_internal_key(
        self,
    ):
        item = _make_mm_item(
            torch.zeros((32, 32, 3), dtype=torch.uint8),
            grid=torch.tensor([[1, 2, 2]]),
            spec=_make_tv_spec(),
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

        def _make_item(extra):
            return MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=pixels,
                model_specific_data={"n_vit_h": h, "n_vit_w": w, **extra},
            )

        unified_item = _make_item(
            {
                DEFERRED_IMAGE_PREPROCESS_KEY: DeferredDeepseekV41ResizeSpec.from_plan(
                    plan
                )
            }
        )
        legacy_item = _make_item({GPU_PLAN_KEY: dict(plan)})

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
