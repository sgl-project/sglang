"""Unit tests for the unified deferred GPU image preprocessing protocol."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import asyncio
import gc
import io
import unittest
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Glm4vImageProcessor as HfGlm4vImageProcessor
from transformers import (
    Glm4vProcessor,
    Glm4vVideoProcessor,
)
from transformers import Glm5NextImageProcessor as HfGlm5NextImageProcessor
from transformers import Glm46VImageProcessor as HfGlm46VImageProcessor
from transformers import (
    PreTrainedTokenizerFast,
)
from transformers import Qwen2VLImageProcessor as HfQwen2VLImageProcessor
from transformers import (
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.models import qwen3_vl as qwen3_vl_mod
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.models.glm4v import Glm4vForConditionalGeneration
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.transformers import TransformersMultiModalForCausalLM
from sglang.srt.multimodal import deferred_image_preprocess as dip
from sglang.srt.multimodal import mm_utils as mm_utils_mod
from sglang.srt.multimodal import packed_pixels as packed_pixels_mod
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
    has_deferred_image_preprocess,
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
)
from sglang.srt.multimodal.processors import kimi_k3 as kimi_k3_mod
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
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
    r, g, b, a = (
        ((yy * s + xx * t) % 256).astype(np.uint8)
        for s, t in ((1, 1), (2, 1), (1, 3), (1, 2))
    )
    rgb = np.stack([r, g, b], axis=-1)
    if mode == "P":
        return Image.fromarray(rgb, mode="RGB").quantize(64)
    arr = {
        "RGB": rgb,
        "RGBA": np.dstack([rgb, a]),
        "L": r,
        "LA": np.dstack([r, a]),
    }[mode]
    return Image.fromarray(arr, mode=mode)


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_tv_spec(
    height=32, width=32, resample_filter="bicubic", patch_size=16, **kw
) -> DeferredTorchvisionResizeSpec:
    return DeferredTorchvisionResizeSpec(
        height, width, resample_filter, patch_size, 2, 2, **kw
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
        modality=modality, feature=feature, offsets=offsets, model_specific_data=msd
    )


def _reset_mm_offload_state() -> None:
    mm_schedule.host_offload_event = None
    mm_schedule._reusable_host_offload_event = None
    mm_schedule._host_offload_tracked_event = None
    mm_schedule._host_offload_pending.clear()


@contextmanager
def _count_calls(target, attr: str):
    orig = getattr(target, attr)
    calls = [0]

    def _wrapped(*a, **kw):
        calls[0] += 1
        return orig(*a, **kw)

    with patch.object(target, attr, side_effect=_wrapped):
        yield calls


def _make_word_tokenizer(
    vocab: dict[str, int], specials: list[str], unk: str, **kwargs
) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token=unk))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, **kwargs)
    fast.add_special_tokens({"additional_special_tokens": specials})
    return fast


def _init_test_processor(
    testcase: CustomTestCase, proc_cls, cuda_flag_target: str, hf_config, hf, **kw
):
    reset_context()
    server_args = ServerArgs(
        model_path="dummy",
        mm_process_config={},
        mm_processor_worker_num=1,
        mm_io_worker_num=2,
        **{"mm_feature_transport": "cpu", **kw},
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
        proc.bind_model_dtype(torch.bfloat16)
    testcase.addCleanup(proc.shutdown)
    return proc


class TestDeferredGuardAndWire(CustomTestCase):
    def test_should_defer_guard_truth_table(self):
        self.assertIs(envs.SGLANG_MM_DEFERRED_IMAGE_PREPROCESS.default, True)
        keys = (
            "raw_bytes",
            "processed_bytes",
            "mm_feature_transport",
            "processor_device",
            "is_cuda_available",
        )
        for expected, *vals in (
            (True, 100, 400, "cpu", "cuda:0", True),
            (True, 400, 400, "cpu", "cuda:0", True),
            (False, 401, 400, "cpu", "cuda:0", True),
            (False, 100, 400, "cuda_ipc", "cuda:0", True),
            (False, 100, 400, "cuda_vmm", "cuda:0", True),
            # --mm-preprocessing-device cpu must never defer to GPU.
            (False, 100, 400, "cpu", "cpu", True),
            (False, 100, 400, "cpu", "cuda:0", False),
            (False, 0, 400, "cpu", "cuda:0", True),
        ):
            self.assertEqual(
                dip.should_defer_gpu_image_preprocess(**dict(zip(keys, vals))), expected
            )
        base_kw = dict(zip(keys, (100, 400, "cpu", "cuda:0", True)))
        self.assertFalse(
            dip.should_defer_gpu_image_preprocess(**base_kw, enabled=False)
        )
        with envs.SGLANG_MM_DEFERRED_IMAGE_PREPROCESS.override(False):
            self.assertFalse(dip.should_defer_gpu_image_preprocess(**base_kw))
            self.assertTrue(
                dip.should_defer_gpu_image_preprocess(**base_kw, enabled=True)
            )

    def test_kimi_k3_respects_deferred_kill_switch(self):
        cfg = SimpleNamespace(
            patch_size=14,
            merge_kernel_size=2,
            in_patch_limit=4096,
            patch_limit_on_one_side=512,
            fixed_output_tokens=None,
        )
        stub = SimpleNamespace(
            _feature_transport=SimpleNamespace(mm_feature_transport="cpu"),
            _processor=SimpleNamespace(preprocess_config=cfg),
        )
        img = _ramp_image(64, 64)
        with (
            patch.object(kimi_k3_mod, "is_cuda", return_value=True),
            patch.object(dip, "is_cuda", return_value=True),
        ):
            self.assertTrue(
                KimiK3ImageProcessor._should_defer_gpu_preprocessing(stub, [img])
            )
            with envs.SGLANG_MM_DEFERRED_IMAGE_PREPROCESS.override(False):
                self.assertFalse(
                    KimiK3ImageProcessor._should_defer_gpu_preprocessing(stub, [img])
                )

    def test_lut_bytes_round_trip_and_preprocess_cache_accounting(self):
        """Compact/per-channel LUT round-trip and cache-size accounting."""
        x = torch.arange(256, dtype=torch.float32) / 255.0
        shared = ((x - 0.5) / 0.5).expand(3, 256).contiguous()
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1)
        per_ch = (x.view(1, 256) - mean) / std
        shared_b, per_ch_b = dip.encode_lut_bytes(shared), dip.encode_lut_bytes(per_ch)
        self.assertEqual((len(shared_b), len(per_ch_b)), (1024, 3072))
        self.assertTrue(torch.equal(dip._decode_lut_cpu(shared_b), shared))
        self.assertTrue(torch.equal(dip._decode_lut_cpu(per_ch_b), per_ch))
        self.assertIsNone(dip.encode_lut_bytes(None))
        self.assertIsNone(dip._decode_lut_cpu(None))

        raw = torch.zeros((56, 56, 3), dtype=torch.uint8)
        sizes = [
            estimate_cache_size_bytes(
                QwenVLImagePreprocessArtifact(
                    "a" * 64,
                    "k",
                    1,
                    raw.clone(),
                    {
                        "image_grid_thw": torch.tensor([[1, 4, 4]]),
                        DEFERRED_IMAGE_PREPROCESS_KEY: _make_tv_spec(
                            56, 56, patch_size=14, lut_bytes=lb
                        ),
                    },
                )
            )
            for lb in (None, shared_b, per_ch_b)
        ]
        self.assertTrue(all(s is not None for s in sizes))
        self.assertGreaterEqual(sizes[1] - sizes[0], 1024 - 64)
        self.assertEqual(sizes[2] - sizes[1], 2048)

    def test_wire_round_trip_local_and_ring_for_all_specs(self):
        lut_b = dip.encode_lut_bytes(
            torch.arange(256, dtype=torch.float32).expand(3, 256).contiguous()
        )
        specs = (
            _make_tv_spec(112, 140, patch_size=14, pad_right=28, lut_bytes=lut_b),
            _make_tv_spec(64, 64, "bilinear", layout="chw"),
            DeferredDeepseekV41ResizeSpec(224, 224, 168, 224, 28, 0, 14),
            KimiK3DeferredPreprocessing(
                "gpu", [0.5] * 3, [0.5] * 3, None, {"num_tokens": 4}
            ),
        )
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
                self.assertEqual(dip.get_deferred_image_spec(decoded), spec)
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
        cache_mb=0,
        transport="cpu",
        mm_preprocessing_device="auto",
        ip_kwargs=None,
    ) -> QwenVLImageProcessor:
        sp = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
        vocab = {
            "<|endoftext|>": 0,
            **{t: i + 1 for i, t in enumerate(sp)},
            "Describe": 5,
            "and": 6,
        }
        tok = _make_word_tokenizer(
            vocab,
            sp,
            "<|endoftext|>",
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
        )
        ip = HfQwen2VLImageProcessor(
            **{
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5] * 3,
                "image_std": [0.5] * 3,
                "size": {"shortest_edge": 4096, "longest_edge": 2048 * 2048},
                **(ip_kwargs or {}),
            }
        )
        hf = Qwen3VLProcessor(ip, tok, video_processor=Qwen3VLVideoProcessor())
        vis = SimpleNamespace(
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            tokens_per_second=2,
            hidden_size=128,
            embed_dim=128,
        )
        cfg = dict(
            model_type="qwen3_5_moe",
            architectures=["Qwen3VLForConditionalGeneration"],
            vision_start_token_id=1,
            vision_end_token_id=2,
            image_token_id=3,
            video_token_id=4,
        )
        hf_cfg = SimpleNamespace(
            **cfg,
            vision_config=vis,
            to_dict=lambda: {**cfg, "vision_config": vars(vis)},
        )
        return _init_test_processor(
            self,
            QwenVLImageProcessor,
            "sglang.srt.multimodal.processors.qwen_vl._is_cuda",
            hf_cfg,
            hf,
            model_impl="sglang",
            mm_feature_transport=transport,
            mm_preprocessing_device=mm_preprocessing_device,
            mm_preprocess_cache_size_mb=cache_mb,
            mm_preprocess_cache_admission="reuse",
        )

    @staticmethod
    def _run_async(
        proc, imgs, prompt, *, cpu_chunked=False, cuda_device=True, extra_patches=()
    ):
        orig_chunked = proc._run_image_processor_chunked
        with ExitStack() as es:
            es.enter_context(patch.object(dip, "is_cuda", return_value=True))
            for cm in extra_patches:
                es.enter_context(cm)
            if cuda_device:
                es.enter_context(
                    patch.object(
                        proc, "_fast_image_processor_device", return_value="cuda:0"
                    )
                )
            if cpu_chunked:
                es.enter_context(
                    patch.object(
                        proc,
                        "_run_image_processor_chunked",
                        side_effect=lambda p, e, kw, _d: orig_chunked(
                            p, e, {**kw, "device": "cpu"}, "cpu"
                        ),
                    )
                )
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
        spec = dip.get_deferred_image_spec(item)
        self.assertIsInstance(spec, DeferredTorchvisionResizeSpec)
        self.assertEqual((spec.layout, spec.grid_thw), ("hwc", (1, 8, 12)))
        self.assertTrue(torch.equal(item.image_grid_thw, torch.tensor([[1, 8, 12]])))

    def test_respects_mm_preprocessing_device_cpu_cuda_ipc_and_kill_switch(self):
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        img = _png_bytes(_ramp_image(64, 64))

        # --mm-preprocessing-device cpu MUST stay on CPU (never defer to GPU).
        proc_cpu = self._build_processor(mm_preprocessing_device="cpu")
        out_cpu = self._run_async(proc_cpu, [img], prompt, cuda_device=False)
        self.assertFalse(has_deferred_image_preprocess(out_cpu.mm_items[0]))
        self.assertEqual(out_cpu.mm_items[0].feature.dtype, torch.bfloat16)

        # SGLANG_MM_DEFERRED_IMAGE_PREPROCESS=0 disables deferral on eager GPU path.
        proc_off = self._build_processor()
        with envs.SGLANG_MM_DEFERRED_IMAGE_PREPROCESS.override(False):
            out_off = self._run_async(proc_off, [img], prompt, cpu_chunked=True)
        self.assertFalse(has_deferred_image_preprocess(out_off.mm_items[0]))
        self.assertEqual(out_off.mm_items[0].feature.dtype, torch.bfloat16)

        # --mm-feature-transport cuda_ipc keeps features on device (never defer).
        proc_ipc = self._build_processor(transport="cuda_ipc")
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
                    proc_ipc, "_prepare_mm_items_for_transport", side_effect=lambda x: x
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
        small, large = (
            _png_bytes(_ramp_image(96, 128)),
            _png_bytes(_ramp_image(512, 512)),
        )
        size_kw = {"size": {"shortest_edge": 64 * 64, "longest_edge": 128 * 128}}
        proc = self._build_processor(cache_mb=64, ip_kwargs=size_kw)
        turns = [
            self._run_async(proc, [small, large], prompt, cpu_chunked=True)
            for _ in range(3)
        ]
        for idx in (0, 1):
            ids = [t.mm_items[idx].identity for t in turns]
            self.assertEqual(ids[0], ids[1])
            self.assertEqual(ids[1], ids[2])
            for t in turns:
                it = t.mm_items[idx]
                self.assertFalse(has_deferred_image_preprocess(it))
                self.assertTrue(has_packed_pixel_patches(it))
                self.assertEqual(it.feature.dtype, torch.uint8)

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

        with patch.object(dip, "is_cuda", return_value=True):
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
            with envs.SGLANG_MM_DEFERRED_IMAGE_PREPROCESS.override(False):
                self.assertEqual(plan(images[:2], {}), [None, None])
        self.assertFalse(PaddleOCRVLImageProcessor.supports_deferred_image_preprocess)
        self.assertFalse(POINTSV15ChatProcessor.supports_deferred_image_preprocess)


class TestGlm4vDeferredPreprocess(CustomTestCase):
    def tearDown(self):
        reset_context()

    def _build_glm_processor(
        self, ip_cls, *, mm_preprocessing_device="auto", ip_kwargs=None
    ):
        tok = _make_word_tokenizer(
            {w: i for i, w in enumerate(["[UNK]", "[PAD]", "describe", "and"])},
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
            image_processor=ip_cls(**(ip_kwargs or {})),
            tokenizer=tok,
            video_processor=Glm4vVideoProcessor(),
        )
        tid = tok.convert_tokens_to_ids
        hf_cfg = SimpleNamespace(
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
            hf_cfg,
            hf,
            mm_preprocessing_device=mm_preprocessing_device,
        )

    @staticmethod
    def _run_glm(proc, prompt, images, *, cuda_device=True, with_future=False):
        future = None
        if with_future:
            future = Future()
            future.set_result(proc._encode_image_prompt(prompt))
        base = BaseMultiModalProcessorOutput(input_text=prompt, images=images)
        with ExitStack() as es:
            es.enter_context(patch.object(dip, "is_cuda", return_value=True))
            if cuda_device:
                es.enter_context(
                    patch.object(proc, "_processor_call_device", return_value="cuda:0")
                )
            return proc.process_and_combine_mm_data(
                base, proc.mm_tokens, prompt_ids_future=future
            )

    def test_glm4v_glm46v_glm5next_defer_and_preserve_canvas_padding(self):
        prompt = "describe <|begin_of_image|><|image|><|end_of_image|> and <|begin_of_image|><|image|><|end_of_image|>"
        imgs = [_ramp_image(140, 196), _ramp_image(100, 175)]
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
                mm_items, input_ids, ret = self._run_glm(
                    proc, prompt, imgs, with_future=True
                )
                self.assertEqual(len(mm_items), 2)
                for item in mm_items:
                    self.assertTrue(has_deferred_image_preprocess(item))
                    self.assertEqual(item.feature.dtype, torch.uint8)
                self.assertEqual(tuple(ret.image_grid_thw.shape), (2, 3))
                self.assertEqual(ret.attention_mask.shape[-1], input_ids.numel())
                if expect_pad:
                    spec_b = dip.get_deferred_image_spec(mm_items[1])
                    self.assertGreater(spec_b.pad_bottom + spec_b.pad_right, 0)

    def test_glm4v_respects_mm_preprocessing_device_cpu_and_kill_switch(self):
        prompt = "describe <|begin_of_image|><|image|><|end_of_image|>"
        img = _ramp_image(112, 112)
        proc_cpu = self._build_glm_processor(
            HfGlm4vImageProcessor, mm_preprocessing_device="cpu"
        )
        items_cpu, _, _ = self._run_glm(proc_cpu, prompt, [img], cuda_device=False)
        self.assertEqual(len(items_cpu), 1)
        self.assertFalse(has_deferred_image_preprocess(items_cpu[0]))
        self.assertEqual(items_cpu[0].feature.dtype, torch.bfloat16)

        proc_off = self._build_glm_processor(HfGlm4vImageProcessor)
        with envs.SGLANG_MM_DEFERRED_IMAGE_PREPROCESS.override(False):
            items_off, _, _ = self._run_glm(proc_off, prompt, [img], cuda_device=False)
        self.assertFalse(has_deferred_image_preprocess(items_off[0]))
        self.assertEqual(items_off[0].feature.dtype, torch.bfloat16)


class TestModelConsumersAndVisionDP(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_mixed_deferred_packed_and_plain_batch_materialization(self):
        lut_b = dip.encode_lut_bytes(
            torch.arange(256, dtype=torch.float32).expand(3, 256).contiguous()
        )
        grid = torch.tensor([[1, 2, 2]])
        deferred_item = _make_mm_item(
            torch.full((32, 32, 3), 7, dtype=torch.uint8),
            grid=grid,
            spec=_make_tv_spec(lut_bytes=lut_b),
        )
        packed_lut = torch.arange(256, dtype=torch.bfloat16).expand(3, 256).contiguous()
        packed_spec = packed_pixels_mod.make_packed_pixel_spec(
            packed_lut, channels=3, temporal_repeat=2, patch_elems=256
        )
        packed_item = _make_mm_item(
            torch.full((4, 768), 9, dtype=torch.uint8),
            grid=grid,
            extra={PACKED_PIXEL_PATCHES_KEY: packed_spec},
        )
        plain_item = _make_mm_item(
            torch.full((4, 1536), 11.0, dtype=torch.bfloat16), grid=grid
        )
        for it in (deferred_item, packed_item, plain_item):
            self.assertEqual(
                packed_pixels_mod.materialized_pixel_row_count(it, it.feature), 4
            )
        with patch.object(
            packed_pixels_mod,
            "materialize_deferred_torchvision_into",
            side_effect=lambda raw, _s, *, out: out.fill_(float(raw[0, 0, 0].item())),
        ):
            combined = packed_pixels_mod.materialize_pixel_features(
                [deferred_item, packed_item, plain_item],
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
            )
        self.assertEqual(tuple(combined.shape), (12, 1536))
        for sl, val in ((slice(0, 4), 7.0), (slice(4, 8), 9.0), (slice(8, 12), 11.0)):
            self.assertTrue(torch.all(combined[sl] == val))

    @staticmethod
    def _make_dp_model_factories():
        class _Visual:
            device, dtype = torch.device("cpu"), torch.bfloat16
            spatial_merge_size, out_hidden_size, embed_dim = 2, 4, 4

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
                self.visual, self.use_data_parallel = _Visual(), dp
                self.config = SimpleNamespace(
                    vision_config=SimpleNamespace(hidden_size=4, embed_dim=4)
                )

            return type(base.__name__, (base,), {"__init__": _init})

        return tuple(
            (b.__name__, _make_cls(b))
            for b in (
                Qwen3VLForConditionalGeneration,
                Qwen2_5_VLForConditionalGeneration,
                Glm4vForConditionalGeneration,
                Glm5NextForConditionalGeneration,
            )
        )

    @staticmethod
    def _run_two_pass_dp(run_rank):
        """Run world_size=2 rank functions in two passes with a real all_gather buffer."""
        bufs: list[torch.Tensor] = []

        def rec(local, dim=0):
            bufs.append(local.clone())
            return torch.cat([local, local], dim=dim)

        fake_mm = SimpleNamespace(mm_feature_transport="cpu")
        final_out = []
        for pass_idx, gather in enumerate(
            (rec, lambda _l, dim=0: torch.cat(bufs, dim))
        ):
            pass_out = []
            for rank in (0, 1):
                fp = SimpleNamespace(
                    attn_tp_size=2,
                    attn_tp_rank=rank,
                    tp_size=2,
                    attn_tp_group=SimpleNamespace(all_gather=gather),
                )
                with (
                    patch.object(mm_utils_mod, "get_parallel", return_value=fp),
                    patch.object(mm_utils_mod, "get_mm", return_value=fake_mm),
                    patch.object(qwen3_vl_mod, "get_parallel", return_value=fp),
                ):
                    pass_out.append(run_rank(rank, pass_idx))
            if pass_idx == 1:
                final_out = pass_out
        return final_out

    def test_bundled_multi_grid_encoder_item_dp_matches_unsharded(self):
        """Encoder-only DP requests bundling 2 grids into 1 item must not crash or misorder."""
        d = 1176
        grids = torch.tensor([[1, 2, 2], [1, 2, 4]], dtype=torch.long)
        p0 = torch.arange(1, 4 * d + 1, dtype=torch.float32).view(4, d) / 1000.0
        p1 = torch.arange(1, 8 * d + 1, dtype=torch.float32).view(8, d) / 1000.0 + 50.0
        bundled = _make_mm_item(torch.cat([p0, p1]).to(torch.bfloat16), grid=grids)
        for name, cls in self._make_dp_model_factories():
            with self.subTest(model=name):
                expected = cls(dp=False).get_image_feature([bundled])
                dp_model = cls(dp=True)
                for rank_out in self._run_two_pass_dp(
                    lambda _r, _p: dp_model.get_image_feature([bundled])
                ):
                    self.assertTrue(torch.equal(rank_out, expected))

    def test_scheduler_encode_miss_chunk_dp_transfers_only_local_deferred_images(self):
        """Scheduler `_encode_miss_chunk` keeps deferred images on CPU until DP rank selection."""
        specs_and_shapes = (
            ((32, 32), (1, 2, 2), 1, 11),
            ((32, 64), (1, 2, 4), 2, 23),
            ((64, 64), (1, 4, 4), 4, 37),
        )
        token_counts = [toks for _, _, toks, _ in specs_and_shapes]

        def _make_items() -> list[MultimodalDataItem]:
            return [
                _make_mm_item(
                    torch.full((h, w, 3), fill, dtype=torch.uint8),
                    grid=torch.tensor([grid], dtype=torch.long),
                    spec=_make_tv_spec(h, w),
                )
                for (h, w), grid, _, fill in specs_and_shapes
            ]

        def _fill_from_raw(raw: torch.Tensor, _s, *, out: torch.Tensor) -> None:
            base = float(raw[0, 0, 0].item())
            rows = torch.arange(
                out.shape[0], device=out.device, dtype=torch.float32
            ).unsqueeze(1)
            out.copy_((base + rows * 0.25).expand_as(out).to(out.dtype))

        for name, cls in self._make_dp_model_factories():
            with self.subTest(model=name):
                with patch.object(
                    packed_pixels_mod,
                    "materialize_deferred_torchvision_into",
                    side_effect=_fill_from_raw,
                ):
                    expected = mm_schedule._encode_miss_chunk(
                        cls(dp=False).get_image_feature,
                        _make_items(),
                        token_counts,
                        device=torch.device("cpu"),
                    )

                dp_model, probe_items = cls(dp=True), _make_items()
                unrelated_cpu = torch.zeros((4, 8), dtype=torch.bfloat16)
                video_item = MultimodalDataItem(
                    modality=Modality.VIDEO, feature=unrelated_cpu
                )
                synced, waited, uploads = [], [], []
                fake_ev = SimpleNamespace(
                    synchronize=lambda: synced.append("sync"), wait=lambda: None
                )
                fake_stream = SimpleNamespace(wait_event=waited.append)
                orig_to = torch.Tensor.to
                mm_schedule.record_host_offload_event(fake_ev, (unrelated_cpu,))
                try:
                    with (
                        _count_calls(
                            mm_schedule, "_resolve_pending_host_offload"
                        ) as calls,
                        patch.object(
                            torch.Tensor,
                            "to",
                            lambda t, *a, **kw: (
                                uploads.append(tuple(t.shape)),
                                orig_to(t, *a, **kw),
                            )[1],
                        ),
                    ):
                        mm_schedule._move_items_to_device(
                            probe_items,
                            torch.device("meta"),
                            dp_model.get_image_feature,
                        )
                    self.assertEqual((calls[0], uploads, synced), (1, [], []))
                    self.assertTrue(all(it.feature.is_cpu for it in probe_items))

                    if not mm_schedule._can_skip_pre_embed_feature_move(
                        dp_model.get_image_feature
                    ):
                        with (
                            patch.object(
                                mm_schedule.torch.cuda,
                                "current_stream",
                                return_value=fake_stream,
                            ),
                            patch.object(torch.Tensor, "to", lambda t, *a, **kw: t),
                        ):
                            mm_schedule._move_items_to_device(
                                [video_item],
                                torch.device("cuda", 0),
                                dp_model.get_image_feature,
                            )
                        self.assertEqual((waited, synced), ([fake_ev], []))

                    mm_schedule._move_items_to_device(
                        [video_item], torch.device("cpu"), dp_model.get_image_feature
                    )
                    self.assertEqual(synced, ["sync"])
                    self.assertIsNone(mm_schedule.host_offload_event)
                finally:
                    _reset_mm_offload_state()

                transfers_by_rank: dict[int, list[int]] = {0: [], 1: []}

                def _run_rank(rank: int, pass_idx: int):
                    rank_items = _make_items()

                    def _tracked(raw, spec, *, out):
                        if pass_idx == 0:
                            transfers_by_rank[rank].append(int(raw[0, 0, 0].item()))
                        _fill_from_raw(raw, spec, out=out)

                    with patch.object(
                        packed_pixels_mod,
                        "materialize_deferred_torchvision_into",
                        side_effect=_tracked,
                    ):
                        embs = mm_schedule._encode_miss_chunk(
                            dp_model.get_image_feature,
                            rank_items,
                            token_counts,
                            device=torch.device("cpu"),
                        )
                    self.assertTrue(all(it.feature.is_cpu for it in rank_items))
                    return embs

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

    def test_host_offload_event_reuse_drain_and_single_batch_resolution(self):
        """Draining or syncing clears pending state without discarding the reusable CUDA event."""
        created, synced = [], []

        def _fake_ev():
            ev = SimpleNamespace(
                idx=len(created), synchronize=lambda: synced.append(ev.idx)
            )
            created.append(ev)
            return ev

        self.addCleanup(_reset_mm_offload_state)
        _reset_mm_offload_state()
        with patch.object(mm_schedule.torch.cuda, "Event", side_effect=_fake_ev):
            ev0 = mm_schedule.acquire_host_offload_event()
            t1 = torch.zeros((2, 2), dtype=torch.bfloat16)
            mm_schedule.record_host_offload_event(ev0, (t1,))
            self.assertIs(mm_schedule.host_offload_event, ev0)
            del t1
            gc.collect()
            self.assertIsNone(mm_schedule.host_offload_event)
            self.assertIs(mm_schedule.acquire_host_offload_event(), ev0)
            self.assertEqual(len(created), 1)

            copy_ev = SimpleNamespace(synchronize=lambda: synced.append("copy"))
            t2 = torch.zeros((2, 2), dtype=torch.bfloat16)
            mm_schedule.record_host_offload_event(copy_ev, (t2,))
            self.assertIs(mm_schedule.acquire_host_offload_event(), ev0)
            mm_schedule._synchronize_host_offload()
            self.assertIsNone(mm_schedule.host_offload_event)
            self.assertIs(mm_schedule.acquire_host_offload_event(), ev0)
            self.assertEqual(len(created), 1)

            direct_ev = SimpleNamespace(synchronize=lambda: synced.append("direct"))
            mm_schedule.host_offload_event = direct_ev
            self.assertIs(mm_schedule.acquire_host_offload_event(), direct_ev)
            items = [
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    precomputed_embeddings=torch.zeros((2, 4), dtype=torch.bfloat16),
                    offsets=[(i * 2, i * 2 + 1)],
                )
                for i in range(3)
            ]
            with _count_calls(mm_schedule, "_resolve_pending_host_offload") as calls:
                out = mm_schedule._get_precomputed_embedding(
                    items, [0, 3], [0], [6], [[it.offsets[0] for it in items]]
                )
            self.assertEqual((calls[0], synced), (1, ["copy", "direct"]))
            self.assertIsNone(mm_schedule.host_offload_event)
            self.assertEqual(tuple(out.shape), (6, 4))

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

        class _Harness(TransformersMultiModalForCausalLM):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.model = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
                self._mm_feature_kwarg = {"image": "pixel_values"}

            _get_modality_encoder = lambda self, _m: (
                lambda pixel_values, **kw: (captured.update(kw), pixel_values)[1]
            )
            _get_modality_dtype_device = lambda self, _m: (
                torch.bfloat16,
                torch.device("cpu"),
            )
            _prepare_mm_item = lambda self, _item, _dev: False
            _to_tensor_output = staticmethod(lambda x: x)

        model = _Harness()
        with patch(
            "sglang.srt.models.transformers.materialize_deferred_image_feature",
            return_value=expected,
        ):
            out = model.get_image_feature([item])
            fb = SimpleNamespace(
                forward_mode=SimpleNamespace(is_decode=lambda: False),
                contains_mm_inputs=lambda: True,
                mm_inputs=[SimpleNamespace(mm_items=[item])],
            )
            mm_kwargs = model._collect_mm_kwargs(fb)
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
        pixels, plan, _, _ = prepare_image_gpu(_ramp_image(128, 192), cfg)
        h, w = plan["height"] // plan["patch_size"], plan["width"] // plan["patch_size"]
        seen = []

        class _StubDS:
            config, use_data_parallel = cfg, False
            image_start = image_newline = image_end = torch.zeros(
                8, dtype=torch.bfloat16
            )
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
        for extra in (
            {
                DEFERRED_IMAGE_PREPROCESS_KEY: DeferredDeepseekV41ResizeSpec.from_plan(
                    plan
                )
            },
            {GPU_PLAN_KEY: dict(plan)},
        ):
            DeepseekV4ForCausalLM.get_image_feature(
                stub,
                [_make_mm_item(pixels, extra={"n_vit_h": h, "n_vit_w": w, **extra})],
            )
        ref = materialize_image_gpu(pixels, plan).to(torch.bfloat16)
        self.assertEqual(len(seen), 2)
        self.assertTrue(torch.equal(seen[0], ref))
        self.assertTrue(torch.equal(seen[1], ref))


if __name__ == "__main__":
    unittest.main()
