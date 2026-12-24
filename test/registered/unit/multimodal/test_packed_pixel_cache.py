"""Unit tests for lossless uint8 packed pixel patches and Qwen-VL preprocess cache."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import asyncio
import io
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)

from sglang.srt.environ import envs
from sglang.srt.managers import mm_utils as manager_mm_utils
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from sglang.srt.models.qwen2_vl import Qwen2VLForConditionalGeneration
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.transformers import TransformersMultiModalForCausalLM
from sglang.srt.multimodal import packed_pixels
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    build_channel_lut_from_processor,
    has_packed_pixel_patches,
    materialize_pixel_features,
    pack_affine_pixel_patches,
    unpack_pixel_patches,
)
from sglang.srt.multimodal.processors.paddleocr_vlm import PaddleOCRVLImageProcessor
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.transport.cuda_ipc import (
    BORROW_CUDA_IPC_FEATURE_KEY,
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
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
        " ": 6,
        "image": 7,
        "and": 8,
    }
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


def _make_hf_qwen_processor(
    *,
    patch_size: int,
    mean: list[float],
    std: list[float],
    backend: str = "torchvision",
    qwen3: bool = True,
):
    tokenizer = _make_tokenizer()
    if backend == "pil":
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
            Qwen2VLImageProcessorPil,
        )

        ip_cls = Qwen2VLImageProcessorPil
    else:
        ip_cls = Qwen2VLImageProcessor

    ip = ip_cls(
        patch_size=patch_size,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=mean,
        image_std=std,
        size={
            "shortest_edge": 4 * (patch_size * 2) ** 2,
            "longest_edge": 16384 * 28 * 28,
        },
    )
    if qwen3:
        return Qwen3VLProcessor(
            image_processor=ip,
            tokenizer=tokenizer,
            video_processor=Qwen3VLVideoProcessor(),
        )
    return Qwen2VLProcessor(
        image_processor=ip,
        tokenizer=tokenizer,
        video_processor=Qwen2VLVideoProcessor(),
    )


def _ramp_image(width: int = 256, height: int = 256) -> Image.Image:
    """RGB image covering all 256 byte values in every channel."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    xs = np.arange(width) % 256
    ys = np.arange(height) % 256
    arr[:, :, 0] = ys[:, None].astype(np.uint8)
    arr[:, :, 1] = xs[None, :].astype(np.uint8)
    arr[:, :, 2] = ((ys[:, None] + xs[None, :]) % 256).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _jpeg_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _assert_bitwise_equal(
    testcase: unittest.TestCase, a: torch.Tensor, b: torch.Tensor
):
    testcase.assertEqual(a.shape, b.shape)
    testcase.assertEqual(a.dtype, b.dtype)
    testcase.assertTrue(
        torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def _pack_reference_patches(
    ip,
    ref: torch.Tensor,
    *,
    patch_size: int,
    dtype: torch.dtype,
):
    patch_elems = patch_size * patch_size
    lut_fp32, lut_target, spec = build_channel_lut_from_processor(
        ip,
        do_rescale=ip.do_rescale,
        rescale_factor=ip.rescale_factor,
        do_normalize=ip.do_normalize,
        image_mean=ip.image_mean,
        image_std=ip.image_std,
        channels=3,
        temporal_repeat=ip.temporal_patch_size,
        patch_elems=patch_elems,
        target_dtype=dtype,
    )
    packed = pack_affine_pixel_patches(
        ref,
        lut_target=lut_target,
        lut_fp32=lut_fp32,
        channels=3,
        temporal_repeat=ip.temporal_patch_size,
        patch_elems=patch_elems,
    )
    return lut_fp32, lut_target, spec, packed


class _CaptureVisual:
    device = torch.device("cpu")
    dtype = torch.bfloat16
    embed_dim = 2048

    def __init__(self):
        self.seen_pixels = None
        self.seen_grid = None

    def __call__(self, pixel_values, *, grid_thw):
        self.seen_pixels = pixel_values
        self.seen_grid = grid_thw
        return pixel_values


class _Qwen2VLHarness(Qwen2VLForConditionalGeneration):
    def __init__(self, visual):
        torch.nn.Module.__init__(self)
        self.visual = visual


class _Qwen25VLHarness(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, visual):
        torch.nn.Module.__init__(self)
        self.visual = visual
        self.use_data_parallel = False


class _Qwen3VLHarness(Qwen3VLForConditionalGeneration):
    def __init__(self, visual):
        torch.nn.Module.__init__(self)
        self.visual = visual
        self.use_data_parallel = False


class _TransformersHarness(TransformersMultiModalForCausalLM):
    def __init__(self, encoder):
        torch.nn.Module.__init__(self)
        self.model = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
        self._mm_feature_kwarg = {"image": "pixel_values"}
        self._encoder = encoder

    def _get_modality_encoder(self, _name):
        return self._encoder

    def _get_modality_dtype_device(self, _name):
        return torch.bfloat16, torch.device("cpu")


class _FakeCudaIpcProxy(CudaIpcTensorTransportProxy):
    def __init__(self, tensor: torch.Tensor):
        self.total_consumer_count = 1
        self.reconstruct_on_target_device = Mock(return_value=tensor)
        self.borrow_on_target_device = Mock(return_value=tensor)
        self.release_borrowed_on_current_stream = Mock()
        self.release_without_reconstruction = Mock()


class TestPackedPixelPrimitives(CustomTestCase):
    def test_pack_and_unpack_bit_exact_across_models_backends_dtypes_and_resolutions(
        self,
    ):
        configs = [
            ("qwen2_vl_torchvision", 14, _QWEN2_MEAN, _QWEN2_STD, "torchvision", False),
            ("qwen2_vl_pil", 14, _QWEN2_MEAN, _QWEN2_STD, "pil", False),
            ("qwen3_vl_torchvision", 16, _QWEN3_MEAN, _QWEN3_STD, "torchvision", True),
            ("qwen3_vl_pil", 16, _QWEN3_MEAN, _QWEN3_STD, "pil", True),
        ]
        images = [
            _ramp_image(256, 256),
            _ramp_image(37, 37),
            _ramp_image(137, 513),
            _ramp_image(513, 137),
        ]
        for label, patch_size, mean, std, backend, qwen3 in configs:
            hf = _make_hf_qwen_processor(
                patch_size=patch_size,
                mean=mean,
                std=std,
                backend=backend,
                qwen3=qwen3,
            )
            ip = hf.image_processor
            ref_fp32 = ip(images=images, return_tensors="pt")["pixel_values"]

            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                with self.subTest(config=label, dtype=dtype):
                    ref = ref_fp32.to(dtype)
                    _, _, spec, packed = _pack_reference_patches(
                        ip, ref, patch_size=patch_size, dtype=dtype
                    )
                    self.assertIsNotNone(packed)
                    self.assertEqual(packed.dtype, torch.uint8)
                    expected_ratio = 8 if dtype == torch.float32 else 4
                    self.assertEqual(ref.nbytes // packed.nbytes, expected_ratio)

                    unpacked = unpack_pixel_patches(
                        packed, spec, device=ref.device, dtype=dtype
                    )
                    _assert_bitwise_equal(self, unpacked, ref)

                    # Channel-identical LUTs collapse to 1 row; per-channel keep 3.
                    elem_bytes = torch.empty((), dtype=dtype).element_size()
                    expected_lut_rows = 1 if qwen3 else 3
                    self.assertEqual(
                        len(spec["lut"]), expected_lut_rows * 256 * elem_bytes
                    )

    def test_pack_rejects_differing_temporal_frames_and_non_roundtrip_floats(self):
        hf = _make_hf_qwen_processor(
            patch_size=16, mean=_QWEN3_MEAN, std=_QWEN3_STD, qwen3=True
        )
        ip = hf.image_processor
        ref = ip(images=[_ramp_image(64, 64)], return_tensors="pt")["pixel_values"].to(
            torch.bfloat16
        )
        lut_fp32, lut_target, _, _ = _pack_reference_patches(
            ip, ref, patch_size=16, dtype=torch.bfloat16
        )

        # Mutate second temporal slice -> simulates multi-frame video where t0 != t1.
        video_like = ref.clone()
        video_like.view(-1, 3, 2, 256)[0, 0, 1, 0] = 0.0
        self.assertIsNone(
            pack_affine_pixel_patches(
                video_like,
                lut_target=lut_target,
                lut_fp32=lut_fp32,
                channels=3,
                temporal_repeat=2,
                patch_elems=256,
            )
        )

        # Arbitrary float not representable by any uint8 slot -> rejected.
        arbitrary = torch.linspace(
            -0.3123, 0.4123, ref.numel(), dtype=torch.float32
        ).reshape_as(ref)
        self.assertIsNone(
            pack_affine_pixel_patches(
                arbitrary,
                lut_target=lut_fp32,
                lut_fp32=lut_fp32,
                channels=3,
                temporal_repeat=2,
                patch_elems=256,
            )
        )

    def test_chunked_unpack_matches_unchunked_bitwise(self):
        hf = _make_hf_qwen_processor(
            patch_size=14, mean=_QWEN2_MEAN, std=_QWEN2_STD, qwen3=False
        )
        ip = hf.image_processor
        ref = ip(images=[_ramp_image(128, 128)], return_tensors="pt")[
            "pixel_values"
        ].to(torch.bfloat16)
        _, _, spec, packed = _pack_reference_patches(
            ip, ref, patch_size=14, dtype=torch.bfloat16
        )
        with patch.object(packed_pixels, "_UNPACK_MAX_CHUNK_ELEMS", 3 * 196 * 3):
            chunked = unpack_pixel_patches(
                packed, spec, device=torch.device("cpu"), dtype=torch.bfloat16
            )
        _assert_bitwise_equal(self, chunked, ref)

    def test_materialize_mixed_packed_and_unpacked_items(self):
        hf = _make_hf_qwen_processor(
            patch_size=16, mean=_QWEN3_MEAN, std=_QWEN3_STD, qwen3=True
        )
        ip = hf.image_processor
        ref_a = ip(images=[_ramp_image(64, 64)], return_tensors="pt")[
            "pixel_values"
        ].to(torch.bfloat16)
        ref_b = ip(images=[_ramp_image(64, 96)], return_tensors="pt")[
            "pixel_values"
        ].to(torch.bfloat16)
        _, _, spec, packed_a = _pack_reference_patches(
            ip, ref_a, patch_size=16, dtype=torch.bfloat16
        )
        item_packed = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=packed_a,
            model_specific_data={PACKED_PIXEL_PATCHES_KEY: spec},
        )
        item_unpacked = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=ref_b,
            model_specific_data={},
        )
        combined = materialize_pixel_features(
            [item_packed, item_unpacked],
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        _assert_bitwise_equal(self, combined, torch.cat([ref_a, ref_b], dim=0))


class TestQwenVLPackedPreprocessCache(CustomTestCase):
    def tearDown(self):
        reset_context()

    def _build_processor(
        self,
        *,
        model_type: str,
        patch_size: int,
        mean: list[float],
        std: list[float],
        cache_mb: int,
        admission: str = "reuse",
        backend: str = "torchvision",
        model_dtype: torch.dtype = torch.bfloat16,
    ) -> QwenVLImageProcessor:
        reset_context()
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=cache_mb,
            mm_preprocess_cache_admission=admission,
            image_processor_backend=backend,
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(server_args, role="test")
        hf = _make_hf_qwen_processor(
            patch_size=patch_size,
            mean=mean,
            std=std,
            backend=backend,
            qwen3=model_type.startswith("qwen3"),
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

    def test_qwen_vl_cache_shrinks_rss_and_matches_uncached_bitwise_for_all_models(
        self,
    ):
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|> and <|vision_start|><|image_pad|><|vision_end|>"
        imgs = [_jpeg_bytes(_ramp_image(256, 256)), _jpeg_bytes(_ramp_image(137, 513))]

        cases = [
            ("qwen2_vl", 14, _QWEN2_MEAN, _QWEN2_STD, "torchvision", torch.bfloat16),
            ("qwen2_5_vl", 14, _QWEN2_MEAN, _QWEN2_STD, "pil", torch.float32),
            ("qwen3_vl", 16, _QWEN3_MEAN, _QWEN3_STD, "torchvision", torch.bfloat16),
            ("qwen3_5_moe", 16, _QWEN3_MEAN, _QWEN3_STD, "torchvision", torch.float32),
        ]
        for model_type, patch_size, mean, std, backend, model_dtype in cases:
            with self.subTest(
                model_type=model_type, backend=backend, dtype=model_dtype
            ):
                uncached = self._build_processor(
                    model_type=model_type,
                    patch_size=patch_size,
                    mean=mean,
                    std=std,
                    cache_mb=0,
                    backend=backend,
                    model_dtype=model_dtype,
                )
                ref_out = asyncio.run(
                    uncached.process_mm_data_async(
                        imgs, prompt, GenerateReqInput(text=prompt, image_data=imgs)
                    )
                )

                cached = self._build_processor(
                    model_type=model_type,
                    patch_size=patch_size,
                    mean=mean,
                    std=std,
                    cache_mb=64,
                    admission="all",
                    backend=backend,
                    model_dtype=model_dtype,
                )
                out = asyncio.run(
                    cached.process_mm_data_async(
                        imgs, prompt, GenerateReqInput(text=prompt, image_data=imgs)
                    )
                )
                self.assertEqual(out.input_ids, ref_out.input_ids)
                self.assertEqual(len(out.mm_items), 2)

                ref_total_bytes = sum(it.feature.nbytes for it in ref_out.mm_items)
                packed_total_bytes = sum(it.feature.nbytes for it in out.mm_items)
                expected_ratio = 8 if model_dtype == torch.float32 else 4
                self.assertEqual(ref_total_bytes // packed_total_bytes, expected_ratio)

                # Cache charges per-image uint8 storage (not the full batch or unpacked tensor).
                self.assertGreater(cached.mm_preprocess_cache.current_size_bytes, 0)
                self.assertLess(
                    cached.mm_preprocess_cache.current_size_bytes,
                    packed_total_bytes + 32 * 1024,
                )
                for item in out.mm_items:
                    self.assertEqual(item.feature.dtype, torch.uint8)
                    self.assertTrue(has_packed_pixel_patches(item))
                    self.assertEqual(
                        item.feature.untyped_storage().nbytes(), item.feature.nbytes
                    )

                # Unpacking through materialize_pixel_features is bit-identical to uncached.
                unpacked = materialize_pixel_features(
                    out.mm_items,
                    device=torch.device("cpu"),
                    dtype=model_dtype,
                )
                expected = torch.cat([it.feature for it in ref_out.mm_items], dim=0)
                _assert_bitwise_equal(self, unpacked, expected)

    def test_admission_reuse_retains_zero_bytes_on_miss_and_keeps_prefix_identity(
        self,
    ):
        prompt1 = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        prompt2 = "Describe <|vision_start|><|image_pad|><|vision_end|> and <|vision_start|><|image_pad|><|vision_end|>"
        img_a = _jpeg_bytes(_ramp_image(128, 128))
        img_b = _jpeg_bytes(_ramp_image(96, 160))

        proc = self._build_processor(
            model_type="qwen3_5_moe",
            patch_size=16,
            mean=_QWEN3_MEAN,
            std=_QWEN3_STD,
            cache_mb=64,
            admission="reuse",
            model_dtype=torch.bfloat16,
        )
        # Turn 1 (0%-hit traffic): retains 0 bytes in cache.
        turn1 = asyncio.run(
            proc.process_mm_data_async(
                [img_a], prompt1, GenerateReqInput(text=prompt1, image_data=[img_a])
            )
        )
        self.assertEqual(proc.mm_preprocess_cache.current_size_bytes, 0)
        self.assertEqual(len(proc.mm_preprocess_cache), 0)
        self.assertEqual(turn1.mm_items[0].feature.dtype, torch.uint8)

        # Turn 2 (resends img_a + adds img_b): retains both as uint8 and preserves img_a's exact identity.
        turn2 = asyncio.run(
            proc.process_mm_data_async(
                [img_a, img_b],
                prompt2,
                GenerateReqInput(text=prompt2, image_data=[img_a, img_b]),
            )
        )
        self.assertEqual(len(proc.mm_preprocess_cache), 2)
        self.assertEqual(turn1.mm_items[0].identity, turn2.mm_items[0].identity)
        self.assertEqual(turn1.mm_items[0].pad_values, turn2.mm_items[0].pad_values)

        # Turn 3 (cache hit for both): identical identity and uint8 feature bytes.
        turn3 = asyncio.run(
            proc.process_mm_data_async(
                [img_a, img_b],
                prompt2,
                GenerateReqInput(text=prompt2, image_data=[img_a, img_b]),
            )
        )
        self.assertEqual(turn2.mm_items[0].identity, turn3.mm_items[0].identity)
        self.assertEqual(turn2.mm_items[1].identity, turn3.mm_items[1].identity)
        _assert_bitwise_equal(
            self, turn2.mm_items[0].feature, turn3.mm_items[0].feature
        )

    def test_non_roundtrip_float_tensor_falls_back_losslessly(self):
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        # Float32 tensor with values that do not map to uint8 quantization grid.
        float_img = torch.linspace(0.0, 1.0, 3 * 64 * 64, dtype=torch.float32).reshape(
            3, 64, 64
        )
        proc = self._build_processor(
            model_type="qwen3_vl",
            patch_size=16,
            mean=_QWEN3_MEAN,
            std=_QWEN3_STD,
            cache_mb=64,
            admission="all",
            model_dtype=torch.float32,
        )
        # Ensure processor does not crash on non-uint8 input and keeps exact float output.
        proc.image_config = {"do_rescale": False}
        out = asyncio.run(
            proc.process_mm_data_async(
                [float_img],
                prompt,
                GenerateReqInput(text=prompt, image_data=[float_img]),
            )
        )
        self.assertFalse(has_packed_pixel_patches(out.mm_items[0]))
        self.assertEqual(out.mm_items[0].feature.dtype, torch.float32)

    def test_model_consumers_unpack_packed_items_bitwise(self):
        """Real producer -> MultimodalDataItem -> real Qwen2/2.5/3-VL & Transformers model consumers."""
        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        img = _jpeg_bytes(_ramp_image(128, 128))

        # 1. Qwen2-VL & Qwen2.5-VL (ImageNet mean/std, P=14 -> raw_patch_dim=1176)
        uncached_q2 = self._build_processor(
            model_type="qwen2_5_vl",
            patch_size=14,
            mean=_QWEN2_MEAN,
            std=_QWEN2_STD,
            cache_mb=0,
            model_dtype=torch.bfloat16,
        )
        ref_q2 = asyncio.run(
            uncached_q2.process_mm_data_async(
                [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
            )
        )
        cached_q2 = self._build_processor(
            model_type="qwen2_5_vl",
            patch_size=14,
            mean=_QWEN2_MEAN,
            std=_QWEN2_STD,
            cache_mb=64,
            admission="all",
            model_dtype=torch.bfloat16,
        )
        packed_q2 = asyncio.run(
            cached_q2.process_mm_data_async(
                [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
            )
        )

        # Qwen2VLForConditionalGeneration
        q2_model = _Qwen2VLHarness(_CaptureVisual())
        q2_out = q2_model.get_image_feature(packed_q2.mm_items)
        _assert_bitwise_equal(self, q2_out, ref_q2.mm_items[0].feature)

        # Qwen2_5_VLForConditionalGeneration (including raw_patch_dim=1176 check)
        q25_model = _Qwen25VLHarness(_CaptureVisual())
        q25_out = q25_model.get_image_feature(packed_q2.mm_items)
        _assert_bitwise_equal(self, q25_out, ref_q2.mm_items[0].feature)

        # Qwen3VLForConditionalGeneration (shared by Qwen3-VL/3.5/3.6/Omni/Cosmos3/InternS2/Qwen4)
        uncached_q3 = self._build_processor(
            model_type="qwen3_5_moe",
            patch_size=16,
            mean=_QWEN3_MEAN,
            std=_QWEN3_STD,
            cache_mb=0,
            model_dtype=torch.bfloat16,
        )
        ref_q3 = asyncio.run(
            uncached_q3.process_mm_data_async(
                [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
            )
        )
        cached_q3 = self._build_processor(
            model_type="qwen3_5_moe",
            patch_size=16,
            mean=_QWEN3_MEAN,
            std=_QWEN3_STD,
            cache_mb=64,
            admission="all",
            model_dtype=torch.bfloat16,
        )
        packed_q3 = asyncio.run(
            cached_q3.process_mm_data_async(
                [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
            )
        )

        q3_model = _Qwen3VLHarness(_CaptureVisual())
        q3_out = q3_model.get_image_feature(packed_q3.mm_items)
        _assert_bitwise_equal(self, q3_out, ref_q3.mm_items[0].feature)

        # TransformersMultiModalForCausalLM (_encode_modality_items & _collect_mm_kwargs)
        captured_kwargs = {}

        def fake_encoder(pixel_values, **kwargs):
            captured_kwargs.update(kwargs)
            return pixel_values

        tf_model = _TransformersHarness(fake_encoder)
        tf_out = tf_model.get_image_feature(packed_q3.mm_items)
        _assert_bitwise_equal(self, tf_out, ref_q3.mm_items[0].feature)
        self.assertNotIn(PACKED_PIXEL_PATCHES_KEY, captured_kwargs)
        self.assertIn("image_grid_thw", captured_kwargs)

        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: False),
            contains_mm_inputs=lambda: True,
            mm_inputs=[SimpleNamespace(mm_items=packed_q3.mm_items)],
        )
        mm_kwargs = tf_model._collect_mm_kwargs(forward_batch)
        self.assertNotIn(PACKED_PIXEL_PATCHES_KEY, mm_kwargs)
        _assert_bitwise_equal(
            self, mm_kwargs["pixel_values"], ref_q3.mm_items[0].feature
        )

        # PaddleOCRVLImageProcessor keeps packed artifacts disabled for 4D/5D SigLIP patches.
        self.assertFalse(PaddleOCRVLImageProcessor.supports_packed_image_artifacts)

    def test_custom_image_processor_subclass_uses_verified_posthoc_packer(self):
        """A Qwen2VLImageProcessor subclass skips the direct uint8 shortcut and
        packs through pack_affine_pixel_patches with a strict round-trip check."""

        class _CustomQwen2VLImageProcessor(Qwen2VLImageProcessor):
            pass

        prompt = "Describe <|vision_start|><|image_pad|><|vision_end|>"
        img = _jpeg_bytes(_ramp_image(128, 128))
        uncached = self._build_processor(
            model_type="qwen3_vl",
            patch_size=16,
            mean=_QWEN3_MEAN,
            std=_QWEN3_STD,
            cache_mb=0,
            model_dtype=torch.bfloat16,
        )
        ref = asyncio.run(
            uncached.process_mm_data_async(
                [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
            )
        )

        cached = self._build_processor(
            model_type="qwen3_vl",
            patch_size=16,
            mean=_QWEN3_MEAN,
            std=_QWEN3_STD,
            cache_mb=64,
            admission="all",
            model_dtype=torch.bfloat16,
        )
        cached._processor.image_processor.__class__ = _CustomQwen2VLImageProcessor
        out = asyncio.run(
            cached.process_mm_data_async(
                [img], prompt, GenerateReqInput(text=prompt, image_data=[img])
            )
        )
        self.assertTrue(has_packed_pixel_patches(out.mm_items[0]))
        self.assertEqual(out.mm_items[0].feature.dtype, torch.uint8)
        unpacked = materialize_pixel_features(
            out.mm_items, device=torch.device("cpu"), dtype=torch.bfloat16
        )
        _assert_bitwise_equal(self, unpacked, ref.mm_items[0].feature)

    def test_mixed_image_and_video_request_routes_safely_without_packing(self):
        """Mixed image+video requests stay on the uncached path and work cleanly
        with the model's visual encoder alongside packed image requests."""
        prompt = (
            "Describe <|vision_start|><|image_pad|><|vision_end|> and "
            "<|vision_start|><|video_pad|><|vision_end|>"
        )
        img = _jpeg_bytes(_ramp_image(64, 64))
        proc = self._build_processor(
            model_type="qwen3_vl",
            patch_size=16,
            mean=_QWEN3_MEAN,
            std=_QWEN3_STD,
            cache_mb=64,
            admission="all",
            model_dtype=torch.bfloat16,
        )
        # Precomputed video dict avoids external ffmpeg/decord I/O in CPU CI.
        video_item = {
            "modality": "video",
            "format": "processor_output",
            "pixel_values_videos": torch.zeros((4, 1536), dtype=torch.bfloat16),
            "video_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        }
        req = GenerateReqInput(text=prompt, image_data=[img], video_data=[video_item])
        with patch.object(
            proc, "_process_mm_data_uncached", wraps=proc._process_mm_data_uncached
        ) as uncached_spy:
            out = asyncio.run(proc.process_mm_data_async([img], prompt, req))
        uncached_spy.assert_called_once()
        image_items = [it for it in out.mm_items if it.is_image()]
        video_items = [it for it in out.mm_items if it.is_video()]
        self.assertEqual(len(image_items), 1)
        self.assertEqual(len(video_items), 1)
        self.assertFalse(has_packed_pixel_patches(image_items[0]))
        self.assertFalse(has_packed_pixel_patches(video_items[0]))

    def test_qwen3_borrowed_cuda_ipc_packed_item_survives_reprefill(self):
        """A packed CUDA IPC item replaced with its unpacked slice clears packed
        metadata so a subsequent re-prefill does not try to unpack it twice."""
        hf = _make_hf_qwen_processor(
            patch_size=16, mean=_QWEN3_MEAN, std=_QWEN3_STD, qwen3=True
        )
        ip = hf.image_processor
        ref = ip(images=[_ramp_image(64, 64)], return_tensors="pt")["pixel_values"].to(
            torch.bfloat16
        )
        _, _, spec, packed = _pack_reference_patches(
            ip, ref, patch_size=16, dtype=torch.bfloat16
        )

        visual = Mock()
        visual.device = torch.device("cuda:0")
        visual.dtype = torch.bfloat16
        visual.side_effect = lambda pixel_values, *, grid_thw: pixel_values

        model = _Qwen3VLHarness(visual)
        proxy = _FakeCudaIpcProxy(packed)

        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=proxy,
            model_specific_data={
                BORROW_CUDA_IPC_FEATURE_KEY: True,
                PACKED_PIXEL_PATCHES_KEY: spec,
            },
        )
        item.image_grid_thw = torch.tensor([[1, 4, 4]])

        def cpu_materialize(items, *, features=None, device, dtype):
            return materialize_pixel_features(
                items, features=features, device=torch.device("cpu"), dtype=dtype
            )

        with (
            patch(
                "sglang.srt.models.qwen3_vl.get_parallel",
                return_value=SimpleNamespace(tp_size=1),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.materialize_pixel_features",
                side_effect=cpu_materialize,
            ),
            patch(
                "sglang.srt.models.qwen3_vl.materialize_multimodal_features",
                side_effect=lambda features, **_kwargs: torch.cat(features),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.is_available", return_value=False
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.current_stream",
                return_value=Mock(),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.Event",
                side_effect=(Mock(), Mock()),
            ),
            patch("sglang.srt.models.qwen3_vl.torch.cuda.Stream", return_value=Mock()),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.stream",
                return_value=nullcontext(),
            ),
        ):
            first = model.get_image_feature([item])
            self.assertFalse(has_packed_pixel_patches(item))
            second = model.get_image_feature([item])

        _assert_bitwise_equal(self, first, ref)
        _assert_bitwise_equal(self, second, ref)
        MultimodalInputs(mm_items=[item]).release_features()

    def test_mm_buffer_handoff_preserves_packed_uint8_dtype_and_unpacks_bitwise(self):
        """With SGLANG_MM_BUFFER_SIZE_MB>0, scheduler handoff must skip the float32
        hashing buffer for packed uint8 items while still buffering unpacked items."""
        hf = _make_hf_qwen_processor(
            patch_size=16, mean=_QWEN3_MEAN, std=_QWEN3_STD, qwen3=True
        )
        ip = hf.image_processor
        ref_packed = ip(images=[_ramp_image(64, 64)], return_tensors="pt")[
            "pixel_values"
        ].to(torch.bfloat16)
        ref_unpacked = ip(images=[_ramp_image(64, 96)], return_tensors="pt")[
            "pixel_values"
        ].to(torch.float32)
        _, _, spec, packed = _pack_reference_patches(
            ip, ref_packed, patch_size=16, dtype=torch.bfloat16
        )

        packed_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=packed,
            hash=11,
            pad_value=11,
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 4, 4]]),
                PACKED_PIXEL_PATCHES_KEY: spec,
            },
        )
        packed_item.set_identity(b"\x11" * 32)
        unhashed_packed_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=packed.clone(),
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 4, 4]]),
                PACKED_PIXEL_PATCHES_KEY: spec,
            },
        )
        unpacked_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=ref_unpacked,
            model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 6]])},
        )
        output = MultimodalProcessorOutput(
            input_ids=[1, 2, 3],
            mm_items=[packed_item, unhashed_packed_item, unpacked_item],
        )

        fake_float32_buffer = torch.empty(
            ref_unpacked.numel() + 2 * packed.numel(), dtype=torch.float32
        )
        with (
            envs.SGLANG_MM_BUFFER_SIZE_MB.override(64),
            patch.object(manager_mm_utils, "_GPU_FEATURE_BUFFER", fake_float32_buffer),
            patch.object(manager_mm_utils, "_BUFFER_OFFSET", 0),
            patch(
                "sglang.srt.managers.mm_utils.try_add_to_buffer",
                wraps=manager_mm_utils.try_add_to_buffer,
            ) as add_spy,
        ):
            mm_inputs = MultimodalInputs.from_processor_output(output)

        add_spy.assert_called_once()
        self.assertEqual(mm_inputs.mm_items[0].feature.dtype, torch.uint8)
        self.assertEqual(mm_inputs.mm_items[1].feature.dtype, torch.uint8)
        self.assertIsNotNone(mm_inputs.mm_items[1].identity)
        self.assertTrue(has_packed_pixel_patches(mm_inputs.mm_items[0]))
        self.assertTrue(has_packed_pixel_patches(mm_inputs.mm_items[1]))
        self.assertEqual(mm_inputs.mm_items[2].feature.dtype, torch.float32)

        unpacked = materialize_pixel_features(
            [mm_inputs.mm_items[0], mm_inputs.mm_items[1]],
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        _assert_bitwise_equal(
            self, unpacked, torch.cat([ref_packed, ref_packed], dim=0)
        )

    def test_transformers_reconstructs_deferred_cuda_ipc_packed_item(self):
        """TP=1 --model-impl transformers reconstructs deferred CUDA IPC proxies
        before unpacking packed pixel patches and strips internal _sglang_* keys."""
        hf = _make_hf_qwen_processor(
            patch_size=16, mean=_QWEN3_MEAN, std=_QWEN3_STD, qwen3=True
        )
        ip = hf.image_processor
        ref = ip(images=[_ramp_image(64, 64)], return_tensors="pt")["pixel_values"].to(
            torch.bfloat16
        )
        _, _, spec, packed = _pack_reference_patches(
            ip, ref, patch_size=16, dtype=torch.bfloat16
        )

        def make_deferred_item():
            proxy = _FakeCudaIpcProxy(packed)
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=proxy,
                hash=22,
                pad_value=22,
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    PACKED_PIXEL_PATCHES_KEY: spec,
                    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True,
                },
            )
            item.set_identity(b"\x22" * 32)
            self.assertTrue(item.can_defer_cuda_ipc_feature_reconstruction())
            return item, proxy

        # 1. Scheduler handoff keeps the proxy deferred; _collect_mm_kwargs reconstructs & unpacks it.
        item_collect, proxy_collect = make_deferred_item()
        mm_inputs = MultimodalInputs.from_processor_output(
            MultimodalProcessorOutput(input_ids=[1], mm_items=[item_collect])
        )
        self.assertIs(mm_inputs.mm_items[0].feature, proxy_collect)
        proxy_collect.reconstruct_on_target_device.assert_not_called()

        tf_model = _TransformersHarness(lambda pixel_values, **_kw: pixel_values)
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: False),
            contains_mm_inputs=lambda: True,
            mm_inputs=[mm_inputs],
        )
        mm_kwargs = tf_model._collect_mm_kwargs(forward_batch)
        proxy_collect.reconstruct_on_target_device.assert_called_once()
        self.assertNotIn(PACKED_PIXEL_PATCHES_KEY, mm_kwargs)
        self.assertNotIn(DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY, mm_kwargs)
        self.assertIn("image_grid_thw", mm_kwargs)
        _assert_bitwise_equal(self, mm_kwargs["pixel_values"], ref)

        # Second call reuses the already-reconstructed uint8 tensor without re-invoking proxy.
        mm_kwargs_again = tf_model._collect_mm_kwargs(forward_batch)
        proxy_collect.reconstruct_on_target_device.assert_called_once()
        _assert_bitwise_equal(self, mm_kwargs_again["pixel_values"], ref)

        # 2. _encode_modality_items (get_image_feature) also reconstructs & unpacks deferred proxies.
        item_encode, proxy_encode = make_deferred_item()
        captured_kwargs = {}

        def capture_encoder(pixel_values, **kwargs):
            captured_kwargs.update(kwargs)
            return pixel_values

        tf_encode_model = _TransformersHarness(capture_encoder)
        encoded = tf_encode_model.get_image_feature([item_encode])
        proxy_encode.reconstruct_on_target_device.assert_called_once()
        self.assertNotIn(PACKED_PIXEL_PATCHES_KEY, captured_kwargs)
        self.assertNotIn(DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY, captured_kwargs)
        self.assertIn("image_grid_thw", captured_kwargs)
        _assert_bitwise_equal(self, encoded, ref)


if __name__ == "__main__":
    unittest.main()
