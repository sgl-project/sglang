"""Unit tests for the fixed-resolution multi-camera VLM preprocess fast path."""

from __future__ import annotations

import asyncio
import io
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.models.glm4v.image_processing_glm4v import Glm4vImageProcessor
from transformers.models.glm5_next.image_processing_glm5_next import (
    Glm5NextImageProcessor,
)
from transformers.models.glm46v.image_processing_glm46v import Glm46VImageProcessor
from transformers.models.qwen2_vl import image_processing_qwen2_vl as qwen2_vl_mod

from sglang.kernels import get_kernel
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.multimodal import exact_gpu_image_preprocess as exact_mod
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    ExactGpuImageProcessorBase,
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.fixed_resolution_plan import (
    IMAGE_MROPE_TEMPLATE_CACHE,
    RESOLUTION_GEOMETRY_PLAN_CACHE,
    ImageMropeTemplateCache,
    ResolutionGeometryPlanCache,
)
from sglang.srt.multimodal.mrope_rope_index import get_image_mrope_positions
from sglang.srt.multimodal.packed_pixels import materialize_pixel_features
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

_START, _IMAGE, _END, _VIDEO = 10, 11, 12, 13
_QWEN3_COMMON = dict(
    patch_size=16,
    temporal_patch_size=2,
    merge_size=2,
    image_mean=[0.5, 0.5, 0.5],
    image_std=[0.5, 0.5, 0.5],
)
_MODEL_CONFIGS = {
    "qwen2.5": (
        Qwen2VLImageProcessor,
        dict(min_pixels=3136, max_pixels=12845056, patch_size=14),
    ),
    "qwen3": (
        Qwen2VLImageProcessor,
        dict(size={"longest_edge": 16777216, "shortest_edge": 65536}, **_QWEN3_COMMON),
    ),
    "qwen3.6_ora": (
        Qwen2VLImageProcessor,
        dict(size={"longest_edge": 1003520, "shortest_edge": 65536}, **_QWEN3_COMMON),
    ),
    "glm-4.1v": (Glm4vImageProcessor, {}),
    "glm-4.6v": (Glm46VImageProcessor, {}),
    "glm-5-next": (
        Glm5NextImageProcessor,
        dict(min_image_tokens=16, max_image_tokens=8000),
    ),
}


def _natural_rgb(height: int, width: int, seed: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    phase = float(seed) * 0.37
    base = (
        127
        + 60 * np.sin(2 * np.pi * xx / max(width / 7.3, 1.0) + phase)
        + 50 * np.cos(2 * np.pi * yy / max(height / 5.1, 1.0) - phase)
    )
    edges = 255.0 * (((xx + seed) // 9 + (yy + seed) // 7) % 2)
    texture = 30.0 * np.sin((xx + seed) * 12.9898 + yy * 78.233)
    plane = np.clip(0.55 * base + 0.30 * edges + 0.15 * (127 + texture), 0, 255)
    return np.stack(
        [plane, np.roll(plane, 11 + seed, axis=0), np.roll(plane, 23 + seed, axis=1)],
        axis=-1,
    ).astype(np.uint8)


def _exact_ip(name: str):
    hf_cls, cfg = _MODEL_CONFIGS[name]
    wrapper = with_exact_gpu_image_preprocess(
        SimpleNamespace(image_processor=hf_cls(**cfg))
    )
    assert isinstance(wrapper.image_processor, ExactGpuImageProcessorBase)
    return hf_cls(**cfg), wrapper.image_processor


def _prompt_ids(num_images: int) -> list[int]:
    return [1] + [_START, _IMAGE, _END] * num_images + [2]


def _make_qwen3_vl_processor(
    *,
    mm_preprocessing_device: str = "cuda",
    mm_feature_transport: str = "cpu",
    mm_preprocess_cache_size_mb: int = 0,
    disable_radix_cache: bool = True,
    apply_exif_orientation: bool = False,
) -> QwenVLImageProcessor:
    vocab = {
        "[UNK]": 0,
        "camera": 1,
        "state": 2,
        "<|vision_start|>": _START,
        "<|image_pad|>": _IMAGE,
        "<|vision_end|>": _END,
        "<|video_pad|>": _VIDEO,
    }
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=[
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|video_pad|>",
        ],
    )
    hf_processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            size={"shortest_edge": 65536, "longest_edge": 1003520}, **_QWEN3_COMMON
        ),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(patch_size=16, merge_size=2),
    )
    hf_config = SimpleNamespace(
        model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"],
        dtype=torch.bfloat16,
        vision_start_token_id=_START,
        vision_end_token_id=_END,
        image_token_id=_IMAGE,
        video_token_id=_VIDEO,
        vision_config=SimpleNamespace(
            spatial_merge_size=2, patch_size=16, tokens_per_second=2.0
        ),
        to_dict=lambda: {"model_type": "qwen3_5"},
    )
    server_args = ServerArgs(
        model_path="dummy",
        mm_process_config={},
        mm_preprocessing_device=mm_preprocessing_device,
        mm_feature_transport=mm_feature_transport,
        mm_preprocess_cache_size_mb=mm_preprocess_cache_size_mb,
        mm_processor_worker_num=1,
        mm_io_worker_num=2,
        disable_radix_cache=disable_radix_cache,
    )
    reset_context()
    publish(server_args, role="tokenizer")
    processor = QwenVLImageProcessor(hf_config, server_args, hf_processor, "default")
    processor.apply_exif_orientation = apply_exif_orientation
    return processor


def _run_mm(proc: QwenVLImageProcessor, images: list, prompt_ids: list[int]):
    req = GenerateReqInput(input_ids=prompt_ids, image_data=images)
    out = asyncio.run(proc.process_mm_data_async(images, prompt_ids, req))
    proc.finalize_cache_identities(out)
    return out


class TestResolutionGeometryPlanCacheAndMropeCache(CustomTestCase):
    def test_geometry_cache_reuses_plans_and_groups_same_shape_runs(self):
        cache = ResolutionGeometryPlanCache(max_image_entries=16, max_batch_entries=8)
        calls = 0

        def compute_canvas(h: int, w: int) -> tuple[int, int, int, int]:
            nonlocal calls
            calls += 1
            return (h // 32) * 32, (w // 32) * 32, 0, 0

        real_shapes = ((540, 960), (360, 640), (360, 640))
        plan1 = cache.get_or_build_batch_plan(
            real_shapes, ("qwen2_vl", 16), compute_canvas, patch_size=16, merge_size=2
        )
        self.assertEqual(calls, 2)
        self.assertEqual(
            [(r.start_index, r.end_index) for r in plan1.runs], [(0, 1), (1, 3)]
        )

        # warm hit must not recompute geometry
        plan2 = cache.get_or_build_batch_plan(
            real_shapes, ("qwen2_vl", 16), compute_canvas, patch_size=16, merge_size=2
        )
        self.assertIs(plan1, plan2)
        self.assertEqual(calls, 2)

        abc_plan = cache.get_or_build_batch_plan(
            ((450, 600),) * 3,
            ("qwen2_vl", 16),
            compute_canvas,
            patch_size=16,
            merge_size=2,
        )
        self.assertEqual(
            [(r.start_index, r.end_index) for r in abc_plan.runs], [(0, 3)]
        )
        self.assertEqual(abc_plan.total_patches, sum(abc_plan.row_counts))

        # non-contiguous equal shapes stay separate to preserve output ordering
        interleaved = cache.get_or_build_batch_plan(
            ((360, 640), (540, 960), (360, 640)),
            ("qwen2_vl", 16),
            compute_canvas,
            patch_size=16,
            merge_size=2,
        )
        self.assertEqual(len(interleaved.runs), 3)

    def test_geometry_cache_enforces_lru_bounds_and_stores_no_pixels(self):
        cache = ResolutionGeometryPlanCache(max_image_entries=8, max_batch_entries=4)
        for idx in range(40):
            plan = cache.get_or_build_batch_plan(
                ((100 + idx, 200 + idx),),
                ("cfg", 16),
                lambda h, w: (64, 64, 0, 0),
                patch_size=16,
                merge_size=2,
            )
            for img_plan in plan.plans:
                for value in msgspec.structs.asdict(img_plan).values():
                    self.assertNotIsInstance(
                        value, (torch.Tensor, np.ndarray, Image.Image)
                    )
        self.assertLessEqual(cache.image_entry_count, 8)
        self.assertLessEqual(cache.batch_entry_count, 4)

    def test_mrope_template_cache_parity_isolation_and_bounds(self):
        cache = ImageMropeTemplateCache(max_entries=4, max_seq_len=512)
        offsets = ((2, 17), (20, 35))
        grids = ((1, 8, 8), (1, 8, 8))
        ref_pos, ref_delta = get_image_mrope_positions(
            64,
            [(s, e + 1) for s, e in offsets],
            grids,
            2,
            torch.long,
            torch.device("cpu"),
        )
        ref_pos = ref_pos.squeeze(1)

        pos1, delta1 = cache.get_or_build(
            input_len=64, offsets=offsets, grid_key=grids, spatial_merge_size=2
        )
        self.assertTrue(torch.equal(pos1, ref_pos))
        self.assertTrue(torch.equal(delta1, ref_delta))

        # mutating returned clones must not corrupt cached templates
        pos1.fill_(-999)
        delta1.fill_(-999)
        pos2, delta2 = cache.get_or_build(
            input_len=64, offsets=offsets, grid_key=grids, spatial_merge_size=2
        )
        self.assertTrue(torch.equal(pos2, ref_pos))
        self.assertTrue(torch.equal(delta2, ref_delta))

        # sequences over max_seq_len compute accurately without evicting hot entries
        long_pos, _ = cache.get_or_build(
            input_len=600, offsets=offsets, grid_key=grids, spatial_merge_size=2
        )
        self.assertEqual(long_pos.shape, (3, 600))
        self.assertEqual(len(cache), 1)

        for seq_len in range(65, 80):
            cache.get_or_build(
                input_len=seq_len, offsets=offsets, grid_key=grids, spatial_merge_size=2
            )
        self.assertEqual(len(cache), 4)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestFixedCameraExactGpuParity(CustomTestCase):
    def _assert_equal(self, ref, actual):
        self.assertTrue(
            torch.equal(ref["image_grid_thw"], actual["image_grid_thw"].cpu())
        )
        self.assertEqual(ref["pixel_values"].dtype, actual["pixel_values"].dtype)
        self.assertTrue(torch.equal(ref["pixel_values"], actual["pixel_values"].cpu()))

    def _call_without_readonly_warning(self, fn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn()
        self.assertEqual(
            [w for w in caught if "not writable" in str(w.message).lower()], []
        )
        return result

    def test_multi_model_input_formats_bit_exact(self):
        presets = {
            "real": [
                _natural_rgb(540, 960, seed=1),
                _natural_rgb(360, 640, seed=2),
                _natural_rgb(360, 640, seed=3),
            ],
            "abc": [_natural_rgb(450, 600, seed=4 + i) for i in range(3)],
        }
        for model_name in _MODEL_CONFIGS:
            ref_ip, exact_ip = _exact_ip(model_name)
            for preset_name, arrays in presets.items():
                pil_batch = [Image.fromarray(a) for a in arrays]
                ref_out = ref_ip(pil_batch, device="cpu", return_tensors="pt")
                readonly_hwc = [
                    np.frombuffer(a.tobytes(), dtype=np.uint8).reshape(a.shape)
                    for a in arrays
                ]
                variants = {
                    "pil_rgb": pil_batch,
                    "np_hwc_ro": readonly_hwc,
                    "np_hwc_strided": [a[:, ::-1, :] for a in arrays],
                    "np_chw": [np.transpose(a, (2, 0, 1)).copy() for a in arrays],
                    "cpu_hwc": [torch.from_numpy(a.copy()) for a in arrays],
                    "cpu_chw": [
                        torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()
                        for a in arrays
                    ],
                    "cuda_chw": [
                        torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous().cuda()
                        for a in arrays
                    ],
                    "cuda_hwc": [torch.from_numpy(a.copy()).cuda() for a in arrays],
                    "mixed": [
                        pil_batch[0],
                        readonly_hwc[1],
                        torch.from_numpy(arrays[2].copy())
                        .permute(2, 0, 1)
                        .contiguous()
                        .cuda(),
                    ],
                }
                for var_name, batch in variants.items():
                    with self.subTest(
                        model=model_name, preset=preset_name, variant=var_name
                    ):
                        expected = (
                            ref_ip(
                                [Image.fromarray(a[:, ::-1, :]) for a in arrays],
                                device="cpu",
                                return_tensors="pt",
                            )
                            if var_name == "np_hwc_strided"
                            else ref_out
                        )
                        actual = self._call_without_readonly_warning(
                            lambda b=batch: exact_ip(
                                b, device="cuda", return_tensors="pt"
                            )
                        )
                        self.assertTrue(actual["pixel_values"].is_cuda)
                        self._assert_equal(expected, actual)

    def test_direct_bf16_and_fp16_lut_bit_exact_and_bounded(self):
        ref_ip, exact_ip = _exact_ip("qwen3.6_ora")
        batches = [
            [
                Image.fromarray(_natural_rgb(540, 960, seed=10)),
                Image.fromarray(_natural_rgb(360, 640, seed=11)),
                Image.fromarray(_natural_rgb(360, 640, seed=12)),
            ],
            [Image.fromarray(_natural_rgb(450, 600, seed=13 + i)) for i in range(3)],
        ]
        for batch in batches:
            ref_fp32 = ref_ip(batch, device="cpu", return_tensors="pt")
            for target_dtype in (torch.bfloat16, torch.float16):
                with self.subTest(size=batch[0].size, dtype=target_dtype):
                    fast = exact_ip.try_fast_preprocess_batch(
                        batch, image_kwargs={}, device="cuda", output_dtype=target_dtype
                    )
                    self.assertIsNotNone(fast)
                    pixels, grid, plan = fast
                    self.assertEqual(pixels.dtype, target_dtype)
                    self.assertTrue(pixels.is_cuda)
                    self.assertTrue(torch.equal(grid, ref_fp32["image_grid_thw"]))
                    self.assertEqual(
                        sum(plan.row_counts), int(ref_fp32["pixel_values"].shape[0])
                    )
                    self.assertTrue(
                        torch.equal(
                            pixels.cpu(), ref_fp32["pixel_values"].to(target_dtype)
                        )
                    )
        self.assertLessEqual(
            len(exact_mod._DEVICE_LUT_CACHE), exact_mod._DEVICE_LUT_CACHE_MAX_SIZE
        )

    def test_edge_cases_dynamic_kwargs_and_config_mutation(self):
        ref_ip, exact_ip = _exact_ip("qwen3.6_ora")
        base_arr = _natural_rgb(320, 448, seed=21)
        rgba_arr = np.concatenate([base_arr, base_arr[..., :1]], axis=-1)
        edge_images = {
            "gray": Image.fromarray(base_arr[..., 0], mode="L"),
            "rgba": Image.fromarray(rgba_arr, mode="RGBA"),
            "palette": Image.fromarray(base_arr).convert("P"),
            "ambig_3x3x3": np.full((3, 3, 3), 120, dtype=np.uint8),
            "ambig_3x64x3": _natural_rgb(3, 64, seed=22).transpose(0, 2, 1),
            "ambig_64x3x3": _natural_rgb(64, 3, seed=23),
        }
        for label, img in edge_images.items():
            with self.subTest(edge=label):
                self._assert_equal(
                    ref_ip([img], device="cpu", return_tensors="pt"),
                    exact_ip([img], device="cuda", return_tensors="pt"),
                )

        pil_img = Image.fromarray(base_arr)
        for kw in (
            dict(size={"shortest_edge": 65536, "longest_edge": 131072}),
            dict(do_rescale=False, do_normalize=False),
            dict(temporal_patch_size=1),
            dict(resample=Image.Resampling.LANCZOS),
            dict(do_resize=False),
        ):
            with self.subTest(dynamic_kwargs=kw):
                ref_dev = (
                    "cuda"
                    if kw.get("resample") == Image.Resampling.LANCZOS
                    or kw.get("do_resize") is False
                    else "cpu"
                )
                ref = ref_ip([pil_img], device=ref_dev, return_tensors="pt", **kw)
                actual = exact_ip([pil_img], device="cuda", return_tensors="pt", **kw)
                self._assert_equal({k: v.cpu() for k, v in ref.items()}, actual)

        # mutating processor config invalidates cached plans and LUTs
        for ip in (ref_ip, exact_ip):
            ip.size = {"shortest_edge": 65536, "longest_edge": 131072}
            ip.image_mean = [0.25, 0.5, 0.75]
        self._assert_equal(
            ref_ip([pil_img], device="cpu", return_tensors="pt"),
            exact_ip([pil_img], device="cuda", return_tensors="pt"),
        )

    def test_pinned_staging_double_buffer_and_oversized_fallback(self):
        ref_ip, exact_ip = _exact_ip("qwen3.6_ora")
        for step in range(6):
            batch = [
                Image.fromarray(_natural_rgb(540, 960, seed=30 + step)),
                Image.fromarray(_natural_rgb(360, 640, seed=40 + step)),
                Image.fromarray(_natural_rgb(360, 640, seed=50 + step)),
            ]
            self._assert_equal(
                ref_ip(batch, device="cpu", return_tensors="pt"),
                exact_ip(batch, device="cuda", return_tensors="pt"),
            )
        # oversized host batch (> 8 MiB single slot: 2x 1080p = 12.4 MiB) falls back cleanly
        big_batch = [
            Image.fromarray(_natural_rgb(1080, 1920, seed=60)),
            Image.fromarray(_natural_rgb(1080, 1920, seed=61)),
        ]
        self._assert_equal(
            ref_ip(big_batch, device="cpu", return_tensors="pt"),
            exact_ip(big_batch, device="cuda", return_tensors="pt"),
        )

    def test_warm_fixed_camera_skips_smart_resize_hf_and_batches_same_shape_runs(self):
        _, exact_ip = _exact_ip("qwen3.6_ora")
        real_batch = [
            Image.fromarray(_natural_rgb(540, 960, seed=70)),
            Image.fromarray(_natural_rgb(360, 640, seed=71)),
            Image.fromarray(_natural_rgb(360, 640, seed=72)),
        ]
        abc_batch = [
            Image.fromarray(_natural_rgb(450, 600, seed=73 + i)) for i in range(3)
        ]
        exact_ip(real_batch, device="cuda", return_tensors="pt")
        exact_ip(abc_batch, device="cuda", return_tensors="pt")

        orig_resize_rgb = get_kernel("mm.resize_rgb")
        resize_calls = 0

        def counting_resize_rgb(*args, **kwargs):
            nonlocal resize_calls
            resize_calls += 1
            return orig_resize_rgb(*args, **kwargs)

        with (
            patch.object(
                qwen2_vl_mod,
                "smart_resize",
                side_effect=AssertionError("unexpected smart_resize on warm step"),
            ),
            patch.object(
                Qwen2VLImageProcessor,
                "_preprocess",
                side_effect=AssertionError(
                    "unexpected HF _preprocess on warm RGB step"
                ),
            ),
            patch.object(exact_mod, "get_kernel", return_value=counting_resize_rgb),
        ):
            resize_calls = 0
            exact_ip(abc_batch, device="cuda", return_tensors="pt")
            self.assertEqual(resize_calls, 1)

            resize_calls = 0
            exact_ip(real_batch, device="cuda", return_tensors="pt")
            self.assertEqual(resize_calls, 2)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestQwenVLEndToEndFixedCameraFastPath(CustomTestCase):
    def tearDown(self):
        reset_context()
        super().tearDown()

    def test_e2e_parity_invariants_and_exif_orientation(self):
        pil_batch = [
            Image.fromarray(_natural_rgb(540, 960, seed=80)),
            Image.fromarray(_natural_rgb(360, 640, seed=81)),
            Image.fromarray(_natural_rgb(360, 640, seed=82)),
        ]
        ids3 = _prompt_ids(3)

        with envs.SGLANG_VLM_CACHE_SIZE_MB.override(0):
            cpu_proc = _make_qwen3_vl_processor(
                mm_preprocessing_device="cpu", disable_radix_cache=False
            )
            ref_out = _run_mm(cpu_proc, pil_batch, ids3)

            for disable_radix in (True, False):
                with self.subTest(disable_radix_cache=disable_radix):
                    cuda_proc = _make_qwen3_vl_processor(
                        mm_preprocessing_device="cuda",
                        disable_radix_cache=disable_radix,
                    )
                    warm_out = _run_mm(cuda_proc, pil_batch, ids3)

                    orig_build = MultimodalProcessorOutput.build_padded_input_ids
                    pad_calls = 0

                    def counting_build(*a, **kw):
                        nonlocal pad_calls
                        pad_calls += 1
                        return orig_build(*a, **kw)

                    with patch.object(
                        MultimodalProcessorOutput,
                        "build_padded_input_ids",
                        side_effect=counting_build,
                    ):
                        out = _run_mm(cuda_proc, pil_batch, ids3)

                    self.assertEqual(pad_calls, 1)
                    self.assertEqual(
                        out.mrope_position_delta, ref_out.mrope_position_delta
                    )
                    self.assertTrue(
                        torch.equal(out.mrope_positions, ref_out.mrope_positions)
                    )
                    self.assertEqual(out.input_ids, warm_out.input_ids)
                    for actual_it, warm_it, ref_it in zip(
                        out.mm_items, warm_out.mm_items, ref_out.mm_items
                    ):
                        self.assertTrue(
                            torch.equal(actual_it.feature.cpu(), ref_it.feature.cpu())
                        )
                        self.assertTrue(
                            torch.equal(
                                actual_it.model_specific_data["image_grid_thw"],
                                ref_it.model_specific_data["image_grid_thw"],
                            )
                        )
                        self.assertEqual(actual_it.identity, warm_it.identity)

            # EXIF Orientation=6 (90-degree rotation) parity on JPEG bytes and PIL
            exif = Image.Exif()
            exif[274] = 6
            buf = io.BytesIO()
            Image.fromarray(_natural_rgb(360, 480, seed=85)).save(
                buf, format="JPEG", quality=92, exif=exif.tobytes()
            )
            exif_jpeg = buf.getvalue()
            exif_pil = Image.open(io.BytesIO(exif_jpeg))
            exif_pil.load()
            ids1 = _prompt_ids(1)

            for apply_exif in (True, False):
                for input_kind, sample in (("jpeg", exif_jpeg), ("pil", exif_pil)):
                    with self.subTest(apply_exif=apply_exif, input_kind=input_kind):
                        c_proc = _make_qwen3_vl_processor(
                            mm_preprocessing_device="cpu",
                            apply_exif_orientation=apply_exif,
                        )
                        g_proc = _make_qwen3_vl_processor(
                            mm_preprocessing_device="cuda",
                            apply_exif_orientation=apply_exif,
                        )
                        c_out = _run_mm(c_proc, [sample], ids1)
                        g_out = _run_mm(g_proc, [sample], ids1)
                        grid = g_out.mm_items[0].model_specific_data["image_grid_thw"][
                            0
                        ]
                        if apply_exif:
                            self.assertGreater(int(grid[1]), int(grid[2]))
                        else:
                            self.assertLess(int(grid[1]), int(grid[2]))
                        self.assertTrue(
                            torch.equal(
                                c_out.mm_items[0].model_specific_data["image_grid_thw"],
                                g_out.mm_items[0].model_specific_data["image_grid_thw"],
                            )
                        )
                        if input_kind == "pil" or not apply_exif:
                            self.assertTrue(
                                torch.equal(
                                    c_out.mm_items[0].feature.cpu(),
                                    g_out.mm_items[0].feature.cpu(),
                                )
                            )

    def test_oom_cpu_fallback_and_preprocess_cache_paths(self):
        pil_batch = [
            Image.fromarray(_natural_rgb(360, 640, seed=90)),
            Image.fromarray(_natural_rgb(360, 640, seed=91)),
        ]
        ids2 = _prompt_ids(2)

        with envs.SGLANG_VLM_CACHE_SIZE_MB.override(0):
            ref_out = _run_mm(
                _make_qwen3_vl_processor(mm_preprocessing_device="cpu"), pil_batch, ids2
            )
            gpu_proc = _make_qwen3_vl_processor(mm_preprocessing_device="cuda")
            with (
                patch.object(
                    ExactGpuImageProcessorBase,
                    "try_fast_preprocess_batch",
                    side_effect=RuntimeError("CUDA out of memory"),
                ),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                oom_out = _run_mm(gpu_proc, pil_batch, ids2)
            self.assertEqual(
                [w for w in caught if "not writable" in str(w.message).lower()], []
            )
            for actual_it, ref_it in zip(oom_out.mm_items, ref_out.mm_items):
                self.assertTrue(
                    torch.equal(actual_it.feature.cpu(), ref_it.feature.cpu())
                )

            # preprocess cache > 0 (reuse admission) stays lossless on miss and hit
            cached_proc = _make_qwen3_vl_processor(
                mm_preprocessing_device="cuda",
                mm_preprocess_cache_size_mb=128,
                disable_radix_cache=False,
            )
            out1 = _run_mm(cached_proc, pil_batch, ids2)
            out2 = _run_mm(cached_proc, pil_batch, ids2)
            ref_cat = torch.cat([it.feature.cpu() for it in ref_out.mm_items], dim=0)
            for out in (out1, out2):
                mat = materialize_pixel_features(
                    out.mm_items, device=torch.device("cuda"), dtype=ref_cat.dtype
                ).cpu()
                self.assertTrue(torch.equal(mat, ref_cat))

            self.assertLessEqual(RESOLUTION_GEOMETRY_PLAN_CACHE.image_entry_count, 256)
            self.assertLessEqual(RESOLUTION_GEOMETRY_PLAN_CACHE.batch_entry_count, 64)
            self.assertLessEqual(len(IMAGE_MROPE_TEMPLATE_CACHE), 32)


if __name__ == "__main__":
    unittest.main()
