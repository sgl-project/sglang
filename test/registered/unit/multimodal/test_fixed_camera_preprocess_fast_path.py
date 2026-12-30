"""Unit tests for the fixed-resolution multi-camera VLM preprocess fast path."""

from __future__ import annotations

import asyncio
import io
import unittest
import warnings
from contextlib import nullcontext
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
_Q3 = dict(
    patch_size=16,
    temporal_patch_size=2,
    merge_size=2,
    image_mean=[0.5, 0.5, 0.5],
    image_std=[0.5, 0.5, 0.5],
)
_MODELS = {
    "qwen2.5": (
        Qwen2VLImageProcessor,
        dict(min_pixels=3136, max_pixels=12845056, patch_size=14),
    ),
    "qwen3": (
        Qwen2VLImageProcessor,
        dict(size={"longest_edge": 16777216, "shortest_edge": 65536}, **_Q3),
    ),
    "qwen3.6_ora": (
        Qwen2VLImageProcessor,
        dict(size={"longest_edge": 1003520, "shortest_edge": 65536}, **_Q3),
    ),
    "glm-4.1v": (Glm4vImageProcessor, {}),
    "glm-4.6v": (Glm46VImageProcessor, {}),
    "glm-5-next": (
        Glm5NextImageProcessor,
        dict(min_image_tokens=16, max_image_tokens=8000),
    ),
}


def _rgb(h: int, w: int, seed: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ph = float(seed) * 0.37
    base = (
        127
        + 60 * np.sin(2 * np.pi * xx / max(w / 7.3, 1.0) + ph)
        + 50 * np.cos(2 * np.pi * yy / max(h / 5.1, 1.0) - ph)
    )
    edges = 255.0 * (((xx + seed) // 9 + (yy + seed) // 7) % 2)
    tex = 30.0 * np.sin((xx + seed) * 12.9898 + yy * 78.233)
    p = np.clip(0.55 * base + 0.30 * edges + 0.15 * (127 + tex), 0, 255)
    return np.stack(
        [p, np.roll(p, 11 + seed, axis=0), np.roll(p, 23 + seed, axis=1)], axis=-1
    ).astype(np.uint8)


def _pil(h: int, w: int, seed: int = 0) -> Image.Image:
    return Image.fromarray(_rgb(h, w, seed))


def _real_pils(seed: int) -> list[Image.Image]:
    return [_pil(540, 960, seed), _pil(360, 640, seed + 1), _pil(360, 640, seed + 2)]


def _exact_ip(name: str):
    cls, cfg = _MODELS[name]
    wrapped = with_exact_gpu_image_preprocess(
        SimpleNamespace(image_processor=cls(**cfg))
    )
    assert isinstance(wrapped.image_processor, ExactGpuImageProcessorBase)
    return cls(**cfg), wrapped.image_processor


def _prompt_ids(n: int) -> list[int]:
    return [1] + [_START, _IMAGE, _END] * n + [2]


def _make_qwen3_proc(
    *,
    device: str = "cuda",
    cache_mb: int = 0,
    disable_radix: bool = True,
    apply_exif: bool = False,
) -> QwenVLImageProcessor:
    vocab = {
        "[UNK]": 0,
        "cam": 1,
        "st": 2,
        "<|vision_start|>": _START,
        "<|image_pad|>": _IMAGE,
        "<|vision_end|>": _END,
        "<|video_pad|>": _VIDEO,
    }
    be = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    be.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=be,
        unk_token="[UNK]",
        additional_special_tokens=[
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|video_pad|>",
        ],
    )
    hf_proc = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            size={"shortest_edge": 65536, "longest_edge": 1003520}, **_Q3
        ),
        tokenizer=tok,
        video_processor=Qwen3VLVideoProcessor(patch_size=16, merge_size=2),
    )
    hf_cfg = SimpleNamespace(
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
    sa = ServerArgs(
        model_path="dummy",
        mm_process_config={},
        mm_preprocessing_device=device,
        mm_feature_transport="cpu",
        mm_preprocess_cache_size_mb=cache_mb,
        mm_processor_worker_num=1,
        mm_io_worker_num=2,
        disable_radix_cache=disable_radix,
    )
    reset_context()
    publish(sa, role="tokenizer")
    proc = QwenVLImageProcessor(hf_cfg, sa, hf_proc, "default")
    proc.apply_exif_orientation = apply_exif
    return proc


def _run_mm(proc: QwenVLImageProcessor, images: list, ids: list[int]):
    out = asyncio.run(
        proc.process_mm_data_async(
            images, ids, GenerateReqInput(input_ids=ids, image_data=images)
        )
    )
    proc.finalize_cache_identities(out)
    return out


class TestResolutionGeometryPlanCacheAndMropeCache(CustomTestCase):
    def test_geometry_cache_reuse_runs_and_lru_bounds(self):
        cache = ResolutionGeometryPlanCache(max_image_entries=8, max_batch_entries=4)
        calls = 0

        def canvas(h: int, w: int) -> tuple[int, int, int, int]:
            nonlocal calls
            calls += 1
            return (h // 32) * 32, (w // 32) * 32, 0, 0

        real = ((540, 960), (360, 640), (360, 640))
        p1 = cache.get_or_build_batch_plan(real, ("q", 16), canvas, patch_size=16)
        p2 = cache.get_or_build_batch_plan(real, ("q", 16), canvas, patch_size=16)
        self.assertIs(p1, p2)
        self.assertEqual(calls, 2)
        self.assertEqual(
            [(r.start_index, r.end_index) for r in p1.runs], [(0, 1), (1, 3)]
        )

        abc = cache.get_or_build_batch_plan(
            ((450, 600),) * 3, ("q", 16), canvas, patch_size=16
        )
        self.assertEqual([(r.start_index, r.end_index) for r in abc.runs], [(0, 3)])
        self.assertEqual(abc.total_patches, sum(abc.row_counts))

        interleaved = cache.get_or_build_batch_plan(
            ((360, 640), (540, 960), (360, 640)),
            ("q", 16),
            canvas,
            patch_size=16,
        )
        self.assertEqual(len(interleaved.runs), 3)

        # verify LRU bounds and metadata-only invariant (no pixel/tensor objects stored)
        for i in range(40):
            pl = cache.get_or_build_batch_plan(
                ((100 + i, 200 + i),),
                ("c", 16),
                lambda h, w: (64, 64, 0, 0),
                patch_size=16,
            )
            for run in pl.runs:
                for val in msgspec.structs.asdict(run.plan).values():
                    self.assertNotIsInstance(
                        val, (torch.Tensor, np.ndarray, Image.Image)
                    )
        self.assertLessEqual(cache.image_entry_count, 8)
        self.assertLessEqual(cache.batch_entry_count, 4)

    def test_mrope_template_cache_parity_isolation_and_bounds(self):
        cache = ImageMropeTemplateCache(max_entries=4, max_seq_len=512)
        offsets, grids = ((2, 17), (20, 35)), ((1, 8, 8), (1, 8, 8))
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
        self.assertTrue(torch.equal(pos1, ref_pos) and torch.equal(delta1, ref_delta))
        pos1.fill_(-999)
        delta1.fill_(-999)
        pos2, delta2 = cache.get_or_build(
            input_len=64, offsets=offsets, grid_key=grids, spatial_merge_size=2
        )
        self.assertTrue(torch.equal(pos2, ref_pos) and torch.equal(delta2, ref_delta))

        # sequences over max_seq_len bypass caching without evicting hot entries
        long_pos, _ = cache.get_or_build(
            input_len=600, offsets=offsets, grid_key=grids, spatial_merge_size=2
        )
        self.assertEqual((long_pos.shape, len(cache)), ((3, 600), 1))

        for seq_len in range(65, 80):
            cache.get_or_build(
                input_len=seq_len, offsets=offsets, grid_key=grids, spatial_merge_size=2
            )
        self.assertEqual(len(cache), 4)

    def test_device_lut_cache_records_consumer_stream_and_syncs_upload(self):
        events: list[str] = []
        recorded_streams: list[object] = []

        class _FakeStream:
            def __init__(self, name: str) -> None:
                self.name = name

            def record_event(self):
                stream_name = self.name

                class _FakeEvent:
                    def synchronize(self) -> None:
                        # publication must happen only after upload sync completes
                        events.append(
                            f"sync:{stream_name}:{len(exact_mod._DEVICE_LUT_CACHE)}"
                        )

                return _FakeEvent()

        class _TrackedLut(torch.Tensor):
            def record_stream(self, stream) -> None:
                recorded_streams.append(stream)

        stream_a, stream_b = _FakeStream("a"), _FakeStream("b")
        active_stream = stream_a
        cpu_lut = torch.linspace(-1.0, 1.0, 3 * 256, dtype=torch.float32).view(3, 256)
        orig_to = torch.Tensor.to

        def fake_to(tensor, *args, **kwargs):
            if kwargs.get("device") == torch.device("cuda", 0):
                events.append("upload")
                return tensor.clone().as_subclass(_TrackedLut)
            return orig_to(tensor, *args, **kwargs)

        saved_cache = dict(exact_mod._DEVICE_LUT_CACHE)
        saved_pools = dict(exact_mod._DEVICE_LUT_MEM_POOLS)
        exact_mod._DEVICE_LUT_CACHE.clear()
        exact_mod._DEVICE_LUT_MEM_POOLS[0] = object()
        try:
            with (
                patch.object(
                    exact_mod.torch.cuda,
                    "current_stream",
                    side_effect=lambda _dev: active_stream,
                ),
                patch.object(
                    exact_mod.torch.cuda, "device", side_effect=lambda _d: nullcontext()
                ),
                patch.object(
                    exact_mod.torch.cuda,
                    "use_mem_pool",
                    side_effect=lambda *_a, **_kw: nullcontext(),
                ),
                patch.object(torch.Tensor, "to", fake_to),
            ):
                lut_a = exact_mod._device_normalization_table(
                    cpu_lut,
                    lut_key=("stream-test",),
                    device=torch.device("cuda", 0),
                    output_dtype=torch.bfloat16,
                )
                active_stream = stream_b
                lut_b = exact_mod._device_normalization_table(
                    cpu_lut,
                    lut_key=("stream-test",),
                    device=torch.device("cuda", 0),
                    output_dtype=torch.bfloat16,
                )
        finally:
            exact_mod._DEVICE_LUT_CACHE.clear()
            exact_mod._DEVICE_LUT_CACHE.update(saved_cache)
            exact_mod._DEVICE_LUT_MEM_POOLS.clear()
            exact_mod._DEVICE_LUT_MEM_POOLS.update(saved_pools)

        self.assertIs(lut_a, lut_b)
        self.assertEqual(lut_a.dtype, torch.bfloat16)
        self.assertEqual(events, ["upload", "sync:a:0"])
        self.assertEqual(recorded_streams, [stream_a, stream_b])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestFixedCameraExactGpuParity(CustomTestCase):
    def _eq(self, ref, actual):
        self.assertTrue(
            torch.equal(ref["image_grid_thw"], actual["image_grid_thw"].cpu())
        )
        self.assertEqual(ref["pixel_values"].dtype, actual["pixel_values"].dtype)
        self.assertTrue(torch.equal(ref["pixel_values"], actual["pixel_values"].cpu()))

    def _no_ro_warn(self, fn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = fn()
        self.assertEqual(
            [w for w in caught if "not writable" in str(w.message).lower()], []
        )
        return out

    def test_multi_model_input_formats_bit_exact(self):
        presets = {
            "real": [_rgb(540, 960, 1), _rgb(360, 640, 2), _rgb(360, 640, 3)],
            "abc": [_rgb(450, 600, 4 + i) for i in range(3)],
        }
        for model_name in _MODELS:
            ref_ip, exact_ip = _exact_ip(model_name)
            for pname, arrs in presets.items():
                pils = [Image.fromarray(a) for a in arrs]
                ref_out = ref_ip(pils, device="cpu", return_tensors="pt")
                ro_hwc = [
                    np.frombuffer(a.tobytes(), dtype=np.uint8).reshape(a.shape)
                    for a in arrs
                ]
                cuda_chw = [
                    torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous().cuda()
                    for a in arrs
                ]
                variants = {
                    "pil_rgb": pils,
                    "np_hwc_ro": ro_hwc,
                    "np_hwc_strided": [a[:, ::-1, :] for a in arrs],
                    "np_chw": [np.transpose(a, (2, 0, 1)).copy() for a in arrs],
                    "cpu_hwc": [torch.from_numpy(a.copy()) for a in arrs],
                    "cpu_chw": [
                        torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()
                        for a in arrs
                    ],
                    "cuda_chw": cuda_chw,
                    "cuda_hwc": [torch.from_numpy(a.copy()).cuda() for a in arrs],
                    "mixed": [pils[0], ro_hwc[1], cuda_chw[2]],
                }
                for vname, batch in variants.items():
                    with self.subTest(model=model_name, preset=pname, variant=vname):
                        exp = (
                            ref_ip(
                                [Image.fromarray(a[:, ::-1, :]) for a in arrs],
                                device="cpu",
                                return_tensors="pt",
                            )
                            if vname == "np_hwc_strided"
                            else ref_out
                        )
                        act = self._no_ro_warn(
                            lambda b=batch: exact_ip(
                                b, device="cuda", return_tensors="pt"
                            )
                        )
                        self.assertTrue(act["pixel_values"].is_cuda)
                        self._eq(exp, act)

    def test_direct_bf16_fp16_lut_and_pinned_staging(self):
        ref_ip, exact_ip = _exact_ip("qwen3.6_ora")
        for batch in (_real_pils(10), [_pil(450, 600, 13 + i) for i in range(3)]):
            ref_fp32 = ref_ip(batch, device="cpu", return_tensors="pt")
            for dt in (torch.bfloat16, torch.float16):
                with self.subTest(size=batch[0].size, dtype=dt):
                    pixels, grid, plan = exact_ip.try_fast_preprocess_batch(
                        batch, image_kwargs={}, device="cuda", output_dtype=dt
                    )
                    self.assertEqual((pixels.dtype, pixels.is_cuda), (dt, True))
                    self.assertEqual(
                        sum(plan.row_counts), int(ref_fp32["pixel_values"].shape[0])
                    )
                    self.assertTrue(torch.equal(grid, ref_fp32["image_grid_thw"]))
                    self.assertTrue(
                        torch.equal(pixels.cpu(), ref_fp32["pixel_values"].to(dt))
                    )
        self.assertLessEqual(
            len(exact_mod._DEVICE_LUT_CACHE), exact_mod._DEVICE_LUT_CACHE_MAX_SIZE
        )

        # cached CUDA LUT must record each consumer stream and stay bit-exact under
        # cross-stream LRU eviction while a resize kernel is queued on another stream
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        recorded: list[tuple[int, int]] = []
        orig_record_stream = torch.Tensor.record_stream

        def tracking_record_stream(tensor, stream):
            recorded.append((tensor.data_ptr(), int(stream.cuda_stream)))
            return orig_record_stream(tensor, stream)

        exact_mod._DEVICE_LUT_CACHE.clear()
        batch = _real_pils(18)
        ref_bf16 = ref_ip(batch, device="cpu", return_tensors="pt")["pixel_values"].to(
            torch.bfloat16
        )
        with patch.object(torch.Tensor, "record_stream", tracking_record_stream):
            with torch.cuda.stream(s1):
                px1, _, _ = exact_ip.try_fast_preprocess_batch(
                    batch, image_kwargs={}, device="cuda", output_dtype=torch.bfloat16
                )
            with torch.cuda.stream(s2):
                px2, _, _ = exact_ip.try_fast_preprocess_batch(
                    batch, image_kwargs={}, device="cuda", output_dtype=torch.bfloat16
                )
        lut_entry = next(iter(exact_mod._DEVICE_LUT_CACHE.values()))
        lut_streams = [st for ptr, st in recorded if ptr == lut_entry.data_ptr()]
        self.assertIn(int(s1.cuda_stream), lut_streams)
        self.assertIn(int(s2.cuda_stream), lut_streams)
        # evict the LUT from another stream while s1's kernel is in flight
        with torch.cuda.stream(s1):
            px3, _, _ = exact_ip.try_fast_preprocess_batch(
                batch, image_kwargs={}, device="cuda", output_dtype=torch.bfloat16
            )
        with torch.cuda.stream(s2):
            dummy_lut = torch.zeros((3, 256), dtype=torch.float32)
            for i in range(exact_mod._DEVICE_LUT_CACHE_MAX_SIZE + 4):
                exact_mod._device_normalization_table(
                    dummy_lut,
                    lut_key=("evict", i),
                    device=torch.device("cuda", 0),
                    output_dtype=torch.bfloat16,
                )
        s1.synchronize()
        s2.synchronize()
        for px in (px1, px2, px3):
            self.assertTrue(torch.equal(px.cpu(), ref_bf16))

        # alternate both 8 MiB pinned staging slots + test oversized > 8 MiB fallback (2x 1080p)
        for step in range(4):
            b = _real_pils(30 + step * 3)
            self._eq(
                ref_ip(b, device="cpu", return_tensors="pt"),
                exact_ip(b, device="cuda", return_tensors="pt"),
            )
        big = [_pil(1080, 1920, 60), _pil(1080, 1920, 61)]
        self._eq(
            ref_ip(big, device="cpu", return_tensors="pt"),
            exact_ip(big, device="cuda", return_tensors="pt"),
        )

    def test_edge_cases_dynamic_kwargs_config_mutation_and_warm_bypasses(self):
        ref_ip, exact_ip = _exact_ip("qwen3.6_ora")
        base = _rgb(320, 448, 21)
        rgba = np.concatenate([base, base[..., :1]], axis=-1)
        edges = {
            "gray": Image.fromarray(base[..., 0], mode="L"),
            "rgba": Image.fromarray(rgba, mode="RGBA"),
            "palette": Image.fromarray(base).convert("P"),
            "ambig_3x3x3": np.full((3, 3, 3), 120, dtype=np.uint8),
            "ambig_3x64x3": _rgb(3, 64, 22).transpose(0, 2, 1),
            "ambig_64x3x3": _rgb(64, 3, 23),
        }
        for label, img in edges.items():
            with self.subTest(edge=label):
                self._eq(
                    ref_ip([img], device="cpu", return_tensors="pt"),
                    exact_ip([img], device="cuda", return_tensors="pt"),
                )

        pil_img = Image.fromarray(base)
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
                    if (
                        kw.get("resample") == Image.Resampling.LANCZOS
                        or kw.get("do_resize") is False
                    )
                    else "cpu"
                )
                ref = ref_ip([pil_img], device=ref_dev, return_tensors="pt", **kw)
                self._eq(
                    {k: v.cpu() for k, v in ref.items()},
                    exact_ip([pil_img], device="cuda", return_tensors="pt", **kw),
                )

        # warm fixed-camera steps skip smart_resize + HF _preprocess, batch same-shape
        # runs, and reuse zero-copy staged gpu_blob views instead of torch.stack
        real_b, abc_b = _real_pils(70), [_pil(450, 600, 73 + i) for i in range(3)]
        abc_cuda = [
            torch.from_numpy(_rgb(450, 600, 73 + i).copy())
            .permute(2, 0, 1)
            .contiguous()
            .cuda()
            for i in range(3)
        ]
        exact_ip(real_b, device="cuda", return_tensors="pt")
        exact_ip(abc_b, device="cuda", return_tensors="pt")
        orig_resize, orig_stack = get_kernel("mm.resize_rgb"), torch.stack
        calls, stack_calls = 0, 0

        def count_resize(*a, **kw):
            nonlocal calls
            calls += 1
            return orig_resize(*a, **kw)

        def count_stack(*a, **kw):
            nonlocal stack_calls
            stack_calls += 1
            return orig_stack(*a, **kw)

        with (
            patch.object(
                qwen2_vl_mod,
                "smart_resize",
                side_effect=AssertionError("warm smart_resize"),
            ),
            patch.object(
                Qwen2VLImageProcessor,
                "_preprocess",
                side_effect=AssertionError("warm HF _preprocess"),
            ),
            patch.object(exact_mod, "get_kernel", return_value=count_resize),
            patch.object(exact_mod.torch, "stack", side_effect=count_stack),
        ):
            calls = stack_calls = 0
            exact_ip(abc_b, device="cuda", return_tensors="pt")
            self.assertEqual((calls, stack_calls), (1, 0))
            calls = stack_calls = 0
            exact_ip(real_b, device="cuda", return_tensors="pt")
            self.assertEqual((calls, stack_calls), (2, 0))
            calls = stack_calls = 0
            exact_ip(abc_cuda, device="cuda", return_tensors="pt")
            self.assertEqual((calls, stack_calls), (1, 1))

        # mutating processor config invalidates cached plans and LUTs
        for ip in (ref_ip, exact_ip):
            ip.size = {"shortest_edge": 65536, "longest_edge": 131072}
            ip.image_mean = [0.25, 0.5, 0.75]
        self._eq(
            ref_ip([pil_img], device="cpu", return_tensors="pt"),
            exact_ip([pil_img], device="cuda", return_tensors="pt"),
        )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestQwenVLEndToEndFixedCameraFastPath(CustomTestCase):
    def tearDown(self):
        reset_context()
        super().tearDown()

    def test_e2e_parity_exif_oom_fallback_and_cache(self):
        pils3, ids3 = _real_pils(80), _prompt_ids(3)
        with envs.SGLANG_VLM_CACHE_SIZE_MB.override(0):
            ref_out = _run_mm(
                _make_qwen3_proc(device="cpu", disable_radix=False), pils3, ids3
            )
            for disable_radix in (True, False):
                with self.subTest(disable_radix_cache=disable_radix):
                    proc = _make_qwen3_proc(device="cuda", disable_radix=disable_radix)
                    warm_out = _run_mm(proc, pils3, ids3)
                    orig_pad = MultimodalProcessorOutput.build_padded_input_ids
                    pad_calls = 0

                    def count_pad(*a, **kw):
                        nonlocal pad_calls
                        pad_calls += 1
                        return orig_pad(*a, **kw)

                    with patch.object(
                        MultimodalProcessorOutput,
                        "build_padded_input_ids",
                        side_effect=count_pad,
                    ):
                        out = _run_mm(proc, pils3, ids3)
                    self.assertEqual(
                        (pad_calls, out.mrope_position_delta, out.input_ids),
                        (1, ref_out.mrope_position_delta, warm_out.input_ids),
                    )
                    self.assertTrue(
                        torch.equal(out.mrope_positions, ref_out.mrope_positions)
                    )
                    for a_it, w_it, r_it in zip(
                        out.mm_items, warm_out.mm_items, ref_out.mm_items
                    ):
                        self.assertTrue(
                            torch.equal(a_it.feature.cpu(), r_it.feature.cpu())
                        )
                        self.assertTrue(
                            torch.equal(
                                a_it.model_specific_data["image_grid_thw"],
                                r_it.model_specific_data["image_grid_thw"],
                            )
                        )
                        self.assertEqual(a_it.identity, w_it.identity)

            # lazy Image.open() inputs stay on io_executor; loaded single PIL runs inline
            exif = Image.Exif()
            exif[274] = 6
            buf = io.BytesIO()
            _pil(360, 480, 85).save(buf, format="JPEG", quality=92, exif=exif.tobytes())
            exif_jpeg = buf.getvalue()
            exif_pil = Image.open(io.BytesIO(exif_jpeg))
            probe_proc = _make_qwen3_proc(device="cuda")
            self.assertFalse(probe_proc._is_in_memory_fast_image(exif_pil, batch_len=1))
            exif_pil.load()
            self.assertTrue(probe_proc._is_in_memory_fast_image(exif_pil, batch_len=1))
            self.assertFalse(probe_proc._is_in_memory_fast_image(exif_pil, batch_len=3))
            ids1 = _prompt_ids(1)
            for apply_exif in (True, False):
                for kind, sample in (("jpeg", exif_jpeg), ("pil", exif_pil)):
                    with self.subTest(apply_exif=apply_exif, kind=kind):
                        c_out = _run_mm(
                            _make_qwen3_proc(device="cpu", apply_exif=apply_exif),
                            [sample],
                            ids1,
                        )
                        g_out = _run_mm(
                            _make_qwen3_proc(device="cuda", apply_exif=apply_exif),
                            [sample],
                            ids1,
                        )
                        grid = g_out.mm_items[0].model_specific_data["image_grid_thw"][
                            0
                        ]
                        self.assertTrue(
                            int(grid[1]) > int(grid[2])
                            if apply_exif
                            else int(grid[1]) < int(grid[2])
                        )
                        self.assertTrue(
                            torch.equal(
                                c_out.mm_items[0].model_specific_data["image_grid_thw"],
                                g_out.mm_items[0].model_specific_data["image_grid_thw"],
                            )
                        )
                        if kind == "pil" or not apply_exif:
                            self.assertTrue(
                                torch.equal(
                                    c_out.mm_items[0].feature.cpu(),
                                    g_out.mm_items[0].feature.cpu(),
                                )
                            )

            # simulated GPU OOM falls back to CPU cleanly with zero non-writable warnings
            pils2, ids2 = [_pil(360, 640, 90), _pil(360, 640, 91)], _prompt_ids(2)
            ref2 = _run_mm(_make_qwen3_proc(device="cpu"), pils2, ids2)
            gpu_proc = _make_qwen3_proc(device="cuda")
            with (
                patch.object(
                    ExactGpuImageProcessorBase,
                    "try_fast_preprocess_batch",
                    side_effect=RuntimeError("CUDA out of memory"),
                ),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                oom_out = _run_mm(gpu_proc, pils2, ids2)
            self.assertEqual(
                [w for w in caught if "not writable" in str(w.message).lower()], []
            )
            for a_it, r_it in zip(oom_out.mm_items, ref2.mm_items):
                self.assertTrue(torch.equal(a_it.feature.cpu(), r_it.feature.cpu()))

            # preprocess cache > 0 (reuse admission) stays lossless across miss and hit
            cached_proc = _make_qwen3_proc(
                device="cuda", cache_mb=128, disable_radix=False
            )
            ref_cat = torch.cat([it.feature.cpu() for it in ref2.mm_items], dim=0)
            for out in (
                _run_mm(cached_proc, pils2, ids2),
                _run_mm(cached_proc, pils2, ids2),
            ):
                mat = materialize_pixel_features(
                    out.mm_items, device=torch.device("cuda"), dtype=ref_cat.dtype
                ).cpu()
                self.assertTrue(torch.equal(mat, ref_cat))

            self.assertLessEqual(RESOLUTION_GEOMETRY_PLAN_CACHE.image_entry_count, 256)
            self.assertLessEqual(RESOLUTION_GEOMETRY_PLAN_CACHE.batch_entry_count, 64)
            self.assertLessEqual(len(IMAGE_MROPE_TEMPLATE_CACHE), 32)


if __name__ == "__main__":
    unittest.main()
