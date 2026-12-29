"""Unit & native parity tests for Glm4vImageProcessor Rust video post-processing.

Explicitly separated into two layers:
1. Python control-flow, fallback, worker-executor offloading, mixed image+video
   ordering, and M-RoPE unit tests using lightweight `_FakeGlm5NextProcessor` +
   `_StubRustGlm5Next` doubles.
2. Genuine end-to-end native parity tests comparing the real compiled
   `sglang.srt.rust_extensions._multimodal.glm5_next` extension directly
   against real HuggingFace `Glm5NextVideoProcessor` /
   `Glm5NextImageProcessor` / `Glm5NextProcessor` (fail-fast under
   `SGLANG_REQUIRE_RUST_MM=1`, never substituting a Python mock).
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torchvision.transforms.v2.functional as tvF
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.image_processing_utils import BatchFeature

from sglang.srt.environ import envs
from sglang.srt.multimodal.media_budget import MediaThreadPool
from sglang.srt.multimodal.media_io import VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import base_processor as base_processor_module
from sglang.srt.multimodal.processors import glm4v as glm4v_module
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)


def _is_require_rust_mm() -> bool:
    return os.environ.get("SGLANG_REQUIRE_RUST_MM", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _try_load_real_rust_mod():
    try:
        try:
            from sglang.srt.rust_extensions.loader import load_rust_extension

            _multimodal = load_rust_extension(
                "sglang.srt.rust_extensions._multimodal", mode="never"
            )
        except Exception:
            from sglang.srt.rust_extensions import _multimodal

        mod = getattr(_multimodal, "glm5_next", None)
    except Exception:
        mod = None
    if mod is None and _is_require_rust_mm():
        pytest.fail(
            "SGLANG_REQUIRE_RUST_MM=1 is set, but sglang.srt.rust_extensions._multimodal.glm5_next is missing",
            pytrace=False,
        )
    return mod


def _ref_smart_resize(
    num_frames, height, width, temporal_factor=2, factor=28, min_tok=16, max_tok=240_000
):
    ppt = temporal_factor * factor**2
    min_px = min_tok * ppt
    max_px = max_tok * ppt

    def align(v):
        return math.ceil(v / factor) * factor

    af = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    ah, aw = align(height), align(width)
    if af * ah * aw < min_px:
        scale = math.sqrt(min_px / (num_frames * height * width))
        ah = align(max(1, math.ceil(height * scale)))
        aw = align(max(1, math.ceil(width * scale)))
    if af * ah * aw > max_px:
        lo, hi = 1, height
        bh, bw = factor, factor
        while lo <= hi:
            ch = (lo + hi) // 2
            cw = max(1, math.floor(width * ch / height))
            cand_h, cand_w = align(ch), align(cw)
            if af * cand_h * cand_w <= max_px:
                bh, bw = cand_h, cand_w
                lo = ch + 1
            else:
                hi = ch - 1
        ah, aw = bh, bw
    return ah, aw


def _ref_video_tensor(
    frames_nhwc: np.ndarray,
    *,
    patch_size=14,
    merge_size=2,
    temporal_patch_size=2,
    patch_expand_factor=1,
    min_image_tokens=16,
    max_image_tokens=240_000,
    resize_mode="pad",
    do_resize=True,
    do_rescale=True,
    rescale_factor=1.0 / 255.0,
    do_normalize=True,
    image_mean=_MEAN,
    image_std=_STD,
):
    n, h, w, _ = frames_nhwc.shape
    factor = patch_size * merge_size * patch_expand_factor
    x = torch.from_numpy(np.ascontiguousarray(frames_nhwc)).permute(0, 3, 1, 2)
    if do_resize:
        ch, cw = _ref_smart_resize(
            n, h, w, temporal_patch_size, factor, min_image_tokens, max_image_tokens
        )
        if resize_mode == "pad":
            ppt = temporal_patch_size * factor**2
            scale = min(ch / h, cw / w)
            if n * h * w >= ppt * min_image_tokens:
                scale = min(1.0, scale)
            rh = max(1, min(ch, math.floor(h * scale)))
            rw = max(1, min(cw, math.floor(w * scale)))
            if (rh, rw) != (h, w):
                x = tvF.resize(
                    x,
                    [rh, rw],
                    interpolation=tvF.InterpolationMode.BICUBIC,
                    antialias=True,
                )
            if (rh, rw) != (ch, cw):
                x = torch.nn.functional.pad(x, (0, cw - rw, 0, ch - rh))
        else:
            x = tvF.resize(
                x, [ch, cw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True
            )
    else:
        ch, cw = h, w
    x = x.to(torch.float32)
    if do_rescale and do_normalize:
        fm = torch.tensor(image_mean, dtype=torch.float32) * (1.0 / rescale_factor)
        fs = torch.tensor(image_std, dtype=torch.float32) * (1.0 / rescale_factor)
        x = tvF.normalize(x, fm, fs, inplace=True)
    elif do_normalize:
        x = tvF.normalize(
            x,
            torch.tensor(image_mean, dtype=torch.float32),
            torch.tensor(image_std, dtype=torch.float32),
            inplace=True,
        )
    elif do_rescale:
        x = x * rescale_factor
    if x.shape[0] % temporal_patch_size != 0:
        repeats = temporal_patch_size - (x.shape[0] % temporal_patch_size)
        x = torch.cat([x, x[-1:].repeat(repeats, 1, 1, 1)], dim=0)
    gt = x.shape[0] // temporal_patch_size
    gh, gw = ch // patch_size, cw // patch_size
    m = merge_size
    patches = x.reshape(
        gt, temporal_patch_size, 3, gh // m, m, patch_size, gw // m, m, patch_size
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(
        gt * gh * gw, 3 * temporal_patch_size * patch_size * patch_size
    )
    return patches, (gt, gh, gw)


class _StubRustGlm5Next:
    """Control-flow stub mirroring `_multimodal.glm5_next` for Python routing tests."""

    def __init__(self):
        self.video_bf16_calls = 0
        self.video_f32_calls = 0

    def smart_resize_py(
        self,
        num_frames,
        height,
        width,
        temporal_factor=2,
        factor=28,
        min_image_tokens=16,
        max_image_tokens=240_000,
        resize_mode="pad",
    ):
        ch, cw = _ref_smart_resize(
            num_frames,
            height,
            width,
            temporal_factor,
            factor,
            min_image_tokens,
            max_image_tokens,
        )
        if resize_mode == "pad":
            ppt = temporal_factor * factor**2
            scale = min(ch / height, cw / width)
            if num_frames * height * width >= ppt * min_image_tokens:
                scale = min(1.0, scale)
            rh = max(1, min(ch, math.floor(height * scale)))
            rw = max(1, min(cw, math.floor(width * scale)))
        else:
            rh, rw = ch, cw
        return (ch, cw, rh, rw)

    def preprocess_video_frames_bf16(self, frames, **kwargs):
        self.video_bf16_calls += 1
        pv, grid = _ref_video_tensor(frames, **kwargs)
        bits = (
            pv.to(torch.bfloat16)
            .contiguous()
            .view(torch.uint16)
            .reshape(-1)
            .numpy()
            .copy()
        )
        return bits, grid

    def preprocess_video_frames_f32(self, frames, **kwargs):
        self.video_f32_calls += 1
        pv, grid = _ref_video_tensor(frames, **kwargs)
        return pv.contiguous().reshape(-1).numpy().copy(), grid


def _build_tokenizer():
    vocab = {
        "<unk>": 0,
        "describe": 1,
        "and": 2,
        "seconds": 3,
        "0.0": 4,
        "1.0": 5,
        "2.0": 6,
        "3.0": 7,
        "secondsand": 8,
        "<|image|>": 99,
        "<|video|>": 100,
        "<|begin_of_video|>": 101,
        "<|end_of_video|>": 102,
        "<|begin_of_image|>": 103,
        "<|end_of_image|>": 104,
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    fast.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|image|>",
                "<|video|>",
                "<|begin_of_video|>",
                "<|end_of_video|>",
                "<|begin_of_image|>",
                "<|end_of_image|>",
            ]
        }
    )
    return fast


class Glm5NextImageProcessor:
    patch_size = 14
    merge_size = 2
    temporal_patch_size = 2
    patch_expand_factor = 1
    min_image_tokens = 16
    max_image_tokens = 8_000
    resize_mode = "pad"
    do_resize = True
    do_rescale = True
    rescale_factor = 1.0 / 255.0
    do_normalize = True
    image_mean = list(_MEAN)
    image_std = list(_STD)
    resample = 3

    def __init__(self, stats=None):
        self._stats = (
            stats if stats is not None else {"image_calls": 0, "video_calls": 0}
        )

    def __call__(self, images, return_tensors="pt", **kwargs):
        self._stats["image_calls"] += 1
        pvs, grids = [], []
        for img in images:
            arr = np.asarray(
                img.convert("RGB") if isinstance(img, Image.Image) else img,
                dtype=np.uint8,
            )
            pv, grid = _ref_video_tensor(
                np.repeat(arr[None, ...], self.temporal_patch_size, axis=0),
                min_image_tokens=self.min_image_tokens,
                max_image_tokens=self.max_image_tokens,
            )
            pvs.append(pv)
            grids.append(torch.tensor(grid, dtype=torch.long))
        return BatchFeature(
            data={
                "pixel_values": torch.cat(pvs, dim=0),
                "image_grid_thw": torch.stack(grids, dim=0),
            },
            tensor_type=None,
        )


class Glm5NextVideoProcessor:
    # Real HF Glm5NextVideoProcessor has no `resize_mode` attribute and always pads.
    patch_size = 14
    merge_size = 2
    temporal_patch_size = 2
    patch_expand_factor = 1
    min_image_tokens = 16
    max_image_tokens = 240_000
    do_resize = True
    do_rescale = True
    rescale_factor = 1.0 / 255.0
    do_normalize = True
    image_mean = list(_MEAN)
    image_std = list(_STD)
    resample = 3

    def __call__(self, videos, return_tensors="pt", **kwargs):
        max_tok = int(kwargs.get("max_image_tokens", self.max_image_tokens))
        expand_factor = int(kwargs.get("patch_expand_factor", self.patch_expand_factor))
        pvs, grids = [], []
        for vid in videos:
            arr = vid.numpy() if isinstance(vid, torch.Tensor) else np.asarray(vid)
            pv, grid = _ref_video_tensor(
                arr,
                patch_expand_factor=expand_factor,
                min_image_tokens=self.min_image_tokens,
                max_image_tokens=max_tok,
            )
            pvs.append(pv)
            grids.append(torch.tensor(grid, dtype=torch.long))
        return BatchFeature(
            data={
                "pixel_values_videos": torch.cat(pvs, dim=0),
                "video_grid_thw": torch.stack(grids, dim=0),
            },
            tensor_type=None,
        )


class _FakeGlm5NextProcessor:
    def __init__(
        self, tokenizer, stats=None, image_processor=None, video_processor=None
    ):
        self.tokenizer = tokenizer
        self._stats = (
            stats if stats is not None else {"image_calls": 0, "video_calls": 0}
        )
        self.image_processor = (
            image_processor
            if image_processor is not None
            else Glm5NextImageProcessor(stats=self._stats)
        )
        self.video_processor = (
            video_processor if video_processor is not None else Glm5NextVideoProcessor()
        )
        self.image_token = "<|image|>"
        self.video_token = "<|video|>"

    def replace_frame_token_id(self, timestamp, num_image_tokens: int) -> str:
        ts_str = f"{float(timestamp):.1f} seconds"
        return f"<|begin_of_image|>{'<|image|>' * num_image_tokens}<|end_of_image|>{ts_str}"

    def __call__(
        self,
        text,
        images=None,
        videos=None,
        video_metadata=None,
        videos_kwargs=None,
        images_kwargs=None,
        do_sample_frames=False,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
        **kwargs,
    ):
        prompt = text[0] if isinstance(text, list) else text
        data = {}
        if images:
            img_out = self.image_processor(
                images=images, return_tensors=return_tensors, **(images_kwargs or {})
            )
            data["pixel_values"] = img_out["pixel_values"]
            data["image_grid_thw"] = img_out["image_grid_thw"]
            merge_len = self.image_processor.merge_size**2
            for row in img_out["image_grid_thw"]:
                num_tok = int(row.prod().item()) // merge_len
                prompt = prompt.replace("<|image|>", "<|image|>" * num_tok, 1)
        if videos:
            self._stats["video_calls"] += 1
            vk = dict(videos_kwargs or {})
            max_tok = int(
                vk.get("max_image_tokens", self.video_processor.max_image_tokens)
            )
            expand_factor = int(
                vk.get("patch_expand_factor", self.video_processor.patch_expand_factor)
            )
            pvs, grids = [], []
            for idx, vid in enumerate(videos):
                arr = vid.numpy() if isinstance(vid, torch.Tensor) else np.asarray(vid)
                pv, grid = _ref_video_tensor(
                    arr,
                    patch_expand_factor=expand_factor,
                    min_image_tokens=self.video_processor.min_image_tokens,
                    max_image_tokens=max_tok,
                )
                pvs.append(pv)
                grids.append(torch.tensor(grid, dtype=torch.long))
                meta = video_metadata[idx]
                fps = float(meta["fps"])
                ts_list = [int(i) / fps for i in meta["frames_indices"]][::2]
                while len(ts_list) < grid[0]:
                    ts_list.append(ts_list[-1] if ts_list else 0.0)
                num_img = (grid[1] * grid[2]) // (self.video_processor.merge_size**2)
                rep = "".join(
                    self.replace_frame_token_id(t, num_img) for t in ts_list[: grid[0]]
                )
                prompt = prompt.replace("<|video|>", rep, 1)
            data["pixel_values_videos"] = torch.cat(pvs, dim=0)
            data["video_grid_thw"] = torch.stack(grids, dim=0)

        ids = self.tokenizer.encode(prompt, add_special_tokens=bool(add_special_tokens))
        ids_t = torch.tensor([ids], dtype=torch.long)
        data["input_ids"] = ids_t
        data["attention_mask"] = torch.ones_like(ids_t)
        return BatchFeature(data=data, tensor_type=None)


class _SyntheticVideoDecoder:
    def __init__(self, source, device="cpu", shape=(6, 90, 150), fps=2.0):
        self.source = source
        self.device = device
        self._shape = shape
        self.avg_fps = fps
        self.closed = False

    def __len__(self):
        return self._shape[0]

    def get_frames_as_tensor(self, indices):
        seed = sum(self.source) % 10000 if isinstance(self.source, bytes) else 7
        rng = np.random.default_rng(seed)
        full = rng.integers(0, 256, size=(*self._shape, 3), dtype=np.uint8)
        idx = [int(i) for i in indices]
        return torch.from_numpy(np.ascontiguousarray(full[idx]))

    def close(self):
        self.closed = True


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


class _TestGlm4vImageProcessor(Glm4vImageProcessor):
    """Lightweight test subclass avoiding HF/model loading without calling `__new__`."""

    def __init__(self):
        pass


def _make_processor(pixel_dtype=torch.bfloat16, processor_device="cpu"):
    tokenizer = _build_tokenizer()
    hf_proc = _FakeGlm5NextProcessor(tokenizer)
    proc = _TestGlm4vImageProcessor()
    proc._processor = hf_proc
    proc._tokenizer = tokenizer
    proc._image_prompt_tokenizer = tokenizer
    proc._tokenizer_auto_adds_specials = False
    proc.image_processor_backend = "auto"
    proc.apply_exif_orientation = False
    proc.hf_config = SimpleNamespace(
        image_token_id=99,
        video_token_id=100,
        image_start_token_id=103,
        image_end_token_id=104,
        video_start_token_id=101,
        video_end_token_id=102,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        rope_parameters={"mrope_section": [8, 12, 12]},
    )
    proc.IMAGE_TOKEN = "<|image|>"
    proc.VIDEO_TOKEN = "<|video|>"
    proc.IM_TOKEN_ID = 99
    proc.VIDEO_TOKEN_ID = 100
    proc.IMAGE_START_TOKEN_ID = 103
    proc.IMAGE_END_TOKEN_ID = 104
    proc.VIDEO_START_TOKEN_ID = 101
    proc.VIDEO_END_TOKEN_ID = 102
    proc.IM_START_TOKEN_ID = 103
    proc.IM_END_TOKEN_ID = 104
    proc.mm_tokens = MultimodalSpecialTokens(
        image_token="<|image|>",
        image_token_id=99,
        video_token="<|video|>",
        video_token_id=99,
    )
    proc.image_config = {}
    proc.video_config = {}
    proc.audio_config = {}
    proc.gpu_image_decode = False
    proc.disable_fast_image_processor = True
    proc.retry_on_cpu_after_gpu_oom = False
    proc.precompute_hash_before_cpu_transfer = False
    proc.mm_processor_executor = None
    proc._pixel_values_dtype = pixel_dtype
    proc.server_args = SimpleNamespace(base_gpu_id=0)
    proc._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    proc.FEATURE_NAMES = ["pixel_values", "pixel_values_videos"]
    proc.ATTR_NAME_TO_MODALITY = {
        "pixel_values": Modality.IMAGE,
        "image_grid_thw": Modality.IMAGE,
        "pixel_values_videos": Modality.VIDEO,
        "video_grid_thw": Modality.VIDEO,
    }
    proc.io_executor = MediaThreadPool(max_workers=2, thread_name_prefix="test-io")
    proc.processor_fingerprint = "sha256:" + "b" * 64
    proc._prepare_mm_items_for_transport = lambda items: items
    proc._processor_call_device = lambda processor, has_videos: processor_device
    proc._move_processor_output_to_cpu = lambda result: result
    proc._temporary_fast_processor_cuda_pool = lambda device: _NullContext()
    return proc, hf_proc


def _png_image(h: int, w: int, seed: int) -> Image.Image:
    arr = np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def test_default_env_off_and_graceful_fallback_when_extension_missing(monkeypatch):
    assert envs.SGLANG_GLM_RUST_MM_POSTPROCESS.default is False
    monkeypatch.setattr(
        base_processor_module,
        "get_mm",
        lambda: SimpleNamespace(mm_preprocessing_device="cpu"),
    )
    with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
        assert glm4v_module._get_rust_glm5_next() is None

    proc, _ = _make_processor()
    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            fp_off = proc.preprocess_fingerprint_payload()
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            fp_on = proc.preprocess_fingerprint_payload()
        assert "rust_glm5_next_postprocess" not in fp_off
        assert fp_on.get("rust_glm5_next_postprocess") is True
        assert {
            k: v for k, v in fp_on.items() if k != "rust_glm5_next_postprocess"
        } == fp_off
    finally:
        proc.io_executor.shutdown(wait=True)

    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", None)
    with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
        assert glm4v_module._get_rust_glm5_next() is None


def test_param_extraction_rejects_non_glm5_next_and_unsupported_knobs():
    vp = Glm5NextVideoProcessor()
    params = glm4v_module._extract_rust_glm5_next_video_params(
        vp, {"max_image_tokens": 120_000}
    )
    assert params is not None
    assert params["max_image_tokens"] == 120_000
    assert params["patch_size"] == 14
    assert params["merge_size"] == 2

    class OtherVideoProcessor:
        max_image_tokens = 240_000

    assert (
        glm4v_module._extract_rust_glm5_next_video_params(OtherVideoProcessor(), {})
        is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(vp, {"resample": 2}) is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(vp, {"resize_mode": "resize"})
        is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(vp, {"do_resize": False})
        is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(
            vp, {"patch_expand_factor": 4}
        )
        is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(
            vp, {"temporal_patch_size": 4}
        )
        is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(vp, {"unknown_hf_knob": True})
        is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(
            vp, {"return_metadata": False}
        )
        is None
    )
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(
            vp, {"image_std": [0.0, 0.2, 0.2]}
        )
        is None
    )
    # Real HF returns uint8 when both rescale and normalize are disabled.
    assert (
        glm4v_module._extract_rust_glm5_next_video_params(
            vp, {"do_rescale": False, "do_normalize": False}
        )
        is None
    )
    # Non-float32 default torch dtype changes HF fused normalize dtype; must decline.
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        assert glm4v_module._extract_rust_glm5_next_video_params(vp, {}) is None
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("pixel_dtype", [torch.bfloat16, None])
def test_video_end_to_end_rust_vs_python_bit_exact(monkeypatch, pixel_dtype):
    real_rust = _try_load_real_rust_mod()
    rust_backend = real_rust if real_rust is not None else _StubRustGlm5Next()

    presize_calls = []
    orig_presize = glm4v_module._pre_resize_frames_for_processor

    def tracked_presize(*args, **kwargs):
        presize_calls.append(True)
        return orig_presize(*args, **kwargs)

    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", rust_backend)
    monkeypatch.setattr(
        glm4v_module, "_pre_resize_frames_for_processor", tracked_presize
    )
    monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)

    video_bytes = b"cold-video-payload-1080p-equiv"
    prompt = "describe <|begin_of_video|> <|video|> <|end_of_video|>"
    req = SimpleNamespace(video_data=[video_bytes], audio_data=None)

    proc_py, hf_py = _make_processor(pixel_dtype=pixel_dtype)
    proc_rs, hf_rs = _make_processor(pixel_dtype=pixel_dtype)
    for p in (proc_py, proc_rs):

        async def _fake_load(prompt=None, **kw):
            return BaseMultiModalProcessorOutput(
                images=[],
                videos=[_SyntheticVideoDecoder(video_bytes)],
                audios=[],
                input_text=prompt,
            )

        p.load_mm_data = _fake_load

    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            out_py = asyncio.run(
                proc_py.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
        py_presize_count = len(presize_calls)
        presize_calls.clear()

        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            out_rs = asyncio.run(
                proc_rs.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
    finally:
        for p in (proc_py, proc_rs):
            p.io_executor.shutdown(wait=True)

    assert py_presize_count == 1
    assert len(presize_calls) == 0
    assert hf_py._stats["video_calls"] == 1
    assert hf_rs._stats["video_calls"] == 0

    assert out_rs.input_ids == out_py.input_ids
    assert torch.equal(out_rs.mrope_positions, out_py.mrope_positions)
    assert out_rs.mrope_position_delta == out_py.mrope_position_delta
    assert len(out_rs.mm_items) == len(out_py.mm_items) == 1
    assert out_rs.mm_items[0].offsets == out_py.mm_items[0].offsets
    assert torch.equal(
        out_rs.mm_items[0].model_specific_data["video_grid_thw"],
        out_py.mm_items[0].model_specific_data["video_grid_thw"],
    )
    assert out_rs.mm_items[0].feature.dtype == out_py.mm_items[0].feature.dtype
    # Flag-ON matches direct HF Glm5NextVideoProcessor padding semantics bit-for-bit.
    raw_frames = (
        _SyntheticVideoDecoder(video_bytes).get_frames_as_tensor(range(6)).numpy()
    )
    direct_hf_f32, _ = _ref_video_tensor(raw_frames)
    expected_feat = (
        direct_hf_f32.to(pixel_dtype) if pixel_dtype is not None else direct_hf_f32
    )
    assert torch.equal(out_rs.mm_items[0].feature, expected_feat)


def test_interpolated_downscale_video_matches_hf_v2_and_preserves_flag_off_v1(
    monkeypatch,
):
    real_rust = _try_load_real_rust_mod()
    rust_backend = real_rust if real_rust is not None else _StubRustGlm5Next()
    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", rust_backend)
    monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)

    video_bytes = b"downscale-bicubic-224x224"
    prompt = "describe <|begin_of_video|> <|video|> <|end_of_video|>"
    req = SimpleNamespace(
        video_data=[
            VideoData(url=video_bytes, preprocess_kwargs={"max_image_tokens": 64})
        ],
        audio_data=None,
    )
    proc_py, _ = _make_processor(pixel_dtype=torch.bfloat16)
    proc_rs, hf_rs = _make_processor(pixel_dtype=torch.bfloat16)
    for p in (proc_py, proc_rs):

        async def _fake_load(prompt=None, **kw):
            return BaseMultiModalProcessorOutput(
                images=[],
                videos=[_SyntheticVideoDecoder(video_bytes, shape=(8, 224, 224))],
                audios=[],
                input_text=prompt,
            )

        p.load_mm_data = _fake_load

    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            out_py = asyncio.run(
                proc_py.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            out_rs = asyncio.run(
                proc_rs.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
    finally:
        for p in (proc_py, proc_rs):
            p.io_executor.shutdown(wait=True)

    assert hf_rs._stats["video_calls"] == 0
    assert out_rs.input_ids == out_py.input_ids
    assert torch.equal(
        out_rs.mm_items[0].model_specific_data["video_grid_thw"],
        out_py.mm_items[0].model_specific_data["video_grid_thw"],
    )

    raw_frames = (
        _SyntheticVideoDecoder(video_bytes, shape=(8, 224, 224))
        .get_frames_as_tensor(range(8))
        .numpy()
    )
    direct_hf_f32, _ = _ref_video_tensor(
        raw_frames, min_image_tokens=16, max_image_tokens=64
    )
    assert torch.equal(out_rs.mm_items[0].feature, direct_hf_f32.to(torch.bfloat16))
    assert not torch.equal(out_py.mm_items[0].feature, direct_hf_f32.to(torch.bfloat16))


def test_non_idempotent_double_smart_resize_falls_back_consistently(monkeypatch):
    """(2, 16, 24, 3) @ min=max=16 declines Rust inside worker and matches Flag-OFF [1,8,8]."""
    stub = _StubRustGlm5Next()
    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", stub)
    monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)

    prompt = "describe <|begin_of_video|> <|video|> <|end_of_video|>"
    req = SimpleNamespace(
        video_data=[
            VideoData(
                url=b"non-idempotent-16x24", preprocess_kwargs={"max_image_tokens": 16}
            )
        ],
        audio_data=None,
    )
    proc_py, hf_py = _make_processor(pixel_dtype=torch.bfloat16)
    proc_rs, hf_rs = _make_processor(pixel_dtype=torch.bfloat16)
    for p in (proc_py, proc_rs):

        async def _fake_load(prompt=None, **kw):
            return BaseMultiModalProcessorOutput(
                images=[],
                videos=[
                    _SyntheticVideoDecoder(b"non-idempotent-16x24", shape=(2, 16, 24))
                ],
                audios=[],
                input_text=prompt,
            )

        p.load_mm_data = _fake_load

    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            out_py = asyncio.run(
                proc_py.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            out_rs = asyncio.run(
                proc_rs.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
    finally:
        for p in (proc_py, proc_rs):
            p.io_executor.shutdown(wait=True)

    assert stub.video_bf16_calls == 0
    assert hf_py._stats["video_calls"] == 1
    assert hf_rs._stats["video_calls"] == 1
    assert out_rs.input_ids == out_py.input_ids
    assert out_rs.mm_items[0].model_specific_data["video_grid_thw"].tolist() == [
        [1, 8, 8]
    ]
    assert torch.equal(
        out_rs.mm_items[0].model_specific_data["video_grid_thw"],
        out_py.mm_items[0].model_specific_data["video_grid_thw"],
    )


def test_patch_expand_factor_override_falls_back_consistently(monkeypatch):
    """Glm5NextVideoProcessor(patch_expand_factor=2) overridden to 1 via video_config must fall back."""
    stub = _StubRustGlm5Next()
    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", stub)
    monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)

    prompt = "describe <|begin_of_video|> <|video|> <|end_of_video|>"
    req = SimpleNamespace(video_data=[b"expand-override-120x120"], audio_data=None)
    proc_py, hf_py = _make_processor(pixel_dtype=torch.bfloat16)
    proc_rs, hf_rs = _make_processor(pixel_dtype=torch.bfloat16)
    proc_py.video_config = {"patch_expand_factor": 1}
    proc_rs.video_config = {"patch_expand_factor": 1}
    hf_py.video_processor.patch_expand_factor = 2
    hf_rs.video_processor.patch_expand_factor = 2
    for p in (proc_py, proc_rs):

        async def _fake_load(prompt=None, **kw):
            return BaseMultiModalProcessorOutput(
                images=[],
                videos=[
                    _SyntheticVideoDecoder(
                        b"expand-override-120x120", shape=(2, 120, 120)
                    )
                ],
                audios=[],
                input_text=prompt,
            )

        p.load_mm_data = _fake_load

    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            out_py = asyncio.run(
                proc_py.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            out_rs = asyncio.run(
                proc_rs.process_mm_data_async(
                    image_data=None, input_text=prompt, request_obj=req
                )
            )
    finally:
        for p in (proc_py, proc_rs):
            p.io_executor.shutdown(wait=True)

    assert stub.video_bf16_calls == 0
    assert hf_py._stats["video_calls"] == 1
    assert hf_rs._stats["video_calls"] == 1
    assert out_rs.input_ids == out_py.input_ids
    assert out_rs.mm_items[0].model_specific_data["video_grid_thw"].tolist() == [
        [1, 12, 12]
    ]
    assert torch.equal(out_rs.mm_items[0].feature, out_py.mm_items[0].feature)


def test_multi_video_runs_rust_and_fallback_presize_inside_worker_executor(
    monkeypatch,
):
    """Multi-video runs Rust & fallback presize inside `io_executor` and never re-enters Rust on event loop."""
    main_tid = threading.get_ident()
    rust_tids: list[int] = []
    presize_tids: list[int] = []

    stub = _StubRustGlm5Next()
    orig_bf16 = stub.preprocess_video_frames_bf16
    fail_second = {"count": 0}

    def tracked_bf16(*args, **kwargs):
        rust_tids.append(threading.get_ident())
        fail_second["count"] += 1
        if fail_second["count"] == 2:
            raise RuntimeError("injected worker fallback")
        return orig_bf16(*args, **kwargs)

    stub.preprocess_video_frames_bf16 = tracked_bf16
    orig_presize = glm4v_module._pre_resize_frames_for_processor

    def tracked_presize(*args, **kwargs):
        presize_tids.append(threading.get_ident())
        return orig_presize(*args, **kwargs)

    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", stub)
    monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)
    monkeypatch.setattr(
        glm4v_module, "_pre_resize_frames_for_processor", tracked_presize
    )

    proc, _ = _make_processor(pixel_dtype=torch.bfloat16)

    async def _fake_load(prompt=None, **kw):
        return BaseMultiModalProcessorOutput(
            images=[],
            videos=[
                _SyntheticVideoDecoder(b"mv-same", shape=(4, 90, 150)),
                _SyntheticVideoDecoder(b"mv-same", shape=(4, 90, 150)),
            ],
            audios=[],
            input_text=prompt,
        )

    proc.load_mm_data = _fake_load
    prompt = "describe <|begin_of_video|> <|video|> <|end_of_video|> and <|begin_of_video|> <|video|> <|end_of_video|>"
    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            out = asyncio.run(
                proc.process_mm_data_async(
                    image_data=None,
                    input_text=prompt,
                    request_obj=SimpleNamespace(
                        video_data=[b"mv-same", b"mv-same"], audio_data=None
                    ),
                )
            )
    finally:
        proc.io_executor.shutdown(wait=True)

    assert len(rust_tids) == 2
    assert all(tid != main_tid for tid in rust_tids)
    assert len(presize_tids) == 1
    assert all(tid != main_tid for tid in presize_tids)
    assert len(out.mm_items) == 2
    # Partial fallback video inside the same request must match the Rust-processed
    # sibling video bit-for-bit (both follow HF Glm5NextVideoProcessor pad semantics).
    assert torch.equal(out.mm_items[0].feature, out.mm_items[1].feature)

    # All-fallback batch must bypass event-loop Rust completely.
    rust_tids.clear()
    presize_tids.clear()
    stub_all_fb = _StubRustGlm5Next()

    def always_fail_bf16(*args, **kwargs):
        rust_tids.append(threading.get_ident())
        raise RuntimeError("injected all-fallback worker error")

    stub_all_fb.preprocess_video_frames_bf16 = always_fail_bf16
    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", stub_all_fb)
    proc_fb, hf_fb = _make_processor(pixel_dtype=torch.bfloat16)

    async def _fake_load_single(prompt=None, **kw):
        return BaseMultiModalProcessorOutput(
            images=[],
            videos=[_SyntheticVideoDecoder(b"mv-all-fb", shape=(4, 90, 150))],
            audios=[],
            input_text=prompt,
        )

    proc_fb.load_mm_data = _fake_load_single
    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            out_fb = asyncio.run(
                proc_fb.process_mm_data_async(
                    image_data=None,
                    input_text="describe <|begin_of_video|> <|video|> <|end_of_video|>",
                    request_obj=SimpleNamespace(
                        video_data=[b"mv-all-fb"], audio_data=None
                    ),
                )
            )
    finally:
        proc_fb.io_executor.shutdown(wait=True)

    assert len(rust_tids) == 1
    assert rust_tids[0] != main_tid
    assert len(presize_tids) == 1
    assert presize_tids[0] != main_tid
    assert hf_fb._stats["video_calls"] == 1
    assert len(out_fb.mm_items) == 1


def test_mixed_image_video_preserves_modality_order_offsets_and_image_processor(
    monkeypatch,
):
    """Mixed image+video delegates images to processor.image_processor and matches HF order/offsets."""
    real_rust = _try_load_real_rust_mod()
    rust_backend = real_rust if real_rust is not None else _StubRustGlm5Next()
    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", rust_backend)
    monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)

    pil_img = _png_image(64, 64, seed=9)
    video_bytes = b"mixed-image-video-90x150"
    prompt = "describe <|begin_of_image|> <|image|> <|end_of_image|> and <|begin_of_video|> <|video|> <|end_of_video|>"
    req = SimpleNamespace(video_data=[video_bytes], audio_data=None)

    proc_py, hf_py = _make_processor(pixel_dtype=torch.bfloat16)
    proc_rs, hf_rs = _make_processor(pixel_dtype=torch.bfloat16)
    for p in (proc_py, proc_rs):

        async def _fake_load(prompt=None, **kw):
            return BaseMultiModalProcessorOutput(
                images=[pil_img],
                videos=[_SyntheticVideoDecoder(video_bytes, shape=(6, 90, 150))],
                audios=[],
                input_text=prompt,
            )

        p.load_mm_data = _fake_load

    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            out_py = asyncio.run(
                proc_py.process_mm_data_async(
                    image_data=[pil_img], input_text=prompt, request_obj=req
                )
            )
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            out_rs = asyncio.run(
                proc_rs.process_mm_data_async(
                    image_data=[pil_img], input_text=prompt, request_obj=req
                )
            )
    finally:
        for p in (proc_py, proc_rs):
            p.io_executor.shutdown(wait=True)

    assert hf_py._stats["image_calls"] == 1
    assert hf_rs._stats["image_calls"] == 1
    assert hf_py._stats["video_calls"] == 1
    assert hf_rs._stats["video_calls"] == 0
    assert out_rs.input_ids == out_py.input_ids
    assert torch.equal(out_rs.mrope_positions, out_py.mrope_positions)
    assert [item.modality for item in out_rs.mm_items] == [
        Modality.IMAGE,
        Modality.VIDEO,
    ]
    assert [item.modality for item in out_py.mm_items] == [
        Modality.IMAGE,
        Modality.VIDEO,
    ]
    for i in range(2):
        assert out_rs.mm_items[i].offsets == out_py.mm_items[i].offsets
    assert torch.equal(out_rs.mm_items[0].feature, out_py.mm_items[0].feature)
    raw_vid = (
        _SyntheticVideoDecoder(video_bytes, shape=(6, 90, 150))
        .get_frames_as_tensor(range(6))
        .numpy()
    )
    direct_hf_vid, _ = _ref_video_tensor(raw_vid)
    assert torch.equal(out_rs.mm_items[1].feature, direct_hf_vid.to(torch.bfloat16))

    # Adjacent <|image|><|image|> before <|video|> must NOT fail span assembly!
    proc_adj, hf_adj = _make_processor(pixel_dtype=torch.bfloat16)
    proc_adj.hf_config.rope_parameters = None
    adj_prompt = "<|image|><|image|><|begin_of_video|><|video|><|end_of_video|>"
    raw_t = _SyntheticVideoDecoder(b"adj-vid", shape=(2, 90, 150)).get_frames_as_tensor(
        range(2)
    )
    adj_meta = {
        "total_num_frames": 2,
        "fps": 2.0,
        "duration": 1.0,
        "frames_indices": [0, 1],
    }
    rs_vid_px, rs_vid_grid = glm4v_module._run_rust_glm5_next_video(
        rust_backend,
        raw_t,
        glm4v_module._extract_rust_glm5_next_video_params(hf_adj.video_processor, {}),
        want_bf16=True,
    )
    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            hf_adj_out = proc_adj._call_processor(
                hf_adj,
                adj_prompt,
                "cpu",
                {
                    "images": [pil_img, pil_img],
                    "videos": [raw_t],
                    "video_metadata": [adj_meta],
                    "do_sample_frames": False,
                },
            )
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            rs_adj_out = proc_adj._call_processor(
                hf_adj,
                adj_prompt,
                "cpu",
                {
                    "images": [pil_img, pil_img],
                    "videos": [
                        glm4v_module._PrecomputedRustVideo(rs_vid_px, rs_vid_grid)
                    ],
                    "video_metadata": [adj_meta],
                    "do_sample_frames": False,
                },
            )
    finally:
        proc_adj.io_executor.shutdown(wait=True)
    assert torch.equal(rs_adj_out["input_ids"], hf_adj_out["input_ids"])
    assert torch.equal(rs_adj_out["pixel_values_videos"], rs_vid_px)


def test_tokenization_boundary_matches_hf_in_full_prompt_context(monkeypatch):
    """Non-special token-boundary `<|video|>and` matches HF Glm5NextProcessor bit-for-bit."""
    stub = _StubRustGlm5Next()
    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", stub)
    proc, hf_proc = _make_processor(pixel_dtype=torch.bfloat16)
    frames = _SyntheticVideoDecoder(
        b"bpe-boundary", shape=(4, 90, 150)
    ).get_frames_as_tensor(range(4))
    meta = {
        "total_num_frames": 4,
        "fps": 2.0,
        "duration": 2.0,
        "frames_indices": [0, 1, 2, 3],
    }
    prompt = "describe <|begin_of_video|> <|video|>and <|end_of_video|>"
    call_kwargs = {
        "videos": [frames],
        "video_metadata": [meta],
        "do_sample_frames": False,
    }
    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            res_py = proc._call_processor(hf_proc, prompt, "cpu", call_kwargs)
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            res_rs = proc._call_processor(hf_proc, prompt, "cpu", call_kwargs)
    finally:
        proc.io_executor.shutdown(wait=True)

    assert torch.equal(res_rs["input_ids"], res_py["input_ids"])
    assert torch.equal(res_rs["attention_mask"], res_py["attention_mask"])


def test_unsupported_top_level_kwargs_and_edge_guards_fall_back_cleanly(monkeypatch):
    stub = _StubRustGlm5Next()
    monkeypatch.setattr(glm4v_module, "_RUST_GLM5_NEXT_MOD", stub)
    proc, hf_proc = _make_processor(pixel_dtype=torch.bfloat16)
    frames = _SyntheticVideoDecoder(
        b"guard-vid", shape=(4, 90, 150)
    ).get_frames_as_tensor(range(4))
    meta = {
        "total_num_frames": 4,
        "fps": 2.0,
        "duration": 2.0,
        "frames_indices": [0, 1, 2, 3],
    }
    try:
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            res = proc._call_processor(
                hf_proc,
                "describe <|begin_of_video|> <|video|> <|end_of_video|>",
                "cpu",
                {
                    "videos": [frames],
                    "video_metadata": [meta],
                    "do_sample_frames": False,
                    "truncation": True,
                },
            )
        assert stub.video_bf16_calls == 0
        assert hf_proc._stats["video_calls"] == 1
        assert res["video_grid_thw"] is not None

        # Duplicate `device` in both kwargs and videos_kwargs must decline Rust (match HF).
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
            dup_res = proc._call_processor_rust_glm5_next_videos(
                hf_proc,
                "describe <|begin_of_video|> <|video|> <|end_of_video|>",
                {
                    "videos": [frames],
                    "video_metadata": [meta],
                    "videos_kwargs": {"device": "cpu"},
                    "device": "cpu",
                    "do_sample_frames": False,
                },
            )
        assert dup_res is None

        # Explicit None overrides in video_config/videos_kwargs disable HF
        # defaults via setdefault() and must decline Rust.
        for none_kw in ({"do_normalize": None}, {"do_rescale": None}):
            assert (
                glm4v_module._extract_rust_glm5_next_video_params(
                    hf_proc.video_processor, none_kw
                )
                is None
            )

        # Tokenizer init_kwargs overrides that alter HF merge defaults (including
        # explicit None, text_pair, do_center_crop, and video/image preprocessing
        # overrides pulled by HF _merge_kwargs) must decline Rust at both worker
        # dispatch and assembly.
        orig_init_kwargs = dict(getattr(hf_proc.tokenizer, "init_kwargs", {}))
        try:
            for extra_kw in (
                {"truncation": True},
                {"padding": True},
                {"pad_to_multiple_of": 16},
                {"do_rescale": False},
                {"do_rescale": None},
                {"do_normalize": None},
                {"text_pair": ["and"]},
                {"do_center_crop": True},
                {"min_image_tokens": 128},
                {"image_mean": [0.0, 0.0, 0.0]},
                {"rescale_factor": 1.0},
            ):
                hf_proc.tokenizer.init_kwargs = {**orig_init_kwargs, **extra_kw}
                assert glm4v_module._has_unsupported_rust_processor_defaults(hf_proc)
                with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
                    assert (
                        proc._call_processor_rust_glm5_next_videos(
                            hf_proc,
                            "describe <|begin_of_video|> <|video|> <|end_of_video|>",
                            {
                                "videos": [frames],
                                "video_metadata": [meta],
                                "do_sample_frames": False,
                            },
                        )
                        is None
                    )
            # Worker dispatch must also decline when tokenizer.init_kwargs sets
            # video preprocessing overrides (e.g. min_image_tokens/image_mean/rescale_factor).
            for extra_kw in (
                {"min_image_tokens": 128},
                {"image_mean": [0.0, 0.0, 0.0]},
                {"rescale_factor": 1.0},
            ):
                proc_tk, hf_tk = _make_processor(pixel_dtype=torch.bfloat16)
                hf_tk.tokenizer.init_kwargs = {
                    **dict(getattr(hf_tk.tokenizer, "init_kwargs", {})),
                    **extra_kw,
                }

                async def _fake_load_tk(prompt=None, **kw):
                    return BaseMultiModalProcessorOutput(
                        images=[],
                        videos=[_SyntheticVideoDecoder(b"tk-cfg", shape=(6, 112, 168))],
                        audios=[],
                        input_text=prompt,
                    )

                proc_tk.load_mm_data = _fake_load_tk
                monkeypatch.setattr(
                    glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder
                )
                try:
                    with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
                        asyncio.run(
                            proc_tk.process_mm_data_async(
                                image_data=None,
                                input_text="describe <|begin_of_video|> <|video|> <|end_of_video|>",
                                request_obj=SimpleNamespace(
                                    video_data=[b"tk-cfg"], audio_data=None
                                ),
                            )
                        )
                finally:
                    proc_tk.io_executor.shutdown(wait=True)
                assert stub.video_bf16_calls == 0
                assert hf_tk._stats["video_calls"] == 1
        finally:
            hf_proc.tokenizer.init_kwargs = orig_init_kwargs

        # video_config={"device": "cpu"} must decline worker Rust precomputation.
        proc_dev, hf_dev = _make_processor(pixel_dtype=torch.bfloat16)
        proc_dev.video_config = {"device": "cpu"}

        async def _fake_load_dev(prompt=None, **kw):
            return BaseMultiModalProcessorOutput(
                images=[],
                videos=[_SyntheticVideoDecoder(b"dev-cfg", shape=(4, 90, 150))],
                audios=[],
                input_text=prompt,
            )

        proc_dev.load_mm_data = _fake_load_dev
        monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)
        try:
            with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
                asyncio.run(
                    proc_dev.process_mm_data_async(
                        image_data=None,
                        input_text="describe <|begin_of_video|> <|video|> <|end_of_video|>",
                        request_obj=SimpleNamespace(
                            video_data=[b"dev-cfg"], audio_data=None
                        ),
                    )
                )
        finally:
            proc_dev.io_executor.shutdown(wait=True)
        assert stub.video_bf16_calls == 0
        assert hf_dev._stats["video_calls"] == 1

        # Flag-OFF direct `_call_processor` with 4D ndarray must NOT raise numpy truth-value error.
        seen_raw_arr = []

        def _fake_super_call(
            self, processor, input_text, processor_device, call_kwargs
        ):
            seen_raw_arr.append(call_kwargs["videos"])
            return {"ok": True}

        monkeypatch.setattr(
            glm4v_module.SGLangBaseProcessor, "_call_processor", _fake_super_call
        )
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            arr_res = proc._call_processor(
                hf_proc,
                "describe <|video|>",
                "cpu",
                {"videos": frames.numpy(), "do_sample_frames": False},
            )
        assert arr_res == {"ok": True}
        assert len(seen_raw_arr) == 1

        grid = torch.tensor([[1, 8, 12]], dtype=torch.long)
        for bad_fps in (0.0, -2.0, float("nan"), float("inf")):
            assert (
                glm4v_module._build_glm5_next_video_compact_spec(
                    hf_proc,
                    grid,
                    {"fps": bad_fps, "frames_indices": [0, 1]},
                    merge_size=2,
                )
                is None
            )

        meta_obj = SimpleNamespace(fps=None, frames_indices=[0, 1])
        spec = glm4v_module._build_glm5_next_video_compact_spec(
            hf_proc, grid, meta_obj, merge_size=2
        )
        assert spec is not None
        assert meta_obj.fps is None

        assert (
            glm4v_module._as_contiguous_nhwc_u8(np.zeros((2, 3, 56, 3), dtype=np.uint8))
            is None
        )
        assert (
            glm4v_module._as_contiguous_nhwc_u8(np.zeros((2, 1, 56, 3), dtype=np.uint8))
            is None
        )

        # Flag-OFF plain-dict ret must preserve base getattr(ret, ...) -> None without raising.
        async def _fake_load_no_text(**kw):
            return SimpleNamespace(images=None, videos=[])

        async def _fake_combine(base_output, mm_tokens, **combine_kwargs):
            return (
                [],
                torch.tensor([1, 2, 3], dtype=torch.long),
                {
                    "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),
                    "video_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),
                    "attention_mask": torch.ones((1, 3), dtype=torch.long),
                },
            )

        seen_grids = {}

        def _fake_mrope(
            *, input_ids, hf_config, image_grid_thw, video_grid_thw, attention_mask
        ):
            seen_grids["image_grid_thw"] = image_grid_thw
            seen_grids["video_grid_thw"] = video_grid_thw
            seen_grids["attention_mask"] = attention_mask
            return torch.zeros(
                (3, 1, input_ids.shape[1]), dtype=torch.long
            ), torch.zeros((1, 1), dtype=torch.long)

        proc.load_mm_data = _fake_load_no_text
        proc.process_and_combine_mm_data_async = _fake_combine
        monkeypatch.setattr(
            glm4v_module.MRotaryEmbedding, "get_rope_index_glm4v", _fake_mrope
        )
        with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
            out = asyncio.run(
                proc.process_mm_data_async(
                    image_data=None,
                    input_text="describe",
                    request_obj=SimpleNamespace(video_data=None, audio_data=None),
                )
            )
        assert out.input_ids == [1, 2, 3]
        assert seen_grids == {
            "image_grid_thw": None,
            "video_grid_thw": None,
            "attention_mask": None,
        }
    finally:
        proc.io_executor.shutdown(wait=True)


def test_native_rust_vs_real_hf_glm5_next_end_to_end_bit_exact(monkeypatch):
    """Genuine native parity: real `_multimodal.glm5_next` vs real HF `Glm5Next*` processors."""
    monkeypatch.setattr(
        base_processor_module,
        "get_mm",
        lambda: SimpleNamespace(mm_preprocessing_device="cpu"),
    )
    real_rust = _try_load_real_rust_mod()
    if real_rust is None:
        pytest.skip("Compiled _multimodal.glm5_next extension not present")
    try:
        from transformers.models.glm5_next.image_processing_glm5_next import (
            Glm5NextImageProcessor as RealHfImageProcessor,
        )
        from transformers.models.glm5_next.processing_glm5_next import (
            Glm5NextProcessor as RealHfProcessor,
        )
        from transformers.models.glm5_next.video_processing_glm5_next import (
            Glm5NextVideoProcessor as RealHfVideoProcessor,
        )
    except ImportError as exc:
        if _is_require_rust_mm():
            pytest.fail(
                f"SGLANG_REQUIRE_RUST_MM=1 requires transformers Glm5Next processors: {exc}"
            )
        pytest.skip("transformers Glm5Next processors not installed")

    rng = np.random.default_rng(2026)
    hf_vp = RealHfVideoProcessor()
    for shape, max_tok in (
        ((6, 90, 150, 3), 240_000),
        ((8, 224, 224, 3), 64),
        ((5, 90, 150, 3), 240_000),
    ):
        frames = rng.integers(0, 256, size=shape, dtype=np.uint8)
        hf_out = hf_vp(
            videos=[frames],
            do_sample_frames=False,
            max_image_tokens=max_tok,
            return_tensors="pt",
        )
        hf_f32 = hf_out["pixel_values_videos"]
        hf_grid = tuple(int(x) for x in hf_out["video_grid_thw"][0].tolist())

        rs_params = glm4v_module._extract_rust_glm5_next_video_params(
            hf_vp, {"max_image_tokens": max_tok}
        )
        assert rs_params is not None
        rs_bf16, rs_grid_t = glm4v_module._run_rust_glm5_next_video(
            real_rust, frames, rs_params, want_bf16=True
        )
        rs_f32, _ = glm4v_module._run_rust_glm5_next_video(
            real_rust, frames, rs_params, want_bf16=False
        )
        assert tuple(int(x) for x in rs_grid_t[0].tolist()) == hf_grid
        assert torch.equal(rs_f32, hf_f32)
        assert torch.equal(rs_bf16, hf_f32.to(torch.bfloat16))

    specials = [
        "<|image|>",
        "<|video|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
    ]
    vocab = {
        "<unk>": 0,
        "describe": 1,
        "and": 2,
        "seconds": 3,
        "s": 4,
        ".": 5,
        ":": 6,
        "-": 7,
        "/": 8,
        ",": 9,
        **{str(d): 10 + d for d in range(10)},
        **{tok_s: 20 + i for i, tok_s in enumerate(specials)},
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.WhitespaceSplit(),
            pre_tokenizers.Punctuation(behavior="isolated"),
            pre_tokenizers.Digits(individual_digits=True),
        ]
    )
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", pad_token="<unk>"
    )
    fast_tok.add_special_tokens({"additional_special_tokens": specials})
    fast_tok.image_token = "<|image|>"
    fast_tok.video_token = "<|video|>"

    hf_ip = RealHfImageProcessor()
    real_hf_proc = RealHfProcessor(
        image_processor=hf_ip,
        video_processor=hf_vp,
        tokenizer=fast_tok,
    )
    frames_dec = rng.integers(0, 256, size=(6, 90, 150, 3), dtype=np.uint8)
    prompt_dec = "describe <|begin_of_video|> <|video|> <|end_of_video|> and"

    for meta_dec in (
        {
            "total_num_frames": 6,
            "fps": 3.0,
            "duration": 2.0,
            "video_backend": "sglang",
            "frames_indices": [0, 1, 2, 3, 4, 5],
        },
        {
            "total_num_frames": 8,
            "fps": 2.0,
            "duration": 4.0,
            "video_backend": "sglang",
            "frames_indices": [0, 1, 3, 4, 6, 7],
        },
    ):
        hf_full = real_hf_proc(
            text=[prompt_dec],
            videos=[frames_dec],
            video_metadata=[meta_dec],
            do_sample_frames=False,
            return_tensors="pt",
        )
        proc_real, _ = _make_processor(pixel_dtype=torch.bfloat16)
        proc_real._processor = real_hf_proc
        proc_real._tokenizer = fast_tok
        proc_real._image_prompt_tokenizer = fast_tok
        proc_real.IM_TOKEN_ID = int(fast_tok.convert_tokens_to_ids("<|image|>"))
        proc_real.VIDEO_TOKEN_ID = int(fast_tok.convert_tokens_to_ids("<|video|>"))
        proc_real.VIDEO_START_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|begin_of_video|>")
        )
        proc_real.VIDEO_END_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|end_of_video|>")
        )
        proc_real.IM_START_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|begin_of_image|>")
        )
        proc_real.IM_END_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|end_of_image|>")
        )
        try:
            with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
                rs_full = proc_real._call_processor_rust_glm5_next_videos(
                    real_hf_proc,
                    prompt_dec,
                    {
                        "videos": [frames_dec],
                        "video_metadata": [meta_dec],
                        "do_sample_frames": False,
                    },
                    processor_device="cpu",
                )
                fp_on = proc_real.preprocess_fingerprint_payload()
            with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(False):
                fp_off = proc_real.preprocess_fingerprint_payload()
        finally:
            proc_real.io_executor.shutdown(wait=True)

        assert rs_full is not None
        assert torch.equal(rs_full["input_ids"], hf_full["input_ids"])
        assert torch.equal(rs_full["attention_mask"], hf_full["attention_mask"])
        assert torch.equal(rs_full["video_grid_thw"], hf_full["video_grid_thw"])
        assert torch.equal(
            rs_full["pixel_values_videos"],
            hf_full["pixel_values_videos"].to(torch.bfloat16),
        )
        assert "rust_glm5_next_postprocess" not in fp_off
        assert fp_on.get("rust_glm5_next_postprocess") is True
        assert {
            k: v for k, v in fp_on.items() if k != "rust_glm5_next_postprocess"
        } == fp_off

    # Live-HF regression: an @lru_cache-warmed Glm5NextVideoProcessor whose fused
    # mean/std tensors were created under torch.bfloat16 must decline Rust even
    # after the default dtype is restored to torch.float32.
    warmed_vp = RealHfVideoProcessor()
    prev_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        warmed_vp(
            videos=[rng.integers(0, 256, size=(2, 28, 28, 3), dtype=np.uint8)],
            do_sample_frames=False,
            return_tensors="pt",
        )
    finally:
        torch.set_default_dtype(prev_default_dtype)
    assert glm4v_module._extract_rust_glm5_next_video_params(warmed_vp, {}) is None

    # Live-HF video_processor instance attribute regressions: explicit None on
    # required attributes, do_center_crop=True, non-NHWC input_data_format, and
    # int rescale_factor with do_normalize=False must decline Rust.
    for bad_vp_cfg in (
        {"do_normalize": None},
        {"do_rescale": None},
        {"do_center_crop": True},
        {"input_data_format": "channels_first"},
        {"do_normalize": False, "rescale_factor": 2},
        {"size": None},
        {"resample": None},
        {"patch_size": None},
    ):
        bad_vp = RealHfVideoProcessor.from_dict(bad_vp_cfg)
        assert glm4v_module._extract_rust_glm5_next_video_params(bad_vp, {}) is None

    # Scalar image_mean / image_std warmed under torch.bfloat16 must also decline
    # Rust after restoring torch.float32 (cache key preserves scalar form).
    for scalar_cfg in ({"image_mean": 0.47}, {"image_std": 0.27}):
        warmed_scalar_vp = RealHfVideoProcessor.from_dict(scalar_cfg)
        prev_default_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            warmed_scalar_vp(
                videos=[rng.integers(0, 256, size=(2, 28, 28, 3), dtype=np.uint8)],
                do_sample_frames=False,
                return_tensors="pt",
            )
        finally:
            torch.set_default_dtype(prev_default_dtype)
        assert (
            glm4v_module._extract_rust_glm5_next_video_params(warmed_scalar_vp, {})
            is None
        )

    # Live-HF _merge_kwargs regression: real Glm5NextProcessor exposes
    # `valid_processor_kwargs` and must decline Rust when tokenizer.init_kwargs
    # alters any merged bucket (e.g. return_length=True, return_attention_mask=False,
    # do_normalize=None, do_rescale=None, text_pair, do_center_crop, min_image_tokens),
    # while benign padding_side="left" (with padding omitted or False) stays eligible.
    assert getattr(real_hf_proc, "valid_processor_kwargs", None) is not None
    orig_real_init_kwargs = dict(fast_tok.init_kwargs)
    try:
        for benign_init_kw in (
            {"padding_side": "left"},
            {"padding": False, "padding_side": "left"},
        ):
            fast_tok.init_kwargs = {**orig_real_init_kwargs, **benign_init_kw}
            assert not glm4v_module._has_unsupported_rust_processor_defaults(
                real_hf_proc
            )
        for bad_init_kw in (
            {"return_length": True},
            {"return_attention_mask": False},
            {"padding": True},
            {"do_normalize": None},
            {"do_rescale": None},
            {"text_pair": ["and"]},
            {"do_center_crop": True},
            {"min_image_tokens": 128},
            {"image_mean": [0.0, 0.0, 0.0]},
            {"rescale_factor": 1.0},
        ):
            fast_tok.init_kwargs = {**orig_real_init_kwargs, **bad_init_kw}
            assert glm4v_module._has_unsupported_rust_processor_defaults(real_hf_proc)
    finally:
        fast_tok.init_kwargs = orig_real_init_kwargs

    # Real-HF worker-path partial fallback across pad-only, bicubic downscale,
    # and bicubic upscale: 2 identical videos where video 1 runs Rust and
    # video 2 falls back to worker presize + real HF Glm5NextVideoProcessor
    # must produce 0 differing bf16 elements across both videos and direct real HF.
    orig_run_rust = glm4v_module._run_rust_glm5_next_video
    monkeypatch.setattr(glm4v_module, "VideoDecoderWrapper", _SyntheticVideoDecoder)
    pf_prompt = "describe <|begin_of_video|> <|video|> <|end_of_video|> and <|begin_of_video|> <|video|> <|end_of_video|>"
    for pf_idx, (pf_shape, pf_total_max_tokens) in enumerate(
        (
            ((6, 90, 150), None),
            ((8, 224, 224), 128),
            ((2, 28, 28), None),
        )
    ):
        fail_second = {"count": 0}

        def _flaky_rust(*args, _counter=fail_second, **kwargs):
            _counter["count"] += 1
            if _counter["count"] == 2:
                return None
            return orig_run_rust(*args, **kwargs)

        monkeypatch.setattr(glm4v_module, "_run_rust_glm5_next_video", _flaky_rust)
        proc_pf, _ = _make_processor(pixel_dtype=torch.bfloat16)
        proc_pf._processor = real_hf_proc
        proc_pf._tokenizer = fast_tok
        proc_pf._image_prompt_tokenizer = fast_tok
        proc_pf.IM_TOKEN_ID = int(fast_tok.convert_tokens_to_ids("<|image|>"))
        proc_pf.VIDEO_TOKEN_ID = int(fast_tok.convert_tokens_to_ids("<|video|>"))
        proc_pf.VIDEO_START_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|begin_of_video|>")
        )
        proc_pf.VIDEO_END_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|end_of_video|>")
        )
        proc_pf.IM_START_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|begin_of_image|>")
        )
        proc_pf.IM_END_TOKEN_ID = int(
            fast_tok.convert_tokens_to_ids("<|end_of_image|>")
        )
        proc_pf.mm_tokens = MultimodalSpecialTokens(
            image_token="<|image|>",
            image_token_id=proc_pf.IM_TOKEN_ID,
            video_token="<|video|>",
            video_token_id=proc_pf.IM_TOKEN_ID,
        )
        proc_pf.hf_config = SimpleNamespace(
            image_token_id=proc_pf.IM_TOKEN_ID,
            video_token_id=proc_pf.VIDEO_TOKEN_ID,
            image_start_token_id=proc_pf.IM_START_TOKEN_ID,
            image_end_token_id=proc_pf.IM_END_TOKEN_ID,
            video_start_token_id=proc_pf.VIDEO_START_TOKEN_ID,
            video_end_token_id=proc_pf.VIDEO_END_TOKEN_ID,
            vision_config=SimpleNamespace(spatial_merge_size=2),
            rope_parameters=None,
        )
        if pf_total_max_tokens is not None:
            proc_pf.video_config = {"max_image_tokens": pf_total_max_tokens}

        clip_key = f"same-clip-{pf_idx}".encode()

        async def _fake_load_pf(prompt=None, _key=clip_key, _shape=pf_shape, **kw):
            return BaseMultiModalProcessorOutput(
                images=[],
                videos=[
                    _SyntheticVideoDecoder(_key, shape=_shape),
                    _SyntheticVideoDecoder(_key, shape=_shape),
                ],
                audios=[],
                input_text=prompt,
            )

        proc_pf.load_mm_data = _fake_load_pf
        try:
            with envs.SGLANG_GLM_RUST_MM_POSTPROCESS.override(True):
                out_pf = asyncio.run(
                    proc_pf.process_mm_data_async(
                        image_data=None,
                        input_text=pf_prompt,
                        request_obj=SimpleNamespace(
                            video_data=[clip_key, clip_key], audio_data=None
                        ),
                    )
                )
        finally:
            proc_pf.io_executor.shutdown(wait=True)

        assert len(out_pf.mm_items) == 2
        assert torch.equal(out_pf.mm_items[0].feature, out_pf.mm_items[1].feature)
        raw_same = (
            _SyntheticVideoDecoder(clip_key, shape=pf_shape)
            .get_frames_as_tensor(range(pf_shape[0]))
            .numpy()
        )
        per_video_max = (
            pf_total_max_tokens // 2
            if pf_total_max_tokens is not None
            else int(hf_vp.max_image_tokens) // 2
        )
        direct_real_hf = hf_vp(
            videos=[raw_same],
            do_sample_frames=False,
            max_image_tokens=per_video_max,
            return_tensors="pt",
        )
        assert torch.equal(
            out_pf.mm_items[0].feature,
            direct_real_hf["pixel_values_videos"].to(torch.bfloat16),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
