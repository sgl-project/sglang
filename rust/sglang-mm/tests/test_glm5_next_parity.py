"""Bit-exact parity & edge-case tests for `sglang.srt.rust_extensions._multimodal.glm5_next`.

Compares the Rust PyO3/Rayon implementation against:
1. Exact torchvision reference matching HuggingFace
   `Glm5NextVideoProcessor` and `Glm5NextImageProcessor`.
2. The real HuggingFace `Glm5NextVideoProcessor` / `Glm5NextImageProcessor`
   classes whenever installed in the environment.
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import pytest
import torch
import torchvision.transforms.v2.functional as tvF

_REQUIRE_RUST_MM = os.environ.get("SGLANG_REQUIRE_RUST_MM", "").strip().lower() in {
    "1",
    "true",
    "yes",
}

try:
    from sglang.srt.rust_extensions._multimodal import common as _rs_common
    from sglang.srt.rust_extensions._multimodal import glm5_next as _rs_glm5
except ImportError:
    if _REQUIRE_RUST_MM:
        _rs_common = None
        _rs_glm5 = None
    else:
        try:
            from _multimodal import common as _rs_common
            from _multimodal import glm5_next as _rs_glm5
        except ImportError:
            _rs_common = None
            _rs_glm5 = None

try:
    from transformers.models.glm5_next.image_processing_glm5_next import (
        Glm5NextImageProcessor as HfGlm5NextImageProcessor,
    )
    from transformers.models.glm5_next.video_processing_glm5_next import (
        Glm5NextVideoProcessor as HfGlm5NextVideoProcessor,
    )
except ImportError:
    HfGlm5NextImageProcessor = None
    HfGlm5NextVideoProcessor = None

DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)
DEFAULT_RESCALE = 1.0 / 255.0

if _REQUIRE_RUST_MM and _rs_glm5 is None:
    pytest.fail(
        "SGLANG_REQUIRE_RUST_MM=1 is set, but sglang.srt.rust_extensions._multimodal.glm5_next is not compiled/importable",
        pytrace=False,
    )
if _REQUIRE_RUST_MM and (
    HfGlm5NextVideoProcessor is None or HfGlm5NextImageProcessor is None
):
    pytest.fail(
        "SGLANG_REQUIRE_RUST_MM=1 is set, but transformers Glm5NextVideoProcessor/Glm5NextImageProcessor are not installed",
        pytrace=False,
    )

pytestmark = pytest.mark.skipif(
    _rs_glm5 is None,
    reason="sglang.srt.rust_extensions._multimodal.glm5_next is not compiled in this environment",
)


# ---------------------------------------------------------------------------
# Pure PyTorch / torchvision reference matching HF Glm5Next processors verbatim
# ---------------------------------------------------------------------------


def ref_smart_resize(
    num_frames: int,
    height: int,
    width: int,
    temporal_factor: int = 2,
    factor: int = 28,
    min_image_tokens: int = 16,
    max_image_tokens: int = 240_000,
) -> tuple[int, int]:
    pixels_per_token = temporal_factor * factor**2
    min_pixels = min_image_tokens * pixels_per_token
    max_pixels = max_image_tokens * pixels_per_token

    def align(val: int) -> int:
        return math.ceil(val / factor) * factor

    def fit_within_budget(aligned_frames: int) -> tuple[int, int]:
        minimum_pixels = aligned_frames * factor**2
        if max_pixels < minimum_pixels:
            raise ValueError("max_pixels too small")
        low, high = 1, height
        best_h, best_w = factor, factor
        while low <= high:
            ch = (low + high) // 2
            cw = max(1, math.floor(width * ch / height))
            cand_h, cand_w = align(ch), align(cw)
            if aligned_frames * cand_h * cand_w <= max_pixels:
                best_h, best_w = cand_h, cand_w
                low = ch + 1
            else:
                high = ch - 1
        return best_h, best_w

    aligned_frames = max(
        temporal_factor, round(num_frames / temporal_factor) * temporal_factor
    )
    aligned_h, aligned_w = align(height), align(width)
    budget = aligned_frames * aligned_h * aligned_w
    if budget < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        aligned_h = align(max(1, math.ceil(height * scale)))
        aligned_w = align(max(1, math.ceil(width * scale)))
        budget = aligned_frames * aligned_h * aligned_w
    if budget > max_pixels:
        aligned_h, aligned_w = fit_within_budget(aligned_frames)
    return aligned_h, aligned_w


def ref_content_dims(
    num_frames: int,
    height: int,
    width: int,
    canvas_h: int,
    canvas_w: int,
    temporal_factor: int = 2,
    factor: int = 28,
    min_image_tokens: int = 16,
    resize_mode: str = "pad",
) -> tuple[int, int]:
    if resize_mode == "resize":
        return canvas_h, canvas_w
    pixels_per_token = temporal_factor * factor**2
    scale = min(canvas_h / height, canvas_w / width)
    if num_frames * height * width >= pixels_per_token * min_image_tokens:
        scale = min(1.0, scale)
    content_h = max(1, min(canvas_h, math.floor(height * scale)))
    content_w = max(1, min(canvas_w, math.floor(width * scale)))
    return content_h, content_w


def ref_rescale_and_normalize(
    x: torch.Tensor,
    *,
    do_rescale: bool = True,
    rescale_factor: float = DEFAULT_RESCALE,
    do_normalize: bool = True,
    image_mean: tuple[float, float, float] = DEFAULT_MEAN,
    image_std: tuple[float, float, float] = DEFAULT_STD,
) -> torch.Tensor:
    if do_rescale and do_normalize:
        fused_mean = torch.tensor(image_mean, dtype=torch.float32) * (
            1.0 / rescale_factor
        )
        fused_std = torch.tensor(image_std, dtype=torch.float32) * (
            1.0 / rescale_factor
        )
        return tvF.normalize(x.to(torch.float32), fused_mean, fused_std, inplace=True)
    if do_normalize:
        return tvF.normalize(
            x.to(torch.float32),
            torch.tensor(image_mean, dtype=torch.float32),
            torch.tensor(image_std, dtype=torch.float32),
            inplace=True,
        )
    if do_rescale:
        return x.to(torch.float32) * rescale_factor
    return x.to(torch.float32)


def ref_preprocess_video(
    frames_nhwc: np.ndarray,
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    patch_expand_factor: int = 1,
    min_image_tokens: int = 16,
    max_image_tokens: int = 240_000,
    resize_mode: str = "pad",
    do_resize: bool = True,
    do_rescale: bool = True,
    rescale_factor: float = DEFAULT_RESCALE,
    do_normalize: bool = True,
    image_mean: tuple[float, float, float] = DEFAULT_MEAN,
    image_std: tuple[float, float, float] = DEFAULT_STD,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    n, h, w, c = frames_nhwc.shape
    assert c == 3
    vids = torch.from_numpy(frames_nhwc).permute(0, 3, 1, 2).contiguous()  # NCHW
    if do_resize:
        factor = patch_size * merge_size * patch_expand_factor
        ch, cw = ref_smart_resize(
            n, h, w, temporal_patch_size, factor, min_image_tokens, max_image_tokens
        )
        rh, rw = ref_content_dims(
            n, h, w, ch, cw, temporal_patch_size, factor, min_image_tokens, resize_mode
        )
        if (rh, rw) != (h, w):
            vids = tvF.resize(
                vids,
                [rh, rw],
                interpolation=tvF.InterpolationMode.BICUBIC,
                antialias=True,
            )
        if (rh, rw) != (ch, cw):
            vids = tvF.pad(vids, [0, 0, cw - rw, ch - rh], fill=0)
    else:
        ch, cw = h, w

    vids = ref_rescale_and_normalize(
        vids,
        do_rescale=do_rescale,
        rescale_factor=rescale_factor,
        do_normalize=do_normalize,
        image_mean=image_mean,
        image_std=image_std,
    )
    if pad := (-n) % temporal_patch_size:
        vids = torch.cat([vids, vids[-1:].expand(pad, -1, -1, -1)], dim=0)
        n += pad
    gt = n // temporal_patch_size
    gh, gw = ch // patch_size, cw // patch_size
    patches = (
        vids.view(
            gt,
            temporal_patch_size,
            3,
            gh // merge_size,
            merge_size,
            patch_size,
            gw // merge_size,
            merge_size,
            patch_size,
        )
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(gt * gh * gw, 3 * temporal_patch_size * patch_size * patch_size)
    )
    return patches, (gt, gh, gw)


def ref_preprocess_images(
    images_hwc: list[np.ndarray],
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    patch_expand_factor: int = 1,
    min_image_tokens: int = 16,
    max_image_tokens: int = 8_000,
    resize_mode: str = "pad",
    do_resize: bool = True,
    do_rescale: bool = True,
    rescale_factor: float = DEFAULT_RESCALE,
    do_normalize: bool = True,
    image_mean: tuple[float, float, float] = DEFAULT_MEAN,
    image_std: tuple[float, float, float] = DEFAULT_STD,
) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    all_pv = []
    all_grids = []
    for arr in images_hwc:
        repeated = np.repeat(arr[None, ...], temporal_patch_size, axis=0)
        pv, grid = ref_preprocess_video(
            repeated,
            patch_size=patch_size,
            merge_size=merge_size,
            temporal_patch_size=temporal_patch_size,
            patch_expand_factor=patch_expand_factor,
            min_image_tokens=min_image_tokens,
            max_image_tokens=max_image_tokens,
            resize_mode=resize_mode,
            do_resize=do_resize,
            do_rescale=do_rescale,
            rescale_factor=rescale_factor,
            do_normalize=do_normalize,
            image_mean=image_mean,
            image_std=image_std,
        )
        all_pv.append(pv)
        all_grids.append(grid)
    return torch.cat(all_pv, dim=0), all_grids


def _make_textured_frames(n: int, h: int, w: int, seed: int) -> np.ndarray:
    """High-frequency gradients + edges + noise (catches any rounding drift)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Geometry parity
# ---------------------------------------------------------------------------

GEOMETRY_CASES = [
    # (num_frames, h, w, min_tok, max_tok, resize_mode)
    (2, 1080, 1920, 16, 8_000, "pad"),
    (2, 2160, 3840, 16, 8_000, "pad"),
    (2, 10, 10, 16, 8_000, "pad"),
    (2, 37, 53, 16, 8_000, "pad"),
    (1, 720, 1280, 16, 240_000, "pad"),
    (3, 1080, 1920, 16, 240_000, "pad"),
    (30, 1080, 1920, 16, 240_000, "pad"),  # 15s 1080p
    (120, 1080, 1920, 16, 240_000, "pad"),  # 60s 1080p
    (120, 1080, 1920, 16, 120_000, "pad"),  # 2x60s split=True downscale
    (120, 2160, 3840, 16, 240_000, "pad"),  # 60s 4K downscale
    (240, 1080, 1920, 16, 240_000, "pad"),  # 120s 1080p downscale
    (120, 1080, 1920, 16, 120_000, "resize"),
    (6, 90, 150, 16, 64, "pad"),
]


@pytest.mark.parametrize("n,h,w,min_tok,max_tok,mode", GEOMETRY_CASES)
def test_smart_resize_exact(n, h, w, min_tok, max_tok, mode):
    rs_ch, rs_cw, rs_rh, rs_rw = _rs_glm5.smart_resize_py(
        n,
        h,
        w,
        temporal_factor=2,
        factor=28,
        min_image_tokens=min_tok,
        max_image_tokens=max_tok,
        resize_mode=mode,
    )
    ref_ch, ref_cw = ref_smart_resize(n, h, w, 2, 28, min_tok, max_tok)
    ref_rh, ref_rw = ref_content_dims(n, h, w, ref_ch, ref_cw, 2, 28, min_tok, mode)
    assert (rs_ch, rs_cw, rs_rh, rs_rw) == (ref_ch, ref_cw, ref_rh, ref_rw)


# ---------------------------------------------------------------------------
# Video bit-exact parity (f32 + bf16)
# ---------------------------------------------------------------------------

VIDEO_CASES = [
    # (id, n, h, w, min_tok, max_tok, resize_mode)
    ("1f_odd_pad_only", 1, 70, 100, 1, 8_000, "pad"),
    ("2f_1080p_pad_only", 2, 1080, 1920, 16, 240_000, "pad"),
    ("3f_odd_downscale_pad", 3, 180, 320, 1, 32, "pad"),
    ("8f_rayon_pad_only", 8, 90, 150, 1, 240_000, "pad"),
    ("8f_rayon_downscale_pad", 8, 180, 320, 1, 64, "pad"),
    ("9f_odd_rayon_downscale", 9, 140, 220, 1, 64, "pad"),
    ("4f_tiny_upscale_pad", 4, 16, 20, 16, 8_000, "pad"),
    ("8f_resize_mode_stretch", 8, 150, 260, 1, 64, "resize"),
    ("12f_1080p_split_downscale", 12, 1080, 1920, 16, 12_000, "pad"),
]


@pytest.mark.parametrize(
    "case_idx,case_id,n,h,w,min_tok,max_tok,mode",
    [(idx, *c) for idx, c in enumerate(VIDEO_CASES)],
    ids=[c[0] for c in VIDEO_CASES],
)
def test_video_bit_exact_f32_and_bf16(
    case_idx, case_id, n, h, w, min_tok, max_tok, mode
):
    frames = _make_textured_frames(n, h, w, seed=1000 + case_idx)
    kwargs = dict(
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        patch_expand_factor=1,
        min_image_tokens=min_tok,
        max_image_tokens=max_tok,
        resize_mode=mode,
        do_resize=True,
        do_rescale=True,
        rescale_factor=DEFAULT_RESCALE,
        do_normalize=True,
        image_mean=DEFAULT_MEAN,
        image_std=DEFAULT_STD,
    )
    ref_f32, ref_grid = ref_preprocess_video(frames, **kwargs)
    ref_bf16 = ref_f32.to(torch.bfloat16)

    rs_f32_flat, rs_grid_f32 = _rs_glm5.preprocess_video_frames_f32(frames, **kwargs)
    rs_bf16_bits, rs_grid_bf16 = _rs_glm5.preprocess_video_frames_bf16(frames, **kwargs)

    assert rs_grid_f32 == ref_grid
    assert rs_grid_bf16 == ref_grid

    patch_dim = 3 * 2 * 14 * 14
    rs_f32 = torch.from_numpy(rs_f32_flat).reshape(-1, patch_dim)
    rs_bf16 = torch.from_numpy(rs_bf16_bits).view(torch.bfloat16).reshape(-1, patch_dim)

    assert rs_f32.shape == ref_f32.shape
    assert rs_bf16.shape == ref_bf16.shape
    assert torch.equal(rs_f32, ref_f32), (
        f"{case_id} f32 max_abs_diff={(rs_f32 - ref_f32).abs().max().item()}"
    )
    assert torch.equal(rs_bf16, ref_bf16), (
        f"{case_id} bf16 max_abs_diff={(rs_bf16.float() - ref_bf16.float()).abs().max().item()}"
    )


@pytest.mark.parametrize(
    "do_rescale,do_normalize",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_video_normalize_flags_exact(do_rescale, do_normalize):
    frames = _make_textured_frames(4, 60, 80, seed=42)
    kwargs = dict(
        min_image_tokens=1,
        max_image_tokens=1024,
        do_rescale=do_rescale,
        do_normalize=do_normalize,
    )
    ref_f32, ref_grid = ref_preprocess_video(frames, **kwargs)
    rs_f32_flat, rs_grid = _rs_glm5.preprocess_video_frames_f32(frames, **kwargs)
    rs_bf16_bits, _ = _rs_glm5.preprocess_video_frames_bf16(frames, **kwargs)
    assert rs_grid == ref_grid
    rs_f32 = torch.from_numpy(rs_f32_flat).reshape(-1, 3 * 2 * 14 * 14)
    rs_bf16 = (
        torch.from_numpy(rs_bf16_bits).view(torch.bfloat16).reshape(-1, 3 * 2 * 14 * 14)
    )
    assert torch.equal(rs_f32, ref_f32)
    assert torch.equal(rs_bf16, ref_f32.to(torch.bfloat16))


# ---------------------------------------------------------------------------
# Single-image & multi-image bit-exact parity
# ---------------------------------------------------------------------------


def test_single_and_multi_image_bit_exact():
    images = [
        _make_textured_frames(1, 1080, 1920, seed=11)[0],
        _make_textured_frames(1, 720, 1280, seed=12)[0],
        _make_textured_frames(1, 2160, 3840, seed=13)[0],  # downscale + pad
        _make_textured_frames(1, 20, 30, seed=14)[0],  # tiny upscale + pad
    ]
    kwargs = dict(
        min_image_tokens=16,
        max_image_tokens=8_000,
    )
    # Single 1080p image
    ref1_f32, ref1_grids = ref_preprocess_images([images[0]], **kwargs)
    rs1_bits, rs1_grids = _rs_glm5.preprocess_images_bf16([images[0]], **kwargs)
    rs1_f32_flat, _ = _rs_glm5.preprocess_images_f32([images[0]], **kwargs)
    assert rs1_grids == ref1_grids == [(1, 78, 138)]
    assert torch.equal(torch.from_numpy(rs1_f32_flat).reshape(-1, 1176), ref1_f32)
    assert torch.equal(
        torch.from_numpy(rs1_bits).view(torch.bfloat16).reshape(-1, 1176),
        ref1_f32.to(torch.bfloat16),
    )

    # Multi-image heterogeneous batch
    ref_m_f32, ref_m_grids = ref_preprocess_images(images, **kwargs)
    rs_m_bits, rs_m_grids = _rs_glm5.preprocess_images_bf16(images, **kwargs)
    rs_m_f32_flat, _ = _rs_glm5.preprocess_images_f32(images, **kwargs)
    assert rs_m_grids == ref_m_grids
    assert torch.equal(torch.from_numpy(rs_m_f32_flat).reshape(-1, 1176), ref_m_f32)
    assert torch.equal(
        torch.from_numpy(rs_m_bits).view(torch.bfloat16).reshape(-1, 1176),
        ref_m_f32.to(torch.bfloat16),
    )


# ---------------------------------------------------------------------------
# Live HF Glm5NextVideoProcessor / Glm5NextImageProcessor parity
# ---------------------------------------------------------------------------


def test_exact_parity_against_hf_glm5_next_video_processor():
    if HfGlm5NextVideoProcessor is None:
        if _REQUIRE_RUST_MM:
            pytest.fail(
                "SGLANG_REQUIRE_RUST_MM=1 requires transformers Glm5NextVideoProcessor"
            )
        pytest.skip(
            "transformers Glm5NextVideoProcessor not installed in this environment"
        )
    hf_vp = HfGlm5NextVideoProcessor(
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        patch_expand_factor=1,
        min_image_tokens=16,
        max_image_tokens=240_000,
    )
    for n, h, w, max_tok in [
        (2, 1080, 1920, 240_000),
        (8, 360, 640, 240_000),
        (9, 480, 854, 1_500),  # odd frames + downscale + pad
    ]:
        frames = _make_textured_frames(n, h, w, seed=n * 100 + h)
        hf_out = hf_vp(
            videos=[frames],
            do_sample_frames=False,
            max_image_tokens=max_tok,
            return_tensors="pt",
        )
        hf_f32 = hf_out["pixel_values_videos"]
        hf_grid = tuple(int(x) for x in hf_out["video_grid_thw"][0].tolist())

        rs_f32_flat, rs_grid = _rs_glm5.preprocess_video_frames_f32(
            frames, max_image_tokens=max_tok
        )
        rs_bf16_bits, rs_grid_b = _rs_glm5.preprocess_video_frames_bf16(
            frames, max_image_tokens=max_tok
        )
        assert rs_grid == hf_grid
        assert rs_grid_b == hf_grid
        rs_f32 = torch.from_numpy(rs_f32_flat).reshape_as(hf_f32)
        rs_bf16 = torch.from_numpy(rs_bf16_bits).view(torch.bfloat16).reshape_as(hf_f32)
        assert torch.equal(rs_f32, hf_f32), (
            f"HF video f32 diff={(rs_f32 - hf_f32).abs().max().item()}"
        )
        assert torch.equal(rs_bf16, hf_f32.to(torch.bfloat16))


def test_exact_parity_against_hf_glm5_next_image_processor():
    if HfGlm5NextImageProcessor is None:
        if _REQUIRE_RUST_MM:
            pytest.fail(
                "SGLANG_REQUIRE_RUST_MM=1 requires transformers Glm5NextImageProcessor"
            )
        pytest.skip(
            "transformers Glm5NextImageProcessor not installed in this environment"
        )
    hf_ip = HfGlm5NextImageProcessor(
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        patch_expand_factor=1,
        min_image_tokens=16,
        max_image_tokens=8_000,
    )
    imgs = [
        _make_textured_frames(1, 1080, 1920, seed=71)[0],
        _make_textured_frames(1, 500, 777, seed=72)[0],
    ]
    hf_out = hf_ip(images=imgs, return_tensors="pt")
    hf_f32 = hf_out["pixel_values"]
    hf_grids = [tuple(int(x) for x in row) for row in hf_out["image_grid_thw"].tolist()]

    rs_bits, rs_grids = _rs_glm5.preprocess_images_bf16(imgs)
    rs_f32_flat, _ = _rs_glm5.preprocess_images_f32(imgs)
    assert rs_grids == hf_grids
    assert torch.equal(torch.from_numpy(rs_f32_flat).reshape_as(hf_f32), hf_f32)
    assert torch.equal(
        torch.from_numpy(rs_bits).view(torch.bfloat16).reshape_as(hf_f32),
        hf_f32.to(torch.bfloat16),
    )


# ---------------------------------------------------------------------------
# Input validation & error handling
# ---------------------------------------------------------------------------


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        _rs_glm5.preprocess_video_frames_bf16(np.zeros((2, 28, 28, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        _rs_glm5.preprocess_video_frames_bf16(np.zeros((28, 28, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        _rs_glm5.preprocess_video_frames_bf16(
            np.zeros((2, 28, 28, 3), dtype=np.uint8)[:, ::2, :, :]
        )
    with pytest.raises(ValueError):
        _rs_glm5.smart_resize_py(100, 1080, 1920, max_image_tokens=10)
    with pytest.raises(ValueError):
        _rs_glm5.smart_resize_py(2, 1080, 1920, resize_mode="invalid")
    # Huge dimensions must raise ValueError/OverflowError immediately (no hang).
    with pytest.raises((ValueError, OverflowError)):
        _rs_glm5.smart_resize_py(1, (1 << 64) - 1, 1, 1, 1, 0, 1)
    # Binary-search candidate exceeding MAX_RESIZE_DIM must raise ValueError (not silently shrink).
    with pytest.raises(ValueError, match="exceeds maximum"):
        _rs_glm5.smart_resize_py(
            2,
            900_000_000,
            1_000_000_000,
            temporal_factor=2,
            factor=600_000_000,
            min_image_tokens=1,
            max_image_tokens=2,
        )
    # Exact binary64 true-division rounding in binary search matches Python/HF
    # on both large square (> 2^53 product) and round-up rectangular ratios.
    assert _rs_glm5.smart_resize_py(
        2,
        200_000_002,
        200_000_002,
        temporal_factor=2,
        factor=100_000_000,
        min_image_tokens=1,
        max_image_tokens=2,
    )[:2] == (100_000_000, 100_000_000)
    assert _rs_glm5.smart_resize_py(
        2,
        200_000_001,
        400_000_000,
        temporal_factor=2,
        factor=100_000_000,
        min_image_tokens=1,
        max_image_tokens=4,
    )[:2] == (100_000_000, 200_000_000)
    # Exact binary64 true division for upscale min_pixels / raw_pixels and >2^53 temporal rounding.
    assert _rs_glm5.smart_resize_py(
        2,
        39,
        39,
        temporal_factor=2,
        factor=100_000_001,
        min_image_tokens=16,
        max_image_tokens=8_000,
    )[:2] == (500_000_005, 500_000_005)
    assert _rs_glm5.smart_resize_py(
        2,
        100_000_007,
        100_000_007,
        temporal_factor=2,
        factor=200_000_000,
        min_image_tokens=4,
        max_image_tokens=9,
    )[:2] == (400_000_000, 400_000_000)
    if sys.maxsize > (1 << 53):
        assert _rs_glm5.smart_resize_py(
            13_510_798_882_111_492,
            56,
            56,
            temporal_factor=9_007_199_254_740_995,
            factor=28,
            min_image_tokens=1,
            max_image_tokens=4,
        )[:2] == (28, 28)
    # Fortran-contiguous arrays must be rejected (never silently misread as C-order).
    f_vid = np.asfortranarray(np.zeros((2, 28, 28, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="C-contiguous"):
        _rs_glm5.preprocess_video_frames_bf16(f_vid)
    f_img = np.asfortranarray(np.zeros((28, 28, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="C-contiguous"):
        _rs_glm5.preprocess_images_bf16([f_img])
    # Unmaterialized huge sequence must fail in O(1) before Vec pre-allocation.
    with pytest.raises(ValueError, match="exceeds maximum"):
        _rs_glm5.preprocess_images_bf16(range(sys.maxsize))
    with pytest.raises(ValueError, match="exceeds maximum"):
        _rs_glm5.preprocess_images_f32(range(sys.maxsize))
    # Empty input / coeff-table overflow / F-order in common.resize_rgb must raise ValueError.
    if _rs_common is not None:
        with pytest.raises(ValueError):
            _rs_common.resize_rgb(
                np.empty((0, 1, 3), dtype=np.uint8), 1 << 32, 1 << 32, "aten_u8"
            )
        with pytest.raises(ValueError):
            _rs_common.resize_rgb(
                np.zeros((1, 1, 3), dtype=np.uint8), 1 << 60, 1, "aten_u8"
            )
        with pytest.raises(ValueError, match="C-contiguous"):
            _rs_common.resize_rgb(f_img, 14, 14, "aten_u8")
    # Tiny input with extreme patch_size requesting >MAX_OUTPUT_BYTES must raise ValueError, not abort.
    with pytest.raises(ValueError, match="exceeds maximum allowed|overflow"):
        _rs_glm5.preprocess_video_frames_bf16(
            np.zeros((2, 1, 1, 3), dtype=np.uint8),
            patch_size=65536,
            merge_size=2,
            temporal_patch_size=2,
            min_image_tokens=0,
            max_image_tokens=1,
        )
    # NumPy subclass overriding __buffer__ must be handled consistently via
    # retained memoryview without mixing __buffer__ shape and ndarray storage.
    if sys.version_info >= (3, 12):

        class _AlternateImageBuffer(np.ndarray):
            def __buffer__(self, flags):
                return memoryview(np.full((56, 28, 3), 7, dtype=np.uint8))

        alt_img = np.zeros((28, 56, 3), dtype=np.uint8).view(_AlternateImageBuffer)
        alt_bits, alt_grids = _rs_glm5.preprocess_images_bf16(
            [alt_img], min_image_tokens=1
        )
        ref_alt_bits, ref_alt_grids = _rs_glm5.preprocess_images_bf16(
            [np.full((56, 28, 3), 7, dtype=np.uint8)], min_image_tokens=1
        )
        assert alt_grids == ref_alt_grids == [(1, 4, 2)]
        assert np.array_equal(alt_bits, ref_alt_bits)

        class _AlternateVideoBuffer(np.ndarray):
            def __buffer__(self, flags):
                return memoryview(np.full((2, 56, 28, 3), 9, dtype=np.uint8))

        alt_vid = np.zeros((2, 28, 56, 3), dtype=np.uint8).view(_AlternateVideoBuffer)
        alt_v_bits, alt_v_grid = _rs_glm5.preprocess_video_frames_bf16(
            alt_vid, min_image_tokens=1
        )
        ref_v_bits, ref_v_grid = _rs_glm5.preprocess_video_frames_bf16(
            np.full((2, 56, 28, 3), 9, dtype=np.uint8), min_image_tokens=1
        )
        assert alt_v_grid == ref_v_grid == (1, 4, 2)
        assert np.array_equal(alt_v_bits, ref_v_bits)


def test_empty_image_batch_and_chunked_video_parity():
    bits, grids = _rs_glm5.preprocess_images_bf16([])
    assert bits.size == 0
    assert grids == []
    vals, grids_f32 = _rs_glm5.preprocess_images_f32([])
    assert vals.size == 0
    assert grids_f32 == []

    # Exercise >400 MiB target multi-batch odd-frame NumPy fast path:
    # 400 MiB holds 33 groups (66 frames = 391.55 MiB), so 67 frames (397.49 MiB,
    # 34 groups: 33 + 1 odd-tail group) genuinely cross the 2-batch boundary.
    frames_67 = _make_textured_frames(67, 1080, 1920, seed=142)
    rs_bits, rs_grid = _rs_glm5.preprocess_video_frames_bf16(frames_67)
    ref_f32, ref_grid = ref_preprocess_video(frames_67)
    assert rs_grid == ref_grid == (34, 78, 138)
    assert torch.equal(
        torch.from_numpy(rs_bits).view(torch.bfloat16).reshape_as(ref_f32),
        ref_f32.to(torch.bfloat16),
    )

    # Generic PEP 3118 memoryview path via 1D byte-cast <=16 MiB slicing (both
    # 1080p video >16 MiB and 4K image >16 MiB).
    frames_mv = _make_textured_frames(4, 1080, 1920, seed=99)
    mv_bits, mv_grid = _rs_glm5.preprocess_video_frames_bf16(memoryview(frames_mv))
    np_bits, np_grid = _rs_glm5.preprocess_video_frames_bf16(frames_mv)
    assert mv_grid == np_grid
    assert np.array_equal(mv_bits, np_bits)

    img_4k = _make_textured_frames(1, 2160, 3840, seed=101)[0]
    mv_img_bits, mv_img_grids = _rs_glm5.preprocess_images_bf16([memoryview(img_4k)])
    np_img_bits, np_img_grids = _rs_glm5.preprocess_images_bf16([img_4k])
    assert mv_img_grids == np_img_grids
    assert np.array_equal(mv_img_bits, np_img_bits)


def test_aten_u8_precision_22_matches_torchvision_and_hf():
    """Deterministic regression for ATen 22-bit weight precision (28x4200 -> 1x28)."""
    img = np.zeros((28, 4200, 3), dtype=np.uint8)
    img[:, :1125] = 1
    frames = np.stack([img, img], axis=0)
    kwargs = dict(
        min_image_tokens=1,
        max_image_tokens=1,
        do_rescale=True,
        do_normalize=True,
    )
    ref_f32, ref_grid = ref_preprocess_video(frames, **kwargs)
    rs_f32_flat, rs_grid = _rs_glm5.preprocess_video_frames_f32(frames, **kwargs)
    rs_bf16_bits, _ = _rs_glm5.preprocess_video_frames_bf16(frames, **kwargs)
    assert rs_grid == ref_grid == (1, 2, 2)
    assert torch.equal(torch.from_numpy(rs_f32_flat).reshape_as(ref_f32), ref_f32)
    assert torch.equal(
        torch.from_numpy(rs_bf16_bits).view(torch.bfloat16).reshape_as(ref_f32),
        ref_f32.to(torch.bfloat16),
    )
    if HfGlm5NextVideoProcessor is not None:
        hf_vp = HfGlm5NextVideoProcessor(min_image_tokens=1, max_image_tokens=1)
        hf_out = hf_vp(videos=[frames], do_sample_frames=False, return_tensors="pt")
        assert torch.equal(
            torch.from_numpy(rs_bf16_bits)
            .view(torch.bfloat16)
            .reshape_as(hf_out["pixel_values_videos"]),
            hf_out["pixel_values_videos"].to(torch.bfloat16),
        )


if __name__ == "__main__":
    if _rs_glm5 is None:
        raise SystemExit("Rust _multimodal.glm5_next extension not built")
    for label, n_frames, max_tok in [
        ("15s 1080p (30f, pad-only)", 30, 240_000),
        ("60s 1080p (120f, pad-only)", 120, 240_000),
        ("60s 1080p (120f, split=True downscale+pad)", 120, 120_000),
    ]:
        frames = _make_textured_frames(n_frames, 1080, 1920, seed=123)
        # Warmup
        _rs_glm5.preprocess_video_frames_bf16(frames, max_image_tokens=max_tok)
        t0 = time.perf_counter()
        rs_bits, rs_grid = _rs_glm5.preprocess_video_frames_bf16(
            frames, max_image_tokens=max_tok
        )
        rs_bf16 = torch.from_numpy(rs_bits).view(torch.bfloat16).reshape(-1, 1176)
        t_rs = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        ref_f32, ref_grid = ref_preprocess_video(frames, max_image_tokens=max_tok)
        ref_bf16 = ref_f32.to(torch.bfloat16)
        t_py = (time.perf_counter() - t0) * 1e3

        assert rs_grid == ref_grid
        assert torch.equal(rs_bf16, ref_bf16)
        print(
            f"{label}: grid={rs_grid} py={t_py:.1f}ms rust={t_rs:.1f}ms "
            f"speedup={t_py / max(t_rs, 1e-3):.2f}x bit_exact=True"
        )
