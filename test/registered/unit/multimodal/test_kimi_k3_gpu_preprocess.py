"""Kimi checkpoint-exact preprocessing: the parts that are checkable on the CPU."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from sglang.srt.multimodal.kimi_k3_image_processing import (
    composite_transparent_bg,
    to_chw_uint8,
)
from sglang.srt.multimodal.processors import kimi_k3
from sglang.srt.multimodal.processors.kimi_k3 import (
    _host_preprocess_frames,
    _preprocess_k3_video,
)
from sglang.srt.multimodal.processors.kimi_k25 import (
    navit_resize_config,
    normalization_lut,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Kimi-K3's preprocessor_config.json transparent_bg_config.
_K3_BACKGROUND = {
    "pattern": "chessboard",
    "chessboard_square_size": 8,
    "chessboard_square_on_top_left": True,
    "chessboard_white_value": 255,
    "chessboard_gray_value": 180,
}


def _checkpoint_normalize(x, mean, std):
    # media_utils.normalize, called with float64 mean and 1 / std arrays.
    x = (x / 255.0).astype(np.float32)
    x -= np.array(mean)
    x *= 1.0 / np.array(std)
    return x


def _checkpoint_fill(rgba, config):
    # media_utils.fill_transparent_bg_with on np.array(image.convert("RGBA")).
    height, width = rgba.shape[:2]
    if config["pattern"] == "chessboard":
        square = config["chessboard_square_size"]
        bg = (
            np.ones((height, width, 3), dtype=np.uint8)
            * config["chessboard_white_value"]
        )
        for y in range(0, height, square):
            for x in range(0, width, square):
                if (y // square + x // square) % 2 == (
                    1 if config["chessboard_square_on_top_left"] else 0
                ):
                    bg[y : y + square, x : x + square] = config["chessboard_gray_value"]
    else:
        value = {"white": 255, "black": 0, "gray": 128}[config["pattern"]]
        bg = np.full((height, width, 3), value, dtype=np.uint8)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    alpha_3d = np.stack([alpha] * 3, axis=2)
    return (alpha_3d * rgba[:, :, :3] + (1 - alpha_3d) * bg).astype(np.uint8)


def _checkpoint_resize(image, size):
    # image_to_np with transparent_bg_fill_stage="after_resize", up to the
    # conversion that precedes compositing.
    image = image.resize(size, resample=Image.Resampling.BICUBIC)
    if image.mode == "RGB":
        return np.asarray(image)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    return np.asarray(image.convert("RGBA" if has_alpha else "RGB"))


def _source(mode):
    rng = np.random.default_rng(len(mode))
    rgb = rng.integers(0, 256, (61, 47, 3), dtype=np.uint8)
    alpha = rng.integers(0, 256, (61, 47), dtype=np.uint8)
    alpha[:20, :20] = 0
    if mode in ("RGB", "RGB+trns", "CMYK"):
        image = Image.fromarray(rgb, "RGB")
        if mode == "CMYK":
            image = image.convert("CMYK")
    elif mode in ("RGBA", "LA"):
        image = Image.fromarray(np.dstack([rgb, alpha]), "RGBA").convert(mode)
    elif mode in ("L", "L+trns", "1"):
        image = Image.fromarray(rgb[..., 0], "L").convert(mode[0])
    else:
        image = Image.fromarray(rgb, "RGB").quantize(32)
    if mode.endswith("+trns"):
        image.info["transparency"] = (
            tuple(int(v) for v in rgb[0, 0]) if image.mode == "RGB" else 3
        )
    return image


def test_normalization_lut_matches_checkpoint_normalize():
    """The checkpoint rounds to float32 after each float64 step; scale and bias do not."""
    levels = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    for mean, std in (
        ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ):
        expected = _checkpoint_normalize(levels, mean, std).T
        assert np.array_equal(normalization_lut(mean, std).numpy(), expected)


def test_composite_matches_checkpoint_fill():
    """Same float32 operations as the checkpoint's numpy fill, so uint8 is bit-exact."""
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (37, 45, 4), dtype=np.uint8)
    rgba[0, :, 3] = np.arange(45) * 5  # spread over alpha's whole range
    rgba[1, :, 3] = 255 - np.arange(45) * 5
    for config in (
        _K3_BACKGROUND,
        {**_K3_BACKGROUND, "chessboard_square_on_top_left": False},
        {"pattern": "white"},
        {"pattern": "gray"},
    ):
        ours = composite_transparent_bg(torch.from_numpy(rgba), config)
        assert np.array_equal(ours.numpy(), _checkpoint_fill(rgba, config)), config
    dropped = composite_transparent_bg(torch.from_numpy(rgba), None)
    assert np.array_equal(dropped.numpy(), rgba[..., :3])


@pytest.mark.parametrize(
    "mode",
    ["RGB", "RGBA", "L", "LA", "P", "P+trns", "1", "L+trns", "RGB+trns", "CMYK"],
)
def test_staged_pixels_resize_like_the_checkpoint(mode):
    """K3 resizes in the source mode and converts afterwards: staging may convert
    first only where that commutes (P and 1 resize nearest-neighbor)."""
    image = _source(mode)
    config = {"new_width": 29, "new_height": 23}
    size = (config["new_width"], config["new_height"])
    staged = to_chw_uint8(image, config).permute(1, 2, 0).numpy()
    # resize_rgb reproduces Image.resize on the staged RGB or RGBA pixels.
    resized = np.asarray(Image.fromarray(staged).resize(size, Image.Resampling.BICUBIC))
    assert np.array_equal(resized, _checkpoint_resize(image, size))


@pytest.mark.parametrize("patch_limit", [1, 16, 16384])
def test_video_frames_match_checkpoint_image_preprocessing(patch_limit):
    """Each video frame goes through the checkpoint's image path, resized or not."""
    rng = np.random.default_rng(patch_limit)
    frames = rng.integers(0, 256, (4, 61, 47, 3), dtype=np.uint8)
    config = navit_resize_config(47, 61, 14, 2, patch_limit, 512, None)
    mean, std = (
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
    size = (config["new_width"], config["new_height"])
    expected = []
    for frame in frames:
        pixels = np.asarray(
            Image.fromarray(frame).resize(size, Image.Resampling.BICUBIC)
        )
        pixels = np.pad(
            pixels, ((0, config["pad_height"]), (0, config["pad_width"]), (0, 0))
        )
        x = _checkpoint_normalize(pixels, mean, std)
        h, w = x.shape[:2]
        patches = x.reshape(h // 14, 14, w // 14, 14, 3).transpose(0, 2, 4, 1, 3)
        expected.append(patches.reshape(-1, 3, 14, 14))
    ours = _host_preprocess_frames(
        frames, config, lut=normalization_lut(mean, std), patch_size=14
    )
    assert np.array_equal(ours.numpy(), np.concatenate(expected))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_video_lut_gather_preserves_small_and_tail_chunks(dtype):
    """Small gathers keep the original path; a large gather has a non-whole tail."""
    rng = np.random.default_rng(23)
    frames = rng.integers(0, 256, (4, 56, 56, 3), dtype=np.uint8)
    config = {
        "new_height": 56,
        "new_width": 56,
        "pad_height": 14,
        "pad_width": 14,
    }
    mean, std = (
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
    expected = []
    for frame in frames:
        pixels = np.pad(frame, ((0, 14), (0, 14), (0, 0)))
        x = _checkpoint_normalize(pixels, mean, std)
        patches = x.reshape(5, 14, 5, 14, 3).transpose(0, 2, 4, 1, 3)
        expected.append(patches.reshape(-1, 3, 14, 14))
    expected = torch.from_numpy(np.concatenate(expected)).to(dtype)
    lut = normalization_lut(mean, std).to(dtype)

    # 100 patch rows: the original path, then six chunks with a 15-row tail.
    with patch.object(kimi_k3, "_LUT_GATHER_ROWS_PER_CHUNK", 100):
        small = _host_preprocess_frames(frames, config, lut=lut, patch_size=14)
    with patch.object(kimi_k3, "_LUT_GATHER_ROWS_PER_CHUNK", 17):
        large = _host_preprocess_frames(frames, config, lut=lut, patch_size=14)

    assert small.dtype == large.dtype == dtype
    assert torch.equal(small, expected)
    assert torch.equal(large, expected)


class _Video:
    avg_fps = 2.0

    def __init__(self, frames):
        self._frames = frames
        self.frame_shape = frames.shape[1:3]

    def __len__(self):
        return len(self._frames)

    def get_frames_at(self, indices):
        return [self._frames[i] for i in indices]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_video_chunks_gather_in_the_transport_dtype(dtype):
    """Each chunk gathers from a normalization table cast once to the transport
    dtype, and holds the bits of the fp32 chunk cast afterwards."""
    video = _Video(
        np.random.default_rng(0).integers(0, 256, (6, 61, 47, 3), dtype=np.uint8)
    )
    media_proc_cfg = {
        "timestamp_mode": "hh:mm:ss.fff",
        "in_patch_limit_each_frame": 16384,
        "in_patch_limit_video": 1 << 20,
        "max_num_frames_each_video": None,
        "sample_fps": 2.0,
        "temporal_merge_kernel_size": 4,
    }
    config = SimpleNamespace(
        patch_size=14,
        merge_kernel_size=2,
        patch_limit_on_one_side=512,
        fixed_output_tokens=None,
        image_mean=(0.48145466, 0.4578275, 0.40821073),
        image_std=(0.26862954, 0.26130258, 0.27577711),
    )
    *_, expected = _preprocess_k3_video(video, media_proc_cfg, config, None)

    lut_dtypes = []

    def recording_preprocess(frames, resize_config, *, lut, patch_size):
        lut_dtypes.append(lut.dtype)
        return _host_preprocess_frames(
            frames, resize_config, lut=lut, patch_size=patch_size
        )

    with patch.object(kimi_k3, "_host_preprocess_frames", recording_preprocess):
        *_, chunks = _preprocess_k3_video(video, media_proc_cfg, config, dtype)

    assert len(chunks) == len(expected) == 2
    assert lut_dtypes == [dtype] * len(chunks)
    for (pixels, grid), (fp32_pixels, fp32_grid) in zip(chunks, expected):
        assert grid == fp32_grid and pixels.dtype == dtype
        assert torch.equal(
            pixels.view(torch.int16), fp32_pixels.to(dtype).view(torch.int16)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
