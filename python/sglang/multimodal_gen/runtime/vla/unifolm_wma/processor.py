# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 observation preprocessing and action decoding, on CPU."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from transformers import CLIPTokenizer

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import (
    UnifoLMWMAPipelineConfig,
    UnifoLMWMARobot,
)

_CLIP_IMAGE_SIZE = (224, 224)
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
# The checkpoint pads text with id 0, not with the tokenizer's pad token.
_TEXT_PAD_ID = 0
# Curly quotes and the straight quotes the model's text cleaning puts in their place.
_STRAIGHT_QUOTES = str.maketrans(
    dict.fromkeys("\u02bc\u2018\u2019\u201a\u201b", "'")
    | dict.fromkeys("\u201c\u201d\u201e\u201f", '"')
)


class UnifoLMWMAInputs(msgspec.Struct):
    """One preprocessed observation, on CPU."""

    # [obs_steps, 3, H, W] in [-1, 1], oldest first.
    frames: torch.Tensor
    # [1, 3, 224, 224], CLIP-normalized newest frame.
    clip_pixels: torch.Tensor
    # [1, text_len], int64.
    token_ids: torch.Tensor
    # [1, obs_steps, vector_dim], normalized and zero-padded.
    state: torch.Tensor
    robot: UnifoLMWMARobot
    fps: int


def _clean_text(text: str) -> str:
    text = text.translate(_STRAIGHT_QUOTES)
    return html.unescape(html.unescape(text)).strip()


def preprocess_frames(
    frames: list[np.ndarray], *, size: tuple[int, int]
) -> torch.Tensor:
    """[h, w, 3] uint8 frames -> [N, 3, H, W] in [-1, 1].

    The short side is resized to H, then center cropped; narrower frames pad black.
    """
    processed = []
    for frame in frames:
        # Resize in float: the model was trained on unrounded pixels.
        pixels = torch.from_numpy(np.array(frame)).permute(2, 0, 1).float()
        pixels = TF.resize(pixels, size[0], antialias=True)
        processed.append(TF.center_crop(pixels, list(size)))
    return (torch.stack(processed) / 255 - 0.5) * 2


def _gaussian_kernel(*, in_size: int, out_size: int) -> torch.Tensor:
    sigma = max((in_size / out_size - 1) / 2, 0.001)
    width = int(max(4 * sigma, 3)) | 1
    offsets = torch.arange(width, dtype=torch.float32) - width // 2
    weights = torch.exp(-(offsets**2) / (2 * sigma**2))
    return weights / weights.sum()


def clip_image_input(frame: torch.Tensor) -> torch.Tensor:
    """One [3, H, W] frame in [-1, 1] -> the [1, 3, 224, 224] CLIP vision input."""
    # Matches kornia's antialiased bicubic resize: Gaussian blur, then align_corners.
    height = _gaussian_kernel(in_size=frame.shape[1], out_size=_CLIP_IMAGE_SIZE[0])
    width = _gaussian_kernel(in_size=frame.shape[2], out_size=_CLIP_IMAGE_SIZE[1])
    kernel = torch.outer(height, width).expand(3, 1, -1, -1)
    padding = (len(width) // 2,) * 2 + (len(height) // 2,) * 2
    blurred = F.conv2d(
        F.pad(frame[None], padding, mode="reflect"), weight=kernel, groups=3
    )
    resized = F.interpolate(
        blurred, size=_CLIP_IMAGE_SIZE, mode="bicubic", align_corners=True
    )
    return TF.normalize((resized + 1) / 2, mean=_CLIP_MEAN, std=_CLIP_STD)


def _normalize(
    values: np.ndarray, *, low: tuple[float, ...], high: tuple[float, ...]
) -> np.ndarray:
    lower = np.asarray(low, dtype=np.float32)
    upper = np.asarray(high, dtype=np.float32)
    # The epsilon maps a constant joint to -1 instead of dividing by zero.
    return (values - lower) / (upper - lower + 1e-8) * 2 - 1


def _unnormalize(
    normalized: np.ndarray, *, low: tuple[float, ...], high: tuple[float, ...]
) -> np.ndarray:
    lower = np.asarray(low, dtype=np.float32)
    upper = np.asarray(high, dtype=np.float32)
    values = np.asarray(normalized, dtype=np.float32)[..., : len(lower)]
    return (values + 1) / 2 * (upper - lower) + lower


class UnifoLMWMAProcessor:
    """Preprocessing and action decoding for every robot of one server."""

    def __init__(
        self, *, config: UnifoLMWMAPipelineConfig, tokenizer: CLIPTokenizer
    ) -> None:
        self._config = config
        self._tokenizer = tokenizer

    @classmethod
    def from_tokenizer_dir(
        cls, *, config: UnifoLMWMAPipelineConfig, tokenizer_dir: Path
    ) -> UnifoLMWMAProcessor:
        tokenizer = CLIPTokenizer.from_pretrained(str(tokenizer_dir))
        return cls(config=config, tokenizer=tokenizer)

    def _token_ids(self, prompt: str) -> torch.Tensor:
        text_len = self._config.arch.text_len
        # Truncation keeps the end token last.
        ids = self._tokenizer(
            _clean_text(prompt), truncation=True, max_length=text_len
        ).input_ids
        ids = ids + [_TEXT_PAD_ID] * (text_len - len(ids))
        return torch.tensor([ids], dtype=torch.int64)

    def _state(self, state: Any, *, robot: UnifoLMWMARobot) -> torch.Tensor:
        normalized = _normalize(
            np.asarray(state, dtype=np.float32),
            low=robot.state_min,
            high=robot.state_max,
        )
        padded = torch.zeros(1, len(normalized), self._config.arch.vector_dim)
        padded[0, :, : robot.state_dim] = torch.from_numpy(normalized)
        return padded

    def prepare(self, observation: dict[str, Any], *, fps: int) -> UnifoLMWMAInputs:
        """Model inputs of an observation the sampling params already validated."""
        robot = self._config.resolve_robot(observation.get("embodiment_tag"))
        frames = preprocess_frames(
            observation["video"]["top"], size=self._config.image_size
        )
        return UnifoLMWMAInputs(
            frames=frames,
            clip_pixels=clip_image_input(frames[-1]),
            token_ids=self._token_ids(observation.get("prompt") or ""),
            state=self._state(observation["state"], robot=robot),
            robot=robot,
            fps=fps,
        )

    def decode_actions(
        self, normalized: np.ndarray, *, robot: UnifoLMWMARobot
    ) -> np.ndarray:
        """[..., vector_dim] model output -> [..., action_dim] in robot units."""
        return _unnormalize(normalized, low=robot.action_min, high=robot.action_max)

    def decode_states(
        self, normalized: np.ndarray, *, robot: UnifoLMWMARobot
    ) -> np.ndarray:
        """[..., vector_dim] model output -> [..., state_dim] in robot units."""
        return _unnormalize(normalized, low=robot.state_min, high=robot.state_max)

    def synthetic_observation(self) -> dict[str, Any]:
        """A valid observation for warmup: gray frames and a mid-range state."""
        robot = next(iter(self._config.robots.values()))
        # Arbitrary camera size; preprocessing resizes it to the model's input.
        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        obs_steps = self._config.arch.obs_steps
        middle = (np.asarray(robot.state_min) + np.asarray(robot.state_max)) / 2
        return {
            "embodiment_tag": robot.tag,
            "prompt": "warmup",
            "video": {"top": [frame] * obs_steps},
            "state": np.tile(middle.astype(np.float32), (obs_steps, 1)),
        }
