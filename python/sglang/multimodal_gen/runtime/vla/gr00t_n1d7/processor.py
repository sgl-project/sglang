# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 observation preprocessing and action decoding.

Mirrors the inference path of Isaac-GR00T ``Gr00tN1d7Processor`` and
``StateActionProcessor``: eval image transform, language cleanup, Qwen3-VL chat
tokenization, state normalization, and action unnormalization with the
relative-to-absolute conversion.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import msgspec
import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from PIL import Image
from scipy.spatial.transform import Rotation

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tActionKeyConfig,
    Gr00tEmbodimentConfig,
    Gr00tN1d7PipelineConfig,
)


class Gr00tModelInputs(msgspec.Struct):
    """One preprocessed observation, batch size 1, on CPU."""

    embodiment: Gr00tEmbodimentConfig
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    # Qwen3-VL patches of every frame: [num_patches, patch_dim].
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    # Marks image tokens for the backbone's multimodal RoPE.
    mm_token_type_ids: torch.Tensor
    # [1, state_history_length, state_dim], normalized and zero-padded.
    state: torch.Tensor
    # Unnormalized state per key, [state_history_length, D]; anchors relative actions.
    raw_state: dict[str, np.ndarray]
    # [1, action_horizon, action_dim], or None to sample from the request seed.
    noise: torch.Tensor | None


class _Bounds(msgspec.Struct, frozen=True):
    """Normalization statistics of one state or action key."""

    # [D], or [T, D] for per-step relative-action statistics.
    low: np.ndarray
    high: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @property
    def dim(self) -> int:
        return int(self.low.shape[-1])


def _bounds(stats: dict[str, Any], *, use_percentiles: bool) -> _Bounds:
    low, high = ("q01", "q99") if use_percentiles else ("min", "max")
    return _Bounds(
        low=np.asarray(stats[low], dtype=np.float64),
        high=np.asarray(stats[high], dtype=np.float64),
        mean=np.asarray(stats["mean"], dtype=np.float64),
        std=np.asarray(stats["std"], dtype=np.float64),
    )


def normalize_minmax(values: np.ndarray, bounds: _Bounds) -> np.ndarray:
    """Map ``[low, high]`` to ``[-1, 1]``; dimensions with no range map to 0."""
    valid = ~np.isclose(bounds.high, bounds.low)
    normalized = np.zeros_like(values)
    normalized[..., valid] = (
        2 * (values[..., valid] - bounds.low[valid]) / (bounds.high - bounds.low)[valid]
        - 1
    )
    return normalized


def unnormalize_minmax(values: np.ndarray, bounds: _Bounds) -> np.ndarray:
    scaled = (np.clip(values, -1.0, 1.0) + 1.0) / 2.0
    return scaled * (bounds.high - bounds.low) + bounds.low


def normalize_meanstd(values: np.ndarray, bounds: _Bounds) -> np.ndarray:
    """Z-score; dimensions with zero std pass through unchanged."""
    valid = bounds.std != 0
    normalized = values.copy()
    normalized[..., valid] = (values[..., valid] - bounds.mean[valid]) / bounds.std[
        valid
    ]
    return normalized


def unnormalize_meanstd(values: np.ndarray, bounds: _Bounds) -> np.ndarray:
    valid = bounds.std != 0
    unnormalized = values.copy()
    unnormalized[..., valid] = (
        values[..., valid] * bounds.std[..., valid] + bounds.mean[..., valid]
    )
    return unnormalized


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """[..., 6] holding the first two rotation-matrix rows -> [..., 3, 3]."""
    row1, row2 = rot6d[..., :3], rot6d[..., 3:]
    row1 = row1 / np.linalg.norm(row1, axis=-1, keepdims=True)
    row2 = row2 - np.sum(row1 * row2, axis=-1, keepdims=True) * row1
    row2 = row2 / np.linalg.norm(row2, axis=-1, keepdims=True)
    return np.stack([row1, row2, np.cross(row1, row2)], axis=-2)


def _pose_to_transform(pose: np.ndarray, action_format: str) -> np.ndarray:
    """[..., D] end-effector poses -> [..., 4, 4] homogeneous transforms."""
    if action_format == "XYZ_ROT6D":
        rotation = rot6d_to_matrix(pose[..., 3:9])
    else:
        rotation = Rotation.from_rotvec(pose[..., 3:6].reshape(-1, 3)).as_matrix()
        rotation = rotation.reshape(*pose.shape[:-1], 3, 3)
    transform = np.zeros((*pose.shape[:-1], 4, 4), dtype=np.float64)
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = pose[..., :3]
    transform[..., 3, 3] = 1.0
    return transform


def _transform_to_pose(transform: np.ndarray, action_format: str) -> np.ndarray:
    rotation = transform[..., :3, :3]
    if action_format == "XYZ_ROT6D":
        rotation_part = rotation[..., :2, :].reshape(*rotation.shape[:-2], 6)
    else:
        rotation_part = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec()
        rotation_part = rotation_part.reshape(*rotation.shape[:-2], 3)
    return np.concatenate([transform[..., :3, 3], rotation_part], axis=-1)


def relative_to_absolute(
    *, action: np.ndarray, reference_state: np.ndarray, key: Gr00tActionKeyConfig
) -> np.ndarray:
    """Anchor a relative chunk [T, D] to the current state [D]."""
    if key.type == "NON_EEF":
        return reference_state + action
    reference = _pose_to_transform(reference_state, key.format)
    return _transform_to_pose(
        reference @ _pose_to_transform(action, key.format), key.format
    )


def _resize_shortest_edge(image: np.ndarray, edge: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = edge / float(min(height, width))
    if scale == 1.0:
        return image
    # Python round() and INTER_AREA, as albumentations SmallestMaxSize.
    size = (round(width * scale), round(height * scale))
    return cv2.resize(image, dsize=size, interpolation=cv2.INTER_AREA)


def _letterbox(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if height == width:
        return image
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    return cv2.copyMakeBorder(
        image,
        top,
        side - height - top,
        left,
        side - width - left,
        cv2.BORDER_CONSTANT,
        value=0,
    )


def _center_crop_fraction(image: np.ndarray, fraction: float) -> np.ndarray:
    height, width = image.shape[:2]
    crop_height = max(1, int(height * fraction))
    crop_width = max(1, int(width * fraction))
    top, left = (height - crop_height) // 2, (width - crop_width) // 2
    return image[top : top + crop_height, left : left + crop_width]


def eval_image_transform(
    frame: np.ndarray, config: Gr00tN1d7PipelineConfig
) -> torch.Tensor:
    """One [H, W, 3] uint8 frame -> the [3, H', W'] uint8 tensor the VLM processor takes."""
    if not config.use_albumentations:
        image = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)
        if config.letter_box_transform:
            image = torch.from_numpy(_letterbox(frame)).permute(2, 0, 1)
        image = TF.resize(image, list(config.image_target_size))
        image = TF.center_crop(image, list(config.image_crop_size))
        return TF.resize(image, list(config.image_target_size))

    fraction = config.crop_fraction
    if fraction is None:
        fraction = config.image_crop_size[0] / config.image_target_size[0]
    edge = config.shortest_image_edge
    if edge is None:
        edge = config.image_target_size[0]
    image = _letterbox(frame) if config.letter_box_transform else frame
    image = _resize_shortest_edge(image, edge)
    image = _center_crop_fraction(image, fraction)
    image = _resize_shortest_edge(image, edge)
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)


def _as_uint8_frame(value: Any) -> np.ndarray:
    if isinstance(value, Image.Image):
        value = value.convert("RGB")
    frame = np.asarray(value)
    if frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(f"video frames must be [H, W, 3], got {frame.shape}")
    if frame.dtype != np.uint8:
        if frame.dtype.kind == "f" or frame.min() < 0 or frame.max() > 255:
            raise ValueError(
                f"video frames must hold uint8 values in [0, 255], got {frame.dtype}"
            )
        frame = frame.astype(np.uint8)
    return frame


def _frames(value: Any, *, key: str, num_frames: int) -> list[np.ndarray]:
    frames = [_as_uint8_frame(frame) for frame in value]
    if len(frames) != num_frames:
        raise ValueError(
            f"video key {key!r} needs {num_frames} frames (oldest first), got {len(frames)}"
        )
    return frames


def formalize_language(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower())


class Gr00tN1d7Processor:
    """Preprocessing and action decoding for every embodiment of one checkpoint."""

    def __init__(
        self,
        *,
        config: Gr00tN1d7PipelineConfig,
        statistics: dict[str, Any],
        vlm_processor: Any,
    ):
        self._config = config
        self._vlm_processor = vlm_processor
        self._state_bounds: dict[str, dict[str, _Bounds]] = {}
        self._action_bounds: dict[str, dict[str, _Bounds]] = {}
        # Width of each action key in the model's output, before any override below.
        self._action_dims: dict[str, dict[str, int]] = {}
        for tag, embodiment in config.embodiments.items():
            if tag not in statistics:
                raise ValueError(f"statistics.json has no entry for embodiment {tag!r}")
            self._load_embodiment(embodiment, statistics[tag])

    @classmethod
    def from_checkpoint(
        cls,
        *,
        config: Gr00tN1d7PipelineConfig,
        checkpoint_dir: Path,
        backbone_dir: Path,
    ) -> Gr00tN1d7Processor:
        from transformers import Qwen3VLProcessor

        vlm_processor = Qwen3VLProcessor.from_pretrained(str(backbone_dir))
        vlm_processor.tokenizer.padding_side = "left"
        statistics = json.loads(
            (checkpoint_dir / "statistics.json").read_text(encoding="utf-8")
        )
        return cls(config=config, statistics=statistics, vlm_processor=vlm_processor)

    def _load_embodiment(
        self, embodiment: Gr00tEmbodimentConfig, statistics: dict[str, Any]
    ) -> None:
        use_percentiles = self._config.use_percentiles
        tag = embodiment.tag
        self._state_bounds[tag] = {
            key: _bounds(statistics["state"][key], use_percentiles=use_percentiles)
            for key in embodiment.state_keys
        }
        action_bounds, action_dims = {}, {}
        for action in embodiment.action_keys:
            bounds = _bounds(
                statistics["action"][action.key], use_percentiles=use_percentiles
            )
            action_dims[action.key] = bounds.dim
            if self._is_relative(action):
                if action.type == "EEF" and action.format == "DEFAULT":
                    raise NotImplementedError(
                        f"Relative EEF action {action.key!r} of {tag!r} uses the "
                        "homogeneous-matrix format, which is not supported"
                    )
                relative = (statistics.get("relative_action") or {}).get(action.key)
                if relative is None:
                    raise ValueError(
                        f"statistics.json has no relative_action statistics for "
                        f"{action.key!r} of embodiment {tag!r}"
                    )
                # Isaac GR00T unnormalizes relative actions with their raw min/max
                # even when use_percentiles is set.
                bounds = _bounds(relative, use_percentiles=False)
            action_bounds[action.key] = bounds
        self._action_bounds[tag] = action_bounds
        self._action_dims[tag] = action_dims
        total = sum(action_dims.values())
        if total > self._config.action_dim:
            raise ValueError(
                f"Embodiment {tag!r} has {total} action dims, model predicts "
                f"{self._config.action_dim}"
            )

    def _is_relative(self, action: Gr00tActionKeyConfig) -> bool:
        return action.rep == "RELATIVE" and self._config.use_relative_action

    def action_slices(self, tag: str) -> dict[str, tuple[int, int]]:
        """Column range of each action key in the decoded action array."""
        slices, start = {}, 0
        for key, dim in self._action_dims[tag].items():
            slices[key] = (start, start + dim)
            start += dim
        return slices

    def state_dims(self, tag: str) -> dict[str, int]:
        return {key: bounds.dim for key, bounds in self._state_bounds[tag].items()}

    def _raw_state(
        self, observation: dict[str, Any], embodiment: Gr00tEmbodimentConfig
    ) -> dict[str, np.ndarray]:
        states = observation.get("state")
        if not isinstance(states, dict):
            raise ValueError("observation.state must map state keys to vectors")
        history = self._config.state_history_length
        raw = {}
        for key, bounds in self._state_bounds[embodiment.tag].items():
            if key not in states:
                raise ValueError(
                    f"observation.state is missing {key!r}; embodiment "
                    f"{embodiment.tag!r} needs {list(embodiment.state_keys)}"
                )
            value = np.asarray(states[key], dtype=np.float32)
            if value.size != history * bounds.dim:
                raise ValueError(
                    f"state key {key!r} needs shape [{history}, {bounds.dim}], "
                    f"got {value.shape}"
                )
            raw[key] = value.reshape(history, bounds.dim)
        return raw

    def _normalize_state(
        self, raw_state: dict[str, np.ndarray], embodiment: Gr00tEmbodimentConfig
    ) -> torch.Tensor:
        config = self._config
        parts = []
        for key, value in raw_state.items():
            bounds = self._state_bounds[embodiment.tag][key]
            if config.exclude_state:
                part = np.zeros_like(value)
            elif (
                config.apply_sincos_state_encoding
                and key in embodiment.state_sin_cos_keys
            ):
                part = np.concatenate([np.sin(value), np.cos(value)], axis=-1)
            elif key in embodiment.state_mean_std_keys:
                part = normalize_meanstd(value, bounds)
            else:
                part = normalize_minmax(value, bounds)
                if config.clip_outliers:
                    part = np.clip(part, -1.0, 1.0)
            parts.append(part.astype(np.float32))
        state = np.concatenate(parts, axis=-1)
        if state.shape[-1] > config.state_dim:
            raise ValueError(
                f"Embodiment {embodiment.tag!r} has {state.shape[-1]} state dims, "
                f"model takes {config.state_dim}"
            )
        padded = np.zeros((1, state.shape[0], config.state_dim), dtype=np.float32)
        padded[0, :, : state.shape[-1]] = state
        return torch.from_numpy(padded)

    def _vlm_inputs(
        self, observation: dict[str, Any], embodiment: Gr00tEmbodimentConfig
    ) -> dict[str, torch.Tensor]:
        videos = observation.get("video")
        if not isinstance(videos, dict):
            raise ValueError("observation.video must map video keys to frame lists")
        num_frames = len(embodiment.video_delta_indices)
        per_view = []
        for key in embodiment.video_keys:
            if key not in videos:
                raise ValueError(
                    f"observation.video is missing {key!r}; embodiment "
                    f"{embodiment.tag!r} needs {list(embodiment.video_keys)}"
                )
            per_view.append(_frames(videos[key], key=key, num_frames=num_frames))
        # Time-major, views within a time step: the order the model was trained on.
        images = [
            eval_image_transform(view[index], self._config)
            for index in range(num_frames)
            for view in per_view
        ]
        prompt = observation.get("prompt")
        if isinstance(prompt, (list, tuple)):
            if len(prompt) != 1:
                raise ValueError("GR00T takes one instruction per request")
            prompt = prompt[0]
        language = str(prompt or "")
        if self._config.formalize_language:
            language = formalize_language(language)
        conversation = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": image} for image in images],
                    {"type": "text", "text": language},
                ],
            }
        ]
        text = self._vlm_processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )
        return self._vlm_processor(
            text=[text], images=images, return_tensors="pt", padding=True
        )

    def _noise(self, observation: dict[str, Any]) -> torch.Tensor | None:
        noise = observation.get("noise")
        if noise is None:
            return None
        noise = torch.as_tensor(np.asarray(noise), dtype=torch.float32)
        expected = (self._config.action_horizon, self._config.action_dim)
        if noise.ndim == 2:
            noise = noise.unsqueeze(0)
        if tuple(noise.shape) != (1, *expected):
            raise ValueError(
                f"noise must have shape {expected}, got {tuple(noise.shape)}"
            )
        return noise

    def prepare(self, observation: dict[str, Any]) -> Gr00tModelInputs:
        embodiment = self._config.resolve_embodiment(observation.get("embodiment_tag"))
        raw_state = self._raw_state(observation, embodiment)
        vlm_inputs = self._vlm_inputs(observation, embodiment)
        return Gr00tModelInputs(
            embodiment=embodiment,
            input_ids=vlm_inputs["input_ids"],
            attention_mask=vlm_inputs["attention_mask"],
            pixel_values=vlm_inputs["pixel_values"],
            image_grid_thw=vlm_inputs["image_grid_thw"],
            mm_token_type_ids=vlm_inputs["mm_token_type_ids"],
            state=self._normalize_state(raw_state, embodiment),
            raw_state=raw_state,
            noise=self._noise(observation),
        )

    def decode_actions(
        self,
        *,
        actions: np.ndarray,
        embodiment: Gr00tEmbodimentConfig,
        raw_state: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Normalized model output [action_horizon, action_dim] -> absolute actions [H, D].

        H is the embodiment's horizon and D the sum of its action key widths,
        laid out as ``action_slices``.
        """
        horizon = embodiment.action_horizon
        actions = np.asarray(actions, dtype=np.float64)
        decoded = []
        for action, (start, end) in zip(
            embodiment.action_keys, self.action_slices(embodiment.tag).values()
        ):
            bounds = self._action_bounds[embodiment.tag][action.key]
            values = actions[:horizon, start:end]
            if action.key in embodiment.action_mean_std_keys:
                values = unnormalize_meanstd(values, bounds)
            else:
                values = unnormalize_minmax(values, bounds)
            if self._is_relative(action):
                values = relative_to_absolute(
                    action=values,
                    reference_state=raw_state[action.state_key or action.key][
                        -1
                    ].astype(np.float64),
                    key=action,
                )
            decoded.append(values)
        return np.concatenate(decoded, axis=-1).astype(np.float32)

    def synthetic_observation(self, tag: str | None = None) -> dict[str, Any]:
        """An in-distribution observation for warmup: gray frames and the mean state."""
        embodiment = self._config.resolve_embodiment(
            tag or next(iter(self._config.embodiments))
        )
        # Arbitrary camera size; the transform resizes it to the model's input.
        frame = np.full((240, 320, 3), 127, dtype=np.uint8)
        num_frames = len(embodiment.video_delta_indices)
        return {
            "embodiment_tag": embodiment.tag,
            "prompt": "warmup",
            "video": {key: [frame] * num_frames for key in embodiment.video_keys},
            "state": {
                key: np.broadcast_to(
                    bounds.mean.astype(np.float32),
                    (self._config.state_history_length, bounds.dim),
                )
                for key, bounds in self._state_bounds[embodiment.tag].items()
            },
        }
