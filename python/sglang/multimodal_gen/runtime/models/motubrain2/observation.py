# SPDX-License-Identifier: Apache-2.0
"""Preserve raw RGB clips and robot coordinates for the native Motubrain2 processor."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

from sglang.multimodal_gen.configs.sample.motubrain2 import (
    Motubrain2Observation,
    validate_observation_options,
)


def _as_float_array(value: Any, name: str) -> np.ndarray:
    shape = None
    if isinstance(value, dict):
        shape = value.get("shape")
        if "values" in value:
            value = value["values"]
        elif "data" in value:
            value = value["data"]
        else:
            raise ValueError(f"{name} dict payload must contain 'values' or 'data'")
    try:
        array = (
            value.detach().cpu().float().numpy()
            if isinstance(value, torch.Tensor)
            else np.asarray(value, dtype=np.float32)
        )
        if shape is not None:
            array = array.reshape(tuple(shape))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc
    return array


def _extract_images(
    observation: dict[str, Any],
    camera_order: tuple[str, ...],
    alias_targets: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    images = observation.get("images") or observation.get("cameras")
    if images is None:
        images = {}
    if not isinstance(images, dict):
        raise ValueError(
            "observation.images must be a mapping from camera name to image"
        )

    result: dict[str, Any] = {}
    for name in camera_order:
        candidates = [name]
        for alias in (alias_targets or {}).get(name, ()):
            if alias not in candidates:
                candidates.append(alias)
        value = None
        for candidate in candidates:
            value = images.get(candidate)
            if value is None:
                value = observation.get(candidate)
            if value is None:
                value = observation.get(f"observation.images.{candidate}")
            if value is not None:
                break
        if value is None:
            raise ValueError(
                f"missing camera {name!r}; tried {candidates} under "
                "observation.images, flat keys, and observation.images.<name>"
            )
        result[name] = value
    return result


def _raw_frame_to_hwc(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    elif isinstance(value, Image.Image):
        try:
            value = np.asarray(value.convert("RGB"))
        except OSError as exc:
            raise ValueError(f"invalid image payload: {exc}") from exc
    array = np.asarray(value)
    if array.ndim != 3:
        raise ValueError("camera frames must be HWC or CHW arrays")
    if array.shape[-1] == 3:
        hwc = array
    elif array.shape[0] == 3:
        hwc = np.transpose(array, (1, 2, 0))
    else:
        raise ValueError("camera frames need three RGB channels")
    if min(hwc.shape) < 1:
        raise ValueError("camera frames must contain pixels")
    if np.issubdtype(hwc.dtype, np.floating) and not np.isfinite(hwc).all():
        raise ValueError("camera frames must be finite")
    return hwc


def _hwc_to_uint8(hwc: np.ndarray, *, scale_unit_float: bool) -> np.ndarray:
    if hwc.dtype == np.uint8:
        return np.ascontiguousarray(hwc)
    if np.issubdtype(hwc.dtype, np.floating) and scale_unit_float:
        hwc = hwc * 255.0
    hwc = np.clip(np.rint(hwc.astype(np.float64)), 0, 255)
    return np.ascontiguousarray(hwc.astype(np.uint8))


def _raw_frame_to_hwc_uint8(value: Any) -> np.ndarray:
    hwc = _raw_frame_to_hwc(value)
    scale = bool(
        np.issubdtype(hwc.dtype, np.floating) and hwc.size and float(hwc.max()) <= 1.0
    )
    return _hwc_to_uint8(hwc, scale_unit_float=scale)


def _normalize_camera_frame(value: Any, key: str, normalize: Any) -> Any:
    try:
        return normalize(value)
    except (OSError, TypeError) as exc:
        raise ValueError(f"invalid image payload for camera {key!r}: {exc}") from exc


def _raw_camera_clip(value: Any, key: str) -> torch.Tensor:
    # Nested frame payloads (especially sparse history) bypass the generic
    # action protocol's single-image conversion.
    if isinstance(value, (dict, list, tuple)) and value:
        from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
            _normalize_image_value,
        )

        if isinstance(value, dict):
            value = _normalize_camera_frame(value, key, _normalize_image_value)
        elif isinstance(value, list):
            normalized = _normalize_camera_frame(value, key, _normalize_image_value)
            if isinstance(normalized, list):
                value = [
                    _normalize_camera_frame(frame, key, _normalize_image_value)
                    for frame in normalized
                ]
            else:
                value = normalized
        else:
            value = [
                _normalize_camera_frame(frame, key, _normalize_image_value)
                for frame in value
            ]
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
    if isinstance(value, (np.ndarray, torch.Tensor)) and value.ndim == 4:
        value = [value[index] for index in range(value.shape[0])]
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"camera {key!r} has no frames")
        raw_frames = [_raw_frame_to_hwc(frame) for frame in value]
        shapes = {frame.shape for frame in raw_frames}
        if len(shapes) != 1:
            raise ValueError(f"camera {key!r} frames must share one shape")
        float_frames = [
            frame for frame in raw_frames if np.issubdtype(frame.dtype, np.floating)
        ]
        scale_unit_float = bool(float_frames) and all(
            float(frame.max()) <= 1.0 for frame in float_frames
        )
        frames = [
            _hwc_to_uint8(frame, scale_unit_float=scale_unit_float)
            for frame in raw_frames
        ]
        clip = np.stack(frames)
    else:
        clip = _raw_frame_to_hwc_uint8(value)[None]
    # PIL may expose a read-only buffer; torch tensors require writable storage.
    return torch.from_numpy(np.require(clip, requirements=["C", "W"]))


def _pose_vector(value: Any, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().float().cpu()
    else:
        tensor = torch.from_numpy(_as_float_array(value, name))
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


class Motubrain2Preprocessor:
    def __init__(self, config: Any):
        self.config = config
        self.camera_order = tuple(config.image_keys)
        self.camera_aliases = dict(config.camera_aliases)
        self.alias_targets: dict[str, list[str]] = {}
        for alias, target in self.camera_aliases.items():
            self.alias_targets.setdefault(target, []).append(alias)

    def _raw_history_clip(
        self,
        past: dict[str, Any],
        source: str,
        frames: int,
    ) -> torch.Tensor:
        candidates = [source, *self.alias_targets.get(source, ())]
        value = None
        for candidate in candidates:
            value = past.get(candidate)
            if value is not None:
                break
        if value is None:
            raise ValueError(f"missing history camera {source!r}; tried {candidates}")
        clip = _raw_camera_clip(value, source)
        if clip.shape[0] != frames:
            raise ValueError(
                f"history camera {source!r} must carry {frames} RGB frames, "
                f"got {clip.shape[0]}"
            )
        return clip

    def __call__(self, observation: dict[str, Any]) -> Motubrain2Observation:
        rtc = validate_observation_options(observation, self.config)

        prompt = observation.get("prompt") or observation.get("task") or ""
        if not prompt:
            prompt = observation.get("instruction", "")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Motubrain2 policy requires a nonempty 'prompt' or 'instruction'"
            )

        camera_order = self.camera_order
        raw = _extract_images(observation, camera_order, self.alias_targets)
        observed_frames = int(self.config.observed_frames)
        temporal_stride = int(self.config.temporal_stride)
        expected_frames = 1 + temporal_stride * (observed_frames - 1)
        cameras: dict[str, torch.Tensor] = {}
        for source in camera_order:
            clip = _raw_camera_clip(raw[source], source)
            if clip.shape[0] != expected_frames:
                raise ValueError(
                    f"camera {source!r} must carry {expected_frames} RGB frames "
                    f"for observed_frames={observed_frames}, "
                    f"temporal_stride={temporal_stride}; got {clip.shape[0]}"
                )
            cameras[source] = clip

        native: dict[str, Any] = {"instruction": prompt, "cameras": cameras}

        state = observation.get("state")
        if state is None:
            state = observation.get("observation.state")
        state_tensor = None
        if state is not None:
            state_tensor = _pose_vector(state, "state").reshape(-1)
            if state_tensor.numel() != self.config.state_dim:
                raise ValueError(f"state must contain {self.config.state_dim} values")
            native["state"] = state_tensor

        extrinsic = observation.get("camera_extrinsic")
        if extrinsic is not None:
            extrinsic = _pose_vector(extrinsic, "camera_extrinsic")
            if tuple(extrinsic.shape) != (4, 4):
                raise ValueError(
                    "camera_extrinsic must be a 4x4 base-from-camera matrix"
                )
            native["camera_extrinsic"] = extrinsic

        history_frames = self.config.sparse_history_frames
        if history_frames is not None:
            past = observation.get("history_cameras")
            if not isinstance(past, dict):
                raise ValueError(
                    "this profile uses sparse history; provide 'history_cameras'"
                )
            native["history_cameras"] = {
                source: self._raw_history_clip(past, source, int(history_frames))
                for source in camera_order
            }
        elif observation.get("history_cameras") is not None:
            raise ValueError(
                "history_cameras was supplied but the profile does not use "
                "sparse history"
            )

        return Motubrain2Observation(
            inputs=native,
            return_native_outputs=observation.get("return_native_outputs", False),
            session_id=observation.get("session_id"),
            reset=observation.get("reset", False),
            rtc=rtc,
            seed=observation.get("_motubrain2_seed", observation.get("seed")),
        )
