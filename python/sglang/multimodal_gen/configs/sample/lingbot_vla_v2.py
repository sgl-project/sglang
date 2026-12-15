# SPDX-License-Identifier: Apache-2.0
"""Request validation at the LingBot-VLA-2.0 action endpoint."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import normalize_quality


def _float_tensor(
    value: Any, shape: tuple[int, ...], name: str, *, preserve_precision: bool = False
) -> np.ndarray:
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "fiu":
        raise ValueError(f"LingBot-VLA-2.0 {name} must be numeric with shape {shape}")
    with np.errstate(over="ignore"):
        tensor = data.astype(np.float32, copy=False)
    if not np.isfinite(tensor).all():
        raise ValueError(f"LingBot-VLA-2.0 {name} must contain finite FP32 values")
    if preserve_precision:
        return data.astype(np.float64, copy=False)
    return tensor


def _rgb_frame(value: Any, camera: str) -> np.ndarray:
    frame = np.asarray(value)
    if frame.ndim != 3 or not frame.size:
        raise ValueError(f"{camera} must be a nonempty RGB frame")
    if frame.shape[-1] != 3 and frame.shape[0] == 3:
        frame = np.moveaxis(frame, 0, -1)
    if frame.shape[-1] != 3:
        raise ValueError(f"{camera} must have three RGB channels")
    if frame.dtype == np.uint8:
        return frame
    if frame.dtype.kind in "iu" and frame.min() >= 0 and frame.max() <= 255:
        return frame.astype(np.uint8)
    if frame.dtype.kind == "f" and frame.min() >= 0 and frame.max() <= 1:
        return frame.astype(np.float32, copy=False)
    raise ValueError(
        f"{camera} pixels must be integers in [0, 255] or floats in [0, 1]"
    )


@dataclass
class LingBotVLA2SamplingParams(ActionSamplingParams):
    images: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    state: Any = field(default=None, metadata={"batch_sig_exclude": True})
    noise: Any = field(default=None, metadata={"batch_sig_exclude": True})
    action_horizon: int | None = None
    action_dim: int | None = None
    output_format: str = "list"
    return_timing: bool = True
    enable_cuda_graph: bool = True
    quality: str = "lossless"

    def _validate(self) -> None:
        super()._validate()
        if not isinstance(self.quality, str):
            raise ValueError("quality must be a string")
        self.quality = normalize_quality(self.quality)
        if isinstance(self.seed, list) or self.seed >= 2**64:
            raise ValueError("LingBot-VLA-2.0 needs one integer seed in [0, 2**64)")
        if self.num_outputs_per_prompt != 1:
            raise ValueError(
                "LingBot-VLA-2.0 accepts one observation and returns one action chunk"
            )
        if self.output_format not in ("list", "numpy"):
            raise ValueError("LingBot-VLA-2.0 output_format must be list or numpy")

    def _adjust(self, server_args) -> None:
        super()._adjust(server_args)
        config = server_args.pipeline_config
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("LingBot-VLA-2.0 requires a nonempty prompt")
        if self.action_horizon not in (None, config.action_horizon):
            raise ValueError(
                f"LingBot-VLA-2.0 action_horizon must be {config.action_horizon}"
            )
        if self.action_dim not in (None, config.action_dim):
            raise ValueError(
                f"LingBot-VLA-2.0 canonical action_dim must be {config.action_dim}"
            )
        self.state = _float_tensor(
            self.state,
            (config.state_dim,),
            "state",
            preserve_precision=not config.inputs_normalized,
        )
        if self.noise is not None:
            self.noise = _float_tensor(
                self.noise, (config.action_horizon, config.action_dim), "noise"
            )
        if not isinstance(self.images, dict):
            raise ValueError(
                "LingBot-VLA-2.0 images must be a mapping of camera names to RGB frames"
            )
        frames = {}
        for key, value in self.images.items():
            if not isinstance(key, str):
                raise ValueError("LingBot-VLA-2.0 camera names must be strings")
            camera = key.removeprefix("observation.images.")
            if camera not in config.image_keys:
                raise ValueError(
                    f"Unknown LingBot-VLA-2.0 camera {key!r}, expected one of {config.image_keys}"
                )
            if camera in frames:
                raise ValueError(f"Duplicate LingBot-VLA-2.0 camera {camera!r}")
            frames[camera] = _rgb_frame(value, camera)
        if not frames:
            raise ValueError(
                f"LingBot-VLA-2.0 requires at least one camera from {config.image_keys}"
            )
        if not config.inputs_normalized and frames.keys() != set(config.image_keys):
            raise ValueError(
                f"RoboTwin requires all three cameras: {config.image_keys}"
            )
        self.images = frames

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        extra["vla"] = {
            "observation": {
                "images": self.images,
                "state": self.state,
                "noise": self.noise,
                "prompt": self.prompt,
            },
            "options": {
                "return_timing": self.return_timing,
                "output_format": self.output_format,
                "enable_cuda_graph": self.enable_cuda_graph,
            },
        }
        return extra
