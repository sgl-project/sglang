# SPDX-License-Identifier: Apache-2.0
"""Request validation at the RDT2 action endpoint."""

import functools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sglang.multimodal_gen.configs.pipeline_configs.rdt2 import MAX_INFERENCE_STEPS
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams


def _float_tensor(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "fiu":
        raise ValueError(f"RDT2 {name} must be numeric with shape {shape}")
    with np.errstate(over="ignore"):
        tensor = data.astype(np.float32, copy=False)
    if not np.isfinite(tensor).all():
        raise ValueError(f"RDT2 {name} must contain finite FP32 values")
    return tensor


def _rgb_frame(value: Any, camera: str, size: tuple[int, int]) -> np.ndarray:
    frame = np.asarray(value)
    if frame.ndim == 3 and frame.shape[-1] != 3 and frame.shape[0] == 3:
        frame = np.moveaxis(frame, 0, -1)
    # The official inferencer concatenates the frames as they arrive.
    if frame.shape != (*size, 3):
        raise ValueError(
            f"RDT2 camera {camera} must be an RGB frame of shape {(*size, 3)}, "
            f"got {frame.shape}"
        )
    if frame.dtype == np.uint8:
        return frame
    if frame.dtype.kind in "iu" and frame.min() >= 0 and frame.max() <= 255:
        return frame.astype(np.uint8)
    raise ValueError(f"RDT2 camera {camera} pixels must be integers in [0, 255]")


@functools.lru_cache(maxsize=4)
def _tokenizer(path: str, revision: str | None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, revision=revision)


@dataclass
class RDT2SamplingParams(ActionSamplingParams):
    images: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    state: Any = field(default=None, metadata={"batch_sig_exclude": True})
    noise: Any = field(default=None, metadata={"batch_sig_exclude": True})
    num_inference_steps: int = 5
    action_horizon: int | None = None
    action_dim: int | None = None
    output_format: str = "list"
    return_timing: bool = True
    enable_cuda_graph: bool = True

    def _validate(self) -> None:
        super()._validate()
        if isinstance(self.seed, list) or self.seed >= 2**64:
            raise ValueError("RDT2 needs one integer seed in [0, 2**64)")
        if self.num_outputs_per_prompt != 1:
            raise ValueError(
                "RDT2 accepts one observation and returns one action chunk"
            )
        if self.output_format not in ("list", "numpy"):
            raise ValueError("RDT2 output_format must be list or numpy")
        if self.num_inference_steps > MAX_INFERENCE_STEPS:
            raise ValueError(
                f"RDT2 num_inference_steps must be at most {MAX_INFERENCE_STEPS}"
            )

    def _adjust(self, server_args) -> None:
        super()._adjust(server_args)
        config = server_args.pipeline_config
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("RDT2 requires a nonempty instruction prompt")
        # Rejected, not truncated: the release has no truncation to reproduce.
        tokenizer = _tokenizer(
            config.processor_path, config.resolved_processor_revision()
        )
        length = len(tokenizer(self.prompt)["input_ids"])
        if length > config.max_instruction_tokens:
            raise ValueError(
                f"RDT2 instructions are limited to {config.max_instruction_tokens} "
                f"tokens, got {length}"
            )
        if self.action_horizon not in (None, config.action_horizon):
            raise ValueError(f"RDT2 action_horizon must be {config.action_horizon}")
        if self.action_dim not in (None, config.action_dim):
            raise ValueError(f"RDT2 action_dim must be {config.action_dim}")
        # Like the official inferencer, state is passed to the expert unnormalized.
        self.state = _float_tensor(self.state, (config.state_dim,), "state")
        if self.noise is not None:
            self.noise = _float_tensor(
                self.noise, (config.action_horizon, config.action_dim), "noise"
            )
        if not isinstance(self.images, dict):
            raise ValueError("RDT2 images must map camera names to RGB frames")
        frames = {}
        for key, value in self.images.items():
            if not isinstance(key, str):
                raise ValueError("RDT2 camera names must be strings")
            camera = key.removeprefix("observation.images.")
            if camera not in config.image_keys:
                raise ValueError(
                    f"Unknown RDT2 camera {key!r}, expected {config.image_keys}"
                )
            if camera in frames:
                raise ValueError(f"Duplicate RDT2 camera {camera!r}")
            frames[camera] = _rgb_frame(value, camera, config.image_size)
        if frames.keys() != set(config.image_keys):
            raise ValueError(f"RDT2 requires every camera of {config.image_keys}")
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
