# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams

# Rotation rows shorter than this, or this close to parallel, have no direction.
_MIN_ROT6D_ROW_NORM = 1e-6

# Arbitrary, far above any camera; the transform scales the short edge up to 256.
_MAX_FRAME_ASPECT_RATIO = 20

# At most 8192 tokens: a character has up to 4 bytes and a token at least one.
_MAX_INSTRUCTION_CHARS = 2048

# Arbitrary; the public checkpoint uses 4 steps.
_MAX_INFERENCE_STEPS = 100


def _pixels_from_list(value: list | tuple) -> np.ndarray:
    try:
        # bytes() takes only ints in [0, 255].
        pixels = np.asarray(value, dtype=object)
        return np.frombuffer(bytes(pixels.ravel().tolist()), dtype=np.uint8).reshape(
            pixels.shape
        )
    except (TypeError, ValueError):
        raise ValueError(
            "video frames must be [H, W, 3] with uint8 values in [0, 255]"
        ) from None


def as_uint8_frame(value: Any) -> np.ndarray:
    """One camera frame (PIL image or [H, W, 3] array of uint8 values) -> uint8 array."""
    if isinstance(value, Image.Image):
        value = value.convert("RGB")
    elif isinstance(value, (list, tuple)):
        value = _pixels_from_list(value)
    frame = np.asarray(value)
    if frame.ndim != 3 or frame.shape[-1] != 3 or 0 in frame.shape:
        raise ValueError(f"video frames must be non-empty [H, W, 3], got {frame.shape}")
    height, width = frame.shape[:2]
    if max(height, width) > _MAX_FRAME_ASPECT_RATIO * min(height, width):
        raise ValueError(
            f"video frames may be at most {_MAX_FRAME_ASPECT_RATIO} times as long as "
            f"wide, got {height}x{width}"
        )
    if frame.dtype != np.uint8:
        if frame.dtype.kind not in "iu" or frame.min() < 0 or frame.max() > 255:
            raise ValueError(
                f"video frames must hold uint8 values in [0, 255], got {frame.dtype}"
            )
        frame = frame.astype(np.uint8)
    return frame


def as_noise(noise: Any, *, action_horizon: int, action_dim: int) -> np.ndarray:
    """Initial action noise, [action_horizon, action_dim] or [1, ...] -> [1, H, D] float32."""
    if isinstance(noise, np.ndarray) and noise.dtype.kind not in "biuf":
        raise ValueError(f"noise must be a numeric array, got {noise.dtype}")
    try:
        array = np.asarray(noise, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"noise must be a numeric array: {error}") from None
    if array.ndim == 2:
        array = array[None]
    if array.shape != (1, action_horizon, action_dim):
        raise ValueError(
            f"noise must have shape {(action_horizon, action_dim)}, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("noise must be finite")
    return array


def _check_rot6d(rot6d: np.ndarray, *, key: str) -> None:
    """[..., 6] first two rotation-matrix rows; reject rows Gram-Schmidt cannot orthonormalize."""
    row1, row2 = rot6d[..., :3], rot6d[..., 3:]
    norm1 = np.linalg.norm(row1, axis=-1, keepdims=True)
    if (norm1 < _MIN_ROT6D_ROW_NORM).any():
        raise ValueError(f"state {key!r} has a zero rotation row (rot6d)")
    unit1 = row1 / norm1
    orthogonal = row2 - np.sum(unit1 * row2, axis=-1, keepdims=True) * unit1
    if (np.linalg.norm(orthogonal, axis=-1) < _MIN_ROT6D_ROW_NORM).any():
        raise ValueError(
            f"state {key!r} has rotation rows (rot6d) that are zero or parallel"
        )


def rot6d_state_keys(embodiment) -> list[str]:
    """State keys whose [3:9] slice anchors a relative xyz+rot6d EEF action."""
    return [
        action.state_key or action.key
        for action in embodiment.action_keys
        if (action.rep, action.type, action.format) == ("RELATIVE", "EEF", "XYZ_ROT6D")
    ]


def validate_observation(
    observation: dict[str, Any],
    embodiment,
    *,
    state_dims: dict[str, int],
    state_history_length: int,
    action_horizon: int,
    action_dim: int,
    use_relative_action: bool,
) -> dict[str, list[np.ndarray]]:
    """Reject an observation the embodiment cannot take; return its views as uint8 frames."""
    validate_observation_layout(
        observation,
        embodiment,
        state_dims=state_dims,
        state_history_length=state_history_length,
    )
    frames = {
        key: [as_uint8_frame(frame) for frame in observation["video"][key]]
        for key in embodiment.video_keys
    }
    # The worker reads state as float32: check finiteness there, then use
    # float64 for the rotation checks.
    with np.errstate(over="ignore"):
        states = {
            key: np.asarray(observation["state"][key], dtype=np.float32).reshape(
                state_history_length, dim
            )
            for key, dim in state_dims.items()
        }
    for key, value in states.items():
        if not np.isfinite(value).all():
            raise ValueError(f"observation.state[{key!r}] must be finite in float32")
    if use_relative_action:
        for key in rot6d_state_keys(embodiment):
            _check_rot6d(states[key][..., 3:9].astype(np.float64), key=key)
    if observation.get("noise") is not None:
        as_noise(
            observation["noise"], action_horizon=action_horizon, action_dim=action_dim
        )
    return frames


def validate_observation_layout(
    observation: dict[str, Any],
    embodiment,
    *,
    state_dims: dict[str, int],
    state_history_length: int,
) -> None:
    """Reject a request whose keys, frame counts or state widths do not fit the embodiment."""
    video = observation.get("video")
    state = observation.get("state")
    if not isinstance(video, dict) or not isinstance(state, dict):
        raise ValueError(
            "observation.video and observation.state must be objects keyed by the "
            f"embodiment's keys; {embodiment.tag!r} needs video "
            f"{list(embodiment.video_keys)} and state {list(embodiment.state_keys)}"
        )
    for name, given, needed in (
        ("video", video, embodiment.video_keys),
        ("state", state, embodiment.state_keys),
    ):
        missing = [key for key in needed if key not in given]
        if missing:
            raise ValueError(
                f"observation.{name} is missing {missing} for embodiment {embodiment.tag!r}"
            )
    num_frames = len(embodiment.video_delta_indices)
    for key in embodiment.video_keys:
        view = video[key]
        if not isinstance(view, (list, tuple)) and not (
            isinstance(view, np.ndarray) and view.ndim == 4
        ):
            raise ValueError(
                f"observation.video[{key!r}] must be a list of {num_frames} frames "
                f"or a [T, H, W, 3] array (oldest first), got {type(view).__name__}"
            )
        if len(video[key]) != num_frames:
            raise ValueError(
                f"observation.video[{key!r}] needs {num_frames} frames (oldest "
                f"first, offsets {list(embodiment.video_delta_indices)}), got {len(video[key])}"
            )
    for key, dim in state_dims.items():
        try:
            size = np.asarray(state[key], dtype=np.float64).size
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"observation.state[{key!r}] must be a numeric vector: {error}"
            ) from None
        if size != state_history_length * dim:
            raise ValueError(
                f"observation.state[{key!r}] needs {state_history_length * dim} "
                f"values, got {size}"
            )


def _check_one_instruction(prompt: Any) -> None:
    if isinstance(prompt, (list, tuple)):
        if len(prompt) != 1:
            raise ValueError("GR00T takes one instruction per request")
        (prompt,) = prompt
    elif prompt is None:
        return
    if not isinstance(prompt, str):
        raise ValueError(
            f"the instruction must be a string, got {type(prompt).__name__}"
        )
    if len(prompt) > _MAX_INSTRUCTION_CHARS:
        raise ValueError(
            f"the instruction may have at most {_MAX_INSTRUCTION_CHARS} characters, "
            f"got {len(prompt)}"
        )


@dataclass
class Gr00tN1d7SamplingParams(ActionSamplingParams):
    """Sampling parameters for GR00T N1.7 flow-matching action inference."""

    # None selects the checkpoint's num_inference_timesteps.
    num_inference_steps: int | None = None

    output_format: str = "list"
    return_timing: bool = True
    # Selects the observation layout and the embodiment-indexed projectors, so
    # requests for different embodiments must not share a batch.
    embodiment_tag: str | None = None

    observation: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    noise: Any = field(default=None, metadata={"batch_sig_exclude": True})

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        observation = dict(self.observation or {})
        # The empty default must not replace an instruction carried in the observation.
        if self.prompt:
            observation["prompt"] = self.prompt
        if self.noise is not None:
            observation["noise"] = self.noise
        if self.embodiment_tag is not None:
            observation["embodiment_tag"] = self.embodiment_tag

        extra["vla"] = {
            "observation": observation,
            "options": {
                "output_format": self.output_format,
                "return_timing": self.return_timing,
            },
        }
        return extra

    def _validate(self):
        steps = self.num_inference_steps
        # The base check needs an int; None is resolved in _adjust.
        self.num_inference_steps = 1 if steps is None else steps
        try:
            super()._validate()
        finally:
            self.num_inference_steps = steps
        if steps is not None and steps > _MAX_INFERENCE_STEPS:
            raise ValueError(
                f"num_inference_steps must be at most {_MAX_INFERENCE_STEPS}"
            )
        if self.output_format not in ("list", "numpy"):
            raise ValueError("output_format must be 'list' or 'numpy'")
        _check_one_instruction(self.prompt)
        seeds = self.seed if isinstance(self.seed, list) else [self.seed]
        if len(seeds) != 1:
            raise ValueError("GR00T takes one seed per request")
        if seeds[0] >= 2**64:
            raise ValueError("seed must be below 2**64")
        if self.num_outputs_per_prompt != 1:
            raise ValueError("GR00T returns one action chunk per request")

    def _adjust(self, server_args):
        super()._adjust(server_args)
        if self.num_inference_steps is None:
            self.num_inference_steps = (
                server_args.pipeline_config.default_num_inference_steps
            )

    def _resolved_embodiment_tag(self) -> str | None:
        """The request's tag; the processor also honours one inside the observation."""
        if self.embodiment_tag is not None:
            return self.embodiment_tag
        return (self.observation or {}).get("embodiment_tag")

    def _validate_with_pipeline_config(self, pipeline_config):
        super()._validate_with_pipeline_config(pipeline_config)
        embodiment = pipeline_config.resolve_embodiment(self._resolved_embodiment_tag())
        if self.observation is None:
            raise ValueError(
                f"GR00T needs an observation; embodiment {embodiment.tag!r} takes "
                f"video {list(embodiment.video_keys)} and state {list(embodiment.state_keys)}"
            )
        # build_request_extra lets an empty prompt fall back to the observation's.
        _check_one_instruction(self.prompt or self.observation.get("prompt"))
        observation = dict(self.observation)
        if self.noise is not None:
            observation["noise"] = self.noise
        frames = validate_observation(
            observation,
            embodiment,
            state_dims=pipeline_config.state_key_dims[embodiment.tag],
            state_history_length=pipeline_config.state_history_length,
            action_horizon=pipeline_config.action_horizon,
            action_dim=pipeline_config.action_dim,
            use_relative_action=pipeline_config.use_relative_action,
        )
        # Keep the converted frames: later checks and the worker then skip the conversion.
        self.observation = {
            **self.observation,
            "video": {**self.observation["video"], **frames},
        }

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "gr00t_n1d7_action"
        super()._set_output_file_name()
