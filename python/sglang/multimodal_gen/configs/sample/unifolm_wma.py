# SPDX-License-Identifier: Apache-2.0
"""Request validation for UnifoLM-WMA-0 policy and simulation requests."""

import base64
import io
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

import numpy as np
from PIL import Image

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams

# Values of action_mode. A simulation request gives the actions and asks for the video.
POLICY_MODE = "policy"
SIMULATION_MODE = "forward_dynamics"
ACTION_MODES = (POLICY_MODE, SIMULATION_MODE)
# Diffusion training steps of the checkpoint: the most a sampler can take.
MAX_INFERENCE_STEPS = 1000
# Arbitrary, but far above the control rate of a robot.
MAX_FPS = 1000
# Arbitrary. Preprocessing resizes the short side before it crops, which makes a very
# thin frame very large.
_MAX_ASPECT_RATIO = 8
# Arbitrary. A 4K camera frame has 8.3 million pixels.
_MAX_FRAME_PIXELS = 10_000_000
# Arbitrary, for a state or an action in the robot's units. The networks overflow above
# 1e9 if the robot's statistics say that a joint never moves.
_MAX_VALUE = 1e6


def check_count(value: Any, *, name: str, maximum: int) -> None:
    """Check a setting of a request, or the server's default for it."""
    # isinstance takes a bool for an int.
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= maximum
    ):
        raise ValueError(
            f"{name} must be an integer from 1 to {maximum}, got {value!r}"
        )


def _check_frame_size(height: int, width: int) -> None:
    short, long = sorted((height, width))
    if not 0 < long <= _MAX_ASPECT_RATIO * short or short * long > _MAX_FRAME_PIXELS:
        raise ValueError(
            f"a video frame must have at most {_MAX_FRAME_PIXELS} pixels and a longer "
            f"side of at most {_MAX_ASPECT_RATIO} times the shorter one, got "
            f"{height}x{width}"
        )


def _decode_image(image: dict[str, Any]) -> np.ndarray:
    """``{"b64_json": ...}``, with or without a data URL prefix -> [H, W, 3] uint8."""
    try:
        data = image.get("b64_json") or image.get("base64")
        if data.startswith("data:"):
            data = data.partition(",")[2]
        file = io.BytesIO(base64.b64decode(data))
        with Image.open(file, formats=("JPEG", "PNG", "WEBP")) as opened:
            # Known from the header, before any pixel is decoded.
            _check_frame_size(opened.height, opened.width)
            return np.asarray(opened.convert("RGB"))
    except (
        AttributeError,
        OSError,
        SyntaxError,
        TypeError,
        Image.DecompressionBombError,
    ):
        raise ValueError(
            "a video frame must be a base64 JPEG, PNG or WebP image under 'b64_json'"
        ) from None


def _checked_frame(frame: Any) -> np.ndarray:
    """One camera frame, as an image or as pixels -> [H, W, 3] uint8."""
    if isinstance(frame, dict):
        return _decode_image(frame)
    if not isinstance(frame, np.ndarray):
        values = np.asarray(frame, dtype=object)
        try:
            # bytes() takes integers from 0 to 255 and nothing else.
            pixels = bytes(values.ravel().tolist())
        except (TypeError, ValueError):
            raise ValueError("video frames must hold integers from 0 to 255") from None
        frame = np.frombuffer(pixels, dtype=np.uint8).reshape(values.shape)
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(
            f"video frames must be uint8 [H, W, 3], got {frame.dtype} {frame.shape}"
        )
    _check_frame_size(*frame.shape[:2])
    return frame


def _checked_video(video: Any, *, obs_steps: int) -> dict[str, list[np.ndarray]]:
    if not isinstance(video, dict) or list(video) != ["top"]:
        raise ValueError("observation.video must be an object with the one key 'top'")
    frames = video["top"]
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        frames = list(frames)
    if not isinstance(frames, list) or len(frames) != obs_steps:
        raise ValueError(
            f"observation.video['top'] needs {obs_steps} frames, oldest first"
        )
    return {"top": [_checked_frame(frame) for frame in frames]}


def _checked_vectors(
    values: Any, *, name: str, expected: tuple[int, int]
) -> np.ndarray:
    """The states or the actions of a request, as float32."""
    if isinstance(values, dict):
        # The form in which a response holds its actions.
        values = values.get("values")
    given = np.asarray(values, dtype=object)
    flat = given.ravel().tolist()
    # NumPy alone would make numbers of text and booleans too.
    if given.shape != expected or not all(
        isinstance(value, Real) and not isinstance(value, bool) for value in flat
    ):
        raise ValueError(
            f"{name} must hold numbers in shape {expected}, got shape {given.shape}"
        )
    # Also refuses NaN.
    if not all(abs(value) <= _MAX_VALUE for value in flat):
        raise ValueError(f"{name} must hold finite numbers up to {_MAX_VALUE:g}")
    return given.astype(np.float32)


@dataclass
class UnifoLMWMASamplingParams(ActionSamplingParams):
    """Sampling parameters for UnifoLM-WMA-0 policy and simulation requests."""

    action_mode: str = POLICY_MODE
    # None selects the pipeline config's defaults, the steps by action_mode.
    num_inference_steps: int | None = None
    fps: int | None = None
    # None returns the video in simulation mode only.
    return_video: bool | None = None

    output_format: str = "list"
    return_timing: bool = True
    # The robot sets the state and action widths, so robots must not share a batch.
    embodiment_tag: str | None = None

    observation: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        extra["vla"] = {
            "observation": {
                **self.observation,
                "prompt": self.prompt,
                "embodiment_tag": self.embodiment_tag,
            },
            "options": {
                "output_format": self.output_format,
                "return_timing": self.return_timing,
            },
        }
        return extra

    def _validate(self):
        steps = self.num_inference_steps
        if steps is not None:
            check_count(steps, name="num_inference_steps", maximum=MAX_INFERENCE_STEPS)
        if self.fps is not None:
            check_count(self.fps, name="fps", maximum=MAX_FPS)
        # The base check needs an int; None is resolved in _adjust.
        self.num_inference_steps = 1 if steps is None else steps
        try:
            super()._validate()
        finally:
            self.num_inference_steps = steps
        if self.action_mode not in ACTION_MODES:
            raise ValueError(
                f"action_mode must be one of {ACTION_MODES}, got {self.action_mode!r}"
            )
        if not isinstance(self.return_video, (bool, type(None))):
            raise ValueError(
                f"return_video must be true or false, got {self.return_video!r}"
            )
        if self.output_format not in ("list", "numpy"):
            raise ValueError("output_format must be 'list' or 'numpy'")
        if isinstance(self.seed, list) or self.seed >= 2**63:
            raise ValueError("UnifoLM-WMA-0 takes one seed per request, below 2**63")
        if self.num_outputs_per_prompt != 1:
            raise ValueError("UnifoLM-WMA-0 returns one action chunk per request")

    def _adjust(self, server_args):
        super()._adjust(server_args)
        config = server_args.pipeline_config
        simulation = self.action_mode == SIMULATION_MODE
        if self.num_inference_steps is None:
            self.num_inference_steps = (
                config.default_simulation_steps
                if simulation
                else config.default_num_inference_steps
            )
        if self.fps is None:
            self.fps = config.default_fps
        if self.return_video is None:
            self.return_video = simulation

    def _validate_with_pipeline_config(self, pipeline_config):
        super()._validate_with_pipeline_config(pipeline_config)
        if not isinstance(self.observation, dict):
            raise ValueError("UnifoLM-WMA-0 needs an observation object")
        if self.action_mode not in pipeline_config.action_modes:
            raise ValueError(
                f"action_mode {self.action_mode!r} is not served: this server's model "
                "was set up without action tokens (policy_action_tokens is 'omit')"
            )
        robot = pipeline_config.resolve_robot(self.embodiment_tag)
        arch = pipeline_config.arch
        observation = {
            "video": _checked_video(
                self.observation.get("video"), obs_steps=arch.obs_steps
            ),
            "state": _checked_vectors(
                self.observation.get("state"),
                name="observation.state",
                expected=(arch.obs_steps, robot.state_dim),
            ),
        }
        action = self.observation.get("action")
        if self.action_mode == SIMULATION_MODE:
            observation["action"] = _checked_vectors(
                action,
                name="observation.action",
                expected=(arch.num_frames, robot.action_dim),
            )
            # The model simulates without an instruction; closed-loop clients keep
            # sending theirs.
            self.prompt = ""
        elif action is not None:
            raise ValueError(
                "observation.action is an input of simulation mode only "
                f"(action_mode {SIMULATION_MODE!r})"
            )
        elif not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("UnifoLM-WMA-0 needs one non-empty instruction")
        self.observation = observation

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "unifolm_wma_action"
        super()._set_output_file_name()
