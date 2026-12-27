# SPDX-License-Identifier: Apache-2.0
"""Request validation for Dexmal DM1-Flash action policy endpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_CONTROLS,
    DM1_FLASH_MAX_INFERENCE_STEPS,
    DM1_FLASH_MODES,
    DM1_FLASH_ROBOTS,
    dm1_flash_default_joint_units,
    dm1_flash_resolve_joint_units,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_robot_cameras as robot_cameras,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_robot_width as robot_width,
)
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.runtime.ipc.shared_frames import SharedFrame


def _parse_bool_flag(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off", ""):
            return False
    raise ValueError(f"DM1-Flash {name} must be a boolean, got {value!r}")


def _normalize_mode(value: str) -> str:
    mode = value.strip().lower()
    if mode == "nocot":
        return "no_cot"
    if mode not in DM1_FLASH_MODES:
        raise ValueError(
            f"DM1-Flash mode must be one of {DM1_FLASH_MODES}, got {value!r}"
        )
    return mode


def _rgb_uint8_frame(value: Any, camera: str) -> np.ndarray:
    if isinstance(value, SharedFrame):
        # Already RGB uint8. A conversion would drop the SharedFrame type, and
        # pickling would then copy the pixels.
        return value
    if isinstance(value, Image.Image):
        return np.asarray(value.convert("RGB"), dtype=np.uint8)
    frame = np.asarray(value)
    if frame.ndim != 3 or not frame.size:
        raise ValueError(f"{camera} must be a nonempty RGB frame")
    if frame.shape[-1] != 3 and frame.shape[0] == 3:
        frame = np.moveaxis(frame, 0, -1)
    if frame.shape[-1] != 3:
        raise ValueError(f"{camera} must have three RGB channels")
    if frame.dtype == np.uint8:
        return np.ascontiguousarray(frame)
    if frame.dtype.kind in "iu" and frame.min() >= 0 and frame.max() <= 255:
        return np.ascontiguousarray(frame.astype(np.uint8))
    if (
        frame.dtype.kind == "f"
        and np.isfinite(frame).all()
        and frame.min() >= 0.0
        and frame.max() <= 1.0
    ):
        return np.ascontiguousarray(np.rint(frame * 255.0).astype(np.uint8))
    raise ValueError(
        f"{camera} pixels must be uint8 in [0, 255] or finite floats in [0, 1]"
    )


def _finite_1d(value: Any, width: int, name: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"DM1-Flash {name} is required")
    arr = np.asarray(value)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (width,) or arr.dtype.kind not in "fiu":
        raise ValueError(
            f"DM1-Flash {name} must be numeric with shape ({width},), got {arr.shape}"
        )
    out = arr.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ValueError(f"DM1-Flash {name} must contain finite values")
    return out


def _finite_noise(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != (50, 64) or arr.dtype.kind not in "fiu":
        raise ValueError(
            f"DM1-Flash noise must be numeric with shape (50, 64), got {arr.shape}"
        )
    out = arr.astype(np.float32, copy=False)
    if not np.isfinite(out).all():
        raise ValueError("DM1-Flash noise must contain finite FP32 values")
    return out


@dataclass
class DM1FlashSamplingParams(ActionSamplingParams):
    images: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    state: Any = field(default=None, metadata={"batch_sig_exclude": True})
    noise: Any = field(default=None, metadata={"batch_sig_exclude": True})
    observation: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    action_horizon: int | None = None
    action_dim: int | None = None
    output_format: str = "list"
    return_timing: bool = True
    enable_cuda_graph: bool = True

    mode: str | None = None
    robot: str | None = None
    control: str | None = None
    state_space: str | None = None
    max_cot_tokens: int | None = None

    def _validate(self) -> None:
        super()._validate()
        if isinstance(self.seed, list) or self.seed >= 2**64:
            raise ValueError("DM1-Flash requires one integer seed in [0, 2**64)")
        if self.num_outputs_per_prompt != 1:
            raise ValueError(
                "DM1-Flash accepts one observation and returns one action chunk"
            )
        if self.output_format not in ("list", "numpy"):
            raise ValueError("DM1-Flash output_format must be 'list' or 'numpy'")
        if self.num_inference_steps > DM1_FLASH_MAX_INFERENCE_STEPS:
            raise ValueError(
                f"DM1-Flash num_inference_steps must be in "
                f"[1, {DM1_FLASH_MAX_INFERENCE_STEPS}], got {self.num_inference_steps!r}"
            )

    def _adjust(self, server_args: Any) -> None:
        super()._adjust(server_args)
        config = server_args.pipeline_config
        if self.observation is not None and not isinstance(self.observation, dict):
            raise ValueError("DM1-Flash observation must be a mapping")
        obs = dict(self.observation or {})

        enable_cot_raw = obs.get("enable_cot")
        enable_cot_flag = (
            _parse_bool_flag(enable_cot_raw, "enable_cot")
            if enable_cot_raw is not None
            else False
        )
        raw_mode = (
            self.mode or obs.get("mode") or ("cot" if enable_cot_flag else "no_cot")
        )
        mode = _normalize_mode(str(raw_mode))
        if mode == "cot" and not config.enable_cot:
            raise ValueError(
                "DM1-Flash CoT mode is disabled in this server configuration"
            )
        self.mode = mode

        robot = (
            str(self.robot or obs.get("robot") or config.default_robot).strip().lower()
        )
        if robot not in DM1_FLASH_ROBOTS:
            raise ValueError(
                f"Unknown DM1-Flash robot {robot!r}, expected one of {DM1_FLASH_ROBOTS}"
            )
        self.robot = robot

        control = (
            str(self.control or obs.get("control") or config.default_control)
            .strip()
            .lower()
        )
        if control not in DM1_FLASH_CONTROLS:
            raise ValueError(
                f"Unknown DM1-Flash control {control!r}, expected one of {DM1_FLASH_CONTROLS}"
            )
        self.control = control

        default_space = "eef" if control == "eef" else "joint"
        state_space = (
            str(self.state_space or obs.get("state_space") or default_space)
            .strip()
            .lower()
        )
        if state_space not in DM1_FLASH_CONTROLS:
            raise ValueError(
                f"Unknown DM1-Flash state_space {state_space!r}, expected one of {DM1_FLASH_CONTROLS}"
            )
        if control == "joint" and state_space != "joint":
            raise ValueError("DM1-Flash joint output requires measured joint feedback")
        if control == "eef" and state_space != "eef":
            raise ValueError("DM1-Flash eef output requires measured eef feedback")
        self.state_space = state_space

        max_cot = (
            self.max_cot_tokens
            if self.max_cot_tokens is not None
            else obs.get("max_cot_tokens")
        )
        if max_cot is None:
            max_cot = config.max_cot_tokens
        if (
            isinstance(max_cot, bool)
            or not isinstance(max_cot, int)
            or not (1 <= max_cot <= config.max_cot_tokens)
        ):
            raise ValueError(
                f"max_cot_tokens must be an integer in [1, {config.max_cot_tokens}]"
            )
        self.max_cot_tokens = max_cot

        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("DM1-Flash requires a nonempty task instruction")
        if len(self.prompt.strip()) > 4096:
            raise ValueError("DM1-Flash task instruction exceeds 4096 characters")
        if "<|" in self.prompt or "<reference_image_object>" in self.prompt:
            raise ValueError("DM1-Flash instruction contains a reserved control marker")
        from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import (
            normalize_task_body,
        )

        normalize_task_body(self.prompt)

        if self.action_horizon not in (None, config.action_horizon):
            raise ValueError(
                f"DM1-Flash action_horizon must be {config.action_horizon}"
            )
        if self.action_dim not in (None, config.action_dim):
            raise ValueError(f"DM1-Flash padded action_dim must be {config.action_dim}")

        expected_state_dim = robot_width(robot, state_space)
        self.state = _finite_1d(self.state, expected_state_dim, "state")
        if self.noise is not None:
            self.noise = _finite_noise(self.noise)

        resolved_units, resolved_cal = dm1_flash_resolve_joint_units(
            robot,
            state_space,
            obs.get("joint_units"),
            obs.get("calibration"),
        )
        obs["joint_units"] = resolved_units
        obs["calibration"] = resolved_cal

        raw_step = obs.get("current_action_step", 0)
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
            raise ValueError("current_action_step must be a non-negative integer")
        obs["current_action_step"] = raw_step

        yam_joint_values = obs.get("yam_joint_values")
        yam_vals: list[float] | None = None
        if yam_joint_values is not None:
            if robot != "yam":
                raise ValueError("yam_joint_values is only supported for robot 'yam'")
            yam_vals = _finite_1d(yam_joint_values, 14, "yam_joint_values").tolist()
            obs["yam_joint_values"] = yam_vals

        for flag_name in (
            "franka_rpy",
            "include_joint_commands",
            "include_ik_diagnostics",
            "include_history_diagnostics",
            "so101_eef_joint",
        ):
            raw_flag = obs.get(flag_name)
            obs[flag_name] = (
                _parse_bool_flag(raw_flag, flag_name) if raw_flag is not None else False
            )
        franka_rpy = obs["franka_rpy"]

        if obs["include_joint_commands"] and not (
            control == "tcp" and state_space == "joint"
        ):
            raise ValueError(
                "include_joint_commands requires control 'tcp' with state_space 'joint'"
            )

        raw_history_steps = obs.get("history_steps")
        if raw_history_steps is not None:
            if not isinstance(raw_history_steps, list) or any(
                isinstance(s, bool) or not isinstance(s, int) or s < 0
                for s in raw_history_steps
            ):
                raise ValueError(
                    "history_steps must be a list of non-negative integers"
                )
            obs["history_steps"] = list(raw_history_steps)

        from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_geometry import (
            RobotObservation,
        )

        RobotObservation(
            robot,
            self.state.tolist(),
            state_space,
            control,
            joint_units=resolved_units,
            calibration=resolved_cal,
            franka_rpy=franka_rpy,
            yam_joint_values=yam_vals,
        )

        expected_cameras = robot_cameras(robot)
        raw_images = self.images if isinstance(self.images, dict) else {}
        if not raw_images and isinstance(obs.get("images"), dict):
            raw_images = obs["images"]
        if not isinstance(raw_images, dict):
            raise ValueError(
                "DM1-Flash images must be a mapping from camera name to RGB image"
            )
        frames: dict[str, np.ndarray] = {}
        for key, value in raw_images.items():
            if not isinstance(key, str):
                raise ValueError("DM1-Flash camera names must be strings")
            camera = key.removeprefix("observation.images.")
            if camera not in expected_cameras:
                raise ValueError(
                    f"Unknown camera {key!r} for robot {robot!r}, expected {expected_cameras}"
                )
            if camera in frames:
                raise ValueError(f"Duplicate camera {camera!r}")
            frames[camera] = _rgb_uint8_frame(value, camera)
        if tuple(k for k in expected_cameras if k in frames) != expected_cameras:
            missing = [c for c in expected_cameras if c not in frames]
            raise ValueError(f"Missing required camera(s) for {robot}: {missing}")
        self.images = {cam: frames[cam] for cam in expected_cameras}

        raw_history = obs.get("history_frames")
        normalized_history: dict[str, list[tuple[int, np.ndarray]]] = {}
        if raw_history is not None:
            if not isinstance(raw_history, dict):
                raise ValueError(
                    "history_frames must map camera names to lists of (step, image)"
                )
            history_by_cam: dict[str, list[tuple[int, np.ndarray]]] = {}
            for key, entries in raw_history.items():
                if not isinstance(key, str):
                    raise ValueError("DM1-Flash history camera names must be strings")
                cam = key.removeprefix("observation.images.")
                if cam not in expected_cameras:
                    raise ValueError(
                        f"Unknown history camera {key!r} for robot {robot!r}, expected {expected_cameras}"
                    )
                if cam in history_by_cam:
                    raise ValueError(f"Duplicate history camera {cam!r}")
                if not isinstance(entries, list) or len(entries) > 16:
                    raise ValueError(
                        f"history_frames[{key!r}] must contain at most 16 entries"
                    )
                norm_entries = []
                for entry in entries:
                    if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                        raise ValueError(
                            "history_frames entries must be (step, image) pairs"
                        )
                    step, img = entry
                    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                        raise ValueError(
                            "history frame step must be a non-negative integer"
                        )
                    norm_entries.append((step, _rgb_uint8_frame(img, f"{cam}_history")))
                history_by_cam[cam] = norm_entries
            normalized_history = {
                cam: history_by_cam.get(cam, []) for cam in expected_cameras
            }
        obs["history_frames"] = normalized_history
        self.observation = obs

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        obs = dict(self.observation or {})
        extra["vla"] = {
            "observation": {
                "prompt": self.prompt,
                "images": self.images,
                "state": self.state,
                "noise": self.noise,
                "mode": self.mode,
                "robot": self.robot,
                "control": self.control,
                "state_space": self.state_space,
                "joint_units": obs.get(
                    "joint_units",
                    dm1_flash_default_joint_units(
                        self.robot or "piperx", self.state_space or "joint"
                    ),
                ),
                "calibration": obs.get("calibration"),
                "franka_rpy": bool(obs.get("franka_rpy", False)),
                "yam_joint_values": obs.get("yam_joint_values"),
                "include_joint_commands": bool(
                    obs.get("include_joint_commands", False)
                ),
                "include_ik_diagnostics": bool(
                    obs.get("include_ik_diagnostics", False)
                ),
                "include_history_diagnostics": bool(
                    obs.get("include_history_diagnostics", False)
                ),
                "so101_eef_joint": bool(obs.get("so101_eef_joint", False)),
                "history_frames": obs.get("history_frames", {}),
                "history_steps": obs.get("history_steps", []),
                "current_action_step": int(obs.get("current_action_step", 0)),
                "max_cot_tokens": self.max_cot_tokens,
            },
            "options": {
                "return_timing": self.return_timing,
                "output_format": self.output_format,
                "enable_cuda_graph": self.enable_cuda_graph,
            },
        }
        return extra
