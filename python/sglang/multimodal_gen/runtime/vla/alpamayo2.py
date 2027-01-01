# SPDX-License-Identifier: Apache-2.0
# Adapted from NVlabs/alpamayo2 (Apache-2.0):
# https://github.com/NVlabs/alpamayo2/tree/main/src/alpamayo2_super
"""Inputs and trajectory math of NVIDIA Alpamayo 2 Super.

The prompt, the history-trajectory tokens and the unicycle action space follow
the released inference path (``Alpamayo2Super.sample_trajectories_from_data``)
so the served model sees the token ids and produces the trajectories that the
reference runner does.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

SPECIAL_TOKEN_KEYS = (
    "prompt_start",
    "prompt_end",
    "image_start",
    "image_pre_tkn",
    "image_end",
    "traj_history_start",
    "traj_history_pre_tkn",
    "traj_history_end",
    "cot_start",
    "cot_end",
    "meta_action_start",
    "meta_action_end",
    "traj_future_start",
    "traj_future_pre_tkn",
    "traj_future_end",
    "traj_history",
    "traj_future",
    "image_pad",
    "vectorized_wm",
    "vectorized_wm_start",
    "vectorized_wm_end",
    "vectorized_wm_pre_tkn",
    "route_start",
    "route_pad",
    "route_end",
    "question_start",
    "question_end",
    "answer_start",
    "answer_end",
)
SPECIAL_TOKENS = {key: f"<|{key}|>" for key in SPECIAL_TOKEN_KEYS}

# Camera order of the training data; the prompt lists cameras by this index.
CAMERA_NAMES = (
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_tele_30fov",
    "camera_rear_right_70fov",
    "camera_front_tele_30fov",
)
CAMERA_DISPLAY_NAMES = {
    "camera_cross_left_120fov": "Front left camera",
    "camera_cross_right_120fov": "Front right camera",
    "camera_front_wide_120fov": "Front camera",
    "camera_front_tele_30fov": "Front telephoto camera",
    "camera_rear_left_70fov": "Rear left camera",
    "camera_rear_tele_30fov": "Rear camera",
    "camera_rear_right_70fov": "Rear right camera",
}
SYSTEM_PROMPT = "You are a driving assistant that generates safe and accurate actions."
USER_PROMPT = (
    "output the chain-of-thought reasoning of the driving process, "
    "then output the future trajectory."
)
HISTORY_WAYPOINTS = 16


def build_alpamayo2_tokenizer(
    model_path: str, history_vocab_size: int, future_vocab_size: int
):
    """The checkpoint tokenizer plus the trajectory and section tokens."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, fix_mistral_regex=True)
    tokenizer.add_tokens([f"<i{i}>" for i in range(history_vocab_size)])
    tokenizer.add_tokens(
        [f"<i{i + history_vocab_size}>" for i in range(future_vocab_size)]
    )
    tokenizer.add_tokens(list(SPECIAL_TOKENS.values()), special_tokens=True)
    return tokenizer


def validate_trajectory_token_ids(tokenizer, traj_ids: Mapping[str, int]) -> None:
    """The ids the checkpoint was trained with must match the built tokenizer."""
    expected = {
        "history_pad": SPECIAL_TOKENS["traj_history"],
        "future_pad": SPECIAL_TOKENS["traj_future"],
        "history_start": SPECIAL_TOKENS["traj_history_start"],
        "future_start": SPECIAL_TOKENS["traj_future_start"],
        "history_end": SPECIAL_TOKENS["traj_history_end"],
        "future_end": SPECIAL_TOKENS["traj_future_end"],
        "history_id0": "<i0>",
    }
    for name, token in expected.items():
        token_id = tokenizer.convert_tokens_to_ids(token)
        if name in traj_ids and int(traj_ids[name]) != token_id:
            raise ValueError(
                f"Alpamayo 2 tokenizer maps {token} to {token_id}, "
                f"but the checkpoint expects {traj_ids[name]}"
            )


def build_messages(
    camera_frames: Sequence[tuple[str, Sequence[Any]]],
    *,
    num_history_tokens: int,
    include_camera_ids: bool = True,
    include_frame_nums: bool = True,
) -> list[dict[str, Any]]:
    """System + user turns of the CoT-then-trajectory generation prompt."""
    content: list[dict[str, Any]] = []
    for camera, frames in camera_frames:
        if include_camera_ids:
            content.append(
                {"type": "text", "text": f"{CAMERA_DISPLAY_NAMES[camera]}: "}
            )
        for frame_idx, frame in enumerate(frames):
            if include_frame_nums:
                content.append({"type": "text", "text": f"frame {frame_idx} "})
            content.append({"type": "image", "image": frame})
    content.append(
        {
            "type": "text",
            "text": SPECIAL_TOKENS["traj_history_start"]
            + SPECIAL_TOKENS["traj_history"] * num_history_tokens
            + SPECIAL_TOKENS["traj_history_end"],
        }
    )
    content.append({"type": "text", "text": USER_PROMPT})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def encode_history_tokens(
    history_xyz: torch.Tensor,
    *,
    num_bins: int = 1000,
    xyz_min: tuple[float, float, float] = (-4.0, -4.0, -10.0),
    xyz_max: tuple[float, float, float] = (4.0, 4.0, 10.0),
    pad_origin_at_beginning: bool = True,
) -> torch.Tensor:
    """Quantized per-step deltas of the ego history, ``[B, T, 3] -> [B, n]``."""
    xyz = history_xyz
    if pad_origin_at_beginning:
        xyz = torch.nn.functional.pad(xyz, [0, 0, 1, 0, 0, 0])
    xyz = xyz[:, 1:] - xyz[:, :-1]
    low = torch.tensor(xyz_min, dtype=xyz.dtype, device=xyz.device)
    high = torch.tensor(xyz_max, dtype=xyz.dtype, device=xyz.device)
    xyz = (xyz - low) / (high - low)
    xyz = (xyz * (num_bins - 1)).round().long().clamp(0, num_bins - 1)
    return xyz.flatten(1)


def fill_history_tokens(
    input_ids: torch.Tensor, history_ids: torch.Tensor, pad_id: int
) -> torch.Tensor:
    """Write each row's history ids into its ``<|traj_history|>`` placeholders."""
    mask = input_ids == pad_id
    counts = mask.sum(dim=1)
    if (counts != history_ids.shape[1]).any():
        raise ValueError(
            f"prompt holds {counts.tolist()} history placeholders, "
            f"expected {history_ids.shape[1]}"
        )
    return input_ids.masked_scatter(mask, history_ids)


_AXIS_LABEL = re.compile(r"(?:Longitudinal|Lateral|Lane)\s*:")


def split_reasoning(text: str) -> tuple[str, str]:
    """Split a generation into its chain of causation and its meta action."""
    text = text.split(SPECIAL_TOKENS["traj_future_start"], 1)[0]
    text = text.split("<|im_end|>", 1)[0].strip()
    match = _AXIS_LABEL.search(text)
    if match is None:
        return text, ""
    return text[: match.start()].rstrip(), text[match.start() :].lstrip()


# --------------------------------------------------------------------------
# Unicycle action space (acceleration, curvature) used by the action expert.


def _round_2pi(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def _unwrap_angle(phi: torch.Tensor) -> torch.Tensor:
    d = _round_2pi(torch.diff(phi, dim=-1))
    return torch.cat([phi[..., :1], phi[..., :1] + torch.cumsum(d, dim=-1)], dim=-1)


def _third_order_dtd(
    n: int, lead: tuple[int, ...], lam: float, dt: float, *, device, dtype
) -> torch.Tensor:
    d = torch.zeros(*lead, max(n - 3, 0), n, dtype=dtype, device=device)
    rows = torch.arange(max(n - 3, 0), device=device)
    d[..., rows, rows] = -1.0
    d[..., rows, rows + 1] = 3.0
    d[..., rows, rows + 2] = -3.0
    d[..., rows, rows + 3] = 1.0
    weights = torch.ones(*lead, max(n - 3, 0), dtype=dtype, device=device)
    return (lam / dt**6) * torch.einsum("...ij,...ik->...jk", d * weights[..., None], d)


def _speed_from_history(
    dxy: torch.Tensor, theta: torch.Tensor, dt: float, lam: float, ridge: float
) -> torch.Tensor:
    """Least-squares speeds from trapezoidal position steps (no v0 anchor)."""
    *lead, n, _ = dxy.shape
    device, dtype = dxy.device, dxy.dtype
    rhs_data = (2 / dt * dxy).flatten(start_dim=-2)
    a = torch.zeros(*lead, 2 * n, n + 1, dtype=dtype, device=device)
    cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
    cos_rows = 2 * torch.arange(n, device=device)
    sin_rows = cos_rows + 1
    cols = torch.arange(n, device=device)
    a[..., cos_rows, cols] = cos_theta[..., :-1]
    a[..., cos_rows, cols + 1] = cos_theta[..., 1:]
    a[..., sin_rows, cols] = sin_theta[..., :-1]
    a[..., sin_rows, cols + 1] = sin_theta[..., 1:]
    ata = torch.einsum("...ij,...ik->...jk", a, a)
    rhs = torch.einsum("...ij,...i->...j", a, rhs_data)
    lhs = (
        ata
        + _third_order_dtd(n + 1, tuple(lead), lam, dt, device=device, dtype=dtype)
        + ridge
        * torch.eye(n + 1, dtype=dtype, device=device).expand(*lead, n + 1, n + 1)
    )
    chol = torch.linalg.cholesky(lhs)
    return torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)


@dataclass(frozen=True)
class UnicycleActionSpace:
    """Normalized (acceleration, curvature) per 0.1 s step -> ego trajectory."""

    accel_mean: float = 0.0
    accel_std: float = 1.0
    curvature_mean: float = 0.0
    curvature_std: float = 1.0
    dt: float = 0.1
    n_waypoints: int = 64
    v_lambda: float = 1e-6
    v_ridge: float = 1e-4

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> UnicycleActionSpace:
        target = str(config.get("_target_", ""))
        if not target.endswith("UnicycleAccelCurvatureActionSpace"):
            raise NotImplementedError(f"Alpamayo 2 action space {target!r}")
        return cls(
            accel_mean=float(config.get("accel_mean", 0.0)),
            accel_std=float(config.get("accel_std", 1.0)),
            curvature_mean=float(config.get("curvature_mean", 0.0)),
            curvature_std=float(config.get("curvature_std", 1.0)),
            dt=float(config.get("dt", 0.1)),
            n_waypoints=int(config.get("n_waypoints", 64)),
            v_lambda=float(config.get("v_lambda", 1e-6)),
            v_ridge=float(config.get("v_ridge", 1e-4)),
        )

    def rounded_to(self, dtype: torch.dtype) -> UnicycleActionSpace:
        """The release builds these statistics as buffers in the model dtype."""
        from dataclasses import replace

        def r(value: float) -> float:
            return float(torch.tensor(value, dtype=dtype).item())

        return replace(
            self,
            accel_mean=r(self.accel_mean),
            accel_std=r(self.accel_std),
            curvature_mean=r(self.curvature_mean),
            curvature_std=r(self.curvature_std),
        )

    @property
    def dims(self) -> tuple[int, int]:
        return (self.n_waypoints, 2)

    def current_speed(
        self, history_xyz: torch.Tensor, history_rot: torch.Tensor
    ) -> torch.Tensor:
        dxy = history_xyz[..., 1:, :2] - history_xyz[..., :-1, :2]
        theta = _unwrap_angle(
            torch.atan2(history_rot[..., 1, 0], history_rot[..., 0, 0])
        )
        speed = _speed_from_history(dxy, theta, self.dt, self.v_lambda, self.v_ridge)
        return speed[..., -1]

    def action_to_trajectory(
        self,
        action: torch.Tensor,
        history_xyz: torch.Tensor,
        history_rot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``action [..., N, 2]`` -> future ``xyz [..., N, 3]``, ``rot [..., N, 3, 3]``."""
        accel = action[..., 0] * self.accel_std + self.accel_mean
        kappa = action[..., 1] * self.curvature_std + self.curvature_mean
        v0 = self.current_speed(history_xyz, history_rot)
        dt = self.dt
        velocity = torch.cat(
            [v0.unsqueeze(-1), v0.unsqueeze(-1) + torch.cumsum(accel * dt, dim=-1)],
            dim=-1,
        )
        yaw0 = torch.zeros_like(v0).unsqueeze(-1)
        theta = torch.cat(
            [
                yaw0,
                yaw0
                + torch.cumsum(kappa * velocity[..., :-1] * dt, dim=-1)
                + torch.cumsum(kappa * accel * (0.5 * dt**2), dim=-1),
            ],
            dim=-1,
        )
        half_dt = 0.5 * dt
        x = torch.cumsum(
            velocity[..., :-1] * torch.cos(theta[..., :-1]) * half_dt, dim=-1
        ) + torch.cumsum(
            velocity[..., 1:] * torch.cos(theta[..., 1:]) * half_dt, dim=-1
        )
        y = torch.cumsum(
            velocity[..., :-1] * torch.sin(theta[..., :-1]) * half_dt, dim=-1
        ) + torch.cumsum(
            velocity[..., 1:] * torch.sin(theta[..., 1:]) * half_dt, dim=-1
        )
        xyz = torch.zeros(
            *history_xyz.shape[:-2],
            self.n_waypoints,
            3,
            device=history_xyz.device,
            dtype=history_xyz.dtype,
        )
        xyz[..., 0] = x
        xyz[..., 1] = y
        xyz[..., 2] = history_xyz[..., -1:, 2]
        yaw = theta[..., 1:]
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        zeros, ones = torch.zeros_like(yaw), torch.ones_like(yaw)
        rot = torch.stack(
            [
                torch.stack([cos_yaw, -sin_yaw, zeros], dim=-1),
                torch.stack([sin_yaw, cos_yaw, zeros], dim=-1),
                torch.stack([zeros, zeros, ones], dim=-1),
            ],
            dim=-2,
        )
        return xyz, rot


# --------------------------------------------------------------------------
# Request decoding.


def _as_float_array(value: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(value, Mapping):
        data = value.get("values", value.get("data"))
        array = np.asarray(data, dtype=np.float64)
        if value.get("shape") is not None:
            array = array.reshape(tuple(value["shape"]))
    elif isinstance(value, torch.Tensor):
        array = value.detach().cpu().double().numpy()
    else:
        array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        squeezed = (
            array.reshape(-1, *shape[1:]) if array.size == math.prod(shape) else None
        )
        if squeezed is None or squeezed.shape != shape:
            raise ValueError(
                f"{name} must have shape {list(shape)}, got {list(array.shape)}"
            )
        array = squeezed
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array.astype(np.float32)


def _frame_to_chw_uint8(frame: Any, name: str) -> torch.Tensor:
    import base64
    import io

    from PIL import Image

    if isinstance(frame, Mapping):
        data = frame.get("b64_json") or frame.get("base64")
        if data is None:
            raise ValueError(f"{name} frames given as objects need b64_json")
        if isinstance(data, str) and data.startswith("data:"):
            data = data.split(",", 1)[1]
        frame = Image.open(io.BytesIO(base64.b64decode(data)))
    elif isinstance(frame, (list, tuple)):
        frame = np.asarray(frame, dtype=np.uint8)
    if isinstance(frame, Image.Image):
        frame = np.asarray(frame.convert("RGB"))
    if isinstance(frame, torch.Tensor):
        tensor = frame.detach().cpu()
    else:
        array = np.asarray(frame)
        if array.dtype != np.uint8:
            raise ValueError(f"{name} frames must be uint8 RGB images")
        tensor = torch.from_numpy(np.ascontiguousarray(array))
    if tensor.dtype != torch.uint8 or tensor.ndim != 3:
        raise ValueError(f"{name} frames must be uint8 images with 3 dims")
    if tensor.shape[-1] == 3 and tensor.shape[0] != 3:
        tensor = tensor.permute(2, 0, 1)
    if tensor.shape[0] != 3:
        raise ValueError(f"{name} frames must have 3 color channels")
    return tensor.contiguous()


@dataclass
class Alpamayo2Observation:
    """One driving scene: per-camera frames plus the ego history."""

    cameras: list[str]
    frames: torch.Tensor  # [num_cameras, num_frames, 3, H, W] uint8
    history_xyz: torch.Tensor  # [T, 3] float32, ego frame at t0
    history_rot: torch.Tensor  # [T, 3, 3] float32


def parse_observation(
    observation: Mapping[str, Any], *, num_frames: int | None = None
) -> Alpamayo2Observation:
    """Validate a request observation.

    ``images`` maps camera names (``camera_front_wide_120fov``, ...) to that
    camera's frames, oldest first. ``ego_history_xyz`` ``[16, 3]`` and
    ``ego_history_rot`` ``[16, 3, 3]`` hold the ego poses at 10 Hz, expressed
    in the ego frame at the latest step.
    """
    images = observation.get("images")
    if not isinstance(images, Mapping) or not images:
        raise ValueError("observation.images must map camera names to frames")
    unknown = sorted(set(images) - set(CAMERA_NAMES))
    if unknown:
        raise ValueError(
            f"unknown cameras {unknown}; expected names from {list(CAMERA_NAMES)}"
        )
    cameras = [name for name in CAMERA_NAMES if name in images]
    stacks = []
    for camera in cameras:
        frames = images[camera]
        if isinstance(frames, np.ndarray) and frames.ndim == 4:
            frames = list(frames)
        if not isinstance(frames, (list, tuple)) or not frames:
            raise ValueError(f"{camera} must hold a list of frames")
        if num_frames is not None and len(frames) != num_frames:
            raise ValueError(
                f"{camera} must hold {num_frames} frames, got {len(frames)}"
            )
        stacks.append(
            torch.stack([_frame_to_chw_uint8(frame, camera) for frame in frames])
        )
    shapes = {tuple(stack.shape) for stack in stacks}
    if len(shapes) != 1:
        raise ValueError(
            f"all cameras must hold frames of one size, got {sorted(shapes)}"
        )
    if "ego_history_xyz" not in observation or "ego_history_rot" not in observation:
        raise ValueError("observation needs ego_history_xyz and ego_history_rot")
    history_xyz = _as_float_array(
        observation["ego_history_xyz"], "ego_history_xyz", (HISTORY_WAYPOINTS, 3)
    )
    history_rot = _as_float_array(
        observation["ego_history_rot"], "ego_history_rot", (HISTORY_WAYPOINTS, 3, 3)
    )
    return Alpamayo2Observation(
        cameras=cameras,
        frames=torch.stack(stacks),
        history_xyz=torch.from_numpy(history_xyz),
        history_rot=torch.from_numpy(history_rot),
    )


class Alpamayo2InputProcessor:
    """Observation -> token ids, pixel patches and image grids for the VLM."""

    def __init__(self, model_path: str, checkpoint_config: Mapping[str, Any]):
        from transformers import AutoProcessor

        self.config = checkpoint_config
        history_cfg = dict(checkpoint_config.get("hist_traj_tokenizer_cfg") or {})
        if history_cfg.get("predict_yaw", False):
            raise NotImplementedError("Alpamayo 2 history tokens with yaw")
        self.history_pad_origin = bool(history_cfg.get("pad_origin_at_beginning", True))
        self.history_bins = int(history_cfg.get("num_bins", 1000))
        self.history_min = tuple(history_cfg.get("ego_xyz_min", (-4, -4, -10)))
        self.history_max = tuple(history_cfg.get("ego_xyz_max", (4, 4, 10)))
        self.num_history_tokens = int(checkpoint_config["tokens_per_history_traj"])
        self.traj_ids = dict(checkpoint_config["traj_ids"])
        self.include_camera_ids = bool(
            checkpoint_config.get("include_camera_ids", True)
        )
        self.include_frame_nums = (
            checkpoint_config.get("frame_label", "frame_num") == "frame_num"
        )
        if checkpoint_config.get("token_layout", "camera_ts") != "camera_ts":
            raise NotImplementedError("Alpamayo 2 token layouts other than camera_ts")
        if checkpoint_config.get("encode_as_video", False):
            raise NotImplementedError("Alpamayo 2 checkpoints that encode video")

        self.tokenizer = build_alpamayo2_tokenizer(
            model_path,
            int(checkpoint_config["history_vocab_size"]),
            int(checkpoint_config["future_vocab_size"]),
        )
        validate_trajectory_token_ids(self.tokenizer, self.traj_ids)
        processor_kwargs: dict[str, Any] = {"fix_mistral_regex": True}
        for name in ("min_pixels", "max_pixels"):
            if checkpoint_config.get(name) is not None:
                processor_kwargs[name] = int(checkpoint_config[name])
        self.processor = AutoProcessor.from_pretrained(model_path, **processor_kwargs)
        self.processor.tokenizer = self.tokenizer

    def __call__(self, observation: Alpamayo2Observation) -> dict[str, torch.Tensor]:
        frames = observation.frames
        messages = build_messages(
            list(zip(observation.cameras, frames)),
            num_history_tokens=self.num_history_tokens,
            include_camera_ids=self.include_camera_ids,
            include_frame_nums=self.include_frame_nums,
        )
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            add_vision_id=False,
        )
        # The reference feeds [0, 1] floats and skips the processor's rescale.
        images = frames.flatten(0, 1).float() / 255.0
        encoded = self.processor(
            text=text,
            images=images,
            videos=None,
            padding=False,
            return_tensors="pt",
            do_rescale=False,
        )
        history = encode_history_tokens(
            observation.history_xyz[None],
            num_bins=self.history_bins,
            xyz_min=self.history_min,
            xyz_max=self.history_max,
            pad_origin_at_beginning=self.history_pad_origin,
        )
        input_ids = fill_history_tokens(
            encoded["input_ids"],
            history + int(self.traj_ids["history_id0"]),
            int(self.traj_ids["history_pad"]),
        )
        return {
            "input_ids": input_ids,
            "pixel_values": encoded["pixel_values"],
            "image_grid_thw": encoded["image_grid_thw"],
        }

    def decode_reasoning(self, token_ids: Sequence[int]) -> dict[str, str]:
        text = self.tokenizer.decode(list(token_ids), skip_special_tokens=False)
        cot, meta_action = split_reasoning(text)
        return {"cot": cot, "meta_action": meta_action}
