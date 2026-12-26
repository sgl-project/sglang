# SPDX-License-Identifier: Apache-2.0
"""Parsed ``/v1/actions/metadata`` and local request checks.

The parser targets the generic shape built by ``action_metadata`` in the
server's ``action/protocol.py`` (Pi0.5 and similar). Praxis, Cosmos3,
Motubrain2, LingBot-VLA-2.0 and FLUX-3-Action return their own shapes; they
are kept in ``raw`` and not modeled yet.
"""

from __future__ import annotations

from typing import Any

import msgspec
import numpy as np

from sglang_robotics_client.errors import ActionClientError
from sglang_robotics_client.models import Observation, Parameters, RuntimeOptions


class Capabilities(msgspec.Struct, frozen=True, kw_only=True):
    """The server's ``capabilities`` object."""

    realtime_websocket: bool
    openpi_websocket: bool
    cuda_graph: bool
    exact_prefix_cache: bool


class PolicyMetadata(msgspec.Struct, frozen=True, kw_only=True):
    """What the served policy expects and returns."""

    model: str
    model_path: str
    policy_family: str
    image_keys: tuple[str, ...]
    # (height, width) in pixels.
    image_size: tuple[int, int]
    state_dim: int
    action_horizon: int
    # Columns in returned actions; the model computes padded_action_dim internally.
    action_dim: int
    padded_action_dim: int
    default_num_inference_steps: int
    capabilities: Capabilities
    # The decoded payload as received; compared on reconnect.
    raw: dict[str, Any]

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> PolicyMetadata:
        """Parse the metadata JSON or the first WebSocket frame.

        Args:
            payload: Decoded ``/v1/actions/metadata`` body or WS metadata frame.

        Returns:
            The parsed metadata, with the original payload in ``raw``.

        Raises:
            ActionClientError: If the payload is not the generic action metadata shape.
        """
        if not isinstance(payload, dict):
            raise ActionClientError(
                f"Expected metadata dict, got {type(payload).__name__}"
            )
        try:
            inp = payload["input"]
            out = payload["output"]
            defaults = payload["defaults"]
            caps = payload["capabilities"]
            image_size = inp["image_size"]
            if len(image_size) != 2:
                raise ValueError(f"Expected 2-element image_size, got {image_size!r}")
            return cls(
                model=str(payload["model"]),
                model_path=str(payload["model_path"]),
                policy_family=str(payload["policy_family"]),
                image_keys=tuple(str(k) for k in inp["image_keys"]),
                image_size=(int(image_size[0]), int(image_size[1])),
                state_dim=int(inp["state_dim"]),
                action_horizon=int(out["action_horizon"]),
                action_dim=int(out["action_dim"]),
                padded_action_dim=int(out["padded_action_dim"]),
                default_num_inference_steps=int(defaults["num_inference_steps"]),
                capabilities=Capabilities(
                    realtime_websocket=bool(caps["realtime_websocket"]),
                    openpi_websocket=bool(caps["openpi_websocket"]),
                    cuda_graph=bool(caps["cuda_graph"]),
                    exact_prefix_cache=bool(caps["exact_prefix_cache"]),
                ),
                raw=dict(payload),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ActionClientError(f"Malformed metadata payload: {exc}") from exc

    def validate_observation(self, observation: Observation) -> None:
        """Check camera keys, image shapes and dtypes, and state size before sending.

        Raises:
            ValueError: On the first mismatch.
        """
        expected_keys = set(self.image_keys)
        actual_keys = set(observation.images.keys())
        if actual_keys != expected_keys:
            raise ValueError(
                f"Observation image keys {sorted(actual_keys)} do not match "
                f"metadata image_keys {sorted(expected_keys)}"
            )

        expected_h, expected_w = self.image_size
        for key, img in observation.images.items():
            if not isinstance(img, np.ndarray):
                raise ValueError(
                    f"Image {key!r} must be a numpy ndarray, got {type(img).__name__}"
                )
            if img.ndim != 3 or img.shape != (expected_h, expected_w, 3):
                raise ValueError(
                    f"Image {key!r} has shape {img.shape}, expected "
                    f"{(expected_h, expected_w, 3)}"
                )
            if img.dtype != np.uint8:
                raise ValueError(f"Image {key!r} has dtype {img.dtype}, expected uint8")

        if not isinstance(observation.state, np.ndarray):
            raise ValueError(
                f"Observation state must be a numpy ndarray, got "
                f"{type(observation.state).__name__}"
            )
        if observation.state.ndim != 1 or observation.state.shape[0] != self.state_dim:
            raise ValueError(
                f"Observation state has shape {observation.state.shape}, expected "
                f"({self.state_dim},)"
            )
        if not np.all(np.isfinite(observation.state)):
            raise ValueError("Observation state contains non-finite values")

        if observation.noise is not None:
            expected_noise_shape = (self.action_horizon, self.padded_action_dim)
            if (
                not isinstance(observation.noise, np.ndarray)
                or observation.noise.shape != expected_noise_shape
            ):
                raise ValueError(
                    f"Observation noise has shape "
                    f"{getattr(observation.noise, 'shape', None)}, expected "
                    f"{expected_noise_shape}"
                )

    def validate_request(
        self, *, parameters: Parameters, runtime: RuntimeOptions
    ) -> None:
        """Check model-agnostic request options before sending.

        Policy-specific fields in ``extra`` (such as Pi0.5 ``rtc_guidance`` or
        Motubrain2 ``rtc``) are validated by the server.

        Raises:
            ValueError: On the first invalid option.
        """
        if runtime.deadline_ms is not None and runtime.deadline_ms <= 0:
            raise ValueError("runtime.deadline_ms must be > 0")
