# SPDX-License-Identifier: Apache-2.0
"""Translation between the typed models and the server's dict payloads.

Request shapes mirror ``_action_request_to_observation`` and
``_build_action_model_sampling_params`` in the server's ``action/protocol.py``;
reply shapes mirror ``action_generation_response`` and ``action_raw_response``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sglang_robotics_client.errors import ActionClientError
from sglang_robotics_client.models import (
    ActionResult,
    Observation,
    Parameters,
    ResponseFormat,
    RuntimeOptions,
    ServerTiming,
)


def build_envelope_request(
    *,
    observation: Observation,
    parameters: Parameters,
    runtime: RuntimeOptions,
    request_id: str,
    response_format: ResponseFormat,
) -> dict[str, Any]:
    """Payload for ``POST /v1/actions/generations`` and ``WS /v1/actions/realtime``."""
    # output_format="numpy" keeps actions as one ndarray instead of nested lists.
    obs_dict: dict[str, Any] = {
        **observation.extra,
        "images": dict(observation.images),
        "state": observation.state,
    }
    if observation.noise is not None:
        obs_dict["noise"] = observation.noise
    if observation.session_id is not None:
        obs_dict["session_id"] = observation.session_id

    params_dict: dict[str, Any] = dict(parameters.extra)
    if parameters.num_inference_steps is not None:
        params_dict["num_inference_steps"] = parameters.num_inference_steps
    if parameters.action_horizon is not None:
        params_dict["action_horizon"] = parameters.action_horizon
    if parameters.seed is not None:
        params_dict["seed"] = parameters.seed

    runtime_dict: dict[str, Any] = {
        "response_format": response_format,
        "output_format": "numpy",
    }
    if runtime.prefix_cache is not None:
        runtime_dict["prefix_cache"] = runtime.prefix_cache
    if runtime.cuda_graph is not None:
        runtime_dict["cuda_graph"] = runtime.cuda_graph
    if runtime.return_timing is not None:
        runtime_dict["return_timing"] = runtime.return_timing
    if runtime.deadline_ms is not None:
        runtime_dict["deadline_ms"] = runtime.deadline_ms
    if runtime.allow_dynamic_batching is not None:
        runtime_dict["allow_dynamic_batching"] = runtime.allow_dynamic_batching

    payload: dict[str, Any] = {
        "request_id": request_id,
        "input": {
            "task": observation.task,
            "observation": obs_dict,
        },
        "runtime": runtime_dict,
    }
    if params_dict:
        payload["parameters"] = params_dict
    return payload


def build_openpi_request(
    *,
    observation: Observation,
    parameters: Parameters,
    runtime: RuntimeOptions,
) -> dict[str, Any]:
    """Flat OpenPI-style payload for ``WS /openpi/policy``.

    Uses ``observation.images.<key>`` / ``observation.state`` / ``prompt`` keys;
    the server treats a payload without ``input`` as a flat observation.
    """
    # Per-request overrides go in as flat keys (enable_prefix_cache, enable_cuda_graph).
    raise NotImplementedError


def _parse_server_timing(raw: Any) -> ServerTiming | None:
    if not isinstance(raw, dict) or "infer_ms" not in raw:
        return None
    prev = raw.get("prev_total_ms")
    return ServerTiming(
        infer_ms=float(raw["infer_ms"]),
        prev_total_ms=float(prev) if prev is not None else None,
    )


def _validate_actions(
    values: Any, *, expected_shape: tuple[int, int] | None
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        raise ActionClientError(
            f"Expected 2D actions [action_horizon, action_dim], got shape {arr.shape}"
        )
    if expected_shape is not None and arr.shape != expected_shape:
        raise ActionClientError(
            f"Expected action shape {expected_shape}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ActionClientError("Action chunk contains non-finite values")
    return arr


def parse_envelope_reply(
    payload: dict[str, Any],
    *,
    expected_shape: tuple[int, int] | None,
    received_at: float,
) -> ActionResult:
    """Parse an ``action.generation`` envelope; checks shape and finiteness."""
    if not isinstance(payload, dict):
        raise ActionClientError(f"Expected envelope dict, got {type(payload).__name__}")
    try:
        data = payload["data"]
        if not isinstance(data, list) or not data:
            raise ValueError("envelope 'data' must be a non-empty list")
        action_values = data[0]["action"]["values"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ActionClientError(f"Malformed envelope reply: {exc}") from exc

    actions = _validate_actions(action_values, expected_shape=expected_shape)
    req_id = payload.get("id")
    return ActionResult(
        actions=actions,
        request_id=str(req_id) if req_id is not None else None,
        usage=payload.get("usage"),
        timings=payload.get("timings"),
        cache=payload.get("cache"),
        server_timing=_parse_server_timing(payload.get("server_timing")),
        received_at=received_at,
        raw=payload,
    )


def parse_raw_reply(
    payload: dict[str, Any],
    *,
    expected_shape: tuple[int, int] | None,
    received_at: float,
) -> ActionResult:
    """Parse a raw policy dict (``{"actions": ndarray, ...}``); checks shape and finiteness."""
    if not isinstance(payload, dict) or "actions" not in payload:
        raise ActionClientError("Malformed raw reply: missing 'actions'")
    actions = _validate_actions(payload["actions"], expected_shape=expected_shape)
    return ActionResult(
        actions=actions,
        request_id=None,
        timings=payload.get("timings"),
        cache=payload.get("cache"),
        server_timing=_parse_server_timing(payload.get("server_timing")),
        received_at=received_at,
        raw=payload,
    )


def raise_for_ws_error_frame(payload: dict[str, Any], *, request_id: str) -> None:
    """Raise ``DeadlineExpiredError`` or ``ActionClientError`` for a ``{"error": ...}`` frame; return if there is none."""
    # error_type == "deadline_expired" keeps the socket open; any other error
    # frame is followed by close 1011.
    raise NotImplementedError
