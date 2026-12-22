# SPDX-License-Identifier: Apache-2.0
"""Request and reply types.

Field names follow the server's request schema (``input``, ``parameters``,
``runtime``) so the mapping to the wire is one-to-one. ``None`` means "omit
the key and use the server default".
"""

from __future__ import annotations

from typing import Any, Literal

import msgspec
import numpy as np

ResponseFormat = Literal["envelope", "raw"]


class Observation(msgspec.Struct, frozen=True, kw_only=True):
    """One robot snapshot: camera frames, proprioceptive state and the task text."""

    task: str
    # Camera key -> [H, W, 3] uint8 RGB; keys must match PolicyMetadata.image_keys.
    images: dict[str, np.ndarray]
    # [state_dim] float32, in the checkpoint's (unnormalized) state convention.
    state: np.ndarray
    # [action_horizon, padded_action_dim] float32 initial flow noise; for
    # deterministic debugging only.
    noise: np.ndarray | None = None
    # Server-side episode state; only policies with session support use it (Praxis).
    session_id: str | None = None
    # Policy-specific observation fields merged into input.observation (e.g. Motubrain2 rtc, reset).
    extra: dict[str, Any] = {}


class Parameters(msgspec.Struct, frozen=True, kw_only=True):
    """Sampling parameters, sent as the ``parameters`` object."""

    num_inference_steps: int | None = None
    action_horizon: int | None = None
    seed: int | None = None
    # Policy-specific sampling parameters merged into parameters (e.g. Pi0.5 rtc_guidance).
    extra: dict[str, Any] = {}


class RuntimeOptions(msgspec.Struct, frozen=True, kw_only=True):
    """Execution options, sent as the ``runtime`` object."""

    # Exact-match cache; identical frames hit it, real cameras rarely do.
    prefix_cache: bool | None = None
    cuda_graph: bool | None = None
    return_timing: bool | None = None
    # Relative budget from scheduler arrival, not wall-clock; segmented Pi0.5 only.
    deadline_ms: float | None = None
    allow_dynamic_batching: bool | None = None


class ServerTiming(msgspec.Struct, frozen=True, kw_only=True):
    """``server_timing`` from a WebSocket reply, in milliseconds."""

    # From after request decode to result ready; includes scheduler queueing.
    infer_ms: float
    # Full server-side time of the previous exchange on this connection.
    prev_total_ms: float | None = None


class ActionResult(msgspec.Struct, frozen=True, kw_only=True):
    """One action chunk returned by the server."""

    # [action_horizon, action_dim] float32; columns are model-specific and
    # unlabeled, since metadata carries no joint names, units or frames.
    actions: np.ndarray
    # Envelope ``id``; None when the reply carries none (raw and OpenPI replies).
    request_id: str | None
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    cache: dict[str, Any] | None = None
    server_timing: ServerTiming | None = None
    # time.monotonic() when the last byte of the reply arrived.
    received_at: float = 0.0
    # The decoded reply as received, for fields this type does not model.
    raw: dict[str, Any] = {}
