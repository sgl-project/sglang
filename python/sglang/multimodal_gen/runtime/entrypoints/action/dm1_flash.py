# SPDX-License-Identifier: Apache-2.0
"""Dexinf-compatible HTTP router and standard SGLang action routes for DM1-Flash."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import math
import time
from collections import OrderedDict
from typing import Any
from urllib.parse import parse_qsl
from weakref import WeakValueDictionary

import msgspec
import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.datastructures import UploadFile as StarletteUploadFile

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_CONTROLS,
    DM1_FLASH_ROBOT_CAMERAS,
    DM1_FLASH_ROBOTS,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_SO101_NEXARM_CALIBRATION_SHA256 as SO101_NEXARM_CALIBRATION_SHA256,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_resolve_joint_units,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_robot_cameras as robot_cameras,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_robot_width as robot_width,
)
from sglang.multimodal_gen.runtime.entrypoints.action import api as action_api
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    ActionDeadlineExpiredError,
    action_generation_response,
    action_raw_response,
    infer_action,
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.entrypoints.action.ws_utils import (
    run_action_msgpack_ws,
)
from sglang.multimodal_gen.runtime.ipc.shared_frames import (
    FrameWriter,
    can_share_frames,
    resident_bytes,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_geometry import (
    CONTACT_FRAME,
    canonical_robot_name,
    robot_metadata,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import (
    HISTORY_HZ,
    MAX_HISTORY,
)
from sglang.srt.utils.json_response import orjson_response

MAX_BODY_BYTES = 34 * 1024 * 1024
MAX_JSON_BODY_BYTES = 48 * 1024 * 1024
MAX_FIELDS = 32
MAX_FORM_FIELD_BYTES = 512 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 2560 * 1440
MAX_FRAME_BYTES = 32 * 1024 * 1024
MAX_EPISODE_BYTES = 2 * 1024 * 1024 * 1024
MAX_HISTORY_BYTES = 8 * 1024 * 1024 * 1024
MAX_HISTORY_AGE_STEPS = HISTORY_HZ * MAX_HISTORY + 5
SESSION_TTL_SECONDS = 600.0

_OPERATIONS = (
    "health",
    "start_episode",
    "push_history_frame",
    "process_frame",
    "end_episode",
)
_POST_OPERATIONS = frozenset(
    ("start_episode", "push_history_frame", "process_frame", "end_episode")
)
_FIXED_FORM_FIELDS = frozenset(
    (
        "frame_key",
        "root_frame_spec",
        "tool_frame",
        "source_name",
        "head_name",
        "prefill_actions",
        "action_head",
        "eef_frame",
        "state_valid",
        "action_prefill_len",
        "norm_group",
    )
)
_REPEATABLE_FIELDS = frozenset(
    (
        "cot",
        "enable_cot",
        "memory_enabled",
        "enable_memory_history",
        "rotation_format",
        "eef_rotation_format",
        "eef_state_rotation_format",
        "eef_action_rotation_format",
    )
)
_MODE_ALIASES = {"cot": "cot", "no_cot": "no_cot", "nocot": "no_cot"}
_OBSERVATION_PARAM_KEYS = (
    "mode",
    "enable_cot",
    "robot",
    "control",
    "state_space",
    "max_cot_tokens",
    "joint_units",
    "calibration",
    "franka_rpy",
    "yam_joint_values",
    "include_joint_commands",
    "include_ik_diagnostics",
    "include_history_diagnostics",
)


class _WireError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _parse_bool(value: str) -> bool:
    low = value.strip().lower()
    if low in ("1", "yes", "true", "on"):
        return True
    if low in ("0", "no", "false", "off"):
        return False
    raise _WireError(400, "Expected on/off, true/false, yes/no, or 1/0")


def _strict_json_loads(raw: str, name: str) -> Any:
    def reject_const(token: str) -> Any:
        raise ValueError(f"Non-finite constant {token} in {name}")

    try:
        return json.loads(raw, parse_constant=reject_const)
    except (ValueError, RecursionError) as exc:
        raise _WireError(400, f"Invalid JSON for {name}") from exc


def _decode_png_or_jpeg(data: bytes) -> np.ndarray:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise _WireError(
            413 if len(data) > MAX_IMAGE_BYTES else 400,
            "Expected nonempty image of at most 8 MiB",
        )
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg = data.startswith(b"\xff\xd8\xff")
    if not (is_png or is_jpeg):
        raise _WireError(400, "Expected PNG or JPEG image")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in ("PNG", "JPEG"):
                raise _WireError(400, "Expected PNG or JPEG image")
            w, h = img.size
            if w <= 0 or h <= 0 or w * h > MAX_PIXELS:
                raise _WireError(400, "Invalid camera resolution")
            return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    except _WireError:
        raise
    except Exception as exc:
        raise _WireError(400, "Failed to decode PNG or JPEG image") from exc


def _decode_camera(data: bytes, share: bool) -> np.ndarray:
    frame = _decode_png_or_jpeg(data)
    return FrameWriter().write([frame])[0] if share else frame


async def _decode_camera_uploads(
    uploads: list[bytes | None], *, share: bool
) -> list[np.ndarray | None]:
    present = [idx for idx, raw in enumerate(uploads) if raw is not None]
    results = await asyncio.gather(
        *(asyncio.to_thread(_decode_camera, uploads[idx], share) for idx in present),
        return_exceptions=True,
    )
    decoded: list[np.ndarray | None] = [None] * len(uploads)
    total_bytes = 0
    for idx, result in zip(present, results):
        if isinstance(result, BaseException):
            raise result
        total_bytes += result.nbytes
        if total_bytes > MAX_FRAME_BYTES:
            raise _WireError(400, "Combined raw images exceed 32 MiB")
        decoded[idx] = result
    return decoded


class _Episode(msgspec.Struct):
    generation: int = 0
    frames: dict[int, list[np.ndarray | None]] = msgspec.field(default_factory=dict)
    frame_seqs: dict[int, int] = msgspec.field(default_factory=dict)
    bytes_used: int = 0
    touched: float = msgspec.field(default_factory=time.monotonic)
    last_step: int | None = None
    last_instruction: str | None = None
    writer: FrameWriter = msgspec.field(default_factory=FrameWriter)


class DM1EpisodeHistoryStore:
    """Bounded async-safe LRU episode history store matching Dexinf 1 Hz windowing."""

    def __init__(self, max_sessions: int = 32, *, share_frames: bool = False) -> None:
        self.max_sessions = max_sessions
        self.share_frames = share_frames
        self._episodes: OrderedDict[tuple[str, str, str], _Episode] = OrderedDict()
        self._lock = asyncio.Lock()
        self._turns: WeakValueDictionary[tuple[str, str, str], asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._next_gen = 1
        self._next_seq = 1

    def turn(self, key: tuple[str, str, str] | None) -> asyncio.Lock:
        """Lock that keeps the requests of one session in arrival order.

        Hold it while frames decode in threads, or a later request overtakes them.
        """
        if key is None:
            return asyncio.Lock()
        return self._turns.setdefault(key, asyncio.Lock())

    def _new_episode(self) -> _Episode:
        gen = self._next_gen
        self._next_gen += 1
        return _Episode(generation=gen)

    @staticmethod
    def _frame_bytes(frame: list[np.ndarray | None]) -> int:
        return sum(arr.nbytes for arr in frame if arr is not None)

    @staticmethod
    def _resident_bytes(frames: dict[int, list[np.ndarray | None]]) -> int:
        return resident_bytes(arr for frame in frames.values() for arr in frame)

    def _trim_locked(self) -> None:
        now = time.monotonic()
        total_bytes = sum(ep.bytes_used for ep in self._episodes.values())
        while self._episodes:
            oldest_key, oldest = next(iter(self._episodes.items()))
            if (
                (now - oldest.touched) >= SESSION_TTL_SECONDS
                or len(self._episodes) > self.max_sessions
                or total_bytes > MAX_HISTORY_BYTES
            ):
                self._episodes.popitem(last=False)
                total_bytes -= oldest.bytes_used
            else:
                break

    async def start(self, key: tuple[str, str, str]) -> None:
        async with self._lock:
            self._trim_locked()
            self._episodes.pop(key, None)
            self._episodes[key] = self._new_episode()
            self._trim_locked()

    async def end(self, key: tuple[str, str, str]) -> None:
        async with self._lock:
            self._trim_locked()
            self._episodes.pop(key, None)

    async def push(
        self,
        key: tuple[str, str, str],
        step: int,
        frame: list[np.ndarray | None],
        *,
        reset_memory: bool,
    ) -> int:
        async with self._lock:
            self._trim_locked()
            prior = None if reset_memory else self._episodes.get(key)
            if prior is not None and prior.frames:
                latest_step = max(max(prior.frames.keys()), step)
            else:
                latest_step = step
            earliest = max(0, latest_step - MAX_HISTORY_AGE_STEPS)
            new_bytes = self._frame_bytes(frame) if step >= earliest else 0
            if prior is not None:
                for idx, arr in enumerate(frame):
                    if arr is None:
                        continue
                    for existing_frame in prior.frames.values():
                        old = existing_frame[idx]
                        if old is not None:
                            if old.shape[:2] != arr.shape[:2]:
                                raise _WireError(
                                    400,
                                    "Reset the session before changing history resolution",
                                )
                            break
                for existing_step, existing_frame in prior.frames.items():
                    if existing_step >= earliest and existing_step != step:
                        new_bytes += self._frame_bytes(existing_frame)
            if new_bytes > MAX_EPISODE_BYTES:
                raise _WireError(400, "History capacity exceeded")

            ep = prior if prior is not None else self._new_episode()
            if step >= earliest and self.share_frames:
                frame = await asyncio.to_thread(
                    ep.writer.write, frame, with_digest=True
                )
            self._episodes.pop(key, None)
            kept_steps = {s for s in ep.frames if s >= earliest}
            ep.frames = {s: ep.frames[s] for s in kept_steps}
            ep.frame_seqs = {s: ep.frame_seqs.get(s, 0) for s in kept_steps}
            if step >= earliest:
                seq = self._next_seq
                self._next_seq += 1
                ep.frames[step] = frame
                ep.frame_seqs[step] = seq
            ep.bytes_used = self._resident_bytes(ep.frames)
            ep.touched = time.monotonic()
            self._episodes[key] = ep
            self._trim_locked()
            return len(ep.frames)

    async def select(
        self,
        key: tuple[str, str, str] | None,
        *,
        step: int,
        instruction: str,
        memory_enabled: bool,
        reset_memory: bool,
        tolerance_steps: int,
    ) -> tuple[bool, list[tuple[int, list[np.ndarray | None]]], int | None, int]:
        async with self._lock:
            self._trim_locked()
            clear = (not memory_enabled) or reset_memory
            selected: list[tuple[int, list[np.ndarray | None]]] = []
            ep_gen: int | None = None
            seq_at_select = self._next_seq - 1
            if key is not None and key in self._episodes:
                ep = self._episodes[key]
                ep_gen = ep.generation
                if ep.last_step is not None and (
                    step < ep.last_step or instruction != ep.last_instruction
                ):
                    clear = True
                if not clear and ep.frames:
                    sorted_steps = sorted(ep.frames.keys())
                    for slot in range(MAX_HISTORY, 0, -1):
                        target = step - slot * HISTORY_HZ
                        if target < 0:
                            continue
                        low = max(0, target - tolerance_steps)
                        chosen_step = None
                        for candidate in reversed(sorted_steps):
                            if low <= candidate <= target:
                                chosen_step = candidate
                                break
                            if candidate < low:
                                break
                        if chosen_step is not None:
                            selected.append((chosen_step, ep.frames[chosen_step]))
            return clear, selected, ep_gen, seq_at_select

    async def finish(
        self,
        key: tuple[str, str, str],
        *,
        step: int,
        instruction: str,
        memory_enabled: bool,
        clear: bool,
        expected_generation: int | None = None,
        clear_up_to_seq: int = 0,
    ) -> None:
        async with self._lock:
            current = self._episodes.get(key)
            if expected_generation is not None:
                if current is None or current.generation != expected_generation:
                    return
                ep = self._episodes.pop(key)
            elif current is not None:
                return
            else:
                ep = self._new_episode()
            if clear:
                kept = {
                    s: f
                    for s, f in ep.frames.items()
                    if ep.frame_seqs.get(s, 0) > clear_up_to_seq
                }
                ep.frames = kept
                ep.frame_seqs = {s: ep.frame_seqs[s] for s in kept}
                ep.bytes_used = self._resident_bytes(kept)
            if memory_enabled:
                ep.last_step = step
                ep.last_instruction = instruction
            else:
                ep.last_step = None
                ep.last_instruction = None
            ep.touched = time.monotonic()
            self._episodes[key] = ep
            self._trim_locked()


def _get_history_store(request: Request) -> DM1EpisodeHistoryStore:
    state_dict = request.app.state._state
    store = state_dict.get("dm1_flash_history_store")
    if store is None:
        server_args = request.app.state.server_args
        workers = [proc.pid for proc in state_dict.get("worker_processes", ())]
        store = DM1EpisodeHistoryStore(
            max_sessions=server_args.pipeline_config.max_sessions,
            # ranks on other nodes cannot map this host's memory
            share_frames=can_share_frames(workers) and server_args.nnodes == 1,
        )
        request.app.state.dm1_flash_history_store = store
    return store


class _Upload(msgspec.Struct):
    name: str
    filename: str
    data: bytes


class _ParsedRoute(msgspec.Struct):
    mode: str
    robot: str
    control: str
    operation: str
    short: bool
    nexarm_front_first: bool = False


def _parse_route(
    mode_raw: str,
    robot_raw: str,
    control_raw: str | None,
    order_raw: str | None,
    operation: str,
) -> _ParsedRoute:
    mode = _MODE_ALIASES.get(mode_raw)
    if mode is None:
        raise _WireError(404, f"Unknown DM1-Flash mode {mode_raw!r}")
    if robot_raw not in DM1_FLASH_ROBOTS:
        raise _WireError(404, f"Unknown DM1-Flash robot {robot_raw!r}")
    if control_raw is None:
        control = "joint"
        short = True
    else:
        if control_raw not in DM1_FLASH_CONTROLS:
            raise _WireError(404, f"Expected joint, tcp, or eef, got {control_raw!r}")
        control = control_raw
        short = False
    if operation != "health" and operation not in _POST_OPERATIONS:
        raise _WireError(404, f"Unknown DM1-Flash operation {operation!r}")
    front_first = False
    if order_raw is not None:
        if robot_raw == "nexarm" and order_raw == "left_first":
            front_first = False
        elif robot_raw == "nexarm" and order_raw == "front_first":
            front_first = True
        else:
            raise _WireError(404, f"Unknown camera order {order_raw!r}")
    return _ParsedRoute(
        mode=mode,
        robot=robot_raw,
        control=control,
        operation=operation,
        short=short,
        nexarm_front_first=front_first,
    )


def _require_mode_enabled(request: Request, mode: str) -> None:
    cfg = request.app.state.server_args.pipeline_config
    if mode == "cot" and not cfg.enable_cot:
        raise _WireError(503, "DM1-Flash CoT mode unavailable in the loaded policy")


async def _read_form_and_uploads(
    request: Request,
) -> tuple[dict[str, list[str]], list[_Upload]]:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            content_len = int(content_length)
        except ValueError as exc:
            raise _WireError(400, "Invalid Content-Length header") from exc
        if content_len > MAX_BODY_BYTES:
            raise _WireError(413, "Request body exceeds 34 MiB")

    content_type = request.headers.get("content-type", "")
    mime = content_type.split(chr(59), 1)[0].strip().lower()
    values: dict[str, list[str]] = {}
    uploads: list[_Upload] = []

    def add_field(key: str, val: str) -> None:
        if len(val.encode("utf-8")) > MAX_FORM_FIELD_BYTES:
            raise _WireError(413, "DM1-Flash form field exceeds 512 KiB")
        bucket = values.setdefault(key, [])
        if bucket and key not in _REPEATABLE_FIELDS:
            raise _WireError(400, f"Duplicate DM1-Flash form field {key!r}")
        bucket.append(val)

    if mime == "application/x-www-form-urlencoded":
        body = await request.body()
        if len(body) > MAX_FORM_FIELD_BYTES:
            raise _WireError(413, "URL-encoded body exceeds 512 KiB")
        try:
            pairs = parse_qsl(body.decode("utf-8"), keep_blank_values=True)
        except UnicodeDecodeError as exc:
            raise _WireError(400, "Invalid UTF-8 URL-encoded body") from exc
        if len(pairs) > MAX_FIELDS:
            raise _WireError(413, "Too many form fields")
        for key, val in pairs:
            add_field(key, val)
        return values, uploads

    if mime == "multipart/form-data":
        try:
            form = await request.form(
                max_files=MAX_FIELDS,
                max_fields=MAX_FIELDS,
                max_part_size=MAX_IMAGE_BYTES + 1,
            )
        except Exception as exc:
            raise _WireError(400, "Invalid multipart body") from exc
        items = list(form.multi_items())
        if len(items) > MAX_FIELDS:
            raise _WireError(413, "Too many form fields")
        total_body = 0
        for key, val in items:
            if isinstance(val, StarletteUploadFile):
                data = await val.read(MAX_IMAGE_BYTES + 1)
                if len(data) > MAX_IMAGE_BYTES:
                    raise _WireError(413, "Uploaded image exceeds 8 MiB")
                if not data:
                    raise _WireError(400, "Expected nonempty image of at most 8 MiB")
                total_body += len(data)
                if total_body > MAX_BODY_BYTES:
                    raise _WireError(413, "Multipart body exceeds 34 MiB")
                uploads.append(
                    _Upload(name=key, filename=val.filename or "", data=data)
                )
            else:
                text_val = str(val)
                total_body += len(text_val.encode("utf-8"))
                if total_body > MAX_BODY_BYTES:
                    raise _WireError(413, "Multipart body exceeds 34 MiB")
                add_field(key, text_val)
        return values, uploads

    raise _WireError(
        400, "Expected multipart/form-data or application/x-www-form-urlencoded"
    )


async def _read_json_infer_payload(
    request: Request,
) -> tuple[dict[str, list[str]], list[_Upload]]:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            content_len = int(content_length)
        except ValueError as exc:
            raise _WireError(400, "Invalid Content-Length header") from exc
        if content_len > MAX_JSON_BODY_BYTES:
            raise _WireError(413, "Request body exceeds 48 MiB")

    body = await request.body()
    if len(body) > MAX_JSON_BODY_BYTES:
        raise _WireError(413, "Request body exceeds 48 MiB")
    try:
        raw_text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _WireError(400, "Invalid UTF-8 JSON body") from exc
    parsed = _strict_json_loads(raw_text, "body")
    if not isinstance(parsed, dict):
        raise _WireError(400, "Expected a JSON object body")
    if len(parsed) > MAX_FIELDS:
        raise _WireError(413, "Too many request fields")

    raw_images = parsed.get("images")
    if not isinstance(raw_images, list) or not raw_images:
        raise _WireError(400, "images must be a nonempty list of Base64 strings")
    if len(raw_images) > MAX_FIELDS:
        raise _WireError(413, "Too many images")

    max_b64_len = ((MAX_IMAGE_BYTES + 2) // 3) * 4 + 4
    uploads: list[_Upload] = []
    total_decoded = 0
    for idx, item in enumerate(raw_images, 1):
        if not isinstance(item, str) or not item:
            raise _WireError(400, "Each image must be a nonempty Base64 string")
        if len(item) > max_b64_len:
            raise _WireError(413, "Uploaded image exceeds 8 MiB")
        try:
            data = base64.b64decode(item, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise _WireError(400, "Invalid Base64 image payload") from exc
        if not data:
            raise _WireError(400, "Expected nonempty image of at most 8 MiB")
        if len(data) > MAX_IMAGE_BYTES:
            raise _WireError(413, "Uploaded image exceeds 8 MiB")
        total_decoded += len(data)
        if total_decoded > MAX_BODY_BYTES:
            raise _WireError(413, "Decoded images exceed 34 MiB")
        uploads.append(_Upload(name="image", filename=f"view{idx}", data=data))

    values: dict[str, list[str]] = {}
    for key, val in parsed.items():
        if key == "images" or val is None:
            continue
        if isinstance(val, bool):
            text_val = "true" if val else "false"
        elif isinstance(val, (int, float)):
            if not math.isfinite(val):
                raise _WireError(400, f"Non-finite value for {key}")
            text_val = str(val)
        elif isinstance(val, str):
            text_val = val
        elif isinstance(val, (list, dict)):
            try:
                text_val = json.dumps(val, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise _WireError(400, f"Invalid JSON value for {key}") from exc
        else:
            raise _WireError(400, f"Unsupported JSON type for {key}")
        if len(text_val.encode("utf-8")) > MAX_FORM_FIELD_BYTES:
            raise _WireError(413, "DM1-Flash form field exceeds 512 KiB")
        values[key] = [text_val]
    return values, uploads


def _resolve_unified_route(
    request: Request, values: dict[str, list[str]]
) -> tuple[str, str, str]:
    raw_mode = _form_get(values, "mode")
    if raw_mode is None:
        mode = "no_cot"
    else:
        mode = _MODE_ALIASES.get(raw_mode.strip().lower())
        if mode is None:
            raise _WireError(400, f"Invalid mode {raw_mode!r}")

    raw_robot_type = _form_get(values, "robot_type")
    raw_robot = _form_get(values, "robot")
    if raw_robot_type is not None and raw_robot is not None:
        if canonical_robot_name(raw_robot_type) != canonical_robot_name(raw_robot):
            raise _WireError(400, "robot and robot_type mismatch")
    chosen_robot = raw_robot_type if raw_robot_type is not None else raw_robot
    if chosen_robot is None:
        robot = request.app.state.server_args.pipeline_config.default_robot
    else:
        robot = canonical_robot_name(chosen_robot)
    if robot not in DM1_FLASH_ROBOTS:
        raise _WireError(400, f"Unknown DM1-Flash robot {chosen_robot!r}")

    controls_seen: set[str] = set()
    for field_name in ("output", "control", "control_mode", "output_mode"):
        raw_ctrl = _form_get(values, field_name)
        if raw_ctrl is not None:
            norm_ctrl = raw_ctrl.strip().lower()
            if norm_ctrl not in DM1_FLASH_CONTROLS:
                raise _WireError(400, f"Expected joint, tcp, or eef, got {raw_ctrl!r}")
            controls_seen.add(norm_ctrl)
    if len(controls_seen) > 1:
        raise _WireError(400, "Conflicting output and control fields")
    control = next(iter(controls_seen)) if controls_seen else "tcp"
    return mode, robot, control


def _form_get(values: dict[str, list[str]], key: str) -> str | None:
    bucket = values.get(key)
    return bucket[0] if bucket else None


def _form_number(values: dict[str, list[str]], key: str) -> int | None:
    raw = _form_get(values, key)
    if raw is None:
        return None
    s = raw.strip()
    if not s.isdigit():
        raise _WireError(400, f"Invalid non-negative integer for {key}")
    return int(s)


def _form_flag(values: dict[str, list[str]], key: str) -> bool:
    raw = _form_get(values, key)
    return _parse_bool(raw) if raw is not None else False


def _form_flags(
    values: dict[str, list[str]], keys: tuple[str, ...], default: bool
) -> bool:
    out = default
    for key in keys:
        for val in values.get(key, []):
            out = out and _parse_bool(val)
    return out


def _order_uploads(
    uploads: list[_Upload], order: list[str], expected: tuple[str, ...]
) -> list[bytes | None]:
    if len(uploads) != len(expected) or len(order) != len(expected):
        raise _WireError(400, "Incorrect camera count")
    mapping: dict[str, bytes] = {}
    for role, up in zip(order, uploads):
        if role in mapping:
            raise _WireError(400, f"Duplicate camera role {role!r}")
        mapping[role] = up.data
    ordered: list[bytes | None] = []
    for key in expected:
        if key not in mapping:
            raise _WireError(400, f"Missing camera {key!r}")
        ordered.append(mapping[key])
    return ordered


def _extract_images(
    route: _ParsedRoute, values: dict[str, list[str]], uploads: list[_Upload]
) -> list[bytes | None]:
    pushing = route.operation == "push_history_frame"
    robot = route.robot
    cameras = robot_cameras(robot)
    positional = all(up.name == "image" for up in uploads)
    raw_keys = _form_get(values, "image_keys")
    keys: list[str] | None = None
    if raw_keys is not None:
        parsed_keys = _strict_json_loads(raw_keys, "image_keys")
        if not isinstance(parsed_keys, list) or not all(
            isinstance(x, str) for x in parsed_keys
        ):
            raise _WireError(400, "Expected a list of strings for image_keys")
        keys = parsed_keys

    if not positional:
        if robot == "nexarm":
            expected = ("image_left", "image_right", "image_overview", "image_wrist")
        elif robot == "franka" and pushing:
            expected = ("image_left", "image_right", "image_wrist")
        elif robot == "so101":
            expected = ("image_overview", "image_wrist")
        elif cameras == DM1_FLASH_ROBOT_CAMERAS["piperx"]:
            expected = ("image_overview", "image_left", "image_right")
        else:
            raise _WireError(400, "Send a synchronized set of cameras")
        if robot == "so101" and keys is not None and tuple(keys) != cameras:
            raise _WireError(400, "Expected top, wrist for named images")
        return _order_uploads(uploads, [up.name for up in uploads], expected)

    if pushing and len(uploads) == 1:
        if robot == "aloha":
            raise _WireError(
                400, "ALOHA history requires all three synchronized cameras"
            )
        if robot == "franka":
            if uploads[0].filename != "history_main.jpg" or keys is not None:
                raise _WireError(
                    400, "Expected the Franka history main image or all three cameras"
                )
            primary = 1
        elif robot == "nexarm":
            primary = 2
        elif robot == "so101":
            if _form_flag(values, "history_multi_view"):
                raise _WireError(
                    400,
                    "SO101 multi-view history requires image_overview and image_wrist",
                )
            primary = 0
        else:
            primary = 0
        if robot != "nexarm" and keys is not None and keys != [cameras[primary]]:
            raise _WireError(400, "Expected the main view first")
        out: list[bytes | None] = [None] * len(cameras)
        out[primary] = uploads[0].data
        return out

    if len(uploads) != len(cameras):
        raise _WireError(400, "Incorrect camera count")
    if robot == "so101" and pushing:
        raise _WireError(
            400, "SO101 multi-view history requires image_overview and image_wrist"
        )
    if robot == "nexarm":
        raw_streams = _form_get(values, "image_streams")
        streams: list[str] | None = None
        if raw_streams is not None:
            parsed_streams = _strict_json_loads(raw_streams, "image_streams")
            if not isinstance(parsed_streams, list) or not all(
                isinstance(x, str) for x in parsed_streams
            ):
                raise _WireError(400, "Expected a list of strings for image_streams")
            streams = parsed_streams
        if keys is not None and streams is not None:
            raise _WireError(400, "Send only one ordered list of NexArm image roles")
        role_order = keys if keys is not None else streams
        if role_order is None:
            filenames = [
                up.filename.rsplit("/", 1)[-1].split(".", 1)[0].lower()
                for up in uploads
            ]
            if not any(name in cameras or name == "front" for name in filenames):
                role_order = (
                    ["top", "left", "right", "wrist"]
                    if route.nexarm_front_first
                    else list(cameras)
                )
            else:
                role_order = filenames
        role_order = ["top" if r == "front" else r for r in role_order]
        return _order_uploads(uploads, role_order, cameras)

    if keys is not None and tuple(keys) != cameras:
        if robot == "so101" or not (pushing or route.control == "eef"):
            raise _WireError(400, "Incorrect image order, check metadata")
        return _order_uploads(uploads, keys, cameras)
    return [up.data for up in uploads]


def _parse_state_values(parsed: Any, width: int) -> list[float]:
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], list):
        parsed = parsed[0]
    if not isinstance(parsed, list) or len(parsed) != width:
        raise _WireError(400, f"Expected {width} finite state values")
    out: list[float] = []
    for item in parsed:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise _WireError(400, "Expected numeric states")
        val = float(item)
        if not math.isfinite(val):
            raise _WireError(400, f"Expected {width} finite state values")
        out.append(val)
    return out


def _parse_calibration_and_units(
    robot: str, space: str, values: dict[str, list[str]]
) -> tuple[str, dict[str, Any] | None]:
    units = _form_get(values, "joint_units")
    raw_cal = _form_get(values, "calibration")
    if robot == "so101" and space == "joint":
        robot_type = _form_get(values, "robot_type")
        if (
            units is None
            and robot_type is not None
            and robot_type.lower() == "dm05_so101"
        ):
            raise _WireError(400, "Specify joint_units for the LeRobot client")
        parsed_cal = (
            _strict_json_loads(raw_cal, "calibration") if raw_cal is not None else None
        )
        try:
            return dm1_flash_resolve_joint_units(robot, space, units, parsed_cal)
        except ValueError as exc:
            raise _WireError(400, str(exc)) from exc

    if robot == "so101_nexarm" and space == "joint":
        raw_hash = _form_get(values, "calibration_sha256")
        if (
            units is None
            or raw_hash is None
            or _strict_json_loads(raw_hash, "calibration_sha256")
            != {"left": SO101_NEXARM_CALIBRATION_SHA256}
        ):
            raise _WireError(400, "Confirm SO101 left calibration hash and joint units")
        parsed_units = _strict_json_loads(units, "joint_units")
        try:
            return dm1_flash_resolve_joint_units(robot, space, parsed_units, None)
        except ValueError as exc:
            raise _WireError(400, str(exc)) from exc

    if robot == "so101_nexarm":
        parsed_units = (
            _strict_json_loads(units, "joint_units") if units is not None else None
        )
        try:
            return dm1_flash_resolve_joint_units(robot, space, parsed_units, None)
        except ValueError as exc:
            raise _WireError(400, str(exc)) from exc

    try:
        return dm1_flash_resolve_joint_units(robot, space, units, raw_cal)
    except ValueError as exc:
        raise _WireError(400, str(exc)) from exc


def _backend_health_status(request: Request) -> tuple[int, str | None]:
    from sglang.multimodal_gen.runtime.entrypoints.http_server import _backend_failure
    from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
        async_scheduler_client,
    )

    state_dict = request.app.state._state
    error = async_scheduler_client.failure_reason
    if error is None and "worker_processes" in state_dict:
        error = _backend_failure(request.app)
    if error is not None:
        return 503, error
    return 200, None


def _health_response(request: Request, info: dict[str, Any]) -> JSONResponse:
    status_code, error = _backend_health_status(request)
    if status_code != 200:
        unhealthy = dict(info)
        unhealthy["status"] = "unhealthy"
        unhealthy["ready"] = False
        unhealthy["fully_ready"] = False
        unhealthy["error"] = error
        return JSONResponse(status_code=status_code, content=unhealthy)
    return JSONResponse(info)


def _build_health_info(request: Request) -> dict[str, Any]:
    server_args = request.app.state.server_args
    cfg = server_args.pipeline_config
    modes = ["no_cot", "cot"] if cfg.enable_cot else ["no_cot"]
    return {
        "status": "ready",
        "ready": True,
        "fully_ready": True,
        "model_id": "dm1-3view-midtrain-ecot10-6000",
        "modes": modes,
        "robots": list(DM1_FLASH_ROBOTS),
        "action_hz": 30,
        "history_hz": 1,
        "history_fps": 1,
        "history_slots": 16,
        "history_push_interval_steps": 5,
        "history_step_tolerance": 5,
        "tensor_parallel_size": int(server_args.tp_size),
        "history_source": "push_history_frame",
        "auto_history": False,
        "history_multi_view": True,
        "memory_history_enabled": True,
        "diffusion_steps": 10,
        "tcp_state_mode": "no_state",
        "default_tcp_state_mode": "no_state",
        "tcp_state_modes": ["no_state"],
        "tcp_state_dropout": False,
        "observed_state_used_for_action_restoration": True,
        "tcp_frame": CONTACT_FRAME,
    }


def _scoped_health_payload(
    request: Request,
    mode_raw: str,
    robot_raw: str,
    control_raw: str | None = None,
    order_raw: str | None = None,
) -> dict[str, Any]:
    route = _parse_route(mode_raw, robot_raw, control_raw, order_raw, "process_frame")
    _require_mode_enabled(request, route.mode)
    robot = route.robot
    control = route.control
    info = _build_health_info(request)
    rotation = "rpy" if robot == "franka" else "rotation_vector"
    dexeval_control = (
        "eef" if control == "tcp" and robot not in ("piperx", "arx5") else control
    )
    cameras = list(robot_cameras(robot))
    prefix_parts = ["", mode_raw, robot_raw]
    if control_raw is not None:
        prefix_parts.append(control_raw)
    if order_raw is not None:
        prefix_parts.append(order_raw)
    prefix = "/".join(prefix_parts)

    if robot == "so101":
        history_fields = {"image_overview": "top", "image_wrist": "wrist"}
    elif robot == "nexarm":
        history_fields = {
            "image_left": "left",
            "image_right": "right",
            "image_overview": "top",
            "image_wrist": "wrist",
        }
    elif robot == "franka":
        history_fields = {
            "image_left": "camera1",
            "image_right": "camera2",
            "image_wrist": "wrist",
        }
    else:
        history_fields = {
            "image_overview": "head",
            "image_left": "left_wrist",
            "image_right": "right_wrist",
        }

    cot_enabled = route.mode == "cot"
    info.update(
        {
            "enable_cot": cot_enabled,
            "dexeval_text_fields": ["thinking", "answer"] if cot_enabled else [],
            "default_robot_type": robot,
            "default_control_mode": control,
            "response_shape": [50, robot_width(robot, control)],
            "image_keys": cameras,
            "num_images": len(cameras),
            "history_camera_roles": cameras,
            "history_single_view": robot != "aloha",
            "history_push_requires_synchronized_three_images": robot == "aloha",
            "history_multipart_fields": history_fields,
            "endpoints": [f"{prefix}/{op}" for op in _OPERATIONS],
            "dexeval_control_mode": dexeval_control,
            "dexeval_eef_state_rotation": rotation,
            "dexeval_eef_action_rotation": rotation,
            "eef_rotation_format": rotation,
            "eef_state_rotation_format": rotation,
            "eef_action_rotation_format": rotation,
            "rotation_unit": "radians",
            "tcp_rotation": "rotvec_rad",
        }
    )
    if robot == "yam" and control != "joint":
        info["include_joint_states_in_eef"] = True
    elif robot == "franka":
        info["history_main_jpg_role"] = "camera2"
    elif robot == "nexarm":
        info["unlabeled_image_streams"] = (
            ["front", "left", "right", "wrist"]
            if order_raw == "front_first"
            else ["left", "right", "front", "wrist"]
        )
        info["history_main_jpg_role"] = "top"
    elif robot in ("piperx", "arx5"):
        info["joint_order"] = ["left", "right"]
        info["eef_frame"] = ["link6", "link6"]
        info["gripper_unit"] = "meters"
        info["gripper_max_m"] = 0.088 if robot == "arx5" else 0.07
        info["joint_commands_from_tcp"] = True
        if robot == "arx5" and control == "tcp":
            info["state_space"] = "eef"
            info["eef_frame"] = ["eef_link", "eef_link"]
            info["tcp_state_dim"] = robot_width(robot, "eef")
            info["joint_commands_from_tcp"] = False
    elif robot == "so101":
        info["joint_units"] = [
            "lerobot_degrees",
            "lerobot_normalized",
            "urdf_radians",
        ]
        info["default_joint_units"] = "lerobot_degrees"
        info["gripper_unit"] = "percent" if control == "joint" else "fraction"
        info["tcp_gripper_unit"] = "fraction"
    return info


def _attach_dm05_headers(
    resp: JSONResponse, output: dict[str, Any], tp_size: int = 1
) -> JSONResponse:
    if "response" not in output:
        return resp
    timings = output.get("timings") or {}
    steps = output.get("history_steps")
    frames_by_view = output.get("history_frames_per_view")
    legacy_eef = output.get("output") == "eef"
    robot = output.get("robot")
    camera_keys = ",".join(robot_cameras(robot)) if robot in DM1_FLASH_ROBOTS else None
    cot_str = "true" if output.get("enable_cot") else "false"
    headers: dict[str, str | None] = {
        "x-dm05-worker": str(output.get("worker", 0)),
        "x-dm05-action-head": "main_tcp",
        "x-dm05-tcp-state-mode": "no_state",
        "x-dm05-tcp-state-dropout": "false",
        "x-dm05-memory-frames": str(len(steps)) if isinstance(steps, list) else None,
        "x-dm05-memory-views": (
            str(sum(1 for v in frames_by_view.values() if isinstance(v, int) and v > 0))
            if isinstance(frames_by_view, dict)
            else None
        ),
        "x-dm05-memory-video-patches": (
            str(timings["memory_video_patches"])
            if "memory_video_patches" in timings
            else None
        ),
        "x-dm05-input-tokens": (
            str(timings["prompt_tokens"]) if "prompt_tokens" in timings else None
        ),
        "x-dm05-cot": cot_str,
        "x-dm05-cot-complete": cot_str,
        "x-dm05-output-mode": str(output.get("output")) if "output" in output else None,
        "x-dm05-tp-size": str(tp_size),
        "x-dm05-checkpoint-step": str(output.get("checkpoint_step", 6000)),
        "x-dm05-cot-tokens": str(output.get("cot_generated_tokens", 0)),
        "x-dm05-model-ms": str(timings["total_ms"]) if "total_ms" in timings else None,
        "x-dm05-memory-steps": json.dumps(steps) if isinstance(steps, list) else None,
        "x-dm05-memory-frames-per-view": (
            json.dumps(frames_by_view)
            if legacy_eef and isinstance(frames_by_view, dict)
            else (str(len(steps)) if isinstance(steps, list) else None)
        ),
        "x-dm05-model-image-keys": camera_keys,
        "x-dm05-ik-hold-steps": str(output.get("ik_hold_steps", 0)),
    }
    for name, val in headers.items():
        if val is not None:
            resp.headers[name] = val
    return resp


async def _handle_dexinf_operation(
    request: Request,
    mode_raw: str,
    robot_raw: str,
    control_raw: str | None,
    order_raw: str | None,
    operation: str,
    *,
    preloaded: tuple[dict[str, list[str]], list[_Upload]] | None = None,
    unified: bool = False,
) -> Response:
    started = time.perf_counter()
    try:
        route = _parse_route(mode_raw, robot_raw, control_raw, order_raw, operation)
        _require_mode_enabled(request, route.mode)
        for qname, qval in request.query_params.multi_items():
            if qname in ("cot", "enable_cot"):
                if _parse_bool(qval) != (route.mode == "cot"):
                    raise _WireError(400, "Requested CoT mode conflicts with the URL")

        if preloaded is not None:
            values, uploads = preloaded
        else:
            values, uploads = await _read_form_and_uploads(request)
        for field_name in ("cot", "enable_cot"):
            for val in values.get(field_name, []):
                if _parse_bool(val) != (route.mode == "cot"):
                    raise _WireError(400, "Requested CoT mode conflicts with the URL")

        raw_sid = _form_get(values, "session_id")
        session_id = raw_sid.strip() if raw_sid is not None else ""
        if len(session_id) > 256:
            raise _WireError(400, "session_id too long")
        if route.operation != "process_frame" and not session_id:
            raise _WireError(400, "session_id required")
        if (_form_get(values, "tcp_state_mode") or "no_state") != "no_state":
            raise _WireError(400, "Expected tcp_state_mode=no_state")

        control_mode = _form_get(values, "control_mode")
        if (route.short or route.control == "tcp") and control_mode == "eef":
            route.control = "eef"

        store = _get_history_store(request)
        ep_key = (route.mode, route.robot, session_id) if session_id else None

        if route.operation == "start_episode":
            assert ep_key is not None
            async with store.turn(ep_key):
                await store.start(ep_key)
            return JSONResponse(
                {
                    "ok": True,
                    "session_id": session_id,
                    "worker": 0,
                    "memory_history_enabled": True,
                    "history_push_requires_synchronized_three_images": route.robot
                    == "aloha",
                }
            )

        if route.operation == "end_episode":
            assert ep_key is not None
            async with store.turn(ep_key):
                await store.end(ep_key)
            return JSONResponse(
                {
                    "ok": True,
                    "session_id": session_id,
                    "worker": 0,
                    "memory_history_enabled": True,
                    "history_push_requires_synchronized_three_images": route.robot
                    == "aloha",
                }
            )

        robot_type = _form_get(values, "robot_type")
        if robot_type is not None and canonical_robot_name(robot_type) != route.robot:
            raise _WireError(400, "robot_type mismatch")
        for contract_key in ("eef_contract", "eef_frame_contract"):
            cval = _form_get(values, contract_key)
            if cval is not None and cval.lower().startswith("apex"):
                raise _WireError(400, "Unsupported robot contract")

        so101_eef_joint = (
            route.robot == "so101"
            and route.control == "eef"
            and route.operation == "process_frame"
            and control_mode == "eef"
            and _form_get(values, "output_mode") == "joint"
            and robot_type == "dm05_so101"
            and _form_get(values, "joint_units") == "lerobot_degrees"
            and (_form_get(values, "state_space") or "joint") == "joint"
        )
        if so101_eef_joint:
            raw_freq = _form_number(values, "control_frequency")
            if (30 if raw_freq is None else raw_freq) != 30:
                raise _WireError(400, "SO101 requires 30 Hz")
            route.control = "joint"

        output_mode = _form_get(values, "output_mode")
        if output_mode is not None and output_mode != route.control:
            raise _WireError(400, "control_mode must match output path")
        if (
            route.operation == "process_frame"
            and not so101_eef_joint
            and control_mode is not None
            and control_mode != route.control
            and not (route.control == "eef" and control_mode == "tcp")
        ):
            raise _WireError(400, "control_mode must match output path")

        for fixed_key in _FIXED_FORM_FIELDS:
            if _form_get(values, fixed_key) is not None:
                raise _WireError(
                    400, "Model, reference frame, and sampler options are fixed"
                )
        diffusion_steps = _form_number(values, "diffusion_steps")
        if diffusion_steps is not None and diffusion_steps != 10:
            raise _WireError(400, "Expected 10 diffusion steps")

        memory_enabled = _form_flags(
            values, ("memory_enabled", "enable_memory_history"), True
        )
        reset_memory = _form_flag(values, "reset_memory") or _form_flag(
            values, "episode_first_frame"
        )
        raw_images = _extract_images(route, values, uploads)
        # Nothing yields between the end of this block and the store lock, so requests
        # keep their order.
        async with store.turn(ep_key):
            decoded_images = await _decode_camera_uploads(
                raw_images,
                # the store packs pushed frames into the segments of their episode
                share=store.share_frames and route.operation == "process_frame",
            )

        if route.operation == "push_history_frame":
            assert ep_key is not None
            if not memory_enabled:
                raise _WireError(400, "Cannot push with memory disabled")
            step = _form_number(values, "logical_action_step")
            if step is None:
                raise _WireError(400, "logical_action_step required")
            chunk_idx = _form_get(values, "logical_chunk_idx")
            if chunk_idx is not None:
                try:
                    int(chunk_idx.strip())
                except ValueError as exc:
                    raise _WireError(400, "Invalid logical_chunk_idx") from exc
            if route.robot == "aloha" and any(img is None for img in decoded_images):
                raise _WireError(
                    400,
                    "ALOHA requires synchronized images from every camera for each history frame",
                )
            count = await store.push(
                ep_key, step, decoded_images, reset_memory=reset_memory
            )
            cams = robot_cameras(route.robot)
            roles = [cam for cam, img in zip(cams, decoded_images) if img is not None]
            return JSONResponse(
                {
                    "ok": True,
                    "session_id": session_id,
                    "worker": 0,
                    "buffer_size": count,
                    "history_camera_roles": roles,
                }
            )

        step = _form_number(values, "current_action_step")
        if step is None:
            if not session_id or route.control == "eef":
                step = 0
            else:
                raise _WireError(400, "current_action_step required")

        explicit_space = _form_get(values, "state_space")
        legacy_eef = route.control == "eef"
        space = (
            explicit_space
            if explicit_space is not None
            else ("eef" if legacy_eef else "joint")
        )
        if space not in DM1_FLASH_CONTROLS:
            raise _WireError(400, f"Invalid state_space {space!r}")
        if legacy_eef:
            if space != "eef":
                raise _WireError(400, "EEF output requires native EEF poses")
            if _form_get(values, "tcp_frame") is not None:
                raise _WireError(400, "Native EEF poses do not use tcp_frame")
        if route.control == "joint" and space != "joint":
            raise _WireError(400, "Joint output requires measured joint input")
        if (
            route.control == "tcp"
            and robot_width(route.robot, "joint") == robot_width(route.robot, "tcp")
            and explicit_space is None
        ):
            raise _WireError(400, "Ambiguous state width, supply state_space")
        tcp_frame = _form_get(values, "tcp_frame")
        if tcp_frame is not None and tcp_frame != CONTACT_FRAME:
            raise _WireError(400, f"TCP frame must be {CONTACT_FRAME}")

        agent_pose = (
            legacy_eef
            and explicit_space is None
            and _form_get(values, "named_states") is not None
        )
        franka_rpy = route.robot == "franka" and agent_pose
        for rot_key in (
            "rotation_format",
            "eef_rotation_format",
            "eef_state_rotation_format",
            "eef_action_rotation_format",
        ):
            for val in values.get(rot_key, []):
                if franka_rpy and val != "rpy":
                    raise _WireError(400, "Incorrect EEF rotation convention")
                if not franka_rpy and val not in ("rotvec", "rotation_vector"):
                    raise _WireError(400, "Incorrect EEF rotation convention")

        joint_units, calibration = _parse_calibration_and_units(
            route.robot, space, values
        )
        raw_states = _form_get(values, "states")
        if raw_states is None:
            raise _WireError(400, "states required")
        state_vals = _parse_state_values(
            _strict_json_loads(raw_states, "states"),
            robot_width(route.robot, space),
        )

        yam_joint_vals = None
        if agent_pose and route.robot in ("yam", "franka"):
            named = _strict_json_loads(
                _form_get(values, "named_states") or "{}", "named_states"
            )
            if not isinstance(named, dict) or "eef_states" not in named:
                raise _WireError(400, "eef_states required")
            eef_vals = _parse_state_values(named["eef_states"], len(state_vals))
            if any(abs(a - b) > 1e-6 for a, b in zip(eef_vals, state_vals)):
                raise _WireError(400, "states must match named_states.eef_states")
            if route.robot == "yam":
                if "joint_states" not in named:
                    raise _WireError(400, "YAM named_states.joint_states required")
                yam_joint_vals = _parse_state_values(
                    named["joint_states"], robot_width("yam", "joint")
                )

        include_joint_commands = _form_flag(values, "include_joint_commands")
        if include_joint_commands and not (
            route.control == "tcp" and explicit_space == "joint"
        ):
            raise _WireError(400, "TCP joint commands require measured joint feedback")

        raw_text = _form_get(values, "text")
        if raw_text is None:
            raise _WireError(400, "text required")
        instruction = raw_text.strip()
        if not instruction or len(instruction) > 4096:
            raise _WireError(400, "Provide task text of at most 4096 characters")

        allow_tol = (
            route.control == "eef"
            or _form_get(values, "named_states") is not None
            or route.robot in ("dosw1", "so101", "so101_nexarm", "arx5", "piperx")
            or (route.robot == "aloha" and _form_get(values, "batch_size") is not None)
        )
        clear_hist, selected_hist, ep_gen, seq_at_select = await store.select(
            ep_key,
            step=step,
            instruction=instruction,
            memory_enabled=memory_enabled,
            reset_memory=reset_memory,
            tolerance_steps=5 if allow_tol else 0,
        )
        cams = robot_cameras(route.robot)
        cam_images: dict[str, np.ndarray] = {}
        for cam, img in zip(cams, decoded_images):
            if img is None:
                raise _WireError(400, f"Missing required camera {cam!r}")
            cam_images[cam] = img

        history_by_cam: dict[str, list[tuple[int, np.ndarray]]] = {c: [] for c in cams}
        history_steps: list[int] = []
        for h_step, h_frame in selected_hist:
            history_steps.append(h_step)
            for cam, img in zip(cams, h_frame):
                if img is not None:
                    history_by_cam[cam].append((h_step, img))

        payload = {
            "input": {
                "task": instruction,
                "observation": {
                    "images": cam_images,
                    "state": state_vals,
                    "mode": route.mode,
                    "robot": route.robot,
                    "control": route.control,
                    "state_space": space,
                    "joint_units": joint_units,
                    "calibration": calibration,
                    "franka_rpy": franka_rpy,
                    "yam_joint_values": yam_joint_vals,
                    "include_joint_commands": include_joint_commands,
                    "include_ik_diagnostics": _form_flag(
                        values, "include_ik_diagnostics"
                    ),
                    "include_history_diagnostics": _form_flag(
                        values, "include_history_diagnostics"
                    ),
                    "so101_eef_joint": so101_eef_joint,
                    "history_frames": history_by_cam,
                    "history_steps": history_steps,
                    "current_action_step": step,
                },
            },
            "parameters": {
                "num_inference_steps": 10,
            },
            "runtime": {
                "return_timing": True,
                "output_format": "list",
            },
        }
        output = await infer_action(payload, request.app.state.server_args)
        if ep_key is not None:
            await store.finish(
                ep_key,
                step=step,
                instruction=instruction,
                memory_enabled=memory_enabled,
                clear=clear_hist,
                expected_generation=ep_gen,
                clear_up_to_seq=seq_at_select,
            )
        dexinf = dict(output["extras"]["dexinf"])
        timings = dict(dexinf.get("timings") or {})
        timings["server_ms"] = (time.perf_counter() - started) * 1000.0
        dexinf["timings"] = timings
        tp_size = int(request.app.state.server_args.tp_size)
        if unified:
            dexinf["actions"] = dexinf["response"]
            dexinf["metadata"] = {
                "latency_ms": timings["server_ms"],
                "model_ms": timings.get("total_ms"),
                "mode": dexinf["mode"],
                "robot_type": dexinf["robot"],
                "output": dexinf["output"],
                "state_space": space,
                "tensor_parallel_size": tp_size,
            }
        return _attach_dm05_headers(
            JSONResponse(dexinf),
            dexinf,
            tp_size=tp_size,
        )
    except _WireError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.message})
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except ActionDeadlineExpiredError as exc:
        return JSONResponse(status_code=504, content={"error": str(exc)})
    except RuntimeError as exc:
        msg = str(exc)
        if "DM1 prompt exceeds" in msg:
            status = 400
        elif "CoT" in msg:
            status = 502
        else:
            status = 500
        return JSONResponse(status_code=status, content={"error": msg})


def _prepare_standard_action_payload(
    payload: dict[str, Any], server_args: Any
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Expected an action request mapping")
    normalized = dict(payload)
    raw_params = normalized.get("parameters")
    if raw_params is not None and not isinstance(raw_params, dict):
        raise ValueError("Expected 'parameters' to be a mapping")
    params = dict(raw_params or {})
    if "input" in normalized:
        raw_inp = normalized.get("input")
        if raw_inp is not None and not isinstance(raw_inp, dict):
            raise ValueError("Expected 'input' to be a mapping")
        inp = dict(raw_inp or {})
        raw_obs = inp.get("observation")
        if raw_obs is not None and not isinstance(raw_obs, dict):
            raise ValueError("Expected 'input.observation' to be a mapping")
        obs = dict(raw_obs or {})
        for key in _OBSERVATION_PARAM_KEYS:
            if key in params and key not in obs:
                obs[key] = params[key]
        robot = (
            str(
                obs.get("robot")
                or params.get("robot")
                or server_args.pipeline_config.default_robot
            )
            .strip()
            .lower()
        )
        if robot in DM1_FLASH_ROBOTS:
            imgs = (
                dict(obs.get("images") or {})
                if isinstance(obs.get("images"), dict)
                else {}
            )
            for cam in robot_cameras(robot):
                if cam in obs and cam not in imgs:
                    imgs[cam] = obs[cam]
                full = f"observation.images.{cam}"
                if full in obs and cam not in imgs:
                    imgs[cam] = obs[full]
            if imgs:
                obs["images"] = imgs
        inp["observation"] = obs
        normalized["input"] = inp
    else:
        for key in _OBSERVATION_PARAM_KEYS:
            if key in params and key not in normalized:
                normalized[key] = params[key]
    return normalized


router = APIRouter(tags=["actions", "dm1-flash"])

router.add_api_route(
    "/v1/actions/metadata", action_api.action_metadata_endpoint, methods=["GET"]
)
router.add_api_route(
    "/v1/actions/sessions/{session_id:path}",
    action_api.release_action_session,
    methods=["DELETE"],
    status_code=204,
)


@router.post("/v1/actions/generations")
async def create_dm1_action_generation(request: Request):
    server_args = request.app.state.server_args
    content_type = request.headers.get("content-type", "").lower()
    wants_msgpack = action_api._wants_msgpack(request)
    try:
        if "msgpack" in content_type:
            payload = unpack_msgpack(await request.body())
        else:
            payload = await request.json()
        payload = _prepare_standard_action_payload(payload, server_args)
        if wants_msgpack:
            action_api._prefer_numpy_output(payload)
        output = await infer_action(payload, server_args)
        if action_api._response_format(payload) == "raw":
            resp_data = action_raw_response(output, preserve_numpy=wants_msgpack)
        else:
            resp_data = action_generation_response(
                output, server_args, preserve_numpy=wants_msgpack
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ActionDeadlineExpiredError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        if "DM1 prompt exceeds" in msg:
            raise HTTPException(status_code=400, detail=msg) from exc
        if "CoT" in msg:
            raise HTTPException(status_code=502, detail=msg) from exc
        raise
    if wants_msgpack:
        return Response(
            content=pack_msgpack(resp_data), media_type="application/msgpack"
        )
    return orjson_response(resp_data)


@router.websocket("/v1/actions/realtime")
async def dm1_action_realtime_ws(websocket: WebSocket):
    server_args = websocket.app.state.server_args

    def _prepare(payload: dict[str, Any]) -> None:
        prepared = _prepare_standard_action_payload(payload, server_args)
        payload.clear()
        payload.update(prepared)
        action_api._prefer_numpy_output(payload)

    await run_action_msgpack_ws(
        websocket,
        server_args,
        prepare_payload=_prepare,
        build_response=lambda output: action_generation_response(
            output, server_args, preserve_numpy=True
        ),
    )


async def _handle_unified_infer(request: Request) -> Response:
    try:
        content_type = request.headers.get("content-type", "")
        mime = content_type.split(chr(59), 1)[0].strip().lower()
        if mime == "application/json":
            values, uploads = await _read_json_infer_payload(request)
        elif mime in ("multipart/form-data", "application/x-www-form-urlencoded"):
            values, uploads = await _read_form_and_uploads(request)
        else:
            raise _WireError(
                400,
                "Expected multipart/form-data, application/json, or application/x-www-form-urlencoded",
            )
        mode, robot, control = _resolve_unified_route(request, values)
    except _WireError as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.message})
    return await _handle_dexinf_operation(
        request,
        mode,
        robot,
        control,
        None,
        "process_frame",
        preloaded=(values, uploads),
        unified=True,
    )


@router.get("/ready")
async def dm1_ready_endpoint(request: Request) -> JSONResponse:
    return _health_response(request, _build_health_info(request))


@router.post("/v1/infer")
async def dm1_unified_infer_endpoint(request: Request) -> Response:
    return await _handle_unified_infer(request)


@router.post("/process_frame")
async def dm1_unified_process_frame_alias(request: Request) -> Response:
    return await _handle_unified_infer(request)


def _register_explicit_dexinf_routes() -> None:
    for robot_name in DM1_FLASH_ROBOTS:

        def _make_robot_meta(rname: str):
            async def _meta() -> JSONResponse:
                return JSONResponse(robot_metadata(rname))

            return _meta

        router.add_api_route(
            f"/{robot_name}/metadata",
            _make_robot_meta(robot_name),
            methods=["GET"],
        )

    for mode_prefix in ("cot", "no_cot", "nocot"):

        def _make_mode_health(mp: str):
            async def _mhealth(request: Request) -> JSONResponse:
                try:
                    mode = _MODE_ALIASES[mp]
                    _require_mode_enabled(request, mode)
                    info = _build_health_info(request)
                    info["enable_cot"] = mode == "cot"
                    return _health_response(request, info)
                except _WireError as exc:
                    return JSONResponse(
                        status_code=exc.status_code, content={"error": exc.message}
                    )

            return _mhealth

        def _make_mode_meta(mp: str):
            async def _mmeta(request: Request, robot: str) -> JSONResponse:
                try:
                    mode = _MODE_ALIASES[mp]
                    _require_mode_enabled(request, mode)
                    if robot not in DM1_FLASH_ROBOTS:
                        raise _WireError(404, f"Unknown DM1-Flash robot {robot!r}")
                    return JSONResponse(robot_metadata(robot))
                except _WireError as exc:
                    return JSONResponse(
                        status_code=exc.status_code, content={"error": exc.message}
                    )

            return _mmeta

        def _make_scoped_health(mp: str):
            async def _shealth(
                request: Request,
                robot: str,
                control: str | None = None,
                order: str | None = None,
            ) -> JSONResponse:
                try:
                    return _health_response(
                        request,
                        _scoped_health_payload(request, mp, robot, control, order),
                    )
                except _WireError as exc:
                    return JSONResponse(
                        status_code=exc.status_code, content={"error": exc.message}
                    )

            return _shealth

        def _make_op_handler(mp: str):
            async def _op(
                request: Request,
                robot: str,
                operation: str,
                control: str | None = None,
                order: str | None = None,
            ) -> Response:
                return await _handle_dexinf_operation(
                    request, mp, robot, control, order, operation
                )

            return _op

        router.add_api_route(
            f"/{mode_prefix}/health", _make_mode_health(mode_prefix), methods=["GET"]
        )
        router.add_api_route(
            f"/{mode_prefix}/{{robot}}/metadata",
            _make_mode_meta(mode_prefix),
            methods=["GET"],
        )
        router.add_api_route(
            f"/{mode_prefix}/{{robot}}/health",
            _make_scoped_health(mode_prefix),
            methods=["GET"],
        )
        router.add_api_route(
            f"/{mode_prefix}/{{robot}}/{{control}}/health",
            _make_scoped_health(mode_prefix),
            methods=["GET"],
        )
        router.add_api_route(
            f"/{mode_prefix}/{{robot}}/{{control}}/{{order}}/health",
            _make_scoped_health(mode_prefix),
            methods=["GET"],
        )
        router.add_api_route(
            f"/{mode_prefix}/{{robot}}/{{operation}}",
            _make_op_handler(mode_prefix),
            methods=["POST"],
        )
        router.add_api_route(
            f"/{mode_prefix}/{{robot}}/{{control}}/{{operation}}",
            _make_op_handler(mode_prefix),
            methods=["POST"],
        )
        router.add_api_route(
            f"/{mode_prefix}/{{robot}}/{{control}}/{{order}}/{{operation}}",
            _make_op_handler(mode_prefix),
            methods=["POST"],
        )


_register_explicit_dexinf_routes()
