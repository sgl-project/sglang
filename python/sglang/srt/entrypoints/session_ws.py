# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Binary WebSocket endpoint (/ws/session) for StreamingSession inference.

Protocol:
- Text frames carry UTF-8 JSON control messages (open, append/generate, close, ping).
- Binary frames carry [4B uint32 BE header_len][UTF-8 JSON header][raw frames...].
- Each connection binds at most one session and auto-closes it on disconnect.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
from collections import deque
from collections.abc import Sequence
from http import HTTPStatus
from typing import Any, Optional

import msgspec
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from pydantic import TypeAdapter, ValidationError

from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    GenerateReqInput,
    OpenSessionReqInput,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.session.governance import (
    SessionGovernanceError,
    extract_explicit_owner_token_from_headers,
    extract_owner_token_from_headers,
    format_session_token,
    hash_owner_token,
    mint_session_token,
    validate_timeout,
)
from sglang.srt.utils.json_response import dumps_json, loads_json

logger = logging.getLogger(__name__)

# strict ingress bounds aligned with uvicorn's default 16 MiB ws_max_size
WS_MAX_HEADER_BYTES = 2 * 1024 * 1024
WS_MAX_FRAME_BYTES = 8 * 1024 * 1024
WS_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
WS_MAX_FRAMES_PER_TURN = 32
WS_MAX_PENDING_EVENTS = 8
_OVERFLOW_REQ_ID_SNIFF_BYTES = 4096

_HEADER_LEN_STRUCT = struct.Struct(">I")
_MODALITY_TO_FIELD = {
    "image": "image_data",
    "audio": "audio_data",
    "video": "video_data",
}


class _WsSessionParams(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    """Strict dict-format schema for client-supplied session_params over WS."""

    id: Optional[str] = None
    rid: Optional[str] = None
    offset: Optional[int] = None
    replace: Optional[bool] = None
    drop_previous_output: Optional[bool] = None
    share_history: Optional[bool] = None
    evict_attention_to: Optional[int] = None
    evict_attention_keep_first_token_ids: Optional[list[int]] = None
    mrope_positions: Optional[list[list[int]]] = None


# input_embeds is intentionally excluded: session turns require token ids
_GENERATE_PASSTHROUGH_KEYS = tuple(
    "text input_ids sampling_params rid return_logprob "
    "logprob_start_len top_logprobs_num token_ids_logprob return_hidden_states "
    "return_prompt_token_ids return_routed_experts routed_experts_start_len "
    "modalities lora_path custom_logit_processor extra_key cache_salt priority "
    "image_data video_data audio_data mm_hashes mm_content_hashes "
    "mm_routing_labels no_logs".split()
)
# single-turn shape enforcement: rejects batch-only list shapes before scheduler IPC
_STRICT_STR_KEYS = frozenset(
    "text rid lora_path custom_logit_processor extra_key cache_salt".split()
)
_STRICT_BOOL_KEYS = frozenset(
    "return_logprob return_prompt_token_ids return_routed_experts no_logs".split()
)
_STRICT_INT_KEYS = frozenset(
    "priority logprob_start_len top_logprobs_num routed_experts_start_len".split()
)
_STRICT_1D_INT_LIST_KEYS = frozenset("input_ids token_ids_logprob".split())
_STRICT_1D_STR_LIST_KEYS = frozenset("modalities mm_hashes mm_routing_labels".split())
_MEDIA_FIELD_KEYS = frozenset("image_data video_data audio_data".split())
_GENERATE_REQ_ADAPTER = TypeAdapter(GenerateReqInput)


class SessionProtocolError(ValueError):
    """Malformed WebSocket protocol frame."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_frame",
        status_code: int = HTTPStatus.BAD_REQUEST,
    ):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class SessionFrameTooLargeError(SessionProtocolError):
    """WebSocket frame or media payload exceeded configured byte or count bounds."""

    def __init__(self, message: str):
        super().__init__(
            message,
            code="payload_too_large",
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        )


def _opt_str(value: Any, name: str, *, allow_empty: bool = False) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or (not allow_empty and not value):
        raise SessionProtocolError(f"{name} must be a non-empty string.")
    return value


def _req_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise SessionProtocolError(f"{name} must be a boolean.")
    return value


def _validate_single_turn_field(key: str, val: Any) -> None:
    """Reject batch-only list shapes and non-native scalar types on single WS turns."""
    if key in _STRICT_STR_KEYS:
        if not isinstance(val, str):
            raise SessionProtocolError(f"{key} must be a string on /ws/session.")
    elif key in _STRICT_BOOL_KEYS:
        if type(val) is not bool:
            raise SessionProtocolError(f"{key} must be a boolean on /ws/session.")
    elif key in _STRICT_INT_KEYS:
        if type(val) is not int:
            raise SessionProtocolError(f"{key} must be an integer on /ws/session.")
    elif key in _STRICT_1D_INT_LIST_KEYS:
        if not isinstance(val, list) or any(type(x) is not int for x in val):
            raise SessionProtocolError(
                f"{key} must be a 1D list of integers on /ws/session."
            )
    elif key in _STRICT_1D_STR_LIST_KEYS:
        if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
            raise SessionProtocolError(
                f"{key} must be a 1D list of strings on /ws/session."
            )
    elif key == "mm_content_hashes":
        if not isinstance(val, list) or any(
            x is not None and not isinstance(x, str) for x in val
        ):
            raise SessionProtocolError(
                "mm_content_hashes must be a 1D list of optional strings on /ws/session."
            )
    elif key == "return_hidden_states":
        if isinstance(val, list):
            raise SessionProtocolError(
                "return_hidden_states does not accept batch lists on /ws/session."
            )
    elif key == "sampling_params":
        if not isinstance(val, dict):
            raise SessionProtocolError("sampling_params must be a JSON object.")
    elif key in _MEDIA_FIELD_KEYS:
        if isinstance(val, list) and any(isinstance(x, list) for x in val):
            raise SessionProtocolError(
                f"{key} does not accept nested batch lists on /ws/session."
            )


def _event_payload_size(ev: dict[str, Any]) -> int:
    raw_bytes = ev.get("bytes")
    if raw_bytes is not None:
        return len(raw_bytes)
    raw_text = ev.get("text")
    return len(raw_text.encode("utf-8")) if raw_text is not None else 0


def _sniff_request_id(ev: dict[str, Any]) -> Optional[str]:
    """Best-effort request_id extraction for an overflowed frame without retaining it."""
    raw_text = ev.get("text")
    if raw_text is not None and len(raw_text) <= _OVERFLOW_REQ_ID_SNIFF_BYTES:
        try:
            parsed = loads_json(raw_text.encode("utf-8"))
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict) and isinstance(parsed.get("request_id"), str):
            return parsed["request_id"]
        return None
    raw_bytes = ev.get("bytes")
    if raw_bytes is not None and len(raw_bytes) >= 4:
        hlen = _HEADER_LEN_STRUCT.unpack_from(raw_bytes, 0)[0]
        if 0 < hlen <= _OVERFLOW_REQ_ID_SNIFF_BYTES and 4 + hlen <= len(raw_bytes):
            try:
                parsed = loads_json(memoryview(raw_bytes)[4 : 4 + hlen])
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict) and isinstance(parsed.get("request_id"), str):
                return parsed["request_id"]
    return None


def _http_status_to_error_code(status_code: int) -> str:
    if status_code == HTTPStatus.FORBIDDEN:
        return "session_unauthorized"
    if status_code == HTTPStatus.TOO_MANY_REQUESTS:
        return "too_many_sessions"
    if status_code == HTTPStatus.BAD_REQUEST:
        return "invalid_request"
    return "request_failed"


def encode_ws_binary_frame(
    header: dict[str, Any], frames: Sequence[bytes] = ()
) -> bytes:
    """Pack a JSON header and raw binary frames into a single WS binary message."""
    if frames and "binary_frames" not in header:
        header = {**header, "binary_frames": [len(f) for f in frames]}
    hdr_bytes = dumps_json(header)
    buf = bytearray(4 + len(hdr_bytes) + sum(len(f) for f in frames))
    _HEADER_LEN_STRUCT.pack_into(buf, 0, len(hdr_bytes))
    pos = 4 + len(hdr_bytes)
    buf[4:pos] = hdr_bytes
    for frame in frames:
        end = pos + len(frame)
        buf[pos:end] = frame
        pos = end
    return bytes(buf)


def _parse_binary_frame_specs(
    raw_specs: Any, trailing: int, *, max_frame_bytes: int, max_frames_per_turn: int
) -> list[tuple[int, str]]:
    if raw_specs is None:
        if trailing == 0:
            return []
        if trailing > max_frame_bytes:
            raise SessionFrameTooLargeError("Binary frame exceeds frame byte limit.")
        return [(trailing, "image")]
    if not isinstance(raw_specs, list):
        raise SessionProtocolError("binary_frames must be a list.")
    if len(raw_specs) > max_frames_per_turn:
        raise SessionFrameTooLargeError("Binary frame count exceeds per-turn limit.")

    parsed: list[tuple[int, str]] = []
    total = 0
    for idx, spec in enumerate(raw_specs):
        if type(spec) is int:
            size, modality = spec, "image"
        elif isinstance(spec, dict):
            size, modality = spec.get("size"), spec.get("modality", "image")
            if type(size) is not int or modality not in _MODALITY_TO_FIELD:
                raise SessionProtocolError(
                    f"binary_frames[{idx}] needs int size and valid modality."
                )
        else:
            raise SessionProtocolError(f"binary_frames[{idx}] must be int or dict.")
        if size <= 0:
            raise SessionProtocolError(f"binary_frames[{idx}] size must be positive.")
        if size > max_frame_bytes:
            raise SessionFrameTooLargeError(
                f"binary_frames[{idx}] exceeds frame byte limit."
            )
        total += size
        parsed.append((size, modality))
    if total != trailing:
        raise SessionProtocolError(
            f"Binary frame sizes sum to {total}, expected {trailing} trailing bytes."
        )
    return parsed


def decode_ws_binary_frame(
    payload: bytes,
    *,
    max_message_bytes: int = WS_MAX_MESSAGE_BYTES,
    max_header_bytes: int = WS_MAX_HEADER_BYTES,
    max_frame_bytes: int = WS_MAX_FRAME_BYTES,
    max_frames_per_turn: int = WS_MAX_FRAMES_PER_TURN,
) -> tuple[dict[str, Any], dict[str, list[bytes]]]:
    """Decode and validate a binary WebSocket message into (header, media_by_modality)."""
    plen = len(payload)
    # 1. enforce total message and header caps before parsing JSON
    if plen > max_message_bytes:
        raise SessionFrameTooLargeError("Binary message exceeds message byte limit.")
    if plen < 4:
        raise SessionProtocolError("Binary message missing 4-byte header length.")
    hlen = _HEADER_LEN_STRUCT.unpack_from(payload, 0)[0]
    if hlen == 0 or 4 + hlen > plen:
        raise SessionProtocolError("Invalid binary message header length.")
    if hlen > max_header_bytes:
        raise SessionFrameTooLargeError("Binary header exceeds header byte limit.")

    # 2. parse JSON control header from a zero-copy view
    body_start = 4 + hlen
    try:
        header = loads_json(memoryview(payload)[4:body_start])
    except json.JSONDecodeError as exc:
        raise SessionProtocolError(f"Invalid JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise SessionProtocolError("Binary message header must be a JSON object.")

    # 3. validate frame descriptors and slice raw media payloads
    specs = _parse_binary_frame_specs(
        header.get("binary_frames"),
        plen - body_start,
        max_frame_bytes=max_frame_bytes,
        max_frames_per_turn=max_frames_per_turn,
    )
    media: dict[str, list[bytes]] = {}
    pos = body_start
    for size, modality in specs:
        media.setdefault(modality, []).append(payload[pos : pos + size])
        pos += size
    return header, media


class _WebSocketRequestAdapter:
    """Minimal request proxy for TokenizerManager disconnect and header reads."""

    def __init__(self, websocket: WebSocket):
        self.headers = websocket.headers
        self._disconnected = False

    def mark_disconnected(self) -> None:
        self._disconnected = True

    async def is_disconnected(self) -> bool:
        return self._disconnected


class SessionWebSocketConnection:
    """Persistent WebSocket session lifecycle controller for one client connection."""

    def __init__(
        self,
        websocket: WebSocket,
        tokenizer_manager: Any,
        *,
        max_message_bytes: int = WS_MAX_MESSAGE_BYTES,
        max_header_bytes: int = WS_MAX_HEADER_BYTES,
        max_frame_bytes: int = WS_MAX_FRAME_BYTES,
        max_frames_per_turn: int = WS_MAX_FRAMES_PER_TURN,
    ):
        self.websocket = websocket
        self.tokenizer_manager = tokenizer_manager
        self._limits = {
            "max_message_bytes": max_message_bytes,
            "max_header_bytes": max_header_bytes,
            "max_frame_bytes": max_frame_bytes,
            "max_frames_per_turn": max_frames_per_turn,
        }
        self._bound_session_id: Optional[str] = None
        self._bound_owner_digest: Optional[str] = None
        # bounded FIFO of pipelined events received while watching for disconnect
        self._pending_events: deque[dict[str, Any]] = deque()
        self._pending_bytes: int = 0
        self._watcher: Optional[asyncio.Task] = None

    async def _handle_watched_event(
        self, ev: dict[str, Any], *, raise_on_disconnect: bool
    ) -> None:
        """Buffer a watched frame or immediately reject overflow without canceling the active turn."""
        if ev["type"] == "websocket.disconnect":
            if raise_on_disconnect:
                raise WebSocketDisconnect(code=ev.get("code", 1000))
            self._pending_events.append(ev)
            return
        size = _event_payload_size(ev)
        if (
            len(self._pending_events) < WS_MAX_PENDING_EVENTS
            and self._pending_bytes + size <= self._limits["max_message_bytes"]
        ):
            self._pending_events.append(ev)
            self._pending_bytes += size
            return
        # reject only the overflowing incoming frame with its own request_id and drop its payload
        overflow_req_id = _sniff_request_id(ev)
        ev = None
        try:
            await self._send_error(
                "payload_too_large",
                "Too many pipelined messages buffered during active turn.",
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                request_id=overflow_req_id,
            )
        except (WebSocketDisconnect, RuntimeError):
            if raise_on_disconnect:
                raise

    def _pop_pending_event(self) -> Optional[dict[str, Any]]:
        if not self._pending_events:
            return None
        ev = self._pending_events.popleft()
        if ev["type"] != "websocket.disconnect":
            self._pending_bytes = max(0, self._pending_bytes - _event_payload_size(ev))
        return ev

    async def _send_json(
        self, payload: dict[str, Any], *, request_id: Optional[str] = None
    ) -> None:
        if request_id is not None:
            payload["request_id"] = request_id
        await self.websocket.send_text(dumps_json(payload).decode("utf-8"))

    async def _send_error(
        self,
        code: str,
        message: str,
        status_code: int = HTTPStatus.BAD_REQUEST,
        request_id: Optional[str] = None,
    ) -> None:
        body = {
            "type": "error",
            "code": code,
            "status_code": int(status_code),
            "message": message,
        }
        await self._send_json(body, request_id=request_id)

    def _require_single_dp(self) -> None:
        if get_parallel().num_dp_ranks > 1:
            raise SessionProtocolError(
                "WebSocket /ws/session is not supported when num_dp_ranks > 1 "
                "(--dp-size or --attn-dp-size > 1).",
                code="unsupported_configuration",
                status_code=HTTPStatus.NOT_IMPLEMENTED,
            )

    def _resolve_turn_owner_digest(
        self, target_sid: str, msg: dict[str, Any]
    ) -> Optional[str]:
        if target_sid == self._bound_session_id and "session_token" not in msg:
            return self._bound_owner_digest
        explicit = _opt_str(msg.get("session_token"), "session_token")
        tok = extract_owner_token_from_headers(
            self.websocket.headers, explicit_token=explicit
        )
        return hash_owner_token(tok)

    async def _handle_open(
        self, msg: dict[str, Any], request_id: Optional[str]
    ) -> None:
        self._require_single_dp()
        if self._bound_session_id is not None:
            await self._send_error(
                "session_already_open",
                f"Connection already owns open session {self._bound_session_id}.",
                HTTPStatus.CONFLICT,
                request_id,
            )
            return

        capacity = msg.get("capacity_of_str_len")
        if type(capacity) is not int or capacity <= 0:
            raise SessionProtocolError(
                "open requires positive int capacity_of_str_len."
            )
        streaming = _req_bool(msg.get("streaming", True), "streaming")
        eviction = _req_bool(msg.get("attention_eviction", False), "attention_eviction")
        sid = _opt_str(msg.get("session_id"), "session_id")
        timeout = validate_timeout(msg.get("timeout"))
        explicit = _opt_str(msg.get("session_token"), "session_token")

        # ignore shared --api-key bearer headers so distinct WS clients get distinct tokens
        owner_tok = extract_explicit_owner_token_from_headers(
            self.websocket.headers, explicit_token=explicit
        )
        minted = mint_session_token() if owner_tok is None else None
        if minted is not None:
            owner_tok = format_session_token(minted)
        owner_digest = hash_owner_token(owner_tok)

        open_req = OpenSessionReqInput(
            capacity_of_str_len=capacity,
            session_id=sid,
            streaming=streaming,
            timeout=timeout,
            attention_eviction=eviction,
            owner_digest=owner_digest,
        )
        opened_id = await self.tokenizer_manager.open_session(open_req, None)
        if opened_id is None:
            await self._send_error(
                "session_open_failed",
                "Failed to open session; check duplicate id or attention_eviction.",
                request_id=request_id,
            )
            return

        self._bound_session_id, self._bound_owner_digest = opened_id, owner_digest
        reply: dict[str, Any] = {
            "type": "opened",
            "session_id": opened_id,
            "streaming": streaming,
            "attention_eviction": eviction,
            "timeout": open_req.timeout,
        }
        tok_out = minted if minted is not None else explicit
        if tok_out is not None:
            reply["session_token"] = tok_out
        await self._send_json(reply, request_id=request_id)

    def _build_generate_req(
        self, msg: dict[str, Any], media: dict[str, list[bytes]]
    ) -> tuple[GenerateReqInput, str]:
        self._require_single_dp()
        if msg.get("input_embeds") is not None:
            raise SessionProtocolError("input_embeds is not supported on /ws/session.")

        raw_sp = msg.get("session_params")
        if raw_sp is None:
            sp: dict[str, Any] = {}
        elif isinstance(raw_sp, dict):
            try:
                msgspec.convert(raw_sp, _WsSessionParams, strict=True)
            except msgspec.ValidationError as exc:
                raise SessionProtocolError(f"Invalid session_params: {exc}") from exc
            sp = dict(raw_sp)
        else:
            raise SessionProtocolError("session_params must be a JSON object.")

        target_sid = _opt_str(sp.get("id"), "session_params.id")
        if target_sid is None:
            if self._bound_session_id is None:
                raise SessionProtocolError("No open session.", code="session_not_open")
            target_sid = sp["id"] = self._bound_session_id

        digest = self._resolve_turn_owner_digest(target_sid, msg)
        if digest is not None:
            sp["owner_digest"] = digest

        kw: dict[str, Any] = {
            "stream": _req_bool(msg.get("stream", False), "stream"),
            "session_params": sp,
        }
        for key in _GENERATE_PASSTHROUGH_KEYS:
            val = msg.get(key)
            if val is None:
                continue
            _validate_single_turn_field(key, val)
            kw[key] = val
        for mod in media:
            field_name = _MODALITY_TO_FIELD[mod]
            if field_name in kw:
                raise SessionProtocolError(
                    f"Cannot supply both binary {mod} frames and JSON {field_name}."
                )

        # validate control fields against native GenerateReqInput types before dispatch
        try:
            obj = _GENERATE_REQ_ADAPTER.validate_python(kw)
        except ValidationError as exc:
            raise SessionProtocolError(f"Invalid generate request: {exc}") from exc

        # attach raw binary frames after schema validation to avoid copying payloads
        if "image" in media:
            obj.image_data = media["image"]
        if "audio" in media:
            obj.audio_data = media["audio"]
        if "video" in media:
            obj.video_data = media["video"]
        return obj, target_sid

    async def _next_with_disconnect_watch(self, gen) -> Any:
        """Await the next generator item while continuously watching for disconnect."""
        step = asyncio.create_task(gen.__anext__())
        try:
            while True:
                if self._watcher is None:
                    self._watcher = asyncio.create_task(self.websocket.receive())
                watcher = self._watcher
                done, _ = await asyncio.wait(
                    (step, watcher), return_when=asyncio.FIRST_COMPLETED
                )
                if watcher in done:
                    self._watcher = None
                    ev = watcher.result()
                    watcher = None
                    await self._handle_watched_event(ev, raise_on_disconnect=True)
                    ev = None
                    if step in done:
                        return step.result()
                    # re-arm on next loop iteration so later disconnect still aborts
                    continue
                return step.result()
        except BaseException:
            if not step.done():
                step.cancel()
                await asyncio.gather(step, return_exceptions=True)
            raise

    async def _cleanup_watcher(self) -> None:
        watcher, self._watcher = self._watcher, None
        if watcher is None:
            return
        if not watcher.done():
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        elif not watcher.cancelled() and watcher.exception() is None:
            ev = watcher.result()
            watcher = None
            await self._handle_watched_event(ev, raise_on_disconnect=False)
            ev = None

    async def _handle_generate(
        self,
        msg: dict[str, Any],
        media: dict[str, list[bytes]],
        request_id: Optional[str],
    ) -> None:
        obj, sid = self._build_generate_req(msg, media)
        adapter = _WebSocketRequestAdapter(self.websocket)
        gen = self.tokenizer_manager.generate_request(obj, adapter)
        try:
            if obj.stream:
                while True:
                    try:
                        out = await self._next_with_disconnect_watch(gen)
                    except StopAsyncIteration:
                        break
                    await self._send_json(
                        {"type": "chunk", "session_id": sid, "data": out},
                        request_id=request_id,
                    )
                await self._send_json(
                    {"type": "done", "session_id": sid}, request_id=request_id
                )
            else:
                out = await self._next_with_disconnect_watch(gen)
                await self._send_json(
                    {"type": "response", "session_id": sid, "data": out},
                    request_id=request_id,
                )
        except (WebSocketDisconnect, RuntimeError):
            adapter.mark_disconnected()
            raise
        finally:
            await self._cleanup_watcher()
            # rely on generate_request's identity-checked cleanup on GeneratorExit
            await gen.aclose()
            # drop raw media buffer references immediately after turn completion
            obj.image_data = obj.video_data = obj.audio_data = None
            media.clear()

    async def _handle_close(
        self, msg: dict[str, Any], request_id: Optional[str]
    ) -> None:
        sid = _opt_str(msg.get("session_id"), "session_id") or self._bound_session_id
        if sid is None:
            await self._send_error(
                "session_not_open", "No open session to close.", request_id=request_id
            )
            return
        digest = self._resolve_turn_owner_digest(sid, msg)
        await self.tokenizer_manager.close_session(
            CloseSessionReqInput(session_id=sid, owner_digest=digest), None
        )
        if sid == self._bound_session_id:
            self._bound_session_id = self._bound_owner_digest = None
        await self._send_json(
            {"type": "closed", "session_id": sid}, request_id=request_id
        )

    async def _close_bound_session(self) -> None:
        sid, digest = self._bound_session_id, self._bound_owner_digest
        if sid is None:
            return
        self._bound_session_id = self._bound_owner_digest = None
        try:
            req = CloseSessionReqInput(session_id=sid, owner_digest=digest)
            await asyncio.shield(self.tokenizer_manager.close_session(req, None))
            logger.info("[session_ws] Auto-closed session %s on disconnect", sid)
        except Exception:
            logger.exception("[session_ws] Failed to auto-close session %s", sid)

    async def _dispatch_message(
        self, msg: dict[str, Any], media: dict[str, list[bytes]], *, is_binary: bool
    ) -> None:
        req_id = _opt_str(msg.get("request_id"), "request_id", allow_empty=True)
        mtype = msg.get("type", "generate" if is_binary else None)
        if not isinstance(mtype, str):
            raise SessionProtocolError("Message must include string 'type'.")
        try:
            if mtype == "open":
                if media:
                    raise SessionProtocolError("open does not accept binary frames.")
                await self._handle_open(msg, req_id)
            elif mtype in ("generate", "append"):
                await self._handle_generate(msg, media, req_id)
            elif mtype == "close":
                if media:
                    raise SessionProtocolError("close does not accept binary frames.")
                await self._handle_close(msg, req_id)
            elif mtype == "ping":
                await self._send_json({"type": "pong"}, request_id=req_id)
            else:
                raise SessionProtocolError(f"Unsupported message type: {mtype!r}.")
        except SessionProtocolError as exc:
            await self._send_error(exc.code, str(exc), exc.status_code, req_id)
        except SessionGovernanceError as exc:
            await self._send_error(exc.error_code, str(exc), exc.status_code, req_id)
        except HTTPException as exc:
            await self._send_error(
                _http_status_to_error_code(exc.status_code),
                str(exc.detail),
                exc.status_code,
                req_id,
            )
        except ValueError as exc:
            await self._send_error("invalid_request", str(exc), request_id=req_id)

    def _decode_text(self, raw_text: str) -> dict[str, Any]:
        max_hdr = self._limits["max_header_bytes"]
        if len(raw_text) > max_hdr:
            raise SessionFrameTooLargeError("Text message exceeds header byte limit.")
        raw = raw_text.encode("utf-8")
        if len(raw) > max_hdr:
            raise SessionFrameTooLargeError("Text message exceeds header byte limit.")
        try:
            msg = loads_json(raw)
        except json.JSONDecodeError as exc:
            raise SessionProtocolError(f"Invalid JSON message: {exc}") from exc
        if not isinstance(msg, dict):
            raise SessionProtocolError("Text message must be a JSON object.")
        return msg

    async def run(self) -> None:
        """Main receive-dispatch loop with guaranteed per-event buffer and disconnect cleanup."""
        try:
            while True:
                ev = self._pop_pending_event()
                if ev is None:
                    ev = await self.websocket.receive()
                raw_bytes = raw_text = None
                media: dict[str, list[bytes]] = {}
                try:
                    ev_type = ev["type"]
                    if ev_type == "websocket.disconnect":
                        return
                    if ev_type != "websocket.receive":
                        continue
                    raw_bytes, raw_text = ev.get("bytes"), ev.get("text")
                    ev = None
                    if raw_bytes is not None:
                        msg, media = decode_ws_binary_frame(raw_bytes, **self._limits)
                        raw_bytes = None
                        await self._dispatch_message(msg, media, is_binary=True)
                    elif raw_text is not None:
                        msg = self._decode_text(raw_text)
                        raw_text = None
                        await self._dispatch_message(msg, media, is_binary=False)
                except SessionProtocolError as exc:
                    await self._send_error(exc.code, str(exc), exc.status_code)
                finally:
                    # release every event, raw buffer, and decoded slice before next receive()
                    ev = raw_bytes = raw_text = None
                    media.clear()
        except WebSocketDisconnect:
            logger.debug("[session_ws] client disconnected")
        finally:
            self._pending_events.clear()
            self._pending_bytes = 0
            await self._close_bound_session()


async def handle_session_websocket(
    websocket: WebSocket, tokenizer_manager: Any, **limits: int
) -> None:
    """FastAPI WebSocket entrypoint for /ws/session."""
    try:
        await websocket.accept()
    except (WebSocketDisconnect, RuntimeError):
        return
    conn = SessionWebSocketConnection(websocket, tokenizer_manager, **limits)
    try:
        await conn.run()
    except Exception:
        logger.exception("[session_ws] unexpected error in session websocket")
        try:
            await conn._send_error(
                "internal_error",
                "Internal server error.",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        except (WebSocketDisconnect, RuntimeError):
            pass
    finally:
        try:
            await websocket.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
