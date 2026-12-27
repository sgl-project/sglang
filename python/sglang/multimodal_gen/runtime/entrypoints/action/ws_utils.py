# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, WebSocket, WebSocketDisconnect

from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    ActionDeadlineExpiredError,
    action_metadata,
    ensure_action_payload,
    infer_action,
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.entrypoints.local_media import request_media_scope
from sglang.multimodal_gen.runtime.server_args import ServerArgs


async def run_action_msgpack_ws(
    websocket: WebSocket,
    server_args: ServerArgs,
    *,
    prepare_payload: Callable[[dict[str, Any]], None],
    build_response: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    await websocket.accept()
    await websocket.send_bytes(pack_msgpack(action_metadata(server_args)))

    prev_total_time = None
    while True:
        try:
            start_time = time.monotonic()
            payload = ensure_action_payload(
                unpack_msgpack(await websocket.receive_bytes())
            )
            prepare_payload(payload)
            infer_start = time.monotonic()
            with request_media_scope():
                output = await infer_action(payload, server_args)
            response = build_response(output)
            response.setdefault("server_timing", {})["infer_ms"] = (
                time.monotonic() - infer_start
            ) * 1000
            if prev_total_time is not None:
                response["server_timing"]["prev_total_ms"] = prev_total_time * 1000
            await websocket.send_bytes(pack_msgpack(response))
            prev_total_time = time.monotonic() - start_time
        except WebSocketDisconnect:
            break
        except ActionDeadlineExpiredError as exc:
            # A missed deadline is per request; the robot keeps its connection.
            await websocket.send_bytes(
                pack_msgpack({"error": str(exc), "error_type": "deadline_expired"})
            )
        except ValueError as exc:
            try:
                await websocket.send_bytes(pack_msgpack({"error": str(exc)}))
            except Exception:
                pass
            await websocket.close(code=1008, reason="Invalid action request")
            return
        except HTTPException:
            await websocket.close(code=1008, reason="Invalid action request")
            return
        except Exception:
            try:
                await websocket.send_bytes(
                    pack_msgpack({"error": "Internal server error"})
                )
            except Exception:
                pass
            await websocket.close(code=1011, reason="Internal server error")
            raise
