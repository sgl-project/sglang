# SPDX-License-Identifier: Apache-2.0
"""Serve Motubrain actions with a private continuation for each robot connection."""

import time
from contextlib import ExitStack
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from PIL import Image

from sglang.multimodal_gen.configs.sample.motubrain2 import _ConnectionState
from sglang.multimodal_gen.configs.sample.sampling_params import generate_request_id
from sglang.multimodal_gen.runtime.entrypoints.action import api as action_api
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    _runtime_bool,
    action_generation_response,
    action_metadata,
    action_raw_response,
    infer_action,
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.entrypoints.local_media import request_media_scope
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import temp_dir_if_disabled
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.multimodal.media_budget import check_decoded_bytes
from sglang.srt.utils.json_response import orjson_response

logger = init_logger(__name__)

router = APIRouter(tags=["actions"])
router.add_api_route(
    "/v1/actions/sessions/{session_id:path}",
    action_api.release_action_session,
    methods=["DELETE"],
    status_code=204,
)
router.add_api_route(
    "/v1/actions/metadata", action_api.action_metadata_endpoint, methods=["GET"]
)


def _client_fields(fields: dict | None) -> dict:
    if fields is not None and not isinstance(fields, dict):
        raise ValueError("Expected an action request mapping")
    return {
        key: value
        for key, value in (fields or {}).items()
        if key not in ("connection_state", "_motubrain2_connection_state")
    }


def _clean_optional_ints(mapping: dict[str, Any]) -> None:
    for key in ("num_inference_steps", "action_horizon", "action_dim"):
        if key not in mapping:
            continue
        value = mapping[key]
        if value is None:
            mapping.pop(key)
        elif isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(f"{key} must be an integer")
        else:
            mapping[key] = int(value)


def prepare_motubrain2_payload(
    payload: dict[str, Any],
    *,
    session_id: str | None = None,
    connection_state: dict | None = None,
) -> None:
    """Normalize both flat and enveloped observations before action inference."""
    if not isinstance(payload, dict):
        raise ValueError("Expected an action request mapping")
    request = _client_fields(payload)
    if "input" in request:
        inputs = _client_fields(request["input"])
        observation = _client_fields(inputs.get("observation"))
        request["input"] = {**inputs, "observation": observation}
    else:
        observation = request
    parameters = _client_fields(request.get("parameters"))
    runtime = _client_fields(request.get("runtime"))
    _clean_optional_ints(parameters)
    _clean_optional_ints(observation)
    request.update(parameters=parameters, runtime=runtime)
    for name, default in (("cuda_graph", False), ("prefix_cache", True)):
        value = runtime.get(name)
        if value is None:
            value = observation.get(f"enable_{name}")
        if value is None:
            value = observation.get(f"enable_pi_{name}")
        runtime[name] = _runtime_bool(value, default)

    native = parameters.get(
        "return_native_outputs", observation.get("return_native_outputs")
    )
    observation["return_native_outputs"] = False if native is None else native
    if session_id is not None:
        observation["session_id"] = session_id
    if connection_state is not None:
        observation["_motubrain2_connection_state"] = _ConnectionState(connection_state)
    payload.clear()
    payload.update(request)


_MULTIPART_OBSERVATION_KEYS = frozenset(
    {
        "state",
        "observation.state",
        "camera_extrinsic",
        "observation.camera_extrinsic",
        "rtc",
        "session_id",
        "reset",
        "seed",
        "history_cameras",
        "image_masks",
        "noise",
        "observation.noise",
        "images",
        "cameras",
    }
)

_MULTIPART_OBSERVATION_ALIASES = {
    "observation.camera_extrinsic": "camera_extrinsic",
}

_MULTIPART_RESERVED_KEYS = frozenset(
    {
        "camera",
        "extra_body",
        "extra_params",
        "id",
        "image_key",
        "observation",
        "parameters",
        "prompt",
        "request_id",
        "runtime",
        "task",
    }
)


def _decode_uploaded_rgb(path: str) -> Image.Image:
    try:
        with Image.open(path) as image:
            check_decoded_bytes(image.width * image.height * 3)
            return image.convert("RGB")
    except (OSError, TypeError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("invalid uploaded image") from None


def _multipart_camera_name(field_name: str, fallback_camera: str | None) -> str:
    for prefix in ("observation.images.", "images.", "cameras."):
        if field_name.startswith(prefix) and len(field_name) > len(prefix):
            return field_name[len(prefix) :]
    if field_name in ("image_reference", "input_reference") and fallback_camera:
        return fallback_camera
    return field_name


def _merged_observation_images(observation: dict[str, Any]) -> dict[str, Any]:
    cameras = observation.pop("cameras", None)
    if cameras is not None and not isinstance(cameras, dict):
        raise ValueError(
            "observation.cameras must be a mapping from camera name to image"
        )
    images = observation.get("images")
    if images is not None and not isinstance(images, dict):
        raise ValueError(
            "observation.images must be a mapping from camera name to image"
        )
    merged: dict[str, Any] = dict(cameras) if cameras is not None else {}
    if images is not None:
        merged.update(images)
    observation["images"] = merged
    return merged


async def _multipart_motubrain2_payload(
    request: Request, uploads_dir: str
) -> dict[str, Any]:
    raw_form = await request.form()
    if isinstance(raw_form.get("request_id"), str) and raw_form.get("request_id"):
        request_id = raw_form.get("request_id")
    elif isinstance(raw_form.get("id"), str) and raw_form.get("id"):
        request_id = raw_form.get("id")
    else:
        request_id = generate_request_id()
    fallback_camera = raw_form.get("camera") or raw_form.get("image_key")
    if fallback_camera is not None and not isinstance(fallback_camera, str):
        raise ValueError("camera field must be a string")
    if isinstance(fallback_camera, str):
        fallback_camera = fallback_camera.strip() or None

    observation: dict[str, Any] = {}
    parameters: dict[str, Any] = {}
    runtime: dict[str, Any] = {}
    uploaded_cameras: dict[str, list[Image.Image]] = {}

    for section_name, target in (
        ("observation", observation),
        ("parameters", parameters),
        ("runtime", runtime),
    ):
        raw_section = raw_form.get(section_name)
        if raw_section in (None, ""):
            continue
        parsed_section = action_api._parse_form_value(raw_section)
        if not isinstance(parsed_section, dict):
            raise ValueError(f"{section_name} must be a JSON object")
        target.update(parsed_section)

    for key, value in raw_form.multi_items():
        if action_api._is_form_upload(value):
            camera_name = _multipart_camera_name(key, fallback_camera)
            saved_path = await action_api._save_action_upload(
                value,
                uploads_dir,
                fallback_name="upload.bin",
            )
            uploaded_cameras.setdefault(camera_name, []).append(
                _decode_uploaded_rgb(saved_path)
            )
            continue
        if key in _MULTIPART_RESERVED_KEYS:
            continue
        parsed = action_api._parse_form_value(value)
        if key.startswith(("images.", "cameras.")):
            cam_key = _multipart_camera_name(key, fallback_camera)
            existing_images = _merged_observation_images(observation)
            existing_images[cam_key] = parsed
        elif key in _MULTIPART_OBSERVATION_KEYS or key.startswith(
            "observation.images."
        ):
            observation[_MULTIPART_OBSERVATION_ALIASES.get(key, key)] = parsed
        else:
            parameters[key] = parsed

    for extra_field in ("extra_body", "extra_params"):
        extra = action_api._parse_extra_params(raw_form.get(extra_field), extra_field)
        extra_obs = extra.pop("observation", None)
        if isinstance(extra_obs, dict):
            observation.update(extra_obs)
        elif extra_obs is not None:
            raise ValueError("observation must be a JSON object")
        extra_runtime = extra.pop("runtime", None)
        if isinstance(extra_runtime, dict):
            runtime.update(extra_runtime)
        elif extra_runtime is not None:
            raise ValueError("runtime must be a JSON object")
        for key in list(extra):
            if key in _MULTIPART_OBSERVATION_KEYS or key.startswith(
                ("observation.images.", "images.", "cameras.")
            ):
                observation[_MULTIPART_OBSERVATION_ALIASES.get(key, key)] = extra.pop(
                    key
                )
        parameters.update(extra)

    if uploaded_cameras:
        images = _merged_observation_images(observation)
        for camera_name, frames in uploaded_cameras.items():
            images[camera_name] = frames[0] if len(frames) == 1 else frames
        observation["images"] = images

    task = raw_form.get("prompt")
    if task is None:
        task = raw_form.get("task")
    if task is None:
        task = ""
    elif not isinstance(task, str):
        raise ValueError("task must be a string")

    return {
        "request_id": request_id,
        "input": {
            "task": task,
            "observation": observation,
        },
        "parameters": parameters,
        "runtime": runtime,
    }


@router.post("/v1/actions/generations")
async def create_action_generation(request: Request):
    server_args = request.app.state.server_args
    content_type = request.headers.get("content-type", "").lower()
    wants_msgpack = action_api._wants_msgpack(request)
    try:
        with ExitStack() as files:
            if "multipart/form-data" in content_type:
                uploads_dir = files.enter_context(
                    temp_dir_if_disabled(vars(server_args).get("input_save_path"))
                )
                payload = await _multipart_motubrain2_payload(request, uploads_dir)
            elif "msgpack" in content_type:
                payload = unpack_msgpack(await request.body())
            else:
                payload = await request.json()
            prepare_motubrain2_payload(payload)
            response_format = action_api._response_format(payload)
            if wants_msgpack:
                action_api._prefer_numpy_output(payload)
            output = await infer_action(payload, server_args)
            client_error = output.get("_motubrain2_client_error")
            if client_error is not None:
                raise ValueError(client_error)
            if response_format == "raw":
                response = action_raw_response(output, preserve_numpy=wants_msgpack)
            else:
                response = action_generation_response(
                    output, server_args, preserve_numpy=wants_msgpack
                )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if wants_msgpack:
        return Response(
            content=pack_msgpack(response), media_type="application/msgpack"
        )
    return orjson_response(response)


@router.websocket("/v1/actions/realtime")
async def action_realtime_ws(websocket: WebSocket):
    await _serve(websocket, raw=False)


@router.websocket("/openpi/policy")
async def openpi_policy_ws(websocket: WebSocket):
    await _serve(websocket, raw=True)


async def _serve(websocket: WebSocket, *, raw: bool) -> None:
    server_args = websocket.app.state.server_args
    session_id = uuid4().hex
    connection_state: dict[str, Any] = {}

    await websocket.accept()
    await websocket.send_bytes(pack_msgpack(action_metadata(server_args)))

    prev_total_time = None
    while True:
        try:
            start_time = time.monotonic()
            payload = unpack_msgpack(await websocket.receive_bytes())
            prepare_motubrain2_payload(
                payload, session_id=session_id, connection_state=connection_state
            )
            options = payload if raw else payload["runtime"]
            options.setdefault("output_format", "numpy")
            infer_start = time.monotonic()
            with request_media_scope():
                output = await infer_action(payload, server_args)
            client_error = output.get("_motubrain2_client_error")
            if client_error is not None:
                raise ValueError(client_error)
            connection_state = output.pop("_motubrain2_connection_state")
            response = (
                output
                if raw
                else action_generation_response(
                    output, server_args, preserve_numpy=True
                )
            )
            response.setdefault("server_timing", {})["infer_ms"] = (
                time.monotonic() - infer_start
            ) * 1000
            if prev_total_time is not None:
                response["server_timing"]["prev_total_ms"] = prev_total_time * 1000
            await websocket.send_bytes(pack_msgpack(response))
            prev_total_time = time.monotonic() - start_time
        except WebSocketDisconnect:
            break
        except (ValueError, HTTPException) as exc:
            try:
                await websocket.send_bytes(pack_msgpack({"error": str(exc)}))
            except Exception:
                pass
            await websocket.close(code=1008, reason="Invalid request")
            return
        except Exception:
            logger.exception("Motubrain2 WebSocket inference failed")
            try:
                await websocket.send_bytes(
                    pack_msgpack({"error": "Internal server error"})
                )
            except Exception:
                pass
            await websocket.close(code=1011, reason="Internal server error")
            return
