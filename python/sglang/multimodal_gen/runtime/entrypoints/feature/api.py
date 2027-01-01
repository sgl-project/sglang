# SPDX-License-Identifier: Apache-2.0
"""``/v1/features``: image features of a vision encoder."""

import asyncio
import math
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import msgspec
import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from PIL import Image
from requests import RequestException

from sglang.multimodal_gen.configs.sample.dinov3 import DINOv3SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.action.api import _wants_msgpack
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    _decode_b64_image,
    _uint8_pixels,
    pack_msgpack,
)
from sglang.multimodal_gen.runtime.entrypoints.local_media import admit_media
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    async_scheduler_client,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.vision import load_image
from sglang.srt.multimodal.media_budget import check_decoded_bytes
from sglang.srt.utils.json_response import dumps_json, orjson_response

router = APIRouter(prefix="/v1/features", tags=["features"])

# A JSON call holds the GIL from start to end, so large arrays are encoded, and pixel
# lists decoded, in pieces. The size is arbitrary.
_MAX_VALUES_PER_ENCODE = 1 << 20


class FeatureParameters(msgspec.Struct, forbid_unknown_fields=True):
    outputs: tuple[str, ...] = ("cls", "patch")
    layers: tuple[int, ...] | None = None
    size: tuple[int, int] | None = None


class FeatureRuntime(msgspec.Struct, forbid_unknown_fields=True):
    return_timing: bool = True


class FeatureRequest(msgspec.Struct, forbid_unknown_fields=True):
    # Pixel lists as undecoded rows.
    images: list[str | dict[Any, Any] | list[msgspec.Raw]]
    parameters: FeatureParameters = msgspec.field(default_factory=FeatureParameters)
    runtime: FeatureRuntime = msgspec.field(default_factory=FeatureRuntime)
    request_id: str | None = None
    # Accepted and ignored: one server serves one checkpoint.
    model: str | None = None


def _packed_pixels(value: dict[Any, Any]) -> np.ndarray | None:
    """An array in the form of ``pack_msgpack``, if it is uint8 [H, W, 3]."""
    data, dtype, shape = (
        value.get(key.encode(), value.get(key)) for key in ("data", "dtype", "shape")
    )
    if (
        dtype not in ("|u1", "uint8")
        or not isinstance(data, bytes)
        or not isinstance(shape, list)
        or shape[2:] != [3]
        or not all(isinstance(edge, int) and edge > 0 for edge in shape)
        or len(data) != math.prod(shape)
    ):
        return None
    return np.frombuffer(data, dtype=np.uint8).reshape(shape)


def _image_source(
    value: str | dict[Any, Any] | list[msgspec.Raw], decode: Callable[..., Any]
) -> str | dict[Any, Any] | np.ndarray | None:
    """``value`` in an accepted form, else None; pixels as an array, no image decoded."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if "__ndarray__" in value or b"__ndarray__" in value:
            return _packed_pixels(value)
        return value if "b64_json" in value or "base64" in value else None
    # Never np.asarray: it pads strings to the longest one. Images in a nested list
    # would escape the limits.
    try:
        return np.concatenate([_uint8_pixels([decode(row)]) for row in value])
    except (LookupError, ValueError):
        return None


def _load_images(
    values: list[Any], decode: Callable[..., Any]
) -> list[Image.Image | np.ndarray]:
    """Request images -> PIL images or pixel arrays, within one decode budget."""
    sources = [_image_source(value, decode) for value in values]
    for index, source in enumerate(sources):
        if source is None:
            raise ValueError(
                f"images[{index}] must be a URL, a base64 string, "
                '{"b64_json": ...} or [H][W][3] uint8 pixels'
            )
    images = []
    decoded_bytes = 0
    for index, source in enumerate(sources):
        try:
            if isinstance(source, str):
                image = load_image(admit_media(source))
            elif isinstance(source, dict):
                image = _decode_b64_image(source)
            else:
                image = source
            decoded_bytes += (
                image.nbytes
                if isinstance(image, np.ndarray)
                else image.width * image.height * 3
            )
            check_decoded_bytes(decoded_bytes)
        except HTTPException:  # A refused local path, worded for the client.
            raise
        # Fetch errors are sanitized; Pillow's can name server paths and addresses, and
        # have many types for a broken file.
        except (ValueError, RequestException) as error:
            raise ValueError(f"images[{index}]: {error}") from None
        except Exception:
            raise ValueError(f"images[{index}] could not be loaded") from None
        images.append(image)
    return images


def _build_sampling_params(
    body: bytes, decode: Callable[..., Any], server_args: ServerArgs
) -> DINOv3SamplingParams:
    request = decode(body, type=FeatureRequest)
    sampling_params = DINOv3SamplingParams(
        request_id=request.request_id,
        images=request.images,
        outputs=request.parameters.outputs,
        layers=request.parameters.layers,
        size=request.parameters.size,
        return_timing=request.runtime.return_timing,
    )
    # Before any image is fetched or decoded.
    sampling_params.resolve_parameters(server_args.pipeline_config)
    sampling_params.images = _load_images(request.images, decode)
    sampling_params._adjust(server_args)
    return sampling_params


async def _infer_features(request: Request, server_args: ServerArgs) -> list[Any]:
    is_msgpack = "msgpack" in request.headers.get("content-type", "").lower()
    # Parsing a large body, fetching and decoding images block.
    sampling_params = await asyncio.to_thread(
        _build_sampling_params,
        await request.body(),
        msgspec.msgpack.decode if is_msgpack else msgspec.json.decode,
        server_args,
    )
    response = await async_scheduler_client.forward(
        prepare_request(server_args, sampling_params)
    )
    if response.error:
        raise RuntimeError(response.error)
    return response.output[0]


def _feature_response(output: list[Any], server_args: ServerArgs) -> dict[str, Any]:
    """Worker output in the envelope of ``/v1/actions/generations``."""
    payload, features = output
    parameters = payload["parameters"]
    data = [
        {"index": index, **dict(zip(payload["outputs"], arrays, strict=True))}
        for index, arrays in enumerate(zip(*features, strict=True))
    ]
    response = {
        "id": payload["request_id"] or f"feat_{uuid.uuid4().hex}",
        "object": "feature.extraction",
        "created": int(time.time()),
        "model": server_args.served_model_name,
        "data": data,
        "parameters": parameters,
        "usage": {
            "images": len(data),
            "tokens": server_args.pipeline_config.request_tokens(
                images=len(data), size=parameters["size"], layers=parameters["layers"]
            ),
        },
    }
    if "timings" in payload:
        response["timings"] = payload["timings"]
    return response


def _json_array(array: np.ndarray) -> Iterator[bytes]:
    if array.ndim == 1 or array.size <= _MAX_VALUES_PER_ENCODE:
        yield dumps_json(array)
        return
    for index, row in enumerate(array):
        yield b"," if index else b"["
        yield from _json_array(row)
    yield b"]"


def _json_chunks(response: dict[str, Any]) -> Iterator[bytes]:
    """JSON text of a response, with ``data`` last and its arrays encoded in pieces."""
    data = response.pop("data")
    yield dumps_json(response)[:-1] + b',"data":['
    for item in data:
        index = item.pop("index")
        yield (b"," if index else b"") + b'{"index":' + dumps_json(index)
        for name, array in item.items():
            yield b"," + dumps_json(name) + b":"
            yield from _json_array(array)
        yield b"}"
    yield b"]}"


@router.post("/extractions")
async def create_feature_extraction(request: Request):
    server_args: ServerArgs = request.app.state.server_args
    try:
        output = await _infer_features(request, server_args)
    # RecursionError: a body nested too deeply.
    except (ValueError, msgspec.MsgspecError, RecursionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    response = _feature_response(output, server_args)
    if _wants_msgpack(request):
        return Response(
            content=await asyncio.to_thread(pack_msgpack, response),
            media_type="application/msgpack",
        )
    # Starlette runs a plain generator in a worker thread.
    return StreamingResponse(_json_chunks(response), media_type="application/json")


@router.get("/metadata")
async def feature_metadata(request: Request):
    server_args: ServerArgs = request.app.state.server_args
    return orjson_response(server_args.pipeline_config.feature_metadata(server_args))
