"""Utilities for JSON serialization and parsing in HTTP requests and responses."""

import dataclasses
import importlib
import json
from enum import Enum
from typing import Any, Union

import meteorjson
import msgspec
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

# Responses use meteorjson, Trail of Bits' fork of orjson with the same API.
# orjson up to at least 3.13.0 has unpatched heap overflows in `dumps` and a
# key-cache flaw that can forge what `loads` returns (CVE-2026-120505 and
# others), with no fixed release.
#
# Keep response serialization behavior consistent across endpoints:
# - Support non-string dictionary keys used in some metadata payloads.
# - Support numpy scalars/arrays without pre-conversion.
ORJSON_RESPONSE_OPTIONS = meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY


def loads_json(raw: Union[str, bytes, bytearray]) -> Any:
    """Decode strict JSON without rounding integers outside the 64-bit range."""
    try:
        return msgspec.json.decode(raw)
    except (ValueError, TypeError, RecursionError) as exc:
        # msgspec.DecodeError and UnicodeError both derive from ValueError.
        # FastAPI and tool parsers expect the stdlib JSON error type.
        raise json.JSONDecodeError(
            str(exc), raw if isinstance(raw, str) else "", 0
        ) from exc


def _prepare_bigints(value: Any, *, is_key: bool = False) -> Any:
    """Wrap only oversized integers so meteorjson still formats everything else."""
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, int) and not -(1 << 63) <= value < 1 << 64:
        # Only emit raw fragments generated from an integer by the JSON encoder.
        return (
            str(int(value))
            if is_key
            else meteorjson.Fragment(msgspec.json.encode(int(value)))
        )
    if is_key:
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {
            f.name: getattr(value, f.name)
            for f in dataclasses.fields(value)
            if not f.name.startswith("_")
        }
    if isinstance(value, dict):
        return {
            _prepare_bigints(k, is_key=True): _prepare_bigints(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_prepare_bigints(v) for v in value]
    return value


def dumps_json(content: Any) -> bytes:
    """Serialize content to JSON bytes using SGLang's ORJSON options."""
    try:
        return meteorjson.dumps(content, option=ORJSON_RESPONSE_OPTIONS)
    except meteorjson.JSONEncodeError as exc:
        if "64-bit range" not in str(exc):
            raise
        return meteorjson.dumps(
            _prepare_bigints(content), option=ORJSON_RESPONSE_OPTIONS
        )


# Non-incremental streaming resends these lists whole in every chunk; the
# tokenizer manager only appends to them while a request runs.
_CUMULATIVE_LOGPROB_KEYS = ("output_token_logprobs", "output_top_logprobs")


class _EncodedPrefix(msgspec.Struct, frozen=True):
    items: list
    length: int
    last: Any
    encoded: bytes


class CumulativeStreamEncoder:
    """Encodes one streaming response, reusing the JSON of list entries already sent."""

    def __init__(self):
        self._prefixes: dict[tuple[str, str], _EncodedPrefix] = {}

    def dumps(self, out: dict) -> bytes:
        """Same bytes as dumps_json(out)."""
        meta = out["meta_info"]
        keys = [key for key in _CUMULATIVE_LOGPROB_KEYS if meta.get(key)]
        if not keys:
            return dumps_json(out)
        patched = dict(meta)
        for key in keys:
            encoded = self._encode_list(rid=meta["id"], key=key, items=meta[key])
            patched[key] = meteorjson.Fragment(encoded)
        if meta.get("finish_reason") is not None:
            # A finished request sends no more chunks; free its entries now
            # instead of when the slowest request of a batch finishes.
            for key in keys:
                del self._prefixes[(meta["id"], key)]
        return dumps_json({**out, "meta_info": patched})

    def _encode_list(self, *, rid: str, key: str, items: list) -> bytes:
        prev = self._prefixes.get((rid, key))
        if not _extends(prev=prev, items=items):
            encoded = dumps_json(items)
        elif len(items) == prev.length:
            return prev.encoded
        else:
            # Splice "[a,b" + "," + "c]" into "[a,b,c]".
            tail = dumps_json(items[prev.length :])
            encoded = prev.encoded[:-1] + b"," + tail[1:]
        self._prefixes[(rid, key)] = _EncodedPrefix(
            items=items, length=len(items), last=items[-1], encoded=encoded
        )
        return encoded


def _extends(*, prev: _EncodedPrefix | None, items: list) -> bool:
    """Whether items is the list prev encoded, grown only by appends."""
    return (
        prev is not None
        and prev.items is items
        and len(items) >= prev.length
        and items[prev.length - 1] is prev.last
    )


class ORJSONResponse(JSONResponse):
    """Stands in for ``fastapi.responses.ORJSONResponse``, which renders with orjson."""

    def render(self, content: Any) -> bytes:
        return dumps_json(content)


def orjson_import_is_safe() -> bool:
    """Whether a library's own ``import orjson`` stays off the vulnerable orjson.

    True when orjson is not installed, or when the ``meteorjson[orjson]`` extra
    redirects that import to meteorjson. False for the real orjson, and for an
    install or redirect that fails part-way. A library that imports orjson
    itself (Gradio does) renders with whatever this import returns.
    """
    try:
        module = importlib.import_module("orjson")
    except ModuleNotFoundError as error:
        return error.name == "orjson"
    except ImportError:
        return False
    return module is meteorjson


SGLangORJSONResponse = ORJSONResponse


def orjson_response(content: Any, status_code: int = 200) -> Response:
    """Create a JSON response with stable ORJSON serialization options."""
    return SGLangORJSONResponse(content=content, status_code=status_code)


def model_json_response(content: Any) -> Any:
    """Serialize a pydantic result in one pass, skipping FastAPI's jsonable_encoder walk."""
    if not isinstance(content, BaseModel):
        return content
    return Response(
        content=content.model_dump_json(by_alias=True),
        media_type="application/json",
    )
