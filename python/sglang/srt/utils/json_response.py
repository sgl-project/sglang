"""Utilities for JSON serialization and parsing in HTTP requests and responses."""

import dataclasses
import importlib
import json
import math
from enum import Enum
from typing import Any, NoReturn, Union

import meteorjson
import numpy as np
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

# JSON goes through meteorjson, Trail of Bits' fork of orjson with the same API.
# orjson up to at least 3.13.0 has unpatched heap overflows in `dumps` and a
# key-cache flaw that can forge what `loads` returns (CVE-2026-120505 and
# others), with no fixed release.
#
# Keep response serialization behavior consistent across endpoints:
# - Support non-string dictionary keys used in some metadata payloads.
# - Support numpy scalars/arrays without pre-conversion.
ORJSON_RESPONSE_OPTIONS = meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY

# meteorjson.loads decodes integers outside [-2**63, 2**64 - 1] as float64, so
# any float whose magnitude is at least 2**63 may have originated from an
# integer past 64 bits.
_LARGE_FLOAT_THRESHOLD = float(1 << 63)


def _reject_nonfinite_json_constant(token: str) -> NoReturn:
    raise json.JSONDecodeError(f"Invalid JSON constant: {token}", token, 0)


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise json.JSONDecodeError("number out of range", token, 0)
    return value


def _has_large_float(root: Any) -> bool:
    """Return True if ``root`` contains a float with ``abs(v) >= 2**63``."""
    stack = [root]
    while stack:
        current = stack.pop()
        current_type = type(current)
        if current_type is float:
            if current >= _LARGE_FLOAT_THRESHOLD or current <= -_LARGE_FLOAT_THRESHOLD:
                return True
        elif current_type is dict:
            for value in current.values():
                value_type = type(value)
                if value_type is float:
                    if (
                        value >= _LARGE_FLOAT_THRESHOLD
                        or value <= -_LARGE_FLOAT_THRESHOLD
                    ):
                        return True
                elif value_type is dict or value_type is list:
                    stack.append(value)
        elif current_type is list:
            for value in current:
                value_type = type(value)
                if value_type is float:
                    if (
                        value >= _LARGE_FLOAT_THRESHOLD
                        or value <= -_LARGE_FLOAT_THRESHOLD
                    ):
                        return True
                elif value_type is dict or value_type is list:
                    stack.append(value)
    return False


def loads_strict_json(raw: Union[str, bytes, bytearray]) -> Any:
    """Parse strict RFC 8259 JSON preserving arbitrary-precision integers.

    Unlike ``meteorjson.loads`` (which decodes integers outside ``[-2**63, 2**64 - 1]``
    as float64), this keeps large integers as exact Python ``int`` while still
    rejecting bare ``NaN`` / ``Infinity`` / ``-Infinity`` and non-finite floats.
    All decode failures raise ``json.JSONDecodeError``.
    """
    try:
        if not isinstance(raw, str):
            raw = raw.decode("utf-8")
        parsed = json.loads(
            raw,
            parse_float=_parse_finite_float,
            parse_constant=_reject_nonfinite_json_constant,
        )
        # The stdlib accepts lone surrogates. Check decoded keys and strings
        # when Unicode escapes can hide them, including in nested arguments.
        if r"\u" in raw:
            json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        elif not raw.isascii():
            raw.encode("utf-8")
        return parsed
    except json.JSONDecodeError:
        raise
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        doc = raw if isinstance(raw, str) else ""
        raise json.JSONDecodeError(str(exc), doc, 0) from exc


def loads_fast_json(raw: Union[str, bytes, bytearray]) -> Any:
    """Parse strict JSON via meteorjson on the fast path, falling back to stdlib
    ``json`` only when a value may be an integer outside 64-bit range.

    Keeps meteorjson speed on multi-megabyte multimodal request bodies without
    silently turning ``> uint64`` / ``< int64`` integers into floats.
    """
    try:
        parsed = meteorjson.loads(raw)
    except meteorjson.JSONDecodeError as exc:
        # Integers past float64 range (~1e308) fail in meteorjson as infinity;
        # re-parse with stdlib json so valid big integers succeed while true
        # float overflows like ``1e400`` still raise JSONDecodeError.
        if "infinity" in str(exc).lower():
            return loads_strict_json(raw)
        raise
    if _has_large_float(parsed):
        return loads_strict_json(raw)
    return parsed


def _stdlib_json_default(obj: Any) -> Any:
    try:
        return loads_strict_json(meteorjson.dumps(obj, option=ORJSON_RESPONSE_OPTIONS))
    except meteorjson.JSONEncodeError:
        raise


def _normalize_json_key(key: Any) -> str:
    """Serialize a dict key identically to ``meteorjson`` with ``OPT_NON_STR_KEYS``."""
    key_type = type(key)
    if key_type is str:
        return key
    if key_type is int:
        return str(key)
    if key_type is bool:
        return "true" if key else "false"
    if key is None:
        return "null"
    if isinstance(key, Enum):
        return _normalize_json_key(key.value)
    try:
        encoded = meteorjson.dumps({key: 0}, option=ORJSON_RESPONSE_OPTIONS)
    except meteorjson.JSONEncodeError as exc:
        if "64-bit range" in str(exc) and isinstance(key, int):
            return str(int(key))
        raise
    return next(iter(loads_strict_json(encoded)))


def _normalize_for_stdlib_json(value: Any) -> Any:
    value_type = type(value)
    if value_type is dict:
        return {
            _normalize_json_key(k): _normalize_for_stdlib_json(v)
            for k, v in value.items()
        }
    if value_type is list or value_type is tuple:
        return [_normalize_for_stdlib_json(v) for v in value]
    if value_type is float:
        return value if math.isfinite(value) else None
    if isinstance(value, Enum):
        return _normalize_for_stdlib_json(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _normalize_for_stdlib_json(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, np.ndarray):
        return _normalize_for_stdlib_json(value.tolist())
    if isinstance(value, np.generic):
        return _normalize_for_stdlib_json(value.item())
    if isinstance(value, dict):
        return {
            _normalize_json_key(k): _normalize_for_stdlib_json(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_for_stdlib_json(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def dumps_json(content: Any) -> bytes:
    """Serialize content to JSON bytes using SGLang's ORJSON options."""
    try:
        return meteorjson.dumps(content, option=ORJSON_RESPONSE_OPTIONS)
    except meteorjson.JSONEncodeError as exc:
        if "64-bit range" not in str(exc):
            raise
        normalized = _normalize_for_stdlib_json(content)
        return json.dumps(
            normalized,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=_stdlib_json_default,
        ).encode("utf-8")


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
