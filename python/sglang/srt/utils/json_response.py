"""Utilities for JSON serialization in HTTP responses."""

import importlib
from http import HTTPStatus
from typing import Any

import meteorjson
from fastapi import HTTPException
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


class RequestAbortError(HTTPException):
    """An HTTP error carrying the scheduler's optional abort classification."""

    def __init__(self, status_code: int, detail: str, err_type: str | None):
        super().__init__(status_code=status_code, detail=detail)
        self.err_type = err_type


def http_error_type(exc: HTTPException, *, use_phrase: bool = False) -> str:
    # Keep existing wire types for generic scheduler errors such as InternalServerError.
    if isinstance(exc, RequestAbortError) and exc.err_type == "KVTransferError":
        return exc.err_type
    if use_phrase:
        try:
            return HTTPStatus(exc.status_code).phrase
        except ValueError:
            pass  # Non-standard codes such as 499 have no HTTPStatus phrase.
    return str(exc.status_code)


def dumps_json(content: Any) -> bytes:
    """Serialize content to JSON bytes using SGLang's ORJSON options."""
    return meteorjson.dumps(content, option=ORJSON_RESPONSE_OPTIONS)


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
