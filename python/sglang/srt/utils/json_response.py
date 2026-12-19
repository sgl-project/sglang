"""Utilities for JSON serialization in HTTP responses."""

import importlib
from typing import Any

import meteorjson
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
    dump = content.model_dump_json
    if getattr(dump, "__func__", None) is BaseModel.model_dump_json:
        # model_dump_json decodes these UTF-8 bytes, then Response encodes them again.
        body = content.__pydantic_serializer__.to_json(content, by_alias=True)
    else:
        body = dump(by_alias=True)
    return Response(content=body, media_type="application/json")
