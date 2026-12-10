"""orjson's API on top of pydantic_core.

orjson has unpatched vulnerabilities in both parsing and serialization (CVE-2026-111182,
CVE-2026-111186, CVE-2026-111189), so SGLang must not use it on request data.
"""

import json
from typing import Any, Callable, Optional, Union

import numpy as np
import pydantic_core

JSONDecodeError = json.JSONDecodeError
JSONEncodeError = TypeError

OPT_NON_STR_KEYS = 1  # Always on: pydantic_core has no way to refuse these keys.
OPT_SERIALIZE_NUMPY = 2


def loads(data: Union[bytes, bytearray, memoryview, str]) -> Any:
    if isinstance(data, memoryview):
        data = bytes(data)
    try:
        return pydantic_core.from_json(data, allow_inf_nan=False, cache_strings=False)
    except ValueError as e:
        error = JSONDecodeError(str(e), "", 0)
        error.args = (str(e),)  # JSONDecodeError would append a wrong position.
        raise error from None


def _numpy_to_builtin(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Type is not JSON serializable: {type(value).__name__}")


def dumps(
    value: Any,
    default: Optional[Callable[[Any], Any]] = None,
    option: Optional[int] = None,
) -> bytes:
    fallback = default
    if option and option & OPT_SERIALIZE_NUMPY:

        def fallback(item: Any) -> Any:
            try:
                return _numpy_to_builtin(item)
            except TypeError:
                if default is None:
                    raise
                return default(item)

    try:
        return pydantic_core.to_json(value, fallback=fallback, inf_nan_mode="null")
    except (pydantic_core.PydanticSerializationError, ValueError) as e:
        raise JSONEncodeError(str(e)) from e
