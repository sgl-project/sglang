# SPDX-License-Identifier: Apache-2.0
"""MessagePack codec with numpy support, wire-compatible with SGLang and OpenPI.

An ``np.ndarray`` travels as ``{b"__ndarray__": True, b"data": <bytes>,
b"dtype": "<f4", b"shape": [...]}`` and a numpy scalar as ``{b"__npgeneric__":
True, b"data": <scalar>, b"dtype": ...}``, the same convention as OpenPI's
``msgpack_numpy``.

This mirrors ``pack_numpy_payload`` / ``unpack_numpy_payload`` in
``sglang/multimodal_gen/runtime/entrypoints/action/protocol.py``. It is copied
rather than imported because the server module pulls in torch, PIL and
``sglang.srt``; keep the two in sync when the wire format changes.
"""

from __future__ import annotations

from typing import Any

import msgpack
import numpy as np

from sglang_robotics_client.errors import ActionClientError


def packb(payload: Any) -> bytes:
    """Serialize ``payload`` to msgpack, encoding numpy arrays and scalars.

    Raises:
        ValueError: For object, void or complex dtypes, which the server also rejects.
    """
    return msgpack.packb(payload, default=_encode_numpy, use_bin_type=True)


def unpackb(data: bytes) -> Any:
    """Deserialize msgpack bytes, decoding numpy marker maps.

    Decoded arrays are read-only views over ``data``; copy before mutating.

    Raises:
        ActionClientError: If ``data`` is not valid msgpack.
    """
    try:
        return msgpack.unpackb(data, object_hook=_decode_numpy, raw=False)
    except Exception as exc:
        raise ActionClientError(f"Failed to decode msgpack payload: {exc}") from exc


def _encode_numpy(obj: Any) -> Any:
    # Pack with use_bin_type=True; the server unpacks with raw=False.
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _decode_numpy(obj: dict[Any, Any]) -> Any:
    # Marker keys may arrive as bytes or str; the server accepts both.
    ndarray_marker = obj.get("__ndarray__") or obj.get(b"__ndarray__")
    npgeneric_marker = obj.get("__npgeneric__") or obj.get(b"__npgeneric__")
    data = obj.get("data", obj.get(b"data"))
    dtype = obj.get("dtype", obj.get(b"dtype"))
    shape = obj.get("shape", obj.get(b"shape"))
    if ndarray_marker:
        return np.ndarray(
            buffer=data,
            dtype=np.dtype(dtype),
            shape=shape,
        )
    if npgeneric_marker:
        return np.dtype(dtype).type(data)
    return obj
