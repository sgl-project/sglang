# SPDX-License-Identifier: Apache-2.0
"""Versioned MessagePack data shared by multimodal workers.

Only the receiver supplies record types. No module resolution, object reducers,
extension hooks or fallback decoders are taken from a message.
"""

import math
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache
from typing import Literal

import msgspec
import numpy as np
import torch


class _Message(msgspec.Struct, forbid_unknown_fields=True):
    version: Literal[1]
    value: object


_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder(_Message)
_dtypes = {
    str(dtype): dtype
    for dtype in vars(torch).values()
    if isinstance(dtype, torch.dtype)
    and str(dtype).startswith(
        (
            "torch.float",
            "torch.bfloat",
            "torch.int",
            "torch.uint",
            "torch.bool",
            "torch.complex",
        )
    )
}
_scalars = (str, bytes, int, float, bool, type(None))


def _name(cls):
    return cls.__module__ + "." + cls.__qualname__


@lru_cache(maxsize=256)
def _field_names(cls):
    if issubclass(cls, msgspec.Struct):
        return cls.__struct_fields__
    return tuple(f.name for f in fields(cls))


def _check_array_dtype(name):
    if (
        type(name) is not str
        or len(name) > 5
        or name[:1] not in ("<", ">", "|")
        or name[1:2] not in ("b", "i", "u", "f", "c")
        or not name[2:].isdigit()
    ):
        raise ValueError("Invalid array dtype")
    return np.dtype(name)


def _check_buffer(shape, itemsize, data):
    if (
        type(shape) is not list
        or len(shape) > 64
        or any(type(n) is not int or not 0 <= n <= 2**31 - 1 for n in shape)
        or type(data) not in (bytes, memoryview)
        or math.prod(shape) * itemsize != len(data)
    ):
        raise ValueError("Inconsistent media buffer")


class MediaEncoder:
    """Lists carry a type tag. Dictionaries with string keys are ordinary maps."""

    def __init__(self):
        self._memo = {}

    def encode(self, obj):
        return _encoder.encode(_Message(1, self.pack(obj)))

    def pack(self, obj):
        cls = type(obj)
        if cls in _scalars:
            if cls is int and not -(2**63) <= obj < 2**64:
                return ["integer", str(obj)]
            return obj
        if cls is dict:
            if all(type(k) is str for k in obj):
                return {k: self.pack(v) for k, v in obj.items()}
            return ["map", [[self.pack(k), self.pack(v)] for k, v in obj.items()]]
        if cls in (list, tuple, set, frozenset):
            return [cls.__name__, [self.pack(v) for v in obj]]
        if cls is torch.Size:
            return ["size", list(obj)]
        if cls is torch.dtype:
            return ["dtype", str(obj)]
        if cls is torch.device:
            return ["device", str(obj)]
        if isinstance(obj, Enum):
            return ["enum", _name(cls), obj.name]
        if isinstance(obj, (torch.Tensor, torch.Generator)):
            # Keep strong references until the entire message has been encoded.
            if id(obj) in self._memo:
                return ["ref", self._memo[id(obj)][0]]
            idx = len(self._memo)
            self._memo[id(obj)] = idx, obj
            return ["store", idx, self.pack_buffer(obj)]
        if obj is msgspec.UNSET:
            return ["unset"]
        if isinstance(obj, (np.ndarray, np.generic)):
            if obj.dtype.hasobject or obj.dtype.fields or obj.dtype.kind not in "biufc":
                raise TypeError("Only numeric arrays can cross the media transport")
            raw = (
                memoryview(obj.reshape(-1).view(np.uint8))
                if isinstance(obj, np.ndarray) and obj.flags.c_contiguous
                else obj.tobytes()
            )
            return [
                "array",
                obj.dtype.str,
                list(obj.shape),
                raw,
                isinstance(obj, np.generic),
            ]
        return self.pack_record(obj)

    def pack_buffer(self, obj):
        if isinstance(obj, torch.Generator):
            return ["rng", str(obj.device), self.pack(obj.get_state())]
        if obj.numel() > 1 and all(s == 0 for s in obj.stride()):
            elem = (
                torch.as_strided(obj.detach(), (1,), (1,), obj.storage_offset())
                .cpu()
                .contiguous()
            )
            return [
                "fill_tensor",
                str(elem.dtype),
                list(obj.shape),
                memoryview(elem.view(torch.uint8).numpy()),
            ]
        t = obj.detach().contiguous().cpu()
        return [
            "tensor",
            str(t.dtype),
            list(t.shape),
            memoryview(t.reshape(-1).view(torch.uint8).numpy()),
        ]

    def pack_dataclass_fields(self, obj):
        # Declared fields only, matching MediaDecoder.restore's field allowlist.
        return {k: object.__getattribute__(obj, k) for k in _field_names(type(obj))}

    def pack_record(self, obj):
        cls = type(obj)
        if isinstance(obj, msgspec.Struct):
            data = {k: object.__getattribute__(obj, k) for k in _field_names(cls)}
            return ["record", _name(cls), self.pack(data)]
        if is_dataclass(obj) and not isinstance(obj, type):
            return ["record", _name(cls), self.pack(self.pack_dataclass_fields(obj))]
        raise TypeError(f"Unsupported media field {cls.__name__}")


@lru_cache(maxsize=256)
def _registry(types):
    return {_name(cls): cls for cls in types}


class MediaDecoder:
    def __init__(self, types=()):
        self.types = _registry(
            types if isinstance(types, (tuple, frozenset)) else tuple(types)
        )
        self._memo = {}

    def decode(self, payload):
        return self.unpack(_decoder.decode(payload).value)

    def unpack(self, obj):
        if type(obj) in _scalars:
            return obj
        if type(obj) is dict:
            if any(type(k) is not str for k in obj):
                raise ValueError("Invalid media map")
            return {k: self.unpack(v) for k, v in obj.items()}
        if type(obj) is not list or not obj or type(obj[0]) is not str:
            raise ValueError("Invalid media value")
        tag, *args = obj
        if tag == "ref":
            (idx,) = args
            if type(idx) is not int or idx not in self._memo:
                raise ValueError("Unknown media reference")
            return self._memo[idx]
        if tag == "store":
            idx, item = args
            if type(idx) is not int or idx < 0 or idx in self._memo:
                raise ValueError("Invalid media reference")
            value = self.unpack(item)
            self._memo[idx] = value
            return value
        if tag == "map":
            (pairs,) = args
            return {self.unpack(k): self.unpack(v) for k, v in pairs}
        if tag in ("list", "tuple", "set", "frozenset"):
            (values,) = args
            if type(values) is not list:
                raise ValueError("Invalid media sequence")
            if tag == "list":
                return [self.unpack(v) for v in values]
            return {"tuple": tuple, "set": set, "frozenset": frozenset}[tag](
                self.unpack(v) for v in values
            )
        if tag == "integer":
            (value,) = args
            if type(value) is not str or len(value) > 80:
                raise ValueError("Invalid integer")
            return int(value)
        if tag == "size":
            (shape,) = args
            return torch.Size(shape)
        if tag == "dtype":
            (dtype,) = args
            return _dtypes[dtype]
        if tag == "device":
            (device,) = args
            return torch.device(device)
        if tag == "unset":
            if args:
                raise ValueError("Invalid unset value")
            return msgspec.UNSET
        if tag == "rng":
            device, state = args
            if device != "cpu":
                raise ValueError("Device RNG requires a stage tensor reference")
            return torch.Generator().set_state(self.unpack(state))
        if tag == "fill_tensor":
            name, shape, data = args
            dtype = _dtypes[name]
            if (
                type(shape) is not list
                or len(shape) > 64
                or any(type(n) is not int or not 0 < n <= 2**31 - 1 for n in shape)
                or type(data) not in (bytes, memoryview)
                or len(data) != dtype.itemsize
            ):
                raise ValueError("Inconsistent media buffer")
            return torch.frombuffer(bytearray(data), dtype=dtype).expand(shape)
        if tag == "tensor":
            name, shape, data = args
            dtype = _dtypes[name]
            _check_buffer(shape, dtype.itemsize, data)
            if not data:
                return torch.empty(shape, dtype=dtype, device="cpu")
            return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)
        if tag == "array":
            name, shape, data, scalar = args
            dtype = _check_array_dtype(name)
            _check_buffer(shape, dtype.itemsize, data)
            a = np.frombuffer(data, dtype=dtype).copy().reshape(shape)
            return a[()] if scalar else a
        if tag == "enum":
            name, member = args
            cls = self.types.get(name)
            if cls is None or not issubclass(cls, Enum):
                raise ValueError("Unexpected media enum")
            return cls[member]
        if tag == "record":
            name, data = args
            cls = self.types.get(name)
            if cls is None or type(data) is not dict or issubclass(cls, Enum):
                raise ValueError("Unexpected media record")
            return self.restore(cls, self.unpack(data))
        return self.unpack_special(tag, args)

    def unpack_special(self, tag, args):
        raise ValueError("Unknown media field tag")

    def restore(self, cls, data):
        if not data.keys() <= set(_field_names(cls)):
            raise ValueError(f"Unexpected media record fields for {cls.__name__}")
        if issubclass(cls, msgspec.Struct):
            return cls(**data)
        # Snapshots already include post-init values. Never run an initializer
        # or a state hook selected by the sender.
        obj = object.__new__(cls)
        for key, value in data.items():
            object.__setattr__(obj, key, value)
        return obj


def encode_media(obj):
    return MediaEncoder().encode(obj)
