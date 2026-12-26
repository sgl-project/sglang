from __future__ import annotations

import array as _array_mod
import struct
from array import array
from functools import lru_cache
from typing import Sequence, Union

import msgspec
import numpy as np
import torch

# Stable wire IDs. Changing these requires updating the golden-wire test.
_MSGPACK_EXT_ARRAY = 1
_MSGPACK_EXT_TORCH_TENSOR = 2
_MSGPACK_EXT_NP_ARRAY = 3
_MSGPACK_EXT_SHM_POINTER_MM_DATA = 4
# Code 6 was a pickle escape. Never reuse or decode that representation.
_MSGPACK_EXT_MEDIA_VALUE = 7
_MSGPACK_EXT_MM_INPUTS_ERROR = 8
_MSGPACK_BUFFER_METADATA_SIZE = struct.Struct(">I")
_EXT_ENCODER = msgspec.msgpack.Encoder()
_EXT_DECODER = msgspec.msgpack.Decoder()
# Exact wire prefix for _pack_buffer_ext(_MSGPACK_EXT_ARRAY, tc, raw):
# 4-byte big-endian metadata length (2) + msgpack fixstr(1) (0xa1) + ASCII typecode.
_ARRAY_EXT_PREFIX = b"\x00\x00\x00\x02\xa1"
_ARRAY_EXT_HEADERS = {
    tc: _ARRAY_EXT_PREFIX + tc.encode("ascii") for tc in _array_mod.typecodes
}
# Values that decode from msgpack IPC with the same type and contents.
_MSGPACK_FAITHFUL_TYPES = frozenset(
    (
        type(None),
        bool,
        int,
        float,
        str,
        bytes,
        torch.Tensor,
        np.ndarray,
        array,
        msgspec.msgpack.Ext,
    )
)


def _pack_ext(code: int, obj: object) -> msgspec.msgpack.Ext:
    return msgspec.msgpack.Ext(code, msgspec.msgpack.encode(obj, enc_hook=enc_hook))


def _unpack_ext(data: memoryview) -> object:
    return msgspec.msgpack.decode(data, ext_hook=ext_hook)


def _pack_buffer_ext(
    code: int, metadata: object, raw_data: memoryview
) -> msgspec.msgpack.Ext:
    metadata_bytes = _EXT_ENCODER.encode(metadata)
    payload = bytearray(_MSGPACK_BUFFER_METADATA_SIZE.pack(len(metadata_bytes)))
    payload.extend(metadata_bytes)
    payload.extend(raw_data)
    return msgspec.msgpack.Ext(code, payload)


def _unpack_buffer_ext(data: memoryview) -> tuple[object, memoryview]:
    if len(data) < _MSGPACK_BUFFER_METADATA_SIZE.size:
        raise msgspec.DecodeError("MessagePack buffer extension is missing metadata")

    (metadata_size,) = _MSGPACK_BUFFER_METADATA_SIZE.unpack_from(data)
    raw_data_offset = _MSGPACK_BUFFER_METADATA_SIZE.size + metadata_size
    if raw_data_offset > len(data):
        raise msgspec.DecodeError("MessagePack buffer extension has invalid metadata")

    metadata = _EXT_DECODER.decode(
        data[_MSGPACK_BUFFER_METADATA_SIZE.size : raw_data_offset]
    )
    return metadata, data[raw_data_offset:]


def _torch_dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _torch_dtype_from_name(name: str) -> torch.dtype:
    return getattr(torch, name)


def _is_zero_stride_view(tensor: torch.Tensor) -> bool:
    return tensor.numel() > 1 and all(s == 0 for s in tensor.stride())


def _restore_torch_tensor(
    shape: Sequence[int],
    dtype: str,
    data: Union[bytes, memoryview],
    device: str = "cpu",
    zero_stride: bool = False,
) -> torch.Tensor:
    tensor_dtype = _torch_dtype_from_name(dtype)
    if zero_stride:
        if len(data) != tensor_dtype.itemsize:
            raise ValueError("Invalid zero-stride tensor payload")
        elem = torch.frombuffer(bytearray(data), dtype=tensor_dtype)
        if device != "cpu":
            elem = elem.to(device)
        return elem.expand(shape)
    if len(data) == 0:
        tensor = torch.empty(shape, dtype=tensor_dtype, device="cpu")
    else:
        tensor = torch.frombuffer(bytearray(data), dtype=tensor_dtype).reshape(shape)
    if device != "cpu":
        tensor = tensor.to(device)
    return tensor


def _to_msgpack_state(obj: object) -> object:
    if isinstance(obj, torch.dtype):
        return {"__torch_dtype__": _torch_dtype_name(obj)}
    if isinstance(obj, torch.device):
        return {"__torch_device__": str(obj)}
    if isinstance(obj, np.dtype):
        return {"__np_dtype__": obj.str}
    if isinstance(obj, dict):
        return {key: _to_msgpack_state(value) for key, value in obj.items()}
    if isinstance(obj, torch.Size):
        return {"__torch_size__": list(obj)}
    if isinstance(obj, tuple):
        return {"__tuple__": [_to_msgpack_state(value) for value in obj]}
    if isinstance(obj, list):
        return [_to_msgpack_state(value) for value in obj]
    return obj


def _from_msgpack_state(obj: object) -> object:
    if isinstance(obj, dict):
        if "__torch_dtype__" in obj:
            return _torch_dtype_from_name(obj["__torch_dtype__"])
        if "__torch_device__" in obj:
            return torch.device(obj["__torch_device__"])
        if "__np_dtype__" in obj:
            return np.dtype(obj["__np_dtype__"])
        if "__torch_size__" in obj:
            return torch.Size(obj["__torch_size__"])
        if "__tuple__" in obj:
            return tuple(_from_msgpack_state(value) for value in obj["__tuple__"])
        return {key: _from_msgpack_state(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_from_msgpack_state(value) for value in obj]
    return obj


def _is_shm_pointer_mm_data(obj: object) -> bool:
    cls = type(obj)
    return cls.__name__ == "ShmPointerMMData" and cls.__module__.endswith(
        ".managers.mm_utils"
    )


def _encode_shm_pointer_mm_data(obj: object) -> object:
    return _to_msgpack_state(obj.__getstate__())


def _decode_shm_pointer_mm_data(state: dict[str, object]) -> object:
    from sglang.srt.managers.mm_utils import ShmPointerMMData

    obj = ShmPointerMMData.__new__(ShmPointerMMData)
    obj.__setstate__(_from_msgpack_state(state))
    return obj


def _is_msgpack_faithful(value: object) -> bool:
    value_type = type(value)
    if value_type in _MSGPACK_FAITHFUL_TYPES:
        return True
    if value_type is list:
        # The first check covers a flat list of leaves without a Python call each.
        return _MSGPACK_FAITHFUL_TYPES.issuperset(map(type, value)) or all(
            map(_is_msgpack_faithful, value)
        )
    if value_type is dict:
        return all(
            type(key) is str and _is_msgpack_faithful(item)
            for key, item in value.items()
        )
    return _is_shm_pointer_mm_data(value)


@lru_cache(maxsize=1)
def _local_wire_codecs():
    from sglang.srt.multimodal.wire import LocalDecoder, LocalEncoder

    return LocalEncoder, LocalDecoder


def encode_object_values(values: list) -> list:
    if all(map(_is_msgpack_faithful, values)):
        return values
    local_encoder_cls, _ = _local_wire_codecs()

    # A single reference table keeps VMM owners shared across packed views.
    encoder = local_encoder_cls()
    return [
        v
        if _is_msgpack_faithful(v)
        else msgspec.msgpack.Ext(_MSGPACK_EXT_MEDIA_VALUE, encoder.encode(v))
        for v in values
    ]


def decode_object_values(values: list) -> list:
    if not any(type(v) is msgspec.msgpack.Ext for v in values):
        return values
    _, local_decoder_cls = _local_wire_codecs()

    decoder = local_decoder_cls()
    restored = []
    for v in values:
        if type(v) is msgspec.msgpack.Ext:
            if v.code != _MSGPACK_EXT_MEDIA_VALUE:
                raise ValueError("Unknown multimodal extension")
            v = decoder.decode(v.data)
        restored.append(v)
    return restored


def enc_hook(obj: object) -> object:
    if type(obj) is array or isinstance(obj, array):
        header = _ARRAY_EXT_HEADERS.get(obj.typecode)
        if header is not None:
            return msgspec.msgpack.Ext(_MSGPACK_EXT_ARRAY, header + obj.tobytes())
        return _pack_buffer_ext(
            _MSGPACK_EXT_ARRAY, obj.typecode, memoryview(obj).cast("B")
        )
    if type(obj) is torch.Tensor or isinstance(obj, torch.Tensor):
        tensor_dtype = _torch_dtype_name(obj.dtype)
        if _is_zero_stride_view(obj):
            # Keep constant broadcast views (e.g. crop-free placeholders) compact.
            elem = (
                torch.as_strided(obj.detach(), (1,), (1,), obj.storage_offset())
                .cpu()
                .contiguous()
            )
            raw_data = elem.view(torch.uint8).numpy().data
            return _pack_buffer_ext(
                _MSGPACK_EXT_TORCH_TENSOR,
                (tuple(obj.shape), tensor_dtype, str(obj.device), True),
                raw_data,
            )
        tensor = obj.cpu().contiguous()
        raw_data = tensor.reshape(-1).view(torch.uint8).numpy().data
        return _pack_buffer_ext(
            _MSGPACK_EXT_TORCH_TENSOR,
            (tuple(obj.shape), tensor_dtype, str(obj.device)),
            raw_data,
        )
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        raw_data = arr.reshape(-1).view(np.uint8).data
        return _pack_buffer_ext(
            _MSGPACK_EXT_NP_ARRAY,
            (obj.shape, arr.dtype.str),
            raw_data,
        )
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if _is_shm_pointer_mm_data(obj):
        return _pack_ext(
            _MSGPACK_EXT_SHM_POINTER_MM_DATA,
            _encode_shm_pointer_mm_data(obj),
        )
    raise TypeError(
        f"Cannot msgpack encode object of type {type(obj)} with enc_hook. "
        "Use an explicit PickleWrapper field via wrap_as_pickle(...) for "
        "arbitrary payloads, or add a dedicated enc_hook/dec_hook branch "
        "for this transport type."
    )


def dec_hook(tp: type, obj: object) -> object:
    if type(obj) is tp or isinstance(obj, tp):
        return obj
    if tp is array:
        typecode, raw_data = obj
        res = array(typecode)
        res.frombytes(raw_data)
        return res
    if tp is torch.Tensor:
        shape, dtype, data, *device = obj
        return _restore_torch_tensor(shape, dtype, data, device[0] if device else "cpu")
    if tp is np.ndarray:
        shape, dtype, data = obj
        return np.frombuffer(data, dtype=np.dtype(dtype)).copy().reshape(shape)
    raise TypeError(
        f"Cannot msgpack decode object of type {type(obj)} as {tp} with "
        "dec_hook. Use an explicit PickleWrapper field via wrap_as_pickle(...) "
        "and unwrap_from_pickle(...) for arbitrary payloads, or add a "
        "dedicated enc_hook/dec_hook branch for this transport type."
    )


def ext_hook(code: int, data: memoryview) -> object:
    # msgspec may expose an Ext payload as a memoryview whose element count
    # does not match its byte length. Ext payloads are byte-oriented, so
    # normalize unusual views before indexing or passing them to frombytes.
    if (
        data.format != "B"
        or data.itemsize != 1
        or data.ndim != 1
        or not data.c_contiguous
        or len(data) != data.nbytes
    ):
        data = memoryview(data.tobytes())

    if code == _MSGPACK_EXT_ARRAY:
        if len(data) >= 6 and data[:5] == _ARRAY_EXT_PREFIX:
            res = array(chr(data[5]))
            res.frombytes(data[6:])
            return res
        typecode, raw_data = _unpack_buffer_ext(data)
        res = array(typecode)
        res.frombytes(raw_data)
        return res
    if code == _MSGPACK_EXT_TORCH_TENSOR:
        metadata, raw_data = _unpack_buffer_ext(data)
        shape, dtype, device, *rest = metadata
        return _restore_torch_tensor(
            shape, dtype, raw_data, device, bool(rest[0]) if rest else False
        )
    if code == _MSGPACK_EXT_NP_ARRAY:
        metadata, raw_data = _unpack_buffer_ext(data)
        shape, dtype = metadata
        return np.frombuffer(raw_data, dtype=np.dtype(dtype)).copy().reshape(shape)
    if code == _MSGPACK_EXT_SHM_POINTER_MM_DATA:
        return _decode_shm_pointer_mm_data(_unpack_ext(data))
    return msgspec.msgpack.Ext(code, bytes(data))
