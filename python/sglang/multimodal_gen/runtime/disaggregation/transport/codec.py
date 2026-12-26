# SPDX-License-Identifier: Apache-2.0
"""Zero-copy tensor codec for ZMQ multipart messages.

Frame 0: JSON metadata (tensor descriptors + scalar fields)
Frame 1-N: Raw tensor data buffers (one per tensor)
"""

import ctypes
import logging
from typing import Annotated

import msgspec
import torch
import zmq

from sglang.srt.utils.media_wire import _check_buffer

logger = logging.getLogger(__name__)

_DTYPE_TO_STR = {
    torch.float16: "float16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.bfloat16: "bfloat16",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
    torch.bool: "bool",
    torch.complex64: "complex64",
    torch.complex128: "complex128",
}
_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}


def dtype_to_str(dtype: torch.dtype) -> str:
    s = _DTYPE_TO_STR.get(dtype)
    if s is None:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return s


def str_to_dtype(s: str) -> torch.dtype:
    d = _STR_TO_DTYPE.get(s)
    if d is None:
        raise ValueError(f"Unknown dtype string: {s}")
    return d


class TensorWrapper:
    """Expose a CPU-contiguous tensor's data buffer for zero-copy ZMQ send."""

    def __init__(self, tensor: torch.Tensor):
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self.tensor = tensor
        data_ptr = tensor.data_ptr()
        total_bytes = tensor.numel() * tensor.element_size()
        self._c_buf = (ctypes.c_char * total_bytes).from_address(data_ptr)
        self._view = memoryview(self._c_buf)


class TensorDescriptor(msgspec.Struct, forbid_unknown_fields=True):
    field_name: str
    shape: list[int]
    dtype: str
    list_index: Annotated[int, msgspec.Meta(ge=-1)] = -1


class _TensorHeader(msgspec.Struct, forbid_unknown_fields=True):
    tensor_descriptors: list[TensorDescriptor]
    scalar_fields: dict[str, object] = {}


_header_decoder = msgspec.json.Decoder(_TensorHeader)

# bound sparse holes across the message to 512 KiB of pointers on 64-bit hosts
_MAX_SPARSE_SLOTS = 1 << 16


def pack_tensors(
    tensor_fields: dict[str, torch.Tensor | list[torch.Tensor] | None],
    scalar_fields: dict | None = None,
) -> tuple[bytes, list[TensorWrapper]]:
    """Pack tensor fields into metadata + buffer list for send_multipart."""
    descriptors = []
    buffers = []

    for field_name, value in tensor_fields.items():
        if value is None:
            continue

        if isinstance(value, torch.Tensor):
            wrapper = TensorWrapper(value)
            descriptors.append(
                TensorDescriptor(
                    field_name=field_name,
                    shape=list(value.shape),
                    dtype=dtype_to_str(value.dtype),
                )
            )
            buffers.append(wrapper)

        elif isinstance(value, list):
            for i, t in enumerate(value):
                if t is None:
                    continue
                if not isinstance(t, torch.Tensor):
                    raise TypeError(
                        f"Expected Tensor in list for field '{field_name}', "
                        f"got {type(t)}"
                    )
                wrapper = TensorWrapper(t)
                descriptors.append(
                    TensorDescriptor(
                        field_name=field_name,
                        shape=list(t.shape),
                        dtype=dtype_to_str(t.dtype),
                        list_index=i,
                    )
                )
                buffers.append(wrapper)

    header = _TensorHeader(descriptors, scalar_fields or {})
    return msgspec.json.encode(header), buffers


def send_tensors(
    socket: zmq.Socket,
    tensor_fields: dict[str, torch.Tensor | list[torch.Tensor] | None],
    scalar_fields: dict | None = None,
    flags: int = 0,
) -> None:
    """Send tensors over ZMQ using multipart with zero-copy."""
    metadata_bytes, buffers = pack_tensors(tensor_fields, scalar_fields)
    parts: list = [metadata_bytes]
    parts.extend(w._view if isinstance(w, TensorWrapper) else w for w in buffers)
    socket.send_multipart(parts, flags=flags, copy=True)


def unpack_tensors(
    parts: list,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor | list[torch.Tensor]], dict]:
    """Unpack multipart message frames into tensor fields and scalar fields."""
    if not parts:
        raise ValueError("Missing tensor header")
    header = _header_decoder.decode(memoryview(parts[0]))
    descriptors = header.tensor_descriptors
    if len(parts) - 1 != len(descriptors):
        raise ValueError(
            f"Expected {len(descriptors)} tensor frames, got {len(parts) - 1}"
        )

    # Validate the whole batch before allocating lists or copying any tensor.
    slots: dict[str, set[int]] = {}
    frames = []
    for desc, frame in zip(descriptors, parts[1:]):
        indices = slots.setdefault(desc.field_name, set())
        index = desc.list_index
        if index in indices or (indices and (index == -1 or -1 in indices)):
            raise ValueError(f"Conflicting tensor descriptors for {desc.field_name}")
        indices.add(index)
        dtype = str_to_dtype(desc.dtype)
        buf = memoryview(frame).cast("B")
        _check_buffer(desc.shape, dtype.itemsize, buf)
        frames.append((desc, buf, dtype))

    sizes = {
        name: max(indices) + 1 for name, indices in slots.items() if -1 not in indices
    }
    if sum(size - len(slots[name]) for name, size in sizes.items()) > _MAX_SPARSE_SLOTS:
        raise ValueError("Too many sparse tensor slots")
    tensor_fields = {name: [None] * size for name, size in sizes.items()}
    for desc, buf, dtype in frames:
        # clone() to own the memory (decouple from ZMQ buffer lifetime)
        tensor = (
            torch.empty(desc.shape, dtype=dtype)
            if 0 in desc.shape
            else torch.frombuffer(buf, dtype=dtype).reshape(desc.shape).clone()
        )
        if device != "cpu" and device != torch.device("cpu"):
            tensor = tensor.to(device)

        if desc.list_index >= 0:
            tensor_fields[desc.field_name][desc.list_index] = tensor
        else:
            tensor_fields[desc.field_name] = tensor

    return tensor_fields, header.scalar_fields
