# SPDX-License-Identifier: Apache-2.0
"""Local-only multimodal values and zero-copy Rust fallback buffers."""

from functools import lru_cache
from typing import ClassVar

import numpy as np
import torch

from sglang.srt.multimodal.deferred_image_preprocess import (
    DEFERRED_IMAGE_PREPROCESS_WIRE_TYPES,
)
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.multimodal.transport.cuda_vmm import (
    CudaVmmPackedTensorTransportProxy,
    CudaVmmTensorTransportProxy,
    _CudaVmmPackedTensorLayout,
    _CudaVmmPackedTransportOwner,
)
from sglang.srt.multimodal.transport.paired_shm_cache import CachedShmFeatureRef
from sglang.srt.utils.media_wire import (
    MediaDecoder,
    MediaEncoder,
    _check_array_dtype,
    _check_buffer,
    _dtypes,
    _field_names,
)
from sglang.srt.utils.msgpack_utils import (
    _decode_shm_pointer_mm_data,
    _encode_shm_pointer_mm_data,
    _is_shm_pointer_mm_data,
)

_VMM_FIELDS = (
    "fabric_handle",
    "posix_socket_path",
    "allocation_size",
    "data_offset",
    "data_nbytes",
    "control_offset",
    "consumer_count",
)
_IPC_FIELDS = (
    "ready_byte_offset",
    "ack_byte_offset",
    "generation",
    "total_consumer_count",
    "transport_name",
    "proxy_state",
)


class LocalEncoder(MediaEncoder):
    def pack_record(self, obj):
        if _is_shm_pointer_mm_data(obj):
            return ["shm", self.pack(_encode_shm_pointer_mm_data(obj))]
        if type(obj) is CachedShmFeatureRef:
            return [
                "shm_cache",
                obj.sender_id,
                obj.cache_key,
                obj.shm_name,
                list(obj.shape),
                str(obj.dtype),
                obj.precomputed_hash,
                obj.entry_seq,
                obj.min_live_seq,
            ]
        if type(obj) is CudaVmmPackedTensorTransportProxy:
            owner = obj._packed_owner
            if id(owner) not in self._memo:
                self._memo[id(owner)] = (len(self._memo), owner)
                ref = [
                    "store",
                    self._memo[id(owner)][0],
                    ["owner", self.pack({k: vars(owner)[k] for k in _VMM_FIELDS})],
                ]
            else:
                ref = ["ref", self._memo[id(owner)][0]]
            layout = _CudaVmmPackedTensorLayout(
                relative_offset=obj._packed_relative_offset,
                data_nbytes=obj.data_nbytes,
                shape=obj.shape,
                dtype=obj.dtype,
            )
            return ["packed", ref, self.pack(layout)]
        if type(obj) is CudaVmmTensorTransportProxy:
            return [
                "vmm",
                self.pack({k: vars(obj)[k] for k in (*_VMM_FIELDS, "shape", "dtype")}),
            ]
        if type(obj) is CudaIpcTensorTransportProxy:
            return ["ipc", self.pack({k: vars(obj)[k] for k in _IPC_FIELDS})]
        return super().pack_record(obj)


class LocalDecoder(MediaDecoder):
    def __init__(self):
        super().__init__(
            (*DEFERRED_IMAGE_PREPROCESS_WIRE_TYPES, _CudaVmmPackedTensorLayout)
        )

    def unpack_special(self, tag, args):
        if tag == "shm":
            return _decode_shm_pointer_mm_data(self.unpack(args[0]))
        if tag == "shm_cache":
            (
                sender_id,
                cache_key,
                shm_name,
                shape,
                dtype_name,
                precomputed_hash,
                entry_seq,
                min_live_seq,
            ) = args
            return CachedShmFeatureRef(
                sender_id=sender_id,
                cache_key=cache_key,
                shm_name=shm_name,
                shape=shape,
                dtype=_dtypes[dtype_name],
                precomputed_hash=precomputed_hash,
                entry_seq=entry_seq,
                min_live_seq=min_live_seq,
            )
        if tag == "packed":
            owner, layout = args
            return CudaVmmPackedTensorTransportProxy(
                owner=self.unpack(owner), layout=self.unpack(layout)
            )
        if tag in ("owner", "vmm"):
            cls = (
                _CudaVmmPackedTransportOwner
                if tag == "owner"
                else CudaVmmTensorTransportProxy
            )
            return cls(**self.unpack(args[0]))
        if tag == "ipc":
            state = self.unpack(args[0])
            if set(state) != set(_IPC_FIELDS):
                raise ValueError("Invalid CUDA IPC metadata")
            obj = object.__new__(CudaIpcTensorTransportProxy)
            obj._init_stream_ordered_consumer(**{k: state[k] for k in _IPC_FIELDS[:-1]})
            obj.proxy_state = state["proxy_state"]
            obj.reconstruct_tensor = obj._pool_storage = obj._borrowed_storage = None
            obj._borrowed_base_address = obj._borrowed_device_id = None
            return obj
        return super().unpack_special(tag, args)


@lru_cache(maxsize=1)
def _shm_mm_output_cls():
    from sglang.srt.managers.req_types import MultimodalProcessorOutput

    class _ShmMultimodalProcessorOutput(MultimodalProcessorOutput):
        shm_model_specific_data: ClassVar[bool] = True

    return _ShmMultimodalProcessorOutput


class RingEncoder(MediaEncoder):
    def __init__(self):
        super().__init__()
        self.buffers = []

    def pack(self, obj):
        if isinstance(obj, np.ndarray):
            if obj.dtype.hasobject or obj.dtype.fields or obj.dtype.kind not in "biufc":
                raise TypeError("Only numeric arrays can cross the media transport")
            raw = np.ascontiguousarray(obj).reshape(-1).view(np.uint8)
            self.buffers.append(memoryview(raw))
            return ["ring_array", len(self.buffers) - 1, obj.dtype.str, list(obj.shape)]
        return super().pack(obj)

    def pack_buffer(self, obj):
        if not isinstance(obj, torch.Tensor) or obj.device.type != "cpu":
            raise TypeError("Expected a CPU tensor in the multimodal ring")
        raw = obj.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        self.buffers.append(memoryview(raw))
        return ["ring", len(self.buffers) - 1, str(obj.dtype), list(obj.shape)]

    def pack_record(self, obj):
        from sglang.srt.managers.req_types import MultimodalProcessorOutput

        if isinstance(obj, MultimodalProcessorOutput):
            # Carry shm_model_specific_data without importing VLM-only processor
            # modules from this text-path wire codec.
            data = {
                k: object.__getattribute__(obj, k)
                for k in _field_names(MultimodalProcessorOutput)
            }
            return ["mm_output", bool(obj.shm_model_specific_data), self.pack(data)]
        return super().pack_record(obj)


class RingDecoder(MediaDecoder):
    def __init__(self, buffers):
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )
        from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat

        super().__init__(
            (
                MultimodalDataItem,
                MultimodalProcessorOutput,
                Modality,
                MultimodalInputFormat,
                *DEFERRED_IMAGE_PREPROCESS_WIRE_TYPES,
            )
        )
        self.buffers = buffers

    def unpack_special(self, tag, args):
        if tag == "mm_output":
            shm_model_specific_data, data = args
            if type(shm_model_specific_data) is not bool or type(data) is not dict:
                raise ValueError("Invalid multimodal processor output")
            from sglang.srt.managers.req_types import MultimodalProcessorOutput

            cls = (
                _shm_mm_output_cls()
                if shm_model_specific_data
                else MultimodalProcessorOutput
            )
            return self.restore(cls, self.unpack(data))
        if tag == "ring":
            index, name, shape = args
            if type(index) is not int or not 0 <= index < len(self.buffers):
                raise ValueError("Invalid ring buffer index")
            buf = self.buffers[index]
            dtype = _dtypes[name]
            _check_buffer(shape, dtype.itemsize, buf)
            if not buf:
                return torch.empty(shape, device="cpu", dtype=dtype)
            return torch.frombuffer(buf, dtype=dtype).reshape(shape)
        if tag == "ring_array":
            index, name, shape = args
            if type(index) is not int or not 0 <= index < len(self.buffers):
                raise ValueError("Invalid ring buffer index")
            buf = self.buffers[index]
            dtype = _check_array_dtype(name)
            _check_buffer(shape, dtype.itemsize, buf)
            return np.frombuffer(buf, dtype=dtype).reshape(shape)
        return super().unpack_special(tag, args)
