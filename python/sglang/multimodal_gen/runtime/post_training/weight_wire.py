# SPDX-License-Identifier: Apache-2.0
"""MessagePack weight updates with local CUDA IPC or portable inline tensors."""

import base64
import math
import re

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.utils.media_wire import MediaDecoder, MediaEncoder
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorMetadata


class _CudaWeight(msgspec.Struct, array_like=True, forbid_unknown_fields=True):
    shape: list[int]
    offset: int
    dtype: str
    handle: bytes
    storage_bytes: int
    storage_offset: int
    counter: bytes
    counter_offset: int
    event: bytes
    sync: bool
    device_uuid: str = ""


def _resolve_cuda_device(device_uuid: str) -> int:
    if device_uuid:
        target = device_uuid.removeprefix("MIG-").removeprefix("GPU-").lower()
        for idx in range(torch.cuda.device_count()):
            if str(torch.cuda.get_device_properties(idx).uuid).lower() == target:
                return idx
    return torch.cuda.current_device()


class SharedCudaWeight:
    """Deferred replica-broadcast handle for one shared CUDA weight tensor.

    Rank 0 holds the opened producer IPC tensor without allocating a copy;
    peer ranks allocate and receive one tensor at a time in materialize() so
    peak extra VRAM is bounded by the largest single tensor instead of the
    entire module payload.
    """

    __slots__ = ("group", "shape", "dtype", "_tensor")

    def __init__(
        self,
        group,
        shape: list[int],
        dtype: torch.dtype,
        tensor: torch.Tensor | None,
    ):
        self.group = group
        self.shape = shape
        self.dtype = dtype
        self._tensor = tensor

    def materialize(self) -> torch.Tensor:
        if self.group.rank_in_group == 0:
            src = self._tensor
            assert src is not None
            current = torch.cuda.current_device()
            if src.device.index != current:
                # NCCL requires the broadcast source buffer on this rank's device.
                buf = src.to(device=current)
                self.group.broadcast(buf.reshape(-1).view(torch.uint8))
                return buf
            self.group.broadcast(src.reshape(-1).view(torch.uint8))
            return src
        buf = torch.empty(self.shape, device="cuda", dtype=self.dtype)
        self.group.broadcast(buf.reshape(-1).view(torch.uint8))
        return buf


class _WeightEncoder(MediaEncoder):
    def pack_buffer(self, obj):
        if (
            not isinstance(obj, torch.Tensor)
            or not obj.is_cuda
            or not obj.numel()
            or torch.version.cuda is None
        ):
            return super().pack_buffer(obj)

        # Use the same PyTorch IPC protocol as local diffusion ranks. Send
        # only a contiguous view and the data needed to map its storage.
        t = obj.detach().contiguous()
        device_idx, handle, size, offset, counter, index, event, sync = (
            t.untyped_storage()._share_cuda_()
        )
        device_uuid = str(torch.cuda.get_device_properties(device_idx).uuid)
        return [
            "cuda_weight",
            _CudaWeight(
                list(t.shape),
                t.storage_offset(),
                str(t.dtype),
                handle,
                size,
                offset,
                counter,
                index,
                event,
                sync,
                device_uuid,
            ),
        ]


class _WeightDecoder(MediaDecoder):
    def __init__(
        self,
        shared_group,
        *,
        lazy_shared: bool = False,
        allow_cuda_ipc: bool = True,
    ):
        super().__init__((FlattenedTensorMetadata,))
        self.group = shared_group
        self.lazy_shared = lazy_shared and shared_group is not None
        self.allow_cuda_ipc = allow_cuda_ipc
        self.tensors = []

    def unpack_special(self, tag, args):
        if tag != "cuda_weight":
            return super().unpack_special(tag, args)
        if not self.allow_cuda_ipc:
            raise ValueError(
                "A single CUDA IPC payload cannot be shared across dp_size > 1 "
                "replicas; pass one payload per GPU (with payload_gpu_uuids) or "
                "encode with use_cuda_ipc=False"
            )
        from sglang.multimodal_gen.runtime.distributed.rank_wire import open_peer_tensor

        (data,) = args
        ref = msgspec.convert(data, type=_CudaWeight)
        dtype = self.unpack(["dtype", ref.dtype])
        if (
            len(ref.shape) > 64
            or any(not 0 < n <= 2**31 - 1 for n in ref.shape)
            or ref.offset < 0
            or (ref.offset + math.prod(ref.shape)) * dtype.itemsize > ref.storage_bytes
            or ref.storage_offset < 0
            or ref.storage_offset + ref.storage_bytes > 2**63 - 1
            or not (
                len(ref.handle) == 64  # legacy cudaIpcMemHandle_t
                or (ref.handle[1:2] == b"c" and len(ref.handle) == 66)
                # PyTorch expandable segments carry variable-length handles.
                or (ref.handle[1:2] == b"e" and len(ref.handle) >= 38)
            )
            or len(ref.event) != 64
            or not re.fullmatch(rb"/torch_[0-9]+_[0-9]+_[0-9]+", ref.counter)
            or not 0 <= ref.counter_offset < 10000  # CUDA_IPC_REF_COUNTER_FILE_SIZE
            or len(ref.device_uuid) > 64
        ):
            raise ValueError("Invalid CUDA weight metadata")

        # Each exported PyTorch IPC counter is consumed exactly once. With
        # a single payload for multiple workers only rank zero maps it.
        if self.group is None or self.group.rank_in_group == 0:
            stride = torch.empty(ref.shape, device="meta", dtype=dtype).stride()
            device = _resolve_cuda_device(ref.device_uuid)
            tensor = open_peer_tensor(
                (
                    torch.Size(ref.shape),
                    stride,
                    ref.offset,
                    dtype,
                    ref.handle,
                    ref.storage_bytes,
                    ref.storage_offset,
                    False,
                    ref.counter,
                    ref.counter_offset,
                    ref.event,
                    ref.sync,
                ),
                device=device,
            )
            if self.lazy_shared:
                return SharedCudaWeight(self.group, ref.shape, dtype, tensor)
        elif self.lazy_shared:
            return SharedCudaWeight(self.group, ref.shape, dtype, None)
        else:
            tensor = torch.empty(ref.shape, device="cuda", dtype=dtype)
        self.tensors.append(tensor)
        return tensor


def encode_named_tensors(
    named_tensors, *, output_str: bool = False, use_cuda_ipc: bool = True
):
    """Encode once per update. Keep the producer alive and weights unchanged until the reply.

    Disable CUDA IPC for remote workers. CPU tensors always travel inline.
    """
    encoder = _WeightEncoder() if use_cuda_ipc else MediaEncoder()
    data = encoder.encode(named_tensors)
    return base64.b64encode(data).decode("ascii") if output_str else data


def decode_named_tensors(
    payload,
    *,
    shared_group=None,
    lazy_shared: bool = False,
    allow_cuda_ipc: bool = True,
):
    decoder = _WeightDecoder(
        shared_group,
        lazy_shared=lazy_shared,
        allow_cuda_ipc=allow_cuda_ipc,
    )
    try:
        if isinstance(payload, str):
            payload = base64.b64decode(payload, validate=True)
        value = decoder.decode(payload)
        if not isinstance(value, (list, tuple, dict)):
            raise ValueError("Expected named tensor pairs or module buckets")
    except Exception:
        if shared_group is not None:
            _check_workers(shared_group, failed=True)
        raise

    if shared_group is not None:
        _check_workers(shared_group, failed=False)
        if not lazy_shared:
            for tensor in decoder.tensors:
                buf = (
                    tensor.to(device=torch.cuda.current_device())
                    if shared_group.rank_in_group == 0
                    and tensor.device.index != torch.cuda.current_device()
                    else tensor
                )
                shared_group.broadcast(buf.reshape(-1).view(torch.uint8))
    return value


def _check_workers(group, *, failed):
    # If opening a handle or allocating a receive buffer failed, no other
    # worker may enter the GPU broadcast.
    status = torch.tensor([int(failed)], dtype=torch.int32, device="cpu")
    dist.all_reduce(status, group=group.cpu_group)
    if not failed and status.item():
        raise ValueError("Another worker could not prepare the weight update")
