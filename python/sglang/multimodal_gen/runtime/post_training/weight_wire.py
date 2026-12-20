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
        _, handle, size, offset, counter, index, event, sync = (
            t.untyped_storage()._share_cuda_()
        )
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
            ),
        ]


class _WeightDecoder(MediaDecoder):
    def __init__(self, shared_group):
        super().__init__((FlattenedTensorMetadata,))
        self.group = shared_group
        self.tensors = []

    def unpack_special(self, tag, args):
        if tag != "cuda_weight":
            return super().unpack_special(tag, args)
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
        ):
            raise ValueError("Invalid CUDA weight metadata")

        # Each exported PyTorch IPC counter is consumed exactly once. With
        # a single payload for multiple workers only rank zero maps it.
        if self.group is None or self.group.rank_in_group == 0:
            stride = torch.empty(ref.shape, device="meta", dtype=dtype).stride()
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
                )
            )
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


def decode_named_tensors(payload, *, shared_group=None):
    decoder = _WeightDecoder(shared_group)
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
        for tensor in decoder.tensors:
            shared_group.broadcast(tensor.reshape(-1).view(torch.uint8))
    return value


def _check_workers(group, *, failed):
    # If opening a handle or allocating a receive buffer failed, no other
    # worker may enter the GPU broadcast.
    status = torch.tensor([int(failed)], dtype=torch.int32, device="cpu")
    dist.all_reduce(status, group=group.cpu_group)
    if not failed and status.item():
        raise ValueError("Another worker could not prepare the weight update")
