# SPDX-License-Identifier: Apache-2.0
"""MessagePack weight updates with local CUDA IPC or portable inline tensors."""

import base64
import math
import re
from hashlib import blake2s

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.utils.media_wire import MediaDecoder, MediaEncoder, _decoder
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorMetadata

_COUNTER_RE = re.compile(rb"/torch_[0-9]+_[0-9]+_[0-9]+")
_MAX_COUNTER_OFFSET = 10000  # CUDA_IPC_REF_COUNTER_FILE_SIZE
DP_SHARED_CUDA_IPC_ERROR = (
    "A single CUDA IPC payload cannot be shared across dp_size > 1 "
    "replicas; pass one payload per GPU (with payload_gpu_uuids) or "
    "encode with use_cuda_ipc=False"
)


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


def _validate_cuda_weight_counter(ref: _CudaWeight) -> None:
    if (
        not _COUNTER_RE.fullmatch(ref.counter)
        or not 0 <= ref.counter_offset < _MAX_COUNTER_OFFSET
    ):
        raise ValueError("Invalid CUDA weight metadata")


def _validate_cuda_weight_ref(ref: _CudaWeight, dtype: torch.dtype) -> None:
    _validate_cuda_weight_counter(ref)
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
        or len(ref.device_uuid) > 64
    ):
        raise ValueError("Invalid CUDA weight metadata")


def _decode_raw_payload(payload) -> bytes:
    if isinstance(payload, str):
        return base64.b64decode(payload, validate=True)
    return payload


def _iter_cuda_weight_refs(value):
    """Yield every `_CudaWeight` descriptor in a raw decoded MessagePack value."""
    stack = [value]
    while stack:
        node = stack.pop()
        if type(node) is dict:
            stack.extend(node.values())
        elif type(node) is list and node and type(node[0]) is str:
            tag = node[0]
            if tag == "cuda_weight" and len(node) == 2:
                yield msgspec.convert(node[1], type=_CudaWeight)
            elif tag == "store" and len(node) == 3:
                stack.append(node[2])
            elif (
                tag in ("list", "tuple", "set", "frozenset")
                and len(node) == 2
                and type(node[1]) is list
            ):
                stack.extend(node[1])
            elif tag == "map" and len(node) == 2 and type(node[1]) is list:
                for pair in node[1]:
                    if type(pair) is list:
                        stack.extend(pair)
            elif tag == "record" and len(node) == 3:
                stack.append(node[2])


def has_cuda_ipc_weights(payload) -> bool:
    """Return True if `payload` contains any CUDA IPC weight export without opening it."""
    try:
        msg = _decoder.decode(_decode_raw_payload(payload))
        return any(True for _ in _iter_cuda_weight_refs(msg.value))
    except (ValueError, msgspec.DecodeError):
        return False


def release_unopened_cuda_weights(payload) -> int:
    """Release producer-side CUDA IPC ref-counters for a payload confirmed never opened.

    Call only after confirming no worker opened any handle in `payload` (for
    example, when a server rejects a shared CUDA IPC payload on `dp_size > 1`
    with `cuda_ipc_handles_opened=False`, or on a send error before dispatch).
    Calling this after a worker opened a handle double-decrements the counter.
    """
    msg = _decoder.decode(_decode_raw_payload(payload))
    seen: set[tuple[bytes, int]] = set()
    released = 0
    for ref in _iter_cuda_weight_refs(msg.value):
        _validate_cuda_weight_counter(ref)
        key = (ref.counter, ref.counter_offset)
        if key in seen:
            continue
        seen.add(key)
        torch.UntypedStorage._release_ipc_counter_cuda(ref.counter, ref.counter_offset)
        released += 1
    if released and torch.cuda.is_available():
        torch.cuda.ipc_collect()
    return released


class SharedCudaWeight:
    """Deferred replica-broadcast handle for one shared CUDA weight tensor.

    Rank 0 holds the opened producer IPC tensor without allocating a copy;
    peer ranks allocate and receive one tensor at a time in materialize() so
    peak extra VRAM is bounded by the largest single tensor instead of the
    entire module payload.
    """

    __slots__ = ("group", "shape", "dtype", "_tensor", "handle_id")

    def __init__(
        self,
        group,
        shape: list[int],
        dtype: torch.dtype,
        tensor: torch.Tensor | None,
        handle_id: int = 0,
    ):
        self.group = group
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self._tensor = tensor
        self.handle_id = handle_id

    def meta_tensor(self) -> torch.Tensor:
        """Shape/dtype-only proxy for pre-broadcast validation without allocating VRAM."""
        return torch.empty(self.shape, device="meta", dtype=self.dtype)

    def materialize(self) -> torch.Tensor:
        try:
            if self.group.rank_in_group == 0:
                src = self._tensor
                assert src is not None
                current = torch.cuda.current_device()
                # NCCL requires the broadcast source buffer on this rank's device.
                buf = src.to(device=current) if src.device.index != current else src
            else:
                buf = torch.empty(self.shape, device="cuda", dtype=self.dtype)
        except Exception:
            _check_workers(self.group, failed=True)
            raise
        _check_workers(self.group, failed=False)
        self.group.broadcast(buf.reshape(-1).view(torch.uint8))
        return buf


class SharedBroadcastSession:
    """Track agreed shared-replica broadcasts so mid-update failures wake peers."""

    def __init__(self, group, handle_ids: tuple[int, ...]):
        self.group = group
        self.total_steps = len(handle_ids)
        self.completed = 0
        self.aborted = False

    def materialize(self, weight):
        if not isinstance(weight, SharedCudaWeight):
            return weight
        self.completed += 1
        try:
            return weight.materialize()
        except Exception:
            # SharedCudaWeight.materialize already completed this step's barrier.
            self.aborted = True
            raise

    def abort_if_pending(self) -> None:
        if not self.aborted and self.completed < self.total_steps:
            self.aborted = True
            _check_workers(self.group, failed=True)


def agree_shared_plan(
    group,
    *,
    failed: bool,
    handle_ids: tuple[int, ...] = (),
) -> SharedBroadcastSession:
    """Verify every rank in `group` built a valid, identical broadcast schedule."""
    _check_workers(group, failed=failed)
    if failed:
        return SharedBroadcastSession(group, ())
    if getattr(group, "world_size", 1) > 1:
        digest = int.from_bytes(
            blake2s(msgspec.msgpack.encode(list(handle_ids)), digest_size=8).digest(),
            "little",
            signed=True,
        )
        lo = torch.tensor([len(handle_ids), digest], dtype=torch.int64, device="cpu")
        hi = lo.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group.cpu_group)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group.cpu_group)
        if not torch.equal(lo, hi):
            raise ValueError(
                "Workers disagreed on the shared weight update broadcast plan"
            )
    return SharedBroadcastSession(group, handle_ids)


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


def _open_cuda_weight(ref: _CudaWeight, dtype: torch.dtype) -> torch.Tensor:
    from sglang.multimodal_gen.runtime.distributed.rank_wire import open_peer_tensor

    stride = torch.empty(ref.shape, device="meta", dtype=dtype).stride()
    device = _resolve_cuda_device(ref.device_uuid)
    return open_peer_tensor(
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


class _WeightDecoder(MediaDecoder):
    def __init__(
        self,
        shared_group,
        *,
        allow_cuda_ipc: bool = True,
    ):
        super().__init__((FlattenedTensorMetadata,))
        self.group = shared_group
        self.allow_cuda_ipc = allow_cuda_ipc
        self._next_handle_id = 0

    def unpack_special(self, tag, args):
        if tag != "cuda_weight":
            return super().unpack_special(tag, args)
        if not self.allow_cuda_ipc:
            raise ValueError(DP_SHARED_CUDA_IPC_ERROR)

        (data,) = args
        ref = msgspec.convert(data, type=_CudaWeight)
        dtype = self.unpack(["dtype", ref.dtype])
        _validate_cuda_weight_ref(ref, dtype)

        # Each exported PyTorch IPC counter is consumed exactly once. With
        # a single payload for multiple workers only rank zero maps it, and
        # shared decoding is always lazy so peers materialize one tensor at a time.
        if self.group is None:
            return _open_cuda_weight(ref, dtype)

        handle_id = self._next_handle_id
        self._next_handle_id += 1
        tensor = (
            _open_cuda_weight(ref, dtype) if self.group.rank_in_group == 0 else None
        )
        return SharedCudaWeight(
            self.group, ref.shape, dtype, tensor, handle_id=handle_id
        )


def encode_named_tensors(
    named_tensors, *, output_str: bool = False, use_cuda_ipc: bool = True
):
    """Encode once per update. Keep the producer alive and weights unchanged until the reply.

    Disable CUDA IPC for remote workers. CPU tensors always travel inline. If a
    request is confirmed rejected before any worker opens a handle, reclaim
    producer references with ``release_unopened_cuda_weights(payload)``.
    """
    encoder = _WeightEncoder() if use_cuda_ipc else MediaEncoder()
    data = encoder.encode(named_tensors)
    return base64.b64encode(data).decode("ascii") if output_str else data


def decode_named_tensors(
    payload,
    *,
    shared_group=None,
    allow_cuda_ipc: bool = True,
):
    decoder = _WeightDecoder(
        shared_group,
        allow_cuda_ipc=allow_cuda_ipc,
    )
    try:
        raw = _decode_raw_payload(payload)
        value = decoder.decode(raw)
        if not isinstance(value, (list, tuple, dict)):
            raise ValueError("Expected named tensor pairs or module buckets")
    except Exception:
        if shared_group is not None:
            _check_workers(shared_group, failed=True)
        raise

    if shared_group is not None:
        _check_workers(shared_group, failed=False)
    return value


def _check_workers(group, *, failed):
    # If opening a handle, planning the update, or allocating a receive buffer
    # failed, no other worker may enter the GPU broadcast.
    status = torch.tensor([int(failed)], dtype=torch.int32, device="cpu")
    dist.all_reduce(status, group=group.cpu_group)
    if not failed and status.item():
        raise ValueError("Another worker could not prepare the weight update")
