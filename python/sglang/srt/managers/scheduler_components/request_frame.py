"""Request-frame transport: carry ``(reqs, RequestHeader)`` across a shard or PP stage."""

from __future__ import annotations

import pickle
from array import array
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Sequence

import msgspec
import numpy as np
import torch

from sglang.srt.distributed.parallel_state import P2PWork, isend_outside_profiler
from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
    request_batch_wire,
)
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    ShmTagExchange,
    fold_u64,
)


@dataclass(frozen=True, slots=True)
class RequestHeader:
    """Rank-agreed per-step metadata piggybacked on the request-frame header."""

    clock_ns: int = 0

    WIRE_LEN: ClassVar[int] = 2
    SHM_LEN: ClassVar[int] = 3

    @property
    def clock_s(self) -> float:
        return self.clock_ns / 1_000_000_000

    def pack_wire(self, payload_size: int) -> torch.Tensor:
        return torch.tensor([payload_size, self.clock_ns], dtype=torch.int64)

    @classmethod
    def unpack_wire(cls, tensor: torch.Tensor) -> tuple[int, RequestHeader]:
        size, clock_ns = tensor.tolist()
        return size, cls(clock_ns=clock_ns)

    def pack_shm(self, payload_size: int) -> list[int]:
        return [payload_size, *fold_u64(self.clock_ns)]

    @classmethod
    def unpack_shm(cls, row: Sequence[int]) -> tuple[int, RequestHeader]:
        return row[0], cls(clock_ns=row[1] | (row[2] << 32))


EMPTY_HEADER = RequestHeader()


def is_shard_leader(parallel) -> bool:
    return parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0


def req_broadcast_groups(parallel) -> List:
    """GroupCoordinators carrying a work-request frame from the shard leader."""
    if parallel.attn_dp_enabled:
        groups = []
        if parallel.attn_cp_size > 1 and parallel.attn_tp_rank == 0:
            groups.append(parallel.attn_cp_group)
        if parallel.attn_tp_size > 1:
            groups.append(parallel.attn_tp_group)
        return groups
    if parallel.tp_size > 1:
        return [parallel.tp_group]
    return []


def pp_peer_rank(parallel, *, stage_delta: int) -> int:
    dp_offset = parallel.attn_dp_rank * parallel.attn_cp_size * parallel.attn_tp_size
    return (
        (parallel.pp_rank + stage_delta) % parallel.pp_size
    ) * parallel.tp_size + dp_offset


# Small requests rarely amortize the comparison and the per-request wire copy.
_MIN_PREFIX = 8192


def _restore_ids(base: array, count: int, suffix: bytes) -> array:
    ids = base[:count]
    ids.frombytes(suffix)
    return ids


class _SharedPrefix:
    __slots__ = ("base", "count", "suffix")

    def __init__(self, base: array, count: int, ids: array):
        self.base = base
        self.count = count
        self.suffix = memoryview(ids)[count:].tobytes()

    def __reduce__(self):
        # Pickle memoizes the first request's array within this frame.
        return _restore_ids, (self.base, self.count, self.suffix)


def _pack_text_prefixes(reqs: list) -> list:
    if len(reqs) == 1 and not isinstance(reqs[0], BatchTokenizedGenerateReqInput):
        return reqs
    donors = {}

    def pack(req):
        if isinstance(req, BatchTokenizedGenerateReqInput):
            batch = [pack(item) for item in req.batch]
            if any(a is not b for a, b in zip(batch, req.batch)):
                return msgspec.structs.replace(req, batch=batch)
            return req
        if not isinstance(req, TokenizedGenerateReqInput):
            return req
        ids = req.input_ids
        if (
            not isinstance(ids, array)
            or ids.typecode != "q"
            or len(ids) < _MIN_PREFIX
            or req.mm_inputs is not None
            or req.input_embeds is not None
            or req.session_params is not None
            or req.positional_embed_overrides is not None
        ):
            return req
        # Two samples separate long documents with the same chat template.
        # Only the exact comparison below determines which tokens to omit.
        key = (
            req.cache_salt,
            req.extra_key,
            req.lora_id,
            ids[:32].tobytes(),
            ids[_MIN_PREFIX - 32 : _MIN_PREFIX].tobytes(),
        )
        base = donors.setdefault(key, ids)
        if base is ids:
            return req
        size = min(len(ids), len(base))
        # Avoid scanning long arrays when packing would save very little.
        minimum = max(_MIN_PREFIX, size // 4)
        if (
            minimum > _MIN_PREFIX
            and ids[minimum - 32 : minimum] != base[minimum - 32 : minimum]
        ):
            return req
        diff = np.not_equal(
            np.frombuffer(base, np.int64, size), np.frombuffer(ids, np.int64, size)
        )
        first = int(diff.argmax())
        count = first if diff[first] else size
        if count < minimum:
            return req
        return msgspec.structs.replace(req, input_ids=_SharedPrefix(base, count, ids))

    return [pack(req) for req in reqs]


def broadcast_req_frame(
    reqs: Optional[List],
    header: RequestHeader = EMPTY_HEADER,
    *,
    groups: Sequence,
    codec=None,
    exchange: Optional[ShmTagExchange] = None,
) -> tuple[List, RequestHeader]:
    """Broadcast ``(reqs, header)`` across ``groups``.

    Serializes once at the initial source and forwards raw bytes across
    multi-hop groups (CP -> TP); empty lists skip the payload broadcast.
    """
    if not groups:
        return (reqs if reqs is not None else []), header
    assert exchange is None or len(groups) == 1
    wire = codec if codec is not None else request_batch_wire()
    is_initial_src = groups[0].rank == groups[0].ranks[0]
    data: Optional[torch.Tensor] = None
    if is_initial_src and reqs:
        payload = _pack_text_prefixes(reqs) if wire is pickle else reqs
        data = torch.frombuffer(bytearray(wire.dumps(payload)), dtype=torch.uint8)

    for group in groups:
        is_src = group.rank == group.ranks[0]
        if exchange is not None:
            row = (
                header.pack_shm(0 if data is None else data.numel())
                if is_src
                else [0] * RequestHeader.SHM_LEN
            )
            size, header = RequestHeader.unpack_shm(exchange.allgather(row)[0])
        else:
            wire_header = (
                header.pack_wire(0 if data is None else data.numel())
                if is_src
                else torch.empty(RequestHeader.WIRE_LEN, dtype=torch.int64)
            )
            torch.distributed.broadcast(
                wire_header, src=group.ranks[0], group=group.cpu_group
            )
            size, header = RequestHeader.unpack_wire(wire_header)

        if size == 0:
            data = None
        elif is_src:
            torch.distributed.broadcast(data, src=group.ranks[0], group=group.cpu_group)
        else:
            data = torch.empty(size, dtype=torch.uint8)
            torch.distributed.broadcast(data, src=group.ranks[0], group=group.cpu_group)

    if is_initial_src:
        return (reqs if reqs is not None else []), header
    return (wire.loads(data.numpy()) if data is not None else []), header


def pp_send_req_frame(
    reqs: List,
    header: RequestHeader,
    *,
    dst: int,
    group,
    codec,
) -> List[P2PWork]:
    payload = codec.dumps(reqs) if reqs else b""
    wire_header = header.pack_wire(len(payload))
    works = [
        P2PWork(isend_outside_profiler(wire_header, dst, group=group), wire_header)
    ]
    if payload:
        data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        works.append(P2PWork(isend_outside_profiler(data, dst, group=group), data))
    return works


def pp_recv_req_frame(*, src: int, group, codec) -> tuple[List, RequestHeader]:
    wire_header = torch.empty(RequestHeader.WIRE_LEN, dtype=torch.int64)
    torch.distributed.irecv(wire_header, src=src, group=group).wait()
    size, header = RequestHeader.unpack_wire(wire_header)
    if size == 0:
        return [], header
    data = torch.empty(size, dtype=torch.uint8)
    torch.distributed.irecv(data, src=src, group=group).wait()
    return codec.loads(data.numpy()), header
