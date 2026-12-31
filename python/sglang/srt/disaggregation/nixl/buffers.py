"""Names of the buffers the NIXL path registers and writes."""

from __future__ import annotations

import enum
from typing import Iterable, List, Sequence, Tuple, TypeVar

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.transport.base import BufferDesc, BufferKey

_T = TypeVar("_T")


class NixlBufferDesc(msgspec.Struct, BufferDesc, frozen=True):
    """A decode rank's NIXL agent metadata and each exported buffer's base
    address and device, in export order: KV, aux, each state type's, then the
    staging ring when the decode has one. Not a wire format: each codec maps it
    to its own."""

    agent_name: str
    metadata: bytes
    bases: List[int]
    # GPU index, or -1 for page-locked host memory; parallel to bases.
    devices: List[int]


class BufferKind(enum.IntEnum):
    KV = 0
    AUX = 1
    STATE = 2
    # Staging rings and DCP pack buffers registered through register_fn.
    STAGING = 3


class NixlBufferKey(BufferKey):
    """(kind, index, sub): sub is the per-state-type tensor index for STATE."""

    def __init__(self, kind: BufferKind, index: int, sub: int = 0):
        self._value = (kind, index, sub)
        self._hash = hash(self._value)

    @property
    def kind(self) -> BufferKind:
        return self._value[0]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NixlBufferKey) and self._value == other._value

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        kind, index, sub = self._value
        return f"NixlBufferKey({kind.name}, {index}, {sub})"


class BufferKeys(msgspec.Struct, frozen=True):
    """Keys of one side's buffers, laid out as its registration message lists
    them; built once when the side registers or is imported."""

    kv: Tuple[NixlBufferKey, ...]
    aux: Tuple[NixlBufferKey, ...]
    # One tuple per state type, parallel to kv_args.state_types.
    state: Tuple[Tuple[NixlBufferKey, ...], ...]

    @classmethod
    def for_buffers(
        cls,
        kv_data_ptrs: Sequence[int],
        aux_data_ptrs: Sequence[int],
        state_data_ptrs: Sequence[Sequence[int]],
    ) -> BufferKeys:
        return cls(
            kv=tuple(NixlBufferKey(BufferKind.KV, i) for i in range(len(kv_data_ptrs))),
            aux=tuple(
                NixlBufferKey(BufferKind.AUX, i) for i in range(len(aux_data_ptrs))
            ),
            state=tuple(
                tuple(NixlBufferKey(BufferKind.STATE, i, j) for j in range(len(ptrs)))
                for i, ptrs in enumerate(state_data_ptrs)
            ),
        )

    def flat(self) -> List[NixlBufferKey]:
        """Every key, in registration message order."""
        keys = list(self.kv) + list(self.aux)
        for state_keys in self.state:
            keys += state_keys
        return keys

    def unflatten(
        self, values: Sequence[_T]
    ) -> Tuple[List[_T], List[_T], List[List[_T]]]:
        """Split values given in flat() order back into the KV, aux and state
        layout."""
        expected = len(self.kv) + len(self.aux) + sum(len(keys) for keys in self.state)
        if len(values) != expected:
            raise ValueError(f"Expected {expected} buffer values, got {len(values)}")
        offset = 0

        def take(keys):
            nonlocal offset
            start = offset
            offset += len(keys)
            return list(values[start:offset])

        return take(self.kv), take(self.aux), [take(keys) for keys in self.state]

    def pair(
        self,
        kv_data_ptrs: Sequence[int],
        aux_data_ptrs: Sequence[int],
        state_data_ptrs: Sequence[Sequence[int]],
    ) -> List[Tuple[NixlBufferKey, int]]:
        """(key, value) for every buffer, given values in the same layout."""
        pairs = list(zip(self.kv, kv_data_ptrs))
        pairs += zip(self.aux, aux_data_ptrs)
        for keys, values in zip(self.state, state_data_ptrs):
            pairs += zip(keys, values)
        return pairs


def buffer_devices(
    *,
    keys: BufferKeys,
    kv_mem_kinds: Sequence[str],
    gpu_id: int,
    has_staging: bool = False,
    state_mem_kind: str = "VRAM",
) -> List[int]:
    """Device index per buffer in flat() order, plus staging when present.

    NIXL uses "VRAM" for GPU memory (gpu_id) and "DRAM" for host memory (-1).
    """
    if len(kv_mem_kinds) != len(keys.kv):
        raise ValueError(
            f"Expected {len(keys.kv)} KV memory kinds, got {len(kv_mem_kinds)}"
        )
    devices = [-1 if kind == "DRAM" else gpu_id for kind in kv_mem_kinds]
    devices.extend([-1] * len(keys.aux))
    state_device = -1 if state_mem_kind == "DRAM" else gpu_id
    for state_keys in keys.state:
        devices.extend([state_device] * len(state_keys))
    if has_staging:
        devices.append(gpu_id)
    return devices


def copy_ranges(blocks: Iterable[Tuple[int, int, int]]) -> npt.NDArray[np.uint64]:
    """(N, 3) rows of (src_offset, dst_offset, length) for a Copy."""
    return np.asarray(list(blocks), dtype=np.uint64).reshape(-1, 3)


# A decode registers a single staging ring.
PEER_STAGING_KEY = NixlBufferKey(BufferKind.STAGING, 0)
