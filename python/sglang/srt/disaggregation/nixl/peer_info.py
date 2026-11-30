"""What a NIXL prefill rank learns about a decode peer: its buffers and layout,
from REGISTER, and per request where to write, from TRANSFER. The wire codecs
produce and consume these; handlers never see frames."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common.peer import Peer, PeerLayout
from sglang.srt.disaggregation.nixl.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    NixlBufferKey,
    buffer_devices,
)
from sglang.srt.disaggregation.nixl.transport import (
    NixlBufferExport,
    NixlRemoteBuffers,
)

if TYPE_CHECKING:
    from sglang.srt.disaggregation.common.staging_handler import StagingTransferInfo

KV_MEM_KINDS = {"VRAM", "DRAM"}


def normalize_kv_mem_kinds(kinds: Optional[List[str]], expected_len: int) -> List[str]:
    if kinds is None:
        return ["VRAM"] * expected_len
    kinds = [str(kind) for kind in kinds]
    if len(kinds) != expected_len:
        raise ValueError(
            f"kv_data_mem_kinds length mismatch: got {len(kinds)}, "
            f"expected {expected_len}"
        )
    invalid = sorted(set(kinds) - KV_MEM_KINDS)
    if invalid:
        raise ValueError(f"Unsupported NIXL KV memory kind(s): {invalid}")
    return kinds


class KVXferPreparedSegment(msgspec.Struct, frozen=True):
    """A run of KV entries of one (source, destination) memory kind and the
    dlists prepared for it."""

    start: int
    end: int
    src_layout: str
    dst_layout: str
    dst_num_slots: int


@dataclasses.dataclass
class TransferInfo:
    """Where a decode rank wants one request's KV written, from its TRANSFER."""

    room: int
    endpoint: str
    dst_port: int
    agent_name: str
    dst_kv_indices: npt.NDArray[np.int32]
    dst_aux_index: int
    required_dst_info_num: int
    dst_state_indices: List[List[int]]
    decode_prefix_len: Optional[int] = None  # for decode radix cache
    is_dummy: bool = False
    # Populated via STAGING_RSP.
    staging: Optional[StagingTransferInfo] = None


class NixlPeerLayout(PeerLayout, frozen=True):
    """PeerLayout plus the geometry only the NIXL send paths plan from."""

    # "VRAM" or "DRAM" per KV buffer; the export's KV devices derive from it.
    # A NIXL dlist holds one kind, so mixed kinds are planned as segments.
    dst_kv_mem_kinds: List[str] = []
    # KV slots per entry; None when the decode predates the field.
    dst_num_slots: Optional[int] = None
    # Bytes of each state tensor, parallel to the decode's state_types; empty
    # when the decode predates prepared state transfers.
    dst_state_data_lens: List[List[int]] = []
    # The decode's unified-memory layout marker; None without unified memory.
    dst_unified_layout: Optional[dict] = None


class KVArgsRegisterInfo(msgspec.Struct, frozen=True):
    """A decode rank's REGISTER: the transport's export, the protocol's keys for
    it, and the layout. Only the wire codecs read inside the export."""

    endpoint: str
    dst_port: int
    # The decode's GPU index. With the KV memory kinds it is how the wire
    # carries each buffer's device, so only the wire codecs read it.
    gpu_id: int
    keys: BufferKeys
    # Covers `keys` in flat() order, then the staging ring if it exports one.
    export: NixlBufferExport
    layout: NixlPeerLayout

    @classmethod
    def from_bases(
        cls,
        *,
        endpoint: str,
        dst_port: int,
        gpu_id: int,
        agent_name: str,
        agent_metadata: bytes,
        kv: Sequence[int],
        aux: Sequence[int],
        state: Sequence[Sequence[int]],
        staging: int,
        layout: NixlPeerLayout,
    ) -> KVArgsRegisterInfo:
        """Built by a wire codec from the base addresses it parsed: `staging` is
        the ring's, 0 without one, and the layout has one memory kind per `kv`."""
        ptrs = (list(kv), list(aux), [list(tensors) for tensors in state])
        keys = BufferKeys.for_buffers(*ptrs)
        bases = dict(keys.pair(*ptrs))
        devices = buffer_devices(
            keys=keys, kv_mem_kinds=layout.dst_kv_mem_kinds, gpu_id=gpu_id
        )
        if staging:
            bases[PEER_STAGING_KEY] = staging
            devices[PEER_STAGING_KEY] = gpu_id
        return cls(
            endpoint=endpoint,
            dst_port=dst_port,
            gpu_id=gpu_id,
            keys=keys,
            export=NixlBufferExport(
                agent_name=agent_name,
                metadata=agent_metadata,
                bases=list(bases.values()),
                devices=[devices[key] for key in bases],
            ),
            layout=layout,
        )

    def split_bases(self) -> Tuple[List[int], List[int], List[List[int]], int]:
        """The export's base addresses as a wire codec lists them: KV, aux,
        each state type's, and the staging ring's, 0 without one."""
        num_keys = len(self.keys.flat())
        kv, aux, state = self.keys.unflatten(self.export.bases[:num_keys])
        staging = self.export.bases[num_keys:]
        return kv, aux, state, staging[0] if staging else 0

    @property
    def name(self) -> str:
        """The name the decode's legacy room messages carry: its agent name."""
        return self.export.agent_name

    @property
    def import_keys(self) -> List[NixlBufferKey]:
        """The names to import `export` under."""
        return self.keys.flat() + ([PEER_STAGING_KEY] if self.has_staging else [])

    @property
    def has_staging(self) -> bool:
        return len(self.export.bases) > len(self.keys.flat())

    @property
    def state_registered(self) -> Tuple[Tuple[bool, ...], ...]:
        """False for a state tensor the decode left unregistered, which it
        lists with a zero address; parallel to keys.state."""
        state = self.split_bases()[2]
        return tuple(tuple(ptr != 0 for ptr in tensors) for tensors in state)


class NixlPeer(Peer, frozen=True, eq=False):
    """A NIXL decode registration; `name` is its agent name."""

    # None for a registration rejected before import: NIXL loads no agent for it.
    remote: Optional[NixlRemoteBuffers]
    layout: NixlPeerLayout
    keys: BufferKeys
    # The registration exported a staging ring under PEER_STAGING_KEY.
    has_staging: bool
    # False for a state tensor the decode left unregistered; parallel to
    # keys.state.
    state_registered: Tuple[Tuple[bool, ...], ...]
    # Planned with the KV dlists, as dcp_token_item_lens is; None when that
    # path does not apply, and on a rejected peer.
    dcp_dst_region_indices: Optional[List[int]] = None
    dst_homogeneous_mem_kind: Optional[str] = None
    kv_xfer_segments: Optional[List[KVXferPreparedSegment]] = None
