"""What a NIXL prefill holds about each decode registration."""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec

from sglang.srt.disaggregation.common.dcp.pages import DCPPageTransfer
from sglang.srt.disaggregation.common.peer import Peer, PeerLayout
from sglang.srt.disaggregation.nixl.buffers import BufferKeys
from sglang.srt.disaggregation.nixl.transport import NixlRemoteBuffers


class KVXferPreparedSegment(msgspec.Struct, frozen=True):
    start: int
    end: int
    src_layout: str
    dst_layout: str
    dst_num_slots: int
    num_entries: int = 0


class SliceDstGeometry(msgspec.Struct, frozen=True):
    num_slots: int
    head_group_idx: int


class NixlPeerLayout(PeerLayout, frozen=True):
    """PeerLayout plus the geometry only NIXL's wire carries."""

    kv_mem_kinds: List[str] = []
    num_slots: Optional[int] = None
    state_data_lens: List[List[int]] = []
    unified_layout: Optional[dict] = None
    dsa_kv_format: Optional[str] = None


class NixlPeer(Peer, frozen=True, eq=False):
    """A NIXL decode registration."""

    # The decode's NIXL agent name; legacy room messages name the decode by it.
    agent_name: str
    # None when registration was rejected, failed, or invalidated.
    remote: Optional[NixlRemoteBuffers]
    layout: NixlPeerLayout
    keys: BufferKeys
    # Parallel to keys.state; False where the decode left a tensor unregistered.
    state_registered: Tuple[Tuple[bool, ...], ...]
    dcp_dst_region_indices: Optional[List[int]] = None
    dst_homogeneous_mem_kind: Optional[str] = None
    kv_xfer_segments: Optional[List[KVXferPreparedSegment]] = None
    slice_dst: Optional[SliceDstGeometry] = None
    state_layout_rejection: Optional[str] = None
    page_transfer: Optional[DCPPageTransfer] = None
