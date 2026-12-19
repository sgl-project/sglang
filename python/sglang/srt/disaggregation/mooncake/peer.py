"""What a Mooncake prefill holds about each decode registration."""

from __future__ import annotations

from sglang.srt.disaggregation.common.dcp.topology import PeerRoles
from sglang.srt.disaggregation.common.peer import Peer
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys
from sglang.srt.disaggregation.mooncake.transport import MooncakeRemoteBuffers


class MooncakePeer(Peer, frozen=True, eq=False):
    """A Mooncake decode registration."""

    # The decode's Mooncake session id; legacy room messages name the decode by it.
    session_id: str
    remote: MooncakeRemoteBuffers
    keys: BufferKeys
    # Only pass per-entry lengths to the send path when decode elides KV.
    has_elided_kv: bool
    # Registration cleared the state strides; skip the per-transfer check.
    state_strides_validated: bool
    dcp_roles: PeerRoles | None = None
