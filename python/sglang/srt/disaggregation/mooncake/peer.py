"""What a Mooncake prefill holds about each decode registration."""

from __future__ import annotations

from sglang.srt.disaggregation.common.peer import Peer
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys
from sglang.srt.disaggregation.mooncake.transport import MooncakeRemoteBuffers


class MooncakePeer(Peer, frozen=True, eq=False):
    """A Mooncake decode registration; `name` is its mooncake session id."""

    remote: MooncakeRemoteBuffers
    keys: BufferKeys
    # Registration cleared the state strides; skip the per-transfer check.
    state_strides_validated: bool
