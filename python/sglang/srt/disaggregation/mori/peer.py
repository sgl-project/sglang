"""What a Mori prefill holds about each decode registration."""

from __future__ import annotations

from sglang.srt.disaggregation.common.peer import Peer
from sglang.srt.disaggregation.mori.buffers import BufferKeys
from sglang.srt.disaggregation.mori.transport import MoriRemoteBuffers


class MoriPeer(Peer, frozen=True, eq=False):
    """A Mori decode registration."""

    # The decode's engine key; legacy TRANSFER names the decode by it.
    engine_key: str
    remote: MoriRemoteBuffers
    keys: BufferKeys
