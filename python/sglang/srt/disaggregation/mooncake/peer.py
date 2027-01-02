"""What a Mooncake prefill holds about each decode registration."""

from __future__ import annotations

from typing import Mapping

from sglang.srt.disaggregation.common.peer import Peer
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys
from sglang.srt.disaggregation.mooncake.transport import MooncakeRemoteBuffers
from sglang.srt.mem_cache.kv.layout.stage_spans import StageEntrySpans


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
    # Where this pipeline stage's entries go inside the peer's, which hold
    # every layer: by entry, 0 the KV entry and i + 1 state entry i. Empty
    # when every entry matches the peer's whole.
    stage_spans: Mapping[int, StageEntrySpans] = {}
