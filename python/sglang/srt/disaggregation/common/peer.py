"""Protocol-side record of one PD decode registration, held by prefill.

The protocol keys its per-peer state (rooms, blacklist, layout rejections) by
Peer and plans transfers from its PeerLayout; the Transport sees only `remote`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec

from sglang.srt.disaggregation.transport.base import RemoteBuffers


class PeerLayout(msgspec.Struct, frozen=True):
    """What a decode reports for the protocol to plan transfers: topology and
    buffer geometry, never addresses. Lists are parallel to the decode's
    buffers of each kind; state lists are parallel to its state_types."""

    tp_rank: int
    attn_tp_size: int
    kv_item_len: int
    state_item_lens: List[List[int]]
    state_dim_per_tensor: List[List[int]]
    kv_layer_ids: List[int]
    state_layer_ids: List[List[int]]
    dcp_size: int = 1
    dcp_rank: int = 0
    draft_rows_dcp_collapsed: bool = False
    kv_item_lens: List[int] = []
    aux_item_lens: Optional[List[int]] = None
    # Zero when the decode has no staging ring.
    staging_total_size: int = 0
    # Staging slots stay [all K, all V] after draft buffers alter the KV order;
    # older peers leave this empty and callers fall back to kv_layer_ids.
    staging_slot_layer_ids: List[int] = []
    # The receiver's registered draft-entry count. None when the peer predates
    # the field; a PP>1 sender stage without a draft runner cannot derive the
    # host-backed/device-only boundary from its own registration.
    num_draft_entries: Optional[int] = None
    # Decode with a radix cache reuses draft KV beyond the sliding window;
    # a decode that does not say otherwise gets every draft page.
    needs_full_draft_kv: bool = True
    # Unified memory: the model layer ids the receiver's KV entry, then each
    # state entry holds ([] for one that is not a sub-pool's). Empty when the
    # peer predates the field.
    entry_layer_ids: List[List[int]] = []


class Peer(msgspec.Struct, frozen=True, eq=False, weakref=True):
    """One decode registration as prefill holds it; compared by identity.

    A re-registration builds a new Peer, so state keyed by Peer never mixes two
    registrations of the same decode. A backend subclasses it to add what its
    send paths read from the registration. Weak-referenceable, so per-Peer
    failure state leaves with the last room still bound to a replaced Peer.
    """

    # The decode rank's reply (host, port), from its REGISTER.
    addr: Tuple[str, int]
    # The import result; the only part passed to the Transport.
    remote: RemoteBuffers
    # Why the layout check rejected this registration; only a re-registration
    # lifts it.
    layout_rejection: Optional[str]
    layout: PeerLayout
    # Per-entry token widths when the decode's DCP layout needs a relayout.
    dcp_token_item_lens: Optional[List[int]]

    @property
    def requires_dcp_relayout(self) -> bool:
        return self.dcp_token_item_lens is not None
