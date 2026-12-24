"""DEPRECATED: source mapping now uses the native PD kv_args /
req_to_token_pool directly (no separate resolver abstraction). This module is
kept as the seam for the layer-wise (A-mode) pipeline; do not extend.

Original doc below.

KV-pool source resolver: descriptor -> native source for the backend.

Replaces the synthetic bytes used in tests with the real KV pool view a
conversion backend consumes. The backend receives, per frame:

- c_KV / idx_k: the pool's layer buffer plus the page ids covering the
  frame's token range (paged kernels read it directly);
- state components (idx_tail, kda_conv, kda_state): deferred to the
  state-pool adapter; raises StateResolutionDeferred until it lands.

The pool view abstracts the sglang ``token_to_kv_pool`` so the resolver is
testable with synthetic tensors and plugs into a real scheduler by passing
the pool object. Page geometry comes from the PD contract (P page_size=64,
index_page_size = page_size // index_kpool).
"""

from __future__ import annotations




class _PagedSource:
    """The source handed to a paged conversion backend."""

    __slots__ = ("buffer", "page_ids", "page_size", "page_item_len", "payload_bytes")

    def __init__(self, buffer, page_ids, page_size, page_item_len, payload_bytes):
        self.buffer = buffer
        self.page_ids = page_ids
        self.page_size = page_size
        self.page_item_len = page_item_len
        self.payload_bytes = payload_bytes

    @property
    def bytes(self):
        return self.payload_bytes

    @property
    def page_granularity(self):
        return self.page_size


class StateSliceSource:
    """One TP-resliced mamba state entry for a (prefill rank, decode rank).

    ``blocks`` are ``(source byte offset, destination byte offset, nbytes)``
    inside one request's state slot; the destination offsets index the wire
    payload. The arithmetic that produced them is the colleague's
    ``compute_mamba_state_slice_byte_blocks`` (q|k|v sub-block aware), not a
    copy of it.
    """

    __slots__ = ("tensor", "slot", "blocks", "payload_bytes")

    def __init__(self, tensor, slot: int, blocks, payload_bytes: int):
        self.tensor = tensor
        self.slot = slot
        self.blocks = tuple(blocks)
        self.payload_bytes = payload_bytes

    @property
    def bytes(self):
        return self.payload_bytes


class TailSliceSource:
    """The DSA indexer tail: two banks (key, score), ring slots in slot order.

    ``slots`` are the ring row indices themselves (0..len-1), so the wire
    payload is ``bank0 rows, bank1 rows`` with row i being slot i. The D side
    copies each row byte-for-byte into that slot; ordering by token time
    (oldest first) would misplace every row when the ring wrapped.
    """

    __slots__ = ("tensors", "req_pool_idx", "slots", "valid_slots", "payload_bytes")

    def __init__(self, tensors, req_pool_idx: int, slots, payload_bytes: int,
                 valid_slots=None):
        self.tensors = tuple(tensors)
        self.req_pool_idx = int(req_pool_idx)
        self.slots = tuple(int(s) for s in slots)
        self.valid_slots = tuple(sorted(
            self.slots if valid_slots is None else (int(s) for s in valid_slots)))
        self.payload_bytes = int(payload_bytes)

    @property
    def bytes(self):
        return self.payload_bytes
