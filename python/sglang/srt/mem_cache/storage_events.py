# SPDX-License-Identifier: Apache-2.0
"""Publish a backend page only while every required attention shard owns it."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from typing import Optional

import msgspec

from sglang.srt.disaggregation.kv_events import BlockRemoved, BlockStored

logger = logging.getLogger(__name__)


def page_rows(
    events: list, *, digests: bool = True
) -> list[Optional[tuple[int, bool, int]]]:
    """A shard's events as the (block hash, stored, identity digest) rows it
    sends the publisher; None marks an event the reducer cannot use. Without
    digests every digest is 0, for a reducer with one shard."""
    rows = []
    for event in events:
        if isinstance(event, BlockStored) and len(event.block_hashes) == 1:
            digest = 0
            if digests:
                encoded = msgspec.msgpack.encode(event)
                hashed = hashlib.blake2b(encoded, digest_size=8).digest()
                digest = int.from_bytes(hashed, "little")
            rows.append((event.block_hashes[0], True, digest))
        elif isinstance(event, BlockRemoved):
            rows.extend((block_hash, False, 0) for block_hash in event.block_hashes)
        else:
            rows.append(None)
    return rows


class StorageEventReducer:
    """Join per-shard backend residency into one page-level event stream.

    A page is stored once every shard in ``range(shard_count)`` holds it and
    removed as soon as any shard drops it. The other shards report
    page_rows(), with digests only when there is more than one shard; the
    publisher passes its own shard's events, single-page
    BlockStored/BlockRemoved as HiCacheStorage.take_kv_events describes, whose
    identities are published. The stores of one update are ordered parent
    before child.

    Fails closed: an event it cannot use is dropped, and a page whose shards
    disagree on its identity digest is withheld (and removed if it was
    published) until every shard has dropped it. Each cause is logged once,
    not raised, since this runs on the scheduler thread; only cyclic prefix
    metadata, which no tree can produce, raises.
    """

    def __init__(self, shard_count: int):
        self.shard_count = shard_count
        self._resident = {}
        # The publisher's own identity of each page; shards compare digests.
        self._metadata = {}
        self._digests = {}
        self._published = set()
        self._conflicted = set()
        self._warned = set()

    def _warn(self, cause: str) -> None:
        if cause not in self._warned:
            self._warned.add(cause)
            logger.warning("%s; withholding the affected pages (logged once).", cause)

    def update(
        self, rows_by_shard: dict[int, list], *, local_shard: int, local_events: list
    ) -> list:
        rows_by_shard = {
            **rows_by_shard,
            local_shard: page_rows(local_events, digests=self.shard_count > 1),
        }
        # Fixed by the topology, so this is a bug, not a runtime condition.
        if set(rows_by_shard) != set(range(self.shard_count)):
            raise ValueError("Storage inventory does not cover every attention shard")
        local_stores = {
            event.block_hashes[0]: event
            for event in local_events
            if isinstance(event, BlockStored) and len(event.block_hashes) == 1
        }
        # Arrival order; the walk below puts the stores parent first.
        touched = {}
        for shard, rows in rows_by_shard.items():
            for row in rows:
                if row is None:
                    self._warn("Unsupported storage inventory event")
                    continue
                block_hash, is_stored, digest = row
                resident = self._resident.get(block_hash)
                if resident is None:
                    if not is_stored:
                        # Held by no shard, so never published.
                        continue
                    resident = self._resident[block_hash] = set()
                touched[block_hash] = resident
                if not is_stored:
                    resident.discard(shard)
                    continue
                if self._digests.setdefault(block_hash, digest) != digest:
                    self._warn("Attention shards disagree on page metadata")
                    self._conflicted.add(block_hash)
                if shard == local_shard:
                    self._metadata.setdefault(block_hash, local_stores[block_hash])
                resident.add(shard)
        result = []
        for block_hash, resident in touched.items():
            ready = (
                len(resident) == self.shard_count and block_hash not in self._conflicted
            )
            if ready and block_hash not in self._published:
                metadata = self._metadata[block_hash]
                # The framework recorder coalesces adjacent stores in place.
                # Never let that mutate the per-page inventory identity.
                result.append(
                    msgspec.structs.replace(
                        metadata,
                        block_hashes=list(metadata.block_hashes),
                        token_ids=list(metadata.token_ids),
                    )
                )
                self._published.add(block_hash)
            elif not ready and block_hash in self._published:
                metadata = self._metadata[block_hash]
                result.append(
                    BlockRemoved(
                        block_hashes=[block_hash],
                        medium=metadata.medium,
                        ownership=metadata.ownership,
                    )
                )
                self._published.remove(block_hash)
            if not resident:
                del self._resident[block_hash]
                self._metadata.pop(block_hash, None)
                self._digests.pop(block_hash, None)
                self._conflicted.discard(block_hash)
        # Completions arrive out of order. Walk depth first, parent before child,
        # so each chain stays contiguous and the recorder coalesces it.
        # An orphan still publishes; Dynamo indexes kvcr pages by (parent, page) edge.
        stores = {
            event.block_hashes[0]: event
            for event in result
            if isinstance(event, BlockStored)
        }
        children = defaultdict(list)
        roots = []
        for block_hash, event in stores.items():
            if event.parent_block_hash in stores:
                children[event.parent_block_hash].append(block_hash)
            else:
                roots.append(block_hash)
        ordered = [event for event in result if isinstance(event, BlockRemoved)]
        visited = 0
        pending = roots[::-1]
        while pending:
            block_hash = pending.pop()
            ordered.append(stores[block_hash])
            visited += 1
            pending.extend(reversed(children[block_hash]))
        if visited != len(stores):
            raise ValueError("Cyclic storage inventory prefix metadata")
        return ordered
