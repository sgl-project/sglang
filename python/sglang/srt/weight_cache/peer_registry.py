# SPDX-License-Identifier: Apache-2.0
"""Read-only registry assembled from the seed schedulers' startup messages."""

from __future__ import annotations

import msgspec


class PeerRegistry(msgspec.Struct, frozen=True):
    group_tag: str
    version: str
    shards: dict[str, bytes]

    @classmethod
    def from_shards(cls, shards, *, tp_size: int) -> PeerRegistry:
        # Only the leader commits, and only after all ranks have staged.
        markers = [marker for marker, _ in shards if marker is not None]
        if len(markers) != 1:
            raise ValueError("Expected exactly one peer snapshot commit")
        group_tag, version = markers[0]
        manifests = {
            m.spec_digest: msgspec.msgpack.encode(m)
            for _, m in shards
            if m.version == version
        }
        if len(shards) != tp_size or len(manifests) != tp_size:
            raise ValueError("Incomplete or inconsistent peer snapshot")
        return cls(group_tag, version, manifests)

    def lookup(self, *, tag: str, version: str | None) -> bytes:
        if version is None:
            return msgspec.msgpack.encode(
                self.version if tag == self.group_tag else None
            )
        if version != self.version:
            raise ValueError("Seed snapshot version changed")
        return self.shards.get(tag, msgspec.msgpack.encode(None))
