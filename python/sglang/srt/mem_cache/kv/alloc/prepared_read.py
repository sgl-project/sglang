"""Iteration-local ownership of physical inputs to attention and other readers."""

from __future__ import annotations

from sglang.kernels.ops.kvcache.physical_ids import AddressSource


def address_source(space, source: AddressSource, page_size: int) -> AddressSource:
    """Select precisely one of identity, static token map and virtual page map."""
    if space.table is not None and space.read_v2p is None:
        raise ValueError("Deferred or sharded read needs its own projection")
    mapping = space.read_mapping()
    if mapping is not None:
        if source.mapping is not None:
            raise ValueError("Would apply two mappings to the same slot")
        return AddressSource.for_allocator_map(source.bounds, mapping, page_size)
    if source.mapping is None and space.write is not None:
        raise ValueError("A non-identity writer needs an explicit read mapping")
    # Retain the allocator's usable map length, including on a refill.
    return source
