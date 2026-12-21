"""Iteration-local ownership of physical inputs to attention and other readers."""

from __future__ import annotations

from sglang.kernels.ops.kvcache.physical_ids import (
    AddressSource,
    PreparedRead,
    ReadBinding,
)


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


def bind_forward_addresses(
    *,
    reader,
    key,
    source,
    binding: ReadBinding | None,
    table,
    requests,
    ends,
    window,
    starts,
    previous,
    seeds,
    status,
    writes,
    destinations,
) -> PreparedRead:
    """Fill caller-owned write destinations and validate this forward's read."""
    from sglang.kernels.ops.kvcache.checked_read import (
        bind_physical_stores,
        prepare_physical_read,
    )

    if binding is None:
        raise ValueError(f"No stable attention input for physical space {key}")
    if (
        window
        and source.mapping is not None
        and source.map_unit == 1
        and writes.numel()
        and binding.stores is None
    ):
        raise ValueError("Missing physical window write slice")
    if reader is not None:
        space = reader.space(key)
        if space is None:
            raise ValueError(f"Missing iteration address space {key}")
        if source.map_unit == 1:
            source = address_source(space, source, reader.page_size)
    # A view borrows this forward's storage. A refill or lane reorder
    # always validates again, even when the storage address did not change.
    bind_physical_stores(
        source=source,
        table=table,
        requests=requests,
        ends=ends,
        window=window,
        starts=starts,
        previous=previous,
        seeds=seeds,
        writes=writes,
        actual=binding.stores,
        destinations=destinations,
        projection=binding.rows if binding.draft is not None else None,
        pending=status,
    )
    return prepare_physical_read(
        source=source,
        binding=binding,
        status=status,
        require_pending=True,
        table=table,
        requests=requests,
        ends=ends,
        window=window,
    )
