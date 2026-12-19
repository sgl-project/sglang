"""Iteration-local ownership of physical inputs to attention and other readers."""

from __future__ import annotations

from sglang.kernels.ops.kvcache.physical_ids import (
    AddressSource,
    DraftProjection,
    PhysicalRows,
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


def prepare_draft_table(src, buffers, lengths, limit, *, page_size, status):
    """Use the unused last draft step as the common input for a clipped draft.

    Top-k one reserves N rows but runs N-1 model forwards. Capture and eager
    use the same layout and launch the producer on every refill. No extra
    prefix allocation. The last column needed by attention is the last
    executed step's own write.
    """
    from sglang.kernels.ops.kvcache.checked_read import prepare_physical_read

    n = lengths.numel()
    width = src.ids.size(1)
    steps = buffers.size(0) - 1
    if (
        steps < 1
        or width < steps
        or status.size(0) < n
        or not buffers.is_contiguous()
        or buffers.ndim != 2
        or buffers.size(1) < n * width
        or src.entry_page_size != 1
        or src.v2p is not None
        or src.row_ids.numel() < n
    ):
        raise ValueError("Draft projection needs complete physical token rows")
    rows = PhysicalRows(buffers[-1, : n * width].view(n, width))
    source = AddressSource.for_static(limit, page_size)
    # Capture borrows this address. Every out-of-graph refill must write
    # the same buffer, including after an eager call or bucket switch.
    return prepare_physical_read(
        source=source,
        binding=ReadBinding(rows),
        status=status[:n],
        table=src.ids,
        requests=src.row_ids[:n],
        ends=lengths + steps,
        build=True,
    )


def bind_draft_projections(backends, producer: PreparedRead, *, sink: int, recent: int):
    """Bind every clipped step to this refill's producer and its own handoff."""
    for step, backend in enumerate(backends):
        backend.draft_projection = DraftProjection(producer, sink, recent, step)
