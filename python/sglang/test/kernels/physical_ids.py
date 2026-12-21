"""Scalar oracle for checked reads, deliberately independent of device layout code."""

from __future__ import annotations

from sglang.kernels.ops.kvcache.physical_ids import COMPLETE, AddressError


def resolve_slot(source, raw):
    b = source.bounds
    if source.mapping is None:
        return raw if b.contains(raw) else None
    index, offset = divmod(raw, source.map_unit)
    if not (b.first if source.map_unit == 1 else 1) <= index < source.map_length:
        return None
    entry = int(source.mapping[index])
    if entry <= 0:
        return None
    slot = entry * source.map_unit + offset
    return slot if b.contains(slot) else None


def check_reference(source, rows, table, request, lane, start, end):
    """First failure of an ordinary read, including padded batch lanes."""
    if request == 0:
        return COMPLETE
    if not 0 < request < table.size(0):
        return AddressError.REQUEST
    width = table.size(1)
    if not 0 <= start <= end <= width:
        return AddressError.SHAPE
    if not 0 <= lane < rows.lanes:
        return COMPLETE if start == end else AddressError.SHAPE

    origin = 0 if rows.origin is None else int(rows.origin[lane])
    unit = rows.page_size
    if not 0 <= origin <= width or origin % unit:
        return AddressError.SHAPE
    if start == end:
        return COMPLETE
    if rows.indptr is None:
        stored = rows.ids[lane]
    else:
        a, b = map(int, rows.indptr[lane : lane + 2])
        if not 0 <= a <= b <= rows.ids.numel():
            return AddressError.SHAPE
        stored = rows.ids[a:b]
    for p in range(start, end):
        raw = int(table[request, p])
        expected = resolve_slot(source, raw)
        if expected is None:
            return (p << 8) | AddressError.UNBOUND
        j, off = divmod(p - origin, unit)
        if not 0 <= j < len(stored):
            return (p << 8) | AddressError.COVERAGE
        if int(stored[j]) * unit + off != expected:
            return (p << 8) | AddressError.PROJECTION
    return COMPLETE
