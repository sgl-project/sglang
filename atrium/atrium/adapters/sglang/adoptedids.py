# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Destination IDs for a load with adopted pages; ordinary loads retain BatchCopies.take.

Adopted pages need no native payload row, so their positions in a mixed ID run are undefined. The receipt owns
their authoritative host IDs. Never fill those positions from the CPU: a cancelled older batch may still have a
device copy into the reused ring, and only device writes on the ring's stream are ordered after that old copy.
An entirely adopted load uses the receipt's dense host IDs directly and submits no device operation.
"""

import numpy as np

from .pageids import HostPages, RingFull


def uncovered(receipt, dev, n):
    """Disjoint payload offsets in the receipt's selected load interval, in increasing logical order."""
    cursor, spans = 0, []
    for a, _, count in receipt.accepted:
        lo, hi = max(0, a - dev), min(n, a + count - dev)
        if hi <= lo:
            continue
        if cursor < lo:
            spans.append((cursor, lo))
        cursor = hi
    if cursor < n:
        spans.append((cursor, n))
    return spans


def take(copies, slots, ps, dev, receipt, torch=None):
    """Selected only for nonempty adoption covering this load; no startup or no-adoption dispatch here.

    ``torch`` is supplied by the selected engine integration at startup, never imported on a posting worker.
    Native source filtering must exclude every adopted position. A checksum retains only payload slices, as its
    ordinary planned-read path does. Ring exhaustion uses the same per-load pinned fallback as BatchCopies.
    """
    n = len(slots) // ps
    spans = uncovered(receipt, dev, n)
    if not spans:
        offset = sum(min(max(dev - a, 0), count) for a, _, count in receipt.accepted)
        return HostPages(receipt.pages, receipt, offset, offset + n)
    if receipt.read_into:  # (a lead claim's pages are read into: every position's id from the slots, as FULL's)
        return copies.take(slots, ps)
    cpu = isinstance(slots, np.ndarray) or not slots.is_cuda
    a = None
    if copies.ring is not None and (cpu or copies.ring.t is not None):
        try:
            a = copies.ring.take(copies, n)
        except RingFull:
            copies.full += 1
    if cpu:
        arr, keep = (np.empty(n, np.int64), None) if a is None else (copies.ring.arr, None)
        a = 0 if a is None else a
        source = slots if isinstance(slots, np.ndarray) else slots.numpy()
        for lo, hi in spans:
            arr[a + lo:a + hi] = source[lo * ps:hi * ps:ps] // ps
        return HostPages(arr, keep, a, a + n)
    stream = torch.cuda.current_stream()
    if a is None:
        host = torch.empty((n,), dtype=torch.int64, pin_memory=True)
        arr, keep, a = host.numpy(), host, 0
        copies.allocs += 1
    else:
        ring = copies.ring
        if ring.stream is not None and stream != ring.stream:
            stream.wait_stream(ring.stream)
        ring.stream = stream
        host, arr, keep = ring.t, ring.arr, None
    for lo, hi in spans:
        host[a + lo:a + hi].copy_(slots[lo * ps:hi * ps:ps] // ps, non_blocking=True)
    if copies.stream is None:
        copies.stream = stream
    elif stream != copies.stream:
        event = torch.cuda.Event()
        event.record(stream)
        copies.stream.wait_event(event)
    return HostPages(arr, keep, a, a + n)
