# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepared chain controls: the pool thread publishes bounded pieces, the scheduler applies them."""

from collections import deque

from atrium.service import protocol as P

from .tierruns import segments


class ChainInputs(deque):
    """One publication per operation, prepared on the pool thread.

    Each publication is a complete object before deque.append exposes it; the scheduler never waits for the pool
    thread. Large slot vectors are split before publication.
    """

    def __init__(self, pages):
        super().__init__()
        self.pages = pages

    def append(self, item):
        kind, val = item
        put = super().append
        if kind == "publish":
            for row in val:
                slots = P.unpack(row["slots"])
                value = tuple(row["value"])  # (every tier page shares one value order)
                for a in range(0, len(slots), self.pages):
                    put(("published", (segments(slots[a:a + self.pages]), value)))
        elif kind == "drops":
            for a in range(0, len(val), self.pages):
                slots = val[a:a + self.pages]
                put(("dropped", (slots, segments(slots))))
        else:
            put(item)

    def extend(self, items):
        for item in items:
            self.append(item)
