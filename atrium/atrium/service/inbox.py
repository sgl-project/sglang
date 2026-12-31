# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The order in which the service's loop handles the messages it has received (``--pick-lane-first``).

The directory has one thread. A prefill rank's pick lane (a picked ADMIT, its stages' read reports and closes: LANE)
waits for whatever the thread does before it, and a decode move's member DONEs come in bursts
of tens of milliseconds each. With ``first``, a received pick-lane message is handled before every received message of
another kind, unless its sender has an earlier message still waiting: each sender's messages keep their order, only
the interleaving of different senders changes, as the transport's fair queueing already changes it. Without ``first``,
arrival order. The ordering costs a deque append and pop per message and waits for nothing."""
from collections import Counter, deque

from atrium.service import protocol as P

#: the messages of a prefill rank's pick lane (a picked ADMIT, its stages' read reports and closes, its clock)
LANE = (P.ADMIT, P.LANDED, P.CTX_FREE, P.CLOCK)


class Inbox:
    """The received messages not handled yet: ``put`` in arrival order, ``take`` the next one to handle."""

    def __init__(self, first: bool):
        self.first = first
        self.lane: deque = deque()
        self.rest: deque = deque()
        self.held: Counter = Counter()  # (with first: senders with a message in rest)

    def __len__(self) -> int:
        return len(self.lane) + len(self.rest)

    def put(self, sender, kind, item) -> None:
        if self.first and kind in LANE and sender not in self.held:
            self.lane.append(item)
            return
        self.rest.append((sender, item))
        if self.first:
            self.held[sender] += 1

    def take(self):
        if self.lane:
            return self.lane.popleft()
        sender, item = self.rest.popleft()
        if self.first:
            self.held[sender] -= 1
            if not self.held[sender]:
                del self.held[sender]
        return item
