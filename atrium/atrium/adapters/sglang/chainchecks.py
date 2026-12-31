# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native chain checks: independent ordinary-prefix and tier-source verdict segments."""
import dataclasses

import numpy as np

from atrium.service import protocol as P

from .nativechecks import NativeChecks, _UNCHECKED
from .notify import NotifyGroup
from .tierstate import TierNotifyGroup, TierSource


class ChainChecks(NativeChecks):
    def __init__(self, mover, slots, words, *, holds=None):
        # The two existing partitions separate producers. Each producer can reserve both verdict banks.
        super().__init__(mover, 2 * slots, words, holds=holds)

    def source(self, src):
        out = super().source(src)
        if isinstance(src, TierSource) and not src.epochs:
            out.native_payload, out.native_check = _UNCHECKED, _UNCHECKED.ctypes.data
        return out

    def gen_words(self, src):
        out = super().gen_words(src)
        if isinstance(src, TierSource):  # (SID words: bit 1 has a moved word's failure line name its SID, _notify.c)
            for _, pairs in out:
                pairs[0::2] |= np.uint64(2)
        return out


def member_source(src, stage):
    """Bind only the granted stage's pages and original label before preparing its native source payload."""
    if getattr(src, "tier_members", None) is None:
        return src
    member = src.tier_members[stage]
    return dataclasses.replace(src, peer=member["name"], src_pages=P.unpack(member["pages"]),
                               epochs={member["name"]: member["epoch"]})


class NativeChainGroup(TierNotifyGroup):
    """Two verdict banks without local-copy words or records in a peer-only batch."""
    __slots__ = ("requests", "chain_slots")

    def __init__(self, *args, nreq=0, **kwargs):
        self.requests = nreq
        super().__init__(*args, nreq=2 * nreq, **kwargs)

    def req_failed(self, k):
        return super().req_failed(k) or NotifyGroup.req_failed(self, k + self.requests)

    def req_why(self, k):
        return NotifyGroup.req_why(self, k) or NotifyGroup.req_why(self, k + self.requests)

    ordinary_failed = NotifyGroup.req_failed
