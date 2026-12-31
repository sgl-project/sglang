# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source and coverage snapshot for selected native tier plans, before any local ownership claim.

The decoder supplies the stage's directory location. Own-tier rows describe coverage, never a transfer or a
checksum destination read. The caller validates its claim at submit; preparation neither claims pages nor infers
late-local failure from an early follower PLAN. Ordinary startup and plan preparation do not use this module.
"""
from dataclasses import dataclass

import numpy as np

from .linker import sub_source
from .tierstate import TierSource


@dataclass(frozen=True)
class PlanSources:
    plan: object  # original typed PLAN, including its attempt receipt even for q=0
    owned: np.ndarray  # immutable int64 [count, begin, end, ...], absolute logical page intervals
    sources: tuple  # immutable selection of the decoder's published ordinary and stage-selected peer rows
    ordinary_prefix: int  # absolute contiguous ordinary boundary, computed once for this selected interval
    ordinary_ranges: tuple  # compact ordinary intervals for a later pick whose cached device prefix is not known yet


def prepare(plan, own_location, *, begin=0, end=None):
    """Snapshot full-page sources in [begin, min(end, q)); retain types and native descriptors when clipping.

    Source rows are the decoder's ordered, disjoint published ranges. Their objects and page buffers retain the
    existing PLAN immutability/lifetime contract; this helper does not copy payload IDs or reserve checks. Own
    coverage can be prepared before the follower claims it, and is not itself evidence of a successful claim.
    """
    limit = plan.resume_pages if end is None else min(end, plan.resume_pages)
    sources, intervals, ordinary_ranges, prefix, ordinary = [], [], [], begin, True
    for src in plan.sources:
        lo, hi = max(begin, src.a), min(limit, src.b)
        if lo >= hi:
            continue
        tier = isinstance(src, TierSource)
        if not tier:
            if ordinary_ranges and ordinary_ranges[-1][1] == lo:
                ordinary_ranges[-1] = (ordinary_ranges[-1][0], hi)
            else:
                ordinary_ranges.append((lo, hi))
        if ordinary:
            if tier or lo != prefix:
                ordinary = False
            else:
                prefix = hi
        if tier and src.loc == own_location:
            if intervals and intervals[-1] == lo:
                intervals[-1] = hi
            else:
                intervals.extend((lo, hi))
        else:
            sources.append(src if (lo, hi) == (src.a, src.b) else sub_source(src, lo, hi))
    owned = np.asarray([len(intervals) // 2, *intervals], np.int64)
    owned.setflags(write=False)
    return PlanSources(plan, owned, tuple(sources), prefix, tuple(ordinary_ranges))
