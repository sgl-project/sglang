# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tier hit stays in the pool: at prefill end the pages the pick adopted from the stage's own tier are parked again
(the ``HIT_RELEASE`` hook, AROUND, on a native chain-tier stage whose READY said ``gen_land_tier``: rank.tier_repark).

SGLang's ``_release_hit_prefix`` frees [0, released) of the request's row; this hook takes the adopted rows out of
that free (``free_kv_row``, for this one call), then ``NativeTierCore.repark`` parks those pages again under their SIDs
(``PTierChain.repark``: metadata only, no copy) and reports them (TIER_REPARKED). The decode rank lands that prefix
from them as from any tier copy; the hand-off sends nothing of it. Without an adoption the hook calls SGLang alone."""

from .readcheck import HIT_RELEASE, HIT_RELEASE_SIG


def _minus(ranges, rows):
    """Ascending disjoint ``ranges`` without ascending disjoint ``rows`` (token positions)."""
    out = []
    for a, b in ranges:
        for x, y in rows:
            if y <= a or x >= b:
                continue
            if x > a:
                out.append((a, x))
            a = max(a, y)
        if a < b:
            out.append((a, b))
    return out


def around_hit_release(agent):
    """The repark hook of the stage whose agent ``agent()`` returns."""

    def hook(orig, sched, req, *args, **kwargs):
        a = agent()
        receipt = a.core.adopted.get(req.rid) if a is not None and a.landable and a.sched is sched else None
        if receipt is None:
            return orig(sched, req, *args, **kwargs)
        cache, ps = sched.tree_cache, a.page_size
        rows = [(x * ps, (x + k) * ps) for x, _, k in receipt.accepted]
        free = type(cache).free_kv_row
        cache.free_kv_row = lambda kv, ranges: free(cache, kv, _minus(ranges, rows))
        try:
            n = orig(sched, req, *args, **kwargs)
        finally:
            del cache.free_kv_row
        a.core.repark(req.rid, n // ps)
        return n

    return hook


def register(HookRegistry, HookType, resolve, agent):
    """(prefill.register, chain tier on) Only where this SGLang has the release."""
    if resolve is None or resolve(HIT_RELEASE, HIT_RELEASE_SIG):
        HookRegistry.register(HIT_RELEASE, around_hit_release(agent), HookType.AROUND)
