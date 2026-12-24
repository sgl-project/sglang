"""PD role switch: an engine that keeps what it needs for the other role.

On with SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE=1 and --enable-pd-role-switch; without both nothing in this file runs.
Both roles run one shape and the switch is role_switch.py's. What this adds: a decode engine builds its prefix tree,
and with it the linker to an external pool, for when it is a prefill engine, and keeps it out of use meanwhile
(``tree_follows_role``); and speculative decoding is no reason to refuse the switch (``enabled``).
"""

from __future__ import annotations

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg


def enabled() -> bool:
    """Whether an engine that changes role keeps what it needs for the other role: a decode engine builds its
    prefix tree and the linker to the shared pool, and speculative decoding is not a reason to refuse the
    switch."""
    # The switch first: without it no configuration is read here.
    return envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.get() and bool(
        get_disagg().enable_pd_role_switch
    )


def tree_follows_role(scheduler) -> None:
    """After the role changed: the prefix tree this engine keeps for its prefill stints is in use as a prefill
    engine and out of use as a decode engine (UnifiedRadixCache.follow_role)."""
    if not enabled():
        return
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    if isinstance(scheduler.tree_cache, UnifiedRadixCache):
        scheduler.tree_cache.follow_role()
