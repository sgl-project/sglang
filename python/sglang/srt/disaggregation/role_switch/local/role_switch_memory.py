"""One physical request-state budget for the retained PCP/DP KV pool.

The public running limit is instance-wide, as in native DP. Budget and allocate
the shared pool from D's per-worker limit, not P's replicated scheduling width.
P can retain only that many requests per cohort; unstarted requests stay queued.
This changes neither live parallel state nor KV addressing, and never resizes a
pool at a flip. Native memory profiling and all token constraints still apply.
"""

from copy import copy

from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    runtime_capabilities,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    dsv4_role_switch_enabled,
)


def budget_view(kvc):
    if not dsv4_role_switch_enabled():
        return kvc
    width = runtime_capabilities().decode.attn_dp_size
    if kvc.attn_dp_size == width:
        return kvc
    # Only memory planning receives this view. Never publish it as the runner's
    # configurator: its attention/backend factories must see the live P layout.
    view = copy(kvc)
    view.attn_dp_size = width
    return view


def create_configurator(original, kvc):
    return original(budget_view(kvc))


def resolve_requests(original, kvc, token_capacity):
    return original(budget_view(kvc), token_capacity)
