# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse failed-prefix recovery on native VOID messages and the failed request's existing pick callback."""

RELEASE_VOID = 2  # (sglang.srt.disaggregation.utils: this stage's KV of the request is void)


class PrefixVoid(int):
    """RELEASE_VOID with the prefix reduced through ``stage`` on the existing forward consensus, for the request's
    ``attempt`` (its prefill_attempt_count, the same on every stage)."""
    def __new__(cls, prefix, rid=None, stage=-1, attempt=-1):
        value = super().__new__(cls, RELEASE_VOID)
        value.prefix, value.rid, value.stage, value.attempt = int(prefix), rid, int(stage), int(attempt)
        return value

    def __reduce__(self):
        if self.rid is None:
            return type(self), (self.prefix,)
        return receive_void, (self.prefix, self.rid, self.stage, self.attempt)


def _core(sched):
    from .prefill import agent

    a = agent()
    return a.core if a is not None and a.sched is sched and getattr(a.core, "chain_retry", False) else None


def _remember(core, rid, attempt, prefix):
    core.remember_prefix(rid, attempt, prefix)


def _held(core, req):
    """This stage's part of the kept prefix: its ordinary prefix, or none once SGLang gave the request's hit prefix
    back at prefill complete (``_release_hit_prefix``, ``kv.released_prefix_len``): no stage checkpoints a freed page,
    and the min over the stages keeps the same prefix on all of them."""
    return 0 if req is None or getattr(req.kv, "released_prefix_len", 0) else core.ordinary_prefix(req.rid)


def receive_void(prefix, rid, stage, attempt=-1):
    """Failure-only unpickle on the receiving scheduler: forward reduces; the final return preserves that result."""
    from .prefill import agent

    a = agent()
    if a.info.stage > stage:
        req = next((r for r in a.sched.disagg_prefill_transfer_queue if r.rid == rid), None)
        prefix, stage = min(prefix, _held(a.core, req)), a.info.stage
    if stage == a.info.nstages - 1:  # reduced over every stage; a partial reduction is never kept
        _remember(a.core, rid, attempt, prefix)
    return PrefixVoid(prefix, rid, stage, attempt)


def _voids(sched, rids):
    out = {}
    reqs = {req.rid: req for req in sched.disagg_prefill_transfer_queue} if rids else None
    for rid in rids:
        core = _core(sched)
        req = reqs[rid]
        out[rid] = PrefixVoid(_held(core, req), rid, core.stage.stage, req.prefill_attempt_count)  # kept once reduced
    return out


def selected_consensus(native):
    """The engine's own consensus, called as is: its statements and its result object (GB300's PPLinkerReport relay
    rides it unchanged). Only a pass that polled VOID (``disagg_void_rids``, the engine's own condition) turns this
    stage's plain RELEASE_VOID values into failure-prefix payloads; an earlier stage's void arrives as a PrefixVoid
    (``receive_void``) and stays, and ``failed`` already won over a void inside the engine."""
    def consensus(self):
        result = native(self)
        if self.disagg_void_rids:
            voids = [rid for rid, value in result.items() if type(value) is int and value == RELEASE_VOID]
            if voids:
                result.update(_voids(self, voids))
        return result

    consensus.__name__ = native.__name__
    return consensus


def install(sched, core):
    """Select once after scheduler creation; healthy consensus executes the engine's original statement path."""
    saved = sched._pp_pd_get_prefill_transferred_ids_void
    selected = selected_consensus(saved.__func__).__get__(sched)
    sched._pp_pd_get_prefill_transferred_ids_void = selected
    close = core.close

    def remove():
        if sched._pp_pd_get_prefill_transferred_ids_void is selected:
            sched._pp_pd_get_prefill_transferred_ids_void = saved
        close()

    core.close = remove


def _retry_pick(core, req, expected):
    """Only a requeued request changes its existing schedule-time callback; healthy requests are untouched."""
    stats = req.time_stats
    own = "set_forward_entry_time" in vars(stats)
    native = stats.set_forward_entry_time

    def picked(*args, **kwargs):
        if own:
            stats.set_forward_entry_time = native
        else:
            del stats.set_forward_entry_time
        core.retry_picked(req.rid, req.prefix_len, expected)
        return native(*args, **kwargs)

    stats.set_forward_entry_time = picked


def around_requeue(orig, sched, req, *args, **kwargs):
    """The native failure-only callback checkpoints valid pages before its bad suffix is freed. Under PP only the
    prefix reduced over every stage for this attempt is kept, which only the release ring requeues with (it skips a
    parked request). A parked request is requeued on PP0's poll, which carries none: it keeps nothing past the native
    protected prefix on every stage, whatever a wave still in flight left on some of them."""
    core = _core(sched)
    if core is None:
        return orig(sched, req, *args, **kwargs)
    if core.stage.nstages == 1:
        prefix = core.ordinary_prefix(req.rid)
    else:
        prefix = 0 if req.pending_bootstrap else core.agreed_prefix(req.rid, req.prefill_attempt_count)
    if prefix > req.kv.cache_protected_len:
        sched.tree_cache.checkpoint(req, up_to=prefix)
    arrival, entered = req.arrival_processed_tokens, req.time_stats.wait_queue_entry_time
    try:
        result = orig(sched, req, *args, **kwargs)
    finally:
        req.arrival_processed_tokens = arrival
        req.time_stats.wait_queue_entry_time = entered
        queue = sched.waiting_queue
        items = [r for r in queue if r is not req]
        if len(items) != len(queue):
            at = next((i for i, r in enumerate(items) if r.arrival_processed_tokens > arrival), len(items))
            items.insert(at, req)
            queue.replace(items)  # (the engine's own reorder of its waiting queue, as after calc_priority)
    _retry_pick(core, req, prefix)
    return result


CONSENSUS = "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_pd_get_prefill_transferred_ids_void"
REQUEUE = "sglang.srt.disaggregation.prefill.SchedulerDisaggregationPrefillMixin._requeue_voided"
SIGNATURES = {CONSENSUS: ("self",), REQUEUE: ("self", "req", "src")}


def register(registry, hook_type):
    registry.register(REQUEUE, around_requeue, hook_type.AROUND)
