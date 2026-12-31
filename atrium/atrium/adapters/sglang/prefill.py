# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill hooks for a PD prefill server, one agent per pipeline stage process.

Hook bodies only copy an array, read a dict or enqueue; the service and the mover are reached from the rank's pool
thread and the linker's load thread.

1. arrival (stage 0, ``process_input_requests`` BEFORE): the prompt ids -> ``rank.exec_admit`` (lookup + lease
   overlap the queue wait). Stages 1..n-1: take stage 0's verdicts out of the request list (``ppfwd``).
2. gate (``check_prefetch_progress`` AROUND): not while the plan is pending (bounded by the admit timeout).
   ``ATRIUM_SGL_GATE_WAIT_MS`` (default 0: off): a request first checked while its plan is still on its way is given
   up to that long, per pass, when the scheduler has nothing older to run (no request in chunks, at most
   ``ATRIUM_SGL_GATE_WAIT_QUEUE`` waiting); otherwise it is held for the pass as before.
3. match (``UnifiedCacheLinkerWrapper.match`` AROUND): the server keeps nothing (``skip_radix_cache_insert``) unless
   ``ATRIUM_SGL_P_RETAIN=1`` (then SGLang's own tree keeps its KV and the plan is read only past the tree's prefix);
   the external hit comes from the plan without hashing the tail (``ATRIUM_SGL_P_FAST_MATCH``, default on).
4. load / layer waits / finish: ``linker.LinkerCore``; LANDED per stage after the batch.
   With ``ATRIUM_SGL_P_STAGED_ADMIT=1`` (default 0) stage 0's ADMIT says "staged" and, when a new batch takes the
   request (``ScheduleBatch.prepare_for_extend`` BEFORE, registered only then), ``rank.exec_active`` sends its ACTIVE:
   the service tells what the queue's requests hold from what the batches' hold.
   With ``ATRIUM_SGL_P_GRANT_AT_PICK=1`` (default 0) and the service's lease_at_pick, the arrival sends a probe
   (answered ADVICE: nothing is held while the request waits), the gate waits for the ADVICE, the lookup reads it,
   and stage 0's load sends the request's ADMIT at its pick (a picked request with nothing to read: from the batch
   hook); every stage's load thread waits for its own PLAN before it posts the request's reads (``LinkerCore``).
5. prefill done (stage 0, ``process_batch_result_disagg_prefill`` AFTER): ``exec_prefill_end``; none for a request
   requeued there (``Req.is_retracted``), whose prefill runs again.
6. release (``RequestRetirer.release`` BEFORE): ``exec_release`` on every stage (stage 0: CTX_FREE; a plan the
   stage never read is reported, so its lease ends with the server's release); every stage drops its state. With
   ``ATRIUM_SGL_CHECKSUM`` the stage first queues the digest of the request's pages (``readcheck.py``).
7. ``ATRIUM_SGL_P_TIER=1`` (``ptier.py``): stage 0's tier decisions at the arrival hook's safe point, replayed there
   by stages 1..n-1; parked pages count in ``UnifiedRadixCache.evictable_size`` (``full_evictable_size`` for a pool
   with a window sub-pool) and go first in its ``evict`` / ``evict_for_alloc`` (AROUND), pages a pull writes or a
   load reads in ``session_held_tokens`` (AFTER): ``prefilltier.py``.

The linker is attached after ``Scheduler.__init__`` (``install``), as SGLang's own registry does for
``--enable-unified-cache-external-linker``: that flag is not needed and must stay off (it builds SGLang's linker).
The tree cache must be the unified radix cache with the radix cache enabled. What this module needs of SGLang (its
abort check, the hit marker, the linker's base class, the parallel context) comes from the connector
(``connector.prefill_engine``), the one module that imports SGLang.
"""

import array
import collections
import ctypes
import time

import numpy as np

from atrium.blocks.spec import Layout
from atrium.platform import fatal

from . import caps as C
from . import stalldump
from .linker import LinkerCore, StageInfo
from .membercontrol import member_signatures, register_members  # noqa: F401 (connector.py's, from here)
from .pagepool import full_band
from .ppfwd import PPRelay, read_ahead, without_verdicts
from .readcheck import HIT_RELEASE, HIT_RELEASE_SIG, ReadCheck, TorchDigests, around_hit_release
from .rankstate import request_ref
from .rankstats import LOAD_KEYS
from .schedpost import DeferredLogger
from .settings import ConnectorSettings, PrefillSettings, RankSettings

log = DeferredLogger("atrium.sglang.p")

_AGENT = None  # one scheduler per process
#: counters the stats line always carries (the rest appear once they are non-zero)
STAT_KEYS = ("lookups", "lookup_hits", "lookup_hit_pages", "loads", "load_pages", "load_batches",
             "load_batches_failed", "gate_checks", "gate_held", "gate_timeouts", "gate_waits", "gate_wait_us",
             "finish_wait_us", "arm_wait_us", "arm_waits", "wait_call_us", "wait_calls", "gpu_wait_us", "gpu_waits",
             "cpu_wait_us", "cpu_waits", "matches", "match_dev_pages", "lookup_covered", "load_voided",
             "load_replanned", "gpu_starve_us", "gpu_starves", "unblock_us", "native_batches", "native_refused",
             "start_us", "ids_allocs", "ids_ring_full") + LOAD_KEYS


def _notify_groups(nlayers: int, tier=False, chain=False, native_chain=False):
    """The batch group factory over the process's notify hub (made here: after the mover opened its NIXL agent,
    whose library the GIL-free poller binds)."""
    from .notify import hub

    h = hub()
    deadline = PrefillSettings.read("load_deadline_s")
    make, every = (lambda nreq=0: h.group(nlayers, deadline, nreq=nreq)), PrefillSettings.read("fail_group_every")
    if tier:
        from .chainboot import tier_groups

        make, background = tier_groups(h, nlayers, deadline, chain, native_chain)
    if every and not h.native:
        log.error("ATRIUM_SGL_P_FAIL_GROUP_EVERY=%d refused: it needs the native notify poller", every)
    elif every:
        make = FailEvery(make, every, h.lib)
    if tier:  # the tier's pull and fetch threads: the background slab once the scheduler owns h (notifywords)
        make.background = background
    return make, deadline, ("native" if h.native else f"python ({h.why})") + (f" fail_every={every}" if every else "")


class FailEvery:
    """``ATRIUM_SGL_P_FAIL_GROUP_EVERY`` (a test arm): every ``every``-th batch group fails once its reads have all
    ended (``_notify.c``: no flag of it is stored before), its pages right; the failure path runs as for a failed read.
    Without the switch the factory is the hub's own (nothing of this runs)."""

    def __init__(self, make_group, every: int, lib):
        self.make_group, self.every, self.lib, self.n, self.injected = make_group, every, lib, 0, 0

    def __call__(self, *nreq):
        g = self.make_group(*nreq)
        self.n += 1
        if self.n % self.every == 0:
            rc = self.lib.an_fail_group(ctypes.c_void_p(g.hub.control_base + 4 * g.w0),
                                        ctypes.c_uint32(g.seq))
            if rc == -4:
                g.cancel()
                raise RuntimeError("native failure injection publication ran out of memory")
            self.injected += 1
        return g


def _native_refused(rank, mover, owner_boot: bool, land: bool, own_groups: bool) -> str:
    """Why this stage's loads cannot all go to the native poster (``nativepost``), or ''."""
    from .notify import hub

    h = hub()
    if not land:
        return "it needs ATRIUM_SGL_P_LAND_THREAD=1 (no batch may be finished on the scheduler thread)"
    if not own_groups:
        return "the load batches' groups are not the notify hub's"
    if not h.native:
        return f"the notify poller is Python ({h.why})"
    if not h.post_ready:
        return f"the native poster is not ready ({h.post_why})"
    if not all(p.strict for p in mover.posters):
        return "an agent of the stage lacks NIXL's STRICT sync (the poster thread calls it beside the Python threads)"
    if (rank.epoch is not None or getattr(mover, "epoch", None) is not None) and not getattr(mover, "native_checks", None):
        return "export epochs need initialized native post-read checks"
    if owner_boot or getattr(mover, "owner_boot", False):
        return "owner boots are on (their reads are checked at each post in Python)"
    return ""


def _check_bounds(sched, chain: bool):
    """ReadChecks' boot bounds: a request key per request row (two with the chain tier: its own reads and its tier
    peer's), each reading at most a row's context pages."""
    rows, ctx = sched.req_to_token_pool.req_to_token.shape
    return rows * (2 if chain else 1), -(-int(ctx) // int(sched.page_size))


def _timing_event():
    import torch

    return torch.cuda.Event(enable_timing=True)


def window_groups(rank, mover):
    """(FA buffer keys, window buffer keys) of this process for a prefill rank whose pool has two layer groups, with
    ``ATRIUM_SGL_GROUPED_REGIONS`` on (the setting, not the declared capability: a head-sliced member declares
    neither arena_regions nor grouped_regions). The window keys are the pools of the hello's non-FA layout documents
    that this process's own buffers hold; None otherwise (one group, the base behaviour)."""
    cfg = getattr(rank, "cfg", None)
    if (cfg is None or cfg.role != "ctx" or len(cfg.layouts or {}) < 2
            or not ConnectorSettings.read("grouped_regions")):
        return None
    win = {pool.key for lg, doc in cfg.layouts.items() if int(lg) != 0
           for m in Layout.from_doc(doc).members for pool in m.pools}
    keys = frozenset(b.key for b in mover.bufs)
    return keys - win, keys & win


class _NoMover:
    """``ATRIUM_SGL_MOVER=0``: the rank turns every plan into a miss and the linker (no group factory) never reports
    a hit, so nothing is ever read."""

    bufs = ()

    def __init__(self, info: StageInfo):
        self.nlayers = info.n_layers
        self.layer_index = {layer: i for i, layer in enumerate(info.layers)}


class PrefillAgent:
    """``sgl``: what is needed of SGLang (``connector.prefill_engine``; default: imported there now)."""

    def __init__(self, sched, rank, mover, *, make_group=None, current_stream=None, admit_timeout_s=None, sgl=None,
                 owner_boot=False, groups=None, check_digests=None, tier=None):
        tier_enabled = tier is not None or getattr(rank, "tier_in", None) is not None
        chain = native_chain = False
        if tier_enabled:
            from .chainboot import select, tier_core

            chain, native_chain, sgl = select(rank, tier, sgl)
        if sgl is None:
            from .connector import prefill_engine

            sgl = prefill_engine()
        cache = sched.tree_cache
        if sched.enable_hierarchical_cache or cache.linker is not None or cache.disable:
            raise RuntimeError("atrium's prefill linker needs the unified radix cache enabled, without HiCache or "
                               "another external linker")
        stage, nstages = C.pipeline(sgl.parallel())
        kv = sched.token_to_kv_pool_allocator.get_kvcache()
        self.sched, self.rank, self.mover = sched, rank, mover
        self.page_size = int(sched.page_size)
        self.info = StageInfo(stage, nstages, int(kv.start_layer or 0), int(kv.layer_num), self.page_size)
        self.relay = PPRelay(stage, nstages)
        self.is_aborted, self.marker = sgl.is_aborted, sgl.ExternalCacheHitMarker
        deadline, notify, own_groups = 30.0, "given", make_group is None and mover is not None
        if groups is None and mover is not None:
            groups = window_groups(rank, mover)
        if mover is None:
            mover, make_group, notify = _NoMover(self.info), None, "off (no mover)"
        elif make_group is None:
            make_group, deadline, notify = _notify_groups(mover.nlayers, tier=tier_enabled, chain=chain,
                                                         native_chain=native_chain)
        if admit_timeout_s is None:
            admit_timeout_s = RankSettings.read("admit_timeout_s")
        # pipeline stages and the overlap scheduler run the forward on its own stream: reads wait for the forwards
        # already launched there
        fence = None
        if PrefillSettings.read("load_fence") and (nstages > 1 or sched.enable_overlap):
            fence = sched.tp_worker.model_runner.forward_stream
        timed = current_stream is None and PrefillSettings.read("wait_timing")
        gate_wait_s = PrefillSettings.read("gate_wait_ms") * 1e-3
        gate_queue = PrefillSettings.read("gate_wait_queue")
        core = LinkerCore
        if tier_enabled:
            tier, core = tier_core(self, tier, sgl, stage, chain, native_chain, make_group)
        self.tier = tier  # ATRIUM_SGL_P_TIER (ptier.py; given: tests)
        # (SGLang credits a pool with a window sub-pool or a mamba tree by full_evictable_size, else evictable_size)
        alloc = sched.token_to_kv_pool_allocator
        self.full_credit = tier is not None and (full_band(alloc) is not alloc or cache.supports_mamba())
        # reads reported by the landing thread, the failure read per request at the result: only with an SGLang that
        # asks for it (``finishes_itself``); with export epochs each request is checked on its own after its reads
        # (``exportepoch.ReadChecks``), which the hub's poller posts
        land, wake = PrefillSettings.read("land_thread") and make_group is not None, None
        why = None if hasattr(sgl.UnifiedCacheLinker, "finishes_itself") else "this SGLang always finishes them"
        if tier is not None and not getattr(tier, "chain", False):
            why = "prefill-HBM tier"
        # not with retain: the next batch's build (overlap, pipeline microbatches) checkpoints a chunk into the tree
        # before the chunk's result reads its load's failure, so a failed read's pages would be shared
        if land and why is None and PrefillSettings.read("retain"):
            why = "ATRIUM_SGL_P_RETAIN is on"
        if land and why is None and rank.epoch is not None and own_groups:
            from .notify import hub

            if not hub().can_check():
                why = "export epochs: the native notify poller has no post entry for the post-read checks"
        if land and why is not None:
            log.error("ATRIUM_SGL_P_LAND_THREAD=1 refused (%s): the scheduler thread finishes the reads", why)
            land = False
        # a failed load's request computes again instead of failing (SGLang's ``recomputes_failed_loads``)
        recompute = PrefillSettings.read("void_recompute")
        no = (None if not recompute else "needs ATRIUM_SGL_P_LAND_THREAD" if not land
              else None if hasattr(sgl.UnifiedCacheLinker, "recomputes_failed_loads") else "this SGLang aborts them")
        if no is not None:
            log.error("ATRIUM_SGL_P_VOID_RECOMPUTE=1 refused (%s): a failed load fails its request", no)
            recompute = False
        # a load can never stop the forward: the native watchdog expires a group no NIXL call releases, and SGLang
        # keeps a failed request's slots out of reuse until its reads are quiet (``loadwatchdog``)
        watchdog = PrefillSettings.read("load_watchdog")
        no = (None if not watchdog else "needs ATRIUM_SGL_P_LAND_THREAD" if not land or not own_groups
              else None if hasattr(sgl.UnifiedCacheLinker, "quarantines_failed_loads")
              else "this SGLang frees a failed load's slots at once")
        if no is not None:
            log.error("ATRIUM_SGL_P_LOAD_WATCHDOG=1 refused (%s): a stuck NIXL call can stop the forward", no)
            watchdog = False
        if rank.epoch is not None and nstages > 1 and not land:
            raise RuntimeError("export epochs on a pipeline stage need ATRIUM_SGL_P_LAND_THREAD (each stage checks its "
                               f"own requests' reads){f': {why}' if why else ''}")
        #: per-request post-read checks (export epochs, landing thread): (the hub that posts them, ReadChecks' counts)
        self.checks = self.failure_hub = None
        if land and own_groups:
            from .notify import hub

            h = hub()
            if h.native:
                h.lib.an_set_failure_stage(stage)
                h.lib.an_set_failure_identity(fatal.reason_directory().encode(), rank.cfg.name.encode())
                h.lib.an_set_failure_fd(fatal.reason_fd())
                self.failure_hub = h
            wake = (h.quiet_release(), h.wake)
            if watchdog and (not h.native or not h.lib.an_release_ready()):
                log.error("ATRIUM_SGL_P_LOAD_WATCHDOG=1 refused (the Python poller, or no nixlAgent::releaseXferReq to "
                          "release off the Python threads): a stuck NIXL call can stop the forward")
                watchdog = False
            elif watchdog:  # (grace: max(1 s, 4 poll intervals), past each group's deadline)
                from .loadwatchdog import LoadWatchdog

                watchdog = LoadWatchdog(h, 1.0)
            if rank.epoch is not None and mover.read_checks is not None:
                self.checks = (h, mover.read_checks.stats)
        native = PrefillSettings.read("native_post") and make_group is not None
        if native:  # (no batch is ever posted in Python instead: what it cannot post refuses the switch here)
            if (rank.epoch is not None or getattr(mover, "epoch", None) is not None) and own_groups:
                if native_chain:
                    from .chainchecks import ChainChecks as NativeChecks
                else:
                    from .nativechecks import NativeChecks
                mover.native_checks = NativeChecks.for_scheduler(mover, sched)
            why = _native_refused(rank, mover, owner_boot, land, own_groups)
            if why:
                raise RuntimeError(f"ATRIUM_SGL_P_NATIVE_POST=1 refused: {why}")
            if getattr(mover, "native_checks", None) is not None:
                self.checks = (self.failure_hub, mover.native_checks.stats)
        self.core = core(rank, mover, self.relay, self.info, make_group=make_group,
                         admit_timeout_s=admit_timeout_s, current_stream=current_stream, fence=fence,
                         finish_timeout_s=deadline + 30.0, new_event=_timing_event if timed else None,
                         owner_boot=owner_boot, gate_wait_s=gate_wait_s,
                         may_wait=lambda: sched.chunked_req is None and len(sched.waiting_queue) <= gate_queue,
                         groups=groups, land_thread=land, wake=wake, recompute=recompute, native_post=native,
                         **({"watchdog": watchdog} if watchdog else {}),
                         at_pick=getattr(rank, "grant_at_pick", False),
                         grant_wait_ms=PrefillSettings.read("grant_wait_ms") if native else 25.0)
        if land and own_groups and not native:  # (the Python poster's per-request checks: their scratch at boot)
            checks = getattr(mover, "read_checks", None)
            if checks is None and chain:  # (a tier peer's: chainloads.post)
                from .exportepoch import ReadChecks

                checks = self.core.chain_checks = ReadChecks(mover)
            if checks is not None:
                checks.reserve(*_check_bounds(sched, chain))
        if chain:
            from .chainretry import install as install_retry

            install_retry(sched, self.core)
        self.fail = make_group if isinstance(make_group, FailEvery) else None
        self.windows = None  # with groups: (window sub-pool, its pages) of each window SGLang loads with the tail
        self.linker = None
        self.check = None  # ATRIUM_SGL_CHECKSUM: one layer group's pages, read back by a whole-head stage
        self._was_external = sched.enable_unified_cache_external_linker
        try:  # (from here on the agent goes into SGLang: a failure takes out what went in, and stops the load thread)
            self.hook_ns = self.hook_calls = 0  # scheduler-thread time in the hook bodies below
            self.fast_match = PrefillSettings.read("fast_match")
            # (ATRIUM_SGL_HIT_PREFIX on a chain-tier stage: SGLang frees a hit up to its first adopted page, or
            # with READY's gen_land_tier all of it, its adopted pages parked again: tierrepark.py)
            self.landable = native_chain and getattr(rank, "hit_prefix", False)
            # the server keeps finished requests in its own radix tree as plain SGLang does (pages are not freed and
            # reused at every release); the plan then supplies only what the tree lacks
            self.retain = PrefillSettings.read("retain")
            # A retaining server publishes every page it inserts or evicts (about 2 MB per batch); without a replay
            # endpoint, SGLang's event publisher still keeps its last 10,000 batches for replay (about 20 GiB of host
            # memory per prefill machine) that nothing reads: that buffer is dropped
            pub = getattr(getattr(sched, "kv_events_publisher", None), "kv_event_publisher", None)
            if self.retain and pub is not None and getattr(pub, "_replay", True) is None and hasattr(pub, "_buffer"):
                pub._buffer = collections.deque(maxlen=0)
                log.info("ATRIUM_SGL prefill: the KV-event replay buffer is dropped (no replay endpoint)")
            every = PrefillSettings.read("checksum")
            caps = getattr(rank, "caps", None)
            if every and make_group is not None:
                # one predicate builds the check or refuses the switch: never on and unchecked
                no = ("two layer groups" if groups is not None
                      else "a head-sliced stage" if caps is not None and caps.head_slices else "")
                if no:
                    raise RuntimeError(f"ATRIUM_SGL_CHECKSUM={every} refused on prefill stage {stage}/{nstages} "
                                       f"({no}): the check runs only on a whole-head stage of one layer group")
                if check_digests is None:
                    check_digests = TorchDigests.own_stream(mover, sched.req_to_token_pool.req_to_token, self.page_size)
                self.check = self.core.check = ReadCheck(stage, self.page_size, every, check_digests,
                                                         PrefillSettings.read("checksum_corrupt"),
                                                         device=self.core.device)
            self.alone = C.decides_alone(cache)
            self.ended = set()  # stage 0: rids whose PREFILL was sent
            self.linker = make_linker(self.core, kv, sgl.UnifiedCacheLinker, sgl.PoolName.KV,
                                      None if groups is None else sgl.PoolName.SWA)
            if native_chain:
                self.linker.local_tier_claimer = self.core
            cache.init_cache_linker(self.linker)
            if groups is not None:
                wrapper = cache.linker
                if wrapper._skipped_windows or not wrapper._windows:
                    raise RuntimeError("atrium's prefill linker: SGLang does not load the window with the tail")
                self.windows = tuple((w.window_sub_pool, -(-int(w.sliding_window_size) // self.page_size))
                                     for w in wrapper._windows)
            kv.register_layer_transfer_counter(self.core.counter)
            sched.tp_worker.register_hicache_layer_transfer_counter(self.core.counter)
            sched.enable_unified_cache_external_linker = True
            rank.load_stats = self.load_stats
            self.read_ahead = read_ahead(sched, stage, nstages, self.core.poster)  # ATRIUM_SGL_P_READ_AHEAD
        except BaseException:
            self._unwire()
            raise
        self.t_log = time.monotonic()
        self.probes = stalldump.StageProbes(rank)  # ATRIUM_SGL_P_STALL_DUMP_MS and the gc pauses
        log.info("ATRIUM_SGL prefill stage %d/%d hooks: layers %d..%d (+%d extra notify layers) page %d "
                 "fast_match=%s admit_timeout=%.2fs notify=%s load_deadline=%.0fs fence=%s wait_timing=%s bufs=%d "
                 "retain=%s land_thread=%s native_post=%s void_recompute=%s%s",
                 stage, nstages, self.info.start_layer, self.info.start_layer + self.info.n_layers - 1,
                 len(self.core.counter.extra), self.page_size, self.fast_match, admit_timeout_s, notify, deadline,
                 fence is not None, timed, len(mover.bufs), self.retain, land, native, recompute,
                 (f" windows={self.windows}" if self.windows else "")
                 + (f" checksum=1/{self.check.every}" if self.check else "")
                 + (f" gate_wait={gate_wait_s * 1e3:g}ms/q{gate_queue}" if gate_wait_s else "")
                 + (f" tier=floor {tier.floor}p slice {tier.slice}p" if tier is not None else "")
                 + (" grant_at_pick=1" if self.core.at_pick else "")
                 + (" native_epoch_checks=1" if native and getattr(mover, "native_checks", None) is not None else ""))

    @property
    def lead(self):
        return self.info.stage == 0

    def _unwire(self) -> None:
        """Take this agent out of SGLang as far as it went in (its cache's linker, the pools' layer counters, the
        external-linker switch as it was) and stop its load thread; before the first request, so nothing is kept."""
        sched = self.sched
        if getattr(self.rank, "load_stats", None) == self.load_stats:
            self.rank.load_stats = None

        def cache_linker():
            cache = sched.tree_cache
            if self.linker is not None and getattr(cache.linker, "cache_linker", None) is self.linker:
                cache.linker = None

        steps = (
            lambda: self.relay.executor is not None and self.relay.executor.close(),
            cache_linker,
            lambda: sched.token_to_kv_pool_allocator.get_kvcache().register_layer_transfer_counter(None),
            lambda: sched.tp_worker.register_hicache_layer_transfer_counter(None),
            lambda: setattr(sched, "enable_unified_cache_external_linker", self._was_external),
            self.core.close,
            lambda: self.check is not None and self.check.close(),
        )
        for step in steps:
            try:
                step()
            except Exception:  # noqa: BLE001 - the others are still taken out
                log.exception("ATRIUM_SGL prefill: taking the agent out of SGLang")

    def admit(self, recv_req):
        ids = recv_req.input_ids
        if ids is None:
            return
        # the rank takes its own copy: hand it a view of the request's array('q')
        tok = np.frombuffer(ids, dtype=np.int64) if isinstance(ids, array.array) else np.asarray(ids, np.int64)
        self.rank.exec_admit(recv_req.rid, tok, len(tok), ref=request_ref(recv_req),
                             salt=getattr(recv_req, "cache_salt", None))  # (an embedding request has none)

    def took(self, t0: int) -> None:
        self.hook_ns += time.perf_counter_ns() - t0
        self.hook_calls += 1

    def load_stats(self) -> dict:
        """Failure/wait counts shared by the rank and stage log lines, without collecting CUDA events."""
        core = self.core
        sources = (core.stats, core.lstats, core.gstats, core.counter.stats, getattr(self.mover, "stats", {}))
        counts = {k: sum(st.get(k, 0) for st in sources) for k in LOAD_KEYS}
        if self.failure_hub is not None:
            native = self.failure_hub.native_stats()
            counts["load_errors"] += native["request_load_errors"]
            counts["load_reads_unquiet"] = native["load_reads_unquiet"]
        return counts

    def stats(self) -> dict:
        """Every counter of this stage, cumulative (one flat dict of ints: the stats line)."""
        core = self.core
        core.counter.collect()
        d = dict.fromkeys(STAT_KEYS, 0)
        d.update(core.stats)
        d.update(core.lstats)
        d.update(core.gstats)
        d.update(core.counter.stats)
        d.update(self.load_stats())
        d.update(hook_us=self.hook_ns // 1000, hook_calls=self.hook_calls, link_us=core.link_ns // 1000,
                 link_calls=core.link_calls, gpu_wait_open=len(core.counter.timed))
        if self.check is not None:
            d.update(self.check.counters())
        if self.fail is not None:
            d["fail_injected"] = self.fail.injected
        if self.checks is not None:
            h, counts = self.checks
            d.update((k, v) for k, v in h.native_stats().items() if k.startswith("checks_"))
            d.update(counts() if callable(counts) else counts)
        return d

    def maybe_log(self):
        now = self.probes.start(self.sched)  # (each pass's start: the stall dump's timer, then the stats every 30 s)
        if now - self.t_log >= 30.0:
            self.t_log = now
            log.info("ATRIUM_SGL prefill stage %d stats %s relay sent=%d recv=%d | %s", self.info.stage, self.stats(),
                     self.relay.sent, self.relay.received, self.probes.gcp.line())


def make_linker(core: LinkerCore, kvcache, base, pool_name, window_pool=None):
    """SGLang's linker over ``core``: a subclass of ``base`` (SGLang's ``UnifiedCacheLinker``) whose KV pool is
    ``kvcache`` under ``pool_name`` (SGLang's ``PoolName.KV``); the connector imports both. ``window_pool`` (with
    ``core.groups``): its second pool, so SGLang loads the window with the tail instead of skipping it."""

    class AtriumLinker(base):
        load_mode = "layer_wise"

        def __init__(self):
            self.core = core
            self.layer_done_counter = core.counter
            self.pools = {pool_name: kvcache, **({} if window_pool is None else {window_pool: kvcache})}

        def lookup(self, rid, transfers):
            if window_pool is None:
                n = core.lookup(rid, len(transfers[0].keys))
                return list(range(1, n + 1))
            by = {t.name: t for t in transfers}
            n = core.lookup(rid, len(by[pool_name].keys), len(by[window_pool].keys))
            return [n] if n else []  # (one boundary: the snapshot's)

        def load(self, rid, transfers):
            t0 = time.perf_counter_ns()
            if window_pool is None:
                ok = core.load(rid, transfers[0].device_indices)
            else:  # (the window transfer's slots are the window sub-pool's own: SGLang binds FA to them after this)
                by = {t.name: t for t in transfers}
                ok = core.load(rid, by[pool_name].device_indices, by[window_pool].device_indices)
            core.link_ns += time.perf_counter_ns() - t0
            core.link_calls += 1
            return ok

        def start_layer_wise_loading(self):
            t0 = time.perf_counter_ns()
            index = core.start()
            core.link_ns += time.perf_counter_ns() - t0
            core.link_calls += 1
            return index

        def finish_layer_wise_loading(self, counter_index):
            return core.finish(counter_index)

        # ATRIUM_SGL_P_LAND_THREAD: SGLang does not call finish_layer_wise_loading; it asks load_failed per request
        # at the batch's result, before any of its KV goes to decode
        finishes_itself = core.land

        def load_failed(self, rid):
            return core.load_failed(rid)

        # Consensus voids every stage; even a locally successful read becomes a miss on its next attempt.
        recomputes_failed_loads = core.recompute or bool(getattr(core, "chain_retry", False))

        def load_requeued(self, rid):
            core.load_requeued(rid)

        # ATRIUM_SGL_P_LOAD_WATCHDOG (loadwatchdog.py): a failed load's slots come back once its reads are quiet
        def load_keeps_slots(self, rid):
            return None if core.quarantine is None else core.quarantine.keeps(rid)

        def quarantine(self, rid, slots):
            core.quarantine.put(rid, slots)

        def quarantine_ready(self):
            return 0 if core.quarantine is None else core.quarantine.ready()

        def quarantine_take(self, n):
            return core.quarantine.take(n)

        def quarantine_clear(self):
            if core.quarantine is not None:
                core.quarantine.clear()

        def cancel_queued_load(self, rid):
            return core.cancel(rid)

        def offload(self, transfers, session_id=None):
            return False

        def num_completed_offloads(self):
            return 0

        def pop_completed_offload(self):
            return False

        def reset(self):
            core.reset()

        def close(self):
            core.close()

    return AtriumLinker()


def install(sched, rank, mover, **kw) -> PrefillAgent:
    global _AGENT
    _AGENT = PrefillAgent(sched, rank, mover, **kw)
    return _AGENT


def agent():
    return _AGENT


# ---- hook bodies ----
def before_process(sched, recv_reqs, *args, **kwargs):
    a = _AGENT
    if a is not None and a.sched is sched:
        t0 = time.perf_counter_ns()
        a.maybe_log()
        if a.lead:
            a.core.wait_left = a.core.gate_wait_s  # (the gate's allowance of this pass)
            for recv_req in recv_reqs:
                for req in sched._tokenized_requests(recv_req):
                    a.admit(req)
            a.took(t0)
            return None
        kept = a.relay.incoming(recv_reqs)
        a.took(t0)
    else:
        kept = without_verdicts(recv_reqs)  # a stage without an agent still receives stage 0's
    return None if kept is recv_reqs else ((sched, kept, *args), kwargs)


def before_tier_process(sched, recv_reqs, *args, **kwargs):
    a = _AGENT
    if a is not None and a.sched is sched:
        t0 = time.perf_counter_ns()
        a.maybe_log()
        if a.lead:
            if a.tier is not None:
                a.tier.round()
            a.core.wait_left = a.core.gate_wait_s  # (the gate's allowance of this pass)
            for recv_req in recv_reqs:
                for req in sched._tokenized_requests(recv_req):
                    a.admit(req)
            a.took(t0)
            return None
        kept = a.relay.incoming(recv_reqs)
        if a.tier is not None:
            a.tier.apply()
        a.took(t0)
    else:
        kept = without_verdicts(recv_reqs)  # a stage without an agent still receives stage 0's
    return None if kept is recv_reqs else ((sched, kept, *args), kwargs)


def around_send_reqs(orig, sched, recv_reqs, *args, **kwargs):
    a = _AGENT
    if a is not None and a.lead and a.sched is sched:
        t0 = time.perf_counter_ns()
        recv_reqs = a.relay.outgoing(recv_reqs)
        a.took(t0)
    return orig(sched, recv_reqs, *args, **kwargs)


def around_prefetch_progress(orig, cache, request, *args, **kwargs):
    a = _AGENT
    if a is not None and a.sched.tree_cache is cache:
        t0 = time.perf_counter_ns()
        ok = a.core.gate(request.rid)
        a.took(t0)
        if not ok:
            return False
    return orig(cache, request, *args, **kwargs)


def around_match(orig, wrapper, key, req, result, *args, **kwargs):
    a = _AGENT
    if a is None or wrapper.cache_linker is not a.linker:
        return orig(wrapper, key, req, result, *args, **kwargs)
    if not a.retain:
        req.skip_radix_cache_insert = True  # nothing kept at rest here: the main copy moves to decode at hand-off
    executor = a.relay.executor
    if executor is not None and executor.ranking and executor.rank_match(req):
        return result  # native radix walk; the leader supplies the external score on the decision
    if not a.fast_match:
        a.core.note_match(req.rid, int(result.device_prefix_len))
        out = orig(wrapper, key, req, result, *args, **kwargs)
        if a.landable and not a.rank.tier_repark:
            req.disagg_hit_prefix_landable_len = a.core.landable(req.rid)
        return out
    t0 = time.perf_counter_ns()
    out = _match(a, wrapper, key, req, result)
    a.took(t0)
    return out


def _match(a, wrapper, key, req, result):
    """The plan names the pages; the tail's storage hashes are not needed (only their count reaches the load)."""
    dev = int(result.device_prefix_len)
    cache = wrapper.cache
    key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
    ps = cache.page_size
    tail = max(0, (len(key) - dev) // ps)
    a.core.note_match(req.rid, dev)
    win = a.windows
    # also with no tail: the plan reaches every stage, an earlier pass's hit is void
    if a.core.rank_ready is not None and a.relay.executor.ranking:
        n = a.core.rank_ready.match(req, dev, int(result.host_hit_length), tail, win)
        # Ranking only observes a score. Admission rematches and owns any load marker.
        return result._replace(host_hit_length=n * ps) if n else result
    n = a.core.lookup(req.rid, tail) if win is None else a.core.lookup(req.rid, tail, max(p for _, p in win))
    if n and not a.alone:
        agreed = wrapper._sync_restorable_prefix([n] if win else list(range(1, n + 1)), num_pages=tail,
                                                 device_hit_pages=0)
        n = agreed[0] if isinstance(agreed, tuple) else agreed
    if n == 0:
        wrapper.hit_markers.pop(req.rid, None)
        return result
    wrapper.hit_markers[req.rid] = a.marker(tail_hashes=[""] * n, device_hit_len=dev)
    if a.landable and not a.rank.tier_repark:  # (its own-tier pages are its only copy: the hand-off carries them)
        req.disagg_hit_prefix_landable_len = a.core.landable(req.rid)
    out = result._replace(last_host_node=result.best_match_node, host_hit_length=n * ps)
    if win is None:
        return out
    hits = dict(result.window_host_hit_lengths)  # (as SGLang's own match: the window pages the load brings)
    for name, pages in win:
        hits[name] = max(hits.get(name, 0), min(pages, n) * ps)
    return out._replace(window_host_hit_lengths=hits)


def before_pick(batch, *args, **kwargs):
    a = _AGENT
    if a is None or not a.lead or batch.tree_cache is not a.sched.tree_cache:
        return None
    t0 = time.perf_counter_ns()
    for req in batch.reqs:
        a.rank.exec_active(req.rid)
    a.took(t0)
    return None


def after_prefill_result(result, sched, batch, *args, **kwargs):
    a = _AGENT
    if a is None or a.sched is not sched or not a.lead:
        return result
    t0 = time.perf_counter_ns()
    for req in batch.reqs:
        # is_retracted: requeued in this result processing (its KV released, its prefill to run again)
        if (req is not batch.chunked_req and req.rid not in a.ended and not a.is_aborted(req)
                and not req.is_retracted):
            a.ended.add(req.rid)
            freed = req.kv.released_prefix_len if a.rank.release_at_prefill else 0  # (SGLang's hit prefix release)
            a.rank.exec_prefill_end(req.rid, len(req.origin_input_ids), freed)
    a.took(t0)
    return result


def before_retire(retirer, req, *args, **kwargs):
    a = _AGENT
    if a is None:
        return None
    t0 = time.perf_counter_ns()
    rid = req.rid
    if a.lead:
        a.ended.discard(rid)
    if a.check is not None:  # (before SGLang frees the pages: their digest is queued behind the forward)
        a.check.release(req, a.is_aborted(req))
    a.rank.exec_release(rid, request_ref(req))  # stage 0: CTX_FREE; every stage reports a plan it never read
    a.core.forget(rid)
    a.took(t0)
    return None


PROCESS = "sglang.srt.managers.scheduler.Scheduler.process_input_requests"
SEND_REQS = "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_send_reqs_to_next_stage"
PREFETCH = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.check_prefetch_progress"
MATCH = "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper.match"
RESULT = "sglang.srt.disaggregation.prefill.SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill"
RELEASE = "sglang.srt.managers.scheduler_components.request_retirer.RequestRetirer.release"
PICK = "sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_extend"  # (a new prefill batch's requests)

# Only the leading parameters consumed by the hooks; later arguments and defaults belong to the engine.
SIGNATURES = {PROCESS: ("self", "recv_reqs"), SEND_REQS: ("self", "recv_reqs"), PREFETCH: ("self", "request"),
              MATCH: ("self", "key", "req", "result"), RESULT: ("self", "batch"), RELEASE: ("self", "req"),
              PICK: ("self",)}
# TODO: before prefill HBM becomes readable by peers: guard flush and memory release in LinkerCore.reset. Each relies
# on prefill HBM being unreadable today (private copies, no export). A memory release must also drop the tier's parked
# pages (ptier.py; a flush does).
def register(HookRegistry, HookType, resolve=None):
    """The prefill hook targets (the connector calls ``install`` once the scheduler exists); ``resolve``
    (connector.resolves) picks the tier's ``evict_for_alloc`` form (``prefilltier``)."""
    if PrefillSettings.read("tp_ctx"):
        # This target already exists on ordinary prefill. Its guard stays inert until supported members start.
        from .membercontrol import before_process as before_member_process

        HookRegistry.register(PROCESS, before_member_process, HookType.BEFORE)
    process = before_tier_process if PrefillSettings.read("tier") else before_process
    HookRegistry.register(PROCESS, process, HookType.BEFORE)
    HookRegistry.register(SEND_REQS, around_send_reqs, HookType.AROUND)
    HookRegistry.register(PREFETCH, around_prefetch_progress, HookType.AROUND)
    HookRegistry.register(MATCH, around_match, HookType.AROUND)
    HookRegistry.register(RESULT, after_prefill_result, HookType.AFTER)
    HookRegistry.register(RELEASE, before_retire, HookType.BEFORE)
    if PrefillSettings.read("checksum") and (resolve is None or resolve(HIT_RELEASE, HIT_RELEASE_SIG)):
        HookRegistry.register(HIT_RELEASE, around_hit_release(lambda: _AGENT), HookType.AROUND)
    if PrefillSettings.read("tier"):
        from .prefilltier import register as register_tier

        register_tier(HookRegistry, HookType, resolve)
    if PrefillSettings.read("tier") and PrefillSettings.read("tier_chain"):
        from .chainretry import register as register_retry
        from .tierrepark import register as register_repark

        register_retry(HookRegistry, HookType)
        register_repark(HookRegistry, HookType, resolve, lambda: _AGENT)
    if PrefillSettings.read("staged_admit") or PrefillSettings.read("grant_at_pick"):
        HookRegistry.register(PICK, before_pick, HookType.BEFORE)

