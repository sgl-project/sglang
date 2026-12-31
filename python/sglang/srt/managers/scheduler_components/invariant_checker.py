from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Callable,
    Deque,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.ring_swa import ring_regions_of
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    PoolStats,
    SchedulerPoolStatsObserver,
    WindowPoolStats,
    kv_private_tokens,
    kv_private_window_tokens,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.scheduler_components.state_check import (
    CheckPhase,
    FailureReporter,
    Severity,
    StateCheck,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.kv.requests import RequestTable, RowState
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_SANITY_CHECK_CACHE,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.watchdog import WatchdogRaw

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler


logger = logging.getLogger(__name__)

# Number of recent busy-check messages buffered for the level-1 dump-on-leak path.
BUSY_MEM_CHECK_LOG_RING_SIZE = 1000


@dataclass(kw_only=True, slots=True)
class SchedulerInvariantChecker:
    # Logical token page width; CP KV sharding uses CP size * physical page_size.
    page_size: int
    tree_cache: BasePrefixCache
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    req_to_token_pool: ReqToTokenPool
    pool_stats_observer: SchedulerPoolStatsObserver
    scheduler_stage_metrics: SchedulerStageMetricsRecorder
    # The lists that hold the live requests, by kind (`Scheduler.request_lists`).
    get_request_lists: Callable[[], Dict[ListKind, Iterable[Req]]] = field(
        default=lambda: {}
    )
    get_chunked_req: Callable = field(default=lambda: None)
    get_running_batches: Callable = field(default=lambda: ())
    # Under PP, the micro-batches' launched steps.
    get_pp_mbs: Callable = field(default=lambda: ())
    # Whether the idle pool checks skip this idle iteration.
    get_skip_idle_pool_checks: Callable[[], bool] = field(default=lambda: False)
    reporter: FailureReporter = field(default_factory=FailureReporter)
    # Requests that have not both exited and sent their final output; an ended
    # one leaves at the next idle check.
    unended: Set[Req] = field(default_factory=set)
    recent_busy_msgs: Deque[str] = field(
        default_factory=lambda: deque(maxlen=BUSY_MEM_CHECK_LOG_RING_SIZE)
    )
    checks: Dict[CheckPhase, List[StateCheck]] = field(init=False)

    def __post_init__(self) -> None:
        self.checks = {phase: [] for phase in CheckPhase}
        for check in (
            StateCheck(
                phase=CheckPhase.LAUNCH,
                when=envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.get,
                fn=self._check_request_lists,
            ),
            StateCheck(
                phase=CheckPhase.RESULT,
                when=envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.get,
                fn=self._check_batch_consistency,
            ),
            StateCheck(
                phase=CheckPhase.BUSY,
                when=envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get,
                fn=self._check_busy_pools,
            ),
            StateCheck(
                phase=CheckPhase.BUSY,
                when=envs.SGLANG_CHECK_KV_PAGE_INVARIANTS.get,
                fn=self._check_kv_page_invariants,
            ),
            StateCheck(
                phase=CheckPhase.IDLE,
                when=envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.get,
                fn=self._check_ended_requests,
            ),
            StateCheck(
                phase=CheckPhase.IDLE,
                when=envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.get,
                fn=self._check_listed_requests_unfinished,
            ),
            StateCheck(
                phase=CheckPhase.IDLE,
                when=self._idle_pool_checks_due,
                fn=self._check_idle_pools,
            ),
            StateCheck(
                phase=CheckPhase.IDLE,
                when=envs.SGLANG_ENABLE_TREE_CACHE_SANITY_CHECK.get,
                fn=self._check_tree_cache,
            ),
            StateCheck(
                phase=CheckPhase.FLUSH,
                when=self._idle_pool_checks_due,
                fn=self._check_idle_pools,
            ),
        ):
            self.register(check)

    def register(self, check: StateCheck) -> None:
        """Add `check`; the checks of a phase run in registration order."""
        self.checks[check.phase].append(check)

    def _idle_pool_checks_due(self) -> bool:
        return not self.get_skip_idle_pool_checks()

    def run(self, phase: CheckPhase, batch: Optional[ScheduleBatch] = None) -> None:
        """Run the checks at `phase` that are due, in registration order.
        LAUNCH and RESULT checks get `batch`. BUSY runs only when `batch` is
        the batch the iteration ran (None skips it). BUSY and IDLE record the
        sanity-check stage: IDLE on every run, BUSY when a check is due."""
        if phase is CheckPhase.BUSY and batch is None:
            return
        due = [check for check in self.checks[phase] if check.when()]
        args = () if batch is None else (batch,)
        if phase is CheckPhase.IDLE or (phase is CheckPhase.BUSY and due):
            self._run_in_sanity_stage(due)
        else:
            for check in due:
                check.fn(*args)

    @scheduler_stage_method(SCHEDULER_STAGE_SANITY_CHECK_CACHE)
    def _run_in_sanity_stage(self, due: List[StateCheck]) -> None:
        for check in due:
            check.fn()

    def _raise_if_any(self, reqs: Set[Req], message: str) -> None:
        if reqs:
            self.reporter.report(
                Severity.CORRUPTION, f"{message}: {sorted(req.rid for req in reqs)}"
            )

    @staticmethod
    def _check_pool_invariant(
        pool_name: str,
        available: int,
        evictable: int,
        protected: int,
        session_held: int,
        total: int,
        uncached: int = 0,
    ) -> Tuple[bool, str]:
        """Check: available + evictable + protected + session_held + uncached == total."""
        total_accounted = available + evictable + protected + session_held + uncached
        leak = total_accounted != total
        msg = (
            f"[{pool_name}] {total=}, {available=}, {evictable=}, "
            f"{protected=}, {session_held=}, {uncached=}"
        )
        return leak, msg

    def _check_full_pool(self, ps: PoolStats, uncached: int = 0) -> Tuple[bool, str]:
        allocator = self.token_to_kv_pool_allocator
        if ps.windows and not ps.full_capacity:
            return False, ""
        # The token sub-pool's capacity as the stats report it: the sized cap
        # with a window, the schedulable token count with state.
        total = ps.full_capacity
        session_held = self.pool_stats_observer.session_held_tokens()
        if ps.windows or ps.is_hybrid_ssm:
            protected = self.tree_cache.full_protected_size()
        else:
            protected = self.tree_cache.protected_size()
        full_evictable_size = ps.full_evictable_size
        full_available = ps.full_available_size
        class_watermark_msg = ""
        kv_shard_size = page_interleave_shard_size(allocator)
        dcp_page_alloc = (
            kv_shard_size == 1
            and get_parallel().dcp_enabled
            and allocator.page_size > 1
        )
        if kv_shard_size > 1:
            # Conservation needs every free page, not the min-class capacity
            # floor used for admission. Sharding keeps the tree and allocator
            # page sizes equal, so cached counts must already be page-aligned.
            full_available = allocator.aggregate_free_size()
            class_watermark_msg = (
                f", class_free_pages={allocator.class_free_page_counts()}"
            )
        elif dcp_page_alloc:
            # Preserve the existing DCP-only accounting adjustment. DCP widens
            # allocator pages; its scheduler counters still use per-rank units.
            full_evictable_size = ceil_align(full_evictable_size, allocator.page_size)
        leak, msg = self._check_pool_invariant(
            "full",
            full_available,
            full_evictable_size,
            protected,
            session_held,
            total,
            uncached,
        )
        msg += class_watermark_msg
        if kv_shard_size > 1:
            # Partial active pages are already rounded in
            # _get_total_uncached_sizes. Rounding cached counts or accepting
            # arbitrary slack here would hide corruption and lost pages.
            unaligned = {
                name: value
                for name, value in (
                    ("available", full_available),
                    ("evictable", full_evictable_size),
                    ("protected", protected),
                    ("session_held", session_held),
                    ("uncached", uncached),
                    ("total", total),
                )
                if value % allocator.page_size != 0
            }
            if unaligned:
                return True, (
                    f"{msg}, unaligned_sharded_counts={unaligned}, "
                    f"page_size={allocator.page_size}"
                )
        if leak and dcp_page_alloc:
            # Legacy DCP counters use different page/capacity units. Keep that
            # compatibility path separate from exact KV-shard conservation.
            return False, f"{msg}, dcp_physical_page_slack_allowed=True"
        return leak, msg

    def _check_window_pool(
        self, window: WindowPoolStats, uncached: int = 0
    ) -> Tuple[bool, str]:
        """Conservation of one window sub-pool, by the counts of the tree slot
        that keeps it."""
        allocator = self.token_to_kv_pool_allocator
        if is_swa_req_ring(allocator) or ring_regions_of(allocator) is not None:
            # Per-request window ring: there is no token pool to conserve;
            # ring-slot leaks are caught by the req_to_token check instead.
            return False, (
                f"[{window.name}] per-request ring (leak-check skipped): "
                f"available={window.available_size}, "
                f"evictable={window.evictable_size}, "
                f"total={window.capacity}"
            )
        return self._check_pool_invariant(
            window.name,
            window.available_size,
            window.evictable_size,
            self.tree_cache.window_protected_size(window.sub_pool),
            self.pool_stats_observer.session_held_window_tokens(window.sub_pool),
            window.capacity,
            uncached,
        )

    def _check_mamba_pool(self, ps: PoolStats) -> Tuple[bool, str]:
        ckpt_pool = self.token_to_kv_pool_allocator.state.ckpt_pool
        if ckpt_pool is not None:
            return self._check_mamba_pool_with_int8(ps, ckpt_pool)
        leak, msg = self._check_pool_invariant(
            "mamba",
            ps.mamba_available_size,
            ps.mamba_evictable_size,
            self.tree_cache.mamba_protected_size(),
            self.pool_stats_observer.session_held_mamba_slots(),
            ps.mamba_capacity,
        )
        if leak:
            # Pools without a page free list return None; skip the census rather
            # than crash the watchdog thread that runs this dump.
            free_pages = self.token_to_kv_pool_allocator.get_all_free_pages()
            if free_pages is None:
                return leak, msg
            free_full_pages = set(free_pages.tolist())
            cached_full_pages = set(self.tree_cache.all_values_flatten().tolist())
            full_page_msg = ""
            if (
                self.req_to_token_pool.schedulable_token_capacity(
                    self.token_to_kv_pool_allocator.size
                )
                == self.token_to_kv_pool_allocator.size
            ):
                expected_full_pages = set(
                    range(1, self.token_to_kv_pool_allocator.size + 1)
                )
                leaked_full_pages = (
                    expected_full_pages - free_full_pages - cached_full_pages
                )
                full_page_msg = f", leaked_full_pages={leaked_full_pages or None}"
            mamba_allocator = self.token_to_kv_pool_allocator.state_slots
            free_mamba_pages = set(mamba_allocator.free_slots.tolist())
            cached_mamba_pages = set(
                self.tree_cache.all_mamba_values_flatten().tolist()
            )
            expected_mamba_pages = set(range(1, mamba_allocator.size + 1))
            leaked_mamba_pages = (
                expected_mamba_pages - free_mamba_pages - cached_mamba_pages
            )
            msg += full_page_msg
            msg += f", leaked_mamba_pages={leaked_mamba_pages or None}"
        return leak, msg

    def _check_mamba_pool_with_int8(self, ps: PoolStats, ckpt_pool) -> Tuple[bool, str]:
        """Two-pool invariant for int8 mamba checkpoints.

        The radix-cached states live in the int8 checkpoint pool, NOT the active
        bf16 pool. So the single-pool equation (active.available + radix_cached ==
        active.size) is wrong -- it double-counts the radix states against a pool
        that does not hold them. Instead check the two pools independently:

          * active bf16 pool: backs running requests only; the radix owns ZERO
            active slots. Checked at idle (in-flight == 0) -> available == total.
          * int8 checkpoint pool: backs the radix-cached states; its occupancy is
            exactly the radix evictable + protected counts.
        """
        active_leak, active_msg = self._check_pool_invariant(
            "mamba-active",
            ps.mamba_available_size,
            ps.mamba_evictable_size,  # 0 in int8 mode (radix owns no active slots)
            0,
            self.pool_stats_observer.session_held_mamba_slots(),
            ps.mamba_capacity,
        )
        int8_leak, int8_msg = self._check_pool_invariant(
            "mamba-int8",
            ckpt_pool.available_size(),
            self.tree_cache.mamba_evictable_size(),
            self.tree_cache.mamba_protected_size(),
            0,
            ckpt_pool.num_slots,
        )
        return active_leak or int8_leak, active_msg + "\n" + int8_msg

    def _requests_owning_rows(self) -> List[Req]:
        reqs = [req for reqs in self.get_request_lists().values() for req in reqs]

        # A request running on a session's record does not own that row.
        session_kvs = {id(kv) for kv in self.tree_cache.session_records().values()}
        owners, seen = [], set()
        for req in reqs:
            if id(req) in seen:
                continue
            seen.add(id(req))
            if req.kv.holds_kv and id(req.kv) not in session_kvs:
                owners.append(req)
        return owners

    def _get_total_uncached_sizes(
        self, windows: Sequence[str] = (), *, owners=None
    ) -> Tuple[int, Dict[str, int]]:
        """The full footprint of the KV rows requests own, and each window
        slot's in ``windows``."""
        full_uncached = 0
        window_uncached = {sub_pool: 0 for sub_pool in windows}
        for req in self._requests_owning_rows() if owners is None else owners:
            if req.kv.cache_protected_len % self.page_size != 0:
                self.reporter.report(
                    Severity.CORRUPTION,
                    f"Request {req.rid} has cache_protected_len="
                    f"{req.kv.cache_protected_len}, not a multiple of "
                    f"page_size={self.page_size}",
                )
            full_uncached += kv_private_tokens(req.kv, self.page_size)
            for sub_pool in windows:
                window_uncached[sub_pool] += kv_private_window_tokens(
                    req.kv, self.page_size, sub_pool
                )

            if req.beam_group is not None:
                full_uncached += req.beam_group.extra_uncached_tokens()

        return full_uncached, window_uncached

    def _uncached_for_owners(self, ps: PoolStats, owners=None):
        """Full and per-window uncached bytes for ``owners``; zero when empty."""
        if not owners:
            return 0, {}
        return self._get_total_uncached_sizes(
            tuple(window.sub_pool for window in ps.windows), owners=owners
        )

    def _check_busy_pools(self):
        ps = self.pool_stats_observer.get_pool_stats()
        full_uncached, window_uncached = self._get_total_uncached_sizes(
            tuple(window.sub_pool for window in ps.windows)
        )

        full_leak, full_msg = self._check_full_pool(ps, uncached=full_uncached)

        window_checks = [
            self._check_window_pool(window, uncached=window_uncached[window.sub_pool])
            for window in ps.windows
        ]
        window_leaks = [msg for leak, msg in window_checks if leak]

        level = envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get()
        lines = [f"[Mem Check (BUSY)] {full_msg}"] + [
            f"[Mem Check (BUSY)] {msg}" for _, msg in window_checks if msg
        ]

        if level > 1:
            # Verbose: log every iteration.
            for line in lines:
                logger.info(line)
        elif level == 1:
            # Quiet: buffer and stay silent; flush the recent ones only on a leak.
            self.recent_busy_msgs.extend(lines)
            if full_leak or window_leaks:
                for msg in self.recent_busy_msgs:
                    logger.info(msg)

        if full_leak:
            self.reporter.report(
                Severity.LEAK, f"Full Pool Mem Leak Detected! {full_msg}"
            )
        if window_leaks:
            self.reporter.report(
                Severity.LEAK, f"Window Pool Mem Leak Detected! {window_leaks}"
            )

    def _check_kv_page_invariants(self):
        """committed<=allocated for every req/slot, and no double free:
          A. no owner references a page that is in the free pool (use-after-free).
          B. the free pool has no duplicate pages (two owners freed the same page).
        All heavy work runs on GPU to avoid per-token device->host sync."""
        rtt = self.req_to_token_pool.req_to_token
        req_to_token_row_width = rtt.shape[1]

        def _add_owner(label, kv):
            if (
                not 0
                <= kv.kv_committed_len
                <= kv.kv_allocated_len
                <= req_to_token_row_width
            ):
                self.reporter.report(
                    Severity.CORRUPTION,
                    f"KV length out of bounds for {label}: "
                    f"committed={kv.kv_committed_len}, "
                    f"allocated={kv.kv_allocated_len}, req_to_token_row_width={req_to_token_row_width}",
                )
            owners.append((label, kv.req_pool_idx, kv.kv_allocated_len))

        owners: list[tuple[str, Optional[int], int]] = []
        for req in self._requests_owning_rows():
            _add_owner(f"req {req.rid}", req.kv)
        for sid, kv in self.tree_cache.session_records().items():
            if kv.holds_kv:
                _add_owner(f"slot {sid[:8]}", kv)

        active = [
            (label, rpi, al) for label, rpi, al in owners if rpi is not None and al > 0
        ]
        if not active:
            return

        idx = torch.as_tensor([rpi for _, rpi, _ in active], device=rtt.device)
        allocs = torch.as_tensor([al for _, _, al in active], device=rtt.device)
        mask = (
            torch.arange(req_to_token_row_width, device=rtt.device)[None, :]
            < allocs[:, None]
        )
        owner_locs = rtt[idx][mask]

        # Sub-allocators to check: a flat allocator is its own single sub; a
        # hybrid-SWA wrapper exposes full_attn_allocator + swa_attn_allocator;
        # the classed sharding allocator keeps per-class lists instead of a
        # flat free_pages and exposes them through get_all_free_pages().
        alloc = self.token_to_kv_pool_allocator
        sub_allocs = (
            [alloc]
            if getattr(alloc, "free_pages", None) is not None
            or page_interleave_shard_size(alloc) > 1
            else [
                sub
                for n in ("full_attn_allocator", "swa_attn_allocator")
                if (sub := getattr(alloc, n, None)) is not None
                and getattr(sub, "free_pages", None) is not None
            ]
        )
        if not sub_allocs:
            return

        # Page ids in the ALLOCATOR's page units (== the physical page for
        # the classed sharding allocator, whose free lists hold logical page
        # ids in the same unit).
        owner_pages = owner_locs // sub_allocs[0].page_size
        if is_cp_sharded_padded():
            cp_size = get_cp_strategy().cp_size
            # Cache page zero reserves one page rather than one CP group.
            owner_pages = torch.where(
                owner_pages > 0, (owner_pages + cp_size - 1) // cp_size, owner_pages
            )
        # Check B: every sub-pool's free set has no duplicate pages.
        for i, sub in enumerate(sub_allocs):
            free = sub.get_all_free_pages()
            uniq = torch.unique(free)
            if uniq.numel() != free.numel():
                self.reporter.report(
                    Severity.CORRUPTION,
                    f"KV double free: sub-pool {i} has {free.numel() - uniq.numel()} duplicate pages.",
                )

        # Check A: owner pages (full-pool indices) must not be in the full free
        # set (sub_allocs[0] is the full pool, even on hybrid-SWA).
        full_unique = torch.unique(sub_allocs[0].get_all_free_pages())
        stale = owner_pages[torch.isin(owner_pages, full_unique)]
        if stale.numel() > 0:
            self.reporter.report(
                Severity.CORRUPTION,
                f"KV page use-after-free: {stale.numel()} owner page refs are in "
                f"the free pool, sample pages={torch.unique(stale)[:8].tolist()}.",
            )

    def idle_pool_owners(self):
        """Additional live request owners allowed while execution is idle.

        Each owner must hold exactly one ACTIVE request-table row and appear
        once. This is a request-owner seam, not a general resource exemption: it
        only offsets KV full/window uncached bytes and request-table ACTIVE
        rows; other pool checks (for example Mamba/SSM) still run with their
        native accounting.
        """
        from sglang.srt.disaggregation.role_switch import extension

        return extension.active().idle_pool_owners(self, ())

    def _validated_idle_pool_owners(self):
        owners = tuple(self.idle_pool_owners())
        if len({id(req) for req in owners}) != len(owners):
            self.reporter.report(
                Severity.CORRUPTION, "idle_pool_owners returned duplicate owners"
            )
        if isinstance(self.req_to_token_pool, RequestTable):
            for req in owners:
                row = getattr(req.kv, "req_pool_idx", None)
                try:
                    valid = (
                        row is not None
                        and self.req_to_token_pool.state_of(row) == RowState.ACTIVE
                    )
                except (IndexError, TypeError):
                    valid = False
                if not valid:
                    self.reporter.report(
                        Severity.CORRUPTION,
                        f"idle pool owner {req.rid} does not hold one ACTIVE row",
                    )
        return owners

    def _check_idle_pools(self):
        owners = self._validated_idle_pool_owners()
        ps = self.pool_stats_observer.get_pool_stats()
        full_uncached, window_uncached = self._uncached_for_owners(ps, owners)
        has_leak, messages = self._check_all_pools(
            ps,
            uncached=full_uncached,
            window_uncached=window_uncached,
        )
        if has_leak:
            self.reporter.report(
                Severity.LEAK, "pool memory leak detected! " + "\n".join(messages)
            )
        self._check_req_pool(extra_active_rows=len(owners))
        # Byte-conservation diagnostic (static pools return [] -- the token
        # identity above can't see byte leaks).
        byte_violations = self.pool_stats_observer.storage.accounting_violations()
        if byte_violations:
            self.reporter.report(
                Severity.LEAK,
                "pool-bytes memory leak detected! " + "\n".join(byte_violations),
            )

    def _check_req_pool(self, *, extra_active_rows=0):
        pool = self.req_to_token_pool
        session_req_count = self.pool_stats_observer.session_held_req_count()
        if isinstance(pool, RequestTable):
            msg = self._row_state_violation(pool, session_req_count, extra_active_rows)
        else:
            msg = self._row_count_violation(pool, session_req_count, extra_active_rows)
        if msg is not None:
            self.reporter.report(Severity.LEAK, msg)

    @staticmethod
    def _row_state_violation(
        table: RequestTable, session_req_count: int, extra_active_rows: int = 0
    ) -> Optional[str]:
        """Idle, every row is FREE, PARKED by a session or HELD by a retained
        window, and PARKED + HELD is what sessions hold."""
        counts = {state.name: table.count(state) for state in RowState}
        problems = []
        if table.count(RowState.FREE) != len(table.free_slots):
            problems.append("FREE differs from the free list")
        if table.count(RowState.ACTIVE) != extra_active_rows:
            problems.append(
                "ACTIVE rows while idle"
                if extra_active_rows == 0
                else "ACTIVE rows differ from idle owners"
            )
        if (
            table.count(RowState.PARKED) + table.count(RowState.HELD)
            != session_req_count
        ):
            problems.append("PARKED + HELD differs from session_held")
        if not problems:
            return None
        return (
            "req_to_token_pool memory leak detected! "
            f"{'; '.join(problems)}: rows={counts}, "
            f"free_list={len(table.free_slots)}, session_held={session_req_count}\n"
        )

    @staticmethod
    def _row_count_violation(
        pool: ReqToTokenPool, session_req_count: int, extra_active_rows: int = 0
    ) -> Optional[str]:
        # Account for pre-alloc headroom whenever the pool has it. The decode
        # pool always does; with runtime P<->D role switching a prefill instance
        # may also hold a decode-flavored (pre-alloc) pool, so key off the pool
        # itself rather than the current role.
        req_total_size = pool.size + pool.pre_alloc_size
        if (
            len(pool.free_slots) + session_req_count + extra_active_rows
            == req_total_size
        ):
            return None
        return (
            "req_to_token_pool memory leak detected!"
            f"available_size={len(pool.free_slots)}, "
            f"session_held={session_req_count}, "
            f"total_size={pool.size}\n"
        )

    def _check_all_pools(
        self, ps: PoolStats, uncached: int = 0, *, window_uncached=None
    ) -> Tuple[bool, List[str]]:
        """Check memory invariant across all pools. Returns (has_leak, messages)."""
        has_leak = False
        messages = []

        full_leak, full_msg = self._check_full_pool(ps, uncached=uncached)
        has_leak |= full_leak
        messages.append(full_msg)

        for window in ps.windows:
            window_leak, window_msg = self._check_window_pool(
                window, uncached=(window_uncached or {}).get(window.sub_pool, 0)
            )
            has_leak |= window_leak
            messages.append(window_msg)

        if ps.is_hybrid_ssm and self.tree_cache.supports_mamba():
            mamba_leak, mamba_msg = self._check_mamba_pool(ps)
            has_leak |= mamba_leak
            messages.append(mamba_msg)

        return has_leak, messages

    def check_admitted(self, reqs: Iterable[Req]) -> None:
        """At admission from the waiting queue: no older step still carries the
        request. A request never re-enters the batch while one does, which is what
        lets `Scheduler.still_in_batch` look at the batch lists alone. Gated like
        the request-list check."""
        if not envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.get():
            return
        self._raise_if_any(
            {req for req in reqs if req.inflight_steps != 0},
            "Requests admitted while an older step still carries them",
        )

    def _check_request_lists(self, batch: ScheduleBatch) -> None:
        """At the launch of `batch`: each live request is in exactly one list,
        the one its `owner_list` names, and that list matches its state."""
        lists = self.get_request_lists()
        owners: Dict[Req, ListKind] = {}
        for kind, reqs in lists.items():
            for req in reqs:
                if req in owners:
                    self.reporter.report(
                        Severity.CORRUPTION,
                        f"Request {req.rid} is in both {owners[req].name} and {kind.name}",
                    )
                if req.owner_list is not reqs:
                    owner = req.owner_list
                    self.reporter.report(
                        Severity.CORRUPTION,
                        f"Request {req.rid} is in {kind.name} but owned by "
                        f"{None if owner is None else owner.kind.name}",
                    )
                owners[req] = kind

        chunked_req = self.get_chunked_req()

        def live(reqs: Iterable[Req]) -> Set[Req]:
            return {
                req for req in reqs if not req.finished() and req is not chunked_req
            }

        in_running_batch = {
            req for b in self.get_running_batches() if b is not None for req in b.reqs
        }
        in_step = {
            req for b in (batch, *self.get_pp_mbs()) if b is not None for req in b.reqs
        }
        running = set(lists.get(ListKind.DECODING, ()))

        self._raise_if_any(
            live(in_running_batch | in_step) - owners.keys(),
            "Requests held by a running batch or a step but in no list",
        )
        self._raise_if_any(
            in_running_batch & set(lists.get(ListKind.PREFILL_LAUNCHED, ())),
            "Requests in prefill_launched but in a running batch",
        )
        self._raise_if_any(
            live(in_running_batch) - running,
            "Requests in a running batch but not in running",
        )
        # Only a step in flight takes a running request out of every running
        # batch: a mixed step's decode row, or an overlap result that finishes it.
        self._raise_if_any(
            {req for req in running - in_running_batch if req.inflight_steps <= 0},
            "Requests in running but in no running batch or step",
        )

    def expect_output(self, req: Req) -> None:
        """Record that `req`, now kept by the scheduler, owes a final output and
        an exit through the retirer."""
        if envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.get():
            self.unended.add(req)

    def _check_ended_requests(self) -> None:
        """At idle, every request the scheduler kept is in a list (held, parked,
        deferred, offloading) or has sent its final output and exited through
        the retirer."""
        self.unended = {
            req for req in self.unended if req.send_via is None or req.exit_via is None
        }
        listed = {req for reqs in self.get_request_lists().values() for req in reqs}
        unlisted = self.unended - listed
        self._raise_if_any(
            {req for req in unlisted if req.send_via is None},
            "Requests in no list that never sent their final output",
        )
        self._raise_if_any(
            {req for req in unlisted if req.exit_via is None},
            "Requests in no list that never exited through the retirer",
        )

    def _check_listed_requests_unfinished(self) -> None:
        """At idle, no list but DEFERRED holds a finished request; a nonempty
        PD_RELEASING or PD_OFFLOADING keeps the scheduler from idling."""
        self._raise_if_any(
            {
                req
                for kind, reqs in self.get_request_lists().items()
                if kind is not ListKind.DEFERRED
                for req in reqs
                if req.finished()
            },
            "Requests finished but still in a list at idle",
        )

    def _check_batch_consistency(self, batch: ScheduleBatch) -> None:
        """A step is processed once, with the requests it was launched with."""
        launched = batch.launched_reqs or ()
        if len(batch.reqs) != len(launched) or any(
            req is not launched_req for req, launched_req in zip(batch.reqs, launched)
        ):
            self.reporter.report(
                Severity.CORRUPTION,
                f"Step processed with requests {[req.rid for req in batch.reqs]}, "
                f"launched with {[req.rid for req in launched]}",
            )
        uncounted = [req.rid for req in batch.reqs if req.inflight_steps <= 0]
        if uncounted:
            self.reporter.report(
                Severity.CORRUPTION,
                f"Requests processed by a step they were not launched in: {uncounted}",
            )

    def _check_tree_cache(self):
        ps = self.pool_stats_observer.get_pool_stats()
        if self.tree_cache.supports_prefix_sharing() and (
            (ps.windows and self.tree_cache.supports_swa())
            or (ps.is_hybrid_ssm and self.tree_cache.supports_mamba())
        ):
            self.tree_cache.sanity_check()


def create_scheduler_watchdog(
    scheduler: Scheduler, watchdog_timeout: float, soft: bool = False
) -> WatchdogRaw:
    def dump_info() -> str:
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            describe_registration_in_progress,
        )

        parts = []
        # Checked before is_initializing: CUDA graph capture registers too, and
        # only the soft watchdog runs that early.
        if (registration := describe_registration_in_progress()) is not None:
            parts.append(f"symmetric-memory registration in progress: {registration}")
        if not scheduler.is_initializing:
            checker = scheduler.invariant_checker
            # Diagnostics must not raise: use owners as reported, unvalidated.
            owners = tuple(checker.idle_pool_owners())
            ps = scheduler.pool_stats_observer.get_pool_stats()
            full_uncached, window_uncached = checker._uncached_for_owners(ps, owners)
            _, messages = checker._check_all_pools(
                ps, uncached=full_uncached, window_uncached=window_uncached
            )
            parts += [
                f"{scheduler.cur_batch_for_debug.batch_size()=}",
                f"{scheduler.cur_batch_for_debug.reqs=}",
                *messages,
            ]
        return "\n".join(parts)

    return WatchdogRaw(
        debug_name="Scheduler",
        # A step or a heartbeat while it waits (`Scheduler.feed_watchdog`).
        get_counter=lambda: (scheduler.forward_ct, scheduler.watchdog_heartbeats),
        is_active=lambda: (
            scheduler.is_initializing or scheduler.cur_batch_for_debug is not None
        ),
        watchdog_timeout=watchdog_timeout,
        soft=soft,
        dump_info=dump_info,
        before_crash=scheduler.dump_requests_before_crash,
    )
