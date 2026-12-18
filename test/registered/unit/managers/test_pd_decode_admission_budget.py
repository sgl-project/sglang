"""Over a shared memory, a PD decode server admits preallocations on a prefill
budget holding its pending work. The budget must hold exactly what the scalar
budgets counted from zero held beside each preallocation, so every admission
verdict is unchanged."""

import contextlib
import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from test_prefill_demand_agreement import _decode_queue, _storage, _tree_cache

from sglang.srt.disaggregation.utils import pre_alloc_fill_len
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import evictable_by_sub_pool
from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    KVDemand,
    WindowRetirement,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CLIP = 4096


def _req(rng, rid):
    prompt = rng.randint(1, 120)
    req = SimpleNamespace(
        rid=rid,
        origin_input_ids=[0] * prompt,
        output_ids=[0] * rng.randint(0, 40),
        sampling_params=SimpleNamespace(max_new_tokens=rng.randint(1, 300)),
        kv=ReqKvInfo(),
    )
    req.sampling_params.max_new_tokens += len(req.output_ids)
    return req


import types

from sglang.srt.mem_cache.allocator.swa import is_swa_req_ring
from sglang.test import frozen_pd_decode_admission as main_admission


def _bind_main(queue):
    """Bind the frozen scalar methods to the same queue so both budgets see
    the same requests and pool state. The shared budget uses separate methods."""
    for name in (
        "_window_aware_allocatable_token_budgets",
        "_allocatable_token_budgets",
        "_window_allocatable_token_budgets",
    ):
        setattr(queue, name, types.MethodType(getattr(main_admission, name), queue))
    # Select the shared-memory branch under the original method name.
    queue._budgets_count_from_zero = queue._admits_on_prefill_budget
    return queue


def _main_budgets(
    main,
    *,
    retractable_tokens,
    retractable_window_tokens,
    count_retracted,
    extra,
    restore,
):
    """Main's full and per-window count-from-zero budgets for a pass that has
    admitted ``extra`` requests and reserved ``restore`` HiCache rows, as
    `move_preallocated`/`allocate_host_staged` recompute them."""
    full = main._allocatable_token_budgets(
        retractable_tokens=retractable_tokens,
        count_retracted=count_retracted,
        extra_reserved_reqs=extra,
        hicache_reserved_tokens=restore,
    )
    windows = main._window_allocatable_token_budgets(
        retractable_tokens=retractable_tokens,
        retractable_window_tokens=retractable_window_tokens,
        count_retracted=count_retracted,
        extra_reserved_reqs=extra,
    )
    return full, windows


class TestAdmissionBudgetHoldsTheScalarReservations(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        # Window retirement prices request demands, which the pending terms
        # never read.
        patcher = patch(
            "sglang.srt.mem_cache.prefill_budget.window_retirement",
            return_value=WindowRetirement(0, 0, 1),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _state(self, rng):
        """A decode server's queues over a pool partly held, at random."""
        page = rng.choice((1, 4))
        windows = rng.choice(((), (8,), (8, 24)))
        storage = _storage(
            windows=windows,
            state=rng.random() < 0.3,
            full_tokens=(tokens := rng.choice((256, 1024))),
            window_tokens=tokens,
            page_size=page,
            max_reqs=16,
        )
        allocator = storage.allocator
        names = allocator.window_pool_names()
        for _ in range(rng.randint(0, 40)):
            ids = allocator.alloc(page)
            if ids is None:
                break
            # Each window binds only a tail's pages (page 1 takes no tail).
            for name in names if page > 1 else ():
                if rng.random() < 0.5:
                    allocator.free_window(name, ids)
        tree = _tree_cache()
        tree.full_evictable_size.return_value = rng.randint(0, 8) * page
        evictable = {name: rng.randint(0, allocator.held_units(name)) for name in names}
        tree.window_evictable_size.side_effect = evictable.__getitem__
        reqs = iter(_req(rng, f"r{i}") for i in range(10**6))
        prebuilt = [next(reqs) for _ in range(rng.choice((0, 0, 1, 3)))]
        running = [next(reqs) for _ in range(rng.randint(0, 5))]
        transferring = [
            SimpleNamespace(req=next(reqs), host_staged=rng.random() < 0.3)
            for _ in range(rng.randint(0, 3))
        ]
        q = _decode_queue(
            storage,
            tail_prealloc=page > 1 and bool(names),
            tree_cache=tree,
            num_reserved_decode_tokens=rng.choice((0, 5, 64, 512)),
            retracted_queue=[next(reqs) for _ in range(rng.randint(0, 3))],
            transfer_queue=SimpleNamespace(
                queue=SimpleNamespace(items=lambda: transferring)
            ),
            scheduler=SimpleNamespace(
                running_batch=SimpleNamespace(reqs=running),
                waiting_queue=[next(reqs) for _ in range(rng.randint(0, 3))],
                last_batch=SimpleNamespace(
                    reqs=prebuilt,
                    forward_mode=SimpleNamespace(is_prebuilt=lambda: bool(prebuilt)),
                ),
            ),
            _host_staged_admission_stats=None,
        )
        return q, reqs

    @contextlib.contextmanager
    def _radix(self, radix):
        with contextlib.ExitStack() as stack:
            for target, value in (
                ("get_memory", SimpleNamespace(disable_radix_cache=not radix)),
                (
                    "get_disagg",
                    SimpleNamespace(
                        disaggregation_decode_enable_radix_cache=radix,
                        disaggregation_decode_retraction_backup=None,
                    ),
                ),
            ):
                stack.enter_context(
                    patch(
                        f"sglang.srt.disaggregation.decode.{target}", return_value=value
                    )
                )
            yield

    def test_every_pending_term_and_verdict_matches(self):
        """In every state, the budget holds minus what main's frozen scalar
        budgets held, and `budget.admits` matches main's frozen `prealloc_fits`
        for the candidate demand, its window override, and the intake ceiling."""
        rng = random.Random(0)
        verdicts = set()
        for trial in range(300):
            q, reqs = self._state(rng)
            allocator = q.token_to_kv_pool_allocator
            # The shared-memory admission path never meets a per-request window
            # ring (that is a separate-pool allocator), so main's is_swa_req_ring
            # branch is dead here; the ported separate-pool tests cover it.
            self.assertFalse(is_swa_req_ring(allocator))
            names = allocator.window_pool_names()
            with self._radix(rng.random() < 0.5):
                transfer = rng.random() < 0.7
                running = q.scheduler.running_batch.reqs
                retractable = (
                    sum(len(r.origin_input_ids) + len(r.output_ids) for r in running)
                    if transfer
                    else None
                )
                retractable_windows = (
                    q._running_window_retractable_tokens()
                    if transfer and names
                    else None
                )
                extra = rng.randint(0, 3)
                restore = rng.choice((0, 0, 7, 64))
                budget = q._admission_budget(
                    count_retracted=transfer,
                    retractable_tokens=retractable,
                    retractable_window_tokens=retractable_windows,
                    extra_reserved_reqs=extra,
                    restore_tokens=restore,
                )
                full, windows = _main_budgets(
                    _bind_main(q),
                    retractable_tokens=retractable,
                    retractable_window_tokens=retractable_windows,
                    count_retracted=transfer,
                    extra=extra,
                    restore=restore,
                )
                at = (
                    f"trial {trial} transfer={transfer} extra={extra} restore={restore}"
                )
                self.assertEqual(budget.total_offset, -full, at)
                self.assertEqual(
                    budget.window_offsets, {n: -b for n, b in windows.items()}, at
                )
                evictable = evictable_by_sub_pool(q.tree_cache, allocator)
                tail_prealloc = q._uses_swa_tail_prealloc()
                for _ in range(4):
                    req = next(reqs)
                    demand = self._candidate_demand(
                        q, req, retractable or 0, tail_prealloc
                    )
                    fits = budget.admits(demand.checked(names))
                    self.assertEqual(
                        fits,
                        main_admission.prealloc_fits(
                            allocator,
                            demand,
                            evictable=evictable,
                            full_budget_tokens=full,
                            window_budget_tokens=windows,
                        ),
                        at,
                    )
                    verdicts.add(fits)
                    # The intake ceiling: the demand alone in an empty pool.
                    ceiling = q._prealloc_demand(
                        req,
                        q._prealloc_required(req)[0],
                        reserved=True,
                        state_slots=q._state_slots(req, DemandPurpose.CEILING),
                    )
                    with patch("sglang.srt.disaggregation.decode.prepare_abort"):
                        refused = q._check_if_req_exceed_kv_capacity(req)
                    self.assertEqual(
                        refused,
                        not allocator.admits(ceiling, empty_pool=True),
                        at,
                    )
        self.assertEqual(verdicts, {True, False})

    def _candidate_demand(self, q, req, retractable, tail_prealloc):
        """What the `move_preallocated` loop asks for a candidate: its full
        admission tokens, and (with tail preallocation) the window override that
        grows each window by the request's decode."""
        fill = pre_alloc_fill_len(req)
        take = q._required_alloc_tokens(fill_len=fill, prefix_len=0)
        window_override = None
        if tail_prealloc:
            _, window_required = q._prealloc_required(req)
            lens = q._window_tails(fill)
            max_new = min(req.sampling_params.max_new_tokens, CLIP)
            window_override = {
                name: max(required, lens[name] + max_new)
                for name, required in window_required.items()
            }
        return q._prealloc_demand(
            req,
            q._required_admission_tokens(req, take, 0, retractable),
            reserved=True,
            state_slots=q._pending_state_slots(req),
            window_tokens=window_override,
        )

    def test_the_move_preallocated_recompute_points_stay_equal(self):
        """Compare the budgets at the start of a pass and after each take.
        The full offset depends only on pending work. Window growth also
        depends on held and evictable rows, so compare at the same pool state."""
        verdicts = set()
        for seed in range(100):
            q, reqs = self._state(random.Random(seed))
            if seed >= 80:
                # A negative reserve on a prebuilt batch used to discount the
                # new request, admitting a take that could fail allocation.
                q.num_reserved_decode_tokens = -1
            allocator = q.token_to_kv_pool_allocator
            page = allocator.page_size
            names = allocator.window_pool_names()
            with self._radix(True):
                running = q.scheduler.running_batch.reqs
                rt = sum(len(r.origin_input_ids) + len(r.output_ids) for r in running)
                rw = q._running_window_retractable_tokens() if names else None
                tail_prealloc = q._uses_swa_tail_prealloc()
                restore = 0
                for extra in range(4):
                    budget = q._admission_budget(
                        count_retracted=True,
                        retractable_tokens=rt,
                        retractable_window_tokens=rw,
                        extra_reserved_reqs=extra,
                        restore_tokens=restore,
                    )
                    full, windows = _main_budgets(
                        _bind_main(q),
                        retractable_tokens=rt,
                        retractable_window_tokens=rw,
                        count_retracted=True,
                        extra=extra,
                        restore=restore,
                    )
                    at = f"seed {seed} extra {extra}"
                    # The scalar fit check clamps the final pending amounts.
                    self.assertEqual(budget.total_offset, max(0, -full), at)
                    self.assertEqual(
                        budget.window_offsets,
                        {n: max(0, -b) for n, b in windows.items()},
                        at,
                    )
                    req = next(reqs)
                    verdicts.add(
                        budget.admits(self._candidate_demand(q, req, rt, tail_prealloc))
                    )
                    if allocator.alloc(page) is None:
                        break
                    # Model a locked full page and one more pending restore
                    # before comparing the next pair of budgets.
                    q.tree_cache.full_evictable_size.return_value = max(
                        0, q.tree_cache.full_evictable_size() - page
                    )
                    restore += page
        self.assertEqual(verdicts, {True, False})

    def test_host_staged_reads_the_stats_cache(self):
        """`allocate_host_staged` reuses one budget across the transfer pass
        through `_host_staged_admission_stats`; it equals a fresh build and
        main's frozen budgets read from the same cache."""
        from sglang.srt.disaggregation.decode import _HostStagedAdmissionStats

        for seed in range(60):
            q, _ = self._state(random.Random(seed))
            names = q.token_to_kv_pool_allocator.window_pool_names()
            if not names:
                continue
            with self._radix(seed % 2 == 0):
                running = q.scheduler.running_batch.reqs
                rt = sum(len(r.origin_input_ids) + len(r.output_ids) for r in running)
                rw = q._running_window_retractable_tokens()
                live = q._admission_budget(
                    count_retracted=True,
                    retractable_tokens=rt,
                    retractable_window_tokens=rw,
                )
                q._host_staged_admission_stats = _HostStagedAdmissionStats()
                cached = q._admission_budget(
                    count_retracted=True,
                    retractable_tokens=rt,
                    retractable_window_tokens=rw,
                )
                self.assertEqual(cached.total_offset, live.total_offset, seed)
                self.assertEqual(cached.window_offsets, live.window_offsets, seed)
                if running:
                    # A running batch populates the window stats the pass reuses.
                    self.assertIsNotNone(
                        q._host_staged_admission_stats.max_window_req_tokens
                    )
                full, windows = _main_budgets(
                    _bind_main(q),
                    retractable_tokens=rt,
                    retractable_window_tokens=rw,
                    count_retracted=True,
                    extra=0,
                    restore=0,
                )
                self.assertEqual(cached.total_offset, -full, seed)
                self.assertEqual(
                    cached.window_offsets, {n: -b for n, b in windows.items()}, seed
                )

    def test_a_budget_answers_as_memory_changes_under_it(self):
        """A pass asks one budget again after a take or a prefix match changed
        memory under it: it answers as a fresh budget holding the same."""
        from sglang.srt.mem_cache.capacity import create_prefill_budget

        rng = random.Random(1)
        verdicts = set()
        for _ in range(20):
            q, reqs = self._state(rng)
            allocator = q.token_to_kv_pool_allocator
            with self._radix(False):
                budget = q._admission_budget(count_retracted=True)
                req = next(reqs)
                demand = q._prealloc_demand(
                    req, q._prealloc_required(req)[0], reserved=True
                )
                while True:
                    fresh = create_prefill_budget(allocator, q.tree_cache)
                    fresh.commit(KVDemand(budget.total_offset, budget.window_offsets))
                    fits = budget.admits(demand)
                    self.assertEqual(fits, fresh.admits(demand))
                    verdicts.add(fits)
                    q.tree_cache.full_evictable_size.return_value = 0
                    if allocator.alloc(allocator.page_size) is None:
                        break
        self.assertEqual(verdicts, {True, False})

    def test_separate_pool_keeps_signed_holds_and_restores_only_full(self):
        from sglang.test.separate_buffer_allocator_double import (
            separate_buffer_allocator_double,
        )

        storage = SimpleNamespace(
            allocator=separate_buffer_allocator_double(), requests=None
        )
        allocator = storage.allocator
        (window,) = allocator.window_pool_names()
        allocator.sub_pool_roles.return_value = ("full", (window,), None)
        allocator.full_available_size.return_value = 8
        allocator.window_capacity_and_available.return_value = (16, 8)
        storage.retained_window_lengths = lambda: {window: 16}
        q = _decode_queue(
            storage,
            tail_prealloc=True,
            tree_cache=_tree_cache(),
            num_reserved_decode_tokens=-2,
            retracted_queue=[],
            transfer_queue=SimpleNamespace(queue=SimpleNamespace(items=list)),
            scheduler=SimpleNamespace(
                running_batch=SimpleNamespace(reqs=[]),
                waiting_queue=[],
                enable_hisparse=False,
                last_batch=SimpleNamespace(
                    reqs=[object()],
                    forward_mode=SimpleNamespace(is_prebuilt=lambda: True),
                ),
            ),
            _storage=lambda: storage,
        )
        with self._radix(False):
            # The prebuilt batch contributes -2 to both limits. The three
            # restore rows leave only seven FULL rows and ten window rows.
            budget = q._admission_budget(count_retracted=True, restore_tokens=3)
            self.assertTrue(budget.admits(KVDemand(7, {window: 10})))
            self.assertFalse(budget.admits(KVDemand(8, {window: 10})))
            self.assertFalse(budget.admits(KVDemand(7, {window: 11})))

    def test_shared_preallocation_requires_budget_admission(self):
        """An eight-row take used to bypass a reservation that could not fit
        when passed directly to the scalar admission API on shared memory."""
        from sglang.srt.mem_cache.capacity import (
            admit_preallocation,
            create_prefill_budget,
        )

        storage = _storage(windows=(8,))
        allocator = storage.allocator
        tree = _tree_cache()
        q = _decode_queue(storage, tail_prealloc=True, tree_cache=tree)
        req = SimpleNamespace(origin_input_ids=[0] * 8, output_ids=[], kv=ReqKvInfo())
        (window,) = allocator.window_pool_names()
        take = KVDemand(8, {window: 8})
        admission = KVDemand(512, {window: 8})
        budget = create_prefill_budget(allocator, tree)
        self.assertTrue(q._admit_preallocation(req, take, state_slots=0, budget=budget))
        self.assertFalse(
            q._admit_preallocation(req, admission, state_slots=0, budget=budget)
        )
        with self.assertRaisesRegex(TypeError, "reclaim_for_prealloc"):
            admit_preallocation(
                tree,
                allocator,
                admission,
                take,
                evictable=evictable_by_sub_pool(tree, allocator),
                full_budget_tokens=0,
                window_budget_tokens={window: 0},
            )

    def test_resume_admits_the_same_requests(self):
        """Each resume is priced beside what the scalar budgets, recomputed
        after every take, held for the requests resumed before it."""
        outcomes = set()
        for seed in range(60):
            resumed = []
            for scalar in (False, True):
                q, reqs = self._state(random.Random(seed))
                q.retracted_queue += [next(reqs) for _ in range(4)]
                allocator = q.token_to_kv_pool_allocator
                page = allocator.page_size

                def take(req, *_):
                    allocator.alloc(-(-pre_alloc_fill_len(req) // page) * page)

                with contextlib.ExitStack() as stack:
                    stack.enter_context(self._radix(seed % 2 == 0))
                    for target in ("ensure_mamba_capacity", "restore_kv_cache", "move"):
                        stack.enter_context(
                            patch(f"sglang.srt.disaggregation.decode.{target}")
                        )
                    stack.enter_context(
                        patch(
                            "sglang.srt.disaggregation.decode.get_schedule",
                            return_value=SimpleNamespace(launches_before_result=False),
                        )
                    )
                    q._pre_alloc = take
                    q._reset_window_floors = MagicMock()
                    if scalar:
                        resumed.append(self._scalar_resume(q, take))
                    else:
                        resumed.append([r.rid for r in q.move_resumed([])])
            self.assertEqual(resumed[0], resumed[1], f"seed {seed}")
            outcomes.add(len(resumed[0]) < len(q.retracted_queue))
        self.assertEqual(outcomes, {True, False})

    def _scalar_resume(self, q, take):
        """`move_resumed` re-implemented on main's frozen budgets: admit each
        retracted request at `prealloc_fits` beside what the budgets, recomputed
        after each take, hold for the ones resumed before it."""
        from sglang.srt.mem_cache.capacity import reclaim_for_prealloc

        main = _bind_main(q)
        allocator = q.token_to_kv_pool_allocator

        def budgets(extra):
            return _main_budgets(
                main,
                retractable_tokens=None,
                retractable_window_tokens=None,
                count_retracted=False,
                extra=extra,
                restore=0,
            )

        full, windows = budgets(0)
        page = allocator.page_size
        resumed = []
        for req in q.retracted_queue:
            state_slots = q._pending_state_slots(req)
            demand = q._prealloc_demand(
                req,
                q._prealloc_required(req)[0],
                reserved=True,
                state_slots=state_slots,
            )
            rows = q._prealloc_demand(
                req,
                -(-pre_alloc_fill_len(req) // page) * page,
                reserved=False,
                state_slots=state_slots,
            )
            fits = main_admission.prealloc_fits(
                allocator,
                demand,
                evictable=evictable_by_sub_pool(q.tree_cache, allocator),
                full_budget_tokens=full,
                window_budget_tokens=windows,
            )
            if not fits:
                break
            if reclaim_for_prealloc(q.tree_cache, allocator, rows):
                break
            resumed.append(req.rid)
            take(req)
            full, windows = budgets(len(resumed))
        return resumed


if __name__ == "__main__":
    unittest.main()
