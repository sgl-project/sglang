"""Unified admission projects exact-length decodes: each runs to its end,
fewest tokens left first, in place of charging every decode at once.

- In a full-only pool, compare with static admission and check page rounding,
  headroom, and decodes past the clipped estimate.
- A request that starts decoding after the running batch is never credited.
- Over a pool with a window, whatever prefill admission admits runs to its end
  on the real allocator, with the scheduler's window retirement, without a
  failed take.
"""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from test_prefill_demand_agreement import (
    _AdderCase,
    _req,
    _storage,
    _tree_cache,
    _window_pool,
)

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.capacity import create_prefill_budget
from sglang.srt.mem_cache.kv.advance import retire_window_rows
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand, WindowRetirement
from sglang.srt.mem_cache.prefill_budget import (
    DecodeProjection,
    DecodingRequest,
    PrefillBudget,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PAGE, WINDOW, INTERVAL = 4, 8, 4
_ADMISSION = "sglang.srt.managers.scheduler_components.prefill_admission"


def setUpModule():
    # Decode allocates one row ahead and retires a window every INTERVAL rows,
    # as the simulation below retires it.
    patcher = patch(
        "sglang.srt.mem_cache.prefill_budget.window_retirement",
        return_value=WindowRetirement(0, 1, INTERVAL, shares_prefixes=False),
    )
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


def _tree(page=PAGE):
    """A tree that shares no prefix and holds nothing evictable."""
    tree = _tree_cache(WINDOW)
    tree.logical_page_size = page
    return tree


def _exact(rid, prompt, max_new_tokens, *, outputs=0, ignore_eos=True):
    req = _req(rid, prompt, max_new_tokens=max_new_tokens)
    req.origin_input_ids = list(range(prompt))
    req.output_ids = [0] * outputs
    req.sampling_params.ignore_eos = ignore_eos
    req.session = None
    req.decode_batch_idx = 0
    return req


def _adder(tree, allocator, running, ratio=1.0, page=PAGE):
    return PrefillAdder(
        page_size=page,
        tree_cache=tree,
        token_to_kv_pool_allocator=allocator,
        running_batch=SimpleNamespace(reqs=list(running)),
        new_token_ratio=ratio,
        rem_input_tokens=10**6,
        rem_chunk_tokens=None,
    )


def _admit_all(adder, candidates):
    """Offer ``candidates`` in order, as the scheduler does, until one is
    refused: the verdicts."""
    verdicts = []
    for req in candidates:
        verdicts.append(
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        )
        if verdicts[-1] != AddReqResult.CONTINUE:
            break
    return verdicts


class _Decoding:
    """Requests decoding on a real unified allocator: a token a step each,
    their window rows retired as the scheduler retires them
    (`retire_window_rows`, behind one row allocated ahead), every row taken
    and freed on the allocator. A take that fails is a budget that admitted
    more than the pool holds."""

    def __init__(self, allocator, window_size=WINDOW):
        self.allocator = allocator
        self.window_size = window_size
        (self.window,) = allocator.window_pool_names()
        self.pool = SimpleNamespace(
            req_to_token=torch.zeros(64, 2048, dtype=torch.int64)
        )
        self.live = {}

    def _grow(self, req, tokens) -> bool:
        kv = req.kv
        held = -(-kv.kv_allocated_len // PAGE) * PAGE
        need = -(-(kv.kv_allocated_len + tokens) // PAGE) * PAGE - held
        if need:
            ids = self.allocator.alloc(need)
            if ids is None:
                return False
            self.pool.req_to_token[kv.req_pool_idx, held : held + need] = ids
        kv.allocate_decode(tokens)
        return True

    def prefill(self, req) -> bool:
        """Place ``req``'s prompt and the output it holds rows for (all but
        its last token); it decodes from the next step."""
        used = {r.kv.req_pool_idx for r in self.live.values()}
        req.kv.req_pool_idx = next(i for i in range(64) if i not in used)
        if not req.output_ids:
            # The prefill samples the first token.
            req.output_ids.append(0)
        if not self._grow(req, len(req.origin_input_ids) + len(req.output_ids) - 1):
            return False
        self.live[id(req)] = req
        return True

    def advance(self, req) -> bool:
        """One decode step of ``req``: retire, take its row, sample."""
        if req.decode_batch_idx >= 1:
            retire_window_rows(
                req,
                req.kv.kv_allocated_len - 1,
                window_sub_pool=self.window,
                sliding_window_size=self.window_size,
                page_size=PAGE,
                req_to_token_pool=self.pool,
                token_to_kv_pool_allocator=self.allocator,
                supports_prefix_sharing=False,
                eviction_interval=INTERVAL,
                free_segment=lambda ids, start_pos: self.allocator.free_window(
                    self.window, ids
                ),
            )
        if not self._grow(req, 1):
            return False
        req.output_ids.append(0)
        req.decode_batch_idx += 1
        return True

    def step(self) -> bool:
        for req in list(self.live.values()):
            if not self.advance(req):
                return False
            if len(req.output_ids) >= req.sampling_params.max_new_tokens:
                self.finish(req)
        return True

    def finish(self, req):
        kv = req.kv
        held = -(-kv.kv_allocated_len // PAGE) * PAGE
        self.allocator.free(self.pool.req_to_token[kv.req_pool_idx, :held].clone())
        del self.live[id(req)]

    def run(self) -> bool:
        while self.live:
            if not self.step():
                return False
        return True


def _static_allocator(available, page):
    allocator = MagicMock()
    allocator.pools_share_memory = False
    allocator.has_window_pool = False
    allocator.available_size.return_value = available
    allocator.request_slot_reserve.return_value = 0
    allocator.page_size = page
    allocator.create_prefill_budget.side_effect = lambda tree, **kwargs: PrefillBudget(
        allocator, tree, **kwargs
    )
    return allocator


def _free(allocator, page):
    free = 0
    while allocator.admits(KVDemand(free + page, {}), evictable={}):
        free += page
    return free


def _run(allocator, page, prompt, outputs, left, rid, *, exact=True):
    """A running request holding its prompt and output in whole pages, with
    ``left`` tokens to decode; None when the pool cannot hold it."""
    held = -(-(prompt + outputs) // page) * page
    if allocator.alloc(held) is None:
        return None
    req = _exact(rid, held - outputs, outputs + left, outputs=outputs, ignore_eos=exact)
    req.kv.kv_allocated_len = held
    return req


def _verdicts(allocator, page, running, candidates, ratio=0.5, *, at_once=False):
    """The candidates a unified budget over ``allocator`` admits in order, and
    those a static budget of the same capacity admits. With ``at_once``, the
    unified budget charges every decode at once instead. The static budget's
    capacity gate (`PrefillBudget.has_capacity`) charges every decode at once,
    so it would stop a pass the projection lets go on: it is set aside."""
    free = _free(allocator, page)
    tree = _tree(page)
    admitted = []
    # Static admission is strict (`<`), the allocator's is not.
    for pool in (allocator, _static_allocator(free + 1, page)):
        for req in candidates:
            req.full_untruncated_fill_ids = list(req.origin_input_ids)
            req.extend_end = None
        with (
            patch(
                "sglang.srt.mem_cache.prefill_budget.decodes_exact_length",
                side_effect=lambda req: not at_once and req.sampling_params.ignore_eos,
            ),
            patch.object(PrefillBudget, "has_capacity", return_value=True),
        ):
            adder = _adder(tree, pool, running, ratio, page=page)
            _admit_all(adder, candidates)
        admitted.append([r.rid for r in adder.can_run_list])
    return admitted


class TestFullOnlyProjection(_AdderCase):
    """Compare the two admission paths across page and output sizes."""

    def _random_trials(self, seed, trials):
        rng = random.Random(seed)
        outcomes = set()
        for trial in range(trials):
            page = rng.choice((1, 4))
            storage = _storage(
                windows=(), full_tokens=rng.choice((96, 160, 256)), page_size=page
            )
            allocator = storage.allocator
            running = []
            for i in range(rng.randint(0, 5)):
                req = _run(
                    allocator,
                    page,
                    rng.randint(1, 40),
                    rng.randint(1, 30),
                    2 * rng.randint(0, 100),
                    f"r{i}",
                    exact=rng.random() < 0.75,
                )
                if req is None:
                    break
                running.append(req)
            candidates = [
                _exact(f"c{i}", rng.randint(1, 48), rng.randint(1, 200))
                for i in range(rng.randint(1, 3))
            ]
            # Independently enumerate every step. A running estimate stays
            # upfront unless its length is fixed. All arrivals here are whole.
            free = _free(allocator, page)
            exact = []
            upfront = 0
            for req in running:
                left = req.sampling_params.max_new_tokens - len(req.output_ids)
                if not req.sampling_params.ignore_eos:
                    upfront += 0.5 * min(
                        left, envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()
                    )
                elif left:
                    exact.append((left, req.kv.kv_allocated_len))
            expected = []
            for req in candidates:
                competing = bool(exact or upfront)
                prompt = len(req.origin_input_ids)
                upfront += -(-prompt // page) * page
                exact.append((req.sampling_params.max_new_tokens, prompt))
                peak = max(
                    sum(step + page if step <= left else -held for left, held in exact)
                    for step in range(max(left for left, _ in exact) + 1)
                )
                headroom = (
                    envs.SGLANG_DECODE_PROJECTION_HEADROOM.get() if competing else 1.0
                )
                if upfront + headroom * peak > free:
                    break
                expected.append(req.rid)
            adder = _adder(_tree(page), allocator, running, ratio=0.5, page=page)
            _admit_all(adder, candidates)
            self.assertEqual(
                [r.rid for r in adder.can_run_list], expected, f"trial {trial}"
            )
            outcomes.add(len(expected) == len(candidates))
        self.assertEqual(outcomes, {True, False})

    def test_admission_matches_each_decode_step(self):
        with (
            envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.override(64),
            patch(f"{_ADMISSION}.CLIP_MAX_NEW_TOKENS", 64),
        ):
            self._random_trials(0, 300)

    def test_headroom_preserves_lone_request_progress(self):
        with envs.SGLANG_DECODE_PROJECTION_HEADROOM.override(1.2):
            allocator = _window_pool(4096)
            limit = allocator.max_new_tokens_for_memory(
                20,
                64,
                token_capacity=allocator.size_full,
                sliding_window_size=WINDOW,
                chunk_size=16,
                prefill_retire_lag=0,
                eviction_interval=INTERVAL,
                decode_retire_lag=1,
                shares_prefixes=False,
            )
            self.assertEqual(limit, 64)
            self.assertTrue(self._runs_alone(allocator, 20, limit, ignore_eos=True))

    def test_headroom_scales_the_projection(self):
        with envs.SGLANG_DECODE_PROJECTION_HEADROOM.override(1.2):
            self._random_trials(1, 150)
            # Running 1000 left, a candidate of 64 tokens with 1000 left, 2200
            # free: all at once (2064) fits, but not at headroom 1.2.
            storage = _storage(windows=(), full_tokens=2400, page_size=1)
            running = [_run(storage.allocator, 1, 16, 1, 1000, "r")]
            self._fill_to(storage.allocator, 2200)
            unified, static = _verdicts(
                storage.allocator, 1, running, [_exact("c", 64, 1000)]
            )
            self.assertEqual((unified, static), ([], []))

    @staticmethod
    def _fill_to(allocator, free):
        allocator.alloc(_free(allocator, 1) - free)
        assert _free(allocator, 1) == free

    def test_exact_lengths_around_the_clip(self):
        """A running request and a candidate of 64 tokens, each ``left`` to
        decode, around the clip on the estimate (4096): the projection replaces
        the clipped charge, so a decode past the clip is charged in full."""
        for left in (4095, 4096, 4097, 8192):
            need = 64 + 2 * (left + 1)
            for free in (need - 70, need - 2, need - 1, need, need + 1, need + 64):
                with self.subTest(left=left, free=free):
                    storage = _storage(
                        windows=(), full_tokens=2 * left + 512, page_size=1
                    )
                    running = [_run(storage.allocator, 1, 16, 1, left, "r")]
                    self._fill_to(storage.allocator, free)
                    unified, static = _verdicts(
                        storage.allocator, 1, running, [_exact("c", 64, left)]
                    )
                    self.assertEqual(unified, ["c"] if free >= need else [])
                    self.assertEqual(static, ["c"] if free > need else [])

    def test_running_page_boundaries(self):
        """Every runner can require a fresh page on the same step."""
        storage = _storage(full_tokens=256, page_size=16)
        allocator = storage.allocator
        running = [_run(allocator, 16, 15, 1, 2, str(i)) for i in range(4)]
        allocator.alloc(_free(allocator, 16) - 32)
        budget = create_prefill_budget(allocator, _tree(16))
        budget.reserve_running(running, [2] * len(running))
        self.assertFalse(budget.has_capacity())

    def test_consecutive_admissions_each_need_the_projection(self):
        """Short running decodes and long candidates: charging every decode at
        once admits none of the candidates, the projection admits them all,
        one after another, as a static budget does."""
        storage = _storage(windows=(), full_tokens=2048, page_size=1)
        running = [
            _run(storage.allocator, 1, 300, 1, left, f"r{left}")
            for left in (10, 20, 30, 40)
        ]
        self._fill_to(storage.allocator, 400)
        candidates = [_exact(f"c{i}", 8, 300) for i in range(4)]
        unified, static = _verdicts(storage.allocator, 1, running, candidates)
        self.assertEqual(unified, ["c0", "c1", "c2", "c3"])
        self.assertEqual(static, unified)
        at_once, _ = _verdicts(storage.allocator, 1, running, candidates, at_once=True)
        self.assertEqual(at_once, [])


class TestDelayedStarters(_AdderCase):
    """A request admitted as a chunk, or into a pass that mixes decodes in,
    starts decoding after the running batch: the projection grows it with the
    others and credits none of its rows."""

    def _recorded(self, *, chunk=None, mixed=0):
        storage = _storage(windows=(), full_tokens=1024, page_size=1)
        running = [_run(storage.allocator, 1, 16, 1, 50, "r")]
        adder = PrefillAdder(
            page_size=1,
            tree_cache=_tree(1),
            token_to_kv_pool_allocator=storage.allocator,
            running_batch=SimpleNamespace(reqs=running),
            new_token_ratio=1.0,
            rem_input_tokens=10**6,
            rem_chunk_tokens=chunk,
            num_mixed_decode_tokens=mixed,
        )
        req = _exact("c", 64, 40)
        req.full_untruncated_fill_ids = list(req.origin_input_ids)
        _admit_all(adder, [req])
        self.assertEqual(adder.can_run_list, [req])
        return {r.tokens_left: r.decoding for r in adder.memory_budget._decodes}

    def test_only_a_whole_unmixed_prefill_decodes_in_step(self):
        self.assertEqual(self._recorded(), {50: True, 40: True})
        self.assertEqual(self._recorded(chunk=16), {50: True, 40: False})
        self.assertEqual(self._recorded(mixed=1), {50: True, 40: False})

    def test_the_projection_bounds_any_delayed_start(self):
        """Every request decoding in step, the others starting after any delay
        and possibly never freeing their rows: the rows held at every step stay
        within the projected peak."""
        rng = random.Random(3)
        for trial in range(300):
            requests = [
                DecodingRequest(
                    rng.randint(1, 60), rng.randint(0, 40), decoding=rng.random() < 0.6
                )
                for _ in range(rng.randint(1, 6))
            ]
            peak = DecodeProjection(
                requests, paged_input=0, reserve_tokens=1
            ).peak_tokens()
            for _ in range(10):
                delays = [0 if r.decoding else rng.randint(0, 80) for r in requests]
                horizon = max(d + r.tokens_left for r, d in zip(requests, delays)) + 2
                for step in range(horizon):
                    rows = 0
                    for r, d in zip(requests, delays):
                        grown = min(max(0, step - d), r.tokens_left)
                        if r.decoding and step >= r.tokens_left:
                            rows -= r.private_tokens
                        else:
                            rows += grown + 1
                    self.assertLessEqual(rows, peak, f"trial {trial}")


class TestWindowProjectionRunsToTheEnd(_AdderCase):
    """A scheduler loop over a pool with a window: each pass admits arrivals on
    a unified budget, then every request decodes a step. No take ever fails,
    and the projection admits what charging every decode at once refuses."""

    TRIALS, STEPS = 40, 150

    def _arrival(self, rng, rid, outputs=0):
        # Mostly exact lengths; an estimated one decodes all it may, which
        # ratio 1 charges at once.
        return _exact(
            rid,
            rng.randint(1, 48),
            rng.randint(2 + outputs, 200),
            outputs=outputs,
            ignore_eos=rng.random() < 0.85,
        )

    def _loop(self, rng, admit_pass):
        """Run a trial: ``admit_pass(sim, arrivals)`` admits from the head of
        ``arrivals`` and returns how many it admitted beyond charging at once."""
        tokens = rng.choice((192, 256, 384))
        storage = _storage(windows=(WINDOW,), full_tokens=tokens, window_tokens=tokens)
        sim = _Decoding(storage.allocator)
        arrivals = []
        relieved = 0
        for step in range(self.STEPS):
            while len(arrivals) < 4:
                arrivals.append(self._arrival(rng, f"q{step}-{len(arrivals)}"))
            relieved += admit_pass(storage, sim, arrivals)
            self.assertTrue(sim.step(), f"step {step}: a take failed")
        self.assertTrue(sim.run(), "draining: a take failed")
        return relieved

    def test_window_bound_past_the_estimate(self):
        """A long decode can grow past the clip before any window retires."""
        storage = _storage(windows=(128,), full_tokens=256, window_tokens=256)
        tree = _tree_cache(128)
        tree.logical_page_size = PAGE
        with (
            envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.override(8),
            patch(f"{_ADMISSION}.CLIP_MAX_NEW_TOKENS", 8),
        ):
            running = _run(storage.allocator, PAGE, 7, 1, 48, "running")
            adder = _adder(tree, storage.allocator, [running])
            budget = adder.memory_budget
            (window,) = budget.window_offsets
            self.assertGreaterEqual(budget.window_offsets[window], 48)
            before = budget.window_offsets[window]
            _admit_all(adder, [_exact("new", 8, 48)])
            self.assertEqual(len(adder.can_run_list), 1)
            self.assertGreaterEqual(budget.window_offsets[window] - before, 56)

    def test_zero_estimate_keeps_exact_window_growth(self):
        with (
            envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.override(0),
            patch(f"{_ADMISSION}.CLIP_MAX_NEW_TOKENS", 0),
        ):
            storage = _storage(windows=(128,), full_tokens=88, window_tokens=88)
            tree = _tree_cache(128)
            tree.logical_page_size = PAGE
            adder = _adder(tree, storage.allocator, [])
            _admit_all(adder, [_exact(str(i), 8, 48) for i in range(2)])
            self.assertEqual(len(adder.can_run_list), 1)
            sim = _Decoding(storage.allocator, window_size=128)
            self.assertGreaterEqual(adder.memory_budget.window_offsets[sim.window], 56)
            self.assertTrue(sim.prefill(adder.can_run_list[0]))
            self.assertTrue(sim.run())

    def test_decode_admission(self):
        """PD assigns the prompt now. Only the running batch frees rows."""
        rng = random.Random(2)
        tree = _tree()

        def admit_pass(storage, sim, arrivals):
            budget = create_prefill_budget(storage.allocator, tree)
            budget.reserve_running_decode(list(sim.live.values()), ratio=None)
            relieved = False
            for req in list(arrivals):
                # The whole prompt is present and the prefill samples one token.
                prompt = budget.ceil_paged_tokens(len(req.origin_input_ids))
                demand = budget.decode_reservation(
                    req, KVDemand(prompt, {sim.window: prompt})
                )
                if not budget.admits(demand, req=req):
                    break
                upfront = KVDemand(
                    budget.total_offset + demand.full_tokens,
                    {
                        sim.window: budget.window_offsets[sim.window]
                        + demand.window_tokens[sim.window]
                    },
                )
                relieved |= not storage.allocator.admits(upfront, evictable={})
                arrivals.remove(req)
                self.assertTrue(sim.prefill(req))
                budget.reserve_decode(req)
            return relieved

        relieved = sum(self._loop(rng, admit_pass) for _ in range(self.TRIALS))
        self.assertGreater(relieved, self.TRIALS)

    def test_prefill_admission(self):
        rng = random.Random(1)
        tree = _tree()

        def admit_pass(storage, sim, arrivals):
            running = list(sim.live.values())
            for req in arrivals:
                req.extend_end = None
            with patch(
                "sglang.srt.mem_cache.prefill_budget.decodes_exact_length",
                return_value=False,
            ):
                at_once = _adder(tree, storage.allocator, running)
                _admit_all(at_once, arrivals)
            for req in arrivals:
                req.extend_end = None
            adder = _adder(tree, storage.allocator, running)
            _admit_all(adder, arrivals)
            for req in adder.can_run_list:
                arrivals.remove(req)
                self.assertTrue(sim.prefill(req), "prefill: a take failed")
            return len(adder.can_run_list) > len(at_once.can_run_list)

        with (
            envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.override(64),
            patch(f"{_ADMISSION}.CLIP_MAX_NEW_TOKENS", 64),
        ):
            relieved = sum(self._loop(rng, admit_pass) for _ in range(self.TRIALS))
        self.assertGreater(relieved, self.TRIALS)


if __name__ == "__main__":
    unittest.main()
