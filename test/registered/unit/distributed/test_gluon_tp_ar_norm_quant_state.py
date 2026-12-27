"""CPU tests for the rank-agreement and capture bookkeeping of the Gluon TP
all-reduce + RMSNorm + FP8 quant backend.

The backend's setup and capture steps are collectives over four ranks. These
tests run the four ranks as threads against a fake ``all_gather_object`` and a
fake HIP runtime, so they can inject a failure on one rank and check that every
rank reaches the same verdict without a GPU. A rank that skips a collective
shows up as a broken barrier instead of a hang.
"""

import itertools
import threading
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators import gluon_tp_ar_norm_quant as G
from sglang.srt.distributed.device_communicators import hip_ipc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

WORLD = 4
CPU = torch.device("cpu")


class _Ranks:
    """Four ranks as threads sharing one fake collective."""

    def __init__(self):
        self._local = threading.local()
        self._cond = threading.Condition()
        self._steps = {}
        self._finished = set()
        self._run = 0

    def rank(self, group=None) -> int:
        return self._local.rank

    def world_size(self, group=None) -> int:
        return WORLD

    def all_gather_object(self, out, obj, group=None) -> None:
        step = self._local.step
        self._local.step += 1
        with self._cond:
            arrived = self._steps.setdefault((self._run, step), {})
            arrived[self.rank()] = obj
            self._cond.notify_all()
            while len(arrived) < WORLD:
                gone = (set(range(WORLD)) - set(arrived)) & self._finished
                if gone:
                    raise AssertionError(
                        f"rank(s) {sorted(gone)} never reached collective "
                        f"{step}; their peers would hang"
                    )
                if not self._cond.wait(timeout=30):
                    raise AssertionError(f"collective {step} timed out")
            for r in range(WORLD):
                out[r] = arrived[r]

    def run(self, fn):
        """Run ``fn(rank)`` on every rank; return results, exceptions included."""
        results = [None] * WORLD

        def body(r):
            self._local.rank = r
            self._local.step = 0
            try:
                results[r] = fn(r)
            except BaseException as exc:  # noqa: BLE001 - returned to the test
                results[r] = exc
            finally:
                with self._cond:
                    self._finished.add(r)
                    self._cond.notify_all()

        with self._cond:
            self._run += 1
            self._finished = set()
        threads = [threading.Thread(target=body, args=(r,)) for r in range(WORLD)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        return results


class _FakeHip:
    """Stands in for the HIP runtime: hands out handles, counts opens/closes."""

    def __init__(self, ranks: _Ranks):
        self._ranks = ranks
        self._bases = itertools.count(1)
        self._lock = threading.Lock()
        self.opened = {r: [] for r in range(WORLD)}
        self.closed = {r: [] for r in range(WORLD)}
        self.fail_open = None  # (rank, nth open on that rank)
        self.fail_export = None  # rank whose exports fail

    def get_address_range(self, ptr):
        if self.fail_export == self._ranks.rank():
            raise RuntimeError("injected export failure")
        return ptr, 1 << 20

    def get_ipc_handle(self, ptr):
        return f"{self._ranks.rank()}:{ptr.value}".encode()

    def open_ipc_handle(self, raw):
        r = self._ranks.rank()
        with self._lock:
            nth = len(self.opened[r]) + 1
            if self.fail_open == (r, nth):
                self.fail_open = None
                raise RuntimeError("injected open failure")
            base = next(self._bases) << 32
            self.opened[r].append(base)
        return base

    def close_ipc_handle(self, ptr):
        with self._lock:
            self.closed[self._ranks.rank()].append(ptr)

    def leaked(self):
        return {
            r: sorted(set(self.opened[r]) - set(self.closed[r])) for r in range(WORLD)
        }


class _Harness(CustomTestCase):
    def setUp(self):
        self.ranks = _Ranks()
        self.hip = _FakeHip(self.ranks)
        for target, attr, value in (
            (dist, "get_rank", self.ranks.rank),
            (dist, "get_world_size", self.ranks.world_size),
            (dist, "all_gather_object", self.ranks.all_gather_object),
            (hip_ipc, "HipRTLibrary", lambda: self.hip),
            (torch.cuda, "synchronize", lambda *a, **k: None),
            (G, "is_available", lambda world_size, device: True),
        ):
            patcher = mock.patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def create_states(self, capture_sites=8):
        states = self.ranks.run(
            lambda r: G.GluonTpArNormQuantState.create(
                None, CPU, max_rows=16, capture_sites=capture_sites
            )
        )
        for state in states:
            self.assertIsInstance(state, G.GluonTpArNormQuantState)
        return states

    def assert_nothing_leaked(self):
        self.assertEqual(self.hip.leaked(), {r: [] for r in range(WORLD)})


class TestSiteAllocator(CustomTestCase):
    def test_lowest_free_row_first_and_none_when_full(self):
        sites = G._SiteAllocator(4)
        self.assertEqual([sites.take() for _ in range(4)], [0, 1, 2, 3])
        self.assertIsNone(sites.take())
        self.assertEqual(sites.in_use, 4)

        sites.give_back([2, 0])
        self.assertEqual(sites.in_use, 2)
        self.assertEqual([sites.take(), sites.take()], [0, 2])
        self.assertIsNone(sites.take())


class TestSupportCheck(CustomTestCase):
    """The kernel reads dense row-major storage, so views must be declined."""

    def setUp(self):
        for attr, value in (
            ("_is_hip", True),
            ("_arch_is_gfx950", lambda device: True),
            ("_gluon_available", lambda: True),
        ):
            patcher = mock.patch.object(G, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def supported(self, hidden, residual, weight):
        return G.is_supported(hidden, residual, weight, G.EPS, G.TP_SIZE)

    def test_contiguous_inputs_are_supported(self):
        hidden = torch.zeros(2, G.HIDDEN_SIZE, dtype=torch.bfloat16)
        weight = torch.ones(G.HIDDEN_SIZE, dtype=torch.bfloat16)
        self.assertTrue(self.supported(hidden, hidden.clone(), weight))

    def test_padded_row_slices_are_declined(self):
        hidden = torch.zeros(2, G.HIDDEN_SIZE, dtype=torch.bfloat16)
        weight = torch.ones(G.HIDDEN_SIZE, dtype=torch.bfloat16)
        padded = torch.zeros(2, 2 * G.HIDDEN_SIZE, dtype=torch.bfloat16)
        view = padded[:, : G.HIDDEN_SIZE]
        self.assertEqual(view.shape, hidden.shape)
        self.assertFalse(self.supported(hidden, view, weight))
        self.assertFalse(self.supported(view, hidden, weight))
        self.assertTrue(self.supported(hidden, view.contiguous(), weight))

    def test_strided_weight_is_declined(self):
        hidden = torch.zeros(2, G.HIDDEN_SIZE, dtype=torch.bfloat16)
        wide = torch.ones(2 * G.HIDDEN_SIZE, dtype=torch.bfloat16)
        strided = wide[::2]
        self.assertEqual(strided.numel(), G.HIDDEN_SIZE)
        self.assertFalse(self.supported(hidden, hidden.clone(), strided))
        self.assertTrue(self.supported(hidden, hidden.clone(), strided.contiguous()))


class TestExchange(_Harness):
    def test_a_local_failure_is_raised_on_every_rank(self):
        def step(r):
            error = RuntimeError("boom") if r == 2 else None
            return hip_ipc.exchange(None, r, error, "the step")

        results = self.ranks.run(step)
        for result in results:
            self.assertIsInstance(result, hip_ipc.SharedSetupError)
            self.assertIn("rank(s) [2]", str(result))
            self.assertIn("boom", str(result))

    def test_values_come_back_in_rank_order(self):
        results = self.ranks.run(
            lambda r: hip_ipc.exchange(None, r * 10, None, "the step")
        )
        self.assertEqual(results, [[0, 10, 20, 30]] * WORLD)


class TestGroupSetup(_Harness):
    """Setup is a group decision: a state on every rank, or on none."""

    def test_every_rank_gets_a_state(self):
        states = self.create_states()
        # Three shared tensors, three peers each.
        self.assertEqual([len(self.hip.opened[r]) for r in range(WORLD)], [9] * WORLD)
        self.ranks.run(lambda r: states[r].close())
        self.assert_nothing_leaked()

    def _single_rank_open_failure(self, nth_open):
        self.hip.fail_open = (0, nth_open)
        states = self.ranks.run(
            lambda r: G.GluonTpArNormQuantState.create(None, CPU, max_rows=16)
        )
        self.assertEqual(states, [None] * WORLD)
        self.assert_nothing_leaked()
        # The group can still set up afterwards.
        states = self.create_states()
        self.ranks.run(lambda r: states[r].close())
        self.assert_nothing_leaked()

    def test_open_failure_on_the_first_tensor_disables_every_rank(self):
        self._single_rank_open_failure(nth_open=1)

    def test_open_failure_on_the_last_tensor_disables_every_rank(self):
        self._single_rank_open_failure(nth_open=7)

    def test_export_failure_on_one_rank_disables_every_rank(self):
        self.hip.fail_export = 3
        states = self.ranks.run(
            lambda r: G.GluonTpArNormQuantState.create(None, CPU, max_rows=16)
        )
        self.assertEqual(states, [None] * WORLD)
        self.assert_nothing_leaked()

    def test_local_failure_after_the_exchanges_disables_every_rank(self):
        """Three ranks finish construction; the fourth fails building its
        tables. Only the final agreement can tell the three to stand down."""

        def synchronize(*args, **kwargs):
            if self.ranks.rank() == 2:
                raise RuntimeError("injected failure after the exchanges")

        with mock.patch.object(torch.cuda, "synchronize", synchronize):
            states = self.ranks.run(
                lambda r: G.GluonTpArNormQuantState.create(None, CPU, max_rows=16)
            )
        self.assertEqual(states, [None] * WORLD)
        self.assert_nothing_leaked()

    def test_one_unavailable_rank_disables_every_rank_before_any_exchange(self):
        with mock.patch.object(
            G, "is_available", lambda world_size, device: self.ranks.rank() != 1
        ):
            states = self.ranks.run(
                lambda r: G.GluonTpArNormQuantState.create(None, CPU, max_rows=16)
            )
        self.assertEqual(states, [None] * WORLD)
        self.assertEqual(self.hip.opened, {r: [] for r in range(WORLD)})


class TestCapture(_Harness):
    def _capture(self, states, owner, counts):
        """One capture session; ``counts[r]`` sites recorded on rank r."""

        def session(r):
            state = states[r]
            state.begin_capture(owner=owner)
            sites = [
                state.record_site(torch.zeros(1, G.HIDDEN_SIZE))
                for _ in range(counts[r])
            ]
            state.finish_capture()
            return sites

        return self.ranks.run(session)

    def test_no_sites_on_any_rank_finishes(self):
        states = self.create_states()
        self.assertEqual(self._capture(states, None, [0] * WORLD), [[]] * WORLD)

    def test_a_rank_with_no_sites_still_reports_the_mismatch(self):
        states = self.create_states()
        opened_before = {r: list(v) for r, v in self.hip.opened.items()}
        results = self._capture(states, None, [0, 1, 1, 1])
        for result in results:
            self.assertIsInstance(result, hip_ipc.SharedSetupError)
            self.assertIn("[0, 1, 1, 1]", str(result))
        # Nothing mapped and no row kept for the failed session.
        self.assertEqual(self.hip.opened, opened_before)
        self.assertEqual([s.sites_in_use for s in states], [0] * WORLD)
        self.assertFalse(any(s.capturing for s in states))

    def test_every_rank_gets_the_same_rows(self):
        states = self.create_states()
        self.assertEqual(self._capture(states, None, [3] * WORLD), [[0, 1, 2]] * WORLD)
        self.assertEqual(self._capture(states, None, [2] * WORLD), [[3, 4]] * WORLD)

    def test_abort_returns_its_rows_and_keeps_the_committed_capture(self):
        states = self.create_states()
        committed = object()
        self._capture(states, committed, [3] * WORLD)
        tables = [s.capture_input_tables[:3].tolist() for s in states]

        def aborted(r):
            state = states[r]
            state.begin_capture(owner=object())
            for _ in range(4):
                state.record_site(torch.zeros(1, G.HIDDEN_SIZE))
            state.abort_capture()

        for _ in range(5):  # more aborted sites than the table holds
            self.ranks.run(aborted)
        self.assertEqual([s.sites_in_use for s in states], [3] * WORLD)

        # The retry reuses only the aborted rows.
        self.assertEqual(
            self._capture(states, object(), [4] * WORLD), [[3, 4, 5, 6]] * WORLD
        )
        for state, before in zip(states, tables):
            self.assertEqual(
                state.capture_input_tables[:3].tolist(),
                before,
                "the committed capture's rows changed",
            )

    def test_replacing_one_owner_reuses_its_rows_while_another_stays_live(self):
        states = self.create_states(capture_sites=8)
        keeper = object()
        self.assertEqual(self._capture(states, keeper, [2] * WORLD), [[0, 1]] * WORLD)
        keeper_rows = [s.capture_input_tables[:2].tolist() for s in states]

        runner = object()
        self._capture(states, runner, [5] * WORLD)
        # Replace the 5-site graph many times: cumulatively far past the 8 rows.
        for _ in range(20):
            released = self.ranks.run(lambda r: states[r].release_captures(runner))
            self.assertEqual(released, [5] * WORLD)
            self.assertEqual([s.sites_in_use for s in states], [2] * WORLD)
            runner = object()
            self.assertEqual(
                self._capture(states, runner, [5] * WORLD), [[2, 3, 4, 5, 6]] * WORLD
            )

        for state, before in zip(states, keeper_rows):
            self.assertEqual(state.capture_input_tables[:2].tolist(), before)
        # Only the live captures still hold mappings: 9 from setup, and one per
        # peer for each captured site (2 + 5).
        self.assertEqual(
            [len(v) for v in self.hip.leaked().values()], [9 + 3 * 7] * WORLD
        )

    def test_released_rows_are_nulled(self):
        states = self.create_states()
        runner = object()
        self._capture(states, runner, [2] * WORLD)
        for state in states:
            for row in state.capture_input_tables[:2].tolist():
                self.assertTrue(all(row), "a captured row has an unfilled pointer")
        self.ranks.run(lambda r: states[r].release_captures(runner))
        for state in states:
            self.assertFalse(any(itertools.chain(*state.capture_input_tables.tolist())))

    def test_releasing_an_unknown_owner_or_none_is_a_no_op(self):
        states = self.create_states()
        self._capture(states, None, [2] * WORLD)
        self.assertEqual(states[0].release_captures(object()), 0)
        self.assertEqual(states[0].release_captures(None), 0)
        self.assertEqual(states[0].sites_in_use, 2)

    def test_a_full_table_falls_back_instead_of_failing(self):
        states = self.create_states(capture_sites=2)
        self.assertEqual(
            self._capture(states, None, [3] * WORLD), [[0, 1, None]] * WORLD
        )
        self.assertEqual([s.sites_in_use for s in states], [2] * WORLD)

    def test_close_releases_every_mapping(self):
        states = self.create_states()
        self._capture(states, object(), [3] * WORLD)
        self._capture(states, None, [2] * WORLD)
        self.ranks.run(lambda r: states[r].close())
        self.assert_nothing_leaked()
        self.ranks.run(lambda r: states[r].close())  # idempotent
        self.assert_nothing_leaked()


if __name__ == "__main__":
    unittest.main()
