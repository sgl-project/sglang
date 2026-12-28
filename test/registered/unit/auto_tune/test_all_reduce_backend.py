"""Tests of the all-reduce worker: the bursts drop their first call and put the events on the host clock, a size gives
the rows with its precision error, the rows of all ranks are written once, a size the backend declines or fails on is
dropped on every rank, a non-finite output is reported with its input, and source the scan did not read is refused.
CPU only, the GPU, the timing and the process group are replaced:

    python3 test/registered/unit/auto_tune/test_all_reduce_backend.py
"""

import contextlib
import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from sglang.auto_tune import all_reduce_backends as backends
from sglang.auto_tune import all_reduce_worker as worker
from sglang.auto_tune.round import COLUMNS, csv_files, read_meta, read_notes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

BACKEND = "pkg.Comm"


def row(it, t0, t1):
    return {"iter": it, "device": "0", "size": 1024, "backend": BACKEND, "mode": "eager", "quant": "NONE",
            "t0": t0, "t1": t1, "precision_error": 0.0}  # fmt: skip


def timing_plan(**fields):
    settings = {"mode": "eager", "quant": "INT4", "n_iter": 5, "burst": 2, "n_warmup": 0,
                "ingraph_calls": 10, "spin_time": 500.0, "cycles_per_us": 2.0, "raw_dir": "raw"}  # fmt: skip
    return worker.TimingPlan(**{**settings, **fields})


def opener(method="all_reduce", **fields):
    """The ``ScannedParams`` of a class that offers ``method``."""
    return {"qualname": BACKEND, "method": method, "methods": (method,), "quant_suffix": "", "quant": "FP",
            "lift_cap": False, "cast_bf16_to_fp16": True, "quant_env": "", "cast_env": "", **fields}  # fmt: skip


class FakeBackend(backends.AllReduceBackend):
    """An adapter whose check and collective are the two given functions."""

    def __init__(self, call, check, capture):
        super().__init__(
            mock.Mock(spec=["close", "capture"], capture=capture), opener()
        )
        self._reduce_with, self._check_with = call, check

    def _check(self, tensor):
        return self._check_with(tensor)

    def _reduce(self, tensor):
        return self._reduce_with(tensor)


def backend(call=None, check=None, capture=None):
    return FakeBackend(
        call or (lambda tensor: tensor.clone()),
        check or (lambda tensor: None),
        capture,
    )


class FakeEvent:
    """A CUDA event on a GPU clock that advances 1 ms at every record."""

    clock_ms = 0.0

    def __init__(self, enable_timing=False):
        self.ms = None

    def record(self):
        FakeEvent.clock_ms += 1.0
        self.ms = FakeEvent.clock_ms

    def elapsed_time(self, other):
        return other.ms - self.ms


class BurstTest(CustomTestCase):
    def time_bursts(self, n_iter, burst, host_clock, cycles_per_us=2.0):
        with mock.patch.object(torch.cuda, "Event", FakeEvent), \
             mock.patch.object(torch.cuda, "_sleep") as sleep, \
             mock.patch.object(worker.time, "perf_counter", side_effect=host_clock):  # fmt: skip
            kept = worker.time_bursts(
                lambda: None, n_iter, burst, 500.0, cycles_per_us, lambda: None
            )
        return kept, sleep

    def test_the_first_call_of_every_burst_is_dropped_and_the_events_are_on_the_host_clock(
        self,
    ):
        # One host clock read per burst, before the anchor. The anchor, start and end of a call are
        # 1 ms apart, so the second call of a burst starts 3 ms and ends 4 ms after the anchor.
        kept, sleep = self.time_bursts(5, 2, [10.0, 20.0, 30.0])
        self.assertEqual(
            [it for it, _, _ in kept], [1, 3]
        )  # the burst of iteration 4 alone keeps nothing
        for (_, t0, t1), host in zip(kept, (10.0, 20.0)):
            self.assertAlmostEqual(t0, host + 0.003)
            self.assertAlmostEqual(t1, host + 0.004)
        self.assertEqual(sleep.call_args_list, [mock.call(1000)] * 3)


class CalibrationTest(CustomTestCase):
    """The spin count is doubled until the spin lasts the asked time, so the rate costs that time on any GPU."""

    def cycles_per_us(self, calibration_time, cycles_per_ms):
        spun = []

        class Clock(FakeEvent):
            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return spun[-1] / cycles_per_ms

        with mock.patch.object(torch.cuda, "Event", Clock), \
             mock.patch.object(torch.cuda, "_sleep", side_effect=spun.append):  # fmt: skip
            return worker._spin_cycles_per_us(calibration_time), spun

    def test_the_count_doubles_until_the_spin_is_long_enough_and_gives_the_rate(self):
        rate, spun = self.cycles_per_us(10.0, cycles_per_ms=1024.0)
        self.assertEqual(spun, [2**power for power in range(1, 15)])
        self.assertEqual(spun[-1] / 1024.0 >= 10.0, True)
        self.assertAlmostEqual(rate, 1024.0 / 1000)  # cycles per microsecond

    def test_a_slower_clock_needs_fewer_cycles_for_the_same_time(self):
        _, fast = self.cycles_per_us(10.0, cycles_per_ms=1e6)
        _, slow = self.cycles_per_us(10.0, cycles_per_ms=1e2)
        self.assertGreater(fast[-1], slow[-1])


class RunBackendTest(CustomTestCase):
    """One size on one rank: the precision of the timed path, the warm-up and the kept calls as rows."""

    KEPT = [(1, 1.0, 1.5), (3, 2.0, 2.5)]

    def run_backend(self, comm, mode="eager", n_warmup=0, **patches):
        events = []
        with mock.patch.object(worker.dist, "get_rank", return_value=0), \
             mock.patch.object(worker.dist, "all_reduce"), \
             mock.patch.object(worker, "_visible_device", return_value="3"), \
             mock.patch.object(worker, "report_nonfinite") as report, \
             mock.patch.object(worker, "time_bursts", return_value=self.KEPT) as bursts:  # fmt: skip
            rows = worker.run_backend(
                timing=timing_plan(mode=mode, n_warmup=n_warmup),
                backend=comm,
                device=torch.device("cpu"),
                size=8,
                barrier=lambda: events.append("barrier"),
            )
        return rows, report, bursts

    def test_a_size_gives_one_row_per_kept_call_with_the_design_columns(self):
        rows, report, bursts = self.run_backend(backend())
        self.assertEqual([r["iter"] for r in rows], [1, 3])
        self.assertEqual(
            rows[0],
            {"iter": 1, "device": "3", "size": 8, "backend": BACKEND, "mode": "eager", "quant": "INT4",
             "t0": 1.0, "t1": 1.5, "precision_error": 0.0},
        )  # fmt: skip
        timed = bursts.call_args.kwargs
        self.assertEqual(
            (timed["n_iter"], timed["burst"], timed["spin_time"]), (5, 2, 500.0)
        )
        report.assert_not_called()

    def test_the_warmup_calls_run_before_the_timed_ones(self):
        calls = []
        self.run_backend(
            backend(call=lambda tensor: calls.append(1) or tensor.clone()), n_warmup=3
        )
        self.assertEqual(len(calls), 1 + 3)  # the precision check, then the warm-up

    def test_the_precision_error_is_the_relative_error_against_the_float32_reference(
        self,
    ):
        rows, _, _ = self.run_backend(backend(call=lambda tensor: tensor * 1.01))
        self.assertAlmostEqual(rows[0]["precision_error"], 0.01, places=2)

    def test_a_non_finite_output_is_infinite_and_reported(self):
        rows, report, _ = self.run_backend(
            backend(call=lambda tensor: tensor * float("nan"))
        )
        self.assertEqual(rows[0]["precision_error"], float("inf"))
        report.assert_called_once()
        self.assertEqual(report.call_args.args[3], "eager")

    def test_a_backend_that_reduces_into_its_input_is_timed_on_a_copy_of_it(self):
        seen = []

        def in_place(tensor):
            seen.append(float(tensor.view(-1)[0]))
            tensor.mul_(2)
            return tensor

        self.run_backend(backend(call=in_place), n_warmup=2)
        # Every call saw the same input: without a copy of its own, each would have read the one before it doubled.
        self.assertEqual(len(seen), 3)
        self.assertEqual(len(set(seen)), 1)

    def test_a_call_that_returns_nothing_raises_naming_the_backend(self):
        with self.assertRaises(RuntimeError) as raised:
            self.run_backend(backend(call=lambda tensor: None))
        self.assertIn(BACKEND, str(raised.exception))

    def test_in_graph_mode_the_larger_of_the_two_errors_is_the_row_error_and_a_replay_is_one_call(
        self,
    ):
        graph = mock.Mock()
        with mock.patch.object(worker, "capture_graph", return_value=(graph, torch.zeros(4))) as capture, \
             mock.patch.object(worker, "graph_error", return_value=(0.25, "")):  # fmt: skip
            rows, _, bursts = self.run_backend(backend(), mode="graph", n_warmup=2)
        self.assertEqual({r["precision_error"] for r in rows}, {0.25})
        inps = capture.call_args.args[2]
        self.assertEqual(len(inps), 10)  # ingraph_calls
        self.assertEqual(len({x.data_ptr() for x in inps}), 10)  # distinct buffers
        self.assertEqual(
            graph.replay.call_count, 2
        )  # the warm-up replays, none of them timed
        self.assertIs(bursts.call_args.kwargs["call"], graph.replay)


class TimeSizeTest(CustomTestCase):
    """A size the backend declines, or that fails on any rank, is dropped on every rank."""

    def time_size(self, comm, agreed=(True, True), run=None):
        run = run or mock.Mock(return_value=[row(1, 1.0, 1.5)])
        with mock.patch.object(worker, "agree", side_effect=list(agreed)) as agree, \
             mock.patch.object(worker, "run_backend", run), \
             mock.patch.object(worker.torch.cuda, "synchronize"), \
             mock.patch.object(worker.torch.cuda, "empty_cache"), \
             mock.patch.object(worker.dist, "get_rank", return_value=1), \
             contextlib.redirect_stdout(io.StringIO()):  # fmt: skip
            rows = worker.time_size(
                timing=timing_plan(quant="NONE", n_iter=4, ingraph_calls=1),
                backend=comm,
                device=torch.device("cpu"),
                size=1024,
                barrier=lambda: None,
                group=None,
            )
        return rows, run, agree

    def test_a_size_every_rank_accepts_is_timed(self):
        rows, run, _ = self.time_size(backend())
        self.assertEqual(len(rows), 1)
        run.assert_called_once()

    def test_a_size_the_backend_declines_is_not_timed(self):
        rows, run, agree = self.time_size(
            backend(check=lambda t: "too small"), agreed=(False,)
        )
        self.assertEqual(rows, [])
        run.assert_not_called()
        self.assertFalse(agree.call_args_list[0].args[0])

    def test_a_check_that_raises_is_a_reason_and_not_an_exception(self):
        def check(tensor):
            raise RuntimeError("boom")

        rows, run, agree = self.time_size(backend(check=check), agreed=(False,))
        self.assertEqual(rows, [])
        run.assert_not_called()

    def test_a_size_that_raised_on_this_rank_or_on_another_has_no_rows(self):
        failing = mock.Mock(side_effect=RuntimeError("boom"))
        rows, _, agree = self.time_size(backend(), agreed=(True, False), run=failing)
        self.assertEqual(rows, [])
        self.assertFalse(agree.call_args_list[1].args[0])
        rows, _, _ = self.time_size(
            backend(), agreed=(True, False)
        )  # another rank raised
        self.assertEqual(rows, [])


class MainTest(CustomTestCase):
    """One process: open the backend, time every size, gather the rows of the ranks, write once."""

    PLAN = {BACKEND: {"opener": "scanned", "params": {"qualname": BACKEND}}}

    def run_main(
        self,
        tmp,
        sizes_rows,
        opened=True,
        collect_error=None,
        unscanned="",
        mode="eager",
        capture=None,
    ):
        def gather(out, local, group=None):
            out[:] = [local, local]

        collect = (
            {"side_effect": collect_error}
            if collect_error
            else {"return_value": {"tp_size": "2"}}
        )
        comm = backend(capture=capture) if opened else None
        printed = io.StringIO()
        argv = ["--reduce-backend", BACKEND, "--sizes", "1024", "--timeout", "0", "--raw-results-dir", tmp,
                "--round", "2", "--mode", mode, "--sglang-dir", "s"]  # fmt: skip
        env = {"RANK": "0", "WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        with mock.patch.dict(os.environ, env), \
             mock.patch.object(worker.torch.cuda, "set_device"), \
             mock.patch.object(worker.torch.cuda, "synchronize"), \
             mock.patch.object(worker.dist, "init_process_group"), \
             mock.patch.object(worker.dist, "new_group"), \
             mock.patch.object(worker.dist, "barrier"), \
             mock.patch.object(worker.dist, "destroy_process_group"), \
             mock.patch.object(worker.dist, "all_gather_object", side_effect=gather), \
             mock.patch.object(worker, "unscanned_source", return_value=unscanned), \
             mock.patch.object(worker, "plan_scanned_backends", return_value=self.PLAN), \
             mock.patch.object(worker, "open_backend", return_value=(comm, "disabled=True")), \
             mock.patch.object(worker, "_spin_cycles_per_us", return_value=2.0), \
             mock.patch.object(worker, "time_size", return_value=sizes_rows), \
             mock.patch.object(worker, "collect_meta", **collect), \
             contextlib.redirect_stdout(printed):  # fmt: skip
            worker.main(argv)
        return sorted(csv_files([tmp])), printed.getvalue()

    def test_the_rows_of_every_rank_are_one_csv_with_its_meta_file_and_the_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            files, _ = self.run_main(tmp, [row(1, 1.0, 1.5), row(3, 2.0, 2.5)])
            self.assertEqual(len(files), 1)
            with open(files[0][2], newline="") as fh:
                reader = csv.DictReader(fh)
                rows = list(reader)
                self.assertEqual(tuple(reader.fieldnames), COLUMNS)
            self.assertEqual(len(rows), 2 * 2)
            self.assertEqual({written["round"] for written in rows}, {"2"})
            # The opener goes with the setup, so the server can open the champion the same way.
            self.assertEqual(
                read_meta(files[0][2]),
                {"tp_size": "2", "opener": {"qualname": BACKEND}},
            )

    def test_a_graph_run_says_whether_the_class_captured_in_a_scope_of_its_own(self):
        for capture, meta, said in (
            (contextlib.nullcontext, "own", "own capture()"),
            (None, "none", "captured plainly"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                files, printed = self.run_main(
                    tmp, [row(1, 1.0, 1.5)], mode="graph", capture=capture
                )
                self.assertEqual(read_meta(files[0][2])["capture"], meta)
                self.assertIn(said, printed)

    def test_an_eager_run_says_nothing_about_a_capture_it_never_made(self):
        with tempfile.TemporaryDirectory() as tmp:
            files, printed = self.run_main(tmp, [row(1, 1.0, 1.5)])
            self.assertNotIn("capture", read_meta(files[0][2]))
            self.assertNotIn("capture", printed)

    def test_a_backend_that_declines_every_size_writes_nothing_and_is_noted(self):
        with tempfile.TemporaryDirectory() as tmp:
            files, _ = self.run_main(tmp, [])
            self.assertEqual(files, [])
            self.assertEqual(
                [(n["backend"], n["mode"], n["stage"]) for n in read_notes([tmp])],
                [(BACKEND, "eager", "declined every size")],
            )

    def test_a_setup_that_cannot_be_collected_leaves_no_csv_without_its_meta_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self.run_main(
                    tmp, [row(1, 1.0, 1.5)], collect_error=RuntimeError("no gpu")
                )
            self.assertEqual(sorted(csv_files([tmp])), [])

    def test_a_backend_that_cannot_be_opened_is_a_note_and_a_skip_not_a_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            files, printed = self.run_main(tmp, [row(1, 1.0, 1.5)], opened=False)
            self.assertEqual(files, [])
            self.assertIn("could not be opened here, disabled=True", printed)
            notes = read_notes([tmp])
            self.assertEqual(
                [(n["stage"], n["reason"]) for n in notes],
                [("not opened", "disabled=True")],
            )

    def test_source_the_scan_did_not_read_is_refused_before_anything_is_timed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as caught:
                self.run_main(
                    tmp, [row(1, 1.0, 1.5)], unscanned="aiter imports from elsewhere"
                )
            self.assertIn("cannot be guaranteed correct", str(caught.exception))
            self.assertEqual(sorted(csv_files([tmp])), [])


class ReadFactsTest(CustomTestCase):
    """Every field is set once from the communicator, so nothing later asks it what it has."""

    class Bare:
        def all_reduce(self, tensor):
            return tensor

    class Declared:
        min_bytes = 4096
        disabled = False

        def preload(self, payload_range):
            pass

        def close(self):
            pass

    def _params(self, method="all_reduce", **overrides):
        base = {
            "qualname": "fake.Comm",
            "method": method,
            "methods": (method,),
            "quant_suffix": "",
            "quant": "FP",
            "lift_cap": False,
            "cast_bf16_to_fp16": True,
            "quant_env": "",
            "cast_env": "",
        }
        base.update(overrides)
        return base

    def test_a_class_that_declares_nothing_gets_the_values_its_caller_assumes(self):
        opened = backends.PlainARBackend(self.Bare(), self._params())
        self.assertFalse(opened.has_own_capture)
        self.assertIsNone(opened.check(torch.zeros(4)))
        opened.close()

    class Destroys:
        torn_down = False

        def destroy(self):
            type(self).torn_down = True

    def test_a_class_that_tears_down_under_destroy_is_closed_by_it(self):
        backends.PlainARBackend(self.Destroys(), self._params()).close()
        self.assertTrue(self.Destroys.torn_down)

    def test_a_class_that_declares_them_is_read_and_not_defaulted(self):
        opened = backends.AiterOpsFlydsl(self.Declared(), self._params("quant"))
        self.assertEqual(opened._floor, 4096)
        self.assertTrue(opened._has_preload)
        self.assertEqual(
            backends.AllReduceBackend.unavailable_reason(self.Declared()), ""
        )

    def test_only_a_class_that_keeps_a_state_scope_has_one_to_enter(self):
        bare = backends.PlainARBackend(self.Bare(), self._params())
        self.assertIsNone(bare._enable)
        state = backends.PlainARBackend(
            OpenBackendTest.StateComm(None, None), self._params()
        )
        self.assertIsNotNone(state._enable)
        with state.scope():
            pass


class PcieBackendTest(CustomTestCase):
    """The PCIe IPC class gets the buffer as one row: it declines anything with fewer than two dimensions."""

    class Comm:
        def __init__(self, accepts=True):
            self.accepts = accepts
            self.offered = []

        def should_pcie_ipc_ar(self, tensor):
            self.offered.append(tuple(tensor.shape))
            return self.accepts and tensor.dim() >= 2

        def pcie_ipc_all_reduce(self, tensor):
            return tensor * 2

    def _params(self):
        return {
            "qualname": "fake.Pcie",
            "method": "pcie_ipc_all_reduce",
            "methods": ("pcie_ipc_all_reduce",),
            "quant_suffix": "",
            "quant": "FP",
            "lift_cap": False,
            "cast_bf16_to_fp16": False,
            "quant_env": "",
            "cast_env": "",
        }

    def test_the_buffer_is_offered_and_returned_in_the_shape_it_came_in(self):
        comm = self.Comm()
        opened = backends.PcieIpcBackend(comm, self._params())
        inp = torch.ones(8)
        self.assertIsNone(opened.check(inp))
        self.assertEqual(comm.offered, [(1, 8)])
        out = opened.call(inp)
        self.assertEqual(out.shape, inp.shape)
        self.assertTrue(torch.equal(out, inp * 2))

    def test_a_declined_size_names_the_check_that_declined_it(self):
        why = backends.PcieIpcBackend(self.Comm(accepts=False), self._params()).check(
            torch.ones(8)
        )
        self.assertIn("should_pcie_ipc_ar", why)


class FlyBackendTest(CustomTestCase):
    """The FlyDSL class allocates its own output, so the opener passes the buffer through untouched."""

    class Comm:
        def __init__(self, accepts=True):
            self.accepts = accepts
            self.offered = []

        def should_fly_ar(self, tensor):
            self.offered.append(tuple(tensor.shape))
            return self.accepts

        def fly_ar(self, tensor):
            return tensor * 2

    def _params(self):
        return {
            "qualname": "fake.Fly",
            "method": "fly_ar",
            "methods": ("fly_ar",),
            "quant_suffix": "",
            "quant": "INT4",
            "lift_cap": False,
            "cast_bf16_to_fp16": False,
            "quant_env": "",
            "cast_env": "",
        }

    def test_the_buffer_is_offered_and_reduced_as_it_came_in(self):
        comm = self.Comm()
        opened = backends.FlyDSLBackend(comm, self._params())
        inp = torch.ones(8)
        self.assertIsNone(opened.check(inp))
        self.assertEqual(comm.offered, [(8,)])
        self.assertTrue(torch.equal(opened.call(inp), inp * 2))

    def test_a_declined_size_names_the_check_that_declined_it(self):
        why = backends.FlyDSLBackend(self.Comm(accepts=False), self._params()).check(
            torch.ones(8)
        )
        self.assertIn("should_fly_ar", why)


class QuantBackendTest(CustomTestCase):
    """The quantized class offers no predicate, so only the floor it declares itself keeps a size out."""

    class Comm:
        min_bytes = 64

        def __init__(self):
            self.preloaded = None

        def preload(self, payload_range):
            self.preloaded = payload_range

        def allreduce(self, inp, out):
            out.copy_(inp * 2)

    def open(self):
        comm = self.Comm()
        params = {
            "qualname": "fake.Quant",
            "method": "allreduce",
            "methods": ("allreduce",),
            "quant_suffix": "INT4",
            "quant": "INT4",
            "lift_cap": False,
            "cast_bf16_to_fp16": False,
            "quant_env": "",
            "cast_env": "",
        }
        return comm, backends.AiterOpsFlydsl(comm, params)

    def test_only_a_bf16_payload_over_the_declared_floor_is_taken(self):
        _, opened = self.open()
        why = opened.check(torch.ones(16, dtype=torch.bfloat16))
        self.assertEqual(why, "32B is below the 64B floor the class declares")
        self.assertIsNone(opened.check(torch.ones(32, dtype=torch.bfloat16)))
        self.assertIsNotNone(opened.check(torch.ones(16, dtype=torch.float32)))

    def test_without_sizes_every_payload_is_compiled(self):
        comm, opened = self.open()
        comm.preload = mock.Mock()
        with mock.patch.object(torch.cuda, "synchronize"):
            opened.prepare()
        comm.preload.assert_called_once_with()

    def test_the_output_is_a_fresh_tensor_and_the_input_is_left_alone(self):
        _, opened = self.open()
        inp = torch.ones(32, dtype=torch.bfloat16)
        out = opened.call(inp)
        self.assertTrue(torch.equal(out, inp * 2))
        self.assertTrue(torch.equal(inp, torch.ones_like(inp)))

    def test_preload_covers_the_sizes_that_clear_the_floor(self):
        comm, opened = self.open()
        with mock.patch.object(torch.cuda, "synchronize"):
            opened.prepare([32, 64, 4096])
        self.assertEqual(comm.preloaded, (64, 4096))


class CustomBackendTest(CustomTestCase):
    """Past its cap the class decides twice: about the tensor, and about a 16B head of it that no cap can reject."""

    class Comm:
        def __init__(self, cap, pool=1024):
            self.cap = cap
            self.buffer = torch.empty(pool, dtype=torch.uint8)
            self.asked = []

        def should_custom_ar(self, tensor):
            nbytes = tensor.numel() * tensor.element_size()
            self.asked.append(nbytes)
            return tensor.dtype is torch.bfloat16 and nbytes <= self.cap

        def custom_all_reduce(self, tensor):
            return tensor

        def _all_reduce_impl(self, tensor, registered):
            return tensor * 2

    def open(self, cap, lift_cap, pool=1024):
        comm = self.Comm(cap, pool)
        params = {
            "qualname": "fake.Custom",
            "method": "custom_all_reduce",
            "methods": ("custom_all_reduce",),
            "quant_suffix": "",
            "quant": "FP",
            "lift_cap": lift_cap,
            "cast_bf16_to_fp16": False,
            "quant_env": "",
            "cast_env": "",
        }
        return comm, backends.CustomARBackend(comm, params)

    def test_a_size_within_the_cap_is_asked_once_and_runs_the_capped_call(self):
        comm, opened = self.open(cap=64, lift_cap=True)
        inp = torch.ones(8, dtype=torch.bfloat16)
        self.assertIsNone(opened.check(inp))
        self.assertEqual(comm.asked, [16])
        self.assertTrue(torch.equal(opened.call(inp), inp))

    def test_a_size_past_the_cap_is_skipped_unless_the_cap_is_lifted(self):
        _, opened = self.open(cap=16, lift_cap=False)
        why = opened.check(torch.ones(16, dtype=torch.bfloat16))
        self.assertEqual(why, "32B of torch.bfloat16 was declined by should_custom_ar")

    def test_a_lifted_cap_runs_the_past_cap_call_when_only_the_size_was_in_the_way(
        self,
    ):
        comm, opened = self.open(cap=16, lift_cap=True)
        inp = torch.ones(16, dtype=torch.bfloat16)
        self.assertIsNone(opened.check(inp))
        self.assertEqual(comm.asked, [32, 16])
        self.assertTrue(torch.equal(opened.call(inp), inp * 2))

    def test_the_head_of_a_batch_is_16_bytes_and_not_its_first_rows(self):
        comm, opened = self.open(cap=16, lift_cap=True)
        self.assertIsNone(opened.check(torch.ones(2, 16, dtype=torch.bfloat16)))
        self.assertEqual(comm.asked, [64, 16])

    def test_a_payload_larger_than_the_pool_is_kept_out_because_it_would_segfault(self):
        _, opened = self.open(cap=16, lift_cap=True, pool=32)
        why = opened.check(torch.ones(32, dtype=torch.bfloat16))
        self.assertEqual(
            why, "64B does not fit the 32B pool a past-cap call copies through"
        )

    def test_a_lifted_cap_still_skips_what_was_declined_for_another_reason(self):
        _, opened = self.open(cap=16, lift_cap=True)
        why = opened.check(torch.ones(8, dtype=torch.float32))
        self.assertTrue(
            why.endswith("declined by should_custom_ar, and not for its size")
        )


class OpenBackendTest(CustomTestCase):
    """The class the scan named is imported, built and wrapped by the collective it offers."""

    # The two spellings of each setting. The scan reports the pair the class's own module reads.
    QR_ENV = (
        "ROCM_QUICK_REDUCE_QUANTIZATION",
        "AITER_QUICK_REDUCE_QUANTIZATION",
        "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16",
        "AITER_QUICK_REDUCE_CAST_BF16_TO_FP16",
    )
    # Every variable an opener may set, so a test can show which ones it left alone.
    ENV = (*QR_ENV, "AITER_FLY_AR")

    class Comm:
        seen_env: dict = {}
        disabled = False

        def __init__(self, group, device):
            type(self).seen_env = {
                name: os.environ.get(name) for name in OpenBackendTest.ENV
            }

        def all_reduce(self, tensor):
            return tensor

        def quick_all_reduce(self, tensor):
            return tensor

        def should_quick_allreduce(self, tensor):
            return True

        def should_fly_ar(self, tensor):
            return True

        def fly_ar(self, tensor):
            return tensor

    class StateComm:
        """The PyMscclpp shape: ``available`` says it was built, ``disabled`` stays True until a scope turns the
        collective on, and until then its own check declines every tensor and its call returns None."""

        available = True
        disabled = True

        def __init__(self, group, device):
            pass

        @contextlib.contextmanager
        def change_state(self, enable):
            self.disabled = not enable
            try:
                yield
            finally:
                self.disabled = True

        def should_mscclpp_allreduce(self, tensor):
            return not self.disabled

        def all_reduce(self, tensor):
            return None if self.disabled else tensor * 2

    def open(
        self,
        methods,
        disabled=False,
        quant="INT6",
        agreed=True,
        read=(
            "ROCM_QUICK_REDUCE_QUANTIZATION",
            "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16",
        ),
        comm=None,
    ):
        params = {
            "qualname": "fake.Comm",
            "method": methods[0],
            "methods": methods,
            "quant_suffix": "",
            "quant": quant,
            "lift_cap": False,
            "cast_bf16_to_fp16": True,
            "quant_env": read[0],
            "cast_env": read[1],
        }
        self.Comm.disabled = disabled
        module = mock.Mock(Comm=comm or self.Comm)
        with (
            mock.patch.object(backends.importlib, "import_module", return_value=module),
            mock.patch.object(
                backends, "agree", side_effect=lambda ok, group: ok and agreed
            ),
        ):
            return backends.open_backend(params, None, torch.device("cpu"), "mesh")

    def test_a_plain_all_reduce_is_opened_and_named_by_its_class(self):
        opened, why = self.open(("all_reduce",))
        self.assertEqual((why, opened.name), ("", "fake.Comm"))
        self.assertEqual(opened.check(torch.zeros(4)), None)

    def test_a_blocked_adapter_is_not_built(self):
        comm = mock.Mock()
        with (
            mock.patch.dict(backends.CLASS_ADAPTER_MAP, {"fake.Comm": "TlxARBackend"}),
            mock.patch.object(
                backends.TlxARBackend, "pre_open_blocker", return_value="no TLX"
            ),
        ):
            opened, why = self.open(("all_reduce",), comm=comm)
        self.assertIsNone(opened)
        self.assertEqual(why, "no TLX")
        comm.assert_not_called()

    def test_tlx_uses_tlx_adapter(self):
        self.assertEqual(
            backends.CLASS_ADAPTER_MAP.get(
                "sglang.srt.distributed.device_communicators.tlx_all_reduce.TlxAllReduce"
            ),
            "TlxARBackend",
        )

    def test_a_class_without_a_capture_context_of_its_own_brings_none(self):
        opened, _ = self.open(("all_reduce",))
        self.assertFalse(opened.has_own_capture)
        opened.close()

    def test_a_subclass_is_built_from_the_constructor_it_inherited(self):
        class Inherits(self.Comm):
            pass

        self.assertEqual(self.open(("all_reduce",), comm=Inherits)[1], "")

    def test_the_capture_context_a_class_brings_is_the_one_the_graph_is_captured_in(
        self,
    ):
        class Captures(self.Comm):
            capture = contextlib.nullcontext

        opened, _ = self.open(("all_reduce",), comm=Captures)
        self.assertTrue(opened.has_own_capture)
        self.assertIsInstance(opened.capture(), contextlib.nullcontext)

    def test_a_class_that_reports_disabled_is_not_opened_and_says_why(self):
        opened, why = self.open(("all_reduce",), disabled=True)
        self.assertIsNone(opened)
        self.assertEqual(why, "it reports disabled=True here")

    def test_a_class_that_is_ready_but_off_until_a_scope_is_opened_and_timed_inside_it(
        self,
    ):
        opened, why = self.open(("all_reduce",), comm=self.StateComm)
        self.assertEqual(why, "")
        # Outside the scope its check declines and its call returns None: ``disabled`` is a state, not a verdict.
        self.assertIsNone(opened.check(torch.ones(4)))
        self.assertTrue(torch.equal(opened.call(torch.ones(4)), torch.full((4,), 2.0)))

    def test_a_class_that_reports_available_false_is_not_opened(self):
        with mock.patch.object(self.StateComm, "available", False):
            opened, why = self.open(("all_reduce",), comm=self.StateComm)
        self.assertEqual((opened, why), (None, "it reports available=False here"))

    def test_a_class_another_rank_could_not_open_is_not_opened_here_either(self):
        opened, why = self.open(("all_reduce",), agreed=False)
        self.assertEqual((opened, why), (None, "another rank could not open it"))

    def test_a_class_without_a_collective_method_is_not_opened(self):
        self.assertEqual(self.open(("",)), (None, "no callable method in params"))

    def test_an_in_place_reduction_leaves_the_input_alone(self):
        class InPlace(self.StateComm):
            def all_reduce(self, tensor):
                return tensor.mul_(2)

        opened, _ = self.open(("all_reduce",), comm=InPlace)
        inp = torch.ones(4)
        self.assertTrue(torch.equal(opened.call(inp), torch.full((4,), 2.0)))
        self.assertTrue(torch.equal(inp, torch.ones(4)))

    def test_the_quick_reduce_regime_is_set_while_it_is_built_and_put_back_after(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in self.ENV:
                os.environ.pop(name, None)
            opened, _ = self.open(("quick_all_reduce",), quant="INT6")
            self.assertEqual(
                self.Comm.seen_env["ROCM_QUICK_REDUCE_QUANTIZATION"], "INT6"
            )
            for name in self.ENV:
                self.assertNotIn(name, os.environ)
        self.assertEqual(opened.name, "fake.Comm")

    def test_the_names_the_scan_read_are_the_ones_set_and_the_other_spelling_is_left(
        self,
    ):
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in self.ENV:
                os.environ.pop(name, None)
            self.open(
                ("quick_all_reduce",),
                quant="INT4",
                read=(
                    "AITER_QUICK_REDUCE_QUANTIZATION",
                    "AITER_QUICK_REDUCE_CAST_BF16_TO_FP16",
                ),
            )
        self.assertEqual(
            self.Comm.seen_env,
            {
                "AITER_QUICK_REDUCE_QUANTIZATION": "INT4",
                "AITER_QUICK_REDUCE_CAST_BF16_TO_FP16": "1",
                "ROCM_QUICK_REDUCE_QUANTIZATION": None,
                "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": None,
                "AITER_FLY_AR": None,
            },
        )

    def test_the_flydsl_path_is_opted_in_while_it_is_built_and_put_back_after(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in self.ENV:
                os.environ.pop(name, None)
            opened, why = self.open(("fly_ar",))
            self.assertEqual((why, opened.name), ("", "fake.Comm"))
            # Opted in while it was built, and the regime variables of another class left alone.
            self.assertEqual(self.Comm.seen_env["AITER_FLY_AR"], "1")
            self.assertEqual(set(self.Comm.seen_env[name] for name in self.QR_ENV), {None})  # fmt: skip
            self.assertNotIn("AITER_FLY_AR", os.environ)

    def test_a_class_whose_module_reads_no_variable_is_built_without_setting_any(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in self.ENV:
                os.environ.pop(name, None)
            self.open(("quick_all_reduce",), read=("", ""))
        self.assertEqual(set(self.Comm.seen_env.values()), {None})


class RelativeErrorTest(CustomTestCase):
    def test_a_finite_output_has_a_number_and_no_description(self):
        reference = torch.ones(8)
        error, bad = worker._relative_error(reference * 1.01, reference)
        self.assertAlmostEqual(error, 0.01, places=4)
        self.assertEqual(bad, "")

    def test_an_inf_and_a_nan_make_the_error_inf_and_are_located(self):
        reference = torch.ones(10)
        out = reference.clone()
        out[3] = float("inf")
        out[7] = float("nan")
        error, bad = worker._relative_error(out, reference)
        self.assertEqual(error, float("inf"))
        self.assertIn("2 of 10 elements are not finite (1 NaN, 1 inf)", bad)
        self.assertIn("[3, 7]", bad)

    def test_a_norm_that_overflows_is_said_to_be_the_cause(self):
        reference = torch.full((4,), 1e30)
        error, bad = worker._relative_error(reference * 1.1, reference)
        self.assertEqual(error, float("inf"))
        self.assertIn("overflowed", bad)


class InputTest(CustomTestCase):
    def test_the_same_seed_gives_the_same_tensor_and_ranks_differ(self):
        cpu = torch.device("cpu")
        seed = worker._input_seed(3, 1024, "timed")
        a = worker._random_input(512, cpu, seed)
        b = worker._random_input(512, cpu, seed)
        other = worker._random_input(512, cpu, worker._input_seed(4, 1024, "timed"))
        self.assertEqual(a.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, other))

    def test_roles_sizes_and_ranks_do_not_share_a_seed(self):
        seeds = {
            worker._input_seed(rank, size, role)
            for rank in range(8)
            for size in (32 * 1024, 64 * 1024, 256 * 1024 * 1024)
            for role in ("timed", "graph")
        }
        self.assertEqual(len(seeds), 8 * 3 * 2)


class ReportTest(CustomTestCase):
    def report(self, tmp, check="graph"):
        tensor = worker._random_input(4, torch.device("cpu"), 77)
        props = mock.Mock(gcnArchName="gfx950")
        with mock.patch.object(worker.dist, "get_rank", return_value=2), \
             mock.patch.object(worker.dist, "get_world_size", return_value=8), \
             mock.patch.object(worker.torch.cuda, "get_device_properties", return_value=props), \
             contextlib.redirect_stdout(io.StringIO()):  # fmt: skip
            worker.report_nonfinite(
                tmp,
                BACKEND,
                "graph",
                check,
                tensor,
                77,
                "output: 1 of 4 elements are not finite, first at flat indices [2]",
            )

    def test_a_non_finite_output_writes_a_pr_file_naming_the_backend_and_the_input(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            self.report(tmp)
            files = sorted(Path(tmp, "bug_reports").glob("*.md"))
            self.assertEqual([f.name for f in files], [f"{BACKEND}_graph_8B_rank2.md"])
            text = files[0].read_text()
            for expected in (
                "rank 2 of 8",
                "torch.bfloat16",
                "first at flat indices [2]",
                BACKEND,
                "manual_seed(77)",
            ):
                self.assertIn(expected, text)

    def test_it_is_noted_for_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.report(tmp)
            notes = read_notes([tmp])
            self.assertEqual(
                [(n["backend"], n["stage"]) for n in notes],
                [(BACKEND, "non-finite output")],
            )
            self.assertIn(".md", notes[0]["reason"])

    def test_the_eager_check_has_its_own_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.report(tmp, check="eager")
            self.assertEqual(
                [f.name for f in Path(tmp, "bug_reports").iterdir()],
                [f"{BACKEND}_eager_8B_rank2.md"],
            )


if __name__ == "__main__":
    unittest.main()
