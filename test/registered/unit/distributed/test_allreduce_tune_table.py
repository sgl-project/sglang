"""CPU tests of the server side of the all-reduce tuner: the JSON table and the map from size to backend."""

import contextlib
import json
import os
import tempfile
import unittest
from unittest import mock

import torch

from sglang.auto_tune import tuned_allreduce
from sglang.auto_tune.all_reduce_backends import AllReduceBackend
from sglang.auto_tune.tuned_allreduce import TunedAllReduce, load_tune_table
from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SMALL, LARGE = "pkg.Small", "pkg.Large@int8"


def summary(mode="eager", champions=((64, SMALL), (1024, LARGE)), **changes):
    """A ``summary_<mode>.json`` as the tuner writes it."""
    return {
        "metadata": {
            "mode": mode,
            "tp_size": "8",
            "architecture": "gfx950",
            "fly_algorithm": "mesh",
            "aiter_pin": "aaa",
            "sglang_pin": "bbb",
        },
        "champions_by_size": [
            {"size": size, "champion": name, "champion_us": 1.0}
            for size, name in champions
        ],
        "openers": {
            name: {
                "qualname": name.split("@")[0],
                "method": "all_reduce",
                "methods": ["all_reduce"],
                "quant_suffix": "",
                "quant": "FP",
                "lift_cap": False,
                "cast_bf16_to_fp16": True,
                "quant_env": "",
                "cast_env": "",
            }
            for _, name in champions
        },
        "notes": [],
        **changes,
    }


class Scaled(AllReduceBackend):
    """Multiplies by its factor and logs what happens to it."""

    def __init__(self, params, factor, log):
        super().__init__(mock.Mock(spec=["close"]), params)
        self.factor, self.log = factor, log

    def _check(self, tensor):
        return "takes bf16 only" if tensor.dtype != torch.bfloat16 else None

    def _reduce(self, tensor):
        return tensor * self.factor

    def prepare(self, sizes=None):
        self.log.append(("prepare", self.name, sizes))

    @contextlib.contextmanager
    def capture(self):
        self.log.append(("enter", self.name))
        yield
        self.log.append(("exit", self.name))

    def close(self):
        self.log.append(("close", self.name))


class TableTestCase(CustomTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.running = {"aiter": "aaa", "sglang": "bbb"}
        for name, value in (
            ("_architecture", lambda: "gfx950"),
            ("_running_commit", lambda package: self.running[package]),
        ):
            patcher = mock.patch.object(tuned_allreduce, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, payload, name="summary.json"):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        return path


class LoadTest(TableTestCase):
    def refused(self, payload, *reasons):
        with self.assertLogs(tuned_allreduce.logger, "WARNING") as logs:
            self.assertIsNone(load_tune_table(self.write(payload), 8, "eager"))
        for reason in reasons:
            self.assertIn(reason, logs.output[0])

    def test_rows_are_sorted_and_carry_their_openers(self):
        payload = summary(champions=((1024, LARGE), (64, SMALL)))
        table = load_tune_table(self.write(payload), 8, "eager")
        self.assertEqual(table.rows, ((64, SMALL), (1024, LARGE)))
        self.assertEqual(table.openers, payload["openers"])
        self.assertEqual(table.fly_algorithm, "mesh")

    def test_an_unset_path_is_no_table(self):
        self.assertIsNone(load_tune_table(None, 8, "eager"))

    def test_a_table_measured_elsewhere_is_refused(self):
        other = summary(mode="graph")
        other["metadata"].update(tp_size="4", architecture="gfx942")
        self.refused(
            other,
            "mode graph, not eager",
            "tp_size 4, not 8",
            "architecture gfx942, not gfx950",
        )

    def test_a_table_without_openers_asks_for_a_new_tuning_run(self):
        payload = summary()
        del payload["openers"]
        self.refused(payload, SMALL, LARGE, "run the tuner again")

    def test_a_file_that_is_no_summary_is_refused(self):
        self.refused({"champions": []}, "not a summary_<mode>.json")
        self.refused([], "not a summary_<mode>.json")
        self.refused(summary(champions=()), "no champions")
        with self.assertLogs(tuned_allreduce.logger, "WARNING"):
            self.assertIsNone(load_tune_table(self.dir + "/missing", 8, "eager"))


class PinTest(TableTestCase):
    def warnings(self, *payloads):
        """The pin warnings of loading ``payloads`` one after another. Every table must stay in use."""
        logger = tuned_allreduce.logger
        with self.assertLogs(logger, "WARNING") as logs:
            logger.warning("sentinel")  # assertLogs fails when nothing is logged
            for payload in payloads:
                mode = payload["metadata"]["mode"]
                path = self.write(payload, f"{mode}.json")
                self.assertIsNotNone(load_tune_table(path, 8, mode))
        return logs.output[1:]

    def test_the_measured_commits_give_no_warning(self):
        self.assertEqual(self.warnings(summary()), [])

    def test_each_other_pin_warns_once_over_both_tables_and_repeated_loads(self):
        self.running = {"aiter": "once-a", "sglang": "once-b"}
        warnings = self.warnings(summary(), summary("graph"), summary())
        self.assertEqual(len(warnings), 2)
        self.assertIn("aiter aaa, this server runs once-a", warnings[0])
        self.assertIn("sglang bbb, this server runs once-b", warnings[1])

    def test_a_table_without_pins_says_unknown(self):
        self.running = {"aiter": "none-a", "sglang": "none-b"}
        payload = summary()
        del payload["metadata"]["aiter_pin"], payload["metadata"]["sglang_pin"]
        warnings = self.warnings(payload)
        self.assertEqual(len(warnings), 2)
        self.assertIn("aiter unknown", warnings[0])


class TunedAllReduceTest(TableTestCase):
    def setUp(self):
        super().setUp()
        self.log, self.opened, self.unopenable = [], [], set()
        self.capturing = False
        for target, name, value in (
            (tuned_allreduce, "open_backend", self.open_backend),
            (tuned_allreduce, "agree", lambda ok, group: ok),
            (torch.cuda, "is_current_stream_capturing", lambda: self.capturing),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def open_backend(self, params, cpu_group, device, algorithm):
        self.opened.append(params["qualname"])
        if params["qualname"] in self.unopenable:
            return None, "no such class"
        return Scaled(params, len(self.opened) + 1, self.log), ""

    def tuned(self, eager=None, graph=None, group_name="tp"):
        environment = {}
        if eager is not None:
            environment["SGLANG_TUNED_EAGER_CONFIG"] = self.write(eager, "e.json")
        if graph is not None:
            environment["SGLANG_TUNED_GRAPH_CONFIG"] = self.write(graph, "g.json")
        with mock.patch.dict(os.environ, environment):
            return TunedAllReduce.from_env(group_name, 8, None, torch.device("cpu"))

    @staticmethod
    def message(nbytes):
        return torch.ones(nbytes // 2, dtype=torch.bfloat16)

    def factor(self, tuned, nbytes):
        self.assertTrue(tuned.accepts(self.message(nbytes)))
        return tuned.call(self.message(nbytes))[0].item()

    def test_a_size_runs_the_largest_measured_size_below_it(self):
        tuned = self.tuned(summary())
        for nbytes, factor in ((16, 2), (64, 2), (1022, 2), (1024, 3), (1 << 20, 3)):
            self.assertEqual(self.factor(tuned, nbytes), factor, nbytes)

    def test_champions_are_compiled_for_any_size_before_the_first_call(self):
        self.tuned(summary())
        self.assertEqual(
            self.log, [("prepare", "pkg.Small", None), ("prepare", "pkg.Large", None)]
        )

    def test_the_graph_table_serves_captured_calls_only(self):
        tuned = self.tuned(graph=summary("graph"))
        self.assertFalse(tuned.accepts(self.message(64)))
        self.capturing = True
        self.assertEqual(self.factor(tuned, 64), 2)

    def test_a_champion_of_both_tables_is_opened_once_and_captured_once(self):
        tuned = self.tuned(summary(), summary("graph", champions=((64, SMALL),)))
        self.assertEqual(self.opened, ["pkg.Small", "pkg.Large"])
        self.log.clear()
        with tuned.capture():
            self.assertEqual(self.log, [("enter", "pkg.Small"), ("enter", "pkg.Large")])
        tuned.close()
        self.assertEqual(self.log[-2:], [("close", "pkg.Small"), ("close", "pkg.Large")])  # fmt: skip

    def test_a_declined_tensor_or_an_unopened_champion_keeps_the_built_in_order(self):
        self.unopenable = {"pkg.Large"}
        tuned = self.tuned(summary())
        self.assertFalse(tuned.accepts(torch.ones(16)))  # float32
        self.assertTrue(tuned.accepts(self.message(64)))
        self.assertFalse(tuned.accepts(self.message(1024)))

    def test_a_group_that_was_not_measured_opens_nothing(self):
        self.assertIsNone(self.tuned(summary(), group_name="pp"))
        self.assertIsNone(self.tuned())
        self.assertEqual(self.opened, [])

    def test_a_table_another_rank_could_not_read_is_not_opened(self):
        with mock.patch.object(tuned_allreduce, "agree", lambda ok, group: False):
            self.assertIsNone(self.tuned(summary()))
        self.assertEqual(self.opened, [])

    def test_the_group_calls_the_backend_of_the_size(self):
        group = GroupCoordinator.__new__(GroupCoordinator)
        group.pynccl_comm = None
        group.tuned_ar = self.tuned(summary())
        inp = self.message(1024)
        self.assertEqual(group._resolve_outplace_all_reduce_method(inp), "tuned")
        out = group._all_reduce_out_place(inp, "tuned")
        self.assertTrue(torch.equal(out, inp * 3))

    def test_symmetric_memory_does_not_bypass_the_table(self):
        group = mock.Mock(
            world_size=8,
            unique_name="tp",
            hpu_communicator=None,
            xpu_communicator=None,
            pymscclpp_comm=None,
            ca_comm=None,
            tlx_ar_comm=None,
            tuned_ar=mock.Mock(),
        )
        group.tuned_ar.accepts.return_value = True
        group.is_symmetric_memory_enabled.return_value = True
        group._can_use_flashinfer_allreduce.return_value = False
        group._resolve_outplace_all_reduce_method.return_value = "tuned"
        inp = mock.Mock(is_cpu=False)
        with mock.patch.object(parallel_state, "outplace_all_reduce") as outplace:
            GroupCoordinator.all_reduce(group, inp)
        outplace.assert_called_once_with(
            inp, group_name="tp", outplace_all_reduce_method="tuned"
        )


if __name__ == "__main__":
    unittest.main()
