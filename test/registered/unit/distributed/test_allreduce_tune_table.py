"""Unit tests for the all-reduce tune table that the server reads from the tuner's champions CSV."""

import logging
import os
import tempfile
import unittest
from unittest import mock

from sglang.srt.distributed.device_communicators import allreduce_tune_table
from sglang.srt.distributed.device_communicators.allreduce_tune_table import (
    load_allreduce_tune_table,
)
from sglang.srt.distributed.device_communicators.tuned_allreduce import (
    _collective_method,
    _TableSpec,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

AITER_CAR = "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce"
PYNCCL = "sglang.srt.distributed.device_communicators.pynccl.PyNcclCommunicator"
FLY = "aiter.ops.flydsl.quick_allreduce.FlyQuickAllReduce"
QUICK = "sglang.srt.distributed.device_communicators.quick_all_reduce.QuickAllReduce"
HEADER = "size,champion,timing_champion,runner_up,timing_runner_up\n"
SETUP_HEADER = HEADER.rstrip() + ",gain_pct,tp_size,gfx,partition,aiter_pin,qr_quant,qr_cast_bf16_to_fp16,fly_algorithm\n"


class TestAllreduceTuneTable(CustomTestCase):
    def setUp(self):
        allreduce_tune_table._LOAD_CACHE.clear()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, text, name="champions_eager.csv"):
        path = os.path.join(self.dir.name, name)
        with open(path, "w") as fh:
            fh.write(text)
        return path

    def test_rows_come_from_the_size_and_champion_columns(self):
        path = self.write(
            HEADER + f"262144,{PYNCCL},14.2,{AITER_CAR},15.1\n" f"16384,{AITER_CAR},3.9,{PYNCCL},4.4\n"
        )
        table = load_allreduce_tune_table(path, 8, "eager")
        self.assertEqual([(r.size_bytes, r.champion) for r in table.rows], [(16384, AITER_CAR), (262144, PYNCCL)])
        self.assertEqual(table.champions(), (AITER_CAR, PYNCCL))

    def test_a_size_uses_the_largest_measured_size_that_does_not_exceed_it(self):
        path = self.write(HEADER + f"16384,{AITER_CAR},1,,\n262144,{PYNCCL},1,,\n2097152,{FLY},1,,\n")
        table = load_allreduce_tune_table(path, 8, "eager")
        self.assertEqual(table.champion_for(1024, "torch.bfloat16"), AITER_CAR)  # below every row: the smallest row
        self.assertEqual(table.champion_for(262143, "torch.bfloat16"), AITER_CAR)
        self.assertEqual(table.champion_for(262144, "torch.bfloat16"), PYNCCL)
        self.assertEqual(table.champion_for(10**9, "torch.float16"), FLY)  # the CSV has no dtype: every dtype matches

    def test_a_class_timed_at_two_regimes_is_two_champions_with_their_codecs(self):
        path = self.write(HEADER + f"16384,{QUICK}@INT4,1,,\n262144,{QUICK}@FP,1,,\n1048576,{FLY},1,,\n")
        table = load_allreduce_tune_table(path, 8, "eager")
        self.assertEqual(table.champion_for(16384, "torch.bfloat16"), f"{QUICK}@INT4")
        self.assertEqual(table.champion_for(262144, "torch.bfloat16"), f"{QUICK}@FP")
        specs = [_TableSpec(champion) for champion in table.champions()]
        self.assertEqual(
            [(spec.class_name, spec.regime) for spec in specs], [(QUICK, "INT4"), (QUICK, "FP"), (FLY, None)]
        )

    def test_a_file_without_the_champion_column_or_without_rows_is_refused(self):
        self.assertIsNone(load_allreduce_tune_table(self.write("size,winner\n1024,x\n"), 8, "eager"))
        allreduce_tune_table._LOAD_CACHE.clear()
        self.assertIsNone(load_allreduce_tune_table(self.write(HEADER), 8, "eager"))

    def test_a_broken_row_is_skipped_and_the_others_are_kept(self):
        path = self.write(HEADER + f"abc,{PYNCCL},1,,\n1024,,1,,\n2048,{AITER_CAR},1,,\n")
        with self.assertLogs(allreduce_tune_table.logger, level=logging.WARNING) as logs:
            table = load_allreduce_tune_table(path, 8, "eager")
        self.assertEqual([r.champion for r in table.rows], [AITER_CAR])
        self.assertEqual(len(logs.records), 2)

    def test_missing_file_and_unset_path_keep_the_built_in_order(self):
        self.assertIsNone(load_allreduce_tune_table(None, 8, "eager"))
        self.assertIsNone(load_allreduce_tune_table(os.path.join(self.dir.name, "nope.csv"), 8, "eager"))

    def test_the_mode_is_read_from_the_file_name_and_a_mismatch_only_warns(self):
        path = self.write(HEADER + f"1024,{AITER_CAR},1,,\n", name="champions_graph.csv")
        with self.assertLogs(allreduce_tune_table.logger, level=logging.WARNING):
            table = load_allreduce_tune_table(path, 8, "eager")
        self.assertEqual(table.mode, "graph")
        self.assertEqual(len(table.rows), 1)

    def setup_row(self, tp="8", gfx="gfx950", quant="INT4", cast="0", fly="ring"):
        return f"1024,{FLY},1,{AITER_CAR},2,50,{tp},{gfx},SPX,90596736,{quant},{cast},{fly}\n"

    def test_the_recorded_setup_is_kept_beside_the_class_names(self):
        path = self.write(SETUP_HEADER + self.setup_row())
        with mock.patch.object(allreduce_tune_table, "_current_gfx", return_value="gfx950"):
            table = load_allreduce_tune_table(path, 8, "eager")
        self.assertEqual(
            (table.tp_size, table.qr_quant, table.qr_cast_bf16_to_fp16, table.fly_algorithm), (8, "INT4", False, "ring")
        )

    def test_a_table_for_another_tp_size_or_gpu_architecture_is_refused(self):
        with mock.patch.object(allreduce_tune_table, "_current_gfx", return_value="gfx950"):
            self.assertIsNone(load_allreduce_tune_table(self.write(SETUP_HEADER + self.setup_row(tp="4")), 8, "eager"))
            allreduce_tune_table._LOAD_CACHE.clear()
            other = self.write(SETUP_HEADER + self.setup_row(gfx="gfx942"), name="champions_graph.csv")
            self.assertIsNone(load_allreduce_tune_table(other, 8, "graph"))
        allreduce_tune_table._LOAD_CACHE.clear()
        with mock.patch.object(allreduce_tune_table, "_current_gfx", return_value=""):  # unknown here: not checked
            self.assertIsNotNone(load_allreduce_tune_table(other, 8, "graph"))

    def test_a_table_without_the_setup_columns_uses_the_defaults(self):
        table = load_allreduce_tune_table(self.write(HEADER + f"1024,{FLY},1,,\n"), 8, "eager")
        self.assertEqual((table.tp_size, table.qr_quant, table.qr_cast_bf16_to_fp16, table.fly_algorithm), (None, None, None, "mesh"))

    def test_an_unknown_fly_schedule_opens_as_mesh_and_a_bad_number_refuses_the_table(self):
        with mock.patch.object(allreduce_tune_table, "_current_gfx", return_value=""):
            table = load_allreduce_tune_table(self.write(SETUP_HEADER + self.setup_row(fly="spiral")), 8, "eager")
            self.assertEqual(table.fly_algorithm, "mesh")
            allreduce_tune_table._LOAD_CACHE.clear()
            self.assertIsNone(load_allreduce_tune_table(self.write(SETUP_HEADER + self.setup_row(tp="eight")), 8, "eager"))


class TestCollectiveMethod(CustomTestCase):
    """The CSV names a class only, so the server must pick the collective the tuner timed."""

    def test_precedence_follows_the_tuner(self):
        class Quick:
            def quick_all_reduce(self): ...
            def all_reduce(self): ...

        class Custom:
            def custom_all_reduce(self): ...
            def all_reduce(self): ...

        class Outplace:
            def outplace_all_reduce(self): ...
            def all_reduce(self): ...

        class Plain:
            def all_reduce(self): ...

        class FlyLike:
            def allreduce(self): ...

        class QuickAllReduceInt4:
            def all_reduce(self): ...

        class Nothing:
            pass

        self.assertEqual(_collective_method(Quick), "quick_all_reduce")
        self.assertEqual(_collective_method(Custom), "custom_all_reduce")
        self.assertEqual(_collective_method(Outplace), "outplace_all_reduce")
        self.assertEqual(_collective_method(Plain), "all_reduce")
        self.assertEqual(_collective_method(FlyLike), "allreduce")
        self.assertEqual(_collective_method(QuickAllReduceInt4), "allreduce")
        self.assertEqual(_collective_method(Nothing), "")


if __name__ == "__main__":
    unittest.main()
