"""Tests of the communicator scan: which classes are planned, left out by name, how a forwarding class is read, and
whether the image imports the source that was scanned. CPU only, nothing is scanned except a temporary source file:

    python3 test/registered/unit/auto_tune/test_scan_comms.py
"""

import contextlib
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.auto_tune.scan_comms import (
    AiterScan,
    backend_plan,
    classification_rows,
    scan_aiter,
    scan_sglang,
    skip_reason,
    tree_commit,
    unmatched_skips,
    unscanned_source,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


# The scan's skip rules. Nothing is scanned: the classes are given by name.
V2 = (
    "sglang.srt.distributed.device_communicators.custom_all_reduce_v2.CustomAllReduceV2"
)
HPU = "sglang.srt.distributed.device_communicators.hpu_communicator.HpuCommunicator"
XPU = "sglang.srt.distributed.device_communicators.xpu_communicator.XpuCommunicator"
CUSTOM = "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce"
INT4 = "aiter.ops.flydsl.quick_allreduce_int4.QuickAllReduceInt4"

# Where the scan reads SGLang's communicators, the entry of SCAN_DIRS a fake tree has to use.
SGLANG_COMMS = "sglang/srt/distributed/device_communicators"


class DefaultSkipTest(CustomTestCase):
    def test_nothing_is_left_out_for_its_name(self):
        # The tuner runs on more than one architecture, so these compete and fail per run.
        for qualname in (V2, HPU, XPU, CUSTOM, INT4):
            with self.subTest(qualname=qualname):
                self.assertIsNone(skip_reason(qualname))

    def test_a_named_skip_matches_the_class_name_and_not_a_longer_one(self):
        self.assertEqual(
            skip_reason("some.other.package.CustomAllReduceV2", ["CustomAllReduceV2"]),
            "named in --skip",
        )
        self.assertIsNone(
            skip_reason("pkg.MyCustomAllReduceV2Wrapper", ["CustomAllReduceV2"])
        )


class NamedSkipTest(CustomTestCase):
    def test_skip_takes_a_full_name_or_a_bare_class_name(self):
        self.assertEqual(skip_reason(INT4, ["QuickAllReduceInt4"]), "named in --skip")
        self.assertEqual(skip_reason(INT4, [INT4]), "named in --skip")

    def test_a_full_name_does_not_match_the_same_class_in_another_package(self):
        self.assertIsNone(skip_reason(CUSTOM, ["other.package.CustomAllreduce"]))

    def test_entries_that_matched_nothing_are_reported(self):
        found = [CUSTOM, INT4]
        self.assertEqual(
            unmatched_skips(found, ["QuickAllReduceInt4", "Typo", "x.Y"]),
            ("Typo", "x.Y"),
        )
        self.assertEqual(unmatched_skips(found, []), ())


class ForwardingClassTest(CustomTestCase):
    """A class that forwards its all-reduce to parts it holds, like CustomAllReduceV2, is a backend and competes."""

    SOURCE = (
        "class RoutingCommunicator:\n"
        "    def all_reduce(self, inp):\n"
        "        if self.inbox is not None:\n"
        "            return self.inbox.all_reduce(inp)\n"
        "        return self.ring.all_reduce(inp)\n"
    )

    def scan(self, tmp, source=SOURCE):
        comms = Path(tmp) / SGLANG_COMMS
        comms.mkdir(parents=True)
        (comms / "dispatch.py").write_text(source)
        return scan_sglang(tmp)

    def test_it_is_planned_and_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            sglang = self.scan(tmp)
        plan, skipped, _, _ = backend_plan(
            AiterScan(None, (), (), (), ()), sglang, "FP"
        )
        self.assertEqual(
            [name.split(".")[-1] for name in plan], ["RoutingCommunicator"]
        )
        self.assertEqual(skipped, ())

    def test_a_dispatcher_over_other_candidates_is_not_planned(self):
        source = self.SOURCE.replace("RoutingCommunicator", "CudaCommunicator")
        with tempfile.TemporaryDirectory() as tmp:
            sglang = self.scan(tmp, source)
        plan, _, _, _ = backend_plan(AiterScan(None, (), (), (), ()), sglang, "FP")
        self.assertEqual(plan, {})

    def test_a_gfx1250_helper_is_not_planned(self):
        for name in (
            "DpxHierAllReduce",
            "HierRingSimpleAllReduce",
            "RingSimpleAllReduce",
        ):
            with self.subTest(name=name):
                source = self.SOURCE.replace("RoutingCommunicator", name)
                with tempfile.TemporaryDirectory() as tmp:
                    sglang = self.scan(tmp, source)
                plan, _, _, _ = backend_plan(
                    AiterScan(None, (), (), (), ()), sglang, "FP"
                )
                self.assertEqual(plan, {})

    def test_only_the_sglang_pynccl_is_left_out(self):
        source = "class PyNcclCommunicator:\n    def all_reduce(self, inp):\n        pass\n"
        aiter_comms = "aiter/dist/device_communicators"
        with tempfile.TemporaryDirectory() as tmp:
            for comms, module in (
                (SGLANG_COMMS, "pynccl"),
                (aiter_comms, "communicator_pynccl"),
            ):
                (Path(tmp) / comms).mkdir(parents=True)
                (Path(tmp) / comms / f"{module}.py").write_text(source)
            plan, _, _, _ = backend_plan(scan_aiter(tmp), scan_sglang(tmp), "FP")
        self.assertEqual(
            list(plan),
            ["aiter.dist.device_communicators.communicator_pynccl.PyNcclCommunicator"],
        )

    def test_the_csv_row_is_planned(self):
        with tempfile.TemporaryDirectory() as tmp:
            sglang = self.scan(tmp)
        (row,) = classification_rows(AiterScan(None, (), (), (), ()), sglang, "FP")
        self.assertEqual(row["status"], "planned")


class InheritedCollectiveTest(CustomTestCase):
    """A class that declares no collective takes the one of its base class in the same module, and no other."""

    SOURCE = (
        "class FlyQuickAllReduce:\n"
        "    def allreduce(self, inp, out):\n"
        "        pass\n"
        "class QuickAllReduceInt4(FlyQuickAllReduce):\n"
        "    def __init__(self, *, algorithm='mesh', **kwargs):\n"
        "        super().__init__(algorithm=algorithm, **kwargs)\n"
        "class SubAllReduce(RemoteAllReduce):\n"
        "    pass\n"
        "class LoopAllReduce(OtherAllReduce):\n"
        "    pass\n"
        "class OtherAllReduce(LoopAllReduce):\n"
        "    pass\n"
    )

    def found(self):
        with tempfile.TemporaryDirectory() as tmp:
            comms = Path(tmp) / SGLANG_COMMS
            comms.mkdir(parents=True)
            (comms / "fly.py").write_text(self.SOURCE)
            scan = scan_sglang(tmp)
        return {item.qualname.rsplit(".", 1)[-1]: item.methods for item in scan.found}

    def test_a_subclass_takes_the_collective_of_its_base_in_the_same_module(self):
        found = self.found()
        self.assertEqual(found["QuickAllReduceInt4"], ("allreduce",))
        self.assertEqual(found["FlyQuickAllReduce"], ("allreduce",))

    def test_a_base_imported_from_another_module_is_not_followed(self):
        self.assertEqual(self.found()["SubAllReduce"], ())

    def test_bases_that_name_each_other_end_without_a_collective(self):
        found = self.found()
        self.assertEqual(found["LoopAllReduce"], ())
        self.assertEqual(found["OtherAllReduce"], ())


class FlyModuleScopeTest(CustomTestCase):
    """QUANT_CLASS and fly_quants only match modules under aiter.ops.flydsl."""

    SOURCE = (
        "class QuickAllReduceInt4:\n    def allreduce(self, inp, out):\n        pass\n"
    )

    def _scan_in(self, rel_dir):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / rel_dir
            target.mkdir(parents=True)
            (target / "qr.py").write_text(self.SOURCE)
            return scan_aiter(tmp)

    def test_flydsl_module_sets_quant_and_fly_quants(self):
        scan = self._scan_in("aiter/ops/flydsl")
        self.assertEqual(scan.fly_quants, ("INT4",))
        self.assertEqual(scan.found[0].quant, "INT4")

    def test_non_flydsl_module_does_not_set_quant_or_fly_quants(self):
        scan = self._scan_in("aiter/dist/device_communicators")
        self.assertEqual(scan.fly_quants, ())
        self.assertEqual(scan.found[0].quant, "")


class QuickReduceEnvironmentTest(CustomTestCase):
    """A QuickReduce module is built under the variables it reads itself, which the scan takes from its source."""

    SOURCE = (
        "import os\n"
        "class QuickAllReduce:\n"
        "    def __init__(self, group, device):\n"
        "        self.level = os.environ.get('AITER_QUICK_REDUCE_QUANTIZATION', 'NONE')\n"
        "        self.cast = os.environ.get('AITER_QUICK_REDUCE_CAST_BF16_TO_FP16', '1')\n"
        "    def quick_all_reduce(self, inp):\n"
        "        return inp\n"
    )

    def params(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            comms = Path(tmp) / SGLANG_COMMS
            comms.mkdir(parents=True)
            (comms / "qr.py").write_text(source)
            sglang = scan_sglang(tmp)
        plan, _, _, _ = backend_plan(AiterScan(None, (), (), (), ()), sglang, "FP")
        (spec,) = plan.values()
        return spec["params"]

    def test_both_variable_names_come_from_the_module_that_reads_them(self):
        params = self.params(self.SOURCE)
        self.assertEqual(params["quant_env"], "AITER_QUICK_REDUCE_QUANTIZATION")
        self.assertEqual(params["cast_env"], "AITER_QUICK_REDUCE_CAST_BF16_TO_FP16")

    def test_a_module_that_names_neither_variable_leaves_both_empty(self):
        params = self.params(self.SOURCE.replace("AITER_QUICK_REDUCE", "SOMETHING"))
        self.assertEqual((params["quant_env"], params["cast_env"]), ("", ""))


class TwoRegimeTest(CustomTestCase):
    """A class that offers the regime the sweep asks for and lossless FP competes at both, so that the summary can
    drop the lossy one with --allow-lossy without the rounds being run again."""

    SOURCE = (
        "import os\n"
        "class QuickReduceRegime:\n"
        "    FP = 0\n"
        "    FP8 = 1\n"
        "    INT4 = 2\n"
        "class QuickAllReduce:\n"
        "    def __init__(self, group, device):\n"
        "        self.level = os.environ.get('ROCM_QUICK_REDUCE_QUANTIZATION', 'FP')\n"
        "    def quick_all_reduce(self, inp):\n"
        "        return inp\n"
    )

    def scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            comms = Path(tmp) / SGLANG_COMMS
            comms.mkdir(parents=True)
            (comms / "qr.py").write_text(self.SOURCE)
            return scan_sglang(tmp)

    def plan_at(self, quant):
        return backend_plan(AiterScan(None, (), (), (), ()), self.scan(), quant)

    def test_a_lossy_sweep_times_it_at_that_regime_and_at_fp_under_two_names(self):
        plan, _, defaulted, _ = self.plan_at("INT4")
        self.assertEqual(
            {
                name.rsplit(".", 1)[-1]: spec["params"]["quant"]
                for name, spec in plan.items()
            },
            {"QuickAllReduce@INT4": "INT4", "QuickAllReduce@FP": "FP"},
        )
        self.assertEqual(
            defaulted, ()
        )  # it runs what was asked for, so nothing fell back

    def test_the_class_name_both_are_built_from_stays_the_scanned_one(self):
        plan, _, _, _ = self.plan_at("INT4")
        self.assertEqual(
            {spec["params"]["qualname"] for spec in plan.values()},
            {"sglang.srt.distributed.device_communicators.qr.QuickAllReduce"},
        )

    def test_a_lossless_sweep_times_it_once_under_its_plain_name(self):
        plan, _, _, _ = self.plan_at("FP")
        (name,) = plan
        self.assertTrue(name.endswith(".QuickAllReduce"))
        self.assertEqual(plan[name]["params"]["quant"], "FP")

    def test_a_regime_it_does_not_offer_falls_back_to_fp_alone(self):
        plan, _, defaulted, _ = self.plan_at("INT8")
        ((name, spec),) = plan.items()
        self.assertTrue(name.endswith(".QuickAllReduce"))
        self.assertEqual(spec["params"]["quant"], "FP")
        self.assertIn("runs its default FP", defaulted[0])

    def test_the_csv_has_one_row_per_regime_it_competes_at(self):
        rows = classification_rows(AiterScan(None, (), (), (), ()), self.scan(), "INT4")
        self.assertEqual(
            [(row["class"], row["status"], row["regime"]) for row in rows],
            [
                ("QuickAllReduce", "planned", "INT4"),
                ("QuickAllReduce", "planned", "FP"),
            ],
        )


class ConstructorRegimeTest(CustomTestCase):
    """A FlyDSL class names no regime and carries no quant suffix: it is built at the one its constructor defaults
    to, so that is the regime it competes at, and it is lossy."""

    SOURCE = (
        "class FlyQuickAllReduce:\n"
        "    def __init__(self, group, device, *, quantization: str | None = 'INT4'):\n"
        "        self.disabled = True\n"
        "    def should_fly_ar(self, inp) -> bool:\n"
        "        return True\n"
        "    def fly_ar(self, inp, *, out=None):\n"
        "        return out\n"
        "class PlainCommunicator:\n"
        "    def __init__(self, group, device, *, quantization=None):\n"
        "        pass\n"
        "    def all_reduce(self, inp):\n"
        "        return inp\n"
    )

    def scan(self, tmp):
        comms = Path(tmp) / SGLANG_COMMS
        comms.mkdir(parents=True)
        (comms / "flydsl.py").write_text(self.SOURCE)
        return scan_sglang(tmp)

    def plan_at(self, quant):
        with tempfile.TemporaryDirectory() as tmp:
            sglang = self.scan(tmp)
        return backend_plan(AiterScan(None, (), (), (), ()), sglang, quant)

    def test_the_constructor_default_is_the_regime_it_runs(self):
        plan, _, _, left_out = self.plan_at("INT4")
        (name,) = [key for key in plan if key.endswith("FlyQuickAllReduce")]
        self.assertEqual(plan[name]["params"]["quant"], "INT4")
        self.assertEqual(plan[name]["params"]["methods"], ("fly_ar",))
        self.assertEqual(left_out, ())

    def test_a_lossless_sweep_leaves_it_out_and_keeps_the_plain_class(self):
        plan, _, _, left_out = self.plan_at("FP")
        self.assertEqual([key.split(".")[-1] for key in plan], ["PlainCommunicator"])
        self.assertIn("FlyQuickAllReduce", left_out[0])

    def test_custom_all_reduce_takes_precedence_over_plain_all_reduce(self):
        source = (
            "class CustomAllreduce:\n"
            "    def all_reduce(self, inp): return inp\n"
            "    def custom_all_reduce(self, inp): return inp\n"
            "    def lamport_all_reduce(self, inp): return inp\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            comms = Path(tmp) / SGLANG_COMMS
            comms.mkdir(parents=True)
            (comms / "ca.py").write_text(source)
            sglang = scan_sglang(tmp)
        plan, _, _, _ = backend_plan(AiterScan(None, (), (), (), ()), sglang, "FP")
        base = "sglang.srt.distributed.device_communicators.ca.CustomAllreduce"
        self.assertEqual(sorted(plan), [base, f"{base}@lamport"])
        self.assertEqual(plan[base]["params"]["method"], "custom_all_reduce")
        self.assertEqual(plan[base]["params"]["methods"], ("custom_all_reduce",))
        self.assertEqual(
            plan[f"{base}@lamport"]["params"]["method"], "lamport_all_reduce"
        )
        self.assertEqual(
            plan[f"{base}@lamport"]["params"]["methods"], ("lamport_all_reduce",)
        )

    def test_custom_callable_methods_override_default(self):
        source = "class NewComm:\n    def fast_ar(self, inp): return inp\n"
        with tempfile.TemporaryDirectory() as tmp:
            comms = Path(tmp) / SGLANG_COMMS
            comms.mkdir(parents=True)
            (comms / "nc.py").write_text(source)
            self.assertEqual(scan_sglang(tmp).comms, ())
            sglang = scan_sglang(tmp, callable_methods=("fast_ar",))
        plan, _, _, _ = backend_plan(AiterScan(None, (), (), (), ()), sglang, "FP")
        name = "sglang.srt.distributed.device_communicators.nc.NewComm"
        self.assertEqual(list(plan), [name])
        self.assertEqual(plan[name]["params"]["method"], "fast_ar")

    def test_a_quantization_that_defaults_to_none_declares_no_regime(self):
        plan, _, _, _ = self.plan_at("FP")
        (name,) = [key for key in plan if key.endswith("PlainCommunicator")]
        self.assertEqual(plan[name]["params"]["quant"], "FP")


class ImportedSourceTest(CustomTestCase):
    """The worker reads a class's attributes as the scanned source declares them, so the import must be that source."""

    @contextlib.contextmanager
    def importable(self, tmp):
        """A package under ``tmp``, importable while the block runs."""
        root = Path(tmp) / "scanned_package_under_test"
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("")
        sys.path.insert(0, tmp)
        importlib.invalidate_caches()
        try:
            yield root.name
        finally:
            sys.path.remove(tmp)
            sys.modules.pop(root.name, None)
            importlib.invalidate_caches()

    def test_a_directory_that_is_not_a_checkout_has_no_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(tree_commit(tmp), "")

    def test_an_import_from_inside_the_scanned_tree_is_the_source_that_was_read(self):
        with tempfile.TemporaryDirectory() as tmp, self.importable(tmp) as package:
            self.assertEqual(unscanned_source(package, tmp), "")

    def test_an_import_from_another_tree_with_no_shared_commit_is_refused(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.importable(tmp) as package,
            tempfile.TemporaryDirectory() as other,
        ):
            why = unscanned_source(package, other)
            self.assertIn(package, why)
            self.assertIn("no git commit", why)

    def test_a_package_this_image_does_not_have_is_left_to_the_per_class_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(unscanned_source("no_such_package_under_test", tmp), "")


if __name__ == "__main__":
    unittest.main()
