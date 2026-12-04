import copy
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.benchmark.prefill_overlap_tune import CALIBRATION_VERSION, main, select_plan
from sglang.srt.prefill_overlap_plans import (
    PLAN_VERSION,
    POLICY_VERSION,
    cache_path,
    candidate_modes,
    load_plan,
    observe_identity,
)
from sglang.srt.runtime_context import get_context, get_exec, get_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def cohort(ttft, e2e, tpot=10.0, *, candidate="alternative"):
    before = dict(
        ttft_ms=350.0,
        e2e_ms=2900.0,
        tpot_ms=10.0,
        itl_p95_ms=12.0,
        peak_memory_bytes=100,
        capture_s=0.0,
        throughput=1.0,
    )
    return [
        {
            "order": order,
            "before_run": f"baseline-{i}",
            "after_run": f"{candidate}-{i}",
            "exact": True,
            "route_verified": True,
            "before": dict(before),
            "after": dict(
                before, ttft_ms=ttft, e2e_ms=e2e, tpot_ms=tpot, capture_s=1.0
            ),
        }
        for i, order in enumerate(("AB", "BA", "AB"))
    ]


def observed_identity(architecture, tp_size):
    return dict(
        model=dict(
            architecture=architecture,
            checkpoint="revision",
            config="config-hash",
            quantization="fp8",
        ),
        dtype="bfloat16",
        tp_size=tp_size,
        sm="sm120",
        topology={
            "ordered_links": [
                ["X" if rank == peer else "PIX" for peer in range(tp_size)]
                for rank in range(tp_size)
            ]
        },
        software={"nccl": "2.28.9", "cuda": "13.0"},
        attention={"prefill": "flashinfer", "decode": "triton"},
        collective={"transport": "native-nccl"},
        graph={"backend": "breakable", "bucket": 8192},
        workload={"concurrency": 1, "input_tokens": 8192},
    )


def measurements(identity):
    modes = candidate_modes(identity["model"]["architecture"], identity["tp_size"])
    return dict(
        version=CALIBRATION_VERSION,
        policy_version=POLICY_VERSION,
        candidate_modes=list(modes),
        identity=copy.deepcopy(identity),
        limits=dict(
            itl_p95_ms=15.0,
            peak_memory_bytes=200,
            capture_s=2.0,
            throughput_regression=0.01,
        ),
        candidates={mode: cohort(269.0, 2819.0, candidate=mode) for mode in modes},
    )


class TestPrefillOverlapTune(CustomTestCase):
    def setUp(self):
        self.identity = observed_identity("Qwen3ForCausalLM", 2)
        self.calibration = measurements(self.identity)
        self.candidates = self.calibration["candidates"]
        self.candidates["parallel2_2_tp2"][0]["route_verified"] = False

    def verify_mode(self, mode):
        plan, _ = select_plan(self.calibration, self.identity)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["mode"], mode)

    def test_keep_established_plan_for_a_tie(self):
        self.verify_mode("parallel4")

    def test_select_from_paired_candidates_for_each_supported_deployment(self):
        for architecture, tp_size, alternative, default in (
            ("Qwen3ForCausalLM", 2, "parallel", "parallel4"),
            ("Qwen3ForCausalLM", 2, "parallel2_2_tp2", "parallel4"),
            ("Qwen3ForCausalLM", 4, "parallel2_2", "parallel4_tp4"),
            ("Qwen3ForCausalLM", 4, "parallel_tp4", "parallel4_tp4"),
            ("Qwen3_5MoeForConditionalGeneration", 2, "ar1-4096", "default"),
            ("Qwen3_5MoeForConditionalGeneration", 4, "ar2-2048", "default"),
            ("Qwen4ExpForConditionalGeneration", 2, "ar1-ar2-2048", "ar1-ar2"),
        ):
            with self.subTest(architecture=architecture, tp_size=tp_size):
                identity = observed_identity(architecture, tp_size)
                calibration = measurements(identity)
                plan, _ = select_plan(calibration, identity)
                self.assertEqual(plan["mode"], default)
                calibration["candidates"][alternative] = cohort(
                    259.0, 2808.0, candidate=alternative
                )
                plan, _ = select_plan(calibration, identity)
                self.assertEqual(plan["mode"], alternative)
                self.assertEqual(plan["identity"], identity)
                self.assertEqual(plan["version"], PLAN_VERSION)
                self.assertEqual(plan["policy_version"], POLICY_VERSION)

    def test_compare_multiple_alternatives_after_default_fails(self):
        identity = observed_identity("Qwen3_5MoeForConditionalGeneration", 2)
        calibration = measurements(identity)
        candidates = calibration["candidates"]
        candidates["default"][0]["route_verified"] = False
        candidates["ar1-2048"] = cohort(259.0, 2808.0, candidate="ar1-2048")
        candidates["ar1-4096"] = cohort(254.0, 2808.0, candidate="ar1-4096")
        plan, _ = select_plan(calibration, identity)
        self.assertEqual(plan["mode"], "ar1-4096")

    def test_no_plan_for_unsupported_qwen38_tp4(self):
        identity = observed_identity("Qwen4ExpForConditionalGeneration", 4)
        plan, reason = select_plan(measurements(identity), identity)
        self.assertIsNone(plan)
        self.assertIn("supported", reason)

    def test_do_not_transfer_a_tp2_calibration_to_tp4(self):
        identity = observed_identity("Qwen3ForCausalLM", 4)
        plan, reason = select_plan(self.calibration, identity)
        self.assertIsNone(plan)
        self.assertIn("no matching calibration", reason)

    def test_compatibility_ignores_provenance_and_checks_material_fields(self):
        self.identity["source"] = "docs-only-revision"
        self.verify_mode("parallel4")
        for group, key, value in (
            ("model", "checkpoint", "different-revision"),
            ("model", "config", "changed-config"),
            ("model", "quantization", "none"),
            ("software", "nccl", "2.30.7"),
            ("collective", "transport", "flashinfer-ipc"),
            ("attention", "prefill", "other"),
            ("topology", "ordered_links", [["X", "SYS"], ["SYS", "X"]]),
            ("workload", "concurrency", 4),
        ):
            with (
                self.subTest(group=group, key=key),
                patch.dict(self.identity[group], {key: value}),
            ):
                self.assertIsNone(select_plan(self.calibration, self.identity)[0])
        for changes in (
            {"sm": "sm100"},
            {"dtype": "float16"},
            {"graph": {"backend": "breakable", "bucket": 4096}},
            {"graph": {"backend": "full", "bucket": 8192}},
        ):
            with self.subTest(changes=changes), patch.dict(self.identity, changes):
                self.assertIsNone(select_plan(self.calibration, self.identity)[0])

    def test_stale_policy_and_incomplete_records_do_not_write_a_plan(self):
        for changes in (
            {"version": 2},
            {"policy_version": 2},
            {"policy_version": POLICY_VERSION + 1},
            {"candidate_modes": ["parallel4", "parallel"]},
            {"candidates": {"parallel": cohort(259.0, 2808.0)}},
            {"limits": {}},
        ):
            with self.subTest(changes=changes), patch.dict(self.calibration, changes):
                self.assertIsNone(select_plan(self.calibration, self.identity)[0])

    def test_invalid_ordered_topology_cannot_qualify_a_plan(self):
        invalid = {"ordered_links": [["NODE", "X"], ["NODE", "NODE"]]}
        self.identity["topology"] = invalid
        self.calibration["identity"]["topology"] = invalid
        self.assertIsNone(select_plan(self.calibration, self.identity)[0])

    def test_reject_unverified_routes_and_decode_regression(self):
        self.candidates["parallel"][1]["route_verified"] = False
        self.candidates["parallel4"] = cohort(249.0, 2800.0, tpot=10.4)
        self.verify_mode("off")

    def test_admission_and_accuracy_rejections_need_no_performance_data(self):
        rejected = self.calibration["rejected"] = {
            "parallel4": "capture rejection",
            "parallel2_2_tp2": "capture rejection",
        }
        self.assertIsNone(select_plan(self.calibration, self.identity)[0])
        del self.candidates["parallel4"]
        del self.candidates["parallel2_2_tp2"]
        self.verify_mode("parallel")
        del self.candidates["parallel"]
        rejected["parallel"] = "strict numerical failure"
        self.verify_mode("off")
        rejected["parallel"] = " "
        self.assertIsNone(select_plan(self.calibration, self.identity)[0])

    def test_reject_missing_alternation_and_inexact_output(self):
        self.candidates["parallel"][1]["order"] = "AB"
        self.candidates["parallel4"][0]["exact"] = False
        self.assertIsNone(select_plan(self.calibration, self.identity)[0])
        self.candidates["parallel"][1]["order"] = "BA"
        self.verify_mode("parallel")
        self.candidates["parallel"][0]["exact"] = False
        self.verify_mode("off")

    def test_reject_reused_start_and_single_large_e2e_regression(self):
        pair = self.candidates["parallel"][2]
        for run_id in ("parallel-1", "parallel4-1", "baseline-1"):
            with self.subTest(run_id=run_id), patch.dict(pair, {"after_run": run_id}):
                self.assertIsNone(select_plan(self.calibration, self.identity)[0])
        for pairs in self.candidates.values():
            pairs[1]["after"]["e2e_ms"] = 3200.0
        self.verify_mode("off")

    def test_require_shared_baseline_cohort_and_valid_measurements(self):
        pair = self.candidates["parallel"][0]
        for changes in (
            {"before_run": "different-baseline"},
            {"before": dict(pair["before"], throughput=2.0)},
            {"after": dict(pair["after"], capture_s=float("nan"))},
        ):
            with self.subTest(changes=changes), patch.dict(pair, changes):
                self.assertIsNone(select_plan(self.calibration, self.identity)[0])
        additional_pair = copy.deepcopy(pair)
        additional_pair.update(
            order="BA", before_run="baseline-extra", after_run="parallel-extra"
        )
        self.candidates["parallel"].append(additional_pair)
        self.assertIsNone(select_plan(self.calibration, self.identity)[0])

    def test_predeclared_tail_memory_capture_and_throughput_limits(self):
        self.candidates["parallel4"][0]["route_verified"] = False
        for metric, value in (
            ("itl_p95_ms", 16.0),
            ("peak_memory_bytes", 201),
            ("capture_s", 3.0),
            ("throughput", 0.98),
        ):
            with (
                self.subTest(metric=metric),
                patch.dict(self.candidates["parallel"][0]["after"], {metric: value}),
            ):
                self.verify_mode("off")

    def test_qualification_trial_uses_observed_identity_and_accepted_mode(self):
        with TemporaryDirectory() as directory:
            identity = observed_identity("Qwen4ExpForConditionalGeneration", 2)
            runtime_file = Path(directory) / "runtime.json"
            runtime_file.write_text(json.dumps(identity))
            for mode in ("off", "ar1-ar2-2048"):
                args = [
                    "tune",
                    "--runtime-identity",
                    str(runtime_file),
                    "--trial",
                    mode,
                ]
                with (
                    self.subTest(mode=mode),
                    patch("sys.argv", args),
                    redirect_stdout(StringIO()) as output,
                ):
                    main()
                plan = json.loads(output.getvalue())
                self.assertEqual(plan["mode"], mode)
                self.assertEqual(plan["reason"], "qualification trial")
                self.assertEqual(plan["identity"], identity)
            args = [
                "tune",
                "--runtime-identity",
                str(runtime_file),
                "--trial",
                "parallel",
            ]
            with (
                patch("sys.argv", args),
                redirect_stderr(StringIO()) as error,
                self.assertRaises(SystemExit) as exc,
            ):
                main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("trial mode must be one of", error.getvalue())

    def test_cli_writes_plan_only_after_validating_measurements(self):
        with TemporaryDirectory() as directory:
            runtime_file = Path(directory) / "runtime.json"
            runtime_file.write_text(json.dumps(self.identity))
            calibration_file = Path(directory) / "calibration.json"
            plan_file = Path(directory) / "plan.json"
            plan_file.write_text("previous plan")
            args = [
                "tune",
                "--runtime-identity",
                str(runtime_file),
                "--calibration",
                str(calibration_file),
                "--output",
                str(plan_file),
            ]
            for data in (None, "invalid JSON"):
                if data is not None:
                    calibration_file.write_text(data)
                with (
                    self.subTest(data=data),
                    patch("sys.argv", args),
                    redirect_stderr(StringIO()) as error,
                    self.assertRaises(SystemExit) as exc,
                ):
                    main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("no matching calibration", error.getvalue())
                self.assertEqual(plan_file.read_text(), "previous plan")
            calibration_file.write_text(json.dumps(self.calibration))
            with patch("sys.argv", args):
                main()
            expected, _ = select_plan(self.calibration, self.identity)
            self.assertEqual(json.loads(plan_file.read_text()), expected)
            self.assertEqual(
                load_plan(self.identity, plan_file),
                (expected["mode"], expected["reason"]),
            )
            self.assertEqual(
                set(Path(directory).iterdir()),
                {runtime_file, calibration_file, plan_file},
            )

    def test_default_plan_lookup_and_invalid_explicit_path(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ,
                {
                    "XDG_CACHE_HOME": directory,
                    "SGLANG_PREFILL_OVERLAP_PLAN_PATH": "",
                },
            ),
        ):
            path = cache_path(self.identity)
            path.parent.mkdir(parents=True)
            plan, reason = select_plan(self.calibration, self.identity)
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(self.identity), (plan["mode"], reason))

            with patch.dict(
                os.environ,
                {
                    "SGLANG_PREFILL_OVERLAP_PLAN_PATH": (
                        "~sglang_no_such_calibration_user_9558/plan.json"
                    )
                },
            ):
                self.assertEqual(
                    load_plan(self.identity), (None, "invalid calibration path")
                )

            plan["policy_version"] = 2
            path.write_text(json.dumps(plan))
            self.assertEqual(
                load_plan(self.identity), (None, "incompatible calibration file")
            )

    def test_observed_identity_tracks_effective_backends_padding_and_kernel(self):
        architecture = "Qwen3_5MoeForConditionalGeneration"
        config = SimpleNamespace(
            model_path="testing/qwen35-fp8",
            revision="revision",
            quantization="fp8",
            hf_config=SimpleNamespace(to_dict=lambda: {"model_type": "qwen3_5_moe"}),
        )
        linear = SimpleNamespace(
            prefill=SimpleNamespace(value="flashinfer"),
            decode=SimpleNamespace(value="triton"),
            verify=SimpleNamespace(value="triton"),
        )
        runner = SimpleNamespace(
            device="cuda",
            gpu_id=0,
            dtype=torch.bfloat16,
            model_config=config,
            prefill_attention_backend_str="flashinfer",
            decode_attention_backend_str="triton",
            linear_attn_backends=linear,
        )
        group = SimpleNamespace(
            world_size=2,
            pcie_ipc_comm=object(),
            get_available_pynccl_comm=lambda: None,
        )
        kernel = {"sglang-kernel": "0.4.11"}
        props = SimpleNamespace(uuid="GPU-0", name="SM120", total_memory=70 * 2**30)

        def observe():
            return observe_identity(architecture, runner, group, (8192,))

        with (
            TemporaryDirectory() as directory,
            get_context().override_server_args(
                nnodes=1, disable_cuda_graph_padding=False, page_size=64
            ),
            patch.multiple(
                torch.cuda,
                is_available=Mock(return_value=True),
                device_count=Mock(return_value=2),
                get_device_capability=Mock(return_value=(12, 0)),
                get_device_properties=Mock(return_value=props),
            ),
            patch(
                "sglang.srt.prefill_overlap_plans.subprocess.check_output",
                return_value=b"test inventory",
            ),
            patch(
                "sglang.srt.prefill_overlap_plans._package_version",
                side_effect=kernel.get,
            ),
        ):
            identity = observe()
            self.assertEqual(
                identity["attention"]["linear"],
                {"prefill": "flashinfer", "decode": "triton", "verify": "triton"},
            )
            self.assertIs(identity["workload"]["disable_cuda_graph_padding"], False)
            self.assertEqual(identity["software"]["sglang-kernel"], "0.4.11")
            plan, reason = select_plan(measurements(identity), identity)
            plan_file = Path(directory) / "plan.json"
            plan_file.write_text(json.dumps(plan))
            self.assertEqual(load_plan(observe(), plan_file), ("default", reason))

            for phase in ("prefill", "decode", "verify"):
                with (
                    self.subTest(phase=phase),
                    patch.object(linear, phase, SimpleNamespace(value="cutedsl")),
                ):
                    self.assertEqual(
                        load_plan(observe(), plan_file),
                        (None, "incompatible calibration file"),
                    )
            with get_exec().graph.override(disable_cuda_graph_padding=True):
                self.assertEqual(
                    load_plan(observe(), plan_file),
                    (None, "incompatible calibration file"),
                )
            with get_schedule().override(page_size=128):
                self.assertEqual(
                    load_plan(observe(), plan_file),
                    (None, "incompatible calibration file"),
                )
            with patch.dict(kernel, {"sglang-kernel": "0.4.12"}):
                self.assertEqual(
                    load_plan(observe(), plan_file),
                    (None, "incompatible calibration file"),
                )


if __name__ == "__main__":
    unittest.main()
