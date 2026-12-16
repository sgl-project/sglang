"""Same-TP PD handoff with deterministic probes and ordinary KV canaries."""

import json
import unittest
import uuid

import requests
import test_sidecar as _sidecar
import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.violation_assert_mixin import CanaryViolationAssertMixin
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
    assert_process_healthy,
    configure_nixl_pd_backend,
)

register_cuda_ci(est_time=240, stage="extra-a", runner_config="2-gpu-large")


class TestSidecarPD(
    _sidecar.SidecarFixture, CanaryViolationAssertMixin, PDDisaggregationServerBase
):
    capture_per_side_logs = True
    backend = "mooncake"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = cls.engine_options["model_path"]
        args = [
            "--skip-server-warmup",
            "--activation-monitor-sidecar-input-scores",
            "--kv-canary",
            "log",
            "--kv-canary-real-data",
            "partial",
        ]
        for name, value in cls.engine_options.items():
            if name == "model_path":
                continue
            args.append("--" + name.replace("_", "-"))
            if value is not True:
                args.append(
                    json.dumps(value) if isinstance(value, (dict, list)) else str(value)
                )
        cls.extra_prefill_args = args
        cls.extra_decode_args = list(args)
        cls.transfer_backend = ["--disaggregation-transfer-backend", cls.backend]
        if cls.backend == "nixl":
            configure_nixl_pd_backend(cls)
        cls.launch_all()

    def _captured_log_text(self, side=None):
        return "".join(
            getattr(self, f"_{side}_{stream}_buf").getvalue()
            for stream in ("stdout", "stderr")
        )

    def generate(self, tokens, length):
        rid = uuid.uuid4().hex
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "rid": rid,
                "input_ids": tokens,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": length,
                    "ignore_eos": True,
                },
            },
            timeout=60,
        )
        response.raise_for_status()
        output = response.json()
        self.assertEqual(len(output["output_ids"]), length)
        value = self.snapshot(rid)
        self.check_scores(value, length)
        response = requests.get(
            f"{self.url}/v1/monitor_scores/{rid}?scope=input", timeout=5
        )
        response.raise_for_status()
        inputs = response.json()
        self.check_scores(inputs, len(tokens))
        for name in inputs["monitors"]:
            self.assertEqual(
                inputs["monitors"][name]["scores"][-1],
                value["monitors"][name]["scores"][0],
            )
        return output, value, inputs

    def test_prefix_branch_and_handoff_only(self):
        for url in (self.prefill_url, self.decode_url):
            response = requests.post(url + "/flush_cache", timeout=30)
            response.raise_for_status()
        prompt = list(range(1, 81))
        parent_output, parent, parent_inputs = self.generate(prompt, 12)
        branch, _, branch_inputs = self.generate(prompt[:64] + [91, 92], 8)
        self.assertGreater(branch["meta_info"]["cached_tokens"], 0)
        cached = branch["meta_info"]["cached_tokens"]
        for name in parent_inputs["monitors"]:
            self.assertEqual(
                branch_inputs["monitors"][name]["scores"][:cached],
                parent_inputs["monitors"][name]["scores"][:cached],
            )
        # A one-token response finishes at handoff, without a decode forward.
        handoff, value, _ = self.generate(prompt, 1)
        self.assertGreater(handoff["meta_info"]["cached_tokens"], 0)
        self.assertEqual(handoff["output_ids"], parent_output["output_ids"][:1])
        # Cold-vs-hit parity smoke; standalone numerical references live in the
        # scorer tests. Cached BF16 execution can have small rounding differences.
        for name in ("mlp", "mingru"):
            torch.testing.assert_close(
                torch.tensor(value["monitors"][name]["scores"][0]),
                torch.tensor(parent["monitors"][name]["scores"][0]),
                rtol=2e-3,
                atol=2e-3,
            )
        for side in ("prefill", "decode"):
            self.assert_no_violation(side=side, wait_seconds=0.5)
            assert_process_healthy(
                self,
                side,
                getattr(self, f"process_{side}"),
                getattr(self, f"{side}_url"),
            )


if __name__ == "__main__":
    unittest.main()
