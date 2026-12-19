"""The SPS tables must be able to say when a lookup extrapolates.

Both table paths clamp instead of extrapolating (``lookup`` floors to the
nearest probe; ``_interp_clamped`` pins to the end probes). That is the right
behavior for a measured table, but the runtime planner reads them at
M = num_reqs + budget, and the widest candidate budget spans the whole verify
window -- so a table whose probes stop below the deployment's
max_running x verify_num_draft_tokens silently mis-predicts wide-budget steps
and the planner over-trims. These tests pin the clamp detection on both
tables, the decision carrying it, and the profiler's build-time domain check.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.benchmark.dspark_sps_profiler import read_max_runtime_m
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkScheduleConfig,
    compute_verify_token_budget,
)
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsAdditiveCostTable,
    SpsCostTable,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _cost_table() -> SpsCostTable:
    return SpsCostTable(
        sample_batch_tokens=[8, 16, 32],
        sample_steps_per_sec=[1000.0, 950.0, 500.0],
        max_batch_tokens=64,
    )


def _additive_table() -> SpsAdditiveCostTable:
    return SpsAdditiveCostTable(
        bias_seconds=0.001,
        bs_probes=[8, 16],
        alpha_seconds=[0.0, 0.002],
        m_probes=[8, 48],
        theta_seconds=[0.0, 0.02],
    )


def _cfg(gamma: int = 3) -> DSparkScheduleConfig:
    return DSparkScheduleConfig(gamma=gamma)


class TestClampMode(CustomTestCase):
    def test_cost_table_reports_domain_exits(self):
        table = _cost_table()
        self.assertIsNone(table.clamp_mode(8))
        self.assertIsNone(table.clamp_mode(31))
        self.assertEqual(table.clamp_mode(4), "below")
        self.assertEqual(table.clamp_mode(33), "above")

    def test_additive_table_reports_domain_exits(self):
        table = _additive_table()
        # Both axes in domain.
        self.assertIsNone(table.clamp_mode(num_reqs=8, budget=8))
        # bs axis out of domain.
        self.assertEqual(table.clamp_mode(num_reqs=4, budget=0), "bs-below")
        self.assertEqual(table.clamp_mode(num_reqs=32, budget=0), "bs-above")
        # m axis out of domain (num_reqs in-domain, m = num_reqs + budget).
        self.assertEqual(table.clamp_mode(num_reqs=8, budget=48), "m-above")
        self.assertEqual(table.clamp_mode(num_reqs=8, budget=-1), "m-below")


class TestDecisionCarriesClamp(CustomTestCase):
    def _decision(self, table, num_reqs: int):
        survival = torch.full((num_reqs, 4), 0.9)
        return compute_verify_token_budget(
            history_survival_probs=survival, sps_table=table, cfg=_cfg()
        )

    def test_in_domain_decision_has_no_clamp(self):
        decision = self._decision(_additive_table(), num_reqs=8)
        self.assertIsNone(decision.table_clamp_mode)

    def test_above_domain_decision_flags_clamp(self):
        # bs=48 exceeds bs_probes[-1]=16: every candidate is an m-above or
        # bs-above clamped read, so the winner must carry a clamp mode.
        decision = self._decision(_additive_table(), num_reqs=48)
        self.assertIsNotNone(decision.table_clamp_mode)
        self.assertTrue(decision.table_clamp_mode.startswith(("bs-", "m-")))

    def test_cost_table_decision_flags_clamp(self):
        # A single flat probe makes theta = tau * sps monotone in the budget,
        # so the argmax lands at the widest candidate -- far above the probe.
        flat = SpsCostTable(
            sample_batch_tokens=[8], sample_steps_per_sec=[10.0], max_batch_tokens=8
        )
        decision = self._decision(flat, num_reqs=32)
        self.assertEqual(decision.table_clamp_mode, "above")


class TestReadMaxRuntimeM(CustomTestCase):
    def _manifest(self, data):
        # Not a generator: tuple-unpacking a generator closes it, which exits
        # the TemporaryDirectory context and deletes the file before the
        # assertion runs (caught on-box; the assertIsNone tests hid it).
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "m.manifest.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_reads_product_from_manifest(self):
        path = self._manifest(
            {"max_running_per_dp": 48, "verify_num_draft_tokens": 8}
        )
        self.assertEqual(read_max_runtime_m(manifest_path=path), 384)

    def test_missing_or_unreported_values_return_none(self):
        for data in (
            {},  # old manifest
            {"max_running_per_dp": -1, "verify_num_draft_tokens": 8},
            {"max_running_per_dp": 48},  # no vndt
        ):
            path = self._manifest(data)
            self.assertIsNone(read_max_runtime_m(manifest_path=path), data)

    def test_missing_file_returns_none(self):
        self.assertIsNone(
            read_max_runtime_m(manifest_path=Path("/nonexistent/manifest.json"))
        )


if __name__ == "__main__":
    unittest.main()
