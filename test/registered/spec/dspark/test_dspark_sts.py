import tempfile
import unittest
from pathlib import Path

import torch

from sglang.benchmark.dspark_sts_fit import (
    default_temperature_grid,
    fit,
    fit_sts_temperatures,
)
from sglang.srt.models.dspark import DSparkConfidenceHead
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestApplySts(CustomTestCase):
    def test_per_position_temperature_scales_each_column(self):
        head = DSparkConfidenceHead(hidden_size=8, markov_rank=4, with_markov=False)
        head.sts_temperatures = torch.tensor([0.5, 1.0, 2.0])
        confidence_raw = torch.full((2, 3), 2.0)
        out = head.apply_sts(confidence_raw)
        # Hand-computed sigmoid(2.0 / T) per column: identical raw logits with
        # distinct per-column T catch wrong-axis broadcasts, and dividing (not
        # multiplying) by T is what separates 0.982 from 0.731 in column 0.
        expected_row = [0.98201379, 0.88079708, 0.73105858]
        for row in out.tolist():
            for got, want in zip(row, expected_row):
                self.assertAlmostEqual(got, want, places=6)


class TestFitStsTemperatures(CustomTestCase):
    def test_invalid_shard_does_not_overwrite_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            shard = Path(directory) / "data.pt"
            out = Path(directory) / "calibration.json"
            for field, value in (("logits", torch.nan), ("prefix_mask", torch.inf)):
                with self.subTest(field=field):
                    data = {
                        "logits": torch.zeros(2, 3),
                        "prefix_mask": torch.ones(2, 3),
                    }
                    data[field][0, 1] = value
                    torch.save(data, shard)
                    out.write_text("previous", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, field):
                        fit(data_glob=str(shard), out=out)
                    self.assertEqual(out.read_text(encoding="utf-8"), "previous")

    def test_saturated_logits_are_valid(self):
        result = fit_sts_temperatures(
            logits=torch.tensor([[torch.inf, -torch.inf]]),
            prefix_mask=torch.tensor([[1.0, 0.0]]),
            grid=torch.ones(1),
        )
        self.assertEqual(result["temperatures"], [1.0, 1.0])
        self.assertLess(max(result["ece_after"]), 1e-6)

    def test_recovers_scale_and_reduces_ece(self):
        torch.manual_seed(0)
        num_samples, gamma, scale = 60000, 4, 2.5
        base_logit = torch.tensor([2.0, 1.2, 0.8, 0.4])
        true_logit = base_logit[None, :] + torch.randn(num_samples, gamma) * 0.5
        true_prob = torch.sigmoid(true_logit)
        accept = (torch.rand(num_samples, gamma) < true_prob).to(torch.float64)
        prefix_mask = torch.cumprod(accept, dim=1)
        overconfident_logits = true_logit * scale

        result = fit_sts_temperatures(
            logits=overconfident_logits,
            prefix_mask=prefix_mask,
            grid=default_temperature_grid(),
            num_bins=15,
        )

        self.assertEqual(len(result["temperatures"]), gamma)
        for temperature in result["temperatures"]:
            self.assertGreater(temperature, scale / 1.5)
            self.assertLess(temperature, scale * 1.5)
        mean_before = sum(result["ece_before"]) / gamma
        mean_after = sum(result["ece_after"]) / gamma
        self.assertLess(mean_after, 0.25 * mean_before)


if __name__ == "__main__":
    unittest.main()
