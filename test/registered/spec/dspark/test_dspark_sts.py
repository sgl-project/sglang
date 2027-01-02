import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.benchmark.dspark_sts_fit import (
    default_temperature_grid,
    fit,
    fit_sts_temperatures,
)
from sglang.srt.environ import envs
from sglang.srt.models.dspark import DSparkConfidenceHead
from sglang.srt.speculative.dspark_components import dspark_observability
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DsparkStepObservers,
)
from sglang.srt.speculative.dspark_components.dspark_sts import DSparkStsCalibration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=10, stage="nightly", runner_config="cpu-intel-ut")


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
    def test_fit_ignores_unverified_positions_in_shards(self):
        """An unverified draft must not count as a rejection in the fit."""
        with TemporaryDirectory() as directory:
            path = Path(directory)
            torch.save(
                {
                    "logits": torch.full((2, 2), 4.0),
                    "prefix_mask": torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
                    "observed_mask": torch.tensor([[True, True], [True, False]]),
                },
                path / "samples.pt",
            )
            output = path / "calibration.json"
            fit(data_glob=str(path / "*.pt"), out=output)
            result = DSparkStsCalibration.from_json(output.read_text())

        self.assertEqual(result.num_samples, 2)
        self.assertLess(result.ece_after[1], 1e-6)

    def test_fit_recovers_scale_from_capped_windows(self):
        """Compact verify checks only the first drafts of a row; counting the
        rest as rejections inflates the fitted temperatures."""
        torch.manual_seed(0)
        num_samples, gamma, scale = 60000, 4, 2.5
        base_logit = torch.tensor([2.0, 1.2, 0.8, 0.4])
        true_logit = base_logit[None, :] + torch.randn(num_samples, gamma) * 0.5
        accept = torch.rand(num_samples, gamma) < torch.sigmoid(true_logit)
        caps = torch.randint(1, gamma + 1, (num_samples, 1))
        num_correct = torch.minimum(
            accept.cumprod(dim=1).sum(dim=1, keepdim=True), caps
        )
        positions = torch.arange(gamma)[None, :]
        shard = {
            "logits": true_logit * scale,
            "prefix_mask": (positions < num_correct).float(),
        }

        def fit_shard(shard):
            with TemporaryDirectory() as directory:
                path = Path(directory)
                torch.save(shard, path / "samples.pt")
                output = path / "calibration.json"
                fit(data_glob=str(path / "*.pt"), out=output)
                return DSparkStsCalibration.from_json(output.read_text()).temperatures

        for temperature in fit_shard({**shard, "observed_mask": positions < caps}):
            self.assertGreater(temperature, scale / 1.5)
            self.assertLess(temperature, scale * 1.5)
        self.assertGreater(fit_shard(shard)[-1], scale * 1.5)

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


class TestCollectSts(CustomTestCase):
    def _collect(self, *, compact, num_correct_drafts, cap_trim_lens):
        with (
            TemporaryDirectory() as directory,
            patch.object(
                dspark_observability,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_rank=0),
            ),
            patch.object(dspark_observability, "_STS_COLLECT_FLUSH_EVERY", 1),
        ):
            path = Path(directory) / "samples"
            with envs.SGLANG_DSPARK_STS_COLLECT_PATH.override(str(path)):
                observer = DsparkStepObservers(
                    planner=SimpleNamespace(
                        carries_confidence=True,
                        is_compact_mode=compact,
                        mode_value="compact" if compact else "cap-accept",
                    ),
                    gamma=2,
                    verify_num_draft_tokens=3,
                    tp_rank=0,
                    device=torch.device("cpu"),
                    simulate_acc_len=-1,
                )
            # Argmax rejects both rows at the first draft.
            verify_ids = torch.tensor([[0, 1, 1], [0, 1, 1]])
            observer.observe_verify_step(
                forward_ct=0,
                reqs=[],
                bs=2,
                proposal_folded=False,
                verify_ids_2d=verify_ids,
                target_logits=torch.tensor([[2.0, 0.0]] * 6),
                layout=SimpleNamespace(verify_lens=torch.tensor([2, 3])),
                confidence=None,
                confidence_raw=torch.zeros((2, 2)),
                prefix_lens=torch.tensor([10, 10]),
                draft_tokens=verify_ids[:, 1:],
                draft_block=None,
                sampling_info=None,
                facts=None,
                num_correct_drafts=torch.tensor(num_correct_drafts),
                cap_trim_lens=torch.tensor(cap_trim_lens),
                bonus_tokens=torch.tensor([0, 0]),
                accept_lens=torch.tensor([2, 1]),
                verify_token_budget=None,
                req_pool_indices=torch.tensor([1, 2]),
                verify_tier_num_tokens=6,
                dp_tier_num_tokens=None,
            )
            return torch.load(f"{path}.0.pt", weights_only=True)

    def test_records_actual_sampled_prefix_and_verify_window(self):
        """Sampled acceptance may disagree with argmax, and compact verify can stop early."""
        shard = self._collect(
            compact=True, num_correct_drafts=[1, 0], cap_trim_lens=[0, 0]
        )
        torch.testing.assert_close(
            shard["prefix_mask"], torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        )
        torch.testing.assert_close(
            shard["observed_mask"], torch.tensor([[True, False], [True, True]])
        )

    def test_cap_accept_labels_the_drafts_past_its_cap(self):
        """Cap-accept checks both drafts of row 0 and then cuts the accepted count."""
        shard = self._collect(
            compact=False, num_correct_drafts=[1, 0], cap_trim_lens=[1, 0]
        )
        torch.testing.assert_close(
            shard["prefix_mask"], torch.tensor([[1.0, 1.0], [0.0, 0.0]])
        )
        self.assertTrue(shard["observed_mask"].all())


if __name__ == "__main__":
    unittest.main()
