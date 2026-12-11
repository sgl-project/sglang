"""Minimal unit tests for the covariance probe checkpoint and scorer."""

import json
import tempfile
import unittest
from pathlib import Path

import msgspec
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from sglang_activation_monitor_sidecar.checkpoint import (
    CovarianceCheckpoint,
    load_checkpoint,
)
from sglang_activation_monitor_sidecar.scorers import build_scorer

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def make_covariance_checkpoint(
    path: Path, *, hidden_size: int = 7, rank: int = 4, normalized: bool = False
):
    config = {
        "format_version": 1,
        "architecture": "covariance",
        "base_model": {"id": "test/model", "revision": "abc123"},
        "weights": "model.safetensors",
        "tap_ids": ["layer.36.output"],
        "outputs": [{"name": name, "score_type": "logit"} for name in ("pos", "neg")],
        "hidden_size": hidden_size,
        "rank": rank,
        "compute_dtype": "float32",
        "normalization": (
            {
                "type": "rms_norm",
                "epsilon": 1e-6,
                "input_dtype": "bfloat16",
                "output_dtype": "float32",
            }
            if normalized
            else None
        ),
    }
    schema = msgspec.convert(config, type=CovarianceCheckpoint)
    generator = torch.Generator().manual_seed(29)
    weights = {
        name: torch.randn(shape, generator=generator) * 0.3
        for name, shape in schema.tensor_shapes().items()
    }
    save_file(weights, path / config["weights"])
    (path / "config.json").write_text(json.dumps(config))
    return config, weights


class TestCovarianceProbe(unittest.TestCase):
    def test_checkpoint_loading_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config, weights = make_covariance_checkpoint(path)
            loaded = load_checkpoint(path)
            self.assertIsInstance(loaded.config, CovarianceCheckpoint)
            self.assertEqual(loaded.weights.keys(), weights.keys())

            bad = dict(config, rank=0)
            (path / "config.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "positive dimensions"):
                load_checkpoint(path)

            bad = dict(config, weights="/abs/model.safetensors")
            (path / "config.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "relative"):
                load_checkpoint(path)

            (path / "config.json").write_text(json.dumps(config))
            bad_weights = dict(weights, bias=torch.zeros(2 * config["rank"] + 1))
            save_file(bad_weights, path / config["weights"])
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint tensor"):
                load_checkpoint(path)

    def test_forward_and_incremental_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            _, weights = make_covariance_checkpoint(path, hidden_size=7, rank=4)
            scorer = build_scorer(path)
            hidden = torch.sin(torch.arange(6 * 7, dtype=torch.float32).reshape(6, 7))

            projected = F.linear(hidden, weights["weight"], weights["bias"]).double()
            u, v = projected.chunk(2, dim=-1)
            expected = []
            for t in range(1, len(hidden) + 1):
                u_t, v_t = u[:t], v[:t]
                cov = (u_t.T @ v_t) / t - torch.outer(u_t.mean(0), v_t.mean(0))
                score = (
                    torch.einsum(
                        "ij,oij->o", cov.float(), weights["aggregation.readout"]
                    )
                    + weights["aggregation.bias"]
                )
                expected.append(score)
            expected = torch.stack(expected)

            full = scorer.score(hidden)
            torch.testing.assert_close(full.scores, expected)

            first = scorer.score(hidden[:2])
            history = scorer.history_after(scorer.empty_history(), first)
            restored = scorer.restore_history(
                history.position,
                {name: rows[-1:] for name, rows in first.state_rows.items()},
            )
            second = scorer.score(hidden[2:], restored)
            torch.testing.assert_close(
                torch.cat((first.scores, second.scores)), expected
            )


if __name__ == "__main__":
    unittest.main()
