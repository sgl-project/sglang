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


def score_in_calls(scorer, features, sizes):
    """Score consecutive calls of the given sizes, resuming from the saved last row."""
    history, position, results = scorer.empty_history(), 0, []
    for size in sizes:
        result = scorer.score_features(features[position : position + size], history)
        position = scorer.history_after(history, result).position
        history = scorer.restore_history(
            position, {name: rows[-1:] for name, rows in result.state_rows.items()}
        )
        results.append(result)
    scores = torch.cat([result.scores for result in results])
    state = {
        name: torch.cat([result.state_rows[name] for result in results])
        for name in scorer.state_shapes
    }
    return scores, state


class TestCovarianceProbe(unittest.TestCase):
    def test_checkpoint_loading_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config, weights = make_covariance_checkpoint(path)
            loaded = load_checkpoint(path)
            self.assertIsInstance(loaded.config, CovarianceCheckpoint)
            self.assertEqual(
                set(loaded.weights),
                {"weight", "bias", "aggregation.readout", "aggregation.bias"},
            )

            bad = dict(config, rank=0)
            (path / "config.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "positive dimensions"):
                load_checkpoint(path)

            bad = dict(config, weights="/abs/model.safetensors")
            (path / "config.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "relative"):
                load_checkpoint(path)

            # Features are exported in compute_dtype and the wire has no float16:
            # such a probe must fail at load, not drop every exported row later.
            bad = dict(config, compute_dtype="float16")
            (path / "config.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "float16"):
                load_checkpoint(path)

            (path / "config.json").write_text(json.dumps(config))
            bad_weights = dict(weights, bias=torch.zeros(2 * config["rank"] + 1))
            save_file(bad_weights, path / config["weights"])
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint tensor"):
                load_checkpoint(path)

    def test_forward_and_incremental_aggregation(self):
        for normalized in (False, True):
            with (
                self.subTest(normalized=normalized),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory)
                config, weights = make_covariance_checkpoint(
                    path, hidden_size=7, rank=4, normalized=normalized
                )
                scorer = build_scorer(path)
                hidden = torch.sin(
                    torch.arange(6 * 7, dtype=torch.float32).reshape(6, 7)
                )

                value = hidden
                if normalized:
                    # The norm runs in FP32 between two roundings to input_dtype.
                    value = (
                        F.rms_norm(
                            hidden.bfloat16().float(),
                            (7,),
                            weights["input_norm.weight"],
                            config["normalization"]["epsilon"],
                        )
                        .bfloat16()
                        .float()
                    )
                projected = F.linear(value, weights["weight"], weights["bias"]).double()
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

                features = scorer.projector.project(hidden)
                scores, _ = score_in_calls(scorer, features, (2, 4))
                torch.testing.assert_close(scores, expected)

    def test_saved_sums_do_not_depend_on_scoring_call_boundaries(self):
        """Decode scores one row per call and every stored row is a restart point,
        so a score must not depend on how its sequence was split into calls."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            make_covariance_checkpoint(path, hidden_size=7, rank=4)
            scorer = build_scorer(path)
            # 2060 rows fill two 1024-row blocks and start a third;
            # the offset gives a large feature mean.
            features = scorer.projector.project(
                100
                + torch.sin(
                    torch.arange(2060 * 7, dtype=torch.float32).reshape(2060, 7)
                )
            )
            full = scorer.score_features(features)
            for sizes in ((3, 2057), (1, 2, 1021, 1036), (2056, 1, 1, 1, 1)):
                with self.subTest(sizes=sizes):
                    scores, state = score_in_calls(scorer, features, sizes)
                    for name, rows in full.state_rows.items():
                        torch.testing.assert_close(state[name], rows, rtol=0, atol=0)
                    # The FP32 readout rounds differently with the rows per call.
                    torch.testing.assert_close(
                        scores, full.scores, atol=4e-6, rtol=2e-5
                    )

    def test_device_alias_scores_and_restores_history(self):
        """A scorer built on "cpu:0" holds tensors that report "cpu";
        it must accept its own features and restored history (likewise for "cuda")."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            make_covariance_checkpoint(path, hidden_size=7, rank=4)
            hidden = torch.sin(torch.arange(6 * 7, dtype=torch.float32).reshape(6, 7))
            expected = build_scorer(path).score(hidden).scores
            scorer = build_scorer(path, "cpu:0")
            features = scorer.projector.project(hidden)
            scores, _ = score_in_calls(scorer, features, (2, 4))
            torch.testing.assert_close(scores, expected)


if __name__ == "__main__":
    unittest.main()
