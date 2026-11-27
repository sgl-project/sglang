"""Dense state scoring against an independent sequential checkpoint reference."""

import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from sglang_activation_monitor_sidecar.scorers import build_scorer
from test_features import make_checkpoint, make_linear_checkpoint, make_mlp_checkpoint

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def reference(features, config, weights):
    """One-token direct recurrence/attention, independent of extension scans."""
    dtype = features.dtype
    eps = config.get("rms_epsilon", 1e-6)

    def norm(value, name):
        return F.rms_norm(
            value.float(), (value.shape[-1],), weights[name + ".weight"], eps
        ).to(value.dtype)

    def linear(value, name):
        return F.linear(value.to(dtype), weights[name + ".weight"].to(dtype))

    def advance(feature, state):
        value = norm(feature, "memory.input_norm").float()
        gate = (
            F.linear(value, weights["memory.gate.weight"], weights["memory.gate.bias"])
            .double()
            .sigmoid()
        )
        candidate = F.linear(
            value, weights["memory.candidate.weight"], weights["memory.candidate.bias"]
        ).double()
        candidate = torch.where(candidate >= 0, candidate + 0.5, candidate.sigmoid())
        return (1 - gate) * state + gate * candidate

    state = torch.zeros(config["memory_size"], dtype=torch.float64)
    if config["architecture"] == "mingru":
        states = []
        for feature in features:
            state = advance(feature, state)
            states.append(state.float())
        raw = (
            F.linear(torch.stack(states), weights["readout.weight"])
            + weights["readout.bias"]
        )
        window = config.get("pool_window", 1)
        return torch.stack(
            [
                raw[max(0, index + 1 - window) : index + 1].mean(0)
                for index in range(len(features))
            ]
        )

    heads, size, window = (
        config["num_heads"],
        config["head_size"],
        config["window_size"],
    )
    all_keys, all_values, scores = [], [], []
    for position, feature in enumerate(features):
        if position >= window:
            state = advance(features[position - window], state)
        query, gate, key, value = (
            linear(norm(feature, "attention.input_norm"), "attention.qkv")
            .reshape(4, heads, size)
            .unbind(0)
        )
        scale = math.exp(
            config.get("query_scale_exponent", 0.1)
            * math.log1p((position + 1) / config.get("query_scale_reference", 2048.0))
        )
        query = (norm(query, "attention.query_norm") * scale).to(dtype)
        all_keys.append(norm(key, "attention.key_norm"))
        all_values.append(value)
        keys, values = (
            torch.stack(all_keys[-window:]),
            torch.stack(all_values[-window:]),
        )
        logits = torch.einsum("hd,thd->ht", query.float(), keys.float()) / math.sqrt(
            size
        )
        local_lse = torch.logsumexp(logits, dim=-1)
        local = torch.einsum("ht,thd->hd", logits.softmax(-1), values.float()).to(dtype)
        memory_key = norm(
            linear(state.float(), "memory.key").reshape(heads, size),
            "attention.key_norm",
        )
        memory_value = linear(state.float(), "memory.value").reshape(heads, size)
        memory_logit = (query.float() * memory_key.float()).sum(-1) / math.sqrt(size)
        memory_logit += math.log(min(position + 1, window)) + weights["memory.boost"]
        if position < window:
            memory_logit.fill_(-torch.inf)
        normalizer = torch.logaddexp(local_lse, memory_logit)
        context = (
            (local_lse - normalizer).exp()[:, None] * local.float()
            + (memory_logit - normalizer).exp()[:, None] * memory_value.float()
        ).to(dtype)
        gate = torch.sigmoid(gate.float() + weights["attention.gate_bias"][:, None])
        gated = (context * gate).to(dtype).reshape(heads * size)
        output = norm(linear(gated, "attention.output"), "attention.output_norm")
        scores.append(
            F.linear(
                F.gelu(output.float()),
                weights["readout.weight"],
                weights["readout.bias"],
            )
        )
    return torch.stack(scores)


class TestPortableScorers(unittest.TestCase):
    def test_stateless_score_passthrough_is_exact_and_does_not_require_history(self):
        for checkpoint in (make_linear_checkpoint, make_mlp_checkpoint):
            with (
                self.subTest(checkpoint=checkpoint),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory)
                checkpoint(path)
                scorer = build_scorer(path)
                expected = torch.sin(torch.arange(34).reshape(17, 2) / 7)
                actual = scorer.score_batch([expected[:3], expected[3:]], [0, 1000])
                torch.testing.assert_close(
                    torch.cat([r.scores for r in actual]), expected, rtol=0, atol=0
                )
                self.assertTrue(all(not result.state_rows for result in actual))
                self.assertEqual(scorer.restore_history(1000, {}), 1000)
                self.assertEqual(scorer.history_after(1000, actual[0]), 1003)

    def test_reference_chunking_and_prefix_resume(self):
        for architecture, pool_window in (
            ("mingru", 1),
            ("mingru", 5),
            ("local_attention_mingru", 5),
        ):
            for dtype in ("float32", "bfloat16"):
                with (
                    self.subTest(
                        architecture=architecture, dtype=dtype, pool_window=pool_window
                    ),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    path = Path(directory)
                    config, weights = make_checkpoint(
                        path, architecture, dtype, pool_window=pool_window
                    )
                    scorer = build_scorer(path)
                    hidden = torch.sin(torch.arange(145).reshape(29, 5) / 7)
                    features = scorer.projector.project(hidden)
                    result = scorer.score_features(features)
                    expected = reference(features, config, weights)
                    tolerance = 3e-3 if dtype == "bfloat16" else 4e-6
                    torch.testing.assert_close(
                        result.scores, expected, atol=tolerance, rtol=2e-5
                    )
                    history, chunks, start = scorer.empty_history(), [], 0
                    for end in (1, 3, 4, 5, 12, 29):
                        chunk = scorer.score_features(features[start:end], history)
                        chunks.append(chunk.scores)
                        history = scorer.history_after(history, chunk)
                        start = end
                    torch.testing.assert_close(
                        torch.cat(chunks), result.scores, atol=tolerance, rtol=2e-5
                    )
                    for position in (1, 3, 4, 5, 13, 28):
                        rows = {
                            name: value[
                                max(0, position - scorer.history_window) : position
                            ].clone()
                            for name, value in result.state_rows.items()
                        }
                        resumed = scorer.score_features(
                            features[position:], scorer.restore_history(position, rows)
                        )
                        torch.testing.assert_close(
                            resumed.scores,
                            result.scores[position:],
                            atol=tolerance,
                            rtol=2e-5,
                        )
                        # A different child prefix must not mutate its shared parent.
                        saved = {name: value.clone() for name, value in rows.items()}
                        scorer.score_features(
                            -features[position:], scorer.restore_history(position, rows)
                        )
                        for name, value in rows.items():
                            torch.testing.assert_close(
                                value, saved[name], atol=0, rtol=0
                            )

    def test_missing_or_misaligned_history_is_rejected(self):
        for architecture in ("mingru", "local_attention_mingru"):
            with (
                self.subTest(architecture=architecture),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory)
                make_checkpoint(path, architecture)
                scorer = build_scorer(path)
                features = torch.zeros(6, 4)
                result = scorer.score_features(features)
                with self.assertRaisesRegex(ValueError, "state names"):
                    scorer.restore_history(6, {})
                with self.assertRaisesRegex(ValueError, "history tensor"):
                    scorer.restore_history(6, result.state_rows)
                with self.assertRaisesRegex(ValueError, "features"):
                    scorer.score_features(features.double())
                empty = scorer.score_features(features[:0])
                self.assertEqual(empty.scores.shape, (0, 1))


if __name__ == "__main__":
    unittest.main()
