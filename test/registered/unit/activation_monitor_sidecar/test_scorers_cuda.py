"""Portable sidecar kernels against the independent dense CPU reference."""

import json
import tempfile
import unittest
from pathlib import Path

import msgspec
import torch
from safetensors.torch import save_file
from sglang_activation_monitor_sidecar.checkpoint import ProbeCheckpoint
from sglang_activation_monitor_sidecar.scorers import ScoreResult, build_scorer
from sglang_activation_monitor_sidecar.service import Sidecar
from sglang_activation_monitor_sidecar.store import PrefixStore

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def make_checkpoint(
    path, architecture="mingru", dtype="float32", pool_window=1, hidden_size=5
):
    config = {
        "format_version": 1,
        "architecture": architecture,
        "base_model": {"id": None, "revision": None},
        "weights": "model.safetensors",
        "tap_ids": ["layer.1.input"],
        "outputs": [{"name": "risk", "score_type": "logit"}],
        "hidden_size": hidden_size,
        "feature_size": 4,
        "memory_size": 7,
        "input_dtype": dtype,
        "compute_dtype": dtype,
    }
    if architecture == "local_attention_mingru":
        config.update(num_heads=2, head_size=3, window_size=4)
    else:
        config["pool_window"] = pool_window
    schema = msgspec.convert(config, type=ProbeCheckpoint)
    generator = torch.Generator().manual_seed(43)
    weights = {
        name: torch.randn(shape, generator=generator) * 0.3
        for name, shape in schema.tensor_shapes().items()
    }
    for name, value in weights.items():
        if "norm.weight" in name:
            value.add_(1)
    weights["memory.gate.bias"][:3] = torch.tensor([-15.0, 0.0, 15.0])
    weights["memory.candidate.weight"][0].zero_()
    weights["memory.candidate.bias"][0] = 0
    save_file(weights, path / config["weights"])
    (path / "config.json").write_text(json.dumps(config))
    return config, weights


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestSidecarCuda(CustomTestCase):
    def test_packed_requests_preserve_history_boundaries(self):
        for architecture, pool_window in (
            ("mingru", 1),
            ("mingru", 5),
            ("local_attention_mingru", 5),
        ):
            for dtype in ("float32", "bfloat16"):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    make_checkpoint(path, architecture, dtype, pool_window=pool_window)
                    cpu, gpu = build_scorer(path), build_scorer(path, "cuda:0")
                    features, histories, expected, reference = [], [], [], []
                    for prefix, count in ((0, 1), (3, 63), (6, 130), (129, 7), (0, 0)):
                        value = torch.sin(
                            torch.arange((prefix + count) * 4).reshape(-1, 4) / 7
                        ).to(cpu.dtype)
                        history = gpu.history_after(
                            gpu.empty_history(),
                            gpu.score_features(value[:prefix].cuda()),
                        )
                        features.append(value[prefix:].cuda())
                        histories.append(history)
                        expected.append(gpu.score_features(features[-1], history))
                        reference.append(cpu.score_features(value).scores[prefix:])
                    actual = gpu.score_batch(features, histories)
                    repeat = gpu.score_batch(features, histories)
                    host = Sidecar._to_cpu_batch(actual)
                    store = PrefixStore(1 << 20)
                    for i, (device, cpu_res) in enumerate(
                        zip(actual, host, strict=True)
                    ):
                        torch.testing.assert_close(
                            cpu_res.scores, device.scores.cpu(), rtol=0, atol=0
                        )
                        if not len(cpu_res.scores):
                            continue
                        origins = tuple(
                            (i + 1, row + 1) for row in range(len(cpu_res.scores))
                        )
                        tokens = tuple(range(len(cpu_res.scores)))
                        store.put_batch(
                            b"cuda-test",
                            origins,
                            0,
                            tokens,
                            (cpu_res.state_rows,),
                            (cpu_res.scores,),
                        )
                        restored = store.restore(b"cuda-test", origins, 0, tokens)
                        for name, rows in device.state_rows.items():
                            torch.testing.assert_close(
                                restored.states[0][name], rows.cpu(), rtol=0, atol=0
                            )
                    tolerance = 4e-3 if dtype == "bfloat16" else 6e-6
                    for result, other, independent, dense in zip(
                        actual, repeat, expected, reference, strict=True
                    ):
                        torch.testing.assert_close(
                            result.scores, other.scores, atol=0, rtol=0
                        )
                        torch.testing.assert_close(
                            result.scores, independent.scores, atol=tolerance, rtol=2e-5
                        )
                        torch.testing.assert_close(
                            result.scores.cpu(), dense, atol=tolerance, rtol=2e-5
                        )
                    advanced = [
                        gpu.history_after(history, result)
                        for history, result in zip(histories, actual, strict=True)
                    ]
                    self.assertIs(advanced[-1], histories[-1])
                    saved = [history.memory.clone() for history in advanced]
                    pointers = set()
                    for history, result in zip(advanced[:-1], actual[:-1], strict=True):
                        torch.testing.assert_close(
                            history.memory,
                            result.state_rows["memory"][-1],
                            rtol=0,
                            atol=0,
                        )
                        storage = history.memory.untyped_storage()
                        self.assertEqual(
                            storage.nbytes(),
                            history.memory.numel() * history.memory.element_size(),
                        )
                        self.assertNotIn(storage.data_ptr(), pointers)
                        pointers.add(storage.data_ptr())
                        result.state_rows["memory"].zero_()
                    for history, memory in zip(advanced, saved, strict=True):
                        torch.testing.assert_close(
                            history.memory, memory, rtol=0, atol=0
                        )

    def test_cpu_batch_is_complete_on_return_from_nondefault_stream(self):
        for names in (
            (),
            ("memory", "raw_scores"),
            ("features", "keys", "values", "memory"),
        ):
            expected = [
                ScoreResult(
                    torch.full((count, 1), float(index)),
                    {
                        name: torch.full(
                            (count, 2), float(index + column), dtype=torch.bfloat16
                        )
                        for column, name in enumerate(names)
                    },
                )
                for index, count in enumerate((3, 0, 257), 1)
            ]
            device = [
                ScoreResult(
                    value.scores.cuda(),
                    {name: rows.cuda() for name, rows in value.state_rows.items()},
                )
                for value in expected
            ]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch.cuda._sleep(10_000_000)
                actual = Sidecar._to_cpu_batch(device)
                self.assertTrue(
                    stream.query(), "CPU results returned before transfers completed"
                )
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(
                    value.scores, reference.scores, rtol=0, atol=0
                )
                for name in names:
                    torch.testing.assert_close(
                        value.state_rows[name],
                        reference.state_rows[name],
                        rtol=0,
                        atol=0,
                    )


if __name__ == "__main__":
    unittest.main()
