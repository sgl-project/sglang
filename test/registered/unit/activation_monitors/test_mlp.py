import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from sglang.srt.activation_monitors.base import MonitorAllocation, MonitorStep, TapSpec
from sglang.srt.activation_monitors.factory import load_monitors
from sglang.srt.activation_monitors.mlp import create_mlp_monitor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMLPMonitor(CustomTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        generator = torch.Generator().manual_seed(17)
        shapes = {
            "input_norm.weight": (7,),
            "feature.weight": (11, 7),
            "feature.bias": (11,),
            "readout.weight": (2, 11),
            "readout.bias": (2,),
        }
        self.weights = {
            name: torch.randn(shape, generator=generator)
            for name, shape in shapes.items()
        }
        self.config = {
            "format_version": 1,
            "architecture": "mlp",
            "base_model": {"id": "test/model", "revision": "abc123"},
            "weights": "model.safetensors",
            "tap_ids": ["layer.2.input"],
            "outputs": [{"name": name, "score_type": "logit"} for name in ("a", "b")],
            "hidden_size": 7,
            "feature_size": 11,
            "compute_dtype": "bfloat16",
            "normalization": {
                "type": "rms_norm",
                "epsilon": 1e-6,
                "input_dtype": "bfloat16",
                "output_dtype": "bfloat16",
            },
        }

    def load(self):
        save_file(self.weights, self.path / "model.safetensors")
        (self.path / "config.json").write_text(json.dumps(self.config))
        return create_mlp_monitor(name="test", config={"checkpoint": str(self.path)})

    def test_numerics_chunking_and_validity(self):
        for dtype in ("float32", "bfloat16"):
            for normalized in (True, False):
                with self.subTest(dtype=dtype, normalized=normalized):
                    self.config["compute_dtype"] = dtype
                    self.config["normalization"] = (
                        {
                            "type": "rms_norm",
                            "epsilon": 1e-6,
                            "input_dtype": "bfloat16",
                            "output_dtype": dtype,
                        }
                        if normalized
                        else None
                    )
                    if normalized:
                        self.weights["input_norm.weight"] = torch.linspace(0.6, 1.4, 7)
                    else:
                        self.weights.pop("input_norm.weight", None)
                    monitor = self.load()
                    tap = TapSpec(
                        "layer.2.input", 2, "input", "residual", (7,), torch.float32
                    )
                    monitor.allocate(
                        MonitorAllocation(2051, torch.device("cpu"), {tap.tap_id: tap})
                    )
                    storage = monitor._scores.data_ptr()
                    for rows in (0, 2, 2051, 1027):
                        hidden = torch.sin(torch.arange(rows * 7).reshape(rows, 7) / 11)
                        hidden[:1].mul_(1e-5)
                        original = hidden.clone()
                        x = hidden
                        if normalized:
                            x = F.rms_norm(
                                x.bfloat16().float(),
                                (7,),
                                self.weights["input_norm.weight"],
                                eps=1e-6,
                            ).bfloat16()
                        # Independent reference: FP32 parameters under the training autocast policy.
                        with torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=dtype == "bfloat16"
                        ):
                            features = F.gelu(
                                F.linear(
                                    x.float(),
                                    self.weights["feature.weight"],
                                    self.weights["feature.bias"],
                                )
                            )
                        expected = (
                            F.linear(features.float(), self.weights["readout.weight"])
                            + self.weights["readout.bias"]
                        )
                        monitor._scores.fill_(float("nan"))
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            monitor.on_tap(tap.tap_id, hidden)
                        valid = torch.ones(rows, dtype=torch.bool)
                        valid[-1:] = False
                        step = MonitorStep(
                            valid, torch.empty(rows, 2), torch.zeros_like(valid)
                        )
                        monitor.run(step)
                        torch.testing.assert_close(step.out, expected)
                        torch.testing.assert_close(hidden, original)
                        self.assertEqual(step.out_valid.tolist(), valid.tolist())
                        self.assertEqual(monitor._scores.data_ptr(), storage)
                        self.assertTrue(monitor._scores[rows:].isnan().all())
                    with self.assertRaisesRegex(RuntimeError, "allocated capacity"):
                        monitor.on_tap(tap.tap_id, torch.empty(2052, 7))

    def test_weights_paths(self):
        expected = self.load().identity.weights_digest
        nested = self.path / "weights"
        nested.mkdir()
        (nested / "model.safetensors").symlink_to("../model.safetensors")
        self.config["weights"] = "weights/model.safetensors"
        self.assertEqual(self.load().identity.weights_digest, expected)
        for name in ("../model.safetensors", "weights/../../model.safetensors"):
            with self.subTest(name=name):
                self.config["weights"] = name
                with self.assertRaisesRegex(ValueError, "inside the checkpoint"):
                    self.load()

    def test_artifact_validation_and_factory(self):
        first = self.load()
        self.config["weights_sha256"] = hashlib.sha256(
            (self.path / "model.safetensors").read_bytes()
        ).hexdigest()
        self.load()
        (monitor,) = load_monitors(
            [
                {
                    "name": "probe",
                    "factory": "sglang.srt.activation_monitors.mlp:create_mlp_monitor",
                    "config": {"checkpoint": str(self.path)},
                }
            ]
        )
        self.assertEqual(monitor.name, "probe")
        self.assertEqual(monitor.identity.weights_digest, first.identity.weights_digest)
        # Identity hashes the artifact JSON, including explicit defaults.
        self.config["weights_dtype"] = "float32"
        explicit = self.load()
        expected = hashlib.sha256(
            json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(explicit.identity.config_digest, expected)
        self.assertNotEqual(
            explicit.identity.config_digest, monitor.identity.config_digest
        )
        for key, value in (
            ("feature_size", 0),
            ("tap_ids", []),
            ("weights_sha256", "0" * 64),
            ("compute_dtype", "int8"),
        ):
            with self.subTest(key=key):
                original = self.config[key]
                self.config[key] = value
                with self.assertRaises(ValueError):
                    self.load()
                self.config[key] = original
        self.config.pop("weights_sha256")
        self.weights["feature.weight"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint tensor"):
            self.load()


if __name__ == "__main__":
    unittest.main()
