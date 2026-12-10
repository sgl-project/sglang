import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.activation_monitors.base import (
    MonitorAllocation,
    MonitorIdentity,
    MonitorStep,
    TapSpec,
)
from sglang.srt.activation_monitors.factory import load_monitors
from sglang.srt.activation_monitors.linear import create_linear_monitor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLinearMonitor(CustomTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.tensors = {"bias": torch.tensor([0.25, -0.5])}
        for layer in (1, 4):
            self.tensors[f"layers.{layer}.weight"] = (
                torch.arange(10, dtype=torch.float32).reshape(2, 5) / 7 - layer
            )
            self.tensors[f"layers.{layer}.mean"] = torch.arange(5).float() / 3
            self.tensors[f"layers.{layer}.scale"] = torch.arange(1, 6).float() / 4
        save_file(self.tensors, self.path / "model.safetensors")
        self.config = {
            "format_version": 1,
            "architecture": "linear",
            "base_model": {"id": "test/model", "revision": "abc123"},
            "weights": "model.safetensors",
            "weights_dtype": "float32",
            "weights_sha256": hashlib.sha256(
                (self.path / "model.safetensors").read_bytes()
            ).hexdigest(),
            "tap_ids": ["layer.1.input", "model.final_residual"],
            "outputs": [
                {"name": "first", "score_type": "logit"},
                {"name": "second", "score_type": "logit"},
            ],
            "normalization": {"type": "per_tap_standardization"},
        }

    def load(self):
        (self.path / "config.json").write_text(json.dumps(self.config))
        return create_linear_monitor(name="test", config={"checkpoint": str(self.path)})

    def test_math_padding_and_capacity(self):
        monitor = self.load()
        taps = {
            tap: TapSpec(tap, layer, "input", "residual", (5,), torch.bfloat16)
            for tap, layer in zip(monitor.tap_ids, (1, 4))
        }
        capacity = 2051
        monitor.allocate(MonitorAllocation(capacity, torch.device("cpu"), taps))
        graph_storage = monitor._projected.data_ptr()
        self.assertLess(monitor._input.shape[0], capacity)
        for rows in (2, capacity, 1027, 2):
            expected = self.tensors["bias"].expand(rows, -1).clone()
            for tap in reversed(monitor.tap_ids):
                layer = taps[tap].layer_id
                hidden = torch.sin(
                    torch.arange(rows * 5).reshape(rows, 5) / 11
                ).bfloat16()
                expected += (
                    (hidden.float() - self.tensors[f"layers.{layer}.mean"])
                    * self.tensors[f"layers.{layer}.scale"]
                ) @ self.tensors[f"layers.{layer}.weight"].t()
                monitor.on_tap(tap, hidden)
            valid = torch.ones(rows, dtype=torch.bool)
            valid[-1] = False
            step = MonitorStep(valid, torch.empty(rows, 2), torch.zeros_like(valid))
            monitor.run(step)
            torch.testing.assert_close(step.out, expected)
            self.assertEqual(step.out_valid.tolist(), valid.tolist())
            self.assertEqual(monitor._projected.data_ptr(), graph_storage)
        self.assertEqual(
            [out.name for out in monitor.output_specs], ["first", "second"]
        )
        with self.assertRaisesRegex(RuntimeError, "allocated capacity"):
            monitor.on_tap(monitor.tap_ids[0], torch.empty(capacity + 1, 5))

    def test_rms_normalization_preserves_checkpoint_precision(self):
        """RMS gains and the checkpoint's rounding cannot fold into linear weights."""
        self.config["normalization"] = {
            "type": "rms_norm",
            "epsilon": 1e-6,
            "input_dtype": "bfloat16",
            "output_dtype": "bfloat16",
        }
        for layer in (1, 4):
            del self.tensors[f"layers.{layer}.mean"]
            del self.tensors[f"layers.{layer}.scale"]
            self.tensors[f"layers.{layer}.gain"] = torch.linspace(0.6, 1.4, 5)
        save_file(self.tensors, self.path / "model.safetensors")
        self.config["weights_sha256"] = None
        dtypes = ("float32", "float16", "bfloat16")
        for input_dtype in dtypes:
            for output_dtype in dtypes:
                with self.subTest(input_dtype=input_dtype, output_dtype=output_dtype):
                    self.config["normalization"].update(
                        input_dtype=input_dtype, output_dtype=output_dtype
                    )
                    monitor = self.load()
                    taps = {
                        tap: TapSpec(
                            tap, layer, "input", "residual", (5,), torch.float32
                        )
                        for tap, layer in zip(monitor.tap_ids, (1, 4))
                    }
                    monitor.allocate(MonitorAllocation(1027, torch.device("cpu"), taps))
                    storage = monitor._projected.data_ptr()
                    self.assertLess(monitor._input.shape[0], 1027)
                    for buffer in monitor._roundtrip.values():
                        self.assertEqual(buffer.shape, monitor._input.shape)
                    for rows in (1027, 2, 1027):
                        expected = self.tensors["bias"].expand(rows, -1).clone()
                        for tap in monitor.tap_ids:
                            layer = taps[tap].layer_id
                            hidden = torch.sin(
                                torch.arange(rows * 5).reshape(rows, 5) + layer
                            )
                            hidden[0].mul_(1e-5)
                            captured = hidden.to(getattr(torch, input_dtype))
                            normalized = (
                                torch.nn.functional.rms_norm(
                                    captured.float(),
                                    (5,),
                                    self.tensors[f"layers.{layer}.gain"],
                                    eps=1e-6,
                                )
                                .to(captured.dtype)
                                .to(getattr(torch, output_dtype))
                            )
                            expected += (
                                normalized.float()
                                @ self.tensors[f"layers.{layer}.weight"].t()
                            )
                            original = hidden.clone()
                            monitor.on_tap(tap, hidden)
                            torch.testing.assert_close(hidden, original)
                        valid = torch.ones(rows, dtype=torch.bool)
                        step = MonitorStep(
                            valid, torch.empty(rows, 2), torch.zeros_like(valid)
                        )
                        monitor.run(step)
                        torch.testing.assert_close(step.out, expected)
                        self.assertTrue(step.out_valid.all())
                        self.assertEqual(monitor._projected.data_ptr(), storage)

    def test_direct_standardization_keeps_small_differences_and_flags_overflow(self):
        tap = TapSpec(
            "layer.1.input", 1, "layer_input", "residual", (2,), torch.bfloat16
        )
        config = {
            "format_version": 1,
            "architecture": "standardized_linear",
            "base_model": {"id": "test/model"},
            "weights": "model.safetensors",
            "tap_ids": [tap.tap_id],
            "outputs": [{"name": "score", "score_type": "probability"}],
            "hidden_size": 2,
            "activation_dtype": "bfloat16",
            "temperature": 2.0,
            "output_transform": "sigmoid",
        }
        tensors = {
            "mu": torch.tensor([2**24 - 1.0, 0.0]),
            "sd": torch.tensor([2.0, 1.0]),
            "weight": torch.tensor([1.0, 0.125]),
            "bias": torch.tensor(0.125),
        }
        (self.path / "config.json").write_text(json.dumps(config))
        save_file(tensors, self.path / "model.safetensors")
        (monitor,) = load_monitors(
            [
                {
                    "name": "probe",
                    "factory": "sglang.srt.activation_monitors.standardized_linear:create_standardized_linear_monitor",
                    "config": {"checkpoint": str(self.path)},
                }
            ]
        )
        rows = 1026
        hidden = torch.full((rows, 2), 2**24, dtype=torch.bfloat16)
        hidden[:, 1] = torch.arange(rows) % 4
        hidden[-1, 0] = float("inf")
        monitor.allocate(
            MonitorAllocation(rows, torch.device("cpu"), {tap.tap_id: tap})
        )
        valid = torch.ones(rows, dtype=torch.bool)
        step = MonitorStep(valid, torch.empty(rows, 1), torch.zeros_like(valid))
        monitor.on_tap(tap.tap_id, hidden)
        monitor.run(step)

        # Subtracting the large mean after projection would lose the scalar bias.
        features = (hidden[:-1].float() - tensors["mu"]) / tensors["sd"]
        expected = torch.sigmoid((features @ tensors["weight"] + tensors["bias"]) / 2.0)
        torch.testing.assert_close(step.out[:-1, 0], expected)
        self.assertTrue(step.out_valid[:-1].all())
        self.assertFalse(step.out_valid[-1])

    def test_invalid_artifact_contract(self):
        cases = (
            ("format_version", 2),
            ("architecture", "attention"),
            ("weights_dtype", "float16"),
            ("base_model", {"id": "", "revision": None}),
            ("base_model", {"id": "test/model", "revision": ""}),
            ("weights", "/model.safetensors"),
            ("weights_sha256", "0" * 64),
            ("tap_ids", []),
            ("tap_ids", self.config["tap_ids"][:1] * 2),
            ("outputs", []),
            ("outputs", self.config["outputs"][:1] * 2),
            ("outputs", [{"name": "", "score_type": "logit"}]),
            ("outputs", [{"name": "score", "score_type": ""}]),
            ("outputs", [{"name": "wrong_count", "score_type": "logit"}]),
            ("normalization", {"type": "rms"}),
        )
        for key, value in cases:
            with self.subTest(key=key):
                previous = self.config[key]
                self.config[key] = value
                with self.assertRaises(ValueError):
                    self.load()
                self.config[key] = previous
        self.tensors["layers.4.scale"].fill_(torch.finfo(torch.float32).max)
        save_file(self.tensors, self.path / "model.safetensors")
        self.config["weights_sha256"] = None
        with self.assertRaisesRegex(ValueError, "overflows float32"):
            self.load()

    def test_factory_identity_and_instance_names(self):
        first = self.load()
        self.config = dict(reversed(list(self.config.items())))
        second = self.load()
        self.assertEqual(first.identity, second.identity)
        self.config["base_model"].pop("revision")
        self.assertIsNone(self.load().identity.model.revision)
        self.config["base_model"]["revision"] = None
        self.assertIsNone(self.load().identity.model.revision)
        self.config["base_model"]["id"] = None
        self.assertIsNone(self.load().identity.model.id)
        spec = {
            "name": "probe",
            "factory": "sglang.srt.activation_monitors.linear:create_linear_monitor",
            "config": {"checkpoint": str(self.path)},
        }
        for factory in (
            "sglang.srt.activation_monitors.linear:create_linear_monitor",
            "sglang.srt.activation_monitors.linear.create_linear_monitor",
        ):
            spec["factory"] = factory
            (monitor,) = load_monitors([spec])
            self.assertEqual(monitor.name, "probe")
        with self.assertRaisesRegex(ValueError, "unique"):
            load_monitors([spec, spec])
        for invalid in ({**spec, "unexpected": True}, {**spec, "config": []}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_monitors([invalid])

        with patch(
            "sglang.srt.model_executor.hook_manager.importlib.import_module",
            return_value=SimpleNamespace(create=lambda **kwargs: monitor),
        ):
            spec["factory"] = "custom:create"
            monitor.name = "different"
            with self.assertRaisesRegex(ValueError, "instance name"):
                load_monitors([spec])
            monitor.name = "probe"
            for attribute in ("tap_ids", "output_specs"):
                original = getattr(monitor, attribute)
                for invalid in ((), original[:1] * 2):
                    with self.subTest(attribute=attribute, invalid=invalid):
                        setattr(monitor, attribute, invalid)
                        with self.assertRaisesRegex(ValueError, "unique"):
                            load_monitors([spec])
                setattr(monitor, attribute, original)
            monitor.identity = MonitorIdentity("test", "1", "", "")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_monitors([spec])


if __name__ == "__main__":
    unittest.main()
