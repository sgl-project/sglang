"""Checkpoint precision and transport-feature parity without model weights."""

import hashlib
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import msgspec
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from sglang_activation_monitor_sidecar.checkpoint import (
    CovarianceCheckpoint,
    MLPCheckpoint,
    ProbeCheckpoint,
    load_checkpoint,
)
from sglang_activation_monitor_sidecar.features import FeatureProjector

from sglang.srt.activation_monitors.base import MonitorAllocation, MonitorStep, TapSpec
from sglang.srt.activation_monitors.linear import LinearMonitor
from sglang.srt.activation_monitors.mlp import MLPMonitor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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


def make_mlp_checkpoint(path, dtype="float32", normalization=True, hidden_size=5):
    return _make_projection_checkpoint(
        path,
        MLPCheckpoint,
        dtype,
        normalization,
        hidden_size,
        architecture="mlp",
        feature_size=4,
    )


def make_covariance_checkpoint(
    path, dtype="float32", normalization=True, hidden_size=7, rank=4
):
    return _make_projection_checkpoint(
        path,
        CovarianceCheckpoint,
        dtype,
        normalization,
        hidden_size,
        architecture="covariance",
        rank=rank,
    )


def _make_projection_checkpoint(
    path, schema_type, dtype, normalization, hidden_size, **fields
):
    config = {
        "format_version": 1,
        **fields,
        "base_model": {"id": None, "revision": None},
        "weights": "model.safetensors",
        "tap_ids": ["layer.1.input"],
        "outputs": [{"name": name, "score_type": "logit"} for name in ("a", "b")],
        "hidden_size": hidden_size,
        "compute_dtype": dtype,
        "normalization": {
            "type": "rms_norm",
            "epsilon": 1e-6,
            "input_dtype": "bfloat16",
            "output_dtype": dtype,
        }
        if normalization
        else None,
    }
    schema = msgspec.convert(config, type=schema_type)
    generator = torch.Generator().manual_seed(43)
    weights = {
        name: torch.randn(shape, generator=generator) * 0.3
        for name, shape in schema.tensor_shapes().items()
    }
    save_file(weights, path / config["weights"])
    (path / "config.json").write_text(json.dumps(config))
    return config, weights


def make_linear_checkpoint(path, normalization="none", widths=(5,), bias=True):
    taps = ("layer.1.input", "model.final_residual")[: len(widths)]
    config = {
        "format_version": 1,
        "architecture": "linear",
        "base_model": {"id": None, "revision": None},
        "weights": "model.safetensors",
        "tap_ids": list(reversed(taps)),
        "outputs": [{"name": name, "score_type": "logit"} for name in ("a", "b")],
        "normalization": {"type": normalization},
    }
    if normalization == "rms_norm":
        config["normalization"].update(
            epsilon=1e-6, input_dtype="bfloat16", output_dtype="float16"
        )
    weights = {"bias": torch.tensor([0.25, -0.5])} if bias else {}
    for layer, width in zip((1, 4), widths):
        weights[f"layers.{layer}.weight"] = torch.sin(
            torch.arange(2 * width).reshape(2, width) + layer
        )
        for key in {
            "none": (),
            "per_tap_standardization": ("mean", "scale"),
            "rms_norm": ("gain",),
        }[normalization]:
            weights[f"layers.{layer}.{key}"] = torch.linspace(0.6, 1.4, width)
    save_file(weights, path / config["weights"])
    (path / "config.json").write_text(json.dumps(config))
    return config, weights


class TestPortableFeatures(unittest.TestCase):
    def test_linear_exports_native_scores_with_original_checkpoint(self):
        for normalization, widths in product(
            ("none", "per_tap_standardization", "rms_norm"), ((5,), (5, 6))
        ):
            with (
                self.subTest(normalization=normalization, widths=widths),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory)
                config, weights = make_linear_checkpoint(
                    path, normalization, widths, bias=len(widths) == 2
                )
                projector = FeatureProjector(path)
                native = LinearMonitor("linear", path)
                taps = {
                    tap: TapSpec(
                        tap, layer, "input", "residual", (width,), torch.float32
                    )
                    for tap, layer, width in zip(
                        ("layer.1.input", "model.final_residual"), (1, 4), widths
                    )
                }
                native.allocate(MonitorAllocation(1025, torch.device("cpu"), taps))
                projector.prepare(
                    1025,
                    {tap: spec.layer_id for tap, spec in taps.items()},
                )
                for rows in (0, 1, 1025, 2):
                    actual = torch.empty(rows, 2)
                    expected = (
                        weights.get("bias", torch.zeros(2)).expand(rows, -1).clone()
                    )
                    for tap, spec in taps.items():
                        width, layer = spec.token_shape[0], spec.layer_id
                        hidden = torch.sin(
                            torch.arange(rows * width).reshape(rows, width) / 7
                        )
                        original = hidden.clone()
                        native.on_tap(tap, hidden)
                        projector.on_tap(tap, hidden, actual)
                        torch.testing.assert_close(hidden, original, rtol=0, atol=0)
                        if normalization == "per_tap_standardization":
                            hidden = (
                                hidden - weights[f"layers.{layer}.mean"]
                            ) * weights[f"layers.{layer}.scale"]
                        elif normalization == "rms_norm":
                            hidden = (
                                F.rms_norm(
                                    hidden.bfloat16().float(),
                                    (width,),
                                    weights[f"layers.{layer}.gain"],
                                    1e-6,
                                )
                                .bfloat16()
                                .half()
                                .float()
                            )
                        expected += hidden @ weights[f"layers.{layer}.weight"].T
                    projector.finish(actual)
                    step = MonitorStep(
                        torch.ones(rows, dtype=torch.bool),
                        torch.empty_like(actual),
                        torch.zeros(rows, dtype=torch.bool),
                    )
                    native.run(step)
                    torch.testing.assert_close(actual, step.out, rtol=0, atol=0)
                    torch.testing.assert_close(actual, expected)
                with self.assertRaises((ValueError, RuntimeError)):
                    projector.on_tap("layer.1.input", torch.zeros(1, 4), actual)
                config["hidden_size"] = 7
                (path / "config.json").write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "hidden size"):
                    load_checkpoint(path)

    def test_mlp_exports_native_scores_with_original_checkpoint(self):
        for streams, dtype in product((1, 2, 3, 5), ("float32", "float16", "bfloat16")):
            for normalization in (
                None,
                ("float32", "float16"),
                ("float16", "bfloat16"),
                ("bfloat16", "float32"),
                ("bfloat16", "bfloat16"),
            ):
                with (
                    self.subTest(
                        streams=streams, dtype=dtype, normalization=normalization
                    ),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    path = Path(directory)
                    config, weights = make_mlp_checkpoint(
                        path, dtype, normalization is not None, hidden_size=streams * 5
                    )
                    if normalization is not None:
                        config["normalization"].update(
                            input_dtype=normalization[0], output_dtype=normalization[1]
                        )
                        (path / "config.json").write_text(json.dumps(config))
                    projector = FeatureProjector(path)
                    native = MLPMonitor("mlp", path)
                    tap = TapSpec(
                        "layer.1.input",
                        1,
                        "input",
                        "residual",
                        (5,) if streams == 1 else (streams, 5),
                        torch.float32,
                    )
                    native.allocate(
                        MonitorAllocation(2051, torch.device("cpu"), {tap.tap_id: tap})
                    )
                    storage = native._scores.data_ptr()
                    for count in (0, 1, 1024, 1025, 2051):
                        hidden = torch.sin(
                            torch.arange(count * streams * 5).reshape(count, 5, streams)
                        ).transpose(1, 2)
                        flat = torch.cat(hidden.unbind(1), dim=1)
                        if streams == 1:
                            hidden = hidden[:, 0]
                        original = hidden.clone()
                        # Independent expression over artifact tensors. Neither
                        # the native adapter nor the shared MLP helper is called.
                        expected = []
                        for values in flat.split(1024):
                            if normalization is not None:
                                input_dtype, output_dtype = map(
                                    lambda name: getattr(torch, name), normalization
                                )
                                values = (
                                    F.rms_norm(
                                        values.to(input_dtype).float(),
                                        (streams * 5,),
                                        weights["input_norm.weight"],
                                        config["normalization"]["epsilon"],
                                    )
                                    .to(input_dtype)
                                    .to(output_dtype)
                                )
                            kind = getattr(torch, dtype)
                            features = F.gelu(
                                F.linear(
                                    values.to(kind),
                                    weights["feature.weight"].to(kind),
                                    weights["feature.bias"].to(kind),
                                )
                            )
                            expected.append(
                                features.float() @ weights["readout.weight"].T
                                + weights["readout.bias"]
                            )
                        expected = torch.cat(expected)
                        native._scores.fill_(float("nan"))
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            native.on_tap(tap.tap_id, hidden)
                            actual = projector.project(hidden)
                        step = MonitorStep(
                            torch.ones(count, dtype=torch.bool),
                            torch.empty(count, 2),
                            torch.zeros(count, dtype=torch.bool),
                        )
                        native.run(step)
                        self.assertEqual(projector.output_width, 2)
                        self.assertEqual(actual.dtype, torch.float32)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        torch.testing.assert_close(actual, step.out, rtol=0, atol=0)
                        torch.testing.assert_close(hidden, original, rtol=0, atol=0)
                        self.assertEqual(native._scores.data_ptr(), storage)
                        self.assertTrue(native._scores[count:].isnan().all())

    def test_mlp_checkpoint_identity_preserves_raw_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config, _ = make_mlp_checkpoint(path)
            weights_digest = hashlib.sha256(
                (path / config["weights"]).read_bytes()
            ).hexdigest()
            # The stored hash describes JSON metadata, not a schema re-encoding.
            for explicit_defaults in (False, True):
                with self.subTest(explicit_defaults=explicit_defaults):
                    if explicit_defaults:
                        config.update(weights_dtype="float32", weights_sha256=None)
                    (path / "config.json").write_text(json.dumps(config, indent=2))
                    expected_digest = hashlib.sha256(
                        json.dumps(
                            config, sort_keys=True, separators=(",", ":")
                        ).encode()
                    ).hexdigest()
                    native = MLPMonitor("mlp", path)
                    portable = load_checkpoint(path)
                    self.assertEqual(native.identity.config_digest, expected_digest)
                    self.assertEqual(portable.config_digest, expected_digest)
                    self.assertEqual(native.identity.weights_digest, weights_digest)
                    self.assertEqual(portable.weights_digest, weights_digest)
                    self.assertEqual(
                        msgspec.to_builtins(native._config),
                        msgspec.to_builtins(portable.config),
                    )
                    self.assertEqual(
                        native.identity.implementation,
                        "sglang.srt.activation_monitors.mlp.MLPMonitor",
                    )
                    self.assertEqual(native.identity.implementation_version, "1")
                    self.assertEqual(
                        portable.compatibility_id,
                        hashlib.sha256(
                            f"sidecar-probe-v1:{expected_digest}:{weights_digest}".encode()
                        ).hexdigest(),
                    )

    def test_mlp_schema_strictness(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config, _ = make_mlp_checkpoint(path)
            config["outputs"][0]["extra"] = True
            (path / "config.json").write_text(json.dumps(config))
            MLPMonitor("mlp", path)  # Native output metadata remains permissive.
            with self.assertRaisesRegex(ValueError, "unknown field"):
                load_checkpoint(path)
            config["outputs"][0].pop("extra")
            config["tap_ids"] = [""]
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "nonempty activation tap"):
                load_checkpoint(path)

    def test_checkpoint_snapshot_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _ = make_mlp_checkpoint(root)
            expected = load_checkpoint(root)
            snapshot = root / "snapshots" / "revision"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text(json.dumps(config))
            (snapshot / config["weights"]).symlink_to("../../model.safetensors")
            actual = load_checkpoint(snapshot)
            self.assertEqual(actual.compatibility_id, expected.compatibility_id)
            self.assertEqual(
                MLPMonitor("mlp", snapshot).identity.weights_digest,
                expected.weights_digest,
            )

    def test_checkpoint_projection_precision(self):
        for architecture, dtype in product(
            ("mingru", "local_attention_mingru"), ("float32", "bfloat16")
        ):
            for streams, count in product((1, 2, 3, 5), (0, 17, 1025)):
                with (
                    self.subTest(
                        architecture=architecture,
                        dtype=dtype,
                        streams=streams,
                        count=count,
                    ),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    path = Path(directory)
                    config, weights = make_checkpoint(
                        path, architecture, dtype, hidden_size=streams * 5
                    )
                    projector = FeatureProjector(path)
                    hidden = torch.sin(
                        torch.arange(count * streams * 5).reshape(count, 5, streams) / 7
                    ).transpose(1, 2)
                    flat = torch.cat(hidden.unbind(1), dim=1)
                    if streams == 1:
                        hidden = hidden[:, 0]
                    original = hidden.clone()
                    kind = getattr(torch, dtype)
                    normalized = F.rms_norm(
                        flat.to(kind).float(),
                        (streams * 5,),
                        weights["input_norm.weight"],
                        1e-6,
                    ).to(kind)
                    expected = torch.cat(
                        [
                            F.gelu(
                                F.linear(
                                    chunk,
                                    weights["feature.weight"].to(kind),
                                    weights["feature.bias"].to(kind),
                                )
                            )
                            for chunk in normalized.split(1024)
                        ]
                    )
                    with (
                        torch.autocast("cpu", dtype=torch.bfloat16),
                        patch.object(F, "rms_norm", wraps=F.rms_norm) as normalize,
                    ):
                        actual = projector.project(hidden)
                    self.assertTrue(
                        all(
                            call.args[0].shape[0] <= 1024
                            for call in normalize.call_args_list
                        )
                    )
                    self.assertEqual(actual.dtype, kind)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(hidden, original, rtol=0, atol=0)
                    with self.assertRaises(ValueError):
                        projector.project(torch.zeros(count, streams * 5 + 1))
                    self.assertEqual(
                        projector.compatibility_id,
                        load_checkpoint(path).compatibility_id,
                    )
                    config["input_dtype"] = (
                        "bfloat16" if dtype == "float32" else "float32"
                    )
                    (path / "config.json").write_text(json.dumps(config))
                    self.assertNotEqual(
                        projector.compatibility_id,
                        load_checkpoint(path).compatibility_id,
                    )

    def test_checkpoint_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config, weights = make_checkpoint(path)
            config["weights_sha256"] = "0" * 64
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_checkpoint(path)
            config["weights_sha256"] = hashlib.sha256(
                (path / config["weights"]).read_bytes()
            ).hexdigest()
            (path / "config.json").write_text(json.dumps(config))
            load_checkpoint(path)
            config.pop("weights_sha256")
            weights["memory.gate.weight"][0, 0] = float("nan")
            save_file(weights, path / config["weights"])
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint tensor"):
                load_checkpoint(path)
            config["weights"] = "../escape.safetensors"
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "inside the checkpoint"):
                load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
