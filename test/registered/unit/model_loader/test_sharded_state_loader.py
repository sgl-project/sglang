"""Unit tests for ShardedStateLoader and sibling direct-copy loader shape checks."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import safetensors.torch
import torch
from safetensors.torch import save_file

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_model(param_specs: dict[str, tuple[tuple[int, ...], torch.dtype, float]]):
    """Build a lightweight nn.Module with nested dotted parameter names."""
    root = torch.nn.Module()
    for dotted_name, (shape, dtype, fill_value) in param_specs.items():
        parts = dotted_name.split(".")
        mod = root
        for part in parts[:-1]:
            if not hasattr(mod, part):
                setattr(mod, part, torch.nn.Module())
            mod = getattr(mod, part)
        tensor = torch.full(shape, fill_value, dtype=dtype)
        mod.register_parameter(
            parts[-1], torch.nn.Parameter(tensor, requires_grad=False)
        )
    return root


def _load_sharded_state(
    model: torch.nn.Module,
    shards: dict[str, dict[str, torch.Tensor]],
    *,
    pattern: str | None = None,
):
    extra_config = {"pattern": pattern} if pattern is not None else None
    with tempfile.TemporaryDirectory() as directory:
        for filename, tensors in shards.items():
            save_file(tensors, os.path.join(directory, filename))
        model_config = SimpleNamespace(
            model_path=directory,
            revision=None,
            dtype=torch.float32,
            quantization=None,
            is_lm_only=False,
        )
        loader = loader_mod.ShardedStateLoader(
            LoadConfig(
                load_format=LoadFormat.SHARDED_STATE,
                model_loader_extra_config=extra_config,
            )
        )
        with (
            get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(loader_mod, "_initialize_model", return_value=model),
        ):
            return loader.load_model(
                model_config=model_config,
                device_config=SimpleNamespace(device="cpu"),
            )


class TestShardedStateLoaderShapeValidation(CustomTestCase):
    def test_exact_matching_shapes_0d_1d_2d_3d_load_successfully(self):
        model = _make_model(
            {
                "scale": ((), torch.float32, -9.0),
                "model.layers.0.input_layernorm.weight": ((16,), torch.float32, -9.0),
                "model.layers.0.self_attn.q_proj.weight": (
                    (8, 16),
                    torch.float32,
                    -9.0,
                ),
                "model.layers.0.mlp.experts.weight": (
                    (2, 4, 8),
                    torch.float8_e4m3fn,
                    0.0,
                ),
            }
        )
        expected = {
            "scale": torch.tensor(0.25, dtype=torch.float32),
            "model.layers.0.input_layernorm.weight": torch.arange(
                16, dtype=torch.float32
            ),
            "model.layers.0.self_attn.q_proj.weight": torch.arange(
                8 * 16, dtype=torch.float32
            ).reshape(8, 16),
            "model.layers.0.mlp.experts.weight": (
                (torch.arange(2 * 4 * 8) % 15 + 1)
                .reshape(2, 4, 8)
                .to(torch.float8_e4m3fn)
            ),
        }
        loaded = _load_sharded_state(
            model, {"model-rank-0-part-0.safetensors": expected}
        )
        for key, exp in expected.items():
            torch.testing.assert_close(
                loaded.state_dict()[key].float(), exp.float(), rtol=0, atol=0
            )

    def test_save_model_and_load_model_round_trip(self):
        for max_size in (None, 128):
            with self.subTest(max_size=max_size):
                source = _make_model(
                    {
                        "scale": ((), torch.float32, 0.5),
                        "norm.weight": ((16,), torch.float32, 0.0),
                        "proj.weight": ((8, 16), torch.float32, 0.0),
                        "experts.weight": ((2, 4, 8), torch.float32, 0.0),
                    }
                )
                source.state_dict()["norm.weight"].copy_(
                    torch.arange(16, dtype=torch.float32)
                )
                source.state_dict()["proj.weight"].copy_(
                    torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
                )
                source.state_dict()["experts.weight"].copy_(
                    torch.arange(2 * 4 * 8, dtype=torch.float32).reshape(2, 4, 8)
                )

                dest = _make_model(
                    {
                        "scale": ((), torch.float32, float("nan")),
                        "norm.weight": ((16,), torch.float32, float("nan")),
                        "proj.weight": ((8, 16), torch.float32, float("nan")),
                        "experts.weight": ((2, 4, 8), torch.float32, float("nan")),
                    }
                )
                with (
                    tempfile.TemporaryDirectory() as directory,
                    get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0),
                    patch.object(
                        loader_mod, "_get_quantization_config", return_value=None
                    ),
                    patch.object(loader_mod, "_initialize_model", return_value=dest),
                ):
                    loader_mod.ShardedStateLoader.save_model(
                        source, directory, max_size=max_size
                    )
                    if max_size is not None:
                        saved_files = [
                            f
                            for f in os.listdir(directory)
                            if f.endswith(".safetensors")
                        ]
                        self.assertGreater(len(saved_files), 1)
                    model_config = SimpleNamespace(
                        model_path=directory,
                        revision=None,
                        dtype=torch.float32,
                        quantization=None,
                        is_lm_only=False,
                    )
                    loader = loader_mod.ShardedStateLoader(
                        LoadConfig(load_format=LoadFormat.SHARDED_STATE)
                    )
                    loaded = loader.load_model(
                        model_config=model_config,
                        device_config=SimpleNamespace(device="cpu"),
                    )
                for key, expected in source.state_dict().items():
                    torch.testing.assert_close(
                        loaded.state_dict()[key], expected, rtol=0, atol=0
                    )

    def test_truncated_1d_tensor_raises_value_error(self):
        # Exact repro from sgl-project/sglang#58293: half-length layernorm weight.
        key = "model.layers.0.input_layernorm.weight"
        sentinel = -7.0
        model = _make_model({key: ((16,), torch.float32, sentinel)})
        truncated = torch.ones(8, dtype=torch.float32)

        with self.assertRaisesRegex(
            ValueError,
            rf"{key.replace('.', r'\.')}.*\(8,\).*\(16,\)",
        ):
            _load_sharded_state(
                model, {"model-rank-0-part-0.safetensors": {key: truncated}}
            )

        # Target parameter must not be half-overwritten on failure.
        torch.testing.assert_close(
            model.state_dict()[key], torch.full((16,), sentinel), rtol=0, atol=0
        )

    def test_smaller_2d_tensor_wrong_tp_layout_raises_value_error(self):
        key = "model.layers.0.self_attn.q_proj.weight"
        sentinel = -3.0
        for bad_shape in ((4, 16), (8, 8), (4, 8), (0, 16), (8, 0)):
            with self.subTest(bad_shape=bad_shape):
                model = _make_model({key: ((8, 16), torch.float32, sentinel)})
                bad_tensor = torch.ones(bad_shape, dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, key.replace(".", r"\.")):
                    _load_sharded_state(
                        model, {"model-rank-0-part-0.safetensors": {key: bad_tensor}}
                    )
                torch.testing.assert_close(
                    model.state_dict()[key],
                    torch.full((8, 16), sentinel),
                    rtol=0,
                    atol=0,
                )

    def test_broadcastable_smaller_tensor_raises_value_error(self):
        # Even without narrow(), Tensor.copy_() broadcasts singleton / lower-rank
        # tensors unless exact shape equality is enforced first.
        cases = (
            ((8, 16), (1, 16)),
            ((8, 16), (8, 1)),
            ((8, 16), (1, 1)),
            ((8, 16), (16,)),
            ((8, 16), ()),
            ((16,), (1,)),
            ((16,), ()),
        )
        key = "proj.weight"
        sentinel = -5.0
        for param_shape, tensor_shape in cases:
            with self.subTest(param_shape=param_shape, tensor_shape=tensor_shape):
                model = _make_model({key: (param_shape, torch.float32, sentinel)})
                bad_tensor = torch.ones(tensor_shape, dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, key.replace(".", r"\.")):
                    _load_sharded_state(
                        model, {"model-rank-0-part-0.safetensors": {key: bad_tensor}}
                    )
                torch.testing.assert_close(
                    model.state_dict()[key],
                    torch.full(param_shape, sentinel),
                    rtol=0,
                    atol=0,
                )

    def test_oversized_and_mixed_dim_tensors_raise_value_error(self):
        key = "proj.weight"
        sentinel = -2.0
        for bad_shape in ((16, 16), (8, 32), (4, 32), (16, 8)):
            with self.subTest(bad_shape=bad_shape):
                model = _make_model({key: ((8, 16), torch.float32, sentinel)})
                bad_tensor = torch.ones(bad_shape, dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, key.replace(".", r"\.")):
                    _load_sharded_state(
                        model, {"model-rank-0-part-0.safetensors": {key: bad_tensor}}
                    )
                torch.testing.assert_close(
                    model.state_dict()[key],
                    torch.full((8, 16), sentinel),
                    rtol=0,
                    atol=0,
                )

    def test_rank_mismatch_raises_value_error(self):
        # Includes both higher-ndim (previously IndexError) and equal-numel cases.
        cases = (
            ((4, 4), (16,)),
            ((16,), (4, 4)),
            ((1,), ()),
            ((), (1,)),
            ((4, 4), (1, 4, 4)),
            ((1, 4, 4), (4, 4)),
        )
        key = "tensor.weight"
        for param_shape, tensor_shape in cases:
            with self.subTest(param_shape=param_shape, tensor_shape=tensor_shape):
                model = _make_model({key: (param_shape, torch.float32, -1.0)})
                bad_tensor = torch.ones(tensor_shape, dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, key.replace(".", r"\.")):
                    _load_sharded_state(
                        model, {"model-rank-0-part-0.safetensors": {key: bad_tensor}}
                    )

    def test_multipart_shard_with_one_truncated_tensor_raises_value_error(self):
        model = _make_model(
            {
                "layer0.weight": ((8, 8), torch.float32, -1.0),
                "layer1.weight": ((16,), torch.float32, -1.0),
            }
        )
        with self.assertRaisesRegex(
            ValueError,
            r"layer1\.weight.*model-rank-0-part-1\.safetensors",
        ):
            _load_sharded_state(
                model,
                {
                    "model-rank-0-part-0.safetensors": {
                        "layer0.weight": torch.ones(8, 8, dtype=torch.float32)
                    },
                    "model-rank-0-part-1.safetensors": {
                        "layer1.weight": torch.ones(8, dtype=torch.float32)
                    },
                },
            )
        torch.testing.assert_close(
            model.state_dict()["layer0.weight"],
            torch.full((8, 8), -1.0),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            model.state_dict()["layer1.weight"],
            torch.full((16,), -1.0),
            rtol=0,
            atol=0,
        )

    def test_reload_weights_two_shards_preserves_model_on_truncated_part1(self):
        orig0 = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        orig1 = torch.arange(16, dtype=torch.float32)
        updated0 = orig0 + 100.0
        model = _make_model(
            {
                "layer0.weight": ((8, 8), torch.float32, 0.0),
                "layer1.weight": ((16,), torch.float32, 0.0),
            }
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(loader_mod, "_initialize_model", return_value=model),
        ):
            part0 = os.path.join(directory, "model-rank-0-part-0.safetensors")
            part1 = os.path.join(directory, "model-rank-0-part-1.safetensors")
            save_file({"layer0.weight": orig0}, part0)
            save_file({"layer1.weight": orig1}, part1)
            model_config = SimpleNamespace(
                model_path=directory,
                revision=None,
                dtype=torch.float32,
                quantization=None,
                is_lm_only=False,
            )
            loader = loader_mod.ShardedStateLoader(
                LoadConfig(load_format=LoadFormat.SHARDED_STATE)
            )
            loaded = loader.load_model(
                model_config=model_config,
                device_config=SimpleNamespace(device="cpu"),
            )
            torch.testing.assert_close(
                loaded.state_dict()["layer0.weight"], orig0, rtol=0, atol=0
            )
            torch.testing.assert_close(
                loaded.state_dict()["layer1.weight"], orig1, rtol=0, atol=0
            )

            # Part 0 has a valid changed tensor; part 1 has a truncated tensor.
            save_file({"layer0.weight": updated0}, part0)
            save_file({"layer1.weight": torch.full((8,), 99.0)}, part1)

            real_safe_open = safetensors.torch.safe_open
            get_tensor_calls: list[str] = []

            class _SpySafeOpenHandle:
                def __init__(self, handle):
                    self._handle = handle

                def keys(self):
                    return self._handle.keys()

                def get_slice(self, key):
                    return self._handle.get_slice(key)

                def get_tensor(self, key):
                    get_tensor_calls.append(key)
                    return self._handle.get_tensor(key)

            @contextmanager
            def _spy_safe_open(path, *args, **kwargs):
                with real_safe_open(path, *args, **kwargs) as handle:
                    yield _SpySafeOpenHandle(handle)

            with (
                patch.object(
                    safetensors.torch, "safe_open", side_effect=_spy_safe_open
                ),
                self.assertRaisesRegex(
                    ValueError, r"layer1\.weight.*model-rank-0-part-1\.safetensors"
                ),
            ):
                loader.reload_weights(loaded, model_config)

            # Preflight must reject before reading any tensor bytes or mutating part 0.
            torch.testing.assert_close(
                loaded.state_dict()["layer0.weight"], orig0, rtol=0, atol=0
            )
            torch.testing.assert_close(
                loaded.state_dict()["layer1.weight"], orig1, rtol=0, atol=0
            )
            self.assertEqual(get_tensor_calls, [])

            # A subsequent valid two-shard reload succeeds and updates both params.
            updated1 = orig1 + 100.0
            save_file({"layer1.weight": updated1}, part1)
            loader.reload_weights(loaded, model_config)
            torch.testing.assert_close(
                loaded.state_dict()["layer0.weight"], updated0, rtol=0, atol=0
            )
            torch.testing.assert_close(
                loaded.state_dict()["layer1.weight"], updated1, rtol=0, atol=0
            )

    def test_reload_weights_two_shards_preserves_model_on_key_errors(self):
        orig0 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        orig1 = torch.arange(8, dtype=torch.float32)
        updated0 = orig0 + 50.0
        updated1 = orig1 + 50.0
        model = _make_model(
            {
                "layer0.weight": ((4, 4), torch.float32, 0.0),
                "layer1.weight": ((8,), torch.float32, 0.0),
            }
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(loader_mod, "_initialize_model", return_value=model),
        ):
            part0 = os.path.join(directory, "model-rank-0-part-0.safetensors")
            part1 = os.path.join(directory, "model-rank-0-part-1.safetensors")
            save_file({"layer0.weight": orig0}, part0)
            save_file({"layer1.weight": orig1}, part1)
            model_config = SimpleNamespace(
                model_path=directory,
                revision=None,
                dtype=torch.float32,
                quantization=None,
                is_lm_only=False,
            )
            loader = loader_mod.ShardedStateLoader(
                LoadConfig(load_format=LoadFormat.SHARDED_STATE)
            )
            loaded = loader.load_model(
                model_config=model_config,
                device_config=SimpleNamespace(device="cpu"),
            )

            # 1. Unexpected key in part 1 must not allow part 0 to overwrite layer0.
            save_file({"layer0.weight": updated0}, part0)
            save_file({"layer1.weight": updated1, "extra.weight": torch.ones(4)}, part1)
            with self.assertRaisesRegex(KeyError, "extra.weight"):
                loader.reload_weights(loaded, model_config)
            torch.testing.assert_close(
                loaded.state_dict()["layer0.weight"], orig0, rtol=0, atol=0
            )
            torch.testing.assert_close(
                loaded.state_dict()["layer1.weight"], orig1, rtol=0, atol=0
            )

            # 2. Duplicate key in part 1 must not allow part 0 to overwrite layer0.
            save_file({"layer0.weight": updated0}, part0)
            save_file(
                {"layer0.weight": updated0 + 1.0, "layer1.weight": updated1}, part1
            )
            with self.assertRaisesRegex(KeyError, "layer0.weight"):
                loader.reload_weights(loaded, model_config)
            torch.testing.assert_close(
                loaded.state_dict()["layer0.weight"], orig0, rtol=0, atol=0
            )
            torch.testing.assert_close(
                loaded.state_dict()["layer1.weight"], orig1, rtol=0, atol=0
            )

            # 3. Missing key (part 1 removed) must not allow part 0 to overwrite layer0.
            save_file({"layer0.weight": updated0}, part0)
            os.remove(part1)
            with self.assertRaisesRegex(ValueError, r"Missing keys.*layer1\.weight"):
                loader.reload_weights(loaded, model_config)
            torch.testing.assert_close(
                loaded.state_dict()["layer0.weight"], orig0, rtol=0, atol=0
            )
            torch.testing.assert_close(
                loaded.state_dict()["layer1.weight"], orig1, rtol=0, atol=0
            )

    def test_reload_weights_two_shards_padded_weights_preflight_and_success(self):
        orig_norm = torch.arange(16, dtype=torch.float32)
        updated_norm = orig_norm + 20.0
        updated_norm_2 = orig_norm + 40.0
        orig_w13_legacy = torch.arange(2 * 464 * 16, dtype=torch.float32).reshape(
            2, 464, 16
        )
        updated_w13_legacy = orig_w13_legacy + 100.0
        updated_w13_padded = torch.arange(2 * 480 * 16, dtype=torch.float32).reshape(
            2, 480, 16
        )

        def _expected_padded(legacy: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(2, 480, 16, dtype=torch.float32)
            out[:, :232] = legacy[:, :232]
            out[:, 240:472] = legacy[:, 232:]
            return out

        model = _make_model(
            {
                "norm.weight": ((16,), torch.float32, -1.0),
                "experts.w13_weight": ((2, 480, 16), torch.float32, -1.0),
            }
        )
        model._sharded_padded_weights = {
            "experts.w13_weight": (torch.Size([2, 464, 16]), 1, 2)
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0),
        ):
            part0 = os.path.join(directory, "model-rank-0-part-0.safetensors")
            part1 = os.path.join(directory, "model-rank-0-part-1.safetensors")
            model_config = SimpleNamespace(
                model_path=directory,
                revision=None,
                dtype=torch.float32,
                quantization=None,
                is_lm_only=True,
            )
            loader = loader_mod.ShardedStateLoader(
                LoadConfig(load_format=LoadFormat.SHARDED_STATE)
            )

            # Initial 2-shard load with legacy unpadded w13_weight.
            save_file({"norm.weight": orig_norm}, part0)
            save_file({"experts.w13_weight": orig_w13_legacy}, part1)
            loader.reload_weights(model, model_config)
            orig_w13_expected = _expected_padded(orig_w13_legacy)
            torch.testing.assert_close(
                model.state_dict()["norm.weight"], orig_norm, rtol=0, atol=0
            )
            torch.testing.assert_close(
                model.state_dict()["experts.w13_weight"],
                orig_w13_expected,
                rtol=0,
                atol=0,
            )

            # Bad padded_weights shape in part 1 must preserve part 0's norm.weight.
            save_file({"norm.weight": updated_norm}, part0)
            save_file(
                {"experts.w13_weight": orig_w13_legacy[:, :-2].contiguous()}, part1
            )
            with self.assertRaisesRegex(
                ValueError,
                r"Unexpected processed shard shape.*experts\.w13_weight.*model-rank-0-part-1\.safetensors",
            ):
                loader.reload_weights(model, model_config)
            torch.testing.assert_close(
                model.state_dict()["norm.weight"], orig_norm, rtol=0, atol=0
            )
            torch.testing.assert_close(
                model.state_dict()["experts.w13_weight"],
                orig_w13_expected,
                rtol=0,
                atol=0,
            )

            # Valid 2-shard reload with legacy unpadded shape + skipped vision weight succeeds.
            save_file(
                {"norm.weight": updated_norm, "vision_tower.proj": torch.ones(4)}, part0
            )
            save_file({"experts.w13_weight": updated_w13_legacy}, part1)
            loader.reload_weights(model, model_config)
            torch.testing.assert_close(
                model.state_dict()["norm.weight"], updated_norm, rtol=0, atol=0
            )
            torch.testing.assert_close(
                model.state_dict()["experts.w13_weight"],
                _expected_padded(updated_w13_legacy),
                rtol=0,
                atol=0,
            )

            # Valid 2-shard reload with already-padded shape succeeds directly.
            save_file({"norm.weight": updated_norm_2}, part0)
            save_file({"experts.w13_weight": updated_w13_padded}, part1)
            loader.reload_weights(model, model_config)
            torch.testing.assert_close(
                model.state_dict()["norm.weight"], updated_norm_2, rtol=0, atol=0
            )
            torch.testing.assert_close(
                model.state_dict()["experts.w13_weight"],
                updated_w13_padded,
                rtol=0,
                atol=0,
            )

    def test_missing_and_unexpected_keys_raise_expected_errors(self):
        model = _make_model(
            {
                "a.weight": ((4,), torch.float32, 0.0),
                "b.weight": ((4,), torch.float32, 0.0),
            }
        )
        with self.assertRaisesRegex(ValueError, "Missing keys"):
            _load_sharded_state(
                model,
                {"model-rank-0-part-0.safetensors": {"a.weight": torch.ones(4)}},
            )

        model2 = _make_model({"a.weight": ((4,), torch.float32, 0.0)})
        with self.assertRaisesRegex(KeyError, "extra.weight"):
            _load_sharded_state(
                model2,
                {
                    "model-rank-0-part-0.safetensors": {
                        "a.weight": torch.ones(4),
                        "extra.weight": torch.ones(4),
                    }
                },
            )


class TestSiblingDirectLoadersShapeValidation(CustomTestCase):
    def test_remote_kv_loader_rejects_mismatched_shapes(self):
        loader = loader_mod.RemoteModelLoader(LoadConfig(load_format=LoadFormat.REMOTE))
        model_config = SimpleNamespace(is_lm_only=False)
        key = "layer.weight"
        sentinel = -4.0

        # Valid exact shape succeeds.
        model_ok = _make_model({key: ((8, 4), torch.float32, sentinel)})
        expected = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        with patch.object(
            loader, "_get_weights_iterator_kv", return_value=iter([(key, expected)])
        ):
            loader._load_model_from_remote_kv(model_ok, model_config, None)
        torch.testing.assert_close(model_ok.state_dict()[key], expected, rtol=0, atol=0)

        # Truncated, wrong-TP, broadcastable, oversized, and rank-mismatched shapes.
        for bad_shape in ((4, 4), (8, 2), (0, 4), (1, 4), (4,), (), (16, 4), (1, 8, 4)):
            with self.subTest(bad_shape=bad_shape):
                model = _make_model({key: ((8, 4), torch.float32, sentinel)})
                bad_tensor = torch.ones(bad_shape, dtype=torch.float32)
                with (
                    patch.object(
                        loader,
                        "_get_weights_iterator_kv",
                        return_value=iter([(key, bad_tensor)]),
                    ),
                    self.assertRaisesRegex(ValueError, r"layer\.weight"),
                ):
                    loader._load_model_from_remote_kv(model, model_config, None)
                torch.testing.assert_close(
                    model.state_dict()[key],
                    torch.full((8, 4), sentinel),
                    rtol=0,
                    atol=0,
                )

    def test_presharded_apply_rejects_mismatched_shapes(self):
        loader = loader_mod.PreshardedModelLoader(
            LoadConfig(load_format=LoadFormat.PRESHARDED)
        )
        key = "layer.weight"
        sentinel = -6.0

        # Valid exact shape succeeds.
        model_ok = _make_model({key: ((8, 4), torch.float32, sentinel)})
        expected = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        loaded_keys = set()
        loader._apply_presharded_file(
            items=[{"name": key, "stored_key": "k0"}],
            cached={"k0": expected},
            model=model_ok,
            state_dict=dict(model_ok.state_dict()),
            target_device=torch.device("cpu"),
            loaded_param_keys=loaded_keys,
            verify_hashes=[],
        )
        self.assertEqual(loaded_keys, {key})
        torch.testing.assert_close(model_ok.state_dict()[key], expected, rtol=0, atol=0)

        # Truncated, wrong-TP, broadcastable, oversized, and rank-mismatched shapes.
        for bad_shape in ((4, 4), (8, 2), (0, 4), (1, 4), (4,), (), (16, 4), (1, 8, 4)):
            with self.subTest(bad_shape=bad_shape):
                model = _make_model({key: ((8, 4), torch.float32, sentinel)})
                bad_tensor = torch.ones(bad_shape, dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, r"layer\.weight"):
                    loader._apply_presharded_file(
                        items=[{"name": key, "stored_key": "k0"}],
                        cached={"k0": bad_tensor},
                        model=model,
                        state_dict=dict(model.state_dict()),
                        target_device=torch.device("cpu"),
                        loaded_param_keys=set(),
                        verify_hashes=[],
                    )
                torch.testing.assert_close(
                    model.state_dict()[key],
                    torch.full((8, 4), sentinel),
                    rtol=0,
                    atol=0,
                )

    def test_presharded_apply_preserves_earlier_items_on_shape_mismatch(self):
        loader = loader_mod.PreshardedModelLoader(
            LoadConfig(
                load_format=LoadFormat.PRESHARDED,
                model_loader_extra_config={"verify_on_load": True},
            )
        )
        model = _make_model(
            {
                "layer0.weight": ((4, 4), torch.float32, -6.0),
                "layer1.weight": ((8, 4), torch.float32, -6.0),
            }
        )
        loaded_keys = set()
        verify_hashes = []
        with self.assertRaisesRegex(ValueError, r"layer1\.weight"):
            loader._apply_presharded_file(
                items=[
                    {"name": "layer0.weight", "stored_key": "k0"},
                    {"name": "extra_scale", "stored_key": "k_extra", "is_extra": True},
                    {"name": "layer1.weight", "stored_key": "k1"},
                ],
                cached={
                    "k0": torch.ones(4, 4, dtype=torch.float32),
                    "k_extra": torch.tensor(2.0, dtype=torch.float32),
                    "k1": torch.ones(4, 4, dtype=torch.float32),
                },
                model=model,
                state_dict=dict(model.state_dict()),
                target_device=torch.device("cpu"),
                loaded_param_keys=loaded_keys,
                verify_hashes=verify_hashes,
            )
        torch.testing.assert_close(
            model.state_dict()["layer0.weight"],
            torch.full((4, 4), -6.0),
            rtol=0,
            atol=0,
        )
        self.assertFalse(hasattr(model, "extra_scale"))
        self.assertEqual(loaded_keys, set())
        self.assertEqual(verify_hashes, [])

    def test_presharded_load_preflights_headers_before_reading_tensors(self):
        loader = loader_mod.PreshardedModelLoader(
            LoadConfig(load_format=LoadFormat.PRESHARDED)
        )
        model = _make_model(
            {
                "layer0.weight": ((4, 4), torch.float32, -5.0),
                "layer1.weight": ((8, 4), torch.float32, -5.0),
            }
        )
        with tempfile.TemporaryDirectory() as presharded_dir:
            save_file(
                {"k0": torch.ones(4, 4, dtype=torch.float32)},
                os.path.join(presharded_dir, "part0.safetensors"),
            )
            save_file(
                {"k1": torch.ones(4, 4, dtype=torch.float32)},
                os.path.join(presharded_dir, "part1.safetensors"),
            )
            plan = {
                "version": loader.PLAN_VERSION,
                "rank_to_reads": {
                    "0": [
                        {
                            "name": "layer0.weight",
                            "filename": "part0.safetensors",
                            "stored_key": "k0",
                        },
                        {
                            "name": "layer1.weight",
                            "filename": "part1.safetensors",
                            "stored_key": "k1",
                        },
                    ]
                },
            }
            with open(os.path.join(presharded_dir, loader.CHECKSUM_FILENAME), "w") as f:
                json.dump(plan, f)
            model_config = SimpleNamespace(
                model_path=presharded_dir,
                revision=None,
                dtype=torch.float32,
                quantization=None,
            )
            with (
                patch.object(loader_mod, "_get_quantization_config", return_value=None),
                patch.object(loader_mod, "_initialize_model", return_value=model),
                patch.object(loader, "_world_rank_and_size", return_value=(0, 1)),
                patch.object(
                    loader,
                    "_read_presharded_file",
                    side_effect=AssertionError("must preflight headers before reading"),
                ),
                self.assertRaisesRegex(ValueError, r"layer1\.weight"),
            ):
                loader._load_from_presharded(
                    model_config=model_config,
                    device_config=SimpleNamespace(device="cpu"),
                    presharded_dir=presharded_dir,
                )
        torch.testing.assert_close(
            model.state_dict()["layer0.weight"],
            torch.full((4, 4), -5.0),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            model.state_dict()["layer1.weight"],
            torch.full((8, 4), -5.0),
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()
