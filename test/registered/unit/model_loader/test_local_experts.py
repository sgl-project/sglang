"""Unit tests for leaving other ranks' routed experts unread at weight load."""

import json
import os
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import safetensors.torch
import torch
from torch import nn

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.model_loader import weight_utils
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    filter_extra_config_for_load_format,
)
from sglang.srt.model_loader.local_experts import (
    OtherRankExperts,
    other_rank_experts,
)
from sglang.srt.model_loader.weight_utils import (
    buffered_multi_thread_safetensors_weights_iterator,
    safetensors_weights_iterator,
)
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# This rank stores experts 0 and 1 of layer 1; experts 2 and 3 are other ranks'.
_GUESS = OtherRankExperts({1: frozenset({0, 1})})
_OTHER_RANK_EXPERT_PREFIXES = (
    "model.layers.1.mlp.experts.2.",
    "model.layers.1.mlp.experts.3.",
)


def _checkpoint() -> dict:
    torch.manual_seed(0)
    tensors = {
        "model.embed_tokens.weight": torch.randn(8, 4, dtype=torch.bfloat16),
        "model.layers.1.mlp.gate.weight": torch.randn(4, 4),
        "model.layers.1.mlp.shared_experts.up_proj.weight": torch.randn(4, 4),
    }
    for expert in range(4):
        prefix = f"model.layers.1.mlp.experts.{expert}"
        tensors[f"{prefix}.gate_proj.weight"] = torch.randn(4, 4, dtype=torch.bfloat16)
        tensors[f"{prefix}.down_proj.weight"] = torch.randn(4, 4).to(
            torch.float8_e4m3fn
        )
        tensors[f"{prefix}.down_proj.weight_scale_inv"] = torch.rand(())
    return tensors


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.uint8)


def _iterators(path: str, defer_read, disable_mmap: bool = False):
    yield (
        "single",
        safetensors_weights_iterator(
            [path], disable_mmap=disable_mmap, defer_read=defer_read
        ),
    )
    yield (
        "buffered",
        buffered_multi_thread_safetensors_weights_iterator(
            [path], max_workers=2, disable_mmap=disable_mmap, defer_read=defer_read
        ),
    )


def _is_view_of_file(tensor: torch.Tensor, path: str) -> bool:
    # safe_open gives each tensor storage of its own size; the shard reader
    # gives views into storage that maps the whole file.
    return tensor.untyped_storage().nbytes() == os.path.getsize(path)


def _write_safetensors(path: str, header: dict, data: bytes) -> None:
    header_bytes = json.dumps(header).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)) + header_bytes + data)


class _Moe(FusedMoE):
    def __init__(self, stored):
        nn.Module.__init__(self)
        self._stored = stored

    def stored_checkpoint_expert_ids(self):
        return self._stored


def _fused_moe(ep_rank: int) -> FusedMoE:
    """EP rank `ep_rank` of 2, storing 4 of 8 routed experts."""
    publish(
        ServerArgs(
            model_path="dummy",
            device="cpu",
            tp_size=2,
            ep_size=2,
            moe_runner_backend="triton",
        ),
        role="test",
        ranks=SpawnRanks(world_rank=ep_rank),
    )
    return FusedMoE(
        num_experts=8, hidden_size=16, intermediate_size=32, layer_id=0, top_k=1
    )


def _add_every_expert_param(layer: FusedMoE) -> None:
    """Like ModelOpt NVFP4's input scales: one entry per checkpoint expert on
    every rank."""
    param = nn.Parameter(torch.ones(8, 2), requires_grad=False)
    param.weight_loader = layer.weight_loader
    param._sglang_require_global_experts = True
    layer.register_parameter("w13_input_scale", param)


class _NotMoe(nn.Module):
    def stored_checkpoint_expert_ids(self):
        return None


def _model(*layer_1_stored) -> nn.Module:
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for i, stored in enumerate(layer_1_stored):
        model.layers[1].add_module(f"moe{i}", _Moe(stored))
    return model


class OtherRankExpertsTest(CustomTestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.path = os.path.join(self._dir.name, "model.safetensors")
        self.tensors = _checkpoint()
        safetensors.torch.save_file(self.tensors, self.path)

    def _assert_every_tensor_arrives(self, loaded: dict) -> None:
        self.assertCountEqual(loaded, self.tensors)
        for name, tensor in loaded.items():
            self.assertEqual(tensor.dtype, self.tensors[name].dtype)
            self.assertEqual(tensor.shape, self.tensors[name].shape)
            self.assertTrue(
                torch.equal(_as_bytes(tensor), _as_bytes(self.tensors[name])), name
            )

    def _assert_read_whole(self, loaded: dict) -> None:
        self._assert_every_tensor_arrives(loaded)
        self.assertFalse(any(_is_view_of_file(t, self.path) for t in loaded.values()))

    def test_other_rank_experts_arrive_unread_with_their_values(self):
        for kind, weights in _iterators(self.path, _GUESS):
            with self.subTest(iterator=kind):
                loaded = dict(weights)
                self._assert_every_tensor_arrives(loaded)
                for name, tensor in loaded.items():
                    self.assertEqual(
                        _is_view_of_file(tensor, self.path),
                        name.startswith(_OTHER_RANK_EXPERT_PREFIXES),
                        name,
                    )

    def test_shard_without_other_rank_experts_is_read_whole(self):
        guess = OtherRankExperts({5: frozenset({0})})
        for kind, weights in _iterators(self.path, guess):
            with self.subTest(iterator=kind):
                self._assert_read_whole(dict(weights))

    def test_tensor_without_a_view_dtype_is_read(self):
        dtypes = {
            k: v for k, v in weight_utils._SAFETENSORS_DTYPES.items() if k != "BF16"
        }
        with patch.dict(weight_utils._SAFETENSORS_DTYPES, dtypes, clear=True):
            for kind, weights in _iterators(self.path, _GUESS):
                with self.subTest(iterator=kind):
                    loaded = dict(weights)
                    self._assert_every_tensor_arrives(loaded)
                    name = "model.layers.1.mlp.experts.3.gate_proj.weight"
                    self.assertFalse(_is_view_of_file(loaded[name], self.path))

    def test_shard_that_cannot_be_mapped_is_read_whole(self):
        error = OSError(12, "Cannot allocate memory")
        with patch.object(weight_utils.mmap, "mmap", side_effect=error):
            for kind, weights in _iterators(self.path, _GUESS):
                with self.subTest(iterator=kind):
                    self._assert_read_whole(dict(weights))

    def test_without_dev_fd_the_shard_is_read_whole(self):
        exists = os.path.exists

        def no_dev_fd(path):
            return not str(path).startswith("/dev/fd/") and exists(path)

        with patch.object(weight_utils.os.path, "exists", side_effect=no_dev_fd):
            for kind, weights in _iterators(self.path, _GUESS):
                with self.subTest(iterator=kind):
                    self._assert_read_whole(dict(weights))

    def test_path_replaced_after_the_shard_is_opened_changes_no_tensor(self):
        real_safe_open = safetensors.safe_open
        replacement = os.path.join(self._dir.name, "replacement.safetensors")

        def replace_path_then_open(*args, **kwargs):
            safetensors.torch.save_file(
                {k: torch.zeros_like(v) for k, v in self.tensors.items()}, replacement
            )
            os.replace(replacement, self.path)
            return real_safe_open(*args, **kwargs)

        for kind, weights in _iterators(self.path, _GUESS):
            with self.subTest(iterator=kind):
                safetensors.torch.save_file(self.tensors, self.path)
                with patch.object(
                    weight_utils.safetensors,
                    "safe_open",
                    side_effect=replace_path_then_open,
                ):
                    loaded = dict(weights)
                self._assert_every_tensor_arrives(loaded)

    def test_misaligned_tensor_is_read(self):
        header = {
            "pad": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
            "model.layers.1.mlp.experts.3.w2.weight": {
                "dtype": "F32",
                "shape": [2],
                "data_offsets": [1, 9],
            },
        }
        expert = torch.tensor([1.5, -2.0])
        path = os.path.join(self._dir.name, "misaligned.safetensors")
        _write_safetensors(path, header, b"\x07" + expert.numpy().tobytes())
        for kind, weights in _iterators(path, _GUESS):
            with self.subTest(iterator=kind):
                loaded = dict(weights)
                tensor = loaded["model.layers.1.mlp.experts.3.w2.weight"]
                self.assertTrue(torch.equal(tensor, expert))
                self.assertFalse(_is_view_of_file(tensor, path))

    def test_disable_mmap_reads_every_tensor(self):
        for kind, weights in _iterators(self.path, _GUESS, disable_mmap=True):
            with self.subTest(iterator=kind):
                loaded = dict(weights)
                self._assert_every_tensor_arrives(loaded)
                self.assertFalse(
                    any(_is_view_of_file(t, self.path) for t in loaded.values())
                )

    def test_selects_only_routed_experts_this_rank_does_not_store(self):
        cases = {
            "model.layers.1.mlp.experts.2.gate_proj.weight": True,
            "language_model.model.layers.1.block_sparse_moe.experts.3.w1.weight": True,
            "model.layers.1.mlp.experts.1.gate_proj.weight": False,
            "model.layers.1.mlp.shared_experts.up_proj.weight": False,
            "model.layers.1.mlp.gate.weight": False,
            "model.layers.2.mlp.experts.2.gate_proj.weight": False,
            "model.embed_tokens.weight": False,
        }
        for name, selected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(_GUESS(name), selected)

    def test_logs_only_once_a_tensor_is_left_unread(self):
        guess = OtherRankExperts({1: frozenset({0, 1})})
        logger_name = "sglang.srt.model_loader.local_experts"
        with self.assertNoLogs(logger_name, level="INFO"):
            guess("model.layers.1.mlp.experts.gate_up_proj")
            guess("model.layers.1.mlp.experts.1.gate_proj.weight")
        with self.assertLogs(logger_name, level="INFO") as logs:
            guess("model.layers.1.mlp.experts.2.gate_proj.weight")
            guess("model.layers.1.mlp.experts.3.gate_proj.weight")
        self.assertEqual(len(logs.records), 1)

    def test_built_only_when_a_layer_leaves_experts_to_other_ranks(self):
        guess = other_rank_experts(_model(frozenset({0, 1})))
        self.assertIsNotNone(guess)
        self.assertTrue(guess("model.layers.1.mlp.experts.2.w1.weight"))
        self.assertFalse(guess("model.layers.1.mlp.experts.1.w1.weight"))
        self.assertIsNone(other_rank_experts(_model(None)))
        self.assertIsNone(other_rank_experts(_model(frozenset({0}), None)))

    def test_loader_skips_guessing_for_draft_models_and_when_disabled(self):
        model = _model(frozenset({0, 1}))
        target = SimpleNamespace(is_draft_model=False)
        draft = SimpleNamespace(is_draft_model=True)
        enabled = DefaultModelLoader(LoadConfig())
        disabled = DefaultModelLoader(
            LoadConfig(model_loader_extra_config={"load_only_local_experts": False})
        )
        self.assertIsNotNone(enabled._other_rank_experts(model, target))
        self.assertIsNone(enabled._other_rank_experts(model, draft))
        self.assertIsNone(disabled._other_rank_experts(model, target))

    def test_only_safetensors_formats_accept_the_key(self):
        config = {"load_only_local_experts": False}
        DefaultModelLoader(
            LoadConfig(
                load_format=LoadFormat.SAFETENSORS, model_loader_extra_config=config
            )
        )
        for load_format in (LoadFormat.FASTSAFETENSORS, LoadFormat.PT):
            with self.subTest(load_format=load_format):
                with self.assertRaisesRegex(ValueError, "load_only_local_experts"):
                    DefaultModelLoader(
                        LoadConfig(
                            load_format=load_format, model_loader_extra_config=config
                        )
                    )
                loader = DefaultModelLoader(LoadConfig(load_format=load_format))
                self.assertIsNone(
                    loader._other_rank_experts(
                        _model(frozenset({0, 1})), SimpleNamespace(is_draft_model=False)
                    )
                )
                # A draft runner that overrides the load format drops the key.
                self.assertEqual(
                    filter_extra_config_for_load_format(config, load_format), {}
                )

    def test_loader_builds_the_selector_once_for_every_source(self):
        loader = DefaultModelLoader(LoadConfig())
        model = _model(frozenset({0, 1}))
        model.secondary_weights = (object(), object())
        model_config = SimpleNamespace(is_draft_model=False, dtype=torch.float32)
        passed = []

        def weights(source, **kwargs):
            passed.append(kwargs["defer_read"])
            return iter(())

        loader_module = "sglang.srt.model_loader.loader"
        with (
            patch(
                f"{loader_module}.other_rank_experts", wraps=other_rank_experts
            ) as build,
            patch.object(DefaultModelLoader.Source, "init_new", return_value=object()),
            patch.object(
                DefaultModelLoader, "_get_weights_iterator", side_effect=weights
            ),
            patch.object(
                DefaultModelLoader,
                "load_weights_and_postprocess",
                side_effect=lambda model, weights, device: list(weights),
            ),
        ):
            list(loader._get_all_weights(model_config, model))
            loader.commit_model_weights(
                model=model,
                model_config=model_config,
                resolved_sources=tuple(
                    SimpleNamespace(source=object()) for _ in range(3)
                ),
                target_device=torch.device("cpu"),
                startup_prefetch_active=False,
            )
        self.assertEqual(build.call_count, 2)
        self.assertEqual(len(passed), 6)
        self.assertIsNotNone(passed[0])
        self.assertTrue(all(p is passed[0] for p in passed[:3]))
        self.assertTrue(all(p is passed[3] for p in passed[3:]))

    def test_only_moe_layers_report_their_experts(self):
        model = _model(frozenset({0, 1}))
        model.layers[1].add_module("other", _NotMoe())
        guess = other_rank_experts(model)
        self.assertTrue(guess("model.layers.1.mlp.experts.2.w1.weight"))

    def test_layer_id_keys_a_layer_whose_module_name_has_no_index(self):
        model = nn.Module()
        model.blocks = nn.ModuleList([_Moe(frozenset({0, 1}))])
        model.blocks[0].layer_id = 1
        guess = other_rank_experts(model)
        self.assertTrue(guess("model.layers.1.mlp.experts.2.w1.weight"))
        self.assertFalse(guess("model.layers.1.mlp.experts.1.w1.weight"))

        named = _model(frozenset({0, 1}))
        named.layers[1].moe0.layer_id = 7
        guess = other_rank_experts(named)
        self.assertTrue(guess("model.layers.1.mlp.experts.2.w1.weight"))
        self.assertFalse(guess("model.layers.7.mlp.experts.2.w1.weight"))


class StoredCheckpointExpertIdsTest(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_tensors_of_every_expert_do_not_hide_the_stored_experts(self):
        for ep_rank, stored in ((0, {0, 1, 2, 3}), (1, {4, 5, 6, 7})):
            with self.subTest(ep_rank=ep_rank):
                layer = _fused_moe(ep_rank)
                self.assertEqual(layer.stored_checkpoint_expert_ids(), stored)
                _add_every_expert_param(layer)
                self.assertEqual(layer.stored_checkpoint_expert_ids(), stored)

    def test_layer_whose_tensors_all_hold_every_expert_reads_every_expert(self):
        layer = _fused_moe(0)
        _add_every_expert_param(layer)
        for param in layer.parameters(recurse=False):
            param._sglang_require_global_experts = True
        self.assertIsNone(layer.stored_checkpoint_expert_ids())

    def test_layer_with_its_own_loader_reads_every_expert(self):
        layer = _fused_moe(0)
        layer.w13_weight.weight_loader = lambda *args, **kwargs: None
        self.assertIsNone(layer.stored_checkpoint_expert_ids())


if __name__ == "__main__":
    unittest.main()
