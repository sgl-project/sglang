"""Qwen2 checkpoint loading for direct, split, and pre-fused parameters."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.load_config import LoadConfig  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.model_loader.loader import (  # noqa: E402
    DefaultModelLoader,
    PreshardedModelLoader,
    RunaiModelStreamerLoader,
)
from sglang.srt.models.qwen2 import (  # noqa: E402
    Qwen2Attention,
    Qwen2ForCausalLM,
    Qwen2MLP,
)
from sglang.srt.models.qwen2_eagle import Qwen2ForCausalLMEagle  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _load(params: dict[str, torch.nn.Parameter], name: str) -> None:
    model = Qwen2ForCausalLM.__new__(Qwen2ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace()
    model.config = SimpleNamespace(tie_word_embeddings=False)
    with patch.object(
        Qwen2ForCausalLM, "named_parameters", return_value=params.items()
    ):
        model._legacy_load_weights([(name, torch.ones(4, 2))])


class TestQwen2LegacyWeightLoader(CustomTestCase):
    def test_prefused_gate_up_checkpoint_is_not_renamed(self):
        # "up_proj" is a substring of "gate_up_proj"; the stacked mapping must
        # not rewrite the name used by the unstacked fallback.
        name = "model.layers.0.mlp.gate_up_proj.weight"
        param = torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False)
        param.weight_loader = Mock()
        _load({name: param}, name)
        param.weight_loader.assert_called_once()
        self.assertEqual(len(param.weight_loader.call_args.args), 2)

    def test_split_checkpoint_still_loads_into_stacked_param(self):
        param = torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False)
        param.weight_loader = Mock()
        _load(
            {"model.layers.0.mlp.gate_up_proj.weight": param},
            "model.layers.0.mlp.up_proj.weight",
        )
        param.weight_loader.assert_called_once()
        self.assertEqual(param.weight_loader.call_args.args[2], 1)


def _empty_module(cls):
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


class TestQwen2Checkpoint(CustomTestCase):
    def setUp(self):
        self.model = _empty_module(Qwen2ForCausalLM)
        self.model.quant_config = None
        self.model.config = SimpleNamespace(tie_word_embeddings=False)
        layer = torch.nn.Module()
        self.model.model = torch.nn.Module()
        self.model.model.layers = torch.nn.ModuleList([layer])
        layer.self_attn = _empty_module(Qwen2Attention)
        self.qkv = layer.self_attn.qkv_proj = torch.nn.Linear(1, 3)
        layer.self_attn.o_proj = torch.nn.Linear(1, 1, bias=False)
        layer.mlp = _empty_module(Qwen2MLP)
        layer.mlp.gate_up_proj = torch.nn.Linear(1, 2, bias=False)
        self.fused = layer.mlp.gate_up_proj.weight

        def load_shard(param, tensor, shard=None):
            if isinstance(shard, str):
                shard = "qkv".index(shard)
            target = param.data if shard is None else param.data[shard : shard + 1]
            target.copy_(tensor)

        for param in (self.fused, self.qkv.weight, self.qkv.bias):
            param.weight_loader = load_shard
        self.weights = {
            "model.layers.0.self_attn.o_proj.weight": torch.tensor([[1.0]]),
            "model.layers.0.mlp.gate_proj.weight": torch.tensor([[2.0]]),
            "model.layers.0.mlp.up_proj.weight": torch.tensor([[3.0]]),
        }
        for value, shard in enumerate("qkv", start=1):
            prefix = f"model.layers.0.self_attn.{shard}_proj"
            self.weights[f"{prefix}.weight"] = torch.tensor([[float(value)]])
            self.weights[f"{prefix}.bias"] = torch.tensor([-float(value)])
        self.loader = DefaultModelLoader(LoadConfig())

    def load_checkpoint(self, weights, *, already_constructed=False):
        with (
            patch.object(self.loader, "model_quant_config", return_value=None),
            patch(
                "sglang.srt.model_loader.loader._initialize_model",
                return_value=self.model,
            ),
            patch.object(self.loader, "_get_all_weights", return_value=weights.items()),
        ):
            model_config = SimpleNamespace(dtype=torch.float32)
            device_config = SimpleNamespace(device="cpu", device_type="cpu")
            if already_constructed:
                return self.loader.load_weights(
                    model=self.model,
                    model_config=model_config,
                    device_config=device_config,
                )
            return self.loader.load_model(
                model_config=model_config, device_config=device_config
            )

    def test_already_constructed_model_validates_checkpoint(self):
        # SnapshotLoader constructs the model before calling load_weights.
        missing_name = "model.layers.0.self_attn.o_proj.weight"
        partial = {
            name: value for name, value in self.weights.items() if name != missing_name
        }
        with self.assertRaises(ValueError) as error:
            self.load_checkpoint(partial, already_constructed=True)
        self.assertEqual(
            str(error.exception), f"Missing checkpoint weights: {missing_name}"
        )
        self.assertIs(
            self.load_checkpoint(self.weights, already_constructed=True), self.model
        )

    def test_complete_and_missing_tensors(self):
        for v2 in (False, True):
            with self.subTest(v2=v2), envs.SGLANG_ENABLE_WEIGHT_LOADER_V2.override(v2):
                for param in (self.fused, self.qkv.weight, self.qkv.bias):
                    param.data.zero_()
                self.load_checkpoint(self.weights)
                self.assertEqual(self.qkv.weight.flatten().tolist(), [1.0, 2.0, 3.0])
                self.assertEqual(self.qkv.bias.tolist(), [-1.0, -2.0, -3.0])
                self.assertEqual(self.fused.tolist(), [[2.0], [3.0]])
                for name in self.weights:
                    with self.subTest(missing=name):
                        partial = self.weights.copy()
                        del partial[name]
                        with self.assertRaises(ValueError) as error:
                            self.load_checkpoint(partial)
                        self.assertEqual(
                            str(error.exception), f"Missing checkpoint weights: {name}"
                        )

    def test_prefused_checkpoint(self):
        direct = "model.layers.0.self_attn.o_proj.weight"
        weights = {
            direct: self.weights[direct],
            "model.layers.0.self_attn.qkv_proj.weight": torch.tensor(
                [[6.0], [7.0], [8.0]]
            ),
            "model.layers.0.self_attn.qkv_proj.bias": torch.tensor([-6.0, -7.0, -8.0]),
            "model.layers.0.mlp.gate_up_proj.weight": torch.tensor([[4.0], [5.0]]),
        }
        for v2 in (False, True):
            with self.subTest(v2=v2), envs.SGLANG_ENABLE_WEIGHT_LOADER_V2.override(v2):
                for param in (self.fused, self.qkv.weight, self.qkv.bias):
                    param.data.zero_()
                self.load_checkpoint(weights)
                self.assertEqual(self.qkv.weight.flatten().tolist(), [6.0, 7.0, 8.0])
                self.assertEqual(self.qkv.bias.tolist(), [-6.0, -7.0, -8.0])
                self.assertEqual(self.fused.tolist(), [[4.0], [5.0]])

    def test_eagle_loads_its_own_checkpoint_layout(self):
        draft = _empty_module(Qwen2ForCausalLMEagle)
        draft.model, draft.config = self.model.model, self.model.config
        draft.quant_config = None
        self.model = draft
        self.load_checkpoint({"layers.0.mlp.up_proj.weight": torch.tensor([[7.0]])})
        self.assertEqual(self.fused[1].item(), 7.0)

    def test_presharded_validates_before_publishing(self):
        self.loader = PreshardedModelLoader(LoadConfig())
        partial = self.weights.copy()
        del partial["model.layers.0.self_attn.v_proj.bias"]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(self.loader, "_collect_shard_config", return_value={}),
            patch.object(self.loader, "_presharded_dir", return_value=directory),
        ):
            with self.assertRaisesRegex(
                ValueError,
                r"Missing checkpoint weights: model\.layers\.0\.self_attn\.v_proj\.bias",
            ):
                self.load_checkpoint(partial)
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.load_checkpoint(self.weights)
            self.assertTrue((Path(directory) / self.loader.READY_FILENAME).is_file())
            self.assertTrue((Path(directory) / self.loader.CHECKSUM_FILENAME).is_file())

    def test_runai_streamer_validates_complete_checkpoint(self):
        self.loader = RunaiModelStreamerLoader(LoadConfig())
        partial = self.weights.copy()
        del partial["model.layers.0.mlp.up_proj.weight"]
        with self.assertRaisesRegex(
            ValueError,
            r"Missing checkpoint weights: model\.layers\.0\.mlp\.up_proj\.weight",
        ):
            self.load_checkpoint(partial)
        self.load_checkpoint(self.weights)
        self.assertEqual(self.fused.tolist(), [[2.0], [3.0]])

    def test_partial_update(self):
        name = "model.layers.0.mlp.up_proj.weight"
        self.loader.load_weights_and_postprocess(
            self.model, [(name, self.weights[name])], torch.device("cpu")
        )
        self.assertEqual(self.fused[1].item(), 3.0)

    def test_tied_head_uses_embedding_checkpoint_key(self):
        # On the last PP rank the only local copy can be the output head.
        self.model.config.tie_word_embeddings = True
        with patch.object(
            self.model,
            "named_parameters",
            return_value=[("lm_head.weight", self.fused)],
        ):
            embedding = ("model.embed_tokens.weight", self.fused)
            self.assertEqual(
                list(self.model.validate_checkpoint_weights([embedding])), [embedding]
            )
            with self.assertRaisesRegex(ValueError, r"model\.embed_tokens\.weight"):
                list(self.model.validate_checkpoint_weights([]))


if __name__ == "__main__":
    unittest.main()
