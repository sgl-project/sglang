import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import sglang.srt.models.qwen3_moe as qwen3_moe
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GATE = "model.layers.0.mlp.gate."
PACKED = (GATE + "qweight", torch.ones(1, 2, dtype=torch.int32))
DENSE = (GATE + "weight", torch.arange(8, dtype=torch.float32).view(2, 4))
CPU = torch.device("cpu")


def make_model(start=0, end=1):
    # Keep the actual model loader and parameter names, without initializing TP.
    body = nn.Module()
    body.start_layer, body.end_layer = start, end
    body.layers = nn.ModuleDict()
    for i in range(start, end):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.gate = ReplicatedLinear(4, 2, bias=False)
        body.layers[str(i)] = layer
    parallel = SimpleNamespace(
        pp_group=None, enable_dp_lm_head=False, attn_cp_size=1, moe_dp_size=1
    )
    with (
        patch.object(qwen3_moe, "get_parallel", return_value=parallel),
        patch.object(qwen3_moe.Qwen3MoeForCausalLM, "model_cls", return_value=body),
        patch.object(qwen3_moe, "ParallelLMHead", return_value=nn.Identity()),
        patch.object(qwen3_moe, "LogitsProcessor", return_value=nn.Identity()),
    ):
        return qwen3_moe.Qwen3MoeForCausalLM(
            SimpleNamespace(num_experts=2, hidden_size=4, vocab_size=8)
        )


class TestQwen3MoeRouterCheckpoint(CustomTestCase):
    def setUp(self):
        self.model = make_model()
        self.gate = self.model.model.layers["0"].mlp.gate

    def load(self, *weights):
        DefaultModelLoader.load_weights_only(self.model, iter(weights), CPU)

    def test_missing_dense_router_fails_before_postprocessing(self):
        with (
            patch.object(DefaultModelLoader, "postprocess_weights") as postprocess,
            self.assertRaisesRegex(
                ValueError, r"layers\.0\.mlp\.gate\.weight.*gate\.qweight"
            ),
        ):
            DefaultModelLoader.load_weights_and_postprocess(
                self.model, iter([PACKED]), CPU
            )
        postprocess.assert_not_called()

    def test_dense_router_in_either_order(self):
        for weights in ([DENSE], [PACKED, DENSE], [DENSE, PACKED]):
            with self.subTest(keys=[key for key, _ in weights]):
                nn.init.zeros_(self.gate.weight)
                self.load(*weights)
                torch.testing.assert_close(self.gate.weight, DENSE[1])

    def test_other_layer_does_not_satisfy_missing_router(self):
        self.model = make_model(end=2)
        with self.assertRaisesRegex(ValueError, r"layers\.1\.mlp\.gate\.weight"):
            self.load(DENSE, ("model.layers.1.mlp.gate.qweight", PACKED[1]))

    def test_nonlocal_and_expert_keys_are_ignored(self):
        self.load(
            ("model.layers.1.mlp.gate.qweight", PACKED[1]),
            ("model.layers.0.mlp.experts.1.gate_proj.qweight", PACKED[1]),
            ("mtp.layers.0.mlp.gate.qweight", PACKED[1]),
        )

    def test_quantized_router_loads_packed_weights(self):
        del self.gate.weight
        self.gate.qweight = nn.Parameter(
            torch.zeros_like(PACKED[1]), requires_grad=False
        )
        self.load(PACKED)
        torch.testing.assert_close(self.gate.qweight, PACKED[1])

    def test_partial_updates_skip_validation(self):
        self.load(DENSE)
        DefaultModelLoader.load_weights_only(
            self.model, iter([PACKED]), CPU, validate_complete=False
        )
        self.model.load_weights(iter([PACKED]))
        torch.testing.assert_close(self.gate.weight, DENSE[1])

    def test_full_reloads_are_independent(self):
        self.load(DENSE)
        with self.assertRaisesRegex(ValueError, "gate.qweight"):
            self.load(PACKED)
        self.load(DENSE)


if __name__ == "__main__":
    unittest.main()
