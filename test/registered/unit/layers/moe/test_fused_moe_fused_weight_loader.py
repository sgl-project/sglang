"""FusedMoE loads fused (all-experts) checkpoint tensors under expert parallelism."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.fp8 import zero_pad_w13_bias
from sglang.srt.models.inkling_common import dense_mlp
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_EXPERTS = 8
_WIDTH = 16
_INTERMEDIATE = 32


def _distinct(shape, dtype):
    count = 1
    for size in shape:
        count *= size
    return (torch.arange(count).reshape(shape) % 251).to(dtype)


class TestFusedMoeFusedWeightLoader(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _build(self, ep_rank):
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
            num_experts=_EXPERTS,
            hidden_size=_WIDTH,
            intermediate_size=_INTERMEDIATE,
            layer_id=0,
            top_k=1,
            use_weight_loader_fused=True,
        )

    def test_ep_rank_keeps_only_its_own_experts(self):
        """A gpt-oss checkpoint stores every expert in one tensor; each EP rank must
        take its slice instead of failing on an expert-count mismatch."""
        for ep_rank in range(2):
            module = self._build(ep_rank)
            self.assertEqual(module.moe_ep_size, 2)
            local = _EXPERTS // 2
            first = ep_rank * local
            w13 = _distinct(
                (_EXPERTS, 2 * _INTERMEDIATE, _WIDTH), module.w13_weight.dtype
            )
            w2 = _distinct((_EXPERTS, _WIDTH, _INTERMEDIATE), module.w2_weight.dtype)
            with self.subTest(ep_rank=ep_rank):
                module.weight_loader_fused(module.w13_weight, w13, "w13.weight", "w13")
                module.weight_loader_fused(module.w2_weight, w2, "w2.weight", "w2")
                torch.testing.assert_close(
                    module.w13_weight, w13[first : first + local], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    module.w2_weight, w2[first : first + local], rtol=0, atol=0
                )

    def test_inkling_dense_helper_loads_fused_weights(self):
        """The Inkling dense MLP loads through weight_loader_fused on a helper
        object; the helper must carry every field the loader reads."""
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=2, ep_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=1),
        )
        module = dense_mlp.InklingBatchDenseMLP(2, _WIDTH, 2 * _WIDTH, 0, "shared")
        w13 = _distinct(module.w13_weight.shape, module.w13_weight.dtype)
        w2 = _distinct(module.w2_weight.shape, module.w2_weight.dtype)
        with parallel_scope(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0):
            module.weight_loader_fused(module.w13_weight, w13, "w13.weight", "w13")
            module.weight_loader_fused(module.w2_weight, w2, "w2.weight", "w2")
        torch.testing.assert_close(module.w13_weight, w13, rtol=0, atol=0)
        torch.testing.assert_close(module.w2_weight, w2, rtol=0, atol=0)

    def test_w13_bias_is_zero_padded_to_the_padded_weight_width(self):
        """AITER pads the w13 rows; the bias must match, or the triton kernel reads
        the next expert's bias for the padded rows."""
        layer = SimpleNamespace(
            w13_weight=torch.zeros(2, 8, 4),
            w13_weight_bias=torch.nn.Parameter(torch.ones(2, 6), requires_grad=False),
        )
        zero_pad_w13_bias(layer)
        bias = layer.w13_weight_bias
        self.assertEqual(tuple(bias.shape), (2, 8))
        self.assertIsInstance(bias, torch.nn.Parameter)
        self.assertTrue(bool((bias[:, :6] == 1).all()))
        self.assertTrue(bool((bias[:, 6:] == 0).all()))

    def test_unpadded_w13_bias_is_left_alone(self):
        bias = torch.nn.Parameter(torch.ones(2, 8), requires_grad=False)
        layer = SimpleNamespace(w13_weight=torch.zeros(2, 8, 4), w13_weight_bias=bias)
        zero_pad_w13_bias(layer)
        self.assertIs(layer.w13_weight_bias, bias)


if __name__ == "__main__":
    unittest.main()
