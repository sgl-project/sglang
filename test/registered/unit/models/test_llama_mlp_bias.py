"""LlamaMLP keeps the bias of checkpoints whose config sets mlp_bias (Granite Code)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaMLP as HFLlamaMLP

from sglang.srt.layers.dual_gemm import QUACK_SWIGLU, DualGemm
from sglang.srt.models.llama import LlamaForCausalLM, LlamaMLP
from sglang.srt.runtime_context import SpawnRanks, get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PREFIX = "model.layers.0.mlp."
PP_GROUP = SimpleNamespace(
    rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True
)


def _config(mlp_bias: bool) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        mlp_bias=mlp_bias,
    )


class TestLlamaMLPBias(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(
            ServerArgs(model_path="dummy", device="cpu"),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )

    def test_matches_transformers(self):
        x = torch.randn(4, 16)
        for mlp_bias in (False, True):
            for loader in ("_legacy_load_weights", "_load_weights_v2"):
                with self.subTest(mlp_bias=mlp_bias, loader=loader):
                    config = _config(mlp_bias)
                    reference = HFLlamaMLP(config)
                    for param in reference.parameters():
                        torch.nn.init.normal_(param)
                    with get_parallel().override(pp_group=PP_GROUP):
                        model = LlamaForCausalLM(config)
                    getattr(model, loader)(
                        [(PREFIX + k, v) for k, v in reference.state_dict().items()]
                    )
                    mlp = model.model.layers[0].mlp
                    mlp.act_fn._forward_method = mlp.act_fn.forward_native
                    with torch.no_grad():
                        torch.testing.assert_close(mlp(x), reference(x))

    def test_dual_gemm_is_off_with_bias(self):
        # The fused kernels take only the gate/up weight.
        with patch.object(DualGemm, "_use_quack_swiglu_gemm", return_value=True):
            for bias, mode in ((False, QUACK_SWIGLU), (True, None)):
                with self.subTest(bias=bias):
                    mlp = LlamaMLP(16, 32, "silu", bias=bias)
                    self.assertEqual(mlp.dual_gemm.mode, mode)


if __name__ == "__main__":
    unittest.main()
