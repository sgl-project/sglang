import unittest
from types import SimpleNamespace

from transformers import GlmConfig

from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.models.transformers import TransformersForCausalLM
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTransformersTPStyle(CustomTestCase):
    def test_glm_mlp_gather_and_split_at_tp1(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")

        config = GlmConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        with parallel_scope(pp_group=SimpleNamespace(world_size=1, is_last_rank=True)):
            model = TransformersForCausalLM(config)

        mlp = model.model.layers[0].mlp
        self.assertIsInstance(mlp.gate_up_proj, ColumnParallelLinear)
        self.assertTrue(mlp.gate_up_proj.gather_output)
        self.assertIsInstance(mlp.down_proj, RowParallelLinear)
        self.assertFalse(mlp.down_proj.input_is_parallel)


if __name__ == "__main__":
    unittest.main()
