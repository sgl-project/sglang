import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import input_to_float8
from sglang.srt.models.gemma4_causal import Gemma4ForCausalLM
from sglang.srt.models.gemma4_mtp import Gemma4AssistantForCausalLM
from torch import nn


@unittest.skipUnless(torch.version.hip is not None, "requires ROCm")
class TestFrozenKVFP8(unittest.TestCase):
    def test_q_shard_scale_does_not_include_unloaded_kv(self):
        torch.manual_seed(44)
        q = torch.randn((256, 128), device="cuda", dtype=torch.bfloat16)
        expected_quantized, expected_scale = input_to_float8(q)
        for config in (None, Fp8Config(False), Fp8Config(True)):
            with self.subTest(config=config):
                model = Gemma4AssistantForCausalLM.__new__(Gemma4AssistantForCausalLM)
                nn.Module.__init__(model)
                model.quant_config = config
                model.use_ordered_embeddings = False
                tail = q.new_full((64, 128), 1e5)
                projection = SimpleNamespace(
                    weight=nn.Parameter(torch.cat((q, tail))),
                    quant_method=Fp8LinearMethod.__new__(Fp8LinearMethod),
                )
                attn = SimpleNamespace(q_size=q.shape[0], qkv_proj=projection)
                model.model = SimpleNamespace(
                    layers=[object(), SimpleNamespace(self_attn=attn), object()],
                    start_layer=1,
                    end_layer=2,
                )
                with patch.object(
                    Gemma4ForCausalLM, "load_weights", return_value=set()
                ):
                    model.load_weights([])
                weight = projection.weight.detach()
                self.assertTrue(torch.equal(q, weight[: q.shape[0]]))
                if config is not None and not config.is_checkpoint_fp8_serialized:
                    self.assertEqual(int(torch.count_nonzero(weight[q.shape[0] :])), 0)
                    quantized, scale = input_to_float8(weight)
                    torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)
                    torch.testing.assert_close(
                        quantized[: q.shape[0]].float(),
                        expected_quantized.float(),
                        atol=0,
                        rtol=0,
                    )
                else:
                    self.assertTrue(torch.equal(tail, weight[q.shape[0] :]))


if __name__ == "__main__":
    unittest.main()
