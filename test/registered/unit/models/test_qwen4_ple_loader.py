import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpNGramEmbedding,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestQwen4PLELoader(CustomTestCase):
    def test_int8_scales_first_with_tp_boundary_inside_shard(self):
        # TP rank 1 owns [6, 12): shard 1 rows [2, 4) and all of shard 2.
        emb = nn.Embedding(6, 64, dtype=torch.bfloat16)
        emb.org_vocab_size = 12
        emb.shard_indices = SimpleNamespace(
            org_vocab_start_index=6, org_vocab_end_index=12
        )
        ple = Qwen4ExpNGramEmbedding.__new__(Qwen4ExpNGramEmbedding)
        nn.Module.__init__(ple)
        ple.ngram_embedding = emb

        # Build only the module path that load_weights discovers via named_modules.
        model = Qwen4ExpForConditionalGeneration.__new__(
            Qwen4ExpForConditionalGeneration
        )
        nn.Module.__init__(model)
        model.config = SimpleNamespace(split_ngram_parts=3)
        model.num_fused_shared_experts = 0
        model.model = nn.Module()
        model.model.end_layer = 1
        model.model.layers = nn.ModuleList([nn.Module()])
        model.model.layers[0].ple = nn.Module()
        model.model.layers[0].ple.ple_embedding = ple

        prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
        shards = [f"{prefix}.shard_{i}" for i in range(3)]
        model.quant_config = SimpleNamespace(
            quant_description={f"{key}.quant_type": "INT8_SYM" for key in shards}
        )
        # Distinct rows and scales for both 32-column groups expose offset errors.
        values = (torch.arange(12 * 64).reshape(12, 64) % 127 - 63).to(torch.int8)
        scales = torch.arange(1, 25, dtype=torch.float32).reshape(12, 2) / 100
        checkpoint = [
            (f"{key}.scale", scale) for key, scale in zip(shards, scales.split(4))
        ]
        checkpoint.extend(
            (f"{key}.weight", weight) for key, weight in zip(shards, values.split(4))
        )
        model.load_weights(checkpoint)

        # Reference the global rows directly, independent of the loader's offsets.
        expected = values[6:].float() * scales[6:].repeat_interleave(32, dim=1)
        torch.testing.assert_close(emb.weight, expected.bfloat16(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
