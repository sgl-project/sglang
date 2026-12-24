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
    def setUp(self):
        super().setUp()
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
        model.config = SimpleNamespace(split_ngram_parts=3, tie_word_embeddings=False)
        model.pp_group = SimpleNamespace(is_last_rank=True)
        model.num_fused_shared_experts = 0
        model.model = nn.Module()
        model.model.end_layer = 1
        model.model.norm = nn.LayerNorm(64)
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
        self.model = model
        self.emb = emb
        self.shards = shards
        self.values = values
        self.scales = scales
        self.checkpoint = checkpoint

    def test_int8_scales_first_with_tp_boundary_inside_shard(self):
        self.model.load_weights(self.checkpoint)

        # Reference the global rows directly, independent of the loader's offsets.
        expected = self.values[6:].float() * self.scales[6:].repeat_interleave(
            32, dim=1
        )
        torch.testing.assert_close(self.emb.weight, expected.bfloat16(), rtol=0, atol=0)

    def test_engram_storage_bounds_override_tp_vocab_range(self):
        # Storage spans parts of shards 0 and 2, while TP owns [6, 12).
        self.emb.storage_row_start = 3
        self.emb.storage_row_end = 9
        self.model.load_weights(self.checkpoint)

        expected = self.values[3:9].float() * self.scales[3:9].repeat_interleave(
            32, dim=1
        )
        torch.testing.assert_close(self.emb.weight, expected.bfloat16(), rtol=0, atol=0)

    def test_initial_load_requires_all_shards_until_success(self):
        # Even shard 0, which has no local rows, must be present initially.
        incomplete = [
            (name, tensor)
            for name, tensor in self.checkpoint
            if not name.startswith(self.shards[0] + ".")
        ]
        with self.assertRaisesRegex(
            RuntimeError, "missing weights=1, missing scales=1"
        ):
            self.model.load_weights(incomplete)

        # A failed load must not enable partial updates.
        update = [("model.norm.weight", torch.full((64,), 2.0))]
        with self.assertRaisesRegex(
            RuntimeError, "missing weights=3, missing scales=3"
        ):
            self.model.load_weights(update)

        self.model.load_weights(self.checkpoint)
        self.model.load_weights(update)

    def test_unrelated_update_preserves_ple(self):
        self.model.load_weights(self.checkpoint)
        original = self.emb.weight.detach().clone()
        norm_weight = torch.full((64,), 2.0)
        self.model.load_weights([("model.norm.weight", norm_weight)])

        torch.testing.assert_close(self.model.model.norm.weight, norm_weight)
        torch.testing.assert_close(self.emb.weight, original, rtol=0, atol=0)

    def test_partial_update_only_changes_local_rows_of_touched_shard(self):
        self.model.load_weights(self.checkpoint)
        # Track the global reference across successive single-shard updates.
        values = self.values.clone()
        scales = self.scales.clone()
        for i, shard in enumerate(self.shards):
            with self.subTest(shard=i):
                rows = slice(4 * i, 4 * i + 4)
                values[rows].neg_()
                scales[rows].mul_(2)
                update = [
                    (f"{shard}.scale", scales[rows]),
                    (f"{shard}.weight", values[rows]),
                ]
                if i == 1:  # Cache only the local suffix of a weight-first shard.
                    update.reverse()
                self.model.load_weights(update)

                expected = values[6:].float() * scales[6:].repeat_interleave(32, dim=1)
                torch.testing.assert_close(
                    self.emb.weight, expected.bfloat16(), rtol=0, atol=0
                )

    def test_partial_update_requires_scale(self):
        self.model.load_weights(self.checkpoint)
        original = self.emb.weight.detach().clone()
        with self.assertRaisesRegex(
            RuntimeError, "missing weights=0, missing scales=1"
        ):
            self.model.load_weights([(f"{self.shards[1]}.weight", -self.values[4:8])])
        torch.testing.assert_close(self.emb.weight, original, rtol=0, atol=0)

    def test_partial_update_requires_weight(self):
        self.model.load_weights(self.checkpoint)
        original = self.emb.weight.detach().clone()
        with self.assertRaisesRegex(
            RuntimeError, "missing weights=1, missing scales=0"
        ):
            self.model.load_weights([(f"{self.shards[1]}.scale", self.scales[4:8])])
        torch.testing.assert_close(self.emb.weight, original, rtol=0, atol=0)

    def test_partial_update_rejects_mismatched_shards(self):
        self.model.load_weights(self.checkpoint)
        original = self.emb.weight.detach().clone()
        with self.assertRaisesRegex(
            RuntimeError, "missing weights=1, missing scales=1"
        ):
            self.model.load_weights(
                [
                    (f"{self.shards[1]}.scale", self.scales[4:8]),
                    (f"{self.shards[2]}.weight", self.values[8:]),
                ]
            )
        torch.testing.assert_close(self.emb.weight, original, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
