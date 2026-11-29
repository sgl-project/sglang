import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import MPNetConfig
from transformers.models.mpnet.modeling_mpnet import MPNetEncoder

from sglang.srt.configs.embedding_model_spec import (
    EmbeddingExecution,
    resolve_embedding_model_spec,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMPNetEmbeddings(unittest.TestCase):
    def test_model_config_reads_pooling_graph_and_context_length(self):
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.configs.mpnet import configure_mpnet_embeddings

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = MPNetConfig(architectures=["MPNetForMaskedLM"])
            config.save_pretrained(root)
            modules = [
                {"type": "sentence_transformers.models.Transformer", "path": ""},
                {"type": "sentence_transformers.models.Pooling", "path": "pool"},
            ]
            (root / "modules.json").write_text(json.dumps(modules))
            (root / "sentence_bert_config.json").write_text('{"max_seq_length": 384}')
            (root / "pool").mkdir()
            pool = root / "pool/config.json"
            pool.write_text('{"pooling_mode_cls_token":true}')
            actual = ModelConfig(directory, is_embedding=True)
            self.assertEqual(actual.hf_config.architectures, ["MPNetModel"])
            self.assertEqual(actual.dtype, torch.float32)
            self.assertEqual(
                ModelConfig(directory, is_embedding=True, dtype="float16").dtype,
                torch.float16,
            )
            self.assertEqual(actual.context_len, 384)
            self.assertFalse(actual.embedding_model_spec.normalize)
            self.assertEqual(actual.embedding_model_spec.pooling.value, "cls")
            self.assertEqual(
                ModelConfig(directory).hf_config.architectures, ["MPNetForMaskedLM"]
            )

            pool.write_text('{"word_embedding_dimension":768}')
            configure_mpnet_embeddings(config, directory, None)
            self.assertEqual(config.mpnet_pooling_type, "MEAN")
            modules[1]["type"] = "custom.Pooling"
            (root / "modules.json").write_text(json.dumps(modules))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                configure_mpnet_embeddings(config, directory, None)

    def test_alternative_architectures_use_the_registered_encoder(self):
        from sglang.srt.configs.model_config import ModelConfig

        for architectures, expected, family in (
            (["CustomMPNetModel", "MPNetForMaskedLM"], "MPNetModel", "mpnet"),
            (["MPNetModel", "BertModel"], "MPNetModel", "mpnet"),
            (["BertModel", "MPNetModel"], "BertModel", "bert"),
        ):
            with (
                self.subTest(architectures=architectures),
                tempfile.TemporaryDirectory() as path,
            ):
                MPNetConfig(architectures=architectures).save_pretrained(path)
                config = ModelConfig(path, is_embedding=True)
                self.assertEqual(config.hf_config.architectures[0], expected)
                self.assertEqual(config.embedding_model_spec.family, family)
                self.assertEqual(
                    config.embedding_model_spec.safe_disable_radix_cache,
                    family == "mpnet",
                )
                self.assertEqual(
                    hasattr(config.hf_config, "mpnet_pooling_type"), family == "mpnet"
                )

    def test_sharded_checkpoint_keeps_the_learned_bias(self):
        from sglang.srt.model_loader.loader import ShardedStateLoader
        from sglang.srt.models.mpnet import MPNetModel
        from sglang.srt.runtime_context import reset_context
        from sglang.srt.server_args import ServerArgs
        from sglang.test.parallel_groups import publish

        with tempfile.TemporaryDirectory() as directory:
            config = MPNetConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_hidden_layers=0,
                architectures=["MPNetModel"],
            )
            self.addCleanup(reset_context)
            publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
            config.mpnet_pooling_type, config.mpnet_normalize = "MEAN", False
            model = MPNetModel(config=config)
            weight = torch.arange(64, dtype=torch.float).reshape(32, 2)
            model.load_weights([("encoder.relative_attention_bias.weight", weight)])
            ShardedStateLoader.save_model(model, directory)
            path = next(Path(directory).glob("model-rank-*.safetensors"))
            saved = load_file(path)
            self.assertIn("bias_table", saved)
            torch.testing.assert_close(saved["bias_table"], model.bias_table)

    def test_full_bidirectional_prefill(self):
        spec = resolve_embedding_model_spec(
            ["MPNetModel"], is_embedding_requested=True, is_embedding_gemma=False
        )
        self.assertEqual(spec.execution, EmbeddingExecution.ENCODER_ONLY)
        self.assertTrue(spec.safe_disable_chunked_prefill)
        self.assertTrue(spec.safe_disable_radix_cache)

    def test_relative_bias_matches_transformers_in_both_directions(self):
        from sglang.srt.models.mpnet import relative_bias_table

        weights = torch.arange(32 * 12).reshape(32, 12)
        offsets = torch.arange(-512, 513)
        expected = weights[MPNetEncoder.relative_position_bucket(offsets)]
        table = relative_bias_table(weights)
        radius = table.size(-1) // 2
        actual = table[:, offsets.clamp(-radius, radius) + radius].T
        torch.testing.assert_close(actual, expected)

    def test_packed_position_ids_reset_after_another_request(self):
        from sglang.srt.models.mpnet import packed_position_ids

        ids = torch.tensor([0, 9, 1, 2, 1, 0, 18, 2])
        positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        expected = torch.tensor([2, 3, 1, 4, 1, 2, 3, 4])
        torch.testing.assert_close(packed_position_ids(ids, positions, 1), expected)


if __name__ == "__main__":
    unittest.main()
