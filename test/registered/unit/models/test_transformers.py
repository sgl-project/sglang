"""CPU tests for the Transformers backend, with no checkpoint downloads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models import transformers as backend  # noqa: E402
from sglang.srt.models.transformers import can_enable_torch_compile  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _config(rope_parameters):
    return SimpleNamespace(rope_scaling=None, rope_parameters=rope_parameters)


class TestCanEnableTorchCompile(CustomTestCase):
    def test_dynamic_rope_layer_after_rope_free_layer_disables_compile(self):
        """A dynamic RoPE layer disables torch.compile wherever it sits among the layer types."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "dynamic"}}
        )
        self.assertFalse(can_enable_torch_compile(config))

    def test_rope_free_layer_types_keep_compile(self):
        """Layer types without RoPE (None) neither crash the check nor disable torch.compile."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "default"}}
        )
        self.assertTrue(can_enable_torch_compile(config))

    def test_flat_dynamic_rope_disables_compile(self):
        config = _config({"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0})
        self.assertFalse(can_enable_torch_compile(config))


class TestSequenceClassification(CustomTestCase):
    def _model(self, cls, *, last_rank=True, arch="Qwen3ForSequenceClassification"):
        config = Qwen3Config(
            architectures=[arch],
            vocab_size=8,
            hidden_size=4,
            intermediate_size=8,
            num_attention_heads=1,
            num_key_value_heads=1,
            num_hidden_layers=1,
            num_labels=2,
        )
        pp = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=last_rank)
        with (
            patch.object(
                backend, "get_parallel", return_value=SimpleNamespace(pp_group=pp)
            ),
            patch.object(backend, "get_device", return_value="cpu"),
            patch.object(backend.TransformersBase, "recursive_replace"),
            patch.object(backend.TransformersBase, "_create_attention_instances"),
            patch.object(backend.TransformersBase, "replace_vocab_embed_class"),
        ):
            return cls(config)

    def _forward(self, model, states):
        batch = SimpleNamespace(
            extend_seq_lens=torch.tensor([2, 1]),
            return_pooled_hidden_states=True,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=None,
            dimensions=None,
        )
        with patch.object(model, "_forward_hidden_states", return_value=states):
            return model(torch.arange(3), torch.arange(3), batch, get_embedding=True)

    def test_scores_last_token_of_each_sequence_without_normalizing(self):
        model = self._model(backend.TransformersForSequenceClassification)
        states = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        weight = torch.tensor([[1.0, -2, 3, 0], [0, 1, 2, 3]])
        for key in ("score.weight", "model.classifier.weight", "model.score.weight"):
            with self.subTest(key=key):
                model.begin_full_weight_load()
                model.load_weights([(key, weight)])
                model.validate_loaded_weights()
                output = self._forward(model, states)
                torch.testing.assert_close(output.embeddings, states[1:] @ weight.T)
                torch.testing.assert_close(output.pooled_hidden_states, states[1:])

    def test_full_reload_requires_a_fresh_head_but_partial_updates_do_not(self):
        model = self._model(backend.TransformersForSequenceClassification)
        model.begin_full_weight_load()
        model.load_weights([("classifier.weight", torch.ones(2, 4))])
        model.validate_loaded_weights()
        model.load_weights([("model.norm.weight", torch.ones(4))])
        model.validate_loaded_weights()

        model.begin_full_weight_load()
        model.load_weights([("model.norm.weight", torch.ones(4))])
        with self.assertRaisesRegex(ValueError, "classifier.weight"):
            model.validate_loaded_weights()

        model.begin_full_weight_load()
        model.load_weights([("score.weight", torch.zeros(2, 4))])
        model.validate_loaded_weights()
        with self.assertRaisesRegex(ValueError, "classifier.bias"):
            model.load_weights([("score.bias", torch.ones(2))])

    def test_non_final_stage_skips_head(self):
        model = self._model(
            backend.TransformersForSequenceClassification, last_rank=False
        )
        model.begin_full_weight_load()
        self.assertEqual(
            model.load_weights([("score.weight", torch.ones(2, 4))]), set()
        )
        model.validate_loaded_weights()

    def test_unsupported_pooling_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported sequence classification"):
            self._model(
                backend.TransformersForSequenceClassification,
                arch="BertForSequenceClassification",
            )

    def test_embedding_model_still_normalizes_and_ignores_score_weights(self):
        model = self._model(backend.TransformersEmbeddingModel, arch="Qwen3Model")
        model.load_weights([("score.weight", torch.ones(2, 4))])
        states = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        output = self._forward(model, states)
        torch.testing.assert_close(
            output.embeddings, torch.nn.functional.normalize(states[1:])
        )


if __name__ == "__main__":
    unittest.main()
