"""Unit tests for the Transformers backend (torch.compile check and sequence-classification head loading)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel
from transformers import (
    MistralConfig,
    MistralForSequenceClassification,
    Qwen3Config,
    Qwen3ForSequenceClassification,
)

maybe_stub_sgl_kernel()

from sglang.srt.models import transformers as tf_mod
from sglang.srt.models.transformers import (
    TransformersEmbeddingModel,
    TransformersForSequenceClassification,
    TransformersMoEForSequenceClassification,
    TransformersMultiModalForSequenceClassification,
    TransformersMultiModalMoEForSequenceClassification,
    can_enable_torch_compile,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs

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


class TestTransformersSequenceClassification(CustomTestCase):
    """Sequence-classification models must load `score`/`classifier` weights, return unnormalized logits, and reject unsupported head params."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                is_embedding=True,
                model_impl="transformers",
            ),
            role="tokenizer",
        )
        self.parallel = SimpleNamespace(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            ),
            tp_size=1,
            tp_rank=0,
            attention_tp_size=1,
            attention_tp_rank=0,
            pp_size=1,
            pp_rank=0,
        )

    def _build_model(self, cls, cfg, *, is_last_rank=True):
        parallel = SimpleNamespace(
            **{
                **self.parallel.__dict__,
                "pp_group": SimpleNamespace(
                    is_first_rank=True,
                    is_last_rank=is_last_rank,
                    rank_in_group=0,
                    world_size=1 if is_last_rank else 2,
                ),
            }
        )
        with (
            mock.patch.object(tf_mod, "get_parallel", return_value=parallel),
            mock.patch.object(tf_mod, "get_device", return_value=torch.device("cpu")),
            mock.patch.object(
                tf_mod.TransformersBase, "recursive_replace", lambda self: None
            ),
            mock.patch.object(tf_mod.MoEMixin, "recursive_replace", lambda self: None),
            mock.patch.object(
                tf_mod.TransformersBase, "_create_attention_instances", lambda self: {}
            ),
            mock.patch.object(
                tf_mod.TransformersBase,
                "replace_vocab_embed_class",
                lambda self, m: None,
            ),
        ):
            return cls(cfg).eval()

    def _mistral_config(self, num_labels=2):
        return MistralConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            vocab_size=128,
            num_labels=num_labels,
            pad_token_id=0,
        )

    def _qwen3_config(self, num_labels=1):
        return Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            vocab_size=128,
            num_labels=num_labels,
            pad_token_id=0,
        )

    def _forward_batch(self, seq_len, *, return_pooled_hidden_states=False):
        return SimpleNamespace(
            extend_seq_lens=torch.tensor([seq_len], dtype=torch.long),
            extend_seq_lens_cpu=[seq_len],
            multi_item_delimiter_indices=None,
            token_indices_to_pool=None,
            dimensions=None,
            return_pooled_hidden_states=return_pooled_hidden_states,
            is_prefill_only=True,
        )

    def test_matches_hf_sequence_classification_logits(self):
        for cfg, hf_cls in (
            (self._mistral_config(num_labels=2), MistralForSequenceClassification),
            (self._qwen3_config(num_labels=1), Qwen3ForSequenceClassification),
        ):
            with self.subTest(model=hf_cls.__name__):
                torch.manual_seed(0)
                hf_model = hf_cls(cfg).eval()
                input_ids = torch.tensor([1, 5, 9, 2])
                with torch.no_grad():
                    hf_logits = hf_model(input_ids=input_ids.unsqueeze(0)).logits

                sgl_model = self._build_model(
                    TransformersForSequenceClassification, cfg
                )
                loaded = sgl_model.load_weights(hf_model.state_dict().items())
                self.assertIn("classifier.weight", loaded)
                torch.testing.assert_close(
                    sgl_model.classifier.weight, hf_model.score.weight
                )
                self.assertFalse(sgl_model.pooler.normalize)

                sgl_model.model.config._attn_implementation = "eager"
                with torch.no_grad():
                    hidden = sgl_model.model(
                        input_ids=input_ids.unsqueeze(0)
                    ).last_hidden_state[0]
                fb = self._forward_batch(
                    len(input_ids), return_pooled_hidden_states=True
                )
                with mock.patch.object(
                    sgl_model, "_forward_hidden_states", return_value=hidden
                ):
                    out = sgl_model(
                        input_ids, torch.arange(len(input_ids)), fb, get_embedding=True
                    )
                torch.testing.assert_close(
                    out.embeddings, hf_logits, atol=1e-5, rtol=1e-5
                )
                torch.testing.assert_close(
                    out.pooled_hidden_states, hidden[-1:], atol=1e-5, rtol=1e-5
                )

    def test_rejects_unsupported_head_parameters(self):
        cfg = self._mistral_config(num_labels=2)
        sgl_model = self._build_model(TransformersForSequenceClassification, cfg)
        for bad_key, shape in (
            ("score.bias", (2,)),
            ("classifier.bias", (2,)),
            ("classifier.dense.weight", (32, 32)),
        ):
            with (
                self.subTest(bad_key=bad_key),
                self.assertRaises(ValueError),
            ):
                sgl_model.load_weights([(bad_key, torch.zeros(shape))])

    def test_non_last_pp_rank_skips_head_weights_but_rejects_unknown_prefix(self):
        cfg = self._mistral_config(num_labels=2)
        sgl_model = self._build_model(
            TransformersForSequenceClassification, cfg, is_last_rank=False
        )
        self.assertIsNone(sgl_model.classifier)
        loaded = sgl_model.load_weights(
            [
                ("score.weight", torch.zeros(2, 32)),
                ("classifier.weight", torch.zeros(2, 32)),
            ]
        )
        self.assertEqual(loaded, set())
        with self.assertRaises(ValueError):
            sgl_model.load_weights([("unexpected.weight", torch.zeros(2, 32))])

    def test_all_sequence_classification_subclasses_build_classifier_head(self):
        cfg = self._mistral_config(num_labels=2)
        for cls in (
            TransformersForSequenceClassification,
            TransformersMoEForSequenceClassification,
            TransformersMultiModalForSequenceClassification,
            TransformersMultiModalMoEForSequenceClassification,
        ):
            with self.subTest(cls=cls.__name__):
                model = self._build_model(cls, cfg)
                self.assertIsNotNone(model.classifier)
                self.assertEqual(tuple(model.classifier.weight.shape), (2, 32))
                self.assertIsNone(model.classifier.bias)
                self.assertFalse(model.pooler.normalize)

    def test_embedding_model_still_ignores_classifier_and_score_prefixes(self):
        cfg = self._mistral_config(num_labels=2)
        embed_model = self._build_model(TransformersEmbeddingModel, cfg)
        loaded = embed_model.load_weights(
            [
                ("score.weight", torch.zeros(2, 32)),
                ("classifier.weight", torch.zeros(2, 32)),
            ]
        )
        self.assertEqual(loaded, set())


if __name__ == "__main__":
    unittest.main()
