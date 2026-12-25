"""Unit tests for the Transformers backend's torch.compile check, no model loading."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import BertConfig, GraniteConfig  # noqa: E402

from sglang.srt.layers.pooler import PoolingType, pool_hidden_states  # noqa: E402
from sglang.srt.models.transformers import (  # noqa: E402
    CausalMixin,
    EmbeddingMixin,
    _resolve_causal_logit_scale,
    _resolve_embedding_pooling_type,
    can_enable_torch_compile,
)
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402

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


class _MinimalTransformersBase(nn.Module):
    def __init__(self, config, text_config=None, prefix: str = ""):
        super().__init__()
        self.config = config
        self.text_config = text_config if text_config is not None else config
        self.vocab_size = self.text_config.vocab_size
        self.quant_config = None
        self.skip_prefixes = []
        self.ignore_unexpected_prefixes = []
        self.pp_group = SimpleNamespace(is_last_rank=True)
        embed = nn.Embedding(self.vocab_size, self.text_config.hidden_size)
        self.model = SimpleNamespace(get_input_embeddings=lambda: embed)


class _TestCausalModel(CausalMixin, _MinimalTransformersBase):
    pass


class _TestEmbeddingModel(EmbeddingMixin, _MinimalTransformersBase):
    pass


class TestTransformersMixins(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
            )
        )

    def test_causal_mixin_respects_granite_logits_scaling(self):
        granite_cfg = GraniteConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            logits_scaling=8.0,
            tie_word_embeddings=False,
        )
        model = _TestCausalModel(granite_cfg)
        self.assertAlmostEqual(model.logits_processor.logit_scale, 0.125)

        # Explicit multiplicative logit_scale still takes precedence when present.
        explicit_cfg = SimpleNamespace(
            vocab_size=32,
            hidden_size=16,
            logit_scale=0.25,
            logits_scaling=8.0,
            tie_word_embeddings=False,
        )
        self.assertAlmostEqual(_resolve_causal_logit_scale(explicit_cfg), 0.25)
        self.assertAlmostEqual(
            _resolve_causal_logit_scale(SimpleNamespace(vocab_size=32, hidden_size=16)),
            1.0,
        )

    def test_embedding_mixin_supports_mean_cls_and_last_pooling(self):
        for name, expected in (
            ("MEAN", PoolingType.MEAN),
            ("mean", PoolingType.MEAN),
            ("CLS", PoolingType.CLS),
            ("LAST", PoolingType.LAST),
        ):
            cfg = BertConfig(
                vocab_size=32,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
            )
            cfg.pooling_type = name
            cfg.normalize = True
            model = _TestEmbeddingModel(cfg)
            self.assertEqual(model.pooler.pooling_type, expected)

        self.assertEqual(
            _resolve_embedding_pooling_type(SimpleNamespace(pooling_type="unknown")),
            PoolingType.LAST,
        )

        # Verify packed two-request MEAN pooling differs from LAST and matches per-sequence mean.
        mean_cfg = BertConfig(
            vocab_size=32,
            hidden_size=4,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=8,
        )
        mean_cfg.pooling_type = "MEAN"
        mean_model = _TestEmbeddingModel(mean_cfg)

        s0 = torch.tensor(
            [[1.0, 2.0, 0.0, 4.0], [3.0, 0.0, 2.0, 0.0], [5.0, 4.0, 4.0, 2.0]]
        )
        s1 = torch.tensor([[2.0, -2.0, 6.0, 0.0], [6.0, 2.0, -2.0, 8.0]])
        hidden = torch.cat([s0, s1], dim=0)
        batch = SimpleNamespace(extend_seq_lens=torch.tensor([3, 2], dtype=torch.int64))

        pooled = pool_hidden_states(mean_model.pooler.pooling_type, hidden, batch)
        expected_mean = torch.stack([s0.mean(dim=0), s1.mean(dim=0)], dim=0)
        expected_last = torch.stack([s0[-1], s1[-1]], dim=0)
        torch.testing.assert_close(pooled, expected_mean)
        self.assertFalse(
            torch.allclose(
                F.normalize(pooled, dim=-1), F.normalize(expected_last, dim=-1)
            )
        )


if __name__ == "__main__":
    unittest.main()
