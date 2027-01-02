"""The Transformers backend must carry config.sliding_window into RadixAttention.

Hugging Face counts the current token in the window, while RadixAttention takes
the number of keys to the left, so a window of W maps to W - 1.  Configs without
layer_types (Phi-3, Mistral, ...) apply the window to every layer; configs with
layer_types apply it only to sliding_attention layers.
"""

import unittest
from types import SimpleNamespace

import torch.nn as nn
from transformers import (
    Gemma2Config,
    Llama4TextConfig,
    MistralConfig,
    Phi3Config,
    Qwen2Config,
)

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.model_window_utils import built_model
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.model_runner_components.load_model_utils import (  # noqa: E402
    resolve_sliding_layer_window_size,
    resolve_sliding_window_size,
)
from sglang.srt.models.transformers import TransformersForCausalLM  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TINY = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
)


class TestTransformersSlidingWindow(CustomTestCase):
    def _build(self, config):
        model = built_model(
            TransformersForCausalLM,
            config=config,
            text_config=config,
            model=nn.Module(),
            quant_config=None,
            start_layer=0,
            end_layer=config.num_hidden_layers,
        )
        with get_parallel().override(tp_size=1, tp_rank=0):
            instances = model._create_attention_instances()
        return model, instances

    def _model_config(self, config):
        return SimpleNamespace(
            hf_config=config,
            is_hybrid_swa=False,
            sliding_window_size=None,
            attention_chunk_size=None,
        )

    def _assert_windows(self, config, expected, *, chunk_size=None):
        model, instances = self._build(config)
        model_config = self._model_config(config)
        self.assertEqual(
            {idx: attn.sliding_window_size for idx, attn in instances.items()},
            expected,
        )
        window = next((v for v in expected.values() if v > 0), chunk_size)
        self.assertEqual(model.get_attention_sliding_window_size(), window)
        self.assertEqual(resolve_sliding_window_size(model, model_config), window)
        self.assertEqual(
            resolve_sliding_layer_window_size(TransformersForCausalLM, model_config),
            window,
        )

    def test_phi3_window_reaches_every_layer(self):
        self._assert_windows(
            Phi3Config(sliding_window=2047, **TINY), {0: 2046, 1: 2046}
        )

    def test_mistral_window_reaches_every_layer(self):
        self._assert_windows(
            MistralConfig(sliding_window=4096, **TINY), {0: 4095, 1: 4095}
        )

    def test_layer_types_apply_the_window_only_to_sliding_layers(self):
        config = Phi3Config(sliding_window=2047, **TINY)
        config.layer_types = ["sliding_attention", "full_attention"]
        self._assert_windows(config, {0: 2046, 1: -1})

    def test_window_covering_the_whole_context_keeps_full_attention(self):
        config = Phi3Config(**TINY)
        config.sliding_window = 262144
        config.max_position_embeddings = 131072
        self._assert_windows(config, {0: -1, 1: -1})

    def test_sliding_window_with_extended_context(self):
        config = MistralConfig(
            sliding_window=4096, max_position_embeddings=4096, **TINY
        )
        # ModelConfig publishes the context length after RoPE scaling here.
        config.context_len = 8192
        self._assert_windows(config, {0: 4095, 1: 4095})

    def test_window_covering_a_shorter_serving_context_is_unrestricted(self):
        config = MistralConfig(sliding_window=4096, **TINY)
        config.context_len = 2048
        self._assert_windows(config, {0: -1, 1: -1})

    def test_mixed_layers_keep_the_window_for_the_hybrid_kv_pool(self):
        config = Qwen2Config(
            use_sliding_window=True,
            max_window_layers=1,
            sliding_window=4096,
            max_position_embeddings=4096,
            **TINY,
        )
        self._assert_windows(config, {0: -1, 1: 4095})

    def test_config_without_a_window_keeps_full_attention(self):
        self._assert_windows(Phi3Config(sliding_window=None, **TINY), {0: -1, 1: -1})

    def test_chunked_attention_keeps_kv_window_without_a_sliding_mask(self):
        config = Llama4TextConfig(
            attention_chunk_size=64, no_rope_layer_interval=2, **TINY
        )
        self._assert_windows(config, {0: -1, 1: -1}, chunk_size=64)

    def test_full_attention_layer_types_ignore_a_stale_window_field(self):
        config = Phi3Config(sliding_window=2047, **TINY)
        config.layer_types = ["full_attention", "full_attention"]
        self._assert_windows(config, {0: -1, 1: -1})

    def test_gemma2_uses_the_left_context_size(self):
        config = Gemma2Config(sliding_window=4096, head_dim=8, **TINY)
        self._assert_windows(config, {0: 4095, 1: -1})

    def test_disabled_sliding_window_keeps_full_attention(self):
        config = Phi3Config(sliding_window=2047, **TINY)
        config.use_sliding_window = False
        self._assert_windows(config, {0: -1, 1: -1})

    def test_single_token_window_is_rejected(self):
        config = Phi3Config(sliding_window=1, **TINY)
        with self.assertRaisesRegex(ValueError, "sliding_window"):
            self._build(config)


if __name__ == "__main__":
    unittest.main()
