"""StarCoder2's configured window must reach both the runner and attention."""

import unittest
from types import SimpleNamespace

import torch
from transformers import Starcoder2Config

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.model_window_utils import built_model
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    resolve_sliding_layer_window_size,
    resolve_sliding_window_size,
)
from sglang.srt.models.starcoder2 import Starcoder2Attention, Starcoder2ForCausalLM
from sglang.srt.runtime_context import get_parallel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestStarcoder2SlidingWindow(CustomTestCase):
    def _attention(self, window):
        config = Starcoder2Config(
            hidden_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=16,
            sliding_window=window,
        )
        with get_parallel().override(tp_size=1, tp_rank=0):
            return Starcoder2Attention(config)

    def test_window_includes_the_query_token(self):
        attention = self._attention(3)
        left = attention.attn.sliding_window_size
        self.assertEqual(left, 2)
        mask = TorchNativeAttnBackend._make_sliding_window_mask(
            q_len=1,
            kv_len=4,
            query_offset=3,
            sliding_window_size=left,
            device=torch.device("cpu"),
        )
        self.assertEqual(mask.tolist(), [[False, True, True, True]])

    def test_single_token_window_does_not_silently_enable_full_attention(self):
        with self.assertRaisesRegex(ValueError, "sliding_window"):
            self._attention(1)

    def test_runner_and_layer_agree(self):
        for window, expected in ((2, 1), (3, 2), (None, None), (16, None), (32, None)):
            with self.subTest(window=window):
                attention = self._attention(window)
                model = built_model(Starcoder2ForCausalLM, config=attention.config)
                config = SimpleNamespace(
                    hf_config=attention.config,
                    is_hybrid_swa=False,
                    attention_chunk_size=None,
                )
                self.assertEqual(resolve_sliding_window_size(model, config), expected)
                self.assertEqual(
                    resolve_sliding_layer_window_size(Starcoder2ForCausalLM, config),
                    expected,
                )
                self.assertEqual(
                    attention.attn.sliding_window_size,
                    -1 if expected is None else expected,
                )


if __name__ == "__main__":
    unittest.main()
