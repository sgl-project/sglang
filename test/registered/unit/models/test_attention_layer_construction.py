"""What small real models hand their attention and linear layers at construction."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Gemma2Config, GPT2Config, Starcoder2Config

from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    resolve_sliding_layer_window_size,
    resolve_sliding_window_size,
)
from sglang.srt.models.gemma2 import Gemma2Model
from sglang.srt.models.gpt2 import GPT2Attention
from sglang.srt.models.starcoder2 import Starcoder2Attention, Starcoder2ForCausalLM
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SLIDING_WINDOW = 4


class _PrefixRecorder(QuantizationConfig):
    """Builds every linear unquantized and records the name it was given."""

    def __init__(self):
        super().__init__()
        self.linear_prefixes = []

    def get_name(self):
        return "prefix_recorder"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_scaled_act_names(self):
        return []

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            self.linear_prefixes.append(prefix)
            return UnquantizedLinearMethod()
        return None


class _ContextTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )


class TestGemma2LayerPrefix(_ContextTestCase):
    def test_linears_are_named_under_their_layer(self):
        """Quantization configs match per-module targets and ignore lists
        against the checkpoint name, so each layer's linears carry
        `layers.<i>.`; without it every layer answers to the same name."""
        config = Gemma2Config(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            max_position_embeddings=32,
            sliding_window=SLIDING_WINDOW,
            hidden_act="gelu_pytorch_tanh",
            hidden_activation="gelu_pytorch_tanh",
            architectures=["Gemma2ForCausalLM"],
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        recorder = _PrefixRecorder()
        Gemma2Model(config, quant_config=recorder, prefix="model")
        self.assertEqual(
            sorted(recorder.linear_prefixes),
            sorted(
                f"model.layers.{i}.{name}"
                for i in range(2)
                for name in (
                    "self_attn.qkv_proj",
                    "self_attn.o_proj",
                    "mlp.gate_up_proj",
                    "mlp.down_proj",
                )
            ),
        )


class TestGpt2KvHeadsUnderTp(_ContextTestCase):
    def test_kv_heads_follow_the_rank_share_of_c_attn(self):
        """Each TP rank's c_attn emits its share of the K/V heads; the
        attention layer splits K and V by the same per-rank count."""
        config = GPT2Config(n_embd=32, n_head=4, n_layer=1, vocab_size=64)
        for tp_size in (1, 2):
            with (
                self.subTest(tp_size=tp_size),
                parallel_scope(
                    tp_size=tp_size, attn_tp_size=tp_size, moe_tp_size=tp_size
                ),
            ):
                attn = GPT2Attention(layer_id=0, config=config)
                self.assertEqual(attn.attn.tp_k_head_num, attn.c_attn.num_kv_heads)
                self.assertEqual(attn.attn.tp_v_head_num, attn.c_attn.num_kv_heads)


class TestStarcoder2SlidingWindow(_ContextTestCase):
    def setUp(self):
        super().setUp()
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True,
                is_last_rank=True,
                rank=0,
                rank_in_group=0,
                world_size=1,
            )
        )

    @staticmethod
    def _make_config(sliding_window, max_position_embeddings=32):
        return Starcoder2Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            max_position_embeddings=max_position_embeddings,
            sliding_window=sliding_window,
            bos_token_id=1,
            eos_token_id=2,
        )

    def test_attention_and_window_rules_honor_sliding_window(self):
        """Starcoder2 converts inclusive HF sliding_window to exclusive left context
        consistently across attention layers and pre-/post-load window lookups."""
        for sliding_window, expected_rule, expected_attn in (
            (3, 2, 2),
            (None, None, -1),
            (32, None, -1),
        ):
            with self.subTest(sliding_window=sliding_window):
                config = self._make_config(sliding_window=sliding_window)
                attn = Starcoder2Attention(config=config, layer_id=0)
                model = Starcoder2ForCausalLM(config=config)
                model_config = SimpleNamespace(
                    hf_config=config,
                    is_hybrid_swa=False,
                    sliding_window_size=sliding_window,
                    attention_chunk_size=None,
                )
                self.assertEqual(attn.attn.sliding_window_size, expected_attn)
                self.assertEqual(
                    resolve_sliding_layer_window_size(
                        Starcoder2ForCausalLM, model_config
                    ),
                    expected_rule,
                )
                self.assertEqual(
                    resolve_sliding_window_size(model, model_config), expected_rule
                )
                if expected_attn > 0:
                    mask = TorchNativeAttnBackend._make_sliding_window_mask(
                        q_len=4,
                        kv_len=4,
                        sliding_window_size=attn.attn.sliding_window_size,
                        device=torch.device("cpu"),
                    )
                    self.assertEqual(mask[3].tolist(), [False, True, True, True])

    def test_sliding_window_one_is_rejected(self):
        """Starcoder2 rejects sliding_window=1 instead of falling back to full attention."""
        config = self._make_config(sliding_window=1)
        with self.assertRaises(ValueError):
            Starcoder2Attention(config=config, layer_id=0)
        with self.assertRaises(ValueError):
            resolve_sliding_layer_window_size(
                Starcoder2ForCausalLM,
                SimpleNamespace(
                    hf_config=config,
                    is_hybrid_swa=False,
                    sliding_window_size=1,
                    attention_chunk_size=None,
                ),
            )


if __name__ == "__main__":
    unittest.main()
