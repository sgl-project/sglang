"""MHA configs that omit num_key_value_heads still size LoRA QKV buffers.

OPT-style multi-head attention has one KV head per query head. Hugging Face
OPTConfig leaves num_key_value_heads unset, so LoRA hidden-dim lookup must
fall back to num_attention_heads instead of raising AttributeError. GQA
configs keep the packed QKV width implied by the smaller KV head count.
"""

import unittest
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, OPTConfig

from sglang.srt.lora.utils import get_default_hidden_dim, get_hidden_dim
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PROJECTIONS = ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2")


def _head_dim(config) -> int:
    head_dim = getattr(config, "head_dim", None)
    if head_dim:
        return head_dim
    return config.hidden_size // config.num_attention_heads


def _kv_heads(config) -> int:
    return getattr(config, "num_key_value_heads", None) or config.num_attention_heads


def _intermediate_size(config) -> int:
    intermediate = getattr(config, "intermediate_size", None)
    if intermediate:
        return intermediate
    return config.ffn_dim


def expected_hidden_dims(config) -> dict:
    hidden = config.hidden_size
    heads = config.num_attention_heads
    kv_heads = _kv_heads(config)
    head_dim = _head_dim(config)
    intermediate = _intermediate_size(config)
    return {
        "qkv_proj": (hidden, head_dim * (heads + 2 * kv_heads)),
        "q_proj": (hidden, head_dim * heads),
        "k_proj": (hidden, head_dim * kv_heads),
        "v_proj": (hidden, head_dim * kv_heads),
        "o_proj": (head_dim * heads, hidden),
        "fc1": (hidden, intermediate),
        "fc2": (intermediate, hidden),
    }


class _ModelWithoutHiddenDimOverride(torch.nn.Module):
    """Stand-in for OPT, which uses the config-driven LoRA fallback."""


class TestLoRAHiddenDimOPT(CustomTestCase):
    def _assert_projection_dims(self, config, helper_name: str):
        expected = expected_hidden_dims(config)
        base_model = _ModelWithoutHiddenDimOverride()
        for module_name in _PROJECTIONS:
            with self.subTest(helper=helper_name, module=module_name):
                if helper_name == "get_default_hidden_dim":
                    actual = get_default_hidden_dim(module_name, config, layer_idx=0)
                else:
                    actual = get_hidden_dim(
                        module_name, config, base_model, layer_idx=0
                    )
                self.assertEqual(actual, expected[module_name])

        qkv = expected["qkv_proj"]
        if _kv_heads(config) == config.num_attention_heads:
            self.assertEqual(qkv, (config.hidden_size, 3 * config.hidden_size))

    def test_opt_config_without_num_key_value_heads(self):
        config = OPTConfig()
        self.assertFalse(hasattr(config, "num_key_value_heads"))
        for helper_name in ("get_default_hidden_dim", "get_hidden_dim"):
            self._assert_projection_dims(config, helper_name)

    def test_opt_config_with_num_key_value_heads_none(self):
        config = OPTConfig()
        config.num_key_value_heads = None
        for helper_name in ("get_default_hidden_dim", "get_hidden_dim"):
            self._assert_projection_dims(config, helper_name)

    def test_equivalent_config_without_num_key_value_heads(self):
        config = SimpleNamespace(
            hidden_size=768,
            num_attention_heads=12,
            ffn_dim=3072,
        )
        for helper_name in ("get_default_hidden_dim", "get_hidden_dim"):
            self._assert_projection_dims(config, helper_name)

    def test_gqa_llama_shapes_are_unchanged(self):
        config = LlamaConfig(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=11008,
        )
        self.assertLess(config.num_key_value_heads, config.num_attention_heads)
        expected = expected_hidden_dims(config)
        self.assertEqual(expected["qkv_proj"], (4096, 6144))
        self.assertEqual(expected["k_proj"], (4096, 1024))
        self.assertEqual(expected["v_proj"], (4096, 1024))
        for helper_name in ("get_default_hidden_dim", "get_hidden_dim"):
            self._assert_projection_dims(config, helper_name)


if __name__ == "__main__":
    unittest.main()
