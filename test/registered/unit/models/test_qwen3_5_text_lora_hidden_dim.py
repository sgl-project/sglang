import unittest
from types import SimpleNamespace

from sglang.srt.lora import utils as lora_utils
from sglang.srt.models import qwen3_5, qwen3_5_text
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _config(model_type="qwen3_5_text"):
    return SimpleNamespace(
        model_type=model_type,
        hidden_size=1024,
        head_dim=256,
        num_attention_heads=8,
        num_key_value_heads=2,
        attn_output_gate=True,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        intermediate_size=4096,
        shared_expert_intermediate_size=2048,
        moe_intermediate_size=1024,
        vocab_size=248320,
        num_experts=4,
    )


def _wrapper(wrapper_cls, config):
    body = SimpleNamespace(config=config)
    body.get_hidden_dim = lambda module_name, layer_idx: (
        wrapper_cls.body_cls.get_hidden_dim(body, module_name, layer_idx)
    )
    wrapper = SimpleNamespace(model=body, config=config)
    wrapper.get_hidden_dim = lambda module_name, layer_idx: wrapper_cls.get_hidden_dim(
        wrapper, module_name, layer_idx
    )
    wrapper.should_apply_lora = lambda module_name: wrapper_cls.should_apply_lora(
        wrapper, module_name
    )
    return wrapper


class TestQwen3_5TextLoraHiddenDim(CustomTestCase):
    def _check_wrapper(self, wrapper_cls, config):
        wrapper = _wrapper(wrapper_cls, config)
        body = wrapper.model
        for module_name in wrapper_cls.supported_lora_modules:
            with self.subTest(module_name=module_name):
                self.assertEqual(
                    lora_utils.get_hidden_dim(module_name, config, wrapper, 0),
                    body.get_hidden_dim(module_name, 0),
                )
        self.assertEqual(
            lora_utils.get_hidden_dim("qkv_proj", config, wrapper, 0),
            (1024, 5120),
        )

    def test_dense_text_wrapper(self):
        self._check_wrapper(qwen3_5_text.Qwen3_5ForCausalLM, _config())

    def test_moe_text_wrapper(self):
        self._check_wrapper(
            qwen3_5_text.Qwen3_5MoeForCausalLM, _config("qwen3_5_moe_text")
        )

    def test_should_apply_lora_matches_vl_wrapper(self):
        config = _config()
        text_wrapper = _wrapper(qwen3_5_text.Qwen3_5ForCausalLM, config)
        vl_wrapper = SimpleNamespace()
        vl_wrapper.should_apply_lora = lambda module_name: (
            qwen3_5.Qwen3_5ForConditionalGeneration.should_apply_lora(
                vl_wrapper, module_name
            )
        )
        for module_name in ("model.layers.0.self_attn.qkv_proj", "lm_head"):
            with self.subTest(module_name=module_name):
                self.assertEqual(
                    text_wrapper.should_apply_lora(module_name),
                    vl_wrapper.should_apply_lora(module_name),
                )


if __name__ == "__main__":
    unittest.main()
