import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.lora.lora import LoRAAdapter  # noqa: E402
from sglang.srt.lora.mem_pool import LoRAMemoryPool  # noqa: E402
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_LAYER = "base_model.model.model.language_model.layers.{}.self_attn.{}.lora_{}.weight"


def _name(layer, module, ab):
    return _LAYER.format(layer, module, ab)


def _make_model(text_config):
    model = Gemma4ForConditionalGeneration.__new__(Gemma4ForConditionalGeneration)
    model.config = SimpleNamespace(get_text_config=lambda: text_config)
    return model


def _make_pool(config, tp_size):
    pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
    pool.base_hf_config = config
    pool.max_loras_per_batch = 1
    pool._effective_tp_size = lambda _name: tp_size
    pool._dense_local_dim = lambda *_args: None
    pool.is_moe_module = lambda _name: False
    return pool


class TestGemma4LoRA(CustomTestCase):
    def test_normalize_qkv_proj_partial_missing_v_and_swa_q_only(self):
        vis_v = "base_model.model.model.vision_tower.encoder.layers.5.self_attn.v_proj.lora_B.weight"
        weights = {
            _name(0, "q_proj", "B"): torch.full((8, 2), 1.0),
            _name(0, "k_proj", "B"): torch.full((4, 2), 2.0),
            _name(0, "v_proj", "B"): torch.full((4, 2), 3.0),
            _name(5, "q_proj", "B"): torch.full((16, 2), 1.0),
            _name(5, "k_proj", "B"): torch.full((2, 2), 2.0),
            vis_v: torch.full((3, 2), 5.0),
        }
        LoRAAdapter.normalize_qkv_proj(None, list(weights), weights)
        self.assertEqual(
            set(weights),
            {_name(0, "qkv_proj", "B"), _name(5, "qkv_proj", "B"), vis_v},
        )
        self.assertEqual(tuple(weights[_name(5, "qkv_proj", "B")].shape), (20, 2))
        self.assertTrue(
            torch.equal(weights[_name(5, "qkv_proj", "B")][18:20], torch.zeros(2, 2))
        )

        q_only = {_name(0, "q_proj", "B"): torch.ones(16, 2)}
        adapter = SimpleNamespace(
            base_hf_config=SimpleNamespace(
                num_attention_heads=8,
                num_key_value_heads=1,
                swa_num_key_value_heads=4,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
        LoRAAdapter.normalize_qkv_proj(adapter, list(q_only), q_only)
        self.assertEqual(tuple(q_only[_name(0, "qkv_proj", "B")].shape), (32, 2))

    def test_gemma4_per_layer_dims_and_tp_lora_b_shape(self):
        e2b = _make_model(
            SimpleNamespace(
                hidden_size=1536,
                head_dim=512,
                swa_head_dim=256,
                num_attention_heads=8,
                num_key_value_heads=1,
                swa_num_key_value_heads=1,
                intermediate_size=6144,
                num_hidden_layers=2,
                num_kv_shared_layers=1,
                use_double_wide_mlp=True,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
        self.assertEqual(e2b.get_hidden_dim("qkv_proj", 0), (1536, 2560))
        self.assertEqual(e2b.get_hidden_dim("qkv_proj", 1), (1536, 5120))
        self.assertEqual(e2b.get_hidden_dim("gate_up_proj", 1), (1536, 24576))
        e2b_pool = _make_pool(e2b.config, 2)
        self.assertEqual(
            e2b_pool.get_lora_B_shape("qkv_proj", e2b, 16, 0), (1, 1536, 16)
        )
        self.assertEqual(
            e2b_pool.get_lora_B_shape("qkv_proj", e2b, 16, 1), (1, 3072, 16)
        )

        m31b = _make_model(
            SimpleNamespace(
                hidden_size=5376,
                intermediate_size=21504,
                num_hidden_layers=6,
                num_attention_heads=32,
                head_dim=512,
                num_key_value_heads=4,
                swa_head_dim=256,
                swa_num_key_value_heads=16,
                num_kv_shared_layers=0,
                layer_types=["sliding_attention"] * 5 + ["full_attention"],
            )
        )
        self.assertEqual(m31b.get_hidden_dim("qkv_proj", 0), (5376, 16384))
        self.assertEqual(m31b.get_hidden_dim("qkv_proj", 5), (5376, 20480))
        pool_31b = _make_pool(m31b.config, 8)
        self.assertEqual(
            pool_31b.get_lora_B_shape("qkv_proj", m31b, 16, 0), (1, 2048, 16)
        )
        self.assertEqual(
            pool_31b.get_lora_B_shape("qkv_proj", m31b, 16, 5), (1, 3072, 16)
        )

    def test_colliding_vision_tower_weights_are_dropped(self):
        lang_a = _name(0, "o_proj", "A")
        vis_a = "base_model.model.model.vision_tower.encoder.layers.0.self_attn.o_proj.lora_A.weight"
        layer_weights = {
            lang_a: torch.zeros(8, 8192),
            vis_a: torch.zeros(8, 1152),
        }
        cur_layer_modules = {
            "language_model.layers.0.self_attn.o_proj": torch.nn.Identity()
        }
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.target_modules = {"o_proj"}
        dropped = []
        kept = pool._drop_colliding_weights(layer_weights, cur_layer_modules, dropped)
        self.assertEqual(set(kept), {lang_a})
        self.assertEqual(dropped, [vis_a])


if __name__ == "__main__":
    unittest.main()
