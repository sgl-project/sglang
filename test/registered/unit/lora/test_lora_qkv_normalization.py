"""Unit tests for LoRA qkv normalization and Gemma 4 native-LoRA support.

Covers Gemma 4 E2B (KV-sharing layers with double-wide MLP and missing v_proj)
and Gemma 4 31B (`attention_k_eq_v` omitting v_proj on full-attention layers
only, distinct SWA vs full-attention head_dim and KV-head counts, and
multimodal adapters carrying vision-tower tensors). CPU-only.
"""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.lora.lora import LoRAAdapter  # noqa: E402
from sglang.srt.lora.lora_manager import LoRAManager  # noqa: E402
from sglang.srt.lora.mem_pool import LoRAMemoryPool  # noqa: E402
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_LAYER = "base_model.model.model.language_model.layers.{}.self_attn.{}.lora_{}.weight"


def _name(layer, module, ab):
    return _LAYER.format(layer, module, ab)


class TestLoRAQKVNormalization(CustomTestCase):
    def test_missing_v_proj_is_zero_filled_from_k_shape(self):
        q_name = _name(15, "q_proj", "A")
        k_name = _name(15, "k_proj", "A")
        qkv_name = _name(15, "qkv_proj", "A")
        weights = {
            q_name: torch.ones(2, 3),
            k_name: torch.full((2, 3), 2.0),
        }

        LoRAAdapter.normalize_qkv_proj(None, list(weights), weights)

        self.assertEqual(set(weights), {qkv_name})
        self.assertTrue(torch.equal(weights[qkv_name][0:2], torch.ones(2, 3)))
        self.assertTrue(torch.equal(weights[qkv_name][2:4], torch.full((2, 3), 2.0)))
        self.assertTrue(torch.equal(weights[qkv_name][4:6], torch.zeros(2, 3)))

    def test_v_proj_missing_on_some_layers_only(self):
        # 31B attention_k_eq_v: sliding layer 0 has q/k/v while full-attention
        # layer 5 has q/k only, and a vision-tower v_proj in the same bucket
        # must not cause KeyError on the language layer.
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
        full = weights[_name(0, "qkv_proj", "B")]
        self.assertEqual(tuple(full.shape), (16, 2))
        self.assertTrue(torch.equal(full[8:12], torch.full((4, 2), 2.0)))
        self.assertTrue(torch.equal(full[12:16], torch.full((4, 2), 3.0)))

        k_eq_v = weights[_name(5, "qkv_proj", "B")]
        self.assertEqual(tuple(k_eq_v.shape), (20, 2))
        self.assertTrue(torch.equal(k_eq_v[16:18], torch.full((2, 2), 2.0)))
        self.assertTrue(torch.equal(k_eq_v[18:20], torch.zeros(2, 2)))

    def test_missing_k_and_v_use_kv_width_for_lora_b_under_gqa(self):
        # Adapter with only q_proj on a GQA layer: both K and V are zero-filled,
        # and a lora_B must use the KV output width (num_kv_heads*head_dim), not
        # q's wider output, or the stacked qkv_proj lora_B has the wrong shape.
        q_name = _name(3, "q_proj", "B")
        qkv_name = _name(3, "qkv_proj", "B")
        weights = {q_name: torch.ones(8, 2)}  # q_out = num_heads(4) * head_dim(2)
        fake_self = SimpleNamespace(
            base_hf_config=SimpleNamespace(num_attention_heads=4, num_key_value_heads=1)
        )

        LoRAAdapter.normalize_qkv_proj(fake_self, list(weights), weights)

        # kv_out = num_kv_heads(1) * head_dim(2) = 2; qkv = 8 + 2 + 2
        self.assertEqual(set(weights), {qkv_name})
        self.assertEqual(tuple(weights[qkv_name].shape), (12, 2))
        self.assertTrue(torch.equal(weights[qkv_name][0:8], torch.ones(8, 2)))
        self.assertTrue(torch.equal(weights[qkv_name][8:12], torch.zeros(4, 2)))

    def test_missing_k_and_v_respects_swa_kv_heads(self):
        q_name = _name(0, "q_proj", "B")
        qkv_name = _name(0, "qkv_proj", "B")
        weights = {q_name: torch.ones(16, 2)}
        fake_self = SimpleNamespace(
            base_hf_config=SimpleNamespace(
                num_attention_heads=8,
                num_key_value_heads=1,
                swa_num_key_value_heads=4,
                layer_types=["sliding_attention", "full_attention"],
            )
        )

        LoRAAdapter.normalize_qkv_proj(fake_self, list(weights), weights)

        # Sliding layer: q_out=16, kv_out=16//8*4=8 -> qkv = 16 + 8 + 8 = 32.
        self.assertEqual(tuple(weights[qkv_name].shape), (32, 2))
        self.assertTrue(torch.equal(weights[qkv_name][16:32], torch.zeros(16, 2)))

    def test_missing_k_proj_is_zero_filled_from_v_shape(self):
        q_name = _name(7, "q_proj", "B")
        v_name = _name(7, "v_proj", "B")
        qkv_name = _name(7, "qkv_proj", "B")
        weights = {
            q_name: torch.ones(8, 2),
            v_name: torch.full((3, 2), 4.0),
        }

        LoRAAdapter.normalize_qkv_proj(None, list(weights), weights)

        self.assertEqual(set(weights), {qkv_name})
        self.assertTrue(torch.equal(weights[qkv_name][0:8], torch.ones(8, 2)))
        self.assertTrue(torch.equal(weights[qkv_name][8:11], torch.zeros(3, 2)))
        self.assertTrue(torch.equal(weights[qkv_name][11:14], torch.full((3, 2), 4.0)))


class TestGemma4LoRADimensions(CustomTestCase):
    def _make_model(self, text_config):
        config = SimpleNamespace(get_text_config=lambda: text_config)
        model = Gemma4ForConditionalGeneration.__new__(Gemma4ForConditionalGeneration)
        model.config = config
        return model

    def _e2b_model(self):
        # SGLang-normalized E2B config: base attributes are full-attention,
        # swa_* attributes are sliding-window.
        return self._make_model(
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

    def test_sliding_attention_lora_dims_use_swa_head_dim(self):
        model = self._e2b_model()

        self.assertEqual(model.get_hidden_dim("qkv_proj", 0), (1536, 2560))
        self.assertEqual(model.get_hidden_dim("o_proj", 0), (2048, 1536))
        self.assertEqual(model.get_hidden_dim("gate_up_proj", 0), (1536, 12288))
        self.assertEqual(model.get_hidden_dim("down_proj", 0), (6144, 1536))

    def test_full_attention_lora_dims_use_global_head_dim_and_double_wide_mlp(self):
        model = self._e2b_model()

        self.assertEqual(model.get_hidden_dim("qkv_proj", 1), (1536, 5120))
        self.assertEqual(model.get_hidden_dim("o_proj", 1), (4096, 1536))
        self.assertEqual(model.get_hidden_dim("gate_up_proj", 1), (1536, 24576))
        self.assertEqual(model.get_hidden_dim("down_proj", 1), (12288, 1536))

    def test_gemma4_31b_per_layer_kv_head_dims(self):
        # gemma-4-31B-it normalized config: 16 KV heads on sliding layers vs 4
        # KV heads on full-attention layers.
        model = self._make_model(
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

        # Sliding: q=32*256=8192, k/v=16*256=4096 each -> qkv=16384.
        self.assertEqual(model.get_hidden_dim("qkv_proj", 0), (5376, 16384))
        self.assertEqual(model.get_hidden_dim("o_proj", 0), (8192, 5376))
        # Full: q=32*512=16384, k/v=4*512=2048 each -> qkv=20480.
        self.assertEqual(model.get_hidden_dim("qkv_proj", 5), (5376, 20480))
        self.assertEqual(model.get_hidden_dim("o_proj", 5), (16384, 5376))
        self.assertEqual(model.get_hidden_dim("gate_up_proj", 0), (5376, 43008))
        self.assertEqual(model.get_hidden_dim("down_proj", 5), (21504, 5376))

    def test_tp_qkv_lora_b_per_rank_dim_respects_per_layer_swa(self):
        e2b_model = self._e2b_model()
        e2b_pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        e2b_pool.base_hf_config = e2b_model.config
        e2b_pool.max_loras_per_batch = 1
        e2b_pool._effective_tp_size = lambda _name: 2
        e2b_pool._dense_local_dim = lambda *_args: None
        e2b_pool.is_moe_module = lambda _name: False
        self.assertEqual(
            e2b_pool.get_lora_B_shape("qkv_proj", e2b_model, 16, 0),
            (1, 1536, 16),
        )
        self.assertEqual(
            e2b_pool.get_lora_B_shape("qkv_proj", e2b_model, 16, 1),
            (1, 3072, 16),
        )

        model_31b = self._make_model(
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
        pool_31b = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool_31b.base_hf_config = model_31b.config
        pool_31b.max_loras_per_batch = 1
        pool_31b._effective_tp_size = lambda _name: 8
        pool_31b._dense_local_dim = lambda *_args: None
        pool_31b.is_moe_module = lambda _name: False
        self.assertEqual(
            pool_31b.get_lora_B_shape("qkv_proj", model_31b, 16, 0),
            (1, 2048, 16),
        )
        self.assertEqual(
            pool_31b.get_lora_B_shape("qkv_proj", model_31b, 16, 5),
            (1, 3072, 16),
        )


class TestGemma4ShouldApplyLoRAAndTowerCollision(CustomTestCase):
    def test_vision_and_audio_tower_modules_are_excluded(self):
        model = Gemma4ForConditionalGeneration.__new__(Gemma4ForConditionalGeneration)
        language_qkv = "language_model.layers.0.self_attn.qkv_proj"
        language_experts = "language_model.layers.0.mlp.experts"
        vision_o = "vision_tower.encoder.layers.0.self_attn.o_proj"
        audio_o = "audio_tower.conformer.0.attention.attn.o_proj"
        modules = [
            (name, torch.nn.Identity())
            for name in (language_qkv, language_experts, vision_o, audio_o)
        ]

        base_model = SimpleNamespace(
            named_modules=lambda: modules,
            should_apply_lora=model.should_apply_lora,
        )
        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = base_model
        manager.base_hf_config = SimpleNamespace(num_hidden_layers=1)
        manager.target_modules = {"qkv_proj", "o_proj", "experts"}

        inkling_module = types.ModuleType("sglang.srt.models.inkling_common.dense_mlp")
        inkling_module.InklingBatchDenseMLP = type("InklingBatchDenseMLP", (), {})

        with (
            patch.object(
                manager, "set_lora_module", side_effect=lambda name, module: name
            ) as set_lora_module,
            patch.dict(
                sys.modules,
                {"sglang.srt.models.inkling_common.dense_mlp": inkling_module},
            ),
        ):
            manager.init_lora_modules()

        self.assertEqual(set(manager.lora_modules[0]), {language_qkv, language_experts})
        self.assertEqual(set_lora_module.call_count, 2)

    def test_colliding_vision_tower_weights_are_dropped(self):
        lang_a = _name(0, "o_proj", "A")
        lang_b = _name(0, "o_proj", "B")
        vis_a = "base_model.model.model.vision_tower.encoder.layers.0.self_attn.o_proj.lora_A.weight"
        vis_b = vis_a.replace("lora_A", "lora_B")
        qkv_a = _name(0, "qkv_proj", "A")
        layer_weights = {
            lang_a: torch.zeros(8, 8192),
            lang_b: torch.zeros(5376, 8),
            vis_a: torch.zeros(8, 1152),
            vis_b: torch.zeros(1152, 8),
            qkv_a: torch.zeros(24, 5376),
        }
        cur_layer_modules = {
            "language_model.layers.0.self_attn.qkv_proj": torch.nn.Identity(),
            "language_model.layers.0.self_attn.o_proj": torch.nn.Identity(),
        }
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.target_modules = {"qkv_proj", "o_proj"}
        dropped = []

        kept = pool._drop_colliding_weights(layer_weights, cur_layer_modules, dropped)

        self.assertEqual(set(kept), {lang_a, lang_b, qkv_a})
        self.assertEqual(dropped, sorted([vis_a, vis_b]))

    def test_non_colliding_weights_are_untouched(self):
        layer_weights = {_name(0, "o_proj", "A"): torch.zeros(8, 8192)}
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.target_modules = {"o_proj"}
        dropped = []

        kept = pool._drop_colliding_weights(layer_weights, {}, dropped)

        self.assertIs(kept, layer_weights)
        self.assertEqual(dropped, [])


if __name__ == "__main__":
    unittest.main()
