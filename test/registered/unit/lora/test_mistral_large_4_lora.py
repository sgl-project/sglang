import types
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from sglang.srt.layers.linear import LinearBase
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import (
    get_normalized_target_modules,
    resolve_regex_target_modules,
)
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.utils import auto_detect_lora_target_modules, get_hidden_dim
from sglang.srt.models.pixtral import PixtralForConditionalGeneration


class _DummyLinear(LinearBase):
    def __init__(self, in_f: int = 8, out_f: int = 8):
        nn.Module.__init__(self)
        self.input_size = in_f
        self.output_size = out_f


class _DummySelfAttn(nn.Module):
    def __init__(self, has_kv_a: bool = True):
        super().__init__()
        self.q_proj = _DummyLinear()
        self.kv_a_proj_with_mqa = _DummyLinear() if has_kv_a else None
        self.kv_b_proj = _DummyLinear()
        self.o_proj = _DummyLinear()


class _DummyDenseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = _DummyLinear()
        self.down_proj = _DummyLinear()


class _DummyMoEMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = _DummyDenseMLP()
        # Placeholder for routed FusedMoE (no LinearBase children).
        self.experts = nn.Module()


class _DummyLayer(nn.Module):
    def __init__(self, layer_id: int, has_kv_a: bool = True):
        super().__init__()
        self.self_attn = _DummySelfAttn(has_kv_a=has_kv_a)
        self.mlp = _DummyDenseMLP() if layer_id == 0 else _DummyMoEMLP()


class _DummyML4Model(nn.Module):
    """Minimal ML4-shaped module tree (Pixtral VLM wrapper + language_model)."""

    def __init__(self, num_layers: int = 4, kv_consumer_layers=(3,)):
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.q_proj = _DummyLinear()
        self.multi_modal_projector = nn.Module()
        self.multi_modal_projector.linear_1 = _DummyLinear()

        lm = nn.Module()
        lm.model = nn.Module()
        lm.model.layers = nn.ModuleList(
            [
                _DummyLayer(i, has_kv_a=(i not in kv_consumer_layers))
                for i in range(num_layers)
            ]
        )
        self.language_model = lm

    should_apply_lora = PixtralForConditionalGeneration.should_apply_lora


class TestMistralLarge4LoRA(unittest.TestCase):
    def test_pixtral_should_apply_lora_excludes_vision_and_projector(self):
        model = _DummyML4Model()
        self.assertTrue(
            model.should_apply_lora("language_model.model.layers.0.self_attn.q_proj")
        )
        self.assertFalse(model.should_apply_lora("vision_tower.q_proj"))
        self.assertFalse(model.should_apply_lora("multi_modal_projector.linear_1"))

    def test_standalone_q_and_kv_a_normalization(self):
        ml4 = _DummyML4Model()
        targets = get_normalized_target_modules(
            ["q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            base_model=ml4,
        )
        self.assertEqual(
            targets,
            {"q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "gate_up_proj", "down_proj"},
        )

        # Without a standalone-q/kv_a base model, legacy mapping is preserved.
        legacy = get_normalized_target_modules(
            ["q_proj", "kv_a_proj_with_mqa"], base_model=None
        )
        self.assertEqual(legacy, {"qkv_proj", "fused_qkv_a_proj_with_mqa"})

    def test_auto_detect_respects_should_apply_lora_and_standalone_names(self):
        ml4 = _DummyML4Model()
        detected = auto_detect_lora_target_modules(ml4)
        self.assertIn("q_proj", detected)
        self.assertIn("kv_a_proj_with_mqa", detected)
        self.assertNotIn("qkv_proj", detected)
        self.assertNotIn("fused_qkv_a_proj_with_mqa", detected)
        self.assertNotIn("linear_1", detected)

    def test_trl_regex_target_modules_resolution(self):
        ml4 = _DummyML4Model()
        trl_regex = (
            r"^model\.layers\.\d+\."
            r"(self_attn\.(q_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)"
            r"|mlp\.(shared_experts\.)?(gate_proj|up_proj|down_proj))$"
        )
        resolved, matched_routed = resolve_regex_target_modules(trl_regex, ml4)
        self.assertEqual(
            resolved,
            {"q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "gate_up_proj", "down_proj"},
        )
        self.assertFalse(matched_routed)

        # Also works through get_normalized_target_modules with base_model.
        via_norm = get_normalized_target_modules(trl_regex, base_model=ml4)
        self.assertEqual(via_norm, resolved)

    def test_layer_aware_hidden_dims_rope_and_nope(self):
        cfg = SimpleNamespace(
            hidden_size=6144,
            num_attention_heads=64,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=128,
            kv_lora_rank=512,
            nope_layer_flags=[False, True, False, True],
        )
        self.assertEqual(get_hidden_dim("q_proj", cfg, base_model=None, layer_idx=0), (6144, 8192))
        self.assertEqual(get_hidden_dim("q_proj", cfg, base_model=None, layer_idx=1), (6144, 8192))

        # RoPE layer (layer 0): kv_a = 512 + 64 = 576; kv_b = 64 * (64 + 128) = 12288.
        self.assertEqual(
            get_hidden_dim("kv_a_proj_with_mqa", cfg, base_model=None, layer_idx=0),
            (6144, 576),
        )
        self.assertEqual(
            get_hidden_dim("kv_b_proj", cfg, base_model=None, layer_idx=0),
            (512, 12288),
        )

        # NoPE layer (layer 1): kv_a = 512; kv_b = 64 * (128 + 128) = 16384.
        self.assertEqual(
            get_hidden_dim("kv_a_proj_with_mqa", cfg, base_model=None, layer_idx=1),
            (6144, 512),
        )
        self.assertEqual(
            get_hidden_dim("kv_b_proj", cfg, base_model=None, layer_idx=1),
            (512, 16384),
        )

    def test_kv_sharing_consumer_layers_skipped_in_dense_layer_ids(self):
        ml4 = _DummyML4Model(num_layers=4, kv_consumer_layers=(3,))
        kv_a_layers = LoRAMemoryPool._get_dense_module_layer_ids(
            ml4, "kv_a_proj_with_mqa"
        )
        kv_b_layers = LoRAMemoryPool._get_dense_module_layer_ids(ml4, "kv_b_proj")
        self.assertEqual(kv_a_layers, {0, 1, 2})
        self.assertEqual(kv_b_layers, {0, 1, 2, 3})

    def test_normalize_qkv_proj_preserves_standalone_q_proj(self):
        adapter = LoRAAdapter.__new__(LoRAAdapter)
        key_a = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight"
        key_b = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_B.weight"
        weights = {
            key_a: torch.randn(16, 6144),
            key_b: torch.randn(8192, 16),
        }
        adapter.normalize_qkv_proj(list(weights.keys()), weights)
        self.assertIn(key_a, weights)
        self.assertIn(key_b, weights)
        self.assertTrue(all("qkv_proj" not in k for k in weights))

    def test_detect_routed_moe_loras(self):
        mgr = LoRAManager.__new__(LoRAManager)
        shared_only_layer = SimpleNamespace(
            weights={
                "language_model.model.layers.1.mlp.shared_experts.gate_up_proj.lora_A.weight": torch.randn(32, 6144),
                "language_model.model.layers.1.self_attn.q_proj.lora_A.weight": torch.randn(16, 6144),
            }
        )
        mgr.loras = {"a": SimpleNamespace(layers=[shared_only_layer])}
        self.assertFalse(mgr._detect_routed_moe_loras())

        routed_layer = SimpleNamespace(
            weights={
                "language_model.model.layers.1.mlp.experts.0.gate_up_proj.lora_A.weight": torch.randn(32, 6144),
            }
        )
        mgr.loras = {"b": SimpleNamespace(layers=[routed_layer])}
        self.assertTrue(mgr._detect_routed_moe_loras())

    def test_no_rope_layers_fallback_in_get_hidden_dim(self):
        cfg = SimpleNamespace(
            hidden_size=6144,
            num_attention_heads=64,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=128,
            kv_lora_rank=512,
            no_rope_layers=[1, 1, 1, 0],  # layer 3 is NoPE
        )
        self.assertEqual(
            get_hidden_dim("kv_a_proj_with_mqa", cfg, base_model=None, layer_idx=0),
            (6144, 576),
        )
        self.assertEqual(
            get_hidden_dim("kv_a_proj_with_mqa", cfg, base_model=None, layer_idx=3),
            (6144, 512),
        )
        self.assertEqual(
            get_hidden_dim("kv_b_proj", cfg, base_model=None, layer_idx=3),
            (512, 16384),
        )

    def test_lora_hook_regex_targets_routed_experts(self):
        from sglang.srt.arg_groups.lora_hook import _regex_matches_routed_experts

        trl_regex = (
            r"^model\.layers\.\d+\."
            r"(self_attn\.(q_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)"
            r"|mlp\.(shared_experts\.)?(gate_proj|up_proj|down_proj))$"
        )
        self.assertFalse(_regex_matches_routed_experts(trl_regex))
        self.assertTrue(
            _regex_matches_routed_experts(r"^model\.layers\.\d+\.mlp\.experts\.\d+\.gate_proj$")
        )


if __name__ == "__main__":
    unittest.main()
