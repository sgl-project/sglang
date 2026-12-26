"""Startup-time LoRA contracts kept at weekly cadence.

Each case here fails loudly in production (a `ValueError` at startup, a
mis-sized buffer refused by the load-time shape assert) or pins an order (a
policy's eviction sequence). The per-PR suite keeps the guards whose failures
are silent, including the per-model `should_apply_lora` snapshot in
test_lora_manager_init_modules.py.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import OPTConfig

from sglang.srt.configs.beam import BeamConfig
from sglang.srt.configs.glm5_next import Glm5NextTextConfig
from sglang.srt.configs.laguna import LagunaConfig
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.lora.backend.uno_cublas_backend import UnoCublasLoRABackend
from sglang.srt.lora.eviction_policy import get_eviction_policy
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.utils import get_default_hidden_dim, get_hidden_dim
from sglang.srt.models.beam import BeamModel
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.laguna import LagunaModel
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, stage="weekly", runner_config="cpu")


class TestEvictionPolicyOrder(CustomTestCase):
    def test_reuse_changes_lru_but_not_fifo(self):
        """A repeated access refreshes LRU recency, not FIFO insertion order."""
        policies = {name: get_eviction_policy(name) for name in ("lru", "fifo")}
        for policy in policies.values():
            for adapter_id in ("lora1", "lora2", "lora3", "lora1"):
                policy.mark_used(adapter_id)
        candidates = {"lora1", "lora2", "lora3"}
        self.assertEqual(policies["lru"].select_victim(candidates), "lora2")
        self.assertEqual(policies["fifo"].select_victim(candidates), "lora1")


class TestStartupValidation(CustomTestCase):
    """Unsupported configurations are refused before any module is wrapped."""

    def test_uno_rejects_unsupported_targets(self):
        backend = UnoCublasLoRABackend.__new__(UnoCublasLoRABackend)
        backend._pending_lora_a = None
        backend._use_cublas_lora_b = False
        cases = {
            "unknown decoder layer": (
                [("model.layers.0.custom_proj", torch.nn.Linear(2, 2))],
                {"custom_proj"},
                "Linear",
            ),
            "fused MoE": (
                [("model.layers.0.mlp", FusedMoE.__new__(FusedMoE))],
                {"gate_up_proj", "down_proj"},
                "FusedMoE",
            ),
        }
        for name, (modules, targets, expected) in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, expected):
                backend.validate_lora_targets(
                    base_model=SimpleNamespace(named_modules=lambda: modules),
                    target_modules=targets,
                )

    def test_dp_attention_rejects_multi_rank_attention_groups(self):
        with (
            get_context().override_server_args(
                tp_size=4, attn_dp_size=2, enable_lora_overlap_loading=False
            ) as args,
            get_parallel().override(
                tp_size=4, attn_dp_size=2, moe_tp_size=4, attn_tp_size=2, attn_cp_size=1
            ),
            self.assertRaisesRegex(
                ValueError, "requires --attn-dp-size equal to --tp-size"
            ),
        ):
            LoRAManager(
                base_model=torch.nn.Linear(2, 2),
                base_hf_config=SimpleNamespace(),
                max_device_loras=2,
                load_config=None,
                dtype=torch.float32,
                server_args=args,
                lora_backend="triton",
            )

    def test_routed_bank_outside_the_gated_prefix_still_raises(self):
        """Intern-S2-Mobius routed banks sit outside the decoder hierarchy, so
        get_layer_id() returns None; they must raise, not be skipped."""
        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = SimpleNamespace(
            named_modules=lambda: [
                ("model.meta_mlp.0.experts", FusedMoE.__new__(FusedMoE))
            ],
            should_apply_lora=lambda name: name.startswith(
                "language_model.model.layers."
            ),
        )
        manager.base_hf_config = SimpleNamespace(num_hidden_layers=1)
        manager.target_modules = {"gate_up_proj", "down_proj"}
        with patch.object(manager, "set_lora_module", side_effect=lambda name, _: name):
            with self.assertRaisesRegex(ValueError, "meta_mlp routed banks"):
                manager.init_lora_modules()


class TestLagunaPerLayerAttentionDims(CustomTestCase):
    def test_attention_projections_follow_each_layers_head_count(self):
        """Each layer is sized from `num_attention_heads_per_layer`, not the global
        head count, and `head_dim` (128, not hidden_size // heads as in the real
        checkpoints) is read rather than derived."""
        config = LagunaConfig(
            hidden_size=2048,
            head_dim=128,
            num_key_value_heads=8,
            num_hidden_layers=2,
            num_attention_heads_per_layer=[48, 64],
        )
        model = LagunaModel.__new__(LagunaModel)
        model.config = config
        head_dim, hidden, kv_heads = 128, 2048, 8
        for layer_idx, heads in ((0, 48), (1, 64)):
            with self.subTest(layer=layer_idx):
                self.assertEqual(
                    model.get_hidden_dim("qkv_proj", layer_idx),
                    (hidden, head_dim * (heads + 2 * kv_heads)),
                )
                self.assertEqual(
                    model.get_hidden_dim("o_proj", layer_idx),
                    (head_dim * heads, hidden),
                )


class TestGlm5NextPerLayerAttentionDims(CustomTestCase):
    def test_lora_projection_widths_with_explicit_kda_config(self):
        """An explicit KDA config can omit layer_types. KDA LoRA buffers must
        still use the linear attention widths, even with global head_dim=0.
        """
        config = Glm5NextTextConfig(
            hidden_size=4096,
            num_hidden_layers=2,
            num_attention_heads=64,
            num_key_value_heads=64,
            head_dim=0,
            v_head_dim=256,
            linear_attn_config={
                "kda_layers": [0],
                "full_attn_layers": [1],
                "num_heads": 64,
                "head_dim": 128,
            },
        )
        model = Glm5NextForConditionalGeneration.__new__(
            Glm5NextForConditionalGeneration
        )
        model.config = config

        for layer_idx, name, expected in (
            (0, "o_proj", (8192, 4096)),
            (0, "qkv_proj", (4096, 24576)),
            (1, "o_proj", (16384, 4096)),
        ):
            with self.subTest(layer=layer_idx, projection=name):
                self.assertEqual(
                    get_hidden_dim(name, config, model, layer_idx), expected
                )


class TestDefaultHiddenDimMHA(CustomTestCase):
    """MHA configs without num_key_value_heads (e.g. OPT) size full-width K/V."""

    def test_opt_config_qkv_proj(self):
        config = OPTConfig(
            hidden_size=768, num_attention_heads=12, num_hidden_layers=12
        )
        self.assertEqual(get_default_hidden_dim("qkv_proj", config, 0), (768, 2304))
        self.assertEqual(get_default_hidden_dim("o_proj", config, 0), (768, 768))

    def test_explicit_none_kv_heads_and_head_dim(self):
        mha = SimpleNamespace(
            hidden_size=512,
            num_attention_heads=8,
            num_key_value_heads=None,
            head_dim=None,
        )
        self.assertEqual(get_default_hidden_dim("qkv_proj", mha, 0), (512, 1536))

        gqa = SimpleNamespace(
            hidden_size=512, num_attention_heads=8, num_key_value_heads=2, head_dim=64
        )
        self.assertEqual(get_default_hidden_dim("qkv_proj", gqa, 0), (512, 768))


class TestBeamLoraConstruction(CustomTestCase):
    def test_lora_keeps_wrappable_projections_and_expert_dispatch(self):
        """Packed projections hide adapter targets; deferred sums bypass LoRA.

        Tiny serving fixtures never enter the hidden-size-5120 fusion path.
        """
        config = BeamConfig(
            vocab_size=128,
            hidden_size=5120,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            layer_types=["full_attention"],
            mlp_layer_types=["sparse"],
        )
        pp_group = SimpleNamespace(
            is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
        )
        # CUDA metadata suffices for eligibility; no GPU storage or collective.
        hidden = SimpleNamespace(
            is_cuda=True,
            dtype=torch.bfloat16,
            shape=(4, 5120),
            device=torch.device("cuda"),
            is_contiguous=lambda: True,
            data_ptr=lambda: 16,
        )
        for enabled in (False, True):
            with (
                self.subTest(enable_lora=enabled),
                get_context().override_server_args(
                    enable_lora=enabled, disable_custom_all_reduce=False
                ),
                get_parallel().override(
                    tp_size=2,
                    tp_rank=0,
                    attn_tp_size=2,
                    attn_tp_rank=0,
                    attn_cp_size=1,
                    attn_dp_size=1,
                    moe_tp_size=2,
                    moe_ep_size=1,
                    pp_group=pp_group,
                ),
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.cuda.get_device_capability", return_value=(9, 0)),
                patch(
                    "sglang.srt.models.beam.BeamMoE", return_value=torch.nn.Identity()
                ),
                torch.device("meta"),
            ):
                model = BeamModel(config)
                projections = set(dict(model.layers[0].self_attn.named_children()))
                self.assertEqual(
                    projections & {"qkv_gate_proj", "qkv_proj", "gate_proj"},
                    {"qkv_proj", "gate_proj"} if enabled else {"qkv_gate_proj"},
                )
                attention_limit, expert_limit = model._all_reduce_limits(hidden)
                self.assertGreater(attention_limit, 0)
                self.assertEqual(expert_limit > 0, not enabled)
                self.assertTrue(model._can_replace_mlp_all_reduce())


if __name__ == "__main__":
    unittest.main()
