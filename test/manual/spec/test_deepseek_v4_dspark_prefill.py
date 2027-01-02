"""Check the V4 prefill injector against the checkpoint's KV equations on CPU."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.deepseek_v4_dspark import (
    DeepseekV4ForCausalLMDSpark,
    _use_prefill_kv_only,
)
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.test.test_utils import CustomTestCase


class TestDSparkPrefillKV(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(envs.SGLANG_DSV4_DSPARK_PREFILL_KV_ONLY.override(True))
        self.enterContext(envs.SGLANG_RAGGED_VERIFY_MODE.override("static"))
        self.enterContext(
            get_context().override_server_args(
                disaggregation_mode="prefill", device="cpu"
            )
        )
        self.enterContext(get_parallel().override(tp_size=1, attn_dp_enabled=False))
        self.enterContext(override_platform(is_cuda=True))
        self.config = SimpleNamespace(
            model_type="deepseek_v4",
            dspark_markov_rank=2,
            dspark_target_layer_ids=[1, 2],
            dspark_block_size=3,
            num_hidden_layers=4,
            hidden_size=16,
            head_dim=8,
            qk_rope_head_dim=4,
            rms_norm_eps=1e-6,
            max_position_embeddings=32,
            rope_theta=10000.0,
        )

    def test_only_static_tp1_prefill_can_skip_draft_forward(self):
        for role in ("decode", "null"):
            with get_context().override_server_args(disaggregation_mode=role):
                self.assertFalse(_use_prefill_kv_only(self.config))
        with envs.SGLANG_DSV4_DSPARK_PREFILL_KV_ONLY.override(False):
            self.assertFalse(_use_prefill_kv_only(self.config))
        for unsupported in (
            get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
            get_parallel().override(attn_dp_enabled=True),
            override_platform(is_cuda=False),
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
        ):
            with unsupported, self.assertRaisesRegex(ValueError, "PREFILL_KV_ONLY"):
                _use_prefill_kv_only(self.config)
        self.config.model_type = "deepseek_v41"
        with self.assertRaisesRegex(ValueError, "PREFILL_KV_ONLY"):
            _use_prefill_kv_only(self.config)

    def test_fp8_projection_scales_survive_shard_and_tensor_selection(self):
        self.config.hidden_size = self.config.head_dim = 128
        quant = Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        )
        model = DeepseekV4ForCausalLMDSpark(self.config, quant_config=quant)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = SimpleNamespace(
            model_path=str(folder), revision=None, hf_config=self.config
        )
        weights = {
            "mtp.0.main_proj.weight": torch.ones(128, 256, dtype=torch.float8_e4m3fn),
            "mtp.0.main_norm.weight": torch.ones(128),
            "mtp.0.ffn.experts.0.w1.weight": torch.ones(4),
        }
        for i in range(2):
            weights[f"mtp.{i}.attn.wkv.weight"] = torch.ones(
                128, 128, dtype=torch.float8_e4m3fn
            )
            weights[f"mtp.{i}.attn.wkv.scale"] = torch.tensor([[float(i + 1)]])
            weights[f"mtp.{i}.attn.kv_norm.weight"] = torch.ones(128)
        save_file(weights, folder / "draft.safetensors")
        loader = DefaultModelLoader(LoadConfig(load_format="auto"))
        with self.assertRaisesRegex(ValueError, "main_proj.weight_scale_inv"):
            model.load_weights(loader._get_all_weights(config, model))
        scale = torch.tensor([[3.0, 4.0]])
        save_file({"mtp.0.main_proj.scale": scale}, folder / "scale.safetensors")
        model.load_weights(loader._get_all_weights(config, model))
        torch.testing.assert_close(model.stages[0].main_proj.weight_scale_inv, scale)
        for i, stage in enumerate(model.stages):
            torch.testing.assert_close(
                stage.self_attn.wkv.weight_scale_inv, weights[f"mtp.{i}.attn.wkv.scale"]
            )

    @torch.no_grad()
    def test_mixed_checkpoint_produces_the_same_kv_at_each_stage(self):
        model = DeepseekV4ForCausalLMDSpark(self.config)
        rng = torch.Generator().manual_seed(123)
        weights = {
            "mtp.0.main_proj.weight": torch.randn(16, 32, generator=rng),
            "mtp.0.main_norm.weight": torch.randn(16, generator=rng),
        }
        for i in range(2):
            weights[f"mtp.{i}.attn.wkv.weight"] = torch.randn(8, 16, generator=rng)
            weights[f"mtp.{i}.attn.kv_norm.weight"] = torch.randn(8, generator=rng)
        mixed = dict(weights)
        mixed["mtp.1.ffn.experts.0.w1.weight"] = torch.ones(4)
        mixed["mtp.0.attn.wo_a.weight"] = torch.ones(4)
        mixed["layers.0.attn.wkv.weight"] = torch.ones(4)
        self.assertEqual(
            {k for k in mixed if not model.is_unused_checkpoint_weight(k)}, set(weights)
        )
        with self.assertRaisesRegex(ValueError, "stages.1.self_attn.wkv.weight"):
            model.load_weights(
                (k, v) for k, v in mixed.items() if k != "mtp.1.attn.wkv.weight"
            )
        model.load_weights(mixed.items())
        model.post_load_weights()
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            sum(w.numel() for w in weights.values()),
        )

        hidden = torch.randn(3, 32, generator=rng)
        positions = torch.tensor([0, 7, 31])
        slots = torch.tensor([5, 3, 1])
        writes = []
        pool = SimpleNamespace(
            uniform_fp8=False,
            set_swa_key_buffer_radix_fused_norm_rope=lambda **kw: writes.append(kw),
        )
        model.write_target_hidden_kv(
            main_hidden=hidden, positions=positions, swa_loc=slots, pool=pool
        )
        projected = F.rms_norm(
            F.linear(hidden, weights["mtp.0.main_proj.weight"]),
            (16,),
            weights["mtp.0.main_norm.weight"],
            self.config.rms_norm_eps,
        )
        self.assertEqual([w["layer_id"] for w in writes], [0, 1])
        for i, write in enumerate(writes):
            torch.testing.assert_close(
                write["kv"], F.linear(projected, weights[f"mtp.{i}.attn.wkv.weight"])
            )
            torch.testing.assert_close(
                write["kv_weight"], weights[f"mtp.{i}.attn.kv_norm.weight"]
            )
            torch.testing.assert_close(write["positions"], positions)
            torch.testing.assert_close(write["swa_loc"], slots.int())
            angles = positions[:, None] * torch.tensor([1.0, 0.01])
            torch.testing.assert_close(
                write["freqs_cis"][positions],
                torch.polar(torch.ones_like(angles), angles),
            )


if __name__ == "__main__":
    unittest.main()
