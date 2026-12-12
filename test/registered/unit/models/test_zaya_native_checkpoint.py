import contextlib
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import sglang.srt.models.zaya as zaya_mod
from sglang.srt.arg_groups.overrides import _zaya_overrides
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.zaya import ZayaConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp8MoEMethod
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_loader.loader import ShardedStateLoader
from sglang.srt.models.zaya import (
    ZayaForCausalLM,
    _native_weights_to_legacy,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestZayaNativeConfigAndWeights(CustomTestCase):
    def test_native_8b_and_76b_config_swa_and_remapper(self):
        cfg8 = ZayaConfig(
            hidden_size=2048,
            moe_intermediate_size=1024,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=128,
            num_experts=16,
            num_experts_per_tok=1,
            layer_types=["hybrid", "hybrid"],
            lm_head_bias=True,
        )
        self.assertEqual(cfg8.checkpoint_format, "native")
        self.assertEqual(cfg8.num_hidden_layers, 4)
        self.assertTrue(cfg8.lm_head_bias)
        self.assertIsNotNone(cfg8.mamba2_cache_params)
        self.assertEqual(cfg8.mamba2_cache_params.layers, [0, 2])

        cfg76 = ZayaConfig(
            layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid"],
            sliding_window=4096,
            moe_intermediate_size=4096,
            num_hidden_layers=3,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=4096,
            num_experts=24,
            num_experts_per_tok=1,
            rope_parameters={
                "hybrid": {
                    "partial_rotary_factor": 0.5,
                    "rope_theta": 5000000,
                    "rope_type": "default",
                },
                "hybrid_sliding": {
                    "partial_rotary_factor": 0.5,
                    "rope_theta": 10000,
                    "rope_type": "default",
                },
            },
        )
        self.assertEqual(cfg76.get_attention_sliding_window_size(), 4095)
        self.assertEqual(cfg76.swa_rotary_base, 10000.0)
        self.assertEqual(cfg76.rope_theta, 5000000.0)
        self.assertEqual(cfg76.swa_attention_layer_ids, [0, 2])

        gate_up = torch.randn(2, 8, 4)
        down = torch.randn(2, 4, 4)
        mapped = dict(
            _native_weights_to_legacy(
                [
                    ("model.embed_tokens.weight", torch.ones(4, 4)),
                    ("model.norm.weight", torch.ones(4)),
                    (
                        "model.layers.0.self_attn.qkv_proj.q_proj.weight",
                        torch.ones(4, 4),
                    ),
                    ("model.layers.0.mlp.experts.gate_up_proj", gate_up),
                    ("model.layers.0.mlp.experts.down_proj", down),
                    ("lm_head.bias", torch.ones(4)),
                ],
                num_native_layers=1,
                num_experts=2,
            )
        )
        self.assertIn("model.final_norm.weight", mapped)
        self.assertIn("model.layers.0.self_attn.qkv.linear_q.weight", mapped)
        self.assertIn(
            "model.layers.1.zaya_block.experts.local_experts.0.linear_fc1.weight",
            mapped,
        )
        self.assertTrue(
            torch.equal(
                mapped[
                    "model.layers.1.zaya_block.experts.local_experts.0.linear_fc1.weight"
                ],
                gate_up[0],
            )
        )
        self.assertTrue(
            torch.equal(
                mapped[
                    "model.layers.1.zaya_block.experts.local_experts.1.linear_fc2.weight"
                ],
                down[1],
            )
        )
        self.assertIn("lm_head.bias", mapped)

    def test_lm_head_bias_override_padded_rollback_and_dummy_install(self):
        class _NoopModule(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

        init_single_process_dist()
        ctx_ov = get_context().override_server_args(tp_size=1)
        ctx_ov.install()
        try:
            with (
                patch.object(zaya_mod, "get_moe_impl_class", return_value=_NoopModule),
                patch.object(zaya_mod, "get_rope", return_value=_NoopModule()),
            ):
                cfg = ZayaConfig(
                    hidden_size=16,
                    moe_intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    vocab_size=32,
                    num_experts=2,
                    num_experts_per_tok=1,
                    router_hidden_size=8,
                    layer_types=["hybrid"],
                    lm_head_bias=True,
                    tie_word_embeddings=False,
                )
                model = ZayaForCausalLM(cfg)
            self.assertIsNotNone(model.lm_head.bias)
            model.lm_head.weight.data.zero_()
            model.lm_head.bias.data.fill_(2.5)
            logits = model.logits_processor._compute_lm_head(
                torch.zeros(2, 16), model.lm_head
            )
            self.assertTrue(torch.allclose(logits, torch.full_like(logits, 2.5)))
            out_buf = torch.empty_like(logits)
            out_res = model.logits_processor._compute_lm_head(
                torch.zeros(2, 16), model.lm_head, out=out_buf
            )
            self.assertIs(out_res, out_buf)
            self.assertTrue(torch.allclose(out_buf, torch.full_like(out_buf, 2.5)))
            ov = _zaya_overrides(ServerArgs(model_path="dummy", pp_size=1), cfg)
            self.assertEqual(ov, {})
            with self.assertRaises(ValueError):
                _zaya_overrides(ServerArgs(model_path="dummy", pp_size=2), cfg)
        finally:
            ctx_ov.restore()

        class _TwoParamModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.tensor([2.0]))
                self.b = torch.nn.Parameter(torch.tensor([3.0, 3.0]))

            def load_weights(self, weights):
                for name, value in weights:
                    target = self.get_parameter(name)
                    if value.shape != target.shape:
                        raise ValueError("unexpected weight shape " + name)
                    target.data.copy_(value)

        with tempfile.TemporaryDirectory() as tmp_dir:
            orig_dir = os.path.join(tmp_dir, "orig_st")
            bad_dir = os.path.join(tmp_dir, "bad_pt")
            padded_dir = os.path.join(tmp_dir, "padded_sharded")
            for d in (orig_dir, bad_dir, padded_dir):
                os.makedirs(d)
            save_file(
                {"a": torch.tensor([2.0]), "b": torch.tensor([3.0, 3.0])},
                os.path.join(orig_dir, "model.safetensors"),
            )
            torch.save(
                {"a": torch.tensor([7.0]), "b": torch.tensor([8.0])},
                os.path.join(bad_dir, "weights.pt"),
            )

            # Padded ModelOpt FP8 Triton MoE reload restores both halves cleanly and skips vision keys.
            src_w13 = torch.arange(2 * 464 * 8, dtype=torch.float32).reshape(2, 464, 8)
            save_file(
                {"experts.w13_weight": src_w13, "vision_tower.proj": torch.ones(4)},
                os.path.join(padded_dir, "model-rank-0-part-0.safetensors"),
            )

            class _FakeTritonBackend:
                def is_triton(self):
                    return True

            class _FakeModelOptMethod(ModelOptFp8MoEMethod):
                def __init__(self):
                    pass

                def get_moe_runner_backend(self, module):
                    return _FakeTritonBackend()

            class _PaddedExperts(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w13_weight = torch.nn.Parameter(
                        torch.full((2, 480, 8), -9.0, dtype=torch.float32)
                    )
                    self.quant_method = _FakeModelOptMethod()
                    self.moe_runner_config = SimpleNamespace(is_gated=True)

            class _PaddedModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.experts = _PaddedExperts()

            padded_model = _PaddedModel()
            ShardedStateLoader(LoadConfig(load_format="sharded_state")).reload_weights(
                padded_model,
                SimpleNamespace(
                    model_path=padded_dir,
                    revision=None,
                    dtype=torch.float32,
                    hf_config=SimpleNamespace(),
                    quantization=None,
                    is_lm_only=True,
                ),
            )
            dst = padded_model.experts.w13_weight.data
            self.assertTrue(torch.equal(dst[:, :232, :], src_w13[:, :232, :]))
            self.assertTrue(torch.equal(dst[:, 240:472, :], src_w13[:, 232:, :]))
            self.assertTrue(torch.all(dst[:, 232:240, :] == 0))
            self.assertTrue(torch.all(dst[:, 472:, :] == 0))

            # First disk install onto a dummy-loaded runner succeeds, and a failed update marks the model invalid.
            dummy_model = _TwoParamModel()
            dummy_model.a.data.fill_(1.0)
            dummy_model.b.data.fill_(1.0)
            dummy_cfg = SimpleNamespace(
                model_path=orig_dir,
                revision=None,
                dtype=torch.float32,
                hf_config=SimpleNamespace(),
                quantization=None,
                is_lm_only=False,
            )
            dummy_runner = SimpleNamespace(
                get_model=lambda: dummy_model,
                _assert_weight_cache_inactive=lambda _op: None,
                weight_scope=contextlib.nullcontext,
                model_config=dummy_cfg,
                device="cpu",
                gpu_id=0,
                get_model_runner=lambda: SimpleNamespace(
                    load_config=LoadConfig(load_format="dummy")
                ),
                update_model_fields=lambda *a, **kw: None,
            )
            ok_install, _ = WeightUpdater.update_weights_from_disk(
                dummy_runner, orig_dir, "safetensors"
            )
            self.assertTrue(ok_install)
            self.assertEqual(dummy_model.a.tolist(), [2.0])
            self.assertEqual(dummy_model.b.tolist(), [3.0, 3.0])
            ok_fail, _ = WeightUpdater.update_weights_from_disk(
                dummy_runner, bad_dir, "pt"
            )
            self.assertFalse(ok_fail)
            self.assertIsNotNone(dummy_model._weights_invalid_error)


if __name__ == "__main__":
    unittest.main()
