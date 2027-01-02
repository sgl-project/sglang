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
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.models.zaya import (
    ZayaForCausalLM,
    _native_weights_to_legacy,
)
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestZayaNativeConfigAndWeights(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_single_process_dist(cls)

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

    def test_lm_head_bias_and_parallelism(self):
        class _NoopModule(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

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
            self.assertTrue(
                model.is_unused_checkpoint_weight("diffusion_markov_head.w1")
            )
            self.assertFalse(
                model.is_unused_checkpoint_weight("model.embed_tokens.weight")
            )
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
            args = ServerArgs(model_path="dummy", pp_size=1)
            with override_platform(is_sm100=False):
                self.assertEqual(_zaya_overrides(args, cfg), {})
            with override_platform(is_sm100=True):
                self.assertEqual(
                    _zaya_overrides(args, cfg), {"attention_backend": "triton"}
                )
                args.attention_backend = "fa4"
                with self.assertRaisesRegex(ValueError, "page size 1"):
                    _zaya_overrides(args, cfg)
            with self.assertRaises(ValueError):
                _zaya_overrides(ServerArgs(model_path="dummy", pp_size=2), cfg)
        finally:
            ctx_ov.restore()

    def test_disk_install_and_filtered_rollback(self):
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
            for d in (orig_dir, bad_dir):
                os.makedirs(d)
            save_file(
                {"a": torch.tensor([2.0]), "b": torch.tensor([3.0, 3.0])},
                os.path.join(orig_dir, "model.safetensors"),
            )
            torch.save(
                {"a": torch.tensor([7.0]), "b": torch.tensor([8.0])},
                os.path.join(bad_dir, "weights.pt"),
            )

            runner = SimpleNamespace(load_config=LoadConfig(load_format="dummy"))

            def update_model_fields(model, *, load_config, **kwargs):
                runner.load_config = load_config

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
                get_model_runner=lambda: runner,
                update_model_fields=update_model_fields,
            )
            update = WeightUpdater.update_weights_from_disk
            ok, message = update(dummy_runner, bad_dir, "pt")
            self.assertFalse(ok)
            self.assertIn("no disk rollback image", message)
            self.assertTrue(dummy_model._weights_invalid_error)

            ok, message = update(dummy_runner, orig_dir, "safetensors")
            self.assertTrue(ok, message)
            self.assertIsNone(dummy_model._weights_invalid_error)
            self.assertEqual(dummy_model.a.tolist(), [2.0])
            self.assertEqual(dummy_model.b.tolist(), [3.0, 3.0])
            # The bad .pt file overwrites a before failing on b. The old
            # safetensors loader must be used to undo the partial write.
            for previous_error in (None, "earlier failure"):
                dummy_model._weights_invalid_error = previous_error
                ok, message = update(
                    dummy_runner,
                    bad_dir,
                    "pt",
                    weight_name_filter=lambda name: name in {"a", "b"},
                )
                self.assertFalse(ok)
                self.assertIn("Rolled back", message)
                self.assertEqual(dummy_cfg.model_path, orig_dir)
                self.assertEqual(dummy_model.a.tolist(), [2.0])
                self.assertEqual(dummy_model.b.tolist(), [3.0, 3.0])
                self.assertEqual(dummy_model._weights_invalid_error, previous_error)


class TestZayaDiffusionLogits(CustomTestCase):
    @torch.no_grad()
    def test_padded_attn_tp_vocab(self):
        """Diffusion logits must cover the unpadded vocabulary even for zero rows."""
        cfg = ZayaConfig(
            vocab_size=63,
            hidden_size=2,
            tie_word_embeddings=False,
            tidar={"markov_rank": 1},
        )

        def all_gather(out, local):
            torch.cat((local, -local), dim=0, out=out)

        group = SimpleNamespace(
            world_size=2, cpu_group=None, all_gather_into_tensor=all_gather
        )
        with (
            published_topology(tp_size=2, enable_dp_lm_head=True),
            get_parallel().override(
                pp_group=SimpleNamespace(is_last_rank=True), attn_tp_group=group
            ),
            patch.object(zaya_mod, "ZayaModel", torch.nn.Identity),
        ):
            model = ZayaForCausalLM(cfg)
            lp = model.logits_processor
            lp.logit_scale = 0.5
            head = model.diffusion_output_layer.bfloat16()
            head.weight.copy_(torch.arange(head.weight.numel()).view_as(head.weight))
            hidden = torch.eye(cfg.hidden_size, dtype=torch.bfloat16)
            full_weight = torch.cat((head.weight, -head.weight))[: cfg.vocab_size]
            expected = full_weight.T * lp.logit_scale

            with patch.object(lp, "_casts_gathered_shards", return_value=True):
                for rows in (2, 0):
                    with self.subTest(rows=rows):
                        torch.testing.assert_close(
                            model.compute_diffusion_logits(hidden[:rows]),
                            expected[:rows].float(),
                        )

            lp.final_logit_softcapping = 10.0
            torch.testing.assert_close(model.compute_diffusion_logits(hidden), expected)
            torch.testing.assert_close(
                model._project_vocab_head(hidden, head, apply_softcap=True),
                10.0 * torch.tanh(expected.float() / 10.0),
            )


if __name__ == "__main__":
    unittest.main()
