"""EKA-1 native config, routing and checkpoint layout invariants."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_overrides.eka_v1 import _eka_v1_overrides
from sglang.srt.configs.eka_v1 import EkaV1Config
from sglang.srt.configs.linear_attn_model_registry import (
    get_linear_attn_config,
    get_linear_attn_spec_by_arch,
)
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_config, get_rope_config
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.eka_v1 import EkaV1ForCausalLM, EkaV1RotaryEmbedding, EkaV1Router
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestEkaV1(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_single_process_dist(cls)

    def setUp(self):
        super().setUp()
        self.enterContext(envs.SGLANG_MAMBA_SSM_DTYPE.override(None))
        self.enterContext(envs.SGLANG_MAMBA_CONV_DTYPE.override("bfloat16"))

    def test_native_checkpoint_config(self):
        arch = "EkaV1ForCausalLM"
        raw = {
            "architectures": [arch],
            "model_type": "eka_v1",
            "auto_map": {"AutoConfig": "configuration_eka.EkaV1Config"},
            "num_hidden_layers": 52,
            "rope_scaling": {
                "type": "yarn",
                "factor": 16,
                "original_max_position_embeddings": 4096,
            },
        }
        with tempfile.TemporaryDirectory() as path:
            Path(path, "config.json").write_text(json.dumps(raw))
            config = get_config(path, trust_remote_code=False)
        self.assertIsInstance(config, EkaV1Config)
        self.assertIs(ModelRegistry.resolve_model_cls(arch)[0], EkaV1ForCausalLM)
        spec = get_linear_attn_spec_by_arch(arch)
        self.assertIs(spec.config_class, type(config))
        self.assertIs(get_linear_attn_config(config)[0], spec)
        self.assertTrue(spec.support_mamba_cache_extra_buffer)
        restored = EkaV1Config.from_dict(config.to_dict())
        self.assertEqual(get_rope_config(restored)[1]["factor"], 16)
        self.assertEqual(restored.full_attention_layer_ids, [5, 12, 19, 26, 33, 42])
        self.assertEqual(restored.hybrid_override_pattern.count("E"), 23)
        self.assertEqual(restored.mamba_chunk_size, 128)
        params = restored.mamba2_cache_params
        self.assertEqual(len(params.layers), 23)
        self.assertEqual(params.dtype.temporal, torch.bfloat16)
        self.assertEqual(params.shape.temporal, (64, 64, 128))
        self.assertEqual(params.shape.conv, [(6144, 3)])
        self.assertEqual(restored.kv_lora_rank + restored.qk_rope_head_dim, 320)

    def test_incompatible_layer_layout(self):
        with self.assertRaisesRegex(ValueError, "num_hidden_layers"):
            EkaV1Config(hybrid_override_pattern="ME*", num_hidden_layers=4)
        with self.assertRaisesRegex(ValueError, "layer_types"):
            EkaV1Config(hybrid_override_pattern="ME", layer_types=["moe", "mamba"])

        with self.assertRaisesRegex(ValueError, "layers_block_type"):
            EkaV1Config(
                hybrid_override_pattern="ME", layers_block_type=["moe", "mamba"]
            )
        with self.assertRaisesRegex(ValueError, "chunk size"):
            EkaV1Config(mamba_chunk_size=256)

    def test_minimal_config_round_trip(self):
        config = EkaV1Config(hybrid_override_pattern="ME*")
        restored = EkaV1Config.from_dict(config.to_dict())
        self.assertEqual(restored.hybrid_override_pattern, "ME*")
        self.assertEqual(get_rope_config(restored)[1]["factor"], 16)
        self.assertEqual(restored.pad_token_id, 3)

    def test_backend_selection(self):
        cfg = EkaV1Config(dtype="bfloat16")
        args = ServerArgs(model_path="unused", dtype="bfloat16")
        self.assertEqual(
            _eka_v1_overrides(args, cfg),
            {"attention_backend": "triton", "moe_runner_backend": "triton"},
        )
        for option in (
            {"tp_size": 2},
            {"ep_size": 2},
            {"enable_paged_experts": True},
            {"dtype": "float16"},
            {"decode_attention_backend": "flashinfer"},
            {"kv_cache_dtype": "fp8_e4m3"},
            {"mamba_ssm_dtype": "float32"},
            {"speculative_algorithm": "EAGLE"},
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                _eka_v1_overrides(ServerArgs(model_path="unused", **option), cfg)

    def test_effective_weight_dtype(self):
        """Auto dtype and the legacy CUDA fallback can select FP16."""
        args = ServerArgs(model_path="unused")
        with self.assertRaisesRegex(ValueError, "BF16"):
            _eka_v1_overrides(args, EkaV1Config(dtype="float16"))
        with (
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            self.assertRaisesRegex(ValueError, "BF16"),
        ):
            _eka_v1_overrides(
                ServerArgs(model_path="unused", device="cuda", dtype="bfloat16"),
                EkaV1Config(dtype="bfloat16"),
            )

    def test_recurrent_cache_dtype_precedence(self):
        config = EkaV1Config(dtype="bfloat16")
        for env, cli, valid in (
            ("bfloat16", None, True),
            ("float32", None, False),
            ("float16", None, False),
            ("float32", "bfloat16", True),
            ("bfloat16", "float32", False),
        ):
            args = ServerArgs(model_path="unused", mamba_ssm_dtype=cli)
            with (
                self.subTest(env=env, cli=cli),
                envs.SGLANG_MAMBA_SSM_DTYPE.override(env),
            ):
                if valid:
                    _eka_v1_overrides(args, config)
                else:
                    with self.assertRaisesRegex(ValueError, "BF16"):
                        _eka_v1_overrides(args, config)

        config.mamba_ssm_dtype = "float32"
        with (
            envs.SGLANG_MAMBA_SSM_DTYPE.override(None),
            self.assertRaisesRegex(ValueError, "BF16"),
        ):
            _eka_v1_overrides(ServerArgs(model_path="unused"), config)

    def test_convolution_cache_dtype(self):
        """The SSM dtype flag cannot override the convolution cache dtype."""
        config = EkaV1Config(dtype="bfloat16")
        for dtype in ("float16", "float32"):
            for cli in (None, "bfloat16"):
                args = ServerArgs(model_path="unused", mamba_ssm_dtype=cli)
                with (
                    self.subTest(dtype=dtype, cli=cli),
                    envs.SGLANG_MAMBA_CONV_DTYPE.override(dtype),
                    self.assertRaisesRegex(ValueError, "SGLANG_MAMBA_CONV_DTYPE"),
                ):
                    _eka_v1_overrides(args, config)

    @torch.no_grad()
    def test_correction_bias_selects_but_does_not_weight(self):
        router = EkaV1Router(
            EkaV1Config(hidden_size=1, n_routed_experts=3, num_experts_per_tok=2)
        )
        router.weight.copy_(torch.tensor([[0.0], [2.0], [-1.0]]))
        router.e_score_correction_bias.copy_(torch.tensor([0.0, 0.0, 1.0]))
        out = router(torch.ones(1, 1, dtype=torch.bfloat16))
        self.assertEqual(out.router_logits.dtype, torch.float32)
        self.assertEqual(out.topk_ids.tolist(), [[2, 1]])
        expected = torch.tensor([[-1.0, 2.0]]).sigmoid()
        torch.testing.assert_close(out.topk_weights, 2.5 * expected / expected.sum())

        router.top_k = 1
        out = router(torch.ones(1, 1, dtype=torch.bfloat16))
        torch.testing.assert_close(out.topk_weights, 2.5 * expected[:, :1])

    def test_rotary_interleaved_coordinates(self):
        # Distinct frequencies expose rounding each BF16 product before subtraction.
        rotary = EkaV1RotaryEmbedding(
            torch.tensor([[1, 1, 0, 0], [0.6, 0.8, 0.8, 0.6]])
        )
        query = torch.arange(1, 9, dtype=torch.bfloat16).view(1, 2, 4).expand(2, -1, -1)
        q, k = rotary(torch.tensor([1, 0]), query, query[:, :1])
        expected = torch.tensor(
            [
                [[-1, 0, 2, 5], [-1.8125, 0.78125, 7.625, 10.625]],
                [[1, 3, 2, 4], [5, 7, 6, 8]],
            ],
            dtype=torch.bfloat16,
        )
        torch.testing.assert_close(q, expected, atol=0, rtol=0)
        torch.testing.assert_close(k, expected[:, :1], atol=0, rtol=0)

    def test_split_checkpoint_loading(self):
        config = EkaV1Config(
            hybrid_override_pattern="ME*",
            hidden_size=128,
            vocab_size=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=128,
            n_routed_experts=8,
            moe_intermediate_size=128,
            moe_latent_size=128,
            mamba_num_heads=8,
            mamba_num_groups=1,
        )
        with (
            get_context().override_server_args(
                device="cpu",
                tp_size=1,
                moe_runner_backend="triton",
                attention_backend="triton",
            ),
            # CPU-only CI has no accelerator or optional vLLM rotary kernel.
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
            set_default_torch_dtype(torch.bfloat16),
        ):
            model = EkaV1ForCausalLM(config)
        views = model._checkpoint_views()
        tensors = {
            name: torch.full_like(
                view,
                i,
                dtype=torch.float32
                if name.endswith("e_score_correction_bias")
                else torch.bfloat16,
            )
            for i, (name, view) in enumerate(views.items())
        }
        mamba = "model.decoder.layers.0.mixer."
        mlp = "model.decoder.layers.1.mlp."
        expert = mlp + "experts.7."
        attention = "model.decoder.layers.2.self_attention."
        # Pin these checkpoint inputs independently of the loader's views.
        for name, shape, value in (
            (mlp + "fc1_latent_norm.weight", (128,), -1),
            (mlp + "fc2_latent_norm.weight", (128,), -2),
            (attention + "linear_q_down_proj.weight", (512, 128), -3),
            (attention + "linear_kv_down_proj.weight", (320, 128), -4),
            (mamba + "conv1d.weight.B", (128, 1, 4), -5),
            (mamba + "conv1d.weight.C", (128, 1, 4), -6),
            (mlp + "shared_experts.linear_fc2.weight", (128, 256), -7),
        ):
            tensors[name] = torch.full(shape, value, dtype=torch.bfloat16)
        kv = torch.arange(512 * 256, dtype=torch.int64).remainder(251).bfloat16()
        tensors[attention + "linear_kv_up_proj.weight"] = kv.view(512, 256)
        tensors[mamba + "A_log"].zero_()
        tensors["mtp.layers.0.eh_proj.weight"] = torch.zeros(1)
        model.load_weights(reversed(tensors.items()))
        mixer = model.model.layers[0].mixer
        self.assertTrue((mixer.A == -1).all())
        self.assertTrue((mixer.conv1d.weight[512:640] == -5).all())
        self.assertTrue((mixer.conv1d.weight[640:] == -6).all())
        expected = torch.cat(
            [
                tensors[mamba + "in_proj.weight." + part]
                for part in ("z", "x", "B", "C", "dt")
            ]
        )
        torch.testing.assert_close(mixer.in_proj.weight, expected)
        expected = torch.cat(
            [
                tensors[expert + f"linear_fc1.{part}_proj.weight"]
                for part in ("gate", "up")
            ]
        )
        moe = model.model.layers[1].mlp
        self.assertTrue((moe.shared_down.weight == -7).all())
        torch.testing.assert_close(moe.experts.w13_weight[7], expected)
        torch.testing.assert_close(
            moe.fc1_latent_norm.weight, tensors[mlp + "fc1_latent_norm.weight"]
        )
        torch.testing.assert_close(
            moe.fc2_latent_norm.weight, tensors[mlp + "fc2_latent_norm.weight"]
        )
        attn = model.model.layers[2].self_attn
        for options in ({"gate": kv}, {"key_value_num_tokens": 1}):
            with self.assertRaisesRegex(ValueError, "gated or one-shot"):
                attn.forward_normal_core(kv, kv, kv, None, **options)
        key, value = kv.view(2, 2, 128, 256).unbind(1)
        torch.testing.assert_close(attn.w_kc, key)
        torch.testing.assert_close(attn.w_vc, value.transpose(1, 2))
        self.assertIn("EKA-1", _unsupported_derived_weight_cache_error(model))
        fused = attn.fused_qkv_a_proj_with_mqa.weight
        torch.testing.assert_close(
            fused[:512], tensors[attention + "linear_q_down_proj.weight"]
        )
        torch.testing.assert_close(
            fused[512:], tensors[attention + "linear_kv_down_proj.weight"]
        )
        name = expert + "linear_fc2.weight"
        item = (name, tensors.pop(name))
        with self.assertRaisesRegex(ValueError, "Missing"):
            model.load_weights(tensors.items())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            model.load_weights([item, item])
        with self.assertRaisesRegex(ValueError, "expected"):
            model.load_weights([(name, item[1].float())])
        with self.assertRaisesRegex(ValueError, "expected"):
            model.load_weights([(name, item[1][:1])])


if __name__ == "__main__":
    unittest.main()
