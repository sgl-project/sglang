"""Model-owned MTP checkpoint selection and full-load validation."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _without_weights(model_class, **config):
    model = model_class.__new__(model_class)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(**config)
    return model


class TestQwenCheckpointSelection(CustomTestCase):
    def test_qwen3_moe_main_and_draft_filter_their_own_weights(self):
        from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
        from sglang.srt.models.qwen3_moe_mtp import Qwen3MoeForCausalLMMTP

        main = _without_weights(Qwen3MoeForCausalLM)
        draft = _without_weights(Qwen3MoeForCausalLMMTP)
        for name, main_unused, draft_unused in (
            ("model.layers.0.mlp.gate_proj.weight", False, True),
            ("mtp.layers.0.mlp.gate_proj.weight", True, False),
            ("mtp.fc.weight", True, False),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(main.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(draft.is_unused_checkpoint_weight(name), draft_unused)

    def test_qwen4_main_skips_draft_weights_without_skipping_vision_shards(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        main = _without_weights(Qwen4ExpForConditionalGeneration)
        main.language_model_only = True
        draft = _without_weights(Qwen4ExpForCausalLMMTP)
        for name, main_unused, draft_unused in (
            ("model.language_model.layers.0.self_attn.q_proj.weight", False, True),
            ("mtp.layers.0.self_attn.q_proj.weight", True, False),
            ("model.language_model.embed_tokens.weight", False, False),
            ("model.visual.blocks.0.attn.qkv.weight", False, True),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(main.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(draft.is_unused_checkpoint_weight(name), draft_unused)

    def test_qwen35_main_and_draft_use_distinct_rules(self):
        from sglang.srt.models.qwen3_5 import (
            Qwen3_5ForCausalLM,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForCausalLM,
            Qwen3_5MoeForConditionalGeneration,
        )
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.models.qwen3_5_text import (
            Qwen3_5ForCausalLM as Qwen3_5TextForCausalLM,
        )

        cases = [
            ("model.layers.0.self_attn.q_proj.weight", False, True),
            ("mtp.layers.0.self_attn.q_proj.weight", True, False),
            ("mtp.layers.0.mlp.experts.0.up_proj.weight_scale", True, False),
            ("mtp.fc.weight", True, False),
            ("model.embed_tokens.weight", False, False),
            ("model.language_model.embed_tokens.weight", False, False),
            ("lm_head.weight", False, True),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ]
        for cls in (
            Qwen3_5ForCausalLM,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForCausalLM,
            Qwen3_5MoeForConditionalGeneration,
            Qwen3_5TextForCausalLM,
        ):
            main = _without_weights(cls)
            draft = _without_weights(Qwen3_5ForCausalLMMTP)
            for name, main_unused, draft_unused in cases:
                with self.subTest(model=cls.__name__, name=name):
                    self.assertEqual(
                        main.is_unused_checkpoint_weight(name), main_unused
                    )
                    self.assertEqual(
                        draft.is_unused_checkpoint_weight(name), draft_unused
                    )

    def test_qwen_next_does_not_inherit_qwen35_embedding_exception(self):
        from sglang.srt.models.qwen3_next import Qwen3NextForCausalLM
        from sglang.srt.models.qwen3_next_mtp import Qwen3NextForCausalLMMTP

        main = _without_weights(Qwen3NextForCausalLM)
        draft = _without_weights(Qwen3NextForCausalLMMTP)
        for name, main_unused, draft_unused in (
            ("model.embed_tokens.weight", False, True),
            ("model.layers.0.mlp.up_proj.weight", False, True),
            ("mtp.pre_fc_norm_embedding.weight", True, False),
            ("mtp.layers.0.mlp.up_proj.weight_scale", True, False),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(main.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(draft.is_unused_checkpoint_weight(name), draft_unused)


class TestQwenMtpWeightLoadValidation(CustomTestCase):
    _TINY_CFG = dict(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        max_position_embeddings=32,
        partial_rotary_factor=1.0,
        # Pure-PyTorch RoPE avoids platform-specific rotary kernels on CPU.
        rope_scaling=dict(
            rope_type="longrope",
            short_factor=[1.0] * 4,
            long_factor=[1.0] * 4,
            factor=1.0,
            original_max_position_embeddings=32,
        ),
    )

    @classmethod
    def setUpClass(cls):
        from sglang.test.layer_ut_utils import setup_single_process_dist

        super().setUpClass()
        setup_single_process_dist(cls)

    def setUp(self):
        from sglang.srt.runtime_context import get_context, get_flags

        super().setUp()
        self.enterContext(get_context().override_server_args(device="cpu"))
        self.enterContext(
            get_flags().moe.override(a2a_backend=None, runner_backend=None)
        )
        self.enterContext(torch.device("cpu"))

    @staticmethod
    def _checkpoint(model):
        for name, param in model.named_parameters():
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                continue
            key = "mtp." + name.removeprefix("model.")
            weight = torch.ones_like(param)
            if name.endswith((".qkv_proj.weight", ".gate_up_proj.weight")):
                layer = model.get_submodule(name.removesuffix(".weight"))
                prefix, proj, _ = key.rsplit(".", 2)
                parts = ("q", "k", "v") if proj == "qkv_proj" else ("gate", "up")
                for part, shard in zip(parts, weight.split(layer.output_sizes)):
                    yield f"{prefix}.{part}_proj.weight", shard
            elif name.endswith((".w13_weight", ".w2_weight")):
                prefix, leaf = key.rsplit(".", 1)
                parts = ("gate", "up") if leaf == "w13_weight" else ("down",)
                for i, expert in enumerate(weight):
                    for part, shard in zip(parts, expert.chunk(len(parts))):
                        yield f"{prefix}.{i}.{part}_proj.weight", shard
            else:
                yield key, weight

    @classmethod
    def _cases(cls):
        from transformers import Qwen3MoeConfig

        from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
        from sglang.srt.configs.qwen3_next import Qwen3NextConfig
        from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.models.qwen3_moe_mtp import Qwen3MoeForCausalLMMTP
        from sglang.srt.models.qwen3_next_mtp import Qwen3NextForCausalLMMTP
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        t = cls._TINY_CFG
        return (
            (Qwen3_5ForCausalLMMTP, Qwen3_5TextConfig(**t), "fc.weight"),
            (
                Qwen4ExpForCausalLMMTP,
                Qwen4ExpTextConfig(**t, hc_count=2, hc_lowrank=8),
                "fc_embedding.weight",
            ),
            (Qwen3NextForCausalLMMTP, Qwen3NextConfig(**t), "model.norm.weight"),
            (
                Qwen3MoeForCausalLMMTP,
                Qwen3MoeConfig(**t),
                "pre_fc_norm_hidden.weight",
            ),
        )

    def test_full_and_partial_loads(self):
        """Full loads reject missing MTP weights/shards while partial updates pass."""
        from sglang.srt.model_loader.loader import _load_validated_weights
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP

        for cls, config, omitted in self._cases():
            with self.subTest(model=cls.__name__):
                # __new__ stubs (skipping __init__) must not raise AttributeError.
                stub = _without_weights(cls, num_experts=2)
                stub.num_fused_shared_experts = 0
                stub.enable_shared_expert_fusion = False
                self.assertEqual(stub.load_weights(()), set())

                model = cls(config)
                embedding = torch.zeros(config.vocab_size, config.hidden_size)
                with self.assertRaisesRegex(ValueError, cls.__name__):
                    _load_validated_weights(
                        model, [("model.embed_tokens.weight", embedding)]
                    )
                if cls is Qwen3_5ForCausalLMMTP:
                    skipped = [
                        ("mtp.unused.weight", torch.empty(0)),
                        ("mtp.layers.1.mlp.experts.0.up_proj.weight", torch.empty(0)),
                    ]
                    self.assertEqual(model.load_weights(skipped), set())

                weights = dict(self._checkpoint(model))
                _load_validated_weights(model, weights.items())

                q_key = next(k for k in weights if k.endswith(".q_proj.weight"))
                with self.assertRaisesRegex(ValueError, "qkv_proj.weight"):
                    _load_validated_weights(
                        model, [(k, v) for k, v in weights.items() if k != q_key]
                    )

                expert1_keys = {k for k in weights if ".experts.1." in k}
                if expert1_keys:
                    with self.assertRaisesRegex(ValueError, "w13_weight"):
                        _load_validated_weights(
                            model,
                            [
                                (k, v)
                                for k, v in weights.items()
                                if k not in expert1_keys
                            ],
                        )

                key = "mtp." + omitted.removeprefix("model.")
                update = torch.zeros_like(weights.pop(key))
                with self.assertRaisesRegex(ValueError, omitted):
                    _load_validated_weights(model, weights.items())

                if cls is Qwen3_5ForCausalLMMTP:
                    _load_validated_weights(
                        model, [(key, update)], validate_complete=False
                    )
                    torch.testing.assert_close(model.get_parameter(omitted), update)

    def test_qwen3_5_moe_fused_routed_and_fused_shared_experts(self):
        """Fused 3D routed experts + fused shared expert slot validate both halves."""
        from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.model_loader.loader import _load_validated_weights
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.runtime_context import get_model

        config = Qwen3_5MoeTextConfig(**self._TINY_CFG)
        shared_cfg = SharedExpertsConfig(
            num_fused_shared_experts=1, appended_by_layer=True
        )
        with get_model().override(shared_experts=shared_cfg):
            model = Qwen3_5ForCausalLMMTP(config)
            raw = dict(self._checkpoint(model))
            hf = {k: v for k, v in raw.items() if ".mlp.experts." not in k}
            p = "mtp.layers.0.mlp"
            hf[f"{p}.experts.gate_up_proj"] = torch.stack(
                [
                    torch.cat(
                        (
                            raw[f"{p}.experts.{e}.gate_proj.weight"],
                            raw[f"{p}.experts.{e}.up_proj.weight"],
                        ),
                        dim=0,
                    )
                    for e in range(config.num_experts)
                ]
            )
            hf[f"{p}.experts.down_proj"] = torch.stack(
                [
                    raw[f"{p}.experts.{e}.down_proj.weight"]
                    for e in range(config.num_experts)
                ]
            )
            for proj in ("gate", "up", "down"):
                hf[f"{p}.shared_expert.{proj}_proj.weight"] = raw[
                    f"{p}.experts.{config.num_experts}.{proj}_proj.weight"
                ]

            _load_validated_weights(model, hf.items())
            with self.assertRaisesRegex(
                ValueError, "w13_weight.*w2_weight|w2_weight.*w13_weight"
            ):
                _load_validated_weights(
                    Qwen3_5ForCausalLMMTP(config),
                    [(k, v) for k, v in hf.items() if ".shared_expert." not in k],
                )
            with self.assertRaisesRegex(ValueError, "w13_weight"):
                _load_validated_weights(
                    Qwen3_5ForCausalLMMTP(config),
                    [
                        (k, v)
                        for k, v in hf.items()
                        if k != f"{p}.shared_expert.gate_proj.weight"
                    ],
                )

    def test_online_reload_state_machine(self):
        """Target-only reloads keep MTP; partial/mid-load failures fail closed."""
        from sglang.srt.model_loader.loader import (
            _load_validated_weights,
            _mark_full_weight_load_complete,
        )

        for cls, config, omitted in self._cases():
            with self.subTest(model=cls.__name__):
                # 1) Non-load_weights cold loaders mark readiness; 0-mtp reload passes.
                model = cls(config)
                model.get_parameter(omitted).data.fill_(3.0)
                _mark_full_weight_load_complete(model)
                orig_param = model.get_parameter(omitted).clone()
                new_embed = torch.full((config.vocab_size, config.hidden_size), 7.0)
                _load_validated_weights(
                    model, [("model.embed_tokens.weight", new_embed)]
                )
                torch.testing.assert_close(model.get_parameter(omitted), orig_param)
                if not model.is_unused_checkpoint_weight("model.embed_tokens.weight"):
                    torch.testing.assert_close(
                        model.model.embed_tokens.weight, new_embed
                    )

                # 2) Single-shard mtp.* reload fails and blocks target-only rollback.
                weights = dict(self._checkpoint(model))
                q_key = next(k for k in weights if k.endswith(".q_proj.weight"))
                with self.assertRaisesRegex(ValueError, "required MTP weights"):
                    _load_validated_weights(model, [(q_key, weights[q_key])])
                self.assertTrue(
                    any("qkv_proj" in n for n in model._last_incomplete_params)
                )
                with self.assertRaises(ValueError):
                    _load_validated_weights(
                        model, [("model.embed_tokens.weight", new_embed)]
                    )

                # 3) Mid-load_weights exception after writing MTP param resets ready.
                _load_validated_weights(model, weights.items())
                omitted_key = "mtp." + omitted.removeprefix("model.")
                dirty = torch.full_like(weights[omitted_key], 99.0)
                with self.assertRaises(AssertionError):
                    _load_validated_weights(
                        model,
                        [(omitted_key, dirty), (omitted_key, torch.empty(0))],
                    )
                self.assertFalse(model._has_loaded_mtp_weights)
                with self.assertRaises(ValueError):
                    _load_validated_weights(
                        model, [("model.embed_tokens.weight", new_embed)]
                    )


if __name__ == "__main__":
    unittest.main()
