"""Unit tests for ByteDance Ouro looped language model support."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.ouro import OuroConfig
from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    _get_loop_num,
    compute_attention_and_moe_layers,
    resolve_layer_indices,
)
from sglang.srt.models.ouro import OuroForCausalLM, _select_exit_step_hidden
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase


def _make_tiny_ouro_config(**overrides) -> OuroConfig:
    defaults = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "total_ut_steps": 4,
        "early_exit_threshold": 1.0,
        "tie_word_embeddings": False,
        "architectures": ["OuroForCausalLM"],
    }
    defaults.update(overrides)
    return OuroConfig(**defaults)


def _hf_reference_select_hidden(
    hidden_states_list: list[torch.Tensor],
    gate_list: list[torch.Tensor],
    exit_threshold: float,
) -> torch.Tensor:
    """Reference HF OuroForCausalLM exit-step selection (modeling_ouro.py)."""
    pdf_list = []
    remaining_prob = torch.ones_like(gate_list[0])
    for idx, gate_tensor in enumerate(gate_list):
        lambda_i = torch.sigmoid(gate_tensor)
        if idx < len(gate_list) - 1:
            p_i = lambda_i * remaining_prob
            remaining_prob = remaining_prob * (1.0 - lambda_i)
        else:
            p_i = remaining_prob
        pdf_list.append(p_i)
    stacked_exit_pdf = torch.stack(pdf_list, dim=1)
    cumulative_probs = torch.cumsum(stacked_exit_pdf, dim=1)
    threshold_mask = cumulative_probs >= exit_threshold
    exit_steps = torch.argmax(threshold_mask.float(), dim=1)
    last_step_idx = stacked_exit_pdf.shape[1] - 1
    never_exceeded = ~threshold_mask.any(dim=1)
    exit_steps[never_exceeded] = last_step_idx
    stacked_hidden = torch.stack(hidden_states_list, dim=1)
    gather_index = (
        exit_steps.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, stacked_hidden.size(-1))
    )
    return torch.gather(stacked_hidden, 1, gather_index).squeeze(1)


class TestOuroConfig(CustomTestCase):
    def test_config_registered_for_ouro_model_type(self):
        self.assertIs(_CONFIG_REGISTRY.get("ouro"), OuroConfig)

    def test_defaults_and_validation(self):
        cfg = _make_tiny_ouro_config()
        self.assertEqual(cfg.total_ut_steps, 4)
        self.assertEqual(cfg.layer_types, ["full_attention"] * 3)
        self.assertEqual(_get_loop_num(cfg), 4)

        with self.assertRaises(ValueError):
            _make_tiny_ouro_config(total_ut_steps=0)
        with self.assertRaises(ValueError):
            _make_tiny_ouro_config(total_ut_steps=4, early_exit_step=4)
        with self.assertRaises(ValueError):
            _make_tiny_ouro_config(layer_types=["full_attention"])
        with self.assertRaises(ValueError):
            _make_tiny_ouro_config(layer_types=["invalid_attn"] * 3)


class TestOuroExitStepSelection(CustomTestCase):
    def test_incremental_selection_matches_hf_reference(self):
        torch.manual_seed(0)
        num_tokens, hidden_size, total_ut_steps = 16, 32, 4
        for dtype in (torch.float32, torch.bfloat16):
            hidden_states_list = [
                torch.randn(num_tokens, hidden_size, dtype=dtype)
                for _ in range(total_ut_steps)
            ]
            gate_list = [
                torch.randn(num_tokens, dtype=dtype) for _ in range(total_ut_steps)
            ]
            # Force edge cases: saturated early exit (token 0) and low exit prob (token 1).
            gate_list[0][0] = torch.tensor(20.0, dtype=dtype)
            for g in gate_list:
                g[1] = torch.tensor(-20.0, dtype=dtype)

            for threshold in (0.3, 0.7, 0.95, 1.0):
                with self.subTest(dtype=dtype, threshold=threshold):
                    expected = _hf_reference_select_hidden(
                        hidden_states_list, gate_list, threshold
                    )
                    remaining_prob = cum_prob = has_exited = selected = None
                    for ut_idx in range(total_ut_steps):
                        remaining_prob, cum_prob, has_exited, selected = (
                            _select_exit_step_hidden(
                                hidden_states=hidden_states_list[ut_idx],
                                gate_logit=gate_list[ut_idx],
                                ut_idx=ut_idx,
                                total_ut_steps=total_ut_steps,
                                exit_threshold=threshold,
                                remaining_prob=remaining_prob,
                                cum_prob=cum_prob,
                                has_exited=has_exited,
                                selected_hidden=selected,
                            )
                        )
                    torch.testing.assert_close(selected, expected, rtol=0.0, atol=0.0)


class TestOuroModelConstruction(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )

    def test_virtual_layer_ids_and_layer_setup(self):
        cfg = _make_tiny_ouro_config(num_hidden_layers=3, total_ut_steps=4)
        model = OuroForCausalLM(cfg)

        attn_moe = compute_attention_and_moe_layers(model.model)
        self.assertEqual(
            [a.layer_id for a in attn_moe.attention_layers],
            list(range(3 * 4)),
        )

        mock_model_config = SimpleNamespace(
            hf_config=cfg,
            num_hidden_layers=3,
            num_attention_layers=12,
            num_nextn_predict_layers=None,
            swa_attention_layer_ids=None,
            full_attention_layer_ids=None,
        )
        layer_info = resolve_layer_indices(
            model=model,
            model_config=mock_model_config,
            is_draft_worker=False,
        )
        self.assertEqual(layer_info.start_layer, 0)
        self.assertEqual(layer_info.end_layer, 3)
        self.assertEqual(layer_info.num_effective_layers, 12)

    def test_load_weights_untied_and_tied(self):
        torch.manual_seed(42)
        for tie_word_embeddings in (False, True):
            with self.subTest(tie_word_embeddings=tie_word_embeddings):
                cfg = _make_tiny_ouro_config(
                    num_hidden_layers=2,
                    total_ut_steps=2,
                    tie_word_embeddings=tie_word_embeddings,
                )
                model = OuroForCausalLM(cfg)
                weights = [
                    ("model.embed_tokens.weight", torch.randn(64, 32)),
                    ("model.norm.weight", torch.randn(32)),
                    ("model.early_exit_gate.weight", torch.randn(1, 32)),
                    ("model.early_exit_gate.bias", torch.randn(1)),
                ]
                if not tie_word_embeddings:
                    weights.append(("lm_head.weight", torch.randn(64, 32)))
                else:
                    # Tied checkpoints may still include lm_head.weight; verify it is skipped.
                    weights.append(("lm_head.weight", torch.zeros(64, 32)))

                for i in range(2):
                    weights.extend(
                        [
                            (
                                f"model.layers.{i}.input_layernorm.weight",
                                torch.randn(32),
                            ),
                            (
                                f"model.layers.{i}.input_layernorm_2.weight",
                                torch.randn(32),
                            ),
                            (
                                f"model.layers.{i}.post_attention_layernorm.weight",
                                torch.randn(32),
                            ),
                            (
                                f"model.layers.{i}.post_attention_layernorm_2.weight",
                                torch.randn(32),
                            ),
                            (
                                f"model.layers.{i}.self_attn.q_proj.weight",
                                torch.randn(32, 32),
                            ),
                            (
                                f"model.layers.{i}.self_attn.k_proj.weight",
                                torch.randn(32, 32),
                            ),
                            (
                                f"model.layers.{i}.self_attn.v_proj.weight",
                                torch.randn(32, 32),
                            ),
                            (
                                f"model.layers.{i}.self_attn.o_proj.weight",
                                torch.randn(32, 32),
                            ),
                            (
                                f"model.layers.{i}.mlp.gate_proj.weight",
                                torch.randn(48, 32),
                            ),
                            (
                                f"model.layers.{i}.mlp.up_proj.weight",
                                torch.randn(48, 32),
                            ),
                            (
                                f"model.layers.{i}.mlp.down_proj.weight",
                                torch.randn(32, 48),
                            ),
                        ]
                    )

                weight_map = dict(weights)
                model.load_weights(weights)

                torch.testing.assert_close(
                    model.model.embed_tokens.weight,
                    weight_map["model.embed_tokens.weight"],
                )
                torch.testing.assert_close(
                    model.model.early_exit_gate.weight,
                    weight_map["model.early_exit_gate.weight"],
                )
                torch.testing.assert_close(
                    model.model.early_exit_gate.bias,
                    weight_map["model.early_exit_gate.bias"],
                )
                torch.testing.assert_close(
                    model.model.layers[0].input_layernorm_2.weight,
                    weight_map["model.layers.0.input_layernorm_2.weight"],
                )
                expected_qkv = torch.cat(
                    [
                        weight_map["model.layers.0.self_attn.q_proj.weight"],
                        weight_map["model.layers.0.self_attn.k_proj.weight"],
                        weight_map["model.layers.0.self_attn.v_proj.weight"],
                    ],
                    dim=0,
                )
                torch.testing.assert_close(
                    model.model.layers[0].self_attn.qkv_proj.weight, expected_qkv
                )
                expected_gate_up = torch.cat(
                    [
                        weight_map["model.layers.0.mlp.gate_proj.weight"],
                        weight_map["model.layers.0.mlp.up_proj.weight"],
                    ],
                    dim=0,
                )
                torch.testing.assert_close(
                    model.model.layers[0].mlp.gate_up_proj.weight, expected_gate_up
                )
                if tie_word_embeddings:
                    self.assertIs(model.lm_head, model.model.embed_tokens)
                else:
                    torch.testing.assert_close(
                        model.lm_head.weight, weight_map["lm_head.weight"]
                    )

    def test_rejects_unsupported_pp_and_looped_swa(self):
        cfg = _make_tiny_ouro_config(
            use_sliding_window=True,
            sliding_window=16,
            max_window_layers=1,
            total_ut_steps=4,
        )
        with self.assertRaises(ValueError):
            OuroForCausalLM(cfg)

        get_parallel().override_permanently(
            pp_size=2,
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=False, rank_in_group=0, world_size=2
            ),
        )
        with self.assertRaises(ValueError):
            OuroForCausalLM(_make_tiny_ouro_config())


if __name__ == "__main__":
    unittest.main()
