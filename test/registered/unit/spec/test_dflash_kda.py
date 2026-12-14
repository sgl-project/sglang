"""DFlash drafts with KDA layers: SpecForge checkpoint loading, and which
draft layers keep recurrent state instead of attention KV."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.mem_cache.unified_draft_pool import runner_state_layer_ids
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_kda_forward import FusedKDAForwardHelper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

HIDDEN, HEADS, HEAD_DIM, CONV = 16, 2, 4, 4
PROJ = HEADS * HEAD_DIM
KDA_LAYERS, MLA_LAYERS = (0, 2), (1,)


def _draft_config(*, full_rank_gate=True, **overrides):
    fields = dict(
        architectures=["DFlashDraftModel"],
        hidden_size=HIDDEN,
        intermediate_size=32,
        num_hidden_layers=3,
        num_target_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        max_position_embeddings=4096,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=6,
        linear_attn_config={
            # 1-based, as Kimi Linear lists them.
            "kda_layers": [i + 1 for i in KDA_LAYERS],
            "full_attn_layers": [i + 1 for i in MLA_LAYERS],
            "num_heads": HEADS,
            "head_dim": HEAD_DIM,
            "short_conv_kernel_size": CONV,
            **(
                {"use_full_rank_gate": True, "gate_lower_bound": -5.0}
                if full_rank_gate
                else {}
            ),
        },
        dflash_config={
            "attention_mode": "mla",
            "block_size": 4,
            "target_layer_ids": [0],
        },
    )
    fields.update(overrides)
    return KimiLinearConfig(**fields)


def _model_config(hf_config):
    model_config = ModelConfig.__new__(ModelConfig)
    model_config.hf_config = hf_config
    model_config.hf_text_config = hf_config
    model_config.is_draft_model = True
    model_config.speculative_algorithm = None
    model_config.disable_hybrid_swa_memory = False
    model_config.num_nextn_predict_layers = getattr(
        hf_config, "num_nextn_predict_layers", None
    )
    model_config._derive_hybrid_model()
    return model_config


def _specforge_kda_checkpoint(layer_id, *, full_rank_gate):
    """One KDA layer under SpecForge's names: flat A_log and conv weights, a
    low-rank decay gate, and a full-rank or low-rank output gate."""
    shapes = {
        "q_proj.weight": (PROJ, HIDDEN),
        "k_proj.weight": (PROJ, HIDDEN),
        "v_proj.weight": (PROJ, HIDDEN),
        "b_proj.weight": (HEADS, HIDDEN),
        "f_a_proj.weight": (HEAD_DIM, HIDDEN),
        "f_b_proj.weight": (PROJ, HEAD_DIM),
        "q_conv1d.weight": (PROJ, CONV),
        "k_conv1d.weight": (PROJ, CONV),
        "v_conv1d.weight": (PROJ, CONV),
        "A_log": (HEADS,),
        "dt_bias": (PROJ,),
        "o_norm.weight": (HEAD_DIM,),
        "o_proj.weight": (HIDDEN, PROJ),
    }
    if full_rank_gate:
        shapes["g_proj.weight"] = (PROJ, HIDDEN)
    else:
        shapes["g_a_proj.weight"] = (HEAD_DIM, HIDDEN)
        shapes["g_b_proj.weight"] = (PROJ, HEAD_DIM)
    return {
        f"layers.{layer_id}.self_attn.{name}": torch.randn(shape)
        for name, shape in shapes.items()
    }


class TestDFlashKDA(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")

    def test_loads_specforge_kda_weights(self):
        """Every SpecForge tensor has to land where the K3 KDA layer reads it,
        for both gate layouts, including the flat A_log and conv weights. One
        stacked projection over all KDA layers has to match each layer's own."""
        for full_rank_gate in (True, False):
            with self.subTest(full_rank_gate=full_rank_gate):
                torch.manual_seed(0)
                model = DFlashDraftModel(_draft_config(full_rank_gate=full_rank_gate))
                checkpoint = {}
                for layer_id in KDA_LAYERS:
                    checkpoint.update(
                        _specforge_kda_checkpoint(
                            layer_id, full_rank_gate=full_rank_gate
                        )
                    )
                model.load_weights(checkpoint.items())

                hidden = torch.randn(5, HIDDEN)
                attns = [model.layers[layer_id].self_attn for layer_id in KDA_LAYERS]
                with torch.no_grad():
                    stacked = FusedKDAForwardHelper(attns).project(hidden)
                for i, (layer_id, attn) in enumerate(zip(KDA_LAYERS, attns)):
                    weights = {
                        name.rsplit("self_attn.", 1)[1]: weight
                        for name, weight in checkpoint.items()
                        if name.startswith(f"layers.{layer_id}.")
                    }
                    with torch.no_grad():
                        qkv, beta, decay_gate, output_gate = attn.forward_qkvbfg_fused(
                            hidden
                        )
                    expected_qkv = torch.cat(
                        [
                            hidden @ weights[f"{name}_proj.weight"].T
                            for name in ("q", "k", "v")
                        ],
                        dim=-1,
                    )
                    expected_decay_gate = (
                        hidden @ weights["f_a_proj.weight"].T
                    ) @ weights["f_b_proj.weight"].T
                    expected_output_gate = (
                        hidden @ weights["g_proj.weight"].T
                        if full_rank_gate
                        else (hidden @ weights["g_a_proj.weight"].T)
                        @ weights["g_b_proj.weight"].T
                    )
                    for actual, expected in (
                        (qkv, expected_qkv),
                        (beta, hidden @ weights["b_proj.weight"].T),
                        (decay_gate, expected_decay_gate),
                        (output_gate, expected_output_gate),
                    ):
                        torch.testing.assert_close(
                            actual, expected, atol=1e-5, rtol=1e-5
                        )
                    for actual, expected in zip(stacked, (qkv, decay_gate, beta)):
                        torch.testing.assert_close(
                            actual[i], expected, atol=1e-5, rtol=1e-5
                        )
                    torch.testing.assert_close(
                        attn.qkv_conv1d.weight.squeeze(1),
                        torch.cat(
                            [
                                weights[f"{name}_conv1d.weight"]
                                for name in ("q", "k", "v")
                            ]
                        ),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        attn.A_log.flatten(), weights["A_log"], rtol=0, atol=0
                    )
                    for name in ("dt_bias", "o_norm.weight", "o_proj.weight"):
                        torch.testing.assert_close(
                            dict(attn.named_parameters())[name],
                            weights[name],
                            rtol=0,
                            atol=0,
                        )
                    self.assertEqual(
                        attn.attn.lower_bound, -5.0 if full_rank_gate else None
                    )

    def test_draft_layer_split(self):
        """A DFLASH draft keeps state in its KDA layers even when its export
        labels every layer sliding; a Kimi Linear MTP head keeps none."""
        draft = _model_config(
            _draft_config(layer_types=["sliding_attention"] * 3, sliding_window=256)
        )
        self.assertEqual(draft.draft_state_layer_ids, list(KDA_LAYERS))
        self.assertEqual(draft.draft_full_attention_layer_ids, list(MLA_LAYERS))
        self.assertIsNone(draft.swa_attention_layer_ids)
        self.assertEqual(runner_state_layer_ids(draft, runner=None), KDA_LAYERS)

        mtp_head = _model_config(_draft_config(dflash_config=None))
        self.assertEqual(mtp_head.draft_state_layer_ids, [])
        self.assertEqual(mtp_head.draft_full_attention_layer_ids, [0])
        self.assertEqual(runner_state_layer_ids(mtp_head, runner=None), ())


if __name__ == "__main__":
    unittest.main()
