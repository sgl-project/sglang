# SPDX-License-Identifier: Apache-2.0
"""The weight layouts of Beam load what ``load_weights`` does, from separate and from
packed experts."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.beam import BeamConfig  # noqa: E402
from sglang.srt.model_loader.weight_layout import experts  # noqa: E402
from sglang.srt.models.beam import BeamForCausalLM  # noqa: E402
from sglang.test.weight_layout_utils import (  # noqa: E402
    WeightLayoutTestCase,
    one_rank,
    random_checkpoint,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

EXPERTS = "model.layers.1.mlp.experts."


def _mlp(size):
    return {
        "gate_proj.weight": (size, 16),
        "up_proj.weight": (size, 16),
        "down_proj.weight": (16, size),
    }


# Layer 0 is dense. K and V have two heads of 8.
SHAPES = {
    "model.embed_tokens.weight": (64, 16),
    "model.layers.{0-1}.input_layernorm.weight": (16,),
    "model.layers.{0-1}.post_attention_layernorm.weight": (16,),
    "model.layers.{0-1}.pre_feedforward_layernorm.weight": (16,),
    "model.layers.{0-1}.post_feedforward_layernorm.weight": (16,),
    "model.layers.{0-1}.self_attn": {
        "q_proj.weight": (16, 16),
        "k_proj.weight": (16, 16),
        "v_proj.weight": (16, 16),
        "gate_proj.weight": (16, 16),
        "o_proj.weight": (16, 16),
        "gate_bias": (2,),
        "q_norm.weight": (8,),
        "k_norm.weight": (8,),
    },
    "model.layers.0.mlp": _mlp(32),
    "model.layers.1.mlp.gate": {"weight": (4, 16), "e_score_correction_bias": (4,)},
    "model.layers.1.mlp.experts.{0-3}": _mlp(12),
    "model.norm.weight": (16,),
    "lm_head.weight": (64, 16),
}


# The FP8 release has a scale for each row of a weight.
FP8 = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "ignore": ["lm_head", "model.embed_tokens", r"re:.*mlp\.gate$"],
    "config_groups": {
        "FP8_DYNAMIC": {
            "targets": ["Linear"],
            "weights": {
                "num_bits": 8,
                "type": "float",
                "strategy": "channel",
                "dynamic": False,
                "symmetric": True,
            },
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "strategy": "token",
                "dynamic": True,
                "symmetric": True,
            },
        }
    },
}


def _checkpoint(packed, kv_heads=2):
    weights = random_checkpoint(SHAPES)
    for name in weights:
        if "k_proj" in name or "v_proj" in name:
            weights[name] = weights[name][: kv_heads * 8].clone()
    if packed:
        gate, up, down = (
            torch.stack(
                [weights.pop(f"{EXPERTS}{i}.{p}_proj.weight") for i in range(4)]
            )
            for p in ("gate", "up", "down")
        )
        weights[EXPERTS + "gate_up_proj"] = torch.cat((gate, up), dim=1)
        weights[EXPERTS + "down_proj"] = down
    return weights


class TestBeamWeightLoading(WeightLayoutTestCase):
    def _config(self, kv_heads=2):
        return SimpleNamespace(
            model_path=self.enterContext(tempfile.TemporaryDirectory()),
            revision=None,
            quantization=None,
            dtype=torch.bfloat16,
            hf_config=BeamConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=kv_heads,
                head_dim=8,
                layer_types=["sliding_attention", "full_attention"],
                mlp_layer_types=["dense", "sparse"],
                moe_intermediate_size=12,
                num_experts=4,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                max_position_embeddings=64,
            ),
        )

    def test_same_weights_from_both_formats_on_every_rank(self):
        builds = [(2, dict(size=1))]
        builds += [
            (2, dict(size=2, ep_size=ep, rank=r)) for ep in (1, 2) for r in (0, 1)
        ]
        # With fewer K and V heads than ranks, the gate is a layer of its own.
        builds.append((1, dict(size=2, rank=1)))
        for kv_heads, rank in builds:
            with self.subTest(kv_heads=kv_heads, **rank), one_rank(**rank):
                separate, packed = (
                    self.assert_same_weights(
                        BeamForCausalLM,
                        self._config(kv_heads),
                        _checkpoint(packed, kv_heads),
                    )[0]
                    for packed in (False, True)
                )
                self.assertTrue(separate == packed)
                self.assertEqual(
                    any("qkv_proj" in name for name in packed), kv_heads == 1
                )

    def test_same_weights_from_the_fp8_release(self):
        """A rank has a part of most scales, and every scale of a ``down_proj``."""
        checkpoint = _checkpoint(packed=False)
        for name in [name for name in checkpoint if name.endswith("_proj.weight")]:
            checkpoint[f"{name}_scale"] = checkpoint[name][:, :1].abs()
            checkpoint[name] = checkpoint[name].to(torch.float8_e4m3fn)
        config = self._config()
        config.quantization, config.is_draft_model = "compressed-tensors", False
        config.hf_config.quantization_config = FP8
        with (
            one_rank(size=2, rank=1),
            # The build asks for a GPU that has FP8 kernels.
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        ):
            self.assert_same_weights(BeamForCausalLM, config, checkpoint)

    def test_a_mix_of_both_formats_has_no_layout(self):
        """As packed weights with the scales of each expert. ``load_weights`` takes it."""
        for expert in (0, 1):
            names = {
                *_checkpoint(packed=True),
                EXPERTS + f"{expert}.down_proj.weight_scale",
            }
            self.assertIsNone(BeamForCausalLM.weight_layout(None, names))
        # Callable on an instance too (@staticmethod).
        self.assertIsNotNone(
            object.__new__(BeamForCausalLM).weight_layout(
                None, set(_checkpoint(packed=True))
            )
        )

    def test_refuses_packed_experts_of_another_shape(self):
        gate_up, down = EXPERTS + "gate_up_proj", EXPERTS + "down_proj"
        for name, edit, reason in (
            (down, None, f"no {down}"),
            (gate_up, lambda t: t[:3], "for 4 experts"),
            (gate_up, lambda t: t.mT, "is not .expert, gate and up"),
            (down, lambda t: t.mT, "is not .expert, hidden"),
            (gate_up, lambda t: t[:, :20], "10 along the intermediate size, not 12"),
            (down, lambda t: t[:, :, :10], "10 along the intermediate size, not 12"),
        ):
            with self.subTest(name=name, reason=reason):
                weights = _checkpoint(packed=True)
                tensor = weights.pop(name)
                if edit is not None:
                    weights[name] = edit(tensor).contiguous()
                with one_rank(size=2, rank=1):
                    self.assert_refused(
                        BeamForCausalLM, self._config(), weights, reason
                    )
        # Uncovered local slots must be refused for packed experts just as for separate ones.
        with (
            one_rank(size=1),
            patch.object(experts, "_num_routed_experts", return_value=2),
        ):
            weights = _checkpoint(packed=True)
            weights[gate_up] = weights[gate_up][:2].contiguous()
            weights[down] = weights[down][:2].contiguous()
            self.assert_refused(
                BeamForCausalLM, self._config(), weights, "2 slots get no w1"
            )


if __name__ == "__main__":
    unittest.main()
