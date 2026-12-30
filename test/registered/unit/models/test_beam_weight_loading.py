# SPDX-License-Identifier: Apache-2.0
"""The weight layouts of Beam load what ``load_weights`` does, from separate and from
packed experts."""

import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.beam import BeamConfig  # noqa: E402
from sglang.srt.model_loader.weight_layout import Shards  # noqa: E402
from sglang.srt.models import beam  # noqa: E402
from sglang.srt.models.beam import BeamForCausalLM  # noqa: E402
from sglang.test.weight_layout_utils import (  # noqa: E402
    WeightLayoutTestCase,
    one_rank,
    random_checkpoint,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ATTENTION, EXPERTS = "model.layers.0.self_attn.", "model.layers.1.mlp.experts."


def _mlp(size):
    return {
        "gate_proj.weight": (size, 16),
        "up_proj.weight": (size, 16),
        "down_proj.weight": (16, size),
    }


# Layer 0 is dense.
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


def _checkpoint(packed):
    weights = random_checkpoint(SHAPES)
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
    def setUp(self):
        super().setUp()
        self.config = SimpleNamespace(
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
                num_key_value_heads=2,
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
        ranks = [dict(size=1)]
        ranks += [dict(size=2, ep_size=ep, rank=r) for ep in (1, 2) for r in (0, 1)]
        for rank in ranks:
            with self.subTest(**rank), one_rank(**rank):
                separate, packed = (
                    self.assert_same_weights(
                        BeamForCausalLM, self.config, _checkpoint(packed)
                    )[0]
                    for packed in (False, True)
                )
                self.assertTrue(separate == packed)

    def test_refuses_what_the_loaders_would_pad_cut_or_repeat(self):
        gate_up, down = EXPERTS + "gate_up_proj", EXPERTS + "down_proj"
        gates = [f"{EXPERTS}{i}.gate_proj.weight" for i in range(4)]
        q, k, o = ([ATTENTION + f"{p}_proj.weight"] for p in "qko")
        for packed, names, edit, reason in (
            (False, [gates[1]], None, f"no {gates[1]}"),
            (False, q, lambda t: t[:13], r"\(13, 16\) is not \(16, 16\)"),
            (False, q, lambda t: t[:, :15], r"\(16, 15\) is not \(16, 16\)"),
            (False, k, lambda t: t.repeat(2, 1), r"\(32, 16\) is not \(16, 16\)"),
            (False, o, lambda t: t[:, :13], r"\(16, 13\) is not \(16, 16\)"),
            (False, gates, lambda t: t[:, :1], "1 along the hidden size, not 16"),
            (False, gates, lambda t: torch.cat((t, t[:1])), "13 inter.* over 2 ranks"),
            # On this rank all experts are too short, so they agree with each other.
            (False, gates[2:], lambda t: t[:10], "10 of the 12 intermediate"),
            (True, [down], None, f"no {down}"),
            (True, [gate_up], lambda t: t[:3], "for 4 experts"),
            (True, [gate_up], lambda t: t.mT, "is not .expert, gate and up"),
            (True, [down], lambda t: t.mT, "is not .expert, hidden"),
            (True, [gate_up], lambda t: t[:, :20], "5 of the 6 intermediate"),
            (True, [down], lambda t: t[:, :, :10], "5 of the 6 intermediate"),
        ):
            with self.subTest(names=names, reason=reason):
                weights = _checkpoint(packed)
                for name in names:
                    tensor = weights.pop(name)
                    if edit is not None:
                        weights[name] = edit(tensor).contiguous()
                # With EP, this rank has only the last two experts.
                ep_size = 2 if names == gates[2:] else 1
                with one_rank(size=2, rank=1, ep_size=ep_size):
                    self.assert_refused(BeamForCausalLM, self.config, weights, reason)
        # A shard that neither the layout nor the checkpoint has would stay unset.
        layout = copy.deepcopy(beam._PER_EXPERT_LAYOUT)
        layout.names["qkv_gate_proj"] = Shards({0: "q_proj", 1: "k_proj", 2: "v_proj"})
        weights = {
            name: tensor
            for name, tensor in _checkpoint(packed=False).items()
            if ".self_attn.gate_proj." not in name
        }
        with one_rank(), patch.object(beam, "_PER_EXPERT_LAYOUT", layout):
            self.assert_refused(
                BeamForCausalLM, self.config, weights, "has the shards 0, 1, 2, 3"
            )


if __name__ == "__main__":
    unittest.main()
