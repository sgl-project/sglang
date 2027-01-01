import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.arg_groups.overrides import (
    _MAMBA_RADIX_CACHE_ARCHS,
    supports_mamba_cache_extra_buffer,
)
from sglang.srt.configs.hybrid_arch import hybrid_gdn_config
from sglang.srt.configs.lara_mini import LaraMiniConfig
from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
from sglang.srt.models import lara_mini
from sglang.srt.models.lara_mini import LaraMiniDecoderLayer, LaraMiniForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# One GDN layer with q/k 2 rows each, v/z 4 rows each and b/a 2 rows each.
_TINY = dict(
    num_hidden_layers=1,
    layer_types=["linear_attention"],
    linear_num_key_heads=1,
    linear_key_head_dim=2,
    linear_num_value_heads=2,
    linear_value_head_dim=2,
    num_experts=2,
)


def _recording_param(calls: list, name: str) -> nn.Parameter:
    param = nn.Parameter(torch.zeros(1), requires_grad=False)
    param.weight_loader = lambda _, weight, *args: calls.append((name, weight, args))
    return param


def _lara_with_params(
    param_names: list[str], *, pp_rank: int = 0, pp_size: int = 1
) -> tuple[LaraMiniForCausalLM, list]:
    """A loader-only model: each named parameter records its weight_loader calls."""
    model = LaraMiniForCausalLM.__new__(LaraMiniForCausalLM)
    nn.Module.__init__(model)
    model.config = LaraMiniConfig(**_TINY)
    model.pp_group = SimpleNamespace(
        is_first_rank=pp_rank == 0,
        is_last_rank=pp_rank == pp_size - 1,
        world_size=pp_size,
    )
    model.model = nn.Module()
    model.model.start_layer, model.model.end_layer = 0, 1
    calls = []
    for name in param_names:
        *path, leaf = name.split(".")
        module = model
        for part in path:
            if not hasattr(module, part):
                module.add_module(part, nn.Module())
            module = getattr(module, part)
        module.register_parameter(leaf, _recording_param(calls, name))
    return model, calls


class TestLaraMiniWiring(CustomTestCase):
    def test_served_as_a_hybrid_gdn_model_without_remote_code(self):
        self.assertIs(_CONFIG_REGISTRY["lara_mini"], LaraMiniConfig)
        config = LaraMiniConfig(architectures=["LaraMiniForCausalLM"])
        self.assertIs(hybrid_gdn_config(SimpleNamespace(hf_config=config)), config)
        self.assertIn("LaraMiniForCausalLM", _MAMBA_RADIX_CACHE_ARCHS)
        triton = SimpleNamespace(linear_attn_backend="triton")
        self.assertTrue(supports_mamba_cache_extra_buffer(triton, config))

    def test_every_layer_gets_exactly_one_cache(self):
        """Sliding-window layers hold KV like the global ones; GDN layers hold state."""
        config = LaraMiniConfig()
        kv_layers = set(config.full_attention_layer_ids)
        state_layers = set(config.linear_layer_ids)
        self.assertFalse(kv_layers & state_layers)
        self.assertEqual(kv_layers | state_layers, set(range(config.num_hidden_layers)))

    def test_sliding_window_convention_and_nope_global_layers(self):
        """HF's 512-token window counts the current token; SGLang's window is the
        largest q-kv distance, 511. Only the global layers skip RoPE."""
        config = LaraMiniConfig()
        self.assertEqual(
            config.layer_types[1:4:2], ["sliding_attention", "full_attention"]
        )
        with mock.patch.object(lara_mini, "LaraMiniAttention") as attention:
            for layer_id in (1, 3):
                LaraMiniDecoderLayer._make_attention(
                    config=config,
                    layer_id=layer_id,
                    start_layer=0,
                    quant_config=None,
                    prefix="",
                    alt_stream=None,
                )
        sliding, full = (call.kwargs for call in attention.call_args_list)
        self.assertEqual(
            (sliding["sliding_window_size"], sliding["skip_rope"]), (511, False)
        )
        self.assertEqual((full["sliding_window_size"], full["skip_rope"]), (-1, True))
        model = SimpleNamespace(config=config)
        self.assertEqual(
            LaraMiniForCausalLM.get_attention_sliding_window_size(model), 511
        )


class TestLaraMiniLoadWeights(CustomTestCase):
    def test_fused_gdn_in_proj_is_split_into_qkvz_and_ba(self):
        prefix = "model.layers.0.linear_attn"
        model, calls = _lara_with_params(
            [f"{prefix}.in_proj_qkvz.weight", f"{prefix}.in_proj_ba.weight"]
        )
        rows = torch.arange(16.0)[:, None]  # [q 2 | k 2 | v 4 | z 4 | b 2 | a 2]
        model.load_weights([(f"{prefix}.in_proj.weight", rows)])
        (qkvz_name, qkvz, qkvz_args), (ba_name, ba, ba_args) = calls
        self.assertEqual(qkvz_name, f"{prefix}.in_proj_qkvz.weight")
        self.assertTrue(torch.equal(qkvz, rows[:12]))
        self.assertEqual(qkvz_args, ((0, 1, 2, 3),))
        self.assertEqual(ba_name, f"{prefix}.in_proj_ba.weight")
        self.assertTrue(torch.equal(ba, rows[12:]))
        self.assertEqual(ba_args, ((0, 1),))

    def test_stacked_experts_load_per_expert_with_gate_rows_first(self):
        prefix = "model.layers.0.mlp.experts"
        model, calls = _lara_with_params(
            [f"{prefix}.w13_weight", f"{prefix}.w2_weight"]
        )
        gate_up = torch.arange(2 * 4 * 3.0).view(2, 4, 3)  # [E, 2I, H], I = 2
        down = torch.arange(2 * 3 * 2.0).view(2, 3, 2)  # [E, H, I]
        model.load_weights(
            [(f"{prefix}.gate_up_proj", gate_up), (f"{prefix}.down_proj", down)]
        )
        loaded = {(args[1], args[2]): weight for _, weight, args in calls}
        for expert in range(2):
            self.assertTrue(torch.equal(loaded["w1", expert], gate_up[expert, :2]))
            self.assertTrue(torch.equal(loaded["w3", expert], gate_up[expert, 2:]))
            self.assertTrue(torch.equal(loaded["w2", expert], down[expert]))

    def test_tied_lm_head_on_the_last_pp_rank_loads_the_embedding(self):
        model, calls = _lara_with_params(["lm_head.weight"], pp_rank=1, pp_size=2)
        embedding = torch.ones(4, 2)
        model.load_weights([("model.embed_tokens.weight", embedding)])
        ((name, weight, _),) = calls
        self.assertEqual(name, "lm_head.weight")
        self.assertIs(weight, embedding)


if __name__ == "__main__":
    unittest.main()
