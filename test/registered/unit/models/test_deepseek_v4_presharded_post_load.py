"""DeepSeek-V4 state a presharded load has to rebuild. CPU only.

A presharded checkpoint holds the parameters post_load_weights already rewrote,
so the loader runs post_load_presharded_weights instead. It has to rebuild the
caches derived from those parameters and the links between layers, exactly as
post_load_weights does, without rerunning the parameter rewrites.
"""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.deepseek_v4 import (  # noqa: E402
    DeepseekV4DecoderLayerBase,
    DeepseekV4ForCausalLM,
    DeepseekV4PlatformDecoderLayer,
    MqaAttentionBase,
)
from sglang.srt.models.deepseek_v4_dspark import (  # noqa: E402
    DeepseekV4ForCausalLMDSpark,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _norm(vals):
    norm = nn.Module()
    norm.weight = nn.Parameter(torch.tensor(vals), requires_grad=False)
    return norm


class _PlatformLayer(DeepseekV4PlatformDecoderLayer):
    def bind_next(self, next_layer):
        self.bound_next = next_layer


def _layer(cls, idx, events):
    layer = cls.__new__(cls)
    nn.Module.__init__(layer)
    layer.input_layernorm = _norm([1.0 + idx, 2.0])
    layer.post_attention_layernorm = _norm([3.0, 4.0 + idx])
    layer.hc_pre_from_prev_sublayer = False
    layer.config = SimpleNamespace(model_type="deepseek_v4")
    layer._input_layernorm_weight_bf16 = None
    layer._post_attention_layernorm_weight_bf16 = None
    layer._hc_attn_tf32_parts = layer._hc_ffn_tf32_parts = None
    layer._hc_attn_bf16_parts = layer._hc_ffn_bf16_parts = None

    attn = MqaAttentionBase.__new__(MqaAttentionBase)
    nn.Module.__init__(attn)
    attn.attn_sink = nn.Parameter(torch.tensor([5.0, 6.0 + idx]), requires_grad=False)
    attn._attn_sink_local_slice = slice(0, 2)
    attn._attn_sink_local = torch.zeros(4)
    attn.compress_ratio = 128
    attn.compressor = SimpleNamespace(
        ape_converted=False,
        apply_ape_hotfix=lambda: events.append(("ape_hotfix", idx)),
    )
    layer.self_attn = attn
    return layer


def _model(events):
    layers = [
        _layer(DeepseekV4DecoderLayerBase, 0, events),
        _layer(_PlatformLayer, 1, events),
        _layer(_PlatformLayer, 2, events),
    ]
    model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    nn.Module.__init__(model)
    model.quant_config = None
    model.wo_a_fp8 = False
    model.model = SimpleNamespace(layers=layers, start_layer=0, end_layer=3)
    return model, layers


class TestDeepseekV4PreshardedPostLoad(CustomTestCase):
    def _assert_rebuilt(self, layers):
        for idx, layer in enumerate(layers):
            torch.testing.assert_close(
                layer._input_layernorm_weight_bf16,
                torch.tensor([1.0 + idx, 2.0], dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                layer._post_attention_layernorm_weight_bf16,
                torch.tensor([3.0, 4.0 + idx], dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                layer.self_attn._attn_sink_local,
                torch.tensor([5.0, 6.0 + idx, 0.0, 0.0]),
            )
        self.assertIs(layers[1].bound_next, layers[2])
        self.assertIsNone(layers[2].bound_next)

    def test_presharded_hook_matches_post_load_weights(self):
        for hook, rewrites in (
            ("post_load_weights", [("ape_hotfix", i) for i in range(3)]),
            # The checkpoint already holds the rewritten parameters.
            ("post_load_presharded_weights", []),
        ):
            with self.subTest(hook=hook):
                events = []
                model, layers = _model(events)
                getattr(model, hook)()
                self._assert_rebuilt(layers)
                self.assertEqual(events, rewrites)

    def test_nextn_presharded_hook_is_a_noop(self):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        nn.Module.__init__(model)
        model.model = SimpleNamespace(decoder=object())
        model.post_load_presharded_weights()

    def test_dspark_presharded_hook_rebuilds_stage_caches(self):
        stage = _layer(DeepseekV4DecoderLayerBase, 0, [])
        model = DeepseekV4ForCausalLMDSpark.__new__(DeepseekV4ForCausalLMDSpark)
        nn.Module.__init__(model)
        model.stages = [stage]
        model.post_load_presharded_weights()
        torch.testing.assert_close(
            stage._input_layernorm_weight_bf16,
            torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        )


if __name__ == "__main__":
    unittest.main()
