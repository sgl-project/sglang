import unittest

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from transformers import Gemma4VisionConfig

from sglang.srt.layers.clippable_linear import (
    ClippableGateUpParallelLinear,
    ClippableQKVParallelLinear,
    ClippableRowParallelLinear,
)
from sglang.srt.models.gemma_common.gemma4_vision import Gemma4VisionEncoderLayer
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGemma4VisionClipping(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(
                device="cpu", mm_attention_backend="sdpa"
            )
        )
        self.enterContext(get_parallel().override(tp_group=None))

    @torch.no_grad()
    def _assert_projection(self, projection, linear, output_slices, *, enabled):
        projection.input_min.fill_(-2)
        projection.input_max.fill_(3)
        # Small weights expose input clipping. Larger weights hit the output
        # bounds even with the input clipped.
        weights = linear.weight.new_tensor([1, -1, 2, -2]).repeat(
            linear.weight.shape[0] // 4
        )
        linear.weight.zero_()
        linear.weight[:, 0].copy_(weights)
        x = linear.weight.new_zeros((2, linear.weight.shape[1]))
        x[:, 0] = x.new_tensor([-8, 8])

        input_values = x.new_tensor([[-2], [3]]) if enabled else x[:, :1]
        expected = []
        output_sizes = [size for _, size in output_slices]
        for i, ((prefix, _), output) in enumerate(
            zip(output_slices, (input_values * weights).split(output_sizes, dim=-1))
        ):
            lower, upper = -2.5 - i * 0.125, 3.5 + i * 0.125
            projection.get_buffer(f"{prefix}output_min").fill_(lower)
            projection.get_buffer(f"{prefix}output_max").fill_(upper)
            expected.append(output.clamp(lower, upper) if enabled else output)

        actual = projection(x)
        if len(expected) == 1:
            actual = (actual,)
        torch.testing.assert_close(actual, tuple(expected), rtol=0, atol=0)

        if not enabled:
            graph = make_fx(projection)(x).graph
            clamp_targets = {torch.ops.aten.clamp.default, torch.ops.aten.clamp.Tensor}
            self.assertFalse(any(node.target in clamp_targets for node in graph.nodes))

    def test_wrapper_defaults_clip_inputs_and_outputs(self):
        """Callers that omit the flag still use their finite clip bounds."""
        row = ClippableRowParallelLinear(input_size=4, output_size=4, bias=False)
        qkv = ClippableQKVParallelLinear(
            hidden_size=4, head_size=4, total_num_heads=1, total_num_kv_heads=1
        )
        gate_up = ClippableGateUpParallelLinear(input_size=4, intermediate_size=4)

        for projection, linear, output_slices in (
            (row, row.linear, (("", 4),)),
            (qkv, qkv.qkv_proj, (("q_", 4), ("k_", 4), ("v_", 4))),
            (gate_up, gate_up.gate_up_proj, (("gate_", 4), ("up_", 4))),
        ):
            with self.subTest(projection=type(projection).__name__):
                self._assert_projection(projection, linear, output_slices, enabled=True)

    def test_vision_flag_controls_all_projections(self):
        """Every vision projection honors the flag even with finite bounds."""
        for enabled in (False, True):
            layer = Gemma4VisionEncoderLayer(
                Gemma4VisionConfig(
                    hidden_size=8,
                    intermediate_size=12,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=4,
                    attention_bias=False,
                    use_clipped_linears=enabled,
                ),
                layer_idx=0,
            )
            attn, mlp = layer.self_attn, layer.mlp
            for name, projection, linear, output_slices in (
                ("qkv", attn.qkv, attn.qkv.qkv_proj, (("q_", 8), ("k_", 4), ("v_", 4))),
                ("o_proj", attn.o_proj, attn.o_proj.linear, (("", 8),)),
                (
                    "gate_up",
                    mlp.gate_up,
                    mlp.gate_up.gate_up_proj,
                    (("gate_", 12), ("up_", 12)),
                ),
                ("down_proj", mlp.down_proj, mlp.down_proj.linear, (("", 8),)),
            ):
                with self.subTest(projection=name, enabled=enabled):
                    self._assert_projection(
                        projection, linear, output_slices, enabled=enabled
                    )


if __name__ == "__main__":
    unittest.main()
