import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as cutlass
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCutlassNvfp4OutputShape(unittest.TestCase):
    def test_output_width_for_packed_and_unpacked_activations(self):
        num_tokens, hidden, intermediate, experts = 2, 128, 128, 2
        w2_weight = torch.empty(experts, hidden, intermediate // 2, dtype=torch.uint8)
        routing = StandardTopKOutput(
            topk_weights=torch.ones(num_tokens, 1),
            topk_ids=torch.zeros(num_tokens, 1, dtype=torch.int32),
            router_logits=None,
        )
        layer = SimpleNamespace(
            moe_ep_size=2, moe_ep_rank=0, moe_tp_size=1, moe_tp_rank=0
        )

        def fused_moe_stub(**kwargs):
            # FlashInfer checks the output shape against FC2's output width.
            self.assertEqual(kwargs["output"].shape, (num_tokens, w2_weight.shape[1]))
            return [kwargs["output"]]

        with (
            get_context().override_server_args(chunked_prefill_size=256),
            get_parallel().override(tp_group=None),
            mock.patch.object(
                cutlass,
                "_flashinfer_cutlass_fused_moe",
                return_value=(fused_moe_stub, None),
            ),
            mock.patch.object(cutlass, "_activation_type"),
        ):
            for activation, gated in (("relu2", False), ("silu", True)):
                quant_info = cutlass.FlashInferCutlassMoeQuantInfo(
                    quant_type="fp4",
                    w13_weight=torch.empty(
                        experts,
                        (2 if gated else 1) * intermediate,
                        hidden // 2,
                        dtype=torch.uint8,
                    ),
                    w2_weight=w2_weight,
                    quant_scales=[torch.ones(1) for _ in range(6)],
                )
                config = MoeRunnerConfig(
                    layer=layer, activation=activation, is_gated=gated
                )
                for packed in (False, True):
                    with self.subTest(activation=activation, packed=packed):
                        inputs = StandardDispatchOutput(
                            hidden_states=torch.empty(
                                num_tokens,
                                hidden // 2 if packed else hidden,
                                dtype=torch.uint8 if packed else torch.bfloat16,
                            ),
                            hidden_states_scale=(
                                torch.ones(num_tokens, hidden // 16, dtype=torch.uint8)
                                if packed
                                else None
                            ),
                            topk_output=routing,
                        )
                        cutlass.fused_experts_none_to_flashinfer_cutlass(
                            inputs, quant_info, config
                        )


if __name__ == "__main__":
    unittest.main()
