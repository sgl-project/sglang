import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import moe_wna16
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config, MoeWNA16Method
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 8, 512, 256, 2


def _param(tensor):
    return torch.nn.Parameter(tensor, requires_grad=False)


@unittest.skipUnless(torch.xpu.is_available(), "needs an Intel GPU")
class TestMoeWNA16XPUNativeInt4(CustomTestCase):
    def _run(self, quant_config, group_size, has_zp, drop_slots=False):
        device = torch.device("xpu")
        torch.manual_seed(0)
        config = MoeWNA16Config.from_config(quant_config)
        method = MoeWNA16Method(config)

        layer = torch.nn.Module()
        dense = {}
        for name, (n, k) in (
            ("w13", (2 * INTERMEDIATE, HIDDEN)),
            ("w2", (HIDDEN, INTERMEDIATE)),
        ):
            codes = torch.randint(0, 16, (EXPERTS, n, k), device=device)
            scales = torch.rand(EXPERTS, n, k // group_size, device=device) * 0.02
            scales = (scales + 0.005).to(torch.bfloat16)
            if has_zp:
                zeros = torch.randint(0, 16, scales.shape, device=device)
            else:
                zeros = torch.full(scales.shape, 8, device=device)
            packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
            setattr(layer, f"{name}_qweight", _param(packed.to(torch.uint8)))
            setattr(layer, f"{name}_scales", _param(scales))
            if has_zp:
                packed_zeros = zeros[:, 0::2] | (zeros[:, 1::2] << 4)
                setattr(layer, f"{name}_qzeros", _param(packed_zeros.to(torch.uint8)))
            dense[name] = (
                codes.float() - zeros.float().repeat_interleave(group_size, -1)
            ) * scales.float().repeat_interleave(group_size, -1)

        with mock.patch.object(
            moe_wna16, "get_moe_runner_backend", return_value=MoeRunnerBackend.AUTO
        ):
            method.create_moe_runner(
                layer,
                MoeRunnerConfig(
                    num_experts=EXPERTS,
                    num_local_experts=EXPERTS,
                    hidden_size=HIDDEN,
                    intermediate_size_per_partition=INTERMEDIATE,
                    top_k=TOP_K,
                    params_dtype=torch.bfloat16,
                    activation="silu",
                    is_gated=True,
                    inplace=False,
                ),
            )
            method.process_weights_after_loading(layer)

            tokens = 16
            x = torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16) * 0.5
            logits = torch.randn(tokens, EXPERTS, device=device)
            weights, ids = torch.topk(torch.softmax(logits, -1), TOP_K, dim=-1)
            weights = weights / weights.sum(-1, keepdim=True)
            if drop_slots:
                ids[::3, 1] = -1
            output = method.apply(
                layer,
                StandardDispatchOutput(
                    hidden_states=x,
                    hidden_states_scale=None,
                    topk_output=StandardTopKOutput(
                        weights, ids.to(torch.int32), logits
                    ),
                ),
            ).hidden_states

        expected = torch.zeros(tokens, HIDDEN, device=device)
        for t in range(tokens):
            for j in range(TOP_K):
                e = int(ids[t, j])
                if e < 0:
                    continue
                gate_up = dense["w13"][e] @ x[t].float()
                act = F.silu(gate_up[:INTERMEDIATE]) * gate_up[INTERMEDIATE:]
                expected[t] += float(weights[t, j]) * (dense["w2"][e] @ act)
        error = (output.float() - expected).norm() / expected.norm()
        self.assertLess(float(error), 2e-2)

    def test_gptq_symmetric(self):
        for group_size in (32, 64, 128):
            with self.subTest(group_size=group_size):
                self._run(
                    {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": group_size,
                        "sym": True,
                        "desc_act": False,
                    },
                    group_size,
                    has_zp=False,
                )

    def test_awq_zero_point(self):
        for group_size in (32, 64, 128):
            with self.subTest(group_size=group_size):
                self._run(
                    {
                        "quant_method": "awq",
                        "bits": 4,
                        "group_size": group_size,
                        "zero_point": True,
                    },
                    group_size,
                    has_zp=True,
                )

    def test_skips_dropped_expert_slots(self):
        self._run(
            {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "desc_act": False,
            },
            128,
            has_zp=False,
            drop_slots=True,
        )


if __name__ == "__main__":
    unittest.main()
