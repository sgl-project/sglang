"""MoE with LoRA must match dense adapted experts on either side of SiLU."""

import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.lora.lora_moe_runner_marlin import MarlinLoraRunnerCore
from sglang.srt.lora.lora_moe_runners import LoRAInfo
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _dense_moe(dispatch, quant, lora, on_input):
    weights, ids, _ = dispatch.topk_output
    weights = weights.unsqueeze(-1)
    gate_a, up_a = lora.gate_up_lora_a_weights[0].float().chunk(2, dim=1)
    gate_b, up_b = lora.gate_up_lora_b_weights[0].float().chunk(2, dim=1)
    w13 = quant.w13_weight.float() + torch.cat((gate_b @ gate_a, up_b @ up_a), dim=1)
    w2 = quant.w2_weight.float() + (
        lora.down_lora_b_weights[0].float() @ lora.down_lora_a_weights[0].float()
    )

    x = dispatch.hidden_states.float().unsqueeze(1)
    if on_input:
        x = x * weights
    gate, up = (w13[ids] @ x.unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
    out = (w2[ids] @ (F.silu(gate) * up).unsqueeze(-1)).squeeze(-1)
    if not on_input:
        out = out * weights
    return out.sum(dim=1)


class TestMoELoRARouterWeight(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_router_weight(self):
        """Each route must scale the adapted input or output exactly once."""
        experts, width, rank = 32, 64, 16
        generator = torch.Generator().manual_seed(51094)

        def sample(*shape, scale=1 / 16):
            values = torch.randint(-2, 3, shape, generator=generator)
            return (values * scale).to(device="cuda", dtype=torch.float16)

        def indices(values):
            return torch.tensor(values, device="cuda", dtype=torch.int32)

        dispatch = StandardDispatchOutput(
            hidden_states=sample(2, width, scale=1),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=torch.tensor(
                    [[0.25, 0.75], [0.625, 0.375]], device="cuda"
                ),
                topk_ids=indices([[3, 1], [1, 7]]),
                router_logits=None,
            ),
        )
        quant = TritonMoeQuantInfo(
            w13_weight=sample(experts, 2 * width, width),
            w2_weight=sample(experts, width, width),
        )
        lora = LoRAInfo(
            gate_up_lora_a_weights=sample(1, experts, 2 * rank, width),
            gate_up_lora_b_weights=sample(1, experts, 2 * width, rank),
            down_lora_a_weights=sample(1, experts, rank, width),
            down_lora_b_weights=sample(1, experts, width, rank),
            seg_indptr=indices([0, 2]),
            req_to_lora=indices([0]),
            lora_ranks=indices([rank]),
            adapter_enabled=indices([1]),
            token_lora_mapping=indices([0, 0]),
            max_lora_rank=rank,
            num_experts=experts,
        )
        with published_topology(), get_parallel().override(tp_group=None):
            for on_input in (False, True):
                config = MoeRunnerConfig(
                    num_experts=experts,
                    num_local_experts=experts,
                    top_k=2,
                    inplace=False,
                    apply_router_weight_on_input=on_input,
                )
                runner = MoeRunner(MoeRunnerBackend.TRITON, config, lora_enabled=True)
                expected = _dense_moe(dispatch, quant, lora, on_input)
                for virtual in (False, True):
                    with self.subTest(on_input=on_input, virtual=virtual):
                        info = replace(lora, lora_use_virtual_experts=virtual)
                        actual = runner.run(dispatch, quant, info).hidden_states
                        torch.testing.assert_close(
                            actual.float(), expected, atol=2e-3, rtol=2e-3
                        )

    def test_marlin_rejects_input_weighting(self):
        with self.assertRaisesRegex(
            NotImplementedError, "apply_router_weight_on_input"
        ):
            MarlinLoraRunnerCore(MoeRunnerConfig(apply_router_weight_on_input=True))


if __name__ == "__main__":
    unittest.main()
