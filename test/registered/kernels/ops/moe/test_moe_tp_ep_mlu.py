"""Check native BF16 MoE with TP2 and EP2 against a full CPU reference.

Four MLUs are required: global TP4 is split into MoE TP2 x EP2. Distinct
intermediate shards and routes crossing both expert partitions expose incorrect
checkpoint slicing, expert ownership, or the final output reduction.
"""

import unittest

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.mlu.kernels.moe import (
    mlu_moe_test_context,
    moe_reference,
    spawn_mlu_workers,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=60, suite="extra-test-4-mlu")


@torch.inference_mode()
def _run_tp_ep_worker(rank: int, init_method: str):
    with mlu_moe_test_context(
        rank=rank,
        init_method=init_method,
        tp_size=4,
        ep_size=2,
        moe_dp_size=1,
        moe_a2a_backend="none",
    ):
        layer = FusedMoE(
            num_experts=4,
            hidden_size=256,
            intermediate_size=256,
            layer_id=0,
            top_k=2,
            params_dtype=torch.bfloat16,
            reduce_results=True,
        ).to("mlu")
        assert (layer.moe_tp_size, layer.moe_ep_size) == (2, 2)
        assert layer.runner_backend == MoeRunnerBackend.MLU

        reference = torch.nn.Module()
        reference.num_experts = 4
        reference.w13_weight = torch.zeros(4, 512, 256, dtype=torch.bfloat16)
        reference.w2_weight = torch.zeros(4, 256, 256, dtype=torch.bfloat16)
        channels = (torch.arange(256) % 2 + 1)[:, None]
        for expert in range(4):
            gate, up = reference.w13_weight[expert].chunk(2)
            gate[:128, 0] = (expert + 1) / 8
            gate[128:, 0] = (expert + 1) / 4
            up[:128, 1] = 1 / 8
            up[128:, 1] = 3 / 16
            reference.w2_weight[expert, :, :128] = channels * (expert + 1) / 32
            reference.w2_weight[expert, :, 128:] = channels * (expert + 1) * 3 / 32
            for shard_id, weight in (("w1", gate), ("w3", up)):
                layer.weight_loader(
                    layer.w13_weight,
                    weight,
                    weight_name="w13_weight",
                    shard_id=shard_id,
                    expert_id=expert,
                )
            layer.weight_loader(
                layer.w2_weight,
                reference.w2_weight[expert],
                weight_name="w2_weight",
                shard_id="w2",
                expert_id=expert,
            )

        x = torch.zeros(7, 256, dtype=torch.bfloat16)
        x[:, 0] = (torch.arange(7) + 1) / 8
        x[:, 1] = (7 - torch.arange(7)) / 8
        ids = torch.tensor([[0, 2], [1, 3], [0, 3], [1, 2], [2, 0], [3, 1], [2, 1]])
        weights = torch.tensor([[0.25, 0.75]]).expand(7, -1).contiguous()
        # Dropping experts 0 and 1 leaves the first EP rank with no work.
        for case_ids in (ids, ids.masked_fill(ids < 2, -1)):
            routes = StandardTopKOutput(
                topk_weights=weights.to("mlu"),
                topk_ids=case_ids.to("mlu"),
                router_logits=None,
            )
            actual = layer(x.to("mlu"), routes)
            torch.testing.assert_close(
                actual.cpu(),
                moe_reference(reference, x, case_ids, weights),
                rtol=2e-2,
                atol=2e-3,
            )


class TestMoeTPEPMLU(CustomTestCase):
    def test_tp2_ep2(self):
        spawn_mlu_workers(_run_tp_ep_worker, 4)


if __name__ == "__main__":
    unittest.main()
