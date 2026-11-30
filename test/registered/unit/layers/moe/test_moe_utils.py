"""-1 drop-sentinel handling at the sgl-kernel-xpu fused_experts call sites."""

import unittest
import unittest.mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.utils import route_dropped_experts_to_local  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_TOKENS = 8, 16, 12, 4


class TestRouteDroppedExpertsToLocal(CustomTestCase):
    def test_dropped_slots_become_local_expert_zero_at_weight_zero(self) -> None:
        for id_dtype in (torch.int32, torch.int64):
            for weight_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(id_dtype=id_dtype, weight_dtype=weight_dtype):
                    topk_ids = torch.tensor([[3, -1, 5], [-1, -1, 2]], dtype=id_dtype)
                    topk_weights = torch.tensor(
                        [[0.5, 0.3, 0.2], [0.6, 0.3, 0.1]], dtype=weight_dtype
                    )
                    ids_before, weights_before = topk_ids.clone(), topk_weights.clone()
                    new_weights, new_ids = route_dropped_experts_to_local(
                        topk_weights=topk_weights, topk_ids=topk_ids
                    )
                    dropped = ids_before < 0
                    self.assertEqual(new_ids.dtype, id_dtype)
                    self.assertEqual(new_weights.dtype, weight_dtype)
                    self.assertTrue(bool((new_ids[dropped] == 0).all()))
                    self.assertTrue(bool((new_weights[dropped] == 0).all()))
                    self.assertTrue(
                        torch.equal(new_ids[~dropped], ids_before[~dropped])
                    )
                    self.assertTrue(
                        torch.equal(new_weights[~dropped], weights_before[~dropped])
                    )
                    # the dispatcher's tensors stay as they were
                    self.assertTrue(torch.equal(topk_ids, ids_before))
                    self.assertTrue(torch.equal(topk_weights, weights_before))


if __name__ == "__main__":
    unittest.main()
