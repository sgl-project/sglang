import unittest

import torch

from sglang.kernels.ops.moe.triton_hash_topk import hash_topk_triton
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestTritonHashTopK(CustomTestCase):
    def test_very_negative_logits(self):
        torch.manual_seed(0)
        tid2eid = torch.arange(18, dtype=torch.int32, device="cuda").view(3, 6)
        logits = torch.randn(3, 256, device="cuda")
        # log(1 + exp(x)) rounds to 0 at -20 in fp32; exp(x) itself underflows at -120.
        logits[0, 0:6] = -20.0
        logits[1, 6:12] = -120.0
        input_ids = torch.arange(3, device="cuda")

        weights, _ = hash_topk_triton(
            logits, input_ids, tid2eid, 1, 1.5, "sqrtsoftplus"
        )

        scores = torch.nn.functional.softplus(logits.double()).sqrt()
        scores = scores.gather(1, tid2eid.long())
        expected = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        torch.testing.assert_close(
            weights[:, :6].double(), expected, atol=1e-5, rtol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
