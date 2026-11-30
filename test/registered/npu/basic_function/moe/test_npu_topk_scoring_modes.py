import itertools
import unittest

import torch

from sglang.srt.hardware_backend.npu.moe.topk import fused_topk_npu
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-b-test-1-npu-a3")


class TestNPUTopKScoringModes(CustomTestCase):
    def test_ungrouped_routing_with_padding(self):
        logits = torch.stack(
            (torch.arange(-29, 3, dtype=torch.float32), torch.arange(32).float())
        )
        device_logits = logits.to("npu")
        hidden = torch.zeros((2, 16), dtype=torch.float32, device="npu")
        valid_rows = torch.tensor(1, dtype=torch.int32, device="npu")
        modes = itertools.product(("softmax", "sigmoid"), (False, True), (False, True))
        for scoring_func, renormalize, scale in modes:
            with self.subTest(
                scoring=scoring_func, renormalize=renormalize, scale=scale
            ):
                config = TopKConfig(
                    top_k=2,
                    scoring_func=scoring_func,
                    renormalize=renormalize,
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=scale,
                )
                output = fused_topk_npu(hidden, device_logits, config, valid_rows)
                scores = (
                    logits.softmax(dim=-1)
                    if scoring_func == "softmax"
                    else logits.sigmoid()
                )
                expected_weights, expected_ids = scores[:1].topk(2, dim=-1)
                if renormalize:
                    expected_weights /= expected_weights.sum(dim=-1, keepdim=True)
                if scale:
                    expected_weights *= 2.5
                self.assertEqual(output.topk_ids.dtype, torch.int32)
                self.assertEqual(output.topk_weights.dtype, torch.float32)
                torch.testing.assert_close(
                    output.topk_ids[:1].cpu(), expected_ids.int()
                )
                torch.testing.assert_close(
                    output.topk_weights[:1].cpu(), expected_weights
                )
                self.assertTrue(
                    ((0 <= output.topk_ids[1]) & (output.topk_ids[1] < 32)).all().item()
                )
                torch.testing.assert_close(output.topk_weights[1].cpu(), torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
