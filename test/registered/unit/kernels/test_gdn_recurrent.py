"""Check GDN defaults before launching Triton, including grouped value heads."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.fla import fused_recurrent as gdn
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGDNRecurrent(CustomTestCase):
    def test_default_beta_per_value_head(self):
        q = torch.empty(2, 3, 2, 64, dtype=torch.bfloat16)
        v = torch.empty(2, 3, 6, 64, dtype=torch.bfloat16)
        g = torch.zeros(2, 3, 6)
        expected = torch.ones(2, 3, 6, dtype=v.dtype)

        # Inspect the input to each autograd op without launching a GPU kernel.
        for op, fn, result in (
            (
                gdn.FusedRecurrentFunction,
                gdn.fused_recurrent_gated_delta_rule,
                (v, None),
            ),
            (
                gdn.FusedRecurrentUpdateFunction,
                gdn.fused_recurrent_gated_delta_rule_update,
                v,
            ),
        ):
            with (
                self.subTest(op=op.__name__),
                patch.object(op, "apply", return_value=result) as apply,
            ):
                fn(q, q, v, g)
                beta = apply.call_args.args[4]
                torch.testing.assert_close(beta, expected)


if __name__ == "__main__":
    unittest.main()
