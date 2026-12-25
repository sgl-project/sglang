"""DSPARK reads of AMX-packed weights on CPU.

A packed bf16 weight keeps its shape and dtype but not its row layout, so the
draft's base logits must go through the packed kernel instead of a matmul.
"""

import unittest
from types import SimpleNamespace

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.srt.models.dspark import project_through_lm_head
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")

torch.manual_seed(1234)

HIDDEN = 256
VOCAB = 80


@unittest.skipUnless(cpu_has_amx_support(), "requires the Intel AMX backend")
class TestDSparkPackedLMHead(CustomTestCase):
    def test_base_logits_match_dense_rows(self):
        weight = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
        hidden = torch.randn(7, HIDDEN, dtype=torch.bfloat16)
        lm_head = SimpleNamespace(
            quant_method=PackWeightMethod(weight_names=["weight"]),
            weight=torch.ops.sgl_kernel.convert_weight_packed(weight),
            use_intel_amx_backend=True,
        )

        logits = project_through_lm_head(hidden, lm_head)

        ref = torch.matmul(hidden.float(), weight.float().T).bfloat16()
        atol = rtol = precision[torch.bfloat16]
        torch.testing.assert_close(logits, ref, atol=atol, rtol=rtol)


if __name__ == "__main__":
    unittest.main()
