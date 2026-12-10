"""Default-off kernel build options an external megakernel builds SGLang's sources
with: the default build keeps its JIT module, the option adds one define."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.kernels.ops.attention.dsv4 import topk as topk_module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestKernelBuildOptions(CustomTestCase):
    def test_topk_v2_discard_scores_adds_only_its_define(self):
        with patch.object(
            topk_module,
            "current_arch",
            return_value=SimpleNamespace(cuda=None, supports_pdl=False),
        ):
            mode, flags, args = topk_module.topk_v2_jit_flags()
            discard = topk_module.topk_v2_jit_flags(discard_scores=True)
        self.assertEqual(
            discard, (mode, [*flags, "-DSGL_TOPK_V2_DISCARD_SCORES=1"], args)
        )


if __name__ == "__main__":
    unittest.main()
