"""Default-off kernel build options an external megakernel builds SGLang's sources
with: the default build keeps its JIT module, the option adds one define."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.kernels.ops.attention.dsv4 import topk as topk_module
from sglang.kernels.ops.communication import sp_collective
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

    def test_sp_collective_wait_timeout_builds_a_module_of_its_own(self):
        def build(*args):
            load_jit = MagicMock()
            with (
                patch.object(sp_collective, "load_jit", load_jit),
                patch.object(sp_collective, "is_arch_support_pdl", return_value=True),
            ):
                sp_collective._jit_module.__wrapped__(*args)
            return load_jit.call_args

        default, bounded = build(4), build(4, 20_000_000_000)
        self.assertEqual(build(4, 0), default)
        self.assertEqual(bounded.args, (*default.args, "wait20000000000"))
        self.assertEqual(
            bounded.kwargs["extra_cuda_cflags"],
            [
                *default.kwargs["extra_cuda_cflags"],
                "-DSGL_SP_WAIT_TIMEOUT_NS=20000000000ull",
            ],
        )


if __name__ == "__main__":
    unittest.main()
