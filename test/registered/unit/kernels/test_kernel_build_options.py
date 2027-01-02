"""What an external megakernel relies on when it builds or launches SGLang's kernels
itself: an option adds only its define, and one group holds a world size."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.kernels.ops.attention.dsv4 import topk as topk_module
from sglang.kernels.ops.communication.comm_registry import CommRegistry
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


class TestSpCollectiveSetup(CustomTestCase):
    def test_a_second_communicator_of_one_size_is_declined_without_assert(self):
        """Under python -O an assert-only check would let it replace the first,
        and the ops would then run on the wrong group's planes."""
        registry = CommRegistry("test")

        def provider(name):
            return lambda: SimpleNamespace(world_size=4, name=name)

        first, second = provider("first"), provider("second")
        self.assertTrue(registry.try_register(first, world_size=4))
        self.assertTrue(registry.try_register(first, world_size=4))
        self.assertFalse(registry.try_register(second, world_size=4))
        self.assertEqual(registry.get(4).name, "first")


if __name__ == "__main__":
    unittest.main()
