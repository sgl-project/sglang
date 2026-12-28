"""The fused add + RMSNorm's PDL trigger at the kernel's start: a covered megakernel
step chooses it per norm, and the default keeps the kernel's JIT module."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.layernorm import norm as jit_norm
from sglang.kernels.ops.layernorm.norm import RMSNormMode, RMSNormSchedule
from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.layers import layernorm
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.runtime_context import get_context, get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRmsnormPdlTriggerAtStart(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _template_args(self, **kwargs):
        load_jit = MagicMock()
        with (
            patch.object(jit_norm, "load_jit", load_jit),
            patch.object(jit_norm, "is_arch_support_pdl", return_value=True),
        ):
            jit_norm._jit_rmsnorm_module.__wrapped__(
                6144,
                torch.bfloat16,
                RMSNormMode.FUSED_ADD,
                False,
                RMSNormSchedule(vec_bytes=16, threads_per_row=256, rows_per_cta=1),
                **kwargs,
            )
        return load_jit.call_args.args[1:]

    def test_the_default_keeps_the_kernels_module_and_the_option_adds_one(self):
        """Without the option the module's template arguments, and so its JIT cache
        entry, stay as they were; with it they end in the trigger flag."""
        default = self._template_args()
        self.assertEqual(self._template_args(pdl_trigger_at_start=False), default)
        early = self._template_args(pdl_trigger_at_start=True)
        self.assertEqual(early[: len(default)], default)
        self.assertEqual(len(early), len(default) + 1)

    def test_a_covered_step_chooses_the_trigger_per_norm(self):
        norm, other = RMSNorm(8), RMSNorm(8)
        for module in (norm, other):
            module.use_jit_rmsnorm = True
            module.weight.data = module.weight.data.to(torch.bfloat16)
        slots = MegakernelSlots(rmsnorm_pdl_trigger_at_start=lambda n: n is norm)

        def triggers(module, slots):
            kernel = MagicMock()
            x = torch.zeros(2, 8, dtype=torch.bfloat16)
            with (
                # Both defined on CUDA only.
                patch.object(layernorm, "_jit_fused_add_rmsnorm", kernel, create=True),
                patch.object(
                    layernorm, "_JIT_RMSNORM_DTYPES", (torch.bfloat16,), create=True
                ),
                get_forward().scoped(megakernel_slots=slots),
            ):
                module.forward_cuda(x, torch.zeros_like(x))
            return kernel.call_args.kwargs["pdl_trigger_at_start"]

        self.assertTrue(triggers(norm, slots))
        self.assertFalse(triggers(other, slots))
        self.assertFalse(triggers(norm, None))


if __name__ == "__main__":
    unittest.main()
