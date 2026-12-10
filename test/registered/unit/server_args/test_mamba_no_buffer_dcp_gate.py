"""no_buffer mamba radix cache cannot run with decode context parallelism.

DCP widens the allocator page to page_size * dcp_size, so MambaComponent
sees a page size above 1 and asserts at radix-cache construction, after
weights load. The combination must be rejected during argument
validation instead. handle_mamba_radix_cache only dispatches to
validate_mamba_no_buffer when the radix cache is on and the resolved
strategy is no_buffer, so extra_buffer and radix-off launches never
reach this gate.
"""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.mamba_hook import validate_mamba_no_buffer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ARCH = "Qwen3NextForCausalLM"


def _view(**kw):
    base = dict(
        page_size=1,
        disable_overlap_schedule=True,
        attention_backend="fa3",
        dcp_size=1,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class TestMambaNoBufferDcpGate(CustomTestCase):
    def test_dcp_above_one_is_rejected(self):
        for dcp_size in (2, 4):
            with self.subTest(dcp_size=dcp_size):
                with self.assertRaisesRegex(
                    AssertionError, "no_buffer is not supported with"
                ):
                    validate_mamba_no_buffer(_view(dcp_size=dcp_size), _ARCH)

    def test_dcp_above_one_is_rejected_without_explicit_page_size(self):
        with self.assertRaisesRegex(AssertionError, "extra_buffer"):
            validate_mamba_no_buffer(_view(dcp_size=2, page_size=None), _ARCH)

    def test_dcp_one_is_accepted(self):
        validate_mamba_no_buffer(_view(dcp_size=1), _ARCH)
        validate_mamba_no_buffer(_view(dcp_size=1, page_size=None), _ARCH)


if __name__ == "__main__":
    unittest.main()
