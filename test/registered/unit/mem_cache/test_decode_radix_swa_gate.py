"""A PD decode radix match capped below the SWA tail prefill resends must not be
gated on the tree's SWA values; without that cap, and in every other tree, the
gate stays.

    python -m pytest test/registered/unit/mem_cache/test_decode_radix_swa_gate.py -v
"""

import unittest
from types import SimpleNamespace

from sglang.srt.mem_cache.tree_cache_builder import swa_gates_tree_prefix_match
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDecodeRadixSwaGate(CustomTestCase):
    """A PD decode radix match capped below the SWA tail prefill resends must not
    be gated on the tree's SWA values; without that cap, and in every other tree,
    the gate stays."""

    _TAIL_PREALLOC = SimpleNamespace(page_size=16, alloc_extend_swa_tail=object())

    def _gates(self, allocator=_TAIL_PREALLOC, **disagg):
        with get_context().override_server_args(**disagg):
            return swa_gates_tree_prefix_match(allocator, SimpleNamespace())

    def test_pd_decode_radix_match_with_swa_tail_prealloc_is_not_gated(self):
        self.assertFalse(
            self._gates(
                disaggregation_mode="decode",
                disaggregation_decode_enable_radix_cache=True,
            )
        )

    def test_pd_decode_radix_match_without_the_tail_cap_keeps_the_gate(self):
        decode_radix = dict(
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
        )
        # page_size 1: decode does not cap the match below the SWA tail.
        self.assertTrue(
            self._gates(
                SimpleNamespace(page_size=1, alloc_extend_swa_tail=object()),
                **decode_radix,
            )
        )
        # No SWA tail allocator: same.
        self.assertTrue(self._gates(SimpleNamespace(page_size=16), **decode_radix))

    def test_local_prefill_decode_keeps_the_swa_gate(self):
        # Locally prefilled prompts match through the aggregated path, which
        # does not cap below the SWA tail, so the tree must keep gating.
        self.assertTrue(
            self._gates(
                disaggregation_mode="decode",
                disaggregation_decode_enable_radix_cache=True,
                disaggregation_decode_enable_local_prefill=True,
                chunked_prefill_size=1024,
            )
        )

    def test_other_trees_keep_the_swa_gate(self):
        self.assertTrue(self._gates(disaggregation_mode="null"))
        self.assertTrue(self._gates(disaggregation_mode="prefill"))
        self.assertTrue(
            self._gates(
                disaggregation_mode="decode",
                disaggregation_decode_enable_radix_cache=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
