"""PD + prefill-CP must bypass the legacy radix prefix cache.

Pins the SAIL DSA prefix-cache bypass gate: a PD worker with prefill CP
configured, either through the explicit flag or through CP topology alone,
always bypasses radix prefix reuse (CP-aware KV resharding cannot serve
radix hits), while the flag alone on a non-PD worker keeps prefix reuse
available. PD + CP topology triggers bypass so radix cache is never reopened
for that configuration.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _bypass_supported(
    *, disaggregation_mode: str, enable_prefill_cp: bool, attn_cp_size: int = 1
):
    from sglang.srt.hardware_backend.sail.attention import dsa_cp_prefix_cache_supported

    with (
        patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=disaggregation_mode),
        ),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(
                enable_prefill_cp=enable_prefill_cp, attn_cp_size=attn_cp_size
            ),
        ),
    ):
        return dsa_cp_prefix_cache_supported()


class TestDsaCpPrefixCacheBypass(CustomTestCase):
    def test_pd_with_prefill_cp_bypasses_prefix_cache(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                self.assertFalse(
                    _bypass_supported(disaggregation_mode=mode, enable_prefill_cp=True)
                )

    def test_pd_cp_topology_without_flag_bypasses_prefix_cache(self):
        # CP topology alone triggers bypass; do not reopen radix cache for
        # PD + CP when the explicit flag is absent.
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                self.assertFalse(
                    _bypass_supported(
                        disaggregation_mode=mode,
                        enable_prefill_cp=False,
                        attn_cp_size=8,
                    )
                )

    def test_standalone_prefill_cp_keeps_prefix_cache(self):
        self.assertTrue(
            _bypass_supported(
                disaggregation_mode="null", enable_prefill_cp=True, attn_cp_size=8
            )
        )


if __name__ == "__main__":
    unittest.main()
