"""Muse Spark's GEMM + all-gather and fused finalize all-reduce TP gates."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.models import muse_spark
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestTpGates(CustomTestCase):
    def gathers(self, tp, capability, sliced=False):
        with (
            patch.object(
                muse_spark.torch.cuda, "get_device_capability", return_value=capability
            ),
            patch.object(muse_spark.glue, "sliced_projection_gpu", return_value=sliced),
        ):
            return muse_spark._gathers_projection(tp)

    def test_gathers_projection(self):
        for tp, expected in ((1, False), (2, False), (4, True), (8, True), (16, True)):
            self.assertEqual(self.gathers(tp, (10, 3), sliced=True), expected)
        self.assertTrue(self.gathers(8, (10, 0)))
        for tp in (2, 4, 16):
            self.assertFalse(self.gathers(tp, (10, 0)))
        for tp, expected in ((2, False), (4, True), (8, True), (16, False)):
            self.assertEqual(self.gathers(tp, (9, 0), sliced=True), expected)
        self.assertFalse(self.gathers(8, (9, 0)))

    def test_finalize_all_reduce_eligible(self):
        def eligible(tp=8, ep=8, dp=False, capability=(10, 3)):
            return muse_spark._finalize_all_reduce_eligible(
                tp_size=tp, moe_ep_size=ep, dp_attention=dp, capability=capability
            )

        for tp, expected in ((1, False), (2, False), (4, True), (8, True), (16, True)):
            self.assertEqual(eligible(tp=tp, ep=tp), expected)
        self.assertFalse(eligible(ep=1))
        self.assertFalse(eligible(dp=True))
        self.assertFalse(eligible(capability=(9, 0)))
        self.assertTrue(eligible(capability=(10, 0)))
        self.assertFalse(eligible(tp=16, ep=16, capability=(10, 0)))

    def test_projection_slot_tp_worlds(self):
        from sglang.srt.layers.communication import muse_spark_gemm_ag as g

        for tp, reserved in ((1, False), (2, False), (4, True), (16, True)):
            parallel = SimpleNamespace(
                tp_size=tp, tp_group=SimpleNamespace(cpu_group=None, device=None)
            )
            with (
                patch.object(g, "_PROJECTION_SLOT_BYTES", 0),
                patch.object(g, "_LEASE", None),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.distributed.device_communicators.symm_workspace."
                    "is_multicast_supported",
                    return_value=True,
                ),
            ):
                g.reserve_projection_workspace(8192)
                # 512 gathered rows of 8192 BF16 values.
                self.assertEqual(
                    g._PROJECTION_SLOT_BYTES, (8 << 20) if reserved else 0, f"tp={tp}"
                )


if __name__ == "__main__":
    unittest.main()
