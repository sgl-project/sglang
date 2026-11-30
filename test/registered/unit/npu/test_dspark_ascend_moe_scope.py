import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.srt.models import deepseek_v4_dspark as dspark
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestDSparkAscendMoEScope(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.target = SimpleNamespace(
            n_routed_experts=384,
            num_experts_per_tok=6,
            dspark_n_routed_experts=128,
            dspark_num_experts_per_tok=3,
        )
        self.moe = SimpleNamespace(moe_ascend_ops_config=None)
        for name, value in (
            ("_is_npu", True),
            ("is_npu_arch35", lambda: True),
            (
                "get_moe_a2a_backend",
                lambda: SimpleNamespace(is_ascend_ops=lambda: True),
            ),
            ("get_flags", lambda: SimpleNamespace(moe=self.moe)),
            ("get_moe_ascend_ops_config", lambda: self.moe.moe_ascend_ops_config),
        ):
            scope = patch.object(dspark, name, value)
            scope.start()
            self.addCleanup(scope.stop)

    def test_only_requested_fused_phases_fall_back(self):
        for prefill, decode, expected in (
            ("fused_op", "fused_op", ("alltoallv", "low_latency")),
            ("allgather", "fused_op", ("allgather", "low_latency")),
            ("fused_op", "low_latency", ("alltoallv", "low_latency")),
            ("alltoallv", "low_latency", ("alltoallv", "low_latency")),
        ):
            with self.subTest(prefill=prefill, decode=decode):
                original = AscendOpsConfig(prefill=prefill, decode=decode)
                self.moe.moe_ascend_ops_config = original
                with dspark._dspark_stage_moe_scope(self.target):
                    draft = self.moe.moe_ascend_ops_config
                    self.assertEqual((draft.prefill, draft.decode), expected)
                    self.assertEqual(draft.ll_dispatch_alg, original.ll_dispatch_alg)
                    self.assertEqual(draft.ll_combine_alg, original.ll_combine_alg)
                self.assertIs(self.moe.moe_ascend_ops_config, original)

    def test_matching_geometry_keeps_target_config(self):
        original = AscendOpsConfig(prefill="fused_op", decode="fused_op")
        self.moe.moe_ascend_ops_config = original
        self.target.dspark_n_routed_experts = self.target.n_routed_experts
        self.target.dspark_num_experts_per_tok = self.target.num_experts_per_tok
        with dspark._dspark_stage_moe_scope(self.target):
            self.assertIs(self.moe.moe_ascend_ops_config, original)

    def test_target_config_restored_after_draft_constructor_error(self):
        original = AscendOpsConfig(prefill="fused_op", decode="fused_op")
        self.moe.moe_ascend_ops_config = original
        with self.assertRaisesRegex(RuntimeError, "draft construction failed"):
            with dspark._dspark_stage_moe_scope(self.target):
                self.assertEqual(self.moe.moe_ascend_ops_config.decode, "low_latency")
                raise RuntimeError("draft construction failed")
        self.assertIs(self.moe.moe_ascend_ops_config, original)


if __name__ == "__main__":
    unittest.main()
