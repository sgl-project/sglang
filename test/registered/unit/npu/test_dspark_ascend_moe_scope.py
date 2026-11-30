import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.layers.moe.fused_moe_triton.layer import create_moe_dispatcher
from sglang.srt.layers.moe.token_dispatcher import ascend_ops
from sglang.srt.layers.moe.utils import AscendOpsConfig, MoeA2ABackend
from sglang.srt.models import deepseek_v4_dspark as dspark
from sglang.srt.runtime_context import get_flags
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


class TestDSparkAscendMoEModelConstruction(CustomTestCase):
    def test_model_constructs_draft_dispatcher_inside_fallback_scope(self):
        class StopAfterDispatcher(Exception):
            pass

        config = SimpleNamespace(
            num_hidden_layers=4,
            dspark_markov_rank=1,
            n_routed_experts=384,
            num_experts_per_tok=6,
            dspark_n_routed_experts=128,
            dspark_num_experts_per_tok=3,
        )
        modes = AscendOpsConfig(decode="fused_op", ll_combine_alg="fullmesh_v1")
        moe = get_flags().moe
        group = SimpleNamespace(device_group=object(), world_size=8, rank_in_group=0)
        parallel = SimpleNamespace(tp_group=group, moe_ep_group=group)

        def build_dispatcher(config):
            return create_moe_dispatcher(
                SimpleNamespace(
                    num_experts=config.n_routed_experts,
                    num_local_experts=config.n_routed_experts // group.world_size,
                    top_k=config.num_experts_per_tok,
                    hidden_size=4096,
                    num_fused_shared_experts=0,
                    apply_router_weight_on_input=False,
                    no_combine=False,
                    is_gated=True,
                ),
                None,
            )

        draft_dispatchers = []

        def build_stage(*, config, **kwargs):
            draft_dispatchers.append(
                build_dispatcher(dspark._dspark_stage_config(config))
            )
            raise StopAfterDispatcher

        with (
            patch.object(moe, "a2a_backend", MoeA2ABackend.ASCEND_OPS),
            patch.object(moe, "moe_ascend_ops_config", modes),
            patch.object(dspark, "_is_npu", True),
            patch.object(dspark, "_is_cuda", False),
            patch.object(dspark, "is_npu_arch35", return_value=True),
            patch.object(npu_utils, "is_npu_arch35", return_value=True),
            patch.object(dspark, "get_num_fused_shared_experts", return_value=0),
            patch.object(ascend_ops, "get_parallel", return_value=parallel),
            patch.object(dspark, "DSparkV4Stage", side_effect=build_stage),
            envs.SGLANG_DSPARK_ENABLE_MULTI_STREAM.override(False),
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(192),
        ):
            target = build_dispatcher(config)
            with self.assertRaises(StopAfterDispatcher):
                dspark.DeepseekV4ForCausalLMDSpark(config)
            self.assertIs(moe.moe_ascend_ops_config, modes)

        (draft,) = draft_dispatchers
        self.assertIs(target.moe_ascend_ops_config, modes)
        self.assertEqual((target.num_local_experts, target.top_k), (48, 6))
        self.assertEqual((draft.num_local_experts, draft.top_k), (16, 3))
        self.assertEqual(draft.moe_ascend_ops_config.prefill, "alltoallv")
        self.assertEqual(draft.moe_ascend_ops_config.decode, "low_latency")
        self.assertEqual(draft.moe_ascend_ops_config.ll_combine_alg, "fullmesh_v1")


if __name__ == "__main__":
    unittest.main()
