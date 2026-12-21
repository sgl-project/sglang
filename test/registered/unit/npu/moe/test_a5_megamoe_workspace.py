import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.utils import AscendOpsConfig, MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestArch35Workspace(CustomTestCase):
    def setUp(self):
        super().setUp()
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.token_dispatcher import ascend_ops

        self.group = Mock()
        ep = Mock(device_group=self.group, world_size=8, rank_in_group=0)
        parallel = SimpleNamespace(
            moe_ep_group=ep,
            attn_tp_group=ep,
            tp_group=ep,
            attn_tp_size=8,
            dcp_size=8,
            moe_ep_size=8,
            attn_cp_size=1,
            attn_dp_enabled=False,
            moe_tp_size=1,
        )
        config = MoeRunnerConfig(
            num_experts=256,
            num_local_experts=32,
            top_k=8,
            hidden_size=6144,
            intermediate_size_per_partition=2048,
            is_gated=True,
        )
        ops = AscendOpsConfig(prefill="fused_op", decode="fused_op")
        self.buffers = {}
        for target, value in (
            ("hardware_backend.npu.utils.is_npu_arch35", True),
            ("layers.moe.utils.get_moe_a2a_backend", MoeA2ABackend.ASCEND_OPS),
            ("layers.moe.utils.get_moe_ascend_ops_config", ops),
            ("layers.moe.token_dispatcher.ascend_ops.get_parallel", parallel),
            ("layers.moe.token_dispatcher.ascend_ops.is_dp_attention_enabled", False),
            ("layers.moe.token_dispatcher.ascend_ops.max_prefill_buffer_tokens", 32769),
            ("hardware_backend.npu.moe.mega_moe.get_parallel", parallel),
            (
                "hardware_backend.npu.moe.mega_moe.get_resources",
                SimpleNamespace(buffers=self.buffers),
            ),
        ):
            self.enterContext(patch("sglang.srt." + target, return_value=value))
        with envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(8192):
            self.dispatcher = ascend_ops.AscendOpsDispatcher(config, ops)
        self.experts = SimpleNamespace(
            dispatcher=self.dispatcher, moe_runner_config=config
        )
        self.model = Mock()
        self.model.modules.return_value = [self.experts]

    def test_resident_buffer_geometry(self):
        import sglang.srt.layers.quantization  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUW4A4MXFP4MoEMethod,
        )

        self.experts.w2_kernel = Mock(spec=NPUW4A4MXFP4MoEMethod)
        allocate = Mock()
        with (
            patch(
                "sglang.srt.hardware_backend.npu.quantization.dtype_utils._get_float4_e2m1fn_x2_dtype",
                return_value=296,
            ),
            patch.object(
                mega_moe,
                "get_buffer",
                side_effect=lambda k, f: self.buffers.setdefault(k, f()),
            ),
            patch.object(mega_moe, "_mega_moe_ops", return_value=(None, allocate)),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            mega_moe.prepare_arch35_workspace(self.model, "cpu")
            mega_moe.prepare_arch35_workspace(self.model, "cpu")
            config = self.experts.moe_runner_config
            with self.assertRaisesRegex(ValueError, "identical symmetric"):
                mega_moe._get_symm_buffer("cpu", config, self.group, 32769, 4, 4, 296)
        allocate.assert_called_once()
        self.assertEqual(allocate.call_args.kwargs["num_max_tokens_per_rank"], 32769)
        self.assertEqual(allocate.call_args.kwargs["dispatch_quant_out_dtype"], 296)

    def test_prefill_bound_requires_all_paths_sharded(self):
        from sglang.srt.layers.layer_boundary.layout import TokenAxis

        layer = Mock()
        layer.mlp.experts = self.experts
        normal, fallback = Mock(), Mock()
        normal.entry.input_rows.sharded = {TokenAxis.ATTN_TP}
        layer.ffn_boundary.plan.paths = {"normal": normal, "fallback": fallback}
        self.model.modules.return_value.append(layer)
        schedule = SimpleNamespace(chunked_prefill_size=32769, enable_mixed_chunk=False)
        with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
            for sliced, mixed, bound in (
                (False, False, 32769),
                (True, True, 32769),
                (True, False, 4097),
            ):
                fallback.entry.input_rows.sharded = (
                    {TokenAxis.ATTN_TP} if sliced else set()
                )
                schedule.enable_mixed_chunk = mixed
                mega_moe.configure_arch35_prefill_capacity(
                    self.model, model_type="glm_moe_dsa", eager_prefill=True
                )
                dispatch = self.dispatcher._dispatch_fused_op
                state = dispatch(torch.empty(0, 1), None, None, True).forward_state
                self.assertEqual(state.buffer_capacity, max(bound, 8192))
                with self.assertRaisesRegex(ValueError, f"capacity of {bound}"):
                    dispatch(torch.empty(bound + 1, 1), None, None, True)


if __name__ == "__main__":
    unittest.main()
