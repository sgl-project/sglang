import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.utils import AscendOpsConfig, MoeA2ABackend
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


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
        self.parallel = parallel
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

    def test_workspace_matches_forward_dispatch(self):
        import sglang.srt.layers.quantization  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization import (
            dtype_utils,
            moe_methods,
        )

        layer = self.experts
        config = layer.moe_runner_config
        config.layer = layer
        layer.w13_weight = layer.w2_weight = torch.zeros(1, 2, 2, dtype=torch.uint8)
        layer.w13_weight_scale = layer.w2_weight_scale = torch.zeros(
            1, 2, 2, 2, dtype=torch.uint8
        )
        x = torch.ones(1, 64, dtype=torch.bfloat16)
        ids = torch.arange(8).view(1, 8)
        state = self.dispatcher._dispatch_fused_op(
            x, torch.ones(1, 8), ids, True
        ).forward_state
        operator, allocate = Mock(return_value=(x, None)), Mock()
        with (
            patch.object(dtype_utils, "_get_float4_e2m1fn_x2_dtype", return_value=296),
            patch.object(
                mega_moe,
                "get_buffer",
                side_effect=lambda k, f: self.buffers.setdefault(k, f()),
            ),
            patch.object(mega_moe, "_mega_moe_ops", return_value=(operator, allocate)),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            for method, activation, weight in (
                (moe_methods.NPUMXFP8MoEMethod, torch.float8_e4m3fn, None),
                (moe_methods.NPUW4A8MXFP4MoEMethod, torch.float8_e4m3fn, 296),
                (moe_methods.NPUW4A4MXFP4MoEMethod, 296, 296),
            ):
                self.buffers.clear()
                allocate.reset_mock()
                layer.w13_kernel = layer.w2_kernel = Mock(spec=method)
                mega_moe.prepare_arch35_workspace(self.model, "cpu")
                self.assertEqual(allocate.called, activation == 296)
                mega_moe.run_mega_moe(x, config, state)
                allocate.assert_called_once()
                self.assertEqual(
                    allocate.call_args.kwargs["dispatch_quant_out_dtype"], activation
                )
                for key in ("weight1_type", "weight2_type"):
                    self.assertEqual(operator.call_args.kwargs.get(key), weight)
            with self.assertRaisesRegex(ValueError, "identical symmetric"):
                mega_moe._get_symm_buffer("cpu", config, self.group, 32769, 4, 4, 296)

    def test_interleave_prefill_capacity(self):
        """Size the shared buffer for padded CP shards and unsplit verify rows."""
        from sglang.srt.layers.layer_boundary.contracts import BatchVariant
        from sglang.srt.layers.layer_boundary.layout import CpTransportPolicy, TokenAxis
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        parallel = self.parallel
        parallel.attn_tp_size = parallel.pp_size = 1
        parallel.attn_cp_size = 8
        parallel.attn_cp_group = parallel.moe_ep_group
        parallel.enable_prefill_cp = True
        parallel.enable_cp_tp_group_sharing = True
        schedule = SimpleNamespace(
            chunked_prefill_size=32769, enable_mixed_chunk=False, max_running_requests=8
        )
        for attr, value in (
            ("runtime_context.get_schedule", schedule),
            ("runtime_context.max_speculative_num_draft_tokens", 5),
            ("layers.cp.base.is_interleave", True),
            ("layers.cp.padding.get_cp_padding_align_size", 8),
            (
                "layers.layer_boundary.layout.resolve_cp_transport_policy",
                CpTransportPolicy.ATTN_CP_EQUAL,
            ),
        ):
            self.enterContext(patch("sglang.srt." + attr, return_value=value))

        def attach(model, experts):
            layer = Mock()
            layer.mlp.experts = experts
            path = Mock()
            path.entry.input_rows.sharded = {TokenAxis.ATTN_CP}
            layer.ffn_boundary.plan.paths = {
                BatchVariant.ORDINARY: Mock(),
                BatchVariant.CONTEXT_PARALLEL: path,
            }
            model.modules.return_value = [layer, experts]
            return path

        attach(self.model, self.experts)
        draft = Mock()
        with envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(8192):
            other = type(self.dispatcher)(
                self.experts.moe_runner_config, self.dispatcher.moe_ascend_ops_config
            )
        path = attach(draft.model, SimpleNamespace(dispatcher=other))
        kwargs = dict(
            model_type="glm5_next_text",
            eager_prefill=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            draft_parallel_layout=SimpleNamespace(disable_cp=False, local_dp=False),
            draft_runners=(draft,),
        )
        # One unsharded draft vetoes shrinking the entire EP group.
        path.entry.input_rows.sharded = set()
        mega_moe.configure_arch35_prefill_capacity(self.model, **kwargs)
        self.assertEqual(self.dispatcher._fused_buffer_capacity, 32769)
        path.entry.input_rows.sharded = {TokenAxis.ATTN_CP}
        for requests, bound in ((1025, 5125), (8, 4104)):
            schedule.max_running_requests = requests
            mega_moe.configure_arch35_prefill_capacity(self.model, **kwargs)
            for dispatcher in (self.dispatcher, other):
                dispatch = dispatcher._dispatch_fused_op
                state = dispatch(torch.empty(bound, 1), None, None, True).forward_state
                self.assertEqual(state.buffer_capacity, 8192)  # Preserve decode.
                with self.assertRaisesRegex(ValueError, f"capacity of {bound}"):
                    dispatch(torch.empty(bound + 1, 1), None, None, True)

        # With no draft and a smaller decode phase, use the exact CP shard.
        schedule.chunked_prefill_size = 40960
        with (
            patch(
                "sglang.srt.layers.moe.token_dispatcher.ascend_ops.max_prefill_buffer_tokens",
                return_value=40960,
            ),
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(256),
        ):
            self.experts.dispatcher = type(self.dispatcher)(
                self.experts.moe_runner_config, self.dispatcher.moe_ascend_ops_config
            )
        mega_moe.configure_arch35_prefill_capacity(
            self.model, model_type="glm5_next_text", eager_prefill=True
        )
        state = self.experts.dispatcher._dispatch_fused_op(
            torch.empty(5120, 1), None, None, True
        ).forward_state
        self.assertEqual(state.buffer_capacity, 5120)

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
