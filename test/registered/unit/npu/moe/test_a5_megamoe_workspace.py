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

    def test_dspark_reuses_only_compatible_target_storage(self):
        """A smaller draft may share storage but not across FFN layouts or Combine modes."""
        target = dict(
            hidden=5120,
            intermediate_hidden=2048,
            num_shared_experts=1,
            num_experts=256,
            num_topk=8,
            num_max_tokens_per_rank=4096,
        )
        draft = dict(target, num_experts=128, num_topk=4, num_max_tokens_per_rank=128)
        storage = object()
        buffers = {(False, False): (target, storage)}

        def borrow(low_latency=False, **layout):
            provider = SimpleNamespace(
                geometry=dict(draft, **layout),
                low_latency=low_latency,
                buffer_key=lambda is_draft: (is_draft, low_latency),
            )
            return mega_moe._draft_workspace_base(buffers, provider)

        with patch.object(
            mega_moe,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm="DSPARK"),
        ):
            self.assertIs(borrow(), storage)
            self.assertIsNone(borrow(intermediate_hidden=1024))
            self.assertIsNone(borrow(low_latency=None))
            self.assertIsNone(borrow(num_max_tokens_per_rank=4097))

            buffers[(False, None)] = (target, storage)
            self.assertIsNone(borrow(low_latency=None))
            self.assertIs(borrow(low_latency=None, **target), storage)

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
