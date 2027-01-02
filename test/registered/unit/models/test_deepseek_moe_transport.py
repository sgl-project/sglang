"""DeepSeek MoE transport tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.layer_boundary.layout import Layout, SumGroup, TokenAxis
from sglang.srt.layers.layer_boundary.output import DeferredFinalize
from sglang.srt.layers.layer_boundary.row_transport import TransportRows
from sglang.srt.models.deepseek_common import moe_transport
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestOverlappedTransport(unittest.TestCase):
    def test_eager_skips_leader_lane_flag(self):
        from sglang.srt.models import deepseek_v4_boundary as boundary

        with (
            patch.object(boundary, "get_is_capture_mode", return_value=False),
            patch.object(boundary, "envs") as flags,
        ):
            self.assertFalse(boundary._use_moe_leader_lane(None, cp=False))
            flags.SGLANG_DSV41_MOE_LEADER_LANE.get.assert_not_called()

    def test_interleaved_microbatches_keep_events_and_buffers_separate(self):
        trace = []
        compute = SimpleNamespace(
            wait_event=lambda event: trace.append(("wait", event.key))
        )
        buffers = {}

        def buffer(key, n, h, dtype, device):
            value = torch.empty(n, h, dtype=dtype, device=device)
            buffers[key] = value
            return value

        def gather(out, value, batch, sizes, *, event_key):
            trace.append(("gather", batch.sub))
            out.copy_(torch.cat((value, value + 10)))
            return event(event_key), value

        def event(key):
            return SimpleNamespace(
                key=key, record=lambda stream: trace.append(("record", key))
            )

        def combine(out, value, sizes, *, event_key):
            trace.append(("combine", event_key))
            out.copy_(value[: out.shape[0]] * 2)
            return event(event_key)

        layer = SimpleNamespace(
            mlp=SimpleNamespace(shared_experts=None, _shared_expert_tp1=False)
        )
        inputs = (torch.arange(6.0).view(2, 3), torch.tensor([[7.0, 11.0, 13.0]]))
        batches = [
            SimpleNamespace(sub=i, _tbo_tp_sizes=[rows, rows])
            for i, rows in enumerate((2, 1))
        ]
        lengths = [4, 2]
        with (
            patch(
                "sglang.srt.models.deepseek_common.moe_transport.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: True),
            ),
            patch.object(torch.cuda, "current_stream", return_value=compute),
            patch.object(
                moe_transport, "get_tbo_persistent_buffer", side_effect=buffer
            ),
            patch.object(
                moe_transport, "get_global_dp_buffer_len", side_effect=lengths
            ),
            patch.object(moe_transport, "get_local_dp_buffer_len", side_effect=[2, 1]),
            patch.object(moe_transport, "dp_gather_async", side_effect=gather),
            patch.object(
                moe_transport, "dp_reduce_scatterv_async", side_effect=combine
            ),
        ):
            calls = [
                moe_transport.OverlappedMoeTransport(
                    layer.mlp,
                    x,
                    batch,
                    i,
                    TransportRows(
                        Layout(frozenset()),
                        Layout(frozenset()),
                        Layout(frozenset()),
                        SumGroup.MOE_OUTPUT,
                    ),
                )
                for i, (x, batch) in enumerate(zip(inputs, batches))
            ]
            for call in calls:
                with self.assertRaisesRegex(RuntimeError, "combine wait"):
                    call.prepare_output(call.input)
                call.issue_gather()
            for call in calls:
                x = call.wait_gather()
                call.issue_combine(x * 3)
            for call, expected in zip(calls, inputs):
                output = call.wait_combine()
                torch.testing.assert_close(call.prepare_output(output), expected * 6)
                self.assertIsNone(call.gather_keepalive)
                self.assertIsNone(call.combine_keepalive)
                self.assertIsNone(call.global_hidden)
                with self.assertRaisesRegex(RuntimeError, "not issued"):
                    call.wait_combine()
        self.assertEqual(
            [x for x in trace if x[0] == "gather"], [("gather", 0), ("gather", 1)]
        )
        self.assertIsNot(buffers[("gh", 0)], buffers[("gh", 1)])

    def test_a_micro_batch_empty_on_every_rank_runs_no_experts(self):
        def experts(*args, **kwargs):
            raise AssertionError("the experts ran on an empty micro-batch")

        layer = SimpleNamespace(mlp=experts)
        batch = SimpleNamespace(_tbo_global_input_ids=torch.empty(0, dtype=torch.long))
        output = moe_transport._tbo_run_moe(layer, torch.empty(0, 3), batch, False)
        self.assertEqual(tuple(output.shape), (0, 3))


class TestV4ReductionPolicy(CustomTestCase):
    def _run_return(
        self, policy, path, *, max_len=True, variable=False, ep=False, tp=2
    ):
        from sglang.srt.distributed import communication_op
        from sglang.srt.layers import dp_attention
        from sglang.srt.layers.layer_boundary import ops
        from sglang.srt.layers.moe.utils import reduce_moe_output
        from sglang.srt.models.deepseek_v4_boundary import MoeTransport
        from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin

        events = []
        source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

        def all_reduce(value):
            events.append("ar")
            return value * tp

        def combine(output, value, kind):
            events.append(kind)
            output.copy_(value[:2] * tp)

        def gather(
            out, value, batch, cp_shard_counts=None, *, attn_tp_replicated=False
        ):
            self.assertFalse(attn_tp_replicated)
            out.copy_(torch.cat((value, value + 10)))

        def scatter(output, value, batch):
            events.append("scatter")
            output.copy_(value[:2])

        class Experts:
            shared_experts = True
            _shared_expert_tp1 = True

            def _forward_shared_experts(self, value):
                return value * 0.5

            def __call__(self, value, batch, **kwargs):
                assert kwargs["skip_shared_experts"]
                return reduce_moe_output(value * 3)

        layer = SimpleNamespace(
            mlp=Experts(),
            config=SimpleNamespace(model_type="deepseek_v4"),
            boundary_reduction=policy,
            boundary_mhc_fusions=False,
        )
        batch = SimpleNamespace(
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: max_len)
        )
        group = SimpleNamespace(
            world_size=tp,
            reduce_scatterv=lambda value, *, output, sizes: combine(
                output, value, "rsv"
            ),
        )
        rows = TransportRows(
            Layout(frozenset({TokenAxis.ATTN_DP})),
            Layout(frozenset()),
            Layout(frozenset({TokenAxis.ATTN_DP})),
            SumGroup.MOE_OUTPUT,
        )
        with (
            get_parallel().override(
                tp_size=tp,
                tp_rank=0,
                tp_group=group,
                attn_dp_size=2,
                dp_lane_group=None,
                attn_tp_group=SimpleNamespace(world_size=tp // 2),
                attn_tp_size=tp // 2,
                attn_cp_size=1,
                moe_tp_size=tp,
                moe_ep_size=1,
                moe_dp_size=1,
                dwdp_size=1,
            ),
            patch.object(moe_transport, "_is_hip", False),
            patch.object(moe_transport, "SHARED_EXPERT_LOCAL", True),
            patch.object(moe_transport, "is_cp_active", return_value=False),
            patch.object(moe_transport, "get_is_extend_in_batch", return_value=False),
            patch.object(dp_attention, "is_dp_gatherv_active", return_value=variable),
            patch.object(
                moe_transport, "should_use_dp_reduce_scatterv", return_value=ep
            ),
            patch.object(ops, "get_dp_global_num_tokens", return_value=[2, 2]),
            patch.object(
                ops, "get_global_dp_buffer", side_effect=lambda _: torch.empty(4, 2)
            ),
            patch.object(
                ops, "get_local_dp_buffer", side_effect=lambda _: torch.empty(2, 2)
            ),
            patch.object(ops, "dp_gather_replicate", side_effect=gather),
            patch.object(
                ops,
                "dp_reduce_scatter_tensor",
                side_effect=lambda out, value: combine(out, value, "rs"),
            ),
            patch.object(ops, "dp_scatter", side_effect=scatter),
            patch.object(
                communication_op,
                "tensor_model_parallel_all_reduce",
                side_effect=all_reduce,
            ),
            patch.object(
                communication_op,
                "moe_tensor_model_parallel_all_reduce",
                side_effect=all_reduce,
            ),
        ):
            if path == "cuda":
                call = SimpleNamespace(input_ids=None, input_ids_global=None)
                transport = MoeTransport(layer, source, batch, call, rows)
                with transport.scope():
                    output = transport.prepare_output(transport.input * 3)
                if isinstance(output, DeferredFinalize):
                    output = output.complete()
                output = transport.return_output(output)
            else:
                output = NonCudaDecoderMixin._run_moe_ffn_dp_sync(
                    layer, source, batch, input_ids=None, input_ids_global=None
                )
        torch.testing.assert_close(output, source * (3 * tp + 0.5))
        return events

    def test_policy_selects_one_sum_and_adds_local_shared_output_once(self):
        policies = ("ar", "rs", "rsv", "rs+rsv")
        cases = (
            ({}, ("ar", "rs", "ar", "rs")),
            ({"ep": True}, ("ar", "rs", "rsv", "rsv")),
            ({"max_len": False, "variable": True}, ("ar", "ar", "rsv", "rsv")),
            ({"tp": 4}, ("ar", "ar", "ar", "ar")),
        )
        with get_context().override_server_args(
            moe_a2a_backend="none", moe_runner_backend="triton"
        ):
            for path in ("cuda", "non_cuda"):
                for settings, expected in cases:
                    for policy, reduction in zip(policies, expected):
                        with self.subTest(path=path, policy=policy, **settings):
                            events = self._run_return(policy, path, **settings)
                            self.assertEqual(
                                events,
                                ["ar", "scatter"] if reduction == "ar" else [reduction],
                            )

    def test_layers_retain_their_model_policy_after_construction_scope_exits(self):
        from sglang.srt.configs.model_execution import (
            ModelExecutionConfig,
            ModelRole,
            draft_model_scope,
            model_role_scope,
        )
        from sglang.srt.layers.moe.utils import (
            MoeA2ABackend,
            MoeBackends,
            MoeRunnerBackend,
        )
        from sglang.srt.models import deepseek_v4
        from sglang.srt.runtime_context import install_model_execution_configs

        config = SimpleNamespace(
            hidden_size=4,
            hc_pre_from_prev_sublayer=False,
            model_type="deepseek_v4",
            hc_mult=2,
            hc_sinkhorn_iters=4,
            hc_eps=1e-6,
            rms_norm_eps=1e-5,
        )
        with (
            get_context().override_server_args(boundary_reduction="ar"),
            patch.object(
                deepseek_v4.DeepseekV4DecoderLayerBase,
                "_build_self_attn",
                return_value=torch.nn.Identity(),
            ),
            patch.object(
                deepseek_v4.deepseek_v2,
                "DeepseekV2MoE",
                side_effect=lambda **_: torch.nn.Identity(),
            ),
            patch.object(deepseek_v4, "_use_aiter", False),
            patch.object(deepseek_v4, "_is_hip", False),
            patch.object(deepseek_v4, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(deepseek_v4, "_use_fused_mhc_post_pre", return_value=False),
        ):
            install_model_execution_configs(
                {
                    role: ModelExecutionConfig(
                        moe_backends=MoeBackends(
                            runner_backend=MoeRunnerBackend.TRITON,
                            a2a_backend=MoeA2ABackend.NONE,
                            boundary_reduction=policy,
                        )
                    )
                    for role, policy in (
                        (ModelRole.TARGET, "ar"),
                        (ModelRole.DRAFT, "rsv"),
                    )
                }
            )
            with model_role_scope(ModelRole.TARGET):
                target = deepseek_v4.DeepseekV4DecoderLayerBase(config, 0)
                with draft_model_scope():
                    draft = deepseek_v4.DeepseekV4DecoderLayerBase(
                        config, 0, is_nextn=True
                    )
                self.assertEqual(target.boundary_reduction, "ar")
                self.assertEqual(draft.boundary_reduction, "rsv")


class TestAttnTpScatterAllGather(CustomTestCase):
    def _run_all_ranks(
        self,
        total_rows: int,
        attn_tp_size: int,
        *,
        is_cuda: bool,
        is_hip: bool,
    ):
        hidden = 4
        source = torch.arange(total_rows * hidden, dtype=torch.float32).view(
            total_rows, hidden
        )
        expected_shards = [chunk * 2.0 for chunk in source.tensor_split(attn_tp_size)]
        max_rows = max(chunk.shape[0] for chunk in expected_shards)
        padded_shards = [
            (
                chunk
                if chunk.shape[0] == max_rows
                else torch.cat(
                    (
                        chunk,
                        chunk.new_zeros((max_rows - chunk.shape[0], hidden)),
                    )
                )
            )
            for chunk in expected_shards
        ]
        padded_full = torch.cat(padded_shards) if max_rows > 0 else source
        moe = SimpleNamespace(shared_experts=None, _shared_expert_tp1=False)
        batch = SimpleNamespace()
        per_rank_calls = []
        outputs = []

        for rank in range(attn_tp_size):
            calls = []

            def tensor_ag(output, local):
                calls.append(("tensor", tuple(output.shape), tuple(local.shape)))
                self.assertTrue(local.is_contiguous())
                torch.testing.assert_close(local, padded_shards[rank])
                output.copy_(padded_full)
                return output

            def list_ag(output_list, local):
                calls.append(
                    ("list", [tuple(t.shape) for t in output_list], tuple(local.shape))
                )
                self.assertTrue(local.is_contiguous())
                torch.testing.assert_close(local, expected_shards[rank])
                for dst, src in zip(output_list, expected_shards):
                    dst.copy_(src)

            with (
                get_parallel().override(
                    attn_tp_size=attn_tp_size,
                    attn_tp_rank=rank,
                    attn_dp_size=1,
                    attn_cp_size=1,
                ),
                patch.object(moe_transport, "_is_cuda", is_cuda),
                patch.object(moe_transport, "_is_hip", is_hip),
                patch.object(
                    moe_transport,
                    "get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_none=lambda: False),
                ),
                patch.object(
                    moe_transport,
                    "attn_tp_all_gather_into_tensor",
                    side_effect=tensor_ag,
                ),
                patch.object(
                    moe_transport,
                    "attn_tp_all_gather",
                    side_effect=list_ag,
                ),
            ):
                transport = moe_transport.MoeRowTransport(
                    moe,
                    source,
                    batch,
                    None,
                    None,
                    boundary_reduction="ar",
                    use_cp=False,
                    moe_gather=False,
                    attn_scatter=True,
                )
                outputs.append(transport.return_output(transport.input * 2.0))
            per_rank_calls.append(calls)

        for out in outputs:
            torch.testing.assert_close(out, source * 2.0)
        return per_rank_calls

    def test_cuda_equal_tp4_tp8_chunks_use_tensor_all_gather(self):
        for attn_tp_size, total_rows in ((4, 4), (4, 12), (8, 8), (8, 16)):
            with self.subTest(attn_tp_size=attn_tp_size, total_rows=total_rows):
                per_rank_calls = self._run_all_ranks(
                    total_rows, attn_tp_size, is_cuda=True, is_hip=False
                )
                shard = total_rows // attn_tp_size
                for calls in per_rank_calls:
                    self.assertEqual(calls, [("tensor", (total_rows, 4), (shard, 4))])

    def test_cuda_other_sizes_and_splits_keep_list_all_gather(self):
        cases = (
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 3),
            (2, 256),
            (4, 0),
            (4, 1),
            (4, 5),
            (8, 3),
            (8, 19),
            (16, 16),
        )
        for attn_tp_size, total_rows in cases:
            with self.subTest(attn_tp_size=attn_tp_size, total_rows=total_rows):
                per_rank_calls = self._run_all_ranks(
                    total_rows, attn_tp_size, is_cuda=True, is_hip=False
                )
                for calls in per_rank_calls:
                    self.assertEqual([kind for kind, _, _ in calls], ["list"])

    def test_hip_and_non_cuda_keep_existing_paths(self):
        for total_rows in (2, 3):
            with self.subTest(platform="hip", total_rows=total_rows):
                per_rank_calls = self._run_all_ranks(
                    total_rows, 2, is_cuda=False, is_hip=True
                )
                for calls in per_rank_calls:
                    self.assertEqual([kind for kind, _, _ in calls], ["tensor"])

        per_rank_calls = self._run_all_ranks(4, 4, is_cuda=False, is_hip=False)
        for calls in per_rank_calls:
            self.assertEqual([kind for kind, _, _ in calls], ["list"])


if __name__ == "__main__":
    unittest.main()
