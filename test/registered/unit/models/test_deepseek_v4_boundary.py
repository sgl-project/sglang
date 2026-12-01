"""mHC consumer ownership, replicated shared add, and source row contracts."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.layer_boundary.layout import Layout, SumGroup
from sglang.srt.layers.layer_boundary.row_transport import TransportRows
from sglang.srt.models import deepseek_v4_boundary as boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_common import moe_transport
from sglang.srt.models.deepseek_v2 import TpAlignedMoEOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestHcConsumer(unittest.TestCase):
    def test_dspark_tap_hands_materialized_stream_to_next_layer(self):
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4

        class Layer(torch.nn.Module):
            engram = None
            boundary_mhc_fusions = False
            boundary_pre_from_prev = True
            hc_cfg = mhc.HcConfig(2, 4, 1e-5, 1e-6, 4, True, False)

            def __init__(self, value):
                super().__init__()
                self.value = value

            def forward(self, hidden_states, forward_batch, **kwargs):
                stream = residual_batch.stream_of(forward_batch)
                stream.check(hidden_states)
                update = boundary.HcUpdate(self, False)
                update.post = lambda value, state, **kw: mhc.HcState(
                    state.residual + value, torch.ones(3, 2)
                )
                return stream.record(torch.full((3, 2, 4), self.value), update)

        model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
        torch.nn.Module.__init__(model)
        model.layers = torch.nn.ModuleList([Layer(1.0), Layer(2.0)])
        model.start_layer, model.end_layer = 0, 2
        model.pp_group = SimpleNamespace(world_size=1)
        model.engram_hasher = model.late_layer_start = None
        model.dspark_layers_to_capture = [1]
        positions = torch.arange(3)
        batch = SimpleNamespace(
            positions=positions,
            input_ids=positions,
            forward_mode=ForwardMode.EXTEND,
            residual_stream=None,
        )
        source = torch.arange(24.0).reshape(3, 2, 4)
        aux = AuxHiddenStatePacker(1)
        recorder = SimpleNamespace(with_current_layer=lambda _: nullcontext())
        with (
            patch.object(deepseek_v4, "_is_cuda", True),
            patch.object(deepseek_v4, "_is_hip", False),
            patch.object(deepseek_v4, "is_cp_active", return_value=False),
            patch.object(deepseek_v4, "check_cuda_graph_backend", return_value=False),
            patch.object(
                deepseek_v4,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
        ):
            output, pre, tail = model._forward_layers_hc_pre_from_prev(
                positions, source, batch, positions, positions, True, aux
            )
        torch.testing.assert_close(output, source + 3)
        torch.testing.assert_close(aux.finalize(), (source + 1).mean(1))
        torch.testing.assert_close(pre, torch.ones(3, 2))
        self.assertIsNone(tail)
        self.assertIsNone(batch.residual_stream)

    def test_replicated_shared_is_added_after_the_sum(self):
        routed = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
        other = torch.tensor([[-1.0, -0.5]], dtype=torch.bfloat16)
        shared = torch.tensor([[0.01, 0.003]], dtype=torch.bfloat16)
        pieces = SimpleNamespace(
            get_merged=lambda: routed, shared=shared, shared_is_replicated=True
        )
        with (
            patch(
                "sglang.srt.layers.moe.post_experts_all_reduce",
                side_effect=lambda x: x + other,
            ) as reduce,
            patch(
                "sglang.srt.layers.moe.utils.should_add_replicated_moe_output",
                return_value=True,
            ),
        ):
            output = boundary.MoeFinalize(pieces).complete()
        reduce.assert_called_once_with(routed)
        torch.testing.assert_close(output, (routed + other) + shared, atol=0, rtol=0)
        self.assertFalse(torch.equal(output, (routed + shared) + other))


class TestAttentionCompletion(unittest.TestCase):
    def test_projection_and_deferred_sum_preserve_full_precision_policy(self):
        from sglang.srt.layers import linear
        from sglang.srt.layers.moe import utils as moe_utils
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4
        from sglang.srt.runtime_context import get_forward

        group = SimpleNamespace(all_reduce=Mock(side_effect=lambda value: value * 2))
        parallel = SimpleNamespace(tp_size=4, tp_group=group, attn_tp_group=group)

        class Projection:
            tp_group = group
            input_is_parallel = True
            bias = None
            skip_bias_add = False
            reduce_results = False
            use_decode_attn_tp = False
            use_dp_attention_reduce = False
            parallel_group = "attn_tp"
            quant_method = SimpleNamespace(apply=lambda layer, value, bias: value + 1)

            def __call__(self, value, **kwargs):
                return linear.RowParallelLinear.forward(self, value, **kwargs)

        attention = deepseek_v4.MQALayer.__new__(deepseek_v4.MQALayer)
        torch.nn.Module.__init__(attention)
        attention.attn_tp_size = 2
        attention.wo_b = Projection()
        layer = SimpleNamespace(boundary_mhc_fusions=False)
        value = torch.arange(12.0).view(3, 4)
        rows = TransportRows(
            Layout(frozenset()),
            Layout(frozenset()),
            Layout(frozenset()),
            SumGroup.ATTN_TP,
        )
        for quant in (False, True):
            for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                batch = SimpleNamespace(forward_mode=mode)
                with (
                    self.subTest(quant=quant, mode=mode),
                    get_forward().scoped(sp_active=False),
                    patch.object(linear, "get_group_rank_size", return_value=(0, 2)),
                    patch.object(linear, "get_parallel", return_value=parallel),
                    patch.object(
                        linear,
                        "get_exec",
                        return_value=SimpleNamespace(
                            comm=SimpleNamespace(enable_quant_communications=quant)
                        ),
                    ),
                    patch.object(
                        linear,
                        "use_symmetric_memory",
                        side_effect=lambda *a, **k: nullcontext(),
                    ),
                    patch.object(linear, "is_allocation_symmetric", return_value=False),
                    patch.object(
                        linear, "should_skip_mlp_all_reduce", return_value=False
                    ),
                    patch.object(
                        linear,
                        "tensor_model_parallel_all_reduce",
                        side_effect=group.all_reduce,
                    ),
                    patch.object(
                        linear,
                        "tensor_model_parallel_quant_all_reduce",
                        side_effect=AssertionError("unexpected quantized sum"),
                    ),
                    patch.object(
                        moe_utils, "should_skip_mlp_all_reduce", return_value=False
                    ),
                    patch.object(deepseek_v4, "get_parallel", return_value=parallel),
                    patch.object(boundary, "_sum_group", return_value=group),
                    patch.object(
                        deepseek_v4, "attn_tp_all_reduce", side_effect=group.all_reduce
                    ),
                    patch.object(
                        boundary,
                        "get_cp_decode_attn_tp_ctx",
                        return_value=SimpleNamespace(use_decode_attn_tp=False),
                    ),
                ):
                    # The production projection never passes forward_batch to
                    # RowParallelLinear, so this flag does not quantize its sum.
                    with patch.object(deepseek_v4, "_is_cuda", False):
                        immediate = attention._project_wo_b(
                            value, defer_all_reduce=True
                        )
                    with patch.object(deepseek_v4, "_is_cuda", True):
                        deferred = attention._project_wo_b(value, defer_all_reduce=True)
                    transport = boundary.AttentionTransport(
                        layer, value, batch, None, rows
                    )
                    completed = transport.prepare_output(deferred).complete()
                torch.testing.assert_close(completed, immediate, atol=0, rtol=0)
                torch.testing.assert_close(completed, (value + 1) * 2, atol=0, rtol=0)


class TestMoeSourceRows(unittest.TestCase):
    def test_a2a_output_finalizes_locally_only_after_its_combine_summed(self):
        from sglang.srt.layers.layer_boundary.layout import TokenAxis
        from sglang.srt.layers.moe import utils as moe_utils
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.models.deepseek_v2 import MergedMoEOutput

        layer = SimpleNamespace(
            boundary_mhc_fusions=False,
            mlp=SimpleNamespace(),
            config=SimpleNamespace(model_type="deepseek_v4"),
        )
        local = Layout.sharded_over(
            TokenAxis.ATTN_DP, axis_sizes={TokenAxis.ATTN_DP: 2}
        )
        rows = TransportRows(local, local, local, None)
        shared = torch.full((2, 3), 0.5)
        # A rank other than TP rank 0 adds the replicated shared output only
        # when no later sum would count it again.
        parallel = SimpleNamespace(dwdp_size=1, tp_size=2, tp_rank=1)
        batch = SimpleNamespace(dp_padding_mode=None)
        for backend in (MoeA2ABackend.FLASHINFER_MEGAMOE, MoeA2ABackend.MEGAMOE):
            # The local finalize adds the shared output into routed in place.
            routed = torch.arange(6.0).reshape(2, 3)
            expected = routed + shared
            with (
                self.subTest(backend=backend.value),
                patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
                patch.object(
                    moe_transport, "get_moe_a2a_backend", return_value=backend
                ),
                patch.object(moe_utils, "get_moe_a2a_backend", return_value=backend),
                patch.object(moe_utils, "get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.layers.moe.post_experts_all_reduce",
                    side_effect=AssertionError("an a2a output takes no TP sum"),
                ),
            ):
                call = boundary.MoeTransport(
                    layer, torch.ones(2, 3), batch, boundary.LayerCall(), rows
                )
                output = call.prepare_output(
                    MergedMoEOutput(routed, shared, None, 1.0, True)
                )
                if backend.is_flashinfer_megamoe():
                    torch.testing.assert_close(output, expected, atol=0, rtol=0)
                else:
                    # The DeepGEMM fallback leaves expert sums that no declared
                    # group completes, so the transport must still reject it.
                    self.assertIsInstance(output, boundary.MoeFinalize)
                    self.assertIs(output.completion_group, SumGroup.MOE_OUTPUT)
                call.release()


class TestMoeTpAlignedPost(CustomTestCase):
    """Complete independent BF16 shards exactly once before mHC."""

    def setUp(self):
        super().setUp()
        self.cfg = mhc.HcConfig(2, 4, 1e-5, 1e-6, 2, True, False)
        self.hc = SimpleNamespace(cfg=self.cfg)
        self.residual = torch.zeros(1, 2, 2, dtype=torch.bfloat16)
        self.coefficients = (
            torch.ones(1, 2),
            torch.ones(1, 2),
            torch.zeros(1, 2, 2),
        )
        # Exercise the real eager post on CPU, bypassing compilation and GPU ops.
        for context in (
            mhc.envs.SGLANG_OPT_USE_FLASHINFER_MHC.override(False),
            mhc.envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(False),
            patch.object(mhc, "compile_in_capture_mode", side_effect=lambda fn: fn),
            patch.object(mhc, "_is_hip", False),
            patch.object(mhc, "_is_npu", False),
            patch.object(mhc, "_is_xpu", False),
            patch.object(
                mhc, "get_platform", return_value=SimpleNamespace(is_blackwell=False)
            ),
        ):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def test_shared_merge_rounds_per_shard_and_boundaries_sum_once(self):
        from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import (
            Mxfp4FlashinferCutlassMoEMethod,
        )
        from sglang.srt.models import deepseek_v2

        routed = torch.tensor([[[1.0, 1.0]], [[-1.0, -1.0]]], dtype=torch.bfloat16)
        shared = torch.tensor(
            [[[1 / 256, 1 / 256]], [[0.0, 0.0]]], dtype=torch.bfloat16
        )
        experts = SimpleNamespace(
            quant_method=object.__new__(Mxfp4FlashinferCutlassMoEMethod),
            should_fuse_routed_scaling_factor_in_topk=True,
        )
        pieces = TpAlignedMoEOutput(routed, shared, experts, 1.0, False)
        source_shared = shared.clone()

        def gather(output, local):
            self.assertEqual(local.dtype, torch.bfloat16)
            torch.testing.assert_close(local, routed, atol=0, rtol=0)
            output.zero_()
            output[:2].copy_(local)

        group = SimpleNamespace(
            world_size=4, all_gather_into_tensor=Mock(side_effect=gather)
        )
        with (
            patch.object(
                deepseek_v2,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=group),
            ),
            patch("sglang.srt.layers.moe.post_experts_all_reduce") as ordinary_reduce,
        ):
            result = mhc.run_moe_post(
                self.hc,
                pieces,
                self.residual,
                stats_stream=None,
                next=None,
                world_size=4,
                precomputed=self.coefficients,
            )
            torch.testing.assert_close(result.residual, self.residual, atol=0, rtol=0)
            group.all_gather_into_tensor.assert_called_once()
            group.all_gather_into_tensor.reset_mock()
            output = boundary.MoeFinalize(pieces).complete()
            torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)
            group.all_gather_into_tensor.assert_called_once()
            ordinary_reduce.assert_not_called()
            with self.assertRaisesRegex(ValueError, "reduce-scatter"):
                boundary.MoeFinalize(pieces).complete(reduce=False)
        torch.testing.assert_close(shared, source_shared, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
