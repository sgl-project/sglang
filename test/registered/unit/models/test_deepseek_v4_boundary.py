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
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestDpVerifyTransport(unittest.TestCase):
    def test_only_symmetric_padded_graphs_exchange_rows(self):
        from sglang.srt.layers.dp_attention import DpPaddingMode
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common.paired_dp import PairedDpTransport

        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            global_num_tokens_cpu=[6] * 4,
        )
        self.assertTrue(PairedDpTransport.eligible(batch, 6))
        for mode, padding, counts, width in (
            (ForwardMode.DECODE, DpPaddingMode.MAX_LEN, [6] * 4, 6),
            (ForwardMode.TARGET_VERIFY, DpPaddingMode.SUM_LEN, [6] * 4, 6),
            (ForwardMode.TARGET_VERIFY, DpPaddingMode.MAX_LEN, [6, 0, 6, 6], 6),
            (ForwardMode.TARGET_VERIFY, DpPaddingMode.MAX_LEN, [6] * 2, 6),
            (ForwardMode.TARGET_VERIFY, DpPaddingMode.MAX_LEN, [102] * 4, 102),
        ):
            with self.subTest(mode=mode, padding=padding, counts=counts):
                batch.forward_mode = mode
                batch.dp_padding_mode = padding
                batch.global_num_tokens_cpu = counts
                self.assertFalse(PairedDpTransport.eligible(batch, width))

    def test_peer_head_declines_unpublished_and_mismatched_graphs(self):
        from sglang.srt.layers.communication.dsv41_projection import (
            try_peer_verify_logits,
        )
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        hidden = torch.empty((6, 5120), dtype=torch.bfloat16)
        weight = torch.empty((16, 5120), dtype=torch.bfloat16)
        peer = Mock(max_rows=6, vocab_size=16, slot=hidden)
        with forward_context(ForwardContext(attn_backend=None)):
            self.assertIsNone(try_peer_verify_logits(hidden, weight))
        with forward_context(ForwardContext(attn_backend=None, peer_verify=(peer, 6))):
            self.assertIsNone(try_peer_verify_logits(hidden[:5], weight))
            self.assertIsNone(try_peer_verify_logits(hidden, weight.float()))
            self.assertIsNone(
                try_peer_verify_logits(hidden, weight, out=torch.empty(5, 16))
            )
        peer.assert_not_called()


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
        with patch(
            "sglang.srt.layers.moe.utils.sum_post_experts_output",
            side_effect=lambda x: x + other,
        ) as reduce:
            output = boundary.MoeFinalize(pieces).complete()
        reduce.assert_called_once_with(routed)
        torch.testing.assert_close(output, (routed + other) + shared, atol=0, rtol=0)
        self.assertFalse(torch.equal(output, (routed + shared) + other))

    def test_replicated_shared_left_to_a_later_sum_is_counted_once(self):
        from sglang.srt.layers.moe import utils as moe_utils

        routed = torch.ones(1, 2)
        shared = torch.full((1, 2), 0.5)
        for tp_rank in (0, 1):
            pieces = SimpleNamespace(
                get_merged=routed.clone, shared=shared, shared_is_replicated=True
            )
            with (
                self.subTest(tp_rank=tp_rank),
                patch.object(
                    moe_utils,
                    "get_parallel",
                    return_value=SimpleNamespace(tp_size=2, tp_rank=tp_rank),
                ),
                patch.object(
                    moe_utils, "post_experts_output_is_complete", return_value=False
                ),
            ):
                output = boundary.MoeFinalize(pieces).complete(reduce=False)
            # The TP sum that follows adds every rank's output: only rank 0
            # contributes the replicated shared output.
            torch.testing.assert_close(
                output, routed + shared if tp_rank == 0 else routed
            )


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
            boundary_reduction="rsv",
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
                    "sglang.srt.layers.moe.utils.sum_post_experts_output",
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


if __name__ == "__main__":
    unittest.main()
