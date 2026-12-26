"""Replicated shared add and source row contracts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.layer_boundary.layout import Layout, SumGroup
from sglang.srt.layers.layer_boundary.row_transport import TransportRows
from sglang.srt.models import deepseek_v4_boundary as boundary
from sglang.srt.models.deepseek_common import moe_transport
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestLaggedResidual(unittest.TestCase):
    def test_rewrite_after_consumption_preserves_only_the_mix(self):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        rows = torch.randn(3, 4, 8)
        pre = torch.randn(3, 4)
        state = boundary.mhc.HcState(rows, pre, input=object(), stats=object())
        batch = SimpleNamespace()
        residual_batch.set_written(state, batch)
        value, restore = boundary.read_residual(state, batch)
        self.assertIs(value, rows)
        state.release()
        replacement = rows + 1
        restored = restore(replacement)
        self.assertIs(restored.residual, replacement)
        self.assertIs(restored.pre, pre)
        self.assertIsNone(restored.input)
        self.assertIsNone(restored.stats)


class TestMoeFinalizeSharedAdd(unittest.TestCase):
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
