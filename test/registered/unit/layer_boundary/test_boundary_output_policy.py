"""Output operations and collective fallbacks share one boundary decision."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers.layer_boundary.output import OutputTransform
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.runtime_context import get_forward
from sglang.test.boundary_fixtures import finish_exit
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBoundaryOutputPolicy(unittest.TestCase):
    def batch(self, max_len=True):
        return SimpleNamespace(
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: max_len),
            forward_mode=SimpleNamespace(
                is_context_parallel_extend=lambda: False, is_decode_or_idle=lambda: True
            ),
        )

    def test_token_slice_reads_the_current_parallel_rank(self):
        from sglang.srt.layers.layer_boundary.ops import tp_slice

        hidden = torch.arange(8).reshape(4, 2)
        for rank in (0, 1):
            with fixture.planning(
                fixture.parallel_of(attn_dp=1, attn_tp=2, tp_rank=rank)
            ):
                value, residual = tp_slice(hidden, hidden)
            torch.testing.assert_close(value, hidden.chunk(2)[rank])
            torch.testing.assert_close(residual, hidden.chunk(2)[rank])

    def test_step3_shared_and_routed_outputs_have_one_completion(self):
        """The MoE adds its shared and routed partial outputs and leaves their
        one sum to the stage boundary."""
        from sglang.srt.models.step3_vl import Step3TextDecoderLayer

        for fused_shared in (False, True):
            calls = []
            layer = SimpleNamespace(
                num_fused_shared_experts=int(fused_shared),
                moe=lambda x: x * (0.75 if fused_shared else 0.25),
                share_expert=lambda x: x * 0.5,
            )
            with patch(
                "sglang.srt.distributed.communication_op.tensor_model_parallel_all_reduce",
                side_effect=lambda x: calls.append("AR") or x * 2,
            ):
                result = Step3TextDecoderLayer.moe_mlp_forward(layer, torch.ones(2, 4))
            self.assertEqual(calls, [])
            torch.testing.assert_close(result, torch.full((2, 4), 0.75))

    def test_dp_skip_and_collective_are_selected_together(self):
        import itertools

        for policy, varlen, gatherv, max_len, can_rs in itertools.product(
            ("ar", "rs", "rsv", "rs+rsv"),
            (False, True),
            (False, True),
            (False, True),
            (False, True),
        ):
            with self.subTest(
                policy=policy,
                varlen=varlen,
                gatherv=gatherv,
                max_len=max_len,
                can_rs=can_rs,
            ):
                parallel = fixture.parallel_of(attn_dp=2, attn_tp=1)
                # Whether the DP return is the reduce-scatterv is the configuration's.
                with patch_communicator(
                    "should_use_dp_reduce_scatterv", lambda: varlen
                ):
                    layer = fixture.build(
                        fixture.layer_case(2, 3), parallel, boundary_reduction=policy
                    )
                calls = []

                def move(step, batch, value):
                    calls.append(step.__name__)
                    return value[:1]

                def summed(value, *args, **kwargs):
                    calls.append("AR")
                    return value * 2

                # The generic boundary retains its configured return even
                # when gathering variable-length rows.
                selected = (
                    "dp_reduce_scatterv"
                    if varlen and policy in ("rsv", "rs+rsv")
                    else "dp_reduce_scatter"
                    if max_len and can_rs and policy in ("rs", "rs+rsv")
                    else "_dp_scatter_step"
                )
                with (
                    fixture.planning(parallel),
                    patch_communicator("can_use_dp_reduce_scatter", lambda: can_rs),
                    patch_communicator("dp_gather_is_variable", lambda batch: gatherv),
                    patch_communicator("to_dp_local", move),
                    patch_communicator("sum_output", summed),
                ):
                    with layer.ffn.plan.output.ffn_exit(
                        self.batch(max_len), stream=ResidualStream()
                    ) as output:
                        self.assertFalse(get_forward().mlp_reduce_scatter)
                    result, _ = finish_exit(output, torch.ones(2, 4), torch.zeros(1, 4))
                # A reduce-scatter completes the sum on the way back; a scatter
                # follows the exit's own all-reduce.
                self.assertEqual(
                    calls,
                    ["AR", selected] if selected == "_dp_scatter_step" else [selected],
                )
                self.assertEqual(result.shape, (1, 4))

    def test_variable_gather_return_requires_the_callers_policy(self):
        from sglang.srt.layers.layer_boundary import exit as boundary_exit
        from sglang.srt.layers.layer_boundary.ops import dp_reduce_scatterv

        for may_reduce_scatterv in (False, True):
            with (
                self.subTest(may_reduce_scatterv=may_reduce_scatterv),
                patch_communicator("dp_gather_is_variable", lambda batch: True),
            ):
                selected = boundary_exit.select_dp_return(
                    self.batch(max_len=False),
                    may_reduce_scatter=False,
                    may_reduce_scatterv=may_reduce_scatterv,
                    reduce_scatterv=False,
                )
            self.assertIs(selected, dp_reduce_scatterv if may_reduce_scatterv else None)

    def test_moe_dp_return_reads_the_flag_one_way(self):
        from sglang.srt.layers.layer_boundary import exit as boundary_exit

        # (tp, attn_dp) -> the equal-chunk reduce-scatter needs one attention
        # rank per DP shard.
        expected = {
            "auto": (False, False),
            "ar": (False, False),
            "rs": (True, False),
            "rsv": (False, True),
            "rs+rsv": (True, True),
        }
        for tp, attn_dp in ((4, 4), (8, 4)):
            for mode, (rs, rsv) in expected.items():
                for allowed in (False, True):
                    seen = {}

                    def selector(batch, **kwargs):
                        seen.update(kwargs)
                        return "chosen"

                    with (
                        self.subTest(tp=tp, mode=mode, allowed=allowed),
                        patch.object(boundary_exit, "select_dp_return", selector),
                        patch.object(
                            boundary_exit,
                            "get_parallel",
                            return_value=SimpleNamespace(
                                tp_size=tp, attn_dp_size=attn_dp
                            ),
                        ),
                        patch.object(
                            boundary_exit,
                            "should_use_dp_reduce_scatterv",
                            lambda: allowed,
                        ),
                    ):
                        out = boundary_exit.select_moe_dp_return(None, mode)
                    self.assertEqual(out, "chosen")
                    self.assertEqual(
                        seen,
                        dict(
                            may_reduce_scatter=rs and tp == attn_dp,
                            may_reduce_scatterv=rsv,
                            reduce_scatterv=rsv and allowed,
                        ),
                    )

    def test_complete_now_sums_then_only_scatters(self):
        # The operation-scheduled path (two-batch overlap) never defers: it
        # completes the sum its output owes, then only scatters, whatever the
        # reduce-scatter policy.
        for policy in ("ar", "rs", "rsv", "rs+rsv"):
            for varlen in (False, True):
                with self.subTest(policy=policy, varlen=varlen):
                    parallel = fixture.parallel_of(attn_dp=2, attn_tp=1)
                    layer = fixture.build(
                        fixture.layer_case(2, 3), parallel, boundary_reduction=policy
                    )
                    calls = []
                    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
                    residual = torch.ones(1, 4)
                    batch = self.batch()
                    batch.residual_stream = ResidualStream(residual)

                    def move(step, batch, value):
                        calls.append(step.__name__)
                        return value[:1]

                    def summed(value, *args, **kwargs):
                        calls.append("AR")
                        return value * 2

                    with (
                        fixture.planning(parallel),
                        patch_communicator(
                            "should_use_dp_reduce_scatterv", lambda: varlen
                        ),
                        patch_communicator("can_use_dp_reduce_scatter", lambda: True),
                        patch_communicator("to_dp_local", move),
                        patch_communicator("sum_output", summed),
                    ):
                        output = layer.ffn.complete_now(hidden, batch)
                        value, saved_residual = batch.residual_stream.export(output)
                    self.assertEqual(calls, ["AR", "_dp_scatter_step"])
                    torch.testing.assert_close(value, hidden[:1] * 2)
                    self.assertIs(saved_residual, residual)

    def test_output_transform_stays_before_transport_and_after_the_sum(self):
        # The trace distinguishes AR -> multiply from multiply -> RS; the
        # exit runs the all-reduce, the compute never does.
        for disabled in (False, True):
            with self.subTest(disabled=disabled):
                calls = []

                def scale(value):
                    calls.append("multiply")
                    return value * 3

                parallel = fixture.parallel_of(attn_dp=2, attn_tp=1)
                layer = fixture.build(
                    fixture.layer_case(1, 3),
                    parallel,
                    output=OutputTransform(scale, before_reduce_scatter=True),
                    boundary_reduction="ar" if disabled else "rs+rsv",
                )

                def move(step, batch, value):
                    if "reduce" in step.__name__:
                        calls.append("RS")
                        value = value * 2
                    else:
                        calls.append("slice")
                    return value[:1]

                def summed(value, *args, **kwargs):
                    calls.append("AR")
                    return value * 2

                with (
                    fixture.planning(parallel),
                    patch_communicator("should_use_dp_reduce_scatterv", lambda: False),
                    patch_communicator("can_use_dp_reduce_scatter", lambda: True),
                    patch_communicator("to_dp_local", move),
                    patch_communicator("sum_output", summed),
                ):
                    with layer.ffn.plan.output.ffn_exit(
                        self.batch(), stream=ResidualStream()
                    ) as output:
                        value = torch.ones(2, 4)
                    value, _ = finish_exit(output, value, torch.zeros(1, 4))
                self.assertEqual(
                    calls,
                    ["AR", "multiply", "slice"] if disabled else ["multiply", "RS"],
                )
                torch.testing.assert_close(value, torch.full((1, 4), 6.0))


if __name__ == "__main__":
    unittest.main()
