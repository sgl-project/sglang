"""Linear attention under CP-TP group sharing (Qwen4-Exp): on a CP extend the
boundary gathers its input in token order, and the FFN's input completes its sum
over the TP group and takes this rank's shard back."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers.layer_boundary import (
    ProducerReduction,
    TokenAxis,
    declare_attn,
    declare_ffn,
    layer_stack,
    ops,
)
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.ops import (
    cp_take_back_in_token_order,
)
from sglang.srt.layers.layer_boundary.residual.gated import GatedResidualState
from sglang.srt.models import qwen4_exp
from sglang.srt.runtime_context import get_parallel
from sglang.test.boundary_fixtures import build_stages
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CP = BatchVariant.CONTEXT_PARALLEL
ORDINARY = BatchVariant.ORDINARY


def _residual_ops():
    def unused(*args, **kwargs):
        raise AssertionError("construction only")

    return GatedResidualState(
        expand=unused,
        attn_mix=unused,
        ffn_mix=unused,
        attn_combine=unused,
        ffn_combine=unused,
    ).residual_ops()


def _build_layers(parallel):
    """A linear-attention layer, then a sparse-attention layer."""
    config = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_experts=8,
        num_hidden_layers=2,
        ple_layer_ids=[],
    )
    with (
        fixture.planning(parallel),
        get_parallel().override(
            enable_cp_tp_group_sharing=parallel.enable_cp_tp_group_sharing
        ),
        layer_stack(),
    ):
        linear = qwen4_exp._build_qwen4_exp_stages(
            config, 0, _residual_ops(), linear_attention=True
        )
        sparse = qwen4_exp._build_qwen4_exp_stages(config, 1, _residual_ops())
    return linear, sparse


class TestTokenOrderAttention(CustomTestCase):
    def setUp(self):
        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=4,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        )
        self.linear, self.sparse = _build_layers(parallel)

    def test_compute_owned_cp_gather_keeps_input_sharded(self):
        """Only CP input transport moves into compute; its output stays full."""
        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=4,
            cp_strategy="interleave",
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        )
        for compute_gathers in (False, True):
            with (
                self.subTest(compute_gathers=compute_gathers),
                fixture.planning(parallel, dsa_cp=True),
            ):
                attn, _ = build_stages(
                    (
                        declare_attn(
                            tp_group=SumGroup.TP,
                            gathers_attn_cp_input=compute_gathers,
                        ),
                        fixture.Norm(),
                    ),
                    (declare_ffn(sparse=True), fixture.Norm()),
                    previous=declare_ffn(sparse=True),
                )
                expected = (
                    frozenset({TokenAxis.ATTN_CP}) if compute_gathers else frozenset()
                )
                self.assertEqual(attn.plan.paths[CP].entry.input_rows.sharded, expected)
                self.assertEqual(
                    attn.plan.paths[ORDINARY].entry.input_rows.sharded, frozenset()
                )
                self.assertEqual(
                    attn.plan.edges[CP].incoming.need.layout.sharded, frozenset()
                )
                self.assertEqual(
                    attn.plan.edges[CP].outgoing.produced.layout.sharded, frozenset()
                )

    def test_token_order_needs_an_always_partial_attention(self):
        with self.assertRaises(ValueError):
            declare_attn(in_token_order=True, reduction=ProducerReduction.EXIT_SCOPED)

    def test_the_take_back_sums_then_shards(self):
        calls = []

        def sum_group(group):
            def all_reduce(hidden):
                calls.append(("sum", group))
                return hidden * 2

            return SimpleNamespace(all_reduce=all_reduce)

        def shard(hidden, forward_batch):
            calls.append(("shard",))
            return hidden[:2]

        residual = torch.ones(2, 3)
        with (
            patch.object(ops, "_sum_group", sum_group),
            patch.object(ops, "cp_shard_hidden_states", shard),
        ):
            hidden, kept = cp_take_back_in_token_order(
                torch.ones(4, 3), residual, None, group=SumGroup.ATTN_CP
            )
        self.assertEqual(calls, [("sum", SumGroup.ATTN_CP), ("shard",)])
        torch.testing.assert_close(hidden, torch.full((2, 3), 2.0))
        self.assertIs(kept, residual)


if __name__ == "__main__":
    unittest.main()
