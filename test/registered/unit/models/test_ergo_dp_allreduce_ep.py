"""Unit tests for Ergo DP-attention all-reduce EP and idle-rank guards."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import ergo as ergo_mod
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestErgoDpAllreduceEp(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_dp_allreduce_ep_dispatch_and_idle_rank(self):
        ffn = object.__new__(ergo_mod.ErgoMoEFeedForward)
        ffn.shard_shared_expert = True
        ffn.use_mega_moe = False
        ffn.dp_allreduce_ep = True
        ffn._routed_experts = lambda g: g * 2.0

        # DP all-reduce EP never packs shared (attn_tp) with routed (tp) reductions.
        decode_fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertFalse(
            ffn._should_combine_shared(
                torch.empty((4, 8), dtype=torch.bfloat16), decode_fb
            )
        )

        calls = []

        class _FakeGroup:
            def __init__(self, name: str):
                self.name = name

            def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
                calls.append(("all_reduce", self.name, tuple(t.shape)))
                return t * 3.0

        tp_g, atp_g = _FakeGroup("tp"), _FakeGroup("attn_tp")

        def run_case(
            dp_size: int, tp_size: int, padding, local_rows: int, global_rows: int
        ):
            calls.clear()
            p = SimpleNamespace(
                tp_size=tp_size,
                attn_dp_size=dp_size,
                attn_tp_size=tp_size // dp_size,
                tp_group=tp_g,
                attn_tp_group=atp_g,
            )
            fb = SimpleNamespace(dp_padding_mode=padding)
            x = torch.ones((local_rows, 8), dtype=torch.bfloat16)
            gbuf = torch.ones((global_rows, 8), dtype=torch.bfloat16)
            lbuf = torch.zeros((local_rows, 8), dtype=torch.bfloat16)

            def fake_get_local(g):
                calls.append(("local_buf", g.name))
                return lbuf

            def fake_gather(gb, lt, _fb):
                calls.append(("gather", tuple(gb.shape), tuple(lt.shape)))

            def fake_rs(lo, ro):
                calls.append(("reduce_scatter", tuple(lo.shape), tuple(ro.shape)))
                lo.fill_(7.0)

            def fake_scatter(lo, ro, _fb):
                calls.append(("scatter", tuple(lo.shape), tuple(ro.shape)))
                if lo.shape[0] > 0:
                    lo.copy_(ro[: lo.shape[0]])

            with (
                patch.object(ergo_mod, "get_parallel", return_value=p),
                patch.object(ergo_mod, "get_global_dp_buffer", return_value=gbuf),
                patch.object(
                    ergo_mod, "get_local_dp_buffer", side_effect=fake_get_local
                ),
                patch.object(ergo_mod, "dp_gather_replicate", side_effect=fake_gather),
                patch.object(
                    ergo_mod, "can_use_dp_reduce_scatter", return_value=True
                ),
                patch.object(
                    ergo_mod, "dp_reduce_scatter_tensor", side_effect=fake_rs
                ),
                patch.object(ergo_mod, "dp_scatter", side_effect=fake_scatter),
            ):
                return ffn._forward_dp_allreduce_ep(x, fb), list(calls)

        # DP4/TP2/EP8 MAX_LEN divisible by tp_size -> attn_tp local buffer + reduce_scatter.
        out, c = run_case(4, 8, DpPaddingMode.MAX_LEN, 4, 16)
        self.assertEqual(out.shape, (4, 8))
        self.assertTrue(torch.all(out == 7.0))
        self.assertIn(("local_buf", "attn_tp"), c)
        self.assertIn(("reduce_scatter", (4, 8), (16, 8)), c)

        # DP8/TP1/EP8 MAX_LEN divisible by tp_size -> tp local buffer + reduce_scatter.
        out, c = run_case(8, 8, DpPaddingMode.MAX_LEN, 2, 16)
        self.assertEqual(out.shape, (2, 8))
        self.assertTrue(torch.all(out == 7.0))
        self.assertIn(("local_buf", "tp"), c)
        self.assertIn(("reduce_scatter", (2, 8), (16, 8)), c)

        # DP4/TP2/EP8 MAX_LEN non-divisible by tp_size -> fallback to all_reduce + scatter.
        out, c = run_case(4, 8, DpPaddingMode.MAX_LEN, 3, 10)
        self.assertEqual(out.shape, (3, 8))
        self.assertTrue(torch.all(out == 6.0))
        self.assertIn(("all_reduce", "tp", (10, 8)), c)
        self.assertIn(("scatter", (3, 8), (10, 8)), c)

        # DP4/TP2/EP8 SUM_LEN active rank -> all_reduce + scatter.
        out, c = run_case(4, 8, DpPaddingMode.SUM_LEN, 3, 10)
        self.assertEqual(out.shape, (3, 8))
        self.assertTrue(torch.all(out == 6.0))
        self.assertIn(("all_reduce", "tp", (10, 8)), c)
        self.assertIn(("scatter", (3, 8), (10, 8)), c)

        # DP4/TP2/EP8 SUM_LEN 0-row idle rank -> participates in gather + all_reduce, returns (0, 8).
        out, c = run_case(4, 8, DpPaddingMode.SUM_LEN, 0, 10)
        self.assertEqual(out.shape, (0, 8))
        self.assertIn(("gather", (10, 8), (0, 8)), c)
        self.assertIn(("all_reduce", "tp", (10, 8)), c)
        self.assertIn(("scatter", (0, 8), (10, 8)), c)

        # All-empty batch skips routed experts and all_reduce.
        routed_called = []
        ffn._routed_experts = lambda g: (routed_called.append(g.shape), g)[1]
        out, c = run_case(4, 8, DpPaddingMode.SUM_LEN, 0, 0)
        self.assertEqual(out.shape, (0, 8))
        self.assertEqual(routed_called, [])
        self.assertFalse(any(ev[0] == "all_reduce" for ev in c))
        self.assertIn(("scatter", (0, 8), (0, 8)), c)

    def test_idle_rank_zero_row_guards(self):
        empty = torch.empty((0, 8), dtype=torch.bfloat16)
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        dense = object.__new__(ergo_mod.ErgoDenseFeedForward)
        dense._gated = False
        dense.up = lambda _x: self.fail("up should not run on 0-row input")
        dense.down = lambda _x: self.fail("down should not run on 0-row input")
        self.assertIs(dense.forward(empty, fb), empty)

        moe = object.__new__(ergo_mod.ErgoMoEFeedForward)
        moe.shard_shared_expert = False
        moe.use_mega_moe = False
        moe.dp_allreduce_ep = True
        moe.allreduce_ep = True
        moe.rms_norm_eps = 1e-12
        moe.shared_expert_output_norm = SimpleNamespace(
            scale=torch.ones(8, dtype=torch.float32)
        )
        moe.shared_up_proj = lambda _x: self.fail(
            "shared_up_proj should not run on 0-row input"
        )
        moe.shared_down_proj = lambda _x, **_kw: self.fail(
            "shared_down_proj should not run on 0-row input"
        )
        dp_calls = []
        moe._forward_dp_allreduce_ep = lambda x, _fb: (dp_calls.append(x.shape), x)[1]
        out = moe.forward(empty, fb)
        self.assertEqual(out.shape, (0, 8))
        self.assertEqual(dp_calls, [(0, 8)])

    def test_dp_allreduce_ep_rejects_invalid_topology(self):
        cfg = ErgoConfig(
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            shared_intermediate_size=32,
            num_experts=8,
            num_experts_per_tok=2,
        )
        with (
            get_parallel().override(
                moe_tp_size=1,
                moe_ep_size=8,
                moe_ep_rank=0,
                attn_tp_size=2,
                attn_tp_rank=0,
                attn_dp_size=2,
                attn_cp_size=2,
            ),
            patch.object(
                ergo_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
            ),
            patch.object(ergo_mod, "is_dp_attention_enabled", return_value=True),
            self.assertRaisesRegex(ValueError, "attn_cp_size == 1"),
        ):
            ergo_mod.ErgoMoEFeedForward(
                cfg, lid=1, qcfg=None, prefix="model.layers.1"
            )


if __name__ == "__main__":
    unittest.main()
