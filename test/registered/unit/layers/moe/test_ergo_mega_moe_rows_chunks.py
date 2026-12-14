# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Unit test: Ergo MegaMoE in sequence-parallel extends
(SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL).

``forward_ergo_mega_moe_rows`` over one or several capacity chunks: a
sequence-parallel extend with more rows per rank than the MegaMoE buffer's
per-rank capacity runs as several launches, each rank-local
(``broadcast_y=False``), and the padding rows get no routes and zero output.
The warm-up builds the rank-local kernels only when the server runs
sequence-parallel extends. The DeepGEMM launch and routing are faked on CPU.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.communication import ergo_seq_parallel
from sglang.srt.layers.moe import ergo_mega_moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestErgoMegaMoeRowsChunks(CustomTestCase):
    def _run(self, rows, num_real_rows, capacity):
        hidden = 8
        x = torch.arange(rows * hidden, dtype=torch.float32).view(rows, hidden) + 1
        module = SimpleNamespace(experts=SimpleNamespace(_mega_moe_weights_built=True))
        buf = SimpleNamespace(num_max_tokens_per_rank=capacity, routed=None)
        routes = []

        def fake_route(module_, buf_, part):
            # The buffer rows past len(part) get no routes: a zero output row.
            routes.append(part.shape[0])
            buf_.routed = torch.zeros(capacity, part.shape[1])
            buf_.routed[: part.shape[0]] = part

        def fake_launch(module_, buf_, y, *, broadcast_y=True):
            self.assertFalse(broadcast_y)
            y.copy_(buf_.routed[: y.shape[0]] * 2)

        with (
            patch.object(ergo_mega_moe, "get_ergo_mega_moe_buffer", lambda m: buf),
            patch.object(ergo_mega_moe, "_route_into_buffer", fake_route),
            patch.object(ergo_mega_moe, "_launch", fake_launch),
        ):
            out = ergo_mega_moe.forward_ergo_mega_moe_rows(module, x, num_real_rows)
        expected = x * 2
        expected[num_real_rows:] = 0
        return out, expected, routes

    def test_rows_above_capacity_run_every_chunk(self):
        # TP4 chunked prefill 16384 -> 4096 rows per rank > capacity 3840.
        out, expected, routes = self._run(4096, 4090, 3840)
        self.assertEqual(routes, [3840, 250])
        torch.testing.assert_close(out, expected)

    def test_three_chunks_and_padding_only_tail(self):
        out, expected, routes = self._run(10, 6, 4)
        self.assertEqual(routes, [4, 2, 0])
        torch.testing.assert_close(out, expected)

    def test_single_chunk(self):
        # TP8 chunked prefill 16384 -> 2048 rows per rank, capacity 3840.
        out, expected, routes = self._run(2048, 2041, 3840)
        self.assertEqual(routes, [2041])
        torch.testing.assert_close(out, expected)

    def test_unbuilt_weights_raise(self):
        module = SimpleNamespace(experts=SimpleNamespace())
        with self.assertRaises(RuntimeError):
            ergo_mega_moe.forward_ergo_mega_moe_rows(module, torch.zeros(4, 8), 4)


class TestErgoSeqParallelRouted(CustomTestCase):
    def test_mega_moe_layers_take_the_rows_path(self):
        from sglang.srt.models import ergo

        x = torch.randn(6, 8)
        sp = SimpleNamespace(num_real_rows=5, rows=6, num_tokens=21)
        layer = SimpleNamespace(use_mega_moe=True, allreduce_ep=False)
        calls = []

        def fake_rows(module, hidden_states, num_real_rows):
            calls.append((module, hidden_states, num_real_rows))
            return hidden_states * 3

        with patch.object(ergo, "forward_ergo_mega_moe_rows", fake_rows):
            out = ergo.ErgoMoEFeedForward._seq_parallel_routed(layer, x, None, sp)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], layer)
        self.assertIs(calls[0][1], x)
        self.assertEqual(calls[0][2], 5)
        torch.testing.assert_close(out, x * 3)


class TestErgoMegaMoeWarmUp(CustomTestCase):
    def _warm_up(self, seq_parallel: bool):
        capacity, num_ranks, hidden = 40, 4, 8
        buf = SimpleNamespace(
            group=SimpleNamespace(size=lambda: num_ranks),
            num_experts=16,
            num_max_tokens_per_rank=capacity,
            num_topk=2,
            mma_type="fp8_fp4",
            hidden=hidden,
            gathered_y=torch.zeros(num_ranks * capacity, hidden),
            topk_idx=torch.zeros(capacity, 2, dtype=torch.int32),
            topk_weights=torch.ones(capacity, 2),
        )
        fake_deep_gemm = SimpleNamespace(
            get_block_m_for_mega_moe=lambda num_tokens, **kw: (
                16 if num_tokens <= 16 else 32
            )
        )
        launches = []

        def fake_launch(module_, buf_, y, *, broadcast_y=True):
            launches.append((y.shape[0], broadcast_y))

        with (
            patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}),
            patch.object(ergo_mega_moe, "_SMALL_M_FLAGS", 0),
            patch.object(ergo_mega_moe, "_launch", fake_launch),
            patch.object(
                ergo_seq_parallel, "seq_parallel_requested", lambda: seq_parallel
            ),
            patch.object(torch.cuda, "synchronize", lambda: None),
        ):
            ergo_mega_moe._warm_up_kernels(SimpleNamespace(), buf)
        self.assertTrue(torch.all(buf.topk_idx == -1))
        return launches

    def test_replicated_server_warms_broadcast_kernels_only(self):
        self.assertEqual(self._warm_up(False), [(4 * 1, True), (4 * 17, True)])

    def test_seq_parallel_server_also_warms_rank_local_kernels(self):
        self.assertEqual(
            self._warm_up(True),
            [(4 * 1, True), (1, False), (4 * 17, True), (17, False)],
        )


class TestErgoMegaMoeImpl(CustomTestCase):
    """SGLANG_ERGO_MEGAMOE_IMPL: only "deepgemm" (the default) is accepted."""

    def test_default_and_deepgemm(self):
        from sglang.srt.environ import envs

        self.assertEqual(envs.SGLANG_ERGO_MEGAMOE_IMPL.get(), "deepgemm")
        with envs.SGLANG_ERGO_MEGAMOE_IMPL.override("deepgemm"):
            ergo_mega_moe.check_ergo_megamoe_impl()

    def test_other_values_raise(self):
        from sglang.srt.environ import envs

        for value in ("jit", "", "DeepGEMM"):
            with envs.SGLANG_ERGO_MEGAMOE_IMPL.override(value):
                with self.assertRaises(ValueError):
                    ergo_mega_moe.check_ergo_megamoe_impl()


if __name__ == "__main__":
    unittest.main()
