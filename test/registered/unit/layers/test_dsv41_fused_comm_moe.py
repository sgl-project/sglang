"""DeepSeek-V4.1-Flash fused-communication routed experts under --moe-a2a-backend megamoe: which serving configurations take the
kernels, which expert matrices fit their layout, and how a call that does not fit one kernel call is split (each rank must issue
the same calls). The kernels are covered on 4 GPUs in test/registered/kernels/ops/communication/test_dsv41_fused_comm_moe.py."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.communication import dsv41_fused_comm_moe as kernels
from sglang.srt.layers.communication import dsv41_fused_comm_moe as fused

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H = kernels.H


class TestSplit(CustomTestCase):
    """A call that does not fit one kernel call runs as several, each rank's rows in order, none over the kernels' limits."""

    def _split(self, sizes, rank, rows=0):
        calls = []

        def run(ws, st, x, ids, tw, part):
            self.assertTrue(kernels.fits(part))
            calls.append((x.clone(), ids.clone(), tw.clone(), list(part)))
            return x * 2

        M = sum(sizes)
        ids = torch.arange(M * 6, dtype=torch.int32).view(M, 6)
        tw = ids.float() / 7
        x = torch.randn(sizes[rank], H, dtype=torch.bfloat16)
        with patch.object(kernels, "run", run):
            out = kernels.run_split(
                SimpleNamespace(rank=rank), {}, x, ids, tw, sizes, rows
            )
        self.assertTrue(torch.equal(out, x * 2))
        return x, ids, tw, calls

    def test_parts_keep_each_ranks_rows_in_order(self):
        sizes, starts = [5, 0, 3, 2], [0, 5, 5, 8]
        for rank in range(4):
            x, ids, tw, calls = self._split(sizes, rank, rows=2)
            self.assertEqual(
                [c[3] for c in calls], [[2, 0, 2, 2], [2, 0, 1, 0], [1, 0, 0, 0]]
            )
            for j, (kx, kids, ktw, part) in enumerate(calls):
                pick = lambda t: torch.cat(
                    [t[a + 2 * j : a + 2 * j + n] for a, n in zip(starts, part)]
                )
                self.assertTrue(
                    torch.equal(kids, pick(ids)) and torch.equal(ktw, pick(tw))
                )
                self.assertTrue(torch.equal(kx, x[2 * j : 2 * j + part[rank]]))

    def test_default_parts(self):
        self.assertEqual(
            [c[3] for c in self._split([600, 600, 600, 600], 1)[3]],
            [[512] * 4, [88] * 4],
        )
        self.assertEqual(
            [c[3] for c in self._split([2000, 48, 0, 0], 1)[3]],
            [[2000, 48, 0, 0]],
        )  # fits as one
        self.assertEqual(
            [c[3] for c in self._split([4100, 10, 0, 0], 0)[3]],
            [[2038, 10, 0, 0], [2038, 0, 0, 0], [24, 0, 0, 0]],
        )  # parts fill MAXM rows in all: a solo rank needs a quarter of the calls of 512 per rank


class TestServingConfig(CustomTestCase):
    """The kernels take the layers only in the configuration they are built for: EP4 x attention DP4 on one node under MegaMoE,
    every rank's row counts each forward, weights loaded by the model's own loader, and a PD decode node."""

    BUILT_FOR = dict(
        nnodes=1,
        tp_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        attn_dp_size=4,
        attn_tp_size=1,
        attn_cp_size=1,
        pp_size=1,
    )
    SERVING = dict(
        megamoe=True,
        runner_auto=True,
        eplb=False,
        all_counts=True,
        load_format="auto",
        weight_cache_mode="off",
        disaggregation_mode="decode",
        pd_role_switch=False,
    )

    def _ok(self, parallel={}, **serving):
        p = SimpleNamespace(**{**self.BUILT_FOR, **parallel})
        return fused._serving_supported(p, **{**self.SERVING, **serving})

    def test_built_for_configuration(self):
        self.assertTrue(self._ok())
        self.assertTrue(self._ok(load_format="safetensors"))

    def test_everything_else_keeps_megamoe(self):
        for parallel, serving in (
            (dict(nnodes=2), {}), (dict(tp_size=8, moe_ep_size=8, attn_dp_size=8), {}), (dict(moe_tp_size=4, moe_ep_size=1), {}),
            (dict(attn_dp_size=2, attn_tp_size=2), {}), (dict(attn_cp_size=2), {}), (dict(pp_size=2), {}),
            ({}, dict(megamoe=False)), ({}, dict(runner_auto=False)), ({}, dict(eplb=True)), ({}, dict(all_counts=False)),
            ({}, dict(load_format="sharded_state")), ({}, dict(load_format="presharded")), ({}, dict(load_format="remote")),
            ({}, dict(load_format="remote_instance")), ({}, dict(load_format="ipc_cache")), ({}, dict(weight_cache_mode="client")),
            ({}, dict(disaggregation_mode="prefill")), ({}, dict(disaggregation_mode="null")), ({}, dict(pd_role_switch=True)),
        ):  # fmt: skip
            with self.subTest(parallel=parallel, serving=serving):
                self.assertFalse(self._ok(parallel, **serving))


class TestExponentWindow(CustomTestCase):
    """The layout keeps 12 exponent levels per expert matrix, up to its largest exponent of a block with a non-zero code; a
    non-zero block below them would be re-rounded, so such a layer stays on MegaMoE. Blocks of zero codes hold no value and do not
    set the range. The V4.1-Flash target layers fit (largest spread: 0910 9, 1214 11)."""

    def _matrix(self):
        g = torch.Generator().manual_seed(0)
        w = torch.randint(
            1, 256, (3, 64, 64), generator=g, dtype=torch.uint8
        )  # K = 128: 4 blocks of 32 per row, none all zero
        s = torch.randint(
            117, 129, (3, 64, 4), generator=g, dtype=torch.uint8
        )  # spread 11
        return w, s

    def test_spread_of_11_fits(self):
        w, s = self._matrix()
        self.assertEqual(kernels.exponent_window_misses(w, s), 0)

    def test_a_block_below_the_window_is_counted(self):
        w, s = self._matrix()
        s[1, 5, 2] = int(s[1].max()) - 12
        self.assertEqual(kernels.exponent_window_misses(w, s), 1)

    def test_a_zero_block_above_does_not_move_the_window(self):
        w, s = self._matrix()
        w[2, 0, :16], s[2, 0, 0] = 0, 140
        self.assertEqual(kernels.exponent_window_misses(w, s), 0)
        w[2, 0, 3] = (
            0x10  # one non-zero code: now the block sets the top and the others fall below
        )
        self.assertEqual(kernels.exponent_window_misses(w, s), 64 * 4 - 1)


if __name__ == "__main__":
    unittest.main()
