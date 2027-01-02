"""gfx950: the split-N compact A4 experts (SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N at EP8, 32 local experts;
SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N_EP4 at EP4, 64 local experts) must give bit for bit the output of
compact_a4_experts on every row count of the fast path, on several ranks' expert ranges, eagerly and in HIP graphs
replayed with new inputs, and keep doing so over 5,000 graph replays at every fast-path row count while another
kernel runs beside it (split-N tiles below the one-launch band; from it the one-launch gate/up + down path, whose
down programs wait on counters the gate/up programs publish). Calls outside the fast path must run
compact_a4_experts.

Both ops return [M * 8, 4096] per-(token, slot) rows but write only the rows of slots routed to one of this rank's
experts (the rows the finalize reads); the others are left as allocated (torch.empty), so only local rows compare.
"""

import os
import subprocess
import sys
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=300, suite="base-b-test-1-gpu-small-amd-mi35x")

E_ALL, HIDDEN = 256, 4096
STRESS_REPLAYS = 5000
SWITCH_PREFIX = "SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N"


def _bits(y):
    return y.view(torch.int16)


def _local(ids, local_start, e_local):
    """[M * 8] bool: the slots routed to this rank's experts, the rows both ops write."""
    rel = ids.view(-1) - local_start
    return (rel >= 0) & (rel < e_local)


def _same(out, ref, ids, local_start, e_local):
    local = _local(ids, local_start, e_local)
    return bool(local.any()) and torch.equal(_bits(out[local]), _bits(ref[local]))


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestCompactA4SplitNGfx950(CustomTestCase):
    """EP8: 32 local experts, split-N below 56 rows, one launch at 56-128."""

    E_LOCAL, LOCAL_STARTS, SWITCH = (
        32,
        (0, 96, 224),
        "SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N",
    )
    GRAPH_ROWS, OUTSIDE_ROWS = (16, 48, 56, 80, 128), (8, 136)

    @classmethod
    def max_rows(cls):
        return cls.split_n._MAX_FAST_ROWS[cls.E_LOCAL]

    def same(self, out, ref, ids, local_start):
        return _same(out, ref, ids, local_start, self.E_LOCAL)

    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.moe import mxfp4_compact_a4_moe as base
        from sglang.kernels.ops.moe import mxfp4_compact_a4_moe_split_n as split_n

        cls.base, cls.split_n = base, split_n
        g = torch.Generator(device="cuda").manual_seed(0)
        cls.gen = g

        def u8(*shape, lo=0, hi=256):
            return torch.randint(
                lo, hi, shape, device="cuda", dtype=torch.uint8, generator=g
            )

        # Any bytes are valid MXFP4 data; E8M0 scales near 2^0 keep the sums finite. The layout does not matter
        # for a bitwise comparison of two kernels reading the same preshuffled bytes.
        e = cls.E_LOCAL
        cls.w = (
            u8(e, 8192, 2048),
            u8(e, HIDDEN, 2048),
            u8(e, 8192, 128, lo=118, hi=124),
            u8(e, HIDDEN, 128, lo=118, hi=124),
        )

    def inputs(self, m, local_start):
        g = self.gen
        # Skewed top-8 routing over all 256 experts, as on a Muse Spark verify step: the hot experts of this rank
        # take many routes, the rest few or none.
        weight = torch.rand(E_ALL, device="cuda", generator=g) ** 4
        weight[local_start : local_start + 4] += 2.0
        ids = torch.multinomial(weight.expand(m, E_ALL), 8, generator=g).to(torch.int32)
        x = torch.randn((m, HIDDEN), device="cuda", generator=g).to(torch.bfloat16)
        q = torch.randint(
            0, 256, (m, 2048), device="cuda", dtype=torch.uint8, generator=g
        )
        qs = torch.randint(
            122, 130, (m, 128), device="cuda", dtype=torch.uint8, generator=g
        )
        return x, ids, (q, qs)

    def both(self, x, ids, quantized, local_start):
        kw = dict(local_start=local_start, shuffled=True, quantized=quantized)
        ref = self.base.compact_a4_experts(x, ids, *self.w, **kw)
        out = self.split_n.compact_a4_experts_split_n(x, ids, *self.w, **kw)
        return ref, out

    def test_bitwise_every_fast_path_row_count(self):
        for local_start in self.LOCAL_STARTS:
            for m in range(self.split_n.MIN_ROWS, self.max_rows() + 1, 8):
                with self.subTest(local_start=local_start, rows=m):
                    x, ids, quantized = self.inputs(m, local_start)
                    ref, out = self.both(x, ids, quantized, local_start)
                    local = _local(ids, local_start, self.E_LOCAL)
                    self.assertTrue(torch.isfinite(ref[local].float()).any())
                    self.assertTrue(self.same(out, ref, ids, local_start))

    def test_bitwise_in_graph_replays_with_new_inputs(self):
        ls = self.LOCAL_STARTS[1]
        for m in self.GRAPH_ROWS:
            with self.subTest(rows=m):
                x, ids, quantized = self.inputs(m, ls)
                self.both(x, ids, quantized, ls)  # compile outside capture
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = self.split_n.compact_a4_experts_split_n(
                        x,
                        ids,
                        *self.w,
                        local_start=ls,
                        shuffled=True,
                        quantized=quantized,
                    )
                for _ in range(3):
                    x2, ids2, (q2, qs2) = self.inputs(m, ls)
                    for dst, src in zip((x, ids, *quantized), (x2, ids2, q2, qs2)):
                        dst.copy_(src)
                    graph.replay()
                    ref, _ = self.both(x, ids, quantized, ls)
                    self.assertTrue(self.same(out, ref, ids, ls))

    def test_fast_path_stress_under_a_competing_kernel(self):
        # The inputs change on every replay (two sets in turn), so a down program that read a tile left at the same
        # graph-pool address by the previous replay would give the other set's bits. Every fast-path row count:
        # the split-N rows as well as the one-launch rows.
        side = torch.cuda.Stream()
        a = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
        ls = self.LOCAL_STARTS[-1]
        for m in range(self.split_n.MIN_ROWS, self.max_rows() + 1, 8):
            with self.subTest(rows=m):
                sets = [self.inputs(m, ls) for _ in range(2)]
                refs = [_bits(self.both(*s, ls)[0]).clone() for s in sets]
                # unwritten rows masked out without a host sync in the loop
                masks = [_local(s[1], ls, self.E_LOCAL)[:, None] for s in sets]
                x, ids = sets[0][0].clone(), sets[0][1].clone()
                q, qs = (t.clone() for t in sets[0][2])
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = self.split_n.compact_a4_experts_split_n(
                        x,
                        ids,
                        *self.w,
                        local_start=ls,
                        shuffled=True,
                        quantized=(q, qs),
                    )
                mismatches = torch.zeros((), device="cuda", dtype=torch.int64)
                for i in range(STRESS_REPLAYS):
                    src_x, src_ids, (src_q, src_qs) = sets[i % 2]
                    for dst, src in zip(
                        (x, ids, q, qs), (src_x, src_ids, src_q, src_qs)
                    ):
                        dst.copy_(src)
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        a = (a @ a).clamp_(
                            -1, 1
                        )  # runs beside the replay on another stream
                    graph.replay()
                    mismatches += ((_bits(out) != refs[i % 2]) & masks[i % 2]).sum()
                torch.cuda.synchronize()
                self.assertEqual(mismatches.item(), 0)

    def test_fast_path_covers_every_row_count(self):
        # the bitwise checks above would also pass on a silent fallback to compact_a4_experts
        for m in range(self.split_n.MIN_ROWS, self.max_rows() + 1, 8):
            x, ids, quantized = self.inputs(m, 0)
            with self.subTest(rows=m):
                self.assertTrue(
                    self.split_n.fast_path_applies(
                        x,
                        ids,
                        *self.w,
                        shuffled=True,
                        quantized=quantized,
                        block_m=None,
                        local_experts=(self.E_LOCAL,),
                    )
                )

    def test_other_calls_run_compact_a4_experts(self):
        x, ids, quantized = self.inputs(8, 0)
        ref, out = self.both(x, ids, quantized, 0)
        self.assertTrue(self.same(out, ref, ids, 0))
        for m in self.OUTSIDE_ROWS:
            x, ids, quantized = self.inputs(m, 0)
            with self.subTest(rows=m):
                self.assertFalse(
                    self.split_n.fast_path_applies(
                        x,
                        ids,
                        *self.w,
                        shuffled=True,
                        quantized=quantized,
                        block_m=None,
                    )
                )

    def test_switch_binds_the_verify_experts(self):
        from sglang.srt.rocm_muse_spark import mxfp4_moe

        if not mxfp4_moe._HAS_FLYDSL:
            self.skipTest("the compact A4 path needs FlyDSL")
        code = (
            "from sglang.srt.rocm_muse_spark import mxfp4_moe as m; "
            "from sglang.kernels.ops.moe import mxfp4_compact_a4_moe as b; "
            "print(m.compact_a4_verify_experts is b.compact_a4_experts, m.COMPACT_A4_SPLIT_N_LOCAL_EXPERTS)"
        )
        for value, expected in (("0", "True ()"), ("1", f"False ({self.E_LOCAL},)")):
            env = {
                k: v for k, v in os.environ.items() if not k.startswith(SWITCH_PREFIX)
            }
            env[self.SWITCH] = value
            out = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(out.stdout.strip().splitlines()[-1], expected)


class TestCompactA4SplitNEp4Gfx950(TestCompactA4SplitNGfx950):
    """EP4: 64 local experts, split-N at 16 rows, one launch at 24-136 (BLOCK_M 16 below 40 rows, 32 from 40)."""

    E_LOCAL, LOCAL_STARTS, SWITCH = (
        64,
        (0, 64, 192),
        "SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N_EP4",
    )
    GRAPH_ROWS, OUTSIDE_ROWS = (16, 24, 32, 40, 64, 136), (8, 144)


if __name__ == "__main__":
    unittest.main()
