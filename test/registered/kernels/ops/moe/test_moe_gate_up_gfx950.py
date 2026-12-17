"""gfx950 FP8 block-scale MoE gate/up GEMM (sglang.kernels.ops.moe.gate_up_gfx950) vs aiter's CK gate/up stage.

Runs only on ROCm gfx950 with hipcc; everywhere else the test is skipped.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeGateUpGfx950(CustomTestCase):
    """GLM-5.3-Flash FP8 at TP4: hidden 4096, per-rank intermediate 512, top-8 plus the fused shared expert."""

    # 289 experts: aiter's tuned rows for this shape (16-row sort blocks from 33 rows up) are keyed by it
    E, DIM, INTER, TOPK = 289, 4096, 512, 8
    # The gate/up outputs agree with aiter's to 1e-4 (the 32 K blocks are summed in another fp32 order). aiter then
    # requantizes them to FP8 for the down stage, which turns those last-bit differences into 2e-3 to 4e-3 of the
    # MoE output on this random input.
    TOL = 1e-2

    @classmethod
    def setUpClass(cls):
        import aiter
        from aiter.ops.flydsl.moe_common import GateMode
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.moe import gate_up_gfx950 as M
        from sglang.kernels.ops.moe.moe_sorting_small import (
            apply_aiter_small_moe_sort_patch,
        )
        from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

        # as the aiter MoE runner sets aiter up: SGLang's sort for small batches (its sorted-id buffer is
        # shorter than aiter's own) and the in-tree tuned rows
        apply_aiter_small_moe_sort_patch()
        install_aiter_tuned_tables()
        if not M.install():
            raise unittest.SkipTest("needs ROCm >= 7.2, hipcc and aiter's CK MoE")
        cls.M, cls.aiter, cls.dev = M, aiter, torch.device("cuda", 0)
        cls.gate_mode = GateMode.SEPARATED.value
        torch.manual_seed(0)
        cls.w = []
        for n, k in ((2 * cls.INTER, cls.DIM), (cls.DIM, cls.INTER)):
            t = torch.randn(cls.E, n // 128, 128, k // 128, 128, device=cls.dev) * 0.05
            s = t.abs().amax(dim=(2, 4), keepdim=True) / 448.0
            wq = (t / s).to(torch.float8_e4m3fn)
            ws = shuffle_weight(wq.view(cls.E, n, k), layout=(16, 16)).contiguous()
            ws.is_shuffled = True
            cls.w.append((ws, s.view(cls.E, n // 128, k // 128).contiguous()))

    def _case(self, rows):
        # distinct routed experts per row plus the fused shared expert (E-1) in the last slot of every row
        ids = torch.stack(
            [torch.randperm(self.E - 1)[: self.TOPK] for _ in range(rows)]
        )
        ids = torch.cat([ids, torch.full((rows, 1), self.E - 1)], 1)
        ids = ids.to(self.dev, torch.int32).contiguous()
        wts = torch.softmax(torch.randn(rows, self.TOPK + 1, device=self.dev), -1)
        x = torch.randn(rows, self.DIM, device=self.dev, dtype=torch.bfloat16)
        return x, ids, wts.float().contiguous()

    def _moe(self, x, ids, wts, limit):
        from aiter.fused_moe import fused_moe

        (w13, s13), (w2, s2) = self.w
        extra = {} if limit is None else {"swiglu_limit": limit}
        return fused_moe(
            x,
            w13,
            w2,
            wts,
            ids,
            quant_type=self.aiter.QuantType.per_1x128,
            activation=self.aiter.ActivationType.Silu,
            w1_scale=s13,
            w2_scale=s2,
            gate_mode=self.gate_mode,
            **extra,
        )

    def _pair(self, x, ids, wts, limit):
        """(with this module's gate/up, with aiter's), and how often each call launched the kernel."""
        with patch.object(self.M, "gate_up", wraps=self.M.gate_up) as launched:
            out = self._moe(x, ids, wts, limit).float()
            ours = launched.call_count
            # outside the dispatched rows the wrapper hands the call to aiter's own stage
            with patch.object(self.M, "MAX_ROWS", 0):
                ref = self._moe(x, ids, wts, limit).float()
            theirs = launched.call_count - ours
        return out, ref, ours, theirs

    def test_matches_aiter(self):
        # 10.0 is the checkpoint's clamp and the one aiter's tuned rows carry; 1.0 binds on most columns of this
        # random input; None is no clamp. Without the tuned rows aiter sorts into 16-row blocks only at small batches.
        cases = [
            (10.0, r) for r in (self.M.MIN_ROWS, 7, 12, 18, 30, 33, 48, self.M.MAX_ROWS)
        ]
        cases += [(1.0, self.M.MIN_ROWS), (1.0, 18), (None, 18)]
        for limit, rows in cases:
            with self.subTest(limit=limit, rows=rows):
                x, ids, wts = self._case(rows)
                out, ref, ours, theirs = self._pair(x, ids, wts, limit)
                self.assertEqual((ours, theirs), (1, 0), f"rows={rows} limit={limit}")
                self.assertTrue(torch.isfinite(out).all())
                rel = ((out - ref).norm() / ref.norm()).item()
                self.assertLess(rel, self.TOL, f"rows={rows} limit={limit}: {rel:.3e}")

    def test_rows_routed_to_no_expert(self):
        """A padding row routed to expert id -1 is skipped by aiter's sort: its output is zero."""
        rows = 48
        x, ids, wts = self._case(rows)
        pad = torch.zeros(rows, dtype=torch.bool, device=self.dev)
        pad[5:9] = True
        pad[-7:] = True
        ids[pad] = -1
        out, ref, ours, _ = self._pair(x, ids, wts, 10.0)
        self.assertEqual(ours, 1)
        self.assertEqual(ref[pad].abs().max().item(), 0.0)
        self.assertEqual(out[pad].abs().max().item(), 0.0)
        rel = ((out[~pad] - ref[~pad]).norm() / ref[~pad].norm()).item()
        self.assertLess(rel, self.TOL, f"rel={rel:.3e}")

    def test_cuda_graph_replay(self):
        rows = 30
        x, ids, wts = self._case(rows)
        self._moe(x, ids, wts, 10.0)  # compile and warm up outside the capture
        graph = torch.cuda.CUDAGraph()
        with patch.object(self.M, "gate_up", wraps=self.M.gate_up) as launched:
            with torch.cuda.graph(graph):
                out = self._moe(x, ids, wts, 10.0)
            self.assertEqual(launched.call_count, 1)
        for _ in range(3):
            nx, nids, nwts = self._case(rows)
            x.copy_(nx)
            ids.copy_(nids)
            wts.copy_(nwts)
            graph.replay()
            got = out.float().clone()
            with patch.object(self.M, "MAX_ROWS", 0):
                ref = self._moe(x, ids, wts, 10.0).float()
            rel = ((got - ref).norm() / ref.norm()).item()
            self.assertLess(rel, self.TOL, f"rel={rel:.3e}")

    def test_other_calls_stay_on_aiter(self):
        (w13, s13), _ = self.w
        fp8, i32 = torch.float8_e4m3fn, torch.int32
        quant, act = self.aiter.QuantType.per_1x128, self.aiter.ActivationType.Silu

        def supported(rows=48, topk=9, block_m=16, w1=w13, w1_scale=s13, **kw):
            a1 = torch.empty(rows, self.DIM, dtype=fp8, device=self.dev)
            return self.M.gate_up_supported(
                kw.get("hidden_states", a1),
                w1,
                torch.empty(64 * 16, dtype=i32, device=self.dev),
                torch.empty(64, dtype=i32, device=self.dev),
                torch.empty(2, dtype=i32, device=self.dev),
                torch.empty(
                    rows, topk, self.INTER, dtype=torch.bfloat16, device=self.dev
                ),
                topk,
                block_m,
                torch.empty(rows, self.DIM // 128, device=self.dev),
                w1_scale,
                kw.get("sorted_weights"),
                kw.get("quant_type", quant),
                kw.get("activation", act),
            )

        self.assertTrue(supported())
        # outside the measured rows, another top-k width or sort block, bf16 activations, routed weights
        # applied in stage 1, per-channel scales, unshuffled weights, another activation: aiter's stage
        self.assertFalse(supported(rows=self.M.MIN_ROWS - 1))
        self.assertFalse(supported(rows=self.M.MAX_ROWS + 1))
        self.assertFalse(supported(topk=8))
        self.assertFalse(supported(block_m=32))
        bf16 = torch.empty(48, self.DIM, dtype=torch.bfloat16, device=self.dev)
        self.assertFalse(supported(hidden_states=bf16))
        self.assertFalse(supported(sorted_weights=torch.empty(64 * 16)))
        self.assertFalse(supported(w1_scale=torch.ones(self.E, 2 * self.INTER, 1)))
        self.assertFalse(supported(w1=w13.clone()))
        self.assertFalse(supported(activation=self.aiter.ActivationType.Gelu))


if __name__ == "__main__":
    unittest.main()
