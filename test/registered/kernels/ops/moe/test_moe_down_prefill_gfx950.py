"""gfx950 FP8 block-scale MoE prefill down GEMM (sglang.kernels.ops.moe.down_prefill_gfx950) vs aiter's fused_moe.

Runs only on ROCm gfx950 with hipcc; everywhere else the test is skipped.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeDownPrefillGfx950(CustomTestCase):
    """GLM-5.3-Flash FP8 at TP4: hidden 4096, per-rank intermediate 512, top-8 plus the fused shared expert."""

    E, DIM, INTER, TOPK, LIMIT = 24, 4096, 512, 8, 10.0

    @classmethod
    def setUpClass(cls):
        import aiter
        from aiter.ops.flydsl.moe_common import GateMode
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.moe import down_prefill_gfx950 as M

        if not M.down_prefill_enabled():
            raise unittest.SkipTest(
                "needs ROCm >= 7.2, hipcc and an aiter with fused_moe_prepare_stage2"
            )
        cls.M, cls.aiter, cls.dev = M, aiter, torch.device("cuda", 0)
        cls.extra = {"swiglu_limit": cls.LIMIT, "gate_mode": GateMode.SEPARATED.value}
        torch.manual_seed(0)
        cls.w = []
        for n, k in ((2 * cls.INTER, cls.DIM), (cls.DIM, cls.INTER)):
            t = torch.randn(cls.E, n // 128, 128, k // 128, 128, device=cls.dev) * 0.05
            s = t.abs().amax(dim=(2, 4), keepdim=True) / 448.0
            wq = (t / s).to(torch.float8_e4m3fn)
            ws = shuffle_weight(wq.view(cls.E, n, k), layout=(16, 16)).contiguous()
            ws.is_shuffled = True
            cls.w.append((ws, s.view(cls.E, n // 128, k // 128).contiguous()))

    def _case(self, tok):
        # distinct routed experts per token plus the fused shared expert (E-1) in the last slot of every token
        ids = torch.stack([torch.randperm(self.E - 1)[: self.TOPK] for _ in range(tok)])
        ids = torch.cat([ids, torch.full((tok, 1), self.E - 1)], 1)
        ids = ids.to(self.dev, torch.int32).contiguous()
        wts = torch.softmax(torch.randn(tok, self.TOPK + 1, device=self.dev), -1)
        x = torch.randn(tok, self.DIM, device=self.dev, dtype=torch.bfloat16)
        return x, ids, wts.float().contiguous()

    def _supported(self, x, ids, w13, w2, s2, extra=None):
        return self.M.down_prefill_supported(
            x,
            w13,
            w2,
            ids,
            s2,
            None,
            False,
            False,
            False,
            self.extra if extra is None else extra,
        )

    def test_matches_aiter_and_guards(self):
        from aiter.fused_moe import fused_moe

        (w13, s13), (w2, s2) = self.w
        quant, act = (
            self.aiter.QuantType.per_1x128,
            self.aiter.ActivationType.Silu,
        )
        for tok in (
            self.M.MIN_TOK_BY_INTER[self.INTER],
            self.M.MIN_TOK_BY_INTER[self.INTER] + 333,
        ):
            x, ids, wts = self._case(tok)
            self.assertTrue(self._supported(x, ids, w13, w2, s2))
            ref = fused_moe(
                x,
                w13,
                w2,
                wts,
                ids,
                quant_type=quant,
                activation=act,
                w1_scale=s13,
                w2_scale=s2,
                **self.extra,
            ).float()
            for dst in (
                None,
                torch.empty(tok, self.DIM, dtype=x.dtype, device=x.device),
            ):
                extra = (
                    dict(self.extra) if dst is None else {**self.extra, "output": dst}
                )
                out = self.M.fused_moe_down_prefill(
                    x, w13, w2, wts, ids, quant, act, s13, s2, None, None, extra
                )
                if dst is not None:
                    self.assertEqual(out.data_ptr(), dst.data_ptr())
                self.assertTrue(torch.isfinite(out.float()).all())
                rel = ((out.float() - ref).norm() / ref.norm()).item()
                # both are a8w8; they differ only in where the nine partial sums are rounded to bf16
                self.assertLess(rel, 1e-2, f"tok={tok}: rel_l2={rel:.3e}")
        # above the measured range: stay on aiter (this also bounds the scratch buffer)
        big = torch.empty(self.M.MAX_TOK + 1, self.DIM, device=self.dev, dtype=x.dtype)
        big_ids = torch.zeros(self.M.MAX_TOK + 1, self.TOPK + 1, dtype=torch.int32)
        self.assertFalse(self._supported(big, big_ids.to(self.dev), w13, w2, s2))
        del big, big_ids
        # below the crossover, with another top-k width, per-channel scales, unshuffled weights or a fused_moe
        # argument the split entry point does not take: stay on aiter
        x, ids, _ = self._case(self.M.MIN_TOK_BY_INTER[self.INTER])
        self.assertFalse(self._supported(x[:-1], ids[:-1], w13, w2, s2))
        self.assertFalse(self._supported(x, ids[:, :-1].contiguous(), w13, w2, s2))
        per_channel = torch.ones(self.E, self.DIM, 1, device=self.dev)
        self.assertFalse(self._supported(x, ids, w13, w2, per_channel))
        self.assertFalse(self._supported(x, ids, w13, w2.clone(), s2))
        self.assertFalse(
            self._supported(x, ids, w13, w2, s2, {**self.extra, "no_combine": True})
        )

    def test_rows_routed_to_no_expert(self):
        """A DP-gathered MoE input routes its padding rows to expert id -1. aiter's sort skips them, so they
        have no scratch row: their output is zero and the stale scratch map is never read."""
        from aiter.fused_moe import fused_moe

        (w13, s13), (w2, s2) = self.w
        quant, act = (
            self.aiter.QuantType.per_1x128,
            self.aiter.ActivationType.Silu,
        )
        tok = self.M.MIN_TOK_BY_INTER[self.INTER] + 64
        x, ids, wts = self._case(tok)
        pad = torch.zeros(tok, dtype=torch.bool, device=self.dev)
        pad[tok // 2 - 300 : tok // 2] = True  # the tail of the first DP rank's slot
        pad[-500:] = True  # the tail of the second
        ids[pad] = -1
        self.assertTrue(self._supported(x, ids, w13, w2, s2))
        ref = fused_moe(
            x,
            w13,
            w2,
            wts,
            ids,
            quant_type=quant,
            activation=act,
            w1_scale=s13,
            w2_scale=s2,
            **self.extra,
        ).float()
        self.assertEqual(ref[pad].abs().max().item(), 0.0)
        for poison in (False, True):
            if (
                poison
            ):  # what torch.empty may hold on the first call or after the buffers grow
                for buf in self.M._ws[x.device]:
                    buf.view(-1).view(torch.int16)[:] = 0x7FFF
            out = self.M.fused_moe_down_prefill(
                x, w13, w2, wts, ids, quant, act, s13, s2, None, None, dict(self.extra)
            ).float()
            self.assertEqual(out[pad].abs().max().item(), 0.0)
            rel = ((out[~pad] - ref[~pad]).norm() / ref[~pad].norm()).item()
            self.assertLess(rel, 1e-2, f"poison={poison}: rel_l2={rel:.3e}")


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeDownPrefillGfx950Tp8(TestMoeDownPrefillGfx950):
    """GLM-5.3-Flash FP8 at TP8: per-rank intermediate 256."""

    INTER = 256


if __name__ == "__main__":
    unittest.main()
