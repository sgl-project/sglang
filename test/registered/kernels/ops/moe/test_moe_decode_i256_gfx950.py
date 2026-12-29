"""gfx950 FP8 block-scale MoE decode GEMMs at per-rank intermediate 256
(sglang.kernels.ops.moe.decode_i256_gfx950) vs aiter's fused_moe.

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
class TestMoeDecodeI256Gfx950(CustomTestCase):
    """GLM-5.3-Flash FP8 at TP8: hidden 4096, per-rank intermediate 256, top-8 plus the fused shared expert."""

    E, DIM, INTER, TOPK, LIMIT = 289, 4096, 256, 8, 10.0

    @classmethod
    def setUpClass(cls):
        import aiter
        from aiter.ops.flydsl.moe_common import GateMode
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.moe import decode_i256_gfx950 as M

        if not M.decode_i256_enabled():
            raise unittest.SkipTest("needs ROCm >= 7.2 and hipcc")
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

    def _case(self, tok, seed=0, scale=1.0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.stack(
            [torch.randperm(self.E - 1, generator=g)[: self.TOPK] for _ in range(tok)]
        )
        ids = torch.cat([ids, torch.full((tok, 1), self.E - 1)], 1)
        ids = ids.to(self.dev, torch.int32).contiguous()
        wts = torch.softmax(torch.randn(tok, self.TOPK + 1, device=self.dev), -1)
        x = torch.randn(tok, self.DIM, device=self.dev, dtype=torch.bfloat16) * scale
        return x, ids, wts.float().contiguous()

    def _supported(self, x, ids, wts, extra=None, **overrides):
        (w13, s13), (w2, s2) = self.w
        kw = dict(
            hidden_states=x,
            w13=w13,
            w2=w2,
            topk_weights=wts,
            topk_ids=ids,
            w13_scale=s13,
            w2_scale=s2,
            a1_scale=None,
            a2_scale=None,
            expert_mask=None,
            doweight_stage1=False,
            has_bias=False,
            has_pad=False,
            num_local_tokens=None,
            quant_type=self.aiter.QuantType.per_1x128,
            activation=self.aiter.ActivationType.Silu,
            extra=self.extra if extra is None else extra,
        )
        kw.update(overrides)
        return self.M.decode_i256_supported(**kw)

    def test_matches_aiter_across_buckets_and_limits(self):
        from aiter.fused_moe import fused_moe

        (w13, s13), (w2, s2) = self.w
        quant, act = self.aiter.QuantType.per_1x128, self.aiter.ActivationType.Silu
        # Covers both dispatch regimes (ks4 for <=10 and >=45, ks2 for 11..44) and boundary row counts.
        for tok in (1, 2, 6, 10, 11, 12, 18, 24, 36, 44, 45, 48, 64, 96, 128, 192):
            for limit in (self.LIMIT, 0.0):
                with self.subTest(tok=tok, limit=limit):
                    extra = dict(self.extra)
                    if limit > 0:
                        extra["swiglu_limit"] = limit
                    else:
                        extra.pop("swiglu_limit", None)
                    # Large scale on clamped case exercises swiglu_limit saturation.
                    x, ids, wts = self._case(
                        tok, seed=tok, scale=4.0 if limit > 0 else 1.0
                    )
                    self.assertTrue(self._supported(x, ids, wts, extra=extra))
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
                        **extra,
                    ).float()
                    dst = torch.empty(tok, self.DIM, dtype=x.dtype, device=x.device)
                    out = self.M.fused_moe_decode_i256(
                        x, w13, w2, wts, ids, s13, s2, {**extra, "output": dst}
                    )
                    self.assertEqual(out.data_ptr(), dst.data_ptr())
                    self.assertTrue(torch.isfinite(out.float()).all())
                    rel = ((out.float() - ref).norm() / ref.norm()).item()
                    # With swiglu_limit>0 both paths run 2-stage FP8 (tight 1e-2); unclamped
                    # aiter may run 1-stage ASM without intermediate FP8 quant (~1.5% quant noise).
                    tol = 1e-2 if limit > 0 else 2.5e-2
                    self.assertLess(
                        rel, tol, f"tok={tok}, limit={limit}: rel={rel:.3e}"
                    )

    def test_unrouted_slots_zero_input_and_determinism(self):
        from aiter.fused_moe import fused_moe

        (w13, s13), (w2, s2) = self.w
        quant, act = self.aiter.QuantType.per_1x128, self.aiter.ActivationType.Silu
        x, ids, wts = self._case(18, seed=7)
        # -1 expert ids (DP padding rows) and partial unrouted slots
        ids[0, :] = -1
        ids[5, 2:6] = -1
        ids[17, :] = -1
        x[3].zero_()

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
        out1 = self.M.fused_moe_decode_i256(x, w13, w2, wts, ids, s13, s2, self.extra)
        out2 = self.M.fused_moe_decode_i256(x, w13, w2, wts, ids, s13, s2, self.extra)
        self.assertTrue(torch.isfinite(out1.float()).all())
        self.assertTrue((out1[0] == 0).all())
        self.assertTrue((out1[3] == 0).all())
        self.assertTrue((out1[17] == 0).all())
        rel = ((out1.float() - ref).norm() / ref.norm()).item()
        rel_rep = ((out1.float() - out2.float()).norm() / ref.norm()).item()
        self.assertLess(rel, 1.5e-2, f"rel={rel:.3e}")
        self.assertLess(rel_rep, 6e-3, f"repeat spread={rel_rep:.3e}")

    def test_cuda_graph_replay(self):
        from aiter.fused_moe import fused_moe

        (w13, s13), (w2, s2) = self.w
        quant, act = self.aiter.QuantType.per_1x128, self.aiter.ActivationType.Silu
        tok = 12
        x_buf, ids_buf, wts_buf = self._case(tok, seed=11)
        out_buf = torch.empty(tok, self.DIM, dtype=torch.bfloat16, device=self.dev)
        extra = {**self.extra, "output": out_buf}

        # Warm up outside capture
        self.M.fused_moe_decode_i256(x_buf, w13, w2, wts_buf, ids_buf, s13, s2, extra)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.M.fused_moe_decode_i256(
                x_buf, w13, w2, wts_buf, ids_buf, s13, s2, extra
            )

        for seed in (21, 22, 23):
            x_new, ids_new, wts_new = self._case(tok, seed=seed)
            if seed == 23:
                ids_new[2, :] = -1
            x_buf.copy_(x_new)
            ids_buf.copy_(ids_new)
            wts_buf.copy_(wts_new)
            g.replay()
            torch.cuda.synchronize()
            ref = fused_moe(
                x_new,
                w13,
                w2,
                wts_new,
                ids_new,
                quant_type=quant,
                activation=act,
                w1_scale=s13,
                w2_scale=s2,
                **self.extra,
            ).float()
            rel = ((out_buf.float() - ref).norm() / ref.norm()).item()
            self.assertLess(rel, 1.5e-2, f"graph seed={seed}: rel={rel:.3e}")

    def test_guards(self):
        from aiter.ops.flydsl.moe_common import GateMode

        x, ids, wts = self._case(6, seed=1)
        big_x, big_ids, big_wts = self._case(self.M.MAX_TOK + 1, seed=2)
        self.assertFalse(self._supported(big_x, big_ids, big_wts))
        self.assertFalse(self._supported(x, ids, wts, doweight_stage1=True))
        self.assertFalse(self._supported(x, ids, wts, has_bias=True))
        self.assertFalse(self._supported(x, ids, wts, has_pad=True))
        self.assertFalse(
            self._supported(
                x, ids, wts, expert_mask=torch.ones(self.E, device=self.dev)
            )
        )
        self.assertFalse(
            self._supported(
                x,
                ids,
                wts,
                extra={**self.extra, "gate_mode": GateMode.INTERLEAVE.value},
            )
        )
        self.assertTrue(
            self._supported(x, ids, wts, quant_type=self.aiter.QuantType.per_128x128)
        )
        self.assertFalse(
            self._supported(x, ids, wts, quant_type=self.aiter.QuantType.per_Token)
        )
        self.assertFalse(
            self._supported(x, ids, wts, extra={**self.extra, "deterministic": True})
        )


if __name__ == "__main__":
    unittest.main()
