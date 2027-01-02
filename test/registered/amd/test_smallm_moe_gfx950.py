"""gfx950 small-M MXFP4 fused-MoE kernel (sglang.kernels.ops.moe.smallm_moe_gfx950) vs a bf16 torch reference.

Runs only on ROCm gfx950 with hipcc; everywhere else the module reports itself unavailable and the test is skipped.
"""

import os
import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestSmallMMoeGfx950(CustomTestCase):
    """MXFP4 at the TP4 per-rank intermediate 256; CAP is its dispatch cap."""

    E, INTER, DIM, TOPK, CAP = (
        16,
        256,
        4096,
        10,
        40,
    )  # 10 distinct experts per token, like Qwen3.5's routed topk

    @classmethod
    def setUpClass(cls):
        from aiter import QuantType, dtypes
        from aiter.ops.quant import get_torch_quant
        from aiter.ops.shuffle import shuffle_weight
        from aiter.utility.fp4_utils import e8m0_shuffle

        from sglang.kernels.ops.moe import smallm_moe_gfx950 as M

        cls.M = M
        torch.manual_seed(0)
        dev = torch.device("cuda", 0)
        E, INTER, DIM = cls.E, cls.INTER, cls.DIM
        w1 = torch.randn(E, 2 * INTER, DIM, device=dev, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn(E, DIM, INTER, device=dev, dtype=torch.bfloat16) * 0.05
        tq = get_torch_quant(QuantType.per_1x32)
        w1_q, w1_s = tq(w1, quant_dtype=dtypes.fp4x2)
        w2_q, w2_s = tq(w2, quant_dtype=dtypes.fp4x2)
        w1_q = w1_q.view(E, 2 * INTER, DIM // 2)
        w2_q = w2_q.view(E, DIM, INTER // 2)
        cls.w13 = shuffle_weight(w1_q, layout=(16, 16)).contiguous()
        cls.w2 = shuffle_weight(w2_q, layout=(16, 16)).contiguous()
        cls.w13_scale = e8m0_shuffle(w1_s.view(E * 2 * INTER, -1)).contiguous()
        cls.w2_scale = e8m0_shuffle(w2_s.view(E * DIM, -1)).contiguous()
        # bf16 reference on the dequantized weights (what the kernel computes: bf16 activations, fp32 accumulation)
        cls.w1_deq = cls._dequant(w1_q, w1_s.view(E, 2 * INTER, -1))
        cls.w2_deq = cls._dequant(w2_q, w2_s.view(E, DIM, -1))
        cls.dev = dev

    @staticmethod
    def _dequant(packed, scale_e8m0):
        # fp4 e2m1 nibbles (low nibble first) times 2^(e8m0-127) per 32-element group -> float32
        E, N, KB = packed.shape
        u8 = packed.view(torch.uint8)
        lo, hi = u8 & 0xF, u8 >> 4
        nib = torch.stack([lo, hi], dim=-1).reshape(E, N, KB * 2).to(torch.int64)
        mag = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device
        )
        vals = mag[nib & 7] * torch.where(nib & 8 > 0, -1.0, 1.0)
        sc = torch.pow(2.0, scale_e8m0.view(torch.uint8).to(torch.float32) - 127.0)
        return vals.view(E, N, -1, 32) * sc.unsqueeze(-1)

    def _reference(self, x, ids, wts, swiglu_limit=0.0):
        tok = x.shape[0]
        out = torch.zeros(tok, self.DIM, device=self.dev, dtype=torch.float32)
        for t in range(tok):
            for j in range(ids.shape[1]):
                e = int(ids[t, j])
                g_u = self.w1_deq[e].reshape(2 * self.INTER, self.DIM) @ x[t].float()
                g, u = g_u[: self.INTER], g_u[self.INTER :]
                if swiglu_limit > 0:
                    g = g.clamp(max=swiglu_limit)
                    u = u.clamp(-swiglu_limit, swiglu_limit)
                h = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
                out[t] += float(wts[t, j]) * (
                    self.w2_deq[e].reshape(self.DIM, self.INTER) @ h
                )
        return out.to(torch.bfloat16)

    def _routing(self, tok):
        # distinct experts per token (as topk produces); the kernel's per-expert token list holds up to 64 entries,
        # which tok <= 64 with distinct slots can never exceed
        ids = (
            torch.stack(
                [
                    torch.randperm(self.E, device=self.dev)[: self.TOPK]
                    for _ in range(tok)
                ]
            )
            .to(torch.int32)
            .contiguous()
        )
        wts = torch.softmax(
            torch.randn(tok, self.TOPK, device=self.dev), -1
        ).contiguous()
        return ids, wts

    def test_matches_reference_and_falls_back_above_cap(self):
        M = self.M
        self.assertTrue(
            M.smallm_moe_enabled(), "gfx950 + ROCm>=7.2 + hipcc expected here"
        )
        os.environ["SGLANG_ROCM_SMALLM_MOE"] = "0"
        try:
            self.assertFalse(M.smallm_moe_enabled())
        finally:
            os.environ.pop("SGLANG_ROCM_SMALLM_MOE", None)
        for tok in (1, 3, 16, self.CAP):
            x = torch.randn(tok, self.DIM, device=self.dev, dtype=torch.bfloat16)
            ids, wts = self._routing(tok)
            self.assertTrue(
                M.smallm_moe_supported(
                    x, self.w13, self.w2, ids, None, False, True, False, None
                )
            )
            out = M.smallm_moe_fwd(
                x, self.w13, self.w2, wts, ids, self.w13_scale, self.w2_scale
            )
            torch.cuda.synchronize()
            ref = self._reference(x, ids, wts)
            rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            self.assertLess(rel, 5e-3, f"tok={tok}: rel_l2={rel:.3e}")
            self.assertFalse(out.isnan().any().item())
        # above the dispatch cap the caller must stay on aiter's fused_moe
        x = torch.randn(self.CAP + 1, self.DIM, device=self.dev, dtype=torch.bfloat16)
        ids, _ = self._routing(self.CAP + 1)
        self.assertFalse(
            M.smallm_moe_supported(
                x, self.w13, self.w2, ids, None, False, True, False, None
            )
        )
        # 8 or 9 slots are dispatched only at intermediate 512
        x = torch.randn(4, self.DIM, device=self.dev, dtype=torch.bfloat16)
        ids, _ = self._routing(4)
        for slots in (8, 9):
            self.assertFalse(
                M.smallm_moe_supported(
                    x,
                    self.w13,
                    self.w2,
                    ids[:, :slots].contiguous(),
                    None,
                    False,
                    True,
                    False,
                    None,
                )
            )
        # intermediate 512 does not take Qwen3.5 TP2's 10 or 11 slots
        w13_512 = torch.empty(
            self.E, 1024, self.DIM // 2, device=self.dev, dtype=torch.uint8
        )
        w2_512 = torch.empty(self.E, self.DIM, 256, device=self.dev, dtype=torch.uint8)
        x = torch.randn(4, self.DIM, device=self.dev, dtype=torch.bfloat16)
        ids, _ = self._routing(4)
        self.assertFalse(
            M.smallm_moe_supported(
                x, w13_512, w2_512, ids, None, False, True, False, None
            )
        )

    def test_graph_replay_matches_eager(self):
        M = self.M
        tok = 4
        x = torch.randn(tok, self.DIM, device=self.dev, dtype=torch.bfloat16)
        ids, wts = self._routing(tok)
        eager = M.smallm_moe_fwd(
            x, self.w13, self.w2, wts, ids, self.w13_scale, self.w2_scale
        ).clone()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = M.smallm_moe_fwd(
                x, self.w13, self.w2, wts, ids, self.w13_scale, self.w2_scale
            )
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(gout, eager))


class TestSmallMMoeGfx950I512(TestSmallMMoeGfx950):
    """GLM-5.3-Flash MXFP4 at TP4: per-rank intermediate 512, top-8 plus the fused shared expert."""

    E, INTER, DIM, TOPK = 16, 512, 4096, 9

    def test_matches_reference_and_falls_back_above_cap(self):
        M = self.M
        for slots in (8, 9):
            for tok in (1, 4, 16):
                with self.subTest(slots=slots, tok=tok):
                    x = torch.randn(
                        tok, self.DIM, device=self.dev, dtype=torch.bfloat16
                    )
                    ids, wts = self._routing(tok)
                    ids = ids[:, :slots].contiguous()
                    wts = wts[:, :slots].contiguous()
                    self.assertTrue(
                        M.smallm_moe_supported(
                            x, self.w13, self.w2, ids, None, False, True, False, None
                        )
                    )
                    out = M.smallm_moe_fwd(
                        x, self.w13, self.w2, wts, ids, self.w13_scale, self.w2_scale
                    )
                    torch.cuda.synchronize()
                    ref = self._reference(x, ids, wts)
                    rel = (
                        (out.float() - ref.float()).norm() / ref.float().norm()
                    ).item()
                    self.assertLess(rel, 5e-3, f"rel_l2={rel:.3e}")
        # above 16 tokens, and at Qwen3.5 TP2's 10 slots, aiter's fused_moe stays faster
        x = torch.randn(17, self.DIM, device=self.dev, dtype=torch.bfloat16)
        ids, _ = self._routing(17)
        self.assertFalse(
            M.smallm_moe_supported(
                x, self.w13, self.w2, ids, None, False, True, False, None
            )
        )
        x = torch.randn(4, self.DIM, device=self.dev, dtype=torch.bfloat16)
        ids = torch.stack(
            [torch.randperm(self.E, device=self.dev)[:10] for _ in range(4)]
        ).to(torch.int32)
        self.assertFalse(
            M.smallm_moe_supported(
                x, self.w13, self.w2, ids, None, False, True, False, None
            )
        )

    def test_swiglu_limit_clamp(self):
        # GLM-5.3-Flash ships swiglu_limit=10; x is scaled so gate/up (std ~13) cross +-10
        M, limit = self.M, 10.0
        for slots in (8, 9):
            for tok in (1, 4, 16):
                with self.subTest(slots=slots, tok=tok):
                    x = (torch.randn(tok, self.DIM, device=self.dev) * 4.0).to(
                        torch.bfloat16
                    )
                    ids, wts = self._routing(tok)
                    ids = ids[:, :slots].contiguous()
                    wts = wts[:, :slots].contiguous()
                    out = M.smallm_moe_fwd(
                        x,
                        self.w13,
                        self.w2,
                        wts,
                        ids,
                        self.w13_scale,
                        self.w2_scale,
                        swiglu_limit=limit,
                    )
                    torch.cuda.synchronize()
                    ref = self._reference(x, ids, wts, swiglu_limit=limit).float()
                    unclamped = self._reference(x, ids, wts).float()
                    self.assertGreater(
                        ((unclamped - ref).norm() / ref.norm()).item(), 0.1
                    )
                    rel = ((out.float() - ref).norm() / ref.norm()).item()
                    self.assertLess(rel, 5e-3, f"rel_l2={rel:.3e}")


class TestSmallMMoeGfx950I128(TestSmallMMoeGfx950):
    """MXFP4 at the TP8 per-rank intermediate 128 (4 scale columns, which e8m0_shuffle pads to 8)."""

    INTER, CAP = 128, 56


class TestSmallMMoeGfx950I128FusedShared(TestSmallMMoeGfx950I128):
    """The 11-slot kernel at 128 columns: top-10 plus the fused shared expert, which every token uses."""

    TOPK = 11

    def _routing(self, tok):
        routed = [torch.randperm(self.E - 1)[: self.TOPK - 1] for _ in range(tok)]
        ids = torch.nn.functional.pad(torch.stack(routed), (0, 1), value=self.E - 1)
        wts = torch.softmax(torch.randn(tok, self.TOPK, device=self.dev), -1)
        return ids.to(self.dev, torch.int32).contiguous(), wts.contiguous()


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestSmallMMoeFp8Gfx950(CustomTestCase):
    """FP8 block-scale (e4m3fn, fp32 scale per 128x128 tile) at the TP4 / TP8 per-rank intermediates 256 / 128."""

    E, DIM, TOPK, CAPS = 16, 4096, 10, {256: 20, 128: 48}

    @classmethod
    def setUpClass(cls):
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.moe import smallm_moe_gfx950 as M

        cls.M, cls.dev, cls.w = M, torch.device("cuda", 0), {}
        torch.manual_seed(0)
        for inter in cls.CAPS:
            q = []
            for n, k in ((2 * inter, cls.DIM), (cls.DIM, inter)):
                t = (
                    torch.randn(cls.E, n // 128, 128, k // 128, 128, device=cls.dev)
                    * 0.05
                )
                s = t.abs().amax(dim=(2, 4), keepdim=True) / 448.0
                wq = (t / s).to(torch.float8_e4m3fn)
                deq = (wq.float() * s).view(cls.E, n, k)
                ws = shuffle_weight(wq.view(cls.E, n, k), layout=(16, 16)).contiguous()
                ws.is_shuffled = True
                q.append((ws, s.view(cls.E, n // 128, k // 128).contiguous(), deq))
            cls.w[inter] = q

    def _case(self, tok):
        # distinct routed experts per token plus the fused shared expert (E-1) in slot 10 for every token
        ids = torch.stack([torch.randperm(self.E - 1)[: self.TOPK] for _ in range(tok)])
        ids = torch.cat([ids, torch.full((tok, 1), self.E - 1)], 1)
        ids = ids.to(self.dev, torch.int32).contiguous()
        wts = torch.softmax(torch.randn(tok, self.TOPK + 1, device=self.dev), -1)
        x = torch.randn(tok, self.DIM, device=self.dev, dtype=torch.bfloat16)
        return x, ids, wts

    def _supported(self, x, ids, w13, s13, w2, s2):
        return self.M.smallm_moe_supported(
            x, w13, w2, ids, None, False, True, False, None, s13, s2
        )

    def test_matches_reference_and_guards(self):
        for inter, cap in self.CAPS.items():
            (w13, s13, d13), (w2, s2, d2) = self.w[inter]
            for tok in (1, 3, 8, cap):
                x, ids, wts = self._case(tok)
                self.assertTrue(self._supported(x, ids, w13, s13, w2, s2))
                out = self.M.smallm_moe_fwd(x, w13, w2, wts, ids, s13, s2).float()
                gu = torch.einsum("tjnk,tk->tjn", d13[ids.long()], x.float())
                h = (
                    torch.nn.functional.silu(gu[..., :inter]) * gu[..., inter:]
                ).bfloat16()
                ref = torch.einsum("tjdn,tjn,tj->td", d2[ids.long()], h.float(), wts)
                ref = ref.bfloat16().float()
                rel = ((out - ref).norm() / ref.norm()).item()
                self.assertLess(rel, 2e-3, f"inter={inter} tok={tok}: rel_l2={rel:.3e}")
            # above the cap, with per-channel or non-contiguous FP8 scales, or unshuffled weights: stay on aiter
            x, ids, _ = self._case(cap + 1)
            self.assertFalse(self._supported(x, ids, w13, s13, w2, s2))
            x, ids = x[:4], ids[:4]
            per_channel = torch.ones(self.E, 2 * inter, 1, device=self.dev)
            self.assertFalse(self._supported(x, ids, w13, per_channel, w2, s2))
            self.assertFalse(self._supported(x, ids, w13.clone(), s13, w2, s2))
            self.assertFalse(self._supported(x, ids, w13, s13, w2.clone(), s2))
            s13_strided = s13.mT.contiguous().mT
            self.assertFalse(self._supported(x, ids, w13, s13_strided, w2, s2))


if __name__ == "__main__":
    unittest.main()
