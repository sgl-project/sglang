"""gfx942 fused MoE for decode batches: accuracy against fp64, determinism, routing and fallback."""

import os
import unittest

import torch

os.environ["SGLANG_ROCM_SMALLM_MOE_GFX942"] = "1"

from sglang.kernels.ops.moe import smallm_moe_gfx942 as smallm
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

H, I, E, TOPK = smallm.HIDDEN, smallm.INTER, smallm.EXPERTS[0], smallm.TOPK
GLOBAL = 4 * E
TOKENS = (1, 2, 3, 4, 6, 8, 33, 40, 48, 64, 96, 128)


def _dequant(w, s):
    n, k = w.shape
    w = w.view(n // 16, k // 16, 16, 16).transpose(1, 2).reshape(n, k)
    s = s.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return w.float().double() * s


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 only",
)
class TestSmallMMoeGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        g = cls.g = torch.Generator("cuda").manual_seed(0)

        def codes(*shape):
            b = torch.randint(
                0, 64, shape, dtype=torch.uint8, device="cuda", generator=g
            )
            b |= (
                torch.randint(
                    0, 2, shape, dtype=torch.uint8, device="cuda", generator=g
                )
                << 7
            )
            w = b.masked_fill_(b == 128, 0).view(torch.float8_e4m3fnuz)
            w.is_shuffled = True
            return w

        def scale(*shape):
            return torch.rand(shape, device="cuda", generator=g) * 0.01 + 0.005

        cls.w13, cls.w2 = codes(E, 2 * I, H), codes(E, H, I)
        cls.s13, cls.s2 = scale(E, 2 * I // 128, H // 128), scale(E, H // 128, I // 128)

    def _inputs(self, tokens, first, local, gain=1.0):
        """Every token picks `local` experts of this rank, the rest from other ranks."""
        x = torch.randn(tokens, H, device="cuda", generator=self.g) * gain
        away = [e for e in range(GLOBAL) if not first <= e < first + E]
        gen, rows = torch.Generator().manual_seed(tokens), []
        for _ in range(tokens):
            here = first + torch.randperm(E, generator=gen)[:local]
            rest = torch.tensor(away)[
                torch.randperm(len(away), generator=gen)[: TOPK - local]
            ]
            rows.append(torch.cat([here, rest])[torch.randperm(TOPK, generator=gen)])
        ids = torch.stack(rows).to("cuda", torch.int32)
        weights = torch.rand(tokens, TOPK, device="cuda", generator=self.g) + 0.1
        return x.bfloat16(), weights / weights.sum(1, keepdim=True) * 2.5, ids

    def _run(self, x, weights, ids, first=0, limit=smallm.LIMIT, w13=None):
        return smallm.try_smallm_moe_gfx942(
            x,
            self.w13 if w13 is None else w13,
            self.w2,
            weights,
            ids,
            self.s13,
            self.s2,
            first,
            limit,
        )

    def _reference(self, x, weights, ids, first):
        y, xd = torch.zeros(x.shape, dtype=torch.float64, device="cuda"), x.double()
        local = ids.long() - first
        for e in local[(local >= 0) & (local < E)].unique().tolist():
            t, k = torch.nonzero(local == e, as_tuple=True)
            gate, up = (xd[t] @ _dequant(self.w13[e], self.s13[e]).T).split(I, 1)
            gate = gate.clamp(max=smallm.LIMIT)
            h = gate * gate.sigmoid() * up.clamp(-smallm.LIMIT, smallm.LIMIT)
            y.index_add_(
                0,
                t,
                h
                @ _dequant(self.w2[e], self.s2[e]).T
                * weights[t, k].double()[:, None],
            )
        return y

    def test_accuracy(self):
        for tokens in TOKENS:
            for first, local, gain in ((0, 2, 1.0), (E, 3, 40.0), (3 * E, TOPK, 1.0)):
                with self.subTest(tokens=tokens, first=first, local=local, gain=gain):
                    args = self._inputs(tokens, first, local, gain)
                    out = self._run(*args, first=first)
                    ref = self._reference(*args, first)
                    self.assertLess(
                        ((out.double() - ref).norm() / ref.norm()).item(), 0.05
                    )
                    self.assertLess(
                        abs((out.double() * ref).sum() / ref.square().sum() - 1).item(),
                        0.015,
                    )
                    for _ in range(3):
                        self.assertTrue(torch.equal(out, self._run(*args, first=first)))

    def test_no_local_expert(self):
        for tokens in TOKENS:
            out = self._run(*self._inputs(tokens, E, 0), first=E)
            self.assertEqual(out.count_nonzero().item(), 0)

    def test_fallback(self):
        x, weights, ids = self._inputs(1, 0, 2)
        plain = self.w13.view(torch.uint8).view(self.w13.dtype)
        self.assertIsNone(self._run(x, weights, ids, limit=0.0))
        self.assertIsNone(self._run(x.float(), weights, ids))
        self.assertIsNone(self._run(x, weights, ids.long()))
        self.assertIsNone(self._run(x, weights, ids, w13=plain))
        for tokens in (9, 32, 129):
            self.assertIsNone(self._run(*self._inputs(tokens, 0, 2)))
        os.environ["SGLANG_ROCM_SMALLM_MOE_GFX942"] = "0"
        try:
            self.assertIsNone(self._run(x, weights, ids))
        finally:
            os.environ["SGLANG_ROCM_SMALLM_MOE_GFX942"] = "1"


if __name__ == "__main__":
    unittest.main()
