"""gfx950 DeepSeek-V4 wqkv_a GEMM: every tuned route stays within fp32 summation error of the
fp64 product of the operands it multiplies, its quant is aiter's, and graph replays of the
counter-based routes are stable."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

FP8 = torch.float8_e4m3fn


def _block_fp8_weight(n: int, k: int, seed: int):
    """Row-major fp8 [n, k] and its fp32 power-of-two 128x128 block scales."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g) * 0.02
    blocks = w.view(n // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=2.0**-100)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (blocks / scale[:, None, :, None]).view(n, k).to(FP8)
    return q, scale.contiguous()


def _dequant_weight(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    return (
        q.double().view(n // 128, 128, k // 128, 128) * scale.double()[:, None, :, None]
    ).view(n, k)


def _dequant_act(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """fp8 [M, K] with an fp32 per-1x128 scale [M, K/128]."""
    m, k = q.shape
    return (q.double().view(m, k // 128, 128) * scale.double()[..., None]).view(m, k)


def _assert_close_to_product(test, out, a, b, ctx, bf16_partials=False):
    """Within one bf16 rounding plus fp32 summation of the fp64 product a @ b.T; a route
    that adds bf16 split-K partials also rounds each partial to bf16."""
    exact = a @ b.t()
    absprod = a.abs() @ b.abs().t()
    bound = exact.abs() * 2.0**-8 + absprod * (2.0**-7 if bf16_partials else 2.0**-16)
    bound = bound + 1e-6
    err = (out.double() - exact).abs()
    test.assertTrue(bool((err <= bound).all()), (*ctx, (err / bound).max().item()))


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 only")
class TestWqkvAGemm(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.gemm import dsv4_wqkv_a_gfx950 as m

        cls.m = m
        cls.w, cls.ws = _block_fp8_weight(m.N, m.K, seed=0)
        cls.w_shuf = shuffle_weight(cls.w.clone(), layout=(16, 16))
        cls.w_deq = _dequant_weight(cls.w, cls.ws)
        m.warmup_wqkv_a(torch.device("cuda"))

    def _x(self, rows, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(rows, self.m.K, device="cuda", generator=g).bfloat16()

    def test_quant_is_aiters(self):
        """The fused route claims aiter's per-1x128 quant bit for bit."""
        import aiter
        from aiter.ops.quant import per_group_quant_hip

        for rows in (1, 77, 1024):
            x = self._x(rows, seed=rows)
            q, s = self.m.quant_1x128(x)
            ref_q, ref_s = per_group_quant_hip(
                x, quant_dtype=aiter.dtypes.fp8, group_size=128
            )
            self.assertTrue(torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8)))
            self.assertTrue(torch.equal(s, ref_s.view(rows, -1)))

    def test_every_route_matches_the_quantized_product(self):
        rows = [1, 2, 16, 17, 31, 33, 64, 77, 113, 150, 185, 256]
        rows += [257, 300, 353, 400, 513, 641, 800, 1345, 1408, 1537, 2048]
        for m_rows in rows:
            x = self._x(m_rows, seed=m_rows)
            out = self.m.wqkv_a_gemm(x, self.w_shuf, self.ws)
            if out is None:
                # splitk rows the tuned table gives to aiter's asm split-K stay stock
                self.assertEqual(self.m._route(m_rows)[0], "splitk", m_rows)
                self.assertTrue(self.m._table_picks_asm_splitk(m_rows), m_rows)
                continue
            q, s = self.m.quant_1x128(x)
            _assert_close_to_product(
                self,
                out,
                _dequant_act(q, s),
                self.w_deq,
                ("wqkv_a", m_rows),
                bf16_partials=self.m._route(m_rows)[0] == "asm",
            )

    def test_graph_replays_are_stable(self):
        """The tail-1 route resets its arrival counters in-kernel; replays must not drift."""
        stream = torch.cuda.Stream()
        for m_rows in (1, 16, 40, 150):
            x = self._x(m_rows, seed=7)
            static_x = x.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                # the workspace is per stream and is only allocated outside a capture
                eager = self.m.wqkv_a_gemm(x, self.w_shuf, self.ws)
                with torch.cuda.graph(graph, stream=stream):
                    out = self.m.wqkv_a_gemm(static_x, self.w_shuf, self.ws)
            if eager is None:
                continue  # a stock row of the tuned table
            self.assertIsNotNone(out, m_rows)
            for _ in range(3):
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, eager), m_rows)
            static_x.copy_(self._x(m_rows, seed=8))
            graph.replay()
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                ref = self.m.wqkv_a_gemm(static_x, self.w_shuf, self.ws)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, ref), m_rows)


if __name__ == "__main__":
    unittest.main()
