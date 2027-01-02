"""gfx950 DeepSeek-V4 attention projection GEMMs: every tuned route of wqkv_a, wo_a and wo_b
stays within fp32 summation error of the fp64 product of the operands it multiplies, the
quant feeding wqkv_a is aiter's, graph replays of the counter-based routes are stable, and
the o_proj output (wo_a then wo_b) stays within a stated bound of the stock path's."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd-mi35x")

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
    """fp8 [M, K] with a per-1x128 scale [M, K/128] (fp32 values or e8m0 exponents)."""
    m, k = q.shape
    s = scale.double() if scale.dtype == torch.float32 else scale
    return (q.double().view(m, k // 128, 128) * s[..., None]).view(m, k)


def _e8m0_physical_t(scale: torch.Tensor, m: int) -> torch.Tensor:
    """aiter transpose_scale e8m0 bytes ([K/128, M] order) -> fp64 [M, K/128]."""
    raw = scale.view(torch.uint8).reshape(-1)[: scale.numel()]
    return torch.exp2(raw.view(-1, m).t().double() - 127)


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
            route = self.m._route(m_rows)[0]
            if out is None and route == "fused":
                # an LLVM whose fused binary fails _isa_hazard_free leaves these rows stock
                rejected = [k for k, ok in self.m._verified.items() if k[0] == "fused"]
                self.assertIn(False, [self.m._verified[k] for k in rejected], m_rows)
                print(f"wqkv_a rows {m_rows}: fused binary rejected by the ISA check")
                continue
            if out is None:
                # splitk rows the tuned table gives to aiter's asm split-K stay stock
                self.assertEqual(route, "splitk", m_rows)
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


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 only")
class TestOProjGemm(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.gemm import dsv4_o_proj_gfx950 as m

        cls.m = m
        m.warmup_o_proj(
            torch.device("cuda"), wo_a_groups=(2, 16), wo_b_ks=(2048, 16384)
        )

    def _wo_a_operands(self, groups, tokens, seed):
        from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
            quant_wo_a_act_mxfp8,
            wo_a_weight_scale_to_e8m0,
        )

        w, s = _block_fp8_weight(groups * 1024, 4096, seed=seed)
        w_deq = _dequant_weight(w, s).view(groups, 1024, 4096)
        wq, e = wo_a_weight_scale_to_e8m0(w, s, groups, 1024)
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        o = torch.randn(tokens, groups, 4096, device="cuda", generator=g).bfloat16()
        oq, os_ = quant_wo_a_act_mxfp8(o, 128)
        o_deq = (
            oq.double().view(tokens, groups, 32, 128)
            * torch.exp2(os_.view(torch.uint8).double() - 127)[..., None]
        ).view(tokens, groups, 4096)
        return wq, e, oq, os_, w_deq, o_deq

    def test_wo_a_preshuffled_every_tile(self):
        for groups, rows in (
            (16, (1, 16, 17, 64, 100, 256, 512, 576, 1700, 2047, 4000)),
            (2, (1, 16, 32, 33, 64, 65, 300)),
        ):
            for tokens in rows:
                wq, e, oq, os_, w_deq, o_deq = self._wo_a_operands(
                    groups, tokens, seed=tokens
                )
                shuffled = wq.view(groups * 1024, 4096).clone()
                self.m.shuffle_wo_a_(shuffled)
                out = self.m.wo_a_bmm_preshuffled(
                    oq, os_, shuffled.view(groups, 1024, 4096), e
                )
                for gi in range(groups):
                    _assert_close_to_product(
                        self,
                        out[:, gi],
                        o_deq[:, gi],
                        w_deq[gi],
                        ("wo_a", groups, tokens, gi),
                    )

    def test_wo_a_graph_replay_split_k(self):
        """G 2 at 17-64 rows uses split-K tiles whose counters are per stream."""
        wq, e, oq, os_, _, _ = self._wo_a_operands(2, 32, seed=3)
        shuffled = wq.view(2048, 4096).clone()
        self.m.shuffle_wo_a_(shuffled)
        weight = shuffled.view(2, 1024, 4096)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            eager = self.m.wo_a_bmm_preshuffled(oq, os_, weight, e)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = self.m.wo_a_bmm_preshuffled(oq, os_, weight, e)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, eager, rtol=2**-7, atol=1e-3)

    def test_wo_b_every_tile(self):
        from aiter.ops.shuffle import shuffle_weight

        for k, rows in (
            (2048, (1, 16, 32, 64, 100, 200, 512)),
            (
                16384,
                (1, 16, 32, 64, 150, 200, 300, 384, 480, 512, 700, 1024, 2047, 4096),
            ),
        ):
            w, s = _block_fp8_weight(self.m.WO_B_N, k, seed=k)
            w_shuf = shuffle_weight(w.clone(), layout=(16, 16))
            w_deq = _dequant_weight(w, s)
            for m_rows in rows:
                g = torch.Generator(device="cuda").manual_seed(m_rows)
                x = torch.randn(m_rows, k, device="cuda", generator=g).bfloat16()
                out = self.m.wo_b_gemm(x, w_shuf, s)
                self.assertIsNotNone(out, (k, m_rows))
                xq, xs = self.m._quant_e8m0_1x128(x)
                _assert_close_to_product(
                    self,
                    out,
                    _dequant_act(xq, _e8m0_physical_t(xs, m_rows)),
                    w_deq,
                    ("wo_b", k, m_rows),
                )

    def test_wo_b_stock_rows_and_scales_decline(self):
        w, s = _block_fp8_weight(self.m.WO_B_N, 16384, seed=1)
        x = torch.zeros(100, 16384, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(self.m.wo_b_gemm(x, w, s))
        self.assertIsNone(self.m.wo_b_gemm(x[:16], w, s * 0.75))


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    ref = ref.double()
    return ((out.double() - ref).norm() / ref.norm()).item()


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 only")
class TestOProjAgainstStock(CustomTestCase):
    """DEP8 o_proj (16 wo_a groups, wo_b K 16384) through this path and through the stock
    one on the same bf16 input and fp8 weights, each against their fp64 product. wo_a
    multiplies the same operands as stock; wo_b quantizes its activation with a ue8m0
    scale where stock uses an fp32 one, so its output is bounded, not bit-equal."""

    G, R, D = 16, 1024, 4096
    # served DEP8 rows on a FlyDSL wo_b tile: decode / verify buckets up to 512, prefill above
    ROWS = (1, 4, 16, 32, 64, 150, 192, 256, 384, 512, 1024, 2047, 4096, 8192)
    # Same products, fp32 summation order and one bf16 rounding apart.
    WO_A_REL_L2 = 2.0**-8
    # ue8m0 makes each 1x128 scale < 2x coarser, which only pushes small codes into e4m3
    # subnormals; CPU emulation: +0.1e-2 rel. L2 over stock (Gaussian), +0.6e-2 (log-normal).
    WO_B_EXTRA_REL_L2 = 1e-2
    # two independent fp8 activation roundings of ~2.7e-2 rel. L2 each are ~3.8e-2 apart.
    PR_VS_STOCK_REL_L2 = 5e-2

    @classmethod
    def setUpClass(cls):
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.gemm import dsv4_o_proj_gfx950 as m
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.models.deepseek_common.amd import deepseek_v4_wo_a_fp8

        if not fp8_utils._use_aiter_bpreshuffle_gfx95:
            # resolved when fp8_utils is imported; the AMD CI runner exports the flag
            raise unittest.SkipTest(
                "stock wo_b chain needs SGLANG_USE_AITER=1, ROCm 7.2"
            )
        cls.m, cls.fp8_utils, cls.wo_a_fp8 = m, fp8_utils, deepseek_v4_wo_a_fp8
        g, r, d = cls.G, cls.R, cls.D
        m.warmup_o_proj(torch.device("cuda"), wo_a_groups=(g,), wo_b_ks=(g * r,))
        wa, sa = _block_fp8_weight(g * r, d, seed=11)
        cls.wa_deq = _dequant_weight(wa, sa).view(g, r, d)
        cls.wa, cls.wa_e8m0 = deepseek_v4_wo_a_fp8.wo_a_weight_scale_to_e8m0(
            wa, sa, g, r
        )
        shuffled = cls.wa.reshape(g * r, d).clone()
        m.shuffle_wo_a_(shuffled)
        cls.wa_shuffled = shuffled.view(g, r, d)
        wb, cls.wb_scale = _block_fp8_weight(m.WO_B_N, g * r, seed=12)
        cls.wb_deq = _dequant_weight(wb, cls.wb_scale)
        cls.wb_shuffled = shuffle_weight(wb.clone(), layout=(16, 16))

    def _o_proj(self, o: torch.Tensor, ours: bool):
        """(wo_a output, wo_b output) through this path or the stock one."""
        t = o.shape[0]
        oq, os_ = self.wo_a_fp8.quant_wo_a_act_mxfp8(o, 128)
        a = self.wo_a_fp8.apply_wo_a_fp8_mxscale_prequant(
            oq.view(t, -1),
            os_.view(t, -1),
            self.wa_shuffled if ours else self.wa,
            self.wa_e8m0,
            preshuffled=ours,
        )
        x = a.reshape(t, -1)
        if ours:
            y = self.m.wo_b_gemm(x, self.wb_shuffled, self.wb_scale)
            self.assertIsNotNone(y, t)
        else:
            y = self.fp8_utils.aiter_w8a8_block_fp8_linear(
                x, self.wb_shuffled, [128, 128], self.wb_scale, bpreshuffled=True
            )
        return a, y

    def test_o_proj_output_bound(self):
        for t in self.ROWS:
            g = torch.Generator(device="cuda").manual_seed(t)
            o = torch.randn(t, self.G, self.D, device="cuda", generator=g).bfloat16()
            a_ours, y_ours = self._o_proj(o, ours=True)
            a_stock, y_stock = self._o_proj(o, ours=False)
            ref = torch.einsum("tgd,grd->tgr", o.double(), self.wa_deq)
            ref = ref.reshape(t, -1) @ self.wb_deq.t()
            err_ours, err_stock = _rel_l2(y_ours, ref), _rel_l2(y_stock, ref)
            ours_vs_stock = _rel_l2(y_ours, y_stock)
            wo_a_vs_stock = _rel_l2(a_ours, a_stock)
            print(
                f"o_proj rows {t}: rel. L2 vs fp64 ours {err_ours:.4f} stock "
                f"{err_stock:.4f}; ours vs stock {ours_vs_stock:.4f} (wo_a "
                f"{wo_a_vs_stock:.2e})"
            )
            self.assertLessEqual(wo_a_vs_stock, self.WO_A_REL_L2, t)
            self.assertLessEqual(err_ours, err_stock + self.WO_B_EXTRA_REL_L2, t)
            self.assertLessEqual(ours_vs_stock, self.PR_VS_STOCK_REL_L2, t)


if __name__ == "__main__":
    unittest.main()
