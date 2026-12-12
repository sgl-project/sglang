"""gfx950: Muse Spark's FP8 target-verify GEMMs (fp8w_verify_dense_gemm) at every row they serve.

At each projection's verify widths and TP4 shape, the output matches an FP32 GEMM of the dequantized FP8
operands (rel. L2 below 5e-3), is repeatable bit for bit, and replays bit for bit from a CUDA graph captured after
``warm``. aiter parses every unpooler launch name, and the stream-K QKV GEMM is also checked with program counts
whose runs cross N tiles and at odd row counts.
"""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

# FP8 operands are dequantized exactly in the reference: only FP32 summation order and BF16 output rounding differ.
REL_L2_MAX = 5e-3


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestMuseVerifyDenseFp8Gfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_weight
        from sglang.srt.rocm_muse_spark import model

        cls.dense = dense
        gen = torch.Generator(device="cuda").manual_seed(0)
        cls.weights = {}
        # The weight copies the model serves: the row-major FP8 copy of QKV / O (quantize_weight, as the linear
        # layers keep it) and the unpooler's preshuffled copy (_prepare_verify_dense_unpool).
        for proj, (n, k) in (
            ("qkv", dense.QKV_SHAPE),
            ("o", dense.O_SHAPE),
            ("unpool", dense.UNPOOL_SHAPE),
        ):
            linear = torch.nn.Linear(
                k, n, bias=False, device="cuda", dtype=torch.bfloat16
            )
            with torch.no_grad():
                linear.weight.copy_(
                    torch.randn(n, k, device="cuda", generator=gen) * 0.02
                )
            wq, ws = quantize_weight(linear.weight.data)[:2]
            linear.verify_dense_weight = None
            if proj == "unpool":
                model._prepare_verify_dense_unpool(linear)
            wsh = (
                None
                if linear.verify_dense_weight is None
                else linear.verify_dense_weight[0]
            )
            cls.weights[proj] = (wq, ws, wsh)
        cls.gen = gen
        dense.warm(torch.device("cuda"))

    def _x(self, m, k):
        return torch.randn(m, k, device="cuda", generator=self.gen).to(torch.bfloat16)

    def _ref(self, xq, xs, wq, ws):
        return (xq.float() * xs.view(-1, 1)) @ (wq.float() * ws.view(-1, 1)).T

    def _call(self, proj, x):
        from sglang.kernels.ops.gemm.fp8_prefill_gemm import quantize_rows_fp8

        dense = self.dense
        wq, ws, wsh = self.weights[proj]
        if proj == "qkv":
            x_fp8 = quantize_rows_fp8(x)
            self.assertTrue(dense.qkv_applies(x_fp8, (wq, ws), x.shape[0]))
            return dense.verify_qkv(x_fp8, (wq, ws))
        if proj == "o":
            self.assertTrue(dense.o_applies(x, (wq, ws)))
            return dense.verify_o(x, (wq, ws))
        self.assertTrue(dense.unpool_applies(x, (wsh, ws)))
        return dense.verify_unpool(x, (wsh, ws))

    def test_matches_fp32_and_repeats_bitwise(self):
        from sglang.kernels.ops.gemm.fp8_prefill_gemm import quantize_rows_fp8

        for proj, ((_, k), rows) in self.dense._ROUTES.items():
            wq, ws, _ = self.weights[proj]
            for m in rows:
                with self.subTest(proj=proj, m=m):
                    x = self._x(m, k)
                    y = self._call(proj, x)
                    self.assertEqual(y.dtype, torch.bfloat16)
                    self.assertEqual(tuple(y.shape), (m, wq.shape[0]))
                    ref = self._ref(*quantize_rows_fp8(x), wq, ws)
                    rel = (y.float() - ref).norm() / ref.norm()
                    self.assertLess(rel.item(), REL_L2_MAX)
                    self.assertTrue(torch.equal(_bits(y), _bits(self._call(proj, x))))

    def test_aiter_parses_every_unpool_launch(self):
        from aiter.ops.gemm_op_a8w8 import _parse_flydsl_kernel_name

        self.assertIsNotNone(self.dense._flydsl_bpreshuffle())
        for m, name in self.dense.UNPOOL_FLYDSL.items():
            with self.subTest(m=m):
                self.assertIsNotNone(_parse_flydsl_kernel_name(name))

    def test_streamk_with_runs_across_tiles_and_odd_rows(self):
        """216 programs split this shape's units at tile boundaries; 200 and 256 programs make runs that cross into
        a second N tile (slot 1 of the partials and of the reduce), at row counts that are not a multiple of 8."""
        from sglang.kernels.ops.gemm.fp8_prefill_gemm import quantize_rows_fp8

        wq, ws, _ = self.weights["qkv"]
        bn, bk, _, warps, stages = self.dense.QKV_STREAMK
        for programs in (200, 216, 256):
            for m in (1, 33, 63):
                with self.subTest(programs=programs, m=m):
                    xq, xs = quantize_rows_fp8(self._x(m, self.dense.QKV_SHAPE[1]))
                    y = self.dense.fp8_gemm_streamk(
                        xq, xs, wq, ws, (bn, bk, programs, warps, stages)
                    )
                    ref = self._ref(xq, xs, wq, ws)
                    rel = (y.float() - ref).norm() / ref.norm()
                    self.assertLess(rel.item(), REL_L2_MAX)

    def test_graph_replay_equals_eager(self):
        for proj, ((_, k), rows) in self.dense._ROUTES.items():
            for m in rows:
                with self.subTest(proj=proj, m=m):
                    x = self._x(m, k)
                    eager = self._call(proj, x)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.stream(stream), torch.cuda.graph(graph):
                        out = self._call(proj, x)
                    torch.cuda.current_stream().wait_stream(stream)
                    x.copy_(self._x(m, k))
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(_bits(out), _bits(self._call(proj, x))))
                    self.assertFalse(torch.equal(_bits(out), _bits(eager)))


if __name__ == "__main__":
    unittest.main()
