"""gfx950: Muse Spark's FP8 target-verify GEMMs (fp8w_verify_dense_gemm) at every row they serve.

At each projection's verify widths and TP4 shape, the output matches an FP32 GEMM of the dequantized FP8
operands (rel. L2 below 5e-3), is repeatable bit for bit, and replays bit for bit from a CUDA graph captured after
``warm``. aiter parses every unpooler launch name, and the stream-K QKV GEMM is also checked with program counts
whose runs cross N tiles and at odd row counts. After a weight update that recaptures no graph (a reload whose
post-processing remakes O's FP8 copy, or a direct tensor update of O or the unpooler), eager and replayed verify GEMMs
agree bit for bit, and equal a freshly loaded copy's.
"""

import functools
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=150, suite="base-b-test-1-gpu-small-amd-mi35x")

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


def _graph(fn):
    """(CUDA graph of ``fn()``, its output), captured on a side stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph):
        out = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, out


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestMuseVerifyDenseFp8WeightUpdatesGfx950(CustomTestCase):
    """Verify GEMMs captured at 56 rows before a weight update that recaptures no graph read the new weights."""

    M = 56

    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense

        cls.dense = dense
        cls.gen = torch.Generator(device="cuda").manual_seed(1)
        dense.warm(torch.device("cuda"))

    def _w(self, shape):
        return (torch.randn(shape, device="cuda", generator=self.gen) * 0.02).to(
            torch.bfloat16
        )

    def _x(self, k):
        return torch.randn(self.M, k, device="cuda", generator=self.gen).to(
            torch.bfloat16
        )

    def _o_layer(self):
        """A TP4 O projection with the FP8 copy the loader keeps (its post-processing, the shape registered)."""
        from sglang.srt.layers.quantization import unquant

        # The process-wide registry, restored after the test.
        registered = set(unquant._gfx950_fp8w_weight_shapes)
        self.addCleanup(
            unquant._gfx950_fp8w_weight_shapes.intersection_update, registered
        )
        unquant.register_gfx950_unquantized_gemm_shapes(
            fp8_weights=(self.dense.O_SHAPE,)
        )
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            self._w(self.dense.O_SHAPE), requires_grad=False
        )
        method = unquant.UnquantizedLinearMethod()
        method.process_weights_after_loading(layer)
        self.assertIsNotNone(layer.small_m_fp8_weight)
        return layer, method

    def _assert_replay_is_eager(self, graph, out, fn, before):
        graph.replay()
        torch.cuda.synchronize()
        eager = fn()
        self.assertTrue(torch.equal(_bits(out), _bits(eager)))
        self.assertFalse(torch.equal(_bits(out), _bits(before)))

    def test_o_reload_without_recapture(self):
        """A reload changing only O: its post-processing remakes the FP8 copy; replay reads the new one."""
        layer, method = self._o_layer()
        x = self._x(self.dense.O_SHAPE[1])
        fn = lambda: self.dense.verify_o(x, layer.small_m_fp8_weight)  # noqa: E731
        before = fn()
        graph, out = _graph(fn)
        with torch.no_grad():
            layer.weight.copy_(self._w(self.dense.O_SHAPE))
        method.process_weights_after_loading(layer)
        self._assert_replay_is_eager(graph, out, fn, before)

    def test_o_direct_update(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )
        from sglang.srt.rocm_muse_spark import model

        layer, _ = self._o_layer()
        # as the load step arms it for every attention layer's QKV and O projections
        layer._refresh_after_direct_weight_update = functools.partial(
            model._refresh_fp8_weight, layer
        )
        holder = torch.nn.Module()
        holder.o = layer
        x = self._x(self.dense.O_SHAPE[1])
        fn = lambda: self.dense.verify_o(x, layer.small_m_fp8_weight)  # noqa: E731
        before = fn()
        graph, out = _graph(fn)
        _model_load_weights_direct(holder, [("o.weight", self._w(self.dense.O_SHAPE))])
        self._assert_replay_is_eager(graph, out, fn, before)

    def test_unpooler_direct_update_matches_fresh_load(self):
        """A direct update of the unpooler weight: eager and replayed verify unpooler outputs equal those of a
        model loaded fresh with the new weight."""
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )
        from sglang.srt.rocm_muse_spark import model

        def unpooler(weight):
            linear = torch.nn.Linear(
                self.dense.UNPOOL_SHAPE[1],
                self.dense.UNPOOL_SHAPE[0],
                bias=False,
                device="cuda",
                dtype=torch.bfloat16,
            )
            linear.verify_dense_weight = None
            with torch.no_grad():
                linear.weight.copy_(weight)
            model._prepare_verify_dense_unpool(linear)
            return linear

        served = unpooler(self._w(self.dense.UNPOOL_SHAPE))
        holder = torch.nn.Module()
        holder.unpool = served
        x = self._x(self.dense.UNPOOL_SHAPE[1])
        fn = lambda: self.dense.verify_unpool(x, served.verify_dense_weight)  # noqa: E731
        before = fn()
        graph, out = _graph(fn)
        new = self._w(self.dense.UNPOOL_SHAPE)
        _model_load_weights_direct(holder, [("unpool.weight", new)])
        self._assert_replay_is_eager(graph, out, fn, before)
        fresh = unpooler(new)
        self.assertTrue(
            torch.equal(
                _bits(out),
                _bits(self.dense.verify_unpool(x, fresh.verify_dense_weight)),
            )
        )


if __name__ == "__main__":
    unittest.main()
