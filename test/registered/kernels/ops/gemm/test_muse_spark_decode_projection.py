"""
Tests the Hopper decode projection kernels (decode_projection.py) for bit
equality with the routes they stand in front of: ``bf16_gemm_dispatch`` for the
five dense weight shapes and MuseSpark1xRouter's own products, at every row
count 1..256, eagerly and by replaying a CUDA graph captured with another input.
Small-integer inputs give sums that are exact in any order of additions, so
those cases need no reference library.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="1-gpu-large")

# Row counts on both sides of the kernels' row tiles (8, 16, 32, 48, 64) and the 256 limit.
EDGE_ROWS = (1, 2, 8, 9, 16, 17, 32, 33, 48, 49, 64, 65, 128, 255, 256)


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    as_int = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(as_int), b.contiguous().view(as_int))
    )


def _integers(generator, rows, cols, dtype):
    # |x| <= 4 and |w| <= 4 over 8192 terms: every partial sum is an integer below 2**24.
    return torch.randint(
        -4, 5, (rows, cols), generator=generator, device="cuda", dtype=torch.int32
    ).to(dtype)


@unittest.skipIf(not _is_sm90(), "decode projection kernels require an SM90 GPU")
class TestMuseSparkDecodeProjection(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        import sglang.kernels.ops.gemm.decode_projection as dp
        import sglang.srt.models.muse_spark as muse_spark

        if not dp.decode_projection_supported(torch.cuda.current_device()):
            raise unittest.SkipTest(
                "the kernels' tables were recorded for another SM count"
            )
        cls.dp, cls.model = dp, muse_spark
        # The server sets this for the model before it is built (model_runner.py).
        cls.precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        # Builds the kernels and validates every entry on this device; no call is taken before it.
        assert dp.prebuild_decode_projection()
        cls.generator = torch.Generator(device="cuda").manual_seed(1117)
        cls.router = muse_spark.MuseSpark1xRouter(8192, 256, torch.float32).cuda()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "precision"):
            torch.set_float32_matmul_precision(cls.precision)

    def _normal(self, rows, cols, dtype=torch.bfloat16, scale=1.0):
        x = torch.randn(rows, cols, generator=self.generator, device="cuda")
        return (x * scale).to(dtype)

    def _eager_and_replay(self, run, make_input, reference, rows):
        """Rows where ``run`` is taken but differs from ``reference``; (taken, wrong)."""
        taken, wrong = 0, []
        for m in rows:
            first, second = make_input(m), make_input(m)
            out = run(second)
            if out is None:
                continue
            taken += 1
            expected = reference(second)
            buffer = first.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run(buffer)
            buffer.copy_(second)
            graph.replay()
            torch.cuda.synchronize()
            if not _same_bits(out, expected):
                wrong.append((m, "eager"))
            if captured is None or not _same_bits(captured, expected):
                wrong.append((m, "graph replay"))
            del graph, captured
        return taken, wrong

    def test_dense_equals_dispatch_every_row_count(self):
        from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

        for n, k in sorted(self.dp.DENSE_SHAPES):
            weight = self._normal(n, k, scale=0.05)
            taken, wrong = self._eager_and_replay(
                lambda x: self.dp.decode_dense(x, weight, None),
                lambda m: self._normal(m, k),
                lambda x: bf16_gemm_dispatch(x, weight, None),
                range(1, 257),
            )
            print(f"dense [{n}, {k}]: taken at {taken} of 256 row counts")
            self.assertEqual(wrong, [], f"weight [{n}, {k}]: rows that differ")
            self.assertGreater(taken, 0, f"weight [{n}, {k}] is never taken")

    def test_dense_small_integers_are_exact(self):
        for n, k in sorted(self.dp.DENSE_SHAPES):
            weight = _integers(self.generator, n, k, torch.bfloat16)
            taken = 0
            for m in EDGE_ROWS:
                x = _integers(self.generator, m, k, torch.bfloat16)
                out = self.dp.decode_dense(x, weight, None)
                if out is None:
                    continue
                taken += 1
                exact = (x.double() @ weight.double().t()).to(torch.bfloat16)
                self.assertTrue(_same_bits(out, exact), f"weight [{n}, {k}], {m} rows")
            self.assertGreater(taken, 0, f"weight [{n}, {k}] is never taken")

    def _router_reference(self, method):
        def run(x):
            # The model's own path with the switch off.
            with patch.object(self.model, "_decode_projection_kernel", False):
                return method(x)

        return run

    def test_router_equals_model_paths(self):
        router, dp = self.router, self.dp
        router.weight.data.copy_(self._normal(256, 8192, torch.float32, 0.02))
        router._build_split2()
        taken, wrong = self._eager_and_replay(
            lambda x: dp.decode_router(x, router.weight),
            lambda m: self._normal(m, 8192, torch.float32),
            self._router_reference(router.forward),
            range(2, 9),
        )
        self.assertEqual((taken, wrong), (7, []), "FP32 router, 2..8 rows")
        taken, wrong = self._eager_and_replay(
            lambda x: dp.decode_router_split2(x, router._split2_hi, router._split2_lo),
            lambda m: self._normal(m, 8192),
            self._router_reference(router.forward_split2),
            range(9, 257),
        )
        self.assertEqual((taken, wrong), (248, []), "split router, 9..256 rows")

    def test_router_small_integers_are_exact(self):
        weight = _integers(self.generator, 256, 8192, torch.float32)
        hi = weight.to(torch.bfloat16).t().contiguous()
        lo = _integers(self.generator, 8192, 256, torch.bfloat16)
        for m in range(2, 9):
            x = _integers(self.generator, m, 8192, torch.float32)
            exact = (x.double() @ weight.double().t()).float()
            self.assertTrue(_same_bits(self.dp.decode_router(x, weight), exact), m)
        for m in EDGE_ROWS[3:]:
            x = _integers(self.generator, m, 8192, torch.bfloat16)
            exact = (x.double() @ (hi.double() + lo.double())).float()
            out = self.dp.decode_router_split2(x, hi, lo)
            self.assertTrue(_same_bits(out, exact), m)

    def test_calls_outside_the_tables_are_declined(self):
        dp = self.dp
        weight = self._normal(2304, 8192)
        self.assertIsNone(dp.decode_dense(self._normal(257, 8192), weight, None))
        self.assertIsNone(dp.decode_dense(self._normal(8, 8192), weight, weight[:, 0]))
        self.assertIsNone(dp.decode_dense(self._normal(8, 8192), weight[:2048], None))
        self.assertIsNone(dp.decode_dense(self._normal(8, 16384)[:, ::2], weight, None))
        router = self._normal(256, 8192, torch.float32)
        for m in (1, 9):
            self.assertIsNone(
                dp.decode_router(self._normal(m, 8192, torch.float32), router)
            )
        hi = self._normal(8192, 256)
        for m in (8, 257):
            self.assertIsNone(dp.decode_router_split2(self._normal(m, 8192), hi, hi))
        # cuBLAS runs the FP32 router as TF32 only under "high"; the TF32 kernel must not answer otherwise.
        torch.set_float32_matmul_precision("highest")
        try:
            self.assertIsNone(
                dp.decode_router(self._normal(4, 8192, torch.float32), router)
            )
        finally:
            torch.set_float32_matmul_precision("high")


if __name__ == "__main__":
    unittest.main()
