"""The SM90 small-M GEMV turns itself off, for the stock GEMMs, on SM90 parts other
than the H200 its tables were tuned on, and when TileLang does not emit the wide WGMMA
the tables were tuned for."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import hopper_bf16_small_m_gemv as g
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _source(n):
    return (
        "tl::wgmma_ss<tl::DataType::kBFloat16, tl::DataType::kBFloat16, "
        f"tl::DataType::kFloat32, 64, {n}, 16, false, false, 1, 1>(desc_a, desc_b, acc);"
    )


class TestHopperSmallMGemvGuard(unittest.TestCase):
    def setUp(self):
        saved = (g._READY[0], dict(g._K))
        g._READY[0] = None
        g._K.clear()

        def restore():
            g._READY[0] = saved[0]
            g._K.clear()
            g._K.update(saved[1])

        self.addCleanup(restore)

    def _prepare(self, width=lambda tb: tb, emitter=g._E, name="NVIDIA H200"):
        """prepare() with builds faked: each kernel's WGMMAs are m64n{width(TB)}k16."""

        def build(cfg):
            src = _source(width(cfg[0]))
            return cfg, SimpleNamespace(get_kernel_source=lambda: src)

        with (
            patch.object(g, "_E", emitter),
            patch.object(g, "_build", side_effect=build),
            patch.object(g, "_build_scope", return_value=_Null()),
            patch.object(g.torch.cuda, "set_device"),
            patch.object(g.torch.cuda, "device_count", return_value=1),
            patch.object(g.torch.cuda, "get_device_name", return_value=name),
            self.assertLogs(g.logger, "WARNING")
            if width(112) != 112 or emitter is None
            else _Null(),
        ):
            ready = g.prepare(torch.device("cuda", 0))
        return ready

    def test_tuned_wide_wgmma_enables_the_path(self):
        self.assertTrue(self._prepare())
        self.assertTrue(g._K)
        self.assertTrue(g.use(1, 2304, 8192))

    def test_narrower_wgmma_keeps_the_stock_path(self):
        # TileLang's own choice, gcd(TB, 256): narrower for TB = 112, 240, ...
        self.assertFalse(self._prepare(width=lambda tb: tb & -tb if tb > 64 else tb))
        self.assertFalse(g._K)
        self.assertFalse(g.use(1, 2304, 8192))

    def test_other_sm90_parts_keep_the_stock_path(self):
        for name in ("NVIDIA H100 80GB HBM3", "NVIDIA GH200 480GB", "NVIDIA H20"):
            with self.subTest(name=name):
                g._READY[0] = None
                self.assertFalse(self._prepare(name=name))
                self.assertFalse(g.use(1, 2304, 8192))

    def test_missing_tilelang_internal_keeps_the_stock_path(self):
        self.assertFalse(self._prepare(emitter=None))
        self.assertFalse(g.use(1, 2304, 8192))


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    unittest.main()
