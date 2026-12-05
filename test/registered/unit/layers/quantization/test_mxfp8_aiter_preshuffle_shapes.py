"""CPU check of the gfx950 aiter MXFP8 route's per-shape preshuffle allowlist.

With SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE on, SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES
("NxK,NxK") limits which dense weights are kept (16, 16)-preshuffled; empty uses
MXFP8_AITER_PRESHUFFLE_DEFAULT_SHAPES, "all" keeps every shape that fits, and a shape
left out keeps the plain weight."""

import importlib
import sys
import types
import unittest
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# CPU CI has no aiter; the route module only needs the name at import.
_aiter = types.ModuleType("aiter")
_aiter.gemm_a8w8_blockscale = None
with patch.dict(sys.modules, {"aiter": sys.modules.get("aiter", _aiter)}):
    route = importlib.import_module("sglang.kernels.ops.gemm.mxfp8_aiter_gfx95")


class TestMxfp8AiterPreshuffleShapes(CustomTestCase):
    def _supported(self, shapes, n, k, enabled=True):
        with (
            envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(enabled),
            envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES.override(shapes),
            patch.object(route, "_aiter_has_preshuffled_mxfp8", return_value=True),
        ):
            return route.aiter_preshuffle_supported(n, k)

    def test_allowlist_parsing(self):
        with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES.override(
            " 5120x8192, 4608X5120 ,"
        ):
            self.assertEqual(
                route._preshuffle_shapes(), frozenset({(5120, 8192), (4608, 5120)})
            )

    def test_invalid_entries_are_rejected(self):
        for bad in ("0x16", "16x0", "-1x16", "abc", "16", "16x32x64", ",", "all,16x32"):
            with self.subTest(entry=bad):
                with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_SHAPES.override(bad):
                    with self.assertRaises(ValueError):
                        route._preshuffle_shapes()

    def test_switch_off_ignores_the_list(self):
        self.assertFalse(self._supported("not-a-shape", 5120, 8192, enabled=False))

    def test_allowlist_routes_per_shape(self):
        shapes = "5120x8192,4608x5120"
        self.assertTrue(self._supported(shapes, 5120, 8192))
        self.assertTrue(self._supported(shapes, 4608, 5120))
        self.assertFalse(self._supported(shapes, 1792, 5120))

    def test_empty_allowlist_uses_the_default_shapes(self):
        for n, k in route.MXFP8_AITER_PRESHUFFLE_DEFAULT_SHAPES:
            self.assertTrue(n % 16 == 0 and k % 32 == 0, (n, k))
            self.assertTrue(self._supported("", n, k), (n, k))
            self.assertTrue(self._supported("  ", n, k), (n, k))
        self.assertFalse(self._supported("", 1280, 5120))  # left out: slower
        self.assertFalse(self._supported("", 5120, 8192, enabled=False))

    def test_all_keeps_every_fitting_shape(self):
        self.assertTrue(self._supported("all", 1280, 5120))
        self.assertTrue(self._supported(" ALL ", 8192, 5120))
        self.assertFalse(self._supported("all", 8200, 5120))  # N % 16 != 0


if __name__ == "__main__":
    unittest.main()
