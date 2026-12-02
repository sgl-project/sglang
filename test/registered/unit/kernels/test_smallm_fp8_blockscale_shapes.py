"""CPU contracts of the gfx950 small-M FP8 block-scale GEMM's dispatch table (SHAPES):
every (M, N, K) it takes maps to a kernel the .hip file declares, every entry tiles N
and covers K exactly, and a (max M,) band goes to the fallback GEMM."""

import os
import re
import unittest
from unittest import mock

from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as B
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _declared():
    src = open(
        os.path.join(os.path.dirname(B.__file__), "smallm_fp8_blockscale_gemm.hip")
    ).read()
    names = set()
    for mt, nt, s, w in re.findall(
        r"^SMALLM_FP8_BS\((\d+), (\d+), (\d+), (\d+)\)", src, re.M
    ):
        names.add(f"smallm_fp8_bs_m{mt}_n{nt}_s{s}_w{w}")
    for mt, nt, s, w, k in re.findall(
        r"^SMALLM_FP8_BS_SK\((\d+), (\d+), (\d+), (\d+), (\d+)\)", src, re.M
    ):
        names.add(f"smallm_fp8_bs_m{mt}_n{nt}_s{s}_w{w}_k{k}")
    return names


def _kernel(M, N, K):
    cfg = B._config(M, N, K)
    if cfg is None:
        return None
    tiles, steps, waves, splits = cfg
    name = f"smallm_fp8_bs_m{(M + 15) // 16}_n{tiles}_s{steps}_w{waves}"
    return name + (f"_k{splits}" if splits > 1 else "")


class TestSmallMFp8BlockscaleShapes(CustomTestCase):
    def test_every_dispatched_kernel_is_declared(self):
        declared, used = _declared(), set()
        for (N, K), entries in B.SHAPES.items():
            for M in range(1, max(e[0] for e in entries) + 1):
                name = _kernel(M, N, K)
                if name is not None:
                    self.assertIn(name, declared, f"{M=} {N=} {K=}")
                    used.add(name)
        # the .hip file declares exactly the instances SHAPES dispatches
        self.assertEqual(used, declared)

    def test_every_entry_tiles_n_and_covers_k(self):
        for (N, K), entries in B.SHAPES.items():
            for max_m, *cfg in entries:
                if not cfg:
                    continue
                tiles, steps, waves, splits = (tuple(cfg) + (1,))[:4]
                with self.subTest(N=N, K=K, max_m=max_m):
                    self.assertEqual(N % (16 * tiles), 0)
                    self.assertEqual(K, splits * waves * steps * 64)

    def test_glm53_tp4_bands(self):
        # idx_wk: 6-way split-K up to 96 rows
        self.assertEqual(B._config(96, 128, 6144), (1, 2, 8, 6))
        self.assertIsNone(B._config(97, 128, 6144))
        # fused q_a + kv_a: rows 49-64 go to the fallback GEMM, 65-96 split-K again
        self.assertEqual(B._config(8, 2624, 6144), (1, 6, 16, 1))
        self.assertEqual(B._config(48, 2624, 6144), (2, 2, 16, 3))
        self.assertIsNone(B._config(49, 2624, 6144))
        self.assertIsNone(B._config(64, 2624, 6144))
        self.assertEqual(B._config(65, 2624, 6144), (2, 4, 8, 3))
        # o_proj: past 48 rows the bpreshuffle GEMM wins
        self.assertEqual(B._config(48, 6144, 4096), (3, 2, 8, 4))
        self.assertIsNone(B._config(49, 6144, 4096))
        # an existing shape is unchanged
        self.assertEqual(B._config(32, 5120, 4096), (2, 4, 16, 1))
        # no rows: the fallback GEMM
        self.assertIsNone(B._config(0, 2624, 6144))

    def test_deterministic_inference_takes_fallback(self):
        # every band of a shape with a split-K band, split or not, goes to the
        # fallback GEMM; shapes without one are unchanged
        with mock.patch.dict(
            os.environ, {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}
        ):
            for N, K in ((128, 6144), (2624, 6144), (6144, 4096)):
                for M in range(1, 97):
                    self.assertIsNone(B._config(M, N, K), f"{M=} {N=} {K=}")
                    self.assertFalse(B.prefers_bf16_input(M, N, K))
            self.assertEqual(B._config(32, 5120, 4096), (2, 4, 16, 1))
            self.assertEqual(B._config(8, 4096, 2048), (1, 4, 8, 1))
        self.assertEqual(B._config(8, 2624, 6144), (1, 6, 16, 1))
        self.assertEqual(B._config(16, 6144, 4096), (2, 8, 8, 1))


if __name__ == "__main__":
    unittest.main()
