"""gfx950 small-M W8A8 FP8 GEMM on the MiniMax-M3.1 TP4 rowwise dense projections.

Table checks (no GPU needed): every MINIMAX_M31_SHAPES row has a compiled instance in smallm_fp8_gemm.hip, each
(N, K) takes the kernel at exactly the row counts of EXPECTED_ROWS (the rows measured faster than aiter) and at no
other, the other dense projections of the model are not in the table, and the rows are not reachable without
extra_shapes=True or off gfx950.
GPU checks, the table's shapes plus one projection left out of it, at M = 1..17 around every row boundary: the kernel
against aiter.gemm_a8w8_bpreshuffle on the same inputs, the dispatch in apply_fp8_ptpc_linear (kernel only at the
table's rows with SGLANG_SMALLM_FP8_GEMM=1 and allow_smallm_kernel=True; aiter at every other row count and shape,
and when the kernel is not loaded), and the switch parse.
"""

import os
import re
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import smallm_fp8_gfx950 as sm
from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

# (N, K) -> the row counts that take the small-M kernel; every other row count stays on aiter.
EXPECTED_ROWS = {
    (2560, 6144): set(range(1, 13)),  # qkv + index
    (1280, 6144): set(range(1, 13)),  # draft k/v stack
    (1536, 6144): set(range(12, 17)),  # shared gate_up
    (6144, 768): {4},  # shared down
}
# The model's other TP4 rowwise dense projections (draft qkv, o_proj, dense gate_up, dense down): aiter only.
NOT_IN_TABLE = ((2304, 6144), (6144, 2048), (6144, 6144), (6144, 3072))


class TestSmallMFp8Table(CustomTestCase):
    """Table against the .hip instances; arch-independent."""

    @classmethod
    def setUpClass(cls):
        with open(sm._SRC) as f:
            src = f.read()
        cls.instances = {
            tuple(int(v) for v in m.groups())
            for m in re.finditer(
                r"^SMALLM_FP8_GEMM\((\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)",
                src,
                re.M,
            )
        }

    def test_every_row_has_an_instance(self):
        tables = (
            (sm.SHAPES, 0),
            (sm.MINIMAX_M31_SHAPES, 1),  # rows lead with min M
        )
        for table, skip in tables:
            for (n, k), rows in table.items():
                for row in rows:
                    max_m, nt, steps, waves, xlds = row[skip:]
                    inst = ((max_m + 15) // 16, nt, steps, waves, xlds)
                    self.assertIn(inst, self.instances, (n, k))
                    # the launch grid is N // (16 * nt) blocks of nt 16-column tiles
                    self.assertEqual(n % (16 * nt), 0, (n, k))
                    # the kernel's K is WAVES * STEPS * 64 (no K remainder)
                    self.assertEqual(k, waves * steps * 64, (n, k))
                    # MFMA 16x16x128 consumes two 64-wide steps; LDS staging covers one 16-row tile
                    self.assertEqual(steps % 2, 0, (n, k))
                    if xlds:
                        self.assertLessEqual(max_m, 16, (n, k))

    def test_minimax_rows_are_the_measured_rows(self):
        self.assertEqual(set(sm.MINIMAX_M31_SHAPES), set(EXPECTED_ROWS))
        for shape, want in EXPECTED_ROWS.items():
            self.assertNotIn(shape, sm.SHAPES)
            m_in = min(want)
            with patch.object(sm, "_is_gfx950", lambda: True):
                got = {
                    m
                    for m in range(0, 33)
                    if sm.smallm_fp8_gemm_config(m, *shape, True) is not None
                }
                self.assertEqual(got, want, shape)
                # not reachable without the opt-in
                self.assertIsNone(sm.smallm_fp8_gemm_config(m_in, *shape), shape)
            # negative control: not reachable off gfx950
            with patch.object(sm, "_is_gfx950", lambda: False):
                self.assertIsNone(sm.smallm_fp8_gemm_config(m_in, *shape, True), shape)

    def test_other_projections_stay_on_aiter(self):
        with patch.object(sm, "_is_gfx950", lambda: True):
            for shape in NOT_IN_TABLE:
                self.assertNotIn(shape, sm.SHAPES)
                for m in range(1, 17):
                    self.assertIsNone(
                        sm.smallm_fp8_gemm_config(m, *shape, True), (shape, m)
                    )

    def test_switch_parse_is_strict(self):
        self.assertFalse(envs.SGLANG_SMALLM_FP8_GEMM.default)
        with patch.dict(os.environ, {"SGLANG_SMALLM_FP8_GEMM": "maybe"}):
            with self.assertRaises(ValueError):
                envs.SGLANG_SMALLM_FP8_GEMM.get()


ROWS = (1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 16, 17)  # every row boundary of the table


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestSmallMFp8MiniMaxGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SGLANG_USE_AITER", "1")
        import aiter
        from aiter.ops.shuffle import shuffle_weight

        from sglang.srt.layers.quantization import fp8_utils

        cls.aiter, cls.fp8_utils = aiter, fp8_utils
        torch.manual_seed(0)
        cls.weights = {}
        for n, k in (*sm.MINIMAX_M31_SHAPES, NOT_IN_TABLE[1]):
            w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.float8_e4m3fn)
            s = torch.rand(n, 1, device="cuda") * 0.01 + 1e-3
            cls.weights[(n, k)] = (shuffle_weight(w, (16, 16)), s)

    def setUp(self):
        # the switch is read once; drop the cached value when a test toggles it or the kernel state
        self.fp8_utils._smallm_ptpc_on.cache_clear()
        self.addCleanup(self.fp8_utils._smallm_ptpc_on.cache_clear)

    def quant(self, m, k):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        return self.aiter.per_token_quant_hip(x, quant_dtype=self.aiter.dtypes.fp8)

    def reference(self, q, xs, w, s):
        return self.aiter.gemm_a8w8_bpreshuffle(q, w, xs, s, None, torch.bfloat16)

    def count_kernel_calls(self, q, xs, w, s, **kw):
        calls, real = [], self.fp8_utils.smallm_fp8_gemm
        with patch.object(
            self.fp8_utils,
            "smallm_fp8_gemm",
            lambda *a, **k: calls.append(1) or real(*a, **k),
        ):
            out = self.fp8_utils.apply_fp8_ptpc_linear((q, xs), w, s, **kw)
        return out, len(calls)

    def test_kernel_matches_aiter(self):
        self.assertTrue(
            sm.smallm_fp8_gemm_enabled(),
            "the kernel must build on gfx950 (ROCm >= 7.2)",
        )
        for (n, k), (w, s) in self.weights.items():
            for m in ROWS:
                if sm.smallm_fp8_gemm_config(m, n, k, True) is None:
                    self.assertNotIn(m, EXPECTED_ROWS.get((n, k), ()))
                    continue
                with self.subTest(n=n, k=k, m=m):
                    q, xs = self.quant(m, k)
                    got = sm.smallm_fp8_gemm(q, w, xs, s, torch.bfloat16, True).float()
                    ref = self.reference(q, xs, w, s).float()
                    # only the accumulation order differs: within 2 bf16 ulps of the reference
                    ulp = torch.exp2(torch.floor(torch.log2(ref.abs() + 1e-30)) - 6)
                    err = (got - ref).abs()
                    self.assertTrue((err <= ulp + 1e-5 * ref.abs().max()).all())
                    rel = (got - ref).norm() / ref.norm()
                    self.assertLess(rel.item(), 5e-3)

    def test_dispatch_routes_by_rows(self):
        self.assertTrue(
            sm.smallm_fp8_gemm_enabled(),
            "the kernel must build on gfx950 (ROCm >= 7.2)",
        )
        for (n, k), (w, s) in self.weights.items():
            for m in ROWS:
                with self.subTest(n=n, k=k, m=m):
                    q, xs = self.quant(m, k)
                    ref = self.reference(q, xs, w, s)
                    with envs.SGLANG_SMALLM_FP8_GEMM.override(True):
                        self.fp8_utils._smallm_ptpc_on.cache_clear()
                        got, n_on = self.count_kernel_calls(
                            q, xs, w, s, allow_smallm_kernel=True
                        )
                        # call site without the opt-in stays on aiter
                        plain, n_plain = self.count_kernel_calls(q, xs, w, s)
                    # kernel only at the table's rows, aiter at every other row count and shape
                    self.assertEqual(n_on, int(m in EXPECTED_ROWS.get((n, k), ())))
                    self.assertEqual(n_plain, 0)
                    self.assertEqual(tuple(got.shape), (m, n))
                    self.assertTrue(torch.equal(plain, ref))
                    rel = (got.float() - ref.float()).norm() / ref.float().norm()
                    self.assertLess(rel.item(), 5e-3)

    def test_switch_off_stays_on_aiter(self):
        # negative control: the default (off) never calls the kernel
        (n, k), (w, s) = next(iter(self.weights.items()))
        q, xs = self.quant(8, k)
        self.assertFalse(envs.SGLANG_SMALLM_FP8_GEMM.get())
        got, calls = self.count_kernel_calls(q, xs, w, s, allow_smallm_kernel=True)
        self.assertEqual(calls, 0)
        self.assertTrue(torch.equal(got, self.reference(q, xs, w, s)))

    def test_empty_batch_stays_on_aiter(self):
        # M = 0 (an idle DP rank) never reaches the kernel, whatever the switch says
        (n, k), (w, s) = next(iter(self.weights.items()))
        # No real aiter launch at M = 0: a zero-size launch is rejected by HIP (hipErrorInvalidValue), which torch
        # reports on the next unrelated call. That is how main behaves too and is not what this test is about, so
        # the aiter GEMM is replaced by a recorder and the inputs are built empty.
        q = torch.empty(0, k, device="cuda", dtype=self.aiter.dtypes.fp8)
        xs = torch.empty(0, 1, device="cuda", dtype=torch.float32)
        aiter_calls = []

        def fake_aiter_gemm(a, b, a_s, b_s, bias, dtype):
            aiter_calls.append(tuple(a.shape))
            return torch.empty(a.shape[0], b.shape[0], device=a.device, dtype=dtype)

        with (
            envs.SGLANG_SMALLM_FP8_GEMM.override(True),
            patch.object(self.aiter, "gemm_a8w8_bpreshuffle", fake_aiter_gemm),
        ):
            self.fp8_utils._smallm_ptpc_on.cache_clear()
            got, calls = self.count_kernel_calls(q, xs, w, s, allow_smallm_kernel=True)
        self.assertEqual(calls, 0)
        self.assertEqual(aiter_calls, [(0, k)])
        self.assertEqual(tuple(got.shape), (0, n))

    def test_falls_back_when_kernel_not_loaded(self):
        # build failure / unsupported toolchain: smallm_fp8_gemm_enabled() is False, aiter runs
        (n, k), (w, s) = next(iter(self.weights.items()))
        q, xs = self.quant(8, k)
        with (
            envs.SGLANG_SMALLM_FP8_GEMM.override(True),
            patch.object(sm, "_mod", False),
        ):
            self.fp8_utils._smallm_ptpc_on.cache_clear()
            got, calls = self.count_kernel_calls(q, xs, w, s, allow_smallm_kernel=True)
        self.assertEqual(calls, 0)
        self.assertTrue(torch.equal(got, self.reference(q, xs, w, s)))


if __name__ == "__main__":
    unittest.main()
