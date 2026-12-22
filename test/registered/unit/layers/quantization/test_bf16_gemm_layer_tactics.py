"""Unit tests for FlashInfer auto BF16 GEMM autotune and MuseSpark concurrent pooler tactics."""

import types
import unittest
from unittest import mock

import torch

import sglang.srt.layers.communication.muse_spark_gemm_ag as muse_gemm_ag
import sglang.srt.layers.muse_spark.muse_spark_gemm_tactics as muse_tactics
import sglang.srt.layers.quantization.unquant as unquant
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor reporting ``is_cuda == True`` for CPU-only unit tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data)

    @property
    def is_cuda(self) -> bool:
        return True


class TestBf16AutoAndCustomTactic(CustomTestCase):
    def setUp(self):
        self.mm_bf16 = mock.Mock(
            side_effect=lambda a, b, bias, **kw: (
                a.as_subclass(torch.Tensor) @ b.as_subclass(torch.Tensor)
            )
        )
        patches = (
            mock.patch.object(unquant, "_mm_bf16", self.mm_bf16),
            mock.patch.object(unquant, "_flashinfer_autotuner", None),
            mock.patch.object(
                unquant,
                "_bf16_low_m_autotune_max_m",
                unquant._BF16_LOW_M_AUTOTUNE_MAX_M,
            ),
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_low_m_autotune_covers_m_64_default_and_m_256_on_sm107(self):
        self.assertEqual(unquant._BF16_LOW_M_AUTOTUNE_MAX_M, 64)
        self.assertEqual(unquant._BF16_SM107_LOW_M_AUTOTUNE_MAX_M, 256)
        w = _FakeCudaTensor(torch.randn(16, 128, dtype=torch.bfloat16))
        x64 = _FakeCudaTensor(torch.randn(64, 128, dtype=torch.bfloat16))
        x65 = _FakeCudaTensor(torch.randn(65, 128, dtype=torch.bfloat16))
        x256 = _FakeCudaTensor(torch.randn(256, 128, dtype=torch.bfloat16))
        x257 = _FakeCudaTensor(torch.randn(257, 128, dtype=torch.bfloat16))
        tuner = mock.Mock(is_tuning_mode=True)
        with (
            mock.patch.object(unquant, "_flashinfer_autotuner", tuner),
            mock.patch.object(unquant, "get_is_capture_mode", return_value=True),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
        ):
            out64 = unquant._bf16_low_m_autotune(x64, w, None)
            tuner.is_tuning_mode = False
            out65 = unquant._bf16_low_m_autotune(x65, w, None)
            with mock.patch.object(
                unquant,
                "_bf16_low_m_autotune_max_m",
                unquant._BF16_SM107_LOW_M_AUTOTUNE_MAX_M,
            ):
                out256 = unquant._bf16_low_m_autotune(x256, w, None)
                out257 = unquant._bf16_low_m_autotune(x257, w, None)

        self.assertIsNotNone(out64)
        self.assertIsNone(out65)
        self.assertEqual(tuple(out64.shape), (64, 16))
        self.assertIsNotNone(out256)
        self.assertIsNone(out257)
        self.assertEqual(tuple(out256.shape), (256, 16))
        self.assertEqual(self.mm_bf16.call_args.kwargs["backend"], "auto")
        self.assertTrue(self.mm_bf16.call_args.kwargs["pdl"])

    def test_low_m_autotune_adds_addend_without_mutating_it(self):
        w_cpu = torch.randn(16, 128, dtype=torch.bfloat16)
        x_cpu = torch.randn(64, 128, dtype=torch.bfloat16)
        addend = torch.randn(64, 16, dtype=torch.bfloat16)
        before = addend.clone()
        expected = x_cpu @ w_cpu.T + before
        tuner = mock.Mock(is_tuning_mode=False)
        with (
            mock.patch.object(unquant, "_flashinfer_autotuner", tuner),
            mock.patch.object(unquant, "get_is_capture_mode", return_value=True),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
        ):
            out = unquant._bf16_gemm_dispatch_impl(
                _FakeCudaTensor(x_cpu), _FakeCudaTensor(w_cpu), None, addend=addend
            )
        self.mm_bf16.assert_called_once()
        self.assertIsNot(out, addend)
        torch.testing.assert_close(addend, before, rtol=0, atol=0)
        torch.testing.assert_close(out.as_subclass(torch.Tensor), expected)

    def test_bf16_gemm_with_custom_tactic_routes_all_forms(self):
        w_cpu = torch.randn(16, 128, dtype=torch.bfloat16)
        x_cpu = torch.randn(40, 128, dtype=torch.bfloat16)
        w = _FakeCudaTensor(w_cpu)
        x = _FakeCudaTensor(x_cpu)

        for custom_tactic, expected_kwargs in (
            (
                ("cute-dsl", (64, 40, 2, 8)),
                {"pdl": True, "backend": "cute-dsl", "tactic": (64, 40, 2, 8)},
            ),
            (
                ("cute-dsl", (16, 8, 256, 16, 2)),
                {"pdl": True, "backend": "cute-dsl", "tactic": (16, 8, 256, 16, 2)},
            ),
            (("tgv", 42), {"pdl": True, "backend": "tgv", "tactic": 42}),
        ):
            self.mm_bf16.reset_mock()
            out = unquant.bf16_gemm_with_custom_tactic(x, w, None, custom_tactic)
            self.assertEqual(tuple(out.shape), (40, 16))
            self.assertEqual(self.mm_bf16.call_args.kwargs, expected_kwargs)

        torch.testing.assert_close(
            unquant.bf16_gemm_with_custom_tactic(
                x, w, None, ("cublas", None)
            ).as_subclass(torch.Tensor),
            x_cpu @ w_cpu.T,
        )

        # None tactic, non-None bias, non-CUDA input, or non-bf16 dtype falls back to bf16_gemm_dispatch.
        with mock.patch.object(
            unquant, "bf16_gemm_dispatch", return_value="default"
        ) as disp:
            self.assertEqual(
                unquant.bf16_gemm_with_custom_tactic(x, w, None, None), "default"
            )
            self.assertEqual(
                unquant.bf16_gemm_with_custom_tactic(
                    x,
                    w,
                    torch.zeros(16, dtype=torch.bfloat16),
                    ("cute-dsl", (64, 40, 2, 8)),
                ),
                "default",
            )
            self.assertEqual(
                unquant.bf16_gemm_with_custom_tactic(
                    x_cpu, w_cpu, None, ("cute-dsl", (64, 40, 2, 8))
                ),
                "default",
            )
            self.assertEqual(
                unquant.bf16_gemm_with_custom_tactic(
                    _FakeCudaTensor(x_cpu.float()),
                    w,
                    None,
                    ("cute-dsl", (64, 40, 2, 8)),
                ),
                "default",
            )
            self.assertEqual(disp.call_count, 4)

    def test_gemm_local_forwards_custom_tactic(self):
        comm = mock.Mock(world_size=4, rank=1)
        x = torch.randn(24, 128, dtype=torch.bfloat16)
        w = torch.randn(64, 128, dtype=torch.bfloat16)
        tactic = ("cute-dsl", (64, 24, 2, 10))
        with mock.patch.object(
            unquant, "bf16_gemm_with_custom_tactic", return_value="local_out"
        ) as mocked:
            self.assertEqual(muse_gemm_ag.gemm_local(comm, x, w, tactic), "local_out")
        mocked.assert_called_once()
        self.assertEqual(mocked.call_args.args[3], tactic)
        self.assertEqual(tuple(mocked.call_args.args[1].shape), (16, 128))

    def test_gemm_ag_norm_fp4_quant_forwards_custom_tactic(self):
        comm = mock.Mock(world_size=4, rank=0)
        x = torch.randn(24, 128, dtype=torch.bfloat16)
        w = torch.randn(64, 128, dtype=torch.bfloat16)
        norm_w = torch.ones(64, dtype=torch.bfloat16)
        scale = torch.tensor([1.0], dtype=torch.float32)
        tactic = ("cute-dsl", (64, 24, 2, 10))
        fake_fp4 = torch.zeros(24, 32, dtype=torch.uint8)
        fake_sf = torch.zeros(24, 4, dtype=torch.uint8)
        fake_ag = types.ModuleType("flashinfer.comm.mnnvl_cutedsl_ag")
        fake_ag.all_gather_rmsnorm_fp4_quantize = mock.Mock(
            return_value=(fake_fp4, fake_sf)
        )
        fake_comm = types.ModuleType("flashinfer.comm")
        fake_comm.mnnvl_cutedsl_ag = fake_ag
        fake_fi = types.ModuleType("flashinfer")
        fake_fi.comm = fake_comm
        with (
            mock.patch.dict(
                "sys.modules",
                {
                    "flashinfer": fake_fi,
                    "flashinfer.comm": fake_comm,
                    "flashinfer.comm.mnnvl_cutedsl_ag": fake_ag,
                },
            ),
            mock.patch.object(muse_gemm_ag, "_norm_quant_op", return_value="op"),
            mock.patch.object(
                muse_gemm_ag, "gemm_local", return_value="local_out"
            ) as mocked_local,
        ):
            fp4, sf = muse_gemm_ag.gemm_ag_norm_fp4_quant(
                comm, x, w, norm_w, 1e-6, scale, custom_tactic=tactic
            )
        mocked_local.assert_called_once_with(comm, x, w, tactic)
        self.assertIs(fp4, fake_fp4)
        self.assertEqual(sf.dtype, torch.float8_e4m3fn)

    def test_bf16_gemm_needs_autotune_requires_autotuner(self):
        self.assertFalse(unquant.bf16_gemm_needs_autotune())
        with mock.patch.object(unquant, "_flashinfer_autotuner", object()):
            self.assertTrue(unquant.bf16_gemm_needs_autotune())

    def test_concurrent_pooler_tactics_filtering_and_shape_validity(self):
        fake_gemm = types.ModuleType("flashinfer.gemm")
        fake_gemm.is_mm_bf16_tactic_supported = lambda backend, tactic, m, n, k: (
            (backend == "tgv" and tactic < 29)
            or (
                backend == "cute-dsl" and isinstance(tactic, tuple) and len(tactic) == 4
            )
        )
        fake_fi = types.ModuleType("flashinfer")
        fake_fi.gemm = fake_gemm
        muse_tactics.get_concurrent_pooler_tactics.cache_clear()
        with mock.patch.dict(
            "sys.modules", {"flashinfer": fake_fi, "flashinfer.gemm": fake_gemm}
        ):
            tactics = muse_tactics.get_concurrent_pooler_tactics(107)
        self.assertTrue(tactics)
        for backend, tactic in tactics.values():
            if backend == "cute-dsl":
                self.assertEqual(len(tactic), 4)
            elif backend == "tgv":
                self.assertLess(tactic, 29)
            else:
                self.assertEqual((backend, tactic), ("cublas", None))
        muse_tactics.get_concurrent_pooler_tactics.cache_clear()

        for sm in (103, 107):
            table = muse_tactics._CONCURRENT_POOLER_TACTICS[sm]
            self.assertEqual(set(table), {(1024, 8192), (512, 8192), (4096, 8192)})
            for (n, k), ranges in table.items():
                covered = []
                for lo, hi, backend, tactic in ranges:
                    self.assertTrue(1 <= lo <= hi <= 256 and n > 0 and k % 128 == 0)
                    covered.extend(range(lo, hi + 1))
                    if backend == "tgv":
                        self.assertIsInstance(tactic, int)
                    elif backend == "cute-dsl":
                        self.assertIsInstance(tactic, tuple)
                        self.assertIn(len(tactic), (3, 4, 5))
                    else:
                        self.assertEqual((backend, tactic), ("cublas", None))
                self.assertEqual(
                    covered,
                    list(range(1, 257)),
                    f"SM{sm} ({n}, {k}) must cover M=1..256 contiguously",
                )


if __name__ == "__main__":
    unittest.main()
