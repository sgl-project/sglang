"""Correctness and dispatch tests for the A100 SM80 BF16 GEMV."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _is_sm80() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0)


@unittest.skipUnless(_is_sm80(), "SM80 BF16 GEMV requires compute capability 8.0")
class TestSM80Bf16Gemv(CustomTestCase):
    def _run_case(self, n, k, seed=0):
        from sglang.kernels.ops.gemm.sm80_bf16_gemv import sm80_bf16_gemv

        torch.manual_seed(seed)
        x = torch.randn(1, k, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
        out = sm80_bf16_gemv(x, w)
        ref = x.float() @ w.float().t()
        cublas = x @ w.t()
        err = (out.float() - ref).abs().max().item()
        err_cublas = (cublas.float() - ref).abs().max().item()
        self.assertLessEqual(err, max(err_cublas * 2.0, 1e-2), (n, k, err, err_cublas))
        self.assertFalse(torch.isnan(out).any().item(), (n, k))

    def test_representative_shapes(self):
        for n, k in [
            (2048, 4096),
            (8192, 4096),
            (14336, 4096),
            (2048, 2048),
            (9216, 2048),
            (12352, 2048),
        ]:
            with self.subTest(n=n, k=k):
                self._run_case(n, k)

    def test_tail_rows(self):
        for n, k in [(1537, 2048), (4103, 4096), (12289, 4096), (16383, 2048)]:
            with self.subTest(n=n, k=k):
                self._run_case(n, k)

    def test_quantization_backend_initialization(self):
        from unittest.mock import patch

        import sglang.srt.layers.quantization.unquant as unquant

        names = (
            "_BF16_GEMM_BACKEND",
            "_cutedsl_bf16_gemm",
            "_use_cutedsl_bf16_gemm",
            "_splitk_tactic",
            "_run_splitk_dense",
            "_direct_default_tactic",
            "_prefer_direct",
            "_run_direct_dense",
            "_warp_splitk_tactic",
            "_run_warp_splitk_dense",
            "_enable_bf16_splitk_gemm",
            "_use_sm107_splitk_tactics",
            "_active_warp_splitk_tactics",
            "_mm_bf16",
            "_flashinfer_autotuner",
            "_skip_aiter_unquant",
            "_sm80_bf16_gemv",
            "_use_sm80_bf16_gemv",
            "_hopper_bf16_gemv",
            "_use_hopper_bf16_gemv",
            "_hopper_bf16_tiny_gemv",
            "_use_hopper_bf16_tiny_gemv",
            "_sm12x_bf16_gemv",
            "_use_sm12x_bf16_gemv",
            "_b12x_bf16_gemv",
        )
        saved = {name: getattr(unquant, name) for name in names}

        def restore():
            for name, value in saved.items():
                setattr(unquant, name, value)

        self.addCleanup(restore)
        with patch.object(unquant, "get_exec") as get_exec:
            get_exec.return_value.kernel.bf16_gemm_backend = "gemv"
            get_exec.return_value.deterministic.enable_deterministic_inference = False
            unquant.initialize_bf16_gemm_config()
        self.assertIsNotNone(unquant._use_sm80_bf16_gemv)
        self.assertEqual(unquant._sm80_bf16_gemv.__name__, "sm80_bf16_gemv")
        self.assertTrue(unquant._use_sm80_bf16_gemv(1, 2048, 4096))
        self.assertFalse(unquant._use_sm80_bf16_gemv(2, 2048, 4096))

    def test_launcher_rejects_invalid_inputs(self):
        from sglang.kernels.ops.gemm.sm80_bf16_gemv import sm80_bf16_gemv

        x = torch.randn(1, 4096, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(2048, 4096, dtype=torch.bfloat16, device="cuda")
        cases = {
            "m": (x.expand(2, -1), w),
            "x_ndim": (x[None, :, :], w),
            "weight_ndim": (x, w[0]),
            "k_mismatch": (x[:, :2048], w),
            "dtype": (x.float(), w),
            "x_noncontiguous": (x.repeat(1, 2)[:, ::2], w),
            "weight_noncontiguous": (
                x,
                torch.empty(4096, 2048, dtype=torch.bfloat16, device="cuda").t(),
            ),
            "x_cpu": (x.cpu(), w),
        }
        for name, (bad_x, bad_w) in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                sm80_bf16_gemv(bad_x, bad_w)

        base = torch.empty(4097, dtype=torch.bfloat16, device="cuda")
        aligned_x = base[1:].view(1, 4096)
        self.assertTrue(aligned_x.is_contiguous())
        self.assertNotEqual(aligned_x.data_ptr() % 16, 0)
        with self.assertRaisesRegex(ValueError, "aligned"):
            sm80_bf16_gemv(aligned_x, w)

    def test_cuda_graph_replay(self):
        from sglang.kernels.ops.gemm.sm80_bf16_gemv import sm80_bf16_gemv

        n, k = 2048, 4096
        x = torch.randn(1, k, dtype=torch.bfloat16, device="cuda") * 0.02
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        sm80_bf16_gemv(x, w)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sm80_bf16_gemv(x, w)

        x.copy_(torch.randn_like(x))
        ref = x @ w.t()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


class TestSM80Bf16Predicate(CustomTestCase):
    def test_shape_and_architecture_envelope(self):
        from unittest.mock import patch

        from sglang.kernels.ops.gemm import sm80_bf16_gemv

        def predicate(capability, m=1, n=2048, k=4096):
            arch = SimpleNamespace(is_sm=lambda major, minor: capability == (8, 0))
            with patch.object(sm80_bf16_gemv, "current_arch", return_value=arch):
                return sm80_bf16_gemv.use_sm80_bf16_gemv(m, n, k)

        self.assertTrue(predicate((8, 0)))
        self.assertTrue(predicate((8, 0), n=12352, k=2048))
        self.assertFalse(predicate((9, 0)))
        self.assertFalse(predicate((8, 6)))
        self.assertFalse(predicate((8, 0), m=2))
        self.assertFalse(predicate((8, 0), n=1024))
        self.assertFalse(predicate((8, 0), n=2048, k=5120))
        self.assertFalse(predicate((8, 0), n=32768))


if __name__ == "__main__":
    unittest.main()
