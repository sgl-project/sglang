"""CPU unit tests for SM120 128x128 block-FP8 small-M GEMV dispatch."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.gemm import sm120_fp8_block128_gemv as gemv_mod  # noqa: E402
from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import (  # noqa: E402
    sm120_fp8_block128_gemv,
    use_sm120_fp8_block128_gemv,
)
from sglang.srt.layers.quantization import fp8_utils  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestFp8Sm120Block128GemvDispatch(CustomTestCase):
    def _run_dispatch(
        self,
        *,
        m: int = 2,
        n: int = 2048,
        k: int = 4096,
        block_size=None,
        is_sm120: bool = True,
        env_enabled: bool = True,
        backend: str = "auto",
        exec_published: bool = True,
        deterministic: bool = False,
        batch_invariant: bool = False,
        compiling: bool = False,
        input_dtype: torch.dtype = torch.bfloat16,
        input_scale=None,
        bias=None,
        shape_3d: bool = False,
        non_contiguous_ws: bool = False,
        misaligned_x: bool = False,
        misaligned_w: bool = False,
        weight_meta_device: bool = False,
    ):
        if block_size is None:
            block_size = [128, 128]
        if misaligned_x:
            x = torch.zeros(m * k + 1, dtype=input_dtype)[1:].view(
                (1, m, k) if shape_3d else (m, k)
            )
            self.assertTrue(x.is_contiguous())
            self.assertNotEqual(x.data_ptr() % 16, 0)
        else:
            x_shape = (1, m, k) if shape_3d else (m, k)
            x = torch.zeros(x_shape, dtype=input_dtype)
        if misaligned_w:
            w = (
                torch.zeros(n * k + 1, dtype=torch.uint8)[1:]
                .view(n, k)
                .view(torch.float8_e4m3fn)
            )
            self.assertTrue(w.is_contiguous())
            self.assertNotEqual(w.data_ptr() % 16, 0)
        elif weight_meta_device:
            w = torch.empty((n, k), dtype=torch.float8_e4m3fn, device="meta")
        else:
            w = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
        ws = torch.ones((n // 128, k // 128), dtype=torch.float32)
        if non_contiguous_ws:
            ws = torch.ones((k // 128, n // 128), dtype=torch.float32).t()

        gemv_out = torch.full((m, n), 3.0, dtype=torch.bfloat16)
        cutlass_out = torch.full((m, n), 7.0, dtype=input_dtype)
        quant_q = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
        quant_s = torch.ones((m, k // 128), dtype=torch.float32)

        fake_ctx = SimpleNamespace(
            is_config_namespace_published=lambda name: exec_published and name == "exec"
        )
        fake_exec = SimpleNamespace(
            kernel=SimpleNamespace(fp8_gemm_runner_backend=backend),
            deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
        )

        with (
            mock.patch.object(
                fp8_utils, "is_sm120", return_value=is_sm120
            ) as mock_is_sm120,
            fp8_utils.envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_GEMV.override(env_enabled),
            mock.patch.object(fp8_utils, "get_context", return_value=fake_ctx),
            mock.patch.object(fp8_utils, "get_exec", return_value=fake_exec),
            mock.patch.object(
                fp8_utils,
                "get_fp8_gemm_runner_backend",
                return_value=fp8_utils.Fp8GemmRunnerBackend(backend),
            ),
            mock.patch.object(
                fp8_utils,
                "_deterministic_inference_enabled",
                return_value=deterministic,
            ),
            mock.patch.object(
                fp8_utils,
                "is_batch_invariant_mode_enabled",
                return_value=batch_invariant,
            ),
            mock.patch.object(
                torch.compiler,
                "is_compiling",
                return_value=compiling,
            ),
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                fp8_utils,
                "_use_sm120_fp8_block128_gemv",
                wraps=fp8_utils._use_sm120_fp8_block128_gemv,
            ) as spy_pred,
            mock.patch.object(
                fp8_utils,
                "use_sm120_fp8_block128_gemv",
                wraps=fp8_utils.use_sm120_fp8_block128_gemv,
            ) as spy_shape_pred,
            mock.patch.object(
                fp8_utils,
                "sm120_fp8_block128_gemv",
                return_value=gemv_out,
            ) as mock_gemv,
            mock.patch.object(
                fp8_utils,
                "sglang_per_token_group_quant_fp8_row_padded",
                return_value=(quant_q, quant_s),
            ) as mock_quant,
            mock.patch.object(
                fp8_utils,
                "fp8_blockwise_scaled_mm",
                return_value=cutlass_out,
                create=True,
            ) as mock_cutlass,
            mock.patch.object(torch, "empty", wraps=torch.empty) as spy_empty,
            mock.patch.object(
                torch, "empty_like", wraps=torch.empty_like
            ) as spy_empty_like,
        ):
            out = fp8_utils.cutlass_w8a8_block_fp8_linear_with_fallback(
                x, w, block_size, ws, input_scale=input_scale, bias=bias
            )
        self._last_mock_is_sm120 = mock_is_sm120
        self._last_spy_pred = spy_pred
        self._last_spy_shape_pred = spy_shape_pred
        return (
            out,
            mock_gemv,
            mock_quant,
            mock_cutlass,
            spy_empty,
            spy_empty_like,
        )

    def test_routes_small_m_bf16_on_sm120(self):
        bias = torch.ones((2048,), dtype=torch.bfloat16)
        (
            out,
            mock_gemv,
            mock_quant,
            mock_cutlass,
            spy_empty,
            spy_empty_like,
        ) = self._run_dispatch(m=2, n=2048, k=4096, bias=bias, shape_3d=True)
        mock_gemv.assert_called_once()
        mock_quant.assert_not_called()
        mock_cutlass.assert_not_called()
        self.assertEqual(self._last_spy_pred.call_count, 1)
        self.assertEqual(self._last_spy_shape_pred.call_count, 1)
        self.assertEqual(spy_empty.call_count, 0)
        self.assertEqual(spy_empty_like.call_count, 0)
        self.assertEqual(tuple(out.shape), (1, 2, 2048))
        expected = torch.full((1, 2, 2048), 4.0, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(out, expected))

    def test_respects_env_kill_switch(self):
        (
            _,
            mock_gemv,
            mock_quant,
            mock_cutlass,
            spy_empty,
            spy_empty_like,
        ) = self._run_dispatch(env_enabled=False)
        mock_gemv.assert_not_called()
        mock_quant.assert_called_once()
        mock_cutlass.assert_called_once()
        self.assertEqual(self._last_spy_pred.call_count, 1)
        self.assertEqual(self._last_spy_shape_pred.call_count, 0)
        self.assertEqual(spy_empty.call_count, 0)
        self.assertEqual(spy_empty_like.call_count, 0)

    def test_respects_explicit_fp8_gemm_backend_and_sm121_gate(self):
        from sglang.srt.utils import device as device_utils

        # Explicit --fp8-gemm-backend=cutlass must bypass GEMV (both published exec and standalone).
        for exec_pub in (True, False):
            with self.subTest(backend="cutlass", exec_published=exec_pub):
                (
                    _,
                    mock_gemv,
                    mock_quant,
                    mock_cutlass,
                    spy_empty,
                    spy_empty_like,
                ) = self._run_dispatch(backend="cutlass", exec_published=exec_pub)
                mock_gemv.assert_not_called()
                mock_quant.assert_called_once()
                mock_cutlass.assert_called_once()
                self.assertEqual(self._last_spy_pred.call_count, 1)
                self.assertEqual(self._last_spy_shape_pred.call_count, 0)
                self.assertEqual(spy_empty.call_count, 0)
                self.assertEqual(spy_empty_like.call_count, 0)

            with self.subTest(backend="auto", exec_published=exec_pub):
                (
                    _,
                    mock_gemv,
                    mock_quant,
                    mock_cutlass,
                    spy_empty,
                    spy_empty_like,
                ) = self._run_dispatch(backend="auto", exec_published=exec_pub)
                mock_gemv.assert_called_once()
                mock_quant.assert_not_called()
                mock_cutlass.assert_not_called()
                self.assertEqual(self._last_spy_pred.call_count, 1)
                self.assertEqual(self._last_spy_shape_pred.call_count, 1)
                self.assertEqual(spy_empty.call_count, 0)
                self.assertEqual(spy_empty_like.call_count, 0)

        # Auto-dispatch uses exact is_sm120() == (12, 0), excluding untested GB10 (12, 1).
        for cap, expected in [((12, 0), True), ((12, 1), False), ((9, 0), False)]:
            with self.subTest(capability=cap):
                device_utils.is_sm120.cache_clear()
                try:
                    with (
                        mock.patch.object(device_utils, "is_cuda", return_value=True),
                        mock.patch.object(
                            torch.cuda, "get_device_capability", return_value=cap
                        ),
                    ):
                        self.assertIs(fp8_utils.is_sm120(), expected)
                finally:
                    device_utils.is_sm120.cache_clear()

    def test_respects_deterministic_inference_and_batch_invariant(self):
        for label, opts in [
            ("deterministic", dict(deterministic=True)),
            ("batch_invariant", dict(batch_invariant=True)),
        ]:
            with self.subTest(mode=label):
                (
                    _,
                    mock_gemv,
                    mock_quant,
                    mock_cutlass,
                    spy_empty,
                    spy_empty_like,
                ) = self._run_dispatch(**opts)
                mock_gemv.assert_not_called()
                mock_quant.assert_called_once()
                mock_cutlass.assert_called_once()
                self.assertEqual(self._last_spy_pred.call_count, 1)
                self.assertEqual(self._last_spy_shape_pred.call_count, 0)
                self.assertEqual(spy_empty.call_count, 0)
                self.assertEqual(spy_empty_like.call_count, 0)

    def test_skips_under_torch_compile(self):
        (
            _,
            mock_gemv,
            mock_quant,
            mock_cutlass,
            spy_empty,
            spy_empty_like,
        ) = self._run_dispatch(compiling=True)
        self._last_mock_is_sm120.assert_not_called()
        mock_gemv.assert_not_called()
        mock_quant.assert_called_once()
        mock_cutlass.assert_called_once()
        self.assertEqual(self._last_spy_pred.call_count, 1)
        self.assertEqual(self._last_spy_shape_pred.call_count, 0)
        self.assertEqual(spy_empty.call_count, 0)
        self.assertEqual(spy_empty_like.call_count, 0)

    def test_skips_fallback_cases_with_zero_extra_allocations(self):
        for label, kwargs, reaches_shape_pred in [
            ("non_sm120", dict(is_sm120=False), False),
            ("fp16_input", dict(input_dtype=torch.float16), False),
            ("m2_ultra_wide_n", dict(m=2, n=12288, k=2048), True),
            ("m3_wide_n", dict(m=3, n=10240, k=2048), True),
            ("m4_wide_n", dict(m=4, n=8192, k=4096), True),
            ("m5_medium_n", dict(m=5, n=4096, k=4096), True),
            ("m9_small_n", dict(m=9, n=1024, k=2048), True),
            ("m16_small_n", dict(m=16, n=1024, k=2048), True),
            ("block32", dict(block_size=[32, 32]), True),
            ("non_contiguous_ws", dict(non_contiguous_ws=True), False),
            ("misaligned_x", dict(m=2, n=1024, k=2048, misaligned_x=True), False),
            ("misaligned_w", dict(m=2, n=1024, k=2048, misaligned_w=True), False),
            ("cross_device_weight", dict(weight_meta_device=True), False),
        ]:
            with self.subTest(case=label):
                (
                    _,
                    mock_gemv,
                    _,
                    mock_cutlass,
                    spy_empty,
                    spy_empty_like,
                ) = self._run_dispatch(**kwargs)
                mock_gemv.assert_not_called()
                mock_cutlass.assert_called_once()
                self.assertEqual(self._last_spy_pred.call_count, 1)
                self.assertEqual(
                    self._last_spy_shape_pred.call_count,
                    1 if reaches_shape_pred else 0,
                )
                self.assertEqual(spy_empty.call_count, 0)
                self.assertEqual(spy_empty_like.call_count, 0)

    def test_prequantized_input_bypasses_gemv(self):
        scale = torch.ones((2, 4096 // 128), dtype=torch.float32)
        (
            _,
            mock_gemv,
            mock_quant,
            mock_cutlass,
            spy_empty,
            spy_empty_like,
        ) = self._run_dispatch(input_dtype=torch.float8_e4m3fn, input_scale=scale)
        mock_gemv.assert_not_called()
        mock_quant.assert_not_called()
        mock_cutlass.assert_called_once()
        self.assertEqual(self._last_spy_pred.call_count, 0)
        self.assertEqual(self._last_spy_shape_pred.call_count, 0)
        self.assertEqual(spy_empty.call_count, 0)
        self.assertEqual(spy_empty_like.call_count, 0)

    def test_predicate_alignment_and_ndim_guards(self):
        x = torch.zeros((2, 2048), dtype=torch.bfloat16)
        w = torch.zeros((1024, 2048), dtype=torch.float8_e4m3fn)
        ws = torch.ones((1024 // 128, 2048 // 128), dtype=torch.float32)
        # Contiguous views offset by 1 element so they isolate data_ptr() % 16 == 0.
        x_misaligned = torch.zeros(2 * 2048 + 1, dtype=torch.bfloat16)[1:].view(2, 2048)
        self.assertTrue(x_misaligned.is_contiguous())
        self.assertNotEqual(x_misaligned.data_ptr() % 16, 0)
        w_misaligned = (
            torch.zeros(1024 * 2048 + 1, dtype=torch.uint8)[1:]
            .view(1024, 2048)
            .view(torch.float8_e4m3fn)
        )
        self.assertTrue(w_misaligned.is_contiguous())
        self.assertNotEqual(w_misaligned.data_ptr() % 16, 0)
        x_non_contig = torch.zeros((2, 2049), dtype=torch.bfloat16)[:, 1:]
        self.assertFalse(x_non_contig.is_contiguous())

        with (
            mock.patch.object(fp8_utils, "is_sm120", return_value=True),
            fp8_utils.envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_GEMV.override(True),
            mock.patch.object(
                fp8_utils, "_fp8_gemm_backend_is_auto", return_value=True
            ),
            mock.patch.object(
                fp8_utils, "_deterministic_inference_enabled", return_value=False
            ),
            mock.patch.object(
                fp8_utils, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
        ):
            self.assertTrue(
                fp8_utils._use_sm120_fp8_block128_gemv(x, w, ws, [128, 128])
            )
            self.assertFalse(
                fp8_utils._use_sm120_fp8_block128_gemv(x_misaligned, w, ws, [128, 128])
            )
            self.assertFalse(
                fp8_utils._use_sm120_fp8_block128_gemv(x, w_misaligned, ws, [128, 128])
            )
            self.assertFalse(
                fp8_utils._use_sm120_fp8_block128_gemv(x_non_contig, w, ws, [128, 128])
            )
            self.assertFalse(
                fp8_utils._use_sm120_fp8_block128_gemv(x, w, ws[:4], [128, 128])
            )
            self.assertFalse(
                fp8_utils._use_sm120_fp8_block128_gemv(
                    x.unsqueeze(0), w, ws, [128, 128]
                )
            )
            self.assertFalse(
                fp8_utils._use_sm120_fp8_block128_gemv(
                    x, w.unsqueeze(0), ws, [128, 128]
                )
            )
            self.assertFalse(fp8_utils._use_sm120_fp8_block128_gemv(x, w, ws, None))

    def test_direct_jit_factory_arch_gate(self):
        import sglang.kernels.arch as arch_module
        from sglang.kernels.arch._cuda import CudaArch
        from sglang.kernels.arch._hip import HipArch
        from sglang.kernels.arch.base import DeviceArch

        def _cuda_arch(major: int, minor: int) -> CudaArch:
            arch = CudaArch()
            arch.props = SimpleNamespace(major=major, minor=minor)
            return arch

        def _hip_arch(gcn_arch: str) -> HipArch:
            arch = HipArch()
            arch.props = SimpleNamespace(gcnArchName=gcn_arch)
            return arch

        archs = [
            ("sm90", _cuda_arch(9, 0), False),
            ("sm100", _cuda_arch(10, 0), False),
            ("sm120", _cuda_arch(12, 0), True),
            ("sm121", _cuda_arch(12, 1), True),
            ("sm130", _cuda_arch(13, 0), False),
            ("gfx950", _hip_arch("gfx950"), False),
            ("cpu", DeviceArch(), False),
        ]
        factory = gemv_mod._jit_sm120_fp8_block128_gemv_module.__wrapped__
        sentinel = object()
        for name, fake_arch, allowed in archs:
            with self.subTest(arch=name):
                with (
                    mock.patch.object(arch_module, "_DEVICE_ARCH", fake_arch),
                    mock.patch.object(
                        gemv_mod, "is_arch_support_pdl", return_value=True
                    ),
                    mock.patch.object(
                        gemv_mod, "load_jit", return_value=sentinel
                    ) as mock_load,
                ):
                    if allowed:
                        self.assertIs(factory(4, 1, 1), sentinel)
                        mock_load.assert_called_once()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "SM12x"):
                            factory(4, 1, 1)
                        mock_load.assert_not_called()

    def test_predicate_boundaries_and_registry(self):
        from sglang.kernels.ops import gemm as _gemm_ops  # noqa: F401
        from sglang.kernels.registry import registry
        from sglang.kernels.spec import KernelBackend, PlatformInfo

        # Accepted shapes (within 47 KB dynamic SMEM & per-N M cutoffs)
        self.assertTrue(use_sm120_fp8_block128_gemv(1, 16, 128, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_gemv(1, 12288, 2048, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_gemv(2, 10240, 2048, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_gemv(2, 8192, 4096, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_gemv(4, 4096, 4096, [128, 128]))
        # Exact k_split=1 47 KB dynamic SMEM boundary: 4 * 6016 * 2 = 48128 B
        self.assertTrue(use_sm120_fp8_block128_gemv(4, 2048, 6016, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_gemv(5, 2048, 4096, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_gemv(8, 1024, 2048, [128, 128]))
        # Exact k_split=4 47 KB dynamic SMEM boundary: sx=47104 + sred=256 = 47360 <= 48128
        self.assertTrue(use_sm120_fp8_block128_gemv(8, 1024, 2944, [128, 128]))

        # Rejected shapes (M/N/K/block_size/SMEM boundaries)
        self.assertFalse(use_sm120_fp8_block128_gemv(0, 2048, 2048, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(9, 1024, 2048, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(1, 15, 128, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(1, 2048, 0, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(1, 2048, 192, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(2, 10241, 2048, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(2, 12288, 2048, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(3, 4097, 2048, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(3, 8192, 4096, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(3, 10240, 2048, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(4, 8192, 4096, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(5, 2049, 2048, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(5, 4096, 4096, [128, 128]))
        # 47 KB dynamic SMEM overflow (49152 > 48128; avoids exceeding 48 KB total with 1 KB static)
        self.assertFalse(use_sm120_fp8_block128_gemv(4, 2048, 6144, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(6, 2048, 4096, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(8, 2048, 4096, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(4, 2048, 7168, [128, 128]))
        # Exact k_split=4 SMEM overflow: sx=49152 + sred=256 = 49408 > 48128
        self.assertFalse(use_sm120_fp8_block128_gemv(8, 1024, 3072, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_gemv(1, 2048, 2048, [32, 32]))
        self.assertFalse(use_sm120_fp8_block128_gemv(1, 2048, 2048, None))

        spec = registry.get_backend("gemm.sm120_fp8_block128_gemv", KernelBackend.JIT)
        self.assertIs(spec.load(), sm120_fp8_block128_gemv)
        sm120 = PlatformInfo(device_type="cuda", cuda_arch_major=12, cuda_arch_minor=0)
        sm121 = PlatformInfo(device_type="cuda", cuda_arch_major=12, cuda_arch_minor=1)
        sm90 = PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0)
        sm100 = PlatformInfo(device_type="cuda", cuda_arch_major=10, cuda_arch_minor=0)
        sm130 = PlatformInfo(device_type="cuda", cuda_arch_major=13, cuda_arch_minor=0)
        hip = PlatformInfo(device_type="hip")
        self.assertTrue(spec.is_available(sm120))
        self.assertTrue(spec.is_available(sm121))
        self.assertFalse(spec.is_available(sm90))
        self.assertFalse(spec.is_available(sm100))
        self.assertFalse(spec.is_available(sm130))
        self.assertFalse(spec.is_available(hip))


if __name__ == "__main__":
    unittest.main()
