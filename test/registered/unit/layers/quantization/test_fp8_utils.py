import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8 import (
    Fp8MoEMethod,
    _is_cuda,
    _is_gfx95_supported,
    _is_hip,
)
from sglang.srt.layers.quantization.fp8_utils import (
    Fp8GemmRunnerBackend,
    Mxfp8DenseGemmBackend,
    block_fp8_mxfp8_k_alignment,
    block_fp8_scale_to_mxfp8_e8m0,
    can_serve_block_fp8_as_mxfp8,
    inverse_transform_scale_ue8m0,
    quant_weight_ue8m0,
    resolve_block_fp8_mxfp8_backend,
    transform_scale_ue8m0,
)
from sglang.srt.runtime_context import get_platform, override_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=18, stage="base-b", runner_config="1-gpu-large")


class TestFlashinferBmmPrequantContract(unittest.TestCase):
    def test_e4m3_rows_bypass_quantization_and_restore_producer_dtype(self):
        for output_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(output_dtype=output_dtype):
                self._assert_prequantized_dtype(output_dtype)

    def _assert_prequantized_dtype(self, output_dtype):
        qinput = torch.empty((2, 4), dtype=torch.float8_e4m3fn, device="cpu")
        weight = torch.empty((4, 3), dtype=torch.float8_e4m3fn, device="cpu")
        input_scale = torch.tensor([0.02], device="cpu")
        weight_scale = torch.tensor([0.01], device="cpu")
        expected = torch.empty((2, 3), dtype=output_dtype, device="cpu")

        with (
            patch.object(fp8_utils, "static_quant_fp8") as quantize,
            patch.object(
                fp8_utils,
                "flashinfer_bmm_fp8",
                return_value=expected,
                create=True,
            ) as bmm,
        ):
            actual = fp8_utils.apply_fp8_linear_bmm_flashinfer(
                qinput,
                weight,
                weight_scale,
                input_scale,
                pre_quant_output_dtype=output_dtype,
            )

        quantize.assert_not_called()
        bmm.assert_called_once()
        got_input, got_weight, got_input_scale, got_weight_scale, got_dtype = (
            bmm.call_args.args
        )
        self.assertEqual(got_input.data_ptr(), qinput.data_ptr())
        self.assertEqual(tuple(got_input.shape), tuple(qinput.shape))
        self.assertIs(got_weight, weight)
        self.assertIs(got_input_scale, input_scale)
        self.assertIs(got_weight_scale, weight_scale)
        self.assertIs(got_dtype, output_dtype)
        self.assertEqual(actual.data_ptr(), expected.data_ptr())
        self.assertEqual(tuple(actual.shape), (2, 3))


class TestFlashinferBmmBiasEpilogueGate(unittest.TestCase):
    def test_bias_epilogue_starts_at_min_rows(self):
        """Biased calls below the threshold keep bmm_fp8 + add, which a tuned bmm_fp8
        makes faster there; both paths give the same output, so only this catches a
        gate that always or never takes the epilogue."""
        min_rows = fp8_utils._FP8_BIAS_EPILOGUE_MIN_ROWS
        for rows, uses_epilogue in ((min_rows - 1, False), (min_rows, True)):
            with self.subTest(rows=rows):
                self.assertIs(self._uses_epilogue(rows), uses_epilogue)

    def test_scaled_mm_opt_in_adds_small_batch_bias_after_matmul(self):
        matmul_output = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.bfloat16)
        bias = torch.tensor([1, -2, 3], dtype=torch.bfloat16)
        with (
            patch.object(fp8_utils, "flashinfer_bmm_fp8", create=True) as bmm,
            patch.object(torch, "_scaled_mm", return_value=matmul_output) as scaled_mm,
        ):
            actual = fp8_utils.apply_fp8_linear_bmm_flashinfer(
                input=torch.empty((2, 4), dtype=torch.float8_e4m3fn),
                weight=torch.empty((4, 3), dtype=torch.float8_e4m3fn),
                weight_scale=torch.tensor([0.01]),
                input_scale=torch.tensor([0.02]),
                bias=bias,
                pre_quant_output_dtype=torch.bfloat16,
                use_torch_scaled_mm=True,
            )

        bmm.assert_not_called()
        scaled_mm.assert_called_once()
        self.assertIsNone(scaled_mm.call_args.kwargs["bias"])
        torch.testing.assert_close(actual, matmul_output + bias, atol=0, rtol=0)

    def _uses_epilogue(self, rows):
        output = torch.zeros((rows, 3), dtype=torch.bfloat16)
        with (
            patch.object(
                fp8_utils, "flashinfer_bmm_fp8", return_value=output, create=True
            ) as bmm,
            patch.object(torch, "_scaled_mm", return_value=output) as scaled_mm,
        ):
            fp8_utils.apply_fp8_linear_bmm_flashinfer(
                input=torch.empty((rows, 4), dtype=torch.float8_e4m3fn),
                weight=torch.empty((4, 3), dtype=torch.float8_e4m3fn),
                weight_scale=torch.tensor([0.01]),
                input_scale=torch.tensor([0.02]),
                bias=torch.zeros(3, dtype=torch.bfloat16),
                pre_quant_output_dtype=torch.bfloat16,
            )
        self.assertNotEqual(bmm.called, scaled_mm.called)
        return scaled_mm.called


class TestMxfp8MoeScaleLayout(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not (
            (_is_cuda and get_platform().is_sm100) or (_is_hip and _is_gfx95_supported)
        ):
            raise unittest.SkipTest(
                "MXFP8 MoE quantization requires SM100 or ROCm gfx95"
            )

    def test_cutlass_serialized_scales_remain_expert_first(self):
        class CutlassBackend:
            def is_cutlass(self):
                return True

            def is_flashinfer_trtllm(self):
                return False

            def is_flashinfer_trtllm_routed(self):
                return False

            def is_flashinfer_prims_ts(self):
                return False

            def is_deep_gemm(self):
                return False

        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(
                torch.zeros((2, 64, 32), dtype=torch.float8_e4m3fn, device="cuda")
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((2, 32, 32), dtype=torch.float8_e4m3fn, device="cuda")
            ),
            w13_weight_scale_inv=torch.nn.Parameter(
                torch.zeros((2, 64, 1), dtype=torch.uint8, device="cuda"),
                requires_grad=False,
            ),
            w2_weight_scale_inv=torch.nn.Parameter(
                torch.zeros((2, 32, 1), dtype=torch.uint8, device="cuda"),
                requires_grad=False,
            ),
        )
        method = object.__new__(Fp8MoEMethod)

        with patch(
            "sglang.srt.layers.quantization.fp8.get_moe_runner_backend",
            return_value=CutlassBackend(),
        ):
            method._process_mxfp8_moe_weights(layer, quantize=False)

        self.assertEqual(tuple(layer.w13_weight_scale_inv.shape), (2, 64, 1))
        self.assertEqual(tuple(layer.w2_weight_scale_inv.shape), (2, 32, 1))


class TestInverseTransformScaleUe8m0(CustomTestCase):
    def test_round_trip(self):
        for _ in range(100):
            weight_bf16 = torch.randn(
                # DeepSeek V3 kv_b_proj
                (32768, 512),
                dtype=torch.bfloat16,
                device="cuda",
            )

            weight_block_size = [128, 128]

            qweight, sf_fp32_original = quant_weight_ue8m0(
                weight_bf16, weight_block_size=weight_block_size
            )
            mn = qweight.shape[-2]

            sf_packed_original = transform_scale_ue8m0(sf_fp32_original, mn=mn)
            sf_fp32_recreated = inverse_transform_scale_ue8m0(sf_packed_original, mn=mn)

            sf_packed_recreated = transform_scale_ue8m0(sf_fp32_recreated, mn=mn)

            assert torch.all(sf_packed_original == sf_packed_recreated), (
                f"{sf_packed_original=} {sf_packed_recreated}"
            )
            assert torch.all(sf_fp32_original == sf_fp32_recreated), (
                f"{sf_fp32_original=} {sf_fp32_recreated}"
            )


class TestBlockFp8AsMxfp8(CustomTestCase):
    def test_block_scale_to_e8m0_matches_reference(self):
        # Sibling classes leave torch's default device on cuda; stay on cpu.
        gen = torch.Generator().manual_seed(0)
        n, k, block_n = 100, 256, 32  # 4 scale rows, the last one partial
        exps = torch.randint(-20, 21, (4, k // 32), generator=gen, device="cpu")
        got = block_fp8_scale_to_mxfp8_e8m0(
            torch.exp2(exps.float()), (n, k), [block_n, 32]
        )
        ref = (exps + 127).to(torch.uint8).repeat_interleave(block_n, dim=0)[:n]
        self.assertTrue(torch.equal(got, ref))
        with self.assertRaises(ValueError):  # 128-wide K block is not MXFP8
            block_fp8_scale_to_mxfp8_e8m0(
                torch.ones(2, 8, device="cpu"), (64, 1024), [32, 128]
            )
        with self.assertRaises(ValueError):  # not a power of two
            block_fp8_scale_to_mxfp8_e8m0(
                torch.full((2, 8), 1.5, device="cpu"), (64, 256), [32, 32]
            )

    def test_serve_gate(self):
        platform = MagicMock()
        platform.is_blackwell = True
        cutedsl = next(b for b in Mxfp8DenseGemmBackend if b.is_flashinfer_cutedsl())
        with (
            patch.object(fp8_utils, "_is_cuda", True),
            patch.object(fp8_utils, "get_platform", return_value=platform),
            patch.object(fp8_utils, "is_flashinfer_available", return_value=True),
            patch.object(
                fp8_utils, "resolve_mxfp8_dense_gemm_backend", return_value=cutedsl
            ),
        ):
            for name, expected in (
                ("flashinfer_cutedsl", True),
                ("flashinfer_cutlass", True),
                ("flashinfer_trtllm", False),
                ("triton", False),
                ("auto", False),
            ):
                with (
                    self.subTest(backend=name),
                    patch.object(
                        fp8_utils, "FP8_GEMM_RUNNER_BACKEND", Fp8GemmRunnerBackend(name)
                    ),
                ):
                    self.assertEqual(
                        can_serve_block_fp8_as_mxfp8([32, 32], "ue8m0"), expected
                    )
                    self.assertEqual(
                        resolve_block_fp8_mxfp8_backend().is_unsupported(), not expected
                    )
            with patch.object(
                fp8_utils,
                "FP8_GEMM_RUNNER_BACKEND",
                Fp8GemmRunnerBackend.FLASHINFER_CUTEDSL,
            ):
                self.assertFalse(can_serve_block_fp8_as_mxfp8([128, 128], "ue8m0"))
                self.assertFalse(can_serve_block_fp8_as_mxfp8([32, 32], None))
                platform.is_blackwell = False
                self.assertFalse(can_serve_block_fp8_as_mxfp8([32, 32], "ue8m0"))

    @patch.object(fp8_utils, "_raw_flashinfer_mm_mxfp8", MagicMock(), create=True)
    def test_block_fp8_mxfp8_k_alignment_and_prepare_gate(self):
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

        with (
            patch.object(fp8_utils, "get_device_sm", return_value=120),
            patch.object(
                fp8_utils._raw_flashinfer_mm_mxfp8,
                "is_backend_supported",
                return_value=True,
            ),
        ):
            self.assertEqual(
                block_fp8_mxfp8_k_alignment(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS),
                128,
            )
            self.assertEqual(
                block_fp8_mxfp8_k_alignment(Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL),
                32,
            )
            self.assertEqual(
                block_fp8_mxfp8_k_alignment(Mxfp8DenseGemmBackend.GFX95_DOT_SCALED),
                32,
            )

        with (
            patch.object(fp8_utils, "get_device_sm", return_value=100),
            patch.object(
                fp8_utils._raw_flashinfer_mm_mxfp8,
                "is_backend_supported",
                return_value=False,
            ),
        ):
            self.assertEqual(
                block_fp8_mxfp8_k_alignment(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS),
                32,
            )

        for sm, b12x_supported, k, expected_ready in (
            (120, True, 288, False),
            (120, True, 576, False),
            (120, True, 256, True),
            (100, False, 288, True),
        ):
            with (
                self.subTest(sm=sm, k=k),
                patch.object(fp8_utils, "get_device_sm", return_value=sm),
                patch.object(
                    fp8_utils._raw_flashinfer_mm_mxfp8,
                    "is_backend_supported",
                    return_value=b12x_supported,
                ),
            ):
                method = SimpleNamespace(
                    weight_block_size=[32, 32],
                    mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
                    _process_mxfp8_linear_weight_scale=MagicMock(),
                )

                n = 64
                layer = SimpleNamespace(
                    weight=torch.empty((n, k), dtype=torch.float8_e4m3fn),
                    weight_scale_inv=torch.ones(
                        (n // 32, k // 32), dtype=torch.float32
                    ),
                )
                Fp8LinearMethod._prepare_block_fp8_as_mxfp8(method, layer)
                self.assertEqual(layer.block_fp8_mxfp8_ready, expected_ready)
                self.assertEqual(
                    method._process_mxfp8_linear_weight_scale.called, expected_ready
                )


class TestApplyFp8LinearScaleDispatch(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    @staticmethod
    def _make_inputs(dtype=torch.bfloat16):
        M, K, N = 8, 16, 32
        input = torch.randn(M, K, dtype=dtype)
        qinput = input.to(torch.float8_e4m3fn)
        weight = torch.randn(N, K).to(torch.float8_e4m3fn).t()
        input_scale = torch.tensor([0.05], dtype=torch.float32)
        weight_scale = torch.linspace(0.01, 0.03, N, dtype=torch.float32)
        return input, qinput, weight, input_scale, weight_scale

    def test_native_scalar_a_static_prequant_and_dynamic_scale_shapes(self):
        import sglang.srt.layers.quantization.fp8_utils as fp8_utils

        exec_config = SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(tc_compiler="none")
                )
            )
        )
        for capability in (
            "is_sm90",
            "is_sm100",
            "is_sm120",
        ):
            with self.subTest(capability=capability):
                input, qinput, weight, input_scale, weight_scale = self._make_inputs()
                seen_scales = []

                def fake_fp8_scaled_mm(
                    mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None
                ):
                    seen_scales.append(scales_a)
                    return torch.empty(
                        (mat_a.shape[0], mat_b.shape[1]),
                        dtype=out_dtype,
                        device=mat_a.device,
                    )

                capabilities = {
                    "is_sm90": False,
                    "is_sm100": False,
                    "is_sm120": False,
                }
                capabilities[capability] = True
                with (
                    patch.object(
                        fp8_utils,
                        "get_platform",
                        return_value=SimpleNamespace(**capabilities),
                    ),
                    patch.object(
                        fp8_utils, "fp8_scaled_mm", side_effect=fake_fp8_scaled_mm
                    ),
                    patch.object(fp8_utils, "get_exec", return_value=exec_config),
                ):
                    fp8_utils.apply_fp8_linear(
                        input,
                        weight,
                        weight_scale,
                        input_scale=input_scale,
                        cutlass_fp8_supported=True,
                    )
                    fp8_utils.apply_fp8_linear(
                        input,
                        weight,
                        weight_scale,
                        input_scale=input_scale,
                        cutlass_fp8_supported=True,
                        use_per_token_if_dynamic=True,
                        compressed_tensor_quant=True,
                    )
                    fp8_utils.apply_fp8_linear(
                        qinput,
                        weight,
                        weight_scale,
                        input_scale=input_scale,
                        cutlass_fp8_supported=True,
                        pre_quant_output_dtype=input.dtype,
                    )
                    fp8_utils.apply_fp8_linear(
                        input,
                        weight,
                        weight_scale,
                        input_scale=None,
                        cutlass_fp8_supported=True,
                        use_per_token_if_dynamic=True,
                        compressed_tensor_quant=True,
                    )

                self.assertEqual(seen_scales[0].numel(), 1)
                self.assertEqual(seen_scales[1].numel(), 1)
                self.assertIs(seen_scales[2], input_scale)
                self.assertEqual(tuple(seen_scales[3].shape), (input.shape[0], 1))

    def test_without_native_scalar_a_static_scale_is_repeated(self):
        import sglang.srt.layers.quantization.fp8_utils as fp8_utils

        input, qinput, weight, input_scale, weight_scale = self._make_inputs()
        seen_scales = []

        def fake_fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
            seen_scales.append(scales_a)
            return torch.empty(
                (mat_a.shape[0], mat_b.shape[1]), dtype=out_dtype, device=mat_a.device
            )

        with (
            patch.object(
                fp8_utils,
                "get_platform",
                return_value=SimpleNamespace(
                    is_sm90=False,
                    is_sm100=False,
                    is_sm120=False,
                ),
            ),
            patch.object(fp8_utils, "fp8_scaled_mm", side_effect=fake_fp8_scaled_mm),
        ):
            fp8_utils.apply_fp8_linear(
                input,
                weight,
                weight_scale,
                input_scale=input_scale,
                cutlass_fp8_supported=True,
            )
            fp8_utils.apply_fp8_linear(
                qinput,
                weight,
                weight_scale,
                input_scale=input_scale,
                cutlass_fp8_supported=True,
                pre_quant_output_dtype=input.dtype,
            )

        self.assertEqual(tuple(seen_scales[0].shape), (input.shape[0], 1))
        self.assertEqual(tuple(seen_scales[1].shape), (input.shape[0], 1))


class TestApplyFp8LinearPrequantOutputDtype(CustomTestCase):
    """apply_fp8_linear with a pre-quantized fp8 activation must emit the
    caller-supplied ``pre_quant_output_dtype`` (the model's activation dtype),
    not the fp8 input dtype. Regression test for FP16 models where hardcoding
    bf16 caused a query/key dtype mismatch in attention."""

    DTYPES = [torch.float16, torch.bfloat16]
    FP8_DTYPE = torch.float8_e4m3fn

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def _run(self, dtype):
        from sglang.srt.layers.quantization.fp8_utils import (
            apply_fp8_linear,
            cutlass_fp8_supported,
        )

        torch.manual_seed(0)
        M, K, N = 33, 512, 256
        cf = cutlass_fp8_supported()
        fp8_info = torch.finfo(self.FP8_DTYPE)

        normed = torch.randn(M, K, dtype=dtype)
        input_scale = torch.tensor([0.05], dtype=torch.float32)
        # Per-channel fp8 weight in column-major (K, N) layout.
        w = torch.randn(N, K, dtype=dtype) * 0.05
        w_scale = (w.abs().amax(dim=1) / fp8_info.max).float()
        weight = (
            (w.float() / w_scale[:, None])
            .clamp(fp8_info.min, fp8_info.max)
            .to(self.FP8_DTYPE)
            .t()
        )

        # Reference: non-pre-quantized input -> output dtype == input dtype.
        ref = apply_fp8_linear(
            input=normed,
            weight=weight,
            weight_scale=w_scale,
            input_scale=input_scale,
            cutlass_fp8_supported=cf,
        )
        self.assertEqual(ref.dtype, dtype)

        qinput = (
            (normed.float() * input_scale.reciprocal())
            .clamp(fp8_info.min, fp8_info.max)
            .to(self.FP8_DTYPE)
        )

        # Pre-quantized input with the dtype propagated -> output matches dtype.
        out = apply_fp8_linear(
            input=qinput,
            weight=weight,
            weight_scale=w_scale,
            input_scale=input_scale,
            cutlass_fp8_supported=cf,
            pre_quant_output_dtype=dtype,
        )
        self.assertEqual(out.dtype, dtype)
        self.assertTrue(torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2))

        # Without the dtype hint, the pre-quantized path falls back to bf16.
        out_default = apply_fp8_linear(
            input=qinput,
            weight=weight,
            weight_scale=w_scale,
            input_scale=input_scale,
            cutlass_fp8_supported=cf,
        )
        self.assertEqual(out_default.dtype, torch.bfloat16)

    def test_prequant_output_dtype(self):
        for dtype in self.DTYPES:
            with self.subTest(dtype=dtype):
                self._run(dtype)


class TestApplyFp8LinearBmmFlashinferBias(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not (
            torch.cuda.is_available()
            and fp8_utils.flashinfer_per_tensor_fp8_supported()
        ):
            raise unittest.SkipTest(
                "FlashInfer per-tensor FP8 GEMM needs SM90 or newer"
            )

    def test_bias_matches_separate_add(self):
        torch.manual_seed(0)
        m, k, n = fp8_utils._FP8_BIAS_EPILOGUE_MIN_ROWS, 1024, 3072
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                input = torch.randn(m, k, dtype=dtype, device="cuda")
                weight = (
                    torch.randn(n, k, device="cuda")
                    .mul_(32)
                    .to(torch.float8_e4m3fn)
                    .t()
                )
                weight_scale = torch.tensor(0.02, dtype=torch.float32, device="cuda")
                input_scale = torch.tensor(0.025, dtype=torch.float32, device="cuda")
                bias = torch.randn(n, dtype=dtype, device="cuda")

                args = dict(
                    input=input,
                    weight=weight,
                    weight_scale=weight_scale,
                    input_scale=input_scale,
                )
                out = fp8_utils.apply_fp8_linear_bmm_flashinfer(**args, bias=bias)
                ref = fp8_utils.apply_fp8_linear_bmm_flashinfer(**args)
                self.assertEqual(out.dtype, dtype)
                # The epilogue adds the bias before rounding and the reference after it,
                # so outputs of magnitude ~20 may differ by one rounding step.
                torch.testing.assert_close(
                    out.float(), ref.float() + bias.float(), rtol=1.6e-2, atol=0.5
                )

    def test_sm120_bmm_fp8_guards_and_parity(self):
        """Enforce tight layout and scalar fp32 scale guards on SM120, handle
        M=0, and stay bitwise identical to raw bmm_fp8."""
        torch.manual_seed(0)
        q = torch.randn(32, 64, device="cuda").to(torch.float8_e4m3fn)
        w = torch.randn(64, 64, device="cuda").to(torch.float8_e4m3fn).t()
        s = torch.tensor(0.02, dtype=torch.float32, device="cuda")

        with override_platform(is_sm90=True, is_sm120=False):
            out_sm90 = fp8_utils.flashinfer_bmm_fp8(q, w, s, s, torch.bfloat16)

        w_pad = torch.zeros((64, 80), device="cuda", dtype=torch.float8_e4m3fn)[
            :, :64
        ].t()
        with override_platform(is_sm120=True):
            empty = fp8_utils.flashinfer_bmm_fp8(q[:0], w, s, s, torch.bfloat16)
            self.assertEqual(
                (tuple(empty.shape), empty.dtype), ((0, 64), torch.bfloat16)
            )
            for q_arg, w_arg, s_arg in (
                (q, w_pad, s),
                (q, w.contiguous(), s),
                (q.t().contiguous().t(), w, s),
                (q, w, s.expand(2).contiguous()),
            ):
                with self.assertRaises(ValueError):
                    fp8_utils.flashinfer_bmm_fp8(q_arg, w_arg, s_arg, s, torch.bfloat16)
            out_sm120 = fp8_utils.flashinfer_bmm_fp8(q, w, s, s, torch.bfloat16)
        self.assertTrue(torch.equal(out_sm120, out_sm90))


class TestSailDeepGemmPrequantOutputDtype(CustomTestCase):
    """The SAIL channelwise branch runs DeepGEMM into a bf16 workspace and casts
    the result back to ``pre_quant_output_dtype``; without that cast every layer
    of an FP16 model came back as bf16. Pin both activation dtypes plus the bf16
    fallback, since the CUDA test above never enters this branch."""

    FP8_DTYPE = torch.float8_e4m3fn

    def _run(self, output_dtype):
        from sglang.srt.hardware_backend.sail.quantization import fp8 as sail_fp8

        M, K, N = 4, 128, 64
        qinput = torch.zeros(M, K, dtype=self.FP8_DTYPE, device="cpu")
        # apply_fp8_linear takes the weight as [K, N] and hands its transpose to
        # the NT GEMM.
        weight = torch.zeros(K, N, dtype=self.FP8_DTYPE, device="cpu")
        # A per-output-channel weight scale is what selects the SAIL branch.
        weight_scale = torch.ones(N, dtype=torch.float32, device="cpu")
        input_scale = torch.tensor([1.0], dtype=torch.float32, device="cpu")

        gemm_calls = []

        def fake_gemm_nt_f8f8bf16(a, a_scale, b, b_scale, out):
            torch.testing.assert_close(a_scale, input_scale.expand(M, 1))
            gemm_calls.append((a, b, out))
            out.fill_(1.0)

        with (
            patch.object(
                fp8_utils,
                "_sail_channelwise_fp8_linear",
                sail_fp8.try_channelwise_fp8_linear,
            ),
            patch.object(fp8_utils.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            patch.object(sail_fp8, "get_device_sm", return_value=90),
            patch.object(
                fp8_utils,
                "get_platform",
                lambda: SimpleNamespace(is_sm90=False, is_sm100=False, is_sm120=False),
            ),
            patch.object(fp8_utils, "gemm_nt_f8f8bf16", fake_gemm_nt_f8f8bf16),
            envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
        ):
            out = fp8_utils.apply_fp8_linear(
                input=qinput,
                weight=weight,
                weight_scale=weight_scale,
                input_scale=input_scale,
                cutlass_fp8_supported=True,
                pre_quant_output_dtype=output_dtype,
            )

        expected_dtype = output_dtype if output_dtype is not None else torch.bfloat16
        self.assertEqual(out.dtype, expected_dtype)
        self.assertEqual(tuple(out.shape), (M, N))

        self.assertEqual(len(gemm_calls), 1)
        gemm_a, gemm_b, gemm_out = gemm_calls[0]
        self.assertEqual(tuple(gemm_a.shape), (M, K))
        self.assertEqual(tuple(gemm_b.shape), (N, K))
        # DeepGEMM always accumulates into bf16; only the return is cast.
        self.assertEqual(gemm_out.dtype, torch.bfloat16)

    def test_prequant_output_dtype(self):
        for dtype in (torch.bfloat16, torch.float16, None):
            with self.subTest(dtype=dtype):
                self._run(dtype)


class TestBlockQuantDequant(CustomTestCase):
    def _ref(self, x_q, x_s, block_size, dtype):
        block_n, block_k = block_size[0], block_size[1]
        *_, n, k = x_q.shape
        x_scale_repeat = x_s.repeat_interleave(block_n, dim=-2).repeat_interleave(
            block_k, dim=-1
        )
        x_scale_repeat = x_scale_repeat[..., :n, :k]
        return (x_q.to(torch.float32) * x_scale_repeat).to(dtype)

    def _devices(self):
        return ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",)

    def test_block_quant_dequant_2d(self):
        for device in self._devices():
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                with self.subTest(device=device, dtype=dtype):
                    x_q = torch.randn(128, 256, device=device).to(torch.float8_e4m3fn)
                    x_s = torch.rand(1, 2, dtype=torch.float32, device=device) + 0.5
                    actual = fp8_utils.block_quant_dequant(x_q, x_s, [128, 128], dtype)
                    expected = self._ref(x_q, x_s, [128, 128], dtype)
                    self.assertEqual(actual.dtype, dtype)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_block_quant_dequant_3d_non_aligned(self):
        for device in self._devices():
            for dtype in (torch.bfloat16, torch.float32):
                with self.subTest(device=device, dtype=dtype):
                    x_q = torch.randint(
                        -8, 8, (2, 130, 260), dtype=torch.int8, device=device
                    )
                    x_s = torch.rand(2, 2, 3, dtype=torch.float32, device=device) + 0.5
                    actual = fp8_utils.block_quant_dequant(x_q, x_s, [128, 128], dtype)
                    expected = self._ref(x_q, x_s, [128, 128], dtype)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertEqual(tuple(actual.shape), (2, 130, 260))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_block_quant_dequant_block_sizes_and_scale_dtypes(self):
        for device in self._devices():
            for block_size, shape in (
                ([32, 32], (96, 160)),
                ([64, 128], (130, 260)),
            ):
                bn, bk = block_size
                s_shape = ((shape[0] + bn - 1) // bn, (shape[1] + bk - 1) // bk)
                for scale_dtype in (torch.float16, torch.bfloat16, torch.float32):
                    with self.subTest(
                        device=device, block_size=block_size, scale_dtype=scale_dtype
                    ):
                        x_q = torch.randn(shape, device=device).to(torch.float8_e4m3fn)
                        x_s = (
                            torch.rand(s_shape, dtype=torch.float32, device=device)
                            + 0.25
                        ).to(scale_dtype)
                        actual = fp8_utils.block_quant_dequant(
                            x_q, x_s, block_size, torch.bfloat16
                        )
                        expected = self._ref(x_q, x_s, block_size, torch.bfloat16)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_block_quant_dequant_transposed_and_offset_slice(self):
        for device in self._devices():
            with self.subTest(device=device):
                base_q = torch.randint(
                    -16, 16, (200, 320), dtype=torch.int8, device=device
                )
                base_s = torch.rand((4, 5), dtype=torch.float32, device=device) + 0.5
                q_slice = base_q[17 : 17 + 130, 19 : 19 + 260]
                s_slice = base_s[1:3, 1:4]
                for x_q, x_s, bs in (
                    (q_slice, s_slice, [128, 128]),
                    (q_slice.t(), s_slice.t(), [128, 128]),
                ):
                    actual = fp8_utils.block_quant_dequant(x_q, x_s, bs, torch.bfloat16)
                    expected = self._ref(x_q, x_s, bs, torch.bfloat16)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_block_quant_dequant_large_1d_grid_and_fallbacks(self):
        for device in self._devices():
            with self.subTest(device=device, case="requires_grad"):
                x_q = torch.randn(64, 64, device=device).to(torch.float8_e4m3fn)
                x_s = (
                    torch.rand(1, 1, dtype=torch.float32, device=device) + 0.5
                ).requires_grad_(True)
                actual = fp8_utils.block_quant_dequant(
                    x_q, x_s, [64, 64], torch.float32
                )
                self.assertTrue(actual.requires_grad)
                expected = self._ref(x_q, x_s, [64, 64], torch.float32)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        if torch.cuda.is_available():
            # Narrow K/N (<16) falls back cleanly to eager (avoiding wasted tile lanes)
            # while matching the reference bitwise.
            q_narrow = torch.randint(-8, 8, (1024, 1), dtype=torch.int8, device="cuda")
            s_narrow = torch.rand(8, 1, dtype=torch.float32, device="cuda")
            for q_t, s_t, bs in (
                (q_narrow, s_narrow, [128, 1]),
                (q_narrow.t(), s_narrow.t(), [1, 128]),
            ):
                self.assertFalse(
                    fp8_utils._can_use_triton_block_quant_dequant(
                        q_t, s_t, bs[0], bs[1], torch.bfloat16
                    )
                )
                actual = fp8_utils.block_quant_dequant(q_t, s_t, bs, torch.bfloat16)
                expected = self._ref(q_t, s_t, bs, torch.bfloat16)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            # >65535 tiles along N (and transposed along K): 1D grid hits Triton safely
            # without exceeding CUDA's 65535 grid.y/grid.z limits.
            n_large = 65535 * 64 + 1
            x_q = torch.randint(-8, 8, (n_large, 16), dtype=torch.int8, device="cuda")
            x_s = torch.rand(
                (n_large + 127) // 128, 1, dtype=torch.float32, device="cuda"
            )
            for q_t, s_t, bs in (
                (x_q, x_s, [128, 16]),
                (x_q.t(), x_s.t(), [16, 128]),
            ):
                self.assertEqual(
                    fp8_utils._can_use_triton_block_quant_dequant(
                        q_t, s_t, bs[0], bs[1], torch.bfloat16
                    ),
                    torch.version.hip is None,
                )
                actual = fp8_utils.block_quant_dequant(q_t, s_t, bs, torch.bfloat16)
                expected = self._ref(q_t, s_t, bs, torch.bfloat16)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            # Architecture/HIP guards: SM80 rejects FP8 E4M3FN; HIP rejects all Triton dispatch.
            q_fp8 = torch.randn(64, 64, device="cuda").to(torch.float8_e4m3fn)
            s_fp8 = torch.ones(1, 1, dtype=torch.float32, device="cuda")
            with patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)):
                self.assertFalse(
                    fp8_utils._can_use_triton_block_quant_dequant(
                        q_fp8, s_fp8, 64, 64, torch.bfloat16
                    )
                )
            with patch.object(torch.version, "hip", "6.2"):
                self.assertFalse(
                    fp8_utils._can_use_triton_block_quant_dequant(
                        q_fp8, s_fp8, 64, 64, torch.bfloat16
                    )
                )

    def test_block_quant_dequant_empty(self):
        for device in self._devices():
            for q_shape, s_shape in (
                ((0, 128), (0, 1)),
                ((128, 0), (1, 0)),
                ((0, 128, 256), (0, 1, 2)),
            ):
                with self.subTest(device=device, q_shape=q_shape):
                    x_q = torch.empty(q_shape, dtype=torch.float8_e4m3fn, device=device)
                    x_s = torch.empty(s_shape, dtype=torch.float32, device=device)
                    actual = fp8_utils.block_quant_dequant(
                        x_q, x_s, [128, 128], torch.bfloat16
                    )
                    self.assertEqual(tuple(actual.shape), q_shape)
                    self.assertEqual(actual.device, x_q.device)


if __name__ == "__main__":
    unittest.main()
