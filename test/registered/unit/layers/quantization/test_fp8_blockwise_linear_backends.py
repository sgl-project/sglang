"""Numerics for the FP8 dense-linear GEMM backends (--fp8-gemm-backend).

Real layer path vs a dequantized-reference matmul, in four formats: FP8
blockwise, MXFP8, 32-wide-K ue8m0 block FP8 served as MXFP8, and per-tensor
FP8 (auto dispatch). Backend sets adapt to the device SM, so one file covers
SM90 / SM100 / SM120.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from flashinfer import block_scale_interleave

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.quantization import fp8, fp8_utils, mxfp8_input
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.fp8_utils import Fp8GemmRunnerBackend
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp8Config
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    deepgemm_mxfp8_linear_input,
    deepgemm_pair_takes_flashinfer,
    zero_deepgemm_mxfp8_scale_rows,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import (
    assert_output_close,
    init_single_process_dist,
    load_linear_weights,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=107, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=14, stage="base-b", runner_config="1-gpu-small")
register_cuda_ci(est_time=108, stage="base-b", runner_config="1-gpu-large")

FP8_MAX = 448.0

# (M, N, K), N and K multiples of the (128, 128) weight block.
FP8_BLOCK_SHAPES = [
    (64, 512, 512),
    (5, 384, 896),  # K % 256 != 0: flashinfer_trtllm runs CUTLASS
    (128, 1024, 1024),
    (1025, 1024, 1024),  # m * n > 2^20 and M % 4 != 0: padded CUTLASS
    (6, 256, 1024),  # M <= 32: CUTLASS small-batch kernel, M not padded
    (33, 256, 1024),  # smallest M that CUTLASS pads (to 36)
]

# (M, N, K); K must be a multiple of 256 (flashinfer trtllm mxfp8 requirement).
MXFP8_SHAPES = [
    (64, 512, 512),
    (5, 384, 768),
]

# (M, N, K); N % 64 == 0 and K % 128 == 0 for the FlashInfer MXFP8 scale swizzle.
BLOCK32_SHAPES = [
    (64, 512, 512),
    (5, 384, 768),
]

# (M, N, K); per-tensor has no block-alignment constraints.
PER_TENSOR_SHAPES = [
    (64, 512, 512),
    (5, 384, 896),
]


def _fp8_block_backends():
    sm = get_device_sm()
    if 100 <= sm < 110:
        return ["triton", "deep_gemm", "flashinfer_trtllm", "flashinfer_cutlass"]
    if sm >= 120:
        # cutlass is the SM120-only explicit backend; the trtllm / deepgemm
        # kernels do not support consumer Blackwell.
        return ["triton", "cutlass"]
    if sm == 90:
        # flashinfer_deepgemm (swapAB) is SM90-only.
        return ["triton", "deep_gemm", "flashinfer_deepgemm"]
    return []


def _mxfp8_backends():
    # MXFP8 linear is validated on SM100/103 only.
    if get_device_sm() in (100, 103):
        return [
            "auto",
            "flashinfer_trtllm",
            "flashinfer_cutlass",
            "flashinfer_cutedsl",
        ]
    return []


def _quantize_fp8_blockwise(w: torch.Tensor, block: int = 128):
    """Per (block, block) tile fp8 quantization; returns checkpoint-format
    (w_fp8 [N, K], scale_inv fp32 [N/block, K/block]) and the dequant reference."""
    n, k = w.shape
    tiles = w.float().reshape(n // block, block, k // block, block)
    amax = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = amax / FP8_MAX
    w_fp8 = (tiles / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    w_dequant = (w_fp8.float() * scale[:, None, :, None]).reshape(n, k)
    return w_fp8.reshape(n, k), scale, w_dequant


def _block32_backends():
    # The block-fp8-as-MXFP8 route takes the FlashInfer CUTLASS / CuTe-DSL MXFP8
    # kernels only, on SM100/103.
    if get_device_sm() in (100, 103):
        return ["flashinfer_cutlass", "flashinfer_cutedsl"]
    return []


def _quantize_fp8_block32_ue8m0(w: torch.Tensor, block: int = 32):
    """Per (block, block) tile fp8 quantization with power-of-two scales; returns
    checkpoint-format (w_fp8 [N, K], scale e8m0 [N/block, K/block]) and the
    dequant reference."""
    n, k = w.shape
    tiles = w.float().reshape(n // block, block, k // block, block)
    amax = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    w_fp8 = (tiles / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    w_dequant = (w_fp8.float() * scale[:, None, :, None]).reshape(n, k)
    return w_fp8.reshape(n, k), scale.to(torch.float8_e8m0fnu), w_dequant


def _quantize_mxfp8(w: torch.Tensor, block: int = 32):
    """Per (1, block) group e8m0 quantization; returns checkpoint-format
    (w_fp8 [N, K], scale uint8 [N, K/block]) and the dequant reference."""
    n, k = w.shape
    groups = w.float().reshape(n, k // block, block)
    amax = groups.abs().amax(dim=-1).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / FP8_MAX)).clamp(min=-127, max=127)
    scale = torch.pow(2.0, exp)
    w_fp8 = (groups / scale[..., None]).to(torch.float8_e4m3fn)
    w_dequant = (w_fp8.float() * scale[..., None]).reshape(n, k)
    scale_e8m0 = (exp + 127).to(torch.uint8)
    return w_fp8.reshape(n, k), scale_e8m0, w_dequant


def _clear_flashinfer_groupwise_backend():
    # The getter is only defined on Blackwell with FlashInfer installed.
    getter = getattr(fp8_utils, "_get_flashinfer_groupwise_backend", None)
    if getter is not None:
        getter.cache_clear()


def _make_linear(quant_config, n: int, k: int):
    return make_tp1_column_parallel_linear(
        quant_config, n, k, skip_block_quant_check=True
    )


class _LinearBackendCheck(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    def _check_backend(self, backend: str, allowed, shapes, build_layer):
        if backend not in allowed:
            self.skipTest(f"{backend} not in SM{get_device_sm()} backend set")
        # The FlashInfer groupwise backend (trtllm / cutlass) is resolved once
        # and cached, so without this an earlier test's backend leaks into
        # this one (e.g. test_flashinfer_trtllm would run CUTLASS).
        _clear_flashinfer_groupwise_backend()
        self.addCleanup(_clear_flashinfer_groupwise_backend)
        torch.manual_seed(7)
        for m, n, k in shapes:
            with self.subTest(backend=backend, shape=(m, n, k)):
                with mock.patch.object(
                    fp8_utils,
                    "FP8_GEMM_RUNNER_BACKEND",
                    Fp8GemmRunnerBackend(backend),
                ):
                    layer, w_dequant = build_layer(n, k)
                    layer.quant_method.process_weights_after_loading(layer)

                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) / 10
                    out, _ = layer(x)

                    ref = x.float() @ w_dequant.T
                    # atol covers single-element UE8M0 scale-rounding outliers
                    # (deep_gemm); a wrong kernel/layout fails by orders more.
                    assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)


@unittest.skipIf(get_device_sm() < 90, "FP8 GEMM backends require SM90+")
class TestFp8BlockwiseLinearBackends(_LinearBackendCheck):
    @staticmethod
    def _build_layer(n: int, k: int):
        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        layer = _make_linear(quant_config, n, k)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / 10
        w_fp8, scale_inv, w_dequant = _quantize_fp8_blockwise(w)
        load_linear_weights(layer, weight=w_fp8, weight_scale_inv=scale_inv)
        return layer, w_dequant

    def _run(self, backend: str):
        self._check_backend(
            backend, _fp8_block_backends(), FP8_BLOCK_SHAPES, self._build_layer
        )

    def test_triton(self):
        self._run("triton")

    def test_deep_gemm(self):
        self._run("deep_gemm")

    @unittest.skipUnless(
        get_device_sm() in (100, 103), "Packed block-FP8 scales on SM100"
    )
    def test_deep_gemm_prequantized(self):
        """Packed activations must skip requantization and preserve the GEMM result."""
        torch.manual_seed(9)
        with mock.patch.object(
            fp8_utils, "FP8_GEMM_RUNNER_BACKEND", Fp8GemmRunnerBackend.DEEP_GEMM
        ):
            for m, n, k in FP8_BLOCK_SHAPES:
                with self.subTest(shape=(m, n, k)):
                    layer, _ = self._build_layer(n, k)
                    layer.quant_method.process_weights_after_loading(layer)
                    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                    q, s = fp8_utils.sglang_per_token_group_quant_fp8(
                        x,
                        128,
                        column_major_scales=True,
                        scale_tma_aligned=True,
                        scale_ue8m0=True,
                    )
                    expected, _ = layer(x)
                    actual, _ = layer((q, s))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    linear = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
                    for bad_scale in (s.new_empty(s.shape), s[:, :-1], s.cpu()):
                        with self.assertRaisesRegex(ValueError, "packed UE8M0"):
                            linear(
                                q,
                                layer.weight,
                                [128, 128],
                                layer.weight_scale_inv,
                                bad_scale,
                            )
                    # This shape normally takes Triton, which cannot read packed A scales.
                    with self.assertRaisesRegex(ValueError, "packed UE8M0"):
                        linear(
                            q, layer.weight[:65], [128, 128], layer.weight_scale_inv, s
                        )

    @unittest.skipUnless(
        get_device_sm() == 90, "SM90 UE8M0 activation-scale regression"
    )
    def test_deep_gemm_ue8m0_activation_scales(self):
        torch.manual_seed(7)
        x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
        weight = torch.eye(128, device="cuda").to(torch.float8_e4m3fn)
        weight_scale = torch.ones(1, 1, device="cuda")
        q, scale = fp8_utils.sglang_per_token_group_quant_fp8(x, 128, scale_ue8m0=True)
        ref = (q.float() * scale).to(torch.bfloat16)
        # The H20 default is pinned by test_auto_takes_swapab_on_h20_only; this
        # test is about ue8m0 activation scales, which stay on DeepGEMM there.
        for backend in (Fp8GemmRunnerBackend.AUTO, Fp8GemmRunnerBackend.DEEP_GEMM):
            with (
                mock.patch.object(fp8_utils, "FP8_GEMM_RUNNER_BACKEND", backend),
                mock.patch.object(fp8_utils, "_is_h20", return_value=False),
            ):
                self.assertIs(
                    fp8_utils.dispatch_w8a8_block_fp8_linear([128, 128]),
                    fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback,
                )
                linear = fp8_utils.dispatch_w8a8_block_fp8_linear(
                    [128, 128], act_scale_ue8m0=True
                )
                for n in (128, 96):
                    with self.subTest(backend=backend, n=n):
                        out = linear(x, weight[:n], [128, 128], weight_scale)
                        torch.testing.assert_close(out, ref[:, :n], rtol=0, atol=0)

    def test_flashinfer_trtllm(self):
        self._run("flashinfer_trtllm")

    def test_flashinfer_cutlass(self):
        self._run("flashinfer_cutlass")

    def test_flashinfer_deepgemm(self):
        self._run("flashinfer_deepgemm")

    def test_cutlass(self):
        self._run("cutlass")

    @unittest.skipUnless(
        get_device_sm() == 90 and fp8_utils._HAS_FLASHINFER_SM90_SWAPAB,
        "the swapAB half of flashinfer's SM90 block-FP8 GEMM is SM90-only",
    )
    def test_auto_takes_swapab_on_h20_only(self):
        """`auto` takes the swapAB hybrid on H20 and plain DeepGEMM elsewhere."""

        def _auto():
            with mock.patch.object(
                fp8_utils,
                "get_fp8_gemm_runner_backend",
                return_value=Fp8GemmRunnerBackend.AUTO,
            ):
                return fp8_utils.dispatch_w8a8_block_fp8_linear(
                    weight_block_size=[128, 128]
                )

        with mock.patch.object(fp8_utils, "_is_h20", return_value=True):
            self.assertIs(
                _auto(),
                fp8_utils.flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback,
            )
        with mock.patch.object(fp8_utils, "_is_h20", return_value=False):
            self.assertIs(
                _auto(), fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
            )

    @unittest.skipUnless(
        get_device_sm() == 90 and fp8_utils._HAS_FLASHINFER_SM90_SWAPAB,
        "the swapAB half of flashinfer's SM90 block-FP8 GEMM is SM90-only",
    )
    def test_h20_opt_out_keeps_deep_gemm(self):
        """A feature that needs one kernel for every M keeps DeepGEMM on H20."""
        with (
            mock.patch.object(fp8_utils, "_is_h20", return_value=True),
            mock.patch.object(fp8_utils, "_h20_swapab_opt_out", return_value=True),
            mock.patch.object(
                fp8_utils,
                "get_fp8_gemm_runner_backend",
                return_value=Fp8GemmRunnerBackend.AUTO,
            ),
        ):
            fn = fp8_utils.dispatch_w8a8_block_fp8_linear(weight_block_size=[128, 128])
        self.assertIs(fn, fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback)

    @unittest.skipUnless(
        get_device_sm() == 90 and fp8_utils._HAS_FLASHINFER_SM90_SWAPAB,
        "the swapAB half of flashinfer's SM90 block-FP8 GEMM is SM90-only",
    )
    def test_explicit_deep_gemm_wins_over_h20(self):
        """An explicit backend flag is not overridden by the H20 default."""
        with mock.patch.object(
            fp8_utils,
            "get_fp8_gemm_runner_backend",
            return_value=Fp8GemmRunnerBackend.DEEP_GEMM,
        ):
            with mock.patch.object(fp8_utils, "_is_h20", return_value=True):
                fn = fp8_utils.dispatch_w8a8_block_fp8_linear(
                    weight_block_size=[128, 128]
                )
        self.assertIs(fn, fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback)


@unittest.skipIf(get_device_sm() < 100, "FlashInfer groupwise FP8 needs Blackwell")
class TestFp8BlockwisePrequantizedInput(CustomTestCase):
    """A layer handed ``(fp8 q, scales)`` gives what it gives for the bf16 rows
    it would have quantized itself into that same pair, bit for bit."""

    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    def _check(self, backend: str):
        sm = get_device_sm()
        # FlashInfer's CUTLASS groupwise kernel also serves SM120, where it is
        # what auto dispatch picks; TRTLLM is SM100/103 only.
        allowed = ["flashinfer_cutlass"]
        if 100 <= sm < 110:
            allowed.append("flashinfer_trtllm")
        if backend not in allowed:
            self.skipTest(f"{backend} not supported on SM{sm}")
        _clear_flashinfer_groupwise_backend()
        self.addCleanup(_clear_flashinfer_groupwise_backend)
        torch.manual_seed(7)
        for m, n, k in FP8_BLOCK_SHAPES:
            with (
                self.subTest(backend=backend, shape=(m, n, k)),
                mock.patch.object(
                    fp8_utils,
                    "FP8_GEMM_RUNNER_BACKEND",
                    Fp8GemmRunnerBackend(backend),
                ),
            ):
                layer, _ = TestFp8BlockwiseLinearBackends._build_layer(n, k)
                layer.quant_method.process_weights_after_loading(layer)
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) / 10
                expected, _ = layer(x)
                q, scales = sglang_per_token_group_quant_fp8(x, 128)
                for layout, s in (
                    ("row-major", scales),
                    ("column-major", scales.t().contiguous().t()),
                ):
                    with self.subTest(scales=layout):
                        out, _ = layer((q, s))
                        self.assertEqual(out.dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(out, expected))

    def test_flashinfer_trtllm(self):
        self._check("flashinfer_trtllm")

    def test_flashinfer_cutlass(self):
        self._check("flashinfer_cutlass")


@unittest.skipIf(get_device_sm() < 90, "FP8 GEMM backends require SM90+")
class TestMxfp8LinearBackends(_LinearBackendCheck):
    @staticmethod
    def _build_layer(n: int, k: int):
        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            use_mxfp8=True,
        )
        layer = _make_linear(quant_config, n, k)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / 10
        w_fp8, scale_e8m0, w_dequant = _quantize_mxfp8(w)
        load_linear_weights(layer, weight=w_fp8, weight_scale_inv=scale_e8m0)
        return layer, w_dequant

    def _run(self, backend: str):
        self._check_backend(backend, _mxfp8_backends(), MXFP8_SHAPES, self._build_layer)

    def test_flashinfer_trtllm(self):
        self._run("flashinfer_trtllm")

    def test_flashinfer_cutlass(self):
        self._run("flashinfer_cutlass")

    def test_flashinfer_cutedsl(self):
        self._run("flashinfer_cutedsl")

    def test_auto(self):
        if "auto" not in _mxfp8_backends():
            self.skipTest(f"auto not in SM{get_device_sm()} MXFP8 backend set")
        with mock.patch.object(
            fp8_utils,
            "FP8_GEMM_RUNNER_BACKEND",
            Fp8GemmRunnerBackend.AUTO,
        ):
            self.assertEqual(
                fp8_utils.resolve_mxfp8_dense_gemm_backend(),
                fp8_utils.Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
            )
        self._run("auto")

    @unittest.skipUnless(get_device_sm() >= 100, "Requires Blackwell FlashInfer")
    def test_auto_falls_back_when_cutedsl_is_unsupported(self):
        with (
            mock.patch.object(
                fp8_utils,
                "FP8_GEMM_RUNNER_BACKEND",
                Fp8GemmRunnerBackend.AUTO,
            ),
            mock.patch.object(fp8_utils, "get_device_sm", return_value=107),
            mock.patch.object(
                fp8_utils._raw_flashinfer_mm_mxfp8,
                "is_backend_supported",
                return_value=False,
            ) as is_backend_supported,
        ):
            self.assertEqual(
                fp8_utils.resolve_mxfp8_dense_gemm_backend(),
                fp8_utils.Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
            )
            is_backend_supported.assert_called_once_with("cute-dsl", 107)


def _build_block32_layer(n: int, k: int, keep_plain_weight_layout: bool = False):
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[32, 32],
        scale_fmt="ue8m0",
    )
    layer = _make_linear(quant_config, n, k)
    if keep_plain_weight_layout:
        layer.keep_plain_weight_layout = True
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / 10
    w_fp8, scale_e8m0, w_dequant = _quantize_fp8_block32_ue8m0(w)
    load_linear_weights(layer, weight=w_fp8, weight_scale_inv=scale_e8m0)
    return layer, w_dequant


class TestBlockFp8AsMxfp8Linear(_LinearBackendCheck):
    """A 32-wide-K ue8m0 block-fp8 weight served through the MXFP8 GEMMs."""

    _build_layer = staticmethod(_build_block32_layer)

    def _run(self, backend: str):
        self._check_backend(
            backend, _block32_backends(), BLOCK32_SHAPES, self._build_layer
        )

    def test_flashinfer_cutlass(self):
        self._run("flashinfer_cutlass")

    def test_flashinfer_cutedsl(self):
        self._run("flashinfer_cutedsl")

    def test_mxfp8_view_and_swizzled_input(self):
        if "flashinfer_cutedsl" not in _block32_backends():
            self.skipTest(f"cutedsl not in SM{get_device_sm()} backend set")
        from sglang.kernels.ops.gemm.dsv4_wo_a import _quantize_partial, _wo_a_reduce

        torch.manual_seed(7)
        with mock.patch.object(
            fp8_utils,
            "FP8_GEMM_RUNNER_BACKEND",
            Fp8GemmRunnerBackend.FLASHINFER_CUTEDSL,
        ):
            n, k = 512, 2048
            layer, _ = self._build_layer(n, k)
            layer.quant_method.process_weights_after_loading(layer)
            self.assertTrue(layer.quant_method.block_fp8_as_mxfp8)
            self.assertTrue(layer.block_fp8_mxfp8_ready)
            # Block scales stay in place for the Triton fallback and raw readers.
            self.assertEqual(tuple(layer.weight_scale_inv.shape), (n // 32, k // 32))
            self.assertIsNotNone(layer.weight_scale_inv_swizzled)

            # A prequantized 128x4-swizzled MXFP8 activation must give the same
            # output as the bf16 input the layer quantizes itself.
            rows = 6
            partial = torch.randn(8, rows, 2, k // 2, device="cuda")
            bf16 = torch.empty(rows, k, dtype=torch.bfloat16, device="cuda")
            _wo_a_reduce[(rows * 8,)](partial, bf16, rows * k, num_warps=4)
            q, s = _quantize_partial(partial)
            swizzled = layer.quant_method.apply(layer, Mxfp8SwizzledInput(q, s))
            plain = layer.quant_method.apply(layer, bf16)
            torch.testing.assert_close(swizzled, plain, rtol=0, atol=0)

            # A layer that keeps the plain weight layout has no MXFP8 view.
            plain_layer, _ = self._build_layer(n, k, keep_plain_weight_layout=True)
            plain_layer.quant_method.process_weights_after_loading(plain_layer)
            self.assertFalse(plain_layer.block_fp8_mxfp8_ready)
            with self.assertRaises(ValueError):
                plain_layer.quant_method.apply(plain_layer, Mxfp8SwizzledInput(q, s))

    @unittest.skipUnless(get_device_sm() >= 120, "Requires SM12x b12x MXFP8")
    def test_sm12x_b12x_k_alignment_keeps_unaligned_k_on_triton(self):
        raw_mm = getattr(fp8_utils, "_raw_flashinfer_mm_mxfp8", None)
        if raw_mm is None or not raw_mm.is_backend_supported("b12x", get_device_sm()):
            self.skipTest(f"FlashInfer b12x not supported on SM{get_device_sm()}")

        torch.manual_seed(11)
        with mock.patch.object(
            fp8_utils,
            "FP8_GEMM_RUNNER_BACKEND",
            Fp8GemmRunnerBackend.FLASHINFER_CUTLASS,
        ):
            for k, expected_ready in ((288, False), (576, False), (256, True)):
                with self.subTest(k=k):
                    n = 256
                    layer, w_dequant = self._build_layer(n, k)
                    layer.quant_method.process_weights_after_loading(layer)
                    self.assertTrue(layer.quant_method.block_fp8_as_mxfp8)
                    self.assertEqual(layer.block_fp8_mxfp8_ready, expected_ready)
                    self.assertEqual(
                        hasattr(layer, "weight_scale_inv_swizzled"), expected_ready
                    )
                    x = torch.randn((8, k), device="cuda", dtype=torch.bfloat16) / 10
                    out = layer.quant_method.apply(layer, x)
                    ref = x.float() @ w_dequant.t()
                    assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)

    def test_deepgemm_producer_flashinfer_layout(self):
        if "flashinfer_cutedsl" not in _block32_backends():
            self.skipTest(f"cutedsl not in SM{get_device_sm()} backend set")

        def as_flashinfer_4d(scale):
            # DeepGEMM-packed [rows, K / 128] int32 -> [ceil(rows / 128), K / 128, 32, 4]
            rows, k_tiles = scale.shape
            padded = -(-rows // 128) * 128
            scale = torch.nn.functional.pad(
                scale.contiguous(), (0, 0, 0, padded - rows)
            ).contiguous()
            return (
                scale.view(padded // 128, 4, 32, k_tiles)
                .permute(0, 3, 2, 1)
                .contiguous()
            )

        self.assertTrue(deepgemm_pair_takes_flashinfer())
        with mock.patch.object(
            mxfp8_input, "batch_invariant_or_deterministic", return_value=True
        ):
            self.assertFalse(deepgemm_pair_takes_flashinfer())

        torch.manual_seed(7)
        with mock.patch.object(
            fp8_utils,
            "FP8_GEMM_RUNNER_BACKEND",
            Fp8GemmRunnerBackend.FLASHINFER_CUTEDSL,
        ):
            n, k = 512, 2048
            layer, w_dequant = self._build_layer(n, k)
            layer.deepgemm_mxfp8_input = True
            layer.quant_method.process_weights_after_loading(layer)
            if not layer.deepgemm_mxfp8_input:
                self.skipTest("DeepGEMM-packed MXFP8 input is not available")

            for rows in (200, 256):
                with self.subTest(rows=rows):
                    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) / 10
                    q, s = sglang_per_token_group_quant_fp8(
                        x,
                        32,
                        column_major_scales=True,
                        scale_tma_aligned=True,
                        scale_ue8m0=True,
                    )
                    s4 = as_flashinfer_4d(s)
                    swizzled = deepgemm_mxfp8_linear_input(q, s4)
                    self.assertIsInstance(swizzled, Mxfp8SwizzledInput)
                    expected = block_scale_interleave(
                        s.contiguous().view(torch.uint8).view(rows, k // 32)
                    )
                    self.assertTrue(
                        torch.equal(swizzled.scales.flatten(), expected.flatten())
                    )

                    outs = {}
                    for name, inp in (("fi", swizzled), ("dg", (q, s))):
                        with mock.patch.object(
                            fp8,
                            "deepgemm_w8a8_mxfp8_linear_with_fallback",
                            wraps=fp8.deepgemm_w8a8_mxfp8_linear_with_fallback,
                        ) as dg:
                            outs[name] = layer.quant_method.apply(layer, inp)
                        self.assertEqual(dg.call_count, int(name == "dg"))

                    ref = x.float() @ w_dequant.T
                    assert_output_close(self, outs["fi"], ref, rtol=5e-2, atol=1e-1)
                    assert_output_close(
                        self, outs["fi"], outs["dg"].float(), rtol=1e-2, atol=1e-2
                    )

                    for start in (0, 33, 100, 129, rows - 1):
                        zeroed = s.contiguous().clone()
                        zeroed[start:] = 0
                        got = s4.clone()
                        zero_deepgemm_mxfp8_scale_rows(got, start)
                        self.assertTrue(torch.equal(got, as_flashinfer_4d(zeroed)))


@unittest.skipUnless(get_device_sm() == 90, "Native block32 DeepGEMM requires SM90")
class TestSm90Block32Linear(_LinearBackendCheck):
    _build_layer = staticmethod(_build_block32_layer)
    _shapes = [(1, 96, 288), (6, 5120, 288), (65, 1792, 5120), (512, 512, 512)]

    def test_deepgemm_and_auto_use_native_blocks(self):
        for backend in ("deep_gemm", "auto"):
            with (
                self.subTest(backend=backend),
                mock.patch.object(
                    fp8_utils,
                    "triton_w8a8_block_fp8_linear",
                    side_effect=AssertionError(
                        "native block32 unexpectedly fell back to Triton"
                    ),
                ),
            ):
                self._check_backend(backend, [backend], self._shapes, self._build_layer)

    def test_triton_override(self):
        self._check_backend("triton", ["triton"], self._shapes, self._build_layer)

    def test_unsupported_shape_keeps_triton_and_bf16_fallback(self):
        torch.manual_seed(7)
        with (
            mock.patch.object(
                fp8_utils, "FP8_GEMM_RUNNER_BACKEND", Fp8GemmRunnerBackend.DEEP_GEMM
            ),
            mock.patch.object(
                fp8_utils.envs.SGLANG_OPT_HOPPER_BLOCK_FP8_BF16,
                "get",
                return_value=True,
            ),
            mock.patch.object(
                fp8_utils,
                "w8a8_block_fp8_matmul_deepgemm",
                side_effect=AssertionError("unsupported shape reached DeepGEMM"),
            ),
        ):
            layer, w_dequant = self._build_layer(32, 64)
            layer.weight.data = layer.weight.data[:10].contiguous()
            layer.quant_method.process_weights_after_loading(layer)
            self.assertIsNotNone(getattr(layer, "_block_fp8_bf16_weight", None))
            x = torch.randn(65, 64, device="cuda", dtype=torch.bfloat16) / 10
            q, scales = fp8_utils.sglang_per_token_group_quant_fp8(
                x, 32, scale_ue8m0=True
            )
            ref = fp8_utils.dequant_group_fp8_to_bf16(q, scales).float()
            ref = ref @ w_dequant[:10].T
            for inputs in (x, (q, scales)):
                out = layer.quant_method.apply(layer, inputs)
                assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)

    def test_preserves_checkpoint_and_prequantized_input(self):
        torch.manual_seed(7)
        with mock.patch.object(
            fp8_utils, "FP8_GEMM_RUNNER_BACKEND", Fp8GemmRunnerBackend.DEEP_GEMM
        ):
            layer, _ = self._build_layer(96, 288)
            original_weight = layer.weight.detach().clone()
            layer.quant_method.process_weights_after_loading(layer)
            self.assertIsNone(getattr(layer, "_block_fp8_bf16_weight", None))
            torch.testing.assert_close(
                layer.weight.float(), original_weight.float(), rtol=0, atol=0
            )
            self.assertEqual(tuple(layer.weight_scale_inv.shape), (3, 9))
            x = torch.randn(5, 288, device="cuda", dtype=torch.bfloat16) / 10
            q, scales = fp8_utils.sglang_per_token_group_quant_fp8(
                x, 32, scale_ue8m0=True
            )
            bias = torch.randn(96, device="cuda", dtype=torch.bfloat16)
            plain = layer.quant_method.apply(layer, x, bias)
            quantized = layer.quant_method.apply(layer, (q, scales), bias)
            torch.testing.assert_close(plain, quantized, rtol=0, atol=0)


@unittest.skipUnless(
    "flashinfer_cutedsl" in _block32_backends(),
    "block-fp8-as-MXFP8 prefill tuning needs the FlashInfer CuTe-DSL kernel",
)
class TestBlockFp8AsMxfp8PrefillAutotune(_LinearBackendCheck):
    """The startup hook that tunes those layers for the prefill M buckets."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(
            fp8_utils,
            "FP8_GEMM_RUNNER_BACKEND",
            Fp8GemmRunnerBackend.FLASHINFER_CUTEDSL,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.manual_seed(7)

    @staticmethod
    def _ready_layer(n: int, k: int, keep_plain_weight_layout: bool = False):
        layer, _ = _build_block32_layer(n, k, keep_plain_weight_layout)
        layer.quant_method.process_weights_after_loading(layer)
        return layer

    def test_model_hook_deduplicates_ready_block_fp8_weights(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        layers = torch.nn.ModuleList()
        methods = []
        for _ in range(2):
            layer = self._ready_layer(128, 128)
            methods.append(layer.quant_method)
            layer.quant_method.apply = mock.Mock()
            layers.append(layer)
        # An unprepared layer intentionally has no swizzled scale buffer.
        fallback = self._ready_layer(128, 128, keep_plain_weight_layout=True)
        layers.append(fallback)
        model = SimpleNamespace(
            config=SimpleNamespace(model_type="deepseek_v41"), model=layers
        )
        count = DeepseekV4ForCausalLM.autotune_prefill_kernels(
            model, 4096, dtype=torch.bfloat16
        )
        self.assertEqual(count, 1)
        methods[0].apply.assert_called_once()
        self.assertEqual(methods[0].apply.call_args.args[1].shape, (4096, 128))
        methods[1].apply.assert_not_called()
        for method in methods:
            self.assertEqual(method.mxfp8_prefill_autotune_min_tokens, 1)
        self.assertIsNone(fallback.quant_method.mxfp8_prefill_autotune_min_tokens)

    def test_dspark_draft_autotune_hook_and_fused_wqkv_parity(self):
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
            commit_kv_proj_fused,
        )
        from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
        from sglang.srt.environ import envs
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
        from sglang.srt.models.deepseek_v4_dspark import (
            DeepseekV4ForCausalLMDSpark,
            DSparkAttention,
        )
        from sglang.srt.runtime_context import get_context, get_parallel

        wq_a = self._ready_layer(256, 256)
        wkv = self._ready_layer(128, 256)
        config = DeepSeekV4Config(
            architectures=["DeepseekV4ForCausalLM"],
            quantization_config={},
            rope_scaling={},
            compress_ratios=[0],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            engram_layer_ids=[],
            engram_num_embeddings=[],
            hidden_size=256,
            num_attention_heads=1,
            q_lora_rank=256,
            qk_nope_head_dim=64,
            o_groups=1,
            o_lora_rank=128,
            max_position_embeddings=128,
        )
        config.head_dim = 128
        with (
            get_context().override_server_args(),
            get_parallel().override(attn_tp_rank=0, attn_tp_group=None),
        ):
            attn = DSparkAttention(config, layer_id=0)
        attn.wq_a = wq_a
        attn.wkv = wkv

        # Rollback guard disables fused wqkv_a and draft autotune unlocking.
        with envs.SGLANG_OPT_DSV41_DSPARK_MXFP8_AUTOTUNE.override(False):
            self.assertIsNone(attn._fused_wqkv_mxfp8_buffers())
            dummy_model = torch.nn.Module()
            dummy_model.attn = attn
            dummy_model.stages = [SimpleNamespace(self_attn=attn)]
            self.assertEqual(
                DeepseekV4ForCausalLMDSpark.enable_draft_mxfp8_autotune(dummy_model), 0
            )
            self.assertIsNone(wq_a.quant_method.mxfp8_prefill_autotune_min_tokens)

        with envs.SGLANG_OPT_DSV41_DSPARK_MXFP8_AUTOTUNE.override(True):
            dummy_model = torch.nn.Module()
            dummy_model.attn = attn
            dummy_model.stages = [SimpleNamespace(self_attn=attn)]
            unlocked = DeepseekV4ForCausalLMDSpark.enable_draft_mxfp8_autotune(
                dummy_model
            )
            self.assertEqual(unlocked, 2)
            self.assertEqual(wq_a.quant_method.mxfp8_prefill_autotune_min_tokens, 1)
            self.assertEqual(wkv.quant_method.mxfp8_prefill_autotune_min_tokens, 1)

            fused_buffers = attn._fused_wqkv_mxfp8_buffers()
            self.assertIsNotNone(fused_buffers)
            x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
            ref_q, _ = wq_a(x)
            ref_kv, _ = wkv(x)
            fused_out = attn._run_fused_wqkv(x, fused_buffers)
            torch.testing.assert_close(fused_out[:, :256], ref_q, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(fused_out[:, 256:], ref_kv, atol=1e-2, rtol=1e-2)

            # Pre-quantized Mxfp8SwizzledInput must match separate projections.
            x_q, x_sf = fp8_utils.flashinfer_mxfp8_quantize(
                x, is_sf_swizzled_layout=True, alignment=32
            )
            fused_quant_out = attn._run_fused_wqkv(
                Mxfp8SwizzledInput(x_q, x_sf), fused_buffers
            )
            torch.testing.assert_close(
                fused_quant_out[:, :256], ref_q, atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(
                fused_quant_out[:, 256:], ref_kv, atol=1e-2, rtol=1e-2
            )

            # CommitKvProj must forward pin_tactic=False once draft autotune is unlocked.
            wkv_mock = mock.Mock(
                return_value=torch.empty(32, 128, device="cuda", dtype=torch.bfloat16)
            )
            with mock.patch.object(wkv.quant_method, "w8a8_mxfp8_linear", wkv_mock):
                commit_kv_proj_fused(main_x=x, wkv_linears=[wkv])
            self.assertEqual(wkv_mock.call_args.kwargs.get("pin_tactic"), False)

    @unittest.skipUnless(get_device_sm() == 103, "cuDNN dispatch requires SM103")
    def test_sm103_cudnn_mxfp8_dispatch_and_rollback(self):
        from sglang.srt.environ import envs

        if not fp8_utils._cudnn_mxfp8_reuses_graphs():
            self.skipTest("FlashInfer cuDNN override-shape support is required")

        def quantize_random(rows, cols):
            values = torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda")
            return fp8_utils.flashinfer_mxfp8_quantize(values * 0.125, True, 32)

        for n, k, m, expected in (
            (32768, 1280, 960, "cudnn"),
            (25600, 6144, 960, "cudnn"),
            (32768, 1280, 768, "cute-dsl"),
            (5120, 8192, 960, "cute-dsl"),
        ):
            with self.subTest(n=n, k=k, m=m):
                x, x_scale = quantize_random(m, k)
                weight, weight_scale = quantize_random(n, k)
                args = dict(
                    input=x,
                    weight=weight,
                    weight_scale=weight_scale.reshape(-1),
                    input_scale=x_scale,
                    backend="cute-dsl",
                )
                with (
                    mock.patch.object(
                        fp8_utils,
                        "flashinfer_mm_mxfp8",
                        wraps=fp8_utils.flashinfer_mm_mxfp8,
                    ) as gemm,
                    envs.SGLANG_OPT_SM103_CUDNN_MXFP8_DISPATCH.override(False),
                ):
                    reference = fp8_utils.flashinfer_mxfp8_blockscaled_linear(**args)
                    self.assertEqual(gemm.call_args.kwargs["backend"], "cute-dsl")
                with (
                    mock.patch.object(
                        fp8_utils,
                        "flashinfer_mm_mxfp8",
                        wraps=fp8_utils.flashinfer_mm_mxfp8,
                    ) as gemm,
                    envs.SGLANG_OPT_SM103_CUDNN_MXFP8_DISPATCH.override(True),
                ):
                    output = fp8_utils.flashinfer_mxfp8_blockscaled_linear(**args)
                    self.assertEqual(gemm.call_args.kwargs["backend"], expected)
                torch.testing.assert_close(output, reference, rtol=5e-2, atol=1e-1)


class TestFlashinferBatchInvariantMxfp8Dispatch(CustomTestCase):
    """The dense MXFP8 GEMM's route under the deterministic mode (no GPU work):
    FlashInfer's 128x4-scale backends run the batch-invariant GEMM, the `trtllm`
    backend keeps its path, and an fp32 output keeps the previous GEMM (the
    batch-invariant GEMM returns bf16 / fp16 only)."""

    def test_batch_invariant_gemm_route(self):
        takes = fp8_utils._mxfp8_linear_batch_invariant
        self.assertTrue(takes(torch.bfloat16, "cute-dsl", device_ok=True))
        self.assertTrue(takes(torch.float16, "cutlass", device_ok=True))
        self.assertFalse(takes(torch.bfloat16, "trtllm", device_ok=True))
        self.assertFalse(takes(torch.float32, "cute-dsl", device_ok=True))
        self.assertFalse(takes(torch.bfloat16, "cute-dsl", device_ok=False))


def _build_per_tensor_layer(quant_config, n: int, k: int):
    layer = _make_linear(quant_config, n, k)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / 10
    scale = (w.float().abs().max() / FP8_MAX).clamp(min=1e-12)
    w_fp8 = (w.float() / scale).to(torch.float8_e4m3fn)
    weights = {"weight": w_fp8, "weight_scale": scale}
    if layer.input_scale is not None:
        weights["input_scale"] = torch.tensor(1.0 / FP8_MAX, device="cuda")
    # 0-dim scales exercise weight_loader_v2's scalar reshape branch.
    load_linear_weights(layer, **weights)
    return layer, w_fp8.float() * scale


@unittest.skipIf(get_device_sm() < 90, "FP8 GEMM backends require SM90+")
class TestModeloptFp8PerTensorLinear(_LinearBackendCheck):
    """Per-tensor FP8 (ModelOptFp8LinearMethod, static scales) on the auto
    dispatch path -- the checkpoint style of nvidia/*-FP8 models."""

    @staticmethod
    def _build_layer(n: int, k: int):
        return _build_per_tensor_layer(
            ModelOptFp8Config(
                is_checkpoint_fp8_serialized=True, packed_modules_mapping={}
            ),
            n,
            k,
        )

    def test_auto(self):
        self._check_backend("auto", ["auto"], PER_TENSOR_SHAPES, self._build_layer)


@unittest.skipIf(get_device_sm() < 90, "FP8 GEMM backends require SM90+")
class TestFp8PerTensorLinear(_LinearBackendCheck):
    """SM120 per-tensor FP8 requires static activations and 16-aligned N, K;
    otherwise Fp8LinearMethod keeps channelwise scales so 3D dynamic batches
    avoid the FP32 fallback and unaligned dims keep the Triton fallback."""

    def test_sm120_pertensor_guard(self):
        torch.manual_seed(7)
        is_sm120 = get_device_sm() // 10 == 12
        cases = (
            ("dynamic", (2, 4), 32, 64, False),
            ("static", (8,), 32, 64, True),
            ("static", (8,), 30, 64, False),
            ("static", (8,), 32, 40, False),
        )
        for scheme, batch_shape, n, k, is_pertensor_on_sm120 in cases:
            with self.subTest(scheme=scheme, n=n, k=k):
                quant_config = Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    activation_scheme=scheme,
                )
                layer, w_dequant = _build_per_tensor_layer(quant_config, n, k)
                layer.quant_method.process_weights_after_loading(layer)
                x = (
                    torch.randn((*batch_shape, k), device="cuda", dtype=torch.bfloat16)
                    / 10
                )
                out, _ = layer(x)
                assert_output_close(
                    self, out, x.float() @ w_dequant.T, rtol=5e-2, atol=1e-1
                )
                expected_scale_shape = (
                    () if (is_sm120 and is_pertensor_on_sm120) else (n, 1)
                )
                self.assertEqual(tuple(layer.weight_scale.shape), expected_scale_shape)


if __name__ == "__main__":
    unittest.main()
