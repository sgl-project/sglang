import os
import sys
import types
import unittest
from unittest import mock

import torch
from packaging.version import Version

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import fp4_utils, modelopt_quant
from sglang.srt.layers.quantization.fp4_utils import (
    Fp4GemmRunnerBackend,
    _flashinfer_fp4_quantize_smooth_fake,
    _get_fp4_quantize_smooth_backend,
    _resolve_fp4_quantize_smooth_backend,
    can_use_fp4_quantize_smooth,
)
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _has_blackwell_smooth_quant() -> bool:
    if not torch.cuda.is_available() or fp4_utils.fp4_quantize_smooth is None:
        return False
    return _resolve_fp4_quantize_smooth_backend(torch.cuda.current_device()) is not None


def _make_fake_cuda_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device_index: int = 0,
) -> types.SimpleNamespace:
    numel = 1
    for dim in shape:
        numel *= dim
    return types.SimpleNamespace(
        is_cuda=True,
        ndim=len(shape),
        shape=shape,
        dtype=dtype,
        device=torch.device("cuda", device_index),
        numel=lambda: numel,
    )


class TestFp4QuantizeSmooth(CustomTestCase):
    def tearDown(self):
        _get_fp4_quantize_smooth_backend.cache_clear()
        torch._dynamo.reset()

    def test_backend_selection_by_capability_and_cuda_version(self):
        fake_cute_dsl = types.ModuleType("flashinfer.cute_dsl")
        fake_cute_dsl.is_cute_dsl_available = lambda: True
        fake_cpp_ext = types.ModuleType("flashinfer.jit.cpp_ext")
        fake_cpp_ext.get_cuda_version = lambda: Version("13.0")
        fake_jit = types.ModuleType("flashinfer.jit")
        fake_jit.cpp_ext = fake_cpp_ext
        fake_fi = types.ModuleType("flashinfer")
        fake_fi.cute_dsl = fake_cute_dsl
        fake_fi.jit = fake_jit

        with (
            mock.patch.object(fp4_utils, "fp4_quantize_smooth", object()),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.dict(
                sys.modules,
                {
                    "flashinfer": fake_fi,
                    "flashinfer.cute_dsl": fake_cute_dsl,
                    "flashinfer.jit": fake_jit,
                    "flashinfer.jit.cpp_ext": fake_cpp_ext,
                },
            ),
        ):
            for cap in ((10, 0), (10, 3), (10, 7)):
                _get_fp4_quantize_smooth_backend.cache_clear()
                with mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=cap
                ):
                    self.assertEqual(_get_fp4_quantize_smooth_backend(0), "cutlass")

            for cap in ((12, 0), (12, 1)):
                _get_fp4_quantize_smooth_backend.cache_clear()
                with mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=cap
                ):
                    self.assertEqual(_get_fp4_quantize_smooth_backend(0), "cute-dsl")

            # SM120 with CUDA < 12.9 must not select cute-dsl.
            fake_cpp_ext.get_cuda_version = lambda: Version("12.8")
            _get_fp4_quantize_smooth_backend.cache_clear()
            with mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(12, 0)
            ):
                self.assertIsNone(_get_fp4_quantize_smooth_backend(0))

            # SM120 without CuTe-DSL must not select cute-dsl.
            fake_cpp_ext.get_cuda_version = lambda: Version("13.0")
            fake_cute_dsl.is_cute_dsl_available = lambda: False
            _get_fp4_quantize_smooth_backend.cache_clear()
            with mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(12, 0)
            ):
                self.assertIsNone(_get_fp4_quantize_smooth_backend(0))

            # Pre-Blackwell architectures fall back.
            for cap in ((8, 0), (8, 9), (9, 0)):
                _get_fp4_quantize_smooth_backend.cache_clear()
                with mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=cap
                ):
                    self.assertIsNone(_get_fp4_quantize_smooth_backend(0))

    def test_can_use_fp4_quantize_smooth_guards(self):
        x = _make_fake_cuda_tensor((4, 64), torch.bfloat16)
        pqs = _make_fake_cuda_tensor((64,), torch.bfloat16)
        gs = _make_fake_cuda_tensor((1,), torch.float32)

        clean_env = {
            "FLASHINFER_NVFP4_4OVER6": "0",
            "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "0",
            "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH": "0",
        }

        with (
            mock.patch.object(fp4_utils, "fp4_quantize_smooth", object()),
            mock.patch.object(
                fp4_utils, "_get_fp4_quantize_smooth_backend", return_value="cute-dsl"
            ),
            mock.patch.dict(os.environ, clean_env),
        ):
            self.assertTrue(can_use_fp4_quantize_smooth(x, pqs, gs))
            # 0-D scalar global_scale is also valid.
            self.assertTrue(
                can_use_fp4_quantize_smooth(
                    x, pqs, _make_fake_cuda_tensor((), torch.float32)
                )
            )
            # Unsupported dtypes, shapes, alignment, or invalid global_scale.
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    _make_fake_cuda_tensor((4, 64), torch.float16), pqs, gs
                )
            )
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    x, _make_fake_cuda_tensor((64,), torch.float32), gs
                )
            )
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    _make_fake_cuda_tensor((2, 4, 64), torch.bfloat16), pqs, gs
                )
            )
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    _make_fake_cuda_tensor((4, 24), torch.bfloat16),
                    _make_fake_cuda_tensor((24,), torch.bfloat16),
                    gs,
                )
            )
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    x, _make_fake_cuda_tensor((32,), torch.bfloat16), gs
                )
            )
            # 2-D (K, 1) scale would broadcast differently in unfused x * pqs.
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    x, _make_fake_cuda_tensor((64, 1), torch.bfloat16), gs
                )
            )
            self.assertFalse(can_use_fp4_quantize_smooth(x, pqs, None))
            # Multi-element global_scale must be rejected.
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    x, pqs, _make_fake_cuda_tensor((2,), torch.float32)
                )
            )
            self.assertFalse(
                can_use_fp4_quantize_smooth(
                    torch.empty((4, 64), dtype=torch.bfloat16),
                    torch.ones((64,), dtype=torch.bfloat16),
                    torch.ones((1,), dtype=torch.float32),
                )
            )
            # Non-default NVFP4 env flags fall back on both backends.
            for env_name in (
                "FLASHINFER_NVFP4_4OVER6",
                "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
                "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH",
            ):
                with mock.patch.dict(os.environ, {env_name: "1"}):
                    self.assertFalse(can_use_fp4_quantize_smooth(x, pqs, gs))

        # SM100 CUTLASS backend also falls back when any non-default flag is "1".
        with (
            mock.patch.object(fp4_utils, "fp4_quantize_smooth", object()),
            mock.patch.object(
                fp4_utils, "_get_fp4_quantize_smooth_backend", return_value="cutlass"
            ),
            mock.patch.dict(os.environ, clean_env),
        ):
            self.assertTrue(can_use_fp4_quantize_smooth(x, pqs, gs))
            for env_name in (
                "FLASHINFER_NVFP4_4OVER6",
                "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
                "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH",
            ):
                with mock.patch.dict(os.environ, {env_name: "1"}):
                    self.assertFalse(can_use_fp4_quantize_smooth(x, pqs, gs))
            # FlashInfer only treats literal "1" as enabled.
            with mock.patch.dict(os.environ, {"FLASHINFER_NVFP4_4OVER6": "true"}):
                self.assertTrue(can_use_fp4_quantize_smooth(x, pqs, gs))

    def test_fake_impl_matches_2d_swizzled_layout(self):
        for m, k, expected_sf in (
            (0, 64, (0, 4)),
            (1, 64, (128, 4)),
            (17, 4096, (128, 256)),
            (129, 7168, (256, 448)),
            (70, 3088, (128, 196)),
        ):
            x = torch.empty((m, k), dtype=torch.bfloat16)
            pqs = torch.ones((k,), dtype=torch.bfloat16)
            gs = torch.ones((1,), dtype=torch.float32)
            x_q, sf = _flashinfer_fp4_quantize_smooth_fake(x, pqs, gs)
            self.assertEqual(tuple(x_q.shape), (m, k // 2))
            self.assertEqual(x_q.dtype, torch.uint8)
            self.assertEqual(tuple(sf.shape), expected_sf)
            self.assertEqual(sf.dtype, torch.uint8)

    def test_linear_apply_dispatches_to_fp4_quantize_smooth_or_fallback(self):
        with mock.patch.dict(
            os.environ, {"SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "0"}
        ):
            for is_awq, smooth_allowed in (
                (True, True),
                (True, False),
                (False, True),
            ):
                with self.subTest(is_awq=is_awq, smooth_allowed=smooth_allowed):
                    cfg = ModelOptFp4Config(
                        is_checkpoint_nvfp4_serialized=True,
                        group_size=16,
                        exclude_modules=[],
                        packed_modules_mapping={},
                        use_per_token_activation=False,
                        is_awq=is_awq,
                    )
                    with mock.patch.object(
                        modelopt_quant,
                        "get_fp4_gemm_runner_backend",
                        return_value=Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL,
                    ):
                        layer = ReplicatedLinear(
                            input_size=64,
                            output_size=32,
                            bias=False,
                            params_dtype=torch.bfloat16,
                            quant_config=cfg,
                            prefix="model.layers.0.mlp.down_proj",
                        )
                    self.assertIsInstance(layer.quant_method, ModelOptFp4LinearMethod)
                    self.assertEqual(layer.quant_method.quant_mode, "w4a4")
                    layer.output_size_per_partition = 32
                    layer.weight = torch.nn.Parameter(
                        torch.zeros((32, 32), dtype=torch.uint8), requires_grad=False
                    )
                    layer.weight_scale_interleaved = torch.nn.Parameter(
                        torch.zeros((128, 4), dtype=torch.float8_e4m3fn),
                        requires_grad=False,
                    )
                    layer.alpha = torch.nn.Parameter(
                        torch.ones((1,), dtype=torch.float32), requires_grad=False
                    )
                    layer.input_scale_inv = torch.nn.Parameter(
                        torch.tensor([2.5], dtype=torch.float32), requires_grad=False
                    )
                    if is_awq:
                        layer.pre_quant_scale.data.fill_(2.0)

                    x = torch.full((4, 64), 3.0, dtype=torch.bfloat16)
                    smooth_calls = []
                    plain_calls = []

                    def fake_smooth(inp, pqs, gs, calls=smooth_calls):
                        calls.append((inp, pqs, gs))
                        return (
                            torch.zeros((4, 32), dtype=torch.uint8),
                            torch.zeros((128, 4), dtype=torch.uint8),
                        )

                    def fake_plain(inp, gs, calls=plain_calls):
                        calls.append((inp, gs))
                        return (
                            torch.zeros((4, 32), dtype=torch.uint8),
                            torch.zeros((128, 4), dtype=torch.uint8),
                        )

                    def fake_gemm(inp, w, inp_sf, w_sf, alpha, out_dtype, out_features):
                        self.assertEqual(tuple(inp_sf.shape), (128, 4))
                        return torch.zeros(
                            (inp.shape[0], out_features), dtype=out_dtype
                        )

                    with (
                        mock.patch.object(
                            modelopt_quant,
                            "get_fp4_gemm_runner_backend",
                            return_value=Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL,
                        ),
                        mock.patch.object(
                            modelopt_quant,
                            "can_use_fp4_quantize_smooth",
                            return_value=smooth_allowed,
                        ) as can_use_mock,
                        mock.patch.object(
                            modelopt_quant, "fp4_quantize_smooth", fake_smooth
                        ),
                        mock.patch.object(modelopt_quant, "fp4_quantize", fake_plain),
                        mock.patch.object(modelopt_quant, "fp4_gemm", fake_gemm),
                    ):
                        out = layer.quant_method.apply(layer, x)
                        self.assertEqual(tuple(out.shape), (4, 32))

                    if is_awq and smooth_allowed:
                        self.assertEqual(len(smooth_calls), 1)
                        self.assertEqual(len(plain_calls), 0)
                        # Input must not be pre-multiplied before fused smooth quant.
                        self.assertIs(smooth_calls[0][0], x)
                        self.assertIs(smooth_calls[0][1], layer.pre_quant_scale)
                        self.assertIs(smooth_calls[0][2], layer.input_scale_inv)
                    elif is_awq and not smooth_allowed:
                        self.assertEqual(len(smooth_calls), 0)
                        self.assertEqual(len(plain_calls), 1)
                        self.assertTrue(
                            torch.equal(
                                plain_calls[0][0],
                                torch.full((4, 64), 6.0, dtype=torch.bfloat16),
                            )
                        )
                    else:
                        can_use_mock.assert_not_called()
                        self.assertEqual(len(smooth_calls), 0)
                        self.assertEqual(len(plain_calls), 1)
                        self.assertIs(plain_calls[0][0], x)

    def test_resolve_backend_traces_fullgraph_without_graph_breaks(self):
        with (
            mock.patch.object(
                fp4_utils, "_get_fp4_quantize_smooth_backend", return_value="cutlass"
            ),
            mock.patch.dict(
                os.environ,
                {
                    "FLASHINFER_NVFP4_4OVER6": "0",
                    "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "0",
                    "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH": "0",
                },
            ),
        ):

            def fn(x: torch.Tensor, pqs: torch.Tensor) -> torch.Tensor:
                if _resolve_fp4_quantize_smooth_backend(0) is not None:
                    return x + pqs
                return x * pqs

            x = torch.ones((4, 64), dtype=torch.bfloat16)
            pqs = torch.full((64,), 2.0, dtype=torch.bfloat16)
            explanation = torch._dynamo.explain(fn)(x, pqs)
            self.assertEqual(explanation.graph_break_count, 0)

            compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
            torch._dynamo.mark_dynamic(x, 0)
            self.assertTrue(torch.equal(compiled(x, pqs), x + pqs))
            x2 = torch.ones((17, 64), dtype=torch.bfloat16)
            self.assertTrue(torch.equal(compiled(x2, pqs), x2 + pqs))

    @unittest.skipUnless(
        _has_blackwell_smooth_quant(),
        "Requires Blackwell GPU with FlashInfer nvfp4_quantize_smooth support",
    )
    def test_blackwell_gpu_parity_and_fullgraph_compile(self):
        device = torch.device("cuda")
        torch.manual_seed(0)

        for m, k in ((0, 256), (1, 64), (17, 4096), (70, 3088)):
            x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
            pqs = (
                1.0 + 0.3 * torch.randn((k,), device=device, dtype=torch.bfloat16)
            ).abs()
            amax = (
                (x.float() * pqs.float()).abs().max()
                if m > 0
                else torch.tensor(1.0, device=device)
            )
            gs_1d = ((448.0 * 6.0) / amax.clamp(min=1e-6)).to(torch.float32).reshape(1)
            for gs in (gs_1d, gs_1d.squeeze(0)):
                self.assertTrue(can_use_fp4_quantize_smooth(x, pqs, gs))
                q_fused, sf_fused = fp4_utils.fp4_quantize_smooth(x, pqs, gs)
                q_ref, sf_ref = fp4_utils.fp4_quantize(x * pqs, gs)
                self.assertEqual(tuple(sf_fused.shape), tuple(sf_ref.shape))
                self.assertTrue(torch.equal(q_fused, q_ref))
                self.assertTrue(torch.equal(sf_fused, sf_ref))

        # Misaligned storage-offset view.
        x_full = torch.randn((16, 80), device=device, dtype=torch.bfloat16)
        x_view = x_full[:, 2:66]
        pqs = (
            1.0 + 0.2 * torch.randn((64,), device=device, dtype=torch.bfloat16)
        ).abs()
        gs = (
            ((448.0 * 6.0) / (x_view.float() * pqs.float()).abs().max())
            .to(torch.float32)
            .reshape(1)
        )
        q_fused, sf_fused = fp4_utils.fp4_quantize_smooth(x_view, pqs, gs)
        q_ref, sf_ref = fp4_utils.fp4_quantize(x_view * pqs, gs)
        self.assertTrue(torch.equal(q_fused, q_ref))
        self.assertTrue(torch.equal(sf_fused, sf_ref))

        # Fullgraph torch.compile through can_use_fp4_quantize_smooth with dynamic M.
        def guarded_quant(a, b, c):
            if can_use_fp4_quantize_smooth(a, b, c):
                return fp4_utils.fp4_quantize_smooth(a, b, c)
            return fp4_utils.fp4_quantize(a * b, c)

        x_dyn = torch.randn((17, 4096), device=device, dtype=torch.bfloat16)
        pqs_dyn = (
            1.0 + 0.3 * torch.randn((4096,), device=device, dtype=torch.bfloat16)
        ).abs()
        gs_dyn = (
            ((448.0 * 6.0) / (x_dyn.float() * pqs_dyn.float()).abs().max())
            .to(torch.float32)
            .reshape(1)
        )
        explanation = torch._dynamo.explain(guarded_quant)(x_dyn, pqs_dyn, gs_dyn)
        self.assertEqual(explanation.graph_break_count, 0)

        compiled = torch.compile(guarded_quant, backend="aot_eager", fullgraph=True)
        torch._dynamo.mark_dynamic(x_dyn, 0)
        for rows in (17, 33):
            x_cur = (
                x_dyn
                if rows == 17
                else torch.randn((rows, 4096), device=device, dtype=torch.bfloat16)
            )
            q_c, sf_c = compiled(x_cur, pqs_dyn, gs_dyn)
            q_r, sf_r = fp4_utils.fp4_quantize(x_cur * pqs_dyn, gs_dyn)
            self.assertTrue(torch.equal(q_c, q_r))
            self.assertTrue(torch.equal(sf_c, sf_r))


if __name__ == "__main__":
    unittest.main()
