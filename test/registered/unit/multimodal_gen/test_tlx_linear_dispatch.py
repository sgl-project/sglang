"""Optional TLX imports, measured-shape coverage and diffusion dispatch."""

import subprocess
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang.kernels.ops.gemm import tlx
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.multimodal_gen.runtime.layers import linear  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestTlxLinearDispatch(CustomTestCase):
    def gfx1250_op(self):
        op = ModuleType("sglang.kernels.ops.gemm.tlx_mm_gfx1250")
        # A distinct result proves the vendored gfx1250 bridge ran rather than native F.linear.
        op.mm = lambda a, b: a @ b + 1
        return patch.dict(sys.modules, {op.__name__: op})

    def inputs(self):
        torch.manual_seed(42)
        return torch.randn(2, 3, 4), torch.randn(5, 4)

    def test_bridge_import_does_not_require_tlx(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from sglang.kernels.ops.gemm import tlx; "
                "assert 'triton.tlx.ops' not in sys.modules; "
                "assert 'sglang.kernels.ops.gemm.tlx_mm_gfx1250' not in sys.modules; "
                "assert 'sglang.kernels.ops.gemm.tlx_grouped_mm_gfx1250' not in sys.modules",
            ],
            check=True,
        )

    def test_gfx1250_bridge_preserves_weight_orientation_and_leading_dims(self):
        x, weight = self.inputs()
        with self.gfx1250_op():
            out = tlx.linear(x, weight, use_gfx1250=True)
        torch.testing.assert_close(out, F.linear(x, weight) + 1)
        self.assertEqual(out.shape, (2, 3, 5))

    def test_gfx1250_bridge_reports_missing_dependency(self):
        x, weight = self.inputs()
        with patch.dict(sys.modules, {"sglang.kernels.ops.gemm.tlx_mm_gfx1250": None}):
            with self.assertRaisesRegex(
                RuntimeError, "requires compatible Triton and uTLX"
            ):
                tlx.linear(x, weight, use_gfx1250=True)

    def test_grouped_bridges_use_vendored_kernel_and_preserve_shapes(self):
        op = ModuleType("sglang.kernels.ops.gemm.tlx_grouped_mm_gfx1250")
        op.grouped_image_qkv = lambda a, weights, **kw: tuple(
            F.linear(a, w) + 1 for w in weights
        )
        op.grouped_ff_input = lambda a, b, wi, wt: (
            F.linear(a, wi) + 1,
            F.linear(b, wt) + 1,
        )
        op.grouped_output = lambda a, b, wi, wt, **kw: (
            F.linear(a, wi) + 1,
            F.linear(b, wt) + 1,
        )
        image, text = torch.randn(1, 3, 4), torch.randn(1, 2, 4)
        weights = [torch.randn(5, 4) for _ in range(3)]
        with patch.dict(sys.modules, {op.__name__: op, "triton.tlx.ops": None}):
            outputs = tlx.grouped_image_qkv(image, weights)
            for out, weight in zip(outputs, weights):
                torch.testing.assert_close(out, F.linear(image, weight) + 1)
            outputs = tlx.grouped_ff_input(image, text, *weights[:2])
            for out, x, weight in zip(outputs, (image, text), weights):
                torch.testing.assert_close(out, F.linear(x, weight) + 1)
            output_weights = [torch.randn(6144, 4) for _ in range(2)]
            outputs = tlx.grouped_output(image, text, *output_weights)
            for out, x, weight in zip(outputs, (image, text), output_weights):
                torch.testing.assert_close(out, F.linear(x, weight) + 1)

    def test_existing_vendored_bridge_needs_no_gfx1250_op(self):
        x, weight = self.inputs()
        vendor = ModuleType("sglang.kernels.ops.gemm.tlx_mm")
        vendor.mm = lambda a, b: a @ b
        runtime = ModuleType("sglang.kernels.jit.utils.tlx_runtime")
        for name in (
            "add_missing_hip_options",
            "add_missing_triton_knobs",
            "inline_intra_wave_pipeline_stages",
        ):
            setattr(runtime, name, lambda: None)
        with patch.dict(
            sys.modules,
            {
                vendor.__name__: vendor,
                runtime.__name__: runtime,
                "triton.tlx.ops": None,
            },
        ):
            torch.testing.assert_close(tlx.linear(x, weight), F.linear(x, weight))

    def test_measured_shapes_and_layout_refusals(self):
        shapes = [
            (4112, 55296, 6144),
            (4112, 6144, 24576),
            (3600, 36864, 6144),
            (3600, 6144, 6144),
            (3600, 6144, 18432),
            (512, 36864, 6144),
            (512, 6144, 18432),
            (512, 6144, 6144),
            (512, 6144, 15360),
            (3600, 128, 6144),
        ]
        with FakeTensorMode():
            for m, n, k in shapes:
                with self.subTest(shape=(m, n, k)):
                    x = torch.empty((1, m, k), device="cuda", dtype=torch.bfloat16)
                    weight = torch.empty((n, k), device="cuda", dtype=x.dtype)
                    self.assertTrue(tlx.gfx1250_mm_supported(x, weight))
            x = torch.empty((1, 512, 6144), device="cuda", dtype=torch.bfloat16)
            weight = torch.empty((6144, 6144), device="cuda", dtype=x.dtype)
            rejected = [
                (torch.empty((1, 1, 6144), device="cuda", dtype=x.dtype), weight),
                (
                    torch.empty(x.shape, device="cuda", dtype=torch.float16),
                    torch.empty(weight.shape, device="cuda", dtype=torch.float16),
                ),
                (x, torch.empty(weight.shape, device="cuda", dtype=torch.float16)),
                (x, torch.empty((6144, 256), device="cuda", dtype=x.dtype)),
                (
                    torch.empty_strided(
                        x.shape, (3145728, 1, 512), device="cuda", dtype=x.dtype
                    ),
                    weight,
                ),
                (
                    x,
                    torch.empty_strided(
                        weight.shape, (6152, 1), device="cuda", dtype=x.dtype
                    ),
                ),
                (
                    torch.empty(x.shape, dtype=x.dtype),
                    torch.empty(weight.shape, dtype=x.dtype),
                ),
            ]
            for a, b in rejected:
                self.assertFalse(tlx.gfx1250_mm_supported(a, b))

    def test_opt_in_dispatch_and_native_fallback(self):
        x, weight = self.inputs()
        bias = torch.randn(5)
        with (
            self.gfx1250_op(),
            patch.object(tlx, "gfx1250_mm_supported", return_value=True),
            patch.object(
                linear,
                "_tlx_linear",
                new=lambda x, w: tlx.linear(x, w, use_gfx1250=True),
            ),
        ):
            with patch.object(linear, "_USE_TLX_GEMM", True):
                torch.testing.assert_close(
                    linear.apply_unquantized_linear(x, weight), F.linear(x, weight) + 1
                )
                torch.testing.assert_close(
                    linear.apply_unquantized_linear(x, weight, bias),
                    F.linear(x, weight, bias),
                )
            with patch.object(linear, "_USE_TLX_GEMM", False):
                torch.testing.assert_close(
                    linear.apply_unquantized_linear(x, weight), F.linear(x, weight)
                )
        with patch.object(linear, "_USE_TLX_GEMM", True):
            torch.testing.assert_close(
                linear.apply_unquantized_linear(x, weight), F.linear(x, weight)
            )

    def test_custom_op_fake_shape_and_compile(self):
        # Trace the real predicate: storage_offset() checks here previously
        # caused a fullgraph break on the actual gfx1250 integration path.
        with FakeTensorMode(), patch.object(linear, "_USE_TLX_GEMM", True):
            x = torch.empty((1, 512, 6144), device="cuda", dtype=torch.bfloat16)
            weight = torch.empty((36864, 6144), device="cuda", dtype=x.dtype)
            graph, _ = torch._dynamo.export(linear.apply_unquantized_linear)(x, weight)
            out = graph(x, weight)
            self.assertEqual(out.shape, (1, 512, 36864))
            self.assertEqual(out.dtype, x.dtype)
            self.assertTrue(
                any(
                    str(n.target).startswith("sglang.tlx_gfx1250_linear")
                    for n in graph.graph.nodes
                )
            )

    def test_image_qkv_preserves_apply_quant_method_overrides(self):
        sentinel = object()
        with (
            FakeTensorMode(),
            torch.no_grad(),
            patch.object(linear, "_USE_TLX_GEMM", True),
            patch.object(linear, "_tlx_image_qkv", return_value=sentinel) as grouped,
            torch.device("cuda"),
        ):
            group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
            layers = [
                linear.ColumnParallelLinear(
                    6144,
                    6144,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    tp_group=group,
                )
                for _ in range(3)
            ]
            image = torch.empty((1, 3600, 6144), dtype=torch.bfloat16)
            self.assertIs(linear.try_tlx_image_qkv(image, layers), sentinel)
            grouped.assert_called_once()
            grouped.reset_mock()
            with patch.object(layers[1], "apply_quant_method"):
                self.assertIsNone(linear.try_tlx_image_qkv(image, layers))
                grouped.assert_not_called()

    def test_grouped_ff_input_eligibility_and_fake_compile(self):
        with (
            FakeTensorMode(),
            torch.no_grad(),
            patch.object(linear, "_USE_TLX_GEMM", True),
            torch.device("cuda"),
        ):
            group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
            layers = [
                linear.MergedColumnParallelLinear(
                    6144,
                    [18432, 18432],
                    bias=False,
                    params_dtype=torch.bfloat16,
                    tp_group=group,
                )
                for _ in range(2)
            ]
            image, text = [
                torch.empty((1, m, 6144), dtype=torch.bfloat16) for m in (3600, 512)
            ]
            self.assertTrue(linear.can_tlx_ff_input(image, text, *layers))
            graph, _ = torch._dynamo.export(
                lambda a, b: linear.try_tlx_ff_input(a, b, *layers)
            )(image, text)
            outputs = graph(image, text)
            self.assertEqual(outputs[0].shape, (1, 3600, 36864))
            self.assertEqual(outputs[1].shape, (1, 512, 36864))
            self.assertTrue(
                any("tlx_gfx1250_ff_input" in str(n.target) for n in graph.graph.nodes)
            )
            with torch.enable_grad():
                self.assertFalse(linear.can_tlx_ff_input(image, text, *layers))
            with patch.object(layers[0], "tp_size", 2):
                self.assertIsNone(linear.try_tlx_ff_input(image, text, *layers))
            hook = layers[1].register_forward_hook(lambda *args: None)
            self.assertIsNone(linear.try_tlx_ff_input(image, text, *layers))
            hook.remove()
            self.assertIsNone(linear.try_tlx_ff_input(text, image, *layers))
            short_image = torch.empty((1, 1, 6144), dtype=torch.bfloat16)
            self.assertIsNone(linear.try_tlx_ff_input(short_image, text, *layers))

    def test_grouped_output_eligibility_and_fake_compile(self):
        with (
            FakeTensorMode(),
            torch.no_grad(),
            patch.object(linear, "_USE_TLX_GEMM", True),
            torch.device("cuda"),
        ):
            group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
            layers = [
                linear.RowParallelLinear(
                    18432,
                    6144,
                    input_is_parallel=True,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    tp_group=group,
                )
                for _ in range(2)
            ]
            image, text = [
                torch.empty((1, m, 18432), dtype=torch.bfloat16) for m in (3600, 512)
            ]
            graph, _ = torch._dynamo.export(
                lambda a, b: linear.try_tlx_grouped_output(a, b, *layers)
            )(image, text)
            outputs = graph(image, text)
            self.assertEqual(outputs[0].shape, (1, 3600, 6144))
            self.assertEqual(outputs[1].shape, (1, 512, 6144))
            self.assertTrue(
                any(
                    "tlx_gfx1250_grouped_output" in str(n.target)
                    for n in graph.graph.nodes
                )
            )
            with torch.enable_grad():
                self.assertIsNone(linear.try_tlx_grouped_output(image, text, *layers))
            with patch.object(layers[0], "tp_size", 2):
                self.assertIsNone(linear.try_tlx_grouped_output(image, text, *layers))
            hook = layers[1].register_forward_hook(lambda *args: None)
            self.assertIsNone(linear.try_tlx_grouped_output(image, text, *layers))
            hook.remove()
            self.assertIsNone(linear.try_tlx_grouped_output(text, image, *layers))
            short_image = torch.empty((1, 1, 18432), dtype=torch.bfloat16)
            self.assertIsNone(linear.try_tlx_grouped_output(short_image, text, *layers))


if __name__ == "__main__":
    unittest.main()
