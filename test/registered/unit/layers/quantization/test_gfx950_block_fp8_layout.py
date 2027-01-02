import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils.device import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=45, suite="base-b-test-1-gpu-small-amd-mi35x")

BLOCK = [128, 128]
CK = "gemm_a8w8_blockscale_bpreshuffle"
TUNED = "triton_gemm_a8w8_blockscale"
PLAIN = "w8a8_block_fp8_matmul_triton"


@unittest.skipUnless(
    is_gfx95_supported()
    and (not fp8_utils._use_aiter_gfx95 or fp8_utils._use_aiter_bpreshuffle_gfx95),
    "Requires MI350X and ROCm 7.2+ when AITER is enabled",
)
class TestGfx950BlockFp8Layout(unittest.TestCase):
    def _prepare(
        self, family, n, k, keep_plain, backend, *, one_hot=False, block=BLOCK
    ):
        layer = torch.nn.Module()
        layer.tp_group = None
        layer.keep_plain_weight_layout = keep_plain
        args = (layer, k, [n], k, n, torch.bfloat16)
        with (
            torch.device("cuda"),
            patch.object(fp8_utils, "FP8_GEMM_RUNNER_BACKEND", backend),
        ):
            if family == "native":
                config = Fp8Config(
                    is_checkpoint_fp8_serialized=True, weight_block_size=block
                )
                method = Fp8LinearMethod(config)
                method.create_weights(*args)
                scale_name = "weight_scale_inv"
                apply = method.apply
            else:
                weight_quant = SimpleNamespace(
                    strategy=QuantizationStrategy.BLOCK, block_structure=block
                )
                method = CompressedTensorsW8A8Fp8(weight_quant, False)
                method.create_weights(*args, weight_loader=default_weight_loader)
                scale_name = "weight_scale"
                apply = method.apply_weights
            rows = torch.arange(n)[:, None]
            cols = torch.arange(k)
            weight = ((rows * (3 + cols) + 7 * cols) % 23 - 11).to(torch.float8_e4m3fn)
            scale = getattr(layer, scale_name)
            scales = (1 + torch.arange(scale.numel()).reshape(scale.shape) % 11) / 64
            if one_hot:
                weight = (cols == 128).expand(n, k).to(torch.float8_e4m3fn)
                scales = torch.ones_like(scales)
            default_weight_loader(layer.weight, weight)
            default_weight_loader(scale, scales)
            method.process_weights_after_loading(layer)
            dequantized = weight.float() * scales[rows // 128, cols // 128]
        return layer, apply, weight, dequantized

    @torch.inference_mode()
    def _check(
        self,
        n,
        k,
        family,
        backend,
        kernel,
        keep_plain=False,
        *,
        block=BLOCK,
        sizes=None,
    ):
        layer, apply, weight, dequantized = self._prepare(
            family, n, k, keep_plain, backend, block=block
        )
        self.assertEqual(getattr(layer, "aiter_bpreshuffled", False), kernel == CK)
        self.assertEqual(
            torch.equal(layer.weight.view(torch.uint8), weight.view(torch.uint8)),
            kernel != CK,
        )
        # Some offload paths replace the parameter and discard its Python attributes.
        layer.weight = torch.nn.Parameter(
            layer.weight.detach().clone(), requires_grad=False
        )
        self.assertFalse(getattr(layer.weight, "is_shuffled", False))

        if sizes is None:
            sizes = (1, 2, 32, 128) if kernel != TUNED else (1, 2, 32, 128, 512)
        for m in sizes:
            rows = torch.arange(m, device="cuda")[:, None]
            cols = torch.arange(k, device="cuda")
            q = ((rows * (3 + cols) + 7 * cols) % 19 - 9).float()
            q[:, ::128] = 448
            scale = torch.exp2(
                (rows + 2 * torch.arange((k + 127) // 128, device="cuda")) % 5 - 7
            )
            x = q * scale[:, cols // 128]
            q = q.to(torch.float8_e4m3fn)
            ref = x @ dequantized.T
            bias_bf16 = (torch.arange(n, device="cuda") % 13 - 6).bfloat16() / 16

            for name, operand, dtype in (
                ("bf16", x.bfloat16(), torch.bfloat16),
                ("fp16", x.half(), torch.float16),
                ("row-scale", (q, scale), torch.bfloat16),
                ("column-scale", (q, scale.T.contiguous().T), torch.bfloat16),
            ):
                with self.subTest(m=m, input=name):
                    if m == 32:
                        operand = (
                            (q.view(2, 16, k), operand[1])
                            if isinstance(operand, tuple)
                            else operand.view(2, 16, k)
                        )
                    bias = bias_bf16.to(dtype)
                    with patch.object(
                        fp8_utils, kernel, wraps=getattr(fp8_utils, kernel)
                    ) as gemm:
                        out = apply(layer, operand, bias)
                    gemm.assert_called_once()
                    if kernel == TUNED:
                        self.assertEqual(
                            "config" in gemm.call_args.kwargs,
                            m == 1 and fp8_utils.GFX950_M1_TRITON_WORKAROUND,
                        )
                    _, _, gemm_scale = gemm.call_args.args[:3]
                    self.assertEqual(tuple(gemm_scale.shape), (m, (k + 127) // 128))
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, (2, 16, n) if m == 32 else (m, n))
                    torch.testing.assert_close(
                        out.view(m, n), ref.to(dtype) + bias, atol=0.1, rtol=0.008
                    )

    @torch.inference_mode()
    def test_dspark_commit_kv_preserves_weight_layout(self):
        if not fp8_utils._use_aiter_bpreshuffle_gfx95:
            self.skipTest("Requires gfx950 AITER preshuffle")

        from sglang.kernels.ops.speculative.dspark import dspark_draft_model as dspark
        from sglang.srt.layers.linear import ReplicatedLinear

        m, n, k = 37, 512, 4096
        rows = torch.arange(n, device="cuda")[:, None]
        cols = torch.arange(k, device="cuda")
        x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        x[:, 128] = 448 * torch.exp2((torch.arange(m, device="cuda") % 8 - 7).float())
        x[:, 384] = -2 * x[:, 128]
        config = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=BLOCK)

        for layouts, calls in (
            ((True, True), (1, 0)),
            ((False, False), (0, 1)),
            ((True, False), (1, 1)),
        ):
            with (
                self.subTest(preshuffled=layouts),
                torch.device("cuda"),
                patch.object(
                    fp8_utils,
                    "FP8_GEMM_RUNNER_BACKEND",
                    fp8_utils.Fp8GemmRunnerBackend.AUTO,
                ),
                patch.dict(dspark._STACKED_WEIGHT_CACHE, clear=True),
            ):
                layers, expected = [], []
                for stage, preshuffled in enumerate(layouts):
                    layer = ReplicatedLinear(
                        k, n, bias=False, params_dtype=x.dtype, quant_config=config
                    )
                    layer.keep_plain_weight_layout = not preshuffled
                    w = ((rows * 3 + cols * 7 + stage) % 19 - 9).to(torch.float8_e4m3fn)
                    scale = (
                        1
                        + (
                            torch.arange(n * k // 128**2).view(n // 128, k // 128)
                            + stage
                        )
                        % 11
                    ).float() / 64
                    layer.weight_loader(layer.weight, w)
                    layer.weight_loader(layer.weight_scale_inv, scale)
                    layer.quant_method.process_weights_after_loading(layer)
                    self.assertEqual(
                        getattr(layer, "aiter_bpreshuffled", False), preshuffled
                    )
                    layers.append(layer)
                    weight = w.float() * scale[rows // 128, cols // 128]
                    expected.append((x.float() @ weight.T).bfloat16())

                with (
                    patch.object(fp8_utils, CK, wraps=getattr(fp8_utils, CK)) as ck,
                    patch.object(
                        fp8_utils, PLAIN, wraps=getattr(fp8_utils, PLAIN)
                    ) as triton,
                ):
                    actual = dspark.CommitKvProj.execute(main_x=x, wkv_linears=layers)
                for got, want in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
                self.assertEqual((ck.call_count, triton.call_count), calls)
                if ck.called:
                    weight_scales = ck.call_args.args[3]
                    self.assertTrue(weight_scales.is_contiguous())
                    expected_scales = (
                        torch.cat([layer.weight_scale_inv for layer in layers], dim=0)
                        if all(layouts)
                        else layers[0].weight_scale_inv
                    )
                    torch.testing.assert_close(
                        weight_scales, expected_scales, rtol=0, atol=0
                    )

    def test_auto_block_fp8(self):
        for family in ("native", "compressed-tensors"):
            for n, k, keep_plain in (
                (128, 256, False),
                (512, 256, False),
                (128, 272, False),
                (128, 288, False),
                (96, 256, False),
                (192, 256, False),
                (128, 256, True),
                (512, 7168, False),
                (2112, 7168, False),
                (4096, 2048, False),
            ):
                with self.subTest(family=family, n=n, k=k, keep_plain=keep_plain):
                    kernel = PLAIN
                    if fp8_utils._use_aiter_bpreshuffle_gfx95:
                        if (n, k) in ((512, 7168), (2112, 7168)):
                            kernel = TUNED
                        elif (
                            family == "native"
                            and not keep_plain
                            and n % 64 == 0
                            and k % 128 == 0
                        ):
                            kernel = CK
                    self._check(
                        n,
                        k,
                        family,
                        fp8_utils.Fp8GemmRunnerBackend.AUTO,
                        kernel,
                        keep_plain,
                    )

    @unittest.skipUnless(
        fp8_utils._use_aiter_bpreshuffle_gfx95, "Requires gfx950 AITER GEMMs"
    )
    @torch.inference_mode()
    def test_prequantized_activation_scale_layouts(self):
        from aiter.ops.triton.fused_fp8_quant import fused_flatten_fp8_group_quant

        for n, k, kernel in ((2112, 7168, TUNED), (4096, 2048, CK)):
            layer, apply, _, _ = self._prepare(
                "native",
                n,
                k,
                False,
                fp8_utils.Fp8GemmRunnerBackend.AUTO,
                one_hot=True,
            )
            for m in (1, 2, 32):
                groups = k // 128
                scale = (
                    torch.arange(
                        1, m * groups + 1, dtype=torch.float32, device="cuda"
                    ).view(m, groups)
                    / 8
                )
                x = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
                x[:, ::128] = scale
                q = torch.zeros(m, k, device="cuda")
                q[:, 128] = 8
                q = q.to(torch.float8_e4m3fn)
                padded = torch.full((groups, m + 3), 19.0, device="cuda")[:, :m].T
                padded.copy_(scale)
                transpose = fp8_utils.emit_transposed_bpreshuffle_scale(
                    m, on_bpreshuffle_gfx95=True
                )
                producer_input = x.view(m, groups, 128)
                row_q, row_scale = fused_flatten_fp8_group_quant(
                    producer_input, dtype_quant=q.dtype, group_size=128
                )
                raw = fused_flatten_fp8_group_quant(
                    producer_input,
                    dtype_quant=q.dtype,
                    group_size=128,
                    transpose_scale=transpose,
                )
                normalized = (
                    fp8_utils.view_aiter_fused_rms_transposed_fp8_scale_tuple(raw)
                    if transpose
                    else fp8_utils.materialize_bpreshuffle_fp8_scale_tuple(raw)
                )
                self.assertEqual(normalized[1].data_ptr(), raw[1].data_ptr())
                self.assertTrue(torch.equal(row_scale, normalized[1]))
                self.assertTrue(
                    torch.equal(
                        row_q.view(torch.uint8), normalized[0].view(torch.uint8)
                    )
                )
                for name, operand, logical in (
                    ("row", (q, scale), scale),
                    ("padded-column", (q, padded), scale),
                    ("fused-producer", normalized, row_scale),
                ):
                    with self.subTest(n=n, k=k, m=m, layout=name):
                        ref = operand[0][:, 128].double() * logical[:, 1].double()
                        expected = ref.bfloat16()[:, None].expand(m, n)
                        with patch.object(
                            fp8_utils, kernel, wraps=getattr(fp8_utils, kernel)
                        ) as gemm:
                            out = apply(layer, operand)
                        gemm.assert_called_once()
                        passed_scale = gemm.call_args.args[2]
                        self.assertTrue(
                            torch.equal(passed_scale, logical.expand_as(passed_scale))
                        )
                        if kernel == TUNED or name == "fused-producer":
                            self.assertEqual(
                                passed_scale.data_ptr(), operand[1].data_ptr()
                            )
                        torch.testing.assert_close(out, expected, atol=0, rtol=0)

    @torch.inference_mode()
    def test_single_token_triton_matches_first_row_of_two(self):
        cases = [(128, 272, PLAIN)]
        if fp8_utils._use_aiter_bpreshuffle_gfx95:
            cases.extend(((512, 7168, TUNED), (7168, 256, TUNED)))
        for n, k, kernel in cases:
            with self.subTest(n=n, k=k):
                layer, apply, _, _ = self._prepare(
                    "compressed-tensors",
                    n,
                    k,
                    False,
                    fp8_utils.Fp8GemmRunnerBackend.AUTO,
                    one_hot=True,
                )
                q = torch.full((2, k), 2.0, device="cuda")
                q[1] *= -2
                q = q.to(torch.float8_e4m3fn)
                scale = torch.arange(1, (k + 127) // 128 + 1, device="cuda").float()
                scale = torch.stack((scale, scale * 2))
                bias = torch.arange(n, device="cuda").remainder(5).bfloat16()
                two = apply(layer, (q.view(1, 2, k), scale), bias)
                with patch.object(
                    fp8_utils, kernel, wraps=getattr(fp8_utils, kernel)
                ) as gemm:
                    one = apply(layer, (q[:1].view(1, 1, k), scale[:1]), bias)
                gemm.assert_called_once()
                activation, _, scales = gemm.call_args.args[:3]
                self.assertEqual(activation.data_ptr(), q.data_ptr())
                torch.testing.assert_close(
                    activation.float(), q[:1].float(), rtol=0, atol=0
                )
                torch.testing.assert_close(scales, scale[:1], rtol=0, atol=0)
                self.assertEqual(scales.data_ptr(), scale.data_ptr())
                self.assertEqual(one.shape, (1, 1, n))
                self.assertEqual(two.shape, (1, 2, n))
                torch.testing.assert_close(one, two[:, :1], rtol=0, atol=0)
                torch.testing.assert_close(one[0, 0], 4 + bias, rtol=0, atol=0)
                torch.testing.assert_close(two[0, 1], -16 + bias, rtol=0, atol=0)

    def test_explicit_backends(self):
        for family in ("native", "compressed-tensors"):
            for k in (256, 272):
                with self.subTest(family=family, k=k):
                    self._check(
                        128, k, family, fp8_utils.Fp8GemmRunnerBackend.TRITON, PLAIN
                    )
                    if fp8_utils._use_aiter_bpreshuffle_gfx95:
                        kernel = CK if family == "native" and k == 256 else PLAIN
                        self._check(
                            128, k, family, fp8_utils.Fp8GemmRunnerBackend.AITER, kernel
                        )

    def test_list_and_tuple_block_sizes(self):
        cases = [(128, 272, PLAIN), (128, 288, PLAIN)]
        if fp8_utils._use_aiter_bpreshuffle_gfx95:
            cases.append((7168, 256, TUNED))
        for block in (BLOCK, tuple(BLOCK)):
            for n, k, kernel in cases:
                with self.subTest(block=block, n=n, k=k):
                    self._check(
                        n,
                        k,
                        "compressed-tensors",
                        fp8_utils.Fp8GemmRunnerBackend.AUTO,
                        kernel,
                        block=block,
                        sizes=(1, 2, 32),
                    )


if __name__ == "__main__":
    unittest.main()
