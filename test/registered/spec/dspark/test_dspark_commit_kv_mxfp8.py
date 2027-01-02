import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import low_latency_mxfp8_supported
from sglang.kernels.ops.layernorm.norm import rmsnorm
from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.kernels.ops.speculative.dspark import dspark_draft_model
from sglang.srt.layers.quantization.fp8_utils import (
    Mxfp8DenseGemmBackend,
    dispatch_block_fp8_mxfp8_linear,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="4-gpu-b200")


class TestDsparkCommitKvMxfp8(CustomTestCase):
    def test_prequantized_projection_matches_standard_cutedsl(self):
        from flashinfer import mm_mxfp8

        major, minor = torch.cuda.get_device_capability()
        if not mm_mxfp8.is_backend_supported("cutedsl_low_latency", 10 * major + minor):
            self.skipTest("FlashInfer low-latency MXFP8 is unavailable on this GPU")

        def flashinfer_linear(x, weight, weight_scale):
            return mm_mxfp8(
                x.data,
                weight.t(),
                x.scales.reshape(-1),
                weight_scale.reshape(-1),
                backend="cutedsl_low_latency",
            )

        # Exercise the same layout contract in the Base CI venv without Mega.
        with patch.object(
            dspark_draft_model, "low_latency_mxfp8_linear", flashinfer_linear
        ):
            self._check_projection_parity()

    def test_plugin_prequantized_projection_matches_standard_cutedsl(self):
        if not low_latency_mxfp8_supported():
            self.skipTest("The low-latency MXFP8 plugin is unavailable")
        self._check_projection_parity()

    @torch.inference_mode()
    def _check_projection_parity(self):
        from flashinfer import block_scale_interleave

        hidden_size, kv_size = 5120, 512
        backend = Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
        linear = dispatch_block_fp8_mxfp8_linear(backend)
        method = SimpleNamespace(
            block_quant=True,
            quant_config=SimpleNamespace(weight_block_size=[1, 32]),
            mxfp8_dense_backend=backend,
            mxfp8_prefill_autotune_min_tokens=None,
            w8a8_block_fp8_linear=None,
            w8a8_mxfp8_linear=linear,
        )
        generator = torch.Generator(device="cuda").manual_seed(42)
        wkv_linears = []
        for stage in range(3):
            # Small values limit rounding differences while scales vary by tile and stage.
            weight = torch.randint(
                -4, 5, (kv_size, hidden_size), device="cuda", generator=generator
            ).to(torch.float8_e4m3fn)
            scales = torch.randint(
                124 + stage,
                127 + stage,
                (kv_size, hidden_size // 32),
                device="cuda",
                generator=generator,
                dtype=torch.uint8,
            )
            wkv_linears.append(
                SimpleNamespace(
                    quant_method=method,
                    block_fp8_mxfp8_ready=True,
                    weight=weight,
                    weight_scale_inv_swizzled=block_scale_interleave(scales),
                )
            )

        x = torch.randint(
            -4, 5, (6, hidden_size), device="cuda", generator=generator
        ).to(torch.bfloat16)
        norm_weight = torch.ones(hidden_size, dtype=x.dtype, device=x.device)
        normalized = torch.empty_like(x)
        eps = 1e-6
        rmsnorm(x, norm_weight, normalized, eps)
        _, q, scales = rmsnorm_mxfp8(x, norm_weight, eps, return_bf16=False)
        actual = dspark_draft_model.commit_kv_proj_fused(
            main_x=Mxfp8SwizzledInput(q, scales),
            wkv_linears=wkv_linears,
            use_low_latency=True,
        )
        expected = dspark_draft_model.commit_kv_proj_fused(
            main_x=normalized, wkv_linears=wkv_linears, use_low_latency=False
        )
        # Per-stage calls also catch a scale layout error shared by the stacked paths.
        for stage, (got, want, layer) in enumerate(
            zip(actual, expected, wkv_linears, strict=True)
        ):
            with self.subTest(stage=stage):
                unstacked = linear(
                    input=normalized,
                    weight=layer.weight,
                    weight_scale=layer.weight_scale_inv_swizzled,
                )
                torch.testing.assert_close(got, want, rtol=0, atol=0)
                torch.testing.assert_close(got, unstacked, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
