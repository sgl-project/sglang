"""Fused sandwich RMSNorm + static-scale NVFP4 quantization (128x4 swizzled scales)."""

import functools

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.layernorm.beam_fused import BeamSandwichResidualRMSNormOp
from sglang.kernels.ops.layernorm.sandwich_rmsnorm_nvfp4_quant import (
    _jit_module_for_config,
    sandwich_rmsnorm_nvfp4_quant,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm_at_least(10),
    reason="NVFP4 cvt.e2m1x2 needs SM100+",
)


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(
        functools.partial(_jit_module_for_config, num_threads, packs)
        for num_threads, packs in ((256, 1), (512, 1), (256, 4), (256, 0))
    )


def _unswizzle_128x4(sf_swizzled: torch.Tensor) -> torch.Tensor:
    padded_m, sf_cols = sf_swizzled.shape
    return (
        sf_swizzled.view(padded_m // 128, sf_cols // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(padded_m, sf_cols)
    )


def _ref_fp4_quantize_swizzled(x: torch.Tensor, global_scale: torch.Tensor):
    from flashinfer import fp4_quantize

    return fp4_quantize(
        x, global_scale.reshape(1), sf_vec_size=16, is_sf_swizzled_layout=True
    )


@pytest.mark.parametrize(
    ("m", "hidden_size", "strided_16b", "gs_val"),
    [
        (0, 256, False, 1.75),
        (1, 64, False, 1.75),
        (16, 4096, False, 1.75),
        (129, 6656, False, 1.75),
        (257, 20480, False, 2.25),
        (7, 6656, True, 1.5),
        (7, 6656, True, 0.0),
    ],
)
def test_sandwich_rmsnorm_nvfp4_quant_parity(
    m: int, hidden_size: int, strided_16b: bool, gs_val: float
):
    """Fused kernel matches Triton sandwich norm + fp4_quantize, zeros padded scale tails, and handles 16B-aligned slices and zero scale."""
    torch.manual_seed(m * 1000 + hidden_size)
    if strided_16b:
        x = torch.randn((m, hidden_size + 24), dtype=torch.bfloat16, device="cuda")[
            :, 8 : 8 + hidden_size
        ]
        residual = torch.randn(
            (m, hidden_size + 24), dtype=torch.bfloat16, device="cuda"
        )[:, 8 : 8 + hidden_size]
        assert x.data_ptr() % 32 == 16 and x.stride(0) % 16 == 8
    else:
        x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
        residual = torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
        if m > 0:
            x[0, :16] = 0
            residual[0, :16] = 0
    post_w = 1.0 + 0.1 * torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda")
    pre_w = 1.0 + 0.1 * torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda")
    global_scale = torch.tensor([gs_val], dtype=torch.float32, device="cuda")

    x_fp4, x_scale, res_out = sandwich_rmsnorm_nvfp4_quant(
        x, residual, post_w, pre_w, global_scale, 1e-6, 1e-5
    )
    padded_m = ((m + 127) // 128) * 128
    assert x_fp4.shape == (m, hidden_size // 2) and x_scale.shape == (
        padded_m,
        hidden_size // 16,
    )
    if m == 0:
        return

    if padded_m > m:
        assert torch.count_nonzero(_unswizzle_128x4(x_scale)[m:]).item() == 0

    op = BeamSandwichResidualRMSNormOp()
    ref_norm2, ref_res = op.forward_triton(
        x, residual, post_w, pre_w, 1e-6, out_eps=1e-5
    )
    ref_fp4, ref_scale = _ref_fp4_quantize_swizzled(ref_norm2, global_scale)

    torch.testing.assert_close(res_out, ref_res, atol=2e-2, rtol=1e-2)
    if gs_val == 0.0:
        assert torch.equal(x_fp4, ref_fp4) and torch.equal(x_scale, ref_scale)
    else:
        assert (x_scale == ref_scale).float().mean().item() > 0.995
        assert (x_fp4 == ref_fp4).float().mean().item() > 0.995


@pytest.mark.parametrize("m", [1, 129])
def test_modelopt_fp4_linear_method_end_to_end_parity(
    m: int, monkeypatch: pytest.MonkeyPatch
):
    """Prequantized (fp4, scale) tuple feeds ModelOptFp4LinearMethod with identical GEMM output."""
    from flashinfer import fp4_quantize

    from sglang.srt.layers.quantization import fp4_utils
    from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptFp4LinearMethod,
    )

    monkeypatch.setattr(
        fp4_utils, "FP4_GEMM_RUNNER_BACKEND", Fp4GemmRunnerBackend.FLASHINFER_CUTLASS
    )
    torch.manual_seed(m * 100)
    hidden_size, out_size = 6656, 512
    w_bf16 = torch.randn((out_size, hidden_size), dtype=torch.bfloat16, device="cuda")
    input_gs = torch.tensor([1.5], dtype=torch.float32, device="cuda")
    weight_gs = torch.tensor([1.25], dtype=torch.float32, device="cuda")
    w_fp4, w_sf = fp4_quantize(
        w_bf16, weight_gs, sf_vec_size=16, is_sf_swizzled_layout=False
    )

    method = ModelOptFp4LinearMethod(
        ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16)
    )
    layer = torch.nn.Module()
    layer.quant_method = method
    method.create_weights(
        layer,
        input_size_per_partition=hidden_size,
        output_partition_sizes=[out_size],
        input_size=hidden_size,
        output_size=out_size,
        params_dtype=torch.bfloat16,
    )
    layer = layer.to(device="cuda")
    layer.weight.data.copy_(w_fp4)
    layer.weight_scale.data.copy_(w_sf.view(torch.float8_e4m3fn))
    layer.input_scale.data.copy_((1.0 / input_gs).reshape_as(layer.input_scale))
    layer.weight_scale_2.data.copy_((1.0 / weight_gs).reshape_as(layer.weight_scale_2))
    layer._accepts_prequantized_fp4 = True
    method.process_weights_after_loading(layer)

    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
    post_w = 1.0 + 0.1 * torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda")
    pre_w = 1.0 + 0.1 * torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda")

    x_fp4, x_scale, res_fused = sandwich_rmsnorm_nvfp4_quant(
        x, residual, post_w, pre_w, layer.input_scale_inv, 1e-6, 1e-6
    )
    y_fused = method.apply(layer, (x_fp4, x_scale))
    norm2_ref, res_ref = BeamSandwichResidualRMSNormOp().forward_native(
        x, residual, post_w, pre_w, 1e-6
    )
    y_ref = method.apply(layer, norm2_ref)
    torch.testing.assert_close(res_fused, res_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(y_fused, y_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [1, 129])
def test_sandwich_rmsnorm_nvfp4_quant_cuda_graph(m: int):
    """CUDA-graph replay zeroes poisoned scale-tail rows and matches eager output bit for bit."""
    hidden_size = 6656
    torch.manual_seed(42 + m)
    x_buf = torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
    res_buf = torch.randn((m, hidden_size), dtype=torch.bfloat16, device="cuda")
    post_w = 1.0 + 0.1 * torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda")
    pre_w = 1.0 + 0.1 * torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda")
    gs = torch.tensor([1.5], dtype=torch.float32, device="cuda")

    sandwich_rmsnorm_nvfp4_quant(x_buf, res_buf, post_w, pre_w, gs, 1e-6, 1e-6)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_fp4, g_scale, g_res = sandwich_rmsnorm_nvfp4_quant(
            x_buf, res_buf, post_w, pre_w, gs, 1e-6, 1e-6
        )

    x_buf.normal_()
    res_buf.normal_()
    g_scale.fill_(0xFF)
    graph.replay()
    torch.cuda.synchronize()
    e_fp4, e_scale, e_res = sandwich_rmsnorm_nvfp4_quant(
        x_buf, res_buf, post_w, pre_w, gs, 1e-6, 1e-6
    )
    assert (
        torch.equal(g_res, e_res)
        and torch.equal(g_fp4, e_fp4)
        and torch.equal(g_scale, e_scale)
    )
    assert torch.count_nonzero(_unswizzle_128x4(g_scale)[m:]).item() == 0


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
