import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    ModelOptFp8Config,
    ModelOptFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
    ModelOptFp8Config as FlatModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
    ModelOptFp8LinearMethod as FlatModelOptFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    cutlass_fp8_supported,
    flashinfer_per_tensor_fp8_supported,
    input_to_float8,
)
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-diffusion", runner_config="1-gpu-small")

DEVICE = "cuda"
DTYPE = torch.bfloat16
MAX_FP8_DIFF = 5e-4
TEST_CASES = [
    pytest.param(19, 150, 80, id="misaligned_projection_shape"),
    pytest.param(512, 3072, 4096, id="flux2_added_kv_projection_shape"),
]


def _modelopt_fp8_supported() -> bool:
    return torch.cuda.is_available() and cutlass_fp8_supported()


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    sim = 2 * (x * y).sum() / denominator
    return (1 - sim).item()


def _dequantize_fp8_input(qinput: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
    return qinput.to(torch.float32) * x_scale.to(torch.float32)


def _dequantize_fp8_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    if weight_scale.ndim == 0 or weight_scale.numel() == 1:
        scale = weight_scale.to(torch.float32)
    else:
        scale = weight_scale.to(torch.float32).reshape(-1, 1).t()
    return weight.to(torch.float32) * scale


def _build_layer(
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    params_dtype: torch.dtype = DTYPE,
) -> tuple[torch.nn.Module, ModelOptFp8LinearMethod]:
    output_size, input_size = weight_q.shape
    method = ModelOptFp8LinearMethod(
        ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
    )
    layer = torch.nn.Module()
    layer.params_dtype = params_dtype
    method.create_weights(
        layer=layer,
        input_size_per_partition=input_size,
        output_partition_sizes=[output_size],
        input_size=input_size,
        output_size=output_size,
        params_dtype=params_dtype,
        weight_loader=lambda *args, **kwargs: None,
    )
    layer = layer.to(device=DEVICE)

    if weight_q.is_contiguous():
        layer.weight.data.copy_(weight_q)
    else:
        layer.weight.data = weight_q
    layer.weight_scale.data.copy_(weight_scale.reshape_as(layer.weight_scale))
    layer.input_scale.data.copy_(input_scale.reshape_as(layer.input_scale))
    method.process_weights_after_loading(layer)
    return layer, method


@pytest.mark.skipif(
    not _modelopt_fp8_supported(),
    reason="Diffusion ModelOpt FP8 scaled mm correctness requires CUDA FP8 support",
)
@pytest.mark.parametrize("m,n,k", TEST_CASES)
def test_checkpoint_processing(m: int, n: int, k: int) -> None:
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(20260410 + m + n + k)

    weight = torch.randn((n, k), device=DEVICE, dtype=DTYPE, generator=generator)
    weight_q, weight_scale = input_to_float8(weight)
    input_scale = torch.tensor(1.0, device=DEVICE, dtype=torch.float32)

    layer, _ = _build_layer(weight_q, weight_scale, input_scale)

    assert tuple(layer.weight.shape) == (k, n)
    assert tuple(layer.weight.stride()) == (1, k)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.input_scale.ndim == 0
    assert tuple(layer.weight_scale.shape) == (n, 1)

    expected_weight = weight_q.t().to(torch.float32) * weight_scale.to(torch.float32)
    actual_weight = _dequantize_fp8_weight(layer.weight, layer.weight_scale)
    torch.testing.assert_close(actual_weight, expected_weight, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    not _modelopt_fp8_supported(),
    reason="Diffusion ModelOpt FP8 scaled mm correctness requires CUDA FP8 support",
)
@pytest.mark.parametrize("m,n,k", TEST_CASES)
def test_shape_correctness(m: int, n: int, k: int) -> None:
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(20260410 + m + n + k)

    x = torch.randn((m, k), device=DEVICE, dtype=DTYPE, generator=generator)
    weight = torch.randn((n, k), device=DEVICE, dtype=DTYPE, generator=generator)
    weight_q, weight_scale = input_to_float8(weight)
    _, input_scale = input_to_float8(x)

    layer, method = _build_layer(weight_q, weight_scale, input_scale)

    qinput, x_scale = static_quant_fp8(
        x.contiguous(),
        layer.input_scale,
        repeat_scale=method.cutlass_fp8_supported,
    )
    expected = torch.matmul(
        _dequantize_fp8_input(qinput, x_scale),
        _dequantize_fp8_weight(layer.weight, layer.weight_scale),
    )

    actual = method.apply(layer, x)
    diff = _calc_diff(actual, expected.to(dtype=DTYPE))
    assert diff < MAX_FP8_DIFF, f"{m=}, {n=}, {k=}, {diff=:.6f}"


def _quality_context(quality: str):
    return set_forward_context(
        0,
        None,
        forward_batch=SimpleNamespace(sampling_params=SimpleNamespace(quality=quality)),
    )


@pytest.mark.skipif(
    not _modelopt_fp8_supported(),
    reason="Diffusion ModelOpt FP8 scaled mm correctness requires CUDA FP8 support",
)
@pytest.mark.parametrize("params_dtype", [torch.bfloat16, torch.float16])
def test_lossless_bmm_quality_tier_and_inputs(params_dtype: torch.dtype) -> None:
    """Guards lossless->exact bitwise parity, FP64 error gate, non-contiguous
    3D/prequantized E4M3 inputs, and exact single bias addition."""
    gen = torch.Generator(device=DEVICE).manual_seed(20261223)
    b, s, k, n = 2, 32, 512, 512
    x = torch.randn((b, s, k), device=DEVICE, dtype=params_dtype, generator=gen)
    bias = torch.randn((n,), device=DEVICE, dtype=params_dtype, generator=gen)
    w_q, w_scale = input_to_float8(
        torch.randn((n, k), device=DEVICE, dtype=params_dtype, generator=gen) / (k**0.5)
    )
    _, in_scale = input_to_float8(x.reshape(-1, k))
    layer, method = _build_layer(w_q, w_scale, in_scale, params_dtype=params_dtype)

    x_2d = x.reshape(-1, k)
    baseline = apply_fp8_linear(
        input=x_2d,
        weight=layer.weight,
        weight_scale=layer.weight_scale,
        input_scale=layer.input_scale,
        cutlass_fp8_supported=method.cutlass_fp8_supported,
        pre_quant_output_dtype=params_dtype,
    )
    is_sm120_bmm = get_platform().is_sm120 and flashinfer_per_tensor_fp8_supported()
    with _quality_context("lossless"):
        lossless = method.apply(layer, x_2d)
    with _quality_context("exact"):
        exact = method.apply(layer, x_2d)
    assert tuple(layer.weight_scale.shape) == (n, 1)
    assert torch.equal(exact, baseline)
    assert layer.use_flashinfer_bmm is is_sm120_bmm
    if not is_sm120_bmm:
        assert torch.equal(lossless, baseline)
    assert_error_no_worse_than_reference(
        reference_fp64=x_2d.double()
        @ _dequantize_fp8_weight(layer.weight, layer.weight_scale).double(),
        baseline=baseline,
        candidate=lossless,
        label=f"modelopt_fp8_bmm ({params_dtype})",
    )

    qinput, x_scale = static_quant_fp8(x_2d, layer.input_scale, repeat_scale=False)
    expected = (
        _dequantize_fp8_input(qinput, x_scale)
        @ _dequantize_fp8_weight(layer.weight, layer.weight_scale)
        + bias.float()
    ).reshape(b, s, n)
    with _quality_context("lossless"):
        for raw in (x, qinput.reshape(b, s, k)):
            noncontig = raw.transpose(0, 1).contiguous().transpose(0, 1)
            actual = method.apply(layer, noncontig, bias=bias)
            assert actual.dtype == params_dtype
            assert _calc_diff(actual, expected.to(params_dtype)) < MAX_FP8_DIFF
        zero_out = method.apply(
            layer, torch.zeros((2, 4, k), device=DEVICE, dtype=params_dtype), bias=bias
        )
        torch.testing.assert_close(zero_out, bias.expand_as(zero_out), rtol=0, atol=0)


@pytest.mark.skipif(
    not _modelopt_fp8_supported(),
    reason="Diffusion ModelOpt FP8 scaled mm correctness requires CUDA FP8 support",
)
def test_lossless_bmm_padded_weight_and_compiled_misaligned_slice() -> None:
    """Guards load-time tightening of padded [N, K] weights and runtime 16B
    alignment fallback for contiguous misaligned slices under torch.compile."""
    w_pad = (
        torch.arange(64 * 80, device=DEVICE, dtype=torch.float32).reshape(64, 80) % 7
    ).to(torch.float8_e4m3fn)[:, :64]
    layer, method = _build_layer(
        w_pad,
        torch.tensor(0.25, device=DEVICE),
        torch.tensor(0.5, device=DEVICE),
    )
    if get_platform().is_sm120 and flashinfer_per_tensor_fp8_supported():
        assert tuple(layer.weight.stride()) == (1, 64)

    buf = torch.randn(
        (32 * 64 + 8,),
        device=DEVICE,
        dtype=DTYPE,
        generator=torch.Generator(device=DEVICE).manual_seed(20261223),
    )
    x_misaligned = buf[1 : 32 * 64 + 1].view(32, 64)
    assert x_misaligned.is_contiguous() and x_misaligned.data_ptr() % 16 == 2

    compiled = torch.compile(
        method.apply, backend="aot_eager", fullgraph=True, dynamic=True
    )
    with torch.inference_mode(), _quality_context("lossless"):
        ones = torch.ones((16, 64), device=DEVICE, dtype=DTYPE)
        torch.testing.assert_close(
            method.apply(layer, ones),
            (ones.float() @ (w_pad.t().float() * 0.25)).to(DTYPE),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            compiled(layer, x_misaligned),
            method.apply(layer, x_misaligned),
            rtol=0,
            atol=0,
        )


@pytest.mark.skipif(
    not _modelopt_fp8_supported(),
    reason="Diffusion ModelOpt FP8 scaled mm correctness requires CUDA FP8 support",
)
@pytest.mark.parametrize("cutlass_supported", [True, False])
def test_flat_modelopt_fp8_fused_shard_scales(cutlass_supported: bool) -> None:
    """Fused flat ModelOpt FP8 linears must preserve per-shard scaling in GEMM."""
    gen = torch.Generator(device=DEVICE).manual_seed(20261223)
    widths = [384, 64, 64]
    x = torch.randn((64, 512), device=DEVICE, dtype=DTYPE, generator=gen)
    shard_weights, shard_scales = zip(
        *(
            input_to_float8(
                torch.randn((w, 512), device=DEVICE, dtype=DTYPE, generator=gen) * gain
            )
            for w, gain in zip(widths, (1.0, 0.5, 0.25))
        )
    )
    weight_q = torch.cat(shard_weights, dim=0)
    _, input_scale = input_to_float8(x)

    method = FlatModelOptFp8LinearMethod(FlatModelOptFp8Config())
    method.cutlass_fp8_supported = cutlass_supported
    layer = torch.nn.Module()
    method.create_weights(layer, 512, widths, 512, sum(widths), DTYPE)
    layer = layer.to(device=DEVICE)
    layer.weight.data.copy_(weight_q)
    layer.weight_scale.data.copy_(torch.stack(shard_scales))
    layer.input_scale.data.copy_(input_scale)
    method.process_weights_after_loading(layer)

    qinput, x_scale = static_quant_fp8(
        x.contiguous(), layer.input_scale, repeat_scale=False
    )
    ref_scales = torch.cat([s.expand(w) for s, w in zip(shard_scales, widths)])
    expected = _dequantize_fp8_input(qinput, x_scale) @ _dequantize_fp8_weight(
        weight_q.t(), ref_scales
    )
    diff = _calc_diff(method.apply(layer, x), expected.to(dtype=DTYPE))
    assert diff < MAX_FP8_DIFF, f"{cutlass_supported=}, {diff=:.6f}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
