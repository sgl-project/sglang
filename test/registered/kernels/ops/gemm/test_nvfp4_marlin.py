import sys
from types import SimpleNamespace

import pytest
import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.srt.layers.quantization.marlin_utils import check_marlin_supported
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    nvfp4_marlin_process_global_scale,
    prepare_nvfp4_layer_for_marlin,
)
from sglang.srt.utils.device import (
    is_sm80_supported,
    is_sm90_supported,
    is_sm120_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_marlin_utils import make_nvfp4_weight_and_ref

register_cuda_ci(est_time=14, stage="base-b", runner_config="1-gpu-large")
register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not (is_sm80_supported() or is_sm90_supported() or is_sm120_supported()),
    reason="NVFP4 Marlin fallback tests require CUDA SM8X/SM9X/SM120",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_nvfp4_marlin_support_and_scale_transforms_sm80_sm90_sm120(dtype):
    major, minor = torch.cuda.get_device_capability()
    capability = major * 10 + minor
    assert check_marlin_supported(
        scalar_types.float4_e2m1f,
        group_size=16,
        has_zp=False,
        device_capability=capability,
    )

    global_scale = torch.tensor(1.0, dtype=dtype, device="cuda")
    actual_global_scale = nvfp4_marlin_process_global_scale(global_scale)
    assert actual_global_scale.is_cuda
    assert actual_global_scale.ndim == 1
    assert actual_global_scale.numel() == 1
    if dtype == torch.float16:
        assert actual_global_scale.item() == 128.0
    else:
        assert actual_global_scale.item() == 2.0**119


def _make_marlin_layer(size_n, size_k, dtype):
    group_size = 16
    fp4_weight, scales, global_scale, weight_ref = make_nvfp4_weight_and_ref(
        size_n, size_k, dtype, group_size=group_size
    )

    layer = torch.nn.Module()
    layer.quant_config = SimpleNamespace(group_size=group_size)
    layer.output_size_per_partition = size_n
    layer.input_size_per_partition = size_k
    layer.params_dtype = dtype
    layer.weight = torch.nn.Parameter(fp4_weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    layer.weight_global_scale = torch.nn.Parameter(
        global_scale.reshape(1), requires_grad=False
    )
    prepare_nvfp4_layer_for_marlin(layer)
    return layer, weight_ref


def _apply_marlin(layer, x, *, batch_invariant=False):
    return apply_fp4_marlin_linear(
        x,
        layer.weight,
        layer.weight_scale,
        layer.weight_global_scale,
        layer.workspace,
        layer.output_size_per_partition,
        layer.input_size_per_partition,
        use_fp32_reduce=True,
        batch_invariant=batch_invariant,
    )


@pytest.mark.skipif(
    not (is_sm80_supported() or is_sm90_supported() or is_sm120_supported()),
    reason="NVFP4 Marlin dense numeric test requires CUDA SM80, SM86, SM90 or SM120",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_nvfp4_marlin_dense_matches_dequant_reference(dtype):
    torch.manual_seed(0)
    size_m, size_n, size_k = 17, 192, 256
    a_input = torch.randn((size_m, size_k), dtype=dtype, device="cuda") / 10
    layer, weight_ref = _make_marlin_layer(size_n, size_k, dtype)
    output = _apply_marlin(layer, a_input)

    output_ref = torch.matmul(a_input, weight_ref.T)
    torch.cuda.synchronize()

    torch.testing.assert_close(output, output_ref, rtol=0.04, atol=0.04)
    if is_sm90_supported():
        fixed = _apply_marlin(layer, a_input, batch_invariant=True)
        torch.testing.assert_close(fixed, output_ref, rtol=0.04, atol=0.04)


@pytest.mark.skipif(
    not is_sm90_supported(), reason="Deterministic NVFP4 Marlin is exercised on Hopper"
)
def test_nvfp4_marlin_batch_invariant_rows():
    """The same input rows must give identical outputs at any batch size or offset."""
    torch.manual_seed(42)
    size_n, size_k = 3072, 4096
    layer, _ = _make_marlin_layer(size_n, size_k, torch.bfloat16)
    inputs = torch.randn((890, size_k), dtype=torch.bfloat16, device="cuda") / 10
    target = inputs[:17].clone()
    reference = _apply_marlin(layer, target, batch_invariant=True)

    for rows, offset in ((65, 48), (234, 0), (890, 194), (890, 873)):
        batch = inputs[:rows].clone()
        batch[offset : offset + len(target)] = target
        output = _apply_marlin(layer, batch, batch_invariant=True)
        torch.testing.assert_close(
            output[offset : offset + len(target)], reference, rtol=0, atol=0
        )


@pytest.mark.skipif(
    not is_sm90_supported(), reason="Deterministic NVFP4 Marlin is exercised on Hopper"
)
def test_nvfp4_marlin_batch_invariant_across_launches():
    """Check output across the row limit for a wide projection."""
    torch.manual_seed(42)
    # With N > 4096, one launch can cover at most 1024 rows.
    size_m, size_n, size_k = 1041, 4352, 256
    layer, weight_ref = _make_marlin_layer(size_n, size_k, torch.bfloat16)
    inputs = torch.randn((size_m, size_k), dtype=torch.bfloat16, device="cuda") / 10

    output = _apply_marlin(layer, inputs, batch_invariant=True)
    torch.testing.assert_close(output, inputs @ weight_ref.T, rtol=0.04, atol=0.04)

    tail = _apply_marlin(layer, inputs[1024:], batch_invariant=True)
    torch.testing.assert_close(output[1024:], tail, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
