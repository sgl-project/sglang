# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.activation.silu_and_mul_nvfp4 import silu_and_mul_nvfp4
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM12x",
)


def _check(x, scale, result):
    from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize

    m, cols = x.shape
    count = torch.tensor([m], device=x.device, dtype=torch.int32)
    packed, scales = silu_and_mul_scaled_nvfp4_experts_quantize(
        x.unsqueeze(0), count, scale
    )
    got, sf = result
    assert torch.equal(got, packed.squeeze(-1).view(torch.uint8))
    assert sf.shape == ((m + 127) // 128 * 128, cols // 32)
    # Only real rows are defined. Decode the tile addresses independently.
    rows = torch.arange(m, device=x.device)[:, None]
    blocks = torch.arange(cols // 32, device=x.device)[None, :]
    offsets = (
        ((rows // 128) * (cols // 128) + blocks // 4) * 512
        + (rows % 32) * 16
        + ((rows // 32) % 4) * 4
        + blocks % 4
    )
    expected = scales.view(torch.uint8).permute(2, 4, 0, 1, 3, 5).reshape(-1)
    assert torch.equal(sf.flatten()[offsets], expected[offsets])


@pytest.mark.parametrize("m,width", [(1, 64), (31, 192), (127, 6656), (257, 19968)])
def test_dense_nvfp4(m, width):
    torch.manual_seed(123)
    x = torch.randn(m, 2 * width, dtype=torch.bfloat16, device="cuda")
    x[0, :16] = 0
    scale = torch.tensor([0.875], device="cuda")
    _check(x, scale, silu_and_mul_nvfp4(x, scale))


def test_dense_dispatch_does_not_materialize_row_counts():
    from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
        silu_and_mul_fp4_quant,
    )

    scale = torch.tensor([7.125], device="cuda")
    mlp = SimpleNamespace(
        _use_dense_silu_nvfp4=True,
        _down_input_scale_inv_1d=scale,
        _masked_m_cache={},
    )
    x = torch.randn(129, 4608, dtype=torch.bfloat16, device="cuda")
    _check(x, scale, silu_and_mul_fp4_quant(mlp, x))
    assert not mlp._masked_m_cache


def test_replay_reads_current_activation_and_scale():
    x = torch.randn(129, 4608, dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor([1.0], device="cuda")
    silu_and_mul_nvfp4(x, scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = silu_and_mul_nvfp4(x, scale)
    x.normal_()
    scale.fill_(7.125)
    graph.replay()
    _check(x, scale, result)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
