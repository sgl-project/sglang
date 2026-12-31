# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
import torch

from sglang.kernels.ops.activation.silu_and_mul_nvfp4 import silu_and_mul_nvfp4
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not get_platform().is_sm120,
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
    rows = torch.arange(sf.shape[0], device=x.device)[:, None]
    blocks = torch.arange(cols // 32, device=x.device)[None, :]
    offsets = (
        ((rows // 128) * (cols // 128) + blocks // 4) * 512
        + (rows % 32) * 16
        + ((rows // 32) % 4) * 4
        + blocks % 4
    )
    expected = scales.view(torch.uint8).permute(2, 4, 0, 1, 3, 5).reshape(-1)
    assert torch.equal(sf.flatten()[offsets[:m]], expected[offsets[:m]])
    assert torch.count_nonzero(sf.flatten()[offsets[m:]]) == 0


@pytest.mark.parametrize(
    "m,width", [(1, 64), (31, 192), (127, 6656), (128, 19968), (257, 19968)]
)
def test_dense_nvfp4(m, width):
    torch.manual_seed(123)
    x = torch.randn(m, 2 * width, dtype=torch.bfloat16, device="cuda")
    x[0, :16] = 0
    scale = torch.tensor([0.875], device="cuda")
    _check(x, scale, silu_and_mul_nvfp4(x, scale))


@torch.no_grad()
def test_compressed_tensors_dense_dispatch():
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
        can_run_silu_fp4_quant_fusion,
        maybe_enable_silu_fp4_quant_fusion,
        silu_and_mul_fp4_quant,
    )
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

    fp4 = dict(num_bits=4, type="float", strategy="tensor_group", group_size=16)
    group = dict(
        targets=["Linear"], weights=fp4, input_activations=dict(fp4, dynamic=True)
    )
    config = CompressedTensorsConfig.from_config(
        {"format": "nvfp4-pack-quantized", "config_groups": {"group_0": group}}
    )
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        mlp = Qwen2MoeMLP(
            128, 2304, "silu", quant_config=config, parallel_group="replicated"
        )
    maybe_enable_silu_fp4_quant_fusion(mlp)
    down = mlp.down_proj
    down.weight_scale.zero_()
    down.weight_global_scale.fill_(1.0)
    down.input_global_scale.fill_(7.125)
    down.quant_method.process_weights_after_loading(down)
    x = torch.randn(129, 4608, dtype=torch.bfloat16, device="cuda")
    assert can_run_silu_fp4_quant_fusion(mlp, x)
    scale = torch.tensor([7.125], device="cuda")
    silu_and_mul_nvfp4(x, scale)
    # A fresh token count must be capturable without a host-to-device upload.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = silu_and_mul_fp4_quant(mlp, x)
    result[1].fill_(0xFF)
    graph.replay()
    _check(x, scale, result)


def test_replay_reads_current_activation_and_scale():
    x = torch.randn(129, 4608, dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor([1.0], device="cuda")
    silu_and_mul_nvfp4(x, scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = silu_and_mul_nvfp4(x, scale)
    x.normal_()
    scale.fill_(7.125)
    result[1].fill_(0xFF)
    graph.replay()
    _check(x, scale, result)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
