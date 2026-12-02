import sys

import pytest
import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_make_workspace,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_marlin_utils import (
    awq_marlin_quantize,
    marlin_quantize,
)

register_cuda_ci(est_time=13, stage="base-b-kernel-unit", runner_config="1-gpu-small")

MNK_FACTORS = [
    (1, 1, 1),
    (1, 4, 8),
    (13, 17, 67),
    (257, 13, 11),
]


@pytest.mark.parametrize("k_chunk", [128])
@pytest.mark.parametrize("n_chunk", [64, 256])
@pytest.mark.parametrize("quant_type", [scalar_types.uint4, scalar_types.uint4b8])
@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("mnk_factors", MNK_FACTORS)
@pytest.mark.parametrize("act_order", [False, True])
def test_gptq_marlin_gemm(
    k_chunk,
    n_chunk,
    quant_type,
    group_size,
    mnk_factors,
    act_order,
):
    m_factor, n_factor, k_factor = mnk_factors
    has_zp = quant_type in [scalar_types.uint4, scalar_types.uint8]

    size_m = m_factor
    size_k = k_chunk * k_factor
    size_n = n_chunk * n_factor

    if act_order:
        if group_size == -1:
            return
        if group_size == size_k:
            return
        if has_zp:
            return

    if size_k % group_size != 0:
        return

    a_input = torch.randn((size_m, size_k), dtype=torch.float16, device="cuda")
    b_weight = torch.randn((size_k, size_n), dtype=torch.float16, device="cuda")

    if has_zp:
        w_ref, marlin_q_w, marlin_s, marlin_zp = awq_marlin_quantize(
            b_weight, quant_type, group_size
        )
        g_idx = None
        sort_indices = None
        marlin_s2 = None
    else:
        w_ref, marlin_q_w, marlin_s, g_idx, sort_indices, _ = marlin_quantize(
            b_weight, quant_type, group_size, act_order
        )
        marlin_zp = None
        marlin_s2 = None

    workspace = marlin_make_workspace(w_ref.device)

    output = gptq_marlin_gemm(
        a_input,
        None,
        marlin_q_w,
        marlin_s,
        marlin_s2,
        marlin_zp,
        g_idx,
        sort_indices,
        workspace,
        quant_type,
        a_input.shape[0],
        b_weight.shape[1],
        a_input.shape[1],
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=False,
        is_zp_float=False,
    )

    output_ref = torch.matmul(a_input, w_ref)
    torch.cuda.synchronize()

    # JIT kernel should produce approximately correct results vs torch.matmul
    max_diff = torch.mean(torch.abs(output - output_ref)) / torch.mean(
        torch.abs(output_ref)
    )
    assert max_diff < 0.04


def test_awq_marlin_metadata_across_k_tiles():
    """Both K tiles in each AWQ group must use that group's scale and zero point."""
    size_m, size_n, size_k = 32, 2560, 4096
    group_size = 128
    rows = torch.arange(size_m, device="cuda")
    k = torch.arange(size_k, device="cuda")[:, None]
    n = torch.arange(size_n, device="cuda")[None, :]
    group = k // group_size

    # Give adjacent groups different scales and zero points. Each output row
    # selects a weight row from either the first or second 64-wide K tile.
    weights = (((k + n) % 16 - ((group + n) % 12 + 2)) * (1 + group % 5)).half()
    weights /= 16
    weight_rows = (rows // 2) * group_size + (rows % 2) * (group_size // 2)
    inputs = torch.zeros((size_m, size_k), dtype=torch.float16, device="cuda")
    inputs[rows, weight_rows] = 1

    quant_type = scalar_types.uint4
    reference, packed_weight, scales, zero_points = awq_marlin_quantize(
        weights, quant_type, group_size
    )
    output = gptq_marlin_gemm(
        inputs,
        None,
        packed_weight,
        scales,
        None,
        zero_points,
        None,
        None,
        marlin_make_workspace(inputs.device),
        quant_type,
        size_m,
        size_n,
        size_k,
        use_fp32_reduce=True,
    )

    torch.testing.assert_close(output, reference[weight_rows], atol=0.001, rtol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
