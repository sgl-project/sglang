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


def test_gptq_marlin_gemm_group_spans_two_k_tiles():
    """Identical calls are bit-identical and accurate when a quantization group spans two K tiles."""
    # M > 16 selects 64-wide K tiles, so a group of 128 spans two tiles;
    # K and N give each threadblock more tiles of one column slice than the 4 pipeline stages.
    size_m, size_k, size_n, group_size = 32, 2560, 9728, 128
    quant_type = scalar_types.uint4

    torch.manual_seed(0)
    a_input = torch.randn((size_m, size_k), dtype=torch.float16, device="cuda")
    b_weight = torch.randn((size_k, size_n), dtype=torch.float16, device="cuda")
    w_ref, marlin_q_w, marlin_s, marlin_zp = awq_marlin_quantize(
        b_weight, quant_type, group_size
    )
    workspace = marlin_make_workspace(w_ref.device)

    outputs = [
        gptq_marlin_gemm(
            a=a_input,
            c=None,
            b_q_weight=marlin_q_w,
            b_scales=marlin_s,
            global_scale=None,
            b_zeros=marlin_zp,
            g_idx=None,
            perm=None,
            workspace=workspace,
            b_q_type=quant_type,
            size_m=size_m,
            size_n=size_n,
            size_k=size_k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
        )
        for _ in range(8)
    ]
    torch.cuda.synchronize()

    for output in outputs[1:]:
        assert torch.equal(output, outputs[0])

    output_ref = torch.matmul(a_input.double(), w_ref.double())
    max_err = (outputs[0].double() - output_ref).abs().max() / output_ref.abs().max()
    # Measured on an RTX 4090: 3e-4 when correct, 2e-2 or more when a stale scale is used.
    assert max_err < 0.005


def test_gptq_marlin_gemm_batch_invariant():
    """With batch_invariant=True a row has the same bits at every batch size and position."""
    size_k, size_n, group_size = 2560, 9728, 128
    quant_type = scalar_types.uint4
    max_m = 200

    torch.manual_seed(0)
    a_input = torch.randn((max_m, size_k), dtype=torch.float16, device="cuda")
    b_weight = torch.randn((size_k, size_n), dtype=torch.float16, device="cuda")
    w_ref, marlin_q_w, marlin_s, marlin_zp = awq_marlin_quantize(
        b_weight, quant_type, group_size
    )
    workspace = marlin_make_workspace(w_ref.device)

    def gemm(a):
        return gptq_marlin_gemm(
            a=a,
            c=None,
            b_q_weight=marlin_q_w,
            b_scales=marlin_s,
            global_scale=None,
            b_zeros=marlin_zp,
            g_idx=None,
            perm=None,
            workspace=workspace,
            b_q_type=quant_type,
            size_m=a.shape[0],
            size_n=size_n,
            size_k=size_k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            batch_invariant=True,
        )

    alone = torch.cat([gemm(a_input[i : i + 1]) for i in range(max_m)])

    # The default launch changes its tiling at 17 rows and at 128, 192, ... rows;
    # 65 and 200 also leave a remainder that is launched separately.
    for size_m in (16, 17, 64, 65, 128, max_m):
        assert torch.equal(gemm(a_input[:size_m]), alone[:size_m])
    assert torch.equal(gemm(a_input.flip(0)).flip(0), alone)

    output_ref = torch.matmul(a_input.double(), w_ref.double())
    max_err = (alone.double() - output_ref).abs().max() / output_ref.abs().max()
    assert max_err < 0.005


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
