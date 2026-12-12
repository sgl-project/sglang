import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    _per_token_group_quant_8bit_raw,
    block_quant_fp8,
    create_per_token_group_quant_fp8_output_scale,
    dequant_group_fp8_to_bf16,
    fp8_dtype,
    fp8_max,
    per_tensor_quant_mla_fp8,
    per_token_group_quant_mla_deep_gemm_masked_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _has_vram_gib(required_gib: float) -> bool:
    if not torch.cuda.is_available():
        return False
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return total_gib >= required_gib


@pytest.mark.parametrize("shape", [(4, 64, 512), (3, 129, 1024), (2, 3, 64, 256)])
@pytest.mark.parametrize("scale_tma_aligned", [False, True])
def test_create_colmajor_output_scale_nd(shape, scale_tma_aligned):
    group_size = 128
    s = create_per_token_group_quant_fp8_output_scale(
        x_shape=shape,
        device="cuda",
        group_size=group_size,
        column_major_scales=True,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=False,
    )
    expected_shape = (*shape[:-1], shape[-1] // group_size)
    aligned_t = ((shape[-2] + 3) // 4 * 4) if scale_tma_aligned else shape[-2]
    assert s.shape == expected_shape
    assert s.stride(-2) == 1
    assert s.stride(-1) == aligned_t
    assert s.stride(-3) == (shape[-1] // group_size) * aligned_t


@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512),  # T < group_size (previously divided by zero)
        (4, 128, 512),  # T == group_size
        (3, 131, 1024),  # non-4-aligned T
        (2, 3, 65, 256),  # 4D batched input
    ],
)
@pytest.mark.parametrize("scale_tma_aligned", [False, True])
def test_raw_per_token_group_quant_colmajor_nd(shape, scale_tma_aligned):
    torch.manual_seed(0)
    group_size = 128
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    xq_col, xs_col = _per_token_group_quant_8bit_raw(
        x,
        group_size=group_size,
        column_major_scales=True,
        scale_tma_aligned=scale_tma_aligned,
    )
    xq_row, xs_row = _per_token_group_quant_8bit_raw(
        x,
        group_size=group_size,
        column_major_scales=False,
    )

    assert xq_col.shape == x.shape
    assert xs_col.shape == xs_row.shape
    torch.testing.assert_close(xs_col, xs_row, atol=1e-6, rtol=1e-5)
    assert torch.equal(xq_col.view(torch.uint8), xq_row.view(torch.uint8))


def test_raw_per_token_group_quant_zero_rows():
    x = torch.empty((4, 0, 512), device="cuda", dtype=torch.bfloat16)
    xq, xs = _per_token_group_quant_8bit_raw(
        x, group_size=128, column_major_scales=True, scale_tma_aligned=False
    )
    assert xq.shape == (4, 0, 512)
    assert xs.shape == (4, 0, 4)


def test_mla_deep_gemm_masked_zero_tokens_zeros_masked_m():
    # Populate caching allocator with non-zero bytes before allocating empty().
    junk = torch.full((1024,), 123456, device="cuda", dtype=torch.int32)
    del junk
    x = torch.empty((8, 0, 512), device="cuda", dtype=torch.bfloat16)
    xq, xs, masked_m, m_out, aligned_m = per_token_group_quant_mla_deep_gemm_masked_fp8(
        x, group_size=128
    )
    assert m_out == 0 and aligned_m == 0
    assert xq.shape == (8, 0, 512)
    assert xs.shape == (8, 0, 4)
    assert torch.equal(masked_m, torch.zeros(8, device="cuda", dtype=torch.int32))


def test_per_tensor_quant_mla_zero_seq():
    x = torch.empty((16, 0, 512), device="cuda", dtype=torch.bfloat16)
    xs = torch.zeros((1,), device="cuda", dtype=torch.float32)
    xq, xs_out = per_tensor_quant_mla_fp8(x, xs)
    assert xq.shape == (16, 0, 512)
    assert xs_out.item() == 0.0


@pytest.mark.skipif(not _has_vram_gib(12.0), reason="needs >= 12 GiB GPU VRAM")
def test_dequant_group_fp8_int64_offsets_above_2p31():
    m, k = 262144, 8192  # m * k == 2**31
    x = torch.full((m, k), 2.0, device="cuda", dtype=torch.bfloat16).to(fp8_dtype)
    scale = torch.full((m, k // 32), 0.5, device="cuda", dtype=torch.float32)
    out = dequant_group_fp8_to_bf16(x, scale)
    torch.testing.assert_close(
        out[0], torch.ones(k, device="cuda", dtype=torch.bfloat16)
    )
    torch.testing.assert_close(
        out[m // 2], torch.ones(k, device="cuda", dtype=torch.bfloat16)
    )
    torch.testing.assert_close(
        out[-1], torch.ones(k, device="cuda", dtype=torch.bfloat16)
    )


@pytest.mark.skipif(not _has_vram_gib(12.0), reason="needs >= 12 GiB GPU VRAM")
def test_per_tensor_quant_mla_int64_offsets_above_2p31():
    num_head, num_seq, head_size = 128, 33026, 512  # 127 * 33026 * 512 >= 2**31
    x = torch.full(
        (num_head, num_seq, head_size), 1.0, device="cuda", dtype=torch.bfloat16
    )
    x[-1, -1, :] = 4.0
    xs = torch.zeros((1,), device="cuda", dtype=torch.float32)
    xq, xs = per_tensor_quant_mla_fp8(x, xs)
    expected_scale = 4.0 / fp8_max
    assert abs(xs.item() - expected_scale) < 1e-5
    torch.testing.assert_close(
        xq[-1, -1].float() * xs.item(),
        torch.full((head_size,), 4.0, device="cuda"),
        atol=0.5,
        rtol=0.1,
    )


@pytest.mark.skipif(not _has_vram_gib(12.0), reason="needs >= 12 GiB GPU VRAM")
def test_mla_group_quant_deep_gemm_int64_offsets_above_2p31():
    b, m, k = 128, 33026, 512
    x = torch.full((b, m, k), 2.0, device="cuda", dtype=torch.bfloat16)
    x[-1, -1, :] = 8.0
    xq, xs, masked_m, m_out, aligned_m = per_token_group_quant_mla_deep_gemm_masked_fp8(
        x, group_size=128
    )
    assert m_out == m and aligned_m >= m
    assert torch.equal(masked_m, torch.full((b,), m, device="cuda", dtype=torch.int32))
    expected_s = 8.0 / fp8_max
    assert abs(xs[-1, m - 1, 0].item() - expected_s) < 1e-5
    torch.testing.assert_close(
        xq[-1, m - 1, :128].float() * xs[-1, m - 1, 0].item(),
        torch.full((128,), 8.0, device="cuda"),
        atol=0.5,
        rtol=0.1,
    )


@pytest.mark.skipif(not _has_vram_gib(12.0), reason="needs >= 12 GiB GPU VRAM")
def test_block_quant_fp8_int64_offsets_above_2p31():
    m, k = 262272, 8192  # row 262144 * 8192 == 2**31
    x = torch.full((m, k), 1.0, device="cuda", dtype=torch.bfloat16)
    x[-1, -1] = 8.0
    xq, xs = block_quant_fp8(x, (128, 128))
    expected_s = 8.0 / fp8_max
    assert abs(xs[-1, -1].item() - expected_s) < 1e-5
    assert abs(xq[-1, -1].float().item() * xs[-1, -1].item() - 8.0) < 0.5


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
