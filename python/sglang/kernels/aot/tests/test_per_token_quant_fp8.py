# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
import torch

_is_hip = torch.version.hip is not None


def _warp_dispatch_num_tokens() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count * 16


@pytest.mark.skipif(_is_hip, reason="CUDA-only sgl_per_token_quant_fp8 op")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dispatch", ["cta", "warp"])
@pytest.mark.parametrize("hidden_dim", [1536, 1544, 1540, 2048])
@pytest.mark.parametrize("in_offset,out_offset", [(1, 0), (0, 1), (3, 1), (4, 8)])
def test_sgl_per_token_quant_fp8_unaligned_views(
    dtype: torch.dtype,
    dispatch: str,
    hidden_dim: int,
    in_offset: int,
    out_offset: int,
):
    from sgl_kernel import sgl_per_token_quant_fp8

    torch.manual_seed(0)
    num_tokens = 1 if dispatch == "cta" else _warp_dispatch_num_tokens()
    total = num_tokens * hidden_dim

    in_storage = torch.randn(total + in_offset + 4, dtype=dtype, device="cuda")
    x_unaligned = in_storage[in_offset : in_offset + total].view(num_tokens, hidden_dim)
    x_aligned = x_unaligned.clone()

    out_storage = torch.full(
        (total + out_offset + 4,), 1.0, dtype=torch.float8_e4m3fn, device="cuda"
    )
    q_unaligned = out_storage[out_offset : out_offset + total].view(
        num_tokens, hidden_dim
    )
    s_unaligned = torch.empty((num_tokens, 1), dtype=torch.float32, device="cuda")

    q_ref = torch.empty(
        (num_tokens, hidden_dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    s_ref = torch.empty((num_tokens, 1), dtype=torch.float32, device="cuda")

    sgl_per_token_quant_fp8(x_aligned, q_ref, s_ref)
    sgl_per_token_quant_fp8(x_unaligned, q_unaligned, s_unaligned)
    torch.cuda.synchronize()

    assert torch.equal(q_unaligned.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_unaligned.view(torch.uint8), s_ref.view(torch.uint8))
    if out_offset > 0:
        assert torch.all(out_storage[:out_offset].float() == 1.0)
    assert torch.all(out_storage[out_offset + total :].float() == 1.0)


@pytest.mark.skipif(_is_hip, reason="CUDA-only sgl_per_token_quant_fp8 op")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dispatch", ["cta", "warp"])
def test_sgl_per_token_quant_fp8_strided_slices(dtype: torch.dtype, dispatch: str):
    from sgl_kernel import sgl_per_token_quant_fp8

    torch.manual_seed(0)
    num_tokens = 4 if dispatch == "cta" else _warp_dispatch_num_tokens()
    hidden_dim = 1536

    base_x = torch.full(
        (num_tokens + 2, hidden_dim + 17), 99.0, dtype=dtype, device="cuda"
    )
    x_contig = torch.randn((num_tokens, hidden_dim), dtype=dtype, device="cuda")
    x_slice = base_x[1 : 1 + num_tokens, 1 : 1 + hidden_dim]
    x_slice.copy_(x_contig)

    base_q = torch.full(
        (num_tokens + 2, hidden_dim + 19), 1.0, dtype=torch.float8_e4m3fn, device="cuda"
    )
    q_slice = base_q[1 : 1 + num_tokens, 3 : 3 + hidden_dim]

    base_s = torch.full((num_tokens + 2, 3), 2.0, dtype=torch.float32, device="cuda")
    s_slice = base_s[1 : 1 + num_tokens, 1:2]

    q_ref = torch.empty(
        (num_tokens, hidden_dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    s_ref = torch.empty((num_tokens, 1), dtype=torch.float32, device="cuda")

    sgl_per_token_quant_fp8(x_contig, q_ref, s_ref)
    sgl_per_token_quant_fp8(x_slice, q_slice, s_slice)
    torch.cuda.synchronize()

    assert torch.equal(q_slice.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_slice.view(torch.uint8), s_ref.view(torch.uint8))
    assert torch.all(base_q[:1].float() == 1.0)
    assert torch.all(base_q[1 + num_tokens :].float() == 1.0)
    assert torch.all(base_q[:, :3].float() == 1.0)
    assert torch.all(base_q[:, 3 + hidden_dim :].float() == 1.0)
    assert torch.all(base_s[:, 0] == 2.0)
    assert torch.all(base_s[:, 2] == 2.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
