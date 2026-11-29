# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
import torch
from sgl_kernel import ggml_mul_mat_a8, ggml_mul_mat_vec_a8

GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8


def _make_q8_0_weight(n: int, k: int, device: str = "cuda"):
    """Construct packed GGML Q8_0 weights and exact FP32 reference [n, k]."""
    assert k % 32 == 0
    n_blocks = k // 32
    scales = (torch.rand((n, n_blocks), dtype=torch.float32) * 0.5 + 0.1).to(
        torch.float16
    )
    qs = torch.randint(-10, 11, (n, n_blocks, 32), dtype=torch.int8)
    packed = torch.empty((n, n_blocks, 34), dtype=torch.uint8)
    packed[:, :, :2] = scales.view(torch.uint8).reshape(n, n_blocks, 2)
    packed[:, :, 2:] = qs.view(torch.uint8)
    w_q = packed.reshape(n, n_blocks * 34).to(device).contiguous()
    w_ref = (scales.float().unsqueeze(-1) * qs.float()).reshape(n, k).to(device)
    return w_q, w_ref


def _make_q4_0_weight(n: int, k: int, device: str = "cuda"):
    """Construct packed GGML Q4_0 weights and exact FP32 reference [n, k]."""
    assert k % 32 == 0
    n_blocks = k // 32
    scales = (torch.rand((n, n_blocks), dtype=torch.float32) * 0.5 + 0.1).to(
        torch.float16
    )
    lo = torch.randint(0, 16, (n, n_blocks, 16), dtype=torch.uint8)
    hi = torch.randint(0, 16, (n, n_blocks, 16), dtype=torch.uint8)
    packed = torch.empty((n, n_blocks, 18), dtype=torch.uint8)
    packed[:, :, :2] = scales.view(torch.uint8).reshape(n, n_blocks, 2)
    packed[:, :, 2:] = lo | (hi << 4)
    w_q = packed.reshape(n, n_blocks * 18).to(device).contiguous()
    # Q4_0 stores 16 elements in low nibbles and 16 in high nibbles, offset by -8.
    quants = torch.cat([lo.to(torch.float32) - 8.0, hi.to(torch.float32) - 8.0], dim=-1)
    w_ref = (scales.float().unsqueeze(-1) * quants).reshape(n, k).to(device)
    return w_q, w_ref


def _make_activation_view(m: int, k: int, dtype: torch.dtype, view_kind: str):
    x_contig = (torch.randn((m, k), dtype=dtype, device="cuda") * 0.5).contiguous()
    if view_kind == "col_slice":
        base = torch.full((m, k + 64), 100.0, dtype=dtype, device="cuda")
        base[:, :k] = x_contig
        x_view = base[:, :k]
    elif view_kind == "unaligned_offset_slice":
        base = torch.full((m + 2, k + 37), -99.0, dtype=dtype, device="cuda")
        base[1 : 1 + m, 3 : 3 + k] = x_contig
        x_view = base[1 : 1 + m, 3 : 3 + k]
    elif view_kind == "row_step":
        base = torch.full((m * 2, k + 32), 77.0, dtype=dtype, device="cuda")
        base[::2, :k] = x_contig
        x_view = base[::2, :k]
    elif view_kind == "transposed":
        base_t = torch.full((k, m + 5), 55.0, dtype=dtype, device="cuda")
        base_t[:, :m] = x_contig.T
        x_view = base_t[:, :m].T
    elif view_kind == "broadcast_row":
        row = (torch.randn((1, k), dtype=dtype, device="cuda") * 0.5).contiguous()
        x_view = row.expand(m, k)
        x_contig = x_view.contiguous()
    else:
        raise ValueError(f"Unknown view_kind: {view_kind}")
    assert torch.equal(x_view, x_contig)
    return x_view, x_contig


@pytest.mark.parametrize("op_fn", [ggml_mul_mat_a8, ggml_mul_mat_vec_a8])
@pytest.mark.parametrize("quant_type", [GGML_TYPE_Q8_0, GGML_TYPE_Q4_0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "view_kind",
    [
        "col_slice",
        "unaligned_offset_slice",
        "row_step",
        "transposed",
        "broadcast_row",
    ],
)
@pytest.mark.parametrize("m,n,k", [(1, 32, 256), (4, 32, 256), (7, 48, 576)])
@torch.inference_mode()
def test_ggml_mul_mat_strided_activation(
    op_fn, quant_type: int, dtype: torch.dtype, view_kind: str, m: int, n: int, k: int
):
    torch.manual_seed(0)
    if quant_type == GGML_TYPE_Q8_0:
        w_q, w_ref = _make_q8_0_weight(n, k)
    else:
        w_q, w_ref = _make_q4_0_weight(n, k)

    x_strided, x_contig = _make_activation_view(m, k, dtype, view_kind)

    out_contig = op_fn(w_q, x_contig, quant_type, n)
    out_strided = op_fn(w_q, x_strided, quant_type, n)

    # Identical logical activations must produce bit-identical GEMM/GEMV outputs.
    assert torch.equal(
        out_strided.view(torch.uint8), out_contig.view(torch.uint8)
    ), f"Mismatch between strided ({view_kind}) and contiguous outputs"

    ref = (x_contig.float() @ w_ref.T).to(dtype)
    atol = 1.5 if dtype == torch.bfloat16 else 1.0
    rtol = 2e-1 if dtype == torch.bfloat16 else 1e-1
    torch.testing.assert_close(out_strided, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("op_fn", [ggml_mul_mat_a8, ggml_mul_mat_vec_a8])
@torch.inference_mode()
def test_ggml_mul_mat_empty_batch_and_validation(op_fn):
    torch.manual_seed(0)
    n, k = 32, 256
    w_q, _ = _make_q8_0_weight(n, k)

    x_empty = torch.empty((0, k), dtype=torch.float16, device="cuda")
    out_empty = op_fn(w_q, x_empty, GGML_TYPE_Q8_0, n)
    assert out_empty.shape == (0, n)
    assert out_empty.dtype == torch.float16

    w_non_contig = torch.empty(
        (n, w_q.shape[1] + 16), dtype=torch.uint8, device="cuda"
    )[:, : w_q.shape[1]]
    w_non_contig.copy_(w_q)
    x = torch.randn((2, k), dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError, match="W must be contiguous"):
        op_fn(w_non_contig, x, GGML_TYPE_Q8_0, n)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
