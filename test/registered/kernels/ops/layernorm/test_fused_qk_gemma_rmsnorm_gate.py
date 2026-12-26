import itertools
import sys

import pytest
import torch

from sglang.srt.layers.qk_norm import (
    fused_qk_gemma_rmsnorm,
    fused_qk_gemma_rmsnorm_with_gate,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


def reference_qk_gemma_rmsnorm_with_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    head_dim: int,
    num_heads: int,
):
    """Pure-PyTorch reference: deinterleave q/gate, GemmaRMSNorm q and k."""
    seq_len = q_gate.shape[0]

    qg_3d = q_gate.view(seq_len, num_heads, 2 * head_dim)
    q = qg_3d[:, :, :head_dim].contiguous().view(-1, head_dim)
    gate = qg_3d[:, :, head_dim:].contiguous().view(-1, head_dim)

    k_flat = k.reshape(-1, head_dim)

    def gemma_rmsnorm(x, w):
        x_fp32 = x.float()
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * (var + eps).rsqrt() * (w.float() + 1.0)
        return normed.to(x.dtype)

    q_out = gemma_rmsnorm(q, q_weight)
    k_out = gemma_rmsnorm(k_flat, k_weight)

    return q_out, k_out, gate


DEVICE = "cuda"
DTYPE = torch.bfloat16

SEQ_LENS = [1, 2, 4, 7, 16, 128]
NUM_HEADS_LIST = [8, 16, 32]
NUM_KV_HEADS_LIST = [2, 4, 8]
HEAD_DIM_LIST = [64, 128]


@pytest.mark.parametrize(
    "seq_len,num_heads,num_kv_heads,head_dim",
    list(itertools.product(SEQ_LENS, NUM_HEADS_LIST, NUM_KV_HEADS_LIST, HEAD_DIM_LIST)),
)
def test_fused_qk_gemma_rmsnorm_with_gate(
    seq_len: int, num_heads: int, num_kv_heads: int, head_dim: int
):
    if num_kv_heads > num_heads:
        pytest.skip("num_kv_heads > num_heads is not a valid config")

    eps = 1e-6
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    # Split from a packed qkv: k is a strided view, as in the model.
    qkv = torch.randn(
        seq_len, q_size * 2 + kv_size + kv_size, device=DEVICE, dtype=DTYPE
    )
    q_gate, k, v = qkv.split([q_size * 2, kv_size, kv_size], dim=-1)

    q_weight = torch.randn(head_dim, device=DEVICE, dtype=DTYPE)
    k_weight = torch.randn(head_dim, device=DEVICE, dtype=DTYPE)

    q_ref, k_ref, gate_ref = reference_qk_gemma_rmsnorm_with_gate(
        q_gate, k, q_weight, k_weight, eps, head_dim, num_heads
    )

    q_out, k_out, gate_out = fused_qk_gemma_rmsnorm_with_gate(
        q_gate, k, q_weight, k_weight, eps, head_dim, num_heads
    )

    torch.testing.assert_close(q_out, q_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out, k_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gate_out, gate_ref, atol=0, rtol=0)


def _skip_without(gigabytes: float) -> None:
    free, _ = torch.cuda.mem_get_info()
    if free < gigabytes * 1e9:
        pytest.skip(
            f"needs {gigabytes:.0f} GB of free GPU memory, {free / 1e9:.1f} GB free"
        )


def test_gate_kernel_token_offset_past_int32():
    """(seq - 1) * 2 * heads * head_dim = 131087 * 16384 passes INT32_MAX: the
    last token's q, gate and k are read at int64 offsets."""
    _skip_without(12)
    seq_len, num_heads, num_kv_heads, head_dim, eps = 131088, 32, 1, 256, 1e-6
    torch.manual_seed(0)
    q_gate = torch.randn(seq_len, 2 * num_heads * head_dim, device=DEVICE, dtype=DTYPE)
    k = torch.randn(seq_len, num_kv_heads * head_dim, device=DEVICE, dtype=DTYPE)
    q_weight = torch.randn(head_dim, device=DEVICE, dtype=DTYPE)
    k_weight = torch.randn(head_dim, device=DEVICE, dtype=DTYPE)

    q_out, k_out, gate_out = fused_qk_gemma_rmsnorm_with_gate(
        q_gate, k, q_weight, k_weight, eps, head_dim, num_heads
    )
    q_ref, k_ref, gate_ref = reference_qk_gemma_rmsnorm_with_gate(
        q_gate[-1:], k[-1:], q_weight, k_weight, eps, head_dim, num_heads
    )
    torch.testing.assert_close(q_out[-num_heads:], q_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out[-num_kv_heads:], k_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gate_out[-num_heads:], gate_ref, atol=0, rtol=0)


def test_kernel_row_offset_past_int32():
    """(rows - 1) * head_dim passes INT32_MAX: the last rows of q are read,
    and of q_out written, at int64 offsets."""
    _skip_without(12)
    # 256-wide rows keep the launch under HIP's 2^32 work-item limit.
    head_dim, eps = 256, 1e-6
    rows = (1 << 23) + 16
    torch.manual_seed(0)
    q = torch.randn(rows, head_dim, device=DEVICE, dtype=DTYPE)
    k = torch.randn(4, head_dim, device=DEVICE, dtype=DTYPE)
    q_weight = torch.randn(head_dim, device=DEVICE, dtype=DTYPE)
    k_weight = torch.randn(head_dim, device=DEVICE, dtype=DTYPE)

    q_out, _ = fused_qk_gemma_rmsnorm(q, k, q_weight, k_weight, eps, head_dim)
    x = q[-4:].float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    expected = (x * (var + eps).rsqrt() * (q_weight.float() + 1.0)).to(DTYPE)
    torch.testing.assert_close(
        q_out.view(-1, head_dim)[-4:], expected, atol=1e-2, rtol=1e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
