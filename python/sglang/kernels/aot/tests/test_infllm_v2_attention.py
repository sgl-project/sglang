"""Tests for the migrated InfLLM-V2 FlashAttention API.

Reference equivalence tests compare ``sgl_kernel.infllm_v2`` against the original
``infllm_v2`` package (3rdparty/infllmv2_cuda_impl) when that package is
importable. Standalone regression tests run directly against
``sgl_kernel.infllm_v2`` without requiring the legacy package.
"""

import math

import pytest
import torch

sgl = pytest.importorskip("sgl_kernel.infllm_v2")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for InfLLM-V2 kernels"
)


def _infllm_ops_arch_supported() -> bool:
    """infllm_ops is compiled for SM 8.x, 9.0, and 12.0 only (see CMakeLists.txt)."""
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 8 or (major, minor) in ((9, 0), (12, 0))


def _assert_close(a, b, name):
    a = a.float()
    b = b.float()
    assert a.shape == b.shape, f"{name}: shape mismatch {a.shape} vs {b.shape}"
    max_diff = (a - b).abs().max().item()
    assert torch.allclose(a, b, atol=1e-2, rtol=1e-2), f"{name}: max diff {max_diff}"


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(256, 16), (64, 17)])
def test_stage1_matches_reference(head_dim, causal, seqlen_q, seqlen_k):
    ref = pytest.importorskip("infllm_v2")
    torch.manual_seed(0)
    n_heads, n_kv_heads = 32, 2
    dtype = torch.bfloat16

    q = torch.randn(n_heads, seqlen_q, head_dim, dtype=dtype, device="cuda")
    k = torch.randn(n_kv_heads, seqlen_k, head_dim, dtype=dtype, device="cuda")

    cu_seqlens_q = torch.tensor([0, seqlen_q], dtype=torch.int32, device="cuda")
    cu_seqlens_k = torch.tensor([0, seqlen_k], dtype=torch.int32, device="cuda")

    q = q.transpose(0, 1).contiguous()
    k = k.transpose(0, 1).contiguous()

    common = dict(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cu_seqlens_v=cu_seqlens_k,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=causal,
    )
    out_ref = ref.infllmv2_attn_stage1(q, k, k, **common)
    out_sgl = sgl.infllmv2_attn_stage1(q, k, k, **common)
    _assert_close(out_sgl, out_ref, "stage1")


# Backing buffer for >2^31-element backward K pointer steps (kBlockN=64, seqlen_k=65):
# stride 2^25 + 128 ensures 64 * k_row_stride = 2^31 + 8192 > INT32_MAX while keeping
# every row 16-byte aligned for cp.async across both head_dim=64 and head_dim=128.
_STRIDED_SEQLEN_K = 65
_STRIDED_K_ROW_STRIDE = (1 << 25) + 128
_STRIDED_MAX_HEAD_DIM = 128


@pytest.fixture(scope="module")
def strided_k_backing():
    if not _infllm_ops_arch_supported():
        pytest.skip("infllm_ops is compiled for SM 8.x, 9.0, and 12.0 only")
    torch.cuda.empty_cache()
    total_elems = (
        _STRIDED_SEQLEN_K - 1
    ) * _STRIDED_K_ROW_STRIDE + _STRIDED_MAX_HEAD_DIM
    needed_bytes = total_elems * 2  # bfloat16
    if torch.cuda.mem_get_info()[0] < needed_bytes + (512 << 20):
        pytest.skip("Needs ~4.5 GiB free CUDA memory for >2^31 strided K offset test")
    buf = torch.full((total_elems,), float("nan"), dtype=torch.bfloat16, device="cuda")
    yield buf
    del buf
    torch.cuda.empty_cache()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_stage1_int64_strided_k_offset(strided_k_backing, head_dim, causal):
    """Verify backward K pointer steps use 64-bit offsets when kBlockN * k_row_stride > INT32_MAX."""
    torch.manual_seed(42 + head_dim + int(causal))
    n_heads_per_group = 16
    n_kv_heads = 1
    n_heads = n_kv_heads * n_heads_per_group
    seqlen_q_orig = 2
    seqlen_q_adj = seqlen_q_orig * n_heads_per_group
    seqlen_k = _STRIDED_SEQLEN_K
    dtype = torch.bfloat16

    q = torch.randn(seqlen_q_orig, n_heads, head_dim, dtype=dtype, device="cuda") * 0.25
    k_dense = (
        torch.randn(seqlen_k, n_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.25
    )

    k_strided = torch.as_strided(
        strided_k_backing,
        size=(seqlen_k, n_kv_heads, head_dim),
        stride=(_STRIDED_K_ROW_STRIDE, head_dim, 1),
    )
    k_strided.copy_(k_dense)

    cu_seqlens_q = torch.tensor([0, seqlen_q_adj], dtype=torch.int32, device="cuda")
    cu_seqlens_k = torch.tensor([0, seqlen_k], dtype=torch.int32, device="cuda")
    common = dict(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cu_seqlens_v=cu_seqlens_k,
        max_seqlen_q=seqlen_q_adj,
        max_seqlen_k=seqlen_k,
        causal=causal,
    )

    out_dense = sgl.infllmv2_attn_stage1(q, k_dense, k_dense, **common)
    out_strided = sgl.infllmv2_attn_stage1(q, k_strided, k_strided, **common)
    torch.cuda.synchronize()

    valid_dense = out_dense[:, :, :seqlen_k]
    valid_strided = out_strided[:, :, :seqlen_k]
    assert torch.isfinite(valid_strided).all()
    assert torch.equal(valid_strided, valid_dense)

    if not causal:
        # Compare against fp32 softmax summed across the 16 query heads in the group.
        q_f = q.float().view(seqlen_q_orig, n_kv_heads, n_heads_per_group, head_dim)
        k_f = k_dense.float().permute(1, 0, 2)  # [kv_heads, seqlen_k, head_dim]
        scores = torch.einsum("qghd,gkd->gqhk", q_f, k_f) / math.sqrt(head_dim)
        ref_probs = torch.softmax(scores, dim=-1).sum(dim=2).to(dtype)
        torch.testing.assert_close(valid_strided, ref_probs, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
