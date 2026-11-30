"""Compare single- and multi-backend metadata copies with PyTorch references."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=100, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=100, stage="base-a-jit-kernel-unit", runner_config="amd")

# =============================================================================
# Helper Functions
# =============================================================================


def _cu_seqlens(lengths, size, **opts):
    result = torch.zeros(size + 1, **opts)
    result[1:] = torch.cumsum(lengths, dim=0)
    return result


def _source_tensors(bs, max_len, size, has_page_table_1=True, **opts):
    cache_seqlens = torch.randint(1, max_len, (bs,), **opts)
    return {
        "cache_seqlens": cache_seqlens,
        "cu_seqlens_k": _cu_seqlens(cache_seqlens, bs, **opts),
        "page_indices": (
            torch.randint(0, 1000, (bs, max_len), **opts) if has_page_table_1 else None
        ),
        "dsa_cache_seqlens": torch.randint(1, max_len, (size,), **opts),
    }


def create_test_metadata(
    bs: int,
    max_len: int,
    max_seqlen_k: int,
    seqlens_expanded_size: int,
    has_page_table_1: bool = True,
    has_real_page_table: bool = False,
    has_flashmla: bool = False,
    device: str = "cuda",
):
    """Create test metadata tensors matching DSA backend structure."""
    size = seqlens_expanded_size
    opts = dict(dtype=torch.int32, device=device)
    src = _source_tensors(bs, max_len, size, has_page_table_1=has_page_table_1, **opts)
    src["seqlens_expanded"] = torch.randint(1, max_seqlen_k, (size,), **opts)
    src["dsa_cu_seqlens_k"] = _cu_seqlens(src["dsa_cache_seqlens"], size, **opts)
    dst = {
        "cache_seqlens": torch.zeros(bs, **opts),
        "cu_seqlens_k": torch.zeros(bs + 1, **opts),
        "page_table_1": (
            torch.zeros((bs, max_len + 16), **opts) if has_page_table_1 else None
        ),
        "dsa_cache_seqlens": torch.zeros(size, **opts),
        "dsa_seqlens_expanded": torch.zeros(size, **opts),
        "dsa_cu_seqlens_k": torch.zeros(size + 1, **opts),
    }

    src["real_page_table"] = dst["real_page_table"] = None
    if has_real_page_table:
        cols = max_len // 2
        src["real_page_table"] = torch.randint(0, 1000, (bs, cols), **opts)
        dst["real_page_table"] = torch.zeros((bs, cols + 8), **opts)

    src["flashmla_num_splits"] = dst["flashmla_num_splits"] = None
    src["flashmla_metadata"] = dst["flashmla_metadata"] = None
    if has_flashmla:
        src["flashmla_num_splits"] = torch.randint(1, 10, (size + 1,), **opts)
        dst["flashmla_num_splits"] = torch.zeros(size + 1, **opts)
        src["flashmla_metadata"] = torch.randint(0, 100, (128,), **opts)
        dst["flashmla_metadata"] = torch.zeros(128, **opts)
    return {"src": src, "dst": dst}


def reference_copy_decode(src, dst, max_len):
    """Reference implementation: individual .copy_() for DECODE mode."""
    bs = src["cache_seqlens"].shape[0]
    dst["cache_seqlens"].copy_(src["cache_seqlens"])
    dst["cu_seqlens_k"][1:].copy_(src["cu_seqlens_k"][1:])
    if src["page_indices"] is not None:
        dst["page_table_1"][:, :max_len].copy_(src["page_indices"])
    dst["dsa_cache_seqlens"].copy_(src["dsa_cache_seqlens"])
    dst["dsa_cu_seqlens_k"][1 : bs + 1].copy_(src["dsa_cu_seqlens_k"][1 : bs + 1])

    if src["real_page_table"] is not None:
        rows, cols = src["real_page_table"].shape
        dst["real_page_table"][:rows, :cols].copy_(src["real_page_table"])

    if src["flashmla_num_splits"] is not None:
        flashmla_size = bs + 1
        dst["flashmla_num_splits"][:flashmla_size].copy_(
            src["flashmla_num_splits"][:flashmla_size]
        )

    if src["flashmla_metadata"] is not None:
        dst["flashmla_metadata"].copy_(src["flashmla_metadata"])


# =============================================================================
# Single-Backend Kernel Tests
# =============================================================================


@pytest.mark.parametrize(
    "bs,has_page_table_1,has_real_page_table,has_flashmla",
    [
        (bs, True, page, mla)
        for bs in (1, 2, 4, 8)
        for page in (False, True)
        for mla in (False, True)
    ]
    + [
        (16, True, True, True),
        (32, True, True, True),
        (4, False, True, True),
        (16, False, True, False),
    ],
)
def test_fused_metadata_copy(bs, has_page_table_1, has_real_page_table, has_flashmla):
    """Test fused metadata copy kernel against reference implementation."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from sglang.kernels.ops.attention.dsa.fused_metadata_copy import (
        fused_metadata_copy_cuda,
    )

    forward_mode = 0  # DECODE
    max_len = 128
    max_seqlen_k = 256
    seqlens_expanded_size = bs

    # Create test data
    data = create_test_metadata(
        bs=bs,
        max_len=max_len,
        max_seqlen_k=max_seqlen_k,
        seqlens_expanded_size=seqlens_expanded_size,
        has_page_table_1=has_page_table_1,
        has_real_page_table=has_real_page_table,
        has_flashmla=has_flashmla,
    )

    # Create separate destination tensors for reference and fused kernel
    dst_ref = {k: v.clone() if v is not None else None for k, v in data["dst"].items()}
    dst_fused = {
        k: v.clone() if v is not None else None for k, v in data["dst"].items()
    }

    reference_copy_decode(data["src"], dst_ref, max_len)

    # Run fused kernel
    fused_metadata_copy_cuda(
        data["src"]["cache_seqlens"],
        data["src"]["cu_seqlens_k"],
        data["src"]["page_indices"],
        data["src"]["dsa_cache_seqlens"],
        data["src"]["seqlens_expanded"],
        data["src"]["dsa_cu_seqlens_k"],
        data["src"]["real_page_table"],
        data["src"]["flashmla_num_splits"],
        data["src"]["flashmla_metadata"],
        dst_fused["cache_seqlens"],
        dst_fused["cu_seqlens_k"],
        dst_fused["page_table_1"],
        dst_fused["dsa_cache_seqlens"],
        dst_fused["dsa_seqlens_expanded"],
        dst_fused["dsa_cu_seqlens_k"],
        dst_fused["real_page_table"],
        dst_fused["flashmla_num_splits"],
        dst_fused["flashmla_metadata"],
        forward_mode,
        bs,
        max_len,
        max_seqlen_k,
        seqlens_expanded_size,
    )

    for key, expected in dst_ref.items():
        if expected is not None:
            torch.testing.assert_close(
                dst_fused[key], expected, rtol=0, atol=0, msg=key
            )


# =============================================================================
# Multi-Backend Kernel Tests
# =============================================================================


def create_test_metadata_multi(
    bs: int,
    max_len: int,
    seqlens_expanded_size: int,
    has_page_table_1: bool = True,
    has_real_page_table: bool = False,
    has_flashmla: bool = False,
    device: str = "cuda",
):
    """Create test metadata tensors for multi-backend testing."""
    size = seqlens_expanded_size
    opts = dict(dtype=torch.int32, device=device)
    src = _source_tensors(bs, max_len, size, has_page_table_1=has_page_table_1, **opts)
    src["dsa_cu_seqlens_k"] = _cu_seqlens(src["dsa_cache_seqlens"], size, **opts)
    src["real_page_table"] = None
    if has_real_page_table:
        src["real_page_table"] = torch.randint(0, 1000, (bs, max_len // 2), **opts)
    src["flashmla_num_splits"] = src["flashmla_metadata"] = None
    if has_flashmla:
        src["flashmla_num_splits"] = torch.randint(1, 10, (size + 1,), **opts)
        src["flashmla_metadata"] = torch.randint(0, 100, (128,), **opts)

    def create_dst_tensors():
        dst = {
            "cache_seqlens_int32": torch.zeros(bs, **opts),
            "cu_seqlens_k": torch.zeros(bs + 1, **opts),
            "page_table_1": (
                torch.zeros((bs, max_len + 16), **opts) if has_page_table_1 else None
            ),
            "dsa_cache_seqlens_int32": torch.zeros(size, **opts),
            "dsa_cu_seqlens_k": torch.zeros(size + 1, **opts),
            "real_page_table": None,
            "flashmla_num_splits": None,
            "flashmla_metadata": None,
        }
        if has_real_page_table:
            dst["real_page_table"] = torch.zeros((bs, max_len // 2 + 8), **opts)
        if has_flashmla:
            dst["flashmla_num_splits"] = torch.zeros(size + 1, **opts)
            dst["flashmla_metadata"] = torch.zeros(128, **opts)
        return dst

    return {
        "src": src,
        "dst0": create_dst_tensors(),
        "dst1": create_dst_tensors(),
        "dst2": create_dst_tensors(),
    }


def _backend_tensors(dst):
    return (
        dst["cache_seqlens_int32"],
        dst["cu_seqlens_k"],
        dst["page_table_1"],
        dst["dsa_cache_seqlens_int32"],
        dst["dsa_cu_seqlens_k"],
        dst["real_page_table"],
        dst["flashmla_num_splits"],
        dst["flashmla_metadata"],
    )


def reference_copy_for_loop(src, dst_list, bs, max_len):
    """Reference implementation: for-loop calling copy for each backend."""
    for dst in dst_list:
        # Simulate what init_forward_metadata_replay_cuda_graph_from_precomputed does
        dst["cache_seqlens_int32"].copy_(src["cache_seqlens"])
        dst["cu_seqlens_k"][1:].copy_(src["cu_seqlens_k"][1:])
        if src["page_indices"] is not None:
            dst["page_table_1"][:, :max_len].copy_(src["page_indices"])
        dst["dsa_cache_seqlens_int32"].copy_(src["dsa_cache_seqlens"])
        dst["dsa_cu_seqlens_k"][1 : bs + 1].copy_(src["dsa_cu_seqlens_k"][1 : bs + 1])

        if src["real_page_table"] is not None:
            rows, cols = src["real_page_table"].shape
            dst["real_page_table"][:rows, :cols].copy_(src["real_page_table"])

        if src["flashmla_num_splits"] is not None:
            flashmla_size = bs + 1
            dst["flashmla_num_splits"][:flashmla_size].copy_(
                src["flashmla_num_splits"][:flashmla_size]
            )

        if src["flashmla_metadata"] is not None:
            dst["flashmla_metadata"].copy_(src["flashmla_metadata"])


@pytest.mark.parametrize(
    "bs,has_page_table_1,has_real_page_table,has_flashmla",
    [
        (bs, True, page, mla)
        for bs in (1, 2, 4, 8, 16)
        for page in (False, True)
        for mla in (False, True)
    ]
    + [
        (32, True, True, True),
        (64, True, True, True),
        (4, False, True, True),
        (32, False, True, False),
    ],
)
def test_fused_metadata_copy_multi(
    bs, has_page_table_1, has_real_page_table, has_flashmla
):
    """Test fused multi-backend metadata copy kernel against for-loop version."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from sglang.kernels.ops.attention.dsa.fused_metadata_copy import (
        fused_metadata_copy_multi_cuda,
    )

    max_len = 128
    seqlens_expanded_size = bs

    # Create test data
    data = create_test_metadata_multi(
        bs=bs,
        max_len=max_len,
        seqlens_expanded_size=seqlens_expanded_size,
        has_page_table_1=has_page_table_1,
        has_real_page_table=has_real_page_table,
        has_flashmla=has_flashmla,
    )

    dst_ref = [
        {k: v.clone() if v is not None else None for k, v in data[f"dst{i}"].items()}
        for i in range(3)
    ]
    dst_fused = [
        {k: v.clone() if v is not None else None for k, v in data[f"dst{i}"].items()}
        for i in range(3)
    ]
    reference_copy_for_loop(data["src"], dst_ref, bs, max_len)

    fused_metadata_copy_multi_cuda(
        # Source tensors
        data["src"]["cache_seqlens"],
        data["src"]["cu_seqlens_k"],
        data["src"]["page_indices"],
        data["src"]["dsa_cache_seqlens"],
        data["src"]["dsa_cu_seqlens_k"],
        data["src"]["real_page_table"],
        data["src"]["flashmla_num_splits"],
        data["src"]["flashmla_metadata"],
        *_backend_tensors(dst_fused[0]),
        *_backend_tensors(dst_fused[1]),
        *_backend_tensors(dst_fused[2]),
        # Parameters
        bs,
        max_len,
        seqlens_expanded_size,
    )
    for backend_idx, (expected, actual) in enumerate(zip(dst_ref, dst_fused)):
        for key, tensor in expected.items():
            if tensor is not None:
                torch.testing.assert_close(
                    actual[key],
                    tensor,
                    rtol=0,
                    atol=0,
                    msg=f"Backend {backend_idx} {key}",
                )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
