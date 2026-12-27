# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.diffusion.layout.varlen_pack_pad_triton import (
    fused_pack_segmented_qkv,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size", [1, 2])
def test_fused_pack_segmented_qkv_strided_views_bit_exact(batch_size: int):
    torch.manual_seed(0)
    prefix_rows, main_rows, heads, head_dim = 128, 321, 24, 128
    hidden = heads * head_dim

    def qkv_views(rows):
        packed = torch.randn(
            batch_size, rows, 3 * hidden, device="cuda", dtype=torch.bfloat16
        )
        return tuple(
            t.unflatten(-1, (heads, head_dim)) for t in packed.chunk(3, dim=-1)
        )

    views = qkv_views(prefix_rows) + qkv_views(main_rows)
    assert all(not view.is_contiguous() for view in views)

    total_rows = prefix_rows + main_rows
    valid_mask = torch.ones(batch_size, total_rows, device="cuda", dtype=torch.bool)
    valid_mask[:, 37:prefix_rows] = False
    indices = (
        torch.nonzero(valid_mask.reshape(-1), as_tuple=False)
        .squeeze(-1)
        .to(torch.int32)
    )

    actual = fused_pack_segmented_qkv(*views, indices)
    expected = fused_pack_segmented_qkv(*(t.contiguous() for t in views), indices)
    for result, ref in zip(actual, expected, strict=True):
        assert torch.equal(result, ref)
