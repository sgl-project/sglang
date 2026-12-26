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

    prefix_packed = torch.randn(
        batch_size, prefix_rows, 3 * hidden, device="cuda", dtype=torch.bfloat16
    )
    main_packed = torch.randn(
        batch_size, main_rows, 3 * hidden, device="cuda", dtype=torch.bfloat16
    )

    qp_s, kp_s, vp_s = (
        t.unflatten(-1, (heads, head_dim)) for t in prefix_packed.chunk(3, dim=-1)
    )
    qm_s, km_s, vm_s = (
        t.unflatten(-1, (heads, head_dim)) for t in main_packed.chunk(3, dim=-1)
    )
    assert not qp_s.is_contiguous()
    assert not qm_s.is_contiguous()

    qp_c, kp_c, vp_c = (t.contiguous() for t in (qp_s, kp_s, vp_s))
    qm_c, km_c, vm_c = (t.contiguous() for t in (qm_s, km_s, vm_s))

    total_rows = prefix_rows + main_rows
    valid_mask = torch.ones(batch_size, total_rows, device="cuda", dtype=torch.bool)
    valid_mask[:, 37:prefix_rows] = False
    indices = (
        torch.nonzero(valid_mask.reshape(-1), as_tuple=False)
        .squeeze(-1)
        .to(torch.int32)
    )

    out_s = fused_pack_segmented_qkv(qp_s, kp_s, vp_s, qm_s, km_s, vm_s, indices)
    out_c = fused_pack_segmented_qkv(qp_c, kp_c, vp_c, qm_c, km_c, vm_c, indices)

    for ts, tc in zip(out_s, out_c, strict=True):
        assert torch.equal(ts, tc)
