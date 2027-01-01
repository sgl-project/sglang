"""GPU coverage of the SHM payload built by common PD staging kernels."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


@pytest.mark.parametrize("page_size,n", [(1, 0), (1, 1), (1, 17), (16, 9)])
@pytest.mark.parametrize("head_bytes", [128, 256, 512])
def test_shm_payload(page_size, n, head_bytes):
    """Pin the v2 wire order and verify writes to only the selected heads."""
    from sglang.srt.disaggregation.shm.pages import Pages

    def pages_for(pool):
        return Pages(
            SimpleNamespace(
                kv_data_ptrs=[row.data_ptr() for row in pool],
                kv_data_lens=[row.nbytes for row in pool],
                kv_item_lens=[row[0].nbytes for row in pool],
                kv_head_num=4,
                total_kv_head_num=4,
                page_size=page_size,
                gpu_id=0,
            ),
            tp=1,
        )

    src = torch.randint(
        0, 256, (8, 32, page_size, 4, head_bytes), device="cuda:0", dtype=torch.uint8
    )
    dst = torch.full_like(src, 0xAB)
    p, d = pages_for(src), pages_for(dst)
    ids = np.random.default_rng(57513).permutation(32)[:n].astype(np.int32)
    idx = torch.as_tensor(ids, device=src.device, dtype=torch.int64)
    p.pack(ids)
    size = n * p.stride
    expected = src[:, idx].permute(3, 0, 1, 2, 4).contiguous()
    assert torch.equal(p.buffer[:size], expected.flatten())

    # A single sending rank transfers a strict subset to this destination.
    block = n * p.bytes_per_head
    d.buffer[: 2 * block].copy_(p.buffer[block : 3 * block])
    d.unpack(ids, 2, 2)
    ref = torch.full_like(src, 0xAB)
    ref[:, idx, :, 2:4] = src[:, idx, :, 1:3]
    assert torch.equal(ref, dst)
    with pytest.raises(ValueError, match="head interval"):
        d.unpack(ids, 3, 2)
    with pytest.raises(ValueError, match="page index"):
        p.pack(np.array([32], dtype=np.int32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
