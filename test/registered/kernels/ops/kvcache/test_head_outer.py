"""Bitwise tests for slices crossing layer, KV, page and vector boundaries."""

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.head_outer import copy_kv_head_outer
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


@pytest.mark.parametrize("page_size,n", [(1, 0), (1, 1), (1, 17), (16, 9)])
@pytest.mark.parametrize("head_bytes", [128, 256, 512])
def test_head_outer(page_size, n, head_bytes):
    torch.manual_seed(394)
    x = torch.randint(
        0, 256, (8, 32, page_size, 4, head_bytes), dtype=torch.uint8, device="cuda"
    )
    y = torch.full_like(x, 0xAB)
    pages = torch.randperm(32, device="cuda", dtype=torch.int32)[:n]

    def table(t):
        return torch.tensor(
            [r.data_ptr() for r in t], device="cuda", dtype=torch.uint64
        )

    buf = torch.empty(
        n * page_size * head_bytes * 8 * 2, dtype=torch.uint8, device="cuda"
    )
    args = dict(page_size=page_size, heads=4, head_bytes=head_bytes, count=2)
    copy_kv_head_outer(table(x), pages, buf, first=1, pack=True, **args)
    expected = x[:, pages.long(), :, 1:3, :].permute(3, 0, 1, 2, 4).contiguous()
    assert torch.equal(buf, expected.flatten())
    copy_kv_head_outer(table(y), pages, buf, first=2, pack=False, **args)
    ref = torch.full_like(y, 0xAB)
    ref[:, pages.long(), :, 2:4, :] = x[:, pages.long(), :, 1:3, :]
    assert torch.equal(y, ref)


def test_invalid_slice():
    table = torch.zeros(2, device="cuda", dtype=torch.uint64)
    pages = torch.zeros(1, device="cuda", dtype=torch.int32)
    buf = torch.zeros(32, device="cuda", dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="Invalid head slice"):
        copy_kv_head_outer(
            table,
            pages,
            buf,
            page_size=1,
            heads=1,
            head_bytes=16,
            first=1,
            count=1,
            pack=True,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
