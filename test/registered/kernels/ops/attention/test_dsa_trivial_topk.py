"""trivial_topk_transform: the top-k transform of rows that fit the budget, no scores read.

Checked against a torch reference in all three output modes, and bit for bit against
the legacy sgl_kernel transform it replaces on the DSA short-sequence path.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.trivial_topk import trivial_topk_transform
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

DEVICE = "cuda"
I32 = dict(dtype=torch.int32, device=DEVICE)


def _reference(lengths, topk, offsets=None, page_table=None, row_batch=None, ps=1):
    cols = torch.arange(topk, **I32)
    num_valid = lengths.clamp(max=topk).unsqueeze(1)
    value = cols.unsqueeze(0).expand(lengths.shape[0], -1)
    if offsets is not None:
        value = value + offsets.unsqueeze(1)
    if page_table is not None:
        rows = (
            torch.arange(lengths.shape[0], device=DEVICE)
            if row_batch is None
            else row_batch.long()
        )
        safe = value.clamp(max=page_table.shape[1] * ps - 1).long()
        pages = page_table[rows.unsqueeze(1), safe // ps]
        value = pages * ps + (safe % ps).int()
    return torch.where(cols.unsqueeze(0) < num_valid, value, -1).int()


@pytest.mark.parametrize("topk", [512, 2048, 300])
def test_raw_and_offsets(topk):
    lengths = torch.tensor([0, 1, 7, topk - 1, topk, topk + 5, -3], **I32)
    torch.testing.assert_close(
        trivial_topk_transform(lengths, topk), _reference(lengths, topk), rtol=0, atol=0
    )
    offsets = torch.tensor([0, 10, 4096, 3, 77, 9, 1], **I32)
    torch.testing.assert_close(
        trivial_topk_transform(lengths, topk, offsets=offsets),
        _reference(lengths, topk, offsets=offsets),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("with_row_batch", [False, True])
def test_paged(page_size, with_row_batch):
    topk = 2048
    gen = torch.Generator(device="cpu").manual_seed(0)
    num_req, pages = 3, topk // page_size
    page_table = torch.randperm(num_req * pages * 2, generator=gen)[: num_req * pages]
    page_table = page_table.view(num_req, pages).to(**I32)
    if with_row_batch:
        row_batch = torch.tensor([0, 0, 1, 1, 1, 2], **I32)
        lengths = torch.tensor([1, 2, 100, 101, 102, topk], **I32)
    else:
        row_batch = None
        lengths = torch.tensor([5, 0, topk], **I32)
    out = trivial_topk_transform(
        lengths, topk, page_table=page_table, row_batch=row_batch, page_size=page_size
    )
    ref = _reference(
        lengths, topk, page_table=page_table, row_batch=row_batch, ps=page_size
    )
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_matches_legacy_extend_transform():
    """The DSA extend rows the legacy fused transform took: page_size=1 table,
    rows mapped to requests by cu_seqlens_q, every row length <= topk."""
    sgl_kernel = pytest.importorskip("sgl_kernel")
    topk, page_size = 2048, 64
    q_lens = [3, 1, 4]
    kv_lens = [10, 2048, 700]
    num_pages = topk // page_size
    gen = torch.Generator(device="cpu").manual_seed(1)
    real_page_table = torch.randperm(len(q_lens) * num_pages * 2, generator=gen)
    real_page_table = real_page_table[: len(q_lens) * num_pages].view(len(q_lens), -1)
    real_page_table = real_page_table.to(**I32)
    pos = torch.arange(topk, **I32)
    page_table_1 = real_page_table[:, pos // page_size] * page_size + pos % page_size
    lengths = torch.cat(
        [torch.arange(kv - q + 1, kv + 1, **I32) for q, kv in zip(q_lens, kv_lens)]
    )
    row_batch = torch.cat([torch.full((q,), b, **I32) for b, q in enumerate(q_lens)])
    cu_seqlens_q = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], **I32)

    legacy = sgl_kernel.fast_topk_transform_fused(
        score=torch.zeros(lengths.shape[0], topk, dtype=torch.float32, device=DEVICE),
        lengths=lengths,
        page_table_size_1=page_table_1,
        cu_seqlens_q=cu_seqlens_q,
        topk=topk,
    )
    out = trivial_topk_transform(
        lengths,
        topk,
        page_table=real_page_table,
        row_batch=row_batch,
        page_size=page_size,
    )
    torch.testing.assert_close(out, legacy, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
