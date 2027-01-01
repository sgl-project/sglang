"""The unified pool's page copy, zero and bind-and-zero kernels cover pages
larger than CUDA's grid-Y limit of 65535 blocks, such as a request entry that
holds many layers' verify scratch."""

import sys

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.copy_pages import _BLOCK, copy_pages, page_blocks
from sglang.kernels.ops.kvcache.zero_pages import bind_zero_pages, zero_pages
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

# More than 65535 blocks of 2048 words, plus a partial block.
PAGE_WORDS = (65535 + 3) * _BLOCK + 5
PAGE_BYTES = PAGE_WORDS * 8
NUM_PAGES = 3


@pytest.fixture
def raw():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.mem_get_info()[0] < 2 * NUM_PAGES * PAGE_BYTES:
        pytest.skip("needs free device memory for three 1 GiB pages and a copy")
    raw = torch.empty(NUM_PAGES * PAGE_BYTES, dtype=torch.uint8, device="cuda")
    raw.view(torch.int64).random_()
    return raw


def _pages(raw):
    return raw.view(torch.int64).view(NUM_PAGES, PAGE_WORDS)


def test_copy_pages(raw):
    pages = _pages(raw)
    expected = pages.clone()
    expected[2] = expected[0]
    ids = torch.tensor([2, 1], device="cuda")
    # The 1 -> 1 pair copies nothing.
    copy_pages(raw, ids, torch.tensor([0, 1], device="cuda"), NUM_PAGES, PAGE_BYTES)
    assert torch.equal(pages, expected)


def test_zero_pages(raw):
    pages = _pages(raw)
    expected = pages.clone()
    expected[1] = 0
    zero_pages(raw, torch.tensor([1], device="cuda"), NUM_PAGES, PAGE_BYTES)
    assert torch.equal(pages, expected)


def test_bind_zero_pages(raw):
    pages = _pages(raw)
    expected = pages.clone()
    expected[1:] = 0
    v2p = torch.full((4,), -1, dtype=torch.int64, device="cuda")
    p2v = torch.full((NUM_PAGES,), -1, dtype=torch.int64, device="cuda")
    out = bind_zero_pages(
        raw,
        torch.tensor([3, 0], device="cuda"),
        v2p,
        p2v,
        num_pages=NUM_PAGES,
        page_bytes=PAGE_BYTES,
        start_page=1,
    )
    assert out.tolist() == [1, 2]
    assert v2p.tolist() == [2, -1, -1, 1]
    assert p2v.tolist() == [-1, 3, 0]
    assert torch.equal(pages, expected)


@triton.jit
def _page_blocks_probe(page_words, out, BLOCK: tl.constexpr):
    tl.store(out, page_blocks(page_words, BLOCK))


@pytest.mark.parametrize(
    "page_words", [1, _BLOCK, 2**31 - _BLOCK - 1, 2**31 - 1024, 2**31 - 1, 2**31 + 5]
)
def test_page_blocks_do_not_wrap_near_int32(page_words):
    """The block count the kernels loop to stays exact for pages within one
    block of 2**31 words, where a 32-bit ``cdiv`` wraps negative and every
    kernel would silently skip its page (a 16 GiB page, too large to test
    directly)."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    out = torch.zeros(1, dtype=torch.int64, device="cuda")
    _page_blocks_probe[(1,)](page_words, out, BLOCK=_BLOCK)
    assert out.item() == -(-page_words // _BLOCK)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
