import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.dflash_ring_locs import dflash_ring_block_locs
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_rows_per_req,
)
from sglang.srt.speculative.domino_corrector import CorrectorContext
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: ROCm's CorrectorContext.verify_locs takes the one-launch kernel
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

BLOCK = 8


@pytest.mark.parametrize("dcp", [1, 8])
def test_block_locs_match_ring_locs(dcp):
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=1023, block_size=BLOCK, dcp_size=dcp
        ),
        dcp_size=dcp,
        req_to_token_rows=9,
        device="cuda",
        window_left=1023,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
    )
    req_pool_indices = torch.tensor([3, 7, 1, 8], dtype=torch.int32, device="cuda")
    prefix = torch.tensor([5000, 700, 3, 0], dtype=torch.int64, device="cuda")
    positions = (prefix.unsqueeze(1) + torch.arange(BLOCK, device="cuda")).reshape(-1)
    expected = ring.locs(req_pool_indices.repeat_interleave(BLOCK), positions)
    got = dflash_ring_block_locs(
        req_pool_indices,
        positions,
        block_size=BLOCK,
        rows_per_req=ring.rows_per_req,
        dcp_size=dcp,
    )
    assert torch.equal(got, expected)


def test_paged_block_locs_match_ring_locs():
    page = 64
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=2047, block_size=BLOCK, page_size=page
        ),
        dcp_size=1,
        req_to_token_rows=9,
        device="cuda",
        window_left=2047,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        page_size=page,
    )
    req_pool_indices = torch.tensor([3, 7, 1, 8], dtype=torch.int64, device="cuda")
    ring.min_pos[req_pool_indices] = torch.tensor(
        [4000, 0, 3, 13], dtype=torch.int32, device="cuda"
    )
    prefix = torch.tensor([5000, 700, 3, 9000], dtype=torch.int64, device="cuda")
    positions = (prefix.unsqueeze(1) + torch.arange(BLOCK, device="cuda")).reshape(-1)
    expected = ring.locs(req_pool_indices.repeat_interleave(BLOCK), positions)
    assert torch.equal(ring.block_locs(req_pool_indices, positions, BLOCK), expected)


@pytest.mark.parametrize("window", [256, 7])
def test_corrector_verify_locs_keep_the_last_committed_window(window):
    """The one-launch keep mask must equal the torch ops, ties of the window and
    the commit length included."""
    corrector = SimpleNamespace(
        context_window=window,
        blocks=[
            SimpleNamespace(
                cross_kv=SimpleNamespace(weight=torch.empty(4, 2, device="cuda"))
            )
        ],
    )
    pool = SimpleNamespace(maybe_get_custom_mem_pool=lambda: None)
    context = CorrectorContext(corrector, pool=pool, req_pool_rows=300)
    gen = torch.Generator(device="cuda").manual_seed(window)
    for bs in (1, 13, 64):
        for block in (6, 8, 16):
            for pos_dtype in (torch.int64, torch.int32):
                for len_dtype in (torch.int32, torch.int64):
                    req = torch.randint(0, 300, (bs,), generator=gen, device="cuda")
                    pos = torch.randint(
                        0, 200_000, (bs, block), generator=gen, device="cuda"
                    ).to(pos_dtype)
                    lens = torch.randint(
                        0, block + 1, (bs,), generator=gen, device="cuda"
                    ).to(len_dtype)
                    steps = torch.arange(block, device="cuda")
                    end = lens[:, None]
                    keep = (steps < end) & (steps >= end - context.ring.span)
                    locs = context.ring.locs(req[:, None], pos)
                    expected = torch.where(keep, locs, 0).flatten()
                    got = context.verify_locs(req, pos, lens)
                    assert got.dtype == expected.dtype and torch.equal(got, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
