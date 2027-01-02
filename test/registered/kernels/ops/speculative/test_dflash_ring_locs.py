import os
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.dflash import _prepare_dflash_draft_block_unchecked
from sglang.kernels.ops.speculative.dflash_ring_locs import dflash_ring_block_locs
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_rows_per_req,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

BLOCK = 8
DEVICE = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"


@pytest.mark.parametrize("dcp", [1, 8])
def test_block_locs_match_ring_locs(dcp):
    ring = _unpaged_ring(dcp)
    req_pool_indices = torch.tensor([3, 7, 1, 8], dtype=torch.int32, device=DEVICE)
    prefix = torch.tensor([5000, 700, 3, 0], dtype=torch.int64, device=DEVICE)
    positions = (prefix.unsqueeze(1) + torch.arange(BLOCK, device=DEVICE)).reshape(-1)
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
    ring = _paged_ring()
    req_pool_indices = torch.tensor([3, 7, 1, 8], dtype=torch.int64, device=DEVICE)
    ring.min_pos[req_pool_indices] = torch.tensor(
        [4000, 0, 3, 13], dtype=torch.int32, device=DEVICE
    )
    prefix = torch.tensor([5000, 700, 3, 9000], dtype=torch.int64, device=DEVICE)
    positions = (prefix.unsqueeze(1) + torch.arange(BLOCK, device=DEVICE)).reshape(-1)
    expected = ring.locs(req_pool_indices.repeat_interleave(BLOCK), positions)
    assert torch.equal(ring.block_locs(req_pool_indices, positions, BLOCK), expected)


def _paged_ring(page=64, block=BLOCK):
    return DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=2047, block_size=block, page_size=page
        ),
        dcp_size=1,
        req_to_token_rows=9,
        device=DEVICE,
        window_left=2047,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        page_size=page,
    )


def _unpaged_ring(dcp):
    return DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=1023, block_size=BLOCK, dcp_size=dcp
        ),
        dcp_size=dcp,
        req_to_token_rows=9,
        device=DEVICE,
        window_left=1023,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
    )


@pytest.mark.parametrize("pos_dtype", [torch.int64, torch.int32])
def test_paged_block_locs_below_the_floor(pos_dtype):
    """A block starting under its request's floor wraps like the torch formula."""
    ring = _paged_ring()
    req_pool_indices = torch.tensor([3, 7, 1], dtype=torch.int32, device=DEVICE)
    ring.min_pos[req_pool_indices] = torch.tensor(
        [5003, 0, 9], dtype=torch.int32, device=DEVICE
    )
    prefix = torch.tensor([5000, 0, 3], dtype=torch.int64, device=DEVICE)
    positions = (prefix.unsqueeze(1) + torch.arange(BLOCK, device=DEVICE)).reshape(-1)
    expected = ring.locs(req_pool_indices.repeat_interleave(BLOCK), positions)
    got = ring.block_locs(req_pool_indices, positions.to(pos_dtype), BLOCK)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("ring_kind", ["unpaged_dcp1", "unpaged_dcp8", "paged"])
def test_prepare_block_writes_the_ring_block_locs(ring_kind):
    ring = (
        _paged_ring()
        if ring_kind == "paged"
        else _unpaged_ring(dcp=8 if ring_kind == "unpaged_dcp8" else 1)
    )
    g = torch.Generator().manual_seed(0)
    req_pool_indices = torch.tensor([3, 7, 1, 8], dtype=torch.int64, device=DEVICE)
    ring.min_pos[req_pool_indices] = torch.tensor(
        [4000, 0, 3, 13], dtype=torch.int32, device=DEVICE
    )
    width = 6000
    req_to_token = torch.randint(0, 1 << 30, (9, width), generator=g).to(
        device=DEVICE, dtype=torch.int32
    )
    prefix_lens = torch.tensor([5000, 700, 3, width - 3], device=DEVICE)
    bonus_tokens = torch.tensor([11, 22, 33, 44], device=DEVICE)
    bs = int(req_pool_indices.numel())

    def prepare(**ring_kwargs):
        outs = [
            torch.full((bs, BLOCK), -1, dtype=torch.int64, device=DEVICE)
            for _ in range(3)
        ]
        _prepare_dflash_draft_block_unchecked(
            bonus_tokens=bonus_tokens,
            prefix_lens=prefix_lens,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            block_ids_out=outs[0],
            positions_out=outs[1],
            cache_loc_out=outs[2],
            mask_token_id=7,
            **ring_kwargs,
        )
        return outs

    stock = prepare()
    stock_ring = ring.block_locs(req_pool_indices, stock[1].reshape(-1), BLOCK)
    ring_locs = torch.full((bs * BLOCK,), -1, dtype=torch.int64, device=DEVICE)
    fused = prepare(**ring.prepare_block_kwargs(ring_locs))
    for a, b in zip(stock, fused):
        assert torch.equal(a, b)
    assert torch.equal(ring_locs, stock_ring)


@pytest.mark.parametrize("page", [1, 16, 64, 256])
def test_paged_ring_pack_kv_indices(page):
    ring = _paged_ring(page=page, block=16)
    reqs = torch.tensor([0, 1, 2, 3, 5], device=DEVICE)
    floors = torch.tensor([0, 0, 500, 1200, 300], dtype=torch.int32, device=DEVICE)
    ring.min_pos[reqs] = floors
    lengths = torch.tensor([10, 64, 500, 8195, 2900], dtype=torch.int32, device=DEVICE)
    relative = ring.relative_seq_lens(reqs, lengths)
    assert relative[2] == 0
    window = relative.clamp(max=2047)
    starts = relative - window
    indptr = torch.zeros(len(reqs) + 1, device=DEVICE, dtype=torch.int32)
    indptr[1:] = (window + 16).cumsum(0)
    out = torch.full((int(indptr[-1]),), -1, device=DEVICE, dtype=torch.int32)
    ring.pack_kv_indices(
        req_pool_indices=reqs, indptr=indptr, out=out, kv_start_idx=starts
    )
    _check_packed_locs(ring, reqs, indptr, starts, out)


def _check_packed_locs(ring, reqs, indptr, starts, out):
    for i, req in enumerate(reqs):
        got = out[indptr[i] : indptr[i + 1]].long()
        positions = (
            torch.arange(got.numel(), device=DEVICE) + ring.min_pos[req] + starts[i]
        )
        torch.testing.assert_close(got, ring.locs(req.expand_as(positions), positions))
        assert got.unique().numel() == got.numel()
        assert (got >= ring.sink_rows).all()


@pytest.mark.skipif(DEVICE != "cuda", reason="Requires CUDA graphs")
def test_paged_ring_pack_replay_after_rollback():
    ring = _paged_ring(block=16)
    ring.warm_pack_kv_indices()
    reqs = torch.tensor([0, 2, 4], device=DEVICE)
    indptr = torch.tensor([0, 32, 2095, 4158], dtype=torch.int32, device=DEVICE)
    starts = torch.tensor([0, 0, 512], dtype=torch.int32, device=DEVICE)
    out = torch.empty(4158, dtype=torch.int32, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ring.pack_kv_indices(
            req_pool_indices=reqs, indptr=indptr, out=out, kv_start_idx=starts
        )
    for values in ([3000, 128, 6000], [2997, 125, 5999]):
        starts.copy_(starts.new_tensor(values))
        out.fill_(-1)
        graph.replay()
        _check_packed_locs(ring, reqs, indptr, starts, out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
