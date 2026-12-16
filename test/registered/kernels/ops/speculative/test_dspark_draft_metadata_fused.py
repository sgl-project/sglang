"""DSpark draft SWA-only attention metadata in one launch: the fused kernel's SWA write
locations, block-causal SWA page indices and lengths equal the unfused chain the backend
ran before (``_init_dspark_draft_swa_metadata_in_graph``: translate + block-causal seq
lens + window gather + page indices for paged SWA, the ring's rows and indices for a
per-request ring), bit for bit, with and without the requests' ``valid_from``."""

import pytest
import torch

from sglang.kernels.ops.speculative.dspark.dspark_attn_metadata import (
    BuildBlockSeqLensCausal,
    BuildDsparkSwaPageIndices,
    BuildDsparkSwaRingIndices,
    ComputeDsparkWindowGather,
    swa_ring_rows,
)
from sglang.kernels.ops.speculative.dspark.dspark_draft_metadata_fused import (
    fused_dspark_draft_swa_metadata,
)
from sglang.srt.utils import ceil_align
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

SWA_WINDOW = 128
PAGE_INDEX_ALIGNED_SIZE = 64
SLOTS = 16
MAX_LEN = 1024
POOL = 1 << 15


def _unfused(
    *, seq_lens, req_pool, out_loc, req_to_token, full_to_swa, valid_from, ring, block
):
    """The backend's chain before the fusion (and its torch references)."""
    dev = seq_lens.device
    seq_lens_casual = BuildBlockSeqLensCausal.execute(
        seq_lens=seq_lens, block_size=block, device=dev
    )
    req_pool_rep = req_pool.repeat_interleave(block)
    if ring is not None:
        swa_out = swa_ring_rows(
            req_pool_rep, seq_lens_casual.to(torch.int64) - 1, ring
        ).to(torch.int32)
        pages, lens = BuildDsparkSwaRingIndices.execute(
            seq_lens_casual=seq_lens_casual,
            req_pool_indices_repeated=req_pool_rep,
            valid_from=valid_from,
            ring_size=ring,
            block_size=block,
            swa_window=SWA_WINDOW,
            page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
        )
        return [(swa_out, pages, lens)]
    swa_out = full_to_swa[out_loc].to(torch.int32)
    results = []
    for window_gather, page_indices in (
        (ComputeDsparkWindowGather.triton, BuildDsparkSwaPageIndices.triton),
        (ComputeDsparkWindowGather.torch, BuildDsparkSwaPageIndices.torch),
    ):
        gather = window_gather(
            seq_lens_casual=seq_lens_casual,
            req_pool_indices_repeated=req_pool_rep,
            block_size=block,
            swa_window=SWA_WINDOW,
            valid_from=valid_from,
        )
        pages, lens = page_indices(
            req_to_token=req_to_token,
            full_to_swa_mapping=full_to_swa,
            req_pool_indices_per_request=gather.req_pool_indices_per_request,
            offsets=gather.offsets,
            invalid=gather.invalid,
            out_loc=out_loc[: gather.num_q],
            context_lens=gather.context_lens,
            block_size=block,
            swa_window=SWA_WINDOW,
            page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
        )
        results.append((swa_out, pages, lens))
    return results


def _case(bs, block, seed, *, ring, valid_from_kind, short):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    req_pool = torch.randperm(SLOTS, device=dev, generator=gen)[:bs].to(torch.int64)
    hi = 2 * SWA_WINDOW if short else MAX_LEN - block - 1
    seq_lens = torch.randint(0, hi, (bs,), device=dev, generator=gen).to(torch.int64)
    seq_lens[0] = 0  # an empty context
    if bs > 1:
        seq_lens[1] = SWA_WINDOW  # exactly one window
    req_to_token = torch.randint(
        0, POOL, (SLOTS, MAX_LEN), device=dev, generator=gen, dtype=torch.int32
    )
    full_to_swa = torch.randint(
        0, 1 << 20, (POOL,), device=dev, generator=gen, dtype=torch.int64
    )
    full_to_swa[0] = -1
    out_loc = torch.randint(0, POOL, (bs * block,), device=dev, generator=gen)
    valid_from = None
    if valid_from_kind == "zeros":
        valid_from = torch.zeros(SLOTS, dtype=torch.int64, device=dev)
    elif valid_from_kind == "random":
        valid_from = torch.randint(
            0, MAX_LEN, (SLOTS,), device=dev, generator=gen, dtype=torch.int64
        )
        # one request past its valid_from by less than a window, one before it
        valid_from[req_pool[0]] = 0
        if bs > 2:
            valid_from[req_pool[2]] = max(int(seq_lens[2]) - 5, 0)
        if bs > 3:
            valid_from[req_pool[3]] = int(seq_lens[3]) + 7
    return dict(
        seq_lens=seq_lens,
        req_pool=req_pool,
        out_loc=out_loc,
        req_to_token=req_to_token,
        full_to_swa=full_to_swa,
        valid_from=valid_from,
        ring=257 if ring else None,
        block=block,
    )


@pytest.mark.parametrize("bs", [1, 2, 5, 8])
@pytest.mark.parametrize("block", [4, 7])
@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("valid_from_kind", ["none", "zeros", "random"])
@pytest.mark.parametrize("short", [False, True])
def test_fused_draft_metadata_equals_unfused(bs, block, ring, valid_from_kind, short):
    if ring and valid_from_kind == "none":
        pytest.skip("the ring always carries valid_from")
    for seed in range(3):
        c = _case(
            bs, block, seed, ring=ring, valid_from_kind=valid_from_kind, short=short
        )
        want = _unfused(**c)
        got = fused_dspark_draft_swa_metadata(
            seq_lens=c["seq_lens"],
            req_pool_indices=c["req_pool"],
            out_cache_loc=c["out_loc"],
            req_to_token=c["req_to_token"],
            full_to_swa_mapping=None if ring else c["full_to_swa"],
            valid_from=c["valid_from"],
            ring_size=c["ring"],
            block_size=block,
            swa_window=SWA_WINDOW,
            target_width=ceil_align(SWA_WINDOW + block, PAGE_INDEX_ALIGNED_SIZE),
        )
        torch.cuda.synchronize()
        for ref in want:
            for name, a, b in zip(("swa_out", "pages", "lens"), got, ref):
                assert a.dtype == b.dtype, (name, a.dtype, b.dtype)
                assert a.shape == b.shape, (name, a.shape, b.shape)
                assert torch.equal(a, b), (name, seed, (a != b).nonzero()[:8].tolist())


def test_fused_draft_metadata_in_graph():
    """Captured and replayed with new inputs, as the draft graph runs it."""
    c = _case(4, 4, 11, ring=False, valid_from_kind="random", short=False)
    args = dict(
        seq_lens=c["seq_lens"].clone(),
        req_pool_indices=c["req_pool"].clone(),
        out_cache_loc=c["out_loc"].clone(),
        req_to_token=c["req_to_token"],
        full_to_swa_mapping=c["full_to_swa"],
        valid_from=c["valid_from"],
        ring_size=None,
        block_size=4,
        swa_window=SWA_WINDOW,
        target_width=ceil_align(SWA_WINDOW + 4, PAGE_INDEX_ALIGNED_SIZE),
    )
    fused_dspark_draft_swa_metadata(**args)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_dspark_draft_swa_metadata(**args)
    d = _case(4, 4, 12, ring=False, valid_from_kind="random", short=False)
    args["seq_lens"].copy_(d["seq_lens"])
    args["req_pool_indices"].copy_(d["req_pool"])
    args["out_cache_loc"].copy_(d["out_loc"])
    graph.replay()
    torch.cuda.synchronize()
    d["req_to_token"], d["full_to_swa"], d["valid_from"] = (
        c["req_to_token"],
        c["full_to_swa"],
        c["valid_from"],
    )
    for ref in _unfused(**d):
        for a, b in zip(out, ref):
            assert torch.equal(a, b)
