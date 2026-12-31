"""Row-split accept sampling must match the full batch across ranks, and its outputs
must pass the rank-0 NCCL broadcast of SGLANG_SPEC_TP_SYNC, which rejects strided tensors."""

import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=55, stage="base-b", runner_config="2-gpu-large")

WORLD_SIZE = 2
VOCAB = 129280


# The GroupCoordinator collectives the split calls, over a raw NCCL group.
class _NcclGroup:
    def __init__(self, rank, group):
        self.world_size = WORLD_SIZE
        self.rank_in_group = rank
        self._group = group

    def all_gather_into_tensor(self, output_, input_):
        dist.all_gather_into_tensor(output_, input_, group=self._group)

    def broadcast(self, tensor, src):
        dist.broadcast(tensor, src=src, group=self._group)


def _inputs(device, bs, t, top_ps):
    g = torch.Generator(device=device).manual_seed(7)
    gamma = t - 1
    logits = torch.randn(bs * t, VOCAB, device=device, generator=g) * 2.0
    candidates = torch.randint(0, VOCAB, (bs, t), device=device, generator=g)
    # Peak each verify row on the next draft so most drafts are accepted.
    hit = torch.rand(bs, gamma, device=device, generator=g) < 0.8
    for i in range(gamma):
        rows = hit[:, i].nonzero().flatten()
        logits.view(bs, t, VOCAB)[rows, i, candidates[rows, i + 1]] += 16.0
    draft_ids = torch.cat(
        [
            candidates[:, 1:, None],
            torch.randint(0, VOCAB, (bs, gamma, 3), device=device, generator=g),
        ],
        dim=-1,
    )
    draft_probs = torch.zeros(bs, gamma, VOCAB, device=device)
    draft_probs.scatter_(
        -1,
        draft_ids,
        torch.rand(bs, gamma, 4, device=device, generator=g).softmax(-1),
    )
    sampling_info = SamplingBatchInfo(
        vocab_size=VOCAB,
        temperatures=torch.rand(bs, 1, device=device, generator=g) + 0.5,
        top_ps=torch.tensor(top_ps, device=device).repeat(bs)[:bs],
        top_ks=torch.zeros(bs, dtype=torch.int32, device=device),
        min_ps=None,
        sampling_seeds=None,
        sampling_mask_batch_indices=torch.arange(bs, device=device),
        facts=SamplingFacts(need_top_p=True, top_p_one_skips_renorm=1.0 in top_ps),
    )
    return dict(
        candidates=candidates,
        target_logits=logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
        gamma=gamma,
        verify_num_draft_tokens=t,
        cutoff_verify_lens=torch.randint(
            1, t + 1, (bs,), dtype=torch.int32, device=device, generator=g
        ),
        block_verification=True,
    )


def _run_rank(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=60),
    )
    nccl_group = dist.new_group(backend="nccl", timeout=timedelta(seconds=60))
    try:
        reset_context()
        device = torch.device("cuda", rank)
        group = _NcclGroup(rank, nccl_group)
        # bs=5 leaves rank 1 a shorter slice; bs=1 exercises an empty trailing rank.
        # A captured top_p=1 row skips the top-p renorm on whichever rank verifies it.
        for bs, top_ps in ((5, [0.9]), (1, [0.9]), (5, [0.9, 1.0])):
            kw = _inputs(device, bs=bs, t=6, top_ps=top_ps)
            # tp_size > 1 selects the deterministic top-p renorm, as on the split ranks.
            # A batch this small falls below the default threshold; split it anyway.
            with (
                get_context().override_server_args(tp_size=WORLD_SIZE),
                envs.SGLANG_OPT_DSPARK_SPLIT_ACCEPT_MIN_LOGITS.override(0),
            ):
                assert dspark_accept._split_eligible(
                    group=group,
                    sampling_info=kw["sampling_info"],
                    num_logits=kw["target_logits"].numel(),
                )
                # Each rank must advance its own RNG, but all requests must
                # match the unsplit decision broadcast from rank 0.
                torch.manual_seed(5 + rank)
                ref = [x.clone() for x in dspark_accept.accept_sampling(**kw)]
                ref_next = torch.rand(1, device=device)
                for want in ref:
                    dist.broadcast(want, src=0, group=nccl_group)
                torch.manual_seed(5 + rank)
                split = dspark_accept.AcceptSampling.execute(split_group=group, **kw)
                split_next = torch.rand(1, device=device)
            # Preserve each rank's result before TP sync can mask a mismatch.
            gathered = [x.clone() for x in split]
            for got in split:
                # The TP-sync step: GroupCoordinator.broadcast falls back to this outside graphs.
                dist.broadcast(got, src=0, group=nccl_group)
            torch.cuda.synchronize()
            assert torch.equal(split_next, ref_next)
            for before_sync, got, want in zip(gathered, split, ref):
                assert torch.equal(before_sync, want)
                assert got.dtype == want.dtype
                assert got.is_contiguous()
                assert torch.equal(got, want)
    finally:
        reset_context()
        dist.destroy_process_group(nccl_group)
        dist.destroy_process_group()


@unittest.skipIf(torch.cuda.device_count() < WORLD_SIZE, "requires two CUDA devices")
class TestDsparkAcceptRowSplitDistributed(CustomTestCase):
    def test_row_split_matches_full_batch_and_broadcasts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            mp.spawn(
                _run_rank,
                args=(os.path.join(tmp_dir, "rendezvous"),),
                nprocs=WORLD_SIZE,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
