"""The DSpark draft Markov walk on the lm_head vocab shards (draft_markov_block_on_shard)
against the whole-vocab walk (draft_markov_block): four TP ranks run as threads on one
GPU (all-gathers concatenate in rank order); every rank's tokens, noise counter and step
logits (gathered whole, or kept on the shard) must equal the whole-vocab walk's, bit for
bit."""

import sys
import threading

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

WORLD = 4
GAMMA = 6
VOCAB = 65536
RANK = 256
WIDTH = VOCAB // WORLD


class _NoSync:
    def sync(self, site, tokens):
        return tokens


class _Ranks:
    """The TP group of ``WORLD`` threads: an all-gather concatenates every rank's
    input in rank order."""

    def __init__(self):
        self.barrier = threading.Barrier(WORLD)
        self.inputs = [None] * WORLD

    def cat(self, rank, tensor):
        self.inputs[rank] = tensor
        self.barrier.wait()
        out = torch.cat(self.inputs, 0)
        self.barrier.wait()
        return out


class _RankGather:
    world_size = WORLD

    def __init__(self, ranks, rank):
        self.ranks, self.rank = ranks, rank
        self.group = self

    def gather_stacked(self, local):
        return self.ranks.cat(self.rank, local)

    def all_gather_into_tensor(self, out, inp):
        out.copy_(self.ranks.cat(self.rank, inp))


def _head(w1, w2, shard=None):
    from sglang.srt.models.dspark import VanillaMarkov

    head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).cuda()
    head.markov_w1.weight.data = w1
    head.markov_w2.weight.data = w2
    head.batch_shard = shard
    return head


def _inputs(bs, dtype, kind, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "ties":  # quarter steps: exact ties among the largest logits
        base = torch.round(torch.randn((bs, GAMMA, VOCAB), device="cuda", generator=gen) * 8) / 4
    else:
        base = torch.randn((bs, GAMMA, VOCAB), device="cuda", generator=gen) * 3
    anchor = torch.randint(0, VOCAB, (bs,), device="cuda", generator=gen)
    temps = torch.ones(bs, device="cuda")
    temps[::5] = 0.0  # argmax rows
    temps[1::7] = 0.6
    return base.to(dtype), anchor, temps


@pytest.mark.parametrize("keep_on_shard", [False, True], ids=["gathered", "on-shard"])
@pytest.mark.parametrize("kind", ["normal", "ties"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("bs", [9, 24, 64])
def test_walk_on_shard_matches_whole(bs, dtype, kind, keep_on_shard):
    from sglang.srt.models.dspark import VocabShard
    from sglang.srt.speculative.dspark_components.dspark_draft import (
        DraftNoise,
        draft_markov_block,
        draft_markov_block_on_shard,
    )

    gen = torch.Generator(device="cuda").manual_seed(bs)
    w1 = (torch.randn((VOCAB, RANK), device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    w2 = (torch.randn((VOCAB, RANK), device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
    base, anchor, temps = _inputs(bs, dtype, kind, bs + 1)
    key = 0x1234ABCD5678
    step_dtype = torch.promote_types(dtype, torch.bfloat16)
    whole_logits = torch.empty((bs, GAMMA, VOCAB), dtype=step_dtype, device="cuda")
    offset = torch.full((1,), 3, dtype=torch.int64, device="cuda")
    whole_tokens, _ = draft_markov_block(
        markov_head=_head(w1, w2), base_logits=base, anchor_tokens=anchor,
        draft_hidden=None, step_temperatures=temps,
        noise=DraftNoise(key=key, offset=offset), tp_sync=_NoSync(),
        logits_out=whole_logits,
    )  # fmt: skip
    torch.cuda.synchronize()

    ranks, outs, errors = _Ranks(), [None] * WORLD, []

    def run(rank):
        try:
            torch.cuda.set_device(base.device)
            shard = VocabShard(
                start=rank * WIDTH, width=WIDTH, gather=_RankGather(ranks, rank)
            )
            width = WIDTH if keep_on_shard else VOCAB
            logits = torch.empty((bs, GAMMA, width), dtype=step_dtype, device="cuda")
            rank_offset = torch.full((1,), 3, dtype=torch.int64, device="cuda")
            tokens = draft_markov_block_on_shard(
                markov_head=_head(w1, w2, shard),
                local_logits=base[..., rank * WIDTH : (rank + 1) * WIDTH].contiguous(),
                anchor_tokens=anchor, step_temperatures=temps,
                noise=DraftNoise(key=key, offset=rank_offset), tp_sync=_NoSync(),
                logits_out=logits,
            )  # fmt: skip
            torch.cuda.synchronize()
            outs[rank] = (tokens, logits, rank_offset)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            ranks.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(WORLD)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for rank, (tokens, logits, rank_offset) in enumerate(outs):
        assert torch.equal(tokens, whole_tokens)
        assert torch.equal(rank_offset, offset)
        expected = (
            whole_logits[..., rank * WIDTH : (rank + 1) * WIDTH]
            if keep_on_shard
            else whole_logits
        )
        assert torch.equal(logits, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
