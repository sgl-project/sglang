"""The ROCm Domino pool must list exactly the stable sort's top k, ties included."""

import pytest
import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the radix select is a ROCm wave64 kernel
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(not is_hip(), reason="ROCm kernels")


def _scores(shape, ties, seed, nan=True):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn(shape, generator=gen, device="cuda")
    if ties:
        # a few hundred distinct values: long runs of equal scores at the k-th
        scores = (scores * 16).round() / 16
    scores = scores.bfloat16()
    scores[..., 0, :5] = float("-inf")
    scores[..., 0, 9] = -0.0
    scores[..., 0, 10] = 0.0
    if nan:
        scores[..., -1, 7] = float("nan")
    return scores


def _stable_top(scores, k):
    return scores.sort(dim=-1, descending=True, stable=True).indices[:, :k]


@pytest.mark.parametrize("bs,n", [(2, 16384), (32, 16384), (1, 20480), (4, 163840)])
@pytest.mark.parametrize("ties", [False, True])
def test_pool_positions_are_the_stable_sort(bs, n, ties):
    from sglang.kernels.ops.speculative.domino_pool_hip import bf16_pool_positions

    scores = _scores((bs, n), ties, seed=bs * n)
    for k in (1, 2048, 3000):
        assert torch.equal(bf16_pool_positions(scores, k), _stable_top(scores, k))


@pytest.mark.parametrize("ties", [False, True])
def test_packed_tp_pool_is_the_full_vocabulary_pool(ties):
    """Packed per-shard picks, gathered rank-major, must give the pool and base
    logits the full vocabulary gives, the last shard's padding never picked."""
    from sglang.kernels.ops.speculative.domino_pool_hip import (
        bf16_local_topk_pack_f32,
        bf16_tp_packed_pool_ids,
        gather_owned_candidate_base,
    )

    tp, shard, vocab, steps, bs, pool = 8, 4096, 8 * 4096 - 100, 3, 4, 2048
    local_k = min(pool, shard)
    logits = _scores((steps, bs, tp * shard), ties, seed=7, nan=False)
    logits[..., vocab:] = 100.0
    packed = []
    for rank in range(tp):
        local = logits[..., rank * shard : (rank + 1) * shard].contiguous()
        num_org = min(shard, vocab - rank * shard)
        packed.append(bf16_local_topk_pack_f32(local.amax(dim=0), num_org, local_k))
    gathered = torch.cat(packed).contiguous()
    ids = bf16_tp_packed_pool_ids(
        gathered,
        tp_size=tp,
        batch_size=bs,
        local_k=local_k,
        local_vocab_size=shard,
        pool_size=pool,
    )
    expected = _stable_top(logits[..., :vocab].amax(dim=0), pool)
    assert torch.equal(ids, expected)

    base = sum(
        gather_owned_candidate_base(
            logits[..., rank * shard : (rank + 1) * shard].contiguous(),
            ids,
            org_vocab_start=rank * shard,
            num_org=min(shard, vocab - rank * shard),
        ).float()
        for rank in range(tp)
    )
    full = logits.transpose(0, 1).gather(2, ids[:, None, :].expand(-1, steps, -1))
    # one owner per candidate: the sum adds only zeros to its logit
    assert torch.equal(base, full.float())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
