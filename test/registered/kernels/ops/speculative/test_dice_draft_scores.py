import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dice import dice_draft_scores
from sglang.srt.layers.sampler import multinomial_with_seed
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _inputs(num_reqs: int, rows_per_req: int, vocab_size: int, *, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = num_reqs * rows_per_req
    logits = 3 * torch.randn(rows, vocab_size, device="cuda", generator=g)
    seeds = torch.randint(0, 2**62, (num_reqs,), device="cuda", generator=g)
    positions = torch.randint(0, 2**20, (rows,), device="cuda", generator=g)
    return logits, seeds, positions


def _scores(
    logits, seeds, positions, *, rows_per_req=1, top_k=TOP_K_ALL, token_ids=None
):
    num_reqs = seeds.numel()
    return dice_draft_scores(
        logits,
        seeds=seeds,
        positions=positions,
        temperatures=torch.ones((num_reqs, 1), device="cuda"),
        top_ks=torch.full((num_reqs,), top_k, dtype=torch.int32, device="cuda"),
        token_ids=token_ids,
        rows_per_req=rows_per_req,
        alpha=1.0,
        sigma=1.0,
    )


@pytest.mark.parametrize("vocab_size", [32000, 128256])
def test_top_child_is_the_verifier_token(vocab_size) -> None:
    """A drafter equal to the target proposes the token the seeded verifier commits.

    Guards the noise the draft hashes against multinomial_with_seed's: a mismatch
    keeps DICE lossless but silently removes its gain.
    """
    logits, seeds, positions = _inputs(8, 4, vocab_size)
    top = _scores(logits, seeds, positions, rows_per_req=4).argmax(dim=-1)
    target = multinomial_with_seed(
        torch.log_softmax(logits, dim=-1), seeds.repeat_interleave(4), positions
    ).view(-1)
    torch.testing.assert_close(top, target)


def test_draft_vocab_hashes_target_ids() -> None:
    """A reduced draft vocabulary (EAGLE-3 hot tokens) draws the noise of target ids."""
    target_vocab, draft_vocab = 128256, 32000
    logits, seeds, positions = _inputs(16, 1, draft_vocab, seed=1)
    g = torch.Generator(device="cuda").manual_seed(1)
    token_ids = torch.randperm(target_vocab, device="cuda", generator=g)[:draft_vocab]
    top = _scores(logits, seeds, positions, token_ids=token_ids).argmax(dim=-1)
    target_logprobs = torch.full(
        (16, target_vocab), float("-inf"), device="cuda"
    ).index_copy_(1, token_ids, torch.log_softmax(logits, dim=-1))
    target = multinomial_with_seed(target_logprobs, seeds, positions).view(-1)
    torch.testing.assert_close(token_ids[top], target)


def test_greedy_rows_keep_the_draft_order() -> None:
    """top_k <= 1 rows rank children by the draft probabilities alone."""
    logits, seeds, positions = _inputs(4, 10, 32000, seed=2)
    scores = _scores(logits, seeds, positions, rows_per_req=10, top_k=1)
    torch.testing.assert_close(
        scores.topk(10, dim=-1).indices, logits.topk(10, dim=-1).indices
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
