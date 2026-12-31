import itertools
import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.communication.dspark_sharded_accept import (
    _ACCEPT_STEP,
    _BONUS_STEP,
    _block_weights,
    _philox,
    accept_sampling_sharded,
)
from sglang.kernels.ops.speculative.reject_sampling import (
    chain_speculative_sampling_triton,
    speculative_sampling_classic_kernel,
)
from sglang.srt.distributed.device_communicators.vocab_gather import LocalVocabGather
from sglang.srt.models.dspark import VocabShard
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockResult,
    DraftNoise,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    accept_draft_tokens,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=65, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"


def _verify(target, draft, candidates, coins, final_coins, *, block=True):
    batch, slots = candidates.shape
    # Exercise the global-index contract independently of the probability rows.
    indices = (
        torch.arange(batch * slots, device=target.device).flip(0).view(batch, slots)
    )
    predicts = torch.full((batch * slots,), -1, dtype=torch.int32, device=target.device)
    accepted = torch.full((batch, slots), -1, dtype=torch.int32, device=target.device)
    lengths = torch.empty(batch, dtype=torch.int32, device=target.device)
    chain_speculative_sampling_triton(
        predicts,
        accepted,
        lengths,
        candidates,
        indices,
        None,
        None,
        coins,
        final_coins,
        target,
        draft,
        1.0,
        1.0,
        True,
        block_verification=block,
    )
    positions = torch.arange(slots, device=target.device)[None, :]
    valid = positions <= lengths[:, None]
    torch.testing.assert_close(accepted[valid].long(), indices[valid])
    assert (accepted[~valid] == -1).all()
    return lengths, predicts[indices]


def _reference(target, draft, candidates, coins, final_coins, *, block):
    target, draft = target.double(), draft.double()
    batch, slots, _ = target.shape
    lengths = torch.zeros(batch, dtype=torch.long)
    prefix_prob = torch.ones(batch)
    residual_scale = torch.ones(batch)
    active = torch.ones(batch, dtype=torch.bool)
    rows = torch.arange(batch)
    for step in range(1, slots):
        token = candidates[:, step]
        ratio = target[rows, step - 1, token] / draft[rows, step - 1, token]
        if block:
            prefix_prob = (prefix_prob * ratio).clamp(max=1)
            if step == slots - 1:
                probability = prefix_prob
            else:
                mass = (
                    (prefix_prob[:, None] * target[:, step] - draft[:, step])
                    .clamp(min=0)
                    .sum(-1)
                )
                probability = torch.where(
                    prefix_prob == 1, 1, mass / (mass + 1 - prefix_prob)
                )
            accept = coins[:, step - 1] < probability
            residual_scale = torch.where(accept, prefix_prob, residual_scale)
        else:
            active &= coins[:, step - 1] < ratio
            accept = active
        lengths = torch.where(accept, step, lengths)
    weights = target[rows, lengths].clone()
    rejected = lengths < slots - 1
    weights[rejected] = (
        residual_scale[rejected, None] * weights[rejected]
        - draft[rows[rejected], lengths[rejected]]
    ).clamp(min=0)
    cdf = weights.cumsum(-1) / weights.sum(-1, keepdim=True)
    final = (cdf <= final_coins[:, None]).sum(-1)
    output = torch.full((batch, slots), -1, dtype=torch.int32)
    for row in range(batch):
        length = lengths[row]
        output[row, :length] = candidates[row, 1 : length + 1]
        output[row, length] = final[row]
    return lengths, output, cdf


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize(
    "steps,vocab", [(0, 3), (1, 7), (3, 17), (5, 4099), (3, 131073)]
)
def test_matches_reference(steps, vocab, block):
    torch.manual_seed(42)
    batch = 7
    target = torch.rand(batch, steps + 1, vocab).softmax(-1)
    draft = torch.rand(batch, steps, vocab).softmax(-1)
    candidates = torch.zeros(batch, steps + 1, dtype=torch.long)
    if steps:
        candidates[:, 1:] = torch.multinomial(draft.flatten(0, 1), 1).view(batch, steps)
    coins = torch.rand(batch, steps + 1)
    final_coins = torch.rand(batch)
    expected_lengths, expected, cdf = _reference(
        target, draft, candidates, coins, final_coins, block=block
    )

    # Non-contiguous probability, candidate and coin tensors must honor strides.
    tensors = [
        torch.stack([x, x], dim=-1).to(DEVICE)[..., 0]
        for x in (target, draft, candidates, coins)
    ]
    lengths, output = _verify(*tensors, final_coins.to(DEVICE), block=block)
    torch.testing.assert_close(lengths.cpu().long(), expected_lengths)
    output = output.cpu()
    accepted = torch.arange(steps + 1)[None, :] < expected_lengths[:, None]
    torch.testing.assert_close(output[accepted], expected[accepted])
    final = output[torch.arange(batch), expected_lengths].long()
    assert ((final >= 0) & (final < vocab)).all()
    upper = cdf[torch.arange(batch), final]
    lower = torch.where(
        final > 0, cdf[torch.arange(batch), (final - 1).clamp(min=0)], 0
    )
    # FP32 reductions may cross a nearby CDF boundary; compare probability, not token IDs.
    assert (upper > lower).all()
    assert (final_coins >= lower - 1e-6).all()
    assert (final_coins <= upper + 1e-6).all()


def _classic_block_verify(*args, target, draft):
    """The single-program kernel, launched with the launcher's block-verification
    configuration."""
    candidates, indices, coins = args[3:6]
    batch, slots, vocab = target.shape
    block_reduce = min(1 << (vocab - 1).bit_length(), 32768)
    speculative_sampling_classic_kernel[(batch,)](
        *args,
        target,
        draft,
        *candidates.stride(),
        *indices.stride(),
        *coins.stride(),
        *target.stride(),
        *draft.stride(),
        NUM_SLOTS=slots,
        VOCAB_SIZE=vocab,
        BLOCK_V=4096,
        BLOCK_VERIFICATION=True,
        BLOCK_REDUCE=block_reduce,
        num_warps=8 if block_reduce > 4096 else 4,
    )


@pytest.mark.skipif(DEVICE == "cpu", reason="needs CUDA")
@pytest.mark.parametrize("batch", [1, 4, 8, 32, 64])
@pytest.mark.parametrize("vocab", [163840, 152064, 128256, 32000, 50257])
@pytest.mark.parametrize("slots", [2, 3, 5, 8, 9])
def test_vocab_split_matches_classic_bitwise(slots, vocab, batch):
    """The vocabulary-tiled block accept must reproduce the single-program kernel bit
    for bit on the same draws: it adds the same tiles in the same order."""
    g = torch.Generator(device=DEVICE).manual_seed(slots * 1_000_003 + vocab + batch)
    target = torch.rand((batch, slots, vocab), device=DEVICE, generator=g)
    target /= target.sum(-1, keepdim=True)
    draft = torch.rand((batch, slots - 1, vocab), device=DEVICE, generator=g)
    draft /= draft.sum(-1, keepdim=True)
    candidates = torch.randint(0, vocab, (batch, slots), device=DEVICE, generator=g)
    coins = torch.rand((batch, slots), device=DEVICE, generator=g)
    final_coins = torch.rand((batch,), device=DEVICE, generator=g)
    # Rows cycle through random draws, q = 0 at the last draft, p = q, p = q with a
    # rejected first draft (zero residual), all-accept coins and none-accept coins.
    kind = torch.arange(batch, device=DEVICE) % 6
    rows = torch.nonzero(kind == 1).squeeze(1)
    draft[rows, -1, candidates[rows, -1]] = 0.0
    draft[(kind == 2) | (kind == 3)] = target[(kind == 2) | (kind == 3), :-1]
    coins[(kind == 3) | (kind == 5)] = 1.0
    coins[kind == 4] = 0.0
    indices = torch.arange(batch * slots, device=DEVICE).flip(0).view(batch, slots)

    def run(split):
        outputs = (
            torch.full((batch * slots,), -1, dtype=torch.int32, device=DEVICE),
            torch.full((batch, slots), -1, dtype=torch.int32, device=DEVICE),
            torch.full((batch,), -1, dtype=torch.int32, device=DEVICE),
        )
        args = (*outputs, candidates, indices)
        if split:
            chain_speculative_sampling_triton(
                *args,
                None,
                None,
                coins,
                final_coins,
                target,
                draft,
                1.0,
                1.0,
                True,
                block_verification=True,
            )
        else:
            _classic_block_verify(*args, coins, final_coins, target=target, draft=draft)
        return outputs

    classic, split = run(split=False), run(split=True)
    for name, a, b in zip(
        ("predicts", "accept_index", "accept_token_num"), classic, split
    ):
        assert torch.equal(a, b), f"{name} differs between the classic and split paths"
    predicts, _, lengths = split
    assert (lengths[kind == 4] == slots - 1).all()
    assert (lengths[(kind == 3) | (kind == 5)] == 0).all()
    assert (predicts[indices[kind == 3, 0]] == vocab - 1).all()


def test_accepts_longer_prefix_after_rejection():
    target = torch.tensor([[[1 / 3, 2 / 3]] * 3], device=DEVICE)
    draft = torch.tensor([[[2 / 3, 1 / 3]] * 2], device=DEVICE)
    candidates = torch.tensor([[0, 0, 1]], device=DEVICE)
    coins = torch.full((1, 3), 0.9, device=DEVICE)
    final_coins = torch.tensor([0.5], device=DEVICE)
    lengths, output = _verify(target, draft, candidates, coins, final_coins)
    assert lengths.item() == 2
    assert output.tolist() == [[0, 1, 1]]
    token_lengths, _ = _verify(
        target, draft, candidates, coins, final_coins, block=False
    )
    assert token_lengths.item() == 0


def test_scales_residual_at_last_accepted_prefix():
    target = torch.tensor(
        [[[0.25, 0.5, 0.25], [0.6, 0.3, 0.1], [1.0, 0.0, 0.0]]], device=DEVICE
    )
    draft = torch.tensor([[[0.5, 0.25, 0.25], [0.1, 0.1, 0.8]]], device=DEVICE)
    lengths, output = _verify(
        target,
        draft,
        torch.tensor([[0, 0, 2]], device=DEVICE),
        torch.tensor([[0.2, 0.9, 0.0]], device=DEVICE),
        torch.tensor([0.75], device=DEVICE),
    )
    assert lengths.item() == 1
    # Scaled residual is [0.8, 0.2, 0]; unscaled residual would sample token 1.
    assert output[0, :2].tolist() == [0, 0]


def test_selects_longest_accepted_prefix():
    steps = 5
    batch = steps + 1
    target = torch.tensor([0.25, 0.625, 0.125]).repeat(batch, steps + 1, 1)
    draft = torch.tensor([0.25, 0.125, 0.625]).repeat(batch, steps, 1)
    draft[:, 0] = torch.tensor([0.5, 0.125, 0.375])
    candidates = torch.zeros(batch, steps + 1, dtype=torch.long)
    expected_lengths = torch.arange(batch)
    # Every shorter prefix also passes, so descending selection must stop at tau.
    coins = torch.where(
        torch.arange(steps + 1)[None, :] < expected_lengths[:, None], 0.0, 0.9
    )
    final_coins = torch.full((batch,), 0.75)
    reference_lengths, expected, _ = _reference(
        target, draft, candidates, coins, final_coins, block=True
    )
    torch.testing.assert_close(reference_lengths, expected_lengths)
    lengths, output = _verify(
        *(x.to(DEVICE) for x in (target, draft, candidates, coins, final_coins))
    )
    torch.testing.assert_close(lengths.cpu().long(), expected_lengths)
    valid = torch.arange(steps + 1)[None, :] <= expected_lengths[:, None]
    torch.testing.assert_close(output.cpu()[valid], expected[valid])


@pytest.mark.parametrize(
    "target_next,draft_next,threshold",
    [([0.5, 0.5], [0.125, 0.875], 0.5), ([1.0, 0.0], [0.0, 1.0], 0.75)],
)
def test_prefix_acceptance_boundary(target_next, draft_next, threshold):
    target = torch.tensor([[[0.375, 0.625], target_next, [0.5, 0.5]]]).repeat(3, 1, 1)
    draft = torch.tensor([[[0.5, 0.5], draft_next]]).repeat(3, 1, 1)
    candidates = torch.tensor([[0, 0, 1]]).repeat(3, 1)
    coins = torch.full((3, 3), 0.99)
    # Exercise strict comparison at h_1, including the h_1 == r_1 shortcut boundary.
    threshold = torch.tensor(threshold)
    coins[:, 0] = torch.stack(
        [
            torch.nextafter(threshold, torch.tensor(0.0)),
            threshold,
            torch.nextafter(threshold, torch.tensor(1.0)),
        ]
    )
    final_coins = torch.full((3,), 0.5)
    expected_lengths, expected, _ = _reference(
        target, draft, candidates, coins, final_coins, block=True
    )
    assert expected_lengths.tolist() == [1, 0, 0]
    lengths, output = _verify(
        *(x.to(DEVICE) for x in (target, draft, candidates, coins, final_coins))
    )
    torch.testing.assert_close(lengths.cpu().long(), expected_lengths)
    valid = torch.arange(3)[None, :] <= expected_lengths[:, None]
    torch.testing.assert_close(output.cpu()[valid], expected[valid])


@pytest.mark.parametrize("identical", [False, True])
def test_zero_and_unit_prefix_probabilities(identical):
    target = torch.tensor([[[1.0, 0.0]] * 4], device=DEVICE)
    draft = target[:, :3] if identical else 1 - target[:, :3]
    candidates = torch.full((1, 4), 0 if identical else 1, device=DEVICE)
    lengths, output = _verify(
        target,
        draft,
        candidates,
        torch.zeros(1, 4, device=DEVICE),
        torch.zeros(1, device=DEVICE),
    )
    assert lengths.item() == (3 if identical else 0)
    assert (output[0, : lengths.item() + 1] == 0).all()


@pytest.mark.parametrize("block,expected_length", [(False, 10 / 9), (True, 11 / 9)])
def test_paper_example_distribution(block, expected_length):
    torch.manual_seed(123)
    batch = 65536
    target_row = torch.tensor([1 / 3, 2 / 3], device=DEVICE)
    draft_row = 1 - target_row
    target = target_row.expand(batch, 3, 2)
    draft = draft_row.expand(batch, 2, 2)
    candidates = torch.cat(
        [
            torch.zeros(batch, 1, dtype=torch.long, device=DEVICE),
            torch.multinomial(draft_row, batch * 2, replacement=True).view(batch, 2),
        ],
        dim=1,
    )
    lengths, output = _verify(
        target,
        draft,
        candidates,
        torch.rand(batch, 3, device=DEVICE),
        torch.rand(batch, device=DEVICE),
        block=block,
    )
    assert abs(lengths.float().mean().item() - expected_length) < 0.015
    # Complete each variable-length output from the target before comparing joints.
    completion = torch.multinomial(target_row, batch * 3, replacement=True).view(
        batch, 3
    )
    output = torch.where(
        torch.arange(3, device=DEVICE)[None, :] <= lengths[:, None], output, completion
    )
    for sequence in itertools.product(range(2), repeat=3):
        observed = (
            (output == torch.tensor(sequence, device=DEVICE)).all(-1).float().mean()
        )
        expected = target_row[list(sequence)].prod()
        assert abs(observed.item() - expected.item()) < 0.008


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("steps", [2, 5])
def test_context_dependent_output_distribution(block, steps):
    torch.manual_seed(456)
    batch = 65536
    target_initial = torch.tensor([0.4, 0.6], device=DEVICE)
    draft_initial = torch.tensor([0.7, 0.3], device=DEVICE)
    target_transition = torch.tensor([[0.25, 0.75], [0.65, 0.35]], device=DEVICE)
    draft_transition = torch.tensor([[0.7, 0.3], [0.15, 0.85]], device=DEVICE)
    tokens = [torch.multinomial(draft_initial, batch, replacement=True)]
    for _ in range(1, steps):
        tokens.append(torch.multinomial(draft_transition[tokens[-1]], 1).squeeze(1))
    candidates = torch.stack([torch.zeros_like(tokens[0]), *tokens], dim=1)
    target = torch.stack(
        [
            target_initial.expand(batch, -1),
            *[target_transition[token] for token in tokens],
        ],
        dim=1,
    )
    draft = torch.stack(
        [
            draft_initial.expand(batch, -1),
            *[draft_transition[token] for token in tokens[:-1]],
        ],
        dim=1,
    )
    lengths, output = _verify(
        target,
        draft,
        candidates,
        torch.rand(batch, steps + 1, device=DEVICE),
        torch.rand(batch, device=DEVICE),
        block=block,
    )
    for step in range(1, steps + 1):
        completion = torch.multinomial(
            target_transition[output[:, step - 1].long()], 1
        ).squeeze(1)
        output[:, step] = torch.where(step <= lengths, output[:, step], completion)
    for sequence in itertools.product(range(2), repeat=steps + 1):
        observed = (
            (output == torch.tensor(sequence, device=DEVICE)).all(-1).float().mean()
        )
        expected = target_initial[sequence[0]]
        for previous, token in zip(sequence, sequence[1:]):
            expected = expected * target_transition[previous, token]
        assert abs(observed.item() - expected.item()) < 0.008


@pytest.mark.parametrize(
    "any_greedy, on_shard",
    [
        (False, False),
        (True, False),
        pytest.param(
            False,
            True,
            id="vocab_shard",
            marks=pytest.mark.skipif(
                DEVICE == "cpu", reason="the bonus race needs libdevice"
            ),
        ),
    ],
)
def test_dflash_family_accept_uses_block_verification(any_greedy, on_shard):
    """The DFLASH-family accept path must reach the block sampler, also when the
    target logits stay on the TP vocab shards (one rank here). Here r_1 = 1/2
    and r_2 = 1, so block verification always accepts both drafts; token-wise
    verification rejects the first draft half the time."""
    batch, vocab, masked = 64, 8, -1e4
    # Draft proposals: q(0) = 1, then q(1) = q(2) = 1/2.
    draft_logits = torch.full((batch, 2, vocab), masked, device=DEVICE)
    draft_logits[:, 0, 0] = 0
    draft_logits[:, 1, 1:3] = 0
    # Target: p(0) = p(3) = 1/2, then p(1) = 1, then bonus token 4.
    target_logits = torch.full((batch, 3, vocab), masked, device=DEVICE)
    target_logits[:, 0, [0, 3]] = 0
    target_logits[:, 1, 1] = 0
    target_logits[:, 2, 4] = 0
    greedy_mask = torch.zeros(batch, dtype=torch.bool, device=DEVICE)
    greedy_mask[0] = any_greedy
    sampled = ~greedy_mask
    shard = {}
    if on_shard:
        shard = dict(
            vocab_shard=VocabShard(start=0, width=vocab, gather=LocalVocabGather()),
            noise=DraftNoise(key=1, offset=torch.zeros(1, device=DEVICE).long()),
        )

    def accept(block_verification):
        return accept_draft_tokens(
            candidates=torch.tensor([[5, 0, 1]], device=DEVICE).repeat(batch, 1),
            target_logits=target_logits.view(batch * 3, vocab),
            draft_block=DraftBlockResult(
                draft_tokens=torch.tensor([[0, 1]], device=DEVICE).repeat(batch, 1),
                corrected_logits=draft_logits,
                greedy_mask=greedy_mask,
                temperatures=torch.ones(batch, device=DEVICE),
                greedy_draft=False,
                **shard,
            ),
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(any_greedy=any_greedy),
                temperatures=torch.ones(batch, 1, device=DEVICE),
            ),
            draft_input=SimpleNamespace(max_top_k=1, uniform_top_k_value=None),
            gamma=2,
            verify_num_draft_tokens=3,
            block_verification=block_verification,
            target_shard_align=1 if on_shard else None,
        )

    correct_len, bonus, _ = accept(True)
    assert (correct_len[sampled] == 2).all()
    assert (bonus[sampled] == 4).all()
    token_correct_len, _, _ = accept(False)
    assert (token_correct_len[sampled] == 0).any()


@pytest.mark.parametrize("block", [False, True])
def test_ragged_cutoff_preserves_distribution(block):
    """DSpark compact verify: rows past a request's verify window are point-mass
    padding and the accept is capped at verify_lens - 1. With verify lengths
    chosen from x_<i only, the emitted tokens must still follow the target."""
    batch, gamma, anchor = 400_000, 3, 0
    target_transition = torch.tensor([[0.25, 0.75], [0.6, 0.4]], device=DEVICE)
    draft_transition = torch.tensor([[0.85, 0.15], [0.3, 0.7]], device=DEVICE)
    previous = torch.full((batch,), anchor, device=DEVICE)
    drafts = []
    for _ in range(gamma):
        previous = torch.multinomial(draft_transition[previous], 1).squeeze(1)
        drafts.append(previous)
    draft_tokens = torch.stack(drafts, dim=1)
    candidates = torch.cat(
        [torch.full((batch, 1), anchor, device=DEVICE), draft_tokens], dim=1
    )
    # Confidence of draft j reads only q_j, a function of the draft before it.
    confidence = draft_transition[candidates[:, :gamma]].max(dim=-1).values
    survival = torch.cumprod(confidence, dim=1)
    verify_lens = 1 + (survival >= 0.5).sum(dim=1).to(torch.int32)
    target_logits = torch.log(target_transition[candidates])
    row = torch.arange(gamma + 1, device=DEVICE).view(1, -1)
    target_logits[row >= verify_lens.view(-1, 1)] = torch.tensor(
        [0.0, -1.0e4], device=DEVICE
    )
    correct_len, bonus, _ = accept_draft_tokens(
        candidates=candidates,
        target_logits=target_logits.view(batch * (gamma + 1), 2),
        draft_block=DraftBlockResult(
            draft_tokens=draft_tokens,
            corrected_logits=torch.log(draft_transition[candidates[:, :gamma]]),
            greedy_mask=torch.zeros(batch, dtype=torch.bool, device=DEVICE),
            temperatures=torch.ones(batch, device=DEVICE),
            greedy_draft=False,
        ),
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(),
            temperatures=torch.ones(batch, 1, device=DEVICE),
        ),
        draft_input=SimpleNamespace(max_top_k=1, uniform_top_k_value=None),
        gamma=gamma,
        verify_num_draft_tokens=gamma + 1,
        cutoff_layout=SimpleNamespace(verify_lens=verify_lens),
        block_verification=block,
    )
    assert (correct_len <= verify_lens - 1).all()
    output = torch.empty((batch, gamma + 1), dtype=torch.long, device=DEVICE)
    for step in range(gamma + 1):
        before = output[:, step - 1] if step else candidates[:, 0]
        completion = torch.multinomial(target_transition[before], 1).squeeze(1)
        drafted = draft_tokens[:, min(step, gamma - 1)]
        output[:, step] = torch.where(
            step < correct_len,
            drafted,
            torch.where(step == correct_len, bonus, completion),
        )
    for sequence in itertools.product(range(2), repeat=gamma + 1):
        observed = (
            (output == torch.tensor(sequence, device=DEVICE)).all(-1).float().mean()
        )
        expected, before = 1.0, anchor
        for token in sequence:
            expected *= target_transition[before, token].item()
            before = token
        assert abs(observed.item() - expected) < 0.004, (sequence, observed, expected)


@pytest.mark.skipif(
    DEVICE != "cuda" or torch.version.hip is not None, reason="CUDA only"
)
@pytest.mark.parametrize("filtered,max_top_k", [(False, None), (True, None), (True, 4)])
@pytest.mark.parametrize("greedy_draft", [False, True])
def test_dspark_seeded_verification(filtered, max_top_k, greedy_draft, monkeypatch):
    """Preserve seeded target draws without priming a tiny shared reduction."""
    from sglang.srt.layers import sampler

    multinomial_with_seed = sampler.multinomial_with_seed
    batch, width, vocab = 8, 4, 8192 if max_top_k is not None else 128
    rows = torch.arange(batch, device=DEVICE)
    seeds = rows + 731
    prefix = (rows * 17 + 3).int()
    temperatures = torch.ones(batch, 1, device=DEVICE)
    weights = torch.zeros(batch, vocab, device=DEVICE)
    weights[:, :4] = torch.tensor([8, 5, 2, 1], device=DEVICE)
    logits = weights.log().repeat_interleave(width, dim=0)

    # Token IDs are already sorted by descending probability. The nucleus
    # keeps the first three tokens, whose joint mass is 15/16.
    probs = weights / 16
    if filtered:
        probs[:, 3] = 0
    draws = torch.cat(
        [multinomial_with_seed(probs.log(), seeds, prefix + i) for i in range(width)],
        dim=1,
    )
    # One row in the truncated batch is greedy. The other rows must
    # retain their own seeded draws even next to that row.
    greedy_mask = rows == (3 if filtered else -1)
    draws[greedy_mask] = 0
    matched = rows % width
    candidates = torch.full((batch, width), 77, device=DEVICE)
    match = torch.arange(width - 1, device=DEVICE) < matched[:, None]
    candidates[:, 1:] = torch.where(match, draws[:, :-1], 77)
    draft = candidates[:, 1:].contiguous()
    scores = None
    if not greedy_draft:
        scores = torch.full((batch, width - 1, vocab), -torch.inf, device=DEVICE)
        scores.scatter_(-1, draft.unsqueeze(-1), 0.0)
    block = DraftBlockResult(
        draft_tokens=draft,
        corrected_logits=scores,
        greedy_mask=greedy_mask,
        temperatures=temperatures.view(-1),
        greedy_draft=greedy_draft,
    )
    info = SimpleNamespace(
        facts=SamplingFacts(
            seeded=True,
            any_greedy=filtered,
            need_top_k=filtered,
            need_top_p=filtered,
            max_top_k=max_top_k,
        ),
        sampling_seeds=seeds,
        temperatures=temperatures,
        top_ks=torch.full_like(rows, 4 if filtered else vocab, dtype=torch.int32),
        top_ps=torch.full((batch,), 0.9 if filtered else 1.0, device=DEVICE),
        min_ps=torch.zeros(batch, device=DEVICE),
    )
    info.top_ks[greedy_mask] = 1
    cap = torch.where(rows < width, width, 2).int()
    expected = torch.minimum(matched, cap - 1)
    draw_widths = set()

    def record_draw(logprobs, seed, positions):
        draw_widths.add(logprobs.shape[-1])
        return multinomial_with_seed(logprobs, seed, positions)

    monkeypatch.setattr(sampler, "multinomial_with_seed", record_draw)
    for _ in range(2):
        torch.rand(batch * width, device=DEVICE)
        lengths, bonus_tokens, trim = accept_draft_tokens(
            candidates=candidates,
            target_logits=logits,
            draft_block=block,
            sampling_info=info,
            draft_input=SimpleNamespace(
                max_top_k=4 if filtered else None, uniform_top_k_value=None
            ),
            gamma=width - 1,
            verify_num_draft_tokens=width,
            cutoff_layout=SimpleNamespace(verify_lens=cap),
            prefix_lens=prefix,
        )
        assert torch.equal(lengths, expected)
        assert torch.equal(bonus_tokens, draws[rows, expected])
        assert torch.equal(trim, matched - expected)
    assert draw_widths == {4096 if max_top_k is not None else vocab}


@triton.jit
def _prefix_weights(P, Q, W, SLOTS: tl.constexpr):
    slot = tl.arange(0, SLOTS)
    tl.store(
        W + slot, _block_weights(slot, tl.load(P + slot), tl.load(Q + slot), SLOTS)
    )


def test_vocab_shard_prefix_weight_takes_q_above_one_as_one():
    """On the vocab shards q(x) is merged from the ranks' partial softmax sums; for a
    near one-hot draft at T != 1 it can round a few ulp above 1. It is a probability of
    1 there: the prefix weights equal those at q = 1 instead of dropping to 0."""
    p = torch.full((8,), 0.9, device=DEVICE)
    weights = []
    for ulps in (0, 1, 8, 64):
        q = torch.full((8,), 1.0 + ulps * 2.0**-23, device=DEVICE)
        w = torch.empty(8, device=DEVICE)
        _prefix_weights[(1,)](p, q, w, 8)
        weights.append(w.cpu())
    assert (weights[0] > 0).all()
    for w in weights[1:]:
        assert torch.equal(w, weights[0])


@triton.jit
def _philox_coins(KEY, OFFSET, COINS, GAMMA: tl.constexpr, SLOTS: tl.constexpr):
    # The sharded accept's coin of prefix s + 1: Philox (s, request, accept step).
    b = tl.program_id(0)
    slot = tl.arange(0, SLOTS)
    u, _, _, _ = _philox(KEY, slot, b, _ACCEPT_STEP, OFFSET)
    tl.store(COINS + b * SLOTS + slot, tl.uint_to_uniform_float(u), slot < GAMMA)


@triton.jit
def _philox_bonus_words(KEY, OFFSET, WORDS, VOCAB, BLOCK: tl.constexpr):
    # Token 4 * c + k races with word k of Philox (c, request, bonus step).
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    w0, w1, w2, w3 = _philox(KEY, c, b, _BONUS_STEP, OFFSET)
    row = WORDS + b * VOCAB + 4 * c
    tl.store(row, w0.to(tl.int64), 4 * c < VOCAB)
    tl.store(row + 1, w1.to(tl.int64), 4 * c + 1 < VOCAB)
    tl.store(row + 2, w2.to(tl.int64), 4 * c + 2 < VOCAB)
    tl.store(row + 3, w3.to(tl.int64), 4 * c + 3 < VOCAB)


class _Pending(Exception):
    pass


def _run_ranks(world, run_rank):
    """Every rank of a TP group in one process: ``run_rank(rank, gather_stacked)`` runs
    again per collective, so that collective k returns the ranks' stacked inputs to it."""
    stacked = []
    while True:
        pending, outputs = [], []
        for rank in range(world):
            ready = iter(stacked)

            def gather_stacked(x, ready=ready):
                done = next(ready, None)
                if done is None:
                    pending.append(x)
                    raise _Pending
                return done

            try:
                outputs.append(run_rank(rank, gather_stacked))
            except _Pending:
                pass
        if not pending:
            return outputs
        stacked.append(torch.cat(pending))


@pytest.mark.skipif(DEVICE == "cpu", reason="the bonus race needs libdevice")
@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("temperature", [1.0, 0.7, 2e-6])
def test_vocab_shards_take_the_whole_vocab_block_accept(world, temperature):
    """Block verification on TP vocab shards (accept_sampling_sharded) is the whole-vocab
    rule: on the same coins every rank takes the whole-vocab kernel's accepted length,
    and the bonus wins the exponential race over the exact residual mass with the
    accept's Philox noise. Draws within 1e-5 of a decision or 1e-4 of a race tie
    (fp32 against fp64) are left out."""
    batch, slots, vocab = 32, 8, 10240
    gamma, width = slots - 1, vocab // world
    # The draft's temperature is floored at 1e-5, the target's is not; below the floor,
    # logits of the temperature's size keep both softmaxes away from one-hot.
    draft_temperature = max(temperature, 1e-5)
    scale = temperature if temperature < draft_temperature else 1.0
    g = torch.Generator(device=DEVICE).manual_seed(world * 10 + int(temperature * 10))
    target_logits = 3 * torch.randn(batch * slots, vocab, device=DEVICE, generator=g)
    target_logits *= scale
    # Drafts from close to far from the target, for every accepted length.
    spread = scale * torch.tensor([0.3, 1.0, 3.0], device=DEVICE).repeat(batch)[:batch]
    draft_logits = target_logits.view(batch, slots, vocab)[:, :gamma] + spread.view(
        -1, 1, 1
    ) * torch.randn(batch, gamma, vocab, device=DEVICE, generator=g)
    draft_logits *= draft_temperature / temperature
    target = target_logits.view(batch, slots, vocab).double() / temperature
    draft = draft_logits.double() / draft_temperature
    target64, draft64 = target.softmax(-1).cpu(), draft.softmax(-1).cpu()
    candidates = torch.zeros(batch, slots, dtype=torch.long, device=DEVICE)
    candidates[:, 1:] = torch.multinomial(
        draft.softmax(-1).float().flatten(0, 1), 1, generator=g
    ).view(batch, gamma)
    key, offset = 1234567, torch.tensor([7], device=DEVICE)
    coins = torch.zeros(batch, slots, device=DEVICE)
    _philox_coins[(batch,)](key, offset, coins, gamma, slots)
    whole_vocab_lengths, _ = _verify(
        target.float().softmax(-1),
        draft.float().softmax(-1),
        candidates,
        coins,
        torch.rand(batch, device=DEVICE, generator=g),
    )
    temperatures = torch.full((batch,), draft_temperature, device=DEVICE)
    target_temperatures = torch.full((batch,), temperature, device=DEVICE)

    def accept(rank, gather_stacked):
        cols = slice(rank * width, (rank + 1) * width)
        return accept_sampling_sharded(
            candidates=candidates,
            target_logits=target_logits[:, cols].contiguous(),
            draft_logits=draft_logits[:, :, cols].contiguous(),
            temperatures=temperatures,
            target_temperatures=target_temperatures,
            vocab_start=rank * width,
            width=width,
            gather_stacked=gather_stacked,
            key=key,
            offset=offset,
            target_col_offset=0,
            block_verification=True,
        )

    outputs = _run_ranks(world, accept)
    for output in outputs[1:]:
        for got, first in zip(output, outputs[0]):
            assert torch.equal(got, first), "the ranks disagree"
    correct_len, bonus, trim = (x.cpu() for x in outputs[0])
    assert (trim == 0).all()

    coins, candidates, final = coins.cpu(), candidates.cpu(), torch.zeros(batch)
    expected, _, cdf = _reference(
        target64, draft64, candidates, coins, final, block=True
    )
    clear = torch.ones(batch, dtype=torch.bool)
    for shift in (-1e-5, 1e-5):
        moved = _reference(
            target64, draft64, candidates, coins + shift, final, block=True
        )[0]
        clear &= moved == expected
    assert clear.sum() >= batch - 2
    assert torch.equal(correct_len.long()[clear], expected[clear])
    assert torch.equal(whole_vocab_lengths.cpu().long()[clear], expected[clear])
    assert (expected > 0).any() and (expected < gamma).any()

    words = torch.empty(batch, vocab, dtype=torch.int64, device=DEVICE)
    _philox_bonus_words[(batch, triton.cdiv(vocab, 1024))](
        key, offset, words, vocab, 256
    )
    noise = -torch.log1p(-(words.cpu().double() + 0.5) * 2.0**-32)
    mass = cdf.diff(dim=-1, prepend=torch.zeros(batch, 1, dtype=cdf.dtype))
    race = (mass.log() - noise.log()).topk(2, dim=-1)
    decided = clear & (race.values[:, 0] - race.values[:, 1] > 1e-4)
    assert decided.sum() >= batch - 4
    assert torch.equal(bonus[decided], race.indices[decided, 0])


@pytest.mark.skipif(DEVICE == "cpu", reason="the bonus race needs libdevice")
@pytest.mark.parametrize("world", [1, 2])
def test_vocab_shards_scale_residual_at_last_accepted_prefix(world):
    """After the last accepted prefix tau the bonus comes from max(w_tau * p - q, 0).
    Prefix 1 has w = 0.5 and step 2 is always rejected (p = 0), so tau is 0 or 1. After
    tau = 1 only token b keeps residual mass (the unscaled residual would favour token
    a); after tau = 0 only token c does."""
    batch, slots, vocab = 64, 8, 4096
    gamma, width = slots - 1, vocab // world
    x1, c, a, cut, b = 0, 1, 2, 3, vocab - 1
    target_logits = torch.full((batch, slots, vocab), -40.0)
    draft_logits = torch.full((batch, gamma, vocab), -40.0)
    for logits, probs in (
        (target_logits[:, 0], {x1: 0.25, c: 0.75}),
        (draft_logits[:, 0], {x1: 0.5, c: 0.5}),
        (target_logits[:, 1], {a: 0.6, b: 0.4, cut: 0.0}),
        (draft_logits[:, 1], {a: 0.32, b: 0.02, cut: 0.66}),
    ):
        for token, prob in probs.items():
            logits[:, token] = math.log(prob) if prob else -1e4
    candidates = torch.tensor([0, x1, cut] + [c] * (slots - 3)).repeat(batch, 1)
    key, offset = 7654321, torch.tensor([3], device=DEVICE)
    coins = torch.zeros(batch, slots, device=DEVICE)
    _philox_coins[(batch,)](key, offset, coins, gamma, slots)

    def accept(rank, gather_stacked):
        cols = slice(rank * width, (rank + 1) * width)
        return accept_sampling_sharded(
            candidates=candidates.to(DEVICE),
            target_logits=target_logits.flatten(0, 1)[:, cols].contiguous().to(DEVICE),
            draft_logits=draft_logits[:, :, cols].contiguous().to(DEVICE),
            temperatures=torch.ones(batch, device=DEVICE),
            vocab_start=rank * width,
            width=width,
            gather_stacked=gather_stacked,
            key=key,
            offset=offset,
            target_col_offset=0,
            block_verification=True,
        )

    outputs = _run_ranks(world, accept)
    for output in outputs[1:]:
        for got, first in zip(output, outputs[0]):
            assert torch.equal(got, first), "the ranks disagree"
    correct_len, bonus, _ = (x.cpu() for x in outputs[0])
    probs = target_logits.double().softmax(-1), draft_logits.double().softmax(-1)
    coins, final = coins.cpu(), torch.zeros(batch)
    lengths = _reference(*probs, candidates, coins, final, block=True)[0]
    clear = torch.ones(batch, dtype=torch.bool)
    for shift in (-1e-5, 1e-5):
        moved = _reference(*probs, candidates, coins + shift, final, block=True)[0]
        clear &= moved == lengths
    assert torch.equal(correct_len.long()[clear], lengths[clear])
    assert (lengths[clear] == 1).sum() >= 4 and (lengths[clear] == 0).sum() >= 4
    assert (bonus[clear & (lengths == 1)] == b).all()
    assert (bonus[clear & (lengths == 0)] == c).all()


def _accept_on_ranks(world, candidates, target, draft, *, key, offset, block):
    """The sharded accept at temperature 1 over ``world`` vocab shards; the ranks must agree."""
    batch, _, vocab = target.shape
    width = vocab // world

    def accept(rank, gather_stacked):
        cols = slice(rank * width, (rank + 1) * width)
        return accept_sampling_sharded(
            candidates=candidates,
            target_logits=target.flatten(0, 1)[:, cols].contiguous(),
            draft_logits=draft[:, :, cols].contiguous(),
            temperatures=torch.ones(batch, device=DEVICE),
            vocab_start=rank * width,
            width=width,
            gather_stacked=gather_stacked,
            key=key,
            offset=offset,
            target_col_offset=0,
            block_verification=block,
        )

    outputs = _run_ranks(world, accept)
    for output in outputs[1:]:
        for got, first in zip(output, outputs[0]):
            assert torch.equal(got, first), "the ranks disagree"
    correct_len, bonus, _ = (x.cpu() for x in outputs[0])
    return correct_len.long(), bonus


@pytest.mark.skipif(DEVICE == "cpu", reason="the bonus race needs libdevice")
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("temperature", [1e-6, 2e-6, 2e-5])
def test_vocab_shard_accept_takes_the_target_temperature(temperature, block):
    """The target's softmax runs at the request's temperature, also below the draft's 1e-5 floor: after a
    full chain the bonus is token 0 with P = 1 / (1 + exp(-8e-6 / T)), 0.982 at T = 2e-6, 0.690 at 1e-5."""
    batch, vocab = 4096, 8
    draft_logits = torch.full((batch, 1, vocab), -1e4, device=DEVICE)
    draft_logits[:, 0, 5] = 0
    target_logits = torch.full((batch, 2, vocab), -1e4, device=DEVICE)
    target_logits[:, 0, 5] = 0
    target_logits[:, 1, 0] = 0
    target_logits[:, 1, 1] = -8e-6
    correct_len, bonus, _ = accept_draft_tokens(
        candidates=torch.tensor([[7, 5]], device=DEVICE).repeat(batch, 1),
        target_logits=target_logits.view(batch * 2, vocab),
        draft_block=DraftBlockResult(
            draft_tokens=torch.tensor([[5]], device=DEVICE).repeat(batch, 1),
            corrected_logits=draft_logits,
            greedy_mask=torch.zeros(batch, dtype=torch.bool, device=DEVICE),
            temperatures=torch.full((batch,), max(temperature, 1e-5), device=DEVICE),
            greedy_draft=False,
            vocab_shard=VocabShard(start=0, width=vocab, gather=LocalVocabGather()),
            noise=DraftNoise(key=1, offset=torch.zeros(1, device=DEVICE).long()),
        ),
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(any_greedy=False),
            temperatures=torch.full((batch, 1), temperature, device=DEVICE),
        ),
        draft_input=SimpleNamespace(max_top_k=1, uniform_top_k_value=None),
        gamma=1,
        verify_num_draft_tokens=2,
        block_verification=block,
        target_shard_align=1,
    )
    assert (correct_len == 1).all()
    expected = 1 / (1 + math.exp(-8e-6 / temperature))
    assert abs((bonus == 0).float().mean().item() - expected) < 0.03


@pytest.mark.skipif(DEVICE == "cpu", reason="the bonus race needs libdevice")
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("rejected", [False, True])
def test_vocab_shards_bonus_race_stays_in_the_support(rejected, block):
    """A Philox word >= 0xFFFFFF80 rounds to a uniform of 1 in FP32. The bonus is still the only token with
    mass: the target's point mass after a full chain, the one token of the residual after a rejection."""
    batch, vocab, key = 64, 1 << 16, 1234567
    words = torch.empty(batch, vocab, dtype=torch.int64, device=DEVICE)
    # Search the block counters for such a word at a nonzero token.
    for n in range(256):
        offset = torch.tensor([n], device=DEVICE)
        _philox_bonus_words[(batch, triton.cdiv(vocab, 1024))](
            key, offset, words, vocab, 256
        )
        hits = (words[:, 1:] >= 0xFFFFFF80).nonzero()
        if len(hits):
            break
    assert len(hits)
    token = hits[0, 1].item() + 1
    x, y = (token + 1) % vocab, (token + 2) % vocab
    target = torch.full((batch, 2, vocab), -1e4, device=DEVICE)
    draft = torch.full((batch, 1, vocab), -1e4, device=DEVICE)
    if rejected:
        # p(y) = 0 rejects y; max(p - q, 0) keeps only ``token``.
        target[:, 0, [token, x]] = 0
        draft[:, 0, x] = 0
        draft[:, 0, y] = math.log(0.01)
        candidates = torch.tensor([0, y], device=DEVICE).repeat(batch, 1)
    else:
        target[:, 0, x] = 0
        draft[:, 0, x] = 0
        target[:, 1, token] = 0
        candidates = torch.tensor([0, x], device=DEVICE).repeat(batch, 1)
    correct_len, bonus = _accept_on_ranks(
        2, candidates, target, draft, key=key, offset=offset, block=block
    )
    assert (correct_len == int(not rejected)).all()
    assert (bonus == token).all(), bonus[bonus != token]


@pytest.mark.skipif(DEVICE == "cpu", reason="the bonus race needs libdevice")
@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("invalid", [-float("inf"), float("nan")])
def test_vocab_shards_take_an_invalid_draft_row_as_a_zero_proposal(invalid, world):
    """An all-masked or NaN draft row is a zero proposal, as on the whole vocab: its token is rejected, the
    bonus comes from w * p, and the prefix before it keeps h = w. A half-masked row is an ordinary one."""
    batch, vocab, key = 64, 4096, 7654321
    x, c, z = 1, 2, 3000  # z is on the second of two shards
    offset = torch.tensor([3], device=DEVICE)
    target = torch.full((batch, 3, vocab), -1e4, device=DEVICE)
    draft = torch.full((batch, 2, vocab), -1e4, device=DEVICE)
    first, last, half, masked = torch.arange(batch, device=DEVICE).chunk(4)

    # An invalid first row: nothing is accepted.
    draft[first, 0] = invalid
    target[first, 0, z] = 0
    # An invalid row after an accepted token with w = 1.
    target[last, 0, x] = 0
    draft[last, 0, x] = 0
    draft[last, 1] = invalid
    target[last, 1, z] = 0
    # An invalid row after w = 1/2: the prefix is kept when its coin is below 1/2.
    target[half, 0, x] = math.log(0.25)
    target[half, 0, c] = math.log(0.75)
    draft[half, 0, x] = math.log(0.5)
    draft[half, 0, c] = math.log(0.5)
    draft[half, 1] = invalid
    target[half, 1, z] = 0
    # Control: only the second half of the first row is masked.
    draft[masked, 0, vocab // 2 :] = -float("inf")
    draft[masked, 0, x] = math.log(0.5)
    draft[masked, 0, c] = math.log(0.5)
    target[masked, 0, x] = math.log(0.25)
    target[masked, 0, c] = math.log(0.25)
    target[masked, 0, z] = math.log(0.5)
    target[masked, 1, z] = 0
    draft[masked, 1, x] = 0

    candidates = torch.tensor([0, x, c], device=DEVICE).repeat(batch, 1)
    correct_len, bonus = _accept_on_ranks(
        world, candidates, target, draft, key=key, offset=offset, block=True
    )
    coins = torch.zeros(batch, 4, device=DEVICE)
    _philox_coins[(batch,)](key, offset, coins, 2, 4)
    low = coins[:, 0].cpu() < 0.5
    first, last, half, masked = (g.cpu() for g in (first, last, half, masked))
    expected_len = torch.zeros(batch, dtype=torch.long)
    expected_len[last] = 1
    expected_len[half] = low[half].long()
    expected_len[masked] = low[masked].long()
    expected_bonus = torch.full((batch,), z)
    expected_bonus[half] = torch.where(low[half], z, c)
    assert low[half].any() and not low[half].all()
    assert torch.equal(correct_len, expected_len)
    assert torch.equal(bonus, expected_bonus)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
