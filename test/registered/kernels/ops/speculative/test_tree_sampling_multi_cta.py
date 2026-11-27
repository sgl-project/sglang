"""The multi-CTA tree sampler must reproduce ``tree_speculative_sampling_target_only``
bit for bit: predicts, accept_index, accept_token_num and the draft_probs it writes.
Its select kernel resumes FlashInfer's scan in the chunk where the one-CTA loop stops,
carrying that loop's running sum and fallback index; coins at chunk boundaries and
coins whose u reaches the total (the last-valid-index fallback) are where a wrong
carry would surface."""

import functools
import sys

import pytest
import torch
from flashinfer.sampling import top_p_renorm_probs

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.speculative.sampling import (
    _jit_sampling_module,
    _jit_sampling_multi_cta_module,
    tree_speculative_sampling_target_only,
    tree_speculative_sampling_target_only_multi_cta,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# A GLM-5-class vocabulary: 38 final-sample chunks of 4096.
VOCAB = 154_880
# MTP verify: the root and 6 drafts per request, a topk-1 chain.
NUM_NODES = 7
# Requests per verify: 7..112 rows.
REQUESTS = [1, 2, 4, 8, 12, 16]
# A topk-2 tree: root -> {1, 3}, 1 -> 2, 3 -> 4 -> 5; depth 4.
TREE_NEXT_TOKEN = [1, 2, -1, 4, 5, -1]
TREE_NEXT_SIBLING = [-1, 3, -1, -1, -1, -1]
TREE_PARENT = [0, 0, 1, 0, 3, 4]


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(
        functools.partial(factory, vec_size, deterministic)
        for factory in (_jit_sampling_module, _jit_sampling_multi_cta_module)
        for vec_size, deterministic in ((4, True), (4, False), (2, True), (1, True))
    )


def _target_probs(bs, num_nodes, vocab, kind, top_p, gen):
    """[bs, num_nodes, vocab] rows renormalized by deterministic AIR top-p. "dense":
    unit-scale logits; "peaked": a per-row logit scale up to 24, leaving a few tokens
    and long runs of zero-mass chunks."""
    rows = bs * num_nodes
    logits = torch.randn(rows, vocab, device="cuda", generator=gen)
    if kind == "peaked":
        scale = torch.empty(rows, 1, device="cuda").uniform_(0.0, 3.2, generator=gen)
        logits = logits * scale.exp()
    probs = torch.softmax(logits, dim=-1)
    top_ps = torch.full((rows,), top_p, device="cuda")
    probs = top_p_renorm_probs(probs, top_ps, is_deterministic=True)
    return probs.view(bs, num_nodes, vocab)


def _tree(bs, next_token, next_sibling):
    num_nodes = len(next_token)
    return {
        "retrive_index": torch.arange(bs * num_nodes, device="cuda").view(bs, -1),
        "retrive_next_token": torch.tensor(next_token, device="cuda").repeat(bs, 1),
        "retrive_next_sibling": torch.tensor(next_sibling, device="cuda").repeat(bs, 1),
    }


def _operands(target_probs, parent, next_token, next_sibling, gen):
    """Each draft is its parent row's most likely token (70%) or a random one, so
    requests stop anywhere from the first draft to the last. Request 0 drafts only
    likely tokens with zero coins, so it accepts every draft and its final sample
    draws from the bonus row, which has no draft probabilities."""
    bs, num_nodes, vocab = target_probs.shape
    parent_rows = target_probs[:, parent[1:]]
    likely = parent_rows.argmax(dim=-1)
    drafts = torch.randint(vocab, likely.shape, device="cuda", generator=gen)
    keep_likely = torch.rand(likely.shape, device="cuda", generator=gen) < 0.7
    keep_likely[0] = True
    drafts = torch.where(keep_likely, likely, drafts)
    coins = torch.rand(bs, num_nodes, device="cuda", generator=gen)
    coins[0] = 0.0
    return {
        "candidates": torch.cat([torch.zeros_like(drafts[:, :1]), drafts], dim=1),
        "uniform_samples": coins,
        "uniform_samples_for_final_sampling": torch.rand(
            bs, device="cuda", generator=gen
        ),
        "target_probs": target_probs,
        **_tree(bs, next_token, next_sibling),
    }


def _run(sample, operands, spec_tokens, **kwargs):
    bs, num_nodes, _ = operands["target_probs"].shape
    outputs = {
        "predicts": torch.full((bs * num_nodes,), -1, dtype=torch.int32, device="cuda"),
        "accept_index": torch.full(
            (bs, spec_tokens), -1, dtype=torch.int32, device="cuda"
        ),
        "accept_token_num": torch.zeros(bs, dtype=torch.int32, device="cuda"),
        "draft_probs": torch.zeros_like(operands["target_probs"]),
    }
    sample(**outputs, **operands, **kwargs)
    return outputs


def _assert_bitwise(operands, spec_tokens, **kwargs):
    expected = _run(
        tree_speculative_sampling_target_only, operands, spec_tokens, **kwargs
    )
    actual = _run(
        tree_speculative_sampling_target_only_multi_cta, operands, spec_tokens, **kwargs
    )
    for name, want in expected.items():
        got = actual[name]
        if got.dtype == torch.float32:
            got, want = got.view(torch.int32), want.view(torch.int32)
        assert torch.equal(got, want), name


def _chain_operands(bs, vocab, kind, top_p, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    target_probs = _target_probs(bs, NUM_NODES, vocab, kind, top_p, gen)
    next_token = list(range(1, NUM_NODES)) + [-1]
    parent = [0] + list(range(NUM_NODES - 1))
    return _operands(target_probs, parent, next_token, [-1] * NUM_NODES, gen)


@pytest.mark.parametrize("bs", REQUESTS)
@pytest.mark.parametrize("kind", ["dense", "peaked"])
@pytest.mark.parametrize("top_p", [0.95, 0.5, 1.0])
def test_chain_matches_single_cta(bs, kind, top_p):
    operands = _chain_operands(bs, VOCAB, kind, top_p, seed=bs)
    _assert_bitwise(operands, NUM_NODES, deterministic=True)


def _final_distribution(operands, outputs):
    """Per request in fp64: relu(target - draft) on the row the walk stopped at, or
    that target row alone once every draft was accepted."""
    target_probs = operands["target_probs"]
    bs, num_nodes, _ = target_probs.shape
    spec_tokens = outputs["accept_index"].shape[1]
    rows = []
    for b in range(bs):
        accepted = int(outputs["accept_token_num"][b])
        node = int(outputs["accept_index"][b, accepted]) - b * num_nodes
        row = target_probs[b, node].double()
        if accepted != spec_tokens - 1:
            row = (row - outputs["draft_probs"][b, node].double()).clamp(min=0)
        rows.append(row)
    return torch.stack(rows)


def _edge_coins(distribution, kind):
    """Final-sample coins at the edges the select kernel must resolve as the one-CTA
    scan does. boundary_*: the mass before the chunk where the cumulative mass passes
    one half, at it and one float to either side. max_coin / one: u just below and at
    the total, the latter forcing the last-valid-index fallback."""
    bs, vocab = distribution.shape
    if kind == "max_coin":
        return torch.full((bs,), 1.0 - 2**-24, device="cuda")
    if kind == "one":
        return torch.ones(bs, device="cuda")
    chunk = 1024 * 4
    num_chunks = -(-vocab // chunk)
    padded = torch.nn.functional.pad(distribution, (0, num_chunks * chunk - vocab))
    cumulative = padded.view(bs, num_chunks, chunk).sum(-1).cumsum(-1)
    total = cumulative[:, -1:]
    crossing = (cumulative < 0.5 * total).sum(-1, keepdim=True).clamp(min=1)
    coins = (cumulative.gather(1, crossing - 1) / total).float().squeeze(1)
    if kind == "boundary_below":
        coins = torch.nextafter(coins, torch.zeros_like(coins))
    elif kind == "boundary_above":
        coins = torch.nextafter(coins, torch.ones_like(coins))
    return coins.clamp(0.0, 1.0)


@pytest.mark.parametrize("bs", [1, 8, 16])
@pytest.mark.parametrize(
    "kind,top_p", [("dense", 1.0), ("peaked", 0.95)], ids=["dense", "sparse"]
)
@pytest.mark.parametrize(
    "coin", ["boundary_below", "boundary_at", "boundary_above", "max_coin", "one"]
)
def test_final_coin_edges(bs, kind, top_p, coin):
    operands = _chain_operands(bs, VOCAB, kind, top_p, seed=100 + bs)
    walked = _run(
        tree_speculative_sampling_target_only, operands, NUM_NODES, deterministic=True
    )
    operands["uniform_samples_for_final_sampling"] = _edge_coins(
        _final_distribution(operands, walked), coin
    )
    _assert_bitwise(operands, NUM_NODES, deterministic=True)


@pytest.mark.parametrize("bs", [1, 16])
def test_non_deterministic_scan(bs):
    """deterministic=False swaps the chunk scan for cub's BlockScan in both kernels."""
    operands = _chain_operands(bs, VOCAB, "peaked", 0.95, seed=200 + bs)
    _assert_bitwise(operands, NUM_NODES, deterministic=False)


@pytest.mark.parametrize(
    "threshold_single,threshold_acc", [(1.0, 1.0), (0.3, 0.7)], ids=["exact", "relaxed"]
)
def test_branching_tree(threshold_single, threshold_acc):
    """Rejected siblings write their target probability into draft_probs, which the
    final sample then subtracts."""
    bs = 4
    gen = torch.Generator(device="cuda").manual_seed(300)
    target_probs = _target_probs(bs, len(TREE_PARENT), VOCAB, "peaked", 0.95, gen)
    operands = _operands(
        target_probs, TREE_PARENT, TREE_NEXT_TOKEN, TREE_NEXT_SIBLING, gen
    )
    _assert_bitwise(
        operands,
        4,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        deterministic=True,
    )


@pytest.mark.parametrize(
    "vocab", [154_882, 154_881], ids=["two-float-loads", "one-float-loads"]
)
def test_vocab_widths(vocab):
    operands = _chain_operands(2, vocab, "peaked", 0.95, seed=vocab)
    _assert_bitwise(operands, NUM_NODES, deterministic=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
