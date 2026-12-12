"""Forced acceptance (SGLANG_SIMULATE_ACC_LEN) for an EAGLE draft tree.

The kernel accepts a root path of the tree instead of a request's first verify
rows. Checked against a plain-Python walk of the tree on hand-built tables and on
the tree builder's tables after a real verify, against the chain's
``generate_simulated_accept_index_device`` on chain-shaped tables, and through
``generate_simulated_accept_index_tree`` for the length it accepts on average.
"""

import random
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.simulated_accept_tree import (
    simulated_accept_tree,
)
from sglang.kernels.ops.speculative.spec_tree import (
    TreeMaskMode,
    verify_tree_greedy_func,
)
from sglang.srt.speculative.eagle_utils import (
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.speculative.spec_utils import (
    generate_simulated_accept_index_device,
    generate_simulated_accept_index_tree,
    simulated_acc_len_generator,
    simulated_accept_tree_supported,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

# a draft tree takes the forced acceptance on ROCm only
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

if not (is_hip() and torch.cuda.is_available()):
    pytest.skip(
        "the tree forced-acceptance kernel is used on ROCm GPUs only.",
        allow_module_level=True,
    )

_DEVICE = "cuda"
_SENTINEL = -5


def _random_parents(rng, batch, n, topk, max_depth):
    """Per request, each node's parent (-1 for the root). A node has at most ``topk``
    children, a parent's index is below its children's, and no node is deeper than
    ``max_depth`` (an EAGLE tree is no deeper than its draft steps)."""
    trees = []
    for _ in range(batch):
        parents, depths = [-1], [0]
        for i in range(1, n):
            free = [
                j for j in range(i) if parents.count(j) < topk and depths[j] < max_depth
            ]
            p = rng.choice(free)
            parents.append(p)
            depths.append(depths[p] + 1)
        trees.append((parents, depths))
    return trees


def _tree_tables(trees, n):
    next_token = [[-1] * n for _ in trees]
    next_sibling = [[-1] * n for _ in trees]
    for r, (parents, _) in enumerate(trees):
        last_child = {}
        for i in range(1, n):
            p = parents[i]
            if p in last_child:
                next_sibling[r][last_child[p]] = i
            else:
                next_token[r][p] = i
            last_child[p] = i
    as_tensor = lambda rows: torch.tensor(rows, device=_DEVICE, dtype=torch.int64)
    return as_tensor(next_token), as_tensor(next_sibling)


def _retrieve_index(bs, n):
    # each node's verify row
    return torch.arange(bs * n, device=_DEVICE, dtype=torch.int64).view(bs, n)


def _buffers(bs, n, width, first_rows=False):
    """The outputs, unset; ``first_rows`` puts each request's first verify row in
    ``accept_index``'s column 0, which the chain simulation reads."""
    accept_index = torch.full((bs, width), -7, dtype=torch.int32, device=_DEVICE)
    if first_rows:
        accept_index.fill_(-1)
        accept_index[:, 0] = torch.arange(bs, device=_DEVICE, dtype=torch.int32) * n
    predict = torch.full((bs * n,), _SENTINEL, dtype=torch.int32, device=_DEVICE)
    num_correct = torch.full((bs,), -9, dtype=torch.int32, device=_DEVICE)
    return accept_index, predict, num_correct


def _reuse_freed_memory():
    """Leave large values in freed blocks of the sizes the kernel's tensors take,
    as a long-running server's allocator holds."""
    for size in (16, 32, 64, 128, 256, 512, 1024, 2048):
        junk = [
            torch.full((size,), 1_000_000_000, dtype=torch.int32, device=_DEVICE)
            for _ in range(8)
        ]
        del junk


def _built_tree(bs, topk, steps, n, seed):
    """Tree tables as the EAGLE draft builds them: (retrieve_index, next_token,
    next_sibling, candidates)."""
    gen = torch.Generator(device=_DEVICE).manual_seed(seed)
    score_list, token_list, parents_list = [], [], []
    scores = None
    for i in range(steps):
        rows = bs if i == 0 else bs * topk
        probs = torch.rand((rows, topk), device=_DEVICE, generator=gen)
        probs = probs.sort(dim=-1, descending=True).values
        tokens = torch.randint(
            1000, 150000, (rows, topk), device=_DEVICE, generator=gen
        )
        if i == 0:
            scores = probs
            score_list.append(probs.unsqueeze(1))
            token_list.append(tokens)
            parents_list.append(
                torch.arange(-1, topk, device=_DEVICE).unsqueeze(0).repeat(bs, 1)
            )
        else:
            expand = scores.unsqueeze(2) * probs.reshape(-1, topk, topk)
            scores, picked = torch.topk(expand.flatten(1), topk, dim=-1)
            score_list.append(expand)
            token_list.append(tokens.reshape(-1, topk * topk))
            parents_list.append(picked + (topk**2 * (i - 1) + topk))
    parent_list, top_scores_index, draft_tokens = organize_draft_results(
        score_list, token_list, parents_list, n
    )
    seq_lens = torch.full((bs,), 40, device=_DEVICE, dtype=torch.int64)
    bonus = torch.randint(1000, 150000, (bs,), device=_DEVICE, generator=gen)
    _, _, retrieve_index, next_token, next_sibling, draft_tokens = (
        build_tree_kernel_efficient(
            bonus,
            parent_list,
            top_scores_index,
            draft_tokens,
            seq_lens,
            int(seq_lens.sum()),
            topk,
            steps,
            n,
            TreeMaskMode.QLEN_ONLY,
        )
    )
    return retrieve_index, next_token, next_sibling, draft_tokens.reshape(bs, n)


def _tokens(bs, n, seed):
    gen = torch.Generator(device=_DEVICE).manual_seed(seed)
    draw = lambda: torch.randint(1000, 150000, (bs, n), device=_DEVICE, generator=gen)
    return draw(), draw()


# (draft tokens, accept_index width = draft steps + 1, topk)
_SHAPES = [(6, 6, 2), (6, 6, 3), (8, 6, 2), (8, 6, 3), (8, 8, 2), (8, 8, 3), (6, 4, 2)]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("real_tokens", [True, False])
@pytest.mark.parametrize("length_on_device", [False, True])
def test_accepts_a_root_path_of_the_forced_length(shape, real_tokens, length_on_device):
    n, width, topk = shape
    bs = 12
    rng = random.Random(hash(shape) & 0xFFFF)
    trees = _random_parents(rng, bs, n, topk, max_depth=width - 1)
    next_token, next_sibling = _tree_tables(trees, n)
    candidates, target = _tokens(bs, n, seed=n * 10 + topk)

    for length in range(1, width + 1):
        accept_index, predict, num_correct = _buffers(bs, n, width)
        simulated_accept_tree(
            accept_index=accept_index,
            predict=predict,
            num_correct_drafts=num_correct,
            candidates=candidates if real_tokens else None,
            target_tokens=target if real_tokens else None,
            retrieve_index=_retrieve_index(bs, n),
            retrieve_next_token=next_token,
            retrieve_next_sibling=next_sibling,
            topk=topk,
            accept_len=(
                torch.tensor([length], device=_DEVICE) if length_on_device else length
            ),
            real_tokens=real_tokens,
        )
        torch.cuda.synchronize()

        for b, (parents, depths) in enumerate(trees):
            want = min(length - 1, max(depths))
            node = min(i for i in range(n) if depths[i] == want)
            path = [node]
            while parents[path[0]] >= 0:
                path.insert(0, parents[path[0]])
            assert path[0] == 0 and len(path) == want + 1
            rows = [b * n + i for i in path]
            assert accept_index[b].tolist() == rows + [-1] * (width - len(rows))
            assert int(num_correct[b]) == want

            got = predict[b * n : (b + 1) * n].tolist()
            if real_tokens:
                expect = [_SENTINEL] * n
                for j, i in enumerate(path[:-1]):
                    # a path row commits the next token on the path
                    expect[i] = int(candidates[b, path[j + 1]])
                # the last row commits the target's token: the bonus
                expect[path[-1]] = int(target[b, path[-1]])
            else:
                expect = [100] * n
            assert got == expect, (b, length, path)


# (draft steps, topk, draft tokens)
_BUILT_SHAPES = [(5, 2, 6), (5, 3, 6), (5, 2, 8), (5, 3, 8), (7, 2, 8), (7, 3, 8)]


@pytest.mark.parametrize("shape", _BUILT_SHAPES)
@pytest.mark.parametrize("real_tokens", [True, False])
def test_built_tree_after_a_real_verify_on_reused_memory(shape, real_tokens):
    """The serving sequence: the draft's tree builder, the greedy tree verify, then
    the forced acceptance over it, on memory earlier tensors left values in."""
    steps, topk, n = shape
    width = steps + 1
    for bs in (1, 7, 32):
        retrieve_index, next_token, next_sibling, candidates = _built_tree(
            bs, topk, steps, n, seed=bs * 10 + topk
        )
        _, target = _tokens(bs, n, seed=bs)
        parents = []
        for b in range(bs):
            parent = [-1] * n
            for p in range(n):
                child = int(next_token[b, p])
                while child != -1:
                    parent[child] = p
                    child = int(next_sibling[b, child])
            parents.append(parent)

        for length in range(1, width + 1):
            accept_index, predict, num_correct = _buffers(bs, n, width)
            accept_index.fill_(-1)
            predict.zero_()
            verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct,
                candidates=candidates,
                retrieve_index=retrieve_index,
                retrieve_next_token=next_token,
                retrieve_next_sibling=next_sibling,
                target_predict=target,
            )
            verified = predict.clone()
            _reuse_freed_memory()
            simulated_accept_tree(
                accept_index=accept_index,
                predict=predict,
                num_correct_drafts=num_correct,
                candidates=candidates if real_tokens else None,
                target_tokens=target if real_tokens else None,
                retrieve_index=retrieve_index,
                retrieve_next_token=next_token,
                retrieve_next_sibling=next_sibling,
                topk=topk,
                accept_len=length,
                real_tokens=real_tokens,
            )
            torch.cuda.synchronize()

            for b, parent in enumerate(parents):
                depths = [0] * n
                for i in range(1, n):
                    depths[i] = depths[parent[i]] + 1
                want = min(length - 1, max(depths))
                path = [min(i for i in range(n) if depths[i] == want)]
                while parent[path[0]] >= 0:
                    path.insert(0, parent[path[0]])
                rows = [int(retrieve_index[b, i]) for i in path]
                assert accept_index[b].tolist() == rows + [-1] * (width - len(rows))
                assert int(num_correct[b]) == want

                got = predict[b * n : (b + 1) * n].tolist()
                if real_tokens:
                    expect = verified[b * n : (b + 1) * n].tolist()
                    for j, i in enumerate(path[:-1]):
                        expect[i] = int(candidates[b, path[j + 1]])
                    expect[path[-1]] = int(target[b, path[-1]])
                else:
                    expect = [100] * n
                assert got == expect, (b, length, path)


@pytest.mark.parametrize("width", [4, 6, 8])
@pytest.mark.parametrize("real_tokens", [True, False])
def test_chain_shaped_tree_matches_the_chain_simulation(width, real_tokens):
    # a chain: node i's only child is i + 1, and the draft tokens equal the steps + 1
    n, bs = width, 7
    chain = torch.arange(1, n + 1, device=_DEVICE, dtype=torch.int64)
    chain[-1] = -1
    next_token = chain.expand(bs, n).contiguous()
    next_sibling = torch.full((bs, n), -1, device=_DEVICE, dtype=torch.int64)
    candidates, target = _tokens(bs, n, seed=width)
    mode = "real-draft-token" if real_tokens else "fixed"

    for length in range(1, width + 1):
        accept_index, predict, num_correct = _buffers(bs, n, width)
        simulated_accept_tree(
            accept_index=accept_index,
            predict=predict,
            num_correct_drafts=num_correct,
            candidates=candidates if real_tokens else None,
            target_tokens=target if real_tokens else None,
            retrieve_index=_retrieve_index(bs, n),
            retrieve_next_token=next_token,
            retrieve_next_sibling=next_sibling,
            topk=1,
            accept_len=length,
            real_tokens=real_tokens,
        )

        ref_index, ref_predict, ref_correct = _buffers(bs, n, width, first_rows=True)
        ref_index = generate_simulated_accept_index_device(
            accept_index=ref_index,
            predict=ref_predict,
            num_correct_drafts=ref_correct,
            candidates=candidates,
            target_predict=target,
            bs=bs,
            spec_steps=width - 1,
            simulate_acc_len=torch.tensor([length], device=_DEVICE),
            simulate_acc_token_mode=mode,
        )
        torch.cuda.synchronize()
        assert torch.equal(accept_index, ref_index.to(accept_index.dtype))
        assert torch.equal(num_correct, ref_correct)
        assert torch.equal(predict, ref_predict)


def test_shallow_tree_accepts_its_deepest_path():
    # the root with two children, each with two leaves: depth 2
    n, width, bs = 7, 6, 3
    parents = [-1, 0, 0, 1, 1, 2, 2]
    depths = [0, 1, 1, 2, 2, 2, 2]
    next_token, next_sibling = _tree_tables([(parents, depths)] * bs, n)
    candidates, target = _tokens(bs, n, seed=3)
    accept_index, predict, num_correct = _buffers(bs, n, width)
    simulated_accept_tree(
        accept_index=accept_index,
        predict=predict,
        num_correct_drafts=num_correct,
        candidates=candidates,
        target_tokens=target,
        retrieve_index=_retrieve_index(bs, n),
        retrieve_next_token=next_token,
        retrieve_next_sibling=next_sibling,
        topk=2,
        accept_len=5,
        real_tokens=True,
    )
    torch.cuda.synchronize()
    for b in range(bs):
        # the lowest-index node at the deepest level and its ancestors
        assert accept_index[b].tolist() == [b * n, b * n + 1, b * n + 3, -1, -1, -1]
        assert int(num_correct[b]) == 2


def test_helper_draws_the_length_and_averages_the_target():
    # a backbone as deep as the draft steps plus two extra leaves: every forced
    # length has a path
    n, width, bs, topk = 8, 6, 4, 2
    parents = [-1, 0, 1, 2, 3, 4, 0, 1]
    depths = [0, 1, 2, 3, 4, 5, 1, 2]
    next_token, next_sibling = _tree_tables([(parents, depths)] * bs, n)
    verify_input = SimpleNamespace(
        topk=topk,
        retrieve_index=_retrieve_index(bs, n),
        retrieve_next_token=next_token,
        retrieve_next_sibling=next_sibling,
    )
    assert simulated_accept_tree_supported(verify_input)
    assert not simulated_accept_tree_supported(
        SimpleNamespace(topk=1, retrieve_next_token=next_token)
    )
    assert not simulated_accept_tree_supported(
        SimpleNamespace(topk=2, retrieve_next_token=None)
    )

    candidates, target = _tokens(bs, n, seed=9)
    rng = simulated_acc_len_generator(17)
    lengths = []
    for _ in range(300):
        accept_index, predict, num_correct = _buffers(bs, n, width)
        out = generate_simulated_accept_index_tree(
            verify_input=verify_input,
            accept_index=accept_index,
            predict=predict,
            num_correct_drafts=num_correct,
            candidates=candidates,
            target_predict=target,
            simulate_acc_len=3.61,
            simulate_acc_method="match-expected",
            simulate_acc_token_mode="real-draft-token",
            generator=rng,
        )
        assert out is accept_index
        accepted = (accept_index >= 0).sum(dim=1)
        assert torch.equal(accepted, num_correct.to(accepted.dtype) + 1)
        assert len(set(accepted.tolist())) == 1  # one draw for the whole batch
        lengths.append(int(accepted[0]))
    assert set(lengths) == {3, 4}
    assert abs(sum(lengths) / len(lengths) - 3.61) < 0.1
