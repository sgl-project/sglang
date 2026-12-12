"""Rejection sampling for an EAGLE draft tree (topk > 1).

The verify kernel is checked against a plain-Python walk that uses the same coins,
and for the distribution of the token it commits. The draft's sampled children
(``draft_tree_children``) are checked on their own, and then together with the
tree builder and the kernel on a toy two-step model: the tokens a request commits
must follow the target model, whatever the draft proposes.
"""

import random

import pytest
import torch

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.kernels.ops.speculative.tree_reject_sampling import (
    tree_rejection_sampling,
)
from sglang.srt.speculative.eagle_utils import (
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.speculative.spec_utils import (
    _TREE_DEPTH_FACTOR,
    draft_tree_children,
    draft_tree_node_rows,
    select_top_k_tokens,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

# a draft tree is verified by rejection sampling on ROCm only
register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd")

if not (is_hip() and torch.cuda.is_available()):
    pytest.skip(
        "the tree rejection-sampling kernel is used on ROCm GPUs only.",
        allow_module_level=True,
    )

_DEVICE = "cuda"


def _tables(parents, n):
    next_token, next_sibling, last_child = [-1] * n, [-1] * n, {}
    for i in range(1, n):
        p = parents[i]
        if p in last_child:
            next_sibling[last_child[p]] = i
        else:
            next_token[p] = i
        last_child[p] = i
    return next_token, next_sibling


def _walk(parents, tokens, node_row, target, rows, coins, width):
    """The accepted nodes and the distribution the last token is drawn from."""
    n, cur, path = len(parents), 0, [0]
    while len(path) < width:
        children = [c for c in range(1, n) if parents[c] == cur]
        if not children:
            return path, target[cur].double()
        p = target[cur].double().clone()
        q = rows[node_row[cur]].double().clone()
        accepted = -1
        for c in children:
            x = tokens[c]
            if coins[c] * q[x] < p[x]:
                accepted = c
                break
            p = (p - q).clamp_min(0)
            p = p / p.sum()
            q[x] = 0
            q = q / q.sum()
        if accepted < 0:
            return path, p
        cur = accepted
        path.append(cur)
    return path, target[cur].double()


def _run(candidates, next_token, next_sibling, node_row, target, rows, width, topk):
    bs, n = candidates.shape
    predict = torch.full((bs * n,), -7, dtype=torch.int32, device=_DEVICE)
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device=_DEVICE)
    accepted = torch.full((bs,), -9, dtype=torch.int32, device=_DEVICE)
    coins = torch.rand(bs, n, device=_DEVICE)
    final_coins = torch.rand(bs, device=_DEVICE)
    # memory earlier tensors left values in, as a long-running server has
    junk = [torch.full((s,), 1e9, device=_DEVICE) for s in (64, 256, 1024, 4096)]
    del junk
    tree_rejection_sampling(
        predicts=predict,
        accept_index=accept_index,
        accept_token_num=accepted,
        candidates=candidates,
        retrive_index=torch.arange(bs * n, device=_DEVICE).view(bs, n),
        retrive_next_token=next_token,
        retrive_next_sibling=next_sibling,
        node_row=node_row,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=target,
        draft_rows=rows,
        max_children=topk,
    )
    torch.cuda.synchronize()
    return predict, accept_index, accepted, coins, final_coins


# (vocab, draft tokens, accept_index width, topk)
@pytest.mark.parametrize(
    "shape", [(97, 6, 6, 2), (4173, 8, 8, 3), (9000, 8, 6, 3), (5000, 6, 4, 2)]
)
def test_matches_a_walk_with_the_same_coins(shape):
    vocab, n, width, topk = shape
    rng = random.Random(vocab)
    torch.manual_seed(vocab)
    bs, num_rows = 9, n
    for _ in range(12):
        target = torch.rand(bs, n, vocab, device=_DEVICE) ** 6
        target = (target / target.sum(-1, keepdim=True)).contiguous()
        rows = 0.6 * target[:, torch.randint(0, n, (num_rows,))] + 0.4 * (
            torch.rand(bs, num_rows, vocab, device=_DEVICE) ** 6
        )
        rows = (rows / rows.sum(-1, keepdim=True)).contiguous()
        trees = []
        for b in range(bs):
            parents, depths = [-1], [0]
            for i in range(1, n):
                free = [
                    j
                    for j in range(i)
                    if parents.count(j) < topk and depths[j] < width - 1
                ]
                p = rng.choice(free)
                parents.append(p)
                depths.append(depths[p] + 1)
            node_row, used = [-1] * n, 0
            for j in range(n):
                if j in parents:
                    node_row[j], used = used, used + 1
            tokens = [rng.randrange(vocab)]
            for i in range(1, n):
                # siblings are distinct: draws without replacement from the row
                q = rows[b, node_row[parents[i]]].clone()
                q[[tokens[c] for c in range(1, i) if parents[c] == parents[i]]] = 0
                tokens.append(int(torch.multinomial(q, 1)))
            trees.append((parents, tokens, node_row, *_tables(parents, n)))

        def as_tensor(k, dtype):
            return torch.tensor([t[k] for t in trees], device=_DEVICE, dtype=dtype)

        predict, accept_index, accepted, coins, final_coins = _run(
            as_tensor(1, torch.int64),
            as_tensor(3, torch.int64),
            as_tensor(4, torch.int64),
            as_tensor(2, torch.int32),
            target,
            rows,
            width,
            topk,
        )
        for b, (parents, tokens, node_row, _, _) in enumerate(trees):
            path, last = _walk(
                parents,
                tokens,
                node_row,
                target[b].cpu(),
                rows[b].cpu(),
                coins[b].tolist(),
                width,
            )
            want = [b * n + j for j in path] + [-1] * (width - len(path))
            assert accept_index[b].tolist() == want
            assert int(accepted[b]) == len(path) - 1
            for node, child in zip(path, path[1:]):
                # an accepted node's row commits the next token on the path
                assert int(predict[b * n + node]) == tokens[child]
            # the last node's row commits the CDF inversion of its distribution
            token = int(predict[b * n + path[-1]])
            cdf = torch.cumsum(last / last.sum(), 0)
            u = float(final_coins[b])
            assert float(last[token]) > 0
            assert float(cdf[token]) > u - 1e-4
            assert token == 0 or float(cdf[token - 1]) < u + 1e-4


@pytest.mark.parametrize("topk", [1, 2, 3])
def test_committed_token_follows_the_target(topk):
    # one node whose topk children are drawn without replacement from q
    vocab, bs, n = 23, 400_000, topk + 1
    torch.manual_seed(topk)
    p = torch.rand(vocab, device=_DEVICE) ** 3
    p[:5] = 0  # a top-p style truncation of the target
    p = p / p.sum()
    q = torch.rand(vocab, device=_DEVICE) ** 2
    q = q / q.sum()
    gumbel = -torch.log(-torch.log(torch.rand(bs, vocab, device=_DEVICE)))
    children = (q.log() + gumbel).topk(topk, dim=-1).indices
    candidates = torch.cat([torch.zeros_like(children[:, :1]), children], 1)
    next_token = torch.full((bs, n), -1, dtype=torch.int64, device=_DEVICE)
    next_token[:, 0] = 1
    next_sibling = torch.full((bs, n), -1, dtype=torch.int64, device=_DEVICE)
    for i in range(1, topk):
        next_sibling[:, i] = i + 1
    node_row = torch.full((bs, n), -1, dtype=torch.int32, device=_DEVICE)
    node_row[:, 0] = 0
    predict, _, accepted, _, _ = _run(
        candidates.contiguous(),
        next_token,
        next_sibling,
        node_row,
        p.expand(bs, n, vocab).contiguous(),
        q.expand(bs, 1, vocab).contiguous(),
        2,
        topk,
    )
    committed = predict.view(bs, n)[:, 0].long()
    freq = torch.bincount(committed, minlength=vocab).float() / bs
    assert (freq - p).abs().max().item() < 0.004
    if topk == 1:
        # the standard speculative sampling acceptance: sum min(p, q)
        rate = accepted.float().mean().item()
        assert abs(rate - torch.minimum(p, q).sum().item()) < 0.004


def test_draft_children_are_ordered_draws_without_replacement():
    torch.manual_seed(0)
    rows, vocab, topk = 200_000, 9, 3
    q = torch.rand(vocab, device=_DEVICE) ** 2
    q = q / q.sum()
    parent_u = torch.rand(rows, device=_DEVICE) * 3
    greedy = torch.zeros(rows, dtype=torch.bool, device=_DEVICE)
    greedy[:1000] = True
    factor, index, child_u = draft_tree_children(
        q.expand(rows, vocab), parent_u, topk, greedy
    )
    assert factor.shape == index.shape == child_u.shape == (rows, topk)
    # the best child keeps the row's score; later siblings rank below it, in order
    assert torch.allclose(
        factor[:, 0], torch.full_like(factor[:, 0], _TREE_DEPTH_FACTOR)
    )
    assert bool((factor[:, 1:] <= factor[:, :-1]).all()) and bool((factor > 0).all())
    assert bool((index[:, 0] != index[:, 1]).all())
    assert bool((index[:, 1] != index[:, 2]).all())
    assert bool((index[:, 0] != index[:, 2]).all())
    # greedy rows take the top-k of q
    assert torch.equal(index[:1000], q.topk(topk).indices.expand(1000, topk))
    # the first child is a draw from q; the second from q without the first
    sampled = index[1000:]
    first = torch.bincount(sampled[:, 0], minlength=vocab).float() / sampled.shape[0]
    assert (first - q).abs().max().item() < 0.006
    after = sampled[sampled[:, 0] == 0][:, 1]
    second = torch.bincount(after, minlength=vocab).float() / after.shape[0]
    want = q.clone()
    want[0] = 0
    assert (second - want / want.sum()).abs().max().item() < 0.02


def test_node_rows_map_kept_nodes_to_forwarded_rows():
    # forwarded rows: the root, then candidates 0 and 1, then candidates 4 and 2
    parent_list = torch.tensor([[-1, 0, 1, 4, 2]], device=_DEVICE)
    kept = torch.tensor([[0, 1, 2, 3, 4]], device=_DEVICE)
    rows = draft_tree_node_rows(parent_list, kept)
    assert rows.dtype == torch.int32
    assert rows.tolist() == [[0, 1, 2, 4, -1, 3]]


@pytest.mark.parametrize("shape", [(2, 4), (2, 6), (3, 5), (3, 8)])
def test_draft_tree_and_verify_follow_the_target_model(shape):
    """The serving sequence on a toy model with two draft steps: sampled children,
    the tree builder, the verify. Tokens the verify did not commit are drawn from
    the target, so (t1, t2) must follow p(t1) p(t2 | t1)."""
    topk, num_draft_tokens = shape
    steps, vocab, bs = 2, 6, 300_000
    torch.manual_seed(topk * 10 + num_draft_tokens)

    def dist(*size, power):
        x = torch.rand(*size, device=_DEVICE) ** power
        return x / x.sum(-1, keepdim=True)

    q0, q1 = dist(vocab, power=2), dist(vocab, vocab, power=2)
    p0, p1 = dist(vocab, power=3), dist(vocab, vocab, power=3)
    p2 = dist(vocab, power=1)

    root_q = q0.expand(bs, vocab).contiguous()
    topk_p, topk_index, child_u = draft_tree_children(
        root_q, torch.zeros(bs, device=_DEVICE), topk
    )
    score_list, token_list, parents_list, row_probs = [], [], [], [root_q]
    scores = None
    for i in range(steps):
        input_ids, _, scores, tree_info = select_top_k_tokens(
            i, topk_p, topk_index, None, scores, topk
        )
        score_list.append(tree_info[0])
        token_list.append(tree_info[1])
        parents_list.append(tree_info[2])
        if i == steps - 1:
            break
        row_q = q1[input_ids]
        topk_p, topk_index, child_u = draft_tree_children(
            row_q, child_u.flatten(), topk
        )
        row_probs.append(row_q.view(bs, topk, vocab))
    parent_list, top_scores_index, draft_tokens = organize_draft_results(
        score_list, token_list, parents_list, num_draft_tokens
    )
    seq_lens = torch.full((bs,), 8, device=_DEVICE, dtype=torch.int64)
    _, _, retrieve_index, next_token, next_sibling, tokens = (
        build_tree_kernel_efficient(
            torch.zeros(bs, dtype=torch.int64, device=_DEVICE),
            parent_list,
            top_scores_index,
            draft_tokens,
            seq_lens,
            int(seq_lens.sum()),
            topk,
            steps,
            num_draft_tokens,
            TreeMaskMode.QLEN_ONLY,
        )
    )
    tokens = tokens.view(bs, num_draft_tokens)
    node_row = draft_tree_node_rows(parent_list, top_scores_index)
    rows = torch.cat([row_probs[0].unsqueeze(1), *row_probs[1:]], dim=1).contiguous()

    # each node's target row: p0 at the root, p1 after a first token, p2 after two
    parent = torch.full((bs, num_draft_tokens), -1, dtype=torch.int64, device=_DEVICE)
    ar = torch.arange(bs, device=_DEVICE)
    for node in range(num_draft_tokens):
        child = next_token[:, node]
        for _ in range(topk):
            live = child >= 0
            parent[ar[live], child[live]] = node
            child = torch.where(live, next_sibling[ar, child.clamp_min(0)], child)
    target = p2.expand(bs, num_draft_tokens, vocab).clone()
    target[:, 0] = p0
    depth1 = parent == 0
    target[depth1] = p1[tokens[depth1]]

    predict = torch.zeros(bs * num_draft_tokens, dtype=torch.int32, device=_DEVICE)
    accept_index = torch.full((bs, steps + 1), -1, dtype=torch.int32, device=_DEVICE)
    accepted = torch.zeros(bs, dtype=torch.int32, device=_DEVICE)
    tree_rejection_sampling(
        predicts=predict,
        accept_index=accept_index,
        accept_token_num=accepted,
        candidates=tokens.contiguous(),
        retrive_index=retrieve_index,
        retrive_next_token=next_token,
        retrive_next_sibling=next_sibling,
        node_row=node_row,
        uniform_samples=torch.rand(bs, num_draft_tokens, device=_DEVICE),
        uniform_samples_for_final_sampling=torch.rand(bs, device=_DEVICE),
        target_probs=target.contiguous(),
        draft_rows=rows,
        max_children=topk,
    )
    torch.cuda.synchronize()

    predict = predict.long()
    t1 = predict[accept_index[:, 0].long()]
    second = accept_index[:, 1].long()
    drawn = torch.multinomial(p1[t1], 1).squeeze(1)
    t2 = torch.where(second >= 0, predict[second.clamp_min(0)], drawn)
    joint = torch.bincount(t1 * vocab + t2, minlength=vocab * vocab).float() / bs
    assert (joint.view(vocab, vocab) - p0[:, None] * p1).abs().max().item() < 0.004
    # the draft is used: its first token is accepted often
    assert float((accepted >= 1).float().mean()) > 0.2
