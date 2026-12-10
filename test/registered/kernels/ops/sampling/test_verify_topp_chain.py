"""verify_topp_chain draws one top-p target sample per EAGLE chain verify row; with the
fused chain acceptance it replaces the target-only tree sampler of a sampled verify.

- Every sample lies in the set FlashInfer's deterministic AIR top-p renorm keeps (ties
  at the threshold included), every kept token shows up, at the renormed law.
- Chain acceptance over the samples has the target-only sampler's joint law of (accept
  length, bonus token), per request temperature and top-p.
- Under a forced acceptance length the outputs equal the reference path's: forced
  length, real draft tokens, a target-argmax bonus with sampling_argmax's tie order.
- Equal (logits, key, state) give equal samples eagerly, under CUDA-graph replay and on
  another device; the device step advances once per call.
- Rows, calls, keys and rejection rounds draw independent coins.
- Rows past the round cap emit the raw-logit argmax and are counted.
"""

import math

import pytest
import torch
from flashinfer.sampling import top_p_renorm_probs

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.sampling.verify_topp_chain import (
    new_state,
    verify_topp_chain_sample,
)
from sglang.kernels.ops.speculative.eagle import chain_accept
from sglang.kernels.ops.speculative.sampling import (
    tree_speculative_sampling_target_only,
)
from sglang.srt.speculative.chain_topp_sampling import stream_key
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="thread-block clusters need SM90 or newer",
)

# A GLM-5-class vocabulary.
GLM_VOCAB = 154_880
KEY = stream_key(seed=1234, dp_rank=None, attn_dp_rank=0, worker_tag="port:17501")
# Every input is seeded, so a test passes or fails the same way on every run.
P_MIN = 1e-4


def _sample(
    logits, temperatures, top_ps, num_draft, *, key=KEY, state=None, argmax=False
):
    state = new_state(logits.device) if state is None else state
    return verify_topp_chain_sample(
        logits, temperatures, top_ps, num_draft, key, want_argmax=argmax, state=state
    )


def _chi2_pvalue(observed: torch.Tensor, expected: torch.Tensor) -> float:
    """Pearson chi-square over cells with expected > 0, cells below 5 pooled; the
    Wilson-Hilferty approximation of the upper tail."""
    observed, expected = (
        observed.double().flatten().cpu(),
        expected.double().flatten().cpu(),
    )
    assert observed[expected == 0].sum() == 0, "a zero-probability outcome occurred"
    observed, expected = observed[expected > 0], expected[expected > 0]
    small = expected < 5
    if small.any():
        observed = torch.cat([observed[~small], observed[small].sum().view(1)])
        expected = torch.cat([expected[~small], expected[small].sum().view(1)])
    dof = observed.numel() - 1
    if dof < 1:
        return 1.0
    stat = ((observed - expected) ** 2 / expected).sum().item()
    z = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return 0.5 * math.erfc(z / math.sqrt(2))


def _top_p_set64(logits, temperatures, top_ps):
    """fp64 reference: p = softmax(logits / T); a token is kept iff the mass strictly
    above it is below top_p, every token at top_p >= 1. Also the tokens within 1e-4 of
    a threshold below 1, where fp32 rounding may decide either way. Shapes [rows,
    vocab]; T and top_p per row."""
    p = torch.softmax(logits.double() / temperatures.double().view(-1, 1), dim=-1)
    vals, order = p.sort(dim=-1, descending=True)
    exclusive = vals.cumsum(-1) - vals
    first = torch.ones_like(vals, dtype=torch.bool)
    first[:, 1:] = vals[:, 1:] != vals[:, :-1]
    idx = torch.arange(vals.shape[1], device=vals.device).expand_as(vals)
    start = torch.where(first, idx, torch.zeros_like(idx)).cummax(dim=-1).values
    above = torch.empty_like(p).scatter_(-1, order, exclusive.gather(-1, start))
    top_p = top_ps.double().view(-1, 1)
    open_set = top_p >= 1
    return p, (above < top_p) | open_set, ((above - top_p).abs() < 1e-4) & ~open_set


def _chain_tree(bs: int, n: int, device):
    """retrieve_index / next_token / next_sibling of top-k 1 chains of n nodes."""
    index = torch.arange(bs * n, device=device, dtype=torch.int64).view(bs, n)
    nxt = torch.arange(1, n + 1, device=device, dtype=torch.int64).repeat(bs, 1)
    nxt[:, -1] = -1
    sibling = torch.full((bs, n), -1, device=device, dtype=torch.int64)
    return index, nxt, sibling


def _chain_outcome(*, samples, candidates, tree, bonus=None, simulated=None):
    """chain_accept over per-row samples, as the verify branch runs it."""
    bs, n = candidates.shape
    predict = torch.empty((bs * n,), dtype=torch.int32, device=candidates.device)
    accept_index = torch.empty((bs, n), dtype=torch.int32, device=candidates.device)
    num_correct = torch.empty((bs,), dtype=torch.int32, device=candidates.device)
    accept_lens, accept_index = chain_accept(
        predict=predict,
        accept_index=accept_index,
        num_correct_drafts=num_correct,
        candidates=candidates,
        retrieve_index=tree[0],
        retrieve_next_token=tree[1],
        retrieve_next_sibling=tree[2],
        target_predict=samples.view(bs, n),
        bonus_target=(samples if bonus is None else bonus).view(bs, n),
        simulated_acc_len=simulated,
        real_draft_tokens=simulated is not None,
        verify=True,
        finish=True,
    )
    return predict, accept_lens, accept_index


def _reference_outcome(*, logits, temperatures, top_ps, candidates, tree, gen):
    """The reference sampled verify: softmax, AIR top-p, target-only tree sampling."""
    bs, n = candidates.shape
    probs = torch.softmax(logits / temperatures.repeat_interleave(n, dim=0), dim=-1)
    probs = top_p_renorm_probs(
        probs, top_ps.repeat_interleave(n, dim=0), is_deterministic=True
    )
    predict = torch.zeros((bs * n,), dtype=torch.int32, device=logits.device)
    accept_index = torch.full((bs, n), -1, dtype=torch.int32, device=logits.device)
    num_correct = torch.zeros((bs,), dtype=torch.int32, device=logits.device)
    target_probs = probs.view(bs, n, -1)
    tree_speculative_sampling_target_only(
        predict,
        accept_index,
        num_correct,
        candidates,
        tree[0],
        tree[1],
        tree[2],
        torch.rand((bs, n), device=logits.device, generator=gen),
        torch.rand((bs,), device=logits.device, generator=gen),
        target_probs,
        torch.zeros_like(target_probs),
        1.0,
        1.0,
        True,
    )
    return predict, num_correct + 1, accept_index


@pytest.mark.parametrize("kind", ["dense", "peaked", "ties"])
@pytest.mark.parametrize(
    "top_p,temperature", [(0.5, 1.0), (0.9, 0.7), (0.95, 1.0), (0.95, 1.3)]
)
def test_samples_follow_air_top_p_renorm(kind, top_p, temperature):
    """The kept set is FlashInfer's AIR top-p set (v >= v*, ties at v* kept), and the
    samples follow its renormed law where every kept token has an expected count."""
    distinct, copies, calls = 4, 1024, 4
    gen = torch.Generator(device="cuda").manual_seed(17 + int(top_p * 100))
    base = torch.randn(distinct, GLM_VOCAB, device="cuda", generator=gen)
    if kind == "ties":
        base = torch.round(base * 2) / 2
    if kind == "peaked":
        base = base * torch.exp(
            torch.empty(distinct, 1, device="cuda").uniform_(0.0, 3.2, generator=gen)
        )
    logits = base.repeat_interleave(copies, dim=0)
    rows = logits.shape[0]
    temperatures = torch.full((rows, 1), temperature, device="cuda")
    top_ps = torch.full((rows,), top_p, device="cuda")
    owner = torch.arange(rows, device="cuda") // copies
    counts = torch.zeros(distinct, GLM_VOCAB, dtype=torch.int64, device="cuda")
    state = new_state(torch.device("cuda"))
    for _ in range(calls):
        tokens, _ = _sample(logits, temperatures, top_ps, 1, state=state)
        counts.index_put_(
            (owner, tokens.long()), torch.ones_like(owner), accumulate=True
        )

    air = top_p_renorm_probs(
        torch.softmax(base / temperature, dim=-1), top_p, is_deterministic=True
    )
    _, keep64, ambiguous = _top_p_set64(
        base,
        torch.full((distinct,), temperature, device="cuda"),
        torch.full((distinct,), top_p, device="cuda"),
    )
    # The fp64 definition the kernel implements is the AIR set off the rounding band.
    assert not (((air > 0) != keep64) & ~ambiguous).any()
    sampled = counts > 0
    assert not (sampled & (air == 0) & ~ambiguous).any()
    expected = air.double() * copies * calls
    assert not ((expected >= 30) & ~sampled).any()
    for row in range(distinct):
        kept = air[row] > 0
        if expected[row][kept].min() >= 5 and not ambiguous[row].any():
            assert _chi2_pvalue(counts[row], expected[row]) > P_MIN


def test_chain_law_matches_target_only_sampler():
    """Accepting drafts while they equal per-row samples has the joint law of the
    target-only tree sampler: P(L = k + 1, bonus z) = A_k p_k(z), z != d_{k+1} for
    k < n - 1, A_k the product of the accepted drafts' renormed probabilities.
    Requests alternate between (T 1, top_p 0.9) and (T 0.7, top_p 1)."""
    n, vocab, bs, calls = 4, 4096, 2048, 16
    gen = torch.Generator(device="cuda").manual_seed(29)
    head = torch.tensor([0.34, 0.24, 0.16, 0.10, 0.07, 0.05], device="cuda").log()
    head_tokens = torch.stack(
        [torch.arange(6, device="cuda") * 7 + 3 + i for i in range(n)]
    )
    row_logits = torch.full(
        (n, vocab), math.log(0.04 / (vocab - 6)), device="cuda"
    ) + 0.3 * torch.randn(n, vocab, device="cuda", generator=gen)
    for i in range(n):
        row_logits[i, head_tokens[i]] = head
    drafts = torch.stack([head_tokens[0, 0], head_tokens[1, 1], head_tokens[2, 0]])
    logits = row_logits.repeat(bs, 1)
    group_b = torch.arange(bs, device="cuda") % 2 == 1
    temperatures = torch.where(group_b, 0.7, 1.0).view(bs, 1).float()
    top_ps = torch.where(group_b, 1.0, 0.9).float()
    candidates = torch.cat([torch.tensor([5], device="cuda"), drafts]).repeat(bs, 1)
    tree = _chain_tree(bs, n, "cuda")

    def histogram(outcomes):
        """[2 groups, n lengths, 7 categories]: the bonus among row L-1's head tokens,
        or the tail."""
        hist = torch.zeros(2, n, 7, dtype=torch.int64, device="cuda")
        for predict, lens, accept_index in outcomes:
            k = (lens - 1).long()
            bonus = predict[accept_index.gather(1, k.view(-1, 1)).view(-1).long()]
            match = bonus.view(-1, 1).long() == head_tokens[k]
            cat = torch.where(match.any(1), match.int().argmax(1), 6)
            hist.index_put_(
                (group_b.long(), k, cat), torch.ones_like(k), accumulate=True
            )
        return hist

    state = new_state(torch.device("cuda"))
    ours = histogram(
        _chain_outcome(
            samples=_sample(logits, temperatures, top_ps, n, state=state)[0],
            candidates=candidates,
            tree=tree,
        )
        for _ in range(calls)
    )
    reference = histogram(
        _reference_outcome(
            logits=logits,
            temperatures=temperatures,
            top_ps=top_ps,
            candidates=candidates,
            tree=tree,
            gen=gen,
        )
        for _ in range(calls)
    )

    for g, (temperature, top_p) in enumerate([(1.0, 0.9), (0.7, 1.0)]):
        p, keep, ambiguous = _top_p_set64(
            row_logits,
            torch.full((n,), temperature, device="cuda"),
            torch.full((n,), top_p, device="cuda"),
        )
        assert not ambiguous.any()
        p = torch.where(keep, p, 0.0)
        p = p / p.sum(-1, keepdim=True)
        law = torch.zeros(n, 7, dtype=torch.float64, device="cuda")
        reach = 1.0
        for k in range(n):
            law[k, :6] = reach * p[k, head_tokens[k]]
            law[k, 6] = reach * (p[k].sum() - p[k, head_tokens[k]].sum())
            if k < n - 1:
                draft_cat = (head_tokens[k] == drafts[k]).int().argmax()
                law[k, draft_cat] = 0.0
                reach = reach * p[k, drafts[k]]
        assert abs(law.sum().item() - 1.0) < 1e-9
        total = (bs // 2) * calls
        assert _chi2_pvalue(reference[g], law * total) > P_MIN
        assert _chi2_pvalue(ours[g], law * total) > P_MIN


@pytest.mark.parametrize("where", ["device", "host"])
@pytest.mark.parametrize("length", [1, 3, 6])
def test_forced_acceptance_matches_reference_path(length, where):
    """SGLANG_SIMULATE_ACC_LEN with real draft tokens, its length staged on the device
    (chain_accept finishes) or drawn on the host (simulated_accept after the verify):
    the forced length, the next drafts as accepted tokens and the target argmax as the
    bonus, whatever was sampled. The kernel's argmax keeps sampling_argmax's order (ties
    to the lower index) across rows with tied maxima and -inf entries."""
    from sglang.kernels.ops.speculative.simulated_accept import simulated_accept

    n, bs = 6, 64
    gen = torch.Generator(device="cuda").manual_seed(31)
    logits = torch.randn(bs * n, GLM_VOCAB, device="cuda", generator=gen)
    row_max = logits.max(dim=-1).values
    logits[0::3, 777] = row_max[0::3] + 1.0
    logits[0::3, 99_001] = row_max[0::3] + 1.0
    logits[1::3, : GLM_VOCAB // 2] = float("-inf")
    temperatures = torch.ones((bs, 1), device="cuda")
    top_ps = torch.full((bs,), 0.95, device="cuda")
    candidates = torch.randint(
        0, GLM_VOCAB, (bs, n), device="cuda", generator=gen, dtype=torch.int64
    )
    tree = _chain_tree(bs, n, "cuda")
    simulated = torch.tensor([length], device="cuda", dtype=torch.int64)

    tokens, argmax = _sample(logits, temperatures, top_ps, n, argmax=True)
    target_argmax = sampling_argmax(logits)
    assert torch.equal(argmax, target_argmax)
    ref_predict, ref_lens, ref_index = _reference_outcome(
        logits=logits,
        temperatures=temperatures,
        top_ps=top_ps,
        candidates=candidates,
        tree=tree,
        gen=gen,
    )
    ref_num = ref_lens - 1

    if where == "device":
        predict, lens, index = _chain_outcome(
            samples=tokens,
            candidates=candidates,
            tree=tree,
            bonus=argmax,
            simulated=simulated,
        )
        ref_lens, ref_index = chain_accept(
            predict=ref_predict,
            accept_index=ref_index,
            num_correct_drafts=ref_num,
            candidates=candidates,
            retrieve_index=tree[0],
            retrieve_next_token=tree[1],
            retrieve_next_sibling=tree[2],
            target_predict=None,
            bonus_target=target_argmax.view(bs, n),
            simulated_acc_len=simulated,
            real_draft_tokens=True,
            verify=False,
            finish=True,
        )
    else:
        predict = torch.empty((bs * n,), dtype=torch.int32, device="cuda")
        index = torch.empty((bs, n), dtype=torch.int32, device="cuda")
        num = torch.empty((bs,), dtype=torch.int32, device="cuda")
        chain_accept(
            predict=predict,
            accept_index=index,
            num_correct_drafts=num,
            candidates=candidates,
            retrieve_index=tree[0],
            retrieve_next_token=tree[1],
            retrieve_next_sibling=tree[2],
            target_predict=tokens.view(bs, n),
            bonus_target=argmax.view(bs, n),
            simulated_acc_len=None,
            real_draft_tokens=True,
            verify=True,
            finish=False,
        )

        def forced(predict, index, num, bonus):
            return simulated_accept(
                accept_indices=index,
                predict_tokens=predict,
                num_correct_drafts=num,
                candidate_tokens=candidates,
                target_tokens=bonus.view(bs, n),
                width=n,
                num_accept_tokens=length,
                real_tokens=True,
            )

        index = forced(predict, index, num, argmax)
        lens = num + 1
        ref_index = forced(ref_predict, ref_index, ref_num, target_argmax)
        ref_lens = ref_num + 1
    assert torch.equal(lens, ref_lens)
    assert (lens == length).all()
    assert torch.equal(index, ref_index)
    taken = index[:, :length].long()
    assert torch.equal(predict[taken], ref_predict[taken])


def test_equal_inputs_give_equal_samples_eager_graph_and_device():
    """The rank-0 broadcast is gone, so every attention-TP rank must draw the same
    tokens from the same logits and key: eagerly, under CUDA-graph replay (the device
    step, not the host, advances the coins) and on another GPU."""
    n, bs, calls = 6, 32, 3
    gen = torch.Generator(device="cuda").manual_seed(37)
    logits = torch.randn(bs * n, GLM_VOCAB, device="cuda", generator=gen)
    temperatures = torch.linspace(0.6, 1.4, bs, device="cuda").view(bs, 1)
    top_ps = torch.full((bs,), 0.95, device="cuda")

    def eager(device):
        state = new_state(device)
        args = [t.to(device) for t in (logits, temperatures, top_ps)]
        out = [_sample(*args, n, state=state)[0].cpu() for _ in range(calls)]
        assert state.tolist() == [calls, 0, state[2].item(), state[3].item()]
        return out

    first = eager(torch.device("cuda"))
    assert all(torch.equal(a, b) for a, b in zip(first, eager(torch.device("cuda"))))
    assert not torch.equal(first[0], first[1])

    state = new_state(torch.device("cuda"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens, _ = _sample(logits, temperatures, top_ps, n, state=state)
    assert state.tolist() == [0, 0, 0, 0]
    replayed = []
    for _ in range(calls):
        graph.replay()
        replayed.append(tokens.cpu())
    assert all(torch.equal(a, b) for a, b in zip(first, replayed))

    if torch.cuda.device_count() > 1:
        with torch.cuda.device(1):
            other = eager(torch.device("cuda", 1))
        assert all(torch.equal(a, b) for a, b in zip(first, other))


def _independent(a: torch.Tensor, b: torch.Tensor, k: int) -> float:
    """p-value of (a, b) pairs, each uniform on k tokens, being independent."""
    cells = torch.bincount((a.long() * k + b.long()), minlength=k * k)
    return _chi2_pvalue(cells, torch.full((k * k,), a.numel() / (k * k)))


def test_rows_calls_and_dp_groups_draw_independently():
    """Coins differ per row, per call (device step) and per key: two attention-DP
    groups holding the same logits must not draw the same tokens."""
    rows, k = 16384, 4
    logits = torch.full((rows, 4096), float("-inf"), device="cuda")
    logits[:, :k] = 0.0
    temperatures = torch.ones((rows, 1), device="cuda")
    state = new_state(torch.device("cuda"))
    a, _ = _sample(logits, temperatures, None, 1, state=state)
    b, _ = _sample(logits, temperatures, None, 1, state=state)
    other_dp = stream_key(
        seed=1234, dp_rank=None, attn_dp_rank=1, worker_tag="port:17501"
    )
    c, _ = _sample(logits, temperatures, None, 1, key=other_dp)
    assert _independent(a[0::2], a[1::2], k) > P_MIN
    assert _independent(a, b, k) > P_MIN
    assert _independent(a, c, k) > P_MIN


def test_rejection_rounds_draw_fresh_coins():
    """Top-p set {a: 0.3, b: 0.2} over a 0.5 tail: round 0 lands in the tail half the
    time, and the later rounds must still give a : b = 0.6 : 0.4 (a reused coin
    skews it). The multi-round counter counts those rows."""
    rows, vocab = 16384, 4096
    gen = torch.Generator(device="cuda").manual_seed(41)
    row = torch.full((vocab,), float("-inf"), device="cuda")
    row[100], row[200] = math.log(0.3), math.log(0.2)
    row[300:2300] = math.log(0.5 / 2000) + 0.01 * torch.randn(
        2000, device="cuda", generator=gen
    )
    logits = row.repeat(rows, 1)
    state = new_state(torch.device("cuda"))
    tokens, _ = _sample(
        logits,
        torch.ones((rows, 1), device="cuda"),
        torch.full((rows,), 0.45, device="cuda"),
        1,
        state=state,
    )
    p, keep, ambiguous = _top_p_set64(
        row.view(1, -1),
        torch.ones(1, device="cuda"),
        torch.full((1,), 0.45, device="cuda"),
    )
    assert keep.sum() == 2 and not ambiguous.any()
    assert ((tokens == 100) | (tokens == 200)).all()
    law = torch.stack([p[0, 100], p[0, 200]]) / (p[0, 100] + p[0, 200])
    observed = torch.stack([(tokens == 100).sum(), (tokens == 200).sum()])
    assert _chi2_pvalue(observed, law * rows) > P_MIN
    _, _, multi_round, capped = state.tolist()
    # P(round 0 lands in the tail) = p(tail) ~ 0.5.
    assert abs(multi_round / rows - p[0, 300:2300].sum().item()) < 0.02
    assert capped == 0


def test_round_cap_takes_the_argmax_and_is_counted():
    """top_p 0 rejects every round: past the round cap each row emits the raw-logit
    argmax and counts as capped; top_p 1 counts nothing."""
    rows = 256
    gen = torch.Generator(device="cuda").manual_seed(43)
    logits = torch.randn(rows, GLM_VOCAB, device="cuda", generator=gen)
    temperatures = torch.full((rows, 1), 0.5, device="cuda")
    state = new_state(torch.device("cuda"))
    tokens, _ = _sample(
        logits, temperatures, torch.zeros((rows,), device="cuda"), 1, state=state
    )
    assert torch.equal(tokens.long(), logits.argmax(dim=-1))
    assert state.tolist() == [1, 0, rows, rows]
    state = new_state(torch.device("cuda"))
    _sample(logits, temperatures, torch.ones((rows,), device="cuda"), 1, state=state)
    assert state.tolist() == [1, 0, 0, 0]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
