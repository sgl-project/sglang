"""Unit tests for fast HIP top-p renorm, fused softmax+top-p, and sparse-q block verification."""

from __future__ import annotations

import itertools
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton
from sglang.kernels.ops.sampling.top_p_renorm_hip import (
    softmax_temp_top_p_renorm_hip,
    top_p_renorm_probs_hip,
)
from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_sampling
from sglang.kernels.ops.speculative.reject_sampling import (
    can_use_sparse_q_verify,
    chain_speculative_sampling_sparse_q,
    chain_speculative_sampling_triton,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=45, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"


@pytest.fixture(autouse=True)
def runtime_context():
    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        yield
    finally:
        reset_context()


def _fp64_top_p_ref(probs: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    p64 = probs.double()
    sorted_p = torch.sort(p64, dim=-1).values
    cdf = torch.cumsum(sorted_p, dim=-1)
    target = (1.0 - top_ps.double()).unsqueeze(1)
    cutoff = torch.searchsorted(cdf, target).clamp_(max=probs.shape[-1] - 1)
    pivot = sorted_p.gather(1, cutoff)
    kept = torch.where(p64 >= pivot, p64, 0.0)
    return (kept / kept.sum(dim=-1, keepdim=True)).float()


def _make_sparse_and_dense(
    B: int,
    L: int,
    V: int,
    K: int,
    *,
    seed: int = 42,
    unary_slots: int = 0,
    dup_last_wins: bool = False,
    top_p: float = 1.0,
):
    torch.manual_seed(seed)
    gamma = L - 1
    logits = torch.randn(B * L, V, device=DEVICE) * 2.2
    if V >= 32:
        logits[:, : min(32, V)] += torch.linspace(10.0, 3.0, min(32, V), device=DEVICE)
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        probs = top_p_renorm_probs_triton(probs, top_p)
    target = probs.view(B, L, V)

    if gamma == 0:
        q_ids = torch.empty((B, 0, K), dtype=torch.int64, device=DEVICE)
        q_vals = torch.empty((B, 0, K), dtype=torch.float32, device=DEVICE)
        draft_dense = torch.empty((B, 0, V), dtype=torch.float32, device=DEVICE)
        candidates = torch.zeros((B, 1), dtype=torch.int64, device=DEVICE)
        return target, draft_dense, q_ids, q_vals, candidates

    q_ids = torch.empty((B, gamma, K), dtype=torch.int64, device=DEVICE)
    for b in range(B):
        for s in range(gamma):
            if K <= V and V <= 4096:
                q_ids[b, s] = torch.randperm(V, device=DEVICE)[:K]
            else:
                n_top = min(K // 2, min(32, V))
                top = torch.arange(n_top, device=DEVICE)
                rem = K - n_top
                step_v = max(1, (V - n_top) // max(rem, 1))
                off = int(torch.randint(0, max(1, step_v), (1,)).item())
                rest = (n_top + off + torch.arange(rem, device=DEVICE) * step_v).clamp(
                    max=V - 1
                )
                ids = torch.cat([top, rest])
                q_ids[b, s] = ids[torch.randperm(K, device=DEVICE)]

    gathered_p = target[:, :gamma, :].gather(-1, q_ids).clamp_min(1e-7)
    q_scores = torch.log(gathered_p) + torch.randn(B, gamma, K, device=DEVICE) * 0.7
    q_vals = F.softmax(q_scores, dim=-1)

    if unary_slots > 0:
        u_cnt = min(unary_slots, gamma)
        u_tok = torch.randint(0, V, (B, u_cnt, 1), device=DEVICE)
        q_ids[:, :u_cnt, :] = u_tok.expand(-1, -1, K)
        q_vals[:, :u_cnt, :] = 1.0

    if dup_last_wins and K >= 4:
        q_ids[:, :, 0] = q_ids[:, :, K - 1]
        q_vals[:, :, 0] = 0.77
        q_vals.clamp_(0.0, 1.0)

    draft_dense = torch.zeros((B, gamma, V), dtype=torch.float32, device=DEVICE)
    if dup_last_wins:
        for k in range(K):
            draft_dense.scatter_(-1, q_ids[:, :, k : k + 1], q_vals[:, :, k : k + 1])
    else:
        draft_dense.scatter_(-1, q_ids, q_vals)

    row_sum = draft_dense.sum(-1)
    safe_d = torch.where(
        (row_sum > 0)[..., None], draft_dense, torch.full_like(draft_dense, 1.0 / V)
    )
    picks = torch.multinomial(safe_d.view(B * gamma, V), 1).view(B, gamma)
    candidates = torch.cat(
        [torch.zeros((B, 1), dtype=torch.int64, device=DEVICE), picks], dim=1
    )
    return target, draft_dense, q_ids, q_vals, candidates


@pytest.mark.skipif(not is_hip(), reason="HIP radix-histogram top-p renorm tests")
@pytest.mark.parametrize("M", [1, 4, 64, 264, 384])
@pytest.mark.parametrize("top_p", [0.1, 0.5, 0.9, 0.95, 0.99, 1.0])
def test_hip_top_p_renorm_agentx_shapes(M, top_p):
    torch.manual_seed(17)
    V = 163840
    logits = torch.randn(M, V, device=DEVICE) * 2.5
    logits[:, :16] += torch.linspace(12.0, 4.0, 16, device=DEVICE)
    probs = F.softmax(logits, dim=-1)
    top_ps = torch.full((M,), top_p, device=DEVICE)

    out = top_p_renorm_probs_hip(probs, top_ps)
    assert out is not None
    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    torch.testing.assert_close(
        out.double().sum(-1),
        torch.ones(M, dtype=torch.float64, device=DEVICE),
        rtol=0,
        atol=1e-5,
    )
    if M <= 64:
        ref = _fp64_top_p_ref(probs, top_ps)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not is_hip(), reason="HIP radix-histogram top-p renorm tests")
@pytest.mark.parametrize(
    "dist_kind",
    ["uniform", "tied", "sparse_zeros", "denormals", "all_tiny", "odd_vocab"],
)
def test_hip_top_p_renorm_edge_distributions(dist_kind):
    torch.manual_seed(99)
    M, V = (16, 131073) if dist_kind == "odd_vocab" else (16, 4096)
    if dist_kind == "uniform":
        probs = torch.full((M, V), 1.0 / V, device=DEVICE)
    elif dist_kind == "tied":
        probs = F.softmax((torch.randn(M, V, device=DEVICE) * 3.0).round(), dim=-1)
    elif dist_kind == "sparse_zeros":
        raw = torch.where(
            (torch.rand(M, V, device=DEVICE) < 0.02)
            | (torch.arange(V, device=DEVICE) == 0),
            torch.rand(M, V, device=DEVICE) + 0.05,
            torch.zeros(M, V, device=DEVICE),
        )
        probs = raw / raw.sum(-1, keepdim=True)
    elif dist_kind == "denormals":
        p = F.softmax(torch.randn(M, V, device=DEVICE) * 6.0, dim=-1)
        probs = torch.where(p < 1e-6, torch.full_like(p, 1e-40), p)
        probs = probs / probs.sum(-1, keepdim=True)
    elif dist_kind == "all_tiny":
        probs = torch.full((M, V), 1e-30, device=DEVICE)
    else:
        probs = F.softmax(torch.randn(M, V, device=DEVICE) * 1.5, dim=-1)

    for tp in (1e-5, 0.5, 0.95, 1.0):
        top_ps = torch.full((M,), tp, device=DEVICE)
        out = top_p_renorm_probs_hip(probs, top_ps)
        assert out is not None
        assert not torch.isnan(out).any() and not torch.isinf(out).any()
        torch.testing.assert_close(
            out.double().sum(-1),
            torch.ones(M, dtype=torch.float64, device=DEVICE),
            rtol=0,
            atol=1e-5,
        )
        if dist_kind != "all_tiny":
            ref = _fp64_top_p_ref(probs, top_ps)
            torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not is_hip(), reason="HIP fused softmax+top-p tests")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("top_p", [0.5, 0.95, 1.0])
def test_fused_softmax_temp_top_p_renorm_parity(dtype, top_p):
    torch.manual_seed(21)
    B, L, V = 16, 4, 163840
    logits = (
        torch.randn(B * L, V, device=DEVICE) * 2.0
        + (torch.arange(V, device=DEVICE) < 16).float() * 7.0
    ).to(dtype)
    temps = torch.rand(B, device=DEVICE) * 1.2 + 0.2
    temps[0] = 1e-5  # greedy row in mixed batch
    top_ps = torch.full((B,), top_p, device=DEVICE)
    top_ps[0] = 1.0

    out = softmax_temp_top_p_renorm_hip(logits, temps, top_ps, rows_per_request=L)
    assert out is not None
    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    torch.testing.assert_close(
        out.double().sum(-1),
        torch.ones(B * L, dtype=torch.float64, device=DEVICE),
        rtol=0,
        atol=1e-5,
    )
    assert torch.equal(out[:L].argmax(-1), logits[:L].argmax(-1))

    exp_t = torch.repeat_interleave(temps[:, None], L, dim=0)
    exp_p = torch.repeat_interleave(top_ps, L, dim=0)
    ref = _fp64_top_p_ref(F.softmax(logits.float() / exp_t, dim=-1), exp_p)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize(
    "B,L,V,K,unary,dup,top_p",
    [
        (7, 1, 17, 4, 0, False, 1.0),
        (7, 2, 111, 17, 0, False, 0.95),
        (16, 4, 4099, 64, 0, False, 0.95),
        (16, 6, 4099, 64, 1, False, 0.95),
        (16, 6, 4099, 64, 2, False, 1.0),
        (16, 4, 4099, 32, 0, True, 0.95),
        (44, 6, 163840, 64, 1, False, 0.95),
        (96, 4, 163840, 64, 0, False, 0.95),
        (32, 4, 131073, 512, 0, False, 0.95),
        (128, 4, 163840, 64, 0, False, 0.95),
    ],
)
def test_sparse_q_matches_dense_block_and_chain(B, L, V, K, unary, dup, top_p, block):
    target, draft_dense, q_ids, q_vals, candidates = _make_sparse_and_dense(
        B,
        L,
        V,
        K,
        seed=B * 100 + L * 10 + K + unary,
        unary_slots=unary,
        dup_last_wins=dup,
        top_p=top_p,
    )
    coins = torch.rand((B, max(L - 1, 1)), device=DEVICE)
    final_coins = torch.rand((B,), device=DEVICE)
    if B >= 16 and L >= 4 and not dup:
        coins[0] = 0.0
        coins[1] = 1.0
        target[2, 0] = draft_dense[2, 0]
        coins[2] = 1.0

    indices = torch.arange(B * L, dtype=torch.int64, device=DEVICE).flip(0).view(B, L)

    p_d = torch.full((B * L,), -1, dtype=torch.int32, device=DEVICE)
    a_d = torch.full((B, L), -1, dtype=torch.int32, device=DEVICE)
    n_d = torch.empty((B,), dtype=torch.int32, device=DEVICE)
    chain_speculative_sampling_triton(
        p_d,
        a_d,
        n_d,
        candidates,
        indices,
        None,
        None,
        coins,
        final_coins,
        target,
        draft_dense,
        1.0,
        1.0,
        True,
        block_verification=block,
    )

    p_s = torch.full((B * L,), -1, dtype=torch.int32, device=DEVICE)
    a_s = torch.full((B, L), -1, dtype=torch.int32, device=DEVICE)
    n_s = torch.empty((B,), dtype=torch.int32, device=DEVICE)
    chain_speculative_sampling_sparse_q(
        p_s,
        a_s,
        n_s,
        candidates,
        indices,
        None,
        None,
        coins,
        final_coins,
        target,
        q_ids,
        q_vals,
        1.0,
        1.0,
        True,
        block_verification=block,
    )

    assert torch.equal(n_d, n_s)
    assert torch.equal(a_d, a_s)
    out_d, out_s = p_d[indices], p_s[indices]
    pos = torch.arange(L, device=DEVICE)[None, :]
    assert torch.equal(out_d[pos < n_d[:, None]], out_s[pos < n_s[:, None]])

    fin_d = out_d[torch.arange(B, device=DEVICE), n_d.long()]
    fin_s = out_s[torch.arange(B, device=DEVICE), n_s.long()]
    for r in (fin_d != fin_s).nonzero().flatten().tolist():
        row_p = target[r, n_s[r]].double()
        if n_s[r] < L - 1:
            rp = 1.0
            if block:
                for st in range(1, n_s[r].item() + 1):
                    tk = candidates[r, st]
                    rp = min(
                        rp
                        * target[r, st - 1, tk].item()
                        / draft_dense[r, st - 1, tk].item(),
                        1.0,
                    )
            w = (rp * row_p - draft_dense[r, n_s[r]].double()).clamp(min=0.0)
        else:
            w = row_p
        cdf = w.cumsum(0) / w.sum()
        fc = final_coins[r].double()
        hi = cdf[fin_s[r]]
        lo = (
            cdf[fin_s[r] - 1]
            if fin_s[r] > 0
            else torch.tensor(0.0, dtype=torch.float64, device=DEVICE)
        )
        assert lo - 1e-6 <= fc <= hi + 1e-6

    if B >= 16 and L >= 4 and not dup:
        assert n_s[2].item() == 0
        assert out_s[2, 0].item() == V - 1


def test_sparse_q_noncontiguous_strides_and_invalid_q():
    B, L, V, K = 8, 4, 4099, 32
    target, draft_dense, q_ids, q_vals, candidates = _make_sparse_and_dense(
        B, L, V, K, seed=314, unary_slots=1, top_p=0.95
    )
    # Inject invalid q values (negative, >1, NaN) in non-candidate slots; both paths treat as 0.
    q_vals[0, 1, 0] = float("nan")
    q_vals[1, 0, 1] = -0.5
    q_vals[2, 2, 2] = 1.5
    draft_dense.zero_()
    for k in range(K):
        draft_dense.scatter_(-1, q_ids[:, :, k : k + 1], q_vals[:, :, k : k + 1])

    coins = torch.rand((B, L - 1), device=DEVICE)
    final_coins = torch.rand((B,), device=DEVICE)
    indices = torch.arange(B * L, dtype=torch.int64, device=DEVICE).flip(0).view(B, L)

    # Make non-contiguous strided views
    target_nc = torch.stack([target, target], dim=-1)[..., 0]
    q_ids_nc = torch.stack([q_ids, q_ids], dim=-1)[..., 0]
    q_vals_nc = torch.stack([q_vals, q_vals], dim=-1)[..., 0]
    cands_nc = torch.stack([candidates, candidates], dim=-1)[..., 0]
    coins_nc = torch.stack([coins, coins], dim=-1)[..., 0]

    p_s = torch.full((B * L,), -1, dtype=torch.int32, device=DEVICE)
    a_s = torch.full((B, L), -1, dtype=torch.int32, device=DEVICE)
    n_s = torch.empty((B,), dtype=torch.int32, device=DEVICE)
    chain_speculative_sampling_sparse_q(
        p_s,
        a_s,
        n_s,
        cands_nc,
        indices,
        None,
        None,
        coins_nc,
        final_coins,
        target_nc,
        q_ids_nc,
        q_vals_nc,
        1.0,
        1.0,
        True,
        block_verification=True,
    )
    assert ((n_s >= 0) & (n_s <= L - 1)).all()
    fin = p_s[indices][torch.arange(B, device=DEVICE), n_s.long()]
    assert ((fin >= 0) & (fin < V)).all()


def test_sparse_q_monte_carlo_block_distribution():
    torch.manual_seed(456)
    B, steps = 65536, 3
    target_init = torch.tensor([0.4, 0.6], device=DEVICE)
    draft_init = torch.tensor([0.7, 0.3], device=DEVICE)
    target_tr = torch.tensor([[0.25, 0.75], [0.65, 0.35]], device=DEVICE)
    draft_tr = torch.tensor([[0.7, 0.3], [0.15, 0.85]], device=DEVICE)

    toks = [torch.multinomial(draft_init, B, replacement=True)]
    for _ in range(1, steps):
        toks.append(torch.multinomial(draft_tr[toks[-1]], 1).squeeze(1))
    candidates = torch.stack([torch.zeros_like(toks[0]), *toks], dim=1)
    target = torch.stack(
        [target_init.expand(B, -1), *[target_tr[t] for t in toks]], dim=1
    )
    q_vals = torch.stack(
        [draft_init.expand(B, -1), *[draft_tr[t] for t in toks[:-1]]], dim=1
    )
    q_ids = (
        torch.tensor([0, 1], dtype=torch.int64, device=DEVICE)
        .view(1, 1, 2)
        .expand(B, steps, 2)
        .contiguous()
    )
    indices = torch.arange(B * (steps + 1), dtype=torch.int64, device=DEVICE).view(
        B, steps + 1
    )
    predicts = torch.full((B * (steps + 1),), -1, dtype=torch.int32, device=DEVICE)
    accepted = torch.full((B, steps + 1), -1, dtype=torch.int32, device=DEVICE)
    lengths = torch.empty((B,), dtype=torch.int32, device=DEVICE)

    chain_speculative_sampling_sparse_q(
        predicts,
        accepted,
        lengths,
        candidates,
        indices,
        None,
        None,
        torch.rand((B, steps), device=DEVICE),
        torch.rand((B,), device=DEVICE),
        target,
        q_ids,
        q_vals,
        1.0,
        1.0,
        True,
        block_verification=True,
    )
    output = predicts[indices].long()
    for st in range(1, steps + 1):
        comp = torch.multinomial(target_tr[output[:, st - 1]], 1).squeeze(1)
        output[:, st] = torch.where(st <= lengths, output[:, st], comp)
    for seq in itertools.product(range(2), repeat=steps + 1):
        obs = (output == torch.tensor(seq, device=DEVICE)).all(-1).float().mean().item()
        exp = target_init[seq[0]].item()
        for prev, tok in zip(seq, seq[1:]):
            exp *= target_tr[prev, tok].item()
        assert abs(obs - exp) < 0.008


def test_selector_sampling_accept_allocates_zero_dense_draft_probs():
    """DFlashWorkerV2._selector_sampling_accept must not allocate _draft_probs_buf on HIP."""
    B, L, V, K = 16, 4, 16384, 64
    gamma = L - 1
    torch.manual_seed(12)
    logits = torch.randn(B * L, V, device=DEVICE) * 2.0
    logits[:, :16] += 8.0
    q_ids = (
        torch.arange(K, dtype=torch.int64, device=DEVICE)
        .view(1, 1, K)
        .expand(B, gamma, K)
        .contiguous()
    )
    q_rows = F.softmax(torch.randn(B, gamma, K, device=DEVICE), dim=-1)
    picks = torch.multinomial(q_rows.view(B * gamma, K), 1).view(B, gamma)
    candidates = torch.cat(
        [torch.zeros((B, 1), dtype=torch.int64, device=DEVICE), picks], dim=1
    )

    sampling_info = SimpleNamespace(
        facts=SamplingFacts(need_top_p=True),
        temperatures=torch.full((B, 1), 0.8, device=DEVICE),
        top_ps=torch.full((B,), 0.95, device=DEVICE),
        top_ks=torch.full((B,), V, dtype=torch.int32, device=DEVICE),
        min_ps=torch.zeros((B,), device=DEVICE),
        sampling_seeds=None,
    )
    draft_input = SimpleNamespace(max_top_k=V, uniform_top_k_value=None)

    worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
    worker._draft_probs_buf = None
    worker._block_verification = True

    n_corr, bonus, trim = worker._selector_sampling_accept(
        candidates=candidates,
        next_token_logits=logits,
        candidate_ids=q_ids,
        q_rows=q_rows,
        sampling_info=sampling_info,
        draft_input=draft_input,
    )
    assert n_corr.shape == (B,) and bonus.shape == (B,) and trim.shape == (B,)
    assert ((n_corr >= 0) & (n_corr <= gamma)).all()
    assert ((bonus >= 0) & (bonus < V)).all()
    if can_use_sparse_q_verify(num_slots=L, q_ids=q_ids, q_vals=q_rows):
        assert worker._draft_probs_buf is None


@pytest.mark.skipif(not is_hip(), reason="HIP graph & determinism check")
def test_determinism_and_hip_graph_capture():
    B, L, V, K = 32, 4, 163840, 64
    target, _, q_ids, q_vals, candidates = _make_sparse_and_dense(
        B, L, V, K, seed=77, unary_slots=1, top_p=0.95
    )
    coins = torch.rand((B, L - 1), device=DEVICE)
    final_coins = torch.rand((B,), device=DEVICE)
    indices = torch.arange(B * L, dtype=torch.int64, device=DEVICE).view(B, L)

    # 1. top_p_renorm determinism + HIP graph
    logits = torch.randn(B * L, V, device=DEVICE) * 1.5
    temps = torch.full((B,), 0.8, device=DEVICE)
    top_ps = torch.full((B,), 0.95, device=DEVICE)
    f_ref = softmax_temp_top_p_renorm_hip(logits, temps, top_ps, rows_per_request=L)
    assert f_ref is not None
    for _ in range(10):
        assert torch.equal(
            f_ref,
            softmax_temp_top_p_renorm_hip(logits, temps, top_ps, rows_per_request=L),
        )

    # 2. sparse-q block verify determinism + HIP graph
    p0 = torch.full((B * L,), -1, dtype=torch.int32, device=DEVICE)
    a0 = torch.full((B, L), -1, dtype=torch.int32, device=DEVICE)
    n0 = torch.empty((B,), dtype=torch.int32, device=DEVICE)
    chain_speculative_sampling_sparse_q(
        p0, a0, n0, candidates, indices, None, None,
        coins, final_coins, target, q_ids, q_vals, 1.0, 1.0, True,
        block_verification=True,
    )
    for _ in range(10):
        p1, a1, n1 = torch.full_like(p0, -1), torch.full_like(a0, -1), torch.empty_like(n0)
        chain_speculative_sampling_sparse_q(
            p1, a1, n1, candidates, indices, None, None,
            coins, final_coins, target, q_ids, q_vals, 1.0, 1.0, True,
            block_verification=True,
        )
        assert torch.equal(p0, p1) and torch.equal(a0, a1) and torch.equal(n0, n1)

    g = torch.cuda.CUDAGraph()
    pg, ag, ng = torch.full_like(p0, -1), torch.full_like(a0, -1), torch.empty_like(n0)
    with torch.cuda.graph(g):
        fg = softmax_temp_top_p_renorm_hip(logits, temps, top_ps, rows_per_request=L)
        chain_speculative_sampling_sparse_q(
            pg, ag, ng, candidates, indices, None, None,
            coins, final_coins, target, q_ids, q_vals, 1.0, 1.0, True,
            block_verification=True,
        )
    pg.fill_(-1)
    ag.fill_(-1)
    ng.fill_(-1)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(f_ref, fg)
    assert torch.equal(p0, pg) and torch.equal(a0, ag) and torch.equal(n0, ng)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
