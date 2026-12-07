"""Parity, CUDA-graph, edge-case, and contract tests for DSpark sparse accept."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptSampling
from sglang.kernels.ops.speculative.dspark.softmax_stats import (
    adjust_top_p_for_top_k_fused,
)
from sglang.kernels.ops.speculative.dspark.sparse_accept import dspark_sparse_accept
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dflash_utils import (
    build_speculative_verify_target_support,
)
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import accept_draft_tokens
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

needs_cuda = pytest.mark.skipif(
    not (is_cuda() and torch.cuda.is_available()), reason="needs NVIDIA CUDA"
)


def _ct(val, dtype=None):
    return torch.tensor(val, dtype=dtype, device="cuda")


def _make_peaked_logits(
    shape: tuple[int, ...], *, num_hot: int = 24, seed: int = 0
) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    vocab, flat = shape[-1], 1
    for d in shape[:-1]:
        flat *= d
    logits = torch.full((flat, vocab), -12.0, device="cuda")
    hot_ids = torch.randint(0, vocab, (flat, num_hot), generator=gen, device="cuda")
    hot_vals = torch.linspace(4.0, -1.5, num_hot, device="cuda").unsqueeze(0)
    hot_vals = (
        hot_vals + 0.08 * torch.randn((flat, num_hot), generator=gen, device="cuda")
    ).sort(dim=-1, descending=True).values - torch.arange(
        num_hot, device="cuda"
    ).float() * 0.06
    return logits.scatter_(1, hot_ids, hot_vals).view(shape).to(torch.bfloat16)


def _assert_dense_sparse_parity(monkeypatch, *, seed: int, **accept_kwargs):
    with monkeypatch.context() as m:
        m.setattr(dspark_verify, "_sparse_accept_applies", lambda **_: False)
        torch.cuda.manual_seed(seed)
        dense_out = accept_draft_tokens(**accept_kwargs)
        dense_rng = torch.rand(4, device="cuda")
    with monkeypatch.context() as m:
        m.setattr(
            AcceptSampling,
            "execute",
            classmethod(
                lambda cls, *a, **kw: (_ for _ in ()).throw(
                    AssertionError("dense fallback")
                )
            ),
        )
        torch.cuda.manual_seed(seed)
        sparse_out = accept_draft_tokens(**accept_kwargs)
        sparse_rng = torch.rand(4, device="cuda")
    for got, ref in zip(sparse_out, dense_out):
        assert torch.equal(got, ref)
    assert torch.equal(sparse_rng, dense_rng)
    return sparse_out


@needs_cuda
@pytest.mark.parametrize(
    "max_k,need_p,bv,greedy_draft,mixed_greedy,use_cutoff,det_renorm,correlated",
    [
        (20, False, False, False, False, False, False, False),  # pure top-k chain
        (20, True, False, False, False, True, False, False),  # joint chain+cutoff
        (50, True, True, False, False, True, False, False),  # joint block+cutoff=0
        (128, True, True, True, True, False, False, False),  # greedy+mixed greedy
        (20, True, False, False, False, False, True, False),  # det FlashInfer renorm
        (64, True, True, False, False, False, False, True),  # bs=76 uniform+1-split
    ],
)
def test_dense_accept_parity(
    monkeypatch,
    max_k,
    need_p,
    bv,
    greedy_draft,
    mixed_greedy,
    use_cutoff,
    det_renorm,
    correlated,
):
    """Same-RNG parity + RNG continuation vs dense AcceptSampling across all modes."""
    bs, num_slots, vocab = (76, 8, 16384) if correlated else (6, 8, 65537)
    gamma = num_slots - 1
    gen = torch.Generator(device="cuda").manual_seed(2028 if correlated else 2027)
    target_logits = _make_peaked_logits(
        (bs * num_slots, vocab),
        num_hot=32 if correlated else 28,
        seed=41 if correlated else 11,
    )
    if correlated:
        t3 = target_logits.view(bs, num_slots, vocab)[:, :gamma].float()
        draft_logits = (
            t3 + 0.6 * torch.randn(t3.shape, generator=gen, device="cuda")
        ).to(torch.bfloat16)
        cand_src, k_pick = draft_logits, 4
        t_temps = torch.linspace(0.7, 1.2, bs, device="cuda")[:, None]
        d_temps = torch.linspace(0.65, 1.35, bs, device="cuda")[:, None]
        greedy_mask = torch.zeros(bs, dtype=torch.bool, device="cuda")
        top_ks = torch.full((bs,), max_k, dtype=torch.int32, device="cuda")
        top_ps = torch.full((bs,), 0.95, device="cuda")
        uniform_k = max_k
    else:
        draft_logits = _make_peaked_logits((bs, gamma, vocab), num_hot=24, seed=31)
        cand_src, k_pick = target_logits.view(bs, num_slots, vocab)[:, :gamma], 6
        t_temps = _ct([[0.7], [1.0], [1.0], [0.85], [1.2], [1.0]])
        d_temps = torch.ones((bs, 1), device="cuda")
        greedy_mask = _ct([False, mixed_greedy, False, mixed_greedy, False, False])
        ks_base = _ct(
            [max_k, max(1, max_k // 2), max_k, min(max_k, 12), max_k, max_k],
            torch.int32,
        )
        top_ks = torch.where(greedy_mask, 1, ks_base).to(torch.int32)
        top_ps = torch.where(
            greedy_mask,
            1.0,
            _ct([0.95, 1.0, 0.9, 0.95, 1.0, 0.85] if need_p else [1.0] * bs),
        )
        uniform_k = None

    pick = torch.randint(0, k_pick, (bs, gamma), generator=gen, device="cuda")
    candidates = torch.cat(
        [
            torch.zeros((bs, 1), dtype=torch.int64, device="cuda"),
            cand_src.topk(k_pick, dim=-1)
            .indices.gather(-1, pick.unsqueeze(-1))
            .squeeze(-1),
        ],
        dim=1,
    )
    layout = (
        RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=_ct([8, 4, 0, 2, 6, 1], torch.int32),
            graph_num_tokens=bs * num_slots,
        )
        if use_cutoff
        else None
    )
    monkeypatch.setattr(
        "sglang.srt.layers.sampling_renorm.renorm_deterministic", lambda: det_renorm
    )
    cl, _, _ = _assert_dense_sparse_parity(
        monkeypatch,
        seed=54321 if correlated else 12345,
        candidates=candidates,
        target_logits=target_logits,
        draft_block=DraftBlockResult(
            draft_tokens=candidates[:, 1:],
            corrected_logits=None if greedy_draft else draft_logits,
            greedy_mask=greedy_mask,
            temperatures=d_temps,
            greedy_draft=greedy_draft,
        ),
        sampling_info=SimpleNamespace(
            temperatures=t_temps,
            top_ks=top_ks,
            top_ps=top_ps,
            sampling_seeds=None,
            facts=SamplingFacts.from_top_ks(
                int(top_ks.min().item()),
                int(top_ks.max().item()),
                need_top_p=need_p,
                need_min_p=False,
            ),
        ),
        draft_input=SimpleNamespace(max_top_k=max_k, uniform_top_k_value=uniform_k),
        gamma=gamma,
        verify_num_draft_tokens=num_slots,
        cutoff_layout=layout,
        block_verification=bv,
    )
    if correlated:
        assert bool(((cl > 0) & (cl < gamma)).any().item())


def _expected_sparse_law(
    sup_p, sup_i, draft, candidates, d_temp, *, vocab, block_verification, greedy_draft
):
    """Exact float64 joint pmf over (correct_len, bonus), shape [gamma + 1, vocab]."""
    gamma = draft.shape[0]
    p = torch.zeros((gamma + 1, vocab), dtype=torch.float64, device=sup_p.device)
    p.scatter_(1, sup_i.long(), sup_p.double())
    p = p / p.sum(dim=-1, keepdim=True)
    q = (
        torch.nn.functional.one_hot(candidates[1:], vocab).double()
        if greedy_draft
        else torch.softmax(draft.double() / d_temp, dim=-1)
    )
    law = torch.zeros((gamma + 1, vocab), dtype=torch.float64, device=sup_p.device)
    rs = [1.0] * (gamma + 1)
    if not block_verification:
        prefix = 1.0
        for i in range(gamma):
            d = int(candidates[i + 1].item())
            qd = q[i, d].item()
            a = min(1.0, p[i, d].item() / qd) if qd > 0.0 else 0.0
            res = (p[i] - q[i]).clamp_min(0.0)
            if res.sum().item() > 0.0:
                law[i] = prefix * (1.0 - a) * (res / res.sum())
            prefix *= a
            rs[i + 1] = prefix
        law[gamma] = prefix * p[gamma]
        return law, rs

    for i in range(gamma):
        d = int(candidates[i + 1].item())
        qd = q[i, d].item()
        rs[i + 1] = min(1.0, rs[i] * p[i, d].item() / qd) if qd > 0.0 else 0.0
    surv = 1.0
    law[gamma] = surv * rs[gamma] * p[gamma]
    surv *= 1.0 - rs[gamma]
    for i in range(gamma - 1, 0, -1):
        res = (rs[i] * p[i] - q[i]).clamp_min(0.0)
        rm = res.sum().item()
        h = rs[i] if (rs[i] == 0.0 or rs[i] == 1.0) else rm / (rm + (1.0 - rs[i]))
        if rm > 0.0:
            law[i] = surv * h * (res / rm)
        surv *= 1.0 - h
    res0 = (p[0] - q[0]).clamp_min(0.0)
    law[0] = surv * (res0 / res0.sum())
    return law, rs


@needs_cuda
@pytest.mark.parametrize(
    "block_verification,greedy_draft", [(False, False), (True, False), (True, True)]
)
def test_sparse_accept_law_matches_exact(block_verification, greedy_draft):
    """Independent 262,144-draw chi-square check against exact float64 joint law."""
    gamma, vocab, k, rows, calls, d_temp = 3, 24, 8, 8192, 32, 0.7
    stride = gamma + 1
    gen = torch.Generator(device="cuda").manual_seed(17)
    target = torch.randn((stride, vocab), generator=gen, device="cuda") * 1.2
    draft = target[:gamma] + 0.8 * torch.randn(
        (gamma, vocab), generator=gen, device="cuda"
    )
    top_vals, sup_i = torch.topk(target / 1.1, k, dim=-1)
    sup_p = torch.softmax(top_vals, dim=-1)
    cands = _ct([0, int(sup_i[0, 2]), int(sup_i[1, 0]), int(sup_i[2, 2])], torch.int64)
    draft[0, cands[1]] += 1.5
    draft[2, cands[3]] += 1.5
    law, rs = _expected_sparse_law(
        sup_p,
        sup_i,
        draft,
        cands,
        d_temp,
        vocab=vocab,
        block_verification=block_verification,
        greedy_draft=greedy_draft,
    )
    assert abs(law.sum().item() - 1.0) < 1e-12
    assert any(0.05 < r < 0.95 for r in rs[1:]), f"expected interior r_i, got {rs}"

    cands_b = cands.unsqueeze(0).repeat(rows, 1)
    sup_p_b = sup_p.unsqueeze(0).repeat(rows, 1, 1).view(rows * stride, k)
    sup_i_b = sup_i.unsqueeze(0).repeat(rows, 1, 1).view(rows * stride, k)
    draft_b = None if greedy_draft else draft.unsqueeze(0).repeat(rows, 1, 1)
    d_temps_b = None if greedy_draft else torch.full((rows,), d_temp, device="cuda")
    torch.cuda.manual_seed(2029)
    counts = torch.zeros(stride * vocab, dtype=torch.int64, device="cuda")
    for _ in range(calls):
        cl, bn, _ = dspark_sparse_accept(
            candidates=cands_b,
            target_probs=sup_p_b,
            target_ids=sup_i_b,
            draft_logits=draft_b,
            draft_temperatures=d_temps_b,
            block_verification=block_verification,
        )
        counts += torch.bincount(cl.long() * vocab + bn, minlength=stride * vocab)
    expected = law.flatten() * (rows * calls)
    keep = expected >= 5.0
    obs = counts.double()
    stat = (((obs - expected) ** 2) / expected)[keep].sum().item()
    df = int(keep.sum().item()) - 1
    bound = df + 6.0 * (2.0 * df) ** 0.5
    tail = abs(obs[~keep].sum().item() - expected[~keep].sum().item())
    assert (
        stat < bound
        and tail < 6.0 * max(expected[~keep].sum().item(), 1.0) ** 0.5 + 5.0
    )


@needs_cuda
def test_multi_split_extreme_logits_fma_and_vocab_mismatch():
    """Guards multi-split +1e8/T=1e-5 stats, dV < V, and FFMA-free negative maxima."""
    dv = 16384
    d_shift = torch.full((1, 1, dv), -1e9, device="cuda")
    d_shift[:, :, :65] = d_shift[:, :, 8192 : 8192 + 64] = 1e8
    kw = dict(
        target_probs=_ct([[0.05, 0.95], [1.0, 0.0]]),
        target_ids=_ct([[0, dv + 10], [0, 1]], torch.int64),
        draft_logits=d_shift,
        draft_temperatures=_ct([1e-5]),
        uniform_samples=_ct([[0.5]]),
    )
    cl, bn, _ = dspark_sparse_accept(
        candidates=_ct([[0, 0]], torch.int64), uniform_samples_final=_ct([0.5]), **kw
    )
    assert cl.tolist() == [1] and bn.tolist() == [0]
    cl2, bn2, _ = dspark_sparse_accept(
        candidates=_ct([[0, dv + 10]], torch.int64),
        uniform_samples_final=_ct([0.9]),
        **kw,
    )
    assert cl2.tolist() == [0] and bn2.tolist() == [dv + 10]

    # Negative-shifted / low-T maxima fail if enable_fp_fusion=False is reverted.
    base = dict(
        candidates=_ct([[0, 0]], torch.int64),
        target_probs=_ct([[0.5, 0.5], [1.0, 0.0]]),
        target_ids=_ct([[0, 1], [0, 1]], torch.int64),
        uniform_samples_final=_ct([0.5]),
    )
    for max_val, bg_val, temp in (
        (-1e8, -1e9, 1e-5),
        (-1e8, -1e9, 0.3),
        (20.1, -200.0, 1e-5),
    ):
        d_edge = torch.full((1, 1, dv), bg_val, device="cuda")
        d_edge[0, 0, 0] = max_val
        ek = base | {"draft_logits": d_edge, "draft_temperatures": _ct([temp])}
        assert dspark_sparse_accept(**ek, uniform_samples=_ct([[0.499]]))[
            0
        ].tolist() == [1]
        assert dspark_sparse_accept(**ek, uniform_samples=_ct([[0.501]]))[
            0
        ].tolist() == [0]


@needs_cuda
def test_alg2_rescue_interior_residual_and_cutoff():
    """Guards Alg. 2 rescue over chain, r_i*p-q interior residual, cutoffs, and -1 ids."""
    d_logits = torch.full((2, 2, 16), -30.0, device="cuda")
    d_logits[:, 0, 1] = d_logits[:, 1, 3] = d_logits[:, 1, 5] = 0.0
    base = dict(
        candidates=_ct([[0, 1, 3], [0, 1, 3]], torch.int64),
        target_probs=_ct([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]]).repeat(2, 1),
        target_ids=_ct([[1, 2], [3, 4], [4, 5]], torch.int64).repeat(2, 1),
        draft_logits=d_logits,
        draft_temperatures=torch.ones(2, device="cuda"),
        uniform_samples=torch.full((2, 2), 0.7, device="cuda"),
        uniform_samples_final=torch.full((2,), 0.5, device="cuda"),
    )
    assert dspark_sparse_accept(**base, block_verification=False)[0].tolist() == [0, 0]
    cl_bv, bn_bv, tr_bv = dspark_sparse_accept(**base, block_verification=True)
    assert (
        cl_bv.tolist() == [2, 2]
        and bn_bv.tolist() == [4, 4]
        and tr_bv.tolist() == [0, 0]
    )
    cl_c, bn_c, tr_c = dspark_sparse_accept(
        **base, block_verification=True, cutoff_verify_lens=_ct([2, 0], torch.int32)
    )
    assert (
        cl_c.tolist() == [1, 0] and bn_c.tolist() == [3, 1] and tr_c.tolist() == [1, 2]
    )

    # Interior r1=0.5 eliminates token 4 (0.35 - 0.5 < 0), leaving token 5.
    d_int = torch.full((1, 2, 16), -30.0, device="cuda")
    d_int[:, 0, 1] = d_int[:, 1, 3] = d_int[:, 1, 4] = 0.0
    cl_i, bn_i, _ = dspark_sparse_accept(
        candidates=_ct([[0, 1, 3]], torch.int64),
        target_probs=_ct([[0.5, 0.5], [0.7, 0.3], [1.0, 0.0]]),
        target_ids=_ct([[1, 2], [4, 5], [6, 7]], torch.int64),
        draft_logits=d_int,
        draft_temperatures=torch.ones(1, device="cuda"),
        block_verification=True,
        uniform_samples=_ct([[0.1, 0.5]]),
        uniform_samples_final=_ct([0.1]),
    )
    assert cl_i.tolist() == [1] and bn_i.tolist() == [5]

    # Negative sentinel target_ids must be excluded from Alg. 2 rm.
    cl_sent, _, _ = dspark_sparse_accept(
        candidates=_ct([[0, 1, 3]], torch.int64),
        target_probs=_ct([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]]),
        target_ids=_ct([[1, 2], [3, -1], [4, 5]], torch.int64),
        draft_logits=None,
        block_verification=True,
        uniform_samples=_ct([[0.30, 0.90]]),
        uniform_samples_final=_ct([0.5]),
    )
    assert cl_sent.tolist() == [0]


@needs_cuda
def test_cuda_graph_capture_and_replay():
    """Guards zero-sync CUDA graph capture and replay parity for block accept."""
    bs, num_slots, k, dv = 4, 5, 16, 4096
    gamma = num_slots - 1
    kw = dict(
        candidates=torch.randint(
            0, k, (bs, num_slots), dtype=torch.int64, device="cuda"
        ),
        target_probs=torch.softmax(
            torch.randn(bs * num_slots, k, device="cuda"), dim=-1
        ),
        target_ids=torch.arange(k, device="cuda", dtype=torch.int64)
        .unsqueeze(0)
        .expand(bs * num_slots, k)
        .contiguous(),
        draft_logits=torch.randn(bs, gamma, dv, dtype=torch.bfloat16, device="cuda"),
        draft_temperatures=torch.ones(bs, device="cuda"),
        cutoff_verify_lens=_ct([5, 3, 5, 2], torch.int32),
        block_verification=True,
        uniform_samples=torch.rand(bs, gamma, device="cuda"),
        uniform_samples_final=torch.rand(bs, device="cuda"),
    )
    eager = dspark_sparse_accept(**kw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dspark_sparse_accept(**kw)
    graph.replay()
    for got, ref in zip(captured, eager):
        assert torch.equal(got, ref)


@needs_cuda
def test_degenerate_logits_and_input_contract():
    """Guards all-zero/NaN rows against bonus=-1 and fail-fast launcher validation."""
    base = dict(
        candidates=_ct([[0, 3]], torch.int64),
        target_probs=_ct([[1.0, 0.0], [1.0, 0.0]]),
        target_ids=_ct([[5, 9], [7, 11]], torch.int64),
        draft_logits=None,
    )
    for bad_p in (
        torch.zeros((2, 2), device="cuda"),
        torch.full((2, 2), float("nan"), device="cuda"),
    ):
        _, bn, _ = dspark_sparse_accept(
            **(base | {"target_probs": bad_p}),
            uniform_samples=_ct([[0.5]]),
            uniform_samples_final=_ct([0.5]),
        )
        assert int(bn.item()) >= 0

    for ov in (
        {"cutoff_verify_lens": torch.tensor([2], dtype=torch.int32)},
        {"cutoff_verify_lens": _ct([2.0], torch.float32)},
        {
            "target_probs": torch.ones((2, 129), device="cuda"),
            "target_ids": torch.zeros((2, 129), dtype=torch.int64, device="cuda"),
        },
        {
            "draft_logits": torch.zeros((1, 0, 16), device="cuda"),
            "draft_temperatures": torch.ones(1, device="cuda"),
        },
        {
            "draft_logits": torch.zeros((1, 2, 16), device="cuda"),
            "draft_temperatures": torch.ones(1, device="cuda"),
        },
        {"uniform_samples": torch.zeros((1, 1), dtype=torch.int32, device="cuda")},
    ):
        with pytest.raises(ValueError):
            dspark_sparse_accept(**(base | ov))

    cl_f64, bn_f64, _ = dspark_sparse_accept(
        **base,
        uniform_samples=_ct([[0.5]], torch.float64),
        uniform_samples_final=_ct([0.5], torch.float64),
    )
    assert cl_f64.tolist() == [0] and bn_f64.tolist() == [5]

    # Negative padding IDs must never match a negative candidate or leak as bonus.
    for bv in (False, True):
        cl_neg, bn_neg, trim_neg = dspark_sparse_accept(
            candidates=_ct([[-1, -1]], torch.int64),
            target_probs=_ct([[0.4, 0.6], [0.4, 0.6]]),
            target_ids=_ct([[-1, 1], [-1, 1]], torch.int64),
            draft_logits=None,
            cutoff_verify_lens=_ct([1], torch.int32),
            block_verification=bv,
            uniform_samples=_ct([[0.1]]),
            uniform_samples_final=_ct([0.5]),
        )
        assert cl_neg.tolist() == [0] and bn_neg.tolist() == [1]
        assert trim_neg.tolist() == [0]


@needs_cuda
def test_fused_top_p_support_determinism_and_edges(monkeypatch):
    """Fixed-block fused top-p rescaling: float64 accuracy, determinism, graph, edges."""
    monkeypatch.setattr(
        "sglang.srt.layers.sampling_renorm.renorm_deterministic", lambda: False
    )
    bs, num_slots, vocab = 4, 8, 151936
    logits = _make_peaked_logits((bs * num_slots, vocab), num_hot=28, seed=71)
    temps = _ct([[0.7], [1.0], [1.3], [0.9]])
    top_ps = _ct([0.95, 0.9, 0.85, 0.95])
    facts = SamplingFacts(need_top_k=True, need_top_p=True)

    # Multi-tile (k=200 > 128) + single-tile (k=64) support parity, determinism, graph.
    for max_k, top_ks in ((64, [1, 20, 7, 64]), (200, [160, 200, 129, 200])):
        sinfo = SimpleNamespace(
            temperatures=temps,
            top_ks=_ct(top_ks, torch.int32),
            top_ps=top_ps,
            facts=facts,
            sampling_seeds=None,
        )
        kw = dict(
            next_token_logits=logits,
            sampling_info=sinfo,
            draft_token_num=num_slots,
            max_top_k=max_k,
        )
        ref_p, ref_i = build_speculative_verify_target_support(
            **kw, fuse_full_temp_scale=False
        )
        got_p, got_i = build_speculative_verify_target_support(
            **kw, fuse_full_temp_scale=True
        )
        got_p2, got_i2 = build_speculative_verify_target_support(
            **kw, fuse_full_temp_scale=True
        )
        assert torch.equal(got_i, ref_i) and torch.allclose(
            got_p, ref_p, atol=1e-5, rtol=1e-4
        )
        assert torch.equal(got_p, got_p2) and torch.equal(got_i, got_i2)
        if max_k == 64:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_p, cg_i = build_speculative_verify_target_support(
                    **kw, fuse_full_temp_scale=True
                )
            graph.replay()
            assert torch.equal(cg_p, got_p) and torch.equal(cg_i, got_i)

    # Empty (including build_speculative_verify_target_support), all--inf,
    # large logit/T div.rn witness, top_p=1.0 non-truncation, float64 ref, validation.
    empty_sinfo = SimpleNamespace(
        temperatures=torch.empty((0, 1), device="cuda"),
        top_ks=torch.empty((0,), dtype=torch.int32, device="cuda"),
        top_ps=torch.empty((0,), device="cuda"),
        facts=facts,
        sampling_seeds=None,
    )
    ep, ei = build_speculative_verify_target_support(
        next_token_logits=torch.empty((0, vocab), dtype=torch.bfloat16, device="cuda"),
        sampling_info=empty_sinfo,
        draft_token_num=num_slots,
        max_top_k=20,
        fuse_full_temp_scale=True,
    )
    assert (
        ep.shape == (0, 20)
        and ep.dtype == torch.float32
        and ei.shape == (0, 20)
        and ei.dtype == torch.int64
    )
    for dt in (torch.float16, torch.bfloat16):
        empty_lp = SimpleNamespace(
            temperatures=torch.empty((0, 1), dtype=dt, device="cuda"),
            top_ks=torch.empty((0,), dtype=torch.int32, device="cuda"),
            top_ps=torch.empty((0,), dtype=torch.float32, device="cuda"),
            facts=facts,
            sampling_seeds=None,
        )
        ep_lp, _ = build_speculative_verify_target_support(
            next_token_logits=torch.empty((0, vocab), dtype=dt, device="cuda"),
            sampling_info=empty_lp,
            draft_token_num=num_slots,
            max_top_k=20,
            fuse_full_temp_scale=False,
        )
        assert ep_lp.dtype == torch.float32
    assert adjust_top_p_for_top_k_fused(
        torch.empty((0, 20), device="cuda"),
        torch.empty((0, vocab), dtype=torch.bfloat16, device="cuda"),
        torch.empty((0,), device="cuda"),
        torch.empty((0,), device="cuda"),
    ).shape == (0,)
    # Large logit/T ratio: target stats must use IEEE div.rn to match PyTorch's
    # scaled top-k division so nucleus membership cannot expand by exp(1 ULP).
    wit_logits = torch.full((1, 64), 9999.98828125, dtype=torch.float32, device="cuda")
    wit_logits[0, 0], wit_logits[0, 1] = 10000.0, 9999.9990234375
    wit_sinfo = SimpleNamespace(
        temperatures=_ct([[0.0007374860579]]),
        top_ks=_ct([2], torch.int32),
        top_ps=_ct([0.4209382832]),
        facts=facts,
        sampling_seeds=None,
    )
    wit_ref_p, _ = build_speculative_verify_target_support(
        next_token_logits=wit_logits,
        sampling_info=wit_sinfo,
        draft_token_num=1,
        max_top_k=2,
        uniform_top_k_value=2,
        fuse_full_temp_scale=False,
    )
    wit_got_p, _ = build_speculative_verify_target_support(
        next_token_logits=wit_logits,
        sampling_info=wit_sinfo,
        draft_token_num=1,
        max_top_k=2,
        uniform_top_k_value=2,
        fuse_full_temp_scale=True,
    )
    assert torch.equal(wit_got_p, wit_ref_p) and wit_got_p[0].tolist() == [1.0, 0.0]
    assert torch.equal(
        adjust_top_p_for_top_k_fused(
            torch.full((2, 20), float("-inf"), device="cuda"),
            torch.full((2, vocab), float("-inf"), dtype=torch.bfloat16, device="cuda"),
            _ct([0.95, 0.9]),
            torch.ones((2,), device="cuda"),
        ),
        torch.ones((2,), device="cuda"),
    )
    ext_logits = torch.full((2, vocab), -40.0, dtype=torch.bfloat16, device="cuda")
    ext_logits[:, :20] = torch.linspace(60.0, 45.0, 20, device="cuda").to(
        torch.bfloat16
    )
    ext_t, ext_p = _ct([0.3, 0.3]), _ct([1.0, 0.95])
    ext_tk = ext_logits[:, :20].float() / ext_t[:, None]
    assert (
        float(adjust_top_p_for_top_k_fused(ext_tk, ext_logits, ext_p, ext_t)[0].item())
        == 1.0
    )

    f64_t = torch.repeat_interleave(temps, num_slots, dim=0).double()
    r_ks = torch.repeat_interleave(_ct([1, 20, 7, 64], torch.int32), num_slots, dim=0)
    f64_topv = (torch.topk(logits.double(), k=64, dim=-1).values / f64_t).masked_fill(
        torch.arange(64, device="cuda")[None, :] >= r_ks[:, None], float("-inf")
    )
    r_ps = torch.repeat_interleave(top_ps, num_slots, dim=0)
    f64_ref = torch.clamp(
        r_ps.double()
        * torch.exp(
            torch.logsumexp(logits.double() / f64_t, dim=-1)
            - torch.logsumexp(f64_topv, dim=-1)
        ),
        max=1.0,
    ).float()
    assert torch.allclose(
        adjust_top_p_for_top_k_fused(f64_topv.float(), logits, r_ps, f64_t.float()),
        f64_ref,
        atol=1e-5,
        rtol=1e-4,
    )
    for bad_args in (
        (ext_tk, ext_logits, ext_p[:1], ext_t),
        (ext_tk, ext_logits, ext_p, ext_t[:1]),
        (ext_tk.cpu(), ext_logits.cpu(), ext_p.cpu(), ext_t.cpu()),
    ):
        with pytest.raises(ValueError):
            adjust_top_p_for_top_k_fused(*bad_args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
