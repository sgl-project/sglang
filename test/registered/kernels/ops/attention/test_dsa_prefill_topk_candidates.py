"""Correctness tests for the prefill DSA candidate top-k (``dsa/litetopk_prefill/topk_candidates_fp32.cuh``
and ``dsa/litetopk_prefill/topk_candidates_bf16.cuh``, both behind ``topk_candidates``).

Rows are synthetic candidate slabs: a long score row, a threshold T taken as the
fp16 floor of the (1 + alpha) k-th largest score, the candidates ``>= T`` in key
order. The exact fp32 top-k set must come back (ties at the k-th value may be
swapped), ``-1`` exactly past ``min(k, count)``.
"""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill.topk_candidates import (
    TOPK_CANDIDATES_CAP,
    topk_candidates,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

INT_MAX = 2**31 - 1


def _requires_sm100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip(
            "Blackwell-only kernel (cp.async.bulk + 16-bit packed histogram tuning)"
        )


def make_rows(rows, k, counts, gen, cap=TOPK_CANDIDATES_CAP, thr_mode="band"):
    """Slab rows with the given candidate counts; scores ~ N(-60, 5) like GLM logits."""
    scores = torch.full((rows, cap), -float("inf"), device="cuda")
    indices = torch.full((rows, cap), -1, dtype=torch.int32, device="cuda")
    thr = torch.empty(rows, device="cuda")
    for r in range(rows):
        n = int(counts[r])
        s = torch.randn(n, device="cuda", generator=gen) * 5 - 60
        if thr_mode == "band" and n > 0:
            t = s.min().half().float()  # fp16-representable, <= every candidate
        else:  # "neg_inf"
            t = -float("inf")
        scores[r, :n] = s
        indices[r, :n] = torch.sort(
            torch.randperm(1 << 20, device="cuda", generator=gen)[:n]
        ).values.to(torch.int32)
        thr[r] = t
    count = torch.tensor(counts, dtype=torch.int32, device="cuda")
    return scores, indices, count, thr


def positions_of(indices, count, sel, valid):
    """Key indices -> positions in the live prefix of each row (-1 when absent)."""
    R, C = indices.shape
    live = torch.arange(C, device=sel.device)[None, :] < count[:, None]
    pad = torch.where(live, indices, torch.full_like(indices, INT_MAX))
    sorted_idx, perm = pad.sort(dim=1)
    q = torch.where(valid, sel, torch.zeros_like(sel))
    loc = torch.searchsorted(sorted_idx, q.contiguous()).clamp(max=C - 1)
    found = (sorted_idx.gather(1, loc) == q) & valid
    return torch.where(found, perm.gather(1, loc), torch.full_like(loc, -1))


def check(scores, indices, count, k, out):
    """Tie-aware exactness: the selected scores, sorted, equal the exact top-k scores, sorted."""
    R, C = scores.shape
    n = count.clamp(max=k)
    col = torch.arange(k, device=out.device)[None, :]
    valid = col < n[:, None]
    assert not (out[valid] == -1).any(), "-1 inside the selected prefix"
    assert (out[~valid] == -1).all(), "padding past min(k, count) is not -1"
    pos = positions_of(indices, count, out, valid)
    assert not (valid & (pos < 0)).any(), (
        "selected index not among the row's candidates"
    )
    ps, _ = torch.where(valid, pos, torch.full_like(pos, INT_MAX)).sort(dim=1)
    assert not ((ps[:, 1:] == ps[:, :-1]) & (ps[:, 1:] != INT_MAX)).any(), (
        "duplicate selection"
    )
    got = torch.where(
        valid,
        scores.gather(1, pos.clamp(min=0)),
        torch.full_like(pos, 0, dtype=scores.dtype) - float("inf"),
    )
    ref = torch.topk(scores, k, dim=1).values
    ref = torch.where(valid, ref, torch.full_like(ref, -float("inf")))
    torch.testing.assert_close(
        got.sort(dim=1, descending=True).values, ref, rtol=0, atol=0
    )


def run_all(scores, indices, count, thr, k, with_offsets=True):
    R = scores.shape[0]
    off = (
        (torch.arange(R, dtype=torch.int32, device="cuda") * 1000)
        if with_offsets
        else None
    )
    out = torch.full((R, k), -7, dtype=torch.int32, device="cuda")
    topk_candidates(scores, indices, count, thr, out, out_offsets=off)
    torch.cuda.synchronize()
    if off is not None:
        out = torch.where(out >= 0, out - off[:, None], out)
    check(scores, indices, count, k, out)


def bf16_view(scores, thr):
    """The same rows as a bf16 slab: RNE scores, T rounded toward -inf so no candidate is lost."""
    sb = scores.to(torch.bfloat16)
    tb = thr.to(torch.bfloat16).float()
    down = torch.nextafter(
        tb.to(torch.bfloat16),
        torch.tensor(-float("inf"), dtype=torch.bfloat16, device=tb.device),
    ).float()
    return sb, torch.where(tb > thr, down, tb)


def run_bf16(scores, indices, count, thr, k, with_offsets=True):
    R = scores.shape[0]
    sb, tb = bf16_view(scores, thr)
    # a bf16 slab's T = -inf row holds every key in key order: the index of slot s is s (the slab is not read)
    slot = torch.arange(indices.shape[1], dtype=torch.int32, device="cuda")[None, :]
    indices = torch.where((tb == -float("inf"))[:, None], slot, indices)
    off = (
        (torch.arange(R, dtype=torch.int32, device="cuda") * 1000)
        if with_offsets
        else None
    )
    out = torch.full((R, k), -7, dtype=torch.int32, device="cuda")
    topk_candidates(sb, indices, count, tb, out, out_offsets=off)
    torch.cuda.synchronize()
    if off is not None:
        out = torch.where(out >= 0, out - off[:, None], out)
    try:
        check(sb.float(), indices, count, k, out)
    except AssertionError as e:
        raise AssertionError(f"bf16: {e}") from e


@pytest.mark.parametrize("k", [512, 1024, 2048])
def test_random_rows(k):
    _requires_sm100()
    gen = torch.Generator(device="cuda").manual_seed(k)
    counts = torch.randint(
        k + 1,
        TOPK_CANDIDATES_CAP + 1,
        (48,),
        generator=torch.Generator().manual_seed(k),
    ).tolist()
    counts[:4] = [k + 1, 4096, 8192, 8193]  # stage boundaries of the 2-buffer ring
    rows = make_rows(48, k, counts, gen)
    run_all(*rows, k)
    run_bf16(
        *rows, k
    )  # bf16 rounding makes wide exact ties: the bf16 kernel must order them


@pytest.mark.parametrize("k", [512, 2048])
def test_edges(k):
    _requires_sm100()
    gen = torch.Generator(device="cuda").manual_seed(7)
    cap = TOPK_CANDIDATES_CAP
    counts = [0, 1, k - 1, k, k + 1, cap, cap - 1, 8192, 8193, 4096]
    scores, indices, count, thr = make_rows(len(counts), k, counts, gen)
    run_all(scores, indices, count, thr, k)
    run_bf16(scores, indices, count, thr, k)
    # T = -inf rows (short rows keep every key)
    scores, indices, count, thr = make_rows(
        4, k, [k + 5, 5000, cap, 1], gen, thr_mode="neg_inf"
    )
    run_all(scores, indices, count, thr, k)
    run_bf16(scores, indices, count, thr, k)


@pytest.mark.parametrize("k", [512, 2048])
def test_ties(k):
    """Copies of the k-th value straddling the boundary, within the 256-slot tie buffer: the warp
    ballot path (<= 64 ties) and the radix path past it, and +0 / -0 copies (one value, two order
    keys)."""
    _requires_sm100()
    gen = torch.Generator(device="cuda").manual_seed(11)
    counts = [8000, 8000, 9000, 3000]
    scores, indices, count, thr = make_rows(len(counts), k, counts, gen)
    for r, m in ((0, 40), (1, 200), (2, 120)):
        s = scores[r, : counts[r]]
        vk = s.sort(descending=True).values[k - 1]
        s[s.argsort(descending=True)[k - m // 2 : k - m // 2 + m]] = vk
        thr[r] = s.min().half().float()
    s = scores[
        3, :3000
    ]  # k - 100 scores above, then 200 zeros of both signs, the rest below
    s[: k - 100] = 5.0
    s[k - 100 : k + 100] = 0.0
    s[k - 100 : k + 100 : 2] = -0.0
    thr[3] = s.min().half().float()
    run_all(scores, indices, count, thr, k)
    run_bf16(scores, indices, count, thr, k)


@pytest.mark.parametrize("k", [512, 2048])
def test_fp32_deterministic_and_slab_order_invariant(k):
    """FP32 candidate top-k emits bitwise-identical sorted indices across repeated launches
    and arbitrary candidate slab permutations, including equal-score and +/-0.0 ties."""
    _requires_sm100()
    gen = torch.Generator(device="cuda").manual_seed(23)
    counts = [k // 2, k, k + 1, 6000, 9000, 3000]
    scores, indices, count, thr = make_rows(len(counts), k, counts, gen)
    # Force an equal-score radix straddle (>64 ties) and a +/-0.0 tie.
    s4 = scores[4, : counts[4]]
    vk = s4.sort(descending=True).values[k - 1]
    s4[s4.argsort(descending=True)[k - 90 : k + 90]] = vk
    thr[4] = s4.min().half().float()
    s5 = scores[5, :3000]
    s5[: k - 80] = 5.0
    s5[k - 80 : k + 80] = 0.0
    s5[k - 80 : k + 80 : 2] = -0.0
    thr[5] = s5.min().half().float()

    R = len(counts)
    off = torch.arange(R, dtype=torch.int32, device="cuda") * 100
    ref = torch.empty((R, k), dtype=torch.int32, device="cuda")
    topk_candidates(scores, indices, count, thr, ref, out_offsets=off)
    torch.cuda.synchronize()
    check(scores, indices, count, k, torch.where(ref >= 0, ref - off[:, None], ref))

    # Repeated launches must be bitwise identical.
    for _ in range(5):
        out = torch.empty_like(ref)
        topk_candidates(scores, indices, count, thr, out, out_offsets=off)
        torch.cuda.synchronize()
        assert torch.equal(out, ref)

    # Shuffling candidate slab order per row must yield the exact same output.
    perm_scores = scores.clone()
    perm_indices = indices.clone()
    for r, n in enumerate(counts):
        p = torch.randperm(n, device="cuda", generator=gen)
        perm_scores[r, :n] = scores[r, :n][p]
        perm_indices[r, :n] = indices[r, :n][p]
    out_perm = torch.empty_like(ref)
    topk_candidates(perm_scores, perm_indices, count, thr, out_perm, out_offsets=off)
    torch.cuda.synchronize()
    assert torch.equal(out_perm, ref)


def test_fp8_indexer_exact_topk_matches_deepgemm_and_flags_fallback():
    _requires_sm100()
    import deep_gemm

    from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
        fp8_indexer_exact_topk,
    )

    torch.manual_seed(114)
    rows, heads, dim, keys, k = 32, 32, 128, 32768, 2048
    q = (torch.randn(rows, heads, dim, dtype=torch.bfloat16, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    w = torch.randn(rows, heads, dtype=torch.float32, device="cuda").abs() + 0.05
    kv = (torch.randn(keys, dim, dtype=torch.bfloat16, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    kv_scale = (
        torch.rand(keys, dtype=torch.float32, device="cuda") * 0.5 + 0.5
    ).contiguous()
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.linspace(1024, keys, rows, dtype=torch.int32, device="cuda")
    # Multi-request ragged slice on last 8 rows
    ks[24:] = 4096
    ke[24:] = torch.linspace(4096 + 512, keys, 8, dtype=torch.int32, device="cuda")

    out1, ov1, any1 = fp8_indexer_exact_topk(q, w, kv, kv_scale, ks, ke, k)
    out2, ov2, any2 = fp8_indexer_exact_topk(q, w, kv, kv_scale, ks, ke, k)
    torch.cuda.synchronize()
    assert torch.equal(out1, out2)
    assert int(any1.item()) == 0 and int(any2.item()) == 0
    assert int(ov1.sum().item()) == 0

    ref_logits = deep_gemm.fp8_mqa_logits(
        q, (kv, kv_scale), w, ks, ke, clean_logits=False
    )
    for r in range(rows):
        s_r, e_r = int(ks[r].item()), int(ke[r].item())
        n_r = e_r - s_r
        valid_k = min(k, n_r)
        got = out1[r, :valid_k]
        assert (got >= 0).all() and (out1[r, valid_k:] == -1).all()
        got_scores = ref_logits[r, s_r + got.long()].sort(descending=True).values
        ref_scores = (
            torch.topk(ref_logits[r, s_r:e_r], valid_k)
            .values.sort(descending=True)
            .values
        )
        torch.testing.assert_close(got_scores, ref_scores, rtol=1e-5, atol=1e-5)

    # Adversarial all-constant scores (count > cap) and NaN scores must flag fallback
    # AND return exact deterministic top-k directly with zero host sync.
    q_zero = torch.zeros_like(q[:4])
    out_const, ov_const, bad_const = fp8_indexer_exact_topk(
        q_zero,
        w[:4],
        kv,
        kv_scale,
        ks[:4],
        torch.full((4,), keys, dtype=torch.int32, device="cuda"),
        k,
    )
    assert int(bad_const.item()) == 4 and bool((ov_const != 0).all().item())
    expected_zero = torch.arange(k, dtype=torch.int32, device="cuda").expand(4, k)
    assert torch.equal(out_const, expected_zero)

    kv_scale_nan = kv_scale.clone()
    kv_scale_nan[1234] = float("nan")
    out_nan, ov_nan, bad_nan = fp8_indexer_exact_topk(
        q[:4],
        w[:4],
        kv,
        kv_scale_nan,
        ks[:4],
        torch.full((4,), keys, dtype=torch.int32, device="cuda"),
        k,
    )
    assert int(bad_nan.item()) == 4 and bool((ov_nan != 0).all().item())
    assert not (out_nan == 1234).any()

    # Forced-overflow exactness test covering BOTH UMMA tensor-core fallback (slots 0..3)
    # and tail fallback (slots 4..7) against deep_gemm.fp8_mqa_logits on non-trivial scores!
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer_exact_fallback import (
        fp8_indexer_exact_fallback,
    )

    n_forced = 10
    bad_rows_forced = torch.arange(n_forced, dtype=torch.int32, device="cuda")
    bad_cnt_forced = torch.tensor([n_forced], dtype=torch.int32, device="cuda")
    off_forced = torch.arange(n_forced, dtype=torch.int32, device="cuda") * 17
    # (a) Full Tensor-Core UMMA path (max_slots >= n_forced)
    out_umma = torch.full((n_forced, k), -7, dtype=torch.int32, device="cuda")
    fp8_indexer_exact_fallback(
        q[:n_forced],
        w[:n_forced],
        kv,
        kv_scale,
        ks[:n_forced],
        ke[:n_forced],
        bad_rows_forced,
        bad_cnt_forced,
        out_umma,
        out_offsets=off_forced,
        max_slots=16,
    )
    # (b) Multi-batch Tensor-Core UMMA path (max_slots=4 -> 3 zero-sync UMMA batches)
    out_multibatch = torch.full((n_forced, k), -7, dtype=torch.int32, device="cuda")
    fp8_indexer_exact_fallback(
        q[:n_forced],
        w[:n_forced],
        kv,
        kv_scale,
        ks[:n_forced],
        ke[:n_forced],
        bad_rows_forced,
        bad_cnt_forced,
        out_multibatch,
        out_offsets=off_forced,
        max_slots=4,
    )
    # (c) Tail fallback path (max_slots=0 -> covers >16*max_slots overflow)
    out_tail = torch.full((4, k), -7, dtype=torch.int32, device="cuda")
    fp8_indexer_exact_fallback(
        q[:4],
        w[:4],
        kv,
        kv_scale,
        ks[:4],
        ke[:4],
        bad_rows_forced[:4],
        torch.tensor([4], dtype=torch.int32, device="cuda"),
        out_tail,
        out_offsets=off_forced[:4],
        max_slots=0,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_umma, out_multibatch)
    assert torch.equal(out_umma[:4], out_tail)
    for r in range(n_forced):
        s_r, e_r = int(ks[r].item()), int(ke[r].item())
        valid_k = min(k, e_r - s_r)
        got = out_umma[r, :valid_k] - off_forced[r]
        assert (got >= 0).all() and (out_umma[r, valid_k:] == -1).all()
        assert torch.equal(got, got.sort().values)
        got_scores = ref_logits[r, s_r + got.long()].sort(descending=True).values
        ref_scores = (
            torch.topk(ref_logits[r, s_r:e_r], valid_k)
            .values.sort(descending=True)
            .values
        )
        torch.testing.assert_close(got_scores, ref_scores, rtol=1e-5, atol=1e-5)

    # Forced repetitive-tie overflow (>12288 tied keys at score 0 + top-1000 distinct high keys)
    kv_rep = kv.clone()
    kv_scale_rep = kv_scale.clone()
    kv_scale_rep[1000:] = 0.0  # 31,768 keys tied at 0.0 -> overflows cap & tie buffer!
    out_rep, ov_rep, bad_rep = fp8_indexer_exact_topk(
        q[:8],
        w[:8],
        kv_rep,
        kv_scale_rep,
        torch.zeros(8, dtype=torch.int32, device="cuda"),
        torch.full((8,), keys, dtype=torch.int32, device="cuda"),
        k,
    )
    torch.cuda.synchronize()
    assert int(bad_rep.item()) == 8 and bool((ov_rep != 0).all().item())
    ref_rep = deep_gemm.fp8_mqa_logits(
        q[:8],
        (kv_rep, kv_scale_rep),
        w[:8],
        torch.zeros(8, dtype=torch.int32, device="cuda"),
        torch.full((8,), keys, dtype=torch.int32, device="cuda"),
        clean_logits=False,
    )
    for r in range(8):
        got = out_rep[r]
        got_scores = ref_rep[r, got.long()].sort(descending=True).values
        ref_scores = torch.topk(ref_rep[r], k).values.sort(descending=True).values
        torch.testing.assert_close(got_scores, ref_scores, rtol=1e-5, atol=1e-5)

    # Expanded kTieCap=1024 fast path: 600 tied keys straddling rank k in candidate slab
    # must resolve in-kernel without flagging fallback and match exact deterministic order.
    gen_tie = torch.Generator(device="cuda").manual_seed(117)
    s_tie, idx_tie, cnt_tie, thr_tie = make_rows(2, k, [8000, 8000], gen_tie)
    for r, n_ties in ((0, 500), (1, 900)):
        s_r = s_tie[r, :8000]
        vk = s_r.sort(descending=True).values[k - 1]
        s_r[
            s_r.argsort(descending=True)[k - n_ties // 2 : k - n_ties // 2 + n_ties]
        ] = vk
        thr_tie[r] = s_r.min().half().float()
    ov_tie = torch.zeros(2, dtype=torch.int32, device="cuda")
    bad_r_tie = torch.empty(2, dtype=torch.int32, device="cuda")
    bad_c_tie = torch.zeros(1, dtype=torch.int32, device="cuda")
    out_tie = torch.empty((2, k), dtype=torch.int32, device="cuda")
    topk_candidates(
        s_tie,
        idx_tie,
        cnt_tie,
        thr_tie,
        out_tie,
        overflow=ov_tie,
        bad_rows=bad_r_tie,
        bad_count=bad_c_tie,
    )
    torch.cuda.synchronize()
    assert int(bad_c_tie.item()) == 0 and int(ov_tie.sum().item()) == 0
    check(s_tie, idx_tie, cnt_tie, k, out_tie)
    # Slab-order invariance with 900 ties (exceeding old kTieCap=256)
    p0 = torch.randperm(8000, device="cuda", generator=gen_tie)
    p1 = torch.randperm(8000, device="cuda", generator=gen_tie)
    s_tie_p = torch.stack([s_tie[0, :8000][p0], s_tie[1, :8000][p1]])
    idx_tie_p = torch.stack([idx_tie[0, :8000][p0], idx_tie[1, :8000][p1]])
    out_tie_p = torch.empty_like(out_tie)
    topk_candidates(s_tie_p, idx_tie_p, cnt_tie, thr_tie, out_tie_p)
    torch.cuda.synchronize()
    assert torch.equal(out_tie, out_tie_p)

    # Repeated 8-CTA fallback calls verifying self-cleaning g_hist12 / g_counters scratch
    out_umma2 = torch.full_like(out_umma, -9)
    fp8_indexer_exact_fallback(
        q[:n_forced],
        w[:n_forced],
        kv,
        kv_scale,
        ks[:n_forced],
        ke[:n_forced],
        bad_rows_forced,
        bad_cnt_forced,
        out_umma2,
        out_offsets=off_forced,
        max_slots=16,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_umma, out_umma2)


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("k", [512, 2048])
def test_wide_ties(k, dtype):
    """Wide rank-k bins must yield k valid indices without dropping higher scores beyond the first 256 entries."""
    _requires_sm100()
    run = run_all if dtype == "fp32" else run_bf16
    gen = torch.Generator(device="cuda").manual_seed(13)
    cap = TOPK_CANDIDATES_CAP

    def copy_kth(s):
        order = s.argsort(descending=True)
        s[order[k - 400 : k + 1200]] = s[order[k - 1]].item()

    scores, indices, count, thr = make_rows(4, k, [cap, 9000, 3000, 8192], gen)
    scores[0] = 0.0
    thr[0] = 0.0
    copy_kth(scores[1, :9000])
    # k - 100 scores above, then 1000 zeros of both signs, the rest below
    s = scores[2, :3000]
    s[: k - 100] = 5.0
    s[k - 100 : k + 900] = 0.0
    s[k - 100 : k + 900 : 2] = -0.0
    thr[2] = s.min().half().float()
    # 4096 zeros arrive first, then k - 100 scores above and 200 of a higher value in the zeros' bin
    # (one fp16-code bin of score - T for fp32, one log bin for bf16)
    s = scores[3, :8192]
    late = 4096 + (k - 100)
    s[:4096] = 0.0
    s[4096:late] = 5.0
    s[late : late + 200] = 2.0**-8 if dtype == "fp32" else 2.0**-7
    s[late + 200 :] = -0.5
    thr[3] = -1.0
    run(scores, indices, count, thr, k)
    # T = -inf rows (short rows keep every key)
    scores, indices, count, thr = make_rows(2, k, [cap, 5000], gen, thr_mode="neg_inf")
    scores[0] = -3.0
    copy_kth(scores[1, :5000])
    run(scores, indices, count, thr, k)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
