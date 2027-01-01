"""Correctness tests for the prefill DSA candidate top-k (``dsa/litetopk_prefill/topk_candidates_fp32.cuh``
and ``dsa/litetopk_prefill/topk_candidates_bf16.cuh``).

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
    topk_candidates_bf16,
    topk_candidates_fp32,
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
    topk_candidates_fp32(scores, indices, count, thr, out, out_offsets=off)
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
    topk_candidates_bf16(sb, indices, count, tb, out, out_offsets=off)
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


def test_fp32_deterministic_and_exact_fallback():
    _requires_sm100()
    import deep_gemm

    from sglang.kernels.ops.attention.dsa.litetopk_prefill import fp8_indexer_exact_topk
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer_exact_fallback import (
        fp8_indexer_exact_fallback,
    )

    k = 2048
    gen = torch.Generator(device="cuda").manual_seed(23)
    counts = [k // 2, 9000, 3000]
    scores, indices, count, thr = make_rows(3, k, counts, gen)
    s1 = scores[1, :9000]
    s1[s1.argsort(descending=True)[k - 450 : k + 450]] = s1.sort(
        descending=True
    ).values[k - 1]
    thr[1] = s1.min().half().float()
    s2 = scores[2, :3000]
    s2[: k - 80], s2[k - 80 : k + 80], s2[k - 80 : k + 80 : 2] = 5.0, 0.0, -0.0
    thr[2] = s2.min().half().float()

    off = torch.arange(3, dtype=torch.int32, device="cuda") * 100
    ref = torch.empty((3, k), dtype=torch.int32, device="cuda")
    ov = torch.zeros(3, dtype=torch.int32, device="cuda")
    bad_r, bad_c = (
        torch.empty(3, dtype=torch.int32, device="cuda"),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    topk_candidates_fp32(
        scores,
        indices,
        count,
        thr,
        ref,
        out_offsets=off,
        overflow=ov,
        bad_rows=bad_r,
        bad_count=bad_c,
    )
    assert int(bad_c.item()) == 0 and int(ov.sum().item()) == 0
    check(scores, indices, count, k, torch.where(ref >= 0, ref - off[:, None], ref))

    perm_s, perm_i = scores.clone(), indices.clone()
    for r, n in enumerate(counts):
        p = torch.randperm(n, device="cuda", generator=gen)
        perm_s[r, :n], perm_i[r, :n] = scores[r, :n][p], indices[r, :n][p]
    out_p = torch.empty_like(ref)
    topk_candidates_fp32(
        perm_s, perm_i, count, thr, out_p, out_offsets=off, deterministic=True
    )
    assert torch.equal(out_p, ref)

    torch.manual_seed(114)
    rows, keys = 8, 32768
    q = (torch.randn(rows, 32, 128, dtype=torch.bfloat16, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    w = torch.randn(rows, 32, dtype=torch.float32, device="cuda").abs() + 0.05
    kv = (torch.randn(keys, 128, dtype=torch.bfloat16, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    kv_s = (
        torch.rand(keys, dtype=torch.float32, device="cuda") * 0.5 + 0.5
    ).contiguous()
    ks = torch.tensor([0] * 6 + [4096, 4096], dtype=torch.int32, device="cuda")
    ke = torch.linspace(1024, keys, rows, dtype=torch.int32, device="cuda")

    out1, ov1, any1 = fp8_indexer_exact_topk(q, w, kv, kv_s, ks, ke, k)
    assert int(any1.item()) == 0 and int(ov1.sum().item()) == 0
    ref_l = deep_gemm.fp8_mqa_logits(q, (kv, kv_s), w, ks, ke, clean_logits=False)
    for r in range(rows):
        s_r, e_r = int(ks[r].item()), int(ke[r].item())
        vn = min(k, e_r - s_r)
        got = out1[r, :vn]
        assert (got >= 0).all() and (out1[r, vn:] == -1).all()
        got_v = ref_l[r, s_r + got.long()].sort(descending=True).values
        ref_v = torch.topk(ref_l[r, s_r:e_r], vn).values.sort(descending=True).values
        torch.testing.assert_close(got_v, ref_v, rtol=1e-5, atol=1e-5)

    ke4 = torch.full((4,), keys, dtype=torch.int32, device="cuda")
    out_c, _, bc = fp8_indexer_exact_topk(
        torch.zeros_like(q[:4]), w[:4], kv, kv_s, ks[:4], ke4, k
    )
    assert int(bc.item()) == 4 and torch.equal(
        out_c, torch.arange(k, dtype=torch.int32, device="cuda").expand(4, k)
    )
    kv_nan = kv_s.clone()
    kv_nan[1234] = float("nan")
    out_n, _, bn = fp8_indexer_exact_topk(q[:4], w[:4], kv, kv_nan, ks[:4], ke4, k)
    assert int(bn.item()) == 4 and not (out_n == 1234).any()

    br = torch.arange(6, dtype=torch.int32, device="cuda")
    c6, c4 = (
        torch.tensor([6], dtype=torch.int32, device="cuda"),
        torch.tensor([4], dtype=torch.int32, device="cuda"),
    )
    out_u, out_t = (
        torch.full((6, k), -7, dtype=torch.int32, device="cuda"),
        torch.full((4, k), -7, dtype=torch.int32, device="cuda"),
    )
    fp8_indexer_exact_fallback(
        q[:6], w[:6], kv, kv_s, ks[:6], ke[:6], br, c6, out_u, max_slots=4
    )
    fp8_indexer_exact_fallback(
        q[:4], w[:4], kv, kv_s, ks[:4], ke[:4], br[:4], c4, out_t, max_slots=0
    )
    assert torch.equal(out_u[:4], out_t)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
