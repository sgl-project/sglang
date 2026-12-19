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
def test_wide_ties_fp32(k):
    """Wide rank-k pivot bins (> 256 elements) on fp32 slabs are resolved
    exactly via the CTA radix select (`radix_ties_large`), covering identical
    ties, distinct fp32 scores within a single 12-bit fp16 bin, +/-0.0 ties,
    and 3-stage streaming rows."""
    _requires_sm100()
    gen = torch.Generator(device="cuda").manual_seed(17)
    cap = TOPK_CANDIDATES_CAP
    counts = [8000, 8000, 4000, cap]
    scores, indices, count, thr = make_rows(len(counts), k, counts, gen)

    # Row 0: 512 identical copies straddling rank k
    s0 = scores[0, : counts[0]]
    vk0 = s0.sort(descending=True).values[k - 1]
    s0[s0.argsort(descending=True)[k - 256 : k + 256]] = vk0
    thr[0] = s0.min().half().float()

    # Row 1: 600 distinct fp32 scores in one 12-bit fp16 bin (y in [1.0, 1.0001])
    s1 = scores[1, : counts[1]]
    s1[:] = 0.0
    s1[: k - 200] = 10.0
    s1[k - 200 : k + 400] = torch.linspace(
        1.0, 1.0 + 1e-4, 600, dtype=torch.float32, device="cuda"
    )
    thr[1] = 0.0

    # Row 2: 400 signed zeros (+0.0 / -0.0) straddling rank k
    s2 = scores[2, : counts[2]]
    s2[:] = -5.0
    s2[: k - 200] = 5.0
    s2[k - 200 : k + 200] = 0.0
    s2[k - 200 : k + 200 : 2] = -0.0
    thr[2] = -5.0

    # Row 3: full cap (3-stage streaming) with 1000 ties at rank k
    s3 = scores[3, : counts[3]]
    vk3 = s3.sort(descending=True).values[k - 1]
    s3[s3.argsort(descending=True)[k - 500 : k + 500]] = vk3
    thr[3] = s3.min().half().float()

    run_all(scores, indices, count, thr, k)


def test_anomaly_flagging_fp32():
    """Verify per-row `bad_rows` and scalar `any_bad` anomaly flags for normal
    rows, slab overflow, candidate underflow, and non-finite scores/thresholds."""
    _requires_sm100()
    k = 2048
    gen = torch.Generator(device="cuda").manual_seed(23)
    counts = [4000, 4000, k - 10, 4000, 4000]
    scores, indices, count, thr = make_rows(len(counts), k, counts, gen)
    ks = torch.zeros(len(counts), dtype=torch.int32, device="cuda")
    ke = torch.full((len(counts),), 8000, dtype=torch.int32, device="cuda")
    overflow = torch.tensor([0, 1, 0, 0, 0], dtype=torch.int32, device="cuda")
    scores[3, 100] = float("nan")
    thr[4] = float("nan")

    bad_rows = torch.empty(len(counts), dtype=torch.uint8, device="cuda")
    any_bad = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.full((len(counts), k), -7, dtype=torch.int32, device="cuda")
    topk_candidates(
        scores,
        indices,
        count,
        thr,
        out,
        ks=ks,
        ke=ke,
        overflow=overflow,
        bad_rows=bad_rows,
        any_bad=any_bad,
    )
    torch.cuda.synchronize()
    assert bad_rows.tolist() == [0, 1, 1, 1, 1]
    assert int(any_bad.item()) == 1

    # Clean single-row call leaves both bad_rows and any_bad zero.
    bad_clean = torch.ones(1, dtype=torch.uint8, device="cuda")
    any_clean = torch.zeros(1, dtype=torch.int32, device="cuda")
    out_clean = torch.full((1, k), -7, dtype=torch.int32, device="cuda")
    topk_candidates(
        scores[:1],
        indices[:1],
        count[:1],
        thr[:1],
        out_clean,
        ks=ks[:1],
        ke=ke[:1],
        overflow=overflow[:1],
        bad_rows=bad_clean,
        any_bad=any_clean,
    )
    torch.cuda.synchronize()
    assert bad_clean.tolist() == [0]
    assert int(any_clean.item()) == 0
    check(scores[:1], indices[:1], count[:1], k, out_clean)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
