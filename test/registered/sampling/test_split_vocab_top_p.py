"""GPU parity, determinism, JIT stability, and CUDA Graph tests for split-vocab top-p/min-p."""

import sys
import time

import pytest
import torch

from sglang.kernels import KernelBackend, select_kernel
from sglang.kernels.ops.sampling import split_vocab_top_p as sv
from sglang.kernels.ops.sampling.split_vocab_top_p import (
    softmax_top_p_min_p_renorm,
    softmax_top_p_min_p_sample,
    top_p_min_p_renorm_probs,
    top_p_min_p_sample_from_probs,
    warmup_split_vocab_top_p,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _ref_renorm_probs(
    probs: torch.Tensor,
    top_p=None,
    min_p=None,
    *,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Exact tie-preserving PyTorch reference over float32 sanitized probabilities."""
    p = probs.to(torch.float32)
    p = torch.where(torch.isfinite(p) & (p > 0.0), p, torch.zeros_like(p))
    num_rows, vocab = p.shape
    if num_rows == 0 or vocab == 0:
        return p.clone()
    if top_p is None and min_p is None:
        return p.clone()

    def _expand(val, default):
        if val is None:
            return torch.full(
                (num_rows,), default, dtype=torch.float32, device=p.device
            )
        if isinstance(val, torch.Tensor):
            t = val.to(device=p.device, dtype=torch.float32).reshape(-1)
            if t.numel() == 1:
                return t.expand(num_rows)
            return t.repeat_interleave(rows_per_request)
        return torch.full((num_rows,), float(val), dtype=torch.float32, device=p.device)

    top_ps = _expand(top_p, 1.0)
    min_ps = _expand(min_p, 0.0).clamp(0.0, 1.0)

    p64 = p.to(torch.float64)
    sorted_p, _ = torch.sort(p64, dim=-1, descending=True)
    max_p = sorted_p[:, :1]
    row_sum = sorted_p.sum(dim=-1, keepdim=True)

    if top_p is not None:
        cs = torch.cumsum(sorted_p, dim=-1)
        pre_keep = (sorted_p > 0.0) & (
            (cs - sorted_p) < top_ps[:, None].to(torch.float64)
        )
        pre_keep[:, 0] = sorted_p[:, 0] > 0.0
        cutoff = sorted_p.masked_fill(~pre_keep, float("inf")).amin(
            dim=-1, keepdim=True
        )
        cutoff = torch.where(top_ps[:, None] >= 1.0, torch.zeros_like(cutoff), cutoff)
        cutoff = torch.where(top_ps[:, None] <= 0.0, max_p, cutoff)
        cutoff = torch.where(
            row_sum <= top_ps[:, None].to(torch.float64),
            torch.zeros_like(cutoff),
            cutoff,
        )
        cutoff = torch.where(max_p <= 0.0, torch.zeros_like(cutoff), cutoff)
    else:
        cutoff = torch.zeros_like(max_p)

    min_thresh = (
        max_p * min_ps[:, None].to(torch.float64)
        if min_p is not None
        else torch.zeros_like(max_p)
    )
    thresh = torch.maximum(cutoff, min_thresh)
    keep = (p64 > 0.0) & (p64 >= thresh)
    kept = torch.where(keep, p64, torch.zeros_like(p64))
    denom = kept.sum(dim=-1, keepdim=True)
    out = torch.where(
        denom > 0.0,
        kept / torch.where(denom > 0.0, denom, torch.ones_like(denom)),
        torch.zeros_like(kept),
    )
    return out.to(torch.float32)


def _ref_softmax_renorm(
    logits: torch.Tensor,
    temperatures=None,
    top_p=None,
    min_p=None,
    *,
    rows_per_request: int = 1,
) -> torch.Tensor:
    num_rows = logits.shape[0]
    x = logits.to(torch.float32)
    if temperatures is not None:
        if isinstance(temperatures, torch.Tensor):
            t = temperatures.to(device=logits.device, dtype=torch.float32).reshape(-1)
            if t.numel() > 1:
                t = t.repeat_interleave(rows_per_request)
            t = t.view(-1, 1)
        else:
            t = float(temperatures)
        x = x / t
    # Handle all-(-inf) / +inf / NaN rows consistently with kernel sanitization.
    pos_inf = x == float("inf")
    any_pos_inf = pos_inf.any(dim=-1, keepdim=True)
    finite_x = torch.where(torch.isfinite(x), x, torch.full_like(x, float("-inf")))
    any_finite = torch.isfinite(finite_x).any(dim=-1, keepdim=True)
    safe_x = torch.where(any_finite, finite_x, torch.zeros_like(finite_x))
    probs = torch.softmax(safe_x, dim=-1)
    probs = torch.where(any_finite, probs, torch.zeros_like(probs))
    inf_probs = pos_inf.to(torch.float32)
    inf_probs = inf_probs / inf_probs.sum(dim=-1, keepdim=True).clamp_min(1.0)
    probs = torch.where(any_pos_inf, inf_probs, probs)
    if top_p is None and min_p is None:
        return probs
    return _ref_renorm_probs(
        probs, top_p=top_p, min_p=min_p, rows_per_request=rows_per_request
    )


def _make_mixed_logits(
    num_rows: int, vocab: int, dtype: torch.dtype, seed: int
) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = (
        torch.randn(
            (num_rows, vocab), device="cuda", dtype=torch.float32, generator=gen
        )
        * 1.5
    )
    # Mix peaked, moderate, uniform, and exact-tie rows.
    if num_rows >= 1:
        k = min(16, vocab)
        logits[0, :k] += torch.linspace(12.0, 2.0, k, device="cuda")
    if num_rows >= 2:
        logits[1].zero_()
    if num_rows >= 3:
        k = min(8, vocab)
        logits[2].fill_(0.0)
        logits[2, :k] = 5.0
    return logits.to(dtype)


def test_kernel_spec_registration():
    assert (
        select_kernel("sampling.top_p_min_p_renorm_probs", KernelBackend.TRITON).load()
        is top_p_min_p_renorm_probs
    )
    assert (
        select_kernel(
            "sampling.softmax_top_p_min_p_renorm", KernelBackend.TRITON
        ).load()
        is softmax_top_p_min_p_renorm
    )
    assert (
        select_kernel(
            "sampling.top_p_min_p_sample_from_probs", KernelBackend.TRITON
        ).load()
        is top_p_min_p_sample_from_probs
    )
    assert (
        select_kernel(
            "sampling.softmax_top_p_min_p_sample", KernelBackend.TRITON
        ).load()
        is softmax_top_p_min_p_sample
    )


@pytest.mark.parametrize(
    "vocab", [17, 128, 1024, 4096, 32000, 128256, 151936, 152064, 200064, 256000]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_vocab_sizes_and_dtypes_parity(vocab, dtype):
    num_rows = 4
    logits = _make_mixed_logits(num_rows, vocab, dtype, seed=101 + vocab)
    temps = torch.tensor([0.7, 1.0, 1.3, 0.9], device="cuda", dtype=torch.float32)
    top_ps = torch.tensor([0.9, 0.95, 0.5, 0.99], device="cuda", dtype=torch.float32)
    min_ps = torch.tensor([0.05, 0.0, 0.1, 0.02], device="cuda", dtype=torch.float32)

    got_fused = softmax_top_p_min_p_renorm(logits, temps, top_ps, min_ps)
    ref_fused = _ref_softmax_renorm(logits, temps, top_ps, min_ps)
    torch.testing.assert_close(got_fused, ref_fused, atol=1e-4, rtol=1e-3)

    probs = torch.softmax(logits.float() / temps[:, None], dim=-1).to(dtype)
    got_probs = top_p_min_p_renorm_probs(probs, top_ps, min_ps)
    ref_probs = _ref_renorm_probs(probs, top_ps, min_ps)
    torch.testing.assert_close(got_probs, ref_probs, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("vocab", [256, 32000])
@pytest.mark.parametrize("mode", ["top_p_only", "min_p_only", "both", "none"])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("rows_per_request", [1, 4])
def test_filter_combinations_and_rows_per_request(
    vocab, mode, scalar, rows_per_request
):
    num_reqs = 4
    num_rows = num_reqs * rows_per_request
    logits = _make_mixed_logits(num_rows, vocab, torch.float32, seed=42)
    temps = (
        0.85
        if scalar
        else torch.linspace(0.6, 1.2, num_reqs, device="cuda").view(num_reqs, 1)
    )
    top_p = None
    min_p = None
    if mode in ("top_p_only", "both"):
        top_p = 0.9 if scalar else torch.tensor([0.8, 0.95, 1.0, 0.3], device="cuda")
    if mode in ("min_p_only", "both"):
        min_p = 0.05 if scalar else torch.tensor([0.0, 0.05, 0.2, 0.01], device="cuda")

    got_fused = softmax_top_p_min_p_renorm(
        logits, temps, top_p, min_p, rows_per_request=rows_per_request
    )
    ref_fused = _ref_softmax_renorm(
        logits, temps, top_p, min_p, rows_per_request=rows_per_request
    )
    torch.testing.assert_close(got_fused, ref_fused, atol=1e-5, rtol=1e-4)

    probs = _ref_softmax_renorm(logits, temps, rows_per_request=rows_per_request)
    got_probs = top_p_min_p_renorm_probs(
        probs, top_p, min_p, rows_per_request=rows_per_request
    )
    ref_probs = _ref_renorm_probs(
        probs, top_p, min_p, rows_per_request=rows_per_request
    )
    torch.testing.assert_close(got_probs, ref_probs, atol=1e-5, rtol=1e-4)

    # Verify in-place aliasing (`out is input`) produces identical results.
    inplace_probs = probs.clone()
    top_p_min_p_renorm_probs(
        inplace_probs,
        top_p,
        min_p,
        out=inplace_probs,
        rows_per_request=rows_per_request,
    )
    assert torch.equal(inplace_probs, got_probs)

    inplace_logits = logits.clone()
    softmax_top_p_min_p_renorm(
        inplace_logits,
        temps,
        top_p,
        min_p,
        out=inplace_logits,
        rows_per_request=rows_per_request,
    )
    assert torch.equal(inplace_logits, got_fused)


@pytest.mark.parametrize("vocab", [512, 32000])
def test_boundary_thresholds_and_masking(vocab):
    """Covers top_p=1/0/1e-6, min_p=0/1, -inf block/split masks, sparse top-k probs, NaN, and extremes."""
    torch.manual_seed(17)
    num_rows = 10
    logits = torch.randn((num_rows, vocab), device="cuda", dtype=torch.float32) * 2.0
    # Row 0: top_p = 1.0, min_p = 0.0 (identity softmax)
    # Row 1: top_p = 1e-6 (greedy-equivalent)
    # Row 2: top_p = 0.0 (explicit greedy with exact ties)
    logits[2].fill_(0.0)
    logits[2, [3, 19, vocab - 1]] = 8.0
    # Row 3: min_p = 1.0 (greedy via min_p)
    logits[3].fill_(0.0)
    logits[3, [5, 11]] = 6.0
    # Row 4: -inf masked except 16 tokens (leaves entire 2048-blocks and splits all -inf)
    logits[4].fill_(float("-inf"))
    logits[4, :16] = torch.linspace(4.0, 0.5, 16, device="cuda")
    # Row 5: all -inf row (must not emit NaN)
    logits[5].fill_(float("-inf"))
    # Row 6: extreme finite logits
    logits[6] = torch.linspace(-1e4, 1e4, vocab, device="cuda")
    # Row 7: +inf entries
    logits[7, [0, 7]] = float("inf")
    # Row 8: NaN entry mixed with finite entries (NaN sanitized to 0)
    logits[8, 0] = float("nan")
    # Row 9: uniform distribution
    logits[9].fill_(3.25)

    top_ps = torch.tensor(
        [1.0, 1e-6, 0.0, 1.0, 0.9, 0.9, 0.95, 0.9, 0.9, 0.85],
        device="cuda",
        dtype=torch.float32,
    )
    min_ps = torch.tensor(
        [0.0, 0.0, 0.0, 1.0, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0],
        device="cuda",
        dtype=torch.float32,
    )

    got = softmax_top_p_min_p_renorm(logits, 1.0, top_ps, min_ps)
    ref = _ref_softmax_renorm(logits, 1.0, top_ps, min_ps)
    assert not torch.isnan(got).any()
    assert not torch.isinf(got).any()
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
    # Row 5 (all -inf) stays exact 0.0.
    assert (got[5] == 0.0).all()

    # Post-top_k sparse probs (0.0 masked entries) + all-zero row + NaN entry.
    sparse_probs = torch.zeros((4, vocab), device="cuda", dtype=torch.float32)
    sparse_probs[0, :32] = torch.softmax(
        torch.linspace(3.0, 0.1, 32, device="cuda"), dim=-1
    )
    sparse_probs[1].zero_()
    sparse_probs[2, :16] = torch.softmax(torch.randn(16, device="cuda"), dim=-1)
    sparse_probs[2, 16] = float("nan")
    sparse_probs[3, [0, 1, 2]] = torch.tensor([0.5, 0.5, 0.0], device="cuda")
    sp_top_p = torch.tensor([0.9, 0.9, 0.8, 0.4], device="cuda")
    sp_min_p = torch.tensor([0.05, 0.1, 0.0, 0.0], device="cuda")
    got_sp = top_p_min_p_renorm_probs(sparse_probs, sp_top_p, sp_min_p)
    ref_sp = _ref_renorm_probs(sparse_probs, sp_top_p, sp_min_p)
    assert not torch.isnan(got_sp).any()
    torch.testing.assert_close(got_sp, ref_sp, atol=1e-5, rtol=1e-4)
    assert (got_sp[1] == 0.0).all()
    assert torch.equal(got_sp[3, :3], torch.tensor([0.5, 0.5, 0.0], device="cuda"))


def test_empty_inputs():
    empty_rows = torch.empty((0, 32000), device="cuda", dtype=torch.float32)
    assert top_p_min_p_renorm_probs(empty_rows, top_p=0.9).shape == (0, 32000)
    assert softmax_top_p_min_p_renorm(empty_rows, 1.0, top_p=0.9).shape == (0, 32000)

    empty_vocab = torch.empty((4, 0), device="cuda", dtype=torch.float32)
    assert top_p_min_p_renorm_probs(empty_vocab, top_p=0.9).shape == (4, 0)
    assert softmax_top_p_min_p_renorm(empty_vocab, 1.0, top_p=0.9).shape == (4, 0)


def test_adversarial_near_ties_triggers_exact_fallback():
    """Verify >MAX_CAND distinct values inside one Stage-2 fine bin trigger Mode 2 and match exact ref."""
    vocab = 32000
    # Place one anchor 16384 ULPs higher inside the same coarse bin so Stage 2 uses
    # shift >= 8 (bin width >= 256 ULPs), then pack 1024 tokens each at base+2,
    # base+1, and base (all inside the same fine bin, > MAX_CAND = 512) so Stage 2
    # routes to Mode 2 exact 10-pass 8-way bit search.
    base_val = torch.tensor(1.0 / 4096.0, dtype=torch.float32, device="cuda")
    base_bits = base_val.view(torch.int32).item()
    p0 = torch.tensor(base_bits, dtype=torch.int32, device="cuda").view(torch.float32)
    p1 = torch.tensor(base_bits + 1, dtype=torch.int32, device="cuda").view(
        torch.float32
    )
    p2 = torch.tensor(base_bits + 2, dtype=torch.int32, device="cuda").view(
        torch.float32
    )
    p_anchor = torch.tensor(base_bits + 16384, dtype=torch.int32, device="cuda").view(
        torch.float32
    )
    probs = torch.zeros((2, vocab), dtype=torch.float32, device="cuda")
    # Row 0: 1 anchor + 1024 copies each of p2, p1, p0 (~0.25 each), remainder in tail.
    # At top_p=0.35, exact cutoff is p1: keeps anchor, p2, and p1; excludes 1-ULP neighbor p0.
    probs[0, 0] = p_anchor
    probs[0, 1:1025] = p2
    probs[0, 1025:2049] = p1
    probs[0, 2049:3073] = p0
    rem = 1.0 - probs[0, :3073].sum()
    probs[0, 3073:] = rem / (vocab - 3073)
    # Row 1: 1-ULP tie pair right at the cutoff (verifies 0-ULP hi_bits = max_b + 1 precision).
    p_hi = torch.tensor(0.6, dtype=torch.float32, device="cuda")
    p_lo = (p_hi.view(torch.int32) - 1).view(torch.float32)
    probs[1, 0] = p_hi
    probs[1, 1] = p_lo
    probs[1, 2:] = 0.0

    # Verify Stage 2 actually routes Row 0 into Mode 2 fallback.
    splits = sv._choose_splits(2, vocab)
    split_size_16 = sv.triton.cdiv(sv.triton.cdiv(vocab, splits), 16)
    scratch = sv._alloc_split_scratch(2, splits, need_top_p=True, device=probs.device)
    pmax, psum, _, _, _, _, _, phist = scratch[:8]
    mode = scratch[15]
    top_ps = torch.tensor([0.35, 0.5], device="cuda", dtype=torch.float32)
    sv._probs_coarse_hist_split_kernel[(2, splits)](
        probs,
        pmax,
        psum,
        phist,
        probs.stride(0),
        vocab,
        splits,
        split_size_16,
        COMPUTE_HIST=True,
        BLOCK=sv._SPLIT_BLOCK,
        num_warps=8,
    )
    out = torch.empty_like(probs)
    sv._run_shared_stages(
        src_probs=probs,
        out_probs=out,
        top_ps_t=top_ps,
        top_p_s=1.0,
        has_top_p_t=True,
        min_ps_t=out,
        min_p_s=0.0,
        has_min_p_t=False,
        apply_top_p=True,
        apply_min_p=False,
        reduce_probs_stats=True,
        rows_per_request=1,
        splits=splits,
        split_size_16=split_size_16,
        scratch=scratch,
    )
    assert mode[0].item() == 2, (
        "Expected dense 1-ULP cluster (>MAX_CAND per fine bin) to route to Mode 2 fallback"
    )

    ref = _ref_renorm_probs(probs, top_p=top_ps)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)
    # Row 0: anchor, p2, and p1 kept; 1-ULP lower tier p0 excluded.
    assert (out[0, :2049] > 0.0).all()
    assert (out[0, 2049:] == 0.0).all()
    # Row 1: p_hi alone exceeds 0.5, so 1-ULP neighbor p_lo must be excluded.
    assert out[1, 0].item() == pytest.approx(1.0, abs=1e-6)
    assert out[1, 1].item() == 0.0


def test_parity_vs_flashinfer_top_p_renorm():
    fi_sampling = pytest.importorskip("flashinfer.sampling")
    torch.manual_seed(2026)
    vocab = 128256
    num_rows = 32
    logits = _make_mixed_logits(num_rows, vocab, torch.float32, seed=99)
    probs = torch.softmax(logits, dim=-1)
    top_ps = torch.linspace(0.1, 0.98, num_rows, device="cuda", dtype=torch.float32)

    got = top_p_min_p_renorm_probs(probs, top_ps)
    fi_out = fi_sampling.top_p_renorm_probs(probs, top_ps)
    torch.testing.assert_close(got, fi_out, atol=1e-4, rtol=1e-3)


def test_bitwise_determinism():
    """Repeated runs on high-entropy rows return bit-identical output (zero float atomics)."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    vocab = 128256
    num_rows = 64
    ranks = torch.arange(1, vocab + 1, device="cuda", dtype=torch.float32)
    zipf = -1.1 * torch.log(ranks)
    logits = torch.empty((num_rows, vocab), device="cuda", dtype=torch.float32)
    for r in range(num_rows):
        perm = torch.randperm(vocab, device="cuda", generator=gen)
        logits[r] = zipf[perm] + 0.6 * torch.randn(vocab, device="cuda", generator=gen)
    probs = torch.softmax(logits, dim=-1)

    ref_p = top_p_min_p_renorm_probs(probs, top_p=0.95, min_p=0.01)
    ref_l = softmax_top_p_min_p_renorm(logits, temperatures=0.9, top_p=0.95, min_p=0.01)
    for _ in range(15):
        assert torch.equal(
            top_p_min_p_renorm_probs(probs, top_p=0.95, min_p=0.01), ref_p
        )
        assert torch.equal(
            softmax_top_p_min_p_renorm(
                logits, temperatures=0.9, top_p=0.95, min_p=0.01
            ),
            ref_l,
        )


def test_zero_triton_jit_thrashing_across_dynamic_row_counts():
    """Arbitrary dynamic row counts (1..512) and rows_per_request add zero new Triton specializations."""
    vocab = 32000
    device = torch.cuda.current_device()
    kernels = (
        sv._softmax_stats_split_kernel,
        sv._softmax_write_chist_split_kernel,
        sv._probs_coarse_hist_split_kernel,
        sv._top_p_bracket1_kernel,
        sv._top_p_fine_chist_split_kernel,
        sv._top_p_bracket2_kernel,
        sv._top_p_collect_split_kernel,
        sv._top_p_exact_cut_kernel,
        sv._top_p_apply_renorm_split_kernel,
        sv._top_p_fallback_from_probs_kernel,
    )

    def _spec_snapshot():
        return tuple(
            (
                frozenset(k.device_caches[device][0])
                if device in k.device_caches
                else frozenset()
            )
            for k in kernels
        )

    # Warm up once at a single row count.
    w_logits = torch.randn((16, vocab), device="cuda", dtype=torch.float32)
    w_probs = torch.softmax(w_logits, dim=-1)
    w_t = torch.ones((16,), device="cuda", dtype=torch.float32)
    w_p = torch.full((16,), 0.95, device="cuda", dtype=torch.float32)
    w_m = torch.full((16,), 0.05, device="cuda", dtype=torch.float32)
    softmax_top_p_min_p_renorm(w_logits, w_t, w_p, w_m)
    top_p_min_p_renorm_probs(w_probs, w_p, w_m)
    baseline = _spec_snapshot()

    for num_rows, rpr in [
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
        (4, 4),
        (7, 1),
        (8, 1),
        (8, 8),
        (16, 4),
        (17, 1),
        (32, 1),
        (64, 8),
        (96, 1),
        (128, 1),
        (129, 1),
        (208, 8),
        (256, 1),
        (512, 1),
    ]:
        num_reqs = num_rows // rpr
        logits = torch.randn((num_rows, vocab), device="cuda", dtype=torch.float32)
        probs = torch.softmax(logits, dim=-1)
        temps = torch.ones((num_reqs,), device="cuda", dtype=torch.float32)
        top_ps = torch.full((num_reqs,), 0.95, device="cuda", dtype=torch.float32)
        min_ps = torch.full((num_reqs,), 0.05, device="cuda", dtype=torch.float32)
        softmax_top_p_min_p_renorm(logits, temps, top_ps, min_ps, rows_per_request=rpr)
        top_p_min_p_renorm_probs(probs, top_ps, min_ps, rows_per_request=rpr)
        assert _spec_snapshot() == baseline, (
            f"New Triton JIT specialization at {(num_rows, rpr)}"
        )


@pytest.mark.parametrize("vocab", [512, 32000])
def test_cuda_graph_capture_and_replay_parity(vocab):
    num_rows = 16
    logits_buf = _make_mixed_logits(num_rows, vocab, torch.bfloat16, seed=1)
    probs_buf = torch.softmax(logits_buf.float(), dim=-1)
    temps_buf = torch.full((num_rows,), 0.9, device="cuda", dtype=torch.float32)
    top_p_buf = torch.full((num_rows,), 0.95, device="cuda", dtype=torch.float32)
    min_p_buf = torch.full((num_rows,), 0.05, device="cuda", dtype=torch.float32)
    out_fused = torch.empty((num_rows, vocab), device="cuda", dtype=torch.float32)
    out_probs = torch.empty((num_rows, vocab), device="cuda", dtype=torch.float32)

    # Warmup outside capture to trigger Triton JIT.
    softmax_top_p_min_p_renorm(
        logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_fused
    )
    top_p_min_p_renorm_probs(probs_buf, top_p_buf, min_p_buf, out=out_probs)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        softmax_top_p_min_p_renorm(
            logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_fused
        )
        top_p_min_p_renorm_probs(probs_buf, top_p_buf, min_p_buf, out=out_probs)
    torch.cuda.current_stream().wait_stream(stream)

    for step, (tp_val, mp_val) in enumerate(
        [(0.95, 0.05), (0.5, 0.0), (1.0, 0.1), (1e-6, 0.0)]
    ):
        new_logits = _make_mixed_logits(num_rows, vocab, torch.bfloat16, seed=10 + step)
        if step == 2:
            new_logits[0, : vocab // 2] = float("-inf")
        logits_buf.copy_(new_logits)
        probs_buf.copy_(torch.softmax(new_logits.float() / 0.9, dim=-1))
        top_p_buf.fill_(tp_val)
        min_p_buf.fill_(mp_val)
        graph.replay()
        torch.cuda.synchronize()

        eager_fused = softmax_top_p_min_p_renorm(
            logits_buf, temps_buf, top_p_buf, min_p_buf
        )
        eager_probs = top_p_min_p_renorm_probs(probs_buf, top_p_buf, min_p_buf)
        assert torch.equal(out_fused, eager_fused)
        assert torch.equal(out_probs, eager_probs)


def test_memory_saver_cuda_graph_pause_resume_parity():
    from sglang.srt.environ import envs

    if not envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get():
        pytest.skip(
            "Run with SGLANG_MEMORY_SAVER_CUDA_GRAPH=1 under torch_memory_saver preload"
        )
    torch_memory_saver = pytest.importorskip("torch_memory_saver")
    saver = torch_memory_saver.torch_memory_saver

    vocab = 32000
    num_rows = 8
    logits_buf = _make_mixed_logits(num_rows, vocab, torch.float32, seed=5)
    temps_buf = torch.full((num_rows,), 0.9, device="cuda", dtype=torch.float32)
    top_p_buf = torch.full((num_rows,), 0.95, device="cuda", dtype=torch.float32)
    min_p_buf = torch.full((num_rows,), 0.05, device="cuda", dtype=torch.float32)
    out_buf = torch.empty_like(logits_buf)
    tok_buf = torch.empty((num_rows,), device="cuda", dtype=torch.int32)

    softmax_top_p_min_p_renorm(logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_buf)
    softmax_top_p_min_p_sample(logits_buf, temps_buf, top_p_buf, min_p_buf, out=tok_buf)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with saver.region():
        with torch.cuda.graph(graph):
            softmax_top_p_min_p_renorm(
                logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_buf
            )
            softmax_top_p_min_p_sample(
                logits_buf, temps_buf, top_p_buf, min_p_buf, out=tok_buf
            )

    saver.pause()
    saver.resume()
    new_logits = _make_mixed_logits(num_rows, vocab, torch.float32, seed=99)
    logits_buf.copy_(new_logits)
    graph.replay()
    torch.cuda.synchronize()
    expected = softmax_top_p_min_p_renorm(logits_buf, temps_buf, top_p_buf, min_p_buf)
    assert torch.equal(out_buf, expected)
    chosen_probs = expected.gather(1, tok_buf.long().unsqueeze(1)).squeeze(1)
    assert bool((chosen_probs > 0).all().item())


def test_runtime_dispatch_crossover_policy():
    from sglang.srt.environ import envs
    from sglang.srt.layers.sampling_renorm import should_use_split_vocab_top_p
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        small_v = torch.empty((64, 2048), device="cuda", dtype=torch.float32)
        rows_16 = torch.empty((16, 32000), device="cuda", dtype=torch.float32)
        rows_32 = torch.empty((32, 32000), device="cuda", dtype=torch.float32)
        rows_64 = torch.empty((64, 32000), device="cuda", dtype=torch.float32)
        rows_160 = torch.empty((160, 32000), device="cuda", dtype=torch.float32)
        rows_208 = torch.empty((208, 32000), device="cuda", dtype=torch.float32)

        with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(False):
            assert not should_use_split_vocab_top_p(rows_64, has_min_p=False)
            assert not should_use_split_vocab_top_p(rows_64, has_min_p=True)

        with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(True):
            assert not should_use_split_vocab_top_p(small_v, has_min_p=True)
            # Eager top_p-only crossover: [64, 160] deterministic, >= 64 non-det
            assert not should_use_split_vocab_top_p(
                rows_32, has_min_p=False, deterministic=True
            )
            assert should_use_split_vocab_top_p(
                rows_64, has_min_p=False, deterministic=True
            )
            assert should_use_split_vocab_top_p(
                rows_160, has_min_p=False, deterministic=True
            )
            assert not should_use_split_vocab_top_p(
                rows_208, has_min_p=False, deterministic=True
            )
            assert should_use_split_vocab_top_p(
                rows_208, has_min_p=False, deterministic=False
            )
            # Eager min_p crossover: >= 32
            assert not should_use_split_vocab_top_p(rows_16, has_min_p=True)
            assert should_use_split_vocab_top_p(rows_32, has_min_p=True)
            assert should_use_split_vocab_top_p(rows_208, has_min_p=True)
    finally:
        reset_context()


def test_sampling_renorm_env_parity_and_graph_capture():
    from sglang.srt.environ import envs
    from sglang.srt.layers import sampling_renorm as sr
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        vocab = 32000
        logits = _make_mixed_logits(64, vocab, torch.float32, seed=21)
        probs = torch.softmax(logits, dim=-1)
        temps = torch.full((16, 1), 0.9, device="cuda", dtype=torch.float32)
        top_ps_req = torch.linspace(0.7, 0.95, 16, device="cuda", dtype=torch.float32)
        min_ps_req = torch.full((16,), 0.05, device="cuda", dtype=torch.float32)
        top_ps_row = top_ps_req.repeat_interleave(4)

        with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(False):
            ref_top_p = sr.top_p_renorm_prob(probs, top_ps_row, deterministic=True)
            ref_both = sr.top_p_min_p_renorm_prob(
                probs, top_ps_req, min_ps_req, deterministic=True, rows_per_request=4
            )
            ref_fused = sr.softmax_top_p_min_p_renorm(
                logits,
                temps,
                top_ps_req,
                min_ps_req,
                deterministic=True,
                rows_per_request=4,
            )

        with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(True):
            got_top_p = sr.top_p_renorm_prob(probs, top_ps_row, deterministic=True)
            got_both = sr.top_p_min_p_renorm_prob(
                probs, top_ps_req, min_ps_req, deterministic=True, rows_per_request=4
            )
            got_fused = sr.softmax_top_p_min_p_renorm(
                logits,
                temps,
                top_ps_req,
                min_ps_req,
                deterministic=True,
                rows_per_request=4,
            )
            torch.testing.assert_close(got_top_p, ref_top_p, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(got_both, ref_both, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(got_fused, ref_fused, rtol=1e-4, atol=1e-5)

            # Small-row eager warmup followed by CUDA Graph capture must succeed
            # without JIT compilation inside capture and match eager parity.
            sm_logits = _make_mixed_logits(8, vocab, torch.float32, seed=22)
            sm_temps = torch.full((2, 1), 0.9, device="cuda", dtype=torch.float32)
            sm_top_p = torch.full((2,), 0.95, device="cuda", dtype=torch.float32)
            sm_min_p = torch.full((2,), 0.05, device="cuda", dtype=torch.float32)
            sm_out = torch.empty_like(sm_logits)
            sr.softmax_top_p_min_p_renorm(
                sm_logits,
                sm_temps,
                sm_top_p,
                sm_min_p,
                out=sm_out,
                rows_per_request=4,
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                sr.softmax_top_p_min_p_renorm(
                    sm_logits,
                    sm_temps,
                    sm_top_p,
                    sm_min_p,
                    out=sm_out,
                    rows_per_request=4,
                )
            graph.replay()
            torch.cuda.synchronize()
            expected_sm = softmax_top_p_min_p_renorm(
                sm_logits, sm_temps, sm_top_p, sm_min_p, rows_per_request=4
            )
            torch.testing.assert_close(sm_out, expected_sm, rtol=1e-4, atol=1e-5)
    finally:
        reset_context()


def test_sampler_min_p_and_return_logprob_safety():
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.environ import envs
    from sglang.srt.layers import sampler as sampler_module
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.layers.logprob_processor import OutputLogprobProcessor
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path="dummy", sampling_backend="flashinfer"), role="test")
    try:
        sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(sampler)
        sampler.enable_deterministic = False
        sampler.use_ascend_backend = False
        sampler.rl_on_policy_target = None
        sampler.use_log_softmax_logprob = False
        sampler.sampling_mask_max_tokens = 4096
        sampler.tp_sync_group = None
        sampler.cp_sync_group = None
        sampler.output_logprob_processor = OutputLogprobProcessor()

        bs, vocab = 32, 32000
        base_logits = _make_mixed_logits(bs, vocab, torch.float32, seed=31)
        temps = torch.full((bs, 1), 0.9, device="cuda", dtype=torch.float32)
        top_ps = torch.full((bs,), 0.9, device="cuda", dtype=torch.float32)
        min_ps = torch.full((bs,), 0.05, device="cuda", dtype=torch.float32)
        top_ks = torch.full((bs,), vocab, device="cuda", dtype=torch.int32)
        positions = torch.zeros((bs,), device="cuda", dtype=torch.int64)

        def _make_info(*, mask_rows=None):
            return SimpleNamespace(
                temperatures=temps,
                top_ps=top_ps,
                min_ps=min_ps,
                top_ks=top_ks,
                sampling_seeds=None,
                grammars=None,
                sampling_mask_batch_indices=mask_rows,
                sampling_support_logprobs_capture_indices=None,
                facts=SamplingFacts(
                    all_greedy=False,
                    need_top_k=False,
                    need_top_p=True,
                    need_min_p=True,
                    max_top_k=vocab,
                ),
            )

        # 1. return_logprob=False, return_sampling_mask=False: fused Gumbel-max
        #    sample path executes with zero [B, V] renorm materialization.
        called = {"sample": 0, "renorm": 0}
        orig_sample = sampler_module.softmax_top_p_min_p_sample
        orig_renorm = sampler_module.softmax_top_p_min_p_renorm

        def _spy_sample(*args, **kwargs):
            called["sample"] += 1
            return orig_sample(*args, **kwargs)

        def _spy_renorm(*args, **kwargs):
            called["renorm"] += 1
            return orig_renorm(*args, **kwargs)

        expected_probs = softmax_top_p_min_p_renorm(base_logits, temps, top_ps, min_ps)

        with (
            envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(True),
            patch.object(
                sampler_module, "softmax_top_p_min_p_sample", side_effect=_spy_sample
            ),
            patch.object(
                sampler_module, "softmax_top_p_min_p_renorm", side_effect=_spy_renorm
            ),
        ):
            logits_out = LogitsProcessorOutput(next_token_logits=base_logits.clone())
            tokens = sampler(
                logits_out,
                _make_info(mask_rows=None),
                return_logprob=False,
                top_logprobs_nums=[0] * bs,
                token_ids_logprobs=[None] * bs,
                positions=positions,
            )
            assert called["sample"] == 1
            assert called["renorm"] == 0
            chosen_probs = expected_probs.gather(1, tokens.long().unsqueeze(1)).squeeze(
                1
            )
            assert bool((chosen_probs > 0).all().item())

            # With return_sampling_mask=True, renorm path is used to capture weights.
            logits_out_mask = LogitsProcessorOutput(
                next_token_logits=base_logits.clone()
            )
            tokens_mask = sampler(
                logits_out_mask,
                _make_info(mask_rows=torch.arange(4, device="cuda")),
                return_logprob=False,
                top_logprobs_nums=[0] * bs,
                token_ids_logprobs=[None] * bs,
                positions=positions,
            )
            assert called["renorm"] == 1
            chosen_mask_probs = expected_probs.gather(
                1, tokens_mask.long().unsqueeze(1)
            ).squeeze(1)
            assert bool((chosen_mask_probs > 0).all().item())
            assert logits_out_mask.sampling_mask_output is not None

        # 2. return_logprob=True: unfiltered logprobs must NOT be overwritten.
        ref_logprobs = torch.log_softmax(base_logits / temps, dim=-1)
        results = {}
        for enabled in (False, True):
            with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(enabled):
                logits_out = LogitsProcessorOutput(
                    next_token_logits=base_logits.clone()
                )
                tokens = sampler(
                    logits_out,
                    _make_info(),
                    return_logprob=True,
                    top_logprobs_nums=[5] * bs,
                    token_ids_logprobs=[None] * bs,
                    positions=positions,
                )
                results[enabled] = (tokens, logits_out)
                chosen_ref = ref_logprobs.gather(1, tokens.long().unsqueeze(1)).squeeze(
                    1
                )
                got_lp = logits_out.next_token_logprobs.to(
                    device="cuda", dtype=torch.float32
                )
                torch.testing.assert_close(got_lp, chosen_ref, rtol=1e-4, atol=1e-4)
        # Top-5 unfiltered logprobs must match identically between env=0 and env=1.
        for row in range(bs):
            torch.testing.assert_close(
                results[True][1].next_token_top_logprobs_val[row].float(),
                results[False][1].next_token_top_logprobs_val[row].float(),
                rtol=1e-4,
                atol=1e-4,
            )
    finally:
        reset_context()


@pytest.mark.parametrize(
    "need_top_p,need_top_k,need_min_p",
    [
        (True, False, False),
        (True, False, True),
        (True, True, True),
        (False, False, True),
    ],
)
def test_eagle_and_dflash_verify_env_parity(need_top_p, need_top_k, need_min_p):
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.environ import envs
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_parallel, publish, reset_context
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative import eagle_utils
    from sglang.srt.speculative.dflash_utils import (
        build_speculative_verify_target_probs,
    )

    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        bs, draft_num, vocab = 16, 4, 32000
        logits = _make_mixed_logits(bs * draft_num, vocab, torch.float32, seed=41)
        temps = torch.full((bs, 1), 0.9, device="cuda", dtype=torch.float32)
        top_ps = torch.full(
            (bs,), 0.9 if need_top_p else 1.0, device="cuda", dtype=torch.float32
        )
        top_ks = torch.full(
            (bs,), 64 if need_top_k else vocab, device="cuda", dtype=torch.int32
        )
        min_ps = torch.full(
            (bs,), 0.05 if need_min_p else 0.0, device="cuda", dtype=torch.float32
        )
        sampling_info = SimpleNamespace(
            temperatures=temps,
            top_ps=top_ps,
            top_ks=top_ks,
            min_ps=min_ps,
            sampling_seeds=None,
            facts=SamplingFacts(
                all_greedy=False,
                need_top_k=need_top_k,
                need_top_p=need_top_p,
                need_min_p=need_min_p,
                max_top_k=64 if need_top_k else vocab,
            ),
        )

        # 1. DFLASH dense fallback parity
        with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(False):
            dflash_ref = build_speculative_verify_target_probs(
                next_token_logits=logits,
                sampling_info=sampling_info,
                draft_token_num=draft_num,
                bs=bs,
                use_sparse_topk=False,
            )
        with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(True):
            dflash_got = build_speculative_verify_target_probs(
                next_token_logits=logits,
                sampling_info=sampling_info,
                draft_token_num=draft_num,
                bs=bs,
                use_sparse_topk=False,
            )
        torch.testing.assert_close(dflash_got, dflash_ref, rtol=1e-3, atol=1e-4)

        # 2. EAGLE dense verify target_probs parity
        captured = {}

        def _capture_sampling_fn(**kwargs):
            captured["target_probs"] = kwargs["target_probs"].clone()

        verify_input = SimpleNamespace(
            draft_token=torch.zeros(bs * draft_num, device="cuda", dtype=torch.int32),
            draft_token_num=draft_num,
            max_tree_depth=draft_num,
            retrieve_index=torch.zeros(
                (bs, draft_num), device="cuda", dtype=torch.int32
            ),
            retrieve_next_token=torch.full(
                (bs, draft_num), -1, device="cuda", dtype=torch.int32
            ),
            retrieve_next_sibling=torch.full(
                (bs, draft_num), -1, device="cuda", dtype=torch.int32
            ),
            tree_topk=1,
            draft_probs=None,
        )
        batch = SimpleNamespace(
            device=logits.device,
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.ones(bs, device="cuda", dtype=torch.int32),
            return_logprob=False,
        )

        eagle_probs = {}
        with get_parallel().override(tp_group=SimpleNamespace(world_size=1)):
            for enabled in (False, True):
                captured.clear()
                with (
                    envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(enabled),
                    patch.object(
                        eagle_utils,
                        "tree_speculative_sampling_target_only",
                        side_effect=_capture_sampling_fn,
                    ),
                ):
                    eagle_utils.eagle_sample(
                        verify_input,
                        batch,
                        LogitsProcessorOutput(next_token_logits=logits),
                        logits,
                        sampling_info,
                        watermark=False,
                    )
                eagle_probs[enabled] = captured["target_probs"]
        torch.testing.assert_close(
            eagle_probs[True], eagle_probs[False], rtol=1e-3, atol=1e-4
        )
    finally:
        reset_context()


@pytest.mark.parametrize("vocab", [256, 32000])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["top_p_only", "min_p_only", "both", "none"])
def test_gumbel_sample_support_and_edge_cases(vocab, dtype, mode):
    """Fused Gumbel-max sampling draws exclusively from exact support and handles edge cases."""
    num_rows = 8
    logits = _make_mixed_logits(num_rows, vocab, dtype, seed=77)
    # Row 4: single surviving token via greedy top_p = 0.0 / peaked logit
    logits[4].fill_(-10.0)
    logits[4, 17] = 15.0
    # Row 5: all -inf row (must deterministically emit token 0, never NaN/OOB)
    logits[5].fill_(float("-inf"))
    # Row 6: +inf entry
    logits[6].fill_(0.0)
    logits[6, 9] = float("inf")
    # Row 7: NaN mixed with finite logits
    logits[7, 0] = float("nan")
    logits[7, 1:] = -10.0
    logits[7, 23] = 10.0

    temps = torch.full((num_rows, 1), 0.9, device="cuda", dtype=torch.float32)
    top_p = (
        torch.tensor(
            [0.9, 0.95, 0.5, 0.85, 0.0, 0.9, 0.9, 0.9],
            device="cuda",
            dtype=torch.float32,
        )
        if mode in ("top_p_only", "both")
        else None
    )
    min_p = (
        torch.tensor(
            [0.05, 0.0, 0.1, 0.02, 0.0, 0.05, 0.0, 0.05],
            device="cuda",
            dtype=torch.float32,
        )
        if mode in ("min_p_only", "both")
        else None
    )

    ref_probs = _ref_softmax_renorm(logits, temps, top_p, min_p)
    gen = torch.Generator(device="cuda").manual_seed(1234)
    toks_logits = softmax_top_p_min_p_sample(logits, temps, top_p, min_p, generator=gen)
    assert toks_logits.shape == (num_rows,)
    assert toks_logits.dtype == torch.int32
    assert bool(((toks_logits >= 0) & (toks_logits < vocab)).all().item())

    # All non-empty rows must land strictly in the positive reference support.
    for r in range(num_rows):
        if r == 5:
            assert toks_logits[r].item() == 0
        elif r == 4:
            assert toks_logits[r].item() == 17
        elif r == 6:
            assert toks_logits[r].item() == 9
        elif r == 7:
            assert toks_logits[r].item() == 23
        else:
            assert ref_probs[r, toks_logits[r].item()].item() > 0.0

    # Also test top_p_min_p_sample_from_probs with int64 pre-allocated out tensor.
    probs = _ref_softmax_renorm(logits, temps).to(dtype)
    ref_p = _ref_renorm_probs(probs, top_p, min_p)
    out_i64 = torch.empty((num_rows,), device="cuda", dtype=torch.int64)
    toks_probs = top_p_min_p_sample_from_probs(
        probs, top_p, min_p, out=out_i64, generator=gen
    )
    assert toks_probs is out_i64
    for r in range(num_rows):
        if r == 5:
            assert toks_probs[r].item() == 0
        else:
            assert ref_p[r, toks_probs[r].item()].item() > 0.0

    # Empty shapes
    empty_r = torch.empty((0, vocab), device="cuda", dtype=dtype)
    assert softmax_top_p_min_p_sample(empty_r, top_p=0.9).shape == (0,)
    assert top_p_min_p_sample_from_probs(empty_r, top_p=0.9).shape == (0,)
    empty_v = torch.empty((3, 0), device="cuda", dtype=dtype)
    assert torch.equal(
        softmax_top_p_min_p_sample(empty_v, top_p=0.9),
        torch.zeros((3,), device="cuda", dtype=torch.int32),
    )


@pytest.mark.parametrize("vocab", [256, 32000])
def test_gumbel_sample_statistical_distribution_parity(vocab):
    """Monte Carlo empirical frequencies match exact reference top_p + min_p probabilities."""
    # Construct a row with 8 non-trivial probabilities spanning [0.02, 0.35] plus
    # tail tokens that get filtered out by top_p=0.90 / min_p=0.08.
    logits_1 = torch.full((1, vocab), -12.0, device="cuda", dtype=torch.float32)
    active_ids = torch.tensor(
        [3, 17, 42, 105, 199, vocab - 50, vocab - 11, vocab - 1], device="cuda"
    )
    logits_1[0, active_ids] = torch.tensor(
        [3.1, 2.7, 2.3, 1.9, 1.5, 1.0, 0.3, -0.5], device="cuda"
    )
    ref_p = _ref_softmax_renorm(logits_1, temperatures=0.9, top_p=0.90, min_p=0.08)[0]
    probs_1 = _ref_softmax_renorm(logits_1, temperatures=0.9)

    num_draws = 16384
    batch = 512
    iters = num_draws // batch
    logits_b = logits_1.expand(batch, vocab).contiguous()
    probs_b = probs_1.expand(batch, vocab).contiguous()

    for label, fn in (
        (
            "softmax_sample",
            lambda g: softmax_top_p_min_p_sample(
                logits_b, temperatures=0.9, top_p=0.90, min_p=0.08, generator=g
            ),
        ),
        (
            "probs_sample",
            lambda g: top_p_min_p_sample_from_probs(
                probs_b, top_p=0.90, min_p=0.08, generator=g
            ),
        ),
    ):
        gen = torch.Generator(device="cuda").manual_seed(2026)
        counts = torch.zeros((vocab,), device="cuda", dtype=torch.int64)
        for _ in range(iters):
            toks = fn(gen).long()
            counts.scatter_add_(0, toks, torch.ones_like(toks))
        emp = counts.float() / float(num_draws)
        # Zero mass outside exact reference support.
        assert bool((counts[ref_p == 0.0] == 0).all().item()), (
            f"{label}: drew out-of-support token"
        )
        # Total variation distance over 16k draws should be well below 0.02.
        tvd = 0.5 * (emp - ref_p).abs().sum().item()
        assert tvd < 0.02, f"{label} vocab={vocab}: TVD={tvd:.4f} >= 0.02"
        # Per-token z-score check on surviving tokens.
        support = ref_p > 0.0
        std = torch.sqrt(ref_p[support] * (1.0 - ref_p[support]) / float(num_draws))
        max_z = (
            ((emp[support] - ref_p[support]).abs() / std.clamp_min(1e-6)).max().item()
        )
        assert max_z < 4.5, f"{label} vocab={vocab}: max_z={max_z:.2f} >= 4.5"


def test_gumbel_sample_tp_determinism_and_cuda_graph_replay_diversity():
    """Identical RNG state yields bit-identical tokens; CUDA Graph replays advance RNG."""
    vocab = 32000
    num_rows = 16
    # High-entropy flat logits so every replay has near-100% chance of fresh tokens.
    logits_buf = torch.zeros((num_rows, vocab), device="cuda", dtype=torch.float32)
    temps_buf = torch.ones((num_rows, 1), device="cuda", dtype=torch.float32)
    top_p_buf = torch.full((num_rows,), 0.95, device="cuda", dtype=torch.float32)
    min_p_buf = torch.full((num_rows,), 0.0, device="cuda", dtype=torch.float32)

    # 1. Eager TP-rank determinism: identical generator seeds -> bit-identical tokens.
    g1 = torch.Generator(device="cuda").manual_seed(987654)
    g2 = torch.Generator(device="cuda").manual_seed(987654)
    for _ in range(5):
        t1 = softmax_top_p_min_p_sample(
            logits_buf, temps_buf, top_p_buf, min_p_buf, generator=g1
        )
        t2 = softmax_top_p_min_p_sample(
            logits_buf, temps_buf, top_p_buf, min_p_buf, generator=g2
        )
        assert torch.equal(t1, t2)

    # 2. CUDA Graph replay diversity + cross-rank determinism on default CUDA RNG.
    out_a = torch.empty((num_rows,), device="cuda", dtype=torch.int32)
    out_b = torch.empty((num_rows,), device="cuda", dtype=torch.int32)
    softmax_top_p_min_p_sample(logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_a)
    torch.cuda.synchronize()

    def _capture_and_replay(out_tensor, seed):
        torch.cuda.manual_seed(seed)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            softmax_top_p_min_p_sample(
                logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_tensor
            )
        torch.cuda.current_stream().wait_stream(stream)
        draws = []
        for _ in range(4):
            graph.replay()
            torch.cuda.synchronize()
            draws.append(out_tensor.clone())
        return draws

    draws_a = _capture_and_replay(out_a, seed=424242)
    draws_b = _capture_and_replay(out_b, seed=424242)
    # Two identically-seeded ranks produce bit-identical draws on every replay.
    for da, db in zip(draws_a, draws_b):
        assert torch.equal(da, db)
    # Consecutive replays of the SAME graph must NOT be frozen to one static seed.
    assert not torch.equal(draws_a[0], draws_a[1])
    assert not torch.equal(draws_a[1], draws_a[2])


def test_gumbel_sample_mode2_adversarial_fallback():
    """Adversarial >MAX_CAND fine-bin cluster hits Mode-2 fallback and samples in exact support."""
    vocab = 32000
    base_val = torch.tensor(1.0 / 4096.0, dtype=torch.float32, device="cuda")
    base_bits = base_val.view(torch.int32).item()
    p0 = torch.tensor(base_bits, dtype=torch.int32, device="cuda").view(torch.float32)
    p1 = torch.tensor(base_bits + 1, dtype=torch.int32, device="cuda").view(
        torch.float32
    )
    p2 = torch.tensor(base_bits + 2, dtype=torch.int32, device="cuda").view(
        torch.float32
    )
    p_anchor = torch.tensor(base_bits + 16384, dtype=torch.int32, device="cuda").view(
        torch.float32
    )
    probs = torch.zeros((2, vocab), dtype=torch.float32, device="cuda")
    probs[0, 0] = p_anchor
    probs[0, 1:1025] = p2
    probs[0, 1025:2049] = p1
    probs[0, 2049:3073] = p0
    probs[0, 3073:] = (1.0 - probs[0, :3073].sum()) / (vocab - 3073)
    probs[1, 0] = 0.6
    probs[1, 1] = 0.4
    top_ps = torch.tensor([0.35, 0.5], device="cuda", dtype=torch.float32)
    gen = torch.Generator(device="cuda").manual_seed(55)
    for _ in range(16):
        toks = top_p_min_p_sample_from_probs(probs, top_p=top_ps, generator=gen)
        assert 0 <= toks[0].item() < 2049
        assert toks[1].item() == 0


def test_warmup_eliminates_serving_time_jit_compilations():
    """After warmup_split_vocab_top_p, dynamic shapes/vocabs/Mode-2/graph add 0 JIT compiles."""
    device = torch.cuda.current_device()
    warmup_split_vocab_top_p(
        device, vocab_size=248320, dtypes=(torch.float32, torch.bfloat16)
    )
    torch.cuda.synchronize()

    all_kernels = (
        sv._softmax_stats_split_kernel,
        sv._softmax_write_chist_split_kernel,
        sv._probs_coarse_hist_split_kernel,
        sv._top_p_bracket1_kernel,
        sv._top_p_fine_chist_split_kernel,
        sv._top_p_bracket2_kernel,
        sv._top_p_collect_split_kernel,
        sv._top_p_exact_cut_kernel,
        sv._top_p_apply_renorm_split_kernel,
        sv._top_p_fallback_from_probs_kernel,
        sv._top_p_gumbel_sample_split_kernel,
        sv._gumbel_reduce_splits_kernel,
        sv._top_p_fallback_sample_kernel,
    )

    def _snapshot():
        return tuple(
            (
                frozenset(k.device_caches[device][0])
                if device in k.device_caches
                else frozenset()
            )
            for k in all_kernels
        )

    baseline = _snapshot()

    # Measure first serving-time call at bs=64, vocab=248320 (must have zero >1s compile stall).
    big_logits = _make_mixed_logits(64, 248320, torch.float32, seed=88)
    big_probs = torch.softmax(big_logits, dim=-1)
    # Force an adversarial Mode-2 row on row 1.
    big_probs[1, 0] = 3.0
    big_t = torch.ones((64, 1), device="cuda", dtype=torch.float32)
    big_tp = torch.full((64,), 0.90, device="cuda", dtype=torch.float32)
    big_mp = torch.full((64,), 0.05, device="cuda", dtype=torch.float32)

    t0 = time.perf_counter()
    softmax_top_p_min_p_renorm(big_logits, big_t, big_tp, big_mp)
    softmax_top_p_min_p_sample(big_logits, big_t, big_tp, big_mp)
    top_p_min_p_renorm_probs(big_probs, big_tp, big_mp)
    top_p_min_p_sample_from_probs(big_probs, big_tp, big_mp)
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 0.5, f"Serving-time call took {elapsed_s:.2f}s (JIT stall?)"
    assert _snapshot() == baseline

    # Sweep dynamic row counts, vocabs, dtypes, and CUDA Graph capture.
    for vocab in (32000, 128256, 154880, 248320):
        for dt in (torch.float32, torch.bfloat16):
            for num_rows in (1, 8, 32, 64, 128, 512):
                x = torch.randn((num_rows, vocab), device="cuda", dtype=dt)
                p = torch.softmax(x.float(), dim=-1).to(dt)
                t = torch.ones((num_rows, 1), device="cuda", dtype=torch.float32)
                tp = torch.full((num_rows,), 0.95, device="cuda", dtype=torch.float32)
                mp = torch.full((num_rows,), 0.05, device="cuda", dtype=torch.float32)
                softmax_top_p_min_p_renorm(x, t, tp, None)
                softmax_top_p_min_p_renorm(x, t, tp, mp)
                softmax_top_p_min_p_sample(x, t, tp, mp)
                softmax_top_p_min_p_sample(x, t, None, mp)
                top_p_min_p_renorm_probs(p, tp, None)
                top_p_min_p_sample_from_probs(p, tp, mp)
                assert _snapshot() == baseline, (
                    f"New JIT specialization at vocab={vocab}, dt={dt}, rows={num_rows}"
                )

    # CUDA Graph capture must also trigger 0 new compilations.
    g_x = _make_mixed_logits(16, 128256, torch.bfloat16, seed=91)
    g_t = torch.ones((16, 1), device="cuda", dtype=torch.float32)
    g_tp = torch.full((16,), 0.90, device="cuda", dtype=torch.float32)
    g_mp = torch.full((16,), 0.05, device="cuda", dtype=torch.float32)
    g_out = torch.empty((16,), device="cuda", dtype=torch.int32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        softmax_top_p_min_p_sample(g_x, g_t, g_tp, g_mp, out=g_out)
    graph.replay()
    torch.cuda.synchronize()
    assert _snapshot() == baseline


@pytest.mark.parametrize(
    "need_top_p,need_min_p",
    [(True, False), (True, True), (False, True)],
)
def test_dspark_accept_sampling_env_parity(need_top_p, need_min_p):
    """DSPARK truncated verify routes through build_speculative_verify_target_probs -> split_vocab."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.kernels.ops.speculative.dspark import dspark_accept
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative import dflash_utils

    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        bs, verify_w, vocab = 16, 4, 32000
        gamma = verify_w - 1
        target_logits = _make_mixed_logits(
            bs * verify_w, vocab, torch.bfloat16, seed=61
        )
        draft_probs = torch.softmax(
            _make_mixed_logits(bs * gamma, vocab, torch.float32, seed=62), dim=-1
        ).view(bs, gamma, vocab)
        candidates = torch.randint(0, vocab, (bs, verify_w), device="cuda")
        temps = torch.full((bs, 1), 0.9, device="cuda", dtype=torch.float32)
        top_ps = torch.full(
            (bs,), 0.9 if need_top_p else 1.0, device="cuda", dtype=torch.float32
        )
        top_ks = torch.full((bs,), vocab, device="cuda", dtype=torch.int32)
        min_ps = torch.full(
            (bs,), 0.05 if need_min_p else 0.0, device="cuda", dtype=torch.float32
        )
        sampling_info = SimpleNamespace(
            temperatures=temps,
            top_ps=top_ps,
            top_ks=top_ks,
            min_ps=min_ps,
            sampling_seeds=None,
            facts=SamplingFacts(
                all_greedy=False,
                need_top_k=False,
                need_top_p=need_top_p,
                need_min_p=need_min_p,
                max_top_k=vocab,
            ),
        )
        draft_input = SimpleNamespace(max_top_k=vocab, uniform_top_k_value=vocab)

        captured_probs = {}
        called_split = {"count": 0}
        orig_split = dflash_utils.softmax_top_p_min_p_renorm
        orig_chain = dspark_accept.chain_speculative_sampling_triton

        def _spy_split(*args, **kwargs):
            called_split["count"] += 1
            return orig_split(*args, **kwargs)

        def _spy_chain(**kwargs):
            captured_probs["target_probs"] = kwargs["target_probs"].clone()
            return orig_chain(**kwargs)

        outputs = {}
        for enabled in (False, True):
            torch.cuda.manual_seed(2026)
            captured_probs.clear()
            with (
                envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(enabled),
                patch.object(
                    dflash_utils, "softmax_top_p_min_p_renorm", side_effect=_spy_split
                ),
                patch.object(
                    dspark_accept,
                    "chain_speculative_sampling_triton",
                    side_effect=_spy_chain,
                ),
            ):
                cl, bonus, trim = dspark_accept.AcceptSampling.execute(
                    candidates=candidates,
                    target_logits=target_logits,
                    draft_probs=draft_probs,
                    sampling_info=sampling_info,
                    draft_input=draft_input,
                    gamma=gamma,
                    verify_num_draft_tokens=verify_w,
                )
            outputs[enabled] = (captured_probs["target_probs"], cl, bonus, trim)

        assert called_split["count"] == 1
        torch.testing.assert_close(
            outputs[True][0], outputs[False][0], rtol=1e-3, atol=1e-4
        )
        assert outputs[True][1].shape == (bs,)
        assert outputs[True][2].shape == (bs,)
    finally:
        reset_context()


@pytest.mark.parametrize("vocab", [4, 4096])
def test_regression_exclusive_prefix_fp32_rounding(vocab):
    """Exact fp64 exclusive prefix avoids admitting token 1 when p[0]+p[1] rounds to 0.5."""
    p0 = 0.25 + 2.0**-25
    p1 = 0.25
    p2 = 0.25 - 2.0**-26
    probs = torch.zeros((1, vocab), device="cuda", dtype=torch.float32)
    probs[0, 0] = p0
    probs[0, 1] = p1
    probs[0, 2] = p2
    probs[0, 3] = p2
    top_p = torch.tensor([probs[0, 0].item()], device="cuda", dtype=torch.float32)

    got = top_p_min_p_renorm_probs(probs, top_p=top_p)
    ref = _ref_renorm_probs(probs, top_p=top_p)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
    assert got[0, 0].item() == pytest.approx(1.0, abs=1e-6)
    assert got[0, 1].item() == 0.0

    # Fused Gumbel-max sample must also draw token 0 deterministically (only token 0 survives).
    gen = torch.Generator(device="cuda").manual_seed(7)
    for _ in range(16):
        tok = top_p_min_p_sample_from_probs(probs, top_p=top_p, generator=gen)
        assert tok[0].item() == 0


def test_regression_mode2_fallback_fp32_rounding():
    """Mode-2 fallback accumulates pivot masses in fp64 so 512 tied tokens are preserved."""
    vocab = 4096
    x = 2.0**-10
    u = 2.0**-34
    probs = torch.zeros((1, vocab), device="cuda", dtype=torch.float32)
    probs[0, :511] = x
    probs[0, 511] = x - u
    probs[0, 512:1024] = x - 2.0 * u
    probs[0, 1024] = 1025.0 * u
    top_p = torch.tensor([0.5], device="cuda", dtype=torch.float32)

    got = top_p_min_p_renorm_probs(probs, top_p=top_p)
    ref = _ref_renorm_probs(probs, top_p=top_p)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-5)
    assert bool((got[0, :1024] > 0.0).all().item())
    assert bool((got[0, 1024:] == 0.0).all().item())

    gen = torch.Generator(device="cuda").manual_seed(13)
    for _ in range(16):
        tok = top_p_min_p_sample_from_probs(probs, top_p=top_p, generator=gen)
        assert 0 <= tok[0].item() < 1024


def test_regression_all_neg_inf_row_return_sampling_mask_no_multinomial_crash():
    """All -inf row with return_sampling_mask=True and Gumbel off must not crash multinomial."""
    from types import SimpleNamespace

    from sglang.srt.environ import envs
    from sglang.srt.layers.logits_processor import (
        LogitsProcessorOutput,
        SamplingMaskStatus,
    )
    from sglang.srt.layers.logprob_processor import OutputLogprobProcessor
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path="dummy", sampling_backend="flashinfer"), role="test")
    try:
        sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(sampler)
        sampler.enable_deterministic = False
        sampler.use_ascend_backend = False
        sampler.rl_on_policy_target = None
        sampler.use_log_softmax_logprob = False
        sampler.sampling_mask_max_tokens = 4096
        sampler.tp_sync_group = None
        sampler.cp_sync_group = None
        sampler.output_logprob_processor = OutputLogprobProcessor()

        bs, vocab = 32, 4096
        logits = _make_mixed_logits(bs, vocab, torch.float32, seed=101)
        logits[3].fill_(float("-inf"))
        temps = torch.ones((bs, 1), device="cuda", dtype=torch.float32)
        top_ps = torch.ones((bs,), device="cuda", dtype=torch.float32)
        min_ps = torch.full((bs,), 0.1, device="cuda", dtype=torch.float32)
        top_ks = torch.full((bs,), vocab, device="cuda", dtype=torch.int32)
        positions = torch.zeros((bs,), device="cuda", dtype=torch.int64)
        mask_rows = torch.arange(bs, device="cuda", dtype=torch.int64)
        info = SimpleNamespace(
            temperatures=temps,
            top_ps=top_ps,
            min_ps=min_ps,
            top_ks=top_ks,
            sampling_seeds=None,
            grammars=None,
            sampling_mask_batch_indices=mask_rows,
            sampling_support_logprobs_capture_indices=None,
            facts=SamplingFacts(
                all_greedy=False,
                need_top_k=False,
                need_top_p=False,
                need_min_p=True,
                max_top_k=vocab,
            ),
        )

        with (
            envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(True),
            envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.override(False),
        ):
            logits_out = LogitsProcessorOutput(next_token_logits=logits.clone())
            tokens = sampler(
                logits_out,
                info,
                return_logprob=False,
                top_logprobs_nums=[0] * bs,
                token_ids_logprobs=[None] * bs,
                positions=positions,
            )
        assert tokens[3].item() == 0
        assert logits_out.sampling_mask_output is not None
        assert logits_out.sampling_mask_output.statuses[3].item() == int(
            SamplingMaskStatus.INVALID
        )
        assert logits_out.sampling_mask_output.statuses[0].item() == int(
            SamplingMaskStatus.OK
        )
    finally:
        reset_context()


@pytest.mark.parametrize("vocab", [2, 4096])
def test_regression_pos_inf_raw_prob_sanitized_no_nan(vocab):
    """Raw +inf probability entries are sanitized to 0 instead of producing inf * 0 -> NaN."""
    probs = torch.zeros((1, vocab), device="cuda", dtype=torch.float32)
    probs[0, 0] = float("inf")
    probs[0, 1] = 1.0

    for top_p in (None, 0.9):
        got = top_p_min_p_renorm_probs(probs, top_p=top_p, min_p=0.5)
        ref = _ref_renorm_probs(probs, top_p=top_p, min_p=0.5)
        assert not torch.isnan(got).any()
        assert not torch.isinf(got).any()
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
        assert got[0, 0].item() == 0.0
        assert got[0, 1].item() == pytest.approx(1.0, abs=1e-6)

        gen = torch.Generator(device="cuda").manual_seed(19)
        for _ in range(16):
            tok = top_p_min_p_sample_from_probs(
                probs, top_p=top_p, min_p=0.5, generator=gen
            )
            assert tok[0].item() == 1


def test_regression_singleton_tensor_filter_with_rows_per_request_fallback():
    """Singleton top_p/min_p tensors broadcast to num_rows on the eager fallback path."""
    from sglang.srt.environ import envs
    from sglang.srt.layers import sampling_renorm as sr
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        probs = torch.softmax(
            _make_mixed_logits(4, 4096, torch.float32, seed=55), dim=-1
        )
        singleton_min_p = torch.tensor([0.1], device="cuda", dtype=torch.float32)
        singleton_top_p = torch.tensor([0.9], device="cuda", dtype=torch.float32)

        ref_min_p = _ref_renorm_probs(probs, min_p=0.1)
        ref_both = _ref_renorm_probs(probs, top_p=0.9, min_p=0.1)
        for enabled in (False, True):
            with envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.override(enabled):
                got_min_p = sr.top_p_min_p_renorm_prob(
                    probs, min_p=singleton_min_p, rows_per_request=2
                )
                got_both = sr.top_p_min_p_renorm_prob(
                    probs,
                    top_p=singleton_top_p,
                    min_p=singleton_min_p,
                    deterministic=True,
                    rows_per_request=2,
                )
            torch.testing.assert_close(got_min_p, ref_min_p, atol=1e-4, rtol=1e-3)
            torch.testing.assert_close(got_both, ref_both, atol=1e-4, rtol=1e-3)
    finally:
        reset_context()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
