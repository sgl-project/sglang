"""GPU parity, determinism, JIT stability, and CUDA Graph tests for split-vocab top-p/min-p."""

import sys

import pytest
import torch

from sglang.kernels import KernelBackend, select_kernel
from sglang.kernels.ops.sampling import split_vocab_top_p as sv
from sglang.kernels.ops.sampling.split_vocab_top_p import (
    softmax_top_p_min_p_renorm,
    top_p_min_p_renorm_probs,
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

    softmax_top_p_min_p_renorm(logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_buf)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with saver.region():
        with torch.cuda.graph(graph):
            softmax_top_p_min_p_renorm(
                logits_buf, temps_buf, top_p_buf, min_p_buf, out=out_buf
            )

    saver.pause()
    saver.resume()
    new_logits = _make_mixed_logits(num_rows, vocab, torch.float32, seed=99)
    logits_buf.copy_(new_logits)
    graph.replay()
    torch.cuda.synchronize()
    expected = softmax_top_p_min_p_renorm(logits_buf, temps_buf, top_p_buf, min_p_buf)
    assert torch.equal(out_buf, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
