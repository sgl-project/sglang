"""Correctness of the FP8 DSA prefill indexer candidate filter against
DeepGEMM `fp8_mqa_logits` + an exact torch top-k."""

import math
import random
from typing import List, Sequence, Tuple

import pytest
import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill import fp8_indexer_topk
from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer import (
    fp8_indexer_candidates,
    is_fp8_indexer_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HEAD_DIM = 128
HEADS = (32, 64)
TOPK = 2048
CAP = 12288
# Kernel constants mirrored for the threshold check (fp8_indexer.cuh): single-key samples on an odd stride chosen
# from the block's span, at most MAX_SAMPLE_TILES tiles of 256.
TILE_KEYS, MAX_SAMPLE_TILES, ALPHA = 256, 32, 4.0


def sample_stride(span: int) -> int:
    return 65 if span <= 524288 else 129 if span <= 1048576 else 257


def make_ragged(
    requests: Sequence[Tuple[int, int, str]], device="cuda"
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """requests: (ctx, rows, where) with where in {"last", "mid"}; rows of
    request b at positions p see keys [cum_b, cum_b + p + 1) (sglang ragged
    prefill convention). Returns ks, ke (int32) and the key count."""
    ks: List[int] = []
    ke: List[int] = []
    cum = 0
    for ctx, rows, where in requests:
        assert rows <= ctx
        first = ctx - rows if where == "last" else max(0, ctx // 2 - rows // 2)
        for p in range(first, first + rows):
            ks.append(cum)
            ke.append(cum + p + 1)
        cum += ctx
    return (
        torch.tensor(ks, dtype=torch.int32, device=device),
        torch.tensor(ke, dtype=torch.int32, device=device),
        cum,
    )


def gen_inputs(rows: int, keys: int, seed: int = 0, device="cuda", heads: int = 32):
    """Random fp8 inputs of DeepGEMM's test magnitude; positive weights."""
    from deep_gemm.utils import per_custom_dims_cast_to_fp8

    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(
        rows, heads, HEAD_DIM, device=device, dtype=torch.bfloat16, generator=g
    )
    kv = torch.randn(keys, HEAD_DIM, device=device, dtype=torch.bfloat16, generator=g)
    weights = (
        torch.rand(rows, heads, device=device, dtype=torch.float32, generator=g) + 0.1
    )
    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_fp8, kv_scale = per_custom_dims_cast_to_fp8(kv, (0,), False)
    return q_fp8, weights, kv_fp8.contiguous(), kv_scale.contiguous()


def ref_logits(q_fp8, weights, kv_fp8, kv_scale, ks, ke) -> torch.Tensor:
    """[rows, keys] fp32, -inf outside each row's range (DeepGEMM kernel)."""
    import deep_gemm

    return deep_gemm.fp8_mqa_logits(
        q_fp8, (kv_fp8, kv_scale), weights, ks, ke, clean_logits=True
    )


def f16_round_down(x: torch.Tensor) -> torch.Tensor:
    """fp16 toward -inf (the kernel's `cvt.rm.f16.f32`), as fp32."""
    h = x.to(torch.float16)  # round to nearest
    hf = h.to(torch.float32)
    # Where nearest rounded up, step one fp16 ulp down.
    down = torch.nextafter(h, torch.full_like(h, -math.inf)).to(torch.float32)
    return torch.where(hf > x, down, hf)


def expected_thresholds(
    ks_l, ke_l, logits_rows, blk, dense_bound, topk, num_keys, rows, rpc=8
):
    """Replicates the kernel's sample grid for block `blk` (rows rpc*blk ..
    rpc*blk + rpc - 1) and returns the expected T of each row from the fp32
    logits."""
    lo, hi, need = None, 0, False
    lens = []
    for i in range(rpc):
        r = blk * rpc + i
        if r < rows:
            s, e = min(max(ks_l[r], 0), num_keys), min(max(ke_l[r], 0), num_keys)
            e = max(e, s)
        else:
            s = e = 0
        lens.append((s, e - s))
        if e > s:
            lo = s if lo is None else min(lo, s)
            hi = max(hi, e)
            need |= (e - s) > dense_bound
    out = []
    if lo is None:
        return [math.inf] * rpc
    lo = lo // 4 * 4
    stride = sample_stride(hi - lo)
    base = lo + ((blk * 2654435761) % 2**32 >> 8) % stride
    num = -(-(hi - base) // stride) if base < hi else 0
    tiles = min(-(-num // TILE_KEYS), MAX_SAMPLE_TILES) if need else 0
    idx = torch.arange(tiles * TILE_KEYS, device=logits_rows.device)
    keys = base + idx * stride
    keys = keys[keys < num_keys // stride * stride]
    for i in range(rpc):
        s, m = lens[i]
        if m == 0:
            out.append(math.inf)
            continue
        if m <= dense_bound:
            out.append(-math.inf)
            continue
        valid = keys[(keys >= s) & (keys < s + m) & (keys < num_keys)]
        S = valid.numel()
        if S == 0:
            out.append(-math.inf)
            continue
        j = topk * S / m
        jp = math.ceil((1 + ALPHA * math.sqrt(2 / j)) * j)
        if jp > S or jp == 0:
            out.append(-math.inf)
            continue
        samp = logits_rows[i, valid]
        kth = torch.topk(samp, jp).values[-1]
        out.append(f16_round_down(kth.reshape(1)).item())
    return out


def check_cell(
    requests,
    heads: int = 32,
    rows_chunk: int = 1024,
    seed: int = 0,
    dense_bound=TOPK,
    max_blocks_checked=256,
    **kw,
):
    """Checks every row of the cell against DeepGEMM logits. The scores carry
    the e4m3 split error of q' (measured <= 6e-7 relative), so the score checks
    are tolerance checks and the threshold / count checks allow logits within
    that band of T."""
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer import (
        FP8_INDEXER_BLOCK_ROWS,
    )

    rpc = FP8_INDEXER_BLOCK_ROWS[heads]
    # The q' split error is absolute (a fraction of the row's score scale):
    # measured <= 1e-4 on scores of ~100; the band is 1e-5 x the row's max |logit|.
    rtol = 1e-5
    ks, ke, keys = make_ragged(requests)
    rows = ks.numel()
    q, w, kv, sf = gen_inputs(rows, keys, seed, heads=heads)
    res = fp8_indexer_candidates(
        q, w, kv, sf, ks, ke, TOPK, cap=CAP, dense_bound=dense_bound, **kw
    )
    res2 = fp8_indexer_candidates(
        q, w, kv, sf, ks, ke, TOPK, cap=CAP, dense_bound=dense_bound, **kw
    )
    torch.cuda.synchronize()
    assert torch.equal(res.counts, res2.counts) and torch.equal(
        res.thresholds, res2.thresholds
    ), "nondeterministic"
    assert int(res.overflow.sum()) == 0, "overflow flagged"
    assert bool((res.counts <= CAP).all())
    ks_l, ke_l = ks.tolist(), ke.tolist()
    lens = (ke - ks).clamp(min=0)
    rng = random.Random(seed)
    num_blocks = (rows + rpc - 1) // rpc
    checked_blocks = set(
        rng.sample(range(num_blocks), min(num_blocks, max_blocks_checked))
    )
    stats = {"count": res.counts.clone()}
    for r0 in range(0, rows, rows_chunk):
        r1 = min(rows, r0 + rows_chunk)
        logits = ref_logits(q[r0:r1], w[r0:r1], kv, sf, ks[r0:r1], ke[r0:r1])
        logits = logits[:, :keys]
        cnt = res.counts[r0:r1]
        thr = res.thresholds[r0:r1]
        n = r1 - r0
        ar = torch.arange(CAP, device="cuda")
        valid = ar[None, :] < cnt[:, None]
        idx = res.indices[r0:r1].clamp(min=0).long()
        gidx = (ks[r0:r1, None].long() + idx).clamp(max=keys - 1)
        ref_at = logits.gather(1, gidx)
        # (2) stored scores equal the reference logits within the band
        got = res.scores[r0:r1]
        rowscale = (
            logits.abs()
            .nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            .amax(dim=1)
            .clamp(min=1.0)
        )
        bad = valid & ((got - ref_at).abs() > rtol * rowscale[:, None])
        assert not bad.any(), (
            f"score mismatch rows {r0}..{r1}: {bad.sum().item()} entries"
        )
        # indices inside the row's range and unique
        assert bool(((idx < lens[r0:r1, None]) | ~valid).all()), "index out of range"
        # (3) count == number of logits >= T in range (T = -inf rows count only their range)
        col = torch.arange(keys, device="cuda")
        inrange = (col[None, :] >= ks[r0:r1, None]) & (col[None, :] < ke[r0:r1, None])
        band = rtol * rowscale
        ge_hi = (inrange & (logits >= (thr - band)[:, None])).sum(1)
        ge_lo = (inrange & (logits >= (thr + band)[:, None])).sum(1)
        ok = (cnt >= ge_lo.int()) & (cnt <= ge_hi.int())
        assert bool(ok.all()), (
            f"count outside the tolerance band rows {r0}..{r1}: {(~ok).sum().item()}"
        )
        del inrange
        # (1) the top-k is contained: T <= the k-th largest in range
        k = int(min(TOPK, lens[r0:r1].max().item()))
        if k > 0:
            top = torch.topk(logits, k, dim=1).values
            kk = (lens[r0:r1].clamp(max=TOPK) - 1).clamp(min=0)
            kth = top.gather(1, kk[:, None].long()).squeeze(1)
            ok = (thr <= kth + rtol * rowscale) | (lens[r0:r1] == 0)
            assert bool(ok.all()), (
                f"threshold above k-th value in rows {r0}..{r1}: {(~ok).sum().item()}"
            )
        # short rows keep everything
        short = (lens[r0:r1] <= dense_bound) & (lens[r0:r1] > 0)
        assert torch.equal(cnt[short], lens[r0:r1][short].int())
        assert bool(torch.isneginf(thr[short]).all())
        assert bool((cnt[lens[r0:r1] == 0] == 0).all())
        # (4) T equals the fp16-rounded-down j'-th largest sample (sampled blocks only)
        for blk in range(r0 // rpc, (r1 + rpc - 1) // rpc):
            if blk not in checked_blocks:
                continue
            exp = expected_thresholds(
                ks_l,
                ke_l,
                logits[blk * rpc - r0 : blk * rpc - r0 + rpc],
                blk,
                dense_bound,
                TOPK,
                keys,
                rows,
                rpc,
            )
            for i in range(rpc):
                r = blk * rpc + i
                if r >= rows:
                    break
                got_t = thr[r - r0].item()
                if math.isfinite(exp[i]):
                    assert (
                        abs(got_t - exp[i])
                        <= 2 * rtol * rowscale[r - r0].item() + 0.0625
                    ), f"row {r}: T {got_t} vs {exp[i]}"
                else:
                    assert got_t == exp[i] or (
                        math.isnan(got_t) and math.isnan(exp[i])
                    ), f"row {r}: T {got_t} != expected {exp[i]}"
        del logits
    return res, stats


CELLS = {
    "small_last_64k_r1024": [(64 * 1024, 1024, "last")],
    "short_rows_mixed": [
        (4096, 512, "last"),
        (1024, 1024, "last"),
        (16384, 512, "mid"),
    ],
    # single requests at the 129- and 257-key sample strides
    "long_1m_r256": [(1024 * 1024 - 4096, 256, "last")],
    "long_1280k_r128": [(1280 * 1024, 128, "last")],
    "mixed4_r1024": [
        (1024 * 1024, 256, "last"),
        (256 * 1024, 256, "last"),
        (128 * 1024, 256, "last"),
        (64 * 1024, 256, "last"),
    ],
}


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("cell", list(CELLS))
def test_fp8_indexer_candidates(cell, heads):
    check_cell(CELLS[cell], heads)


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize("heads", HEADS)
def test_fp8_indexer_tail_split(heads):
    """The blocks of the last, partial wave are scanned in pieces on several CTAs: any grid size and piece count
    gives the same candidates, counts, thresholds and overflow flags as whole blocks on one CTA."""
    ks, ke, keys = make_ragged(CELLS["mixed4_r1024"])
    q, w, kv, sf = gen_inputs(ks.numel(), keys, 3, heads=heads)
    ref = None
    for num_ctas, tail_chunks in (
        (1, 1),
        (37, 2),
        (37, 8),
        (100, 4),
        (100, 32),
        (148, 1),
    ):
        r = fp8_indexer_candidates(
            q,
            w,
            kv,
            sf,
            ks,
            ke,
            TOPK,
            cap=CAP,
            num_ctas=num_ctas,
            tail_chunks=tail_chunks,
        )
        valid = torch.arange(CAP, device="cuda")[None, :] < r.counts[:, None]
        idx = torch.where(valid, r.indices, torch.full_like(r.indices, -1)).sort(dim=1)
        got = (r.counts, r.thresholds, r.overflow, idx.values)
        if ref is None:
            ref = got
        else:
            for a, b in zip(ref, got):
                assert torch.equal(a, b), f"num_ctas={num_ctas}"


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("cell", ["short_rows_mixed", "mixed4_r1024"])
@pytest.mark.parametrize("row_slice", [False, True])
def test_fp8_indexer_topk(cell, heads, row_slice):
    """The fp8 indexer + fp32 top-k pair returns the top-k keys of DeepGEMM's logits, offset by
    `out_offsets`, -1 past min(topk, len); keys whose logits lie within the scores' split error
    (1e-5 of the row's max |logit|) of the k-th may swap."""
    ks, ke, keys = make_ragged(CELLS[cell])
    q, w, kv, sf = gen_inputs(ks.numel(), keys, 5, heads=heads)
    if row_slice:
        # A ShardQ rank scores one contiguous row block, cut mid-request.
        lo, hi = ks.numel() // 3, 2 * ks.numel() // 3
        ks, ke, q, w = ks[lo:hi], ke[lo:hi], q[lo:hi], w[lo:hi]
    out = fp8_indexer_topk(q, w, kv, sf, ks, ke, TOPK, out_offsets=ks)
    torch.cuda.synchronize()
    check_topk(out, q, w, kv, sf, ks, ke)


def check_topk(out, q, w, kv, sf, ks, ke, topk=TOPK, out_offsets=None):
    """`out` (offset by `out_offsets`, default `ks`) against DeepGEMM's logits + an exact top-k."""
    lens = (ke - ks).long()
    off = ks if out_offsets is None else out_offsets
    for r0 in range(0, ks.numel(), 256):
        r1 = min(r0 + 256, ks.numel())
        logits = ref_logits(q[r0:r1], w[r0:r1], kv, sf, ks[r0:r1], ke[r0:r1])
        o = out[r0:r1].long()
        n = lens[r0:r1].clamp(max=topk)
        valid = torch.arange(topk, device="cuda")[None, :] < n[:, None]
        assert (o[~valid] == -1).all(), "padding past min(topk, len) is not -1"
        rel = torch.where(
            valid,
            o - off[r0:r1, None].long(),
            torch.zeros_like(o),
        )
        inside = (rel >= 0) & (rel < lens[r0:r1, None])
        assert (inside | ~valid).all(), "selected key outside the row's range"
        srt = torch.where(valid, rel, torch.full_like(rel, -1)).sort(dim=1).values
        assert not ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any(), (
            "duplicate selection"
        )
        gidx = (ks[r0:r1, None].long() + rel).clamp(min=0, max=logits.shape[1] - 1)
        got = torch.where(
            valid,
            logits.gather(1, gidx),
            torch.full_like(logits[:, :1], float("inf")),
        )
        k_eff = min(topk, logits.shape[1])
        kth = logits.topk(k_eff, dim=1).values.gather(1, (n - 1).clamp(min=0)[:, None])
        tol = 1e-5 * logits.masked_fill(~torch.isfinite(logits), 0).abs().amax(
            1, keepdim=True
        )
        assert (got >= kth - tol).all(), "selected key below the k-th logit"
        above = (logits > kth + tol).sum(1)
        assert torch.equal(((got > kth + tol) & valid).sum(1), above), (
            "key above the k-th logit missed"
        )
        del logits


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize("heads", HEADS)
def test_fp8_indexer_topk_wide_ties(heads):
    """Wide exact ties at the k-th logit over 16K keys (zero-gate rows, every logit 0; rows with 1600
    copies of the k-th logit and distinct logits in its fp16 bin) still return min(topk, len) keys."""
    ks, ke, keys = make_ragged([(16384, 8, "last")])
    rows = ks.numel()
    # Unit q and K along one dim, weights 1 / heads: every logit is exactly kv_scale[key].
    q = torch.zeros(rows, heads, HEAD_DIM, device="cuda")
    q[:, :, 0] = 1.0
    kv = torch.zeros(keys, HEAD_DIM, device="cuda")
    kv[:, 0] = 1.0
    w = torch.full((rows, heads), 1.0 / heads, device="cuda")
    w[0::2] = 0.0
    g = torch.Generator(device="cuda").manual_seed(13)
    # 600 keys above the k-th logit 1.0 and 1600 copies of it; the 6000 at 0.5 hold the sampled T,
    # which puts 1.001-1.003 in the bin of 1.0.
    sf = torch.cat(
        [
            2.0 + torch.arange(500, device="cuda") / 512,
            1.0 + 1e-3 * (1 + torch.arange(100, device="cuda") % 3),
            torch.full((1600,), 1.0, device="cuda"),
            torch.full((6000,), 0.5, device="cuda"),
            0.25 + 0.2 * torch.rand(keys - 8200, device="cuda", generator=g),
        ]
    )
    sf = sf[torch.randperm(keys, device="cuda", generator=g)].contiguous()
    q, kv = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)
    out = fp8_indexer_topk(q, w, kv, sf, ks, ke, TOPK, out_offsets=ks)
    torch.cuda.synchronize()
    check_topk(out, q, w, kv, sf, ks, ke)


def test_sample_grid_cap():
    """Up to 2M keys of span the strided sample fits the 32 sample tiles (8192 samples per row) that the per-CTA
    sample-code scratch (kMaxSampleTiles) holds, so no sample is dropped."""
    for span in list(range(1, 70000, 977)) + list(range(2**19 - 2048, 2**21, 509)):
        stride = sample_stride(span)
        assert stride % 2 == 1
        assert -(-span // stride) <= MAX_SAMPLE_TILES * TILE_KEYS, (span, stride)


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize(
    "heads,topk,use_offsets",
    [(32, 512, False), (32, 2048, True), (64, 1024, True)],
)
def test_fp8_indexer_topk_fallback_slab_overflow(heads, topk, use_offsets):
    """Natural slab overflow (> 12288 candidates) triggers PDL fallback for exact top-k."""
    ks, ke, keys = make_ragged([(32768, 16, "last")])
    rows = ks.numel()
    q = torch.zeros(rows, heads, HEAD_DIM, device="cuda")
    q[:, :, 0] = 1.0
    kv = torch.zeros(keys, HEAD_DIM, device="cuda")
    kv[:, 0] = 1.0
    w = torch.full((rows, heads), 1.0 / heads, device="cuda")
    w[0::4] = 0.0
    g = torch.Generator(device="cuda").manual_seed(42 + heads + topk)
    sf = torch.cat(
        [
            2.0 + torch.arange(300, device="cuda") / 300.0,
            torch.full((16000,), 1.0, device="cuda"),
            0.1 + 0.3 * torch.rand(keys - 16300, device="cuda", generator=g),
        ]
    )
    sf = sf[torch.randperm(keys, device="cuda", generator=g)].contiguous()
    q_fp8, kv_fp8 = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)
    cands = fp8_indexer_candidates(q_fp8, w, kv_fp8, sf, ks, ke, topk)
    assert int(cands.overflow.sum()) > 0, "expected natural slab overflow"
    off = (ks + 77) if use_offsets else None
    out = fp8_indexer_topk(q_fp8, w, kv_fp8, sf, ks, ke, topk, out_offsets=off)
    torch.cuda.synchronize()
    check_topk(
        out,
        q_fp8,
        w,
        kv_fp8,
        sf,
        ks,
        ke,
        topk=topk,
        out_offsets=off if use_offsets else torch.zeros_like(ks),
    )


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize("heads", HEADS)
def test_fp8_indexer_topk_fallback_underselect(heads):
    """Real end-to-end under-select (high scores at j % 65 == 0 so cand_count < topk) queues
    fallback upstream in both WHOLE and tail-split PIECE paths and resolves via `fp8_indexer_topk`."""
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer import (
        FP8_INDEXER_BLOCK_ROWS,
    )

    rows, keys, topk = FP8_INDEXER_BLOCK_ROWS[heads], 32768, 2048
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    q = torch.zeros(rows, heads, HEAD_DIM, device="cuda")
    q[:, :, 0] = 1.0
    kv = torch.zeros(keys, HEAD_DIM, device="cuda")
    kv[:, 0] = 1.0
    w = torch.full((rows, heads), 1.0 / heads, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(98 + heads)
    sf = 0.25 + 0.5 * torch.rand(keys, device="cuda", generator=g)
    sf[::65] = 10.0
    q_fp8, kv_fp8 = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)

    for tail_chunks in (1, 4):
        fb_rows = torch.empty(rows, dtype=torch.int32, device="cuda")
        fb_state = torch.zeros(4, dtype=torch.int32, device="cuda")
        cands = fp8_indexer_candidates(
            q_fp8,
            w,
            kv_fp8,
            sf,
            ks,
            ke,
            topk,
            num_ctas=37,
            tail_chunks=tail_chunks,
            fallback_rows=fb_rows,
            fallback_state=fb_state,
        )
        torch.cuda.synchronize()
        assert int(cands.overflow.sum()) == 0
        assert bool((cands.counts < topk).all()), (
            f"expected under-select, got {cands.counts}"
        )
        assert int(fb_state[0]) == rows, (
            f"tail_chunks={tail_chunks}: expected {rows} fallback rows, got {int(fb_state[0])}"
        )

    off = torch.arange(rows, dtype=torch.int32, device="cuda") * 13
    out = fp8_indexer_topk(q_fp8, w, kv_fp8, sf, ks, ke, topk, out_offsets=off)
    torch.cuda.synchronize()
    check_topk(out, q_fp8, w, kv_fp8, sf, ks, ke, topk=topk, out_offsets=off)


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
@pytest.mark.parametrize("heads", HEADS)
def test_fp8_indexer_fallback_dynamic_lens(heads):
    """Direct fallback kernel coverage across ragged lengths 0..512K (short, single-chunk, multi-chunk)."""
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.fallback import (
        fp8_indexer_fallback,
    )
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.workspace import (
        get_fallback_state,
    )

    topk = 2048
    lengths = [0, 300, 2048, 8192, 65536, 147456, 262144, 524288]
    max_keys = max(lengths)
    ks = torch.zeros(len(lengths), dtype=torch.int32, device="cuda")
    ke = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    q, w, kv, sf = gen_inputs(len(lengths), max_keys, seed=99 + heads, heads=heads)

    fb_rows = torch.arange(len(lengths), dtype=torch.int32, device="cuda")
    fb_state = get_fallback_state(q.device)
    fb_state.zero_()
    fb_state[0] = len(lengths)
    out = torch.full((len(lengths), topk), -9, dtype=torch.int32, device="cuda")
    off = torch.arange(len(lengths), dtype=torch.int32, device="cuda") * 13
    fp8_indexer_fallback(q, w, kv, sf, ks, ke, out, fb_rows, fb_state, out_offsets=off)
    torch.cuda.synchronize()
    assert int(fb_state[:3].sum()) == 0, f"fallback_state not reset: {fb_state}"
    check_topk(out, q, w, kv, sf, ks, ke, topk=topk, out_offsets=off)


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
def test_fp8_indexer_topk_fallback_cuda_graph():
    """Full 3-kernel CUDA Graph replay toggling 0 -> under-select -> 0 -> overflow -> 0 fallback rows."""
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.workspace import (
        get_fallback_state,
    )

    rows, keys, topk, heads = 32, 32768, 2048, 32
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    q = torch.zeros(rows, heads, HEAD_DIM, device="cuda")
    q[:, :, 0] = 1.0
    kv = torch.zeros(keys, HEAD_DIM, device="cuda")
    kv[:, 0] = 1.0
    w = torch.full((rows, heads), 1.0 / heads, device="cuda")
    q_fp8, kv_fp8 = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)

    gen = torch.Generator(device="cuda").manual_seed(77)
    sf_zero = 0.25 + 0.5 * torch.rand(keys, device="cuda", generator=gen)
    sf_under = sf_zero.clone()
    sf_under[::65] = 10.0
    sf_ovf = sf_zero.clone()
    sf_ovf[:16000] = 4.0

    sf_buf = sf_zero.clone()
    out_buf = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    fb_state = get_fallback_state(q.device)

    def run_step():
        fp8_indexer_topk(
            q_fp8, w, kv_fp8, sf_buf, ks, ke, topk, out_offsets=ks, out=out_buf
        )

    run_step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_step()
    torch.cuda.synchronize()

    modes = {"zero": sf_zero, "underselect": sf_under, "overflow": sf_ovf}
    for mode in ("zero", "underselect", "zero", "overflow", "zero"):
        sf_buf.copy_(modes[mode])
        out_buf.fill_(-5)
        g.replay()
        torch.cuda.synchronize()
        assert int(fb_state[:3].sum()) == 0, f"mode={mode}: state not reset: {fb_state}"
        check_topk(out_buf, q_fp8, w, kv_fp8, sf_buf, ks, ke, topk=topk, out_offsets=ks)


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
def test_fp8_indexer_fixed_workspace_large_rows_cuda_graph():
    """Tail-wave workspace stays fixed-size (no resize/pool leak) even when rows exceed 16384 in CUDA Graph."""
    from sglang.kernels.ops.attention.dsa.litetopk_prefill.workspace import (
        _WORKSPACE,
        get_workspace,
    )

    topk, heads = 512, 32
    dev = torch.device("cuda")
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ws_before = get_workspace(dev)
    ptr_before = ws_before.data_ptr()

    # 20000 rows => 2500 blocks (exceeds old 2048-block threshold) with non-zero tail_blocks and tail_chunks > 1.
    big_n = 20000
    ks_big = torch.zeros(big_n, dtype=torch.int32, device="cuda")
    ke_big = torch.full((big_n,), 16384, dtype=torch.int32, device="cuda")
    q_big, w_big, kv_big, sf_big = gen_inputs(big_n, 16384, seed=111, heads=heads)
    out_big = torch.empty((big_n, topk), dtype=torch.int32, device="cuda")

    fp8_indexer_topk(
        q_big[:32], w_big[:32], kv_big, sf_big, ks_big[:32], ke_big[:32], topk
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fp8_indexer_topk(
            q_big, w_big, kv_big, sf_big, ks_big, ke_big, topk, out=out_big
        )
    torch.cuda.synchronize()

    assert _WORKSPACE[dev_idx].data_ptr() == ptr_before
    g.replay()
    torch.cuda.synchronize()
    assert int(ws_before.sum()) == 0
    del g
    torch.cuda.empty_cache()

    ks_e, ke_e, keys_e = make_ragged([(4096, 16, "last")])
    q_e, w_e, kv_e, sf_e = gen_inputs(16, keys_e, seed=112, heads=heads)
    out_e = fp8_indexer_topk(q_e, w_e, kv_e, sf_e, ks_e, ke_e, topk, out_offsets=ks_e)
    torch.cuda.synchronize()
    check_topk(out_e, q_e, w_e, kv_e, sf_e, ks_e, ke_e, topk=topk, out_offsets=ks_e)


@pytest.mark.skipif(not is_fp8_indexer_supported(), reason="SM100 only")
def test_fp8_indexer_exact_relu_and_deterministic():
    """Verify exact_relu + deterministic across ragged lengths, all-ties, NaN keys, and batch invariance."""
    import deep_gemm

    rows, keys, topk, heads = 8, 32768, 2048, 32
    q, w, kv, sf = gen_inputs(rows, keys, seed=114, heads=heads)
    ks = torch.tensor([0] * 6 + [4096, 4096], dtype=torch.int32, device="cuda")
    ke = torch.tensor(
        [0, 1024, 2048, 8192, 16384, keys, 4096 + 1500, keys],
        dtype=torch.int32,
        device="cuda",
    )
    off = torch.arange(rows, dtype=torch.int32, device="cuda") * 11

    out1 = fp8_indexer_topk(
        q, w, kv, sf, ks, ke, topk, exact_relu=True, deterministic=True, out_offsets=off
    )
    out2 = fp8_indexer_topk(
        q, w, kv, sf, ks, ke, topk, exact_relu=True, deterministic=True, out_offsets=off
    )
    assert torch.equal(out1, out2)

    # Batch-invariance: single-row call matches batched output bit-for-bit.
    for r in (1, 5, 7):
        out_single = fp8_indexer_topk(
            q[r : r + 1],
            w[r : r + 1],
            kv,
            sf,
            ks[r : r + 1],
            ke[r : r + 1],
            topk,
            exact_relu=True,
            deterministic=True,
            out_offsets=off[r : r + 1],
        )
        assert torch.equal(out_single[0], out1[r]), f"batch mismatch row {r}"

    # Verify ascending order & exact scores vs DeepGEMM.
    ref_l = deep_gemm.fp8_mqa_logits(q, (kv, sf), w, ks, ke, clean_logits=False)
    for r in range(rows):
        s_r, e_r, o_r = int(ks[r]), int(ke[r]), int(off[r])
        vn = min(topk, e_r - s_r)
        got = out1[r, :vn] - o_r
        assert (out1[r, vn:] == -1).all()
        if vn > 1:
            assert (got[1:] > got[:-1]).all()
        if vn > 0:
            got_v = ref_l[r, s_r + got.long()].sort(descending=True).values
            ref_v = (
                torch.topk(ref_l[r, s_r:e_r], vn).values.sort(descending=True).values
            )
            torch.testing.assert_close(got_v, ref_v, rtol=1e-5, atol=1e-5)

    # All-zero ties trigger overflow fallback -> deterministic [0..topk-1] + off.
    ke4 = torch.full((4,), keys, dtype=torch.int32, device="cuda")
    out_z = fp8_indexer_topk(
        torch.zeros_like(q[:4]),
        w[:4],
        kv,
        sf,
        ks[:4],
        ke4,
        topk,
        exact_relu=True,
        deterministic=True,
        out_offsets=off[:4],
    )
    expected_z = (
        torch.arange(topk, dtype=torch.int32, device="cuda")[None, :] + off[:4, None]
    )
    assert torch.equal(out_z, expected_z)

    # Stray NaN key is excluded without corrupting threshold or top-k.
    sf_nan = sf.clone()
    sf_nan[1234] = float("nan")
    out_n = fp8_indexer_topk(
        q[:4], w[:4], kv, sf_nan, ks[:4], ke4, topk, exact_relu=True, deterministic=True
    )
    assert not (out_n == 1234).any()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
