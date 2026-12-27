"""The fp4 DSA prefill indexer against DeepGEMM's `fp8_fp4_mqa_logits`: every row's candidate
slab must hold the exact top-k of the reference logits, with the reference's own scores."""

import itertools

import pytest
import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill import fp4_indexer_topk
from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp4_indexer import (
    FP4_INDEXER_CAP,
    fp4_indexer_candidates,
    is_fp4_indexer_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not is_fp4_indexer_supported(), reason="the fp4 prefill indexer needs SM100"
)


def build_rows(requests, ratio):
    """Rows as sglang's prefill plan lays them out: request by request, row at token
    position p sees (p + 1) // ratio compressed keys from its request's first column."""
    lens = [ctx // ratio for ctx, _ in requests]
    starts = list(itertools.accumulate(lens, initial=0))[:-1]
    ks, ke = [], []
    for (ctx, rows), s in zip(requests, starts):
        for i in range(rows):
            p = ctx - rows + i
            ks.append(s)
            ke.append(s + (p + 1) // ratio)
    return (
        torch.tensor(ks, dtype=torch.int32, device="cuda"),
        torch.tensor(ke, dtype=torch.int32, device="cuda"),
        sum(lens),
    )


def make_inputs(heads, requests, ratio, seed, skew_bank=False, skew_period=128):
    """`skew_bank`: the keys of one math warp's lanes (key % skew_period < 32) score 4x, so the top of a row lands in
    one bank of the slab (use skew_period=384 for the 12-bank h=32 path)."""
    from deep_gemm.utils.math import per_token_cast_to_fp4

    torch.manual_seed(seed)
    ks, ke, num_kv = build_rows(requests, ratio)
    rows = ks.shape[0]
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn((num_kv + 3) // 4 * 4, 128, device="cuda", dtype=torch.bfloat16)
    if skew_bank:
        kv[torch.arange(kv.shape[0], device="cuda") % skew_period < 32] *= 4
    weights = torch.randn(rows, heads, device="cuda", dtype=torch.bfloat16)
    q_fp4, q_sf = per_token_cast_to_fp4(
        q.view(-1, 128), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    kv_fp4, kv_sf = per_token_cast_to_fp4(
        kv, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    return dict(
        q_fp4=q_fp4.view(rows, heads, 64).contiguous(),
        q_sf=q_sf.view(rows, heads).contiguous(),
        weights=weights,
        kv_fp4=kv_fp4.contiguous(),
        kv_sf=kv_sf.view(-1).contiguous(),
        ks=ks,
        ke=ke,
        width=(max(ke - ks).item() + 63) // 64 * 64,
    )


def reference_logits(inp):
    from deep_gemm import fp8_fp4_mqa_logits

    return fp8_fp4_mqa_logits(
        (inp["q_fp4"], inp["q_sf"]),
        (inp["kv_fp4"], inp["kv_sf"]),
        inp["weights"],
        inp["ks"],
        inp["ke"],
        False,
        inp["width"],
        logits_dtype=torch.bfloat16,
    ).float()


def candidates(out):
    """(mask, bf16 scores as fp32, indices) of the slab entries holding candidates, whatever the row's layout: layout
    0 the first min(count, cap) positions; banked rows the banks' first meta[b] entries (bank b at
    b * meta[9], meta[10] banks), packed rows (layout 1) as {score << 16 | index} in the index slab."""
    pos = torch.arange(FP4_INDEXER_CAP, device="cuda")[None, :]
    mask = pos < out.counts.to(torch.int64).clamp_max(FP4_INDEXER_CAP)[:, None]
    scores, indices = out.scores.float(), out.indices
    banked = (out.layout != 0)[:, None]
    packed = (out.layout == 1)[:, None]
    # meta is written on banked rows only
    meta = torch.where(
        banked, out.meta.to(torch.int64), torch.ones_like(out.meta, dtype=torch.int64)
    )
    bank_cap, banks = meta[:, 9:10], meta[:, 10:11]
    bank_counts = torch.cat([meta[:, :8], meta[:, 11:15]], dim=1)
    bank = (pos // bank_cap).clamp(0, 11).expand(meta.shape[0], -1)
    in_bank = (bank < banks) & (pos % bank_cap < bank_counts.gather(1, bank))
    mask = torch.where(banked, in_bank, mask)
    unpacked = (
        (indices.to(torch.int64) & 0xFFFF0000).to(torch.int32).view(torch.float32)
    )
    scores = torch.where(packed, unpacked, scores)
    indices = torch.where(packed, indices & 0xFFFF, indices)
    return mask, scores, indices


def check_candidates(inp, topk):
    def run():
        return fp4_indexer_candidates(
            inp["q_fp4"],
            inp["q_sf"],
            inp["weights"],
            inp["kv_fp4"],
            inp["kv_sf"],
            inp["ks"],
            inp["ke"],
            topk,
        )

    out, again = run(), run()
    torch.cuda.synchronize()
    lens = (inp["ke"] - inp["ks"]).to(torch.int64)
    count = out.counts.to(torch.int64)
    sel, scores, indices = candidates(out)
    sel_again, scores_again, indices_again = candidates(again)
    assert int(out.overflow.sum()) == 0
    assert torch.equal(sel.sum(1), count.clamp_max(FP4_INDEXER_CAP)), (
        "slab entries != counts"
    )
    # the candidate set is deterministic (its order within the slab is not)
    assert torch.equal(out.counts, again.counts) and torch.equal(
        out.thresholds, again.thresholds
    )
    # Layout-0 T = -inf rows hold every key in key order: the index of slot s is s (not stored).
    # Banked rows (layout != 0) with T = -inf (e.g. short row in a non-dense block) store their indices in the banks.
    ident = ((out.layout == 0) & (out.thresholds == float("-inf")))[:, None]
    slot = torch.arange(FP4_INDEXER_CAP, device="cuda", dtype=torch.int32)[None, :]
    out_indices = torch.where(ident, slot, indices)
    again_indices = torch.where(ident, slot, indices_again)
    for a, b, ma, mb in (
        (scores, scores_again, sel, sel_again),
        (out_indices, again_indices, sel, sel_again),
    ):
        va = torch.where(ma, a, torch.zeros_like(a)).sort(dim=1).values
        vb = torch.where(mb, b, torch.zeros_like(b)).sort(dim=1).values
        assert torch.equal(va, vb)
    logits = reference_logits(inp)
    col = torch.arange(logits.shape[1], device="cuda")
    valid = col[None, :] < lens[:, None]
    thr = out.thresholds
    # count == #(logits >= T), and the stored scores are the reference's own
    assert torch.equal((valid & (logits >= thr[:, None])).sum(1), count)
    idx = out_indices.to(torch.int64).clamp(0, logits.shape[1] - 1)
    diff = torch.where(
        sel, logits.gather(1, idx) - scores, torch.zeros_like(logits[:, :1])
    )
    assert float(diff.abs().max()) == 0.0
    assert not bool(
        (
            sel & ((out_indices < 0) | (out_indices >= lens[:, None].to(torch.int32)))
        ).any()
    )
    # every logit strictly above the k-th is a candidate; T never exceeds the k-th score
    masked = logits.masked_fill(~valid, float("-inf"))
    k = min(topk, logits.shape[1])
    kth = masked.topk(k, dim=1).values[:, -1]
    assert not bool((valid & (masked > kth[:, None]) & (logits < thr[:, None])).any())
    assert not bool(((thr > kth) & (lens > k)).any())
    short = lens <= topk
    assert torch.equal(count[short], lens[short])


@pytest.mark.parametrize(
    "heads,topk,ratio,requests",
    [
        (64, 1024, 4, [(65536, 256)]),
        (64, 1024, 4, [(262144, 96), (65536, 96), (16384, 64)]),
        (32, 512, 2, [(65536, 256)]),
        (32, 512, 1, [(131072, 128), (40960, 128)]),
        # long rows: 512K and 1M keys take the 129- and 257-key sample strides
        (32, 512, 2, [(1048576, 128)]),
        (32, 512, 1, [(1048576, 64)]),
        # rows that see at most topk keys produce every key
        (64, 1024, 4, [(4096, 128)]),
        # 32-head dense blocks (every row <= 6144 keys) with distinct row lengths and a request boundary inside a
        # block: each row keeps its own count (nvcc 13.0 miscompiled a lane select there; odd rows got a neighbour's)
        (32, 512, 1, [(3000, 66), (40, 7)]),
        (64, 1024, 1, [(3000, 66), (40, 7)]),
        # split-mode cross-request short row ending before group 1's kv_base (guards unsigned underflow in lo/hi)
        (32, 512, 1, [(65520, 64), (2, 2), (65537, 2)]),
        (64, 1024, 1, [(65520, 64), (2, 1), (65537, 1)]),
        # split-mode single-tile dense blocks (group 1 has num_tiles == 0 && num_samples == 0)
        (32, 512, 1, [(64, 16)]),
        (64, 1024, 1, [(64, 8)]),
        (32, 512, 1, [(100, 8), (65536, 4)]),
    ],
)
def test_fp4_indexer_candidates(heads, topk, ratio, requests):
    check_candidates(make_inputs(heads, requests, ratio, seed=heads + ratio), topk)


def check_topk(inp, topk, out):
    ks, ke = inp["ks"], inp["ke"]
    logits = reference_logits(inp)
    lens = (ke - ks).to(torch.int64)
    n = lens.clamp(max=topk)
    valid = torch.arange(topk, device="cuda")[None, :] < n[:, None]
    assert (out[~valid] == -1).all(), "padding past min(topk, len) is not -1"
    rel = torch.where(
        valid,
        out.to(torch.int64) - ks[:, None],
        torch.zeros_like(out, dtype=torch.int64),
    )
    assert (~valid | ((rel >= 0) & (rel < lens[:, None]))).all(), (
        "selected key outside the row's range"
    )
    srt = torch.where(valid, rel, torch.full_like(rel, -1)).sort(dim=1).values
    assert not ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any(), (
        "duplicate selection"
    )
    col = torch.arange(logits.shape[1], device="cuda")
    masked = logits.masked_fill(col[None, :] >= lens[:, None], float("-inf"))
    got = torch.where(
        valid, masked.gather(1, rel), torch.full_like(masked[:, :1], float("-inf"))
    )
    ref = masked.topk(min(topk, masked.shape[1]), dim=1).values
    ref = torch.where(
        valid[:, : ref.shape[1]], ref, torch.full_like(ref, float("-inf"))
    )
    assert torch.equal(got.sort(dim=1, descending=True).values[:, : ref.shape[1]], ref)


@pytest.mark.parametrize(
    "heads,ctx_len,skew_period",
    [
        (32, 65536, 128),
        (32, 70000, 384),
        (64, 65536, 128),
    ],
)
def test_fp4_indexer_bank_overflow(heads, ctx_len, skew_period):
    """A row whose candidates crowd one bank past its capacity is flagged overflow, and its slab keeps a valid subset
    (in range, no duplicates, the reference's own scores, all >= T), across 4-, 8-, and 12-bank paths."""
    inp = make_inputs(
        heads, [(ctx_len, 64)], 1, seed=7, skew_bank=True, skew_period=skew_period
    )
    out = fp4_indexer_candidates(
        inp["q_fp4"],
        inp["q_sf"],
        inp["weights"],
        inp["kv_fp4"],
        inp["kv_sf"],
        inp["ks"],
        inp["ke"],
        2048,
    )
    torch.cuda.synchronize()
    assert bool(out.overflow.bool().any()), "no row flagged overflow"
    lens = (inp["ke"] - inp["ks"]).to(torch.int64)
    sel, scores, indices = candidates(out)
    assert not bool((sel & ((indices < 0) | (indices >= lens[:, None]))).any())
    srt = torch.where(sel, indices, torch.full_like(indices, -1)).sort(dim=1).values
    assert not bool(((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any())
    logits = reference_logits(inp)
    idx = indices.to(torch.int64).clamp(0, logits.shape[1] - 1)
    diff = torch.where(sel, logits.gather(1, idx) - scores, torch.zeros_like(scores))
    assert float(diff.abs().max()) == 0.0
    assert bool((~sel | (scores >= out.thresholds[:, None])).all())


@pytest.mark.parametrize(
    "heads,topk,ratio,requests",
    [
        (64, 1024, 4, [(262144, 96), (65536, 96), (4096, 64)]),
        (32, 512, 1, [(131072, 128), (40960, 128), (4096, 32)]),
        (32, 2048, 1, [(70000, 32), (32768, 32)]),
        (32, 512, 2, [(1048576, 128)]),
    ],
)
def test_fp4_indexer_topk(heads, topk, ratio, requests):
    """The fp4 indexer + bf16 top-k pair returns exactly the top-k of DeepGEMM's bf16 logits (any
    copies of the k-th value), offset by `out_offsets`, -1 past min(topk, len)."""
    inp = make_inputs(heads, requests, ratio, seed=heads + ratio + 1)
    ks, ke = inp["ks"], inp["ke"]
    out = fp4_indexer_topk(
        inp["q_fp4"],
        inp["q_sf"],
        inp["weights"],
        inp["kv_fp4"],
        inp["kv_sf"],
        ks,
        ke,
        topk,
        out_offsets=ks,
    )
    torch.cuda.synchronize()
    check_topk(inp, topk, out)


def test_fp4_indexer_h32_empty_block():
    """Empty 4-row blocks (ks == ke) mid-stream and at tail on the 32-head long-context path."""
    inp = make_inputs(32, [(70000, 16)], 1, seed=601)
    inp["ks"][4:8], inp["ke"][4:8] = 1000, 1000
    inp["ks"][12:16], inp["ke"][12:16] = 0, 0
    out = fp4_indexer_topk(
        inp["q_fp4"],
        inp["q_sf"],
        inp["weights"],
        inp["kv_fp4"],
        inp["kv_sf"],
        inp["ks"],
        inp["ke"],
        512,
        out_offsets=inp["ks"],
    )
    torch.cuda.synchronize()
    check_topk(inp, 512, out)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
