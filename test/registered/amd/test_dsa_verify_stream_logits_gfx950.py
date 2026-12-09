"""gfx950 page-streamed target-verify DSA logits (verify_stream_logits.cuh) against
AITER's verify kernel (the path it replaces) and an fp32 reference, at served shapes:
next_n draft rows per request, padded 5-token requests, contexts from 5 to 500K
tokens, a graph replayed with other lengths.  Technique: TokenSpeed #4245 (48e7944c), MIT."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

HEADS, D, PAGE, TOK_STRIDE = 32, 128, 64, 132
TOL = 2e-3


def _pool(pages, gen):
    """Index-K pages: 16x16 (token x dim) preshuffled e4m3fn K, then 64 ue8m0 fp32 scales."""
    k = (torch.randn(pages, PAGE, D, generator=gen, device="cuda") * 2).to(
        torch.float8_e4m3fn
    )
    # (tok, dim) -> (tok/16, dim/16, tok%16, dim%16), the served preshuffle
    shuf = (
        k.view(torch.uint8)
        .view(pages, 4, 16, 8, 16)
        .permute(0, 1, 3, 2, 4)
        .reshape(pages, PAGE * D)
    )
    exp = torch.randint(-8, 2, (pages, PAGE), generator=gen, device="cuda").float()
    scale = torch.pow(2.0, exp)
    raw = torch.cat(
        [shuf, scale.view(torch.uint8).view(pages, PAGE * 4)], dim=1
    ).contiguous()
    return raw, k.float(), scale


def _case(ctx, next_n, gen, width_pad=3):
    B = len(ctx)
    req_pages = [-(-c // PAGE) for c in ctx]
    width = max(req_pages) + width_pad
    total = sum(req_pages)
    raw, kf, ks = _pool(total + 1, gen)
    perm = (
        torch.randperm(total, generator=torch.Generator().manual_seed(total))
        .add(1)
        .int()
    )
    tables = torch.zeros(B, width, dtype=torch.int32)
    o = 0
    for b, n in enumerate(req_pages):
        tables[b, :n] = perm[o : o + n]
        o += n
    tables = tables.cuda().repeat_interleave(next_n, dim=0).contiguous()
    lens = torch.tensor(
        [max(c - (next_n - 1) + n, 1) for c in ctx for n in range(next_n)],
        dtype=torch.int32,
        device="cuda",
    )
    rows = B * next_n
    q = (torch.randn(rows, HEADS, D, generator=gen, device="cuda")).to(
        torch.float8_e4m3fn
    )
    w = torch.randn(rows, HEADS, generator=gen, device="cuda") * 0.1
    return dict(
        B=B,
        ctx=ctx,
        next_n=next_n,
        raw=raw,
        kf=kf,
        ks=ks,
        tables=tables,
        lens=lens,
        q=q,
        w=w,
        width=width,
    )


def _ref_row(c, r):
    L = int(c["lens"][r])
    pages = c["tables"][r, : -(-L // PAGE)].long()
    k = c["kf"][pages].reshape(-1, D)[:L]
    s = c["ks"][pages].reshape(-1)[:L]
    dots = c["q"][r].float() @ k.T  # [heads, L]
    return (dots.clamp_min(0) * c["w"][r].float()[:, None]).sum(0) * s


def _seam(c, lens=None):
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H

    rows = c["B"] * c["next_n"]
    kv = c["raw"].view(torch.float8_e4m3fn).view(-1, PAGE, 1, TOK_STRIDE)
    lens = c["lens"] if lens is None else lens
    return H._verify_stream_logits(
        c["q"],
        kv,
        c["w"],
        lens.view(-1, 1),
        c["tables"],
        c["width"] * PAGE,
        rows,
        c["next_n"],
    )


def _aiter(c):
    from sglang.kernels.ops.attention.dsa import aiter_paged_mqa_logits_verify

    rows = c["B"] * c["next_n"]
    kv = c["raw"].view(torch.float8_e4m3fn).view(-1, PAGE, 1, TOK_STRIDE)
    req_lens = c["lens"][c["next_n"] - 1 :: c["next_n"]].contiguous()
    return aiter_paged_mqa_logits_verify(
        c["q"],
        kv,
        c["w"],
        req_lens,
        c["tables"][:: c["next_n"]].contiguous(),
        c["width"] * PAGE,
        q_offset=rows,
        B=c["B"],
        next_n=c["next_n"],
        kv_block_size=PAGE,
    )


def _rel(a, b):
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-12)


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestVerifyStreamLogits(CustomTestCase):
    def _check(self, c, against_aiter=True):
        got = _seam(c)
        want = _aiter(c) if against_aiter else None
        torch.cuda.synchronize()
        rows = c["B"] * c["next_n"]
        self.assertEqual(tuple(got.shape), (rows, c["width"] * PAGE))
        for r in range(rows):
            L = int(c["lens"][r])
            ref = _ref_row(c, r)
            self.assertLessEqual(
                _rel(got[r, :L], ref), TOL, f"row {r} (len {L}) vs fp32"
            )
            # aiter bounds row n of a request by its last row's length - (next_n - 1) + n
            nn = c["next_n"]
            La = int(c["lens"][(r // nn) * nn + nn - 1]) - (nn - 1) + r % nn
            if want is not None and La > 0:
                self.assertLessEqual(
                    _rel(got[r, :La], want[r, :La]), TOL, f"row {r} (len {La}) vs aiter"
                )
        return got

    @torch.no_grad()
    def test_served_shapes(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        # 5 rows per request; padded 5-token requests; skewed contexts up to 500K
        ctxs = [
            [500_000, 5, 5, 130_001, 64, 65, 2049, 100_003, 5, 7, 33_000, 129],
            [5] * 9 + [94_000],
            [3000 + 997 * i for i in range(40)],
        ]
        for ctx in ctxs:
            with self.subTest(bs=len(ctx), ctx_max=max(ctx)):
                self._check(_case(ctx, 5, gen))

    @torch.no_grad()
    def test_next_n(self):
        gen = torch.Generator(device="cuda").manual_seed(1)
        for next_n in (2, 3, 4, 6):
            with self.subTest(next_n=next_n):
                self._check(
                    _case([5, 64, 65, 4100, 20_000, 7, 2049, 63, 129, 300], next_n, gen)
                )

    @torch.no_grad()
    def test_graph_replay_other_lengths(self):
        gen = torch.Generator(device="cuda").manual_seed(2)
        c = _case([60_000, 5, 12_345, 5, 70_000, 900, 5, 5, 40_000, 3], 5, gen)
        lens = c["lens"].clone()
        _seam(c, lens)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = _seam(c, lens)
        # shorter / longer lengths on the same table: the runs come from the device lens
        new = [
            max(int(x) - 5000, 1)
            if i % 3
            else min(int(x) + 40, (c["width"] - 1) * PAGE)
            for i, x in enumerate(c["lens"].tolist())
        ]
        lens.copy_(torch.tensor(new, dtype=torch.int32, device="cuda"))
        c2 = dict(c, lens=lens.clone())
        g.replay()
        torch.cuda.synchronize()
        eager = _seam(c2)
        torch.cuda.synchronize()
        for r in range(c["B"] * c["next_n"]):
            L = int(lens[r])
            self.assertTrue(torch.equal(out[r, :L], eager[r, :L]), f"row {r}")
            self.assertLessEqual(
                _rel(out[r, :L], _ref_row(c2, r)), TOL, f"row {r} vs fp32"
            )


if __name__ == "__main__":
    unittest.main()
