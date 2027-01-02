"""gfx950 target-verify top-2048 above the fused path (verify_topk.cuh: row-split
histogram + k_scatter, behind dsa_indexer_hip.verify_paged_topk) against top-k v2 on the
same logits and an fp32 reference, at served shapes (5 draft rows per request, padded
5-token requests, contexts 5 .. 500K), a threshold bin wider than the candidate buffer
(the exact refine-from-logits fallback), and a graph replayed with other lengths."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE, TOPK = 64, 2048


def _stream_case():
    from test_dsa_verify_stream_logits_gfx950 import _case  # same directory

    return _case


def _slots_to_pos(slots, table_row):
    """physical page_size=1 slots -> row positions (table pages are unique per row)."""
    inv = {int(p): i for i, p in enumerate(table_row.tolist())}
    return {inv[s // PAGE] * PAGE + s % PAGE for s in slots if s >= 0}


def _topk_args(c, lens=None):
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H

    rows = c["B"] * c["next_n"]
    kv = c["raw"].view(torch.float8_e4m3fn).view(-1, PAGE, 1, 132)
    lens = c["lens"] if lens is None else lens
    return H, (
        None,
        0,
        c["q"],
        kv,
        c["w"],
        lens.view(-1, 1),
        c["tables"],
        c["width"] * PAGE,
        rows,
        c["B"],
        c["next_n"],
        PAGE,
    )


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestVerifyTopK(CustomTestCase):
    def _check(self, c):
        from test_dsa_verify_stream_logits_gfx950 import _ref_row

        from sglang.kernels.ops.attention.dsv4.topk import (
            plan_topk_v2,
            topk_transform_paged_v2,
        )

        H, args = _topk_args(c)
        plan = plan_topk_v2(c["lens"])
        got = H.verify_paged_topk(*args, topk=TOPK, topk_plan=plan, row_lens=c["lens"])
        self.assertIsNotNone(
            H._VTOPK_WS.get(torch.cuda.current_device()), "split-row top-k did not run"
        )
        logits = H.verify_paged_mqa_logits(*args)
        want = torch.empty_like(got)
        topk_transform_paged_v2(logits, c["lens"], c["tables"], want, PAGE, plan)
        torch.cuda.synchronize()
        for r in range(got.shape[0]):
            L = int(c["lens"][r])
            g = got[r].tolist()
            gs = [s for s in g if s >= 0]
            self.assertEqual(len(gs), len(set(gs)), f"row {r}: duplicate slots")
            self.assertEqual(len(gs), min(L, TOPK), f"row {r}: count")
            self.assertTrue(all(s == -1 for s in g[len(gs) :]), f"row {r}: -1 padding")
            self.assertEqual(
                set(gs),
                {s for s in want[r].tolist() if s >= 0},
                f"row {r} (len {L}) vs top-k v2",
            )
            if L > TOPK and r % 7 == 0:
                ref = _ref_row(c, r)
                top = set(torch.topk(ref, TOPK).indices.tolist())
                pos = _slots_to_pos(gs, c["tables"][r])
                self.assertGreaterEqual(
                    len(pos & top) / TOPK, 0.999, f"row {r}: recall vs fp32"
                )
        return got

    @torch.no_grad()
    def test_served_shapes(self):
        _case = _stream_case()
        gen = torch.Generator(device="cuda").manual_seed(0)
        ctxs = [
            [500_000, 5, 5, 130_001, 64, 65, 2049, 100_003, 5, 7, 33_000, 129],
            [5] * 9 + [94_000],
            [3000 + 997 * i for i in range(40)],
        ]
        for ctx in ctxs:
            with self.subTest(bs=len(ctx), ctx_max=max(ctx)):
                self._check(_case(ctx, 5, gen))

    @torch.no_grad()
    def test_wide_threshold_bin(self):
        """More candidates in the threshold bin than the buffer holds: the exact
        refinement from the logits row must give torch.topk's set."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H

        ws = H._vtopk_workspace(torch.device("cuda", torch.cuda.current_device()))
        rows, width = 6, 40_000
        lens = torch.tensor(
            [40_000, 30_001, 2048, 5, 39_000, 12_000], dtype=torch.int32, device="cuda"
        )
        g = torch.Generator(device="cuda").manual_seed(3)
        logits = torch.full((rows, width), float("-inf"), device="cuda")
        for r in range(rows):
            L = int(lens[r])
            # distinct fp32 values that all round to one fp16 bin, plus a few clear winners
            v = 1.0 + torch.randperm(L, generator=g, device="cuda").float() * 2.4e-7
            nw = min(500, L)
            win = torch.randperm(L, generator=g, device="cuda")[:nw]
            v[win] = 4.0 + torch.arange(nw, device="cuda").float() * 1e-3
            logits[r, :L] = v
        pages = -(-width // PAGE)
        table = (
            torch.stack(
                [
                    torch.randperm(10 * pages, generator=g, device="cuda")[:pages]
                    for _ in range(rows)
                ]
            )
            .int()
            .contiguous()
        )
        out = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
        self.assertGreater(30_000, loader.VTOPK_CAP)
        ws["mod"].verify_topk(
            logits,
            lens,
            table,
            out,
            ws["ghist"][:rows],
            ws["cursor"][:rows],
            ws["cand_idx"][:rows],
            ws["cand_val"][:rows],
            loader.VTOPK_G,
            PAGE,
            loader.VTOPK_NCOPY,
        )
        torch.cuda.synchronize()
        self.assertEqual(
            int(ws["ghist"].abs().sum()), 0, "ghist must be zero after the call"
        )
        self.assertEqual(
            int(ws["cursor"].abs().sum()), 0, "cursor must be zero after the call"
        )
        for r in range(rows):
            L = int(lens[r])
            gs = [s for s in out[r].tolist() if s >= 0]
            pos = _slots_to_pos(gs, table[r])
            if L <= TOPK:
                self.assertEqual(pos, set(range(L)), f"row {r}")
            else:
                self.assertEqual(len(gs), TOPK, f"row {r}")
                self.assertEqual(
                    pos,
                    set(torch.topk(logits[r, :L], TOPK).indices.tolist()),
                    f"row {r}",
                )

    @torch.no_grad()
    def test_wide_threshold_bin_ties(self):
        """A threshold bin wider than the buffer whose 2048th score is tied many times
        over, with keys a few ulps above it in the same last radix round (one row also
        has keys settled by an earlier round): every key above the tied score must be
        selected, wherever it sits in the row (the ties are interchangeable, the keys
        above them are not)."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H

        ws = H._vtopk_workspace(torch.device("cuda", torch.cuda.current_device()))
        n_tie, n_hi, n_win, L = 12_000, 20, 500, 30_000
        self.assertGreater(n_tie, loader.VTOPK_CAP)
        g = torch.Generator(device="cuda").manual_seed(4)
        # 1.0 + k ulp, k = 1..n_hi: one fp16 bin with 1.0 and one 24-bit prefix
        hi = 1.0 + torch.arange(1, n_hi + 1, device="cuda").double() * 2.0**-23
        # 256..255 + n_hi ulp: same fp16 bin, emitted by an earlier radix round
        mid = 1.0 + torch.arange(256, 256 + n_hi, device="cuda").double() * 2.0**-23
        placements = {
            "keys above the ties last": (torch.arange(L - n_hi, L, device="cuda"), hi),
            "keys above the ties first": (torch.arange(n_hi, device="cuda"), hi),
            "keys above the ties spread": (
                torch.randperm(L, generator=g, device="cuda")[:n_hi],
                hi,
            ),
            "keys above the ties last, after an earlier round's": (
                torch.arange(L - 2 * n_hi, L, device="cuda"),
                torch.cat([mid, hi]),
            ),
        }
        rows = len(placements)
        lens = torch.full((rows,), L, dtype=torch.int32, device="cuda")
        logits = torch.empty((rows, L), device="cuda")
        his = []
        for r, (at, keys) in enumerate(placements.values()):
            # filler well below the bin, distinct
            v = 0.25 + torch.randperm(L, generator=g, device="cuda").float() * 1e-7
            rest = torch.ones(L, dtype=torch.bool, device="cuda")
            rest[at] = False
            free = rest.nonzero().flatten()  # ascending: the ties lead the row
            ties, win = free[:n_tie], free[n_tie : n_tie + n_win]
            v[ties] = 1.0
            v[win] = 4.0 + torch.arange(n_win, device="cuda").float() * 1e-3
            v[at] = keys.float()
            logits[r] = v
            his.append(set(at.tolist()))
        pages = -(-L // PAGE)
        table = (
            torch.stack(
                [
                    torch.randperm(10 * pages, generator=g, device="cuda")[:pages]
                    for _ in range(rows)
                ]
            )
            .int()
            .contiguous()
        )
        out = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
        ws["mod"].verify_topk(
            logits,
            lens,
            table,
            out,
            ws["ghist"][:rows],
            ws["cursor"][:rows],
            ws["cand_idx"][:rows],
            ws["cand_val"][:rows],
            loader.VTOPK_G,
            PAGE,
            loader.VTOPK_NCOPY,
        )
        torch.cuda.synchronize()
        self.assertEqual(
            int(ws["ghist"].abs().sum()), 0, "ghist must be zero after the call"
        )
        self.assertEqual(
            int(ws["cursor"].abs().sum()), 0, "cursor must be zero after the call"
        )
        for r, name in enumerate(placements):
            gs = [s for s in out[r].tolist() if s >= 0]
            self.assertEqual(len(gs), TOPK, name)
            self.assertEqual(len(set(gs)), TOPK, f"{name}: duplicate slots")
            pos = _slots_to_pos(gs, table[r])
            self.assertEqual(
                his[r] - pos, set(), f"{name}: keys above the ties dropped"
            )
            got = logits[r, sorted(pos)].sort(descending=True).values
            want = torch.topk(logits[r], TOPK).values
            self.assertTrue(torch.equal(got, want), f"{name}: selected scores")

    @torch.no_grad()
    def test_graph_replay_other_lengths(self):
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        _case = _stream_case()
        gen = torch.Generator(device="cuda").manual_seed(2)
        c = _case([60_000, 5, 12_345, 5, 70_000, 900, 5, 5, 40_000, 3], 5, gen)
        lens = c["lens"].clone()
        H, args = _topk_args(c, lens)
        plan = plan_topk_v2(lens)
        H.verify_paged_topk(*args, topk=TOPK, topk_plan=plan, row_lens=lens)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = H.verify_paged_topk(*args, topk=TOPK, topk_plan=plan, row_lens=lens)
        new = [
            max(int(x) - 5000, 1)
            if i % 3
            else min(int(x) + 40, (c["width"] - 1) * PAGE)
            for i, x in enumerate(c["lens"].tolist())
        ]
        lens.copy_(torch.tensor(new, dtype=torch.int32, device="cuda"))
        for _ in range(2):
            g.replay()
        torch.cuda.synchronize()
        c2 = dict(c, lens=lens.clone())
        _, args2 = _topk_args(c2)
        eager = H.verify_paged_topk(
            *args2, topk=TOPK, topk_plan=plan_topk_v2(c2["lens"]), row_lens=c2["lens"]
        )
        torch.cuda.synchronize()
        for r in range(out.shape[0]):
            self.assertEqual(set(out[r].tolist()), set(eager[r].tolist()), f"row {r}")


if __name__ == "__main__":
    unittest.main()
