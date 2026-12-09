"""Stress of the gfx950 target-verify path above the fused indexer's 48 rows
(verify_stream_logits.cuh + verify_topk.cuh, behind dsa_indexer_hip.verify_paged_topk)
at every new shape: 50 to 100 verify rows (10 to 20 requests x 5 draft rows) with
served context mixes, and the other shapes the path takes (2, 3, 4 and 6 draft rows
per request, up to 200 rows); GLM-5.3's indexer (32 heads x 128, top-2048), the
index-K pool as the server passes it (uint8, FP8 K + fp32 scales, 64-token pages).

Per shape the logits and the top-2048 are captured in one CUDA graph and replayed
REPLAYS times while another stream runs GEMMs on the same GPU.  The graph checks
every replay on the device: each long row's top-2048 is an exact top-2048 of the
eager logits (positions scoring exactly the 2048th value are interchangeable, so a
replay may pick other ones than the eager run; the count is printed), shorter rows
equal the eager slots bitwise, the logits on [0, len) equal the eager logits
bitwise, and the split top-k left its histogram and cursor workspace zeroed.  The eager result's
sets equal the old path's (AITER logits + top-k v2), except at positions whose logit
is the row's 2048th score within the two paths' logit difference (the logits are summed
in another order).  Negative control: with another
index-K pool copied in, every replay must count a mismatch on every long row; with
the pool restored, none."""

import unittest
from unittest import mock

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE, TOPK, TOK_STRIDE, NEXT_N = 64, 2048, 132, 5
REPLAYS = 5000
CHUNK = 25  # verify replays per launch of the competing graph (16 GEMMs)
NEG_REPLAYS = 50

# Context lengths per request (the last 5-token request pads the batch, as served),
# drawn from served decode steps at 20 and 16 concurrent requests.
SHAPES = {
    "rows50_c20": "448687 178508 1126 34085 139975 63555 132803 120553 45934 5",
    "rows60_c20": "260656 21843 30533 106247 71481 103226 130299 27695 81153 165303 "
    "12316 5",
    "rows70_c20": "640826 88613 1835 67946 121188 167627 83733 176674 145489 149397 "
    "30700 133271 31840 5",
    "rows80_c20": "59691 45217 92421 70667 77609 67546 147525 148219 25986 22298 "
    "203480 151595 112349 1362 704544 5",
    "rows90_c20": "101032 84009 124158 512203 145825 81522 177092 75130 134360 27676 "
    "514083 131275 59511 111531 26072 64565 88354 5",
    "rows100_c20": "62003 106650 71075 82875 146105 129070 1424 24236 81413 48484 "
    "17813 109499 36791 109848 96933 34895 110432 169698 84464 5",
    "rows50_c16": "71815 112530 150473 118603 152706 73951 66455 47281 71869 5",
    "rows60_c16": "11256 106856 95694 118559 62610 83152 42094 131134 32285 142783 "
    "80874 5",
    "rows70_c16": "18878 2233 656090 74603 95051 115379 119311 106545 115513 158648 "
    "176644 59269 64637 5",
    "rows80_c16": "32611 99883 105272 100047 444625 1081 72977 149166 146120 64795 "
    "207430 28340 102751 158015 30904 5",
}
# The path also takes 2, 3, 4 and 6 draft rows per request (next_n) and up to 200 rows
# (the largest verify graph): the smallest batch above 48 rows for each next_n, a
# 20-request batch, and the 200-row limit, with contexts taken from the lists above.
_SERVED = [int(v) for s in SHAPES.values() for v in s.split() if int(v) > 5]
OTHER_NEXT_N = {  # name: (next_n, requests)
    "rows50_n2": (2, 25),
    "rows80_n2": (2, 40),
    "rows51_n3": (3, 17),
    "rows60_n3": (3, 20),
    "rows52_n4": (4, 13),
    "rows80_n4": (4, 20),
    "rows54_n6": (6, 9),
    "rows120_n6": (6, 20),
    "rows200_n5": (5, 40),
}


def _other_ctx(i, requests):
    """requests - 1 served contexts (a different window per shape), then a 5-token pad."""
    return [_SERVED[(7 * i + k) % len(_SERVED)] for k in range(requests - 1)] + [5]


def _args(c, raw):
    """verify_paged_topk's positional arguments as Indexer._get_topk_paged builds
    them: the raw uint8 pool reshaped to [pages, 64, 1, 132], no dtype view."""
    return (
        None,
        0,
        c["q"],
        raw.view(raw.shape[0], PAGE, 1, TOK_STRIDE),
        c["w"],
        c["lens"].view(-1, 1),
        c["tables"],
        c["width"] * PAGE,
        c["B"] * c["next_n"],
        c["B"],
        c["next_n"],
        PAGE,
    )


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestVerifyStress(CustomTestCase):
    @torch.no_grad()
    def _stress(self, name, ctx, seed, next_n=NEXT_N):
        from test_dsa_verify_stream_logits_gfx950 import _case  # same directory

        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H

        dev = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device="cuda").manual_seed(seed)
        c = _case(ctx, next_n, gen)
        rows = c["B"] * next_n
        self.assertEqual(c["raw"].dtype, torch.uint8)
        raw = c["raw"]
        other = raw.clone()
        other[:, : PAGE * 128] = raw[:, : PAGE * 128][
            torch.randperm(raw.shape[0], generator=gen, device="cuda")
        ]
        lens = c["lens"]
        plan = plan_topk_v2(lens)
        args = _args(c, raw)
        a = args
        self.assertTrue(
            H._verify_stream_ok(a[2], a[3], a[4], a[8], a[9], a[10], a[11]),
            f"{name}: the page-streamed scorer refuses this shape",
        )

        # eager reference, and its sets against the old path on the same pool
        ref = H.verify_paged_topk(*args, topk=TOPK, topk_plan=plan, row_lens=lens)
        ref_logits = H.verify_paged_mqa_logits(*args).clone()
        ws = H._VTOPK_WS.get(dev.index)
        self.assertIsNotNone(ws, f"{name}: the split top-k did not run")
        with mock.patch.object(H, "_verify_stream_ok", lambda *x, **k: False):
            old = H.verify_paged_topk(*args, topk=TOPK, topk_plan=plan, row_lens=lens)
            old_logits = H.verify_paged_mqa_logits(*args).clone()
        torch.cuda.synchronize()
        long_rows = [r for r in range(rows) if int(lens[r]) > TOPK]
        self.assertGreater(len(long_rows), 0)
        tie_rows = 0
        for r in range(rows):
            L = int(lens[r])
            got = {s for s in ref[r].tolist() if s >= 0}
            self.assertEqual(len(got), min(L, TOPK), f"{name} row {r}")
            diff = got ^ {s for s in old[r].tolist() if s >= 0}
            if not diff:
                continue
            # a boundary tie: every differing position scores the 2048th value of
            # both paths, within the two paths' logit difference on this row
            ln, lo = ref_logits[r, :L].double(), old_logits[r, :L].double()
            tol = (ln - lo).abs().max().item()
            kn, ko = torch.topk(ln, TOPK).values[-1], torch.topk(lo, TOPK).values[-1]
            inv = {int(p): i for i, p in enumerate(c["tables"][r].tolist())}
            for s in diff:
                p = inv[s // PAGE] * PAGE + s % PAGE
                self.assertLessEqual(
                    max(abs(ln[p] - kn).item(), abs(lo[p] - ko).item()),
                    tol,
                    f"{name} row {r} (len {L}): position {p} differs from the old "
                    "path and is not a boundary tie",
                )
            tie_rows += 1
        ref_sorted = ref.sort(dim=1).values
        cols = torch.arange(ref_logits.shape[1], device="cuda")
        valid = cols[None, :] < lens[:rows, None]
        # A replay is exact when it is a top-2048 of the eager logits: every chosen
        # position scores at least the row's 2048th value and every position above
        # it is chosen.  Positions that score exactly the 2048th value are
        # interchangeable, so a replay may pick other ones than the eager run.
        long_mask = lens[:rows] > TOPK
        masked = torch.where(valid, ref_logits, torch.full_like(ref_logits, -1e30))
        kth = torch.topk(masked, min(TOPK, masked.shape[1]), dim=1).values[:, -1:]
        above = (masked > kth).sum(dim=1)
        # each row's own pages only (not the table's padding): a slot on a page
        # outside the row's table maps to -1 and fails the check
        npool = raw.shape[0]
        width = c["tables"].shape[1]
        used = torch.arange(width, device="cuda")[None, :] < (
            (lens[:rows, None] + PAGE - 1) // PAGE
        )
        inv = torch.full((rows, npool + 1), -1, dtype=torch.int64, device="cuda")
        inv.scatter_(
            1,
            torch.where(used, c["tables"][:rows].long(), npool),
            torch.arange(width, device="cuda").expand(rows, width).contiguous(),
        )
        inv[:, npool] = -1
        # rows with more positions at exactly the 2048th score than places left:
        # only these may choose other positions than the eager run
        tied = (masked == kth).sum(dim=1) > (TOPK - above)

        # one graph: the path, then the on-device comparison of this replay
        bad_topk = torch.zeros(rows, dtype=torch.int32, device="cuda")
        bad_exact = torch.zeros(rows, dtype=torch.int32, device="cuda")
        bad_logits = torch.zeros(rows, dtype=torch.int32, device="cuda")
        dirty = torch.zeros(1, dtype=torch.int32, device="cuda")
        count = torch.zeros(1, dtype=torch.int32, device="cuda")
        for _ in range(2):  # warm up outside capture
            H.verify_paged_topk(*args, topk=TOPK, topk_plan=plan, row_lens=lens)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = H.verify_paged_topk(*args, topk=TOPK, topk_plan=plan, row_lens=lens)
            lg = H.verify_paged_mqa_logits(*args)
            srt = out.sort(dim=1).values
            differ = (srt != ref_sorted).any(dim=1)
            slot = out.long().clamp(min=0)
            page_idx = inv.gather(1, slot // PAGE)
            pos = page_idx * PAGE + slot % PAGE
            v = ref_logits.gather(1, pos.clamp(0, ref_logits.shape[1] - 1))
            chosen = out >= 0
            in_row = (page_idx >= 0) & (pos < lens[:rows, None])
            dup = ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any(dim=1)
            exact = (
                chosen.all(dim=1)
                & (in_row | ~chosen).all(dim=1)
                & ((v >= kth) | ~chosen).all(dim=1)
                & (((v > kth) & chosen).sum(dim=1) == above)
                & ~dup
                & (~differ | tied)
            )
            bad_exact.add_(torch.where(long_mask, ~exact, differ).int())
            bad_topk.add_(differ.int())
            bad_logits.add_(((lg != ref_logits) & valid).any(dim=1).int())
            dirty.add_(
                (ws["ghist"][:rows] != 0).any().int()
                + (ws["cursor"][:rows] != 0).any().int()
            )
            count.add_(1)

        # competing stream: bf16 GEMMs, replayed beside each chunk of verify replays
        side = torch.cuda.Stream()
        x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        y = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        z = torch.empty_like(x)
        side.wait_stream(torch.cuda.current_stream())
        gc = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            torch.matmul(x, y, out=z)
            torch.cuda.synchronize()
            with torch.cuda.graph(gc, stream=side):
                for _ in range(16):
                    torch.matmul(x, y, out=z)
        torch.cuda.synchronize()
        ev = {k: torch.cuda.Event(enable_timing=True) for k in ("m0", "m1", "s0", "s1")}
        main = torch.cuda.current_stream()
        ev["m0"].record(main)
        for k in range(REPLAYS // CHUNK):
            # paced: each chunk's GEMMs start when the main stream reaches it
            go = torch.cuda.Event()
            go.record(main)
            side.wait_event(go)
            if k == 0:
                ev["s0"].record(side)  # the competing GEMMs' start
            with torch.cuda.stream(side):
                gc.replay()
            for _ in range(CHUNK):
                g.replay()
        ev["m1"].record(main)
        ev["s1"].record(side)
        torch.cuda.synchronize()
        n = int(count)
        overlap = min(ev["m0"].elapsed_time(ev["m1"]), ev["m0"].elapsed_time(ev["s1"]))
        overlap -= max(0.0, ev["m0"].elapsed_time(ev["s0"]))
        span = ev["m0"].elapsed_time(ev["m1"])
        swaps = {r: int(bad_topk[r]) for r in range(rows) if int(bad_topk[r])}
        print(
            f"{name}: rows {rows}, replays {n}, mismatched replays (top-k) "
            f"{int(bad_exact.sum())}, (logits) {int(bad_logits.sum())}, dirty "
            f"workspace {int(dirty)}, replay span {span:.1f} ms, competing GEMMs "
            f"within the replay window {overlap:.1f} ms, boundary-tie rows vs old path {tie_rows}, "
            f"replays choosing other 2048th-score positions than eager {swaps}",
            flush=True,
        )
        self.assertEqual(n, REPLAYS)
        self.assertEqual(int(bad_exact.sum()), 0, f"{name}: top-k mismatches")
        self.assertEqual(int(bad_logits.sum()), 0, f"{name}: logits mismatches")
        self.assertEqual(int(dirty), 0, f"{name}: workspace not zeroed")
        # the competing GEMMs ran within the replay window: their window [s0, s1]
        # intersects the replays' [m0, m1] (the overlap is printed)
        self.assertGreater(
            ev["m0"].elapsed_time(ev["s1"]), 0.0, f"{name}: GEMMs ended first"
        )
        self.assertGreater(
            ev["s0"].elapsed_time(ev["m1"]), 0.0, f"{name}: GEMMs started after"
        )

        # negative control: another pool must be caught on every replay of every
        # long row; short rows emit every position, so their sets cannot change
        saved = raw.clone()
        raw.copy_(other)
        for _ in range(NEG_REPLAYS):
            g.replay()
        torch.cuda.synchronize()
        neg = bad_exact.clone()
        for r in range(rows):
            want = NEG_REPLAYS if r in long_rows else 0
            self.assertEqual(int(neg[r]), want, f"{name} row {r}: negative control")
        raw.copy_(saved)
        for _ in range(NEG_REPLAYS):
            g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(bad_exact, neg), f"{name}: restored pool")
        self.assertEqual(int(dirty), 0, f"{name}: workspace not zeroed")
        print(
            f"{name}: negative control caught {len(long_rows)} of {len(long_rows)} "
            f"long rows on all {NEG_REPLAYS} replays; restored pool clean",
            flush=True,
        )
        del g, gc

    def test_stress_new_shapes(self):
        for i, (name, ctx) in enumerate(SHAPES.items()):
            with self.subTest(shape=name):
                self._stress(name, [int(v) for v in ctx.split()], 100 + i)
                torch.cuda.empty_cache()

    def test_stress_other_next_n(self):
        for i, (name, (next_n, requests)) in enumerate(OTHER_NEXT_N.items()):
            with self.subTest(shape=name):
                self._stress(name, _other_ctx(i, requests), 200 + i, next_n)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
