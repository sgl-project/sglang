"""fp4_paged_mqa_topk (gfx950): the FP4 DSA indexer's scorer, which also bins its
scores, and the top-2048 + page_table_1 transform that selects from those bins,
against AITER FlyDSL's logits bit for bit and torch.topk's set over them."""

import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: raw gfx950 wave64 kernels, checked against AITER FlyDSL
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

TOPK = 2048
PAGE = 64
HEADS = 32
# the longest row, as wide as the srt workspace makes the candidate buffers
MAX_COLS = (1 << 20) + 4 * PAGE


def _skip_reason():
    if not is_hip():
        return "ROCm-only kernel"
    if not torch.cuda.is_available():
        return "no GPU"
    arch = str(torch.cuda.get_device_properties(0).gcnArchName).split(":")[0]
    if arch != "gfx950":
        return f"gfx950-only kernel, got {arch}"
    try:
        from aiter.ops.flydsl.kernels.mqa_logits import (  # noqa: F401
            pa_mqa_logits_fp4_rowgroup,
        )
    except ImportError as e:
        return f"no AITER FlyDSL reference: {e}"
    return None


SKIP = _skip_reason()


def _case(rows_per_seq, seq_lens, seed, same_keys=False):
    """Requests whose last row is seq_lens[s] keys long, each row one key
    shorter than the next, over pages in random order."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    g = torch.Generator(device="cuda").manual_seed(seed)
    seqs, rows = len(seq_lens), len(seq_lens) * rows_per_seq
    # wider than any request, as the decode graphs' tables are
    cols = -(-max(seq_lens) // PAGE) + 2
    total = seqs * cols + 3

    def rand_bytes(*shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    payload = rand_bytes(total, 4096)
    scale = rand_bytes(total, 256, low=118, high=131)
    if same_keys:
        payload.view(total, 4, PAGE, 16)[:] = payload.view(total, 4, PAGE, 16)[
            :1, :, :1
        ]
        scale.view(total, 4, PAGE)[:] = scale.view(total, 4, PAGE)[:1, :, :1]
    perm = torch.randperm(total, device="cuda", generator=g)[: seqs * cols]
    lens = [n - rows_per_seq + 1 + i for n in seq_lens for i in range(rows_per_seq)]
    return dict(
        query=fp4_index_hip.Fp4IndexQuery(
            payload=rand_bytes(rows, HEADS, 64),
            scale=rand_bytes(rows, 1, 4, 16, 4, low=118, high=131),
        ),
        weights=torch.randn(rows, HEADS, device="cuda", generator=g) * 0.05,
        payload=payload,
        scale=scale,
        tables=perm.view(seqs, cols).to(torch.int32),
        starts=torch.arange(
            0, rows + 1, rows_per_seq, dtype=torch.int32, device="cuda"
        ),
        lengths=torch.tensor(lens, dtype=torch.int32, device="cuda"),
        width=cols * PAGE,
        rows_per_seq=rows_per_seq,
    )


def _flydsl_logits(c):
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    return fp4_index_hip.fp4_paged_mqa_logits(
        c["query"],
        c["weights"],
        c["payload"],
        c["scale"],
        c["tables"],
        c["starts"],
        c["lengths"],
        c["width"],
    )


def _slot_table(rows, width, seed):
    """Row-distinct slot tables, so a slot names its row and position."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.randperm(rows * width, device="cuda", generator=g)
    return perm.to(torch.int32).view(rows, width)


def _order_bins(x, hist_bits):
    """topk_select.cuh's order_key16(x) >> (16 - hist_bits)."""
    h = x.half().view(torch.int16).int() & 0xFFFF
    key = torch.where(h & 0x8000 != 0, ~h & 0xFFFF, h | 0x8000)
    return key >> (16 - hist_bits)


@unittest.skipIf(SKIP is not None, SKIP or "")
class TestFp4PagedMqaTopkGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits, loader, topk

        # on gfx950 a build failure fails the suite rather than skipping it
        loader.fp4_logits_module()
        loader.topk_select_module(loader.FP4_LOGITS_HIST_BITS)
        cls.fp4_logits, cls.loader, cls.topk = fp4_logits, loader, topk
        rows = 16
        cls.ghist = torch.zeros(
            (rows, fp4_logits.hist_stride()), dtype=torch.int32, device="cuda"
        )
        cls.cursor = torch.zeros((rows, 32), dtype=torch.int32, device="cuda")
        cls.cand_idx = torch.empty((rows, MAX_COLS), dtype=torch.int32, device="cuda")
        cls.cand_val = torch.empty((rows, MAX_COLS), dtype=torch.float32, device="cuda")

    def _assert_workspace_zero(self):
        # zero in, zero out: a stale count corrupts the next call
        torch.cuda.synchronize()
        self.assertEqual(int(self.ghist.count_nonzero()), 0)
        self.assertEqual(int(self.cursor.count_nonzero()), 0)

    def _topk(self, c, page_table_1):
        return self.fp4_logits.fp4_paged_mqa_topk(
            c["query"],
            c["weights"],
            c["payload"],
            c["scale"],
            c["tables"],
            c["starts"],
            c["lengths"],
            c["width"],
            page_table_1,
            self.ghist,
            self.cursor,
            self.cand_idx,
            self.cand_val,
        )

    def _check_set(self, logits, lengths, page_table, out):
        """Every key above the 2048th largest value, then keys equal to it up to
        2048; rows up to 2048 long exactly their positions; -1 after."""
        slots = page_table.reshape(-1).long()
        # a slot's index in the table, and -1 (the last entry) for any other
        inverse = torch.full((int(slots.max()) + 2,), -1, device="cuda")
        inverse[slots] = torch.arange(slots.numel(), device="cuda")
        width = page_table.shape[1]
        for r, n in enumerate(lengths.tolist()):
            k = min(TOPK, n)
            got = out[r]
            self.assertTrue(bool((got[k:] == -1).all()), f"row {r}: padding")
            idx = got[:k].long()
            flat = inverse[torch.where((idx >= 0) & (idx < inverse.numel()), idx, -1)]
            self.assertTrue(bool((flat // width == r).all()), f"row {r}: table row")
            pos = flat % width
            self.assertEqual(int(pos.unique().numel()), k, f"row {r}: repeats")
            self.assertTrue(bool((pos < n).all()), f"row {r}: past its length")
            if n <= TOPK:
                continue
            row = logits[r, :n]
            kth = torch.topk(row, TOPK).values[-1]
            sel = row[pos]
            self.assertTrue(bool((sel >= kth).all()), f"row {r}: below the 2048th")
            self.assertEqual(
                int((sel > kth).sum()), int((row > kth).sum()), f"row {r}: a larger key"
            )

    def test_logits_and_histogram_match_flydsl(self):
        """Rows longer than 2048 match FlyDSL bit for bit and bin every key; the
        top-k never reads a shorter row, so it is neither scored nor binned."""
        hist_bits = self.loader.FP4_LOGITS_HIST_BITS
        bins = 1 << hist_bits
        copies = self.fp4_logits.HIST_COPIES
        cases = [
            # a c1 verify request, two, mixed short and long rows, decode rows, a
            # row at the maximum context, all rows short, and rows 2045..2052
            (8, [366_000]),
            (8, [397_000, 120_000]),
            (4, [300_000, 70_000, 2_000, 2_051]),
            (1, [100_000]),
            (8, [1 << 20]),
            (8, [2_000]),
            (8, [2_052]),
        ]
        for seed, (rows_per_seq, seq_lens) in enumerate(cases):
            c = _case(rows_per_seq, seq_lens, seed)
            rows = c["lengths"].numel()
            ref = _flydsl_logits(c)
            logits = torch.full((rows, c["width"]), float("nan"), device="cuda")
            self.loader.fp4_logits_module().fp4_logits_hist(
                c["query"].payload,
                c["query"].scale.view(rows, -1),
                c["weights"],
                c["payload"],
                c["scale"],
                c["tables"],
                c["starts"],
                c["lengths"],
                logits,
                self.ghist[:rows],
                c["width"],
                rows_per_seq,
                max(1, self.fp4_logits.SCORER_BLOCKS // len(seq_lens)),
            )
            hist = self.ghist[:rows].view(rows, copies, bins + 64).sum(1)
            for r, n in enumerate(c["lengths"].tolist()):
                want = torch.zeros(bins, dtype=torch.int64, device="cuda")
                if n > TOPK:
                    self.assertTrue(
                        torch.equal(
                            logits[r, :n].view(torch.int32),
                            ref[r, :n].view(torch.int32),
                        ),
                        f"case {seed} row {r}: logits differ from FlyDSL",
                    )
                    want = torch.bincount(
                        _order_bins(ref[r, :n], hist_bits), minlength=bins
                    )
                else:
                    self.assertTrue(
                        bool(logits[r].isnan().all()), f"case {seed} row {r}: scored"
                    )
                self.assertTrue(
                    torch.equal(hist[r, :bins].long(), want),
                    f"case {seed} row {r}: bins",
                )
                self.assertTrue(
                    torch.equal(hist[r, bins:].long(), want.view(64, -1).sum(1)),
                    f"case {seed} row {r}: coarse summary",
                )
            self.ghist.zero_()

    def test_topk_is_the_torch_topk_set_and_topk_from_logits(self):
        cases = [
            (8, [366_000]),
            (8, [397_000, 120_000]),
            # rows up to 2048 long emit every position and leave their bins alone
            (8, [2_051]),
            (8, [1_500, 300_000]),
            (8, [1 << 20]),
        ]
        hist12 = torch.zeros(
            (16, self.topk.hist_stride()), dtype=torch.int32, device="cuda"
        )
        for seed, (rows_per_seq, seq_lens) in enumerate(cases):
            c = _case(rows_per_seq, seq_lens, seed)
            rows = c["lengths"].numel()
            page_table_1 = _slot_table(rows, c["width"], seed)
            out = self._topk(c, page_table_1)
            self._assert_workspace_zero()
            ref = _flydsl_logits(c)
            self._check_set(ref, c["lengths"], page_table_1, out)
            legacy = self.topk.topk_from_logits(
                ref,
                c["lengths"],
                page_table_1,
                hist12,
                self.cursor,
                self.cand_idx,
                self.cand_val,
                # srt's blocks a row
                64 if rows <= 8 else 32,
            )
            self._check_set(ref, c["lengths"], page_table_1, legacy)
            for r, n in enumerate(c["lengths"].tolist()):
                if n > TOPK:
                    top = torch.topk(ref[r, :n], TOPK + 1).values
                    if top[-2] == top[-1]:
                        # which keys equal to the 2048th value fill the row is
                        # not defined; both sets were checked against torch.topk
                        continue
                self.assertTrue(
                    torch.equal(out[r].sort().values, legacy[r].sort().values),
                    f"case {seed} row {r}: differs from topk_from_logits",
                )

    def test_page_table_view_bounds_scoring_and_selection(self):
        """page_table_1 sliced from a wider table: the scorer bins and the top-k
        selects only the keys below its width, not its row stride, and the two
        agree (a key binned but never read would leave the histogram dirty)."""
        c = _case(8, [200_000, 150_000], 25)
        rows = c["lengths"].numel()
        cut = 120_000
        page_table_1 = _slot_table(rows, c["width"], 25)[:, :cut]
        out = self._topk(c, page_table_1)
        self._assert_workspace_zero()
        self._check_set(
            _flydsl_logits(c)[:, :cut], c["lengths"].clamp(max=cut), page_table_1, out
        )

    def test_all_keys_equal(self):
        """Every key of a row ties: the threshold bin holds the whole row."""
        c = _case(8, [200_000, 90_000], 21, same_keys=True)
        rows = c["lengths"].numel()
        page_table_1 = _slot_table(rows, c["width"], 21)
        out = self._topk(c, page_table_1)
        self._assert_workspace_zero()
        self._check_set(_flydsl_logits(c), c["lengths"], page_table_1, out)

    def test_takes_exactly_what_the_kernel_scores(self):
        """srt dispatches by takes(): 16-, 48- and 64-head queries and weights off
        16 bytes, which the launcher rejects, go to FlyDSL instead."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip

        c = _case(8, [5_000], 41)
        page_table_1 = _slot_table(8, c["width"], 41)
        misaligned = torch.zeros(8 * HEADS + 1, device="cuda")[1:].view(8, HEADS)
        cases = [(h, torch.zeros(8, h, device="cuda")) for h in (16, 32, 48, 64)]
        for heads, weights in cases + [(HEADS, misaligned)]:
            c["query"] = fp4_index_hip.Fp4IndexQuery(
                payload=torch.zeros(8, heads, 64, dtype=torch.uint8, device="cuda"),
                scale=c["query"].scale,
            )
            c["weights"] = weights
            takes = self.fp4_logits.takes(c["query"], weights)
            self.assertEqual(takes, heads == HEADS and weights is not misaligned)
            if takes:
                self._topk(c, page_table_1)
            else:
                with self.assertRaisesRegex(RuntimeError, "Tensor match failed"):
                    self._topk(c, page_table_1)
        self._assert_workspace_zero()

    def test_crowded_threshold_bin_selects_the_torch_topk_set(self):
        """Over 2048 distinct keys in the threshold bin, as one layer's decode
        scores cluster: a second launch splits the bin on the next key bits, so
        its refinement stays in LDS."""
        hist_bits = self.loader.FP4_LOGITS_HIST_BITS
        bins = 1 << hist_bits
        lens = [337_128 - 7 + i for i in range(8)]
        rows, width = len(lens), max(lens)
        torch.manual_seed(13)
        logits = torch.randn(rows, width, device="cuda")
        # a 10-bit bin of [64, 128) holds ~21K keys, a sub-bin ~1.3K; odd rows do
        # not split
        logits[0::2] = 64.0 + 64.0 * torch.rand(rows // 2, width, device="cuda")
        lengths = torch.tensor(lens, dtype=torch.int32, device="cuda")
        page_table_1 = _slot_table(rows, width, 13)
        # without its coarse summary the threshold comes from the flat bins
        for summary in (True, False):
            # the scorer's bins, all in the first of a row's copies
            hist = self.ghist[:rows].view(rows, self.fp4_logits.HIST_COPIES, bins + 64)
            for r, n in enumerate(lens):
                cnt = torch.bincount(
                    _order_bins(logits[r, :n], hist_bits), minlength=bins
                )
                hist[r, 0, :bins] = cnt.int()
                if summary:
                    hist[r, 0, bins:] = cnt.view(64, -1).sum(1).int()
            out = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
            self.loader.topk_select_module(hist_bits).topk_transform(
                logits,
                lengths,
                page_table_1,
                out,
                self.ghist[:rows],
                self.cursor[:rows],
                self.cand_idx[:rows],
                self.cand_val[:rows],
                self.fp4_logits.TOPK_BLOCKS_PER_ROW,
                1,
            )
            self._assert_workspace_zero()
            self._check_set(logits, lengths, page_table_1, out)

    def test_replays_over_crowded_short_and_long_rows_without_clearing_scratch(self):
        """One captured graph replayed over all-tied (crowded), mixed short and
        long, and long rows in turn, its scratch never cleared: every replay
        leaves the histograms and cursor zero and selects the torch.topk set."""
        seq_lens = [250_000, 180_000]
        c = _case(8, seq_lens, 33)
        rows = c["lengths"].numel()
        page_table_1 = _slot_table(rows, c["width"], 33)
        self._topk(c, page_table_1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._topk(c, page_table_1)
        sources = [
            _case(8, seq_lens, 34, same_keys=True),
            _case(8, seq_lens, 35),
            _case(8, seq_lens, 36),
        ]
        for step in range(6):
            src = sources[step % 3]
            for name in ("payload", "scale", "weights", "tables", "lengths"):
                c[name].copy_(src[name])
            c["query"].payload.copy_(src["query"].payload)
            c["query"].scale.copy_(src["query"].scale)
            if step % 3 == 1:
                # every other row at most 2048 keys long
                c["lengths"][::2] = torch.arange(1, rows + 1, 2, device="cuda") * 400
            graph.replay()
            self._assert_workspace_zero()
            self._check_set(_flydsl_logits(c), c["lengths"], page_table_1, out)

    def test_graph_replay_matches_eager(self):
        c = _case(8, [250_000, 180_000], 31)
        rows = c["lengths"].numel()
        page_table_1 = _slot_table(rows, c["width"], 31)
        self._topk(c, page_table_1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = self._topk(c, page_table_1)
        c["query"].payload.random_(0, 256)
        c["weights"].normal_(0, 0.05)
        c["lengths"].sub_(70_000)
        graph.replay()
        eager = self._topk(c, page_table_1)
        self._assert_workspace_zero()
        ref_logits = _flydsl_logits(c)
        self._check_set(ref_logits, c["lengths"], page_table_1, captured)
        self._check_set(ref_logits, c["lengths"], page_table_1, eager)

    def test_flydsl_logits_then_selector_on_the_batches_the_scorer_declines(self):
        """What fp4_decode_topk runs for several requests and for 17..32 rows: FlyDSL's
        logits, then topk_from_logits with the dispatch's blocks a row (16 above 16
        rows), on mixed lengths and one crowded threshold bin, over scratch that is
        reused and must come back zero."""
        rows_cap = 32
        ghist = torch.zeros(
            (rows_cap, self.topk.hist_stride()), dtype=torch.int32, device="cuda"
        )
        cursor = torch.zeros((rows_cap, 32), dtype=torch.int32, device="cuda")
        cand_idx = torch.empty((rows_cap, MAX_COLS), dtype=torch.int32, device="cuda")
        cand_val = torch.empty((rows_cap, MAX_COLS), dtype=torch.float32, device="cuda")
        cases = [
            # four verify requests of mixed lengths: 32 rows
            (8, [300_000, 70_000, 2_000, 2_051], False),
            (8, [100_000] * 4, False),
            # a crowded bin: every key of a page is the same
            (8, [100_000] * 4, True),
            # twenty decode requests: 20 rows
            (1, [100_000, 70_000, 366_000, 2_050] * 5, False),
        ]
        for seed, (rows_per_seq, seq_lens, same_keys) in enumerate(cases):
            c = _case(rows_per_seq, seq_lens, 70 + seed, same_keys=same_keys)
            rows = c["lengths"].numel()
            self.assertGreater(rows, 16)
            blocks = 64 if rows <= 8 else (32 if rows <= 16 else 16)
            page_table_1 = _slot_table(rows, c["width"], 70 + seed)
            for step in range(3):
                if step:
                    # new queries and lengths over the scratch the last step used
                    c["query"].payload.random_(0, 256)
                    c["weights"].normal_(0, 0.05)
                    c["lengths"].sub_(997 * step).clamp_(min=1)
                logits = _flydsl_logits(c)
                out = self.topk.topk_from_logits(
                    logits,
                    c["lengths"],
                    page_table_1,
                    ghist[:rows],
                    cursor[:rows],
                    cand_idx[:rows],
                    cand_val[:rows],
                    blocks,
                )
                torch.cuda.synchronize()
                self.assertEqual(int(ghist.count_nonzero()), 0)
                self.assertEqual(int(cursor.count_nonzero()), 0)
                self._check_set(logits, c["lengths"], page_table_1, out)

    def test_out_must_hold_exactly_the_rows(self):
        """The result is [rows, 2048]: a larger out would come back with rows the
        kernel never wrote, so it is refused."""
        c = _case(1, [4096], 9)
        page_table_1 = _slot_table(1, c["width"], 9)
        with self.assertRaisesRegex(ValueError, "out must be"):
            self.fp4_logits.fp4_paged_mqa_topk(
                c["query"],
                c["weights"],
                c["payload"],
                c["scale"],
                c["tables"],
                c["starts"],
                c["lengths"],
                c["width"],
                page_table_1,
                self.ghist,
                self.cursor,
                self.cand_idx,
                self.cand_val,
                out=torch.full((8, TOPK), -7, dtype=torch.int32, device="cuda"),
            )

    def test_c4_4x8_and_decode_1x1_4x1_parity(self):
        """Specialized RW={1,8} and c4 (4x8) batches match FlyDSL logits and top-k oracle."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits

        for rows_per_seq, seq_lens, seed in (
            (1, [4096], 41),
            (1, [4096, 12000, 1500, 16384], 42),
            (8, [8192, 2048, 16384, 5000], 43),
        ):
            c = _case(rows_per_seq, seq_lens, seed)
            rows = c["lengths"].numel()
            page_table_1 = _slot_table(rows, c["width"], seed)
            ghist = torch.zeros(
                (rows, fp4_logits.hist_stride()), dtype=torch.int32, device="cuda"
            )
            cursor = torch.zeros((rows, 32), dtype=torch.int32, device="cuda")
            cand_idx = torch.empty(
                (rows, max(c["width"], 2048)), dtype=torch.int32, device="cuda"
            )
            cand_val = torch.empty(
                (rows, max(c["width"], 2048)), dtype=torch.float32, device="cuda"
            )
            padded = torch.full((rows + 2, 2048), -7, dtype=torch.int32, device="cuda")
            out_slice = padded[:rows]
            out = fp4_logits.fp4_paged_mqa_topk(
                c["query"],
                c["weights"],
                c["payload"],
                c["scale"],
                c["tables"],
                c["starts"],
                c["lengths"],
                c["width"],
                page_table_1,
                ghist,
                cursor,
                cand_idx,
                cand_val,
                out=out_slice,
            )
            self.assertIs(out, out_slice)
            self.assertEqual(out.data_ptr(), padded.data_ptr())
            self.assertTrue((padded[rows:] == -7).all())
            self.assertTrue((ghist == 0).all() and (cursor == 0).all())
            self._check_set(_flydsl_logits(c), c["lengths"], page_table_1, out)


if __name__ == "__main__":
    unittest.main()
