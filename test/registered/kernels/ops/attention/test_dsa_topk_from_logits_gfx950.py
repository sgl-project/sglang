"""topk_from_logits (gfx950): the top-2048 + page_table_1 transform of the FP4 DSA
indexer's decode / verify logits, against torch.topk's set and the legacy fused
kernel it replaces."""

import itertools
import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: raw gfx950 wave64 kernel
register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

TOPK = 2048
# cand_idx/cand_val are as wide as the widest row, as the srt workspace makes them
MAX_COLS = 1 << 20


def _skip_reason():
    if not is_hip():
        return "ROCm-only kernel"
    if not torch.cuda.is_available():
        return "no GPU"
    arch = str(torch.cuda.get_device_properties(0).gcnArchName).split(":")[0]
    if arch != "gfx950":
        return f"gfx950-only kernel, got {arch}"
    return None


SKIP = _skip_reason()


@unittest.skipIf(SKIP is not None, SKIP or "")
class TestTopkFromLogitsGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader, topk

        # on gfx950 a build failure fails the suite rather than skipping it
        loader.topk_select_module()
        cls.topk = topk
        rows = 16
        cls.ghist = torch.zeros(
            (rows, topk.hist_stride()), dtype=torch.int32, device="cuda"
        )
        cls.cursor = torch.zeros((rows, 32), dtype=torch.int32, device="cuda")
        cls.cand_idx = torch.empty((rows, MAX_COLS), dtype=torch.int32, device="cuda")
        cls.cand_val = torch.empty((rows, MAX_COLS), dtype=torch.float32, device="cuda")

    def _run(self, logits, lengths, page_table, blocks_per_row=32, out=None):
        out = self.topk.topk_from_logits(
            logits,
            lengths,
            page_table,
            self.ghist,
            self.cursor,
            self.cand_idx,
            self.cand_val,
            blocks_per_row,
            out=out,
        )
        torch.cuda.synchronize()
        # zero in, zero out: a stale count corrupts the next call
        self.assertEqual(int(self.ghist.count_nonzero()), 0)
        self.assertEqual(int(self.cursor.count_nonzero()), 0)
        return out

    @staticmethod
    def _tables(rows, width, seed):
        """Row-distinct slot tables, so a slot names its row and position."""
        g = torch.Generator(device="cuda").manual_seed(seed)
        perm = torch.randperm(rows * width, device="cuda", generator=g)
        return perm.to(torch.int32).view(rows, width)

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

    def test_long_rows_select_torch_topk_set_and_legacy_slots(self):
        from sgl_kernel import fast_topk_transform_fused

        cases = [
            # one c1 verify request, then two, then one row at the maximum context
            [366_000 - 7 + i for i in range(8)],
            [397_000 - 7 + i for i in range(8)] + [120_000 - 7 + i for i in range(8)],
            [MAX_COLS],
        ]
        for (seed, lens), fp16 in itertools.product(enumerate(cases), (False, True)):
            rows = len(lens)
            width = max(lens)
            torch.manual_seed(seed)
            logits = torch.randn(rows, width, device="cuda")
            if fp16:
                # fp16 values: keys equal to the 2048th value straddle the cutoff
                logits = logits.half().float()
            lengths = torch.tensor(lens, dtype=torch.int32, device="cuda")
            for r, n in enumerate(lens):
                # past a row's length: never read, so never selected
                logits[r, n:] = float("inf")
            tables = self._tables(rows, width, seed)
            for blocks_per_row in (32, 64):
                out = self._run(logits, lengths, tables, blocks_per_row)
                self._check_set(logits, lengths, tables, out)
            legacy = fast_topk_transform_fused(
                score=logits,
                lengths=lengths,
                page_table_size_1=tables,
                cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
                topk=TOPK,
                row_starts=None,
            )
            self._check_set(logits, lengths, tables, legacy)
            # Which keys equal to the 2048th value fill a row is not defined:
            # legacy takes them in arrival order, a different subset run to run.
            # Rows without such a tie must match it slot for slot.
            for r, n in enumerate(lens):
                top = torch.topk(logits[r, :n], TOPK + 1).values
                if top[-2] != top[-1]:
                    self.assertTrue(
                        torch.equal(out[r].sort().values, legacy[r].sort().values),
                        f"case {seed} fp16 {fp16} row {r}: differs from legacy",
                    )

    def test_short_rows_emit_every_position(self):
        lens = [0, 1, 2047, 2048, 2049, 70_000]
        rows, width = len(lens), max(lens)
        logits = torch.randn(rows, width, device="cuda")
        lengths = torch.tensor(lens, dtype=torch.int32, device="cuda")
        tables = self._tables(rows, width, 7)
        out = self._run(logits, lengths, tables)
        self._check_set(logits, lengths, tables, out)

    def test_threshold_ties_never_displace_a_larger_key(self):
        """Over 2048 keys in the threshold's fp16 bin take the global radix
        refine; its last round emitted the keys equal to the 2048th value in the
        same pass as the larger ones, so a tie could take a larger key's slot."""
        rows, n = 4, 300_000
        torch.manual_seed(3)
        clustered = 1.0 + torch.rand(rows, n, device="cuda") * 1e-3
        integers = torch.randint(0, 7, (rows, n), device="cuda").float()
        lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
        tables = self._tables(rows, n, 3)
        for logits in (clustered, integers):
            out = self._run(logits, lengths, tables)
            self._check_set(logits, lengths, tables, out)

    def test_crowded_threshold_bin_selects_the_torch_topk_set(self):
        """Over 2048 distinct keys in the threshold's fp16 bin, as one layer's
        decode scores cluster: a second launch splits the bin on the next key
        bits, so its refinement stays in LDS."""
        lens = [337_128 - 7 + i for i in range(8)]
        rows, width = len(lens), max(lens)
        torch.manual_seed(13)
        logits = torch.randn(rows, width, device="cuda")
        # a 12-bit bin of [64, 128) holds ~5K keys, a sub-bin ~330; odd rows do
        # not split
        logits[0::2] = 64.0 + 64.0 * torch.rand(rows // 2, width, device="cuda")
        lengths = torch.tensor(lens, dtype=torch.int32, device="cuda")
        for r, n in enumerate(lens):
            logits[r, n:] = float("inf")
        tables = self._tables(rows, width, 13)
        out = self._run(logits, lengths, tables, 64)
        self._check_set(logits, lengths, tables, out)

    def test_out_must_hold_exactly_the_rows(self):
        """The result is [rows, 2048]: a larger out would come back with rows the
        kernel never wrote, so it is refused, zero rows included."""
        for rows in (0, 1):
            logits = torch.randn(rows, 4096, device="cuda")
            lengths = torch.full((rows,), 4096, dtype=torch.int32, device="cuda")
            tables = self._tables(max(rows, 1), 4096, 5)[:rows]
            with self.assertRaisesRegex(ValueError, "out must be"):
                self._run(
                    logits,
                    lengths,
                    tables,
                    out=torch.full((8, TOPK), -7, dtype=torch.int32, device="cuda"),
                )
            out = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
            self.assertIs(self._run(logits, lengths, tables, out=out), out)

    def test_more_blocks_than_the_device_holds_at_once(self):
        """No block waits for another of its launch to start, so a grid the
        device cannot hold at once still finishes, crowded rows included."""
        rows, n = 16, 300_000
        torch.manual_seed(17)
        logits = torch.randn(rows, n, device="cuda")
        logits[0::2] = 64.0 + 64.0 * torch.rand(rows // 2, n, device="cuda")
        lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
        tables = self._tables(rows, n, 17)
        out = self._run(logits, lengths, tables, 1024)
        self._check_set(logits, lengths, tables, out)

    def test_views_select_what_their_contiguous_copies_do(self):
        """Logits off a 16-byte boundary (base[:, 1:]) or with an odd row stride,
        and a page table sliced from a wider one: a row ends at the narrower
        view's width, never at a row stride, so the columns past either view
        (+inf logits here) are never read."""
        rows, n, extra = 8, 100_000, 4096
        torch.manual_seed(23)
        wide = self._tables(rows, n + extra, 23)
        tables = wide[:, :n]
        lengths = torch.full((rows,), n + extra, dtype=torch.int32, device="cuda")
        for offset, base_cols in ((1, n + 4), (0, n + 3)):
            base = torch.full((rows, base_cols), float("inf"), device="cuda")
            logits = base[:, offset : offset + n]
            logits.copy_(torch.randn(rows, n, device="cuda"))
            for blocks_per_row in (32, 64):
                out = self._run(logits, lengths, tables, blocks_per_row)
                want = self._run(
                    logits.contiguous(), lengths, tables.contiguous(), blocks_per_row
                )
                self._check_set(logits, lengths.clamp(max=n), tables, want)
                self._check_set(logits, lengths.clamp(max=n), tables, out)

    def test_masked_keys_fill_the_row_last(self):
        n = 100_000
        logits = torch.full((1, n), float("-inf"), device="cuda")
        finite = torch.randperm(n, device="cuda")[:1500]
        logits[0, finite] = torch.randn(1500, device="cuda")
        lengths = torch.tensor([n], dtype=torch.int32, device="cuda")
        tables = self._tables(1, n, 5)
        out = self._run(logits, lengths, tables)
        self._check_set(logits, lengths, tables, out)

    def test_replays_over_crowded_short_and_long_rows_without_clearing_scratch(self):
        """One captured graph replayed over crowded, short and long rows, mixed
        and moved between rows each time, its scratch never cleared: every
        replay leaves ghist and the cursor zero and selects the torch.topk set."""
        rows, width = 8, 300_000
        logits = torch.randn(rows, width, device="cuda")
        lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        tables = self._tables(rows, width, 29)
        self._run(logits, lengths, tables, 64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self.topk.topk_from_logits(
                logits,
                lengths,
                tables,
                self.ghist,
                self.cursor,
                self.cand_idx,
                self.cand_val,
                64,
            )
        g = torch.Generator(device="cuda").manual_seed(29)
        for step in range(6):
            for r in range(rows):
                kind = (r + step) % 3
                if kind == 0:
                    # over 2048 keys in a 12-bit threshold bin
                    logits[r] = 64.0 + 64.0 * torch.rand(
                        width, device="cuda", generator=g
                    )
                    lengths[r] = width - r
                    continue
                logits[r] = torch.randn(width, device="cuda", generator=g)
                low, high = (1, TOPK + 1) if kind == 1 else (TOPK + 1, width + 1)
                lengths[r] = int(
                    torch.randint(low, high, (), generator=g, device="cuda")
                )
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(self.ghist.count_nonzero()), 0, step)
            self.assertEqual(int(self.cursor.count_nonzero()), 0, step)
            self._check_set(logits, lengths, tables, out)

    def test_graph_replay_matches_eager(self):
        rows, width = 8, 200_000
        logits = torch.randn(rows, width, device="cuda")
        lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        tables = self._tables(rows, width, 11)
        self._run(logits, lengths, tables)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = self.topk.topk_from_logits(
                logits,
                lengths,
                tables,
                self.ghist,
                self.cursor,
                self.cand_idx,
                self.cand_val,
                32,
            )
        logits.copy_(torch.randn(rows, width, device="cuda"))
        lengths.copy_(torch.arange(150_000, 150_000 + rows, device="cuda"))
        graph.replay()
        eager = self._run(logits, lengths, tables)
        self._check_set(logits, lengths, tables, captured)
        self._check_set(logits, lengths, tables, eager)

    def test_mixed_device_lengths_is_rejected_before_launch(self):
        """CPU lengths paired with GPU logits must raise instead of launching with a host pointer."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import topk

        rows, width = 2, 2048
        logits = torch.zeros((rows, width), dtype=torch.float32, device="cuda")
        cpu_lengths = torch.full((rows,), width, dtype=torch.int32, device="cpu")
        pt = torch.arange(width, dtype=torch.int32, device="cuda").expand(rows, width)
        ghist = torch.zeros(
            (rows, topk.hist_stride()), dtype=torch.int32, device="cuda"
        )
        cursor = torch.zeros((rows, 32), dtype=torch.int32, device="cuda")
        cand_idx = torch.empty((rows, width), dtype=torch.int32, device="cuda")
        cand_val = torch.empty((rows, width), dtype=torch.float32, device="cuda")
        with self.assertRaises(RuntimeError):
            topk.topk_from_logits(
                logits, cpu_lengths, pt, ghist, cursor, cand_idx, cand_val, 64
            )

    def test_single_row_padded_stride_ghist_accepted_and_zeroed(self):
        """A contiguous [1, hist_stride] view with stride(0) > size(1) must run and return to zero."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import topk

        width = 9000
        hs = topk.hist_stride()
        logits = torch.randn((1, width), dtype=torch.float32, device="cuda")
        lengths = torch.tensor([width], dtype=torch.int32, device="cuda")
        pt = torch.arange(width, dtype=torch.int32, device="cuda").unsqueeze(0)
        ghist_backing = torch.zeros((2, hs + 4), dtype=torch.int32, device="cuda")
        ghist = ghist_backing[:1, :hs]
        cursor = torch.zeros((1, 32), dtype=torch.int32, device="cuda")
        cand_idx = torch.empty((1, width), dtype=torch.int32, device="cuda")
        cand_val = torch.empty((1, width), dtype=torch.float32, device="cuda")
        out = topk.topk_from_logits(
            logits, lengths, pt, ghist, cursor, cand_idx, cand_val, 64
        )
        self.assertEqual(tuple(out.shape), (1, topk.TOPK))
        self.assertTrue(torch.all(ghist == 0))

    def test_single_block_and_short_map_paths(self):
        """row_cap <= 2048 uses k_map_short and <= 8192 uses single-block radix."""
        for width in (1024, 2048, 4096, 8192):
            rows = 4
            logits = torch.randn((rows, width), dtype=torch.float32, device="cuda")
            logits[1].fill_(1.25)
            lengths = torch.tensor(
                [min(512, width), width, min(2048, width), max(1, width - 37)],
                dtype=torch.int32,
                device="cuda",
            )
            tables = self._tables(rows, width, seed=width)
            out = self._run(logits, lengths, tables)
            self._check_set(logits, lengths, tables, out)
            self.assertTrue((self.ghist == 0).all() and (self.cursor == 0).all())

    def test_all_equal_single_block_repeats_without_racing(self):
        """An all-equal row takes the single block's zero-range path, which skips the
        radix barriers; repeated launches must still return a valid top-k each time."""
        rows, width = 2, 8192
        logits = torch.full((rows, width), 1.25, dtype=torch.float32, device="cuda")
        lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        tables = self._tables(rows, width, seed=7)
        for _ in range(25):
            out = self._run(logits, lengths, tables)
            self._check_set(logits, lengths, tables, out)

    def test_crowded_same_half_distinct_fp32_and_alternating_publication(self):
        """Distinct fp32 scores sharing one fp16 bin + alternating candidate publication."""
        rows, width = 4, 32_768
        tables = self._tables(rows, width, seed=101)
        lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        for step in range(8):
            offsets = torch.arange(width, dtype=torch.float32, device="cuda") * 1e-7
            if step % 2 == 1:
                offsets = offsets.flip(0)
            logits = (1.0 + offsets).unsqueeze(0).expand(rows, -1).contiguous()
            out = self._run(logits, lengths, tables, blocks_per_row=128)
            self._check_set(logits, lengths, tables, out)
            self.assertTrue((self.ghist == 0).all() and (self.cursor == 0).all())


if __name__ == "__main__":
    unittest.main()
