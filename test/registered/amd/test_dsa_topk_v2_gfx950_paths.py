"""The gfx950 paths of the topk_v2 JIT kernel (DSA indexer top-k), against torch.topk.

topk_v2.cuh picks a path from the batch's shape (CUs = the GPU's compute units):

- topk_main_kernel, one block per row (more rows than CUs / 4, or no row above
  split_floor): TopKRegister tiers of 4, 6, 8, 9, 10 and 12 x 4096 scores, the
  one-pass streaming select above 49152 (a candidate overflow rescans the row;
  a row with an input offset takes TopKStreaming), the grid walking the batch
  backwards.
- the uniform split (at most CUs / 4 rows, the longest above split_floor and at
  most 65536 columns a block): every rank drops the histogram bins below its own
  chunk's threshold; rows at or below the floor run whole on rank 0.
- the per-row split (longer rows): a grid of one block per CU, shared by the rows
  above the floor in proportion to their length; a row left without a spare
  block runs whole.

Every row is checked: unique in-range positions, min(k, len) of them, and their
scores are torch.topk's (for distinct scores, the same positions).
"""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
    topk_transform_ragged_v2,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE = 64
# topk_v2.cuh on gfx950, for more than 8 rows: split_floor, kSplitChunk, kSplitPerRowChunk
SPLIT_FLOOR, SPLIT_CHUNK, PER_ROW_CHUNK = 49152, 40960, 65536
# the main kernel's register tiers end at these lengths; longer rows stream
TIER_ENDS = [16384, 24576, 32768, 36864, 40960, 49152]
CONFIGS = [(512, False), (2048, False), (512, True)]  # (k, deterministic)


def _is_gfx950():
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")


def _cus():
    return torch.cuda.get_device_properties(0).multi_processor_count


def _path(lens):
    """split_plan's choice on gfx950 for a batch of more than 8 rows."""
    rows, longest, cus = len(lens), max(lens), _cus()
    if rows > cus // 4 or longest <= SPLIT_FLOOR:
        return "main"
    split = min(max(min(cus // rows, -(-longest // SPLIT_CHUNK)), 4), 32)
    return "per_row" if longest // split > PER_ROW_CHUNK and rows <= 64 else "uniform"


def _scores(lens, kinds, seed):
    """One row per length: random (r), ascending (a), descending (d), 64 distinct
    values (t), or random with its largest scores in the last eighth (l)."""
    width = (max(lens) + 63) // 64 * 64
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn((len(lens), width), generator=g, device="cuda")
    for r, (n, kind) in enumerate(zip(lens, kinds)):
        if kind == "a":
            scores[r, :n] = torch.arange(n, device="cuda", dtype=torch.float32)
        elif kind == "d":
            scores[r, :n] = -torch.arange(n, device="cuda", dtype=torch.float32)
        elif kind == "t":
            scores[r] = torch.randint(0, 64, (width,), generator=g, device="cuda")
        elif kind == "l":
            scores[r, n - n // 8 : n] += 8.0
    return scores


@unittest.skipUnless(_is_gfx950(), "the paths under test are built for gfx950")
class TestDsaTopkV2Gfx950Paths(CustomTestCase):
    def _assert_topk(self, scores, lens, positions, k, starts=None):
        for r, n in enumerate(lens):
            start = 0 if starts is None else starts[r]
            row = scores[r, start : start + n]
            got = positions[r][positions[r] >= 0].long() - start
            want = min(k, n)
            msg = f"row {r} len {n} k {k}"
            self.assertEqual(got.numel(), want, msg)
            self.assertEqual(got.unique().numel(), want, msg)
            self.assertTrue(bool(((got >= 0) & (got < n)).all()), msg)
            if want:
                self.assertTrue(
                    torch.equal(
                        row[got].sort(descending=True).values, row.topk(want).values
                    ),
                    msg,
                )

    def _paged(self, lens, kinds, seed, path):
        self.assertEqual(_path(lens), path)
        scores = _scores(lens, kinds, seed)
        seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
        plan = plan_topk_v2(seq_lens)
        for k, deterministic in CONFIGS:
            with self.subTest(k=k, deterministic=deterministic):
                out = torch.full((len(lens), k), -2, dtype=torch.int32, device="cuda")
                topk_transform_paged_v2(
                    scores, seq_lens, None, out, PAGE, plan, deterministic=deterministic
                )
                self._assert_topk(scores, lens, out, k)

    @torch.no_grad()
    def test_main_kernel_tiers_and_one_pass(self):
        lens = [0, 1, 511, 512, 513, 2048, 8193]
        for end in TIER_ENDS:
            lens += [end - 1, end, end + 1]
        kinds = ["r"] * len(lens)
        # one-pass rows: an ascending row overflows the candidates and rescans
        lens += [65537, 100003, 131072, 98304, 120000, 49153]
        kinds += ["r", "a", "d", "t", "l", "a"]
        g = torch.Generator().manual_seed(0)
        while len(lens) <= _cus() // 4:  # one row more than the split takes
            lens.append(int(torch.randint(16385, 140000, (1,), generator=g)))
            kinds.append("r")
        self._paged(lens, kinds, seed=1, path="main")

    @torch.no_grad()
    def test_main_kernel_one_pass_with_input_offset(self):
        """Ragged rows that start past column 0 take TopKStreaming instead."""
        lens = [70000 + 977 * r for r in range(_cus() // 4 + 1)]
        starts = [(r % 5) * 4 for r in range(len(lens))]
        width = max(n + s for n, s in zip(lens, starts))
        g = torch.Generator(device="cuda").manual_seed(2)
        scores = torch.randn((len(lens), width + 64), generator=g, device="cuda")
        ref = scores.clone()  # the ragged entry point masks columns in place
        for k, deterministic in CONFIGS:
            with self.subTest(k=k, deterministic=deterministic):
                out = torch.full((len(lens), k), -2, dtype=torch.int32, device="cuda")
                row_starts = torch.tensor(starts, dtype=torch.int32, device="cuda")
                topk_transform_ragged_v2(
                    scores,
                    torch.tensor(lens, dtype=torch.int32, device="cuda"),
                    out_offsets=row_starts,
                    out_indices=out,
                    row_starts=row_starts,
                    deterministic=deterministic,
                )
                self._assert_topk(ref, lens, out, k, starts=starts)
                scores.copy_(ref)

    @torch.no_grad()
    def test_uniform_split_drops_bins(self):
        # 42 rows: 7 requests x 6 verify rows. Rows at or below the floor run
        # whole on rank 0 (Register4 / 8 / 12); the rest split, each rank
        # dropping its bins below its chunk's threshold.
        lens = [16000, 30000, 45000, SPLIT_FLOOR, SPLIT_FLOOR + 1, 226612]
        kinds = ["r", "r", "r", "r", "a", "r"]
        lens += [60000 + 4099 * j for j in range(36)]
        kinds += ["r", "a", "d", "t", "l", "r"] * 6
        self._paged(lens, kinds, seed=3, path="uniform")

    @torch.no_grad()
    def test_per_row_split(self):
        lens = [596266] + [25000 + 4513 * j for j in range(41)]
        kinds = ["l"] + ["r", "a", "t", "l", "d", "r", "r"] * 5 + ["r"] * 6
        self._paged(lens, kinds, seed=4, path="per_row")

    @torch.no_grad()
    def test_per_row_split_row_without_spare_block(self):
        # The short row's share of the spare blocks rounds to zero, so it runs
        # whole (streaming) next to the split ones.
        lens = [700000] * 41 + [SPLIT_FLOOR + 851]
        kinds = ["r", "l", "t"] * 14
        self._paged(lens, kinds, seed=5, path="per_row")


if __name__ == "__main__":
    unittest.main()
