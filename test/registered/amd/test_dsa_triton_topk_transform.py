"""The ROCm single-pass DSA top-k selector (triton_topk_transform.py) against a
torch reference: an exact top-k (ties at the boundary may be broken either way),
mapped through the page table, -1 padded; including rows whose candidate buffer
underflows or overflows and must take the exact whole-row path."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported, is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci

PAGE, TOPK = 64, 2048


def _skip_reason():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return "ROCm GPU required"
    if not (is_gfx942_supported() or is_gfx95_supported()):
        return "the collector hard-codes wave64; _use_triton_topk skips other GPUs"
    try:
        from sglang.kernels.ops.attention.dsa import triton_topk_transform  # noqa: F401
    except ImportError as exc:  # pragma: no cover - build-environment dependent
        return f"unavailable: {exc}"
    return None


SKIP = _skip_reason()
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipIf(SKIP is not None, SKIP or "")
class TestTritonTopkTransform(unittest.TestCase):
    def setUp(self):
        from sglang.kernels.ops.attention.dsa.triton_topk_transform import (
            topk_transform_paged_triton,
        )

        self.fn = topk_transform_paged_triton
        self.dev = torch.device("cuda", 0)

    def _run(self, logits, lens):
        rows, width = logits.shape
        pages = -(-width // PAGE)
        g = torch.Generator(device="cpu").manual_seed(rows + width)
        pt = torch.stack(
            [torch.randperm(1 << 20, generator=g)[:pages] for _ in range(rows)]
        ).int()
        # The server passes int32 lengths; int64 would compile another specialization.
        lens = lens.to(device=self.dev, dtype=torch.int32)
        out = self.fn(logits, lens, pt.to(self.dev), PAGE, TOPK)
        torch.cuda.synchronize()
        return out.cpu(), pt

    def _check(self, logits, lens):
        out, pt = self._run(logits, lens)
        lg = logits.cpu()
        for r in range(lg.shape[0]):
            n = int(lens[r])
            k = min(n, TOPK)
            got = out[r]
            sel = got[got >= 0]
            self.assertEqual(sel.numel(), k, f"row {r}")
            self.assertEqual(int((got == -1).sum()), TOPK - k, f"row {r}")
            self.assertEqual(sel.unique().numel(), k, f"row {r}: duplicate slots")
            # slot -> position through the (unique-per-row) page table
            npg = -(-n // PAGE)
            page_idx = {int(p): i for i, p in enumerate(pt[r, :npg].tolist())}
            pos = torch.tensor(
                [page_idx[int(s) // PAGE] * PAGE + int(s) % PAGE for s in sel]
            )
            self.assertTrue(bool((pos < n).all()), f"row {r}: slot past length")
            if k == n:
                self.assertEqual(sorted(pos.tolist()), list(range(n)), f"row {r}")
                continue
            vals = lg[r, :n]
            kth = torch.topk(vals, k).values[-1]
            self.assertTrue(bool((vals[pos] >= kth).all()), f"row {r}: below k-th")
            self.assertEqual(
                int((vals[pos] > kth).sum()), int((vals > kth).sum()), f"row {r}"
            )

    def _fallback_rows_during(self, logits, lens):
        """Checks the selection; returns how many rows took the exact fallback."""
        from sglang.kernels.ops.attention.dsa import triton_topk_transform as m

        before = int(m.fallback_rows(self.dev).item())
        self._check(logits, torch.tensor(lens))
        return int(m.fallback_rows(self.dev).item()) - before

    def test_random_rows(self):
        g = torch.Generator(device=self.dev).manual_seed(0)
        for rows, width in ((1, 4096), (6, 200_000), (48, 300_000), (128, 65_536)):
            with self.subTest(rows=rows, width=width):
                logits = torch.randn(rows, width, device=self.dev, generator=g)
                lens = torch.randint(
                    1, width + 1, (rows,), generator=torch.Generator().manual_seed(rows)
                ).int()
                lens[0] = width
                self._check(logits, lens)

    def test_short_rows_select_everything(self):
        logits = torch.randn(8, 4096, device=self.dev)
        self._check(logits, torch.tensor([1, 100, 2047, 2048, 7, 0 + 5, 30, 1000]))

    def test_empty_rows_in_mixed_batch(self):
        """Padded rows (length 0) return only -1 next to rows that sample."""
        g = torch.Generator(device=self.dev).manual_seed(1)
        logits = torch.randn(4, 100_000, device=self.dev, generator=g)
        self._check(logits, torch.tensor([0, 100_000, 0, 30_000]))

    def test_unaligned_row_tail_is_selected(self):
        """Lengths with L % 4 != 0 in the last, partly valid 16-byte vector of a row:
        the elements below L are still loaded and selected."""
        g = torch.Generator(device=self.dev).manual_seed(2)
        for width in (4100, 8192, 100_004):
            with self.subTest(width=width):
                logits = torch.randn(2, width, device=self.dev, generator=g)
                lens = torch.tensor([width - 3, width - 1])
                for r, n in enumerate(lens.tolist()):
                    logits[r, n - 3 : n] = 100.0
                self._check(logits, lens)

    def test_candidate_overflow_takes_exact_path(self):
        """A row whose sampled probes see only zeros while 5000 ones sit between
        them: the sampled threshold admits the whole row (> CAND candidates), and
        only the exact path returns ones."""
        from sglang.kernels.ops.attention.dsa import triton_topk_transform as m

        width = 1 << 20
        logits = torch.zeros(2, width, device=self.dev)
        span = width // m._SMP_NCH
        probe = (torch.arange(width) % span) < m._SMP_CH
        free = torch.nonzero(~probe).flatten()
        g = torch.Generator().manual_seed(3)
        logits[0, free[torch.randperm(free.numel(), generator=g)[:5000]]] = 1.0
        logits[1] = torch.randn(width, generator=g).to(self.dev)
        self.assertEqual(self._fallback_rows_during(logits, [width, width]), 1)

    def test_candidate_underflow_takes_exact_path(self):
        """A biased sample admits only 256 candidates for top-2048. The remaining
        valid selections must come from the exact whole-row path, not padding."""
        from sglang.kernels.ops.attention.dsa import triton_topk_transform as m

        width = 1 << 17
        probes = torch.arange(m._SMP_CH * m._SMP_NCH, device=self.dev)
        positions = (probes // m._SMP_CH) * (width // m._SMP_NCH) + (probes % m._SMP_CH)
        logits = torch.zeros(1, width, device=self.dev)
        logits[0, positions[:256]] = 100.0
        self.assertEqual(self._fallback_rows_during(logits, [width]), 1)

    def test_clustered_high_scores_stay_on_fast_path(self):
        """A run of high scores at the start (attention sink) and a high recent
        window at 400k context must not push rows onto the whole-row fallback."""
        from sglang.kernels.ops.attention.dsa import triton_topk_transform as m

        rows, width = 8, 400_000
        g = torch.Generator(device=self.dev).manual_seed(0)
        logits = torch.randn(rows, width, device=self.dev, generator=g)
        logits[:, :128] += 6.0
        logits[:, -4096:] += 2.0
        lens = torch.full((rows,), width, dtype=torch.int32)
        ctr, _, _ = m._estimate_and_collect(
            logits.view(torch.int32), lens.to(self.dev), TOPK
        )
        n = ctr[:, 1].cpu()
        self.assertTrue(bool(((n >= TOPK) & (n <= m._CAND)).all()), n.tolist())
        self.assertEqual(self._fallback_rows_during(logits, lens.tolist()), 0)

    def test_all_equal_row(self):
        logits = torch.full((3, 100_000), 0.5, device=self.dev)
        # Every key ties, so rows longer than the candidate buffer take the exact path.
        self.assertEqual(self._fallback_rows_during(logits, [100_000, 50_000, 3000]), 2)


if __name__ == "__main__":
    unittest.main()
