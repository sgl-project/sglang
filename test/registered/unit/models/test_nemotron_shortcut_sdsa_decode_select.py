"""SDSA fused decode select: per-forward tables (CPU) and the select vs an exact torch Top-K (SM100)."""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")

try:
    from sglang.srt.layers.attention import sdsa_decode_select as sds
except ImportError:  # no triton
    sds = None


def _has_sdsa() -> bool:
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10):
        return False
    try:
        import flashinfer.sdsa  # noqa: F401
        from flashinfer.topk import get_num_cached_for_topk  # noqa: F401
    except ImportError:
        return False
    return sds is not None


TOPK, INDEX_DIM, PAGE = 2048, 128, 64


def _pool(num_pool_rows, width, lens, device):
    """req_to_token rows made of whole shuffled pages; returns (req_to_token, num_slots)."""
    num_pages = sum(-(-n // PAGE) for n in lens) + 1
    pages = (torch.randperm(num_pages - 1) + 1).tolist()
    r2t = torch.zeros(num_pool_rows, width, dtype=torch.int32)
    for row, n in enumerate(lens):
        own = torch.tensor([pages.pop() for _ in range(-(-n // PAGE))])
        toks = (own[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:n]
        r2t[row, :n] = toks.to(torch.int32)
    return r2t.to(device), num_pages * PAGE


@unittest.skipIf(sds is None, "needs triton")
class TestDecodeSelectPrep(CustomTestCase):
    """The per-forward tables, on CPU."""

    def test_prep(self):
        lens = [3000, 5000, 70]
        r2t, _ = _pool(4, 5120, lens, "cpu")
        sel = sds.SdsaDecodeSelect(r2t, 5120, TOPK, "cpu")
        self.assertTrue(sel.ok)
        rpi = torch.tensor([2, 0, 1])
        # two rows per request; the second sees one more key. One value is out of range.
        ctx = torch.tensor([3000, 3001, 5000, 9999, 70, 71], dtype=torch.int32)
        page_table, group_lens, group_req, offsets, clamped = sel.prep(rpi, ctx, 2)
        self.assertEqual(page_table.shape, (3, 5120 // PAGE))
        self.assertEqual(page_table[0, 0].item(), r2t[2, 0].item() // PAGE)
        self.assertEqual(page_table[1, 3].item(), r2t[0, 3 * PAGE].item() // PAGE)
        self.assertEqual(group_lens.tolist(), [3001, 5120, 71])
        self.assertEqual(group_req.tolist(), [0, 1, 2])
        self.assertEqual(offsets.tolist(), [2 * 5120] * 2 + [0] * 2 + [5120] * 2)
        self.assertEqual(clamped.tolist(), [3000, 3001, 5000, 5120, 70, 71])

    def test_get_prep_is_cached_per_forward(self):
        r2t, _ = _pool(2, 4096, [3000, 4000], "cpu")
        sel = sds.SdsaDecodeSelect(r2t, 4096, TOPK, "cpu")
        fb = types.SimpleNamespace(
            req_pool_indices=torch.tensor([1, 0]),
            seq_lens=torch.tensor([4000, 3000]),
            positions=None,
        )
        rows = types.SimpleNamespace(
            context_lens=torch.tensor([4000, 3000], dtype=torch.int32)
        )
        a = sel.get_prep(fb, rows, 1)
        self.assertIs(sel.get_prep(fb, rows, 1), a)
        fb.req_pool_indices.add_(0)  # in-place update bumps the tensor version
        self.assertIsNot(sel.get_prep(fb, rows, 1), a)

    def test_overflow_guard(self):
        r2t = torch.zeros(2, 2**30, dtype=torch.int32, device="meta")
        sel = sds.SdsaDecodeSelect(r2t, 2**30, TOPK, "cpu")
        self.assertFalse(sel.ok)


@unittest.skipUnless(
    _has_sdsa(), "needs SM100 and a FlashInfer with SDSA + cluster Top-K"
)
class TestDecodeSelectGpu(CustomTestCase):
    def _check(self, r):
        torch.manual_seed(0)
        lens = [3000, 9000, 2100, 20000]
        width = 20480
        r2t, slots = _pool(6, width, lens, "cuda")
        keys = torch.randn(slots, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        keys = keys.view(-1, PAGE, INDEX_DIM)
        sel = sds.SdsaDecodeSelect(r2t, width, TOPK, torch.device("cuda"))
        rpi = torch.tensor([0, 1, 2, 3], device="cuda")
        batch = len(lens)
        ctx = (
            torch.tensor(lens, device="cuda", dtype=torch.int32)[:, None]
            + torch.arange(r, device="cuda", dtype=torch.int32)[None, :]
            - (r - 1)
        ).reshape(-1)
        q = torch.randn(batch * r, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        prep = sel.prep(rpi, ctx, r)
        out = sel.select(q, keys, prep, r)
        flat_keys = keys.view(-1, INDEX_DIM).float()
        for i in range(batch * r):
            n = int(ctx[i])
            slot_ids = r2t[i // r, :n].long()
            scores = flat_keys[slot_ids] @ q[i].float()
            kth = min(TOPK, n)
            want = set(slot_ids[scores.topk(kth).indices].tolist())
            got = [s for s in out[i].tolist() if s >= 0]
            self.assertEqual(len(got), kth)
            # same set, except for ties at the cutoff / bf16 reduction order
            self.assertGreaterEqual(len(want & set(got)), kth - 4)

    def test_one_row_per_request(self):
        self._check(1)

    def test_verify_rows(self):
        self._check(3)


if __name__ == "__main__":
    unittest.main()
