"""SDSA fused decode select vs an exact torch Top-K (SM100). Its CPU tests live in test_nemotron_shortcut_backends.py."""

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


@unittest.skipUnless(
    _has_sdsa(), "needs SM100 and a FlashInfer with SDSA + cluster Top-K"
)
class TestDecodeSelectGpu(CustomTestCase):
    def _check(self, r, score_chunk_bytes=1 << 30, lens=(3000, 9000, 2100, 20000)):
        torch.manual_seed(0)
        lens = list(lens)
        width = 20480
        r2t, slots = _pool(6, width, lens, "cuda")
        keys = torch.randn(slots, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        keys = keys.view(-1, PAGE, INDEX_DIM)
        sel = sds.SdsaDecodeSelect(
            r2t, width, TOPK, torch.device("cuda"), score_chunk_bytes
        )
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

    def test_short_requests(self):
        # no minimum context: lengths below Top-K and below one page are exact too
        self._check(1, lens=(100, 1500, 2100, 50))

    def test_chunked_requests(self):
        # 20480-wide FP32 scores: 2 requests of 3 rows per chunk, 4 requests -> 2 chunks
        self._check(3, score_chunk_bytes=4 * 20480 * 6)
        self._check(1, score_chunk_bytes=1)  # one request per chunk

    def test_applicable_routing(self):
        # Static routing: dtype / rows per request / index dim, and the short-page-table
        # many-rows region where the generic path is faster.
        def applicable(width, batch, r, dtype=torch.bfloat16, dim=INDEX_DIM):
            sel = sds.SdsaDecodeSelect(
                torch.zeros(2, width, dtype=torch.int32, device="cuda"),
                width,
                TOPK,
                torch.device("cuda"),
                1 << 30,
            )
            q = torch.zeros(batch * r, dim, dtype=dtype, device="cuda")
            return sel.applicable(q, q, batch * r, batch)

        wide = 262144
        self.assertTrue(applicable(wide, 256, 1))
        self.assertTrue(applicable(wide, 8, 1))  # 8 rows: fused
        self.assertFalse(applicable(wide, 7, 1))  # 7 rows: default
        self.assertFalse(applicable(wide, 1, 4))  # 4 rows: default
        self.assertTrue(applicable(wide, 2, 4))  # 8 rows
        self.assertTrue(applicable(wide, 64, 8))
        self.assertFalse(applicable(wide, 64, 9))  # more than 8 rows per request
        self.assertFalse(applicable(wide, 64, 1, dtype=torch.float16))
        self.assertFalse(applicable(wide, 64, 1, dim=64))
        # Short table: fused below 128 rows, default from 128.
        self.assertTrue(applicable(8192, 127, 1))
        self.assertFalse(applicable(8192, 128, 1))
        self.assertTrue(applicable(8193, 128, 1))
        self.assertTrue(applicable(8193, 256, 1))
        self.assertTrue(applicable(4096, 16, 4))  # 64 rows
        self.assertFalse(applicable(4096, 32, 4))  # 128 rows
        self.assertTrue(applicable(1024, 8, 1))
        self.assertFalse(applicable(1024, 7, 1))


if __name__ == "__main__":
    unittest.main()
