"""The gfx950 target-verify path above the fused indexer must run with the index-K pool
exactly as the server passes it: Indexer._get_topk_paged hands dsa_indexer_hip the pool's
raw buffer (DSATokenToKVPool.index_k_with_scale_buffer_dtype = uint8) reshaped to
[pages, 64, 1, 132], with no dtype view, and the verify path must accept it without a view
or a copy rather than fall back to AITER + top-k v2.  This test calls the served
entry (verify_paged_topk, and verify_paged_mqa_logits for the logits) with that uint8
buffer, asserts the page-streamed scorer and the split top-k ran, and compares the top-2048
sets with the old path (AITER logits + top-k v2 on the same uint8 buffer).  A negative
control checks the comparison catches a wrong pool."""

import unittest
from unittest import mock

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE, TOPK, TOK_STRIDE = 64, 2048, 132


def _served_args(c, raw=None):
    """The 12 positional arguments as Indexer._get_topk_paged builds them (uint8 pool)."""
    raw = c["raw"] if raw is None else raw
    assert raw.dtype == torch.uint8 and raw.dim() == 2
    kv = raw.view(raw.shape[0], PAGE, 1, TOK_STRIDE)  # reshape only, as served
    rows = c["B"] * c["next_n"]
    return (
        None,
        0,
        c["q"],
        kv,
        c["w"],
        c["lens"].view(-1, 1),
        c["tables"],
        c["width"] * PAGE,
        rows,
        c["B"],
        c["next_n"],
        PAGE,
    )


def _sets(out):
    return [{s for s in out[r].tolist() if s >= 0} for r in range(out.shape[0])]


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestVerifyUint8Pool(CustomTestCase):
    def _run(self, c, force_old=False, raw=None):
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H

        args = _served_args(c, raw)
        plan = plan_topk_v2(c["lens"])
        seen = {"stream": 0, "split_topk": 0}
        real_stream, real_ws = H._verify_stream_logits, H._vtopk_workspace

        def stream(*a, **k):
            seen["stream"] += 1
            return real_stream(*a, **k)

        def ws(*a, **k):
            w = real_ws(*a, **k)
            seen["split_topk"] += w is not None
            return w

        with (
            mock.patch.object(H, "_verify_stream_logits", stream),
            mock.patch.object(H, "_vtopk_workspace", ws),
        ):
            if force_old:
                with mock.patch.object(H, "_verify_stream_ok", lambda *a, **k: False):
                    out = H.verify_paged_topk(
                        *args, topk=TOPK, topk_plan=plan, row_lens=c["lens"]
                    )
            else:
                out = H.verify_paged_topk(
                    *args, topk=TOPK, topk_plan=plan, row_lens=c["lens"]
                )
        torch.cuda.synchronize()
        return out, seen

    @torch.no_grad()
    def test_uint8_pool_takes_new_path_and_matches_old(self):
        from test_dsa_verify_stream_logits_gfx950 import _case  # same directory

        from sglang.srt.layers.attention.dsa import dsa_indexer_hip as H

        gen = torch.Generator(device="cuda").manual_seed(11)
        for ctx in (
            [90_000, 5, 41_000, 130_001, 2049, 7, 64_000, 5, 12_000, 300],
            [3000 + 7919 * i for i in range(16)],
        ):
            with self.subTest(bs=len(ctx), ctx_max=max(ctx)):
                c = _case(ctx, 5, gen)
                self.assertEqual(c["raw"].dtype, torch.uint8)
                a = _served_args(c)
                self.assertTrue(
                    H._verify_stream_ok(a[2], a[3], a[4], a[8], a[9], a[10], a[11]),
                    "page-streamed scorer refuses the served uint8 pool",
                )
                new, seen = self._run(c)
                self.assertGreater(
                    seen["stream"],
                    0,
                    "page-streamed scorer did not run on the uint8 pool",
                )
                self.assertGreater(
                    seen["split_topk"], 0, "split top-k did not run on the uint8 pool"
                )
                old, seen_old = self._run(c, force_old=True)
                self.assertEqual(
                    seen_old,
                    {"stream": 0, "split_topk": 0},
                    "forced old path still took the new one",
                )
                for r, (a, b) in enumerate(zip(_sets(new), _sets(old))):
                    self.assertEqual(
                        len(a), min(int(c["lens"][r]), TOPK), f"row {r}: count"
                    )
                    self.assertEqual(
                        a,
                        b,
                        f"row {r} (len {int(c['lens'][r])}): new vs old path top-k set",
                    )
                # same bytes as an e4m3fn view: identical logits on every valid
                # position.  Only [0, len) of a row is defined: the scorer writes -inf up to the end of the
                # row's last page and nothing past it (the [rows, max_seq_len] buffer is torch.empty), and the
                # top-k reads a row only up to its length -- so the comparison stops at each row's length.
                kv8 = c["raw"].view(torch.float8_e4m3fn)
                logits_u8 = H.verify_paged_mqa_logits(*_served_args(c))
                a8 = list(_served_args(c))
                a8[3] = kv8.view(kv8.shape[0], PAGE, 1, TOK_STRIDE)
                logits_f8 = H.verify_paged_mqa_logits(*a8)
                torch.cuda.synchronize()
                for r in range(logits_u8.shape[0]):
                    L = int(c["lens"][r])
                    self.assertTrue(
                        torch.equal(logits_u8[r, :L], logits_f8[r, :L]),
                        f"row {r} (len {L}): uint8 and e4m3fn views give different logits",
                    )

    @torch.no_grad()
    def test_negative_control_other_pool(self):
        """The set comparison must fail when the new path reads a different pool."""
        from test_dsa_verify_stream_logits_gfx950 import _case

        gen = torch.Generator(device="cuda").manual_seed(12)
        c = _case(
            [
                90_000,
                41_000,
                130_001,
                64_000,
                5,
                12_000,
                50_000,
                70_000,
                33_000,
                20_000,
            ],
            5,
            gen,
        )
        other = _case(
            [
                90_000,
                41_000,
                130_001,
                64_000,
                5,
                12_000,
                50_000,
                70_000,
                33_000,
                20_000,
            ],
            5,
            gen,
        )["raw"]
        self.assertEqual(other.shape, c["raw"].shape)
        new, seen = self._run(c, raw=other)
        self.assertGreater(seen["stream"], 0)
        old, _ = self._run(c, force_old=True)
        long_rows = [r for r in range(new.shape[0]) if int(c["lens"][r]) > TOPK]
        differ = sum(_sets(new)[r] != _sets(old)[r] for r in long_rows)
        self.assertEqual(
            differ,
            len(long_rows),
            "a wrong pool must change every long row's top-k set",
        )


if __name__ == "__main__":
    unittest.main()
