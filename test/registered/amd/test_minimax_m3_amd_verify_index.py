# SPDX-License-Identifier: Apache-2.0
"""Check AMD prompt and verify selection against the FP8 index contract, including replay."""

import importlib.util
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires ROCm")
class TestMiniMaxRankOwnedTopK(CustomTestCase):
    def test_rank_owned(self):
        from sglang.kernels.ops.attention.minimax_decode_topk import minimax_decode_topk

        gen = torch.Generator(device="cuda").manual_seed(273)
        for width in (64, 1024, 2048, 16384):
            lengths = [
                0,
                1,
                15,
                16,
                17,
                63,
                64,
                65,
                512,
                513,
                1025,
                8193,
                width - 1,
                width,
            ]
            lengths = [n for n in lengths if n <= width]
            lens = torch.tensor(lengths, dtype=torch.int32, device="cuda") * 128
            # Force ties across ranks, especially at the last valid page.
            logical = torch.randint(
                0, 6, (1, len(lengths), width), device="cuda", generator=gen
            ).float()

            def pack():
                return (
                    logical.view(1, len(lengths), -1, 16, 4)
                    .transpose(-1, -2)
                    .reshape_as(logical)
                )

            packed = pack()

            def run():
                return minimax_decode_topk(packed, lens, 128, 16, rank_owned=True)

            def check(result):
                expected = minimax_decode_topk(logical, lens, 128, 16)
                torch.testing.assert_close(result, expected, atol=0, rtol=0)

            check(run())
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                result = run()
            logical.normal_(generator=gen)
            packed.copy_(pack())
            lens.sub_(67).clamp_min_(0)
            g.replay()
            check(result)


@unittest.skipUnless(is_gfx95_supported(), "requires gfx950")
class TestMiniMaxPrefillMerge(CustomTestCase):
    def test_ragged_merge(self):
        from sglang.kernels.ops.attention.minimax_sparse.prefill.index_topk_gfx950 import (
            _merge_partial_topk,
        )

        gen = torch.Generator(device="cuda").manual_seed(862)
        # Alternate aligned and ragged row counts and batch sizes with the
        # same candidate width. Each row forces page zero and its own last page.
        for lengths in ([1], [128], [127], [17] * 16, [19, 5, 67], [47, 81]):
            n = sum(lengths)
            cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            prefix = 8191 + 128 * torch.arange(
                len(lengths), device="cuda", dtype=torch.int32
            )
            scores = torch.randint(0, 13, (n, 32), device="cuda", generator=gen).float()
            ids = torch.arange(1, 33, device="cuda", dtype=torch.int32).repeat(n, 1)
            ids[::3, 7:] = -1
            actual = _merge_partial_topk(scores, ids, cu, prefix, n, 16, 1, 1, 128)

            # Scores tie often. Stable selection prefers the lower page ID.
            order = scores.masked_fill(ids < 0, -torch.inf).argsort(
                dim=1, descending=True, stable=True
            )
            kept = ids.gather(1, order[:, :14])
            last = torch.cat(
                [
                    (prefix[i] + torch.arange(m, device="cuda", dtype=torch.int32))
                    // 128
                    for i, m in enumerate(lengths)
                ]
            )[:, None]
            expected = torch.cat([torch.zeros_like(last), kept, last], dim=1)
            expected = expected.masked_fill(expected < 0, 2**31 - 1).sort(dim=1).values
            expected.masked_fill_(expected == 2**31 - 1, -1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@unittest.skipUnless(
    is_gfx95_supported() and importlib.util.find_spec("sgl_amd_mono"),
    "requires gfx950 and sgl-amd-mono",
)
class TestMiniMaxAmdVerify(CustomTestCase):
    def test_direct_query_bytes(self):
        from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
            sparse_qk_index_gemma_rmsnorm_rope_cache,
        )
        from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

        gen = torch.Generator(device="cuda").manual_seed(392)

        def rand(*shape):
            return torch.randn(
                *shape, device="cuda", generator=gen, dtype=torch.bfloat16
            )

        def page(index=False):
            shape = (4, 128) if index else (4, 1, 128)
            return Nvfp4Cache(
                torch.zeros(*shape, 64, dtype=torch.uint8, device="cuda"),
                torch.zeros(*shape, 8, dtype=torch.uint8, device="cuda"),
            )

        for count in (4, 8, 16, 384):
            packed = rand(count, 2560)
            loc = torch.arange(128, 128 + count, device="cuda")
            factors = [rand(128).float() for _ in range(4)]
            trig = rand(512, 64)

            def run(direct):
                caches = (page(), page(), page(index=True))
                out = sparse_qk_index_gemma_rmsnorm_rope_cache(
                    *packed.split([2048, 128, 128, 128, 128], dim=1),
                    *caches,
                    loc,
                    *factors,
                    loc,
                    trig,
                    1.0e-6,
                    128,
                    64,
                    True,
                    idx_q_fp8=direct,
                )
                return out, caches

            ref, ref_caches = run(False)
            got, got_caches = run(True)
            with self.subTest(count=count):
                self.assertEqual(got[2].dtype, torch.float8_e4m3fn)
                self.assertTrue(
                    torch.equal(
                        got[2].view(torch.uint8),
                        ref[2].to(torch.float8_e4m3fn).view(torch.uint8),
                    )
                )
                for i in (0, 1, 3):
                    self.assertTrue(torch.equal(got[i], ref[i]))
                for a, b in zip(ref_caches, got_caches):
                    self.assertTrue(torch.equal(a.payload, b.payload))
                    self.assertTrue(torch.equal(a.scales, b.scales))

    def test_ragged_prefill(self):
        # One index head per TP4 rank, four on a TP1 pipeline stage.
        for heads in (1, 4):
            with self.subTest(heads=heads):
                self._check_ragged_prefill(heads)

    def test_prefill_plans_share_scores(self):
        """Plans stay cached across forwards, so layers of two chunks may interleave."""
        from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.reference import (
            nvfp4_index_pages,
        )

        from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
        from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import (
            AmdFp8PrefillIndexer,
        )

        gen = torch.Generator(device="cuda").manual_seed(91)
        flat = nvfp4_index_pages(
            torch.randn((128 * 128, 128), generator=gen, device="cuda")
        ).flatten(1)
        cache = Nvfp4Cache(
            flat[:, :8192].view(-1, 128, 64), flat[:, 8192:].view(-1, 128, 8)
        )
        table = torch.arange(128 * 128, device="cuda", dtype=torch.int32)[None]

        def plan(prefix, rows):
            def ints(*xs):
                return torch.tensor(xs, device="cuda", dtype=torch.int32)

            q = torch.randn(
                (rows, 4, 128), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            step = AmdFp8PrefillIndexer(
                table, ints(0), ints(0, rows), ints(prefix + rows), ints(prefix),
                rows, rows, prefix + rows, num_heads=4,
            )  # fmt: skip
            return lambda: step(q, cache, 0, 1)

        small, large = plan(4096, 300), plan(12000, 2000)
        want = small(), large()
        for _ in range(3):
            for got, ref in zip((small(), large()), want):
                torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def _check_ragged_prefill(self, heads):
        from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.reference import (
            nvfp4_index_pages,
            prefill_scores_reference,
            request_keys,
            topk_reference,
        )
        from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
        from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import (
            AmdFp8PrefillIndexer,
        )

        gen = torch.Generator(device="cuda").manual_seed(735)

        def ints(xs):
            return torch.tensor(xs, device="cuda", dtype=torch.int32)

        pages = nvfp4_index_pages(
            torch.randn((128 * 128, 128), generator=gen, device="cuda")
        )
        flat = pages.flatten(1)
        cache = Nvfp4Cache(
            flat[:, :8192].view(-1, 128, 64),
            flat[:, 8192:].view(-1, 128, 8),
        )
        table = torch.zeros((4, 4096), device="cuda", dtype=torch.int32)
        table[:, ::128] = (
            torch.randperm(128, generator=gen, device="cuda").reshape(4, 32) * 128
        )
        # The final two prompts cross a page boundary mid chunk.
        sizes = [1, 127, 61, 19]
        starts = [0, 128, 2520, 3957]
        cu = ints([0, *sizes]).cumsum(0, dtype=torch.int32)
        ids = ints([2, 0, 3, 1])
        prefix = ints(starts)
        q = torch.randn(
            (sum(sizes), heads, 128), device="cuda", dtype=torch.bfloat16, generator=gen
        )

        def run():
            plan = AmdFp8PrefillIndexer(
                table,
                ids,
                cu,
                prefix + ints_sizes,
                prefix,
                sum(sizes),
                max(sizes),
                4096,
                num_heads=heads,
            )
            return plan(q, cache, 0, 1), plan.num_valid_pages

        ints_sizes = ints(sizes)
        run()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            got, counts = run()
        for replay in (0, 1):
            if replay:
                ids.copy_(ints([1, 3, 0, 2]))
                starts = [3001, 2301, 100, 119]
                prefix.copy_(ints(starts))
            g.replay()
            want = torch.full((heads, sum(sizes), 64), -torch.inf, device="cuda")
            positions = []
            begin = 0
            blocks = table[ids.long(), ::128] // 128
            for i, (start, n) in enumerate(zip(starts, sizes)):
                pos = torch.arange(start, start + n, device="cuda", dtype=torch.int32)
                positions.append(pos)
                keys = request_keys(pages, blocks, i, 32, exact=False)
                score, _ = prefill_scores_reference(
                    q[begin : begin + n].to(torch.float8_e4m3fn), keys, pos, 0, 1
                )
                want[:, begin : begin + n, :32] = score
                begin += n
            valid = (torch.cat(positions) + 128) // 128
            torch.testing.assert_close(counts, valid, rtol=0, atol=0)
            torch.testing.assert_close(
                got, topk_reference(want, valid, 4096), rtol=0, atol=0
            )

    def test_paged_verify(self):
        from sgl_amd_mono.ops.indexer.minimax_m31.nvfp4.d128_p128_top16.reference import (
            decode_scores_reference,
            nvfp4_index_pages,
            topk_reference,
        )
        from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
        from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import (
            AmdFp8VerifyIndexer,
        )

        gen = torch.Generator(device="cuda").manual_seed(772)
        pages = nvfp4_index_pages(
            torch.randn((96 * 128, 128), generator=gen, device="cuda")
        )
        flat = pages.flatten(1)
        cache = Nvfp4Cache(
            flat[:, :8192].view(-1, 128, 64),
            flat[:, 8192:].view(-1, 128, 8),
        )
        table = torch.zeros((3, 1048719), device="cuda", dtype=torch.int32)
        table[:, :4096:128] = (
            torch.randperm(96, generator=gen, device="cuda").reshape(3, 32) * 128
        )
        for d in (4, 8):
            for bound in (4096, table.size(1)):
                ids = torch.tensor([2, 1], device="cuda", dtype=torch.int64)
                final = torch.tensor([3481, 128], device="cuda", dtype=torch.int32)
                q = torch.randn(
                    (2 * d, 1, 128), device="cuda", dtype=torch.bfloat16, generator=gen
                )

                def run():
                    lengths = (
                        final[:, None]
                        + torch.arange(1 - d, 1, device="cuda", dtype=torch.int32)
                    ).flatten()
                    plan = AmdFp8VerifyIndexer(table, ids, lengths, d, bound)
                    return plan(q, cache, lengths, 1, 4), lengths

                run()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out, lengths = run()
                for swap in (False, True):
                    if swap:
                        ids.copy_(torch.tensor([1, 0], device="cuda"))
                        final.copy_(torch.tensor([2561, 3969], device="cuda"))
                    g.replay()
                    scores = decode_scores_reference(
                        q.to(torch.float8_e4m3fn),
                        pages,
                        table[ids, :4096:128] // 128,
                        final.tolist(),
                        1,
                        4,
                        d,
                    )
                    expected = torch.full(
                        (1, 2 * d, 64), -torch.inf, dtype=torch.float32, device="cuda"
                    )
                    for i, score in enumerate(scores):
                        expected[:, i * d : (i + 1) * d, : score.size(2)] = score
                    ref = topk_reference(expected, (lengths + 127) // 128, 4096)
                    with self.subTest(d=d, bound=bound, swap=swap):
                        # SGLang's wide selector can order the same ids differently.
                        torch.testing.assert_close(
                            out.sort().values, ref.sort().values, rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
