# SPDX-License-Identifier: Apache-2.0
"""Check AMD prompt and verify selection against the FP8 index contract, including replay."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.amd.minimax_m31 import has_minimax_tp4_ops
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd-mi35x")


class TestPrefillLanes(CustomTestCase):
    def test_causal_split(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.minimax_common.amd.minimax_m3_sp_pair import (
            can_split,
            partitions,
            split_batches,
        )

        # A partially cached prompt straddles the aligned cut. Both halves must
        # address the same request, with no missing or duplicated KV writes.
        ext = [11, 16323, 51]
        prefix = [256, 4096, 0]
        seq = torch.tensor(ext) + torch.tensor(prefix)
        n = sum(ext)
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=3,
            input_ids=torch.arange(n),
            req_pool_indices=torch.tensor([5, 2, 7]),
            seq_lens=seq,
            seq_lens_cpu=seq,
            seq_lens_sum=int(seq.sum()),
            out_cache_loc=torch.arange(n).flip(0),
            extend_seq_lens_cpu=ext,
            extend_seq_lens=torch.tensor(ext),
            extend_prefix_lens_cpu=prefix,
            extend_prefix_lens=torch.tensor(prefix),
            extend_num_tokens=n,
        )
        self.assertTrue(can_split(batch, n))
        left, right = split_batches(batch, partitions(n, paired=True))
        self.assertEqual(left.req_pool_indices.tolist(), [5, 2])
        self.assertEqual(right.req_pool_indices.tolist(), [2, 7])
        self.assertEqual(left.extend_num_tokens % (4 * 32), 0)
        self.assertEqual(left.seq_lens[-1], right.extend_prefix_lens[0])
        self.assertEqual(right.seq_lens.tolist(), seq.tolist()[1:])
        self.assertEqual(
            sum(left.extend_seq_lens_cpu) + sum(right.extend_seq_lens_cpu), n
        )
        torch.testing.assert_close(
            torch.cat([left.out_cache_loc, right.out_cache_loc]), batch.out_cache_loc
        )
        left.minimax_m3_precached_sparse_layers.add(4)
        self.assertNotIn(4, right.minimax_m3_precached_sparse_layers)
        self.assertIsNone(batch.minimax_m3_precached_sparse_layers)

        self.assertFalse(can_split(batch, n - 1))
        batch.extend_prefix_lens_cpu = [256, 4095, 0]
        self.assertFalse(can_split(batch, n))
        batch.extend_prefix_lens_cpu = None
        batch.seq_lens_cpu = None
        self.assertFalse(can_split(batch, n))

    def test_lane_failure_releases_peer(self):
        from sglang.srt.models.minimax_common.amd.minimax_m3_sp_pair import Pair

        pair = Pair()
        self.addCleanup(pair.close)
        order = []

        def overlap(i, switch):
            for step in range(4):
                order.append((i, step))
                switch()
            return i

        def fail(i, switch):
            if i:
                raise ValueError("second lane failed")
            overlap(i, switch)

        with self.assertRaisesRegex(ValueError, "second lane failed"):
            pair.run(fail)
        # Both workers must be reusable after the first lane was interrupted
        # between submitting its transfer and waiting on its completion.
        order.clear()
        self.assertEqual(pair.run(overlap), (0, 1))
        for step in range(2):
            self.assertLess(order.index((0, step + 2)), order.index((1, step)))


@unittest.skipUnless(
    is_gfx95_supported() and has_minimax_tp4_ops(),
    "requires gfx950 and the MiniMax TP4 operators in sgl-amd-mono",
)
class TestMiniMaxAmdVerify(CustomTestCase):
    def test_ragged_prefill(self):
        # One index head per TP4 rank, four on a TP1 pipeline stage.
        for heads in (1, 4):
            with self.subTest(heads=heads):
                self._check_ragged_prefill(heads)

    def test_prefill_plans_share_scores(self):
        """Plans stay cached across forwards, so layers of two chunks may interleave."""
        from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
        from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import (
            AmdFp8PrefillIndexer,
        )
        from sglang.srt.plugins import load_plugins
        from sglang.test.quant_ref_utils import nvfp4_kv_quantize

        load_plugins()
        gen = torch.Generator(device="cuda").manual_seed(91)
        payload, scales = nvfp4_kv_quantize(
            torch.randn((128 * 128, 128), generator=gen, device="cuda"),
            torch.ones(1, device="cuda"),
        )
        flat = torch.cat((payload.view(128, -1), scales.view(128, -1)), dim=1)
        cache = Nvfp4Cache(
            flat[:, :8192].view(-1, 128, 64),
            flat[:, 8192:].view(-1, 128, 8),
        )
        table = torch.arange(128 * 128, device="cuda", dtype=torch.int32)[None]

        def ints(*xs):
            return torch.tensor(xs, device="cuda", dtype=torch.int32)

        def plan(prefix, rows):
            q = torch.randn(
                (rows, 4, 128), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            step = AmdFp8PrefillIndexer(
                table,
                ints(0),
                ints(0, rows),
                ints(prefix + rows),
                ints(prefix),
                rows,
                rows,
                prefix + rows,
                num_heads=4,
            )
            return lambda: step(q, cache, 0, 1)

        small, large = plan(4096, 300), plan(12000, 2000)
        want = small(), large()
        for _ in range(3):
            for got, ref in zip((small(), large()), want):
                torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def _check_ragged_prefill(self, heads):
        from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
        from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import (
            AmdFp8PrefillIndexer,
        )
        from sglang.srt.plugins import load_plugins
        from sglang.test.quant_ref_utils import break_fp4_bytes, nvfp4_kv_quantize

        load_plugins()
        gen = torch.Generator(device="cuda").manual_seed(735)

        def ints(xs):
            return torch.tensor(xs, device="cuda", dtype=torch.int32)

        payload, scales = nvfp4_kv_quantize(
            torch.randn((128 * 128, 128), generator=gen, device="cuda"),
            torch.ones(1, device="cuda"),
        )
        flat = torch.cat((payload.view(128, -1), scales.view(128, -1)), dim=1)
        # The reference reads logical keys before the operator permutes pages.
        dequant = break_fp4_bytes(payload) * scales.view(
            torch.float8_e4m3fn
        ).float().repeat_interleave(16, dim=1)
        decoded = dequant.to(torch.float8_e4m3fn).float().view(128, 128, 128)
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

        ints_sizes = ints(sizes)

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
                keys = decoded[blocks[i].long()].reshape(-1, 128)
                queries = q[begin : begin + n].to(torch.float8_e4m3fn).float()
                # The newest page is always selected. Earlier pages are fully
                # visible, so compute their max dot product over all 128 keys.
                score = (queries.transpose(0, 1) @ keys.T).view(heads, n, 32, 128)
                score = score.amax(-1)
                current = (pos // 128)[:, None]
                pages = torch.arange(32, device="cuda")
                score.masked_fill_(pages > current, -torch.inf)
                score.masked_fill_(pages == current, torch.inf)
                want[:, begin : begin + n, :32] = score
                begin += n
            valid = (torch.cat(positions) + 128) // 128
            torch.testing.assert_close(counts, valid, rtol=0, atol=0)
            # Prefer higher page IDs on ties. Do not expose padding.
            order = want.flip(-1).argsort(descending=True, stable=True)[..., :16]
            expected = (want.shape[-1] - 1 - order).int()
            expected.masked_fill_(torch.arange(16, device="cuda") >= valid[:, None], -1)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
