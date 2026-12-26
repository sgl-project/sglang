"""Page packing invariants, independent of CUDA pools and kernel imports."""

import unittest

import torch

from sglang.srt.mem_cache.dsa_layer_broadcast import (
    broadcast_layer_pages,
    build_layer_broadcast_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDSALayerBroadcastPlan(CustomTestCase):
    def test_fragmented_shared_prefix_and_partial_last_page(self):
        # Requests share page 3. Padded entries point outside storage and must
        # never enter the wire payload; the second request ends mid-page.
        table = torch.tensor(
            [[12, 13, 14, 15, 28, 29, 30, 31], [12, 13, 14, 15, 4, 5, 999, 999]]
        )
        plan = build_layer_broadcast_plan(table, [8, 6], 4)
        torch.testing.assert_close(plan.page_indices, torch.tensor([1, 3, 7]))
        for rows, width, dtype in ((4, 8, torch.bfloat16), (1, 264, torch.uint8)):
            with self.subTest(rows_per_page=rows):
                # Cover both latent KV and packed KPool key+scale rows.
                source = torch.arange(12 * rows * width).reshape(12 * rows, width)
                source = (source % 251).to(dtype)
                owner_scratch = torch.zeros_like(source)
                receiver_scratch = torch.zeros_like(source)
                wire = []
                # Force a two-page chunk followed by a partial final chunk.
                limit = 2 * rows * width * source.element_size()
                kwargs = dict(rows_per_page=rows, max_payload_bytes=limit)
                broadcast_layer_pages(
                    owner_scratch,
                    source,
                    plan,
                    broadcast=lambda payload: wire.append(payload.clone()),
                    **kwargs,
                )
                self.assertEqual([p.shape[0] for p in wire], [2, 1])
                chunks = iter(wire)
                broadcast_layer_pages(
                    receiver_scratch,
                    None,
                    plan,
                    broadcast=lambda payload: payload.copy_(next(chunks)),
                    **kwargs,
                )
                expected = torch.zeros_like(source).view(12, -1)
                expected[plan.page_indices] = source.view(12, -1)[plan.page_indices]
                torch.testing.assert_close(owner_scratch.view_as(expected), expected)
                torch.testing.assert_close(receiver_scratch.view_as(expected), expected)
                self.assertEqual(sum(p.numel() for p in wire), 3 * rows * width)
                self.assertTrue(all(p.nbytes <= limit for p in wire))

    def test_noncontiguous_table_skips_empty_requests_and_padding(self):
        table = torch.tensor(
            [[12, 13, 2, 999], [999, 999, 999, 999], [2, 3, 8, 9]],
            dtype=torch.int32,
        )
        lengths = torch.tensor([3, 0, 4], dtype=torch.int32)
        table = table.t().contiguous().t()
        for page_size, expected in ((1, [2, 3, 8, 9, 12, 13]), (2, [1, 4, 6])):
            with self.subTest(page_size=page_size):
                plan = build_layer_broadcast_plan(table, lengths, page_size)
                torch.testing.assert_close(plan.page_indices, torch.tensor(expected))

    def test_same_shape_new_batch_and_page_reuse_read_fresh_bytes(self):
        scratch = torch.zeros(16, 2)
        source = torch.arange(32, dtype=torch.float32).view(16, 2)
        for locations in ([4, 5, 10], [14, 15, 4], [4, 5, 10]):
            # Same graph bucket, different request pages and owner data.
            source.add_(100)
            table = torch.tensor([locations])
            plan = build_layer_broadcast_plan(table, [3], 2)
            broadcast_layer_pages(
                scratch, source, plan, rows_per_page=2, broadcast=lambda _: None
            )
            torch.testing.assert_close(scratch[table], source[table])

    def test_empty_batch_sends_nothing_and_lengths_are_validated(self):
        table = torch.tensor([[999, 999]])
        plan = build_layer_broadcast_plan(table, [0], 2)
        scratch = torch.ones(4, 2)
        broadcast_layer_pages(
            scratch,
            None,
            plan,
            rows_per_page=2,
            broadcast=lambda _: self.fail("Empty batch must not broadcast"),
        )
        torch.testing.assert_close(scratch, torch.ones_like(scratch))
        for lengths, page_size in (([3], 2), ([-1], 2), ([], 2), ([1], 0)):
            with self.subTest(lengths=lengths, page_size=page_size):
                with self.assertRaises(ValueError):
                    build_layer_broadcast_plan(table, lengths, page_size)


if __name__ == "__main__":
    unittest.main()
