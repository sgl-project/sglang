"""CPU tests for the chunked NPU attention-TP AllGather.

``attn_tp_all_gather_into_tensor`` splits a gather whose aggregate output
exceeds ``SGLANG_NPU_ATTN_TP_ALLGATHER_MAX_BYTES`` into row chunks. The fake
group checks every chunk's size and that the rank-major layout survives.
"""

import types
import unittest
from unittest import mock

import torch

import sglang.srt.layers.dp_attention as dp_attention
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuAttentionTpChunkedAllGather(CustomTestCase):
    def _gather(self, output, local, tp_size, max_bytes):
        """Gather ``local`` into ``output``; rank r holds ``local + 10000 * r``.

        Returns the function result, the rows of every collective and the
        gathered rows per rank.
        """
        peers = [local + 10000 * rank for rank in range(tp_size)]
        calls = []
        offset = 0

        def fake_all_gather(out, chunk):
            nonlocal offset

            rows = chunk.shape[0]
            expected = torch.cat([peer[offset : offset + rows] for peer in peers])

            self.assertEqual(out.numel(), expected.numel())
            if max_bytes > 0:
                self.assertLessEqual(out.numel() * out.element_size(), max_bytes)

            out.copy_(expected.view(out.shape))
            calls.append(rows)
            offset += rows

        group = types.SimpleNamespace(
            world_size=tp_size,
            all_gather_into_tensor=fake_all_gather,
        )
        parallel = types.SimpleNamespace(
            attn_tp_group=group,
            attn_tp_size=tp_size,
        )

        with (
            mock.patch.object(dp_attention, "get_parallel", return_value=parallel),
            mock.patch.object(dp_attention, "is_npu", return_value=True),
            mock.patch.object(
                dp_attention,
                "push_all_gather_into_tensor",
                return_value=False,
            ),
            mock.patch.object(
                envs.SGLANG_NPU_ATTN_TP_ALLGATHER_MAX_BYTES,
                "get",
                return_value=max_bytes,
            ),
        ):
            result = dp_attention.attn_tp_all_gather_into_tensor(output, local)
        return result, calls, peers

    def test_large_gather_is_chunked_and_keeps_rank_major_order(self):
        tp_size, rows, width = 4, 5, 3
        local = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
        output = torch.empty((tp_size * rows, width), dtype=torch.int32)

        result, calls, peers = self._gather(output, local, tp_size, max_bytes=96)

        self.assertIs(result, output)
        self.assertEqual(calls, [2, 2, 1])
        self.assertTrue(torch.equal(output, torch.cat(peers, dim=0)))

    def test_small_or_unbounded_gather_is_one_collective(self):
        tp_size, rows, width = 2, 3, 4
        local = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
        output = torch.empty((tp_size * rows, width), dtype=torch.int32)

        for max_bytes in (0, 1 << 30):
            with self.subTest(max_bytes=max_bytes):
                _, calls, peers = self._gather(output, local, tp_size, max_bytes)
                self.assertEqual(calls, [rows])
                self.assertTrue(torch.equal(output, torch.cat(peers, dim=0)))

    def test_output_with_a_leading_tp_dim_is_accepted(self):
        """``LogitsProcessor`` gathers into ``[tp, rows, vocab / tp]``."""
        tp_size, rows, width = 2, 5, 3
        local = torch.arange(rows * width, dtype=torch.int32).view(rows, width)

        for max_bytes, calls in ((0, [rows]), (96, [4, 1])):
            with self.subTest(max_bytes=max_bytes):
                output = torch.empty((tp_size, rows, width), dtype=torch.int32)

                result, got, peers = self._gather(output, local, tp_size, max_bytes)

                self.assertIs(result, output)
                self.assertEqual(got, calls)
                self.assertTrue(
                    torch.equal(
                        output.view(tp_size * rows, width), torch.cat(peers, dim=0)
                    )
                )


if __name__ == "__main__":
    unittest.main()
