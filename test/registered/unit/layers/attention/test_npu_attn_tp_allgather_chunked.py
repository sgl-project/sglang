"""CPU tests for the chunked NPU attention-TP AllGather.

``attn_tp_all_gather_into_tensor`` splits a gather whose aggregate output
exceeds ``SGLANG_NPU_ATTN_TP_ALLGATHER_MAX_BYTES`` into row chunks. The fake
group checks every chunk's size, that the chunks add up to one gather and that
the rank-major layout survives.

Usage:
    python -m pytest test_npu_attn_tp_allgather_chunked.py -v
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
    def test_chunked_gather_preserves_rank_major_order(self):
        tp_size = 4
        rows = 5
        width = 3
        max_bytes = 96

        peers = [
            torch.arange(rows * width, dtype=torch.int32).view(rows, width)
            + rank * 10000
            for rank in range(tp_size)
        ]

        calls = []
        offset = 0

        def fake_all_gather(output, local):
            nonlocal offset

            n = local.shape[0]
            expected = torch.cat(
                [peer[offset : offset + n] for peer in peers],
                dim=0,
            )

            self.assertEqual(tuple(output.shape), tuple(expected.shape))
            self.assertLessEqual(
                output.numel() * output.element_size(),
                max_bytes,
            )

            output.copy_(expected)
            calls.append(n)
            offset += n

        group = types.SimpleNamespace(
            world_size=tp_size,
            all_gather_into_tensor=fake_all_gather,
        )
        parallel = types.SimpleNamespace(
            attn_tp_group=group,
            attn_tp_size=tp_size,
        )

        output = torch.empty(
            (tp_size * rows, width),
            dtype=torch.int32,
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
            dp_attention.attn_tp_all_gather_into_tensor(output, peers[2])

        self.assertEqual(calls, [2, 2, 1])
        self.assertEqual(offset, rows)
        self.assertTrue(torch.equal(output, torch.cat(peers, dim=0)))

    def test_gather_within_budget_is_one_collective(self):
        """An unbounded or small-enough gather keeps the single collective."""
        tp_size, rows, width = 2, 3, 4
        peer = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
        output = torch.empty((tp_size * rows, width), dtype=torch.int32)
        calls = []

        def fake_all_gather(out, local):
            calls.append(local.shape[0])
            out.copy_(torch.cat([local, local + 100], dim=0))

        group = types.SimpleNamespace(all_gather_into_tensor=fake_all_gather)
        parallel = types.SimpleNamespace(attn_tp_group=group, attn_tp_size=tp_size)

        for max_bytes in (0, 1 << 30):
            calls.clear()
            with (
                mock.patch.object(dp_attention, "get_parallel", return_value=parallel),
                mock.patch.object(dp_attention, "is_npu", return_value=True),
                mock.patch.object(
                    dp_attention, "push_all_gather_into_tensor", return_value=False
                ),
                mock.patch.object(
                    envs.SGLANG_NPU_ATTN_TP_ALLGATHER_MAX_BYTES,
                    "get",
                    return_value=max_bytes,
                ),
            ):
                dp_attention.attn_tp_all_gather_into_tensor(output, peer)
            self.assertEqual(calls, [rows])
            self.assertTrue(torch.equal(output, torch.cat([peer, peer + 100], dim=0)))


if __name__ == "__main__":
    unittest.main()
