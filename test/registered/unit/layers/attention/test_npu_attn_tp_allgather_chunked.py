"""The HCCL size cap must preserve rank-major output, including logits buffers."""

import types
import unittest
from unittest import mock

import torch

import sglang.srt.layers.dp_attention as dp_attention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuAttentionTpChunkedAllGather(CustomTestCase):
    def _gather(self, output, local, tp_size, max_bytes):
        peers = [local + 10000 * rank for rank in range(tp_size)]
        calls = []
        offset = 0

        def fake_all_gather(out, chunk):
            nonlocal offset

            rows = chunk.shape[0]
            expected = torch.cat([peer[offset : offset + rows] for peer in peers])

            self.assertEqual(out.numel(), expected.numel())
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
                dp_attention, "_NPU_ATTN_TP_ALLGATHER_MAX_BYTES", max_bytes
            ),
        ):
            result = dp_attention.attn_tp_all_gather_into_tensor(output, local)
        return result, calls, peers

    def test_preserves_rank_major_order(self):
        tp_size, rows, width = 4, 5, 3
        local = torch.arange(rows * width, dtype=torch.int32).view(rows, width)

        for shape in ((tp_size * rows, width), (tp_size, rows, width)):
            for max_bytes, expected in ((240, [5]), (96, [2, 2, 1])):
                with self.subTest(shape=shape, max_bytes=max_bytes):
                    output = torch.empty(shape, dtype=local.dtype)
                    result, calls, peers = self._gather(
                        output, local, tp_size, max_bytes
                    )
                    self.assertIs(result, output)
                    self.assertEqual(calls, expected)
                    torch.testing.assert_close(output.view(-1, width), torch.cat(peers))


if __name__ == "__main__":
    unittest.main()
