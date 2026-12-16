"""CPU checks for the BF16 V2 call contract. No NPU runtime is required."""

import sys
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.attention.longcat_indexer import (
    LongCatVerifyIndexer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _inputs(lengths):
    n = len(lengths)
    return (
        torch.empty((4 * n, 32, 128), dtype=torch.bfloat16),
        torch.empty((3, 128, 1, 128), dtype=torch.bfloat16),
        torch.empty((4 * n, 32), dtype=torch.bfloat16),
        torch.arange(4, 4 * n + 1, 4),
        torch.tensor(lengths),
        torch.zeros((n, 513), dtype=torch.int32),
    )


class TestLongCatVerifyIndexer(CustomTestCase):
    def test_causal_lengths_and_schedule_scope(self):
        ops = Mock()
        ops.lightning_indexer_v2.return_value = (Mock(), Mock())
        indexer = LongCatVerifyIndexer()
        args = _inputs([4, 65540])
        with patch.dict(sys.modules, {"sgl_kernel_npu.operators.indexer": ops}):
            result = indexer(*args)
            self.assertIs(result, ops.longcat_restore_windows.return_value)
            meta = ops.lightning_indexer_v2_metadata.call_args
            self.assertEqual(meta.args, (32, 1, 128, 1024))
            self.assertEqual(meta.kwargs["max_seqlen_k"], 513 * 128)
            self.assertEqual(meta.kwargs["cu_seqlens_q"].tolist(), [0, 4, 8])
            self.assertEqual(meta.kwargs["seqused_k"].tolist(), [4, 64516])
            selected = ops.lightning_indexer_v2.call_args
            self.assertEqual(selected.args[2].dtype, torch.float32)
            self.assertEqual(selected.kwargs["return_value"], 1)
            self.assertEqual(selected.kwargs["mask_mode"], 3)
            self.assertEqual(selected.kwargs["layout_k"], "PA_BBND")
            self.assertIs(
                selected.kwargs["metadata"],
                ops.lightning_indexer_v2_metadata.return_value,
            )
            visible = ops.longcat_restore_windows.call_args.args[2]
            self.assertEqual(visible.dtype, torch.int32)
            self.assertEqual(visible.tolist(), [1, 2, 3, 4, 65537, 65538, 65539, 65540])

            indexer(*args)
            self.assertEqual(ops.lightning_indexer_v2_metadata.call_count, 1)
            self.assertEqual(ops.lightning_indexer_v2.call_count, 2)
            indexer(*args[:-1], args[-1].clone())
            LongCatVerifyIndexer()(*args)
            self.assertEqual(ops.lightning_indexer_v2_metadata.call_count, 3)

    def test_fallback_before_loading_npu_ops(self):
        indexer = LongCatVerifyIndexer()
        q, k, w, ends, lengths, table = _inputs([1041])
        for query, key, blocks in (
            (q.half(), k, table),
            (q, k.half(), table),
            (q[:3], k, table),
            (q, k[:, :64], table),
            (q, k, table.long()),
            (q, k, table[:, ::2]),
        ):
            self.assertIsNone(indexer(query, key, w, ends, lengths, blocks))


if __name__ == "__main__":
    unittest.main()
