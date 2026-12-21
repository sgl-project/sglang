"""Muse Spark sequence-parallel prefill: staging into the TLX workspace allocates nothing when it cannot be used.

Without a workspace (the default), or with one too small for the rows, padding the attention output for the
Ulysses all-to-all and staging the reduce-scatter input must allocate only what the fallback path itself needs:
nothing for rows that are already padded and contiguous, one tensor when padding is needed, and only the output
shard for the reduce-scatter. A fitting workspace takes the padded rows with no allocation. The same holds for the
attention output the backend writes straight into the workspace (``_attn_into_symmetric``).
"""

import types
import unittest
from unittest import mock

import torch

from sglang.srt.rocm_muse_spark import sequence_parallel
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

COLS = 1024
ROWS = 512


class _Workspace:
    """The part of ``tlx_collectives_all_reduce.Workspace`` the staging helpers use, over ``max_numel`` BF16."""

    def __init__(self, max_numel):
        self.max_numel = max_numel
        self._input = torch.zeros(max_numel, dtype=torch.bfloat16, device="cuda")

    def input(self, numel, dtype):
        return self._input.view(torch.uint8)[: numel * dtype.itemsize].view(dtype)

    def offset(self, x):
        start = x.data_ptr() - self._input.data_ptr()
        end = start + x.numel() * x.element_size()
        return start if 0 <= start and end <= 2 * self.max_numel else None


class _Attention:
    """An attention module whose backend returns ``out``, or writes it into ``forward_batch._attn_output`` when the
    caller hands one over, as the breakable prefill graph's backends do."""

    def __init__(self, out):
        self.out = out
        self.attn = self
        self.tp_q_head_num = 8
        self.v_head_dim = out.shape[1] // 8

    def __call__(self, q, k, v, forward_batch):
        dest = forward_batch._attn_output
        if dest is None:
            return self.out
        dest.copy_(self.out)
        return dest


def _allocations(fn):
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    result = fn()
    torch.cuda.synchronize()
    return result, torch.cuda.memory_stats()["allocation.all.allocated"] - before


def _rows(n):
    return torch.randn(n, COLS, device="cuda").to(torch.bfloat16)


@unittest.skipUnless(torch.cuda.is_available(), "counts caching-allocator allocations")
class TestWorkspaceStagingAllocations(unittest.TestCase):
    def _with_workspace(self, workspace):
        patch = mock.patch.object(sequence_parallel, "_tlx_ws", workspace)
        patch.start()
        self.addCleanup(patch.stop)

    def _check_fallback_padding(self):
        padded = _rows(ROWS)
        out, count = _allocations(
            lambda: sequence_parallel._pad_rows_symmetric(padded, ROWS)
        )
        self.assertEqual(count, 0)
        self.assertEqual(out.data_ptr(), padded.data_ptr())

        short = _rows(ROWS - 3)
        out, count = _allocations(
            lambda: sequence_parallel._pad_rows_symmetric(short, ROWS)
        )
        self.assertEqual(count, 1)
        self.assertTrue(torch.equal(out[: ROWS - 3], short))
        self.assertFalse(out[ROWS - 3 :].any())

    def test_padding_without_workspace(self):
        self._with_workspace(None)
        self._check_fallback_padding()

    def test_padding_with_undersized_workspace(self):
        self._with_workspace(_Workspace(ROWS * COLS // 2))
        self._check_fallback_padding()

    def test_padding_into_workspace(self):
        workspace = _Workspace(ROWS * COLS)
        self._with_workspace(workspace)
        for n in (ROWS, ROWS - 3):
            x = _rows(n)
            out, count = _allocations(
                lambda: sequence_parallel._pad_rows_symmetric(x, ROWS)
            )
            self.assertEqual(count, 0)
            self.assertIsNotNone(workspace.offset(out))
            self.assertTrue(torch.equal(out[:n], x))
            self.assertFalse(out[n:].any())

    def _attn_into_symmetric(self, attention):
        v = attention.out[:0]
        forward_batch = types.SimpleNamespace(_attn_output=None)
        return _allocations(
            lambda: sequence_parallel._attn_into_symmetric(
                attention, attention.out, None, v, forward_batch, ROWS
            )
        )

    def test_attention_output_without_fitting_workspace(self):
        for workspace in (None, _Workspace(ROWS * COLS // 2)):
            self._with_workspace(workspace)
            attention = _Attention(_rows(ROWS))
            out, count = self._attn_into_symmetric(attention)
            self.assertEqual(count, 0)
            self.assertEqual(out.data_ptr(), attention.out.data_ptr())

    def test_attention_output_into_workspace(self):
        workspace = _Workspace(ROWS * COLS)
        self._with_workspace(workspace)
        attention = _Attention(_rows(ROWS))
        out, count = self._attn_into_symmetric(attention)
        self.assertEqual(count, 0)
        self.assertIsNotNone(workspace.offset(out))
        self.assertTrue(torch.equal(out, attention.out))

    def test_reduce_scatter_with_undersized_workspace(self):
        world = 8
        self._with_workspace(_Workspace(ROWS * COLS // 2))
        group = types.SimpleNamespace(
            world_size=world,
            reduce_scatter_tensor=lambda out, full: out.copy_(full[: out.shape[0]]),
        )
        full = _rows(ROWS)
        with mock.patch.object(
            sequence_parallel,
            "get_parallel",
            return_value=types.SimpleNamespace(tp_group=group),
        ):
            out, count = _allocations(
                lambda: sequence_parallel.sp_reduce_scatter(full, ROWS)
            )
        self.assertEqual(count, 1)
        self.assertTrue(torch.equal(out, full[: ROWS // world]))


if __name__ == "__main__":
    unittest.main()
