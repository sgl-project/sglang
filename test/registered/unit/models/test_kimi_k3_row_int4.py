"""Unit tests for the routing of Kimi-K3's row-sharded INT4 collectives
(SGLANG_ROCM_K3_ROW_INT4, kimi_k3_amd/row_int4.py)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.models.kimi_k3_amd import row_int4
from sglang.test.test_utils import CustomTestCase


def _comm(calls):
    """A _RowInt4 over mocked communicators, built without the GPU handshake."""
    comm = row_int4._RowInt4.__new__(row_int4._RowInt4)
    comm.calls = frozenset(calls)
    comm._qr = 1 if comm.calls & {"shared", "attn"} else None
    comm._rsag = mock.Mock() if "stream" in comm.calls else None
    comm._rsag_last = None
    return comm


def _rs_pair(rows=2, hidden=8, dtype=torch.bfloat16):
    out = torch.empty(rows, hidden, dtype=dtype)
    return out, torch.empty(rows * row_int4._WORLD_SIZE, hidden, dtype=dtype)


class TestEnabledCalls(CustomTestCase):
    def _calls(self, value):
        with envs.SGLANG_ROCM_K3_ROW_INT4.override(value):
            return row_int4.enabled_calls()

    def test_parses_the_comma_list(self):
        self.assertEqual(self._calls(""), frozenset())
        self.assertEqual(self._calls(" shared, attn "), {"shared", "attn"})
        self.assertEqual(self._calls("attn,stream"), {"attn", "stream"})

    def test_rejects_unknown_calls_and_a_lone_stream(self):
        with self.assertRaises(ValueError):
            self._calls("shared,latent")
        # the all-gather alternates with an INT4 reduce-scatter on the same instance
        with self.assertRaises(ValueError):
            self._calls("stream")


class TestRouting(CustomTestCase):
    def setUp(self):
        self.qr_reduce_scatter = mock.Mock()
        fake = SimpleNamespace(qr_reduce_scatter=self.qr_reduce_scatter)
        patches = [
            mock.patch.dict(sys.modules, {"aiter.ops.quick_reduce_scatter": fake}),
            mock.patch.object(row_int4, "_capturing", return_value=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_quick_rs_ag_alternates_and_the_rest_falls_back(self):
        """attn RS, shared RS, stream AG per layer: the RS right after an AG takes
        the QuickRsAg slot, the other RS AITER's, and an AG that does not follow a
        QuickRsAg RS stays BF16."""
        comm = _comm({"shared", "attn", "stream"})
        out, full = _rs_pair()
        shard, gathered = _rs_pair()
        for _ in range(2):
            self.assertTrue(comm.reduce_scatter("attn", out, full))
            self.assertTrue(comm.reduce_scatter("shared", out, full))
            self.assertTrue(comm.all_gather(gathered, shard))
        self.assertEqual(comm._rsag.reduce_scatter.call_count, 2)
        self.assertEqual(comm._rsag.all_gather.call_count, 2)
        self.assertEqual(self.qr_reduce_scatter.call_count, 2)
        self.assertFalse(comm.all_gather(gathered, shard))
        self.assertEqual(comm._rsag.all_gather.call_count, 2)

    def test_without_the_stream_every_rs_takes_aiter(self):
        comm = _comm({"shared"})
        out, full = _rs_pair()
        self.assertTrue(comm.reduce_scatter("shared", out, full))
        self.assertFalse(comm.reduce_scatter("attn", out, full))
        self.assertEqual(self.qr_reduce_scatter.call_count, 1)

    def test_declines_what_the_kernels_do_not_take(self):
        comm = _comm({"shared", "attn", "stream"})
        out, full = _rs_pair(dtype=torch.float32)
        self.assertFalse(comm.reduce_scatter("attn", out, full))
        out, full = _rs_pair()
        self.assertFalse(comm.reduce_scatter("attn", out, full[:-1]))
        with mock.patch.object(row_int4, "_MAX_BYTES", full.numel()):
            self.assertFalse(comm.reduce_scatter("attn", out, full))
        with mock.patch.object(row_int4, "_capturing", return_value=True):
            self.assertFalse(comm.reduce_scatter("attn", out, full))
        self.assertEqual(self.qr_reduce_scatter.call_count, 0)
        comm._rsag.reduce_scatter.assert_not_called()

    def test_module_calls_fall_back_to_the_group(self):
        group = mock.Mock()
        out, full = _rs_pair()
        with mock.patch.object(row_int4, "_comm", None):
            self.assertFalse(row_int4.takes("attn"))
            row_int4.reduce_scatter("attn", out, full, group)
            row_int4.all_gather(full, out, group)
        group.reduce_scatter_tensor.assert_called_once_with(out, full)
        group.all_gather_into_tensor.assert_called_once_with(full, out)


if __name__ == "__main__":
    unittest.main()
