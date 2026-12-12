"""Regression tests for PD-decode Mamba state handling.

Under PD disaggregation the decode worker receives the request's recurrent (GDN)
state from prefill by writing it into a freshly allocated Mamba slot. The first
forward must not clear that slot: clearing zeroes the transferred state, which
corrupts the recurrent state and produces garbled tokens (most visible with
speculative verification, where draft and target agree on the garbage).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _make_req(pool_idx: int = 3, cow_src_index=None, needs_clear: bool = True):
    req = SimpleNamespace()
    req.kv = SimpleNamespace(
        mamba_cow_src_index=cow_src_index,
        mamba_pool_idx=torch.tensor(pool_idx, dtype=torch.int32),
        mamba_needs_clear=needs_clear,
    )
    return req


def _collect(reqs, mode: str):
    """Run the unbound helper with a stub batch and a mocked runtime context."""
    batch = SimpleNamespace()
    with patch(
        "sglang.srt.managers.schedule_batch.get_disagg",
        return_value=SimpleNamespace(disaggregation_mode=mode),
    ):
        ScheduleBatch._collect_deferred_mamba_cow_and_clear(batch, reqs)
    return batch


class TestMambaPDDeferredClear(unittest.TestCase):
    def test_decode_does_not_clear_transferred_state(self):
        req = _make_req()
        batch = _collect([req], "decode")
        self.assertIsNone(batch.mamba_clear_indices)
        self.assertFalse(req.kv.mamba_needs_clear)

    def test_prefill_still_clears(self):
        req = _make_req()
        batch = _collect([req], "prefill")
        self.assertIsNotNone(batch.mamba_clear_indices)
        self.assertTrue(
            torch.equal(
                batch.mamba_clear_indices, torch.tensor([3], dtype=torch.int32)
            )
        )
        self.assertFalse(req.kv.mamba_needs_clear)

    def test_aggregated_still_clears(self):
        req = _make_req()
        batch = _collect([req], "null")
        self.assertIsNotNone(batch.mamba_clear_indices)
        self.assertFalse(req.kv.mamba_needs_clear)

    def test_cow_path_unchanged(self):
        # A COW source wins over the clear path on every role; PD decode must
        # keep the COW copy and must not also schedule a clear.
        req = _make_req(
            cow_src_index=torch.tensor([7], dtype=torch.int32), needs_clear=True
        )
        batch = _collect([req], "decode")
        self.assertIsNone(batch.mamba_clear_indices)
        self.assertIsNotNone(batch.mamba_cow_src_indices)
        self.assertIsNotNone(batch.mamba_cow_dst_indices)
        self.assertFalse(req.kv.mamba_needs_clear)


if __name__ == "__main__":
    unittest.main()
