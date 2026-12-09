"""A verify step skips metadata nothing reads: the Mamba track-slot gather when no
request has a slot, and the Triton verify graph buffers under DCP window verify."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.managers import schedule_batch
from sglang.srt.managers.schedule_batch import (
    _gather_mamba_track_indices,
    set_mamba_track_indices_from_reqs,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _batch(next_track_idx):
    mapping = torch.arange(40, dtype=torch.int32).view(10, 4) + 100
    reqs = [
        SimpleNamespace(kv=SimpleNamespace(mamba_next_track_idx=i))
        for i in next_track_idx
    ]
    batch = SimpleNamespace(
        reqs=reqs,
        req_pool_indices=torch.tensor([3, 7, 1][: len(reqs)]),
        req_to_token_pool=SimpleNamespace(
            req_index_to_mamba_ping_pong_track_buffer_mapping=mapping
        ),
    )
    return batch, mapping


class TestMambaTrackIndices(unittest.TestCase):
    def test_no_slot_is_the_gathers_zeros_without_a_copy(self):
        for next_idx, positions in (
            ([None, None, None], None),
            ([2, 0, None], [-1, -1, 3]),
        ):
            batch, mapping = _batch(next_idx)
            want = _gather_mamba_track_indices(
                mapping, batch.req_pool_indices, torch.full((3,), -1)
            )
            with patch.object(
                schedule_batch,
                "async_h2d",
                side_effect=AssertionError("no slot needs no copy"),
            ):
                set_mamba_track_indices_from_reqs(batch, positions)
            got = batch.mamba_track_indices
            self.assertEqual((got.dtype, got.device), (want.dtype, want.device))
            self.assertTrue(torch.equal(got, want))

    def test_a_slot_still_gathers(self):
        batch, mapping = _batch([2, 0, None])
        set_mamba_track_indices_from_reqs(batch, [1, -1, 3])
        want = _gather_mamba_track_indices(
            mapping, batch.req_pool_indices, torch.tensor([1, -1, -1])
        )
        self.assertTrue(torch.equal(batch.mamba_track_indices, want))
        self.assertEqual(batch.mamba_track_indices.tolist(), [113, 0, 0])


class TestDcpWindowVerifyBuffers(unittest.TestCase):
    def test_dcp_window_verify_fills_no_verify_buffer(self):
        """MlaDcpWindowVerify reads req_to_token and positions only: the graph
        replay leaves the qo / kv / mask indptrs and the verify mask alone."""
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.mla_dcp_window_verify = object()
        backend.qo_indptr = torch.full((9,), -5, dtype=torch.int32)
        backend.kv_indptr = torch.full((9,), -5, dtype=torch.int32)
        backend.mask_indptr = torch.full((9,), -5, dtype=torch.int64)
        spec_info = SimpleNamespace(custom_mask=None, num_tokens_per_req=6)
        out = TritonAttnBackend._update_target_verify_buffers(
            backend, None, 8, torch.arange(8) + 100, spec_info, torch.arange(8)
        )
        self.assertEqual(out, (None, None, None, None))
        for buf in (backend.qo_indptr, backend.kv_indptr, backend.mask_indptr):
            self.assertTrue(bool((buf == -5).all()))


if __name__ == "__main__":
    unittest.main()
