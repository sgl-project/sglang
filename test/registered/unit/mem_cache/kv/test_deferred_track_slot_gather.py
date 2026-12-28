"""defer_track_slot_gather: resolve_track_slots hands back its first host-position
gather unwritten, and running the deferred gather writes what the direct path writes."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.track_slots import (
    defer_track_slot_gather,
    resolve_track_slots,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestDeferredTrackSlotGather(CustomTestCase):
    def setUp(self):
        mapping = torch.arange(60, device="cuda", dtype=torch.int64).view(6, 10) + 100
        self.pool = SimpleNamespace(
            req_index_to_mamba_ping_pong_track_buffer_mapping=mapping
        )
        self.rows = torch.tensor([4, 1, 3], device="cuda")
        self.positions = [7, -1, 2]

    def test_deferred_gather_matches_direct(self):
        with envs.SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS.override(True):
            direct = resolve_track_slots(self.pool, self.rows, self.positions)
            with defer_track_slot_gather() as deferred:
                out = resolve_track_slots(self.pool, self.rows, self.positions)
                # Only the first gather of the block is deferred.
                second = resolve_track_slots(self.pool, self.rows, self.positions)
            self.assertEqual(len(deferred), 1)
            self.assertIs(deferred[0].out, out)
            self.assertTrue(torch.equal(second, direct))
            deferred[0].run()
            self.assertTrue(torch.equal(out, direct))
            self.assertEqual(direct.tolist(), [147, 0, 132])
            # Outside the block nothing is deferred.
            again = resolve_track_slots(self.pool, self.rows, self.positions)
            self.assertTrue(torch.equal(again, direct))

    def test_not_deferred_without_host_ints(self):
        with envs.SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS.override(False):
            with defer_track_slot_gather() as deferred:
                out = resolve_track_slots(self.pool, self.rows, self.positions)
            self.assertEqual(deferred, [])
            self.assertEqual(out.tolist(), [147, 0, 132])


if __name__ == "__main__":
    unittest.main()
