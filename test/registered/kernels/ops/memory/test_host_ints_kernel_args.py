"""Host int lists as kernel arguments give the values of the copy-engine path."""

import random
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.memory.small_copy import (
    gather_at_host_positions,
    host_ints_to_device,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.track_slots import resolve_track_slots
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestHostIntsKernelArgs(CustomTestCase):
    def test_host_ints_to_device(self):
        rng = random.Random(0)
        for dtype in (torch.int32, torch.int64):
            for sizes in ((1, 1), (3, 5), (0, 4), (16, 16), (64, 64)):
                lists = [
                    [rng.randint(0, 1_100_000) for _ in range(n)] for n in sizes
                ]
                got = host_ints_to_device(lists, dtype, "cuda")
                for g, v in zip(got, lists):
                    self.assertEqual(g.dtype, dtype)
                    torch.testing.assert_close(
                        g.cpu(), torch.tensor(v, dtype=dtype), rtol=0, atol=0
                    )

    def test_gather_matches_resolve_track_slots(self):
        rng = random.Random(1)
        for dtype in (torch.int32, torch.int64):
            mapping = torch.randint(
                1, 1 << 20, (32, 9), dtype=dtype, device="cuda"
            )
            pool = SimpleNamespace(
                req_index_to_mamba_ping_pong_track_buffer_mapping=mapping
            )
            for n in (1, 2, 5, 16, 64):
                rows = torch.tensor(
                    rng.sample(range(32), min(n, 32)) * (n // 32 + 1),
                    dtype=torch.int64,
                    device="cuda",
                )[:n]
                for negatives in (False, True):
                    positions = [
                        -1 if negatives and rng.random() < 0.3 else rng.randint(0, 8)
                        for _ in range(n)
                    ]
                    with envs.SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS.override(False):
                        ref = resolve_track_slots(pool, rows, positions)
                    with envs.SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS.override(True):
                        got = resolve_track_slots(pool, rows, positions)
                    direct = gather_at_host_positions(mapping, rows, positions)
                    for t in (got, direct):
                        self.assertEqual(t.dtype, ref.dtype)
                        torch.testing.assert_close(t, ref, rtol=0, atol=0)

    def test_gather_declines(self):
        mapping = torch.zeros((4, 4), dtype=torch.int64, device="cuda")
        rows = torch.zeros(65, dtype=torch.int64, device="cuda")
        self.assertIsNone(gather_at_host_positions(mapping, rows, [0] * 65))
        self.assertIsNone(gather_at_host_positions(mapping, rows[:2], []))
        self.assertIsNone(gather_at_host_positions(mapping, rows[:3], [0, 1]))
        self.assertIsNone(gather_at_host_positions(mapping.cpu(), rows[:1], [0]))


if __name__ == "__main__":
    unittest.main()
