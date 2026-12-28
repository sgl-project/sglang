"""DSpark IPC candidate exchange on four ranks."""

import functools
import unittest

import torch
import torch.distributed as dist

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.srt.utils.network import get_open_port
from sglang.test.amd.minimax_m31 import has_minimax_tp4_ops
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.minimax_indexer_cp_ipc import _run_exchange, _spawn
from sglang.test.test_utils import CustomTestCase

# backend-specific: the exchange is gfx950 HIP IPC; the suite's MI35x box supplies 4 GPUs
register_amd_ci(est_time=60, suite="base-c-test-large-8-gpu-amd-mi35x")

CASES = ((64, 8, False, 2, 1),)


def _run_tp4_index(rank: int, port: int):
    from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
    from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono
    from sglang.srt.plugins import load_plugins

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    load_plugins()
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4
    )
    pool = None
    try:
        # Cross the 13-bit boundary, then put an entire wave of ties
        # beyond it to exercise the rank-owned selector's overflow path.
        boundary = 128 * 8192 + 8
        bound = boundary + 64 * 128
        attention = mono.prepare("sparse_attention", device, Nvfp4Cache)
        pool = mono.prepare(
            "verify_index", dist.group.WORLD, device, bound, 8, attention
        )
        pool.warm_up()
        raw = torch.zeros(2, 9216, dtype=torch.uint8, device=device)
        cache = Nvfp4Cache(
            raw[:, :8192].view(2, 128, 64), raw[:, 8192:].view(2, 128, 8)
        )
        # All pages tie. Each row selects the highest valid page IDs first,
        # including the forced last block. Replay changes the live page count.
        for count, limit in (
            (1, 4096),
            (3, 4096),
            (3, boundary),
            (3, bound),
            (129, 4096),
        ):
            table = torch.zeros(count, limit, dtype=torch.int32, device=device)
            ids = torch.arange(count, dtype=torch.int32, device=device)
            lens = torch.arange(limit - 11, limit - 3, device=device).repeat(count)
            q = torch.ones((count * 8, 1, 128), dtype=torch.bfloat16, device=device)

            def select():
                step = pool(table, ids, lens, limit)
                top, _ = step(q, cache, 0, 1)
                return top

            select()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = select()
            for _ in range(3):
                graph.replay()
                offsets = torch.arange(16, dtype=torch.int32, device=device)
                expected = ((lens.int() - 1) // 128)[:, None] - offsets
                torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
                lens.sub_(128)
    finally:
        if pool is not None:
            pool.close()
        dist.destroy_process_group()


@unittest.skipUnless(
    is_hip() and is_gfx95_supported(),
    "MiniMax indexer CP is gfx950-only",
)
class TestMiniMaxIndexerCPExchange(CustomTestCase):
    def test_exchange_matches_the_native_selector_on_four_ranks(self):
        self._check_four_ranks(functools.partial(_run_exchange, cases=CASES))

    @unittest.skipUnless(
        has_minimax_tp4_ops(), "requires the MiniMax TP4 operators in sgl-amd-mono"
    )
    def test_tp4_verify_replay_covers_padded_context(self):
        self._check_four_ranks(_run_tp4_index)

    def _check_four_ranks(self, target):
        if torch.cuda.device_count() < 4:
            self.skipTest("needs 4 GPUs")
        procs = _spawn(target, get_open_port())
        for proc in procs:
            proc.join(timeout=600)
        hung = [proc for proc in procs if proc.is_alive()]
        for proc in hung:
            proc.kill()
        self.assertFalse(hung, "an exchange rank hung")
        self.assertEqual([proc.exitcode for proc in procs], [0] * 4)


if __name__ == "__main__":
    unittest.main()
