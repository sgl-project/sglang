"""Sampler._sync_token_ids_across_tp broadcasts each TP sync group's rank-0 token IDs."""

import socket
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    run_in_child,
)

maybe_stub_sgl_kernel()

from sglang.srt.layers.sampler import Sampler

register_cpu_ci(est_time=32, suite="base-a-test-cpu")

_GRAMMAR_BATCH = SimpleNamespace(grammars=[object()])


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sampler(group) -> Sampler:
    # Only the attribute _sync_token_ids_across_tp reads; the constructor needs a model.
    s = Sampler.__new__(Sampler)
    s.tp_sync_group = group
    return s


def _two_rank_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        world_i64 = torch.tensor(
            [5, 1, 7] if rank == 0 else [3, 4, 7], dtype=torch.int64
        )
        _sampler(dist.group.WORLD)._sync_token_ids_across_tp(world_i64, _GRAMMAR_BATCH)

        world_i32 = torch.tensor([9, 2] if rank == 0 else [4, 8], dtype=torch.int32)
        _sampler(dist.group.WORLD)._sync_token_ids_across_tp(world_i32, _GRAMMAR_BATCH)

        default_grp = torch.tensor([6, 2] if rank == 0 else [1, 9], dtype=torch.int64)
        _sampler(None)._sync_token_ids_across_tp(default_grp, _GRAMMAR_BATCH)

        results[rank] = (world_i64.tolist(), world_i32.tolist(), default_grp.tolist())
    finally:
        dist.destroy_process_group()


def _subgroup_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4
    )
    try:
        # Both subgroups must be created in the same order on every rank.
        group_a = dist.new_group([0, 1])
        group_b = dist.new_group([2, 3])
        my_group = group_a if rank < 2 else group_b
        inputs = {0: [5, 1, 7], 1: [3, 4, 7], 2: [9, 2, 8], 3: [4, 6, 8]}
        ids = torch.tensor(inputs[rank], dtype=torch.int64)
        _sampler(my_group)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        results[rank] = ids.tolist()
    finally:
        dist.destroy_process_group()


class TestSamplerTokenIdSync(CustomTestCase):
    def _run_ranks(self, world_size: int, worker) -> dict:
        ctx = mp.get_context("fork")
        with ctx.Manager() as manager:
            results = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(target=run_in_child, args=(worker, rank, port, results))
                for rank in range(world_size)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            self.assertEqual([p.exitcode for p in procs], [0] * world_size)
            return dict(results)

    def test_two_rank_group_broadcasts_rank0_tokens(self):
        expected = ([5, 1, 7], [9, 2], [6, 2])
        self.assertEqual(
            self._run_ranks(2, _two_rank_worker), {0: expected, 1: expected}
        )

    def test_subgroups_broadcast_each_group_leader(self):
        self.assertEqual(
            self._run_ranks(4, _subgroup_worker),
            {0: [5, 1, 7], 1: [5, 1, 7], 2: [9, 2, 8], 3: [9, 2, 8]},
        )


if __name__ == "__main__":
    unittest.main()
