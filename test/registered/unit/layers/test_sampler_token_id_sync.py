"""Sampler._sync_token_ids_across_tp reduces sampled token ids with min across a two-rank TP group."""

import socket
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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

from sglang.srt.layers import sampler as sampler_module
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
        ids = torch.tensor([5, 1, 7]) if rank == 0 else torch.tensor([3, 4, 7])
        _sampler(dist.group.WORLD)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        results[rank] = ids.tolist()
    finally:
        dist.destroy_process_group()


def _xpu_two_rank_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        with (
            patch.object(sampler_module, "_is_xpu", True),
            patch.object(dist, "all_reduce", side_effect=AssertionError),
        ):
            ids = torch.tensor([5, 1, 7]) if rank == 0 else torch.tensor([3, 4, 7])
            _sampler(dist.group.WORLD)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
            statuses = torch.tensor(
                [0, 2, 1] if rank == 0 else [1, 0, 1], dtype=torch.int32
            )
            sampler_module._all_reduce_min_max(
                statuses, op=dist.ReduceOp.MAX, group=dist.group.WORLD
            )
        results[rank] = (ids.tolist(), statuses.tolist())
    finally:
        dist.destroy_process_group()


class TestSamplerTokenIdSync(CustomTestCase):
    def _run_two_ranks(self, worker):
        ctx = mp.get_context("fork")
        with ctx.Manager() as manager:
            results = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(target=run_in_child, args=(worker, rank, port, results))
                for rank in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            self.assertEqual([p.exitcode for p in procs], [0, 0])
            return dict(results)

    def test_two_rank_group_still_reduces_with_min(self):
        self.assertEqual(
            self._run_two_ranks(_two_rank_worker), {0: [3, 1, 7], 1: [3, 1, 7]}
        )

    def test_xpu_reduces_min_and_max_without_all_reduce(self):
        expected = ([3, 1, 7], [1, 2, 1])
        self.assertEqual(
            self._run_two_ranks(_xpu_two_rank_worker), {0: expected, 1: expected}
        )


if __name__ == "__main__":
    unittest.main()
