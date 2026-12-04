"""Sampler._sync_token_ids_across_tp reduces sampled token ids with min across a two-rank TP group."""

import socket
import unittest
from types import SimpleNamespace
from unittest import mock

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

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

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


class TestSamplerTokenIdSync(CustomTestCase):
    def test_grammar_sync_uses_pynccl_with_outside_graphs_flag(self):
        pynccl_comm = mock.Mock()
        group = mock.Mock()
        ids = torch.tensor([5, 1, 7])
        with (
            mock.patch.object(
                sampler_module,
                "pynccl_comm_for_device_group",
                side_effect=lambda g, t: pynccl_comm if g is group else None,
            ),
            mock.patch.object(dist, "get_world_size", return_value=2),
            mock.patch.object(torch.distributed, "all_reduce") as all_reduce,
        ):
            _sampler(group)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        all_reduce.assert_not_called()
        pynccl_comm.all_reduce.assert_called_once_with(ids, op=dist.ReduceOp.MIN)

    def test_two_rank_group_still_reduces_with_min(self):
        ctx = mp.get_context("fork")
        with ctx.Manager() as manager:
            results = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(
                    target=run_in_child, args=(_two_rank_worker, rank, port, results)
                )
                for rank in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            self.assertEqual([p.exitcode for p in procs], [0, 0])
            self.assertEqual(dict(results), {0: [3, 1, 7], 1: [3, 1, 7]})


if __name__ == "__main__":
    unittest.main()
