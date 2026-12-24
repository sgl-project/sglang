"""VMM materialization errors agreed over a real 2-rank gloo group.

Rank 1's materialize raises on one request of three. Both ranks must reject
exactly that request with the same message, once through the gloo flag and
once through the shared-memory exchange (SGLANG_OPT_SCHEDULER_SHM_SYNC=1).
"""

import os
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed
import torch.multiprocessing

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler_components import shm_tag_exchange
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_FAILED = "Multimodal feature reconstruction failed (rank 1: RuntimeError: copy failed)"


class _Request:
    positional_embed_overrides = None

    def __init__(self, mm_inputs):
        self.mm_inputs = mm_inputs


def _agree_on_errors(rank: int, init_file: str, shm_sync: bool) -> None:
    # Ranks that disagree on a collective must fail the test, not hang CI.
    os.environ["TORCH_DISTRIBUTED_DEFAULT_TIMEOUT"] = "60"
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    group = torch.distributed.group.WORLD

    def materialize(mm_inputs, **_kwargs):
        if rank == 1 and mm_inputs == "bad":
            raise RuntimeError("copy failed")
        return mm_inputs

    scheduler = object.__new__(scheduler_module.Scheduler)
    scheduler.dp_tp_cpu_group = group
    scheduler.model_config = SimpleNamespace(requires_mm_token_modalities=False)
    scheduler.mm_feature_receive_budget = SimpleNamespace(materialize=materialize)

    max_reduces = []
    real_all_reduce = torch.distributed.all_reduce

    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None):
        if op == torch.distributed.ReduceOp.MAX:
            max_reduces.append(tensor.dtype)
        return real_all_reduce(tensor, op=op, group=group)

    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(shm_sync),
            patch.object(
                shm_tag_exchange,
                "get_device",
                return_value=SimpleNamespace(sleep_on_idle=False),
            ),
            patch.object(scheduler_module, "TokenizedGenerateReqInput", _Request),
            patch.object(torch.distributed, "all_reduce", side_effect=all_reduce),
            patch.object(
                torch.distributed,
                "all_gather_object",
                wraps=torch.distributed.all_gather_object,
            ) as all_gather,
        ):
            got = [
                scheduler._materialize_cuda_vmm_inputs(_Request(mm_inputs))
                for mm_inputs in ("good", "bad", "good")
            ]
        assert got == [[None], [_FAILED], [None]], (rank, got)
        assert all_gather.call_count == 1, all_gather.call_count
        exchange = shm_tag_exchange.get_shm_exchange(group, kind="vmm_errors")
        if shm_sync:
            assert max_reduces == [], max_reduces
            assert exchange.seq == 3, exchange.seq
            exchange.close()
        else:
            assert max_reduces == [torch.int32] * 3, max_reduces
            assert exchange is None
    finally:
        torch.distributed.destroy_process_group()


class TestVmmErrorExchangeAtStartup(CustomTestCase):
    def test_other_transports_create_no_exchange(self):
        scheduler = object.__new__(scheduler_module.Scheduler)
        scheduler.dp_tp_cpu_group = object()
        with (
            patch.object(
                scheduler_module,
                "get_mm",
                return_value=SimpleNamespace(mm_feature_transport="default"),
            ),
            patch.object(scheduler_module, "get_shm_exchange") as get_exchange,
        ):
            scheduler.maybe_init_mm_feature_receive_budget()
        get_exchange.assert_not_called()
        self.assertIsNone(scheduler.mm_feature_receive_budget)


def _agree_on_cp_errors(rank: int, init_file: str) -> None:
    """When attention DP+CP leaves dp_tp_cpu_group at size 1, CP peers still vote."""
    os.environ["TORCH_DISTRIBUTED_DEFAULT_TIMEOUT"] = "60"
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    cp_group = torch.distributed.group.WORLD
    # Size-1 attn_tp group per rank, matching TP=4 / DP=2 / CP=2.
    single_tp_group = torch.distributed.new_group(ranks=[rank], backend="gloo")

    def materialize(mm_inputs, **_kwargs):
        if rank == 1 and mm_inputs == "bad":
            raise RuntimeError("copy failed")
        return mm_inputs

    class _CpConsensusScheduler(scheduler_module.Scheduler):
        def __init__(self):
            self.dp_tp_cpu_group = single_tp_group
            self.attn_cp_cpu_group = cp_group
            self.tp_cpu_group = None
            self.model_config = SimpleNamespace(requires_mm_token_modalities=False)
            self.mm_feature_receive_budget = SimpleNamespace(materialize=materialize)

    scheduler = _CpConsensusScheduler()

    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(False),
            patch.object(scheduler_module, "TokenizedGenerateReqInput", _Request),
        ):
            got = [
                scheduler._materialize_cuda_vmm_inputs(_Request(mm_inputs))
                for mm_inputs in ("good", "bad")
            ]
        assert got == [[None], [_FAILED]], (rank, got)
    finally:
        torch.distributed.destroy_process_group()


class TestVmmErrorConsensus(CustomTestCase):
    def _spawn(self, shm_sync: bool) -> None:
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _agree_on_errors,
                args=(str(Path(directory) / "gloo-init"), shm_sync),
                nprocs=2,
                join=True,
            )

    def test_one_rank_failure_rejects_the_request_on_every_rank_over_gloo(self):
        self._spawn(shm_sync=False)

    def test_one_rank_failure_rejects_the_request_on_every_rank_over_shm(self):
        self._spawn(shm_sync=True)

    def test_one_cp_peer_failure_rejects_across_cp_when_attn_tp_size_is_one(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _agree_on_cp_errors,
                args=(str(Path(directory) / "gloo-cp-init"),),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
