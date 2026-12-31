# SPDX-License-Identifier: Apache-2.0
"""Separate all-gather outputs must preserve whole ranks on every axis."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed.group_coordinator import GroupCoordinator


class _Case(NamedTuple):
    description: str
    inputs: list[torch.Tensor]
    dim: int
    separate: bool
    expected: list[torch.Tensor] | torch.Tensor | type[AssertionError]


def _check_all_gather(rank: int, rendezvous: str) -> None:
    with ExitStack() as cleanup:
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=30),
        )
        cleanup.callback(dist.destroy_process_group)
        group = GroupCoordinator([[0, 1]], rank, "gloo", use_device_communicator=False)
        cleanup.callback(group.destroy)

        parts = [torch.arange(6).reshape(2, 3) + offset for offset in (0, 100)]
        transposed = [part.T for part in parts]
        empty = [part[:, :0] for part in parts]
        cases = (
            _Case("leading axis", parts, 0, True, parts),
            _Case("last axis", parts, 1, True, parts),
            _Case("negative axis on strided inputs", transposed, -1, True, transposed),
            _Case("empty columns", empty, 1, True, empty),
            _Case("lowest valid axis", parts, -2, False, torch.cat(parts, dim=0)),
            _Case("concatenated columns", parts, 1, False, torch.cat(parts, dim=1)),
            _Case("above range", parts, 2, True, AssertionError),
            _Case("below range", parts, -3, True, AssertionError),
        )
        for description, inputs, dim, separate, expected in cases:
            data = inputs[rank].clone()
            if isinstance(expected, type):
                with pytest.raises(expected, match="Invalid dim"):
                    group.all_gather(data, dim=dim, separate_tensors=separate)
                continue
            actual = group.all_gather(data, dim=dim, separate_tensors=separate)
            torch.testing.assert_close(
                actual,
                expected,
                msg=lambda detail: f"{description} on rank {rank}\n{detail}",
            )


def test_all_gather_rank_order(tmp_path: Path) -> None:
    # Other tests may have initialized a default process group in the parent.
    rendezvous = (tmp_path / "rendezvous").as_uri()
    with ProcessPoolExecutor(
        max_workers=2, mp_context=get_context("forkserver")
    ) as pool:
        workers = [
            pool.submit(_check_all_gather, rank, rendezvous) for rank in range(2)
        ]
        for worker in workers:
            worker.result()
