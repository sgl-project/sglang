# SPDX-License-Identifier: Apache-2.0
"""Rank agreement between local TLX setup work and the next collective."""

from contextlib import contextmanager

import torch.distributed as dist


@contextmanager
def setup_phase(cpu_group, world_size: int, phase: str):
    """All ranks report the outcome of local work before any rank proceeds."""
    if world_size == 1:
        yield
        return

    error = None
    try:
        yield
    except Exception as exc:
        error = exc

    status = [None] * world_size
    local = None if error is None else f"{type(error).__name__}: {error}"
    dist.all_gather_object(status, local, group=cpu_group)
    failed = [f"rank {rank}: {reason}" for rank, reason in enumerate(status) if reason]
    if failed:
        raise RuntimeError(
            f"Muse Spark monokernels {phase} failed on " + "; ".join(failed)
        ) from error
