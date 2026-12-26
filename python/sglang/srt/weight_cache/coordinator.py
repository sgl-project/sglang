# SPDX-License-Identifier: Apache-2.0
"""The coordinator: every rank of a load makes the same decision, or all fail."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Optional, TypeVar

import msgspec
import torch.distributed as dist

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=msgspec.Struct)

# Allow the same skew as the runner's original post-load barrier.
_LOAD_TIMEOUT_S = 480
_LOAD_TIMEOUT = timedelta(seconds=_LOAD_TIMEOUT_S)


def _published_dist_timeout() -> Optional[int]:
    from sglang.srt.runtime_context import get_parallel

    try:
        return get_parallel().dist_timeout
    except ValueError:
        return None


def _resolve_load_timeout() -> timedelta:
    from sglang.srt.environ import envs

    timeout_s = envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.get()
    if timeout_s is not None:
        return timedelta(seconds=timeout_s)

    timeout_s = _LOAD_TIMEOUT_S
    dist_timeout = _published_dist_timeout()
    if dist_timeout is not None and dist_timeout > timeout_s:
        timeout_s = dist_timeout
    return timedelta(seconds=timeout_s)


def _is_barrier_timeout(
    exc: BaseException,
    *,
    elapsed_s: float,
    timeout_s: float,
) -> bool:
    if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
        return True
    # ProcessGroupGloo(wait_all_ranks=True) raises the same RuntimeError for
    # both immediate peer disconnects and deadline expirations; only an actual
    # timeout waits until the configured deadline.
    return timeout_s > 0 and elapsed_s >= timeout_s - min(1.0, timeout_s * 0.05)


class RankMessage(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's input to a collective sync step."""

    error: Optional[str] = None  # why this rank cannot go on
    agree: bytes = b""  # must be equal on every rank
    payload: bytes = b""  # gathered and returned as is


def decode_payloads(messages: list[RankMessage], payload_type: type[T]) -> list[T]:
    """Decode each message's msgpack payload into a typed ``payload_type`` struct."""
    return [
        msgspec.msgpack.decode(msg.payload, type=payload_type, strict=True)
        for msg in messages
    ]


def sync_ranks(
    *,
    group: Optional[GroupCoordinator],
    message: RankMessage,
    timeout: Optional[timedelta] = None,
) -> list[RankMessage]:
    """A barrier, then one gather of every rank's message, in rank order.

    ``group`` is every rank of the load (see utils.resolve_load_group);
    None is a rank that decides alone, which gets ``[message]`` after the same
    checks.
    Raises the same report, naming each failing rank, on every rank if any
    message has an error or the agree values differ.
    """
    if group is None or group.world_size == 1:
        messages = [message]
    else:
        # A rank reporting an error still participates in both collectives.
        # Keep Gloo's missing-rank diagnostics if a process never arrives.
        if dist.get_backend(group.cpu_group) == "mooncake-cpu":
            group.barrier()  # Mooncake has no monitored barrier.
        else:
            effective_timeout = _resolve_load_timeout() if timeout is None else timeout
            started_at = time.monotonic()
            try:
                dist.monitored_barrier(
                    group=group.cpu_group,
                    timeout=effective_timeout,
                    wait_all_ranks=True,
                )
            except (RuntimeError, TimeoutError) as exc:
                if timeout is None:
                    elapsed_s = time.monotonic() - started_at
                    timeout_s = effective_timeout.total_seconds()
                    if _is_barrier_timeout(
                        exc, elapsed_s=elapsed_s, timeout_s=timeout_s
                    ):
                        logger.error(
                            "Post-load barrier failed after %.1fs (configured "
                            "timeout: %ss). Consider increasing "
                            "SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S, or "
                            "--dist-timeout if the environment variable is unset.",
                            elapsed_s,
                            int(timeout_s),
                        )
                    else:
                        logger.error(
                            "Post-load barrier failed after %.1fs (configured "
                            "timeout: %ss).",
                            elapsed_s,
                            int(timeout_s),
                        )
                raise
        messages = group.all_gather_object(message)

    # An error can precede the construction of the agreement value.
    disagree = len({m.agree for m in messages if m.error is None}) > 1
    problems = []
    for i, peer in enumerate(messages):
        if peer.error is not None:
            reason = peer.error
        elif disagree:
            reason = f"conflicting agreement value {peer.agree!r}"
        else:
            continue
        if group is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        else:
            rank = group.ranks[i]
        problems.append(f"[rank {rank}] {reason}")
    if problems:
        raise RuntimeError("Model load failed:\n" + "\n".join(problems))
    return messages


@contextmanager
def sync_result(*, group: Optional[GroupCoordinator]) -> Iterator[None]:
    """Report a local step's result before peers can enter the next collective."""
    if group is None or group.world_size == 1:
        yield
        return
    try:
        yield
    except Exception as exc:
        sync_ranks(group=group, message=RankMessage(error=repr(exc)))
        raise
    else:
        sync_ranks(group=group, message=RankMessage())
