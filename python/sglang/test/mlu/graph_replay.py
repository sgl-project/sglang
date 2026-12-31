"""Record completed graph replays from the MLU scheduler in engine tests."""

import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import TextIO
from unittest import TestCase
from unittest.mock import patch


def _run_scheduler_with_replay_log(
    log_path, include_rank, *args, on_decode=None, **kwargs
):
    """Record completed MLU graph replays in the scheduler process."""
    import torch.distributed as dist

    from sglang.srt.hardware_backend.mlu.graph_runner.full_graph_backend import (
        FullMLUGraphBackend,
    )
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
        BreakableCudaGraphBackend,
    )

    full_replay = FullMLUGraphBackend.replay
    breakable_replay = BreakableCudaGraphBackend.replay

    def record(mode, size, shape_key):
        rank = f"{dist.get_rank()} " if include_rank else ""
        with open(log_path, "a") as log:
            log.write(f"{rank}{mode} {size} {shape_key.size}\n")

    def record_full(backend, shape_key, forward_batch, **kwargs):
        runner = backend._cuda_graph_runner
        if on_decode is not None and runner.capture_forward_mode.is_decode():
            on_decode(runner)
        output = full_replay(backend, shape_key, forward_batch, **kwargs)
        record(runner.capture_forward_mode.name, runner.raw_bs, shape_key)
        return output

    def record_breakable(backend, shape_key, forward_batch, **kwargs):
        output = breakable_replay(backend, shape_key, forward_batch, **kwargs)
        runner = backend._cuda_graph_runner
        mode = (
            "DRAFT_PREFILL" if runner.model_runner.is_draft_worker else "TARGET_PREFILL"
        )
        record(mode, runner.raw_num_tokens, shape_key)
        return output

    with (
        patch.object(FullMLUGraphBackend, "replay", record_full),
        patch.object(BreakableCudaGraphBackend, "replay", record_breakable),
    ):
        return run_scheduler_process(*args, **kwargs)


@contextmanager
def record_graph_replays(
    *, include_rank: bool = False, on_decode: Callable[[object], None] | None = None
) -> Iterator[TextIO]:
    from sglang.srt.entrypoints.engine import Engine

    with (
        tempfile.NamedTemporaryFile(mode="r") as replay_log,
        patch.object(
            Engine,
            "run_scheduler_process_func",
            staticmethod(
                partial(
                    _run_scheduler_with_replay_log,
                    replay_log.name,
                    include_rank,
                    on_decode=on_decode,
                )
            ),
        ),
    ):
        yield replay_log


DECODE_MODES = ("TARGET_VERIFY", "DRAFT_EXTEND_V2", "DECODE")


def assert_graph_replays(
    test: TestCase,
    log: TextIO,
    *,
    decode: tuple[int, int] | None = None,
    prefill: tuple[int, int] | None = None,
    draft_prefill: tuple[int, int] | None = None,
) -> None:
    """Check the phases and (actual, captured) sizes since the last read."""
    rows = log.read().splitlines()
    expected = {}
    if prefill is not None:
        expected["TARGET_PREFILL"] = prefill
    if draft_prefill is not None:
        expected["DRAFT_PREFILL"] = draft_prefill
    if decode is not None:
        for mode in DECODE_MODES:
            expected[mode] = decode
    test.assertEqual({row.split()[0] for row in rows}, set(expected), rows)
    for mode, (actual, captured) in expected.items():
        test.assertIn(f"{mode} {actual} {captured}", rows)
