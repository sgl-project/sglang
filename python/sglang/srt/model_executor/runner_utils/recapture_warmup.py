"""Warmup overrides scoped to a single synchronous decode recapture."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class RecaptureWarmup:
    model: object
    runner_type: type
    previous_sizes: frozenset[int]
    steps: int
    shapes: int = 0
    forwards: int = 0


_active: ContextVar[RecaptureWarmup | None] = ContextVar(
    "decode_recapture", default=None
)


@contextmanager
def decode_recapture(model, steps: int):
    # Keep no reference to the old runner or its graph pool across teardown.
    policy = RecaptureWarmup(
        model,
        type(model.decode_cuda_graph_runner),
        frozenset(model.decode_cuda_graph_runner.capture_bs),
        steps,
    )
    token = _active.set(policy)
    try:
        yield policy
    finally:
        _active.reset(token)


def warmup_steps(runner, key, *, needs_output: bool) -> int:
    """Ordinary captures, including startup and prefill, always run twice."""
    policy = _active.get()
    if (
        policy is None
        or type(runner) is not policy.runner_type
        or runner.model_runner is not policy.model
    ):
        return 2
    steps = policy.steps
    # The first/largest pass initializes the shared buffers and measures
    # graph-pool pre-carving. A variant may have its own lazy dispatch.
    if (
        not policy.shapes
        or key.size not in policy.previous_sizes
        or key.size == runner.max_bs
        or key.variant_label is not None
        or key.attention_variant is not None
        or key.logits_variant is not None
        or needs_output
    ):
        steps = 2
    policy.shapes += 1
    policy.forwards += steps
    return steps


def warmup_iterations(backend, key, *, needs_output: bool):
    """Each eager pass starts with a barrier. Keep one even with zero passes."""
    steps = warmup_steps(backend._cuda_graph_runner, key, needs_output=needs_output)
    for i in range(max(1, steps)):
        backend._device_module.synchronize()
        backend._tp_group.barrier()
        if steps:
            yield i == steps - 1
