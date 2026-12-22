"""Bucketed HIP graphs for the local V4.1 encoder output projection."""

from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode

PREFILL_WO_A_BUCKETS = (256, 512, 1024, 2048, 3072)
_FREE_RESERVE = 2 << 30


def prefill_wo_a_bucket(mode: ForwardMode, rows: int, real_rows: int) -> int | None:
    # is_extend() also includes mixed batches and target verification.
    if (
        mode != ForwardMode.EXTEND
        or rows != real_rows
        or not 0 < rows <= PREFILL_WO_A_BUCKETS[-1]
    ):
        return None
    return PREFILL_WO_A_BUCKETS[bisect_left(PREFILL_WO_A_BUCKETS, rows)]


def single_rank_topology(parallel) -> bool:
    return (
        parallel.tp_size
        == parallel.pp_size
        == parallel.dp_size
        == parallel.attn_cp_size
        == parallel.moe_ep_size
        == 1
    )


@dataclass
class _Tape:
    graph: Any
    activation: torch.Tensor
    positions: torch.Tensor
    output: torch.Tensor
    # Keep captured parameter and RoPE storage alive for the lifetime of the graph.
    fixed: tuple[torch.Tensor, ...]


class PrefillWoAGraphs:
    """Capture only the inverse RoPE and local wo_a projection.

    The caller executes wo_b and the rest of the model on the real rows.
    Graph pools are independent: buckets need not replay in capture order.
    """

    def __init__(self, budget_bytes: int):
        self.budget_bytes = budget_bytes
        self._reserved = 0
        self._stream = None
        self._tapes: dict[tuple[int, int], _Tape] = {}
        self._warmed: set[tuple[int, int]] = set()
        self._rejected: set[tuple[int, int]] = set()

    def clear(self) -> None:
        if self._tapes:
            self._stream.synchronize()
        self._stream = None
        self._tapes.clear()
        self._warmed.clear()
        self._rejected.clear()
        self._reserved = 0

    def run(
        self,
        layer_id: int,
        bucket: int,
        activation: torch.Tensor,
        positions: torch.Tensor,
        fixed: tuple[torch.Tensor, ...],
        compute: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor | None:
        """Return real rows, or None without modifying the live inputs."""
        key = (layer_id, bucket)
        if key in self._rejected:
            return None
        stream = self._current_stream(activation)
        # Scratch and output storage are reused only on one ordered stream.
        if self._stream is not None and stream != self._stream:
            return None
        tape = self._tapes.get(key)
        if tape is not None:
            if (
                activation.shape[1:] != tape.activation.shape[1:]
                or positions.dtype != tape.positions.dtype
                or len(tape.fixed) != len(fixed)
                or any(
                    old.data_ptr() != new.data_ptr()
                    for old, new in zip(tape.fixed, fixed)
                )
            ):
                return None
        elif key not in self._warmed:
            # First execute the ordinary live operation; the next visit may record.
            self._warmed.add(key)
            return None
        else:
            try:
                tape = self._record(
                    bucket, activation, positions, fixed, compute, stream
                )
            except RuntimeError:
                # The attempted capture touched only its own scratch, never live state.
                tape = None
            if tape is None:
                self._rejected.add(key)
                return None
            self._stream = stream
            self._tapes[key] = tape
        rows = activation.shape[0]
        self._stage(tape, activation, positions)
        # An error after staging/replay starts is not an eager retry.
        tape.graph.replay()
        return tape.output[:rows]

    @staticmethod
    def _current_stream(activation: torch.Tensor):
        return torch.cuda.current_stream(activation.device)

    @staticmethod
    def _stage(tape: _Tape, activation: torch.Tensor, positions: torch.Tensor):
        from .prefill_wo_a_staging import stage_prefill_wo_a

        stage_prefill_wo_a(tape.activation, tape.positions, activation, positions)

    def _record(self, bucket, activation, positions, fixed, compute, stream):
        from sglang.srt.model_executor.runner_utils.pool import (
            get_or_create_global_graph_capture_stream,
        )
        from sglang.srt.platforms import current_platform

        from .prefill_wo_a_staging import stage_prefill_wo_a

        device = activation.device
        input_bytes = bucket * (
            activation.shape[1] * activation.shape[2] * activation.element_size()
            + positions.element_size()
        )
        free_before, _ = current_platform.get_available_memory(device.index)
        if (
            self._reserved + input_bytes > self.budget_bytes
            or free_before < _FREE_RESERVE + input_bytes
        ):
            return None
        reserved_before = torch.cuda.memory_reserved(device)
        capture_stream = get_or_create_global_graph_capture_stream()
        if capture_stream == stream:
            return None
        capture_stream.wait_stream(stream)
        try:
            with torch.cuda.stream(capture_stream):
                static = activation.new_empty((bucket, *activation.shape[1:]))
                static_positions = positions.new_empty(bucket)
                # Specialize the padded inputs outside capture (including Triton
                # staging); real requests' attention outputs are never rotated twice.
                stage_prefill_wo_a(static, static_positions, activation, positions)
                compute(static, static_positions)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, stream=capture_stream, capture_error_mode="thread_local"
                ):
                    output = compute(static, static_positions)
        finally:
            stream.wait_stream(capture_stream)
        free_after, _ = current_platform.get_available_memory(device.index)
        used = max(
            input_bytes,
            free_before - free_after,
            torch.cuda.memory_reserved(device) - reserved_before,
        )
        if free_after < _FREE_RESERVE or self._reserved + used > self.budget_bytes:
            return None
        self._reserved += used
        return _Tape(
            graph, static, static_positions, output, tuple(t.detach() for t in fixed)
        )
