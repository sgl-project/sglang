from contextlib import contextmanager
from typing import Optional

from sglang_simulator.simulation.copy_timing import CopyTimeline


class StateManager:
    copy_timeline: Optional[CopyTimeline] = None
    _iteration: int = 0
    _global_clock: float = 0
    _current_inference_dur: float = 0
    _hicache_l2_load_dur: float = 0
    _hicache_l2_load_layer_ids: set[int] = set()
    _hicache_l2_load_serialized: bool = False
    _hicache_l2_load_fenced: bool = False
    _hicache_l2_outer_loop_depth: int = 0
    _hicache_l2_outer_loop_pipelined: bool = True
    _hicache_l2_outer_layer_has_load: bool = False
    _hicache_l2_backup_dur: float = 0
    _hicache_l2_write_back_dur: float = 0
    _hicache_l2_write_back_depth: int = 0
    _hicache_l2_load_call_count: int = 0
    _hicache_l2_load_segment_count: int = 0
    _hicache_l2_load_units: int = 0
    _hicache_l2_load_bytes: float = 0
    _last_real_time_ts: float = 0
    _prediction_time_since_tick: float = 0
    _last_flush_time_ts: float = 0

    # In-flight KV cache transfers, keyed by request id, valued by the simulated
    # clock time the transfer completes. A decode instance waiting on these has
    # no batch to run, so they are the only thing that can move its clock.
    _pending_transfer_completions: dict[str, float] = {}

    @classmethod
    def set_pending_transfer_completion(cls, rid: str, completion_time: float) -> None:
        cls._pending_transfer_completions[rid] = completion_time

    @classmethod
    def get_pending_transfer_completion(cls, rid: str) -> Optional[float]:
        return cls._pending_transfer_completions.get(rid)

    @classmethod
    def clear_pending_transfer_completion(cls, rid: str) -> None:
        cls._pending_transfer_completions.pop(rid, None)

    @classmethod
    def next_pending_transfer_completion(cls, after: float) -> Optional[float]:
        """Earliest in-flight transfer completion at or after `after`.

        Equality matters for transfers that complete immediately (for example
        without a KV transfer model): one zero-length idle turn lets the
        scheduler poll and commit them without an artificial fixed step.
        """
        pending = [
            ts for ts in cls._pending_transfer_completions.values() if ts >= after
        ]
        return min(pending) if pending else None

    @classmethod
    def reset(cls):
        if cls.copy_timeline is not None:
            cls.copy_timeline.reset()
        cls._iteration = 0
        cls._global_clock = 0
        cls._current_inference_dur = 0
        cls._hicache_l2_backup_dur = 0
        cls._hicache_l2_write_back_dur = 0
        cls._hicache_l2_write_back_depth = 0
        cls._hicache_l2_load_dur = 0
        cls._hicache_l2_load_layer_ids = set()
        cls._hicache_l2_load_serialized = False
        cls._hicache_l2_load_fenced = False
        cls._hicache_l2_outer_loop_depth = 0
        cls._hicache_l2_outer_loop_pipelined = True
        cls._hicache_l2_outer_layer_has_load = False
        cls._hicache_l2_load_call_count = 0
        cls._hicache_l2_load_segment_count = 0
        cls._hicache_l2_load_units = 0
        cls._hicache_l2_load_bytes = 0
        cls._last_real_time_ts = 0
        cls._prediction_time_since_tick = 0

        cls._pending_transfer_completions.clear()

    @classmethod
    def inc_iteration(cls) -> None:
        cls._iteration += 1

    @classmethod
    def get_iteration(cls) -> int:
        return cls._iteration

    @classmethod
    @contextmanager
    def hicache_l2_outer_layer_scope(cls, *, pipelined: bool = True):
        """Track L2 load layers by outer model layer index instead of pool-local ids.

        When ``pipelined`` is False (e.g. whole-transfer restores without a
        per-layer completion callback or copies on the forward stream), the
        step's H2D load is serialized before compute (``load_layers == 1``).
        """
        prev_has_load = cls._hicache_l2_outer_layer_has_load
        prev_pipelined = cls._hicache_l2_outer_loop_pipelined
        cls._hicache_l2_outer_loop_depth += 1
        cls._hicache_l2_outer_loop_pipelined = pipelined
        cls._hicache_l2_outer_layer_has_load = False
        try:
            yield
        finally:
            cls._hicache_l2_outer_loop_depth = max(
                cls._hicache_l2_outer_loop_depth - 1, 0
            )
            cls._hicache_l2_outer_loop_pipelined = prev_pipelined
            cls._hicache_l2_outer_layer_has_load = prev_has_load

    @classmethod
    def commit_hicache_l2_outer_layer(cls, outer_layer_id: int) -> None:
        if cls._hicache_l2_outer_layer_has_load:
            cls._hicache_l2_load_layer_ids.add(int(outer_layer_id))
            cls._hicache_l2_outer_layer_has_load = False

    @classmethod
    def mark_hicache_l2_load_fenced(cls) -> None:
        cls._hicache_l2_load_fenced = True

    @classmethod
    def inc_hicache_l2_load_dur(
        cls, dur: float, layer_id: Optional[int] = None
    ) -> None:
        cls._hicache_l2_load_dur += dur
        if cls._hicache_l2_outer_loop_depth > 0:
            if dur > 0:
                if cls._hicache_l2_outer_loop_pipelined:
                    cls._hicache_l2_outer_layer_has_load = True
                else:
                    cls._hicache_l2_load_serialized = True
        elif layer_id is not None:
            cls._hicache_l2_load_layer_ids.add(int(layer_id))

    @classmethod
    def inc_hicache_l2_load_stats(
        cls,
        call_count: int = 0,
        segment_count: int = 0,
        units: int = 0,
        bytes_: float = 0,
    ) -> None:
        cls._hicache_l2_load_call_count += call_count
        cls._hicache_l2_load_segment_count += segment_count
        cls._hicache_l2_load_units += units
        cls._hicache_l2_load_bytes += bytes_

    @classmethod
    @contextmanager
    def hicache_l2_write_back_scope(cls):
        """Mark D2H copies issued during write_back eviction as step-fenced."""
        cls._hicache_l2_write_back_depth += 1
        try:
            yield
        finally:
            cls._hicache_l2_write_back_depth = max(
                cls._hicache_l2_write_back_depth - 1, 0
            )

    @classmethod
    def record_copy(cls, payload: float, duration: float) -> None:
        timeline = cls.copy_timeline
        if timeline is not None and timeline.active is not None:
            timeline.active.account(payload, duration)

    @classmethod
    def in_write_back(cls) -> bool:
        return cls._hicache_l2_write_back_depth > 0

    @classmethod
    def inc_hicache_l2_backup_dur(cls, dur: float) -> None:
        cls._hicache_l2_backup_dur += dur
        if cls._hicache_l2_write_back_depth > 0:
            cls._hicache_l2_write_back_dur += dur

    @classmethod
    def pop_hicache_l2_load_dur(cls) -> float:
        dur, _, _ = cls.pop_hicache_l2_load_timing()
        return dur

    @classmethod
    def pop_hicache_l2_load_dur_and_layers(cls) -> tuple[float, int]:
        dur, layers, _ = cls.pop_hicache_l2_load_timing()
        return dur, layers

    @classmethod
    def pop_hicache_l2_load_timing(cls) -> tuple[float, int, bool]:
        dur = cls._hicache_l2_load_dur
        layers = (
            1
            if cls._hicache_l2_load_serialized
            else len(cls._hicache_l2_load_layer_ids)
        )
        fenced = cls._hicache_l2_load_fenced
        cls._hicache_l2_load_dur = 0
        cls._hicache_l2_load_layer_ids.clear()
        cls._hicache_l2_load_serialized = False
        cls._hicache_l2_load_fenced = False
        return dur, max(layers, 1), fenced

    @classmethod
    def pop_hicache_l2_load_stats(cls) -> dict:
        stats = {
            "h2d_load_call_count": cls._hicache_l2_load_call_count,
            "h2d_load_segment_count": cls._hicache_l2_load_segment_count,
            "h2d_load_units": cls._hicache_l2_load_units,
            "h2d_load_bytes": cls._hicache_l2_load_bytes,
        }
        cls._hicache_l2_load_call_count = 0
        cls._hicache_l2_load_segment_count = 0
        cls._hicache_l2_load_units = 0
        cls._hicache_l2_load_bytes = 0
        return stats

    @classmethod
    def pop_hicache_l2_backup_dur(cls) -> float:
        dur = cls._hicache_l2_backup_dur
        cls._hicache_l2_backup_dur = 0
        return dur

    @classmethod
    def pop_hicache_l2_write_back_dur(cls) -> float:
        dur = cls._hicache_l2_write_back_dur
        cls._hicache_l2_write_back_dur = 0
        return dur

    @classmethod
    def get_global_clock(cls) -> float:
        return cls._global_clock

    @classmethod
    def step_global_clock(cls, dur: float) -> None:
        cls._global_clock += dur

    @classmethod
    def set_global_clock(cls, clock: float) -> None:
        cls._global_clock = clock

    @classmethod
    def set_current_inference_dur(cls, dur: float) -> None:
        cls._current_inference_dur = dur

    @classmethod
    def get_current_inference_dur(cls) -> float:
        return cls._current_inference_dur

    @classmethod
    def set_last_real_time_ts(cls, ts):
        cls._last_real_time_ts = ts
        cls._prediction_time_since_tick = 0

    @classmethod
    def record_prediction_time(cls, seconds):
        cls._prediction_time_since_tick += seconds

    @classmethod
    def elapsed_without_prediction(cls, now):
        return max(now - cls._last_real_time_ts - cls._prediction_time_since_tick, 0.0)

    @classmethod
    def get_last_real_time_ts(cls):
        return cls._last_real_time_ts

    @classmethod
    def set_last_flush_time_ts(cls, ts: float):
        cls._last_flush_time_ts = ts

    @classmethod
    def get_last_flush_time_ts(cls) -> float:
        return cls._last_flush_time_ts
