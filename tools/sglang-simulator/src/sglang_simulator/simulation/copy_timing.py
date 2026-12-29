"""Per-rank copy submissions and their forward-stream dependencies in BLOCKING mode."""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import msgspec


class Service(msgspec.Struct, frozen=True):
    """Elapsed producer-stream seconds, calibrated independently of forward."""

    latency_us: float
    bandwidth_gbs: float

    def __post_init__(self):
        if not (
            math.isfinite(self.latency_us)
            and self.latency_us >= 0
            and math.isfinite(self.bandwidth_gbs)
            and self.bandwidth_gbs > 0
        ):
            raise ValueError("invalid copy service profile")

    def duration(self, payload: int) -> float:
        return self.latency_us * 1e-6 + payload / (self.bandwidth_gbs * 1e9)


class Submission(msgspec.Struct):
    kind: str
    issued: float
    after_forward: bool
    gates_forward: bool
    service: float = 0.0
    returned: float = 0.0
    pools: Optional[dict] = None
    _shares: list[float] = msgspec.field(default_factory=list)

    @property
    def physical_calls(self):
        return len(self._shares)

    @property
    def payload(self):
        # A packed pool can distribute fractional shares over model layers.
        # Quantize the total transfer, not each share independently.
        return round(math.fsum(self._shares))

    def account(self, payload, duration):
        if (
            not math.isfinite(payload)
            or not math.isfinite(duration)
            or payload < 0
            or duration < 0
        ):
            raise ValueError("invalid modeled transfer")
        self._shares.append(payload)
        self.service += duration


class Dependencies(msgspec.Struct, frozen=True):
    # Fan-in of DMA and host submission, never a sum of overlapping spans.
    write_ready: float
    first_layer: float
    last_layer: float


class CopyTimeline:
    """Each direction has a FIFO stream. Native fences define cross-stream edges.

    The scheduler runs on a separate clock from the simulated device. Its next
    forward can start long after it submitted a copy. Carry absolute deadlines
    instead of restarting a queued transfer at that forward's entry.
    """

    def __init__(self, profiles=None, *, trace=None, clock=time.time):
        self.profiles = {k: Service(**v) for k, v in (profiles or {}).items()}
        if self.profiles.keys() - {"d2h", "h2d"}:
            raise ValueError("unsupported copy direction")
        self.trace = trace
        self.clock = clock
        self.reset()

    @classmethod
    def from_config(cls, config: dict, rank: int):
        if not isinstance(config, dict) or config.keys() - {"service", "trace_dir"}:
            raise ValueError("Unexpected copy timing parameter")
        trace = None
        if "trace_dir" in config:
            path = Path(config["trace_dir"]) / f"copies-{rank}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)

            def record(event):
                with path.open("a") as out:
                    out.write(
                        json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n"
                    )

            trace = record
        return cls(config.get("service"), trace=trace)

    def reset(self):
        self.pending: list[Submission] = []
        self.active: Optional[Submission] = None
        self.stream = {"d2h": 0.0, "h2d": 0.0}

    @contextmanager
    def submit(self, kind, after_forward, gates_forward):
        if kind not in self.stream:
            raise ValueError(f"Unsupported copy direction {kind}")
        if self.active is not None:
            raise RuntimeError("nested copy controller invocation")
        item = Submission(kind, self.clock(), after_forward, gates_forward)
        self.active = item
        try:
            yield item
            item.returned = self.clock()
            if item.physical_calls:
                self.pending.append(item)
        finally:
            self.active = None

    def consume(self, *, now, previous, layers, load, backup) -> Optional[Dependencies]:
        """Consume each modeled byte once. Untracked paths retain legacy ordering."""
        if not self.pending:
            return None
        ops, self.pending = self.pending, []
        # A restore bypassing the controller has no trusted issue time. Preserve
        # its conservative full cost rather than silently losing it.
        traced_load = sum(x.service for x in ops if x.kind == "h2d")
        traced_write = sum(
            x.service for x in ops if x.kind == "d2h" and x.gates_forward
        )
        if not (
            math.isclose(traced_load, load, abs_tol=1e-10)
            and math.isclose(traced_write, backup, abs_tol=1e-10)
        ):
            if self.trace:
                self.trace(
                    dict(
                        event="untracked",
                        load=load,
                        backup=backup,
                        traced_load=traced_load,
                        traced_backup=traced_write,
                    )
                )
            return None
        barrier = first = last = 0.0
        for item in ops:
            kind = item.kind
            start = max(item.issued, self.stream[kind])
            if item.after_forward:
                start = max(start, previous)
            if kind == "h2d":
                start = max(start, barrier)
            profile = self.profiles.get(kind)
            seconds = profile.duration(item.payload) if profile else item.service
            end = start + seconds
            self.stream[kind] = end
            if kind == "d2h" and item.gates_forward:
                barrier = max(barrier, end)
            elif kind == "h2d":
                # Within an individual submission the native layer-done
                # counter can release the first layer before the whole batch.
                first = max(first, start + seconds / layers)
                last = max(last, end)
            if self.trace:
                self.trace(
                    dict(
                        event="copy",
                        kind=kind,
                        issued=item.issued,
                        returned=item.returned,
                        now=now,
                        previous=previous,
                        start=start,
                        end=end,
                        service=seconds,
                        legacy=item.service,
                        bytes=item.payload,
                        calls=item.physical_calls,
                        after_forward=item.after_forward,
                        gates_forward=item.gates_forward,
                        layers=layers,
                        pools=item.pools,
                    )
                )
        return Dependencies(barrier, first, last)
