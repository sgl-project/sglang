from __future__ import annotations

import bisect
from typing import Optional

import msgspec


def floor_probe_index(edges: list[int], batch_tokens: int) -> int:
    idx = bisect.bisect_right(edges, batch_tokens) - 1
    return max(0, min(idx, len(edges) - 1))


class SpsCostTable(msgspec.Struct, frozen=True):
    sample_batch_tokens: list[int]
    sample_steps_per_sec: list[float]
    max_batch_tokens: int

    def __post_init__(self) -> None:
        if not self.sample_batch_tokens:
            raise ValueError("SpsCostTable requires at least one probe.")
        if self.sample_batch_tokens != sorted(set(self.sample_batch_tokens)):
            raise ValueError(
                "sample_batch_tokens must be strictly increasing (monotone-sorted "
                f"invariant), got {self.sample_batch_tokens}."
            )
        if len(self.sample_batch_tokens) != len(self.sample_steps_per_sec):
            raise ValueError(
                "sample_batch_tokens and sample_steps_per_sec must have equal length, "
                f"got {len(self.sample_batch_tokens)} vs {len(self.sample_steps_per_sec)}."
            )
        if self.max_batch_tokens < self.sample_batch_tokens[-1]:
            raise ValueError(
                "max_batch_tokens must be >= the largest probe, got "
                f"{self.max_batch_tokens} < {self.sample_batch_tokens[-1]}."
            )

    def lookup(self, batch_tokens: int) -> float:
        return self.sample_steps_per_sec[
            floor_probe_index(self.sample_batch_tokens, batch_tokens)
        ]

    def to_json(self) -> str:
        return msgspec.json.encode(self).decode("utf-8")

    @classmethod
    def from_json(cls, data: str) -> SpsCostTable:
        return msgspec.json.decode(data.encode("utf-8"), type=cls)


def _interp_clamped(xs: list[int], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    hi = bisect.bisect_right(xs, x)
    lo = hi - 1
    frac = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + frac * (ys[hi] - ys[lo])


class SpsAdditiveCostTable(msgspec.Struct, frozen=True):
    bias_seconds: float
    bs_probes: list[int]
    alpha_seconds: list[float]
    m_probes: list[int]
    theta_seconds: list[float]

    def __post_init__(self) -> None:
        for name, probes, values in (
            ("bs", self.bs_probes, self.alpha_seconds),
            ("m", self.m_probes, self.theta_seconds),
        ):
            if not probes:
                raise ValueError(f"SpsAdditiveCostTable requires {name}_probes.")
            if probes != sorted(set(probes)):
                raise ValueError(
                    f"{name}_probes must be strictly increasing, got {probes}."
                )
            if len(probes) != len(values):
                raise ValueError(
                    f"{name}_probes and its values must have equal length, got "
                    f"{len(probes)} vs {len(values)}."
                )
        if self.bias_seconds <= 0:
            raise ValueError(f"bias_seconds must be > 0, got {self.bias_seconds}.")

    def step_time(self, *, num_reqs: int, budget: int) -> float:
        return (
            self.bias_seconds
            + _interp_clamped(self.bs_probes, self.alpha_seconds, float(num_reqs))
            + _interp_clamped(
                self.m_probes, self.theta_seconds, float(num_reqs + budget)
            )
        )

    def to_json(self) -> str:
        return msgspec.json.encode(self).decode("utf-8")

    @classmethod
    def from_json(cls, data: str) -> SpsAdditiveCostTable:
        return msgspec.json.decode(data.encode("utf-8"), type=cls)


def profile_sps_table(
    *,
    probes: list[tuple[int, float]],
    max_batch_tokens: Optional[int] = None,
) -> SpsCostTable:
    if not probes:
        raise ValueError("profile_sps_table requires at least one probe.")

    sorted_probes = sorted(probes, key=lambda probe: probe[0])

    sample_batch_tokens: list[int] = []
    sample_steps_per_sec: list[float] = []
    for batch_tokens, steps_per_sec in sorted_probes:
        batch_tokens = int(batch_tokens)
        if batch_tokens < 1:
            raise ValueError(
                f"profile_sps_table requires batch_tokens >= 1, got {batch_tokens}."
            )
        if sample_batch_tokens and batch_tokens == sample_batch_tokens[-1]:
            raise ValueError(
                "profile_sps_table requires unique batch_tokens per probe; "
                f"batch_tokens={batch_tokens} appears more than once. Median the "
                "repeated samples per batch_tokens before calling the assembler."
            )
        sample_batch_tokens.append(batch_tokens)
        sample_steps_per_sec.append(float(steps_per_sec))

    resolved_max = (
        int(max_batch_tokens)
        if max_batch_tokens is not None
        else sample_batch_tokens[-1]
    )
    return SpsCostTable(
        sample_batch_tokens=sample_batch_tokens,
        sample_steps_per_sec=sample_steps_per_sec,
        max_batch_tokens=resolved_max,
    )


def load_sps_table_from_path(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    if '"bias_seconds"' in data:
        return SpsAdditiveCostTable.from_json(data)
    return SpsCostTable.from_json(data)


def build_uninitialized_sps_table(*, max_batch_tokens: int) -> SpsCostTable:
    return SpsCostTable(
        sample_batch_tokens=[1],
        sample_steps_per_sec=[1.0],
        max_batch_tokens=max_batch_tokens,
    )


def is_uninitialized_sps_table(table: SpsCostTable | SpsAdditiveCostTable) -> bool:
    if isinstance(table, SpsAdditiveCostTable):
        return False
    return len(table.sample_batch_tokens) <= 1


def build_sps_table_from_graph_latencies(
    *,
    tier_latencies_s: dict[int, float],
    draft_latency_s: float = 0.0,
    max_batch_tokens: Optional[int] = None,
) -> SpsCostTable:
    """Build an SpsCostTable from captured ragged-verify CUDA graph latencies.

    Runtime graph dispatch rounds ``batch_tokens`` up to the smallest captured
    tier ``>= batch_tokens``, whereas ``SpsCostTable.lookup`` uses floor lookup.
    To align the two exactly, tier ``i``'s steps/sec is placed at left-edge
    ``1`` (for ``i == 0``) or ``tiers[i - 1] + 1`` (for ``i >= 1``), so every
    ``batch_tokens`` in ``(tiers[i - 1], tiers[i]]`` maps to tier ``i``'s cost.
    A non-decreasing latency envelope is enforced across ascending tiers so
    minor timing jitter never makes a larger tier appear faster than a smaller
    one.
    """
    if not tier_latencies_s:
        raise ValueError(
            "build_sps_table_from_graph_latencies requires at least one tier."
        )
    if draft_latency_s < 0.0:
        raise ValueError(f"draft_latency_s must be >= 0, got {draft_latency_s}.")

    sorted_tiers = sorted(tier_latencies_s.items(), key=lambda item: item[0])
    tiers: list[int] = []
    latencies_s: list[float] = []
    running_max_s = 0.0
    for num_tokens, latency_s in sorted_tiers:
        num_tokens = int(num_tokens)
        latency_s = float(latency_s)
        if num_tokens < 1:
            raise ValueError(f"Tier num_tokens must be >= 1, got {num_tokens}.")
        if latency_s <= 0.0:
            raise ValueError(
                f"Tier latency must be > 0, got {latency_s} for tier {num_tokens}."
            )
        running_max_s = max(running_max_s, latency_s)
        tiers.append(num_tokens)
        latencies_s.append(running_max_s + float(draft_latency_s))

    probes: list[tuple[int, float]] = []
    for idx, total_s in enumerate(latencies_s):
        left_edge = 1 if idx == 0 else tiers[idx - 1] + 1
        probes.append((left_edge, 1.0 / total_s))

    resolved_max = max(
        tiers[-1],
        int(max_batch_tokens) if max_batch_tokens is not None else tiers[-1],
    )
    return profile_sps_table(probes=probes, max_batch_tokens=resolved_max)


def _build_round_up_step_probes(
    latencies_by_size: dict[int, float],
    *,
    size_name: str,
) -> tuple[list[int], list[float]]:
    """Build piecewise-constant (probes, values) for integer round-up dispatch."""
    if not latencies_by_size:
        raise ValueError(f"Expected at least one captured {size_name} latency.")
    sorted_items = sorted(latencies_by_size.items(), key=lambda item: item[0])
    sizes: list[int] = []
    enveloped_s: list[float] = []
    running_max_s = 0.0
    for size, latency_s in sorted_items:
        size = int(size)
        latency_s = float(latency_s)
        if size < 1:
            raise ValueError(f"{size_name} must be >= 1, got {size}.")
        if latency_s <= 0.0:
            raise ValueError(
                f"{size_name} latency must be > 0, got {latency_s} for {size}."
            )
        running_max_s = max(running_max_s, latency_s)
        sizes.append(size)
        enveloped_s.append(running_max_s)

    probes: list[int] = []
    values: list[float] = []
    for idx, (size, lat_s) in enumerate(zip(sizes, enveloped_s)):
        left_edge = 1 if idx == 0 else sizes[idx - 1] + 1
        probes.append(left_edge)
        values.append(lat_s)
        if size > left_edge:
            probes.append(size)
            values.append(lat_s)
    if len(probes) == 1:
        probes.append(probes[0] + 1)
        values.append(values[0])
    return probes, values


def build_additive_sps_table_from_graph_latencies(
    *,
    tier_latencies_s: dict[int, float],
    draft_bs_latencies_s: dict[int, float],
) -> SpsAdditiveCostTable:
    """Build an SpsAdditiveCostTable from captured target verify and draft graphs.

    Both target ragged-verify tiers (indexed by ``m = num_reqs + budget``) and
    draft decode graphs (indexed by ``bs = num_reqs``) dispatch by rounding up
    to the smallest captured size ``>=`` the runtime count. Encoding each tier's
    ``[prev_size + 1, size]`` interval with identical endpoint values makes
    piecewise-linear ``SpsAdditiveCostTable`` evaluation exact on every integer
    request count and token budget while including additive draft latency.
    """
    m_probes, theta_seconds = _build_round_up_step_probes(
        tier_latencies_s, size_name="tier num_tokens"
    )
    bs_probes, draft_seconds = _build_round_up_step_probes(
        draft_bs_latencies_s, size_name="draft bs"
    )
    bias_seconds = draft_seconds[0]
    alpha_seconds = [lat_s - bias_seconds for lat_s in draft_seconds]
    return SpsAdditiveCostTable(
        bias_seconds=bias_seconds,
        bs_probes=bs_probes,
        alpha_seconds=alpha_seconds,
        m_probes=m_probes,
        theta_seconds=theta_seconds,
    )
