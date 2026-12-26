"""Dense LoRA kernel, overlap, routing and tile selection.

``configs/<arch>.plans.json`` uses the first compatible matching row; order
narrow rules first. Missing tables or matches use the defaults below.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from functools import cache
from typing import Literal

import pydantic

from sglang.srt.lora.plan_utils import expand_when
from sglang.srt.lora.utils import Phase

logger = logging.getLogger(__name__)

_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs")


class AFamily(str, Enum):
    GROUPED = "grouped"  # aligned token route, one tile per (block, N tile)
    PER_ROW = "per_row"  # raw route, one program per route row: a GEMV
    ALL_SLOTS = "all_slots"  # one dense matmul over every slot's A


class BFamily(str, Enum):
    GROUPED = "grouped"
    PER_ROW = "per_row"


class DenseLoraKind(str, Enum):
    LINEAR = "linear"
    GROUPED_WO_A = "grouped_wo_a"
    EMBEDDING = "embedding"
    LM_HEAD = "lm_head"
    SINK_GATE_UP = "sink_gate_up"  # Inkling sink gate/up
    SINK_DOWN = "sink_down"  # Inkling per-expert sink down: the windowed shrink


class Overlap(str, Enum):
    NONE = "none"  # base GEMM, then A, then B into the base output
    A = "a"  # A on the side stream while the base GEMM runs; B after
    AB_DELTA = "ab_delta"  # A and B on the side stream into a delta; add after


def _a_tiles() -> dict[str, int]:
    return {
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 3,
    }


def _b_tiles() -> dict[str, int]:
    return {
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 2,
    }


@dataclass(frozen=True, slots=True)
class DensePlan:
    a_family: AFamily = AFamily.GROUPED
    b_family: BFamily = BFamily.GROUPED
    overlap: Overlap = Overlap.NONE
    block_size: int = 16
    a_tiles: dict[str, int | str] = field(default_factory=_a_tiles)
    b_tiles: dict[str, int] = field(default_factory=_b_tiles)

    def __post_init__(self) -> None:
        if self.block_size < 16 or self.block_size & (self.block_size - 1):
            raise ValueError("block_size must be a power of two >= 16")
        required = set(_a_tiles())
        for name, config in (("a_tiles", self.a_tiles), ("b_tiles", self.b_tiles)):
            allowed = required | (
                {"SPLIT_K", "SPLIT_MODE"} if name == "a_tiles" else set()
            )
            if not required <= config.keys() or config.keys() - allowed:
                raise ValueError(
                    f"{name} requires {sorted(required)}; unknown keys are not allowed"
                )
            for key, value in config.items():
                if key == "SPLIT_MODE":
                    continue
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    raise ValueError(f"{name}.{key} must be a positive integer")
                if key.startswith("BLOCK_SIZE_") and value & (value - 1):
                    raise ValueError(f"{name}.{key} must be a power of two")
            dot_tiles = ()
            if name == "a_tiles" and self.a_family is AFamily.GROUPED:
                dot_tiles = ("BLOCK_SIZE_N", "BLOCK_SIZE_K")
            elif name == "b_tiles" and self.b_family is BFamily.GROUPED:
                dot_tiles = ("BLOCK_SIZE_N",)
            for key in dot_tiles:
                if config[key] < 16:
                    raise ValueError(
                        f"{name}.{key} must be at least 16 for grouped GEMM"
                    )
            if config["num_warps"] not in (1, 2, 4, 8, 16, 32):
                raise ValueError(f"{name}.num_warps must be a supported power of two")
        if self.a_family is AFamily.ALL_SLOTS and self.b_family is not BFamily.PER_ROW:
            raise ValueError(
                "all_slots A writes one bridge plane per slot; only per_row B reads planes"
            )
        if (
            int(self.a_tiles.get("SPLIT_K", 1)) > 1
            and self.a_family is not AFamily.GROUPED
        ):
            raise ValueError("SPLIT_K is a grouped-A tile key")
        if self.a_tiles.get("SPLIT_MODE", "serial") not in ("serial", "planes"):
            raise ValueError("SPLIT_MODE is 'serial' or 'planes'")


@cache
def _mla_plan(phase: Phase) -> DensePlan:
    return DensePlan(
        block_size=16 if phase is Phase.DECODE else 64,
        overlap=Overlap.A if phase is Phase.DECODE else Overlap.NONE,
    )


def _decode_default() -> DensePlan:
    return DensePlan(
        block_size=16,
        a_tiles={**_a_tiles(), "SPLIT_K": 4},
    )


def _prefill_default() -> DensePlan:
    return DensePlan(
        block_size=64,
        b_tiles={**_b_tiles(), "BLOCK_SIZE_N": 64, "num_warps": 8},
    )


class _PlanSpecModel(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    a_family: AFamily = AFamily.GROUPED
    b_family: BFamily = BFamily.GROUPED
    overlap: Overlap = Overlap.NONE
    block_size: int = 16
    a_tiles: dict[str, int | str] = pydantic.Field(default_factory=_a_tiles)
    b_tiles: dict[str, int] = pydantic.Field(default_factory=_b_tiles)


class _Selector(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    name: str
    phase: Phase | None = None
    kinds: list[DenseLoraKind] | None = None
    max_tokens: int | None = None
    max_pair_rows: pydantic.PositiveInt | None = None
    min_rank: int | None = None
    max_rank: int | None = None
    # Geometry bands: shrink input width and total output width across slices.
    min_in_features: int | None = None
    max_in_features: int | None = None
    min_out_features: int | None = None
    max_out_features: int | None = None


class _PlanRowModel(_Selector):
    spec: _PlanSpecModel = pydantic.Field(default_factory=_PlanSpecModel)

    @pydantic.model_validator(mode="after")
    def _kinds_can_run_the_plan(self) -> _PlanRowModel:
        if (
            self.kinds
            and DenseLoraKind.SINK_DOWN in self.kinds
            and self.spec.a_family is AFamily.ALL_SLOTS
        ):
            raise ValueError(
                f"row {self.name!r}: an all_slots shrink cannot serve sink_down "
                "(the windowed shrink is not one dense matmul)"
            )
        if self.max_pair_rows is not None and self.kinds != [
            DenseLoraKind.GROUPED_WO_A
        ]:
            raise ValueError(f"row {self.name!r}: max_pair_rows requires grouped_wo_a")
        if self.kinds and DenseLoraKind.GROUPED_WO_A in self.kinds:
            if (
                self.spec.a_family is not AFamily.GROUPED
                or self.spec.b_family is not BFamily.GROUPED
                or self.spec.overlap not in (Overlap.NONE, Overlap.A)
                or self.spec.a_tiles.get("SPLIT_K", 1) != 1
            ):
                raise ValueError(f"row {self.name!r}: incompatible grouped_wo_a plan")
        return self


class _OverlapRowModel(_Selector):
    overlap: Literal[Overlap.NONE, Overlap.A]

    @pydantic.model_validator(mode="after")
    def _linear_only(self) -> _OverlapRowModel:
        if self.kinds != [DenseLoraKind.LINEAR] or self.max_pair_rows is not None:
            raise ValueError(f"row {self.name!r}: overlaps require linear token rows")
        return self


class _PlansFileModel(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    rows: list[_PlanRowModel]
    overlaps: list[_OverlapRowModel] = pydantic.Field(default_factory=list)

    @pydantic.field_validator("rows", "overlaps", mode="before")
    @classmethod
    def _expand(cls, rows, info: pydantic.ValidationInfo):
        model = _PlanRowModel if info.field_name == "rows" else _OverlapRowModel
        return expand_when(rows, _Selector.model_fields.keys() - {"name"}, model)


def _read_table(name: str) -> dict | None:
    from sglang.srt.environ import envs

    override_dir = envs.SGLANG_LORA_DENSE_CONFIG_DIR.get()
    for directory in filter(None, (override_dir, _CONFIG_DIR)):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            if directory == override_dir:
                logger.info(
                    "dense LoRA table %r loaded from override dir %s", name, directory
                )
            with open(path) as handle:
                return json.load(handle)
    return None


@cache
def load_plans(architecture: str) -> _PlansFileModel | None:
    raw = _read_table(f"{architecture}.plans.json")
    if raw is None:
        return None
    table = _PlansFileModel.model_validate(raw)
    for row in table.rows:
        try:
            DensePlan(**row.spec.model_dump())
        except ValueError as exc:
            raise ValueError(f"dense LoRA row {row.name!r}: {exc}") from exc
    return table


class DensePlanTable:
    """Select and cache the first compatible plan row."""

    def __init__(self, architecture: str, max_rank: int) -> None:
        table = load_plans(architecture)
        self._rows = table.rows if table is not None else []
        self._overlaps = table.overlaps if table is not None else []
        self._max_rank = max_rank
        self._bounds = sorted(
            {
                row.max_tokens
                for row in self._rows + self._overlaps
                if row.max_tokens is not None
            }
        )
        self._pair_bounds = sorted(
            {row.max_pair_rows for row in self._rows if row.max_pair_rows is not None}
        )
        self._cache: dict[
            tuple[DenseLoraKind, Phase, int, int, int, int], DensePlan
        ] = {}

    def plan_for(
        self,
        kind: DenseLoraKind,
        phase: Phase,
        num_tokens: int,
        in_features: int = 0,
        out_features: int = 0,
        *,
        groups: int = 1,
    ) -> DensePlan:
        # Token slots stay unexpanded. Only the grouped tile sees the pair count.
        pairs = (
            self._bucket(num_tokens * groups, self._pair_bounds)
            if kind is DenseLoraKind.GROUPED_WO_A
            else 0
        )
        key = (
            kind,
            phase,
            self._bucket(num_tokens, self._bounds),
            in_features,
            out_features,
            pairs,
        )
        plan = self._cache.get(key)
        if plan is None:
            plan = self._resolve(*key)
            self._cache[key] = plan
        return plan

    @staticmethod
    def _bucket(num_tokens: int, bounds: list[int]) -> int:
        for bound in bounds:
            if num_tokens <= bound:
                return bound
        return 1 << 30

    def _resolve(
        self,
        kind: DenseLoraKind,
        phase: Phase,
        num_tokens: int,
        in_features: int,
        out_features: int,
        pair_rows: int,
    ) -> DensePlan:
        def matches(row: _Selector) -> bool:
            return (
                (row.phase is None or row.phase is phase)
                and (row.kinds is None or kind in row.kinds)
                and (row.max_tokens is None or num_tokens <= row.max_tokens)
                and (row.max_pair_rows is None or pair_rows <= row.max_pair_rows)
                and (row.min_rank is None or self._max_rank >= row.min_rank)
                and (row.max_rank is None or self._max_rank <= row.max_rank)
                and (row.min_in_features is None or in_features >= row.min_in_features)
                and (row.max_in_features is None or in_features <= row.max_in_features)
                and (
                    row.min_out_features is None or out_features >= row.min_out_features
                )
                and (
                    row.max_out_features is None or out_features <= row.max_out_features
                )
            )

        for row in self._rows:
            if not matches(row):
                continue
            # Pair routing has no split-K scratch. Only explicit wo_a rows apply.
            if kind is DenseLoraKind.GROUPED_WO_A and row.kinds is None:
                continue
            # Windowed shrink cannot use an all-slots GEMM.
            if (
                kind is DenseLoraKind.SINK_DOWN
                and row.spec.a_family is AFamily.ALL_SLOTS
            ):
                continue
            spec = row.spec.model_dump()
            if kind is DenseLoraKind.LINEAR and row.spec.overlap is Overlap.NONE:
                for rule in self._overlaps:
                    if matches(rule):
                        spec["overlap"] = rule.overlap
                        break
            return DensePlan(**spec)
        if kind is DenseLoraKind.GROUPED_WO_A:
            return _mla_plan(phase)
        return _decode_default() if phase is Phase.DECODE else _prefill_default()
