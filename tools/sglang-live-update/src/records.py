"""Per-process stage records, coverage checks and loading from disk."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import msgspec

from sglang.srt.live_update.lifecycle import ProcessRole, Stage

REQUIRED_BY_ROLE = {
    ProcessRole.RANK: (
        Stage.SCHED_INIT,
        Stage.POST_CAPTURE,
        Stage.LOAD_OTHER,
        Stage.POOLS,
        Stage.WEIGHTS,
        Stage.BACKENDS,
        Stage.GRAPHS,
    ),
    ProcessRole.WEIGHT_DAEMON: (Stage.WEIGHTS,),
}


class StageRecord(msgspec.Struct, frozen=True, kw_only=True):
    """Observed functions, stages, and loaded files for one process."""

    pid: int
    role: ProcessRole
    rank: int = 0
    generation: int = 0
    coverage_complete: bool = False
    monitoring_gap: bool = False
    coverage_gap: bool = False
    # "<file>::<qualname>" -> {stage: caller chain, or () if unavailable}
    functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
    registered: tuple[str, ...] = ()
    code_as_data: tuple[str, ...] = ()
    graph_archive_digest: str = ""
    local_hits: tuple[str, ...] = ()
    pinned: tuple[str, ...] = ()
    loaded_files: tuple[str, ...] = ()
    loaded_kernels: tuple[str, ...] = ()
    weight_manifest_version: str = ""
    missing: tuple[Stage, ...] = ()
    resource_epoch: int = 0

    @property
    def is_rank(self) -> bool:
        """Use the role to distinguish a worker from non-workers that also default to rank 0."""
        return self.role == ProcessRole.RANK


def has_complete_coverage(record: StageRecord) -> bool:
    """Require a sealed record with no missed stages or gaps in observation."""
    return record.coverage_complete and not (
        record.missing or record.monitoring_gap or record.coverage_gap
    )


def load_records(paths: Sequence[str | Path]) -> list[StageRecord]:
    """Load record files and expand directories to record-*.json in path order.

    Deduplicate paths only. Preserve conflicting process records for the planner
    and propagate decoding errors so invalid evidence cannot disappear.
    """
    files: set[Path] = set()
    for path in map(Path, paths):
        files.update(path.glob("record-*.json") if path.is_dir() else [path])
    return [
        msgspec.json.decode(p.read_bytes(), type=StageRecord) for p in sorted(files)
    ]


def write_record(record: StageRecord, out_dir: str) -> None:
    """Publish a complete snapshot atomically for readers in other processes."""
    path = Path(out_dir, f"record-{record.pid}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(msgspec.json.encode(record))
    tmp.replace(path)
