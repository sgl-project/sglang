"""Per-process stage records, coverage checks and loading from disk."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import msgspec

from sglang.srt.live_update.lifecycle import API_VERSION, ProcessRole, Stage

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
    base_digest: str
    capability_epoch: str
    api_version: int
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

    def matches_revision(self, *, base_digest: str, capability_epoch: str) -> bool:
        """A live update can change the revision without changing the process."""
        return (
            self.api_version == API_VERSION
            and bool(base_digest)
            and self.base_digest == base_digest
            and bool(capability_epoch)
            and self.capability_epoch == capability_epoch
        )


def has_complete_coverage(
    record: StageRecord, *, base_digest: str, capability_epoch: str
) -> bool:
    """Require gap-free, sealed observations from the active revision."""
    return (
        record.matches_revision(
            base_digest=base_digest, capability_epoch=capability_epoch
        )
        and record.coverage_complete
        and not (record.missing or record.monitoring_gap or record.coverage_gap)
    )


def load_records(paths: Sequence[str | Path]) -> list[StageRecord]:
    """Load record files and expand directories to record-*.json in path order.

    Deduplicate paths only. Preserve conflicting process records for the planner
    and propagate decoding errors so invalid evidence cannot disappear.
    """
    files: set[Path] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            files.update(path.glob("record-*.json"))
        else:
            files.add(path)
    return [
        msgspec.json.decode(path.read_bytes(), type=StageRecord)
        for path in sorted(files)
    ]


def write_record(record: StageRecord, out_dir: str) -> None:
    """Publish a complete snapshot atomically for readers in other processes."""
    path = Path(out_dir, f"record-{record.pid}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(msgspec.json.encode(record))
    tmp.replace(path)
