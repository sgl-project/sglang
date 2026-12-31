"""Per-process stage records, coverage checks and loading from disk."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import msgspec

from sglang.srt.live_update.lifecycle import ProcessRole, Stage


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
