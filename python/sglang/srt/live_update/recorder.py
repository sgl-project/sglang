"""Per-process evidence serialized by the development recorder."""

from __future__ import annotations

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
    # "<file>::<qualname>" -> {stage: ()}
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
        return self.role == ProcessRole.RANK


def has_complete_coverage(record: StageRecord) -> bool:
    return record.coverage_complete and not (
        record.missing or record.monitoring_gap or record.coverage_gap
    )
