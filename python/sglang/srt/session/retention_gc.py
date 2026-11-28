"""Capacity policy for the single-owner durable session ledger."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

from sglang.srt.session.durable_types import (
    BoundaryCheckpoint,
    ResumeMode,
    canonical_json,
)

CHECKPOINT_PUBLISH_TIMEOUT_SECONDS = 8.0


@dataclass(frozen=True)
class RetentionPolicy:
    required_history_max_bytes: int | None = None
    checkpoint_max_bytes: int | None = None
    checkpoint_max_count: int | None = None
    checkpoint_ttl_seconds: float | None = None
    grace_seconds: float = 300
    metadata_max_branches: int | None = None

    def __post_init__(self):
        for limit in (
            self.required_history_max_bytes,
            self.checkpoint_max_bytes,
            self.checkpoint_max_count,
            self.metadata_max_branches,
        ):
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError("Retention capacity must be a nonnegative integer")
        durations = [self.grace_seconds]
        if self.checkpoint_ttl_seconds is not None:
            durations.append(self.checkpoint_ttl_seconds)
        if any(
            type(duration) not in (int, float)
            or not isfinite(duration)
            or duration <= 0
            for duration in durations
        ):
            raise ValueError("Retention durations must be finite and positive")


def prefix_page_objects(page) -> dict[tuple[str, str], int]:
    """Return the native objects in one immutable page generation."""
    return {
        (
            "prefix",
            canonical_json([page.backend, page.namespace, page.generation, obj.key]),
        ): obj.size
        for obj in page.objects
    }


def boundary_state_objects(
    checkpoint: BoundaryCheckpoint,
) -> dict[tuple[str, str], int]:
    return {
        ("boundary_state", ref.locator): ref.size_bytes
        for ref in checkpoint.component_refs
    }


def checkpoint_objects(checkpoint: BoundaryCheckpoint) -> dict[tuple[str, str], int]:
    objects = boundary_state_objects(checkpoint)
    for page in checkpoint.prefix_pages:
        objects.update(prefix_page_objects(page))
    return objects


@dataclass(frozen=True)
class CheckpointRetentionEntry:
    """Manifest fields needed for retention and rank agreement."""

    commit_id: str
    checkpoint_id: str
    checkpoint_boundary: int
    compatibility_fingerprint: str
    prefix_domain: tuple[str, str, str, str]
    resume_mode: ResumeMode
    state_start: int | None
    tp_rank: int | None
    tp_size: int | None


def complete_checkpoint_groups(rows):
    """Group known-rank manifests by commit and physical boundary."""
    groups = defaultdict(dict)
    for version, checkpoint in rows:
        if (
            checkpoint.resume_mode is not ResumeMode.BOUNDARY_RESTORE
            or checkpoint.tp_size is None
        ):
            continue
        domain = checkpoint.prefix_domain
        position = (version, checkpoint.checkpoint_boundary, checkpoint.state_start)
        groups[domain, checkpoint.tp_size, position][checkpoint.tp_rank] = checkpoint
    return {
        key: tuple(ranks.values())
        for key, ranks in groups.items()
        if len(ranks) == key[1]
    }


def latest_complete_checkpoint(rows):
    """Find the most recent complete physical boundary per compatibility domain."""
    latest = {}
    for (domain, tp_size, position), checkpoints in complete_checkpoint_groups(
        rows
    ).items():
        key = (domain, tp_size)
        if key not in latest or position > latest[key][0]:
            latest[key] = position, checkpoints

    covered = {
        (domain, checkpoint.compatibility_fingerprint)
        for (domain, _), (_, checkpoints) in latest.items()
        for checkpoint in checkpoints
    }
    keep = {
        (checkpoint.commit_id, checkpoint.checkpoint_id)
        for _, checkpoints in latest.values()
        for checkpoint in checkpoints
    }
    legacy = {}
    for version, checkpoint in rows:
        if (
            checkpoint.tp_size is not None
            or checkpoint.resume_mode is not ResumeMode.BOUNDARY_RESTORE
        ):
            continue
        key = (checkpoint.prefix_domain, checkpoint.compatibility_fingerprint)
        # v2 descriptors have no rank metadata. Retain a candidate for each
        # legacy rank layout until a complete, versioned group covers it.
        if key in covered:
            continue
        position = (version, checkpoint.checkpoint_boundary)
        if key not in legacy or position > legacy[key][0]:
            legacy[key] = position, checkpoint
    keep.update(
        (checkpoint.commit_id, checkpoint.checkpoint_id)
        for _, checkpoint in legacy.values()
    )
    return keep
