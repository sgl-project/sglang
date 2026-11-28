"""GPU-independent values exchanged with the durable session service.

Only normalized, accepted facts belong here. Req, tensors, allocator offsets and
live cache handles must never enter these records. JSON fields are canonical
strings so frozen records cannot hide mutable dictionaries.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from enum import Enum

from sglang.srt.mem_cache.persistent_artifact import Dsv41PageBundleRef
from sglang.srt.session.checkpoint_codec import CheckpointSpan

PD_CACHE_MISS = "DurableCacheRestoreMiss"


class DurableSessionError(Exception):
    """Base error for the durable session protocol."""


class SessionNotFound(DurableSessionError):
    pass


class SessionClosed(DurableSessionError):
    """The incarnation was deleted or its retention deadline has passed."""


class VersionConflict(DurableSessionError):
    pass


class LeaseConflict(DurableSessionError):
    pass


class IdempotencyConflict(DurableSessionError):
    pass


class HistoryCorrupted(DurableSessionError):
    """Required history is missing or fails its integrity checks."""


class RequiredHistoryQuotaExceeded(DurableSessionError):
    """The ledger cannot retain additional required facts."""


class CheckpointQuotaExceeded(DurableSessionError):
    """The optional checkpoint cannot be retained within the cache budget."""


class UnsupportedSchema(DurableSessionError):
    pass


class StoreUnavailable(DurableSessionError):
    """The ledger could not confirm an operation; retries must use the same key."""


def canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _json_object(value: str) -> str:
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    parsed = json.loads(value, parse_constant=reject_constant)
    if not isinstance(parsed, dict):
        raise ValueError("Fact metadata must be a JSON object")
    return canonical_json(parsed)


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("Identifiers must be nonempty strings without NUL")


def _tokens(values) -> tuple[int, ...]:
    result = tuple(values)
    if any(type(token) is not int or not 0 <= token < 2**31 for token in result):
        raise ValueError("Token IDs must be nonnegative int32 values")
    return result


@dataclass(frozen=True)
class SessionKey:
    tenant_id: str
    session_id: str
    incarnation_id: str

    def __post_init__(self):
        for value in (self.tenant_id, self.session_id, self.incarnation_id):
            _identifier(value)


@dataclass(frozen=True)
class SessionManifest:
    key: SessionKey
    created_at: float
    expires_at: float | None
    tombstoned_at: float | None = None


@dataclass(frozen=True)
class BranchHead:
    key: SessionKey
    branch_id: str
    head_commit_id: str | None
    head_version: int
    writer_epoch: int
    lease_owner: str | None
    lease_deadline: float | None
    event_seq: int
    fork_source_branch_id: str | None = None
    fork_commit_id: str | None = None
    fork_checkpoint_boundary: int | None = None
    tombstoned_at: float | None = None


@dataclass(frozen=True)
class WriterLease:
    key: SessionKey
    branch_id: str
    owner: str
    writer_epoch: int
    deadline: float


@dataclass(frozen=True)
class TurnRequest:
    """An immutable admission payload; input_ids is always an append suffix.

    model_identity must name immutable weights/adapters/tokenizer compatibility,
    rather than just a mutable model path. prompt_metadata_json carries revision,
    position/segment and source information; interaction_json carries any raw
    messages/tool schema or stable, retained external event references.
    """

    turn_id: str
    idempotency_key: str
    input_ids: tuple[int, ...]
    model_identity: str
    input_revision: str
    sampling_params_json: str = "{}"
    prompt_metadata_json: str = "{}"
    interaction_json: str = "{}"

    def __post_init__(self):
        for value in (
            self.turn_id,
            self.idempotency_key,
            self.model_identity,
            self.input_revision,
        ):
            _identifier(value)
        object.__setattr__(self, "input_ids", _tokens(self.input_ids))
        for name in (
            "sampling_params_json",
            "prompt_metadata_json",
            "interaction_json",
        ):
            object.__setattr__(self, name, _json_object(getattr(self, name)))


@dataclass(frozen=True)
class TurnResult:
    """Only accepted output after stop/grammar truncation may be supplied."""

    output_ids: tuple[int, ...]
    output_text: str
    finish_reason: str
    usage_json: str = "{}"
    metadata_json: str = "{}"

    def __post_init__(self):
        object.__setattr__(self, "output_ids", _tokens(self.output_ids))
        if not isinstance(self.output_text, str):
            raise ValueError("output_text must be a string")
        _identifier(self.finish_reason)
        for name in ("usage_json", "metadata_json"):
            object.__setattr__(self, name, _json_object(getattr(self, name)))


@dataclass(frozen=True)
class CommitReceipt:
    commit_id: str
    turn_id: str
    head_version: int
    event_seq: int


@dataclass(frozen=True)
class TurnAdmission:
    key: SessionKey
    branch_id: str
    request: TurnRequest
    expected_head_version: int
    parent_commit_id: str | None
    input_chain_ref: str | None
    input_len: int
    writer_epoch: int
    attempt_id: str
    receipt: CommitReceipt | None = None


@dataclass(frozen=True)
class CheckpointAttempt:
    """Internal scheduler authorization tied to an admitted durable turn."""

    key: SessionKey
    branch_id: str
    idempotency_key: str
    writer_epoch: int
    attempt_id: str
    model_identity: str
    parent_commit_id: str | None

    @classmethod
    def from_admission(cls, admission: TurnAdmission):
        return cls(
            key=admission.key,
            branch_id=admission.branch_id,
            idempotency_key=admission.request.idempotency_key,
            writer_epoch=admission.writer_epoch,
            attempt_id=admission.attempt_id,
            model_identity=admission.request.model_identity,
            parent_commit_id=admission.parent_commit_id,
        )


@dataclass(frozen=True)
class BranchCommit:
    key: SessionKey
    branch_id: str
    commit_id: str
    parent_commit_id: str | None
    request: TurnRequest
    result: TurnResult
    input_chain_ref: str | None
    token_chain_ref: str | None
    logical_committed_len: int
    writer_epoch: int
    attempt_id: str
    head_version: int
    event_seq: int
    created_at: float

    @property
    def receipt(self) -> CommitReceipt:
        return CommitReceipt(
            self.commit_id, self.request.turn_id, self.head_version, self.event_seq
        )


@dataclass(frozen=True)
class SessionEvent:
    key: SessionKey
    branch_id: str
    event_id: str
    event_seq: int
    kind: str
    payload_json: str
    commit_id: str | None
    created_at: float


class ResumeMode(str, Enum):
    PREFIX_REPLAY = "PREFIX_REPLAY"
    BOUNDARY_RESTORE = "BOUNDARY_RESTORE"


@dataclass(frozen=True)
class ArtifactRef:
    component: str
    object_id: str
    generation: str
    locator: str
    size_bytes: int
    sha256: str
    durability_class: str

    def __post_init__(self):
        for value in (self.component, self.object_id, self.generation, self.locator):
            _identifier(value)
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError("Artifact bytes must have a positive size")
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("Artifact bytes require a SHA256 checksum")


@dataclass(frozen=True)
class BoundaryCheckpoint:
    """A descriptor, not proof of model completeness; codecs supply that proof."""

    checkpoint_id: str
    commit_id: str
    prefix_identity: str
    checkpoint_boundary: int
    logical_committed_len: int
    materialized_len: int
    compatibility_fingerprint: str
    required_components: tuple[str, ...]
    component_refs: tuple[ArtifactRef, ...]
    resume_mode: ResumeMode
    page_size: int
    prefix_pages: tuple[Dsv41PageBundleRef, ...]
    state_start: int | None = None
    tp_rank: int | None = None
    tp_size: int | None = None

    def __post_init__(self):
        CheckpointSpan(
            self.logical_committed_len,
            self.materialized_len,
            self.checkpoint_boundary,
        )
        for value in (self.checkpoint_id, self.commit_id):
            _identifier(value)
        if (self.tp_rank is not None or self.tp_size is not None) and (
            type(self.tp_rank) is not int
            or type(self.tp_size) is not int
            or not 0 <= self.tp_rank < self.tp_size
        ):
            raise ValueError(
                "Checkpoint requires a valid tensor parallel rank and size"
            )
        if not all(
            re.fullmatch(r"[a-f0-9]{64}", value)
            for value in (self.prefix_identity, self.compatibility_fingerprint)
        ):
            raise ValueError("Checkpoint identities require SHA256 digests")
        pages = tuple(self.prefix_pages)
        if (
            type(self.page_size) is not int
            or self.page_size <= 0
            or not pages
            or self.checkpoint_boundary != self.page_size * len(pages)
            or len({page.logical_key for page in pages}) != len(pages)
            or len(
                {
                    (page.backend, page.compatibility, page.namespace, page.fingerprint)
                    for page in pages
                }
            )
            != 1
        ):
            raise ValueError(
                "Checkpoint requires a full prefix in one page-bundle namespace"
            )
        mode = ResumeMode(self.resume_mode)
        required = tuple(self.required_components)
        refs = tuple(self.component_refs)
        if len(set(required)) != len(required):
            raise ValueError("Checkpoint components must be unique")
        if len(refs) != len(required) or {ref.component for ref in refs} != set(
            required
        ):
            raise ValueError("Checkpoint components do not match their required set")
        if mode is ResumeMode.BOUNDARY_RESTORE and (
            not required
            or type(self.state_start) is not int
            or not 0 <= self.state_start < self.checkpoint_boundary
        ):
            raise ValueError("Boundary restore requires a nonempty private-state tail")
        if mode is ResumeMode.PREFIX_REPLAY and (
            required or self.state_start is not None
        ):
            raise ValueError("Prefix replay contains no private-state references")
        object.__setattr__(self, "required_components", required)
        object.__setattr__(self, "component_refs", refs)
        object.__setattr__(self, "prefix_pages", pages)
        object.__setattr__(self, "resume_mode", mode)

    @property
    def prefix_domain(self) -> tuple[str, str, str, str]:
        page = self.prefix_pages[0]
        return (page.backend, page.namespace, page.compatibility, page.fingerprint)

    @classmethod
    def from_dict(cls, fields, *, prefix_pages=None):
        if prefix_pages is None:
            prefix_pages = tuple(
                Dsv41PageBundleRef.from_dict(page) for page in fields["prefix_pages"]
            )
        return cls(
            **{
                **fields,
                "component_refs": tuple(
                    ArtifactRef(**ref) for ref in fields["component_refs"]
                ),
                "prefix_pages": prefix_pages,
            }
        )


@dataclass(frozen=True)
class RestoreCheckpointSource:
    """Compatible checkpoint descriptors and their verified committed history."""

    commit: BranchCommit
    tokens: tuple[int, ...]
    checkpoints: tuple[BoundaryCheckpoint, ...]
    lease_deadline: float


def validate_deadline(value: float) -> None:
    if not math.isfinite(value):
        raise ValueError("Deadlines must be finite")
