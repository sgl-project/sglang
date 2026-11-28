"""Storage contract for a separately owned durable session ledger.

The API is synchronous at the storage-service boundary. GPU scheduler callers
must enqueue work through the coordinator/client, never wait on database I/O.
"""

from __future__ import annotations

from typing import Protocol

from sglang.srt.session.durable_types import (
    BoundaryCheckpoint,
    BranchCommit,
    BranchHead,
    CheckpointAttempt,
    CommitReceipt,
    RestoreCheckpointSource,
    SessionEvent,
    SessionKey,
    SessionManifest,
    TurnAdmission,
    TurnRequest,
    TurnResult,
    WriterLease,
)


class SessionStore(Protocol):
    def create_session(
        self, tenant_id: str, session_id: str, *, expires_at: float | None = None
    ) -> SessionManifest: ...

    def get_session(self, key: SessionKey) -> SessionManifest: ...

    def get_current_session(
        self, tenant_id: str, session_id: str
    ) -> SessionManifest: ...

    def create_branch(
        self,
        key: SessionKey,
        branch_id: str,
        *,
        source_branch_id: str | None = None,
        source_commit_id: str | None = None,
        checkpoint_boundary: int | None = None,
    ) -> BranchHead: ...

    def get_head(self, key: SessionKey, branch_id: str) -> BranchHead: ...

    def acquire_writer(
        self,
        key: SessionKey,
        branch_id: str,
        owner: str,
        *,
        expected_head_version: int,
        lease_seconds: float,
    ) -> WriterLease: ...

    def renew_writer(
        self, lease: WriterLease, *, lease_seconds: float
    ) -> WriterLease: ...

    def release_writer(self, lease: WriterLease) -> None: ...

    def begin_turn(
        self,
        lease: WriterLease,
        request: TurnRequest,
        *,
        expected_head_version: int,
        attempt_id: str,
    ) -> TurnAdmission: ...

    def commit_turn(
        self, lease: WriterLease, admission: TurnAdmission, result: TurnResult
    ) -> CommitReceipt: ...

    def get_turn(
        self, key: SessionKey, branch_id: str, idempotency_key: str
    ) -> TurnAdmission: ...

    def validate_restore_attempt(self, attempt: CheckpointAttempt) -> float: ...

    def read_prefill_input(
        self, attempt: CheckpointAttempt
    ) -> tuple[tuple[int, ...], str]:
        """Return the input tokens and sampling facts for an active attempt."""
        ...

    def lookup_restore_checkpoint(
        self,
        attempt: CheckpointAttempt,
        fingerprint: str,
        max_prefix: int,
        *,
        before_commit_id: str | None = None,
    ) -> tuple[RestoreCheckpointSource | None, str | None]: ...

    def read_turn_input(
        self, key: SessionKey, branch_id: str, idempotency_key: str
    ) -> tuple[int, ...]: ...

    def get_commit(self, key: SessionKey, commit_id: str) -> BranchCommit: ...

    def read_history(
        self, key: SessionKey, branch_id: str, *, commit_id: str | None = None
    ) -> tuple[int, ...]: ...

    def append_event(
        self,
        key: SessionKey,
        branch_id: str,
        *,
        idempotency_key: str,
        kind: str,
        payload_json: str,
    ) -> SessionEvent: ...

    def read_events(
        self,
        key: SessionKey,
        branch_id: str,
        *,
        after_seq: int = 0,
        limit: int = 1000,
        through_commit_id: str | None = None,
    ) -> tuple[SessionEvent, ...]: ...

    def close_branch(self, key: SessionKey, branch_id: str) -> None: ...

    def close_session(self, key: SessionKey) -> None: ...

    def check_checkpoint_quota(
        self, key: SessionKey, checkpoint: BoundaryCheckpoint
    ) -> int | None: ...

    def publish_checkpoint(
        self,
        key: SessionKey,
        checkpoint: BoundaryCheckpoint,
        *,
        attempt_id: str,
        hold_rank_publication: bool = False,
    ) -> None: ...

    def read_checkpoints(
        self, key: SessionKey, commit_id: str, *, complete_only: bool = False
    ) -> tuple[BoundaryCheckpoint, ...]: ...

    def close(self) -> None: ...
