"""Single-owner SQLite reference ledger for durable session facts.

Run this object in the session service, not in each P/D worker. Required facts
and token chunks share a WAL + FULL transaction. Optional KV/state artifacts
have no bearing on whether that transaction succeeds. The database directory
must be a pre-provisioned reliable local volume, not a network filesystem.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path

from sglang.srt.session import checkpoint_prefix
from sglang.srt.session.artifact_catalog import prefix_identity
from sglang.srt.session.durable_types import (
    BoundaryCheckpoint,
    BranchCommit,
    BranchHead,
    CheckpointAttempt,
    CheckpointQuotaExceeded,
    CommitReceipt,
    HistoryCorrupted,
    IdempotencyConflict,
    LeaseConflict,
    RequiredHistoryQuotaExceeded,
    RestoreCheckpointSource,
    ResumeMode,
    SessionClosed,
    SessionEvent,
    SessionKey,
    SessionManifest,
    SessionNotFound,
    TurnAdmission,
    TurnRequest,
    TurnResult,
    UnsupportedSchema,
    VersionConflict,
    WriterLease,
    _identifier,
    _json_object,
    _tokens,
    canonical_json,
    validate_deadline,
)
from sglang.srt.session.retention_gc import (
    CHECKPOINT_PUBLISH_TIMEOUT_SECONDS,
    CheckpointRetentionEntry,
    RetentionPolicy,
    boundary_state_objects,
    checkpoint_objects,
    complete_checkpoint_groups,
    latest_complete_checkpoint,
    prefix_page_objects,
)


class SQLiteSessionStore:
    SCHEMA_VERSION = 6
    APPLICATION_ID = 0x53474C53  # SGLS; never adopt an unrelated SQLite database.
    _RESTORE_SCAN_COMMITS = 16

    _SCHEMA = (
        """CREATE TABLE schema_migrations (
            version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)""",
        """CREATE TABLE sessions (
            scope TEXT PRIMARY KEY, tenant_id TEXT NOT NULL,
            session_id TEXT NOT NULL, incarnation_id TEXT NOT NULL,
            created_at REAL NOT NULL, expires_at REAL, tombstoned_at REAL,
            UNIQUE(tenant_id, session_id, incarnation_id))""",
        """CREATE UNIQUE INDEX live_session ON sessions(tenant_id, session_id)
            WHERE tombstoned_at IS NULL""",
        """CREATE TABLE branches (
            scope TEXT NOT NULL REFERENCES sessions(scope), branch_id TEXT NOT NULL,
            head_commit_id TEXT, head_version INTEGER NOT NULL DEFAULT 0,
            writer_epoch INTEGER NOT NULL DEFAULT 0, lease_owner TEXT,
            lease_deadline REAL, event_seq INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(scope, branch_id))""",
        """CREATE TABLE token_chunks (
            tenant_id TEXT NOT NULL, chunk_ref TEXT NOT NULL, parent_ref TEXT,
            tokens_json TEXT NOT NULL, total_len INTEGER NOT NULL,
            PRIMARY KEY(tenant_id, chunk_ref))""",
        """CREATE TABLE turns (
            scope TEXT NOT NULL, branch_id TEXT NOT NULL, idempotency_key TEXT NOT NULL,
            turn_id TEXT NOT NULL, request_hash TEXT NOT NULL, request_json TEXT NOT NULL,
            expected_head_version INTEGER NOT NULL, parent_commit_id TEXT,
            input_chain_ref TEXT, input_len INTEGER NOT NULL,
            writer_epoch INTEGER NOT NULL, attempt_id TEXT NOT NULL, commit_id TEXT,
            PRIMARY KEY(scope, branch_id, idempotency_key),
            UNIQUE(scope, branch_id, turn_id),
            FOREIGN KEY(scope, branch_id) REFERENCES branches(scope, branch_id))""",
        """CREATE TABLE commits (
            commit_id TEXT PRIMARY KEY, scope TEXT NOT NULL, branch_id TEXT NOT NULL,
            parent_commit_id TEXT REFERENCES commits(commit_id),
            request_json TEXT NOT NULL, result_json TEXT NOT NULL,
            input_chain_ref TEXT, token_chain_ref TEXT,
            logical_committed_len INTEGER NOT NULL, writer_epoch INTEGER NOT NULL,
            attempt_id TEXT NOT NULL, head_version INTEGER NOT NULL,
            event_seq INTEGER NOT NULL, created_at REAL NOT NULL, facts_hash TEXT NOT NULL,
            UNIQUE(scope, branch_id, head_version),
            FOREIGN KEY(scope, branch_id) REFERENCES branches(scope, branch_id))""",
        """CREATE TABLE events (
            scope TEXT NOT NULL, branch_id TEXT NOT NULL, source TEXT NOT NULL,
            idempotency_key TEXT NOT NULL, event_id TEXT NOT NULL UNIQUE,
            event_seq INTEGER NOT NULL, kind TEXT NOT NULL, payload_json TEXT NOT NULL,
            commit_id TEXT REFERENCES commits(commit_id), created_at REAL NOT NULL,
            PRIMARY KEY(scope, branch_id, source, idempotency_key),
            UNIQUE(scope, branch_id, event_seq),
            FOREIGN KEY(scope, branch_id) REFERENCES branches(scope, branch_id))""",
    )
    _CHECKPOINT_SCHEMA = """CREATE TABLE boundary_checkpoints (
        commit_id TEXT NOT NULL REFERENCES commits(commit_id),
        checkpoint_id TEXT NOT NULL,
        descriptor_json TEXT NOT NULL, descriptor_hash TEXT NOT NULL,
        PRIMARY KEY(commit_id, checkpoint_id))"""

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], float] = time.time,
        timeout: float = 5.0,
        retention: RetentionPolicy = RetentionPolicy(),
    ):
        if str(path) == ":memory:":
            raise ValueError("A durable store requires a filesystem database")
        self.path = Path(path).resolve()
        self._clock = clock
        self.retention = retention
        self._pid = os.getpid()
        self._closed = False
        self._conn = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        try:
            self._initialize()
        except BaseException:
            self._conn.close()
            self._closed = True
            raise

    def _initialize(self):
        # Validate ownership before changing even the database's journal mode.
        app_id = self._conn.execute("PRAGMA application_id").fetchone()[0]
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        tables = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        new = not tables and app_id == 0 and version == 0
        if not new and (
            app_id != self.APPLICATION_ID or not 1 <= version <= self.SCHEMA_VERSION
        ):
            raise UnsupportedSchema(
                f"Unsupported session store: app={app_id}, v={version}"
            )
        if self._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            raise UnsupportedSchema("Session store requires SQLite WAL mode")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._transaction():
            # Another opener may have initialized the empty file while we waited.
            app_id = self._conn.execute("PRAGMA application_id").fetchone()[0]
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            tables = self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            if not tables and app_id == 0 and version == 0:
                for statement in self._SCHEMA:
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA application_id={self.APPLICATION_ID}")
                self._conn.execute("PRAGMA user_version=1")
                self._conn.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?)",
                    (1, self._now()),
                )
                version = 1
            elif (
                app_id != self.APPLICATION_ID or not 1 <= version <= self.SCHEMA_VERSION
            ):
                raise UnsupportedSchema("Session schema changed during initialization")
            migrations = self._conn.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            ).fetchall()
            if [row[0] for row in migrations] != list(range(1, version + 1)):
                raise UnsupportedSchema(
                    "Session schema migration history is inconsistent"
                )
            if version == 1:
                self._conn.execute(self._CHECKPOINT_SCHEMA)
                self._conn.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?)", (2, self._now())
                )
                self._conn.execute("PRAGMA user_version=2")
                version = 2
            if version == 2:
                self._migrate_retention()
                self._conn.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?)", (3, self._now())
                )
                self._conn.execute("PRAGMA user_version=3")
                version = 3
            if version == 3:
                self._migrate_branches()
                self._conn.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?)", (4, self._now())
                )
                self._conn.execute("PRAGMA user_version=4")
                version = 4
            if version == 4:
                self._migrate_checkpoint_prefixes()
                self._conn.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?)", (5, self._now())
                )
                self._conn.execute("PRAGMA user_version=5")
                version = 5
            if version == 5:
                self._conn.execute(
                    "ALTER TABLE boundary_checkpoints ADD COLUMN rank_publication_until REAL"
                )
                self._conn.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?)", (6, self._now())
                )
                self._conn.execute("PRAGMA user_version=6")
        # Persist initial directory entries in addition to SQLite's WAL syncs.
        directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _now(self) -> float:
        now = self._clock()
        validate_deadline(now)
        return now

    def _migrate_retention(self) -> None:
        self._conn.execute(
            "CREATE TABLE ledger_usage (required_history_bytes INTEGER NOT NULL)"
        )
        self._conn.execute("INSERT INTO ledger_usage VALUES (0)")
        self._conn.execute("ALTER TABLE sessions ADD COLUMN purged_at REAL")
        self._conn.execute(
            "CREATE INDEX uncollected_sessions ON sessions(tombstoned_at) WHERE purged_at IS NULL"
        )
        self._conn.execute(
            "ALTER TABLE boundary_checkpoints ADD COLUMN published_at REAL NOT NULL DEFAULT 0"
        )
        # Old descriptors did not track publication time. Give them a full TTL
        # after upgrade in case an exporter only recently attached one.
        self._conn.execute(
            "UPDATE boundary_checkpoints SET published_at=?", (self._now(),)
        )
        self._conn.execute(
            """CREATE TABLE checkpoint_objects (
                kind TEXT NOT NULL, object_key TEXT NOT NULL, size_bytes INTEGER NOT NULL,
                PRIMARY KEY(kind, object_key))"""
        )
        self._conn.execute(
            """CREATE TABLE checkpoint_object_refs (
                commit_id TEXT NOT NULL, checkpoint_id TEXT NOT NULL,
                kind TEXT NOT NULL, object_key TEXT NOT NULL,
                PRIMARY KEY(commit_id, checkpoint_id, kind, object_key),
                FOREIGN KEY(commit_id, checkpoint_id)
                    REFERENCES boundary_checkpoints(commit_id, checkpoint_id) ON DELETE CASCADE,
                FOREIGN KEY(kind, object_key) REFERENCES checkpoint_objects(kind, object_key))"""
        )
        self._conn.execute(
            "CREATE INDEX checkpoint_refs_by_object ON checkpoint_object_refs(kind, object_key)"
        )
        self._conn.execute(
            """CREATE TRIGGER release_checkpoint_object AFTER DELETE ON checkpoint_object_refs
               WHEN NOT EXISTS (
                   SELECT 1 FROM checkpoint_object_refs WHERE kind=old.kind AND object_key=old.object_key
               ) BEGIN
                   DELETE FROM checkpoint_objects WHERE kind=old.kind AND object_key=old.object_key;
               END"""
        )
        for payload, digest in self._conn.execute(
            "SELECT descriptor_json, descriptor_hash FROM boundary_checkpoints"
        ):
            checkpoint = self._decode_checkpoint(payload, digest)
            if checkpoint is not None:
                self._record_checkpoint_objects(
                    checkpoint, checkpoint_objects(checkpoint)
                )
        # Charge the actual UTF-8 payloads, including records duplicated by the
        # ledger for retries. All expressions interpolate fixed schema names.
        for table, columns in (
            ("token_chunks", ("tokens_json",)),
            ("turns", ("request_json",)),
            ("commits", ("request_json", "result_json")),
            ("events", ("payload_json",)),
        ):
            row_bytes = " + ".join(
                f"length(CAST({column} AS BLOB))" for column in columns
            )
            old_bytes = " + ".join(
                f"length(CAST(old.{column} AS BLOB))" for column in columns
            )
            new_bytes = " + ".join(
                f"length(CAST(new.{column} AS BLOB))" for column in columns
            )
            self._conn.execute(
                f"""UPDATE ledger_usage SET required_history_bytes=required_history_bytes
                    + (SELECT COALESCE(SUM({row_bytes}), 0) FROM {table})"""
            )
            for name, operation, change in (
                ("insert", "INSERT", new_bytes),
                ("delete", "DELETE", f"-({old_bytes})"),
                (
                    "update",
                    f"UPDATE OF {', '.join(columns)}",
                    f"{new_bytes} - ({old_bytes})",
                ),
            ):
                self._conn.execute(
                    f"""CREATE TRIGGER retention_{table}_{name} AFTER {operation} ON {table}
                        BEGIN
                          UPDATE ledger_usage SET required_history_bytes=required_history_bytes + ({change});
                        END"""
                )

    def _required_history_bytes(self) -> int:
        return self._conn.execute(
            "SELECT required_history_bytes FROM ledger_usage"
        ).fetchone()[0]

    def _check_history_quota(self) -> None:
        limit = self.retention.required_history_max_bytes
        if limit is not None and self._required_history_bytes() > limit:
            raise RequiredHistoryQuotaExceeded(
                "Required session history quota exceeded"
            )

    def _reclaim_branch_records(self, *, incoming: int = 0) -> None:
        """Make room using only closed incarnations whose facts have been collected."""
        limit = self.retention.metadata_max_branches
        if limit is None:
            return
        count = self._conn.execute("SELECT COUNT(*) FROM branches").fetchone()[0]
        needed = count + incoming - limit
        if needed <= 0:
            return
        scopes = []
        for scope, branches in self._conn.execute(
            """SELECT s.scope, COUNT(*) FROM sessions s JOIN branches b USING(scope)
               WHERE s.purged_at IS NOT NULL
               GROUP BY s.scope ORDER BY s.purged_at, s.scope"""
        ):
            scopes.append((scope,))
            needed -= branches
            if needed <= 0:
                break
        if needed > 0 and incoming:
            raise RequiredHistoryQuotaExceeded("Session branch metadata quota exceeded")
        self._conn.executemany("DELETE FROM branches WHERE scope=?", scopes)
        self._conn.executemany("DELETE FROM sessions WHERE scope=?", scopes)

    def _migrate_branches(self) -> None:
        for column in (
            "fork_source_branch_id TEXT",
            "fork_commit_id TEXT",
            "fork_checkpoint_boundary INTEGER",
            "tombstoned_at REAL",
            "purged_at REAL",
        ):
            self._conn.execute(f"ALTER TABLE branches ADD COLUMN {column}")
        self._conn.execute(
            """CREATE INDEX uncollected_branches ON branches(tombstoned_at, scope)
               WHERE purged_at IS NULL AND tombstoned_at IS NOT NULL"""
        )
        self._conn.execute(
            """UPDATE branches AS b SET
                   tombstoned_at=(SELECT s.tombstoned_at FROM sessions s WHERE s.scope=b.scope),
                   purged_at=(SELECT s.purged_at FROM sessions s WHERE s.scope=b.scope)
               WHERE b.scope IN (SELECT scope FROM sessions WHERE tombstoned_at IS NOT NULL)"""
        )

    def _migrate_checkpoint_prefixes(self) -> None:
        checkpoint_prefix.create_schema(self._conn)
        # Rebuild native object claims from the verified legacy manifests.
        # The existing delete trigger releases the old per-manifest charges.
        self._conn.execute("DELETE FROM checkpoint_object_refs WHERE kind='prefix'")
        self._conn.execute("DELETE FROM checkpoint_objects WHERE kind='prefix'")
        while rows := self._conn.execute(
            """SELECT b.commit_id, b.checkpoint_id, s.tenant_id, b.descriptor_json, b.descriptor_hash
               FROM boundary_checkpoints b JOIN commits c USING(commit_id) JOIN sessions s USING(scope)
               WHERE b.prefix_ref IS NULL LIMIT 64"""
        ).fetchall():
            for commit_id, checkpoint_id, tenant, payload, digest in rows:
                checkpoint = self._decode_checkpoint(payload, digest)
                if checkpoint is None or (
                    checkpoint.commit_id,
                    checkpoint.checkpoint_id,
                ) != (commit_id, checkpoint_id):
                    self._conn.execute(
                        "DELETE FROM boundary_checkpoints WHERE commit_id=? AND checkpoint_id=?",
                        (commit_id, checkpoint_id),
                    )
                    continue
                root, suffix = checkpoint_prefix.plan_prefix(
                    self._conn, tenant, checkpoint.prefix_pages
                )
                checkpoint_prefix.store_suffix(self._conn, suffix)
                payload, digest = self._checkpoint_payload(checkpoint, root)
                self._conn.execute(
                    """UPDATE boundary_checkpoints SET descriptor_json=?, descriptor_hash=?, prefix_ref=?
                       WHERE commit_id=? AND checkpoint_id=?""",
                    (payload, digest, root, commit_id, checkpoint_id),
                )

    def _check_owner(self):
        if self._closed or os.getpid() != self._pid:
            raise RuntimeError("Session store is closed or inherited across a fork")

    @contextmanager
    def _transaction(self, *, write: bool = True) -> Iterator[None]:
        self._check_owner()
        self._conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _scope(key: SessionKey) -> str:
        return canonical_json([key.tenant_id, key.session_id, key.incarnation_id])

    def _manifest(self, key: SessionKey, *, active: bool = True) -> SessionManifest:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE scope=?", (self._scope(key),)
        ).fetchone()
        if row is None:
            raise SessionNotFound("Unknown session incarnation")
        manifest = SessionManifest(
            key, row["created_at"], row["expires_at"], row["tombstoned_at"]
        )
        if active and (
            manifest.tombstoned_at is not None
            or (manifest.expires_at is not None and manifest.expires_at <= self._now())
        ):
            raise SessionClosed("Session incarnation is deleted or expired")
        return manifest

    def _head(
        self, key: SessionKey, branch_id: str, *, active: bool = True
    ) -> BranchHead:
        row = self._conn.execute(
            "SELECT * FROM branches WHERE scope=? AND branch_id=?",
            (self._scope(key), branch_id),
        ).fetchone()
        if row is None:
            raise SessionNotFound("Unknown branch")
        if active and row["tombstoned_at"] is not None:
            raise SessionClosed("Session branch is closed")
        return BranchHead(
            key,
            branch_id,
            row["head_commit_id"],
            row["head_version"],
            row["writer_epoch"],
            row["lease_owner"],
            row["lease_deadline"],
            row["event_seq"],
            row["fork_source_branch_id"],
            row["fork_commit_id"],
            row["fork_checkpoint_boundary"],
            row["tombstoned_at"],
        )

    def create_session(
        self, tenant_id, session_id, *, expires_at=None
    ) -> SessionManifest:
        key = SessionKey(tenant_id, session_id, uuid.uuid4().hex)
        now = self._now()
        if expires_at is not None:
            validate_deadline(expires_at)
            if expires_at <= now:
                raise ValueError("New session must expire in the future")
        with self._transaction():
            if self._conn.execute(
                "SELECT 1 FROM sessions WHERE tenant_id=? AND session_id=? AND tombstoned_at IS NULL",
                (tenant_id, session_id),
            ).fetchone():
                raise VersionConflict(
                    "Session already exists; close it before recreating"
                )
            self._reclaim_branch_records(incoming=1)
            self._conn.execute(
                """INSERT INTO sessions
                   (scope, tenant_id, session_id, incarnation_id, created_at, expires_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    self._scope(key),
                    tenant_id,
                    session_id,
                    key.incarnation_id,
                    now,
                    expires_at,
                ),
            )
            self._conn.execute(
                "INSERT INTO branches(scope, branch_id) VALUES (?, 'main')",
                (self._scope(key),),
            )
        return SessionManifest(key, now, expires_at)

    def get_session(self, key) -> SessionManifest:
        with self._transaction(write=False):
            return self._manifest(key, active=False)

    def get_current_session(self, tenant_id, session_id) -> SessionManifest:
        with self._transaction(write=False):
            row = self._conn.execute(
                "SELECT incarnation_id FROM sessions WHERE tenant_id=? AND session_id=? AND tombstoned_at IS NULL",
                (tenant_id, session_id),
            ).fetchone()
            if row is None:
                raise SessionNotFound("No current session incarnation")
            return self._manifest(
                SessionKey(tenant_id, session_id, row[0]), active=False
            )

    def create_branch(
        self,
        key,
        branch_id,
        *,
        source_branch_id: str | None = None,
        source_commit_id: str | None = None,
        checkpoint_boundary: int | None = None,
    ) -> BranchHead:
        """Create an empty branch or anchor a new writer to a committed prefix."""
        _identifier(branch_id)
        if (source_branch_id is None) != (source_commit_id is None):
            raise ValueError("A fork requires both a source branch and a source commit")
        if source_branch_id is not None:
            _identifier(source_branch_id)
            _identifier(source_commit_id)
        if checkpoint_boundary is not None and (
            source_commit_id is None
            or type(checkpoint_boundary) is not int
            or checkpoint_boundary <= 0
        ):
            raise ValueError(
                "A fork checkpoint requires a positive boundary and source commit"
            )
        fork = (source_branch_id, source_commit_id, checkpoint_boundary)
        with self._transaction():
            self._manifest(key)
            try:
                existing = self._head(key, branch_id)
            except SessionNotFound:
                pass
            else:
                if fork != (
                    existing.fork_source_branch_id,
                    existing.fork_commit_id,
                    existing.fork_checkpoint_boundary,
                ):
                    raise VersionConflict("Branch already has a different fork origin")
                return existing
            if source_commit_id is not None:
                source = self._head(key, source_branch_id)
                self._branch_commit(source, source_commit_id, required=False)
                if (
                    checkpoint_boundary is not None
                    and not self._has_complete_checkpoint(
                        key.tenant_id, source_commit_id, checkpoint_boundary
                    )
                ):
                    raise VersionConflict("Fork boundary has no complete checkpoint")
            self._reclaim_branch_records(incoming=1)
            self._conn.execute(
                """INSERT INTO branches(
                       scope, branch_id, head_commit_id, fork_source_branch_id,
                       fork_commit_id, fork_checkpoint_boundary
                   ) VALUES (?, ?, ?, ?, ?, ?)""",
                (self._scope(key), branch_id, source_commit_id, *fork),
            )
            return self._head(key, branch_id)

    def get_head(self, key, branch_id) -> BranchHead:
        with self._transaction(write=False):
            self._manifest(key)
            return self._head(key, branch_id)

    def _deadline(self, lease_seconds: float) -> float:
        validate_deadline(lease_seconds)
        if lease_seconds <= 0:
            raise ValueError("Writer lease must have positive duration")
        deadline = self._now() + lease_seconds
        validate_deadline(deadline)
        return deadline

    def _validate_lease(
        self, lease: WriterLease, *, head: BranchHead | None = None
    ) -> None:
        if head is None:
            head = self._head(lease.key, lease.branch_id)
        if (
            head.writer_epoch != lease.writer_epoch
            or head.lease_owner != lease.owner
            or head.lease_deadline is None
            or head.lease_deadline <= self._now()
        ):
            raise LeaseConflict("Writer lease expired or was fenced")

    def acquire_writer(
        self, key, branch_id, owner, *, expected_head_version, lease_seconds
    ) -> WriterLease:
        _identifier(owner)
        self._validate_version(expected_head_version)
        with self._transaction():
            self._manifest(key)
            head = self._head(key, branch_id)
            if head.head_version != expected_head_version:
                raise VersionConflict("Branch head changed")
            if head.lease_deadline is not None and head.lease_deadline > self._now():
                raise LeaseConflict(
                    "Branch already has a writer; renew its existing lease"
                )
            deadline = self._deadline(lease_seconds)
            epoch = head.writer_epoch + 1
            self._conn.execute(
                "UPDATE branches SET writer_epoch=?, lease_owner=?, lease_deadline=? WHERE scope=? AND branch_id=?",
                (epoch, owner, deadline, self._scope(key), branch_id),
            )
            return WriterLease(key, branch_id, owner, epoch, deadline)

    def renew_writer(self, lease, *, lease_seconds) -> WriterLease:
        with self._transaction():
            self._manifest(lease.key)
            self._validate_lease(lease)
            deadline = self._deadline(lease_seconds)
            self._conn.execute(
                "UPDATE branches SET lease_deadline=? WHERE scope=? AND branch_id=?",
                (deadline, self._scope(lease.key), lease.branch_id),
            )
            return WriterLease(
                lease.key, lease.branch_id, lease.owner, lease.writer_epoch, deadline
            )

    def release_writer(self, lease) -> None:
        with self._transaction():
            self._manifest(lease.key)
            self._validate_lease(lease)
            self._conn.execute(
                "UPDATE branches SET writer_epoch=writer_epoch+1, lease_owner=NULL, lease_deadline=NULL WHERE scope=? AND branch_id=?",
                (self._scope(lease.key), lease.branch_id),
            )

    @staticmethod
    def _request_hash(request: TurnRequest, expected_head_version: int) -> str:
        return hashlib.sha256(
            canonical_json(
                ["session-turn-request-v1", asdict(request), expected_head_version]
            ).encode()
        ).hexdigest()

    @staticmethod
    def _validate_version(version):
        if type(version) is not int or version < 0:
            raise ValueError("Head version must be a nonnegative integer")

    @staticmethod
    def _chunk_ref(tenant_id, parent_ref, tokens) -> str:
        return hashlib.sha256(
            canonical_json(
                ["session-token-chain-v1", tenant_id, parent_ref, tokens]
            ).encode()
        ).hexdigest()

    def _put_chunk(self, tenant_id, parent_ref, parent_len, tokens):
        if parent_ref is None:
            if parent_len != 0:
                raise HistoryCorrupted("Required parent token chain is missing")
        elif self._chunk(tenant_id, parent_ref)[2] != parent_len:
            raise HistoryCorrupted(
                "Required parent token chunk has inconsistent length"
            )
        if not tokens:
            return parent_ref, parent_len
        ref = self._chunk_ref(tenant_id, parent_ref, tokens)
        total = parent_len + len(tokens)
        self._conn.execute(
            "INSERT OR IGNORE INTO token_chunks VALUES (?, ?, ?, ?, ?)",
            (tenant_id, ref, parent_ref, canonical_json(tokens), total),
        )
        # A pre-existing deduplicated object must pass the same checks as a new
        # object. Never acknowledge a reference to corrupt required content.
        if self._chunk(tenant_id, ref) != (tuple(tokens), parent_ref, total):
            raise HistoryCorrupted("Existing token chunk disagrees with its content ID")
        return ref, total

    def _chunk(self, tenant_id, ref):
        row = self._conn.execute(
            "SELECT * FROM token_chunks WHERE tenant_id=? AND chunk_ref=?",
            (tenant_id, ref),
        ).fetchone()
        if row is None:
            raise HistoryCorrupted("Required token chunk is missing")
        try:
            tokens = _tokens(json.loads(row["tokens_json"]))
        except (ValueError, TypeError) as exc:
            raise HistoryCorrupted("Invalid required token chunk") from exc
        if (
            not tokens
            or type(row["total_len"]) is not int
            or row["total_len"] < len(tokens)
            or self._chunk_ref(tenant_id, row["parent_ref"], tokens) != ref
        ):
            raise HistoryCorrupted("Required token chunk checksum/length mismatch")
        return tokens, row["parent_ref"], row["total_len"]

    def _turn(self, key, branch_id, idempotency_key):
        return self._conn.execute(
            "SELECT * FROM turns WHERE scope=? AND branch_id=? AND idempotency_key=?",
            (self._scope(key), branch_id, idempotency_key),
        ).fetchone()

    def _admission(self, key, row) -> TurnAdmission:
        try:
            request = TurnRequest(**json.loads(row["request_json"]))
        except (ValueError, TypeError, KeyError) as exc:
            raise HistoryCorrupted("Invalid required admission facts") from exc
        if (
            self._request_hash(request, row["expected_head_version"])
            != row["request_hash"]
        ):
            raise HistoryCorrupted("Required admission facts checksum mismatch")
        receipt = (
            self._commit(key, row["commit_id"]).receipt if row["commit_id"] else None
        )
        return TurnAdmission(
            key,
            row["branch_id"],
            request,
            row["expected_head_version"],
            row["parent_commit_id"],
            row["input_chain_ref"],
            row["input_len"],
            row["writer_epoch"],
            row["attempt_id"],
            receipt,
        )

    def get_turn(self, key, branch_id, idempotency_key) -> TurnAdmission:
        """Read durable admission facts, including an uncommitted attempt."""
        with self._transaction(write=False):
            self._manifest(key)
            self._head(key, branch_id)
            row = self._turn(key, branch_id, idempotency_key)
            if row is None:
                raise SessionNotFound("Unknown turn")
            return self._admission(key, row)

    def validate_restore_attempt(self, attempt: CheckpointAttempt) -> float:
        """Fence optional restore against the current uncommitted admission."""
        with self._transaction(write=False):
            _, _, deadline = self._validate_restore_attempt(attempt)
            return deadline

    def _validate_restore_attempt(
        self, attempt: CheckpointAttempt
    ) -> tuple[BranchHead, TurnAdmission, float]:
        key, branch = attempt.key, attempt.branch_id
        session = self._manifest(key)
        head = self._head(key, branch)
        row = self._turn(key, branch, attempt.idempotency_key)
        if (
            row is None
            or head.lease_owner is None
            or head.lease_deadline is None
            or head.lease_deadline <= self._now()
            or head.writer_epoch != attempt.writer_epoch
            or head.head_commit_id != attempt.parent_commit_id
            or row["writer_epoch"] != attempt.writer_epoch
            or row["attempt_id"] != attempt.attempt_id
            or row["parent_commit_id"] != attempt.parent_commit_id
            or row["commit_id"] is not None
        ):
            raise LeaseConflict("The checkpoint restore attempt has expired")
        admitted = self._admission(key, row)
        if admitted.request.model_identity != attempt.model_identity:
            raise VersionConflict("Checkpoint restore model identity changed")
        deadline = min(head.lease_deadline, session.expires_at or head.lease_deadline)
        return head, admitted, deadline

    def read_prefill_input(
        self, attempt: CheckpointAttempt
    ) -> tuple[tuple[int, ...], str]:
        """Read verified inputs for the active attempt in one ledger snapshot."""
        with self._transaction(write=False):
            _, admitted, deadline = self._validate_restore_attempt(attempt)
            tokens = self._read_chain(
                attempt.key.tenant_id, admitted.input_chain_ref, admitted.input_len
            )
            if deadline <= self._now():
                self._manifest(attempt.key)
                raise LeaseConflict("The checkpoint restore attempt has expired")
            return tokens, admitted.request.sampling_params_json

    def read_turn_input(self, key, branch_id, idempotency_key) -> tuple[int, ...]:
        with self._transaction(write=False):
            self._manifest(key)
            self._head(key, branch_id)
            row = self._turn(key, branch_id, idempotency_key)
            if row is None:
                raise SessionNotFound("Unknown turn")
            return self._read_chain(
                key.tenant_id, row["input_chain_ref"], row["input_len"]
            )

    def begin_turn(
        self, lease, request, *, expected_head_version, attempt_id
    ) -> TurnAdmission:
        _identifier(attempt_id)
        self._validate_version(expected_head_version)
        key, branch_id = lease.key, lease.branch_id
        fingerprint = self._request_hash(request, expected_head_version)
        with self._transaction():
            self._manifest(key)
            head = self._head(key, branch_id)
            row = self._turn(key, branch_id, request.idempotency_key)
            if row is not None:
                if row["request_hash"] != fingerprint:
                    raise IdempotencyConflict(
                        "Idempotency key was used with a different payload"
                    )
                if row["commit_id"] is not None:
                    return self._admission(key, row)
            self._validate_lease(lease, head=head)
            if head.head_version != expected_head_version:
                raise VersionConflict("Branch head changed before admission")
            if (
                row is not None
                and row["writer_epoch"] == lease.writer_epoch
                and row["attempt_id"] != attempt_id
            ):
                raise LeaseConflict(
                    "Replacing an active attempt requires a new writer epoch"
                )
            if row is None:
                if self._conn.execute(
                    "SELECT 1 FROM turns WHERE scope=? AND branch_id=? AND turn_id=?",
                    (self._scope(key), branch_id, request.turn_id),
                ).fetchone():
                    raise IdempotencyConflict(
                        "Turn ID already has a different idempotency key"
                    )
                parent = (
                    self._commit(key, head.head_commit_id)
                    if head.head_commit_id
                    else None
                )
                if (
                    parent is not None
                    and parent.request.model_identity != request.model_identity
                ):
                    raise VersionConflict(
                        "Append requires the parent's immutable model identity"
                    )
                chain, count = self._put_chunk(
                    key.tenant_id,
                    parent.token_chain_ref if parent else None,
                    parent.logical_committed_len if parent else 0,
                    request.input_ids,
                )
                if count == 0:
                    raise ValueError("An initial turn must contain input tokens")
                self._conn.execute(
                    "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (
                        self._scope(key),
                        branch_id,
                        request.idempotency_key,
                        request.turn_id,
                        fingerprint,
                        canonical_json(asdict(request)),
                        expected_head_version,
                        head.head_commit_id,
                        chain,
                        count,
                        lease.writer_epoch,
                        attempt_id,
                    ),
                )
                self._check_history_quota()
            else:
                # Only a new epoch may replace an attempt. A delayed duplicate
                # admission from the old writer cannot reclaim a newer attempt.
                self._conn.execute(
                    "UPDATE turns SET writer_epoch=?, attempt_id=? WHERE scope=? AND branch_id=? AND idempotency_key=?",
                    (
                        lease.writer_epoch,
                        attempt_id,
                        self._scope(key),
                        branch_id,
                        request.idempotency_key,
                    ),
                )
            self._manifest(key)
            self._validate_lease(lease)
            return self._admission(
                key, self._turn(key, branch_id, request.idempotency_key)
            )

    def commit_turn(self, lease, admission, result) -> CommitReceipt:
        if lease.key != admission.key or lease.branch_id != admission.branch_id:
            raise LeaseConflict("Admission and writer lease have different scopes")
        key, branch_id = admission.key, admission.branch_id
        with self._transaction():
            self._manifest(key)
            head = self._head(key, branch_id)
            row = self._turn(key, branch_id, admission.request.idempotency_key)
            if row is None or row["request_hash"] != self._request_hash(
                admission.request, admission.expected_head_version
            ):
                raise IdempotencyConflict("Unknown or modified admission")
            if row["commit_id"] is not None:
                # Never regenerate or overwrite a completed response on retry.
                return self._commit(key, row["commit_id"]).receipt
            self._validate_lease(lease, head=head)
            if head.head_version != admission.expected_head_version:
                raise VersionConflict("Branch head changed before commit")
            if (
                self._admission(key, row) != admission
                or admission.writer_epoch != lease.writer_epoch
            ):
                raise LeaseConflict("Admission attempt was superseded")
            chain, total = self._put_chunk(
                key.tenant_id,
                admission.input_chain_ref,
                admission.input_len,
                result.output_ids,
            )
            commit_id, now = uuid.uuid4().hex, self._now()
            version, seq = head.head_version + 1, head.event_seq + 1
            commit = BranchCommit(
                key,
                branch_id,
                commit_id,
                admission.parent_commit_id,
                admission.request,
                result,
                admission.input_chain_ref,
                chain,
                total,
                lease.writer_epoch,
                admission.attempt_id,
                version,
                seq,
                now,
            )
            self._conn.execute(
                "INSERT INTO commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    commit_id,
                    self._scope(key),
                    branch_id,
                    admission.parent_commit_id,
                    row["request_json"],
                    canonical_json(asdict(result)),
                    admission.input_chain_ref,
                    chain,
                    total,
                    lease.writer_epoch,
                    admission.attempt_id,
                    version,
                    seq,
                    now,
                    self._commit_hash(commit),
                ),
            )
            self._conn.execute(
                "INSERT INTO events VALUES (?, ?, 'turn', ?, ?, ?, 'turn_committed', ?, ?, ?)",
                (
                    self._scope(key),
                    branch_id,
                    admission.request.idempotency_key,
                    uuid.uuid4().hex,
                    seq,
                    canonical_json(
                        {"turn_id": admission.request.turn_id, "commit_id": commit_id}
                    ),
                    commit_id,
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE turns SET commit_id=? WHERE scope=? AND branch_id=? AND idempotency_key=?",
                (
                    commit_id,
                    self._scope(key),
                    branch_id,
                    admission.request.idempotency_key,
                ),
            )
            self._manifest(key)
            updated = self._conn.execute(
                """UPDATE branches SET head_commit_id=?, head_version=?, event_seq=?
                WHERE scope=? AND branch_id=? AND head_version=? AND writer_epoch=?
                AND lease_owner=? AND lease_deadline>?""",
                (
                    commit_id,
                    version,
                    seq,
                    self._scope(key),
                    branch_id,
                    head.head_version,
                    lease.writer_epoch,
                    lease.owner,
                    self._now(),
                ),
            )
            if updated.rowcount != 1:
                raise LeaseConflict("Writer expired before branch CAS")
            self._check_history_quota()
            return CommitReceipt(commit_id, admission.request.turn_id, version, seq)

    @staticmethod
    def _commit_hash(commit: BranchCommit) -> str:
        return hashlib.sha256(
            canonical_json(["session-commit-v1", asdict(commit)]).encode()
        ).hexdigest()

    def _commit(self, key, commit_id, *, required: bool = True) -> BranchCommit:
        row = self._conn.execute(
            "SELECT * FROM commits WHERE scope=? AND commit_id=?",
            (self._scope(key), commit_id),
        ).fetchone()
        if row is None:
            if required:
                raise HistoryCorrupted("Required branch commit is missing")
            raise SessionNotFound("Unknown branch commit")
        try:
            commit = BranchCommit(
                key,
                row["branch_id"],
                commit_id,
                row["parent_commit_id"],
                TurnRequest(**json.loads(row["request_json"])),
                TurnResult(**json.loads(row["result_json"])),
                row["input_chain_ref"],
                row["token_chain_ref"],
                row["logical_committed_len"],
                row["writer_epoch"],
                row["attempt_id"],
                row["head_version"],
                row["event_seq"],
                row["created_at"],
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise HistoryCorrupted("Invalid required commit facts") from exc
        if self._commit_hash(commit) != row["facts_hash"]:
            raise HistoryCorrupted("Required commit facts checksum mismatch")
        return commit

    def get_commit(self, key, commit_id) -> BranchCommit:
        with self._transaction(write=False):
            self._manifest(key)
            return self._commit(key, commit_id)

    def _read_chain(self, tenant_id, chain_ref, total_len) -> tuple[int, ...]:
        chunks, seen = [], set()
        remaining = total_len
        while chain_ref is not None:
            if chain_ref in seen:
                raise HistoryCorrupted("Required token chain contains a cycle")
            seen.add(chain_ref)
            tokens, parent_ref, length = self._chunk(tenant_id, chain_ref)
            if length != remaining:
                raise HistoryCorrupted("Required token chain length mismatch")
            chunks.append(tokens)
            remaining -= len(tokens)
            chain_ref = parent_ref
        if remaining != 0:
            raise HistoryCorrupted("Required token chain is truncated")
        return tuple(token for chunk in reversed(chunks) for token in chunk)

    def _branch_commit(
        self, head: BranchHead, commit_id: str, *, required: bool = True
    ) -> BranchCommit:
        commit = self._commit(head.key, commit_id, required=required)
        if commit.branch_id == head.branch_id or commit_id == head.fork_commit_id:
            return commit
        if (
            head.fork_commit_id is None
            or self._conn.execute(
                """WITH RECURSIVE ancestry(commit_id) AS (
                   SELECT ?
                   UNION
                   SELECT c.parent_commit_id FROM ancestry a JOIN commits c USING(commit_id)
                   WHERE c.scope=? AND c.parent_commit_id IS NOT NULL
               )
               SELECT 1 FROM ancestry WHERE commit_id=?""",
                (head.fork_commit_id, self._scope(head.key), commit_id),
            ).fetchone()
            is None
        ):
            raise VersionConflict("Commit does not belong to the branch history")
        return commit

    def read_history(self, key, branch_id, *, commit_id=None) -> tuple[int, ...]:
        with self._transaction(write=False):
            self._manifest(key)
            head = self._head(key, branch_id)
            selected = commit_id if commit_id is not None else head.head_commit_id
            if selected is None:
                return ()
            commit = self._branch_commit(head, selected)
            return self._read_chain(
                key.tenant_id, commit.token_chain_ref, commit.logical_committed_len
            )

    @staticmethod
    def _event(key, row) -> SessionEvent:
        return SessionEvent(
            key,
            row["branch_id"],
            row["event_id"],
            row["event_seq"],
            row["kind"],
            row["payload_json"],
            row["commit_id"],
            row["created_at"],
        )

    def append_event(
        self, key, branch_id, *, idempotency_key, kind, payload_json
    ) -> SessionEvent:
        _identifier(idempotency_key)
        _identifier(kind)
        if kind == "turn_committed":
            raise ValueError("Only commit_turn may publish a turn_committed event")
        payload_json = _json_object(payload_json)
        with self._transaction():
            self._manifest(key)
            head = self._head(key, branch_id)
            row = self._conn.execute(
                "SELECT * FROM events WHERE scope=? AND branch_id=? AND source='harness' AND idempotency_key=?",
                (self._scope(key), branch_id, idempotency_key),
            ).fetchone()
            if row is not None:
                if row["kind"] != kind or row["payload_json"] != payload_json:
                    raise IdempotencyConflict("Event key was used with different facts")
                return self._event(key, row)
            event_id, seq = uuid.uuid4().hex, head.event_seq + 1
            self._conn.execute(
                "INSERT INTO events VALUES (?, ?, 'harness', ?, ?, ?, ?, ?, NULL, ?)",
                (
                    self._scope(key),
                    branch_id,
                    idempotency_key,
                    event_id,
                    seq,
                    kind,
                    payload_json,
                    self._now(),
                ),
            )
            self._conn.execute(
                "UPDATE branches SET event_seq=? WHERE scope=? AND branch_id=?",
                (seq, self._scope(key), branch_id),
            )
            self._check_history_quota()
            row = self._conn.execute(
                "SELECT * FROM events WHERE event_id=?", (event_id,)
            ).fetchone()
            return self._event(key, row)

    def read_events(
        self, key, branch_id, *, after_seq=0, limit=1000, through_commit_id=None
    ) -> tuple[SessionEvent, ...]:
        if (
            type(after_seq) is not int
            or after_seq < 0
            or type(limit) is not int
            or not 1 <= limit <= 10000
        ):
            raise ValueError("Invalid event cursor or page size")
        with self._transaction(write=False):
            self._manifest(key)
            head = self._head(key, branch_id)
            last_seq = head.event_seq
            if through_commit_id is not None:
                commit = self._branch_commit(head, through_commit_id, required=False)
                branch_id, last_seq = commit.branch_id, commit.event_seq
            return tuple(
                self._event(key, row)
                for row in self._conn.execute(
                    """SELECT * FROM events WHERE scope=? AND branch_id=?
                       AND event_seq>? AND event_seq<=? ORDER BY event_seq LIMIT ?""",
                    (self._scope(key), branch_id, after_seq, last_seq, limit),
                )
            )

    def close_branch(self, key, branch_id: str) -> None:
        with self._transaction():
            self._manifest(key)
            head = self._head(key, branch_id, active=False)
            if head.tombstoned_at is not None:
                return
            self._conn.execute(
                """UPDATE branches SET tombstoned_at=?, writer_epoch=writer_epoch+1,
                   lease_owner=NULL, lease_deadline=NULL WHERE scope=? AND branch_id=?""",
                (self._now(), self._scope(key), branch_id),
            )

    def close_session(self, key) -> None:
        with self._transaction():
            manifest = self._manifest(key, active=False)
            if manifest.tombstoned_at is not None:
                return
            self._tombstone_scope(self._scope(key), self._now())

    def _tombstone_scope(self, scope: str, now: float) -> None:
        self._conn.execute(
            "UPDATE sessions SET tombstoned_at=? WHERE scope=?", (now, scope)
        )
        self._conn.execute(
            """UPDATE branches SET writer_epoch=writer_epoch+1, tombstoned_at=?,
               lease_owner=NULL, lease_deadline=NULL WHERE scope=? AND tombstoned_at IS NULL""",
            (now, scope),
        )

    def collect_retention(self) -> None:
        """Fence expired sessions, then release claims past the grace period."""
        now = self._now()
        grace_cutoff = now - self.retention.grace_seconds
        # WAL writers can progress while we verify immutable page links in a
        # pass that may have no checkpoints to remove.
        with self._transaction(write=False):
            preview_has_candidates = bool(self._checkpoint_prune_plan(now))
        with self._transaction():
            for (scope,) in self._conn.execute(
                "SELECT scope FROM sessions WHERE tombstoned_at IS NULL AND expires_at<=?",
                (now,),
            ).fetchall():
                self._tombstone_scope(scope, now)
            scopes = self._conn.execute(
                "SELECT scope FROM sessions WHERE purged_at IS NULL AND tombstoned_at<=?",
                (grace_cutoff,),
            ).fetchall()
            for (scope,) in scopes:
                self._purge_scope(scope, now)
            branched_scopes = self._conn.execute(
                """SELECT DISTINCT s.scope FROM branches b JOIN sessions s USING(scope)
                   WHERE s.tombstoned_at IS NULL AND b.purged_at IS NULL AND b.tombstoned_at<=?""",
                (grace_cutoff,),
            ).fetchall()
            for (scope,) in branched_scopes:
                self._purge_branch_history(scope, grace_cutoff, now)
            if scopes or branched_scopes:
                self._collect_token_chunks()
            pruned = False
            if preview_has_candidates or scopes or branched_scopes:
                # Replan under the write lock. A fork may have pinned a
                # boundary after the preview, or a rank may have published.
                pruned = self._prune_checkpoints(now)
            if scopes or branched_scopes or pruned:
                checkpoint_prefix.collect_prefix_pages(self._conn)
            self._reclaim_branch_records()

    def _purge_scope(self, scope: str, now: float) -> None:
        self._conn.execute(
            """DELETE FROM boundary_checkpoints WHERE commit_id IN
               (SELECT commit_id FROM commits WHERE scope=?)""",
            (scope,),
        )
        self._conn.execute("DELETE FROM events WHERE scope=?", (scope,))
        self._conn.execute("DELETE FROM turns WHERE scope=?", (scope,))
        self._conn.execute(
            "UPDATE branches SET head_commit_id=NULL, purged_at=COALESCE(purged_at, ?) WHERE scope=?",
            (now, scope),
        )
        self._conn.execute("DELETE FROM commits WHERE scope=?", (scope,))
        self._conn.execute(
            "UPDATE sessions SET purged_at=? WHERE scope=?", (now, scope)
        )

    def _purge_branch_history(self, scope: str, cutoff: float, now: float) -> None:
        self._conn.execute(
            """UPDATE branches SET head_commit_id=NULL, purged_at=?
               WHERE scope=? AND purged_at IS NULL AND tombstoned_at<=?""",
            (now, scope, cutoff),
        )
        self._conn.execute(
            """CREATE TEMP TABLE IF NOT EXISTS retained_branch_commits (
                   commit_id TEXT PRIMARY KEY, branch_id TEXT NOT NULL, event_seq INTEGER NOT NULL
               )"""
        )
        self._conn.execute(
            """WITH RECURSIVE ancestry(commit_id) AS (
                   SELECT head_commit_id FROM branches WHERE scope=? AND head_commit_id IS NOT NULL
                   UNION
                   SELECT c.parent_commit_id FROM ancestry a JOIN commits c USING(commit_id)
                   WHERE c.scope=? AND c.parent_commit_id IS NOT NULL
               )
               INSERT INTO retained_branch_commits
               SELECT c.commit_id, c.branch_id, c.event_seq FROM ancestry a JOIN commits c USING(commit_id)""",
            (scope, scope),
        )
        self._conn.execute(
            """DELETE FROM turns WHERE scope=? AND branch_id IN (
                   SELECT branch_id FROM branches WHERE scope=? AND purged_at IS NOT NULL
               )""",
            (scope, scope),
        )
        self._conn.execute(
            """WITH event_limits AS (
                   SELECT branch_id, MAX(event_seq) AS last_seq FROM retained_branch_commits
                   GROUP BY branch_id
               )
               DELETE FROM events WHERE scope=? AND branch_id IN (
                   SELECT branch_id FROM branches WHERE scope=? AND purged_at IS NOT NULL
               ) AND event_seq>COALESCE(
                   (SELECT last_seq FROM event_limits WHERE event_limits.branch_id=events.branch_id), 0
               )""",
            (scope, scope),
        )
        self._conn.execute(
            """DELETE FROM boundary_checkpoints WHERE commit_id IN (
                   SELECT commit_id FROM commits WHERE scope=?
                   AND commit_id NOT IN (SELECT commit_id FROM retained_branch_commits)
               )""",
            (scope,),
        )
        self._conn.execute(
            """DELETE FROM commits WHERE scope=?
               AND commit_id NOT IN (SELECT commit_id FROM retained_branch_commits)""",
            (scope,),
        )
        self._conn.execute("DELETE FROM retained_branch_commits")

    def _collect_token_chunks(self) -> None:
        self._conn.execute(
            """WITH RECURSIVE reachable(tenant_id, chunk_ref) AS (
                   SELECT s.tenant_id, c.token_chain_ref FROM commits c JOIN sessions s USING(scope)
                       WHERE c.token_chain_ref IS NOT NULL
                   UNION
                   SELECT s.tenant_id, c.input_chain_ref FROM commits c JOIN sessions s USING(scope)
                       WHERE c.input_chain_ref IS NOT NULL
                   UNION
                   SELECT s.tenant_id, t.input_chain_ref FROM turns t JOIN sessions s USING(scope)
                       WHERE t.input_chain_ref IS NOT NULL
                   UNION
                   SELECT c.tenant_id, c.parent_ref FROM token_chunks c
                       JOIN reachable r USING (tenant_id, chunk_ref) WHERE c.parent_ref IS NOT NULL
               )
               DELETE FROM token_chunks WHERE (tenant_id, chunk_ref) NOT IN (SELECT * FROM reachable)"""
        )

    def _checkpoint_prune_plan(self, now: float) -> list[tuple[str, str]]:
        if (
            self._conn.execute("SELECT 1 FROM boundary_checkpoints LIMIT 1").fetchone()
            is None
        ):
            return []
        cutoff = now - self.retention.grace_seconds
        ttl = self.retention.checkpoint_ttl_seconds
        ancestry = defaultdict(list)
        for scope, target, source, version, hops in self._conn.execute(
            """WITH RECURSIVE lineage(scope, target, source, version, hops) AS (
                   SELECT b.scope, b.branch_id, b.branch_id, b.head_version, 0
                   FROM branches b JOIN sessions s USING(scope)
                   WHERE s.tombstoned_at IS NULL AND b.purged_at IS NULL AND b.head_commit_id IS NOT NULL
                   UNION ALL
                   SELECT l.scope, l.target, c.branch_id, c.head_version, l.hops+1
                   FROM lineage l JOIN branches b ON b.scope=l.scope AND b.branch_id=l.source
                   JOIN commits c ON c.scope=b.scope AND c.commit_id=b.fork_commit_id
               )
               SELECT * FROM lineage"""
        ):
            ancestry[scope, source].append((target, version, hops))
        fork_boundaries = {
            (commit_id, boundary)
            for commit_id, boundary in self._conn.execute(
                """SELECT b.fork_commit_id, b.fork_checkpoint_boundary
                   FROM branches b JOIN sessions s USING(scope)
                   WHERE s.tombstoned_at IS NULL AND b.purged_at IS NULL
                   AND b.fork_checkpoint_boundary IS NOT NULL"""
            )
        }
        rows_by_branch = defaultdict(list)
        rows_by_fork = defaultdict(list)
        prefix_depths: dict[tuple[str, bytes], int] = {}
        expired = []
        candidates = []
        recent_rank_sets = set()
        held_rank_sets = set()
        visible_ranks = defaultdict(set)
        for row in self._conn.execute(
            """SELECT b.commit_id, b.checkpoint_id, b.descriptor_json, b.descriptor_hash,
                      b.published_at, b.rank_publication_until, c.scope, c.branch_id,
                      c.head_version, s.tenant_id, b.prefix_ref
               FROM boundary_checkpoints b JOIN commits c USING(commit_id)
               JOIN sessions s USING(scope) WHERE s.tombstoned_at IS NULL
               ORDER BY b.published_at, b.checkpoint_id"""
        ):
            (
                commit_id,
                checkpoint_id,
                payload,
                digest,
                published_at,
                rank_publication_until,
                scope,
                branch,
                version,
                tenant,
                root,
            ) = row
            identity = (commit_id, checkpoint_id)
            checkpoint = self._checkpoint_retention_entry(
                tenant, payload, digest, root, prefix_depths
            )
            if (
                checkpoint is not None
                and (checkpoint.commit_id, checkpoint.checkpoint_id) != identity
            ):
                checkpoint = None
            if checkpoint is not None:
                fork = (commit_id, checkpoint.checkpoint_boundary)
                if fork in fork_boundaries:
                    rows_by_fork[fork].append((0, checkpoint))
            if ttl is not None and published_at <= now - ttl:
                expired.append(identity)
                continue
            rank_set = None
            if checkpoint is not None:
                if (
                    checkpoint.resume_mode is ResumeMode.BOUNDARY_RESTORE
                    and checkpoint.tp_size is not None
                ):
                    rank_set = (
                        commit_id,
                        checkpoint.prefix_domain,
                        checkpoint.tp_size,
                        checkpoint.checkpoint_boundary,
                        checkpoint.state_start,
                    )
                    if published_at > cutoff:
                        recent_rank_sets.add(rank_set)
                    if (
                        rank_publication_until is not None
                        and rank_publication_until > now
                    ):
                        held_rank_sets.add(rank_set)
                    visible_ranks[rank_set].add(checkpoint.tp_rank)
                for target, last_version, hops in ancestry[scope, branch]:
                    if version <= last_version:
                        # Local turns follow inherited turns even when the
                        # inherited branch had a higher local version number.
                        rows_by_branch[scope, target].append(
                            ((-hops, version), checkpoint)
                        )
            if published_at <= cutoff:
                candidates.append((identity, rank_set))
        pinned = {
            (checkpoint.commit_id, checkpoint.checkpoint_id)
            for rows in rows_by_fork.values()
            for group in complete_checkpoint_groups(rows).values()
            for checkpoint in group
        }
        kept = pinned.copy()
        for rows in rows_by_branch.values():
            kept.update(latest_complete_checkpoint(rows))
        prune = [identity for identity in expired if identity not in pinned]
        # A native rank publishes only after its artifacts are available. Keep
        # its peers while other ranks can still be inside the publish window.
        pending_rank_sets = {
            rank_set
            for rank_set in held_rank_sets
            if len(visible_ranks[rank_set]) < rank_set[2]
        }
        prune.extend(
            identity
            for identity, rank_set in candidates
            if identity not in kept
            and rank_set not in recent_rank_sets
            and rank_set not in pending_rank_sets
        )
        return prune

    def _prune_checkpoints(self, now: float) -> bool:
        return bool(
            self._conn.executemany(
                "DELETE FROM boundary_checkpoints WHERE commit_id=? AND checkpoint_id=?",
                self._checkpoint_prune_plan(now),
            ).rowcount
        )

    def _record_checkpoint_objects(
        self, checkpoint: BoundaryCheckpoint, objects
    ) -> None:
        for (kind, key), size in objects.items():
            self._conn.execute(
                "INSERT OR IGNORE INTO checkpoint_objects VALUES (?, ?, ?)",
                (kind, key, size),
            )
            self._conn.execute(
                "INSERT INTO checkpoint_object_refs VALUES (?, ?, ?, ?)",
                (checkpoint.commit_id, checkpoint.checkpoint_id, kind, key),
            )

    def retention_usage(self) -> dict[str, int]:
        with self._transaction(write=False):
            usage = {
                "required_history_bytes": self._required_history_bytes(),
                "prefix_bytes": 0,
                "boundary_state_bytes": 0,
                "draft_bytes": 0,
                "checkpoint_count": self._conn.execute(
                    "SELECT count(*) FROM boundary_checkpoints"
                ).fetchone()[0],
            }
            for kind, size in self._conn.execute(
                "SELECT kind, sum(size_bytes) FROM checkpoint_objects GROUP BY kind"
            ):
                usage[f"{kind}_bytes"] = size
            return usage

    def boundary_state_roots(self) -> set[str]:
        with self._transaction(write=False):
            return {
                row[0]
                for row in self._conn.execute(
                    "SELECT object_key FROM checkpoint_objects WHERE kind='boundary_state'"
                )
            }

    def _check_checkpoint_quota(self, checkpoint: BoundaryCheckpoint, suffix) -> None:
        limits = self.retention
        count = limits.checkpoint_max_count
        if (
            count is not None
            and self._conn.execute(
                "SELECT count(*) FROM boundary_checkpoints"
            ).fetchone()[0]
            >= count
        ):
            raise CheckpointQuotaExceeded("Checkpoint manifest count quota exceeded")
        capacity = limits.checkpoint_max_bytes
        if capacity is None:
            return
        total = self._conn.execute(
            "SELECT COALESCE(sum(size_bytes), 0) FROM checkpoint_objects"
        ).fetchone()[0]
        objects = boundary_state_objects(checkpoint)
        for node in suffix:
            objects.update(prefix_page_objects(node.page))
        for (kind, key), size in objects.items():
            row = self._conn.execute(
                "SELECT size_bytes FROM checkpoint_objects WHERE kind=? AND object_key=?",
                (kind, key),
            ).fetchone()
            if row is None:
                total += size
            elif row[0] != size:
                raise IdempotencyConflict(
                    "Checkpoint object identity has conflicting sizes"
                )
        if total > capacity:
            raise CheckpointQuotaExceeded("Checkpoint object bytes quota exceeded")

    def check_checkpoint_quota(self, key, checkpoint: BoundaryCheckpoint) -> int | None:
        """Preview the budget before writing optional private-state bytes."""
        with self._transaction(write=False):
            self._manifest(key)
            commit = self._commit(key, checkpoint.commit_id)
            self._head(key, commit.branch_id)
            if (
                self._conn.execute(
                    "SELECT 1 FROM boundary_checkpoints WHERE commit_id=? AND checkpoint_id=?",
                    (checkpoint.commit_id, checkpoint.checkpoint_id),
                ).fetchone()
                is None
            ):
                _, suffix = checkpoint_prefix.plan_prefix(
                    self._conn, key.tenant_id, checkpoint.prefix_pages
                )
                self._check_checkpoint_quota(checkpoint, suffix)
            return self.retention.checkpoint_max_bytes

    def publish_checkpoint(
        self,
        key: SessionKey,
        checkpoint: BoundaryCheckpoint,
        *,
        attempt_id: str,
        hold_rank_publication: bool = False,
    ) -> None:
        """Associate optional objects with the immutable producing turn."""
        with self._transaction():
            self._manifest(key)
            commit = self._commit(key, checkpoint.commit_id)
            self._head(key, commit.branch_id)
            if commit.attempt_id != attempt_id:
                raise LeaseConflict("Checkpoint belongs to a different turn attempt")
            if commit.logical_committed_len != checkpoint.logical_committed_len:
                raise VersionConflict(
                    "Checkpoint length does not name the committed turn"
                )
            history = self._read_chain(
                key.tenant_id, commit.token_chain_ref, commit.logical_committed_len
            )
            expected = prefix_identity(
                tenant_id=key.tenant_id,
                model_identity=commit.request.model_identity,
                tokens=history,
                checkpoint_boundary=checkpoint.checkpoint_boundary,
            )
            if expected != checkpoint.prefix_identity:
                raise VersionConflict(
                    "Checkpoint prefix does not match committed tokens"
                )
            root, suffix = checkpoint_prefix.plan_prefix(
                self._conn, key.tenant_id, checkpoint.prefix_pages
            )
            payload, digest = self._checkpoint_payload(checkpoint, root)
            self._manifest(key)
            stored = self._conn.execute(
                "SELECT descriptor_hash FROM boundary_checkpoints WHERE commit_id=? AND checkpoint_id=?",
                (commit.commit_id, checkpoint.checkpoint_id),
            ).fetchone()
            if stored is not None:
                if stored[0] == digest:
                    return
                raise IdempotencyConflict(
                    "Checkpoint ID already names another descriptor"
                )
            self._check_checkpoint_quota(checkpoint, suffix)
            checkpoint_prefix.store_suffix(self._conn, suffix)
            now = self._now()
            rank_publication_until = None
            if (
                hold_rank_publication
                and checkpoint.resume_mode is ResumeMode.BOUNDARY_RESTORE
                and checkpoint.tp_size is not None
                and checkpoint.tp_size > 1
            ):
                rank_publication_until = now + CHECKPOINT_PUBLISH_TIMEOUT_SECONDS
            self._conn.execute(
                """INSERT INTO boundary_checkpoints
                   (commit_id, checkpoint_id, descriptor_json, descriptor_hash, published_at,
                    prefix_ref, rank_publication_until)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    commit.commit_id,
                    checkpoint.checkpoint_id,
                    payload,
                    digest,
                    now,
                    root,
                    rank_publication_until,
                ),
            )
            self._record_checkpoint_objects(
                checkpoint, boundary_state_objects(checkpoint)
            )

    @staticmethod
    def _checkpoint_payload(
        checkpoint: BoundaryCheckpoint, root: bytes
    ) -> tuple[str, str]:
        manifest = {
            field.name: getattr(checkpoint, field.name)
            for field in fields(checkpoint)
            if field.name not in ("prefix_pages", "component_refs")
        }
        manifest["component_refs"] = [asdict(ref) for ref in checkpoint.component_refs]
        manifest["prefix_ref"] = root.hex()
        manifest["prefix_domain"] = checkpoint.prefix_domain
        payload = canonical_json(manifest)
        return payload, hashlib.sha256(payload.encode()).hexdigest()

    @staticmethod
    def _decode_checkpoint(payload, digest) -> BoundaryCheckpoint | None:
        if (
            not isinstance(payload, str)
            or hashlib.sha256(payload.encode()).hexdigest() != digest
        ):
            return None
        try:
            return BoundaryCheckpoint.from_dict(json.loads(payload))
        except (ValueError, TypeError, KeyError):
            return None

    @staticmethod
    def _read_checkpoint_header(
        payload: str, digest: str, root: bytes | None
    ) -> tuple[dict, int] | None:
        if (
            not isinstance(root, bytes)
            or not isinstance(payload, str)
            or hashlib.sha256(payload.encode()).hexdigest() != digest
        ):
            return None
        try:
            manifest = json.loads(payload)
            if manifest.pop("prefix_ref") != root.hex():
                return None
            boundary, page_size = manifest["checkpoint_boundary"], manifest["page_size"]
            if (
                type(boundary) is not int
                or type(page_size) is not int
                or type(manifest["logical_committed_len"]) is not int
                or not 0 < page_size <= boundary
                or boundary > manifest["logical_committed_len"]
                or boundary % page_size
            ):
                return None
            domain = tuple(manifest["prefix_domain"])
            if len(domain) != 4 or any(not isinstance(item, str) for item in domain):
                return None
            manifest["prefix_domain"] = domain
            return manifest, boundary // page_size
        except (ValueError, TypeError, KeyError, AttributeError):
            return None

    def _checkpoint_retention_entry(
        self, tenant_id, payload, digest, root, depth_cache
    ) -> CheckpointRetentionEntry | None:
        header = self._read_checkpoint_header(payload, digest, root)
        if header is None:
            return None
        manifest, page_count = header
        try:
            if not checkpoint_prefix.verify_prefix_depth(
                self._conn, tenant_id, root, page_count, depth_cache
            ):
                return None
            manifest["resume_mode"] = ResumeMode(manifest["resume_mode"])
            return CheckpointRetentionEntry(
                **{
                    field.name: manifest[field.name]
                    for field in fields(CheckpointRetentionEntry)
                }
            )
        except (ValueError, TypeError, KeyError):
            return None

    def _read_checkpoint(
        self, tenant_id: str, payload: str, digest: str, root: bytes | None, prefixes
    ) -> BoundaryCheckpoint | None:
        header = self._read_checkpoint_header(payload, digest, root)
        if header is None:
            return None
        manifest, page_count = header
        domain = manifest.pop("prefix_domain")
        try:
            identity = (root, page_count)
            if identity not in prefixes:
                prefixes[identity] = checkpoint_prefix.load_prefix(
                    self._conn, tenant_id, root, page_count
                )
            pages = prefixes[identity]
            if pages is None:
                return None
            checkpoint = BoundaryCheckpoint.from_dict(manifest, prefix_pages=pages)
            return checkpoint if checkpoint.prefix_domain == domain else None
        except (ValueError, TypeError, KeyError, AttributeError):
            # Cached metadata is rebuildable. A bad descriptor is a cache miss.
            return None

    def _checkpoint_records(
        self, tenant_id: str, commit_id: str
    ) -> tuple[BoundaryCheckpoint, ...]:
        records = self._conn.execute(
            """SELECT checkpoint_id, descriptor_json, descriptor_hash, prefix_ref FROM boundary_checkpoints
               WHERE commit_id=? ORDER BY checkpoint_id""",
            (commit_id,),
        )
        # Rank-local state manifests can name the same immutable page chain.
        # Share decoded pages only within this ledger read snapshot.
        prefixes = {}
        return tuple(
            checkpoint
            for checkpoint_id, payload, digest, root in records
            if (
                checkpoint := self._read_checkpoint(
                    tenant_id, payload, digest, root, prefixes
                )
            )
            is not None
            and (checkpoint.commit_id, checkpoint.checkpoint_id)
            == (commit_id, checkpoint_id)
        )

    def _has_complete_checkpoint(
        self, tenant_id: str, commit_id: str, boundary: int
    ) -> bool:
        return bool(
            complete_checkpoint_groups(
                (0, item)
                for item in self._checkpoint_records(tenant_id, commit_id)
                if item.checkpoint_boundary == boundary
            )
        )

    def read_checkpoints(
        self, key, commit_id, *, complete_only: bool = False
    ) -> tuple[BoundaryCheckpoint, ...]:
        with self._transaction(write=False):
            self._manifest(key)
            self._commit(key, commit_id)
            checkpoints = self._checkpoint_records(key.tenant_id, commit_id)
            return (
                self._complete_checkpoints(checkpoints)
                if complete_only
                else checkpoints
            )

    @staticmethod
    def _complete_checkpoints(
        checkpoints: tuple[BoundaryCheckpoint, ...],
    ) -> tuple[BoundaryCheckpoint, ...]:
        complete_ids = {
            item.checkpoint_id
            for group in complete_checkpoint_groups(
                ((0, item) for item in checkpoints)
            ).values()
            for item in group
        }
        return tuple(
            item
            for item in checkpoints
            if item.tp_size is None or item.checkpoint_id in complete_ids
        )

    def lookup_restore_checkpoint(
        self,
        attempt: CheckpointAttempt,
        fingerprint: str,
        max_prefix: int,
        *,
        before_commit_id: str | None = None,
    ) -> tuple[RestoreCheckpointSource | None, str | None]:
        """Read a restore source and its history in the writer's ledger snapshot.

        A continuation names the last inspected commit. Bound each scan so a
        long chain of misses yields the ledger process to other requests.
        """
        key = attempt.key
        with self._transaction(write=False):
            head, _, deadline = self._validate_restore_attempt(attempt)
            commit_id = (
                head.head_commit_id
                if before_commit_id is None
                else self._branch_commit(head, before_commit_id).parent_commit_id
            )
            for _ in range(self._RESTORE_SCAN_COMMITS):
                if commit_id is None:
                    return None, None
                commit = self._commit(key, commit_id)
                if commit.request.model_identity != attempt.model_identity:
                    return None, None
                checkpoints = self._complete_checkpoints(
                    self._checkpoint_records(key.tenant_id, commit_id)
                )
                candidates = tuple(
                    item
                    for item in checkpoints
                    if item.resume_mode is ResumeMode.BOUNDARY_RESTORE
                    and item.compatibility_fingerprint == fingerprint
                    and item.checkpoint_boundary <= max_prefix
                )
                cursor = commit_id if commit.parent_commit_id is not None else None
                if candidates:
                    tokens = self._read_chain(
                        key.tenant_id,
                        commit.token_chain_ref,
                        commit.logical_committed_len,
                    )
                    return RestoreCheckpointSource(
                        commit, tokens, candidates, deadline
                    ), cursor
                commit_id = commit.parent_commit_id
            return None, cursor

    def close(self):
        if not self._closed:
            self._check_owner()
            self._conn.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
