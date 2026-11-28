"""Durable facts survive crashes without duplicate turns or stale writers.

These tests exercise real SQLite transactions. They establish the ledger's CPU
contract, not serving integration, model correctness or power-loss safety.
"""

import hashlib
import json
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from sglang.srt.mem_cache.persistent_artifact import Dsv41PageBundleRef, Dsv41PageObject
from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts, prefix_identity
from sglang.srt.session.durable_types import (
    BoundaryCheckpoint,
    CheckpointAttempt,
    CheckpointQuotaExceeded,
    HistoryCorrupted,
    IdempotencyConflict,
    LeaseConflict,
    RequiredHistoryQuotaExceeded,
    ResumeMode,
    SessionClosed,
    SessionKey,
    SessionNotFound,
    TurnRequest,
    TurnResult,
    UnsupportedSchema,
    VersionConflict,
)
from sglang.srt.session.retention_gc import (
    CHECKPOINT_PUBLISH_TIMEOUT_SECONDS,
    RetentionPolicy,
)
from sglang.srt.session.sqlite_store import SQLiteSessionStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


# SIGKILL at a real SQL publication boundary or after the durable transaction.
# No finally blocks, object destructors or graceful SQLite close can run.
CRASH_WRITER = r"""
import os
import signal
import sys
from sglang.srt.session.sqlite_store import SQLiteSessionStore
from sglang.srt.session.durable_types import SessionKey, TurnRequest, TurnResult

path, tenant, session, incarnation, mode = sys.argv[1:]
store = SQLiteSessionStore(path, clock=lambda: 1000.0)
key = SessionKey(tenant, session, incarnation)
version = store.get_head(key, 'main').head_version
lease = store.acquire_writer(key, 'main', 'child', expected_head_version=version, lease_seconds=60)
request = TurnRequest(f't{version+1}', f'k{version+1}', (10, 20) if version == 0 else (40,),
                      'weights@sha256:abc', 'template@1')
admission = store.begin_turn(lease, request, expected_head_version=version, attempt_id='child-attempt')
if mode == 'before_publication':
    def crash(statement):
        if statement.lstrip().startswith('UPDATE branches SET head_commit_id'):
            os.kill(os.getpid(), signal.SIGKILL)
    store._conn.set_trace_callback(crash)
store.commit_turn(lease, admission, TurnResult((30,), 'saved response', 'stop'))
os.kill(os.getpid(), signal.SIGKILL)
"""


class TestSQLiteSessionStore(CustomTestCase):
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "sessions.db"
        self.now = 1000.0
        self.store = self.open_store()
        self.key = self.store.create_session("tenant", "session").key

    def open_store(self):
        store = SQLiteSessionStore(self.path, clock=lambda: self.now)
        self.addCleanup(store.close)
        return store

    def restart(self):
        self.store.close()
        self.store = self.open_store()

    def lease(self, *, key=None, branch="main", version=0, owner="worker", seconds=60):
        return self.store.acquire_writer(
            key or self.key,
            branch,
            owner,
            expected_head_version=version,
            lease_seconds=seconds,
        )

    def request(self, turn=1, tokens=(10, 20)):
        return TurnRequest(
            f"t{turn}", f"k{turn}", tokens, "weights@sha256:abc", "template@1"
        )

    def admit(self, lease, *, request=None, version=0, attempt="attempt"):
        return self.store.begin_turn(
            lease,
            request or self.request(),
            expected_head_version=version,
            attempt_id=attempt,
        )

    @staticmethod
    def result(tokens=(30,)):
        return TurnResult(tokens, "saved response", "stop", '{"completion_tokens":1}')

    def sql(self, statement, parameters=()):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            return connection.execute(statement, parameters).fetchall()

    def checkpoint(self, commit, rank, *, pages=None, tp_size=2):
        if pages is None:
            pages = (
                Dsv41PageBundleRef(
                    "file",
                    "compatible",
                    "prefix_namespace",
                    "plan",
                    "page",
                    "generation",
                    (Dsv41PageObject("c2", "page-object", 64, "f" * 64),),
                ),
            )
        boundary = 2 * len(pages)
        prefix = prefix_identity(
            tenant_id=commit.key.tenant_id,
            model_identity=commit.request.model_identity,
            tokens=self.store.read_history(
                commit.key, commit.branch_id, commit_id=commit.commit_id
            ),
            checkpoint_boundary=boundary,
        )
        fingerprint = str(rank) * 64
        ref = FileBoundaryArtifacts(self.path.parent).reference(
            prefix, fingerprint, "swa:0", b"snapshot"
        )
        return BoundaryCheckpoint(
            f"{commit.commit_id}-{rank}",
            commit.commit_id,
            prefix,
            boundary,
            commit.logical_committed_len,
            boundary,
            fingerprint,
            ("swa:0",),
            (ref,),
            ResumeMode.BOUNDARY_RESTORE,
            2,
            pages,
            0,
            rank,
            tp_size,
        )

    def test_committed_history_and_tool_facts_survive_restart(self):
        """Tool facts and model history are retained without re-executing either."""
        request = replace(
            self.request(),
            sampling_params_json='{"seed":42,"temperature":0}',
            prompt_metadata_json='{"positions":[0,1],"template":"rev1"}',
            interaction_json='{"messages":[{"role":"user","content":"hello"}]}',
        )
        event = self.store.append_event(
            self.key,
            "main",
            idempotency_key="tool-1-result",
            kind="tool_complete",
            payload_json='{"tool_call_id":"tool-1","job_id":"job1","result":"done"}',
        )
        lease = self.lease()
        first = self.store.commit_turn(
            lease, self.admit(lease, request=request), self.result()
        )
        second_admission = self.admit(
            lease, request=self.request(2, (40,)), version=1, attempt="attempt2"
        )
        second = self.store.commit_turn(lease, second_admission, self.result((50,)))
        self.restart()
        self.assertEqual(
            self.store.read_history(self.key, "main"), (10, 20, 30, 40, 50)
        )
        self.assertEqual(
            self.store.read_history(self.key, "main", commit_id=first.commit_id),
            (10, 20, 30),
        )
        self.assertEqual(
            self.store.get_commit(self.key, first.commit_id).request, request
        )
        self.assertEqual(
            self.store.get_commit(self.key, second.commit_id).result, self.result((50,))
        )
        events = self.store.read_events(self.key, "main")
        self.assertEqual(events[0], event)
        self.assertEqual([item.event_seq for item in events], [1, 2, 3])
        self.assertEqual(
            self.store.read_events(self.key, "main", after_seq=1, limit=1), (events[1],)
        )
        head = self.store.get_head(self.key, "main")
        self.assertEqual((head.head_version, head.event_seq), (2, 3))

    def test_admitted_input_is_durable_without_publishing_output(self):
        lease = self.lease()
        first = self.store.commit_turn(lease, self.admit(lease), self.result())
        pending = self.admit(lease, request=self.request(2, (40,)), version=1)
        self.restart()
        self.assertEqual(self.store.get_turn(self.key, "main", "k2"), pending)
        self.assertEqual(
            self.store.read_turn_input(self.key, "main", "k2"), (10, 20, 30, 40)
        )
        self.assertEqual(
            self.store.get_head(self.key, "main").head_commit_id, first.commit_id
        )
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))

    def test_lost_ack_retry_returns_original_receipt_even_after_head_advances(self):
        lease = self.lease()
        admission = self.admit(lease)
        receipt = self.store.commit_turn(lease, admission, self.result())
        next_admission = self.admit(lease, request=self.request(2, (40,)), version=1)
        self.store.commit_turn(lease, next_admission, self.result((50,)))
        self.now += (
            100  # Retrying a committed operation does not require its old live lease.
        )
        self.restart()
        retried = self.admit(lease, attempt="retry")
        self.assertEqual(retried.receipt, receipt)
        self.assertEqual(
            self.store.commit_turn(lease, admission, self.result((999,))), receipt
        )
        self.assertEqual(
            self.store.read_history(self.key, "main"), (10, 20, 30, 40, 50)
        )
        self.assertEqual(len(self.store.read_events(self.key, "main")), 2)

    def test_idempotency_key_binds_all_input_facts_and_parent_version(self):
        lease = self.lease()
        original = self.request()
        self.store.commit_turn(
            lease, self.admit(lease, request=original), self.result()
        )
        changes = (
            {"input_ids": (99,)},
            {"turn_id": "another"},
            {"input_revision": "rev2"},
            {"model_identity": "weights@different"},
            {"sampling_params_json": '{"seed":1}'},
            {"prompt_metadata_json": '{"position_base":5}'},
            {"interaction_json": '{"tool":"x"}'},
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(IdempotencyConflict):
                self.admit(lease, request=replace(original, **change))
        with self.assertRaises(IdempotencyConflict):
            self.admit(lease, request=original, version=1)
        with self.assertRaises(IdempotencyConflict):
            self.admit(
                lease, request=replace(original, idempotency_key="different"), version=1
            )

    def test_head_cas_rejects_a_second_turn_from_the_same_parent(self):
        lease = self.lease()
        first = self.admit(lease)
        second = self.admit(lease, request=self.request(2, (40,)))
        self.store.commit_turn(lease, first, self.result())
        with self.assertRaises(VersionConflict):
            self.store.commit_turn(lease, second, self.result((99,)))
        with self.assertRaises(VersionConflict):
            self.lease(version=0, owner="new")
        with self.assertRaises(VersionConflict):
            self.admit(
                lease,
                request=replace(self.request(3), model_identity="other-model"),
                version=1,
            )
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))

    def test_writer_epoch_survives_restart_and_fences_expired_attempt(self):
        old = self.lease()
        old_admission = self.admit(old)
        self.now += 61
        self.restart()
        current = self.lease(owner="replacement")
        self.assertGreater(current.writer_epoch, old.writer_epoch)
        retry = self.admit(current, attempt="replacement-attempt")
        self.assertEqual(retry.input_chain_ref, old_admission.input_chain_ref)
        with self.assertRaises(LeaseConflict):
            self.store.commit_turn(old, old_admission, self.result((99,)))
        self.store.commit_turn(current, retry, self.result())
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))

    def test_attempt_fencing_and_explicit_release_do_not_reuse_epochs(self):
        old = self.lease()
        first_attempt = self.admit(old)
        with self.assertRaises(LeaseConflict):
            self.admit(old, attempt="new-attempt")
        self.store.release_writer(old)
        with self.assertRaises(LeaseConflict):
            self.store.commit_turn(old, first_attempt, self.result())
        self.restart()
        current = self.lease(owner="replacement")
        self.assertGreater(current.writer_epoch, old.writer_epoch)
        retried = self.admit(current, attempt="third-attempt")
        with self.assertRaises(LeaseConflict):
            self.admit(old)
        self.assertEqual(self.store.get_turn(self.key, "main", "k1"), retried)
        self.store.commit_turn(current, retried, self.result())

    def test_renewal_uses_the_persisted_deadline(self):
        lease = self.lease()
        admission = self.admit(lease)
        self.now += 50
        self.store.renew_writer(lease, lease_seconds=120)
        self.now += 30
        self.store.commit_turn(lease, admission, self.result())
        self.now += 121
        with self.assertRaises(LeaseConflict):
            self.store.renew_writer(lease, lease_seconds=60)

    def test_prefill_input_rejects_a_writer_that_expires_during_the_read(self):
        """A verified token chain must not outlive its admission in Prefill."""
        for session_first in (False, True):
            with self.subTest(session_first=session_first):
                key = self.store.create_session(
                    "tenant",
                    f"prefill-expiry-{session_first}",
                    expires_at=self.now + 30 if session_first else None,
                ).key
                lease = self.lease(key=key)
                admission = self.admit(lease)
                attempt = CheckpointAttempt.from_admission(admission)

                def expire(statement):
                    if "FROM token_chunks" in statement:
                        self.now += 61

                self.store._conn.set_trace_callback(expire)
                try:
                    error = SessionClosed if session_first else LeaseConflict
                    with self.assertRaises(error):
                        self.store.read_prefill_input(attempt)
                finally:
                    self.store._conn.set_trace_callback(None)

    def test_lease_expiry_during_publication_rolls_back_all_output(self):
        lease = self.lease()
        admission = self.admit(lease)

        def expire(statement):
            if statement.startswith("INSERT INTO commits"):
                self.now += 61

        self.store._conn.set_trace_callback(expire)
        self.addCleanup(self.store._conn.set_trace_callback, None)
        with self.assertRaises(LeaseConflict):
            self.store.commit_turn(lease, admission, self.result())
        self.assertEqual(self.store.read_history(self.key, "main"), ())
        self.assertEqual(self.store.read_events(self.key, "main"), ())
        self.assertEqual(self.sql("SELECT COUNT(*) FROM commits"), [(0,)])
        self.assertEqual(self.sql("SELECT COUNT(*) FROM token_chunks"), [(1,)])

    def test_database_failure_before_cas_cannot_publish_half_a_turn(self):
        lease = self.lease()
        admission = self.admit(lease)
        self.sql("""CREATE TRIGGER reject_publish BEFORE UPDATE OF head_commit_id ON branches
                    BEGIN SELECT RAISE(ABORT, 'injected write failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.commit_turn(lease, admission, self.result())
        self.restart()
        self.assertIsNone(self.store.get_head(self.key, "main").head_commit_id)
        self.assertIsNone(self.store.get_turn(self.key, "main", "k1").receipt)
        self.assertEqual(self.store.read_events(self.key, "main"), ())
        self.assertEqual(self.sql("SELECT COUNT(*) FROM commits"), [(0,)])
        self.sql("DROP TRIGGER reject_publish")
        self.store.commit_turn(lease, admission, self.result())
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))

    def test_sigkill_before_publication_and_after_commit(self):
        for mode in ("before_publication", "after_commit"):
            with self.subTest(mode=mode):
                key = self.store.create_session("tenant", mode).key
                if mode == "before_publication":
                    first_lease = self.lease(key=key)
                    self.store.commit_turn(
                        first_lease, self.admit(first_lease), self.result()
                    )
                    self.store.release_writer(first_lease)
                child = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        CRASH_WRITER,
                        str(self.path),
                        key.tenant_id,
                        key.session_id,
                        key.incarnation_id,
                        mode,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(child.returncode, -signal.SIGKILL, child.stderr)
                self.restart()
                if mode == "before_publication":
                    turn = self.store.get_turn(key, "main", "k2")
                    self.assertIsNone(turn.receipt)
                    self.assertEqual(
                        self.store.read_turn_input(key, "main", "k2"), (10, 20, 30, 40)
                    )
                    self.assertEqual(self.store.read_history(key, "main"), (10, 20, 30))
                    self.assertEqual(len(self.store.read_events(key, "main")), 1)
                else:
                    turn = self.store.get_turn(key, "main", "k1")
                    self.assertIsNotNone(turn.receipt)
                    self.assertEqual(
                        self.store.read_turn_input(key, "main", "k1"), (10, 20)
                    )
                    self.assertEqual(self.store.read_history(key, "main"), (10, 20, 30))
                    self.assertEqual(len(self.store.read_events(key, "main")), 1)
                    self.assertEqual(
                        self.store.get_commit(
                            key, turn.receipt.commit_id
                        ).result.output_text,
                        "saved response",
                    )

    def test_tool_event_idempotency_is_separate_from_turn_keys(self):
        lease = self.lease()
        self.store.commit_turn(lease, self.admit(lease), self.result())
        event = self.store.append_event(
            self.key,
            "main",
            idempotency_key="k1",
            kind="tool_running",
            payload_json='{"job_id":"123","state":"unknown"}',
        )
        duplicate = self.store.append_event(
            self.key,
            "main",
            idempotency_key="k1",
            kind="tool_running",
            payload_json='{ "state": "unknown", "job_id": "123" }',
        )
        self.assertEqual(event, duplicate)
        with self.assertRaises(IdempotencyConflict):
            self.store.append_event(
                self.key,
                "main",
                idempotency_key="k1",
                kind="tool_complete",
                payload_json="{}",
            )
        with self.assertRaises(ValueError):
            self.store.append_event(
                self.key,
                "main",
                idempotency_key="fake",
                kind="turn_committed",
                payload_json="{}",
            )
        self.assertEqual(self.store.get_head(self.key, "main").head_version, 1)
        self.assertEqual(
            [event.event_seq for event in self.store.read_events(self.key, "main")],
            [1, 2],
        )

    def test_content_identity_includes_parent_and_tenant_and_survives_other_close(self):
        refs = []
        keys = [
            self.key,
            self.store.create_session("tenant", "shared").key,
            self.store.create_session("other-tenant", "session").key,
        ]
        for key in keys:
            lease = self.lease(key=key)
            receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
            refs.append(self.store.get_commit(key, receipt.commit_id).token_chain_ref)
        self.assertEqual(refs[0], refs[1])
        self.assertNotEqual(refs[0], refs[2])
        self.store.create_branch(self.key, "different-prefix")
        lease = self.lease(branch="different-prefix")
        receipt = self.store.commit_turn(
            lease, self.admit(lease, request=self.request(tokens=(99,))), self.result()
        )
        self.assertNotEqual(
            self.store.get_commit(self.key, receipt.commit_id).token_chain_ref, refs[0]
        )
        self.store.close_session(self.key)
        self.assertEqual(self.store.read_history(keys[1], "main"), (10, 20, 30))
        with self.assertRaises(HistoryCorrupted):
            self.store.get_commit(keys[2], receipt.commit_id)

    def test_close_and_recreation_fence_the_old_incarnation(self):
        lease = self.lease()
        admission = self.admit(lease)
        self.store.close_session(self.key)
        self.store.close_session(self.key)  # Tombstone publication is idempotent.
        self.restart()
        replacement = self.store.create_session("tenant", "session").key
        self.assertNotEqual(self.key.incarnation_id, replacement.incarnation_id)
        self.assertEqual(
            self.store.get_current_session("tenant", "session").key, replacement
        )
        self.assertIsNotNone(self.store.get_session(self.key).tombstoned_at)
        with self.assertRaises(SessionClosed):
            self.store.commit_turn(lease, admission, self.result())
        with self.assertRaises(SessionClosed):
            self.store.append_event(
                self.key,
                "main",
                idempotency_key="late",
                kind="tool_complete",
                payload_json="{}",
            )
        self.assertEqual(self.store.read_history(replacement, "main"), ())

    def test_expired_sessions_cannot_be_read_or_committed(self):
        key = self.store.create_session("tenant", "expiring", expires_at=1001).key
        lease = self.lease(key=key)
        admission = self.admit(lease)
        self.now = 1001
        for operation in (
            lambda: self.store.get_head(key, "main"),
            lambda: self.store.read_history(key, "main"),
            lambda: self.store.commit_turn(lease, admission, self.result()),
        ):
            with self.assertRaises(SessionClosed):
                operation()
        self.store.close_session(key)
        replacement = self.store.create_session("tenant", "expiring").key
        self.assertNotEqual(key.incarnation_id, replacement.incarnation_id)

    def test_missing_or_corrupt_required_tokens_fail_instead_of_silently_replaying(
        self,
    ):
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        ref = self.store.get_commit(self.key, receipt.commit_id).token_chain_ref
        original = self.sql("SELECT * FROM token_chunks WHERE chunk_ref=?", (ref,))[0]
        for corruption in ("missing", "checksum", "length", "invalid_json"):
            with self.subTest(corruption=corruption):
                if corruption == "missing":
                    self.sql("DELETE FROM token_chunks WHERE chunk_ref=?", (ref,))
                elif corruption == "length":
                    self.sql(
                        "UPDATE token_chunks SET total_len=999 WHERE chunk_ref=?",
                        (ref,),
                    )
                else:
                    self.sql(
                        "UPDATE token_chunks SET tokens_json=? WHERE chunk_ref=?",
                        ("[999]" if corruption == "checksum" else "{", ref),
                    )
                with self.assertRaises(HistoryCorrupted):
                    self.store.read_history(self.key, "main")
                self.sql(
                    "INSERT OR REPLACE INTO token_chunks VALUES (?, ?, ?, ?, ?)",
                    original,
                )

    def test_incremental_token_storage_does_not_copy_growing_history(self):
        lease = self.lease()
        for version in range(30):
            admission = self.admit(
                lease, request=self.request(version + 1, (version,)), version=version
            )
            self.store.commit_turn(lease, admission, self.result((version + 100,)))
        tokens = self.store.read_history(self.key, "main")
        self.assertEqual(
            tokens, tuple(token for i in range(30) for token in (i, i + 100))
        )
        chunks = self.sql("SELECT tokens_json FROM token_chunks")
        self.assertEqual(sum(len(json.loads(row[0])) for row in chunks), 60)
        self.assertEqual(len(chunks), 60)

    def test_corrupt_deduplicated_input_is_not_acknowledged(self):
        lease = self.lease()
        admitted = self.admit(lease)
        self.sql(
            "UPDATE token_chunks SET tokens_json='[999]' WHERE chunk_ref=?",
            (admitted.input_chain_ref,),
        )
        key = self.store.create_session("tenant", "dedup").key
        other = self.lease(key=key)
        with self.assertRaises(HistoryCorrupted):
            self.admit(other)
        with self.assertRaises(SessionNotFound):
            self.store.get_turn(key, "main", "k1")
        self.assertIsNone(self.store.get_head(key, "main").head_commit_id)

    def test_required_admission_and_committed_facts_are_checksummed(self):
        lease = self.lease()
        admission = self.admit(lease)
        receipt = self.store.commit_turn(lease, admission, self.result())
        self.sql(
            "UPDATE commits SET result_json=? WHERE commit_id=?",
            (
                json.dumps(
                    {
                        "output_ids": [99],
                        "output_text": "modified",
                        "finish_reason": "stop",
                    }
                ),
                receipt.commit_id,
            ),
        )
        with self.assertRaises(HistoryCorrupted):
            self.store.get_commit(self.key, receipt.commit_id)
        with self.assertRaises(HistoryCorrupted):
            self.store.read_history(self.key, "main")
        self.sql(
            "UPDATE turns SET request_json=? WHERE turn_id='t1'",
            (
                json.dumps(
                    {
                        "turn_id": "t1",
                        "idempotency_key": "k1",
                        "input_ids": [88],
                        "model_identity": "weights@sha256:abc",
                        "input_revision": "template@1",
                    }
                ),
            ),
        )
        with self.assertRaises(HistoryCorrupted):
            self.store.get_turn(self.key, "main", "k1")

    def test_session_expiry_during_commit_rolls_back_the_turn(self):
        key = self.store.create_session("tenant", "short-ttl", expires_at=1001).key
        lease = self.lease(key=key)
        admission = self.admit(lease)

        def expire(statement):
            if statement.startswith("INSERT INTO commits"):
                self.now = 1001

        self.store._conn.set_trace_callback(expire)
        self.addCleanup(self.store._conn.set_trace_callback, None)
        with self.assertRaises(SessionClosed):
            self.store.commit_turn(lease, admission, self.result())
        self.assertEqual(self.sql("SELECT COUNT(*) FROM commits"), [(0,)])
        self.assertEqual(self.sql("SELECT COUNT(*) FROM events"), [(0,)])

    def test_empty_output_keeps_input_history_and_other_branch_is_not_selected(self):
        lease = self.lease()
        with self.assertRaises(ValueError):
            self.admit(lease, request=self.request(tokens=()))
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result(()))
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20))
        self.store.create_branch(self.key, "other")
        with self.assertRaises(VersionConflict):
            self.store.read_history(self.key, "other", commit_id=receipt.commit_id)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM token_chunks"), [(1,)])

    def test_concurrent_connections_cannot_both_acquire_the_writer(self):
        barrier = threading.Barrier(2)

        def acquire(owner):
            with SQLiteSessionStore(self.path, clock=lambda: 1000.0) as store:
                barrier.wait(timeout=10)
                try:
                    return store.acquire_writer(
                        self.key,
                        "main",
                        owner,
                        expected_head_version=0,
                        lease_seconds=60,
                    )
                except LeaseConflict:
                    return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(acquire, owner) for owner in ("one", "two")]
            leases = [future.result(timeout=15) for future in futures]
        self.assertEqual(sum(lease is not None for lease in leases), 1)
        self.assertEqual(self.store.get_head(self.key, "main").writer_epoch, 1)

    def test_schema_versions_and_foreign_databases_are_not_silently_adopted(self):
        self.assertEqual(
            self.sql("SELECT version FROM schema_migrations"),
            [(1,), (2,), (3,), (4,), (5,), (6,)],
        )
        for pragma, expected in (
            ("journal_mode", "wal"),
            ("synchronous", 2),
            ("foreign_keys", 1),
        ):
            with self.subTest(pragma=pragma):
                self.assertEqual(
                    self.store._conn.execute(f"PRAGMA {pragma}").fetchone()[0], expected
                )
        self.store.close()
        self.sql("PRAGMA user_version=999")
        with self.assertRaises(UnsupportedSchema):
            self.open_store()
        self.assertEqual(self.sql("PRAGMA user_version"), [(999,)])
        foreign = self.path.with_name("foreign.db")
        with closing(sqlite3.connect(foreign)) as connection, connection:
            connection.execute("CREATE TABLE unrelated(value TEXT)")
        with self.assertRaises(UnsupportedSchema):
            SQLiteSessionStore(foreign)
        with closing(sqlite3.connect(foreign)) as connection:
            self.assertEqual(
                connection.execute("PRAGMA journal_mode").fetchone()[0], "delete"
            )
            self.assertEqual(
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall(),
                [("unrelated",)],
            )

    def test_migrate_v1_preserves_committed_facts(self):
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        usage = self.store.retention_usage()
        self.store.close()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            for (trigger,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger'"
            ).fetchall():
                connection.execute(f"DROP TRIGGER {trigger}")
            connection.execute("DROP TABLE checkpoint_bundle_objects")
            connection.execute("DROP TABLE checkpoint_prefix_nodes")
            connection.execute("DROP TABLE checkpoint_page_bundles")
            connection.execute("DROP TABLE checkpoint_object_refs")
            connection.execute("DROP TABLE checkpoint_objects")
            connection.execute("DROP TABLE ledger_usage")
            connection.execute("DROP INDEX uncollected_sessions")
            connection.execute("DROP INDEX uncollected_branches")
            for column in (
                "fork_source_branch_id",
                "fork_commit_id",
                "fork_checkpoint_boundary",
                "tombstoned_at",
                "purged_at",
            ):
                connection.execute(f"ALTER TABLE branches DROP COLUMN {column}")
            connection.execute("ALTER TABLE sessions DROP COLUMN purged_at")
            connection.execute("DROP TABLE boundary_checkpoints")
            connection.execute("DELETE FROM schema_migrations WHERE version>1")
            connection.execute("PRAGMA user_version=1")
        self.store = self.open_store()
        self.assertEqual(
            self.store.get_commit(self.key, receipt.commit_id).receipt, receipt
        )
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))
        self.assertEqual(self.store.read_checkpoints(self.key, receipt.commit_id), ())
        self.assertEqual(self.sql("PRAGMA user_version"), [(6,)])
        self.assertEqual(self.store.retention_usage(), usage)

    def test_migrate_v4_preserves_exact_checkpoint_and_discards_corruption(self):
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        commit = self.store.get_commit(self.key, receipt.commit_id)
        checkpoint = replace(self.checkpoint(commit, 0), tp_rank=None, tp_size=None)
        self.store.publish_checkpoint(
            self.key, checkpoint, attempt_id=commit.attempt_id
        )
        usage = self.store.retention_usage()
        self.store.close()
        fields = asdict(checkpoint)
        del fields["tp_rank"], fields["tp_size"]
        payload = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("DROP INDEX checkpoint_prefix_roots")
            connection.execute(
                "ALTER TABLE boundary_checkpoints DROP COLUMN prefix_ref"
            )
            connection.execute(
                "ALTER TABLE boundary_checkpoints DROP COLUMN rank_publication_until"
            )
            connection.execute(
                """INSERT INTO checkpoint_object_refs
                   SELECT ?, ?, kind, object_key FROM checkpoint_bundle_objects""",
                (checkpoint.commit_id, checkpoint.checkpoint_id),
            )
            connection.execute("DROP TABLE checkpoint_bundle_objects")
            connection.execute("DROP TABLE checkpoint_prefix_nodes")
            connection.execute("DROP TABLE checkpoint_page_bundles")
            connection.execute(
                "UPDATE boundary_checkpoints SET descriptor_json=?, descriptor_hash=?",
                (payload, digest),
            )
            connection.executemany(
                "INSERT INTO boundary_checkpoints VALUES (?, ?, ?, ?, 900)",
                (
                    (checkpoint.commit_id, "bad-hash", payload, "bad digest"),
                    (
                        checkpoint.commit_id,
                        "bad-type",
                        sqlite3.Binary(payload.encode()),
                        digest,
                    ),
                ),
            )
            connection.execute("DELETE FROM schema_migrations WHERE version>4")
            connection.execute("PRAGMA user_version=4")

        self.store = self.open_store()
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))
        self.assertEqual(
            self.store.read_checkpoints(self.key, receipt.commit_id), (checkpoint,)
        )
        self.store.publish_checkpoint(
            self.key, checkpoint, attempt_id=commit.attempt_id
        )
        self.assertEqual(self.store.retention_usage(), usage)
        self.assertEqual(self.sql("PRAGMA foreign_key_check"), [])

    def test_migrate_v5_preserves_checkpoint_without_publication_hold(self):
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        commit = self.store.get_commit(self.key, receipt.commit_id)
        checkpoint = self.checkpoint(commit, 0)
        self.store.publish_checkpoint(
            self.key, checkpoint, attempt_id=commit.attempt_id
        )
        usage = self.store.retention_usage()
        self.store.close()
        self.sql("ALTER TABLE boundary_checkpoints DROP COLUMN rank_publication_until")
        self.sql("DELETE FROM schema_migrations WHERE version=6")
        self.sql("PRAGMA user_version=5")

        self.store = self.open_store()
        self.assertEqual(self.sql("PRAGMA user_version"), [(6,)])
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id), (checkpoint,)
        )
        self.assertEqual(self.store.retention_usage(), usage)
        self.assertEqual(
            self.sql("SELECT rank_publication_until FROM boundary_checkpoints"),
            [(None,)],
        )

    def test_history_quota_rolls_back_facts_and_preserves_receipt_retries(self):
        lease = self.lease()
        self.store.retention = RetentionPolicy(required_history_max_bytes=0)
        with self.assertRaises(RequiredHistoryQuotaExceeded):
            self.admit(lease)
        self.assertEqual(self.sql("SELECT tokens_json FROM token_chunks"), [])
        self.assertEqual(self.sql("SELECT turn_id FROM turns"), [])

        self.store.retention = RetentionPolicy()
        admission = self.admit(lease)
        used = self.store.retention_usage()["required_history_bytes"]
        self.store.retention = RetentionPolicy(required_history_max_bytes=used)
        with self.assertRaises(RequiredHistoryQuotaExceeded):
            self.store.commit_turn(lease, admission, self.result())
        with self.assertRaises(RequiredHistoryQuotaExceeded):
            self.store.append_event(
                self.key,
                "main",
                idempotency_key="tool",
                kind="tool_complete",
                payload_json='{"result":"已完成"}',
            )
        self.assertEqual(self.store.get_head(self.key, "main").head_version, 0)
        self.assertEqual(self.store.read_events(self.key, "main"), ())
        self.assertEqual(self.store.retention_usage()["required_history_bytes"], used)
        self.assertEqual(
            self.sql("SELECT tokens_json FROM token_chunks"), [("[10,20]",)]
        )

        self.store.retention = RetentionPolicy()
        receipt = self.store.commit_turn(lease, admission, self.result())
        self.restart()
        self.store.retention = RetentionPolicy(required_history_max_bytes=0)
        self.assertEqual(self.admit(lease).receipt, receipt)
        self.assertEqual(
            self.store.commit_turn(lease, admission, self.result((99,))), receipt
        )
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))

    def test_collection_fences_expiry_then_keeps_shared_live_history(self):
        self.store.retention = RetentionPolicy(grace_seconds=10)
        expiring = self.store.create_session("tenant", "expiring", expires_at=1002).key
        expiring_lease = self.lease(key=expiring)
        self.store.commit_turn(
            expiring_lease, self.admit(expiring_lease), self.result()
        )
        self.store.release_writer(expiring_lease)
        expiring_lease = self.lease(key=expiring, version=1)
        self.store.commit_turn(
            expiring_lease,
            self.admit(expiring_lease, request=self.request(2, (40,)), version=1),
            self.result((50,)),
        )
        live_lease = self.lease()
        self.store.commit_turn(live_lease, self.admit(live_lease), self.result())
        self.assertEqual(len(self.sql("SELECT * FROM token_chunks")), 4)
        usage = self.store.retention_usage()["required_history_bytes"]

        self.now = 1002
        self.store.collect_retention()
        self.assertEqual(self.store.get_session(expiring).tombstoned_at, self.now)
        with self.assertRaises(SessionClosed):
            self.store.renew_writer(expiring_lease, lease_seconds=60)
        self.assertNotEqual(
            self.store.create_session("tenant", "expiring").key,
            expiring,
        )
        self.assertEqual(self.store.retention_usage()["required_history_bytes"], usage)
        self.now = 1012
        self.store.collect_retention()
        self.store.collect_retention()
        self.assertEqual(len(self.sql("SELECT * FROM token_chunks")), 2)
        self.assertLess(self.store.retention_usage()["required_history_bytes"], usage)
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))
        self.assertEqual(self.store.get_session(expiring).tombstoned_at, 1002)
        self.assertEqual(self.sql("PRAGMA foreign_key_check"), [])

    def test_metadata_quota_reclaims_only_fully_collected_incarnations(self):
        self.store.retention = RetentionPolicy(
            grace_seconds=10, metadata_max_branches=3
        )
        old = self.store.create_session("tenant", "reusable").key
        self.store.create_branch(old, "fork")
        lease = self.lease(key=old)
        admission = self.admit(lease)
        self.store.commit_turn(lease, admission, self.result())
        live = self.lease()
        self.store.commit_turn(live, self.admit(live), self.result())
        self.store.close_session(old)

        with self.assertRaises(RequiredHistoryQuotaExceeded):
            self.store.create_session("tenant", "reusable")
        self.assertEqual(self.sql("SELECT COUNT(*) FROM branches"), [(3,)])
        self.assertEqual(self.store.get_session(old).tombstoned_at, self.now)

        self.now += 10
        self.store.collect_retention()
        replacement = self.store.create_session("tenant", "reusable").key
        self.assertNotEqual(replacement, old)
        with self.assertRaises(SessionNotFound):
            self.store.commit_turn(lease, admission, self.result())
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))
        self.assertEqual(self.store.read_history(replacement, "main"), ())
        self.assertEqual(self.sql("SELECT COUNT(*) FROM branches"), [(2,)])
        self.assertEqual(self.sql("PRAGMA foreign_key_check"), [])

    def test_metadata_quota_keeps_closed_branch_ids_in_live_incarnations(self):
        self.store.retention = RetentionPolicy(grace_seconds=10)
        old = self.store.create_session("tenant", "retired").key
        self.store.close_session(old)
        self.store.create_branch(self.key, "used")
        self.store.close_branch(self.key, "used")
        self.store.retention = replace(self.store.retention, metadata_max_branches=2)

        self.store.collect_retention()
        self.assertEqual(self.sql("SELECT COUNT(*) FROM branches"), [(3,)])
        with self.assertRaises(RequiredHistoryQuotaExceeded):
            self.store.create_branch(self.key, "new")

        self.now += 10
        self.store.collect_retention()
        self.assertEqual(self.sql("SELECT COUNT(*) FROM branches"), [(2,)])
        with self.assertRaises(SessionNotFound):
            self.store.get_session(old)
        with self.assertRaises(SessionClosed):
            self.store.create_branch(self.key, "used")
        self.assertEqual(self.store.create_branch(self.key, "main").branch_id, "main")
        with self.assertRaises(RequiredHistoryQuotaExceeded):
            self.store.create_branch(self.key, "new")
        self.store.retention = replace(self.store.retention, metadata_max_branches=3)
        self.assertEqual(self.store.create_branch(self.key, "new").branch_id, "new")
        self.assertEqual(self.sql("PRAGMA foreign_key_check"), [])

    def test_checkpoint_quota_deduplicates_and_keeps_complete_rank_sets(self):
        self.store.retention = RetentionPolicy(
            grace_seconds=10, checkpoint_max_count=4, checkpoint_max_bytes=80
        )

        def commit_turn(version, tokens):
            lease = self.lease(version=version)
            admission = self.admit(
                lease, request=self.request(version + 1, tokens), version=version
            )
            receipt = self.store.commit_turn(lease, admission, self.result())
            self.store.release_writer(lease)
            return self.store.get_commit(self.key, receipt.commit_id)

        previous = commit_turn(0, (10, 20))
        newest = commit_turn(1, (40,))
        artifacts = FileBoundaryArtifacts(self.path.parent)
        old = [self.checkpoint(previous, rank) for rank in range(2)]
        new = [self.checkpoint(newest, rank) for rank in range(2)]
        for item in old:
            self.store.publish_checkpoint(
                self.key, item, attempt_id=previous.attempt_id
            )
        self.now += 5
        self.assertEqual(self.store.check_checkpoint_quota(self.key, new[0]), 80)
        self.store.publish_checkpoint(self.key, new[0], attempt_id=newest.attempt_id)
        self.assertEqual(self.store.retention_usage()["prefix_bytes"], 64)
        self.assertEqual(self.store.retention_usage()["boundary_state_bytes"], 16)
        over_budget = replace(
            new[1],
            component_refs=(
                artifacts.reference(
                    new[1].prefix_identity, "1" * 64, "swa:0", b"another snapshot"
                ),
            ),
        )
        with self.assertRaises(CheckpointQuotaExceeded):
            self.store.check_checkpoint_quota(self.key, over_budget)
        with self.assertRaises(CheckpointQuotaExceeded):
            self.store.publish_checkpoint(
                self.key, over_budget, attempt_id=newest.attempt_id
            )
        self.now += 8
        self.store.collect_retention()
        self.assertEqual(
            self.store.read_checkpoints(self.key, previous.commit_id), tuple(old)
        )
        self.assertEqual(
            self.store.read_checkpoints(self.key, newest.commit_id, complete_only=True),
            (),
        )
        self.store.publish_checkpoint(self.key, new[1], attempt_id=newest.attempt_id)
        self.store.publish_checkpoint(self.key, new[1], attempt_id=newest.attempt_id)
        with self.assertRaises(CheckpointQuotaExceeded):
            self.store.check_checkpoint_quota(
                self.key, replace(new[1], checkpoint_id="count-overflow")
            )
        self.store.collect_retention()
        self.assertEqual(self.store.read_checkpoints(self.key, previous.commit_id), ())
        retained = self.store.read_checkpoints(self.key, newest.commit_id)
        self.assertEqual(retained, tuple(new))
        self.assertIs(retained[0].prefix_pages, retained[1].prefix_pages)
        self.assertEqual(self.store.retention_usage()["checkpoint_count"], 2)
        self.assertEqual(
            self.store.boundary_state_roots(),
            {ref.component_refs[0].locator for ref in new},
        )
        self.store.retention = replace(self.store.retention, checkpoint_ttl_seconds=20)
        self.now += 21
        self.store.collect_retention()
        self.assertEqual(self.store.retention_usage()["boundary_state_bytes"], 0)
        self.assertEqual(
            self.store.read_history(self.key, "main"), (10, 20, 30, 40, 30)
        )

    def test_gc_keeps_a_rank_set_while_publication_is_progressing(self):
        """A collection between staggered uploads must preserve earlier ranks."""
        self.store.retention = RetentionPolicy(grace_seconds=1)
        lease = self.lease()
        admission = self.admit(lease)
        receipt = self.store.commit_turn(lease, admission, self.result())
        commit = self.store.get_commit(self.key, receipt.commit_id)
        pending = tuple(self.checkpoint(commit, rank, tp_size=4) for rank in range(4))
        abandoned = replace(pending[0], checkpoint_id="abandoned", tp_size=3)
        self.store.publish_checkpoint(self.key, abandoned, attempt_id=commit.attempt_id)
        for rank in range(3):
            self.store.publish_checkpoint(
                self.key, pending[rank], attempt_id=commit.attempt_id
            )
            self.now += 0.4
        self.store.collect_retention()
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id), pending[:3]
        )
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id, complete_only=True), ()
        )

        self.store.publish_checkpoint(self.key, pending[3], attempt_id=commit.attempt_id)
        self.now += 2
        self.store.collect_retention()
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id, complete_only=True),
            pending,
        )

    def test_checkpoint_gc_rechecks_fork_after_preview(self):
        """A fork can pin an expiring checkpoint while GC is scanning it."""
        self.store.retention = RetentionPolicy(
            grace_seconds=1, checkpoint_ttl_seconds=3
        )
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        commit = self.store.get_commit(self.key, receipt.commit_id)
        ranks = tuple(self.checkpoint(commit, rank) for rank in range(2))
        for checkpoint in ranks:
            self.store.publish_checkpoint(
                self.key, checkpoint, attempt_id=commit.attempt_id
            )
        self.now += 4

        with SQLiteSessionStore(
            self.path, clock=lambda: self.now, timeout=0
        ) as peer:
            original_plan = self.store._checkpoint_prune_plan
            forked = False

            def pin_during_preview(now):
                nonlocal forked
                plan = original_plan(now)
                if not forked:
                    self.assertCountEqual(
                        plan,
                        [
                            (commit.commit_id, checkpoint.checkpoint_id)
                            for checkpoint in ranks
                        ],
                    )
                    peer.create_branch(
                        self.key,
                        "child",
                        source_branch_id="main",
                        source_commit_id=commit.commit_id,
                        checkpoint_boundary=ranks[0].checkpoint_boundary,
                    )
                    forked = True
                return plan

            with patch.object(
                self.store, "_checkpoint_prune_plan", side_effect=pin_during_preview
            ):
                self.store.collect_retention()

        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id, complete_only=True),
            ranks,
        )
        self.assertEqual(self.store.read_history(self.key, "child"), (10, 20, 30))

    def test_gc_preserves_a_staggered_native_checkpoint_and_reaps_abandoned_ranks(self):
        self.store.retention = RetentionPolicy(grace_seconds=1)
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        self.store.release_writer(lease)
        commit = self.store.get_commit(self.key, receipt.commit_id)
        pending = tuple(self.checkpoint(commit, rank, tp_size=4) for rank in range(4))
        abandoned = replace(pending[0], checkpoint_id="abandoned", tp_size=3)
        hold_started = self.now
        self.store.publish_checkpoint(
            self.key,
            abandoned,
            attempt_id=commit.attempt_id,
            hold_rank_publication=True,
        )
        for rank, checkpoint in enumerate(pending):
            self.store.publish_checkpoint(
                self.key,
                checkpoint,
                attempt_id=commit.attempt_id,
                hold_rank_publication=True,
            )
            self.now += 1.25
            self.store.collect_retention()
            self.assertCountEqual(
                self.store.read_checkpoints(self.key, commit.commit_id),
                (abandoned, *pending[: rank + 1]),
            )
            if rank < len(pending) - 1:
                self.assertEqual(
                    self.store.read_checkpoints(
                        self.key, commit.commit_id, complete_only=True
                    ),
                    (),
                )

        self.store.publish_checkpoint(
            self.key,
            abandoned,
            attempt_id=commit.attempt_id,
            hold_rank_publication=True,
        )
        self.now = hold_started + CHECKPOINT_PUBLISH_TIMEOUT_SECONDS + 0.01
        self.restart()
        self.store.retention = RetentionPolicy(grace_seconds=1)
        self.store.collect_retention()
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id, complete_only=True),
            pending,
        )
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id), pending
        )
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))

    def test_gc_enforces_checkpoint_ttl_during_rank_publication(self):
        self.store.retention = RetentionPolicy(
            grace_seconds=1, checkpoint_ttl_seconds=2
        )
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        commit = self.store.get_commit(self.key, receipt.commit_id)
        self.store.publish_checkpoint(
            self.key,
            self.checkpoint(commit, 0),
            attempt_id=commit.attempt_id,
            hold_rank_publication=True,
        )
        self.now += 2
        self.store.collect_retention()
        self.assertEqual(self.store.read_checkpoints(self.key, commit.commit_id), ())
        self.assertEqual(self.store.read_history(self.key, "main"), (10, 20, 30))

    def test_growing_checkpoints_share_exact_pages_and_collect_unreachable_nodes(self):
        self.store.retention = RetentionPolicy(grace_seconds=10)
        pages = []
        for version in range(8):
            lease = self.lease(version=version)
            admission = self.admit(
                lease,
                request=self.request(version + 1, (version,) if version else (10, 20)),
                version=version,
            )
            receipt = self.store.commit_turn(lease, admission, self.result())
            self.store.release_writer(lease)
            commit = self.store.get_commit(self.key, receipt.commit_id)
            pages.append(
                Dsv41PageBundleRef(
                    "file",
                    "compatible",
                    "ns",
                    "plan",
                    f"page-{version}",
                    "gen-1",
                    (Dsv41PageObject("c2", f"obj-{version}", 64, "f" * 64),),
                )
            )
            checkpoint = replace(
                self.checkpoint(commit, 0, pages=tuple(pages)), tp_size=1
            )
            self.store.publish_checkpoint(
                self.key, checkpoint, attempt_id=commit.attempt_id
            )
            self.assertEqual(
                self.sql("SELECT count(*) FROM checkpoint_prefix_nodes"),
                [(version + 1,)],
            )

        self.assertEqual(
            self.sql("SELECT count(*) FROM checkpoint_page_bundles"), [(8,)]
        )
        for (payload,) in self.sql("SELECT descriptor_json FROM boundary_checkpoints"):
            self.assertNotIn("prefix_pages", json.loads(payload))
        revised_page = replace(
            pages[2],
            generation="gen-2",
            objects=(Dsv41PageObject("c2", "replacement", 64, "a" * 64),),
        )
        revised = replace(
            checkpoint,
            checkpoint_id="republished",
            prefix_pages=(*pages[:2], revised_page, *pages[3:]),
        )
        self.store.retention = replace(self.store.retention, checkpoint_max_bytes=576)
        for action in (
            lambda: self.store.check_checkpoint_quota(self.key, revised),
            lambda: self.store.publish_checkpoint(
                self.key, revised, attempt_id=commit.attempt_id
            ),
        ):
            with self.assertRaises(CheckpointQuotaExceeded):
                action()
        self.assertEqual(
            self.sql("SELECT count(*) FROM checkpoint_page_bundles"), [(8,)]
        )

        self.store.retention = replace(self.store.retention, checkpoint_max_bytes=640)
        self.sql(
            """CREATE TRIGGER reject_checkpoint BEFORE INSERT ON boundary_checkpoints
               WHEN new.checkpoint_id='republished' BEGIN
                   SELECT RAISE(ABORT, 'test manifest failure');
               END"""
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "test manifest failure"):
            self.store.publish_checkpoint(
                self.key, revised, attempt_id=commit.attempt_id
            )
        self.assertEqual(
            self.sql("SELECT count(*) FROM checkpoint_prefix_nodes"), [(8,)]
        )
        self.assertEqual(self.store.retention_usage()["prefix_bytes"], 8 * 64)
        self.sql("DROP TRIGGER reject_checkpoint")

        self.now += 1
        self.store.publish_checkpoint(self.key, revised, attempt_id=commit.attempt_id)
        self.restart()
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id),
            (checkpoint, revised),
        )
        self.assertEqual(
            self.sql("SELECT count(*) FROM checkpoint_page_bundles"), [(9,)]
        )
        self.assertEqual(self.store.retention_usage()["prefix_bytes"], 9 * 64)
        self.store.retention = RetentionPolicy(grace_seconds=10)
        self.now += 11
        self.store.collect_retention()
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id), (revised,)
        )
        self.assertEqual(
            self.sql("SELECT count(*) FROM checkpoint_prefix_nodes"), [(8,)]
        )
        self.assertEqual(self.store.retention_usage()["prefix_bytes"], 8 * 64)
        self.assertEqual(self.sql("PRAGMA foreign_key_check"), [])

        self.sql(
            """UPDATE checkpoint_page_bundles SET descriptor_json=descriptor_json || ' '
               WHERE bundle_ref=(SELECT bundle_ref FROM checkpoint_prefix_nodes WHERE parent_ref IS NULL)"""
        )
        self.assertEqual(
            self.store.read_checkpoints(self.key, commit.commit_id, complete_only=True),
            (),
        )
        self.assertEqual(len(self.store.read_history(self.key, "main")), 17)
        self.store.collect_retention()
        self.assertEqual(
            self.sql("SELECT count(*) FROM checkpoint_prefix_nodes"), [(0,)]
        )
        self.assertEqual(self.store.retention_usage()["prefix_bytes"], 0)

    def test_nested_forks_keep_only_reachable_ancestor_facts_after_close(self):
        self.store.retention = RetentionPolicy(grace_seconds=10)
        before = self.store.append_event(
            self.key,
            "main",
            idempotency_key="tool-1",
            kind="tool_complete",
            payload_json='{"result":"before fork"}',
        )
        parent_lease = self.lease()
        parent = self.store.commit_turn(
            parent_lease, self.admit(parent_lease), self.result()
        )
        fork = {
            "source_branch_id": "main",
            "source_commit_id": parent.commit_id,
        }
        child = self.store.create_branch(self.key, "child", **fork)
        self.assertEqual(
            (child.head_commit_id, child.head_version), (parent.commit_id, 0)
        )
        self.assertEqual(self.store.read_history(self.key, "child"), (10, 20, 30))

        self.store.append_event(
            self.key,
            "main",
            idempotency_key="tool-2",
            kind="tool_complete",
            payload_json='{"result":"after fork"}',
        )
        newer = self.store.commit_turn(
            parent_lease,
            self.admit(parent_lease, request=self.request(2, (40,)), version=1),
            self.result((50,)),
        )
        with self.assertRaises(VersionConflict):
            self.store.create_branch(
                self.key,
                "unrelated",
                source_branch_id="child",
                source_commit_id=newer.commit_id,
            )
        other = self.store.create_session("other", "tenant-session").key
        with self.assertRaises(SessionNotFound):
            self.store.create_branch(other, "cross-tenant", **fork)

        child_lease = self.lease(branch="child")
        child_turn = self.store.commit_turn(
            child_lease,
            self.admit(child_lease, request=self.request(tokens=(60,))),
            self.result((70,)),
        )
        pending = self.admit(
            child_lease, request=self.request(2, (90,)), version=1, attempt="pending"
        )
        grandchild = self.store.create_branch(
            self.key,
            "grandchild",
            source_branch_id="child",
            source_commit_id=child_turn.commit_id,
        )
        self.assertEqual(grandchild.head_commit_id, child_turn.commit_id)

        self.store.close_branch(self.key, "main")
        # The original successful fork remains idempotent after its source closes.
        self.assertEqual(
            self.store.create_branch(self.key, "child", **fork).head_version, 1
        )
        self.store.close_branch(self.key, "child")
        self.store.close_branch(self.key, "child")
        with self.assertRaises(SessionClosed):
            self.store.commit_turn(child_lease, pending, self.result((91,)))
        with self.assertRaises(SessionClosed):
            self.store.validate_restore_attempt(
                CheckpointAttempt.from_admission(pending)
            )
        with self.assertRaises(SessionClosed):
            self.store.create_branch(self.key, "child", **fork)

        self.restart()
        self.store.retention = RetentionPolicy(grace_seconds=10)
        self.now += 10
        self.store.collect_retention()
        self.assertEqual(
            self.store.read_history(self.key, "grandchild"), (10, 20, 30, 60, 70)
        )
        self.assertEqual(
            self.store.read_history(self.key, "grandchild", commit_id=parent.commit_id),
            (10, 20, 30),
        )
        inherited = self.store.read_events(
            self.key, "grandchild", through_commit_id=parent.commit_id
        )
        self.assertEqual(inherited[0], before)
        self.assertEqual(
            [event.kind for event in inherited], ["tool_complete", "turn_committed"]
        )
        self.assertEqual(self.store.read_events(self.key, "grandchild"), ())
        self.assertCountEqual(
            [row[0] for row in self.sql("SELECT commit_id FROM commits")],
            [parent.commit_id, child_turn.commit_id],
        )
        self.assertCountEqual(
            [row[0] for row in self.sql("SELECT tokens_json FROM token_chunks")],
            ["[10,20]", "[30]", "[60]", "[70]"],
        )
        self.assertEqual(self.sql("PRAGMA foreign_key_check"), [])
        continued_lease = self.lease(branch="grandchild")
        continued = self.store.commit_turn(
            continued_lease,
            self.admit(continued_lease, request=self.request(tokens=(80,))),
            self.result((81,)),
        )
        self.assertEqual(continued.head_version, 1)
        self.store.close_branch(self.key, "grandchild")
        self.now += 10
        self.store.collect_retention()
        self.assertEqual(self.store.retention_usage()["required_history_bytes"], 0)

    def test_explicit_fork_boundary_keeps_complete_rank_set_until_last_close(self):
        self.store.retention = RetentionPolicy(
            grace_seconds=10, checkpoint_ttl_seconds=25
        )
        parent_lease = self.lease()
        receipt = self.store.commit_turn(
            parent_lease, self.admit(parent_lease), self.result()
        )
        parent = self.store.get_commit(self.key, receipt.commit_id)
        rank0, rank1 = (self.checkpoint(parent, rank) for rank in range(2))
        self.store.publish_checkpoint(self.key, rank0, attempt_id=parent.attempt_id)
        fork = {
            "source_branch_id": "main",
            "source_commit_id": parent.commit_id,
            "checkpoint_boundary": 2,
        }
        with self.assertRaises(VersionConflict):
            self.store.create_branch(self.key, "child", **fork)
        self.store.publish_checkpoint(self.key, rank1, attempt_id=parent.attempt_id)
        with self.assertRaises(VersionConflict):
            self.store.create_branch(
                self.key, "child", **{**fork, "checkpoint_boundary": 4}
            )
        self.store.create_branch(self.key, "child", **fork)
        # This fork keeps the usual checkpoint TTL and has no explicit claim.
        self.store.create_branch(
            self.key, "other", **{**fork, "checkpoint_boundary": None}
        )
        self.store.close_branch(self.key, "main")
        with self.assertRaises(SessionClosed):
            self.store.publish_checkpoint(self.key, rank0, attempt_id=parent.attempt_id)

        child_lease = self.lease(branch="child")
        receipt = self.store.commit_turn(
            child_lease,
            self.admit(child_lease, request=self.request(tokens=(60,))),
            self.result((70,)),
        )
        child = self.store.get_commit(self.key, receipt.commit_id)
        for rank in range(2):
            self.store.publish_checkpoint(
                self.key, self.checkpoint(child, rank), attempt_id=child.attempt_id
            )

        self.now += 26
        self.store.collect_retention()
        self.assertEqual(self.store.read_checkpoints(self.key, child.commit_id), ())
        self.assertEqual(
            self.store.read_checkpoints(self.key, parent.commit_id, complete_only=True),
            (rank0, rank1),
        )
        self.assertEqual(
            self.store.boundary_state_roots(),
            {entry.component_refs[0].locator for entry in (rank0, rank1)},
        )
        self.store.close_branch(self.key, "child")
        self.now += 10
        self.store.collect_retention()
        self.assertEqual(self.store.read_checkpoints(self.key, parent.commit_id), ())
        self.assertEqual(self.store.boundary_state_roots(), set())
        self.assertEqual(self.store.read_history(self.key, "other"), (10, 20, 30))

    def test_restore_lookup_crosses_scan_windows_only_on_the_admitted_branch(self):
        """Find the complete inherited source after a long gap in publication."""
        lease = self.lease()
        receipt = self.store.commit_turn(lease, self.admit(lease), self.result())
        parent = self.store.get_commit(self.key, receipt.commit_id)
        rank0, rank1 = (self.checkpoint(parent, rank) for rank in range(2))
        for checkpoint in (rank0, rank1):
            self.store.publish_checkpoint(
                self.key, checkpoint, attempt_id=parent.attempt_id
            )
        for branch in ("child", "sibling"):
            self.store.create_branch(
                self.key,
                branch,
                source_branch_id="main",
                source_commit_id=parent.commit_id,
            )
        self.store.close_branch(self.key, "main")
        sibling = self.lease(branch="sibling")
        unrelated = self.store.commit_turn(sibling, self.admit(sibling), self.result())
        child = self.lease(branch="child")
        for version in range(20):
            admission = self.admit(
                child, version=version, request=self.request(version + 1, tokens=(40,))
            )
            receipt = self.store.commit_turn(child, admission, self.result())
        last = self.store.get_commit(self.key, receipt.commit_id)
        self.store.publish_checkpoint(
            self.key, self.checkpoint(last, 0), attempt_id=last.attempt_id
        )
        pending = self.admit(child, version=20, request=self.request(21, tokens=(50,)))
        attempt = CheckpointAttempt.from_admission(pending)

        source, cursor = self.store.lookup_restore_checkpoint(
            attempt, rank0.compatibility_fingerprint, 2
        )
        self.assertIsNone(source)
        self.assertIsNotNone(cursor)
        with self.assertRaises(VersionConflict):
            self.store.lookup_restore_checkpoint(
                attempt,
                rank0.compatibility_fingerprint,
                2,
                before_commit_id=unrelated.commit_id,
            )
        source, end = self.store.lookup_restore_checkpoint(
            attempt, rank0.compatibility_fingerprint, 2, before_commit_id=cursor
        )
        self.assertIsNone(end)
        self.assertEqual(source.commit, parent)
        self.assertEqual(source.tokens, (10, 20, 30))
        self.assertEqual(source.checkpoints, (rank0,))
        self.now = child.deadline
        with self.assertRaises(LeaseConflict):
            self.store.lookup_restore_checkpoint(
                attempt, rank0.compatibility_fingerprint, 2, before_commit_id=cursor
            )

    def test_invalid_payloads_cannot_be_persisted_as_recovery_facts(self):
        for tokens in ((True,), (-1,), (2**31,), (1.5,)):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                self.request(tokens=tokens)
        for payload in ('{"value":NaN}', "[]", '{"value":Infinity}'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                replace(self.request(), sampling_params_json=payload)
        for seconds in (0, -1, float("inf"), float("nan")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                self.lease(seconds=seconds)
        for version in (True, -1, 1.5):
            with self.subTest(version=version), self.assertRaises(ValueError):
                self.lease(version=version)
        with self.assertRaises(SessionNotFound):
            self.store.get_head(
                SessionKey("other", "session", self.key.incarnation_id), "main"
            )


if __name__ == "__main__":
    unittest.main()
