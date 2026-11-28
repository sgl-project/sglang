"""Real ledger IPC and turn lifecycle; inference is the external boundary."""

import asyncio
import json
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import aclosing, closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.persistent_artifact import Dsv41PageBundleRef, Dsv41PageObject
from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts, prefix_identity
from sglang.srt.session.checkpoint_publisher import lookup_committed_attempt
from sglang.srt.session.durable_coordinator import (
    DurableSessionCoordinator,
    DurableTurnContext,
)
from sglang.srt.session.durable_pd import (
    DurablePrefillPeer,
    pd_cache_salt,
    prefill_room,
)
from sglang.srt.session.durable_service import DurableStoreClient, _collect
from sglang.srt.session.durable_types import (
    PD_CACHE_MISS,
    BoundaryCheckpoint,
    CheckpointAttempt,
    CheckpointQuotaExceeded,
    IdempotencyConflict,
    LeaseConflict,
    ResumeMode,
    SessionClosed,
    StoreUnavailable,
    TurnRequest,
    TurnResult,
    VersionConflict,
)
from sglang.srt.session.retention_gc import (
    CHECKPOINT_PUBLISH_TIMEOUT_SECONDS,
    RetentionPolicy,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, terminate_and_kill_process_tree

register_cpu_ci(est_time=18, suite="base-a-test-cpu")


class LedgerFixture(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def asyncSetUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.database = self.root / "facts.db"
        self.socket = self.root / "ledger.sock"
        self.client = DurableStoreClient(str(self.socket), timeout=2)
        await self.start_service()
        self.key = (await self.client.call("create_session", "tenant", "session")).key
        self.context = DurableTurnContext(self.key, "main", 0)
        self.request = TurnRequest(
            "turn1", "key1", (10, 20), "immutable-model", "tokens-v1"
        )

    async def start_service(self, *extra_args):
        log = open(self.root / "service.log", "a+")
        self.addCleanup(log.close)
        self.ledger_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang.srt.session.durable_service",
                "--database",
                str(self.database),
                "--socket",
                str(self.socket),
                *extra_args,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        self.addCleanup(terminate_and_kill_process_tree, self.ledger_process)
        async with asyncio.timeout(10):
            while True:
                if self.ledger_process.poll() is not None:
                    self.fail((self.root / "service.log").read_text())
                try:
                    health = await self.client.call("health")
                    self.assertEqual(health["pid"], self.ledger_process.pid)
                    break
                except StoreUnavailable:
                    await asyncio.sleep(0.02)


class TestDurableService(LedgerFixture):
    async def finish(self, *, context=None, request=None, ids=(30,), text="done"):
        async def infer(input_ids, attempt):
            self.assertEqual(input_ids, request.input_ids if request else (10, 20))
            yield {
                "text": text,
                "output_ids": list(ids),
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "completion_tokens": len(ids),
                },
            }

        return [
            output
            async for output in DurableSessionCoordinator(self.client).generate(
                context or self.context, request or self.request, infer
            )
        ]

    async def test_checkpoint_follows_only_the_attempt_that_committed(self):
        async def admit(owner, attempt_id):
            lease = await self.client.call(
                "acquire_writer",
                self.key,
                "main",
                owner,
                expected_head_version=0,
                lease_seconds=60,
            )
            admitted = await self.client.call(
                "begin_turn",
                lease,
                self.request,
                expected_head_version=0,
                attempt_id=attempt_id,
            )
            return lease, admitted

        first_lease, first_admission = await admit("worker-a", "attempt-a")
        stale = CheckpointAttempt.from_admission(first_admission)
        self.assertEqual(
            await self.client.call("validate_restore_attempt", stale),
            first_lease.deadline,
        )
        self.assertEqual(
            await lookup_committed_attempt(self.client, stale), (None, True)
        )
        await self.client.call("release_writer", first_lease)
        with self.assertRaises(LeaseConflict):
            await self.client.call("validate_restore_attempt", stale)
        self.assertEqual(
            await lookup_committed_attempt(self.client, stale), (None, False)
        )

        second_lease, second_admission = await admit("worker-b", "attempt-b")
        current = CheckpointAttempt.from_admission(second_admission)
        with self.assertRaises(LeaseConflict):
            await self.client.call("validate_restore_attempt", stale)
        with self.assertRaises(LeaseConflict):
            await self.client.call(
                "validate_restore_attempt", replace(current, parent_commit_id="other")
            )
        self.assertEqual(
            await lookup_committed_attempt(self.client, stale), (None, False)
        )
        receipt = await self.client.call(
            "commit_turn",
            second_lease,
            second_admission,
            TurnResult((30,), "done", "stop"),
        )
        with self.assertRaises(LeaseConflict):
            await self.client.call("validate_restore_attempt", current)
        await self.client.call("release_writer", second_lease)
        commit, retry = await lookup_committed_attempt(self.client, current)
        self.assertFalse(retry)
        self.assertEqual(commit.commit_id, receipt.commit_id)
        self.assertEqual(
            await lookup_committed_attempt(self.client, stale), (None, False)
        )

    async def test_restart_replays_exact_committed_history_in_a_new_inference(self):
        first = (await self.finish())[0]
        self.assertTrue(first["meta_info"]["durable_session"]["durable"])
        self.assertEqual(stat.S_IMODE(self.socket.stat().st_mode), 0o600)
        self.ledger_process.kill()  # Intentional crash, never used as teardown.
        self.ledger_process.wait(timeout=5)
        await self.start_service()
        seen = []

        async def new_worker(input_ids, attempt):
            seen.append(input_ids)
            yield {
                "text": "next",
                "output_ids": [50],
                "meta_info": {"finish_reason": {"type": "length"}},
            }

        context = replace(self.context, expected_head_version=1)
        request = replace(
            self.request, turn_id="turn2", idempotency_key="key2", input_ids=(40,)
        )
        output = [
            item
            async for item in DurableSessionCoordinator(self.client).generate(
                context, request, new_worker
            )
        ]
        self.assertEqual(seen, [(10, 20, 30, 40)])
        self.assertEqual(
            await self.client.call("read_history", self.key, "main"),
            (10, 20, 30, 40, 50),
        )
        self.assertEqual(output[0]["meta_info"]["durable_session"]["head_version"], 2)
        self.assertIsNone(
            (await self.client.call("get_head", self.key, "main")).lease_owner
        )

    async def test_completed_retry_never_reenters_inference(self):
        original = (await self.finish())[0]

        async def forbidden(input_ids, attempt):
            raise AssertionError("A completed reply must not be resampled")
            yield

        outputs = [
            item
            async for item in DurableSessionCoordinator(self.client).generate(
                self.context, self.request, forbidden
            )
        ]
        self.assertEqual(outputs[0]["text"], original["text"])
        self.assertEqual(outputs[0]["output_ids"], original["output_ids"])
        self.assertEqual(
            outputs[0]["meta_info"]["durable_session"],
            original["meta_info"]["durable_session"],
        )
        with self.assertRaises(IdempotencyConflict):
            async for _ in DurableSessionCoordinator(self.client).generate(
                self.context, replace(self.request, input_ids=(99,)), forbidden
            ):
                pass
        self.assertEqual(
            len(await self.client.call("read_events", self.key, "main")), 1
        )

    async def test_checkpoint_association_is_independent_and_fenced(self):
        self.ledger_process.terminate()
        self.ledger_process.wait(timeout=5)
        await self.start_service("--checkpoint-dir", str(self.root))
        final = (await self.finish())[0]
        commit_id = final["meta_info"]["durable_session"]["commit_id"]
        commit = await self.client.call("get_commit", self.key, commit_id)
        self.assertEqual(
            await self.client.call("read_checkpoints", self.key, commit_id), ()
        )
        identity = prefix_identity(
            tenant_id=self.key.tenant_id,
            model_identity=commit.request.model_identity,
            tokens=(10, 20, 30),
            checkpoint_boundary=2,
        )
        catalog = FileBoundaryArtifacts(self.root)
        state = catalog.put(identity, "a" * 64, "swa:0", b"snapshot")
        page = Dsv41PageBundleRef(
            "file",
            "b" * 64,
            "ns",
            "c" * 64,
            "page",
            "d" * 32,
            (Dsv41PageObject("c2", "object", 64, "e" * 64),),
        )
        checkpoint = BoundaryCheckpoint(
            "checkpoint-1",
            commit_id,
            identity,
            2,
            3,
            2,
            "a" * 64,
            ("swa:0",),
            (state,),
            ResumeMode.BOUNDARY_RESTORE,
            2,
            (page,),
            0,
            tp_rank=0,
            tp_size=2,
        )
        with self.assertRaises(LeaseConflict):
            await self.client.call(
                "publish_checkpoint", self.key, checkpoint, attempt_id="stale"
            )
        wrong_prefix = "f" * 64
        wrong_state = catalog.put(wrong_prefix, "a" * 64, "swa:0", b"snapshot")
        with self.assertRaises(VersionConflict):
            await self.client.call(
                "publish_checkpoint",
                self.key,
                replace(
                    checkpoint,
                    prefix_identity=wrong_prefix,
                    component_refs=(wrong_state,),
                ),
                attempt_id=commit.attempt_id,
            )
        for _ in range(2):
            await self.client.call(
                "publish_checkpoint", self.key, checkpoint, attempt_id=commit.attempt_id
            )
        with closing(sqlite3.connect(self.database)) as connection:
            published_at, rank_publication_until = connection.execute(
                "SELECT published_at, rank_publication_until FROM boundary_checkpoints"
            ).fetchone()
        self.assertEqual(
            rank_publication_until, published_at + CHECKPOINT_PUBLISH_TIMEOUT_SECONDS
        )
        peer_fingerprint = "f" * 64
        peer = replace(
            checkpoint,
            checkpoint_id="checkpoint-2",
            compatibility_fingerprint=peer_fingerprint,
            component_refs=(catalog.put(identity, peer_fingerprint, "swa:0", b"peer"),),
            tp_rank=1,
        )
        await self.client.call(
            "publish_checkpoint", self.key, peer, attempt_id=commit.attempt_id
        )
        self.ledger_process.kill()
        self.ledger_process.wait(timeout=5)
        await self.start_service("--checkpoint-dir", str(self.root))
        self.assertEqual(
            await self.client.call("read_checkpoints", self.key, commit_id),
            (checkpoint, peer),
        )
        lease = await self.client.call(
            "acquire_writer",
            self.key,
            "main",
            "restorer",
            expected_head_version=1,
            lease_seconds=30,
        )
        pending = await self.client.call(
            "begin_turn",
            lease,
            replace(
                self.request, turn_id="turn2", idempotency_key="key2", input_ids=(40,)
            ),
            expected_head_version=1,
            attempt_id="restore-attempt",
        )
        attempt = CheckpointAttempt.from_admission(pending)
        source, cursor = await self.client.call(
            "lookup_restore_checkpoint",
            attempt,
            "a" * 64,
            2,
        )
        self.assertIsNone(cursor)
        self.assertEqual(source.commit, commit)
        self.assertEqual(source.tokens, (10, 20, 30))
        self.assertEqual(source.checkpoints, (checkpoint,))
        self.assertEqual(source.lease_deadline, lease.deadline)
        self.assertEqual(catalog.read(identity, "a" * 64, state), b"snapshot")
        self.assertIsNone(catalog.read("e" * 64, "a" * 64, state))
        (catalog.root / state.locator).write_bytes(b"snapshot"[::-1])
        self.assertIsNone(catalog.read(identity, "a" * 64, state))
        self.assertEqual(
            await self.client.call("read_history", self.key, "main"), (10, 20, 30)
        )
        await self.client.call("close_session", self.key)
        with self.assertRaises(SessionClosed):
            await self.client.call("lookup_restore_checkpoint", attempt, "a" * 64, 2)
        with self.assertRaises(SessionClosed):
            await self.client.call(
                "publish_checkpoint", self.key, checkpoint, attempt_id=commit.attempt_id
            )

    async def test_gc_file_scan_allows_state_reads(self):
        catalog = FileBoundaryArtifacts(self.root)
        prefix, layout, data = "a" * 64, "b" * 64, b"snapshot"
        ref = catalog.put(prefix, layout, "swa:0", data)
        files = catalog._files

        def scan_with_reader():
            with catalog.read_lease() as acquired:
                self.assertTrue(acquired)
                self.assertEqual(catalog.read(prefix, layout, ref), data)
                yield from files()

        with patch.object(catalog, "_files", scan_with_reader):
            usage = _collect(self.database, RetentionPolicy(), catalog)
        self.assertEqual(usage, {"orphan_bytes": len(data), "staging_bytes": 0})

    async def test_gc_rechecks_publication_roots_and_respects_read_leases(self):
        self.ledger_process.terminate()
        self.ledger_process.wait(timeout=5)
        await self.start_service(
            "--checkpoint-dir",
            str(self.root),
            "--retention-grace-seconds",
            "0.4",
            "--gc-interval-seconds",
            "0.025",
            "--checkpoint-max-count",
            "1",
            "--checkpoint-max-bytes",
            "128",
        )
        final = (await self.finish())[0]
        commit_id = final["meta_info"]["durable_session"]["commit_id"]
        commit = await self.client.call("get_commit", self.key, commit_id)
        identity = prefix_identity(
            tenant_id=self.key.tenant_id,
            model_identity=commit.request.model_identity,
            tokens=(10, 20, 30),
            checkpoint_boundary=2,
        )
        catalog = FileBoundaryArtifacts(self.root)
        layout = "a" * 64
        data = b"snapshot"
        state = catalog.put(identity, layout, "swa:0", data)
        published_file = catalog.root / state.locator
        orphan = catalog.put(identity, layout, "swa:1", b"orphan")
        orphan_file = catalog.root / orphan.locator
        temporary_upload = orphan_file.with_name(".state-interrupted")
        temporary_upload.write_bytes(b"partial bytes")

        async def wait_for(predicate):
            async with asyncio.timeout(5):
                while not await predicate():
                    await asyncio.sleep(0.01)

        async def orphans_marked():
            usage = await self.client.call("retention_usage")
            return usage["orphan_bytes"] == state.size_bytes + orphan.size_bytes

        await wait_for(orphans_marked)
        page = Dsv41PageBundleRef(
            "file",
            "compatible",
            "ns",
            "plan",
            "page",
            "generation",
            (Dsv41PageObject("c2", "object", 64, "e" * 64),),
        )
        checkpoint = BoundaryCheckpoint(
            "checkpoint",
            commit_id,
            identity,
            2,
            3,
            2,
            layout,
            ("swa:0",),
            (state,),
            ResumeMode.BOUNDARY_RESTORE,
            2,
            (page,),
            0,
            0,
            1,
        )
        with catalog.publication():
            catalog.check_upload_budget((state,), 128)
            oversized = catalog.reference(identity, layout, "swa:2", b"x" * 120)
            with self.assertRaises(CheckpointQuotaExceeded):
                catalog.check_upload_budget((oversized,), 128)
            self.assertFalse((catalog.root / oversized.locator).exists())
            self.assertEqual(
                await self.client.call("check_checkpoint_quota", self.key, checkpoint),
                128,
            )
            catalog.write(identity, layout, state, data)
            await asyncio.sleep(0.5)
            self.assertTrue(orphan_file.is_file())
            await self.client.call(
                "publish_checkpoint", self.key, checkpoint, attempt_id=commit.attempt_id
            )

        async def orphan_removed():
            return not orphan_file.exists() and not temporary_upload.exists()

        await wait_for(orphan_removed)
        self.assertTrue(published_file.is_file())

        async def reference_expired():
            usage = await self.client.call("retention_usage")
            return (
                usage["checkpoint_count"] == 0 and usage["required_history_bytes"] == 0
            )

        async with asyncio.timeout(5):
            while True:
                with catalog.read_lease() as acquired:
                    if acquired:
                        await self.client.call("close_session", self.key)
                        await wait_for(reference_expired)
                        self.assertEqual(catalog.read(identity, layout, state), data)
                        break
                await asyncio.sleep(0.01)

        async def published_file_removed():
            return not published_file.exists()

        await wait_for(published_file_removed)

    async def test_provisional_stream_is_uncommitted_and_close_releases_inference(self):
        active = []

        async def infer(input_ids, attempt):
            active.append("running")
            try:
                yield {
                    "text": "part",
                    "output_ids": [30],
                    "meta_info": {"finish_reason": None},
                }
                await asyncio.Event().wait()
            finally:
                active.clear()

        outputs = DurableSessionCoordinator(self.client).generate(
            self.context, self.request, infer, incremental=True
        )
        first = await anext(outputs)
        self.assertFalse(first["meta_info"]["durable_session"]["durable"])
        self.assertEqual(await self.client.call("read_history", self.key, "main"), ())
        await outputs.aclose()
        self.assertEqual(active, [])
        self.assertIsNone(
            (await self.client.call("get_head", self.key, "main")).lease_owner
        )
        self.assertIsNone(
            (await self.client.call("get_turn", self.key, "main", "key1")).receipt
        )
        await self.finish()

    async def test_cancel_blocked_inference_releases_the_writer(self):
        entered, stopped = asyncio.Event(), asyncio.Event()

        async def infer(input_ids, attempt):
            try:
                entered.set()
                await asyncio.Event().wait()
                yield
            finally:
                stopped.set()

        async def consume():
            async for _ in DurableSessionCoordinator(self.client).generate(
                self.context, self.request, infer
            ):
                pass

        task = asyncio.create_task(consume())
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stopped.is_set())
        self.assertIsNone(
            (await self.client.call("get_head", self.key, "main")).lease_owner
        )
        self.assertEqual(await self.client.call("read_history", self.key, "main"), ())

    async def test_cancellation_before_writer_reply_releases_the_acquired_epoch(self):
        """A cancelled request can already own a writer lease at the ledger."""
        real = self.client
        acquired, reply = asyncio.Event(), asyncio.Event()

        class DelayedAcquireReply:
            async def call(inner, method, *args, **kwargs):
                result = await real.call(method, *args, **kwargs)
                if method == "acquire_writer":
                    acquired.set()
                    await reply.wait()
                return result

        async def forbidden(input_ids, attempt):
            self.fail("Cancelled admission started inference")
            yield

        outputs = DurableSessionCoordinator(DelayedAcquireReply()).generate(
            self.context, self.request, forbidden
        )
        async with aclosing(outputs):
            task = asyncio.create_task(anext(outputs))
            try:
                await asyncio.wait_for(acquired.wait(), 2)
                held = await self.client.call("get_head", self.key, "main")
                self.assertIsNotNone(held.lease_owner)
                task.cancel()
                reply.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
            finally:
                reply.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        head = await self.client.call("get_head", self.key, "main")
        self.assertIsNone(head.lease_owner)
        self.assertGreater(head.writer_epoch, held.writer_epoch)
        self.assertEqual(await self.client.call("read_history", self.key, "main"), ())
        await self.finish()

    async def test_lost_writer_reply_releases_the_acquired_epoch(self):
        """Retry can acquire a writer when the prior acquisition reply was lost."""
        real = self.client

        class LostAcquireReply:
            async def call(inner, method, *args, **kwargs):
                result = await real.call(method, *args, **kwargs)
                if method == "acquire_writer":
                    raise StoreUnavailable("Reply lost after acquiring the writer")
                return result

        async def forbidden(input_ids, attempt):
            self.fail("Unconfirmed admission started inference")
            yield

        async with aclosing(
            DurableSessionCoordinator(LostAcquireReply()).generate(
                self.context, self.request, forbidden
            )
        ) as outputs:
            with self.assertRaisesRegex(StoreUnavailable, "Reply lost"):
                await anext(outputs)
        head = await self.client.call("get_head", self.key, "main")
        self.assertIsNone(head.lease_owner)
        self.assertEqual(head.head_version, 0)
        await self.finish()

    async def test_lost_writer_reply_preserves_a_successor(self):
        real = self.client

        class LostReplyAfterTakeover:
            async def call(inner, method, *args, **kwargs):
                result = await real.call(method, *args, **kwargs)
                if method == "acquire_writer":
                    await real.call("release_writer", result)
                    await real.call("acquire_writer", *args[:2], "successor", **kwargs)
                    raise StoreUnavailable("Reply lost after writer takeover")
                return result

        async def forbidden(input_ids, attempt):
            self.fail("Unconfirmed admission started inference")
            yield

        async with aclosing(
            DurableSessionCoordinator(LostReplyAfterTakeover()).generate(
                self.context, self.request, forbidden
            )
        ) as outputs:
            with self.assertRaisesRegex(StoreUnavailable, "Reply lost"):
                await anext(outputs)
        head = await self.client.call("get_head", self.key, "main")
        self.assertEqual(head.lease_owner, "successor")
        self.assertEqual(head.head_version, 0)

    async def test_incremental_and_cumulative_streams_commit_the_same_tokens(self):
        for incremental in (True, False):
            with self.subTest(incremental=incremental):
                key = (
                    await self.client.call(
                        "create_session", "tenant", f"stream-{incremental}"
                    )
                ).key

                async def infer(input_ids, attempt):
                    yield {
                        "text": "a",
                        "output_ids": [30],
                        "meta_info": {"finish_reason": None},
                    }
                    yield {
                        "text": "b" if incremental else "ab",
                        "output_ids": [31] if incremental else [30, 31],
                        "meta_info": {"finish_reason": {"type": "stop", "matched": 31}},
                    }

                outputs = [
                    item
                    async for item in DurableSessionCoordinator(self.client).generate(
                        replace(self.context, key=key),
                        self.request,
                        infer,
                        incremental=incremental,
                    )
                ]
                receipt = outputs[-1]["meta_info"]["durable_session"]
                commit = await self.client.call("get_commit", key, receipt["commit_id"])
                self.assertEqual(commit.result.output_ids, (30, 31))
                self.assertEqual(commit.result.output_text, "ab")
                self.assertEqual(
                    json.loads(commit.result.metadata_json)["finish_reason"]["matched"],
                    31,
                )
                self.assertTrue(receipt["durable"])

    async def test_turn_is_not_acknowledged_until_commit_rpc_returns(self):
        entered, allow = asyncio.Event(), asyncio.Event()
        real = self.client

        class SlowCommit:
            async def call(inner, method, *args, **kwargs):
                if method == "commit_turn":
                    entered.set()
                    await allow.wait()
                return await real.call(method, *args, **kwargs)

        async def infer(input_ids, attempt):
            yield {
                "text": "done",
                "output_ids": [30],
                "meta_info": {"finish_reason": {"type": "stop"}},
            }

        task = asyncio.create_task(
            anext(
                DurableSessionCoordinator(SlowCommit()).generate(
                    self.context, self.request, infer
                )
            )
        )
        await asyncio.wait_for(entered.wait(), 2)
        self.assertFalse(task.done())
        self.assertEqual(await self.client.call("read_history", self.key, "main"), ())
        allow.set()
        self.assertTrue((await task)["meta_info"]["durable_session"]["durable"])

    async def test_lost_commit_reply_is_resolved_by_the_same_key(self):
        real = self.client

        class LostReply:
            async def call(inner, method, *args, **kwargs):
                result = await real.call(method, *args, **kwargs)
                if method == "commit_turn":
                    raise StoreUnavailable("Reply lost after durable commit")
                return result

        async def infer(input_ids, attempt):
            yield {
                "text": "saved",
                "output_ids": [30],
                "meta_info": {"finish_reason": {"type": "stop"}},
            }

        with self.assertRaises(StoreUnavailable):
            async for _ in DurableSessionCoordinator(LostReply()).generate(
                self.context, self.request, infer
            ):
                pass

        async def forbidden(input_ids, attempt):
            raise AssertionError("Already committed")
            yield

        outputs = [
            item
            async for item in DurableSessionCoordinator(self.client).generate(
                self.context, self.request, forbidden
            )
        ]
        self.assertEqual(outputs[0]["text"], "saved")
        self.assertEqual(
            len(await self.client.call("read_events", self.key, "main")), 1
        )

    async def test_renewal_failure_closes_blocked_inference(self):
        real = self.client
        stopped = asyncio.Event()

        class FailedRenewal:
            async def call(inner, method, *args, **kwargs):
                if method == "renew_writer":
                    raise StoreUnavailable("Renewal transport failure")
                return await real.call(method, *args, **kwargs)

        async def infer(input_ids, attempt):
            try:
                await asyncio.Event().wait()
                yield
            finally:
                stopped.set()

        with self.assertRaises(StoreUnavailable):
            async with asyncio.timeout(5):
                async for _ in DurableSessionCoordinator(
                    FailedRenewal(), lease_seconds=3
                ).generate(self.context, self.request, infer):
                    pass
        self.assertTrue(stopped.is_set())
        self.assertIsNone(
            (await self.client.call("get_head", self.key, "main")).lease_owner
        )
        self.assertEqual(await self.client.call("read_history", self.key, "main"), ())

    async def test_service_failure_and_invalid_rpc_fail_without_success(self):
        with self.assertRaises(ValueError):
            await self.client.call("_conn")
        self.ledger_process.kill()  # Fault injection; cleanup remains graceful.
        self.ledger_process.wait(timeout=5)
        with self.assertRaises(StoreUnavailable):
            await self.finish()

    async def test_incomplete_or_aborted_output_never_advances_history(self):
        for output in (
            {"output_ids": [99], "meta_info": {"finish_reason": {"type": "abort"}}},
            {"text": "missing IDs", "meta_info": {"finish_reason": {"type": "stop"}}},
            {"output_ids": [99], "meta_info": {"finish_reason": None}},
        ):
            with self.subTest(output=output):
                closed = []

                async def infer(input_ids, attempt):
                    try:
                        yield output
                    finally:
                        closed.append(True)

                with self.assertRaises(ValueError):
                    async for _ in DurableSessionCoordinator(self.client).generate(
                        self.context, self.request, infer
                    ):
                        pass
                self.assertEqual(closed, [True])
                self.assertEqual(
                    await self.client.call("read_history", self.key, "main"), ()
                )
                self.assertEqual(
                    await self.client.call("read_events", self.key, "main"), ()
                )
                self.assertIsNone(
                    (await self.client.call("get_head", self.key, "main")).lease_owner
                )
        await self.finish()

    async def test_second_owner_cannot_replace_a_live_socket_or_database(self):
        result = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-m",
                "sglang.srt.session.durable_service",
                "--database",
                str(self.database),
                "--socket",
                str(self.root / "other.sock"),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(
            (await self.client.call("health"))["pid"], self.ledger_process.pid
        )

    async def test_close_during_inference_cannot_publish_a_late_result(self):
        async def infer(input_ids, attempt):
            await self.client.call("close_session", self.key)
            yield {
                "text": "late",
                "output_ids": [99],
                "meta_info": {"finish_reason": {"type": "stop"}},
            }

        with self.assertRaises(SessionClosed):
            async for _ in DurableSessionCoordinator(self.client).generate(
                self.context, self.request, infer
            ):
                pass
        manifest = await self.client.call("get_session", self.key)
        self.assertIsNotNone(manifest.tombstoned_at)


class InferenceBoundary:
    """Replace only inference; the HTTP adapter, IPC and SQLite remain real."""

    tokenizer = None
    model_config = SimpleNamespace(vocab_size=1000)

    def __init__(self, finish_type="stop"):
        self.inputs = []
        self.checkpoint_attempts = []
        self.active = set()
        self.rooms = []
        self.finish_type = finish_type

    async def generate_request(self, request, raw_request):
        request.normalize_batch_and_arguments()
        self.inputs.append(
            (request.rid, tuple(request.input_ids), request.session_params)
        )
        self.checkpoint_attempts.append(request.durable_checkpoint_attempt)
        self.rooms.append(request.bootstrap_room)
        self.active.add(request.rid)
        try:
            if request.stream:
                yield {
                    "text": "a",
                    "output_ids": [7],
                    "meta_info": {"finish_reason": None},
                }
            yield {
                "text": "b" if request.stream else "ab",
                "output_ids": [8] if request.stream else [7, 8],
                "meta_info": {
                    "finish_reason": {"type": self.finish_type},
                    "prompt_tokens": len(request.input_ids),
                    "completion_tokens": 2,
                },
            }
        finally:
            self.active.remove(request.rid)


class TestDurableAPI(LedgerFixture):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from sglang.srt.runtime_context import get_context
        from sglang.srt.session.durable_api import create_durable_router

        scope = get_context().override_server_args(
            durable_session_store_socket=str(self.socket),
            durable_session_model_identity="checkpoint-digest-and-recipe",
            durable_session_tenant_id="http-tenant",
            incremental_streaming_output=True,
        )
        scope.install()
        self.addCleanup(scope.restore)
        self.manager = InferenceBoundary()
        app = FastAPI()
        app.include_router(create_durable_router(lambda: self.manager))
        self.http = TestClient(app)
        self.http.__enter__()
        self.addCleanup(self.http.__exit__, None, None, None)
        response = self.http.post("/v1/durable/sessions", json={"session_id": "s1"})
        self.assertEqual(response.status_code, 200, response.text)
        self.http_key = response.json()["key"]
        self.body = {
            "session_id": "s1",
            "incarnation_id": self.http_key["incarnation_id"],
            "turn_id": "t1",
            "idempotency_key": "k1",
            "expected_head_version": 0,
            "input_ids": [10, 20],
            "sampling_params": {"max_new_tokens": 2, "temperature": 0},
        }

    async def test_required_history_quota_returns_insufficient_storage(self):
        self.ledger_process.terminate()
        self.ledger_process.wait(timeout=5)
        await self.start_service("--required-history-max-bytes", "0")
        response = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(response.status_code, 507, response.text)
        self.assertIn("quota", response.json()["detail"])
        response = self.http.get("/v1/durable/sessions/s1?include_tokens=true")
        self.assertEqual(response.json()["head"]["head_version"], 0)
        self.assertEqual(response.json()["token_ids"], [])

    async def test_http_turn_replay_receipt_and_tenant_scope(self):
        response = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(response.status_code, 200, response.text)
        first = response.json()
        self.assertTrue(first["meta_info"]["durable_session"]["durable"])
        retry = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(
            retry.json()["meta_info"]["durable_session"],
            first["meta_info"]["durable_session"],
        )
        old_rid = self.manager.inputs[0][0]
        # A fresh serving worker has none of the prior request/cache objects.
        self.manager = InferenceBoundary()
        next_body = {
            **self.body,
            "turn_id": "t2",
            "idempotency_key": "k2",
            "expected_head_version": 1,
            "input_ids": [40],
        }
        next_response = self.http.post("/v1/durable/generate", json=next_body)
        self.assertEqual(next_response.status_code, 200, next_response.text)
        new_rid, actual_input, old_session = self.manager.inputs[0]
        self.assertNotEqual(old_rid, new_rid)
        self.assertEqual(actual_input, (10, 20, 7, 8, 40))
        self.assertIsNone(old_session)
        self.assertEqual(self.manager.active, set())
        stored = self.http.get("/v1/durable/sessions/s1?include_tokens=true").json()
        self.assertEqual(stored["token_ids"], [10, 20, 7, 8, 40, 7, 8])
        self.assertEqual(stored["session"]["key"]["tenant_id"], "http-tenant")
        self.assertEqual(stored["head"]["head_version"], 2)

    async def test_pd_prefill_reads_ledger_and_only_decode_commits(self):
        from fastapi import FastAPI
        from httpx import ASGITransport, AsyncClient

        from sglang.srt.runtime_context import get_disagg, get_serving
        from sglang.srt.session.durable_api import _call, create_durable_router

        prefill = InferenceBoundary(finish_type="length")
        prefill_app = FastAPI()
        prefill_app.include_router(create_durable_router(lambda: prefill))
        prefill_payloads = []

        async def run_prefill(peer, _session, attempt, replay_without_cache):
            self.assertEqual(peer.host, "prefill.local")
            self.assertFalse(replay_without_cache)
            payload = asdict(attempt)
            payload.update(payload.pop("key"))
            prefill_payloads.append(payload)
            calls = []

            async def receive(serving, method, *args, **kwargs):
                calls.append(method)
                return await _call(serving, method, *args, **kwargs)

            with (
                get_disagg().override(disaggregation_mode="prefill"),
                patch("sglang.srt.session.durable_api._call", side_effect=receive),
            ):
                async with AsyncClient(
                    transport=ASGITransport(app=prefill_app),
                    base_url="http://prefill.local",
                ) as client:
                    stale = await client.post(
                        "/v1/durable/prefill",
                        json={**payload, "attempt_id": "superseded"},
                    )
                    self.assertEqual(stale.status_code, 409, stale.text)
                    response = await client.post("/v1/durable/prefill", json=payload)
                    self.assertEqual(response.status_code, 204, response.text)
                    self.assertEqual(
                        calls,
                        [
                            "read_prefill_input",
                            "read_prefill_input",
                            "validate_restore_attempt",
                        ],
                    )
                    self.assertIsNone(
                        (
                            await self.client.call(
                                "get_turn",
                                attempt.key,
                                attempt.branch_id,
                                attempt.idempotency_key,
                            )
                        ).receipt
                    )

        with (
            get_disagg().override(disaggregation_mode="decode"),
            get_serving().override(
                durable_session_prefill_url="http://prefill.local:3000"
            ),
            patch.object(DurablePrefillPeer, "_prefill", run_prefill),
        ):
            first = self.http.post("/v1/durable/generate", json=self.body)
            retry = self.http.post("/v1/durable/generate", json=self.body)
            second = self.http.post(
                "/v1/durable/generate",
                json={
                    **self.body,
                    "turn_id": "t2",
                    "idempotency_key": "k2",
                    "expected_head_version": 1,
                    "input_ids": [50],
                },
            )
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(
            retry.json()["meta_info"]["durable_session"],
            first.json()["meta_info"]["durable_session"],
        )
        self.assertEqual(
            [item[1] for item in prefill.inputs], [(10, 20), (10, 20, 7, 8, 50)]
        )
        self.assertEqual(prefill.checkpoint_attempts, self.manager.checkpoint_attempts)
        self.assertEqual(prefill.rooms, self.manager.rooms)
        self.assertEqual(
            prefill.rooms,
            [prefill_room(attempt) for attempt in prefill.checkpoint_attempts],
        )
        self.assertEqual(len(set(prefill.rooms)), 2)
        self.assertEqual(len(prefill_payloads), 2)
        stored = self.http.get("/v1/durable/sessions/s1?include_tokens=true").json()
        self.assertEqual(stored["token_ids"], [10, 20, 7, 8, 50, 7, 8])
        self.assertEqual(stored["head"]["head_version"], 2)

    async def test_pd_prefill_rejects_a_branch_closed_after_input_read(self):
        """A close after the snapshot fences Prefill before it calls inference."""
        from sglang.srt.runtime_context import get_disagg, get_serving
        from sglang.srt.session.durable_api import GenerateTurn, _call, _facts

        key = (await self.client.call("get_current_session", "http-tenant", "s1")).key
        lease = await self.client.call(
            "acquire_writer",
            key,
            "main",
            "decode",
            expected_head_version=0,
            lease_seconds=60,
        )
        request, _ = _facts(GenerateTurn(**self.body), get_serving(), self.manager)
        admission = await self.client.call(
            "begin_turn", lease, request, expected_head_version=0, attempt_id="current"
        )
        payload = asdict(CheckpointAttempt.from_admission(admission))
        payload.update(payload.pop("key"))

        async def close_after_read(serving, method, *args, **kwargs):
            result = await _call(serving, method, *args, **kwargs)
            if method == "read_prefill_input":
                await self.client.call("close_branch", key, "main")
            return result

        with (
            get_disagg().override(disaggregation_mode="prefill"),
            patch("sglang.srt.session.durable_api._call", side_effect=close_after_read),
        ):
            response = self.http.post("/v1/durable/prefill", json=payload)
        self.assertEqual(response.status_code, 410, response.text)
        self.assertEqual(self.manager.inputs, [])

    async def test_pd_prefill_failure_leaves_turn_uncommitted(self):
        from sglang.srt.runtime_context import get_disagg, get_serving

        async def unavailable(*args):
            raise StoreUnavailable("Prefill offline")

        with (
            get_disagg().override(disaggregation_mode="decode"),
            get_serving().override(durable_session_prefill_url="http://prefill.local"),
            patch.object(DurablePrefillPeer, "_prefill", unavailable),
        ):
            result = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(result.status_code, 503, result.text)
        self.assertEqual(self.manager.active, set())
        stored = self.http.get("/v1/durable/sessions/s1?include_tokens=true").json()
        self.assertEqual(stored["token_ids"], [])
        self.assertEqual(stored["head"]["head_version"], 0)
        self.assertIsNone(stored["head"]["lease_owner"])

    async def test_pd_cache_miss_retries_in_a_fresh_epoch_and_room(self):
        from sglang.srt.runtime_context import get_disagg, get_serving

        prefill_attempts = []
        decode_salts = []

        class DecodeWithCacheMiss(InferenceBoundary):
            async def generate_request(self, request, raw_request):
                decode_salts.append(request.cache_salt)
                async with aclosing(
                    super().generate_request(request, raw_request)
                ) as outputs:
                    async for output in outputs:
                        if len(decode_salts) == 1:
                            yield {
                                "output_ids": [],
                                "meta_info": {
                                    "finish_reason": {
                                        "type": "abort",
                                        "err_type": PD_CACHE_MISS,
                                    }
                                },
                            }
                            return
                        yield output

        self.manager = DecodeWithCacheMiss()

        async def completed(_peer, _session, attempt, replay_without_cache):
            prefill_attempts.append((attempt, replay_without_cache))
            admission = await self.client.call(
                "get_turn", attempt.key, attempt.branch_id, attempt.idempotency_key
            )
            self.assertIsNone(admission.receipt)
            self.assertEqual(admission.attempt_id, attempt.attempt_id)

        with (
            get_disagg().override(disaggregation_mode="decode"),
            get_serving().override(durable_session_prefill_url="http://prefill.local"),
            patch.object(DurablePrefillPeer, "_prefill", completed),
        ):
            response = self.http.post("/v1/durable/generate", json=self.body)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["meta_info"]["durable_session"]["head_version"], 1
        )
        first, replay = self.manager.checkpoint_attempts
        self.assertEqual(prefill_attempts, [(first, False), (replay, True)])
        self.assertGreater(replay.writer_epoch, first.writer_epoch)
        self.assertNotEqual(prefill_room(first), prefill_room(replay))
        self.assertEqual(
            decode_salts,
            [first.key.tenant_id, pd_cache_salt(replay, replay_without_cache=True)],
        )
        self.assertEqual(self.manager.active, set())
        stored = self.http.get("/v1/durable/sessions/s1?include_tokens=true").json()
        self.assertEqual(stored["token_ids"], [10, 20, 7, 8])
        self.assertIsNone(stored["head"]["lease_owner"])

    async def test_http_only_supplies_checkpoint_admission_when_enabled(self):
        from sglang.srt.runtime_context import get_serving
        from sglang.srt.session.durable_types import SessionKey

        with get_serving().override(
            durable_session_checkpoint_dir=str(self.root / "artifacts")
        ):
            response = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(response.status_code, 200, response.text)
        key = SessionKey(**self.http_key)
        admission = await self.client.call("get_turn", key, "main", "k1")
        self.assertEqual(
            self.manager.checkpoint_attempts,
            [CheckpointAttempt.from_admission(admission)],
        )
        retry = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertEqual(len(self.manager.checkpoint_attempts), 1)

    async def test_http_checkpoint_inspection_identifies_published_tp_ranks(self):
        """Rank descriptors in different prefix namespaces form separate groups."""
        from sglang.srt.session.durable_types import SessionKey

        url = "/v1/durable/sessions/s1?include_checkpoints=true"
        self.assertEqual(self.http.get(url).json()["published_checkpoints"], [])
        response = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(response.status_code, 200, response.text)
        receipt = response.json()["meta_info"]["durable_session"]
        key = SessionKey(**self.http_key)
        commit = await self.client.call("get_commit", key, receipt["commit_id"])
        identity = prefix_identity(
            tenant_id=key.tenant_id,
            model_identity=commit.request.model_identity,
            tokens=commit.request.input_ids + commit.result.output_ids,
            checkpoint_boundary=2,
        )
        page = Dsv41PageBundleRef(
            "file",
            "b" * 64,
            "ns",
            "c" * 64,
            "page",
            "d" * 32,
            (Dsv41PageObject("c2", "object", 64, "e" * 64),),
        )
        catalog = FileBoundaryArtifacts(self.root)
        candidates = (
            ("checkpoint-1", 1, page),
            ("different-namespace", 0, replace(page, namespace="other")),
            ("checkpoint-0", 0, page),
        )
        expected = {}
        for number, (checkpoint_id, rank, descriptor) in enumerate(candidates):
            fingerprint = str(number) * 64
            state = catalog.put(identity, fingerprint, "swa:0", b"snapshot")
            checkpoint = BoundaryCheckpoint(
                checkpoint_id,
                commit.commit_id,
                identity,
                2,
                commit.logical_committed_len,
                2,
                fingerprint,
                ("swa:0",),
                (state,),
                ResumeMode.BOUNDARY_RESTORE,
                2,
                (descriptor,),
                state_start=0,
                tp_rank=rank,
                tp_size=2,
            )
            await self.client.call(
                "publish_checkpoint", key, checkpoint, attempt_id=commit.attempt_id
            )
            expected[checkpoint_id] = (rank, 2, checkpoint_id == "checkpoint-0")
            if checkpoint_id == "checkpoint-0":
                expected["checkpoint-1"] = (1, 2, True)
            inspected = self.http.get(url)
            self.assertEqual(inspected.status_code, 200, inspected.text)
            self.assertEqual(
                {
                    part["checkpoint_id"]: (
                        part["tp_rank"],
                        part["tp_size"],
                        part["complete_rank_set"],
                    )
                    for part in inspected.json()["published_checkpoints"]
                },
                expected,
            )

    async def test_http_schema_rejects_ambiguous_or_unsupported_input(self):
        for changes, status in (
            ({"tenant_id": "other"}, 422),
            ({"session_params": {"id": "old"}}, 422),
            ({"text": "unrecorded input"}, 422),
            ({"image_data": "url"}, 422),
            ({"input_ids": [True]}, 422),
            ({"input_mode": "full"}, 422),
            ({"sampling_params": {"n": 2}}, 400),
            ({"sampling_params": {"temperature": False}}, 400),
            ({"sampling_params": {"is_normalized": True}}, 400),
            ({"sampling_params": {"misspelled_parameter": 1}}, 400),
        ):
            with self.subTest(changes=changes):
                response = self.http.post(
                    "/v1/durable/generate", json={**self.body, **changes}
                )
                self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(self.manager.inputs, [])
        self.assertEqual(
            self.http.get("/v1/durable/sessions/s1").json()["head"]["head_version"], 0
        )

    async def test_http_stream_acknowledges_only_the_final_chunk(self):
        response = self.http.post(
            "/v1/durable/generate", json={**self.body, "stream": True}
        )
        self.assertEqual(response.status_code, 200, response.text)
        chunks = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        self.assertEqual(
            [chunk["meta_info"]["durable_session"]["durable"] for chunk in chunks],
            [False, True],
        )
        self.assertEqual(self.manager.active, set())
        retry = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(retry.json()["text"], "ab")
        self.assertEqual(retry.json()["output_ids"], [7, 8])

    async def test_disabled_or_incompatible_server_cannot_claim_recovery(self):
        from sglang.srt.runtime_context import get_disagg, get_serving

        for changes, expected in (
            ({"durable_session_store_socket": None}, 404),
            ({"durable_session_model_identity": None}, 503),
            ({"allow_auto_truncate": True}, 400),
            ({"disaggregation_mode": "decode"}, 400),
        ):
            with (
                self.subTest(changes=changes),
                (
                    get_disagg() if "disaggregation_mode" in changes else get_serving()
                ).override(**changes),
            ):
                response = self.http.post("/v1/durable/generate", json=self.body)
                self.assertEqual(response.status_code, expected, response.text)
        self.assertEqual(self.manager.inputs, [])

    async def test_http_close_rejects_old_turn_and_preserves_tool_facts(self):
        event_body = {
            "incarnation_id": self.body["incarnation_id"],
            "idempotency_key": "tool-result",
            "kind": "tool_complete",
            "payload": {"tool_call_id": "tool1", "result": "done"},
        }
        first = self.http.post("/v1/durable/sessions/s1/events", json=event_body)
        retry = self.http.post("/v1/durable/sessions/s1/events", json=event_body)
        self.assertEqual(first.json(), retry.json())
        self.assertEqual(first.json()["kind"], "tool_complete")
        closed = self.http.post(
            "/v1/durable/sessions/s1/close",
            json={"incarnation_id": self.body["incarnation_id"]},
        )
        self.assertEqual(closed.status_code, 200)
        rejected = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(rejected.status_code, 410, rejected.text)

    async def test_http_fork_replays_parent_history_after_parent_closes(self):
        path = "/v1/durable/sessions/s1"
        scope = {"incarnation_id": self.body["incarnation_id"]}
        child = "research/child"
        event = self.http.post(
            path + "/events",
            json={
                **scope,
                "idempotency_key": "tool-result",
                "kind": "tool_complete",
                "payload": {"tool_call_id": "tool1", "result": "done"},
            },
        )
        self.assertEqual(event.status_code, 200, event.text)
        first = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(first.status_code, 200, first.text)
        parent_id = first.json()["meta_info"]["durable_session"]["commit_id"]
        fork = {
            **scope,
            "branch_id": child,
            "source_branch_id": "main",
            "source_commit_id": parent_id,
        }
        created = self.http.post(path + "/branches", json=fork)
        self.assertEqual(created.status_code, 200, created.text)
        self.assertEqual(created.json()["fork_commit_id"], parent_id)

        closed = self.http.post(path + "/branches/main/close", json=scope)
        self.assertEqual(closed.status_code, 200, closed.text)
        rejected = self.http.post("/v1/durable/generate", json=self.body)
        self.assertEqual(rejected.status_code, 410, rejected.text)
        events = self.http.get(
            path + "/events",
            params={"branch_id": child, "through_commit_id": parent_id},
        )
        self.assertEqual(events.status_code, 200, events.text)
        self.assertEqual(events.json()["events"][0], event.json())
        unknown = self.http.get(
            path + "/events",
            params={"branch_id": child, "through_commit_id": "missing"},
        )
        self.assertEqual(unknown.status_code, 404, unknown.text)

        response = self.http.post(
            "/v1/durable/generate",
            json={**self.body, "branch_id": child, "input_ids": [30]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        receipt = response.json()["meta_info"]["durable_session"]
        self.assertEqual(receipt["head_version"], 1)
        self.assertEqual(self.manager.inputs[-1][1], (10, 20, 7, 8, 30))
        stored = self.http.get(
            path, params={"branch_id": child, "include_tokens": True}
        )
        self.assertEqual(stored.status_code, 200, stored.text)
        self.assertEqual(stored.json()["token_ids"], [10, 20, 7, 8, 30, 7, 8])
        self.assertEqual(len(self.manager.inputs), 2)
        closed_child = self.http.post(f"{path}/branches/{child}/close", json=scope)
        self.assertEqual(closed_child.status_code, 200, closed_child.text)
        self.assertEqual(
            self.http.get(path, params={"branch_id": child}).status_code, 410
        )

    async def test_weight_mutations_are_refused_before_touching_active_requests(self):
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        methods = (
            (TokenizerManager.update_weights_from_disk, (None,)),
            (TokenizerControlMixin.update_weights_from_tensor, (None,)),
            (TokenizerControlMixin.update_weights_from_distributed, (None,)),
            (TokenizerControlMixin.update_weights_from_ipc, (None,)),
            (TokenizerControlMixin.plugin_weight_update, (None,)),
            (TokenizerControlMixin._weight_update_session_replies, (None, None)),
            (TokenizerControlMixin.update_weight_version, (None,)),
        )
        for method, args in methods:
            with (
                self.subTest(method=method.__name__),
                self.assertRaisesRegex(ValueError, "immutable weights"),
            ):
                await method(object(), *args)

        from sglang.srt.runtime_context import get_serving

        class ReachedExistingPipeline(Exception):
            pass

        class ExistingPipeline:
            def auto_create_handle_loop(self):
                raise ReachedExistingPipeline

        with get_serving().override(durable_session_store_socket=None):
            with self.assertRaises(ReachedExistingPipeline):
                await TokenizerManager.update_weights_from_disk(
                    ExistingPipeline(), None
                )


if __name__ == "__main__":
    unittest.main()
