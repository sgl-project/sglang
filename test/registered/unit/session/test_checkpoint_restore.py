"""Checkpoint staging ownership and restore agreement without model weights."""

import asyncio
import tempfile
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from threading import Event
from time import monotonic, time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode_hicache_mixin import (
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts, prefix_identity
from sglang.srt.session.checkpoint_publisher import Dsv41CheckpointPublisher
from sglang.srt.session.checkpoint_restore import (
    Dsv41CheckpointRestorer,
    RestoreStatus,
    _DeviceCopy,
    _RestoreTask,
)
from sglang.srt.session.dsv41_checkpoint_codec import (
    Dsv41CheckpointCodec,
    FrozenDsv41State,
    _page_keys,
)
from sglang.srt.session.durable_pd import prefill_room
from sglang.srt.session.durable_pd_fence import (
    DurableDecodeFence,
    DurableReceiveGatedKVReceiver,
)
from sglang.srt.session.durable_types import (
    CheckpointAttempt,
    LeaseConflict,
    ResumeMode,
    SessionKey,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _restore_fixture(group=None, *, staged_prefix=True):
    returned = []
    # Exercise the production lifecycle while replacing CUDA and File.
    restorer = object.__new__(Dsv41CheckpointRestorer)
    restorer.host_pool = SimpleNamespace(
        available_size=lambda: 512, free=returned.append
    )
    restorer.tp_group = group
    restorer._tasks = {}
    restorer._retired = []
    restorer._cancelled_metadata = []
    req = SimpleNamespace(
        cache_request_handle="request",
        durable_restore_pending=True,
        durable_checkpoint_attempt="attempt",
        prefix_len=0,
    )
    future = Future()
    host_indices = "staging" if staged_prefix else None
    restorer._tasks[req.cache_request_handle] = _RestoreTask(
        future, monotonic() + 60, host_indices
    )
    ready = SimpleNamespace(
        attempt=req.durable_checkpoint_attempt,
        checkpoint=SimpleNamespace(
            commit_id="committed-turn",
            checkpoint_id="checkpoint",
            prefix_domain=("file", "namespace", "weights", "plan"),
            tp_size=2,
            state_start=256,
        ),
        state=SimpleNamespace(layout=SimpleNamespace(swa_start=256)),
        boundary=512,
        lease_deadline=time() + 60,
    )
    return restorer, req, future, returned, ready


def _test_rank_agreement(rank, path):
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=Path(path).as_uri(),
        timeout=timedelta(seconds=15),
    )
    try:
        group = dist.group.WORLD
        restore, req, future, freed, staged = _restore_fixture(group)
        future.set_result(staged if rank == 0 else None)
        assert restore.poll(req, None) is RestoreStatus.MISS
        assert not freed
        restore.reap_cancelled()
        assert freed == ["staging"]
        assert not restore.busy()

        restore, req, future, freed, staged = _restore_fixture(group)
        if rank == 0:
            future.set_exception(LeaseConflict("The writer epoch changed"))
        else:
            assert future.set_running_or_notify_cancel()
        assert restore.poll(req, None) is RestoreStatus.FENCED
        restore.reap_cancelled()
        assert not freed
        if rank == 1:
            future.set_result(staged)
        restore.reap_cancelled()
        assert freed == ["staging"]
        assert not restore.busy()

        restore, req, future, freed, staged = _restore_fixture(
            group, staged_prefix=False
        )
        staged.checkpoint.commit_id = f"commit-{rank}"
        future.set_result(staged)
        assert restore.poll(req, None) is RestoreStatus.MISS
        assert not freed

        # A complete ledger group is selected per-rank. Different groups at
        # the same commit and boundary must miss before any pages are reserved.
        for field, other in (
            ("prefix_domain", ("file", "other-namespace", "weights", "plan")),
            ("state_start", 384),
            ("tp_size", None),
        ):
            restore, req, future, freed, staged = _restore_fixture(
                group, staged_prefix=False
            )
            if rank == 1:
                setattr(staged.checkpoint, field, other)
            future.set_result(staged)
            reserved = []
            restore.host_pool.alloc = lambda size: reserved.append(size) or "staging"
            restore._executor = SimpleNamespace(submit=lambda *args: future)
            status = restore.poll(req, None)
            assert status is RestoreStatus.MISS, (field, rank, status)
            assert not req.durable_restore_pending
            assert not reserved and not freed and not restore.busy()

        restore, req, future, freed, staged = _restore_fixture(
            group, staged_prefix=False
        )
        restore.host_pool.alloc = lambda size: "staging" if rank == 0 else None
        future.set_result(staged)
        assert restore.poll(req, None) is RestoreStatus.MISS
        assert freed == (["staging"] if rank == 0 else [])

        restore, req, future, freed, staged = _restore_fixture(
            group, staged_prefix=False
        )
        future.set_result(staged)
        available = 512 if rank == 0 else 256
        restore.host_pool.available_size = lambda: available
        restore.host_pool.alloc = lambda size: "staging" if available >= size else None
        restore._executor = SimpleNamespace(submit=lambda *args: future)

        def evict_host(count):
            nonlocal available
            assert count == 256
            dist.barrier(group=group)
            available += count

        assert (
            restore.poll(req, SimpleNamespace(evict_host=evict_host))
            is RestoreStatus.PENDING
        )
        restore.cancel(req)
        restore.reap_cancelled()
        assert freed == ["staging"]
        assert not restore.busy()

        for failing_phase in ("allocation", "copy", "fence", "row", "reclaim"):
            restore, req, future, freed, staged = _restore_fixture(group)
            future.set_result(staged)
            assert restore.poll(req, None) is RestoreStatus.READY
            reservations = []
            copies = []
            refuses = failing_phase == "allocation" and rank == 1
            has_capacity = failing_phase != "reclaim" or rank == 0
            restore.window = "window"
            restore.storage = SimpleNamespace(
                owner="full",
                requests=SimpleNamespace(write=lambda index, values: None),
                available_units=lambda pool: 512 if has_capacity else 0,
                take_units=lambda pool, size: (
                    pool if has_capacity and not refuses else None
                ),
                take_rows=lambda count: (
                    None if failing_phase == "row" and rank == 1 else [17]
                ),
                bind_window=lambda *args: None,
                unbind_window=lambda *args: None,
                release_rows=lambda rows: reservations.append(rows[0]),
                release_taken=lambda pool, indices: reservations.append(pool),
            )

            def reclaim(target):
                nonlocal has_capacity
                assert target.num_tokens == 512 and target.window_num_tokens == {
                    "window": 256
                }
                dist.barrier(group=group)
                has_capacity = True

            def copy(*args):
                copies.append(True)
                return _DeviceCopy(
                    torch.arange(512),
                    torch.arange(256),
                    None,
                    None if failing_phase == "copy" and rank == 1 else object(),
                    SimpleNamespace(query=lambda: True),
                )

            def validate(*args):
                result = Future()
                result.set_result(
                    None if failing_phase == "fence" and rank == 1 else time() + 60
                )
                return result

            restore._submit_copy = copy
            restore._executor = SimpleNamespace(submit=validate)
            initial = restore.install(req, SimpleNamespace(evict_until=reclaim))
            if failing_phase == "allocation":
                assert initial is RestoreStatus.MISS
            else:
                assert initial is RestoreStatus.PENDING
                if failing_phase == "reclaim":
                    restore.cancel(req)
                elif failing_phase == "copy":
                    assert restore.poll(req, None) is RestoreStatus.MISS
                else:
                    assert restore.poll(req, None) is RestoreStatus.PENDING
                    if failing_phase == "fence":
                        assert restore.poll(req, None) is RestoreStatus.FENCED
                    else:
                        req.extra_key = None
                        assert restore.poll(req, None) is RestoreStatus.READY
                        tree = SimpleNamespace(root_node_handle=lambda key: None)
                        assert restore.install(req, tree) is RestoreStatus.MISS
            restore.reap_cancelled()
            assert req.prefix_len == 0
            assert not req.durable_restore_pending
            assert freed == ["staging"]
            allocated_row = failing_phase == "row" and rank == 0
            assert reservations == (
                ([] if refuses else ["window", "full"])
                if not allocated_row
                else [17, "window", "full"]
            )
            assert copies == ([] if failing_phase == "allocation" else [True])

        for failure in ("row", "window", None):
            _test_private_install(group, rank, failure)
    finally:
        dist.destroy_process_group()


def _test_private_install(group, rank, failure):
    """One rank can fail after writing a private window mapping."""
    restore, req, future, freed, staged = _restore_fixture(group)
    future.set_result(staged)
    validation = Future()
    validation.set_result(time() + 60)
    full, window = torch.arange(1, 513), torch.arange(1, 257)
    copy = _DeviceCopy(
        full, window, None, object(), SimpleNamespace(query=lambda: True)
    )
    restore._tasks[req.cache_request_handle] = replace(
        restore._tasks[req.cache_request_handle], copy=copy, validation=validation
    )
    allocator = object.__new__(SWATokenToKVPoolAllocator)
    mapping = torch.zeros(514, dtype=torch.int64)
    mapping[-1] = 902
    allocator.full_to_swa_index_mapping = mapping
    staged_rows, reservations = {}, []

    def write_row(index, tokens):
        if rank == 1 and failure == "row":
            raise RuntimeError("Request table write failed on rank 1")
        row, _ = index
        staged_rows[row] = tokens.clone()

    def release_rows(rows):
        for row in rows:
            staged_rows.pop(row, None)
            reservations.append(row)

    def release_taken(pool, indices):
        assert not torch.any(mapping[full]), "Clear staged mappings before recycling pages"
        reservations.append(pool)

    storage = StaticKVStorage(SimpleNamespace(write=write_row), allocator)
    original_bind = storage.bind_window

    def bind_with_failure(*args):
        original_bind(*args)
        if rank == 1 and failure == "window":
            raise RuntimeError("Window binding failed on rank 1 after writing")

    storage.take_rows = lambda count: [17]
    storage.release_rows = release_rows
    storage.bind_window = bind_with_failure
    storage.release_taken = release_taken
    restore.window = "window"
    restore.storage = storage
    req.extra_key = None
    req.kv = SimpleNamespace(
        req_pool_idx=None,
        clear_tree_prefix=lambda: None,
        set_row_len=lambda length: None,
        set_evicted_seqlen=lambda pool, length: None,
    )
    assert restore.poll(req, None) is RestoreStatus.READY
    outcome = restore.install(req, SimpleNamespace(root_node_handle=lambda key: 7))
    assert not req.durable_restore_pending and not restore.busy()
    assert freed == ["staging"] and mapping[-1] == 902
    if failure is None:
        assert outcome is RestoreStatus.READY, f"rank {rank} returned {outcome.name}"
        assert req.prefix_len == 512 and req.kv.req_pool_idx == 17 and req.last_node == 7
        assert torch.equal(staged_rows[17], full.to(torch.int32))
        assert torch.equal(mapping[full[256:]], window)
        assert not reservations
    else:
        assert outcome is RestoreStatus.MISS, f"rank {rank} returned {outcome.name}"
        assert req.prefix_len == 0 and req.kv.req_pool_idx is None
        assert not staged_rows and not torch.any(mapping[full])
        assert reservations == [17, "window", storage.owner]


class TestCheckpointRestore(CustomTestCase):
    def test_restore_selects_compatible_storage_domain_before_staging(self):
        """An unreadable newer storage domain must not hide a usable checkpoint."""
        restore = object.__new__(Dsv41CheckpointRestorer)
        current = ("file", "current", "recipe", "plan")
        other = ("file", "old", "recipe", "plan")
        restore.backend = SimpleNamespace(persistent_page_domain=lambda: current)
        restore.artifacts = None

        def checkpoint(identifier, domain):
            return SimpleNamespace(
                checkpoint_id=identifier, checkpoint_boundary=2, prefix_domain=domain
            )

        incompatible = checkpoint("first", other)
        compatible = checkpoint("second", current)
        state = SimpleNamespace(layout=SimpleNamespace(swa_start=0))
        restore.codec = SimpleNamespace(
            fingerprint="fixture", stage_state=lambda *_: state
        )

        def source(*checkpoints):
            return SimpleNamespace(
                checkpoints=checkpoints,
                commit="turn",
                tokens=(1, 2),
                lease_deadline=time() + 60,
            )

        for responses, expected in (
            ([(source(incompatible, compatible), None)], compatible),
            ([(source(incompatible), "latest"), (source(compatible), None)], compatible),
            ([(source(incompatible), None)], None),
        ):
            with self.subTest(responses=len(responses), expected=expected):
                restore.client = SimpleNamespace(call=AsyncMock(side_effect=responses))
                result = asyncio.run(
                    restore._find_checkpoint("attempt", (1, 2, 3), 2, monotonic() + 60)
                )
                self.assertIs(result.checkpoint if result else None, expected)

    def test_invalid_frozen_state_skips_publication_wait(self):
        """A completed copy with unmapped SWA rows cannot become publishable."""
        copied = Event()
        snapshot = FrozenDsv41State(
            layout=None,
            prefix_identity="prefix",
            source_read=None,
            ready=SimpleNamespace(synchronize=copied.set, query=copied.is_set),
            _valid=torch.tensor(False),
            _payloads=(),
        )
        attempt = CheckpointAttempt(
            SessionKey("tenant", "session", "incarnation"),
            "main",
            "turn",
            1,
            "attempt",
            "model",
            None,
        )
        publisher = object.__new__(Dsv41CheckpointPublisher)
        publisher._stop = Event()
        publisher.client = SimpleNamespace(
            call=AsyncMock(side_effect=LeaseConflict("Writer was released"))
        )
        publisher._publish(snapshot, attempt)
        self.assertTrue(copied.is_set())
        self.assertIsNone(snapshot.export())
        publisher.client.call.assert_not_awaited()

    def test_confirmed_fence_during_either_read_prevents_replay(self):
        """Revocation while reading metadata or pages can't fall back to replay."""
        with ThreadPoolExecutor(max_workers=1) as executor:
            for read_pages in (False, True):
                with self.subTest(read_pages=read_pages):
                    restore, req, _, freed, staged = _restore_fixture(
                        staged_prefix=read_pages
                    )
                    restore.client = SimpleNamespace(
                        call=AsyncMock(side_effect=LeaseConflict("Writer replaced"))
                    )
                    restore.codec = SimpleNamespace(
                        fingerprint="fixture", stage_prefix=lambda *args: True
                    )
                    if read_pages:
                        restore.backend = object()
                        restore.plan = SimpleNamespace(transfers=list)
                        staged.checkpoint.prefix_pages = ()
                        result = executor.submit(
                            restore._read_components, staged, "staging"
                        )
                        ledger_method = "validate_restore_attempt"
                    else:
                        result = executor.submit(
                            restore._read_state,
                            req.durable_checkpoint_attempt,
                            (1, 2),
                            1,
                            monotonic() + 60,
                        )
                        ledger_method = "lookup_restore_checkpoint"
                    result.exception(timeout=5)
                    self.assertEqual(
                        restore.client.call.await_args.args[0], ledger_method
                    )
                    key = req.cache_request_handle
                    restore._tasks[key] = replace(
                        restore._tasks[key], future=result, deadline=monotonic() - 1
                    )
                    self.assertIs(restore.poll(req, None), RestoreStatus.FENCED)
                    self.assertFalse(req.durable_restore_pending)
                    restore.reap_cancelled()
                    self.assertEqual(freed, ["staging"] if read_pages else [])

    def test_missing_or_corrupt_private_state_skips_prefix_hashing(self):
        codec = object.__new__(Dsv41CheckpointCodec)
        codec.pool = SimpleNamespace(page_size=2, compression_ratios=(2,))
        codec.retained_window = 2
        codec.swa = SimpleNamespace(
            buffer_info=SimpleNamespace(page_slots=2, page_bytes=5), layer_ids=(0,)
        )
        codec.fingerprint = "a" * 64
        codec.tp_rank, codec.tp_size = 0, 1
        tokens, payload = (1, 2), b"state"
        commit = SimpleNamespace(
            key=SessionKey("tenant", "session", "incarnation"),
            request=SimpleNamespace(model_identity="model"),
            commit_id="turn",
            logical_committed_len=len(tokens),
        )
        prefix = prefix_identity(
            tenant_id=commit.key.tenant_id,
            model_identity=commit.request.model_identity,
            tokens=tokens,
            checkpoint_boundary=len(tokens),
        )
        with tempfile.TemporaryDirectory() as directory:
            artifacts = FileBoundaryArtifacts(directory)
            ref = artifacts.reference(prefix, codec.fingerprint, "swa:0", payload)
            checkpoint = SimpleNamespace(
                checkpoint_boundary=2,
                resume_mode=ResumeMode.BOUNDARY_RESTORE,
                commit_id=commit.commit_id,
                logical_committed_len=2,
                materialized_len=2,
                page_size=2,
                compatibility_fingerprint=codec.fingerprint,
                tp_rank=0,
                tp_size=1,
                state_start=0,
                component_refs=(ref,),
                prefix_identity=prefix,
                prefix_pages=[
                    SimpleNamespace(logical_key=key)
                    for key in _page_keys(commit, tokens, 2, 2)
                ],
            )
            with patch(
                "sglang.srt.session.dsv41_checkpoint_codec._page_keys",
                wraps=_page_keys,
            ) as hash_pages:
                self.assertIsNone(
                    codec.stage_state(checkpoint, commit, tokens, artifacts)
                )
                hash_pages.assert_not_called()
                artifacts.put(prefix, codec.fingerprint, "swa:0", payload)
                staged = codec.stage_state(checkpoint, commit, tokens, artifacts)
                self.assertEqual(staged.state, (("swa:0", payload),))
                self.assertIsNone(
                    codec.stage_state(checkpoint, commit, (1, 3), artifacts)
                )
                wrong_prefix = "b" * 64
                wrong_ref = artifacts.put(
                    wrong_prefix, codec.fingerprint, "swa:0", payload
                )
                wrong_checkpoint = SimpleNamespace(
                    **{
                        **vars(checkpoint),
                        "prefix_identity": wrong_prefix,
                        "component_refs": (wrong_ref,),
                    }
                )
                self.assertIsNone(
                    codec.stage_state(wrong_checkpoint, commit, tokens, artifacts)
                )
                hash_pages.reset_mock()
                (artifacts.root / ref.locator).write_bytes(b"stale")
                self.assertIsNone(
                    codec.stage_state(checkpoint, commit, tokens, artifacts)
                )
                hash_pages.assert_not_called()

    def test_pending_restore_does_not_block_another_within_the_limit(self):
        started, release = Event(), Event()
        controller = SimpleNamespace(
            storage_backend=object(),
            _persistent_storage_pool_plan=None,
            mem_pool_host=SimpleNamespace(anchor_entry=SimpleNamespace(host_pool=None)),
        )
        with patch("sglang.srt.session.checkpoint_restore.torch.cuda.Stream"):
            restorer = Dsv41CheckpointRestorer(
                controller=controller,
                storage=None,
                window=None,
                codec=SimpleNamespace(pool=SimpleNamespace(device="cuda")),
                client=None,
                artifacts=None,
                tp_group=None,
            )

        def request(name):
            return SimpleNamespace(
                durable_checkpoint_attempt=SimpleNamespace(
                    parent_commit_id="parent", key=SessionKey("tenant", name, "inc")
                ),
                cache_request_handle=name,
                cache_salt="tenant",
                extra_key=None,
                finished=lambda: False,
                kv=SimpleNamespace(holds_kv=False),
                output_ids=[],
                origin_input_ids=[1, 2],
                _compute_max_prefix_len=lambda length: length - 1,
            )

        def read_state(attempt, *_):
            if attempt.key.session_id == "first":
                started.set()
                if not release.wait(timeout=10):
                    raise TimeoutError("First lookup was never released")
            return attempt.key.session_id

        first, second, extra = map(request, ("first", "second", "extra"))
        try:
            with patch.object(restorer, "_read_state", side_effect=read_state):
                self.assertTrue(restorer.begin(first))
                self.assertTrue(started.wait(timeout=5))
                restorer.cancel(first)
                self.assertTrue(restorer.begin(second))
                self.assertTrue(restorer.begin(extra))
                self.assertIs(restorer.poll(extra, None), RestoreStatus.MISS)
                self.assertEqual(
                    restorer._tasks["second"].future.result(timeout=5), "second"
                )
                self.assertTrue(restorer.busy())
        finally:
            release.set()
            restorer.close()

    def test_cancellation_holds_staging_until_io_ack(self):
        restorer, req, future, freed, staged = _restore_fixture()
        self.assertTrue(future.set_running_or_notify_cancel())
        self.assertIs(restorer.poll(req, None), RestoreStatus.PENDING)
        restorer.cancel(req)
        self.assertFalse(req.durable_restore_pending)
        self.assertTrue(restorer.blocks_cache_reset())
        restorer.reap_cancelled()
        self.assertEqual(freed, [])
        future.set_result(staged)
        restorer.reap_cancelled()
        self.assertEqual(freed, ["staging"])
        self.assertFalse(restorer.blocks_cache_reset())
        restorer.cancel(req)
        self.assertEqual(freed, ["staging"])

    def test_copy_expires_even_when_admission_cannot_poll_the_request(self):
        restore, req, future, freed, staged = _restore_fixture()
        future.set_result(staged)
        complete = False
        full, window = torch.empty(512), torch.empty(256)
        copy = _DeviceCopy(
            full, window, None, object(), SimpleNamespace(query=lambda: complete)
        )
        restore.window = "window"
        restore.storage = SimpleNamespace(
            owner="full",
            release_taken=lambda name, indices: freed.append((name, indices.numel())),
        )
        restore._tasks[req.cache_request_handle] = _RestoreTask(
            future, monotonic() - 1, "staging", copy
        )
        restore.reap_cancelled()
        self.assertTrue(restore.has_retired_staging())
        self.assertEqual(restore.reserved_tokens(), (512, {"window": 256}))
        self.assertEqual(freed, [])

        complete = True
        restore.reap_cancelled()
        self.assertEqual(freed, ["staging", ("window", 256), ("full", 512)])
        self.assertFalse(restore.blocks_cache_reset())
        self.assertIs(restore.poll(req, None), RestoreStatus.MISS)
        self.assertFalse(req.durable_restore_pending)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Requires Gloo")
    def test_one_rank_miss_rolls_back_every_rank(self):
        """Restore staging and request-table writes require all-rank agreement."""
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _test_rank_agreement,
                args=(str(Path(directory) / "group"),),
                nprocs=2,
            )


class TestDurableDecodeFence(CustomTestCase):
    def test_native_receive_and_h2d_must_both_finish_before_checking_epoch(self):
        attempt = CheckpointAttempt(
            SessionKey("tenant", "session", "incarnation"),
            "main",
            "turn",
            3,
            "attempt",
            "model",
            "parent",
        )
        validation = Future()
        transport = SimpleNamespace(outcome=KVPoll.Transferring)
        request = SimpleNamespace(
            req=SimpleNamespace(
                durable_checkpoint_attempt=attempt, bootstrap_room=prefill_room(attempt)
            ),
            kv_receiver=SimpleNamespace(poll=lambda: transport.outcome),
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            durable_receive_validation=None,
            durable_receive_failed=False,
        )
        fence = object.__new__(DurableDecodeFence)
        fence._worker = SimpleNamespace(submit=lambda _, expected: validation)
        poller = DurableReceiveGatedKVReceiver(
            request, HiCacheRestoreGatedKVReceiver(request), fence
        )
        self.assertEqual(poller.poll(), KVPoll.Transferring)
        self.assertIsNone(request.durable_receive_validation)
        transport.outcome = KVPoll.Success
        self.assertEqual(poller.poll(), KVPoll.Transferring)
        self.assertIsNone(request.durable_receive_validation)
        request.hicache_restore_status = HiCacheRestoreResult.READY
        self.assertEqual(poller.poll(), KVPoll.Transferring)
        self.assertIs(request.durable_receive_validation.deadline, validation)
        validation.set_result(time() + 20)
        self.assertEqual(poller.poll(), KVPoll.Success)
        request.req.bootstrap_room += 1
        self.assertEqual(poller.poll(), KVPoll.Failed)
        self.assertTrue(request.durable_receive_failed)

        request.req.bootstrap_room = prefill_room(attempt)
        request.durable_receive_validation = None
        validation = Future()
        self.assertEqual(poller.poll(), KVPoll.Transferring)
        validation.set_exception(LeaseConflict("revoked while receiving KV"))
        self.assertEqual(poller.poll(), KVPoll.Failed)


if __name__ == "__main__":
    unittest.main()
