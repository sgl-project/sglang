"""CUDA C1/C2 pages must survive D2H, File storage and H2D byte-for-byte.

This uses the real low-ratio device pools and the same HostPool assembler as
serving, without loading model weights. Nonzero, permuted page offsets and a
poisoned destination distinguish a physical restore from a logical anchor hit.
"""

import hashlib
import json
import tempfile
import unittest
import weakref
from array import array
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic, time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.dsv4_storage_namespace import dsv4_namespaced_extra_config
from sglang.srt.mem_cache.dsv41_decode_storage import build_decode_storage_pool_plan
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _dsv4_low_ratio_entries,
)
from sglang.srt.mem_cache.kv.storage import ResumeUnits
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.multimodal.transport.memory_pool import (
    stream_wait_value32,
    stream_write_value32,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts
from sglang.srt.session.checkpoint_codec import CheckpointSpan
from sglang.srt.session.checkpoint_publisher import Dsv41CheckpointPublisher
from sglang.srt.session.checkpoint_restore import (
    Dsv41CheckpointRestorer,
    RestoreStatus,
    _RestoreTask,
    _StagedRestore,
)
from sglang.srt.session.dsv41_checkpoint_codec import Dsv41CheckpointCodec
from sglang.srt.session.durable_types import CheckpointAttempt, TurnRequest, TurnResult
from sglang.srt.session.sqlite_store import SQLiteSessionStore
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-large")

PAGE_SIZE = 256
FULL_SIZE = 6 * PAGE_SIZE
PERSISTENT_POOLS = (
    PoolName.DEEPSEEK_V4_C1,
    PoolName.DEEPSEEK_V4_C1_INDEXER,
    PoolName.DEEPSEEK_V4_C2,
    PoolName.DEEPSEEK_V4_C2_INDEXER,
)


def _indices(pages, device="cpu"):
    return torch.cat(
        [torch.arange(page * PAGE_SIZE, (page + 1) * PAGE_SIZE) for page in pages]
    ).to(device)


def _sha256(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()


@contextmanager
def _held_cuda_copy():
    """Queue a real GPU wait and always release it on a separate stream."""
    word = torch.zeros((), device="cuda", dtype=torch.int32)
    device = word.device.index
    torch.cuda.current_stream().synchronize()
    release = torch.cuda.Stream()

    def wait():
        stream_wait_value32(device, word.data_ptr(), 1, "checkpoint test")
        word.record_stream(torch.cuda.current_stream(device))

    try:
        yield wait
    finally:
        with torch.cuda.stream(release):
            stream_write_value32(device, word.data_ptr(), 1, "checkpoint test")
        release.synchronize()


@unittest.skipUnless(torch.cuda.is_available() and not is_hip(), "Requires CUDA")
class TestDSV41FilePoolRoundTrip(CustomTestCase):
    def setUp(self):
        super().setUp()
        context = get_context().override_server_args(
            model_path="dsv41-physical-pool-test",
            page_size=PAGE_SIZE,
            dsv4_attn_backend="flashmla",
            hicache_mem_layout="page_first",
        )
        context.install()
        self.addCleanup(context.restore)
        self.enterContext(get_parallel().override(attn_tp_rank=0))
        directory = tempfile.TemporaryDirectory(prefix="hicache_dsv41_gpu_pages_")
        self.addCleanup(directory.cleanup)
        storage = envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(directory.name)
        storage.__enter__()
        self.addCleanup(storage.__exit__, None, None, None)
        self.pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=2,
            swa_size=4 * PAGE_SIZE,
            c4_size=0,
            c128_size=0,
            c4_state_pool_size=0,
            c128_state_pool_size=0,
            page_size=PAGE_SIZE,
            swa_page_size=128,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=40,
            start_layer=0,
            end_layer=40,
            device="cuda",
            enable_memory_saver=False,
            compression_ratios=[0] * 2 + [2] * 18 + [1] * 20,
            kv_source_layers=(2, 8, 14, 20),
            full_size=FULL_SIZE,
            kv_layout=KVLayout.V4,
        )

    def _prepare_storage(self):
        self.backend = HiCacheFile(
            HiCacheStorageConfig(
                tp_rank=0,
                tp_size=1,
                pp_rank=0,
                pp_size=1,
                attn_cp_rank=0,
                attn_cp_size=1,
                is_mla_model=True,
                enable_storage_metrics=False,
                is_page_first_layout=True,
                model_name="dsv41-physical-pool-test",
                extra_config=dsv4_namespaced_extra_config(
                    self.pool,
                    PAGE_SIZE,
                    {
                        "enable_metadata_cache": False,
                        "max_size": 0,
                        "min_free_space": 0,
                        "dsv4_cache_namespace": {
                            "checkpoint_id": "dsv41-physical-test",
                            "compute_recipe": "flashmla-native-c1-c2",
                        },
                    },
                ),
            )
        )
        infos = {info.pool_name: info for info in self.pool.get_device_pool_infos()}
        self.entries = _dsv4_low_ratio_entries(self.pool, infos, PAGE_SIZE, 6, 40)
        self.assertEqual({entry.name for entry in self.entries}, set(PERSISTENT_POOLS))
        self.backend.register_mem_host_pool_v2(
            LogicalHostPool(6 * PAGE_SIZE, PAGE_SIZE), PoolName.KV
        )
        for entry in self.entries:
            self.backend.register_mem_host_pool_v2(entry.host_pool, entry.name)
        plan = build_decode_storage_pool_plan(
            self.pool,
            PAGE_SIZE,
            [
                SidecarPoolSpec(info.pool_name, info.indices_from_pool)
                for info in infos.values()
                if info.indices_from_pool == PoolName.KV
            ],
        )
        self.assertEqual(plan.pool_names, set(PERSISTENT_POOLS))
        self.backend.configure_persistent_pool_bundle(plan)
        self.plan = plan

    def _committed_pool_object_path(self, key, name):
        manifest = self.backend._persistent_bundle.decode_manifest(
            Path(self.backend._bundle_manifest_path(key)).read_bytes(), key
        )
        self.assertIsNotNone(manifest, "File did not publish a valid pool bundle")
        self.assertEqual(set(manifest["objects"]), set(map(str, PERSISTENT_POOLS)))
        path = Path(self.backend.file_path) / (
            self.backend._bundle_object_key(key, manifest, name) + ".bin"
        )
        raw = path.read_bytes()
        self.assertEqual(len(raw), manifest["objects"][str(name)]["size"])
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(), manifest["objects"][str(name)]["sha256"]
        )
        return path

    def _check_state_snapshot(
        self, store, admission, commit, tokens, prefix_staging, full_destination
    ):
        codec = Dsv41CheckpointCodec.for_pool(
            self.pool, retained_window=PAGE_SIZE, speculative=False
        )
        self.assertIsNotNone(codec)
        span = CheckpointSpan(2 * PAGE_SIZE + 1, 2 * PAGE_SIZE, 2 * PAGE_SIZE)
        source = ResumeUnits(
            unit_ids=torch.tensor([1], device="cuda"),
            token_start=PAGE_SIZE,
            token_boundary=2 * PAGE_SIZE,
        )
        destination = ResumeUnits(
            unit_ids=torch.tensor([3]),
            token_start=PAGE_SIZE,
            token_boundary=2 * PAGE_SIZE,
        )
        step_done = torch.cuda.Event()
        pages = codec.pages_per_unit
        base_stream = torch.cuda.current_stream()
        for layer, buffer in enumerate(codec.buffers):
            buffer.fill_(0xAA)
            buffer[pages].fill_(layer + 1)
            buffer[pages + 1].fill_(layer + 2)
        step_done.record(base_stream)
        read_stream = torch.cuda.Stream()
        capture_identity = {
            "tenant_id": commit.key.tenant_id,
            "model_identity": commit.request.model_identity,
            "materialized_tokens": tokens[: span.materialized_len],
        }
        with torch.cuda.stream(read_stream):
            snapshot = codec.freeze(
                span, source, completed=step_done, **capture_identity
            )
        self.assertIsNotNone(snapshot)
        # Reuse source pages as soon as the gather is complete. The staged
        # copy must survive source reuse even when its D2H is still in flight.
        base_stream.wait_event(snapshot.source_read)
        for buffer in codec.buffers:
            buffer[pages : 2 * pages].fill_(0xCC)
        snapshot.ready.synchronize()
        state_backend = FileBoundaryArtifacts(self.backend.file_path)
        altered = (tokens[0] + 1, *tokens[1:])
        self.assertIsNone(
            snapshot.prepare_artifacts(commit, altered, self.backend, state_backend)
        )
        checkpoint, _ = snapshot.prepare_artifacts(
            commit, tokens, self.backend, state_backend
        )
        self.assertIsNotNone(checkpoint)
        self._check_background_capture(
            store, admission, commit, tokens, codec, source, state_backend, checkpoint
        )
        [readback] = store.read_checkpoints(commit.key, commit.commit_id)

        def stage(manifest):
            return codec.stage_restore(
                manifest,
                commit,
                tokens,
                prefix_backend=self.backend,
                prefix_staging=prefix_staging,
                state_backend=state_backend,
            )

        staged = stage(readback)
        self.assertIsNotNone(staged)
        self.assertEqual(staged.layout, snapshot.layout)
        data = dict(staged.state)
        self.assertIsNone(
            stage(
                replace(
                    readback, prefix_pages=tuple(reversed(checkpoint.prefix_pages))
                ),
            )
        )
        missing = dict(data)
        missing.pop(next(iter(missing)))
        self.assertIsNone(codec.restore(staged.layout, destination, missing))
        controller = SimpleNamespace(
            storage_backend=self.backend,
            _persistent_storage_pool_plan=self.plan,
            io_backend="kernel",
            mem_pool_host=SimpleNamespace(
                anchor_entry=SimpleNamespace(host_pool=None),
                entry_map={entry.name: entry for entry in self.entries},
            ),
        )
        restorer = Dsv41CheckpointRestorer(
            controller=controller,
            storage=None,
            window="swa",
            codec=codec,
            client=None,
            artifacts=state_backend,
            tp_group=None,
        )
        try:
            copy = restorer._submit_copy(
                SimpleNamespace(state=staged, boundary=2 * PAGE_SIZE),
                prefix_staging[0].host_indices,
                full_destination,
                _indices([3], "cuda"),
            )
            copy.ready.synchronize()
            self.assertIsNotNone(copy.state)
        finally:
            restorer.close()
        for layer, buffer in enumerate(codec.buffers):
            self.assertTrue(torch.all(buffer[3 * pages] == layer + 1))
            self.assertTrue(torch.all(buffer[3 * pages + 1] == layer + 2))
            self.assertTrue(torch.all(buffer[pages : 2 * pages] == 0xCC))
            self.assertTrue(torch.all(buffer[2 * pages : 3 * pages] == 0xAA))

        self._check_restore_cancellation(
            controller, codec, state_backend, admission, checkpoint, staged
        )

        # Aligning a stale boundary down would label newer state as older.
        self.assertIsNone(codec.layout(CheckpointSpan(513, 513, 512), source))
        self.assertIsNone(codec.layout(CheckpointSpan(513, 513, 513), source))
        self.assertIsNone(
            Dsv41CheckpointCodec.for_pool(
                self.pool, retained_window=PAGE_SIZE, speculative=True
            )
        )
        evicted = ResumeUnits(
            unit_ids=torch.tensor([0], device="cuda"),
            token_start=source.token_start,
            token_boundary=source.token_boundary,
        )
        missing_state = codec.freeze(
            span, evicted, completed=step_done, **capture_identity
        )
        missing_state.ready.synchronize()
        self.assertIsNone(missing_state.export())
        removed = self._committed_pool_object_path(
            checkpoint.prefix_pages[-1].logical_key, PoolName.DEEPSEEK_V4_C2
        )
        original = removed.read_bytes()
        try:
            removed.unlink()
            self.assertIsNone(stage(readback))
        finally:
            removed.write_bytes(original)
        ref = checkpoint.component_refs[0]
        path = state_backend.root / ref.locator
        path.write_bytes(b"x" * ref.size_bytes)
        self.assertIsNone(stage(readback))
        self.assertEqual(store.read_history(commit.key, "main"), tokens)

    def _check_restore_cancellation(
        self, controller, codec, artifacts, admission, checkpoint, staged
    ):
        host_pool = LogicalHostPool(2 * PAGE_SIZE, PAGE_SIZE)
        controller.mem_pool_host.anchor_entry.host_pool = host_pool
        full = PagedTokenToKVPoolAllocator(
            2 * PAGE_SIZE, PAGE_SIZE, self.pool.dtype, "cuda", self.pool, False
        )
        window = PagedTokenToKVPoolAllocator(
            PAGE_SIZE, PAGE_SIZE, self.pool.dtype, "cuda", self.pool, False
        )
        pools = {"full": full, "window": window}
        storage = SimpleNamespace(
            owner="full",
            available_units=lambda name: pools[name].available_size(),
            take_units=lambda name, count: pools[name].alloc(count),
            release_taken=lambda name, ids: pools[name].free(ids),
            take_rows=lambda _: self.fail(
                "A canceled H2D must not reserve a request row"
            ),
        )
        restorer = Dsv41CheckpointRestorer(
            controller=controller,
            storage=storage,
            window="window",
            codec=codec,
            client=None,
            artifacts=artifacts,
            tp_group=None,
        )
        attempt = CheckpointAttempt.from_admission(admission)
        req = SimpleNamespace(
            cache_request_handle="aborted-restore",
            durable_checkpoint_attempt=attempt,
            durable_restore_pending=True,
            prefix_len=0,
        )
        host = host_pool.alloc(2 * PAGE_SIZE)
        transfers = self.plan.transfers()
        for transfer in transfers:
            transfer.host_indices = host
            transfer.keys = [page.logical_key for page in checkpoint.prefix_pages]
        self.assertTrue(codec.stage_prefix(checkpoint, self.backend, transfers))
        future = Future()
        future.set_result(_StagedRestore(attempt, checkpoint, staged, time() + 60))
        restorer._tasks[req.cache_request_handle] = _RestoreTask(
            future, monotonic() + 60, host
        )
        try:
            # Block the actual copy stream before it reads any leased pages.
            with _held_cuda_copy() as gate:
                with torch.cuda.stream(restorer.copy_stream):
                    gate()
                self.assertIs(restorer.poll(req, None), RestoreStatus.READY)
                self.assertIs(restorer.install(req, None), RestoreStatus.PENDING)
                copy = restorer._tasks[req.cache_request_handle].copy
                self.assertFalse(copy.ready.query())
                self.assertIsNotNone(copy.state)
                restorer.cancel(req)
                restorer.reap_cancelled()
                self.assertTrue(restorer.blocks_cache_reset())
                self.assertEqual(
                    restorer.reserved_tokens(), (2 * PAGE_SIZE, {"window": PAGE_SIZE})
                )
                self.assertIsNone(host_pool.alloc(PAGE_SIZE))
                self.assertIsNone(full.alloc(PAGE_SIZE))
                self.assertIsNone(window.alloc(PAGE_SIZE))
            copy.ready.synchronize()
            restorer.reap_cancelled()
            self.assertFalse(restorer.blocks_cache_reset())
            self.assertFalse(req.durable_restore_pending)
            self.assertEqual(req.prefix_len, 0)
            torch.testing.assert_close(host_pool.alloc(2 * PAGE_SIZE), host)
            torch.testing.assert_close(full.alloc(2 * PAGE_SIZE), copy.full)
            torch.testing.assert_close(window.alloc(PAGE_SIZE), copy.window)
        finally:
            restorer.close()

    def _check_background_capture(
        self, store, admission, commit, tokens, codec, source, state_backend, expected
    ):
        # The store remains on its owning test thread. The production RPC call
        # is the test double, while GPU gather, D2H and File puts run normally.
        head = store.get_head(commit.key, "main")
        turn = store.get_turn(commit.key, "main", admission.request.idempotency_key)
        published = []
        done = Event()

        async def call(method, *args, **kwargs):
            if method == "publish_checkpoint":
                published.append((args, kwargs))
                done.set()
                return
            return {
                "get_head": head,
                "get_turn": turn,
                "get_commit": commit,
                "read_history": tokens,
                "check_checkpoint_quota": None,
            }[method]

        def make_publisher(artifacts):
            return Dsv41CheckpointPublisher(
                controller=SimpleNamespace(
                    storage_backend=self.backend, write_policy="write_through"
                ),
                storage=SimpleNamespace(resume_units=lambda *args, **kwargs: source),
                window="swa",
                codec=codec,
                client=SimpleNamespace(call=call),
                artifacts=artifacts,
            )

        req = SimpleNamespace(
            durable_checkpoint_attempt=CheckpointAttempt.from_admission(admission),
            kv=SimpleNamespace(holds_kv=True),
            skip_radix_cache_insert=False,
            finished_reason=None,
            cache_salt=commit.key.tenant_id,
            extra_key=None,
            owned_kv_len=lambda: source.token_boundary,
            origin_input_ids=tokens[:-1],
            output_ids_through_stop=tokens[-1:],
        )
        with self.subTest("terminal snapshot publisher"):
            publisher = make_publisher(state_backend)
            try:
                pages = codec.pages_per_unit
                for layer, buffer in enumerate(codec.buffers):
                    buffer[pages].fill_(layer + 1)
                    buffer[pages + 1].fill_(layer + 2)
                publisher.capture(req, source.token_boundary + 1)
                self.assertFalse(publisher.busy())
                publisher.capture(req, source.token_boundary)
                for buffer in codec.buffers:
                    buffer[pages : 2 * pages].fill_(0xCC)
                self.assertTrue(done.wait(8), "publisher did not complete")
            finally:
                publisher.close()
            self.assertEqual(
                published, [((commit.key, expected), {"attempt_id": commit.attempt_id})]
            )
            args, kwargs = published[0]
            store.publish_checkpoint(*args, **kwargs)

        with self.subTest("cancel publisher during native D2H"):
            done.clear()
            self._check_d2h_cancellation(make_publisher(state_backend), req, codec)
            self.assertFalse(done.is_set())
        with self.subTest("cancel publisher during File upload"):
            aborted = FileBoundaryArtifacts(Path(self.backend.file_path) / "aborted")
            self._check_file_cancellation(make_publisher(aborted), req, aborted)
            self.assertFalse(done.is_set())

        self.assertEqual(len(published), 1)
        self.assertEqual(
            store.read_checkpoints(commit.key, commit.commit_id), (expected,)
        )

    def _check_d2h_cancellation(self, publisher, req, codec):
        original_freeze = codec.freeze
        original_copy = torch.Tensor.copy_
        dma = []
        pinned = []
        first_copy = True

        def track_freeze(*args, **kwargs):
            snapshot = original_freeze(*args, **kwargs)
            dma.append(snapshot.ready)
            pinned.extend(weakref.ref(payload) for payload in snapshot._payloads)
            return snapshot

        try:
            with ThreadPoolExecutor(max_workers=1) as finishing:
                with _held_cuda_copy() as wait:

                    def gated_copy(target, source, *args, **kwargs):
                        nonlocal first_copy
                        if first_copy and target.is_pinned() and source.is_cuda:
                            first_copy = False
                            wait()
                        return original_copy(target, source, *args, **kwargs)

                    with (
                        patch.object(codec, "freeze", track_freeze),
                        patch.object(torch.Tensor, "copy_", gated_copy),
                    ):
                        publisher.capture(req, req.owned_kv_len())
                    [event] = dma
                    self.assertFalse(first_copy)
                    self.assertFalse(event.query())
                    stopping = finishing.submit(publisher.close)
                    self.assertTrue(publisher._stop.wait(5))
                    self.assertFalse(stopping.done())
                    self.assertTrue(pinned)
                    self.assertTrue(
                        all(reference() is not None for reference in pinned)
                    )
                stopping.result(timeout=5)
                self.assertTrue(event.query())
                self.assertFalse(publisher.busy())
                self.assertTrue(all(reference() is None for reference in pinned))
        finally:
            publisher.close()

    def _check_file_cancellation(self, publisher, req, artifacts):
        original_write = artifacts.write
        body_written, finish_write = Event(), Event()

        def held_write(*args):
            original_write(*args)
            body_written.set()
            if not finish_write.wait(8):
                raise TimeoutError("Test did not release File write")

        try:
            with (
                ThreadPoolExecutor(max_workers=1) as finishing,
                patch.object(artifacts, "write", held_write),
            ):
                publisher.capture(req, req.owned_kv_len())
                try:
                    self.assertTrue(body_written.wait(8))
                    stopping = finishing.submit(publisher.close)
                    self.assertTrue(publisher._stop.wait(5))
                    self.assertFalse(stopping.done())
                finally:
                    finish_write.set()
                stopping.result(timeout=5)
            self.assertEqual(len(list(artifacts.root.rglob("*.bin"))), 1)
            self.assertFalse(publisher.busy())
        finally:
            publisher.close()

    def test_all_persistent_pages_round_trip_and_faults(self):
        self._prepare_storage()
        store = self.enterContext(
            SQLiteSessionStore(Path(self.backend.file_path) / "test-ledger.db")
        )
        session = store.create_session("snapshot-test", "physical-round-trip")
        lease = store.acquire_writer(
            session.key,
            "main",
            "test-worker",
            expected_head_version=0,
            lease_seconds=60,
        )
        prompt = tuple(range(2 * PAGE_SIZE))
        request = TurnRequest(
            "turn-1", "key-1", prompt, "weights@sha256:snapshot-test", "test"
        )
        admission = store.begin_turn(
            lease, request, expected_head_version=0, attempt_id="attempt"
        )
        receipt = store.commit_turn(
            lease, admission, TurnResult((7,), "saved", "length")
        )
        commit = store.get_commit(session.key, receipt.commit_id)
        tokens = store.read_history(session.key, "main")
        keys = get_storage_hash_str(
            RadixKey(array("q", prompt), cache_salt=session.key.tenant_id),
            page_size=PAGE_SIZE,
        )
        source_pages = [1, 3]
        destination_pages = [2, 4]
        host_source = _indices([4, 1])
        host_destination = _indices([3, 5])
        source_indices = _indices(source_pages, "cuda")
        destination_indices = _indices(destination_pages, "cuda")
        expected = {}
        for pool_id, entry in enumerate(self.entries):
            rows = []
            for layer_id, buffer in enumerate(entry.host_pool.device_buffers):
                raw = buffer.view(torch.uint8).reshape(buffer.shape[0], -1)
                pattern = torch.arange(raw.numel(), device="cuda", dtype=torch.int64)
                raw.copy_(
                    ((pattern + pool_id * 17 + layer_id * 31) % 251)
                    .to(torch.uint8)
                    .reshape_as(raw)
                )
                rows.append(raw[source_pages].clone())
            expected[entry.name] = rows
            entry.host_pool.backup_from_device_all_layer(
                entry.device_pool, host_source, source_indices, "kernel"
            )
        # File may read host memory only after the actual device copy completes.
        torch.cuda.synchronize()
        transfers = [
            PoolTransfer(name=name, keys=keys, host_indices=host_source)
            for name in (PoolName.KV, *PERSISTENT_POOLS)
        ]
        self.assertEqual(
            self.backend.batch_set_v2(transfers),
            {transfer.name: [True, True] for transfer in transfers},
        )
        pinned = self.backend.describe_persistent_prefix(keys)
        self.assertIsNotNone(pinned)
        records = []
        for entry in self.entries:
            host = entry.host_pool
            for page_id, key in enumerate(keys):
                wanted = torch.cat([rows[page_id] for rows in expected[entry.name]])
                actual = host.get_data_page(host_source[page_id * PAGE_SIZE])
                torch.testing.assert_close(actual, wanted.cpu(), rtol=0, atol=0)
                path = self._committed_pool_object_path(key, entry.name)
                self.assertEqual(path.read_bytes(), wanted.cpu().numpy().tobytes())
                records.append(
                    {
                        "pool": str(entry.name),
                        "page": page_id,
                        "bytes": wanted.numel(),
                        "sha256": _sha256(wanted),
                    }
                )
            # Clear L2 and poison every device page before restore.
            host.kv_buffer.fill_(0xC7)
            for buffer in host.device_buffers:
                buffer.view(torch.uint8).fill_(0xA5)
        query = self.backend.batch_exists_v2(keys, transfers[1:])
        self.assertEqual(query.kv_hit_pages, 2)
        self.assertEqual(query.restorable_prefix_pages, [1, 2])
        restored = [
            PoolTransfer(name=t.name, keys=keys, host_indices=host_destination)
            for t in transfers
        ]
        # Drop latest pointers during the read. The receipt pins the exact
        # generation through File -> host -> another GPU page.
        paths = [Path(self.backend._bundle_manifest_path(key)) for key in keys]
        manifests = [path.read_bytes() for path in paths]
        for path in paths:
            path.unlink()
        try:
            self.assertEqual(self.backend.batch_exists_v2(keys).kv_hit_pages, 0)
            self.assertEqual(
                self.backend.read_persistent_pages(pinned, restored[1:]),
                {name: [True, True] for name in PERSISTENT_POOLS},
            )
        finally:
            for path, manifest in zip(paths, manifests, strict=True):
                path.write_bytes(manifest)
        for entry in self.entries:
            host = entry.host_pool
            for layer_id in range(host.layer_num):
                host.load_to_device_per_layer(
                    entry.device_pool,
                    host_destination.cuda(),
                    destination_indices,
                    layer_id,
                    "kernel",
                )
        torch.cuda.synchronize()
        for entry in self.entries:
            for layer_id, buffer in enumerate(entry.host_pool.device_buffers):
                raw = buffer.view(torch.uint8).reshape(buffer.shape[0], -1)
                torch.testing.assert_close(
                    raw[destination_pages],
                    expected[entry.name][layer_id],
                    rtol=0,
                    atol=0,
                )
                self.assertTrue(torch.all(raw[0] == 0xA5))
                self.assertTrue(torch.all(raw[5] == 0xA5))
        self._check_state_snapshot(
            store, admission, commit, tokens, restored[1:], destination_indices
        )
        # The fused CUDA indexer objects include the required scale bytes.
        for name in (PoolName.DEEPSEEK_V4_C1_INDEXER, PoolName.DEEPSEEK_V4_C2_INDEXER):
            path = self._committed_pool_object_path(keys[1], name)
            saved = path.read_bytes()
            try:
                path.unlink()
                # Keys-only queries also require the complete committed bundle.
                self.assertEqual(self.backend.batch_exists_v2(keys).kv_hit_pages, 1)
                query = self.backend.batch_exists_v2(keys, transfers[1:])
                self.assertEqual(query.kv_hit_pages, 1)
                self.assertEqual(query.restorable_prefix_pages, [1])
                path.write_bytes(saved)
                self.assertEqual(
                    self.backend.batch_exists_v2(keys, transfers[1:]).kv_hit_pages, 2
                )
                path.write_bytes(saved[:-1])
                for entry in self.entries:
                    entry.host_pool.kv_buffer.fill_(0xC7)
                self.assertEqual(
                    self.backend.batch_get_v2(restored[1:]),
                    {pool_name: [True, False] for pool_name in PERSISTENT_POOLS},
                )
                for entry in self.entries:
                    bad = entry.host_pool.get_data_page(host_destination[PAGE_SIZE])
                    self.assertTrue(torch.all(bad == 0xC7))
            finally:
                path.write_bytes(saved)
        print(
            "[DSV41 physical round trip] "
            + json.dumps(
                {
                    "cuda_device": torch.cuda.current_device(),
                    "layout": self.pool.pd_kv_layout(),
                    "pools": records,
                    "missing_scale_fallbacks": 2,
                    "short_reads_rejected": 2,
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
