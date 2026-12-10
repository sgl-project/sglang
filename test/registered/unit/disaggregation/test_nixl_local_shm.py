"""Completion and bounds contracts for same-node HiSparse writes."""

import os
import socket
import sys
import tempfile
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.nixl.local_shm import (
    LocalShmExport,
    LocalShmMapping,
    LocalShmPeer,
    LocalShmTransfer,
    build_copy_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLocalShm(CustomTestCase):
    def handle(self, error=None):
        owner = LocalShmMapping.__new__(LocalShmMapping)
        owner.pending = set()
        owner._lock = threading.RLock()
        owner.gpu_id = 0
        event = Mock()
        event.query.return_value = False
        notify = Mock()
        handle = LocalShmTransfer(owner, event, object(), notify, error)
        owner.pending.add(handle)
        return handle

    def test_completion_notifies_once(self):
        handle = self.handle()
        self.assertEqual(handle.poll(), "PROC")
        handle.notify.assert_not_called()
        self.assertIn(handle, handle.owner.pending)
        handle.event.query.return_value = True
        # The reaper must not take over a healthy worker's notification.
        handle.owner.reap_abandoned()
        handle.notify.assert_not_called()
        self.assertIn(handle, handle.owner.pending)
        self.assertEqual(handle.poll(), "DONE")
        self.assertEqual(handle.poll(), "DONE")
        handle.notify.assert_called_once()
        self.assertFalse(handle.owner.pending)

    def test_partial_submit_error_still_waits_for_dma(self):
        handle = self.handle(RuntimeError("submission failed"))
        self.assertEqual(handle.poll(), "PROC")
        self.assertIn(handle, handle.owner.pending)
        handle.event.query.return_value = True
        self.assertEqual(handle.poll(), "ERR")
        handle.notify.assert_not_called()
        self.assertFalse(handle.owner.pending)

    def test_unknown_completion_retains_mapping(self):
        handle = self.handle()
        handle.event.query.side_effect = RuntimeError("device unavailable")
        with self.assertRaises(RuntimeError):
            handle.poll()
        self.assertIn(handle, handle.owner.pending)
        handle.notify.assert_not_called()
        handle.abandon()
        with (
            patch("torch.cuda.device", side_effect=lambda _: nullcontext()),
            self.assertLogs("sglang.srt.disaggregation.nixl.local_shm", level="ERROR"),
        ):
            handle.owner.reap_abandoned()
        self.assertIn(handle, handle.owner.pending)
        handle.notify.assert_not_called()

    def test_missing_event_retains_mapping(self):
        handle = self.handle()
        handle.event = None
        with self.assertRaises(RuntimeError):
            handle.poll()
        self.assertIn(handle, handle.owner.pending)
        handle.abandon()
        with (
            patch("torch.cuda.device", side_effect=lambda _: nullcontext()),
            self.assertLogs("sglang.srt.disaggregation.nixl.local_shm", level="ERROR"),
        ):
            handle.owner.reap_abandoned()
        self.assertIn(handle, handle.owner.pending)
        handle.notify.assert_not_called()

    def test_notification_failure_is_settled_error(self):
        handle = self.handle()
        handle.event.query.return_value = True
        handle.notify.side_effect = RuntimeError("peer gone")
        self.assertEqual(handle.poll(), "ERR")
        self.assertFalse(handle.owner.pending)

    def test_shuffled_pages_and_reused_slots(self):
        self.assertEqual(
            build_copy_plan([64], [128], [16], [3, 1], [0, 7]),
            [(0, 48, 0, 16), (0, 16, 112, 16)],
        )
        self.assertEqual(
            build_copy_plan([64], [128], [16], [0], [7]), [(0, 0, 112, 16)]
        )

    def test_invalid_indices_and_geometry(self):
        for src, dst in [([-1], [0]), ([4], [0]), ([0], [8]), ([0, 1], [0])]:
            with self.subTest(src=src, dst=dst), self.assertRaises(ValueError):
                build_copy_plan([64], [128], [16], src, dst)
        with self.assertRaises(ValueError):
            build_copy_plan([64, 64], [128], [16], [0], [0])
        with self.assertRaises(TypeError):
            build_copy_plan([64], [128], [16], [0.5], [0])
        with self.assertRaises(ValueError):
            build_copy_plan([64], [128], [0], [0], [0])

    def test_barrier_waits_for_local_copy_and_nixl_state(self):
        from sglang.srt.disaggregation.nixl.conn import NixlKVManager

        manager = NixlKVManager.__new__(NixlKVManager)
        manager.local_shm_enabled = True
        from sglang.srt.disaggregation.transport.base import Result, Status

        for error in (None, RuntimeError("partial copy failed")):
            with self.subTest(error=error):
                manager.transport = Mock()
                manager.transport.status.side_effect = [
                    Result(Status.PENDING),
                    Result(Status.DONE),
                ]
                handle = self.handle(error)
                handle.event.query.side_effect = [False, True]
                self.assertEqual(
                    manager._await_handles([handle, "state"], failure_seen=False),
                    (True, error is not None),
                )
                self.assertFalse(handle.owner.pending)
                if error is None:
                    handle.notify.assert_called_once()
                else:
                    handle.notify.assert_not_called()

    def test_barrier_does_not_ack_unknown_local_completion(self):
        from sglang.srt.disaggregation.nixl.conn import NixlKVManager

        manager = NixlKVManager.__new__(NixlKVManager)
        manager.local_shm_enabled = True
        handle = self.handle()
        handle.event = None
        self.assertEqual(
            manager._await_handles([handle], failure_seen=True), (False, True)
        )
        self.assertIn(handle, handle.owner.pending)

    def test_unenabled_send_keeps_existing_backend(self):
        from sglang.srt.disaggregation.nixl.conn import NixlKVManager

        manager = NixlKVManager.__new__(NixlKVManager)
        manager.local_shm_enabled = False
        manager.src_mem_kind = "VRAM"
        manager.kv_args = SimpleNamespace(kv_data_ptrs=[10], kv_item_lens=[16])
        manager.decode_kv_args_table = {
            "peer": SimpleNamespace(dst_homogeneous_mem_kind="VRAM")
        }
        manager._local_keys = SimpleNamespace(kv=[])
        manager._peers = {
            "peer": SimpleNamespace(remote=object(), keys=SimpleNamespace(kv=[]))
        }
        manager.transport = Mock()
        manager.transport.is_prepared.return_value = False
        manager._send_kvcache_generic = Mock(return_value="nixl")
        self.assertEqual(manager.send_kvcache("peer", [0], [0]), "nixl")
        manager._send_kvcache_generic.assert_called_once()

    def test_failed_mapping_cannot_fall_back_to_nixl_write(self):

        manager, info = self.mapping_manager()
        manager._get_local_shm_peer("peer").error = RuntimeError("mapping failed")
        manager.decode_kv_args_table = {"peer": info}
        manager._send_kvcache_generic = Mock()
        with self.assertRaisesRegex(RuntimeError, "mapping failed"):
            manager.send_kvcache("peer", [0], [0])
        manager._send_kvcache_generic.assert_not_called()

    def test_graceful_cleanup_releases_only_settled_mappings(self):
        manager, template = self.mapping_manager()
        settled = Mock()
        pending = Mock()
        pending.close.side_effect = RuntimeError("DMA unresolved")
        manager._local_shm_shutdown = threading.Event()
        manager._local_shm_reaper = None
        manager._local_shm_lock = threading.RLock()
        manager._local_shm_peers = {
            "settled": LocalShmPeer(mapping=settled),
            "pending": LocalShmPeer(mapping=pending),
        }
        with self.assertLogs("sglang.srt.disaggregation.nixl.conn", level="ERROR"):
            manager.release_host_resources()
        settled.close.assert_called_once()
        self.assertIsNone(manager._local_shm_peers["settled"].mapping)
        self.assertIs(manager._local_shm_peers["pending"].mapping, pending)
        manager.local_shm_enabled = True
        manager.decode_kv_args_table = {
            name: SimpleNamespace(**{**vars(template), "agent_name": name})
            for name in ("settled", "pending", "new")
        }
        for name, info in manager.decode_kv_args_table.items():
            with (
                self.subTest(peer=name),
                patch(
                    "sglang.srt.disaggregation.nixl.conn.same_host", return_value=True
                ),
                patch("sglang.srt.disaggregation.nixl.conn.LocalShmMapping") as create,
            ):
                with self.assertRaisesRegex(RuntimeError, "shut down"):
                    manager._ensure_local_shm_mapping(info)
                with self.assertRaisesRegex(RuntimeError, "shut down"):
                    manager.send_kvcache(name, [0], [0])
                create.assert_not_called()
        pending.submit.assert_not_called()
        self.assertIsNone(manager._local_shm_peers["new"].mapping)

    def test_sender_preserves_early_send_producer_event(self):
        from sglang.srt.disaggregation.base.conn import KVPoll
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.disaggregation.nixl.conn import NixlKVManager

        manager = NixlKVManager.__new__(NixlKVManager)
        manager.local_shm_enabled = True
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.request_status = {1: KVPoll.WaitingForInput}
        manager.transfer_infos = {1: {}}
        manager._hold_until_transfer_info = Mock(return_value=False)
        manager.send_record = Mock()
        manager.note_send_enqueued = Mock()
        manager._queue_transfer_chunk = Mock()
        event = object()
        manager.add_transfer_request(1, [0], slice(0, 1), False, wait_event=event)
        chunk = manager._queue_transfer_chunk.call_args.args[0]
        self.assertIs(chunk.wait_event, event)

    def test_host_pool_closes_export_before_releasing_buffer(self):
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        pool = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        pool.pin_memory = False
        buffer = object()
        pool.kv_buffer = buffer
        observed = []
        pool.register_host_resource_cleanup(lambda: observed.append(pool.kv_buffer))
        other = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        self.assertIsNone(other._host_resource_cleanup)
        pool.destroy()
        pool.destroy()
        self.assertEqual(observed, [buffer])
        self.assertIsNone(pool.kv_buffer)
        self.assertFalse(pool._host_resource_cleanup)

    def mapping_manager(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.disaggregation.nixl.conn import NixlKVManager

        manager = NixlKVManager.__new__(NixlKVManager)
        manager.local_shm_enabled = True
        manager._local_shm_shutdown = threading.Event()
        manager._local_shm_peers = {}
        manager._local_shm_lock = threading.Lock()
        manager._deferred_ack_targets = {}
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.attn_tp_size = 4
        manager.pp_size = 1
        manager.decode_kv_args_table = {}
        manager._peers = {}
        manager.requires_dcp_relayout = Mock(return_value=False)
        manager._validate_unified_peer = Mock()
        manager._import_peer = Mock()
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.check_peer_aux_buffer_count = Mock()
        manager._prepare_payload_xfer = Mock()
        manager._prepare_state_xfer = Mock()
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[10],
            kv_item_lens=[16],
            kv_layer_ids=[0],
            gpu_id=0,
            dsa_kv_format=None,
        )
        info = SimpleNamespace(
            agent_name="peer",
            local_shm={"items": [16]},
            dst_dsa_kv_format=None,
            decode_tp_size=4,
            dst_dcp_size=1,
            dst_dcp_rank=0,
            dst_aux_ptrs=[],
            staging_base_ptr=0,
            dst_kv_mem_kinds=["DRAM"],
            dst_kv_item_lens=[16],
            dst_kv_layer_ids=[0],
        )
        return manager, info

    def test_transient_mapping_failure_recovers_after_backoff(self):
        manager, info = self.mapping_manager()
        module = "sglang.srt.disaggregation.nixl.conn"
        mapping = object()
        with (
            patch(module + ".same_host", return_value=True),
            patch(
                module + ".LocalShmMapping",
                side_effect=[TimeoutError("FD timeout"), mapping],
            ) as create,
            patch(module + ".time.monotonic", return_value=10) as clock,
        ):
            with self.assertRaisesRegex(RuntimeError, "FD timeout"):
                manager._ensure_local_shm_mapping(info)
            manager._add_remote_peer(info)
            self.assertIsNone(info.layout_error)
            self.assertIn("peer", manager._peers)
            with self.assertRaises(RuntimeError):
                manager._ensure_local_shm_mapping(info)
            self.assertEqual(create.call_count, 1)
            clock.return_value = 12
            self.assertIs(manager._ensure_local_shm_mapping(info), mapping)
            self.assertEqual(create.call_count, 2)
            self.assertIsNone(manager._get_local_shm_peer("peer").error)
            self.assertIsNone(manager._get_local_shm_peer("peer").retry_at)
            self.assertIs(manager._ensure_local_shm_mapping(info), mapping)
            self.assertEqual(create.call_count, 2)

    def test_registration_does_not_wait_for_fd_import(self):
        """FD exchange must not block the thread receiving other rooms and aborts."""
        manager, info = self.mapping_manager()
        manager._ensure_local_shm_mapping = Mock(
            side_effect=AssertionError("blocking FD import during registration")
        )
        with patch("sglang.srt.disaggregation.nixl.conn.same_host", return_value=True):
            manager._add_remote_peer(info)
        self.assertIsNone(info.layout_error)
        self.assertIn("peer", manager._peers)

    def test_layout_failure_is_not_retried(self):
        module = "sglang.srt.disaggregation.nixl.conn"
        for field, value in (
            ("decode_tp_size", 8),
            ("dst_dcp_size", 2),
            ("staging_base_ptr", 1024),
            ("dst_kv_mem_kinds", ["VRAM"]),
            ("dst_kv_item_lens", [32]),
            ("dst_kv_layer_ids", [1]),
            ("local_shm", {"items": [32]}),
        ):
            with self.subTest(field=field):
                manager, info = self.mapping_manager()
                setattr(info, field, value)
                manager.requires_dcp_relayout.return_value = field == "dst_dcp_size"
                manager._init_dcp_pack_buffers_once = Mock()
                with (
                    patch(module + ".same_host", return_value=True),
                    patch(module + ".LocalShmMapping") as create,
                ):
                    manager._add_remote_peer(info)
                    self.assertNotIn("peer", manager._peers)
                    self.assertIn("matching flat MLA", info.layout_error)
                    manager._import_peer.assert_not_called()
                    manager._prepare_payload_xfer.assert_not_called()
                    manager._prepare_state_xfer.assert_not_called()
                    manager._init_dcp_pack_buffers_once.assert_not_called()
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError, "matching flat MLA"):
                            manager._ensure_local_shm_mapping(info)
                    create.assert_not_called()
                    self.assertIsNone(manager._get_local_shm_peer("peer").retry_at)

    def test_dead_exporter_released_only_after_pending_copy_settles(self):
        """A failed barrier must not strand a copy whose DMA completes later."""
        from sglang.srt.disaggregation.nixl.conn import NIXL_ERR_SETTLE_TIMEOUT_S
        from sglang.srt.disaggregation.transport.base import Result, Status

        for failure in ("nixl_error", "settle_timeout"):
            with self.subTest(failure=failure):
                manager, info = self.mapping_manager()
                mapping = LocalShmMapping.__new__(LocalShmMapping)
                mapping._lock = threading.RLock()
                mapping.gpu_id = 3
                mapping.pending = set()
                mapping.buffer = None
                backing = mapping.mapping = Mock()
                mapping.fd = None
                mapping.exporter_closed = Mock(return_value=False)
                event, notify = Mock(), Mock()
                event.query.return_value = False
                handle = LocalShmTransfer(mapping, event, object(), notify)
                mapping.pending.add(handle)
                manager._get_local_shm_peer("peer").mapping = mapping
                manager.transport = Mock()
                manager.transport.status.return_value = Result(
                    Status.FAILED, "state failed"
                )
                clock = SimpleNamespace(
                    time=Mock(side_effect=[0, NIXL_ERR_SETTLE_TIMEOUT_S + 1]),
                    sleep=Mock(),
                )
                handles = ["state", handle] if failure == "nixl_error" else [handle]
                with patch("sglang.srt.disaggregation.nixl.conn.time", clock):
                    self.assertEqual(
                        manager._await_handles(handles, failure_seen=True),
                        (False, True),
                    )

                with patch(
                    "torch.cuda.device", side_effect=lambda _: nullcontext()
                ) as device:
                    # A live exporter still needs its mapping, even after DMA
                    # drains. A dead exporter cannot be freed before DMA drains.
                    manager._reap_local_shm_mappings()
                    self.assertIs(mapping.mapping, backing)
                    self.assertIn(handle, mapping.pending)
                    mapping.exporter_closed.return_value = True
                    manager._reap_local_shm_mappings()
                    self.assertIs(mapping.mapping, backing)
                    mapping.exporter_closed.return_value = False
                    event.query.return_value = True
                    manager._reap_local_shm_mappings()
                    self.assertFalse(mapping.pending)
                    self.assertIs(manager._get_local_shm_peer("peer").mapping, mapping)
                    self.assertIs(mapping.mapping, backing)
                    mapping.exporter_closed.return_value = True
                    manager._reap_local_shm_mappings()

                self.assertIsNone(mapping.mapping)
                backing.close.assert_called_once()
                device.assert_called_with(3)
                self.assertIsNone(manager._get_local_shm_peer("peer").mapping)
                notify.assert_not_called()
                # Cleanup does not turn a failed request into a successful one.
                with self.assertRaisesRegex(RuntimeError, "exporter has closed"):
                    manager._ensure_local_shm_mapping(info)

    def test_live_exporter_and_failed_unregister_are_retained(self):
        manager, _ = self.mapping_manager()
        live = Mock(pending=set())
        live.exporter_closed.return_value = False
        dead = Mock(pending=set())
        dead.exporter_closed.return_value = True
        dead.close.side_effect = RuntimeError("still pinned")
        broken = Mock(pending=set())
        broken.reap_abandoned.side_effect = RuntimeError("CUDA context unavailable")
        settled = Mock(pending=set())
        settled.exporter_closed.return_value = True
        manager._local_shm_peers = {
            "broken": LocalShmPeer(mapping=broken),
            "live": LocalShmPeer(mapping=live),
            "dead": LocalShmPeer(mapping=dead),
            "settled": LocalShmPeer(mapping=settled),
        }
        with self.assertLogs("sglang.srt.disaggregation.nixl.conn", level="ERROR"):
            manager._reap_local_shm_mappings()
        live.close.assert_not_called()
        broken.close.assert_not_called()
        self.assertIs(manager._get_local_shm_peer("broken").mapping, broken)
        self.assertIs(manager._get_local_shm_peer("live").mapping, live)
        self.assertIs(manager._get_local_shm_peer("dead").mapping, dead)
        self.assertIsNone(manager._get_local_shm_peer("settled").mapping)

    def test_reaper_cannot_race_submission(self):
        manager, _ = self.mapping_manager()
        mapping = Mock(pending=set())
        mapping.exporter_closed.return_value = True
        manager._get_local_shm_peer("peer").mapping = mapping
        finished = threading.Event()

        def reap():
            try:
                manager._reap_local_shm_mappings()
            finally:
                finished.set()

        with manager._get_local_shm_peer("peer").lock:
            worker = threading.Thread(target=reap)
            worker.start()
            # The reaper must finish its nonblocking attempt while we still
            # hold the peer lock and before the new write becomes visible.
            try:
                self.assertTrue(finished.wait(2))
                mapping.close.assert_not_called()
                mapping.pending.add("submitted")
            finally:
                self.addCleanup(worker.join, 2)
        worker.join(2)
        self.assertFalse(worker.is_alive())
        mapping.close.assert_not_called()

    def test_initializing_peer_does_not_block_healthy_peer(self):
        manager, info = self.mapping_manager()
        healthy = SimpleNamespace(**vars(info))
        healthy.agent_name = "healthy"
        healthy_mapping = Mock()
        manager._get_local_shm_peer("healthy").mapping = healthy_mapping
        manager.decode_kv_args_table = {"healthy": healthy}
        manager.kv_args.kv_data_lens = [64]
        manager.agent = Mock()
        entered, release, completed = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        errors = []

        def create(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test initialization gate")
            return Mock()

        def initialize():
            try:
                manager._ensure_local_shm_mapping(info)
            except Exception as exc:
                errors.append(exc)

        def send():
            try:
                manager.send_kvcache("healthy", [0], [0])
            except Exception as exc:
                errors.append(exc)
            finally:
                completed.set()

        module = "sglang.srt.disaggregation.nixl.conn"
        with (
            patch(module + ".same_host", return_value=True),
            patch(module + ".LocalShmMapping", side_effect=create),
        ):
            initializing = threading.Thread(target=initialize)
            sending = threading.Thread(target=send)
            initializing.start()
            try:
                self.assertTrue(entered.wait(2))
                sending.start()
                self.assertTrue(
                    completed.wait(2),
                    "healthy peer blocked by unrelated initialization",
                )
                healthy_mapping.submit.assert_called_once()
            finally:
                release.set()
                initializing.join(5)
                if sending.ident is not None:
                    sending.join(5)
        self.assertFalse(errors)

    def test_cleanup_callback_failure_can_be_retried(self):
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        pool = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        pool.pin_memory = False
        buffer = object()
        pool.kv_buffer = buffer
        first, retry, last = (
            Mock(),
            Mock(side_effect=[OSError("cleanup"), None]),
            Mock(),
        )
        for callback in (first, retry, last):
            pool.register_host_resource_cleanup(callback)
        with self.assertRaises(OSError):
            pool.destroy()
        self.assertIs(pool.kv_buffer, buffer)
        self.assertFalse(getattr(pool, "_destroyed", False))
        last.assert_not_called()
        pool.destroy()
        pool.destroy()
        first.assert_called_once()
        self.assertEqual(retry.call_count, 2)
        last.assert_called_once()
        self.assertIsNone(pool.kv_buffer)

    def test_export_initialization_rolls_back_resources(self):
        with tempfile.TemporaryFile() as file:
            pool = SimpleNamespace(
                fd=file.fileno(),
                kv_buffer=Mock(),
                get_contiguous_buf_infos=lambda: ([], [], []),
            )
            pool.kv_buffer.is_contiguous.return_value = True
            pool.kv_buffer.data_ptr.return_value = 1000
            pool.kv_buffer.numel.return_value = 4096
            pool.kv_buffer.element_size.return_value = 1
            module = "sglang.srt.disaggregation.nixl.local_shm"
            duplicated = []
            real_dup = os.dup

            def duplicate_fd(fd):
                result = real_dup(fd)
                duplicated.append(result)
                return result

            for stage in ("socket", "thread"):
                with (
                    self.subTest(stage=stage),
                    patch(module + ".os.dup", side_effect=duplicate_fd),
                    patch(module + ".socket.socket") as socket_factory,
                    patch(module + ".host_identity", return_value=["host", "net"]),
                    patch(
                        module + ".threading.Thread.start",
                        side_effect=RuntimeError("thread startup"),
                    ),
                ):
                    if stage == "socket":
                        socket_factory.side_effect = OSError("socket allocation")
                    with self.assertRaises((OSError, RuntimeError)):
                        LocalShmExport(pool)
                    with self.assertRaises(OSError):
                        os.fstat(duplicated[-1])
                    if stage == "thread":
                        socket_factory.return_value.close.assert_called_once()

    def test_export_close_retries_after_join_failure(self):
        with tempfile.TemporaryFile() as file:
            export = LocalShmExport.__new__(LocalShmExport)
            export.fd = os.dup(file.fileno())
            fd = export.fd
            export.stopped = threading.Event()
            export.socket = Mock()
            export.thread = Mock()
            export.thread.join.side_effect = [RuntimeError("join"), None, None]
            with self.assertRaises(RuntimeError):
                export.close()
            os.fstat(fd)
            export.close()
            export.close()
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_submit_failure_records_completion_for_already_queued_writes(self):
        self.check_submit_failure(event_record_fails=False)

    def test_submit_event_failure_keeps_mapping_pending(self):
        self.check_submit_failure(event_record_fails=True)

    def check_submit_failure(self, *, event_record_fails):
        mapping = LocalShmMapping.__new__(LocalShmMapping)
        mapping.ptrs, mapping.lengths, mapping.items = [100], [64], [16]
        mapping.gpu_id, mapping.pending = 0, set()
        mapping._lock = threading.RLock()
        event, stream, notify = Mock(), Mock(cuda_stream=1), Mock()
        event.query.return_value = False
        if event_record_fails:
            event.record.side_effect = RuntimeError("record event")
        runtime = SimpleNamespace(
            cudaMemcpyAsync=Mock(side_effect=[(0,), (1,)]),
            cudaMemcpyKind=SimpleNamespace(cudaMemcpyDeviceToHost=2),
        )
        bindings = SimpleNamespace(runtime=runtime)
        with (
            patch.dict(
                sys.modules,
                {"cuda": SimpleNamespace(bindings=bindings), "cuda.bindings": bindings},
            ),
            patch("torch.cuda.device"),
            patch("torch.cuda.Stream", return_value=stream),
            patch("torch.cuda.Event", return_value=event),
        ):
            handle = mapping.submit([200], [64], [0, 1], [0, 1], notify)
        self.assertEqual(runtime.cudaMemcpyAsync.call_count, 2)
        event.record.assert_called_once_with(stream)
        self.assertIn(handle, mapping.pending)
        if event_record_fails:
            with self.assertRaisesRegex(RuntimeError, "could not be recorded"):
                handle.poll()
            self.assertIn(handle, mapping.pending)
        else:
            self.assertEqual(handle.poll(), "PROC")
            event.query.return_value = True
            self.assertEqual(handle.poll(), "ERR")
            self.assertFalse(mapping.pending)
        notify.assert_not_called()

    def test_empty_chunk(self):
        self.assertEqual(build_copy_plan([64], [128], [16], [], []), [])


@unittest.skipUnless(sys.platform == "linux", "FD exchange requires Linux")
class TestLocalShmFDExchange(CustomTestCase):
    def setUp(self):
        self.fd = os.memfd_create("sglang-shm-test", os.MFD_CLOEXEC)
        os.ftruncate(self.fd, 4096)
        os.pwrite(self.fd, b"test", 0)
        buffer = Mock()
        buffer.is_contiguous.return_value = True
        buffer.data_ptr.return_value = 1000
        buffer.numel.return_value = 4096
        buffer.element_size.return_value = 1
        self.pool = SimpleNamespace(
            fd=self.fd,
            kv_buffer=buffer,
            get_contiguous_buf_infos=lambda: ([1000], [4096], [256]),
        )
        self.export = LocalShmExport(self.pool)

    def tearDown(self):
        self.export.close()
        os.close(self.fd)

    def receive(self, token):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(2)
            conn.connect("\0" + self.export.descriptor["endpoint"])
            conn.sendall(token)
            return socket.recv_fds(conn, 1, 1, socket.MSG_CMSG_CLOEXEC)

    def test_wrong_generation_rejected_then_valid_fd_works(self):
        message, fds, _, _ = self.receive(b"x" * 32)
        self.assertEqual((message, fds), (b"", []))
        message, fds, _, _ = self.receive(self.export.token)
        self.assertEqual(message, b"F")
        self.assertEqual(len(fds), 1)
        try:
            self.assertEqual(os.pread(fds[0], 4, 0), b"test")
        finally:
            os.close(fds[0])

    def test_exporter_liveness_tracks_endpoint_shutdown(self):
        mapping = LocalShmMapping.__new__(LocalShmMapping)
        mapping.endpoint = self.export.descriptor["endpoint"]
        self.assertFalse(mapping.exporter_closed())
        self.export.close()
        self.assertTrue(mapping.exporter_closed())

    def test_probe_timeout_does_not_establish_peer_death(self):
        mapping = LocalShmMapping.__new__(LocalShmMapping)
        mapping.endpoint = self.export.descriptor["endpoint"]
        with patch("socket.socket") as sock:
            sock.return_value.__enter__.return_value.connect.side_effect = (
                TimeoutError()
            )
            self.assertFalse(mapping.exporter_closed())

    def test_pool_restart_has_new_identity(self):
        old = self.export.descriptor
        self.export.close()
        self.export = LocalShmExport(self.pool)
        self.assertNotEqual(old["endpoint"], self.export.descriptor["endpoint"])
        self.assertNotEqual(old["token"], self.export.descriptor["token"])
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            with self.assertRaises(ConnectionRefusedError):
                conn.connect("\0" + old["endpoint"])


if __name__ == "__main__":
    unittest.main()
