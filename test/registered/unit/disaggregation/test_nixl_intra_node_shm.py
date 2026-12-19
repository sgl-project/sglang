"""Completion and bounds contracts for same-node HiSparse writes."""

import os
import socket
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.nixl.intra_node_shm import (
    ShmExport,
    ShmMapping,
    ShmPeer,
    ShmTransfer,
    build_copy_plan,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class ShmTestCase(CustomTestCase):
    def export_pool(self):
        if sys.platform != "linux":
            self.skipTest("FD exchange requires Linux")
        self.fd = os.memfd_create("sglang-shm-test", os.MFD_CLOEXEC)
        self.addCleanup(os.close, self.fd)
        os.ftruncate(self.fd, 4096)
        os.pwrite(self.fd, b"test", 0)
        self.pool = SimpleNamespace(
            fd=self.fd,
            kv_buffer=Mock(
                is_contiguous=lambda: True,
                data_ptr=lambda: 0,
                numel=lambda: 4096,
                element_size=lambda: 1,
            ),
            get_contiguous_buf_infos=lambda: ([0], [4096], [16]),
        )
        self.export = ShmExport(self.pool)
        self.addCleanup(self.export.close)

    def mapping(self):
        if not hasattr(self, "export"):
            self.export_pool()
        with (
            patch("torch.cuda.device"),
            patch("sglang.srt.mem_cache.pool_host.common._cuda_host_register"),
        ):
            mapping = ShmMapping(self.export.descriptor, 0)
        self.addCleanup(self.close_mapping, mapping)
        return mapping

    @staticmethod
    def close_mapping(mapping):
        # Only simulated DMA can remain pending after a failure test.
        mapping.pending.clear()
        with (
            patch("torch.cuda.device"),
            patch("sglang.srt.mem_cache.pool_host.common._cuda_host_unregister"),
        ):
            mapping.close()


class TestShm(ShmTestCase):
    def handle(self, error=None):
        owner = self.mapping()
        event = Mock()
        event.query.return_value = False
        handle = ShmTransfer(owner, event, object(), error)
        owner.pending.add(handle)
        return handle

    def test_completion_is_idempotent(self):
        handle = self.handle()
        self.assertEqual(handle.poll(), "PROC")
        self.assertIn(handle, handle.owner.pending)
        handle.event.query.return_value = True
        # The reaper must not take over a healthy worker's transfer.
        handle.owner.reap_abandoned()
        self.assertIn(handle, handle.owner.pending)
        self.assertEqual(handle.poll(), "DONE")
        self.assertEqual(handle.poll(), "DONE")
        self.assertFalse(handle.owner.pending)

    def test_unknown_completion_retains_mapping(self):
        manager, _ = self.mapping_manager()
        for missing in (True, False):
            with self.subTest(missing=missing), patch("torch.cuda.device"):
                handle = self.handle()
                if missing:
                    handle.event = None
                else:
                    handle.event.query.side_effect = RuntimeError("device unavailable")
                self.assertEqual(
                    manager._await_handles([handle], failure_seen=True), (False, True)
                )
                self.assertTrue(handle.abandoned)
                with self.assertLogs(
                    "sglang.srt.disaggregation.nixl.intra_node_shm", level="ERROR"
                ):
                    handle.owner.reap_abandoned()
                self.assertIn(handle, handle.owner.pending)
                with self.assertRaisesRegex(RuntimeError, "in flight"):
                    handle.owner.close()

    def test_shuffled_pages_and_reused_slots(self):
        self.assertEqual(build_copy_plan([64], [128], [16], [], []), [])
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
        from sglang.srt.disaggregation.transport.base import Result, Status

        manager, _ = self.mapping_manager()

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
                self.assertEqual(handle.state, "DONE" if error is None else "ERR")

    def test_failed_mapping_cannot_fall_back_to_nixl_write(self):
        manager, info = self.mapping_manager()
        manager._get_shm_peer("peer").error = RuntimeError("mapping failed")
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
        manager._shm_peers = {
            "settled": ShmPeer(mapping=settled),
            "pending": ShmPeer(mapping=pending),
        }
        with self.assertLogs("sglang.srt.disaggregation.nixl.conn", level="ERROR"):
            manager.release_host_resources()
        settled.close.assert_called_once()
        self.assertIsNone(manager._shm_peers["settled"].mapping)
        self.assertIs(manager._shm_peers["pending"].mapping, pending)
        for name in ("settled", "pending", "new"):
            manager.decode_kv_args_table[name] = SimpleNamespace(
                **{**vars(template), "agent_name": name}
            )
            with (
                self.subTest(peer=name),
                self.assertRaisesRegex(RuntimeError, "shut down"),
            ):
                manager.send_kvcache(name, [0], [0])
        pending.submit.assert_not_called()

    def test_sender_records_only_missing_shm_producer_event(self):
        from sglang.srt.disaggregation.base.conn import KVPoll

        manager, _ = self.mapping_manager()
        manager.request_status = {1: KVPoll.WaitingForInput}
        manager.transfer_infos = {1: {}}
        manager._hold_until_transfer_info = Mock(return_value=False)
        manager.send_record = Mock()
        manager.note_send_enqueued = Mock()
        manager._queue_transfer_chunk = Mock()
        for enabled, event in ((True, object()), (True, None), (False, None)):
            with (
                self.subTest(enabled=enabled, supplied=event is not None),
                patch("torch.cuda.Event") as create,
            ):
                manager.shm_enabled = enabled
                manager.add_transfer_request(
                    1, [0], slice(0, 1), False, wait_event=event
                )
                chunk = manager._queue_transfer_chunk.call_args.args[0]
                if enabled and event is None:
                    self.assertIs(chunk.wait_event, create.return_value)
                    chunk.wait_event.record.assert_called_once_with()
                else:
                    create.assert_not_called()
                    self.assertIs(chunk.wait_event, event)

    def mapping_manager(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        args = SimpleNamespace(
            kv_data_ptrs=[10],
            kv_data_lens=[64],
            kv_item_lens=[16],
            kv_layer_ids=[0],
            gpu_id=0,
            dsa_kv_format=None,
            kv_cache_dtype_str="auto",
            kv_layout=None,
            shm_pool=None,
            aux_data_ptrs=[],
            state_data_ptrs=[],
            state_item_lens=[],
            state_types=[],
            system_dp_rank=0,
            pp_rank=0,
            kv_packable=False,
        )
        with (
            get_context().override_server_args(
                disaggregation_transfer_backend="nixl", tp_size=4
            ) as server_args,
            get_context().parallel.override(
                attn_tp_rank=0,
                attn_cp_rank=0,
                attn_dcp_rank=0,
                attn_dp_rank=0,
                pp_rank=0,
                pp_group=None,
            ),
            envs.SGLANG_DISAGGREGATION_NIXL_INTRA_NODE_SHM.override(True),
            patch(
                "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
                return_value=(0, Mock()),
            ),
            patch.object(NixlKVManager, "register_to_bootstrap"),
            patch.object(NixlKVManager, "init_engine"),
            patch.object(NixlKVManager, "register_buffer_to_engine"),
            patch(
                "sglang.srt.disaggregation.nixl.conn.threading",
                wraps=threading,
                Thread=Mock(),
            ),
        ):
            manager = NixlKVManager(
                args, DisaggregationMode.PREFILL, server_args, is_mla_backend=True
            )
        self.addCleanup(manager._zmq_ctx.term)
        manager.requires_dcp_relayout = Mock(return_value=False)
        manager._validate_unified_peer = Mock()
        manager._import_peer = Mock()
        manager.check_peer_aux_buffer_count = Mock()
        manager._prepare_payload_xfer = Mock()
        manager._prepare_state_xfer = Mock()
        info = SimpleNamespace(
            agent_name="peer",
            shm_descriptor={"items": [16]},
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
                module + ".ShmMapping",
                side_effect=[TimeoutError("FD timeout"), mapping],
            ) as create,
            patch(module + ".time.monotonic", return_value=10) as clock,
        ):
            with self.assertRaisesRegex(RuntimeError, "FD timeout"):
                manager._ensure_shm_mapping(info)
            manager._add_remote_peer(info)
            self.assertIsNone(info.layout_error)
            self.assertIn("peer", manager._peers)
            with self.assertRaises(RuntimeError):
                manager._ensure_shm_mapping(info)
            self.assertEqual(create.call_count, 1)
            clock.return_value = 12
            self.assertIs(manager._ensure_shm_mapping(info), mapping)
            self.assertEqual(create.call_count, 2)
            self.assertIsNone(manager._get_shm_peer("peer").error)
            self.assertIsNone(manager._get_shm_peer("peer").retry_at)
            self.assertIs(manager._ensure_shm_mapping(info), mapping)
            self.assertEqual(create.call_count, 2)

    def test_registration_does_not_wait_for_fd_import(self):
        """FD exchange must not block the thread receiving other rooms and aborts."""
        manager, info = self.mapping_manager()
        manager._ensure_shm_mapping = Mock(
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
            ("shm_descriptor", {"items": [32]}),
        ):
            with self.subTest(field=field):
                manager, info = self.mapping_manager()
                setattr(info, field, value)
                manager.requires_dcp_relayout.return_value = field == "dst_dcp_size"
                manager._init_dcp_pack_buffers_once = Mock()
                with (
                    patch(module + ".same_host", return_value=True),
                    patch(module + ".ShmMapping") as create,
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
                            manager._ensure_shm_mapping(info)
                    create.assert_not_called()
                    self.assertIsNone(manager._get_shm_peer("peer").retry_at)

    def test_dead_exporter_released_only_after_pending_copy_settles(self):
        """A failed barrier must not strand a copy whose DMA completes later."""
        from sglang.srt.disaggregation.nixl.conn import NIXL_ERR_SETTLE_TIMEOUT_S
        from sglang.srt.disaggregation.transport.base import Result, Status

        for failure in ("nixl_error", "settle_timeout"):
            with self.subTest(failure=failure):
                manager, info = self.mapping_manager()
                handle = self.handle()
                mapping, event = handle.owner, handle.event
                mapping.gpu_id = 3
                backing = mapping.mapping
                mapping.exporter_closed = Mock(return_value=False)
                manager._get_shm_peer("peer").mapping = mapping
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

                with (
                    patch(
                        "torch.cuda.device", side_effect=lambda _: nullcontext()
                    ) as device,
                    patch(
                        "sglang.srt.mem_cache.pool_host.common._cuda_host_unregister"
                    ),
                ):
                    # A live exporter still needs its mapping, even after DMA
                    # drains. A dead exporter cannot be freed before DMA drains.
                    manager._reap_shm_mappings()
                    self.assertIs(mapping.mapping, backing)
                    self.assertIn(handle, mapping.pending)
                    self.assertFalse(backing.closed)
                    mapping.exporter_closed.return_value = True
                    manager._reap_shm_mappings()
                    self.assertIs(mapping.mapping, backing)
                    mapping.exporter_closed.return_value = False
                    event.query.return_value = True
                    manager._reap_shm_mappings()
                    self.assertFalse(mapping.pending)
                    self.assertIs(manager._get_shm_peer("peer").mapping, mapping)
                    self.assertIs(mapping.mapping, backing)
                    mapping.exporter_closed.return_value = True
                    manager._reap_shm_mappings()

                self.assertIsNone(mapping.mapping)
                self.assertTrue(backing.closed)
                device.assert_called_with(3)
                self.assertIsNone(manager._get_shm_peer("peer").mapping)
                # Cleanup does not turn a failed request into a successful one.
                with self.assertRaisesRegex(RuntimeError, "exporter has closed"):
                    manager._ensure_shm_mapping(info)

    def test_live_exporter_and_failed_unregister_are_retained(self):
        manager, info = self.mapping_manager()
        live = Mock(pending=set())
        live.exporter_closed.return_value = False
        dead = Mock(pending=set())
        dead.exporter_closed.return_value = True
        dead.close.side_effect = RuntimeError("still pinned")
        broken = Mock(pending=set())
        broken.reap_abandoned.side_effect = RuntimeError("CUDA context unavailable")
        settled = Mock(pending=set())
        settled.exporter_closed.return_value = True
        manager._shm_peers = {
            "broken": ShmPeer(mapping=broken),
            "live": ShmPeer(mapping=live),
            "dead": ShmPeer(mapping=dead),
            "settled": ShmPeer(mapping=settled),
        }
        with self.assertLogs("sglang.srt.disaggregation.nixl.conn", level="ERROR"):
            manager._reap_shm_mappings()
        live.close.assert_not_called()
        broken.close.assert_not_called()
        self.assertIs(manager._get_shm_peer("broken").mapping, broken)
        self.assertIs(manager._get_shm_peer("live").mapping, live)
        self.assertIs(manager._get_shm_peer("dead").mapping, dead)
        self.assertIsNone(manager._get_shm_peer("settled").mapping)
        info.agent_name = "dead"
        with self.assertRaisesRegex(RuntimeError, "exporter has closed"):
            manager._ensure_shm_mapping(info)
        dead.close.side_effect = None
        broken.reap_abandoned.side_effect = None
        broken.exporter_closed.return_value = False
        manager._reap_shm_mappings()
        self.assertIsNone(manager._get_shm_peer("dead").mapping)

    def test_reaper_cannot_race_submission(self):
        manager, _ = self.mapping_manager()
        mapping = Mock(pending=set())
        mapping.exporter_closed.return_value = True
        manager._get_shm_peer("peer").mapping = mapping
        with ThreadPoolExecutor(max_workers=1) as workers:
            with manager._get_shm_peer("peer").lock:
                workers.submit(manager._reap_shm_mappings).result(timeout=2)
                mapping.close.assert_not_called()
                mapping.pending.add("submitted")
        manager._reap_shm_mappings()
        self.assertIs(manager._get_shm_peer("peer").mapping, mapping)
        mapping.close.assert_not_called()

    def test_initializing_peer_does_not_block_healthy_peer(self):
        manager, info = self.mapping_manager()
        manager.decode_kv_args_table["healthy"] = SimpleNamespace(
            agent_name="healthy", shm_descriptor=info.shm_descriptor
        )
        healthy = manager._get_shm_peer("healthy").mapping = Mock()
        completed = self.handle()
        healthy.submit.return_value = completed
        entered, release = threading.Event(), threading.Event()

        def create(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test initialization gate")
            return Mock()

        with (
            patch("sglang.srt.disaggregation.nixl.conn.same_host", return_value=True),
            patch("sglang.srt.disaggregation.nixl.conn.ShmMapping", side_effect=create),
            ThreadPoolExecutor(max_workers=2) as workers,
        ):
            loading = workers.submit(manager._ensure_shm_mapping, info)
            try:
                self.assertTrue(entered.wait(2))
                sent = workers.submit(manager.send_kvcache, "healthy", [0], [0])
                self.assertEqual(sent.result(timeout=2), [completed])
            finally:
                release.set()
            loading.result(timeout=2)

    def test_cleanup_callback_failure_can_be_retried(self):
        import torch

        from sglang.srt.mem_cache.pool_host.mla import (
            MLAHostAllocation,
            MLATokenToKVPoolHost,
        )

        pool = MLATokenToKVPoolHost(
            MLAHostAllocation(
                dtype=torch.uint8,
                kv_lora_rank=8,
                qk_rope_head_dim=8,
                kv_cache_dim=16,
                size_per_token=16,
            ),
            device_capacity_tokens=4,
            start_layer=0,
            end_layer=1,
            target_layer_num=1,
            host_to_device_ratio=2,
            host_size=0,
            page_size=1,
            layout="page_first",
            pin_memory=False,
        )
        buffer = object()
        pool.kv_buffer = buffer
        observed = []
        first, retry, last = (
            lambda: observed.append(pool.kv_buffer),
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
        self.assertEqual(observed, [buffer])
        self.assertEqual(retry.call_count, 2)
        last.assert_called_once()
        self.assertIsNone(pool.kv_buffer)

    def test_partial_submit_waits_for_dma_or_retains_mapping(self):
        for event_record_fails in (False, True):
            with self.subTest(event_record_fails=event_record_fails):
                self.check_submit_failure(event_record_fails)

    def check_submit_failure(self, event_record_fails):
        mapping = self.mapping()
        event, stream = Mock(), Mock(cuda_stream=1)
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
            handle = mapping.submit([200], [64], [0, 1], [0, 1])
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


@unittest.skipUnless(sys.platform == "linux", "FD exchange requires Linux")
class TestShmFDExchange(ShmTestCase):
    def setUp(self):
        self.export_pool()

    def test_export_start_failure_closes_duplicated_fd(self):
        fd = os.dup(self.fd)
        thread = Mock()
        thread.start.side_effect = RuntimeError("thread startup")
        with (
            patch("os.dup", return_value=fd),
            patch("socket.socket") as sock,
            patch(
                "sglang.srt.disaggregation.nixl.intra_node_shm.threading",
                wraps=threading,
                Thread=Mock(return_value=thread),
            ),
            self.assertRaisesRegex(RuntimeError, "thread startup"),
        ):
            ShmExport(self.pool)
        with self.assertRaises(OSError):
            os.fstat(fd)
        sock.return_value.close.assert_called_once()

    def test_import_rejects_wrong_token_then_shares_pages(self):
        descriptor = self.export.descriptor
        invalid = dict(
            descriptor,
            token=("00" if descriptor["token"][:2] != "00" else "ff")
            + descriptor["token"][2:],
        )
        with self.assertRaisesRegex(RuntimeError, "FD exchange failed"):
            ShmMapping(invalid, 0)
        with patch("socket.send_fds", side_effect=OSError("send failed")):
            with self.assertRaises(ConnectionError):
                ShmMapping(descriptor, 0)
        with (
            patch("torch.cuda.device"),
            patch("sglang.srt.mem_cache.pool_host.common._cuda_host_register"),
            patch("sglang.srt.mem_cache.pool_host.common._cuda_host_unregister"),
        ):
            mapping = ShmMapping(descriptor, 0)
            try:
                self.assertFalse(mapping.exporter_closed())
                self.assertEqual(bytes(mapping.buffer[:4].tolist()), b"test")
                mapping.buffer[0] = ord("T")
                self.assertEqual(os.pread(self.fd, 4, 0), b"Test")
                self.export.close()
                self.assertTrue(mapping.exporter_closed())
                self.assertEqual(mapping.buffer[0].item(), ord("T"))
            finally:
                mapping.close()

    def test_probe_timeout_does_not_establish_peer_death(self):
        mapping = self.mapping()
        with patch("socket.socket") as sock:
            sock.return_value.__enter__.return_value.connect.side_effect = (
                TimeoutError()
            )
            self.assertFalse(mapping.exporter_closed())

    def test_pool_restart_has_new_identity(self):
        old = self.export.descriptor
        self.export.close()
        self.export = ShmExport(self.pool)
        self.addCleanup(self.export.close)
        self.assertNotEqual(old["endpoint"], self.export.descriptor["endpoint"])
        self.assertNotEqual(old["token"], self.export.descriptor["token"])
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            with self.assertRaises(ConnectionRefusedError):
                conn.connect("\0" + old["endpoint"])


if __name__ == "__main__":
    unittest.main()
