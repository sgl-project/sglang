import ctypes
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.mla_host_dedup import (
    MLAHostDedupBroadcaster,
    MLAHostDedupContext,
)
from sglang.srt.mem_cache.mla_host_dedup_p2p import (
    POOL_KIND_TARGET_IDX,
    POOL_KIND_TARGET_KV,
    _SHM_HOST_TAG,
    P2PCETransport,
    _cleanup_stale_shm_files,
    _format_slot_header,
    _pack_slot_header,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeStream:
    pass


class TestMLAHostDedupP2PCE(unittest.TestCase):
    @staticmethod
    def _make_mock_p2p_cluster(
        world_size: int = 4,
        num_slots: int = 3,
        slot_bytes: int = 64,
        timeout_s: float = 0.05,
    ):
        seq = [
            [ctypes.c_uint64() for _ in range(world_size)] for _ in range(world_size)
        ]
        hdrs = [
            [ctypes.c_uint64() for _ in range(num_slots)] for _ in range(world_size)
        ]
        abort = ctypes.c_uint64()
        ring_slots = [
            torch.zeros((num_slots, slot_bytes), dtype=torch.uint8)
            for _ in range(world_size)
        ]
        dst_bufs = [
            torch.zeros(slot_bytes, dtype=torch.uint8) for _ in range(world_size)
        ]
        bases = [(r + 1) * 1024 * slot_bytes for r in range(world_size)]
        wait_events = []

        transports = []
        for rank in range(world_size):

            def _make_copy(r_local):
                def copy_slot(dst, dst_device, src, src_device, size, stream):
                    slot = (src.value - bases[src_device]) // slot_bytes
                    dst_bufs[r_local][:size].copy_(ring_slots[src_device][slot, :size])
                    return 0

                return copy_slot

            def _make_wait(r_local):
                def record_wait(stream, ev, flags):
                    wait_events.append((r_local, ev))
                    return 0

                return record_wait

            rt = SimpleNamespace(
                cudaSetDevice=lambda dev: 0,
                cudaEventRecord=lambda *args: 0,
                cudaStreamWaitEvent=_make_wait(rank),
                cudaMemcpyPeerAsync=_make_copy(rank),
                cudaEventDestroy=lambda ev: 0,
                cudaIpcCloseMemHandle=lambda ptr: 0,
                cudaFree=lambda ptr: 0,
            )
            tr = P2PCETransport(
                rt=rt,
                device=torch.device("cpu"),
                local_dev=rank,
                peer_devs=list(range(world_size)),
                dedup_rank=rank,
                dedup_size=world_size,
                num_slots=num_slots,
                slot_bytes=slot_bytes,
                timeout_s=timeout_s,
            )
            tr._shm_seq = seq
            tr._shm_slot_hdr = hdrs
            tr._shm_abort = abort
            tr._src_ready = [(rank, "src_ready", sl) for sl in range(num_slots)]
            tr._src_slots = ring_slots[rank]
            tr._dst_buf = dst_bufs[rank]
            for peer in range(world_size):
                if peer == rank:
                    continue
                tr._remote_src_ready[peer] = [
                    (peer, "src_ready", sl) for sl in range(num_slots)
                ]
                tr._remote_src_base[peer] = bases[peer]
                tr._dst_done[peer] = [
                    (rank, "dst_done", peer, sl) for sl in range(num_slots)
                ]
                tr._remote_dst_done[peer] = [
                    (peer, "dst_done", rank, sl) for sl in range(num_slots)
                ]
            transports.append(tr)
        return transports, wait_events

    def test_slot_header_pack_and_format(self):
        hdr = _pack_slot_header(
            4096,
            pool_kind=POOL_KIND_TARGET_IDX,
            logical_layer_id=37,
            chunk_idx=5,
            batch_epoch=19,
        )
        formatted = _format_slot_header(hdr)
        self.assertIn("epoch=19", formatted)
        self.assertIn("pool=target_idx", formatted)
        self.assertIn("layer=37", formatted)
        self.assertIn("chunk=5", formatted)
        self.assertIn("bytes=4096", formatted)

    def test_multi_sender_ring_wraparound_and_backpressure(self):
        transports, wait_events = self._make_mock_p2p_cluster(
            world_size=4, num_slots=2, slot_bytes=64
        )
        bufs = [torch.zeros((8, 4), dtype=torch.bfloat16) for _ in range(4)]
        idx = torch.tensor([1, 3, 5, 7], dtype=torch.int64)

        with mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)
        ):
            # 4 rounds per sender (> num_slots=2) exercises wrap-around backpressure
            # and remote_dst_done event waits across every rank acting as sender.
            for step in range(16):
                sender = step % 4
                expected = torch.full((4, 4), float(step + 1), dtype=torch.bfloat16)
                for r in range(4):
                    bufs[r].zero_()
                bufs[sender][idx] = expected
                transports[sender].broadcast_layer(
                    bufs[sender],
                    idx,
                    4,
                    src_dedup_rank=sender,
                    pool_kind=POOL_KIND_TARGET_KV,
                    logical_layer_id=step,
                    batch_epoch=1,
                )
                for r in range(4):
                    if r == sender:
                        continue
                    transports[r].broadcast_layer(
                        bufs[r],
                        idx,
                        4,
                        src_dedup_rank=sender,
                        pool_kind=POOL_KIND_TARGET_KV,
                        logical_layer_id=step,
                        batch_epoch=1,
                    )
                    torch.testing.assert_close(bufs[r][idx], expected)

        dst_done_waits = [ev for _, ev in wait_events if ev[1] == "dst_done"]
        self.assertGreater(len(dst_done_waits), 0)

    def test_header_catches_same_size_wrong_layer_and_skipped_receiver(self):
        def make_pair():
            transports, _ = self._make_mock_p2p_cluster(
                world_size=4, num_slots=3, slot_bytes=64
            )
            out = []
            for rank in (0, 1):
                bc = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
                bc.p2p_ce = transports[rank]
                bc.use_p2p_ce = True
                bc.dedup_rank = rank
                bc.dedup_size = 4
                bc.device_pool = SimpleNamespace(
                    kv_cache_dim=4,
                    kv_buffer=[
                        torch.full(
                            (8, 4), l + 10 if rank == 0 else 0, dtype=torch.uint8
                        )
                        for l in range(8)
                    ],
                )
                bc.kv_staging = None
                bc.idx_bufs = None
                out.append(bc)
            return out

        with mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)
        ):
            # Same-size wrong layer (layer 0 vs layer 4) must trigger desync + abort.
            sender, receiver = make_pair()
            sender.broadcast_loaded_layer(0, (torch.arange(3), None))
            with self.assertRaisesRegex(RuntimeError, "desync"):
                receiver.broadcast_loaded_layer(4, (torch.arange(3), None))
            self.assertEqual(sender.p2p_ce._shm_abort.value, 1)

            # Skipped empty receiver followed by layer 4 must also trigger desync.
            sender, receiver = make_pair()
            sender.broadcast_loaded_layer(0, (torch.arange(3), None))
            receiver.broadcast_loaded_layer(0, (torch.arange(0), None))
            sender.broadcast_loaded_layer(4, (torch.arange(3), None))
            with self.assertRaisesRegex(RuntimeError, "desync"):
                receiver.broadcast_loaded_layer(4, (torch.arange(3), None))
            self.assertEqual(sender.p2p_ce._shm_abort.value, 1)

    def test_interleaved_prepare_preserves_batch_epoch(self):
        transports, _ = self._make_mock_p2p_cluster(
            world_size=4, num_slots=3, slot_bytes=64
        )
        pair = []
        for rank in (0, 1):
            bc = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
            bc.p2p_ce = transports[rank]
            bc.use_p2p_ce = True
            bc.device = torch.device("cpu")
            bc.dedup_rank = rank
            bc.dedup_size = 4
            bc.device_pool = SimpleNamespace(
                kv_cache_dim=4,
                kv_buffer=[
                    torch.full((8, 4), l + 20 if rank == 0 else 0, dtype=torch.uint8)
                    for l in range(4)
                ],
            )
            bc.kv_staging = None
            bc.idx_bufs = None
            pair.append(bc)

        sender, receiver = pair
        idx_a = torch.tensor([0, 1, 2], dtype=torch.int64)
        idx_b = torch.tensor([3, 4, 5], dtype=torch.int64)
        prep_a_send = sender.prepare_broadcast(idx_a, _FakeStream())
        prep_b_send = sender.prepare_broadcast(idx_b, _FakeStream())
        prep_a_recv = receiver.prepare_broadcast(idx_a, _FakeStream())

        self.assertIsInstance(prep_a_send, tuple)
        self.assertEqual(len(prep_a_send), 2)
        self.assertEqual(prep_a_send.batch_epoch, 1)
        self.assertEqual(prep_b_send.batch_epoch, 2)
        self.assertEqual(prep_a_recv.batch_epoch, 1)

        with mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)
        ):
            # Interleaved prepare B on sender must not clobber A's epoch.
            sender.broadcast_loaded_layer(0, prep_a_send)
            receiver.broadcast_loaded_layer(0, prep_a_recv)
            torch.testing.assert_close(
                receiver.device_pool.kv_buffer[0][:3],
                sender.device_pool.kv_buffer[0][:3],
            )
            # Mismatched batch (sender B vs receiver A) must raise desync.
            sender.broadcast_loaded_layer(0, prep_b_send)
            with self.assertRaisesRegex(RuntimeError, "desync"):
                receiver.broadcast_loaded_layer(0, prep_a_recv)
            self.assertEqual(sender.p2p_ce._shm_abort.value, 1)

    def test_timeout_signals_abort_to_peer(self):
        transports, _ = self._make_mock_p2p_cluster(
            world_size=2, num_slots=2, slot_bytes=64, timeout_s=0.02
        )
        sender, receiver = transports
        buf = torch.zeros((4, 4), dtype=torch.uint8)
        idx = torch.arange(4, dtype=torch.int64)

        with mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)
        ):
            with self.assertRaises(TimeoutError):
                receiver.broadcast_layer(buf, idx, 4, src_dedup_rank=0)
            self.assertEqual(sender._shm_abort.value, 1)
            with self.assertRaisesRegex(RuntimeError, "aborted by peer"):
                sender.broadcast_layer(buf, idx, 4, src_dedup_rank=0)

    def test_rejects_row_larger_than_slot_bytes(self):
        transports, _ = self._make_mock_p2p_cluster(
            world_size=2, num_slots=2, slot_bytes=16
        )
        buf = torch.zeros((2, 32), dtype=torch.uint8)
        with mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)
        ):
            with self.assertRaisesRegex(ValueError, "SGLANG_MLA_DEDUP_P2P_SLOT_MB"):
                transports[0].broadcast_layer(buf, torch.tensor([0]), 32)

    def test_sparse_dsa_indexer_skips_zero_row_placeholder(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.is_src = True
        broadcaster.src_global_rank = 0
        broadcaster.group = object()
        broadcaster.p2p_ce = None
        broadcaster.device_pool = SimpleNamespace(
            kv_cache_dim=4,
            kv_buffer=[
                torch.ones((4, 4), dtype=torch.float32),
                torch.ones((4, 4), dtype=torch.float32),
            ],
        )
        broadcaster.kv_staging = torch.empty(16, dtype=torch.float32)
        broadcaster.idx_bufs = [
            torch.ones((2, 3), dtype=torch.uint8),
            torch.empty((0, 3), dtype=torch.uint8),
        ]
        broadcaster.idx_elem = 3
        broadcaster.idx_staging = torch.empty(12, dtype=torch.uint8)

        with mock.patch.object(torch.distributed, "broadcast") as bcast:
            broadcaster.broadcast_loaded_layer(
                0, (torch.tensor([0, 1]), torch.tensor([0]))
            )
            self.assertEqual(bcast.call_count, 2)
            bcast.reset_mock()
            broadcaster.broadcast_loaded_layer(
                1, (torch.tensor([0, 1]), torch.tensor([0]))
            )
            self.assertEqual(bcast.call_count, 1)

    def test_build_fallback_to_nccl_and_strict_mode(self):
        pool = SimpleNamespace(
            device=torch.device("cpu"),
            layer_num=2,
            kv_cache_dim=4,
            kv_buffer=[torch.zeros((4, 4), dtype=torch.float32) for _ in range(2)],
        )
        with (
            mock.patch.dict(
                os.environ,
                {"SGLANG_MLA_DEDUP_P2P_CE": "1", "SGLANG_MLA_DEDUP_P2P_CE_STRICT": "0"},
            ),
            mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.is_dp_attention_enabled",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                return_value=(0, 2),
            ),
            mock.patch.object(
                torch.distributed, "get_process_group_ranks", return_value=[0, 1]
            ),
            mock.patch.object(torch.distributed, "get_rank", return_value=0),
            mock.patch(
                "sglang.srt.distributed.parallel_state.create_custom_parallel_group",
                return_value="nccl_pg",
            ),
            mock.patch.object(MLAHostDedupBroadcaster, "_warmup_group") as warmup,
        ):
            bc = MLAHostDedupBroadcaster.build(pool, "tp_pg", None)
            self.assertFalse(bc.use_p2p_ce)
            self.assertEqual(bc.group, "nccl_pg")
            warmup.assert_called_once()

        with (
            mock.patch.dict(
                os.environ,
                {"SGLANG_MLA_DEDUP_P2P_CE": "1", "SGLANG_MLA_DEDUP_P2P_CE_STRICT": "1"},
            ),
            mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.is_dp_attention_enabled",
                return_value=False,
            ),
            mock.patch.object(
                torch.distributed, "get_process_group_ranks", return_value=[0, 1]
            ),
            mock.patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            with self.assertRaisesRegex(RuntimeError, "SGLANG_MLA_DEDUP_P2P_CE=1"):
                MLAHostDedupBroadcaster.build(pool, "tp_pg", None)

    def test_linker_broadcaster_accepts_p2p_ce_without_kv_staging(self):
        transports, _ = self._make_mock_p2p_cluster(
            world_size=2, num_slots=2, slot_bytes=64
        )
        pool = SimpleNamespace(
            components=[[torch.zeros((4, 8), dtype=torch.uint8)]],
            buffer_meta=[[(0, 8, 8)]],
            page_size=1,
            layer_mapping={0: 0},
        )
        pool_group = SimpleNamespace(
            rank_replicated=True, entry_map={"kv": pool}, num_layers=1
        )
        bc = LinkerMLADedupBroadcaster(
            pool_group, None, 0, p2p_ce=transports[0], group_ranks=[0, 1]
        )
        self.assertTrue(bc.use_p2p_ce)
        self.assertTrue(bc.is_src)
        self.assertIsNone(bc.kv_staging)
        bc.destroy()
        self.assertFalse(bc.use_p2p_ce)
        self.assertIsNone(bc.p2p_ce)

    def test_cleanup_stale_shm_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            stale = os.path.join(
                tmpdir, f"sglang_mla_dedup_{_SHM_HOST_TAG}_99999999_stale"
            )
            fresh = os.path.join(
                tmpdir, f"sglang_mla_dedup_{_SHM_HOST_TAG}_99999998_fresh"
            )
            unrelated = os.path.join(tmpdir, "other_file")
            for p in (stale, fresh, unrelated):
                with open(p, "wb") as fh:
                    fh.write(b"x")
            old_ts = 1_000_000.0
            os.utime(stale, (old_ts, old_ts))

            _cleanup_stale_shm_files(max_age_s=60.0, shm_dir=tmpdir)
            self.assertFalse(os.path.exists(stale))
            self.assertTrue(os.path.exists(fresh))
            self.assertTrue(os.path.exists(unrelated))

    def test_context_uses_p2p_ce_and_destroy(self):
        transports, _ = self._make_mock_p2p_cluster(
            world_size=2, num_slots=2, slot_bytes=64
        )
        bc = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        bc.p2p_ce = transports[0]
        bc.use_p2p_ce = True
        bc.is_src = True
        bc.group = None
        ctx = MLAHostDedupContext(bc, None, None)
        self.assertTrue(ctx.uses_p2p_ce)
        ctx.destroy()
        self.assertFalse(ctx.uses_p2p_ce)


if __name__ == "__main__":
    unittest.main()
