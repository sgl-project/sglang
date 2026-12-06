# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Weight Cache Daemon Phase 1 RL runtime hot-swap.

Covers:
1. VmmReservation.unmap_range() / remap_existing() preserving VA base & PROT_READ
2. PinnedVmmLayout & plan_vmm_pack_pinned() deterministic packing & drift rejection
3. VmmAllocationPool refcounting, delta block reuse, os.pipe() lease EOF reclaim
4. load_diff layout_digest, scalar op change -> need_graph_recapture, in-place ops
5. StreamingWeightReceiver BUCKET_ACK fence & END_OF_STREAM completeness check
6. WeightCacheDaemon selectors loop + IngestWorker non-blocking RPCs + lease POLLHUP
7. 3-phase world_group transaction (Vote 1 zero-side-effect abort, Vote 2
   deadlock-free single-rank remap failure, Vote 3 commit)
8. SchedulerWeightUpdaterManager Mode A (Sleep/Wake skipping _export_static_state)
   and Mode B (/update_weights_from_cache)
"""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.constants import (
    GPU_MEMORY_TYPE_KV_CACHE,
    GPU_MEMORY_TYPE_WEIGHTS,
)
from sglang.srt.managers.io_struct import (
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightsFromCacheReqInput,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.utils.cuda_vmm_utils import VmmReservation
from sglang.srt.weight_cache import load_diff
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.daemon_loader import (
    DaemonRegistry,
    PreparedRunnerHotswap,
)
from sglang.srt.weight_cache.hotswap import (
    HotswapIncompatibleError,
    IngestWorker,
    StreamBucket,
    StreamingIngestError,
    StreamingWeightReceiver,
    apply_manifest_plain_ops,
    compute_manifest_layout_digest,
    diff_manifest_hotswap,
    run_three_phase_hotswap,
)
from sglang.srt.weight_cache.protocol import (
    handshake_with_daemon,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.load_diff_format import decode_manifest
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import (
    VMM_FD_BACKEND,
    VmmAllocationPool,
    VmmFdTransport,
    VmmFdTransportBackend,
)
from sglang.srt.weight_cache.vmm_layout import (
    PinnedVmmLayout,
    plan_vmm_pack,
    plan_vmm_pack_pinned,
)

CPU = torch.device("cpu")


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


class _FakeCudaDriver:
    """Strict fake CUDA VMM driver tracking reservations, mappings, access, handles."""

    class CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_OUT_OF_MEMORY = 2

    class CUmemAllocationHandleType:
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1

    class CUmemAccess_flags:
        CU_MEM_ACCESS_FLAGS_PROT_READ = 1
        CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

    class CUmemLocationType:
        CU_MEM_LOCATION_TYPE_DEVICE = 1

    class CUmemAccessDesc:
        def __init__(self):
            self.location = SimpleNamespace(type=0, id=0)
            self.flags = 0

    def __init__(self):
        self.next_base = 0x1000_0000
        self.next_handle = 100
        self.reserved: dict[int, int] = {}
        self.mapped: dict[tuple[int, int], int] = {}
        self.access: dict[tuple[int, int], int] = {}
        self.live_handles: set[int] = set()
        self.freed_bases: list[int] = []
        self.unmap_calls: list[tuple[int, int]] = []
        self.fail_on_map_handle: int | None = None

    def cuMemAddressReserve(self, size, alignment, requested, flags):
        base = self.next_base
        self.next_base += size + alignment
        self.reserved[base] = size
        return (0, base)

    def cuMemAddressFree(self, base, size):
        self.reserved.pop(base, None)
        self.freed_bases.append(base)
        return (0,)

    def cuMemCreate(self, size, prop, flags):
        h = self.next_handle
        self.next_handle += 1
        self.live_handles.add(h)
        return (0, h)

    def cuMemRelease(self, handle):
        self.live_handles.discard(handle)
        return (0,)

    def cuMemMap(self, addr, size, offset, handle, flags):
        if self.fail_on_map_handle is not None and handle == self.fail_on_map_handle:
            return (self.CUresult.CUDA_ERROR_OUT_OF_MEMORY,)
        self.mapped[(addr, size)] = handle
        return (0,)

    def cuMemUnmap(self, addr, size):
        self.unmap_calls.append((addr, size))
        self.mapped.pop((addr, size), None)
        self.access.pop((addr, size), None)
        return (0,)

    def cuMemSetAccess(self, addr, size, descs, count):
        self.access[(addr, size)] = descs[0].flags
        return (0,)


class TestVmmReservationRemap(unittest.TestCase):
    def test_unmap_and_remap_preserves_va_base_and_read_only_access(self):
        drv = _FakeCudaDriver()
        with mock.patch.object(cuda_vmm_utils, "_get_cuda_driver", return_value=drv):
            res = VmmReservation(4096, prop=None, device_id=0, alignment=2048, read_only=True)
            base = res.base
            res.map_existing(0, 2048, handle=11)
            res.map_existing(2048, 2048, handle=12)
            self.assertEqual(res.mapped_ranges, [(0, 2048), (2048, 2048)])
            self.assertEqual(
                drv.access[(base, 2048)], drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
            )

            # Mode A Sleep: unmap everything, VA base stays reserved
            unmapped = res.unmap_range(None, release_handles=False)
            self.assertEqual(set(unmapped), {(0, 2048), (2048, 2048)})
            self.assertEqual(res.mapped_ranges, [])
            self.assertEqual(drv.freed_bases, [])
            self.assertIn(base, drv.reserved)

            # Mode A Wake: remap new handles at exact same VA
            res.remap_existing([(0, 2048, 21), (2048, 2048, 22)])
            self.assertEqual(res.base, base)
            self.assertEqual(drv.mapped[(base, 2048)], 21)
            self.assertEqual(drv.mapped[(base + 2048, 2048)], 22)
            self.assertEqual(
                drv.access[(base + 2048, 2048)],
                drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ,
            )

            # Delta remap: only second block
            res.unmap_range([(2048, 2048)], release_handles=False)
            self.assertEqual(res.mapped_ranges, [(0, 2048)])
            res.remap_existing([(2048, 2048, 32)])
            self.assertEqual(drv.mapped[(base, 2048)], 21)
            self.assertEqual(drv.mapped[(base + 2048, 2048)], 32)
            res.close()
            self.assertEqual(drv.freed_bases, [base])

    def test_remap_failure_rolls_back_partial_mappings_without_freeing_va(self):
        drv = _FakeCudaDriver()
        drv.fail_on_map_handle = 99
        with mock.patch.object(cuda_vmm_utils, "_get_cuda_driver", return_value=drv):
            res = VmmReservation(4096, prop=None, device_id=0, alignment=2048, read_only=True)
            with self.assertRaises(RuntimeError):
                res.remap_existing([(0, 2048, 50), (2048, 2048, 99)])
            # First mapping rolled back, reservation still alive
            self.assertEqual(res.mapped_ranges, [])
            self.assertEqual(drv.mapped, {})
            self.assertEqual(drv.freed_bases, [])
            res.close()


class TestPinnedVmmLayout(unittest.TestCase):
    def test_pinned_pack_reproduces_exact_slots_and_supports_delta(self):
        t0 = torch.arange(1024, dtype=torch.uint8)
        t1 = torch.arange(2048, dtype=torch.uint8)
        plan0 = plan_vmm_pack(
            {"0": (t0, True), "1": (t1, True)},
            device=CPU,
            granularity=4096,
            max_alloc_bytes=2048,
        )
        pinned = PinnedVmmLayout.from_plan(plan0)
        self.assertEqual(len(pinned.alloc_sizes), 2)

        # v1: same shapes/dtypes, different byte values
        v1_t0 = torch.full((1024,), 7, dtype=torch.uint8)
        v1_t1 = torch.full((2048,), 9, dtype=torch.uint8)
        plan1 = plan_vmm_pack_pinned(
            {"0": (v1_t0, True), "1": (v1_t1, True)}, pinned=pinned, device=CPU
        )
        self.assertEqual(plan1.alloc_sizes, list(pinned.alloc_sizes))
        self.assertEqual(plan1.entries, pinned.entries)
        self.assertEqual(len(plan1.slots), 2)

        # Delta pack: only allocation 1 changed
        delta_plan = plan_vmm_pack_pinned(
            {"0": (v1_t0, True), "1": (v1_t1, True)},
            pinned=pinned,
            device=CPU,
            changed_alloc_indices=[1],
        )
        self.assertEqual([s.alloc_index for s in delta_plan.slots], [1])

    def test_pinned_pack_rejects_size_or_key_drift(self):
        t0 = torch.zeros(1024, dtype=torch.uint8)
        plan0 = plan_vmm_pack(
            {"0": (t0, True)}, device=CPU, granularity=4096, max_alloc_bytes=4096
        )
        pinned = PinnedVmmLayout.from_plan(plan0)
        with self.assertRaises(ValueError):
            plan_vmm_pack_pinned(
                {"0": (torch.zeros(2048, dtype=torch.uint8), True)},
                pinned=pinned,
                device=CPU,
            )
        with self.assertRaises(ValueError):
            plan_vmm_pack_pinned(
                {"0": (t0, True), "extra": (t0, True)}, pinned=pinned, device=CPU
            )


class TestVmmAllocationPoolAndPipeLease(unittest.TestCase):
    def test_refcount_pipe_lease_eof_and_delta_reuse(self):
        released: list[str] = []
        pool = VmmAllocationPool(release_fn=lambda h: released.append(h))
        before_fds = _open_fd_count()

        # v0 owns blocks H0 (100B) and H1 (200B)
        v0_ids = pool.register_version(
            ("tagA", "v0"), [("H0", 100, None), ("H1", 200, None)]
        )
        self.assertEqual(pool.live_bytes, 300)

        # Client acquires lease on v0
        lease0, r_fd0, w_fd0 = pool.open_lease(("tagA", "v0"))
        self.assertEqual(pool.active_lease_count, 1)

        # v1 reuses H0 (unchanged) and allocates fresh H1_v1 (200B)
        pool.register_version(
            ("tagA", "v1"), [("H0", 100, v0_ids[0]), ("H1_v1", 200, None)]
        )
        self.assertEqual(pool.live_bytes, 500)

        # Evict v0 while client still holds lease0 -> H1 stays alive!
        freed_now = pool.unpin_version(("tagA", "v0"))
        self.assertEqual(freed_now, 0)
        self.assertEqual(released, [])

        # Client acquires v1 lease (covers BOTH reused H0 and new H1_v1!)
        lease1, r_fd1, w_fd1 = pool.open_lease(("tagA", "v1"))
        self.assertEqual(pool.active_lease_count, 2)

        # Client commits swap and closes v0 lease -> H1 is immediately reclaimed, H0 stays!
        os.close(w_fd0)
        expired, freed_count = pool.on_lease_fd_event(r_fd0)
        self.assertTrue(expired)
        self.assertEqual(freed_count, 1)
        self.assertEqual(released, ["H1"])
        self.assertEqual(pool.live_bytes, 300)

        # Evict v1 while lease1 is still held -> H0 & H1_v1 stay alive
        self.assertEqual(pool.unpin_version(("tagA", "v1")), 0)
        self.assertEqual(pool.live_bytes, 300)

        # Client dies / closes w_fd1 -> poll_expired_leases reclaims BOTH H0 and H1_v1
        os.close(w_fd1)
        self.assertEqual(pool.poll_expired_leases(), 1)
        self.assertEqual(set(released), {"H1", "H0", "H1_v1"})
        self.assertEqual(pool.live_bytes, 0)
        self.assertEqual(pool.active_lease_count, 0)
        self.assertEqual(_open_fd_count(), before_fds)

    def test_abort_lease_cleans_up_fds_and_refs(self):
        released: list[str] = []
        pool = VmmAllocationPool(release_fn=lambda h: released.append(h))
        before_fds = _open_fd_count()
        pool.register_version(("tag", "v0"), [("H0", 64, None)])
        lease_id, _r_fd, w_fd = pool.open_lease(("tag", "v0"))
        pool.abort_lease(lease_id)
        os.close(w_fd)
        self.assertEqual(pool.active_lease_count, 0)
        self.assertEqual(pool.unpin_version(("tag", "v0")), 1)
        self.assertEqual(released, ["H0"])
        self.assertEqual(_open_fd_count(), before_fds)


class _ToyRLModel(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.linear = nn.Linear(hidden, hidden, bias=False)
        self.register_buffer("scale_buf", torch.ones(hidden, dtype=torch.float32))
        self.k_scale: float = 1.0


def _make_toy_spec() -> LoadSpec:
    return LoadSpec(
        checkpoint_id="toy",
        model_arch="ToyRLModel",
        model_class="ToyRLModel",
        hf_config_hash="hf0",
        dtype="float32",
        role="draft",
        draft_model_idx=None,
        quant_method="",
        quant_config_hash="",
        quant_files_hash="",
        weight_files="",
        tp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        moe_cp_size=1,
        moe_dense_tp_size=None,
        enable_dp_lm_head=False,
        pp_layer_partition=None,
        tp_rank=0,
        pp_rank=0,
        moe_dp_rank=0,
        moe_ep_rank=0,
        ep_num_redundant_experts=0,
        enable_eplb=False,
        init_expert_location=None,
        expert_placement="",
        moe_a2a_backend="",
        moe_runner_backend="",
        fp4_gemm_runner_backend="",
        fp8_gemm_runner_backend="",
        bf16_gemm_backend="",
        flashinfer_cutedsl_swap_ab=None,
        enable_fp32_lm_head=False,
        device_capability="cpu",
        torch_version="2.0",
    )


def _export_toy_manifest(
    *,
    weight_val: float,
    scale_val: float = 1.0,
    k_scale: float = 1.0,
    hidden: int = 8,
    version: str = "v0",
) -> tuple[SnapshotManifest, dict[str, torch.Tensor]]:
    model = _ToyRLModel(hidden=hidden)
    constructed = load_diff.record_construction(model)
    with torch.no_grad():
        model.linear.weight.fill_(weight_val)
        model.scale_buf.fill_(scale_val)
        model.k_scale = k_scale
    spec = _make_toy_spec()
    storages, load_diff_bytes = load_diff.export(
        model=model, constructed=constructed, spec=spec
    )
    decoded = decode_manifest(load_diff_bytes)
    metas = {
        str(sid): StorageMeta(
            nbytes=entry.nbytes,
            device=entry.where,
            sharing="shared_ro",
            digest=f"blake3:{entry.digest.hex()}",
        )
        for sid, entry in enumerate(decoded.storages)
        if entry.nbytes > 0
    }
    manifest = SnapshotManifest(
        version=version,
        spec_digest=spec.digest(),
        policy_digest="policy-toy",
        source={"kind": VMM_FD_BACKEND},
        storages=metas,
        load_diff=load_diff_bytes,
        attestation=b"",
    )
    return manifest, storages


class TestManifestLayoutDigestAndGraphSafety(unittest.TestCase):
    def test_value_change_keeps_layout_digest_and_zero_recapture(self):
        m0, _ = _export_toy_manifest(weight_val=1.0, k_scale=1.0, version="v0")
        m1, _ = _export_toy_manifest(weight_val=2.0, k_scale=1.0, version="v1")
        self.assertEqual(
            compute_manifest_layout_digest(m0),
            compute_manifest_layout_digest(m1),
        )
        diff = diff_manifest_hotswap(m0, m1)
        self.assertFalse(diff.ops_changed)
        self.assertFalse(diff.need_graph_recapture)
        # Only weight storage changed; scale_buf stayed identical
        self.assertEqual(len(diff.changed_storage_names), 1)

    def test_plain_scalar_change_triggers_recapture_and_applies_in_place(self):
        m0, _ = _export_toy_manifest(weight_val=1.0, k_scale=1.0, version="v0")
        m1, _ = _export_toy_manifest(weight_val=2.0, k_scale=0.25, version="v1")
        diff = diff_manifest_hotswap(m0, m1)
        self.assertTrue(diff.ops_changed)
        self.assertTrue(diff.need_graph_recapture)

        live_model = _ToyRLModel(hidden=8)
        live_model.k_scale = 1.0
        apply_manifest_plain_ops(live_model, m1, device=CPU)
        self.assertAlmostEqual(live_model.k_scale, 0.25)

    def test_shape_change_rejected_by_layout_digest(self):
        m0, _ = _export_toy_manifest(weight_val=1.0, hidden=8, version="v0")
        m1, _ = _export_toy_manifest(weight_val=1.0, hidden=16, version="v1")
        with self.assertRaises(HotswapIncompatibleError):
            diff_manifest_hotswap(m0, m1)


class TestStreamingWeightReceiver(unittest.TestCase):
    def test_bucket_ack_fence_and_completeness_check(self):
        # Producer reuses the exact same staging tensor across buckets after ACK
        staging = torch.zeros(4, dtype=torch.float32)
        acked: list[int] = []
        synced = [0]

        def producer():
            staging.fill_(1.0)
            yield StreamBucket(bucket_id=0, weights=[("w0", staging)])
            # Safe to overwrite staging now because bucket 0 was ACK'd after clone+sync
            self.assertEqual(acked, [0])
            staging.fill_(2.0)
            yield StreamBucket(bucket_id=1, weights=[("w1", staging)])
            self.assertEqual(acked, [0, 1])
            yield StreamBucket(
                bucket_id=2, weights=[], is_end=True, expected_keys=["w0", "w1"]
            )

        receiver = StreamingWeightReceiver(
            producer(),
            ack_fn=lambda bid: acked.append(bid),
            clone_to_daemon=True,
            sync_fn=lambda: synced.__setitem__(0, synced[0] + 1),
        )
        collected = dict(receiver)
        self.assertTrue(receiver.completed)
        self.assertEqual(acked, [0, 1, 2])
        self.assertEqual(synced[0], 2)
        self.assertTrue(torch.allclose(collected["w0"], torch.ones(4)))
        self.assertTrue(torch.allclose(collected["w1"], torch.full((4,), 2.0)))

    def test_missing_end_marker_or_missing_key_raises(self):
        abrupt = StreamingWeightReceiver(
            [StreamBucket(bucket_id=0, weights=[("w0", torch.ones(2))])]
        )
        with self.assertRaises(StreamingIngestError):
            list(abrupt)

        incomplete = StreamingWeightReceiver(
            [
                StreamBucket(bucket_id=0, weights=[("w0", torch.ones(2))]),
                StreamBucket(
                    bucket_id=1,
                    weights=[],
                    is_end=True,
                    expected_keys=["w0", "k_proj"],
                ),
            ]
        )
        with self.assertRaises(StreamingIngestError):
            list(incomplete)

        duplicate = StreamingWeightReceiver(
            [
                StreamBucket(bucket_id=0, weights=[("w0", torch.ones(2))]),
                StreamBucket(bucket_id=1, weights=[("w0", torch.ones(2))]),
                StreamBucket(bucket_id=2, weights=[], is_end=True),
            ]
        )
        with self.assertRaises(StreamingIngestError):
            list(duplicate)


class _FakeDaemonVmmTransport(VmmFdTransport):
    """Test double that exports memfds instead of CUDA POSIX fds."""

    def __init__(self, alloc_sizes: list[int], entries: dict[str, dict]):
        backend = VmmFdTransportBackend(
            device=CPU, prop=None, granularity=4096, max_alloc_bytes=4096
        )
        backend._alloc_sizes = list(alloc_sizes)
        backend._handles = [f"H{i}" for i in range(len(alloc_sizes))]
        backend._handles_owned_by_pool = True
        super().__init__(backend=backend)
        self._entries = entries
        self._host = {}
        self._pinned_layout = PinnedVmmLayout.from_wire(entries, alloc_sizes)

        def _fake_export(alloc_indices=None):
            idxs = range(len(alloc_sizes)) if alloc_indices is None else alloc_indices
            return [os.memfd_create(f"alloc_{i}") for i in idxs]

        backend._export_fds = _fake_export  # type: ignore[method-assign]


class TestDaemonSelectorsAndIngestWorker(unittest.TestCase):
    def _rpc(self, sock_path: str, req: dict) -> dict:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.connect(sock_path)
        with s:
            handshake_with_daemon(s)
            send_msg(s, req)
            return recv_msg(s)

    def test_selectors_lease_reclaim_fetch_delta_and_nonblocking_reload(self):
        before_fds = _open_fd_count()
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "daemon.sock")
            ready_path = os.path.join(tmpdir, "daemon.ready")

            released: list[str] = []
            pool = VmmAllocationPool(release_fn=lambda h: released.append(h))
            registry = DaemonRegistry()

            entries = {
                "0": {
                    "alloc_index": 0,
                    "offset": 0,
                    "storage_nbytes": 64,
                    "storage_offset": 0,
                    "shape": [64],
                    "stride": [1],
                    "dtype": "uint8",
                    "is_param": True,
                },
                "1": {
                    "alloc_index": 1,
                    "offset": 0,
                    "storage_nbytes": 64,
                    "storage_offset": 0,
                    "shape": [64],
                    "stride": [1],
                    "dtype": "uint8",
                    "is_param": True,
                },
            }
            manifest = SnapshotManifest(
                version="ver0",
                spec_digest="tag0",
                policy_digest="pol0",
                source={"kind": VMM_FD_BACKEND},
                storages={
                    "0": StorageMeta(nbytes=64, device="cuda:0", sharing="shared_ro"),
                    "1": StorageMeta(nbytes=64, device="cuda:0", sharing="shared_ro"),
                },
                load_diff=b"",
                attestation=b"",
            )
            transport = _FakeDaemonVmmTransport([4096, 4096], entries)
            registry.stage("tag0", manifest, transport)
            registry.show("grp0", "ver0")
            pool.register_version(
                ("tag0", "ver0"), [("H0", 4096, None), ("H1", 4096, None)]
            )

            reload_started = threading.Event()
            reload_release = threading.Event()

            def _slow_reload(*, model_path, op_id, parent_version):
                reload_started.set()
                reload_release.wait(timeout=5.0)
                return {"model_path": model_path, "op_id": op_id}

            daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
            daemon.gpu_id = 0
            daemon.socket_path = sock_path
            daemon.ready_path = ready_path
            daemon.config = {}
            daemon.transport_name = VMM_FD_BACKEND
            daemon.registry = registry
            daemon.packings = {}
            daemon._packings_by_tag = {}
            daemon.preloaded_weights_bytes = 8192
            daemon._preloaded_bytes_by_tag = {"tag0": 8192}
            daemon.allocation_pool = pool
            daemon._selector = None
            daemon._ingest_worker = None
            daemon._ingest_futures = {}
            daemon._reload_fn = _slow_reload
            daemon._running = False

            t = threading.Thread(target=daemon.serve, daemon=True)
            t.start()
            try:
                deadline = time.monotonic() + 5.0
                while not os.path.exists(ready_path) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(os.path.exists(ready_path))

                # 1. Start slow reload on IngestWorker -> returns immediately!
                acc = self._rpc(
                    sock_path,
                    {
                        "type": "reload_from_path",
                        "op_id": "op-reload-1",
                        "model_path": "/tmp/step1",
                    },
                )
                self.assertEqual(acc["status"], "accepted")
                self.assertTrue(reload_started.wait(timeout=3.0))

                # 2. While reload is blocked, selectors loop still serves status & fetch_delta!
                st = self._rpc(sock_path, {"type": "status", "op_id": "op-reload-1"})
                self.assertEqual(st["op_status"], "pending")
                self.assertEqual(st["in_flight_op_id"], "op-reload-1")

                # 3. fetch_delta requests only alloc [1], but lease covers BOTH H0 and H1!
                from sglang.srt.weight_cache.transport import recv_fds

                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(5.0)
                s.connect(sock_path)
                with s:
                    handshake_with_daemon(s)
                    send_msg(
                        s,
                        {
                            "type": "fetch_delta",
                            "tag": "tag0",
                            "version": "ver0",
                            "alloc_indices": [1],
                        },
                    )
                    reply = recv_msg(s)
                    self.assertEqual(reply["status"], "ok")
                    meta = recv_msg(s)
                    self.assertTrue(meta["has_lease_fd"])
                    self.assertEqual(meta["alloc_indices"], [1])
                    # 1 lease_fd + 1 delta alloc_fd = 2 fds
                    fds = recv_fds(s, 2)
                lease_fd, alloc_fd = fds[0], fds[1]
                os.close(alloc_fd)

                # 4. Evict ver0 while client holds lease_fd -> STILL 0 allocations freed
                ev = self._rpc(
                    sock_path, {"type": "evict", "tag": "tag0", "version": "ver0"}
                )
                self.assertEqual(ev["evicted_count"], 1)
                self.assertEqual(ev["released_allocs"], 0)
                self.assertEqual(ev["active_leases"], 1)
                self.assertEqual(ev["live_bytes"], 8192)

                # 5. Client closes lease_fd -> selectors POLLHUP reclaims BOTH H0 and H1!
                os.close(lease_fd)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    st2 = self._rpc(sock_path, {"type": "status"})
                    if st2["live_bytes"] == 0:
                        break
                    time.sleep(0.02)
                self.assertEqual(st2["active_leases"], 0)
                self.assertEqual(st2["live_bytes"], 0)
                self.assertEqual(set(released), {"H0", "H1"})

                # 6. Unblock reload and confirm op_status transitions to succeeded
                reload_release.set()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    st3 = self._rpc(
                        sock_path, {"type": "status", "op_id": "op-reload-1"}
                    )
                    if st3["op_status"] == "succeeded":
                        break
                    time.sleep(0.02)
                self.assertEqual(st3["op_status"], "succeeded")
            finally:
                daemon._running = False
                t.join(timeout=5.0)
        self.assertEqual(_open_fd_count(), before_fds)

    def test_ingest_worker_invokes_error_ballot_on_failure(self):
        worker = IngestWorker()
        ballots: list[str] = []
        try:
            fut = worker.submit(
                op_id="op-err",
                parent_version="v0",
                fn=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
                on_error_ballot=lambda exc: ballots.append(str(exc)),
            )
            with self.assertRaises(RuntimeError):
                fut.result(timeout=3.0)
            self.assertEqual(ballots, ["boom"])
        finally:
            worker.close()


class TestThreePhaseHotswapAndSchedulerIntegration(unittest.TestCase):
    def _run_two_rank(self, rank_specs: list[dict]):
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        shared: dict[str, list] = {}
        results: list = [None, None]

        def make_vote(rank: int):
            def vote(phase: str, proposal, local_error):
                with lock:
                    shared.setdefault(phase, [None, None])[rank] = (
                        proposal,
                        local_error,
                    )
                barrier.wait(timeout=5.0)
                entries = list(shared[phase])
                errors = list(
                    dict.fromkeys(e for _, e in entries if e is not None)
                )
                props = [p for p, _ in entries]
                return (not errors, props, " | ".join(errors) or "Success")

            return vote

        def worker(rank: int):
            spec = rank_specs[rank]
            results[rank] = run_three_phase_hotswap(
                op_id=spec.get("op_id", "op1"),
                target_versions=spec.get("target_versions", {"target": "v1"}),
                need_graph_recapture=spec.get("need_graph_recapture", False),
                preflight_error=spec.get("preflight_error"),
                vote_fn=make_vote(rank),
                apply_local_fn=spec["apply"],
                post_remap_sync_fn=spec["sync"],
                commit_local_fn=spec["commit"],
                abort_local_fn=spec["abort"],
            )

        threads = [
            threading.Thread(target=worker, args=(0,)),
            threading.Thread(target=worker, args=(1,)),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
        return results

    def test_three_phase_happy_path_and_or_recapture(self):
        events = [[], []]
        res = self._run_two_rank(
            [
                {
                    "need_graph_recapture": False,
                    "apply": lambda: events[0].append("apply"),
                    "sync": lambda rec: events[0].append(("sync", rec)),
                    "commit": lambda: events[0].append("commit"),
                    "abort": lambda: events[0].append("abort"),
                },
                {
                    "need_graph_recapture": True,
                    "apply": lambda: events[1].append("apply"),
                    "sync": lambda rec: events[1].append(("sync", rec)),
                    "commit": lambda: events[1].append("commit"),
                    "abort": lambda: events[1].append("abort"),
                },
            ]
        )
        self.assertTrue(all(r.success for r in res))
        self.assertTrue(all(r.recaptured_graphs for r in res))
        self.assertEqual(events[0], ["apply", ("sync", True), "commit"])
        self.assertEqual(events[1], ["apply", ("sync", True), "commit"])

    def test_vote1_failure_aborts_cleanly_with_zero_side_effects(self):
        events = [[], []]
        res = self._run_two_rank(
            [
                {
                    "preflight_error": None,
                    "apply": lambda: events[0].append("apply"),
                    "sync": lambda rec: events[0].append("sync"),
                    "commit": lambda: events[0].append("commit"),
                    "abort": lambda: events[0].append("abort"),
                },
                {
                    "preflight_error": "layout_digest mismatch",
                    "apply": lambda: events[1].append("apply"),
                    "sync": lambda rec: events[1].append("sync"),
                    "commit": lambda: events[1].append("commit"),
                    "abort": lambda: events[1].append("abort"),
                },
            ]
        )
        self.assertTrue(all(not r.success and not r.weights_corrupted for r in res))
        self.assertEqual(events[0], ["abort"])
        self.assertEqual(events[1], ["abort"])

    def test_vote2_failure_prevents_collective_hang_and_locks_corrupted(self):
        events = [[], []]

        def fail_remap():
            events[0].append("apply_fail")
            raise RuntimeError("cuMemMap OOM")

        # If rank 1 entered sync() with a barrier while rank 0 failed, it would hang!
        def must_not_run_sync(rec):
            events[1].append("BAD_SYNC_ENTERED")
            raise AssertionError("rank 1 entered post-remap collective after rank 0 remap failed")

        res = self._run_two_rank(
            [
                {
                    "apply": fail_remap,
                    "sync": must_not_run_sync,
                    "commit": lambda: events[0].append("commit"),
                    "abort": lambda: events[0].append("abort"),
                },
                {
                    "apply": lambda: events[1].append("apply_ok"),
                    "sync": must_not_run_sync,
                    "commit": lambda: events[1].append("commit"),
                    "abort": lambda: events[1].append("abort"),
                },
            ]
        )
        self.assertTrue(all(not r.success and r.weights_corrupted for r in res))
        self.assertEqual(events[0], ["apply_fail", "abort"])
        self.assertEqual(events[1], ["apply_ok", "abort"])

    def test_scheduler_mode_a_sleep_wake_and_mode_b_hotswap(self):
        """Verify SchedulerWeightUpdaterManager skips _export_static_state on vmm_fd,
        supports Mode A Sleep/Wake + Mode B update_weights_from_cache."""
        calls: list = []

        class _FakeLoader:
            supports_vmm_hotswap = True

            def __init__(self):
                self.version = "v0"

            def suspend_vmm(self, *, evict_daemon: bool = False):
                calls.append(("suspend_vmm", evict_daemon))

            def prepare_hotswap(self, *, model=None, target_version=None, allow_delta=True):
                ver = target_version or "v1"
                calls.append(("prepare", ver, allow_delta))
                return PreparedRunnerHotswap(
                    manifest=SnapshotManifest(
                        version=ver,
                        spec_digest="s",
                        policy_digest="p",
                        source={},
                        storages={},
                        load_diff=b"",
                        attestation=b"",
                    ),
                    diff=SimpleNamespace(ops_changed=False, need_graph_recapture=False),
                    vmm_swap=SimpleNamespace(abort=lambda: calls.append(("abort", ver))),
                    version_changed=(ver != self.version),
                    need_graph_recapture=False,
                )

            def apply_hotswap(self, prep):
                calls.append(("apply", prep.manifest.version))

            def post_remap_sync(self, prep, *, model=None):
                calls.append(("sync", prep.manifest.version))

            def commit_hotswap(self, prep):
                self.version = prep.manifest.version
                calls.append(("commit", prep.manifest.version))

            def abort_hotswap(self, prep):
                prep.vmm_swap.abort()

        loader = _FakeLoader()
        runner = SimpleNamespace(
            loader=loader,
            model=_ToyRLModel(),
            decode_cuda_graph_runner=None,
            prefill_cuda_graph_runner=None,
        )
        tp_worker = SimpleNamespace(
            model_runner=runner,
            weight_update_runners=lambda: [("target", runner)],
        )
        mem_saver = SimpleNamespace(
            pause=lambda tag: calls.append(("mem_saver_pause", tag)),
            resume=lambda tag: calls.append(("mem_saver_resume", tag)),
        )
        flushed = [0]

        mgr = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
        mgr.tp_worker = tp_worker
        mgr.draft_worker = None
        mgr.memory_saver_adapter = mem_saver
        mgr.flush_cache = lambda **kw: (flushed.__setitem__(0, flushed[0] + 1) or True)
        mgr.is_fully_idle = lambda **kw: True
        mgr.scheduler = None
        mgr.metrics_collector = None
        mgr.offload_tags = set()
        mgr.stashed_model_static_state = None
        mgr._session = None
        mgr._plugin_state = {}
        mgr._vmm_weights_suspended = False
        mgr._vmm_weights_corrupted = False
        mgr.tp_cpu_group = None

        fake_device_mod = SimpleNamespace(synchronize=lambda: None)
        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda obj: [obj],
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater._export_static_state",
                side_effect=AssertionError("_export_static_state must be skipped on vmm_fd"),
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater._import_static_state",
                side_effect=AssertionError("_import_static_state must be skipped on vmm_fd"),
            ),
            mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_replicated_peer_seed_rejection",
                return_value=None,
            ),
            mock.patch(
                "torch.get_device_module", return_value=fake_device_mod
            ),
        ):
            # Mode A Sleep (KV + weights)
            rel_out = mgr.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(
                    tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS],
                    evict_weight_cache=True,
                )
            )
            self.assertTrue(rel_out.success)
            self.assertTrue(mgr._vmm_weights_suspended)
            self.assertIn(("suspend_vmm", True), calls)
            self.assertNotIn(("mem_saver_pause", GPU_MEMORY_TYPE_WEIGHTS), calls)

            # Mode B while suspended is refused cleanly
            bad_b = mgr.update_weights_from_cache(
                UpdateWeightsFromCacheReqInput(target_version="v1")
            )
            self.assertFalse(bad_b.success)

            # Mode A Wake to v1 (allow_delta=False because pages were unmapped)
            res_out = mgr.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(
                    tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS],
                    weight_version="v1",
                )
            )
            self.assertTrue(res_out.success)
            self.assertFalse(mgr._vmm_weights_suspended)
            self.assertEqual(loader.version, "v1")
            self.assertIn(("prepare", "v1", False), calls)
            self.assertNotIn(("mem_saver_resume", GPU_MEMORY_TYPE_WEIGHTS), calls)

            # Mode B live hot-swap v1 -> v2 (allow_delta=True)
            b_out = mgr.update_weights_from_cache(
                UpdateWeightsFromCacheReqInput(
                    target_version="v2", op_id="op-b-1", allow_delta=True
                )
            )
            self.assertTrue(b_out.success)
            self.assertEqual(b_out.op_id, "op-b-1")
            self.assertEqual(loader.version, "v2")
            self.assertIn(("prepare", "v2", True), calls)
            # Flushed once on Sleep KV release, once on v0->v1 wake, once on v1->v2 swap
            self.assertEqual(flushed[0], 3)


if __name__ == "__main__":
    unittest.main()
