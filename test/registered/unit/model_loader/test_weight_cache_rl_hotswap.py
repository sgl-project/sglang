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
    capture_baseline_plain_values,
    check_hotswap_derived_caches,
    compute_manifest_layout_digest,
    diff_manifest_hotswap,
    preflight_hotswap_expert_map,
    run_three_phase_hotswap,
    validate_post_hotswap,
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
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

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
            device="cpu",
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
                return {
                    "evicted_count": 1 if evict_daemon else 0,
                    "released_allocs": 2 if evict_daemon else 0,
                    "remaining_leases": 0,
                    "live_cache_bytes": 0,
                }

            def prepare_hotswap(
                self,
                *,
                model=None,
                runner=None,
                draft_worker=None,
                target_version=None,
                allow_delta=True,
            ):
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

            def apply_hotswap(self, prep, *, model=None):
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
        mgr._vmm_hotswap_in_progress = False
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
            self.assertEqual(rel_out.released_allocs, 2)
            self.assertTrue(mgr._vmm_weights_suspended)
            self.assertTrue(mgr.is_serving_blocked())
            self.assertIn(("suspend_vmm", True), calls)
            self.assertNotIn(("mem_saver_pause", GPU_MEMORY_TYPE_WEIGHTS), calls)

            # Mode B while suspended is refused cleanly
            bad_b = mgr.update_weights_from_cache(
                UpdateWeightsFromCacheReqInput(target_version="v1")
            )
            self.assertFalse(bad_b.success)

            # Mode A Wake to v1 (allow_delta=False because pages were unmapped)
            # KV cache MUST resume BEFORE hot-swap prepare/recapture!
            res_out = mgr.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(
                    tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS],
                    weight_version="v1",
                )
            )
            self.assertTrue(res_out.success)
            self.assertFalse(mgr._vmm_weights_suspended)
            self.assertFalse(mgr.is_serving_blocked())
            self.assertEqual(loader.version, "v1")
            self.assertIn(("prepare", "v1", False), calls)
            self.assertLess(
                calls.index(("mem_saver_resume", GPU_MEMORY_TYPE_KV_CACHE)),
                calls.index(("prepare", "v1", False)),
            )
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


class TestHotswapEdgeCasesAndFailureModes(unittest.TestCase):
    """Regression tests for VMM hot-swap edge cases, failure paths, and protocol compatibility."""

    def test_streaming_mandatory_clone_deferred_dict_and_daemon_expected_keys(
        self,
    ):
        # clone_to_daemon=False is explicitly forbidden because deferred-read
        # loaders (e.g. DeepSeek dict(weights)) read tensors after iteration.
        with self.assertRaises(ValueError):
            StreamingWeightReceiver([], clone_to_daemon=False)

        staging = torch.zeros(4, dtype=torch.float32)
        acked: list[int] = []

        def producer():
            staging.fill_(3.0)
            yield StreamBucket(bucket_id=0, weights=[("w0", staging)])
            self.assertEqual(acked, [0])
            staging.fill_(99.0)
            yield StreamBucket(bucket_id=1, weights=[("w1", staging)])
            yield StreamBucket(
                bucket_id=2, weights=[], is_end=True, expected_keys=["w0", "w1"]
            )

        # Deferred read via dict(receiver) still sees [3.0, 99.0] despite reuse!
        receiver = StreamingWeightReceiver(
            producer(),
            ack_fn=lambda bid: acked.append(bid),
            sync_fn=lambda: None,
            expected_keys=["w0", "w1"],
        )
        collected = dict(receiver)
        self.assertTrue(receiver.completed)
        self.assertEqual(float(collected["w0"][0].item()), 3.0)
        self.assertEqual(float(collected["w1"][0].item()), 99.0)

        # Producer omitting k_proj even if it lies on EOS expected_keys is caught
        # by the daemon's independent expected_keys inventory!
        lying_producer = StreamingWeightReceiver(
            [
                StreamBucket(bucket_id=0, weights=[("q_proj", torch.ones(2))]),
                StreamBucket(
                    bucket_id=1, weights=[], is_end=True, expected_keys=["q_proj"]
                ),
            ],
            expected_keys=["q_proj", "k_proj"],
        )
        with self.assertRaises(StreamingIngestError):
            list(lying_producer)

        # Missing expected_keys on both daemon and EOS raises by default
        no_keys = StreamingWeightReceiver(
            [
                StreamBucket(bucket_id=0, weights=[("w0", torch.ones(2))]),
                StreamBucket(bucket_id=1, weights=[], is_end=True, expected_keys=None),
            ]
        )
        with self.assertRaises(StreamingIngestError):
            list(no_keys)

    def test_plain_attr_reverts_to_construction_default_and_list_decode_order(self):
        class _ListAttrModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)
                self.k_scale: float = 1.0
                self.scales: list[float] = [1.0, 1.0]

        def _exp(k_scale: float, scales: list[float], ver: str):
            m = _ListAttrModel()
            base = load_diff.record_construction(m)
            with torch.no_grad():
                m.linear.weight.fill_(1.0)
                m.k_scale = k_scale
                m.scales = list(scales)
            spec = _make_toy_spec()
            _, ld = load_diff.export(model=m, constructed=base, spec=spec)
            return SnapshotManifest(
                version=ver,
                spec_digest=spec.digest(),
                policy_digest="pol",
                source={"kind": VMM_FD_BACKEND},
                storages={},
                load_diff=ld,
                attestation=b"",
            )

        m_v0 = _exp(0.25, [0.5, 0.75], "v0")
        m_v1_default = _exp(1.0, [1.0, 1.0], "v1")  # reverts both back to defaults!

        skeleton = _ListAttrModel()
        baseline = capture_baseline_plain_values(skeleton, m_v0)
        # Apply v0 ops (including list attribute -> exercises decode_value(encoded, path, ctx))
        apply_manifest_plain_ops(
            skeleton, m_v0, device=CPU, baseline_values=baseline
        )
        self.assertAlmostEqual(skeleton.k_scale, 0.25)
        self.assertEqual(skeleton.scales, [0.5, 0.75])

        # Now apply v1 which omits ops because values reverted to construction defaults
        apply_manifest_plain_ops(
            skeleton,
            m_v1_default,
            device=CPU,
            old_manifest=m_v0,
            baseline_values=baseline,
        )
        self.assertAlmostEqual(skeleton.k_scale, 1.0)
        self.assertEqual(skeleton.scales, [1.0, 1.0])

    def test_same_expert_map_wake_does_not_call_adopt_with_none(self):
        m0, storages = _export_toy_manifest(weight_val=1.0, version="v0")
        with torch.device("meta"):
            skeleton = _ToyRLModel(hidden=8)
        live = load_diff.install(
            skeleton=skeleton, manifest=m0, storages=storages, include_expert_map=False
        )
        with (
            mock.patch(
                "sglang.srt.weight_cache.expert_map.check_expert_map",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.weight_cache.expert_map.adopt_expert_map",
                side_effect=AssertionError("adopt_expert_map must not be called when unchanged"),
            ),
        ):
            emap_tensor = preflight_hotswap_expert_map(m0, include_expert_map=True)
            self.assertIsNone(emap_tensor)
            validate_post_hotswap(
                live,
                storages,
                m0,
                expert_map_tensor=emap_tensor,
                include_expert_map=True,
            )

    def test_selector_fd_reuse_after_status_reap_and_legacy_v5_fetch(self):
        """Verifies selector unregister-before-close on status reap + immediate
        consecutive fetch reusing the closed fd, and legacy v5 fetch without lease=True."""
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
                }
            }
            manifest = SnapshotManifest(
                version="ver0",
                spec_digest="tag0",
                policy_digest="pol0",
                source={"kind": VMM_FD_BACKEND},
                storages={"0": StorageMeta(nbytes=64, device="cuda:0", sharing="shared_ro")},
                load_diff=b"",
                attestation=b"",
            )
            transport = _FakeDaemonVmmTransport([4096], entries)
            registry.stage("tag0", manifest, transport)
            registry.show("grp0", "ver0")
            aids = pool.register_version(("tag0", "ver0"), [("H0", 4096, None)])
            transport.set_alloc_ids(aids)

            daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
            daemon.gpu_id = 0
            daemon.socket_path = sock_path
            daemon.ready_path = ready_path
            daemon.config = {}
            daemon.transport_name = VMM_FD_BACKEND
            daemon.registry = registry
            daemon.packings = {}
            daemon._packings_by_tag = {}
            daemon.preloaded_weights_bytes = 4096
            daemon._preloaded_bytes_by_tag = {"tag0": 4096}
            daemon.allocation_pool = pool
            daemon._selector = None
            daemon._ingest_worker = None
            daemon._ingest_futures = {}
            daemon._reload_fn = None
            daemon._running = False

            t = threading.Thread(target=daemon.serve, daemon=True)
            t.start()
            try:
                deadline = time.monotonic() + 5.0
                while not os.path.exists(ready_path) and time.monotonic() < deadline:
                    time.sleep(0.02)

                from sglang.srt.weight_cache.transport import recv_fds

                # 1. Baseline v5 client (no "lease" key) receives ONLY alloc fd, no lease fd
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(sock_path)
                with s:
                    handshake_with_daemon(s)
                    send_msg(s, {"type": "fetch", "tag": "tag0", "version": "ver0"})
                    self.assertEqual(recv_msg(s)["status"], "ok")
                    meta = recv_msg(s)
                    self.assertFalse(meta.get("has_lease_fd", False))
                    self.assertEqual(meta["alloc_ids"], list(aids))
                    fds = recv_fds(s, 1)
                for fd in fds:
                    os.close(fd)

                # 2. Lease fetch -> close -> status reap -> immediate consecutive lease fetches
                # (verifies selector.unregister happened before os.close so reused FD never raises KeyError)
                for _ in range(5):
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(sock_path)
                    with s:
                        handshake_with_daemon(s)
                        send_msg(
                            s,
                            {
                                "type": "fetch",
                                "tag": "tag0",
                                "version": "ver0",
                                "lease": True,
                            },
                        )
                        self.assertEqual(recv_msg(s)["status"], "ok")
                        meta = recv_msg(s)
                        self.assertTrue(meta["has_lease_fd"])
                        fds = recv_fds(s, 2)
                    lease_fd, alloc_fd = fds
                    os.close(alloc_fd)
                    os.close(lease_fd)

                    s2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s2.connect(sock_path)
                    with s2:
                        handshake_with_daemon(s2)
                        send_msg(s2, {"type": "status"})
                        st = recv_msg(s2)
                    self.assertEqual(st["status"], "ok")
                    self.assertEqual(st["active_leases"], 0)
            finally:
                daemon._running = False
                t.join(timeout=5.0)
        self.assertEqual(_open_fd_count(), before_fds)

    def test_borrowed_handles_not_released_on_candidate_close(self):
        drv = _FakeCudaDriver()
        drv.live_handles = {100, 200}
        backend = VmmFdTransportBackend(
            device=CPU, prop=None, granularity=4096, max_alloc_bytes=4096
        )
        backend._handles = [100, 200]
        # Index 0 is borrowed from parent; only index 1 is owned by this candidate
        backend._owned_handle_indices = {1}
        backend._handles_owned_by_pool = False
        with mock.patch.object(cuda_vmm_utils, "_get_cuda_driver", return_value=drv):
            backend.close()
        self.assertIn(100, drv.live_handles)
        self.assertNotIn(200, drv.live_handles)

    def test_derived_cache_gate_rejects_real_eagle_cutedsl_and_dcp_attrs(self):
        m = _ToyRLModel()
        # EAGLE hot_token_id lives on draft_worker even when selector == "target"
        draft_worker = SimpleNamespace(hot_token_id=torch.tensor([0, 1]))
        err = check_hotswap_derived_caches(m, draft_worker=draft_worker)
        self.assertIsNotNone(err)
        self.assertIn("hot_token_id", err)

        # FlashInfer CuTe-DSL MoE actual attribute: layer._cutedsl_scales
        m2 = _ToyRLModel()
        m2.linear._cutedsl_scales = (torch.ones(1), torch.ones(1), torch.ones(1))
        err2 = check_hotswap_derived_caches(m2)
        self.assertIsNotNone(err2)
        self.assertIn("_cutedsl_scales", err2)

        # DCP replicated Q-proj actual attribute: module.q_b_proj_qrep_weight
        m3 = _ToyRLModel()
        m3.linear.q_b_proj_qrep_weight = torch.ones(4, 4)
        err3 = check_hotswap_derived_caches(m3)
        self.assertIsNotNone(err3)
        self.assertIn("q_b_proj_qrep_weight", err3)

    def test_live_rope_expanded_model_passes_validation_while_detached_weight_fails(
        self,
    ):
        class _FakeRotary(nn.Module):
            __module__ = "sglang.srt.layers.rotary_embedding.base"

            def __init__(self):
                super().__init__()
                self.register_buffer("cos_sin_cache", torch.ones(4, 4))

        class _RopeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8, bias=False)
                self.rotary_emb = _FakeRotary()

        model = _RopeModel()
        base = load_diff.record_construction(model)
        with torch.no_grad():
            model.linear.weight.fill_(2.0)
        spec = _make_toy_spec()
        storages, ld = load_diff.export(model=model, constructed=base, spec=spec)
        decoded = decode_manifest(ld)
        metas = {
            str(sid): StorageMeta(
                nbytes=e.nbytes,
                device="cpu",
                sharing="shared_ro",
                digest=f"blake3:{e.digest.hex()}",
            )
            for sid, e in enumerate(decoded.storages)
            if e.nbytes > 0
        }
        manifest = SnapshotManifest(
            version="v1",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages=metas,
            load_diff=ld,
            attestation=b"",
        )
        with torch.device("meta"):
            skel = _RopeModel()
        live = load_diff.install(
            skeleton=skel, manifest=manifest, storages=storages, include_expert_map=False
        )
        # Simulate reserve_rope_cache_for_long_sequences replacing cos_sin_cache
        live.rotary_emb.cos_sin_cache = torch.ones(16, 4)
        validate_post_hotswap(live, storages, manifest, include_expert_map=False)

        # Now detach linear.weight to an unverified tensor -> MUST fail!
        live.linear.weight = nn.Parameter(torch.full((8, 8), 2.0))
        with self.assertRaises(HotswapIncompatibleError):
            validate_post_hotswap(live, storages, manifest, include_expert_map=False)

    def test_real_tp1_reload_from_path_impl_and_tp2_single_rank_failure(self):
        """End-to-end test of production WeightCacheDaemon._reload_from_path_impl
        (real on_model_constructed import, real export_snapshot, real pinned pack,
        atomic _on_registry_stage BEFORE show(), parent_version check, and TP2
        single-rank load failure returning cleanly on both ranks without hang)."""
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.utils import notify_model_constructed
        from sglang.srt.weight_cache import coordinator
        from sglang.srt.weight_cache.daemon_loader import CacheDaemonLoader

        spec = _make_toy_spec()
        tag = spec.digest()

        class _FakeRawLoader:
            def __init__(self, fill_val: float, fail: bool = False):
                self.fill_val = fill_val
                self.fail = fail

            def load_model(self, *, model_config, device_config):
                if self.fail:
                    raise RuntimeError("simulated checkpoint read error")
                m = _ToyRLModel(hidden=8)
                notify_model_constructed(m)
                with torch.no_grad():
                    m.linear.weight.fill_(self.fill_val)
                    m.scale_buf.fill_(1.0)
                return m

        class _CpuFakeVmmBackend(VmmFdTransportBackend):
            def __init__(self):
                super().__init__(
                    device=CPU, prop=None, granularity=4096, max_alloc_bytes=4096
                )

            def prepare_export(self, state_tensors):
                plan = plan_vmm_pack(
                    state_tensors, device=CPU, granularity=4096, max_alloc_bytes=4096
                )
                state_tensors.clear()
                self._alloc_sizes = list(plan.alloc_sizes)
                self._handles = [f"H_{i}" for i in range(len(plan.alloc_sizes))]
                self._owned_handle_indices = set(range(len(self._handles)))
                self._pinned_layout = PinnedVmmLayout.from_plan(plan)
                return plan.entries

            def prepare_export_pinned(
                self,
                state_tensors,
                pinned,
                *,
                changed_alloc_indices=None,
                reuse_handles=None,
                release_owner_va=True,
            ):
                plan = plan_vmm_pack_pinned(
                    state_tensors, pinned=pinned, device=CPU
                )
                state_tensors.clear()
                self._alloc_sizes = list(plan.alloc_sizes)
                self._handles = [f"H_v1_{i}" for i in range(len(plan.alloc_sizes))]
                self._owned_handle_indices = set(range(len(self._handles)))
                self._pinned_layout = pinned
                return plan.entries, list(range(len(plan.alloc_sizes)))

            def unmap_owner_va(self):
                pass

            def close(self):
                self._handles.clear()
                self._owned_handle_indices.clear()

        # -- Part A: TP1 production _reload_from_path_impl v0 -> v1 -----------
        daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        daemon.gpu_id = 0
        daemon.tp_rank = 0
        daemon.transport_name = VMM_FD_BACKEND
        daemon.transport_requested = VMM_FD_BACKEND
        daemon._transport_backends = []
        daemon._models = []
        daemon.model = None
        daemon.daemon_instance_id = "inst-tp1"
        daemon.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
        daemon.registry = DaemonRegistry(
            on_stage=daemon._on_registry_stage,
            on_withdraw=daemon._on_registry_withdraw,
        )

        # Publish v0 first
        load_cfg = LoadConfig()
        dev_cfg = DeviceConfig(device="cpu")
        owner0 = CacheDaemonLoader(load_cfg, owner=True, registry=daemon.registry)
        owner0._prepared_spec = spec
        owner0._prepared_group = None
        m0 = _ToyRLModel(hidden=8)
        owner0._constructed = (
            __import__("weakref").ref(m0),
            (load_diff.record_construction(m0), __import__("sglang.srt.weight_cache.validator", fromlist=["record_construction"]).record_construction(m0)),
        )
        with torch.no_grad():
            m0.linear.weight.fill_(1.0)
        exp0 = owner0.export_snapshot(model=m0)
        del m0
        with mock.patch(
            "sglang.srt.weight_cache.transport._on_host", return_value=False
        ):
            t0 = VmmFdTransport(backend=_CpuFakeVmmBackend())
            man0 = owner0.publish_snapshot(exported=exp0, transport=t0, group=None)
        # Atomic stage registered v0 in pool BEFORE show()!
        self.assertIsNotNone(daemon.allocation_pool.version_alloc_ids((tag, man0.version)))

        daemon._reload_ctx_by_role = {
            "target": {
                "model_config": SimpleNamespace(model_path="/ckpt/v0"),
                "load_config": load_cfg,
                "device_config": dev_cfg,
                "group": None,
                "spec": spec,
                "tag": tag,
            }
        }
        with (
            mock.patch(
                "sglang.srt.weight_cache.transport._on_host", return_value=False
            ),
            mock.patch(
                "sglang.srt.model_loader.loader.get_model_loader",
                return_value=_FakeRawLoader(fill_val=5.0),
            ),
            mock.patch(
                "sglang.srt.weight_cache.daemon.create_daemon_transport_backend",
                side_effect=lambda *a, **kw: (VMM_FD_BACKEND, _CpuFakeVmmBackend()),
            ),
            mock.patch.object(daemon, "_release_model", return_value=None),
        ):
            # Wrong parent_version is refused cleanly
            with self.assertRaises(RuntimeError):
                daemon._reload_from_path_impl(
                    model_path="/ckpt/v1", op_id="op-bad-parent", parent_version="wrong"
                )
            # Correct parent_version publishes v1 atomically!
            res = daemon._reload_from_path_impl(
                model_path="/ckpt/v1", op_id="op-v1", parent_version=man0.version
            )
        v1 = res["version"]
        self.assertNotEqual(v1, man0.version)
        self.assertIsNotNone(daemon.allocation_pool.version_alloc_ids((tag, v1)))
        self.assertEqual(daemon.registry.find(tag, tag).version, v1)

        # -- Part B: TP2 single-rank failure -> BOTH ranks return, zero hang --
        barrier = threading.Barrier(2)
        vote_lock = threading.Lock()
        vote_rounds: list[list] = []

        def _fake_vote(*, group, ballot):
            with vote_lock:
                if not vote_rounds or len(vote_rounds[-1]) == 2:
                    vote_rounds.append([])
                bucket = vote_rounds[-1]
                bucket.append(ballot)
            barrier.wait(timeout=5.0)
            errors = [b.error for b in bucket if b.error is not None]
            if errors:
                raise RuntimeError(" | ".join(errors))
            agrees = {b.agree for b in bucket}
            if len(agrees) != 1:
                raise RuntimeError("ballots disagreed")
            return list(bucket)

        tp2_errors: list[Exception | None] = [None, None]

        def _run_tp2_rank(rank: int):
            d = WeightCacheDaemon.__new__(WeightCacheDaemon)
            d.gpu_id = rank
            d.tp_rank = rank
            d.transport_name = VMM_FD_BACKEND
            d.transport_requested = VMM_FD_BACKEND
            d._transport_backends = []
            d._models = []
            d.model = None
            d.daemon_instance_id = f"inst-r{rank}"
            d.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
            d.registry = DaemonRegistry(
                on_stage=d._on_registry_stage,
                on_withdraw=d._on_registry_withdraw,
            )
            d.registry.set_pinned_layout(tag, t0.pinned_layout)
            fake_group = SimpleNamespace(world_size=2, rank_in_group=rank)
            d._reload_ctx_by_role = {
                "target": {
                    "model_config": SimpleNamespace(model_path="/ckpt/v0"),
                    "load_config": load_cfg,
                    "device_config": dev_cfg,
                    "group": fake_group,
                    "spec": spec,
                    "tag": tag,
                }
            }
            try:
                with mock.patch.object(d, "_release_model", return_value=None):
                    d._reload_from_path_impl(
                        model_path=f"/ckpt/v1-r{rank}", op_id="op-tp2-fail"
                    )
            except Exception as exc:
                tp2_errors[rank] = exc

        with (
            mock.patch(
                "sglang.srt.weight_cache.transport._on_host", return_value=False
            ),
            mock.patch(
                "sglang.srt.model_loader.loader.get_model_loader",
                side_effect=lambda lc, mc: _FakeRawLoader(
                    fill_val=5.0, fail=mc.model_path.endswith("-r0")
                ),
            ),
            mock.patch(
                "sglang.srt.weight_cache.daemon.create_daemon_transport_backend",
                side_effect=lambda *a, **kw: (VMM_FD_BACKEND, _CpuFakeVmmBackend()),
            ),
            mock.patch.object(coordinator, "vote", side_effect=_fake_vote),
            mock.patch(
                "sglang.srt.weight_cache.snapshot_loader.vote", side_effect=_fake_vote
            ),
        ):
            th0 = threading.Thread(target=_run_tp2_rank, args=(0,))
            th1 = threading.Thread(target=_run_tp2_rank, args=(1,))
            th0.start()
            th1.start()
            th0.join(timeout=10.0)
            th1.join(timeout=10.0)
        self.assertFalse(th0.is_alive())
        self.assertFalse(th1.is_alive())
        self.assertIsNotNone(tp2_errors[0])
        self.assertIsNotNone(tp2_errors[1])
        self.assertIn(
            "simulated checkpoint read error",
            f"{type(tp2_errors[1]).__name__}: {tp2_errors[1]} (r0={tp2_errors[0]!r})",
        )

    def test_mode_a_evict_preserves_last_committed_and_tp2_backend_init_fail_no_hang(
        self,
    ):
        """Verifies evict preserves last_committed_version for parent_version
        and single-rank create_daemon_transport_backend failure still votes."""
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.utils import notify_model_constructed
        from sglang.srt.weight_cache import coordinator
        from sglang.srt.weight_cache.daemon_loader import CacheDaemonLoader

        # 1. Mode A evict keeps last_committed_version
        reg = DaemonRegistry()
        spec = _make_toy_spec()
        tag = spec.digest()
        m0, _ = _export_toy_manifest(weight_val=1.0, version="ver0")
        reg.stage(tag, m0, _FakeDaemonVmmTransport([4096], {}))
        reg.show("grp0", "ver0")
        self.assertEqual(reg.last_committed_version("grp0"), "ver0")
        reg.evict(tag=tag, version="ver0")
        self.assertIsNone(reg.find(tag, "grp0"))
        self.assertEqual(reg.last_committed_version("grp0"), "ver0")

        # 2. TP2 single-rank create_daemon_transport_backend failure -> BOTH return!
        barrier = threading.Barrier(2)
        vote_lock = threading.Lock()
        vote_rounds: list[list] = []

        def _fake_vote(*, group, ballot):
            with vote_lock:
                if not vote_rounds or len(vote_rounds[-1]) == 2:
                    vote_rounds.append([])
                bucket = vote_rounds[-1]
                bucket.append(ballot)
            barrier.wait(timeout=5.0)
            errors = [b.error for b in bucket if b.error is not None]
            if errors:
                raise RuntimeError(" | ".join(errors))
            return list(bucket)

        class _OkLoader:
            def load_model(self, *, model_config, device_config):
                m = _ToyRLModel(hidden=8)
                notify_model_constructed(m)
                return m

        class _OkBackend(VmmFdTransportBackend):
            def __init__(self):
                super().__init__(
                    device=CPU, prop=None, granularity=4096, max_alloc_bytes=4096
                )

            def prepare_export_pinned(self, st, pinned, **kw):
                plan = plan_vmm_pack_pinned(st, pinned=pinned, device=CPU)
                st.clear()
                self._alloc_sizes = list(plan.alloc_sizes)
                self._handles = [f"H_{i}" for i in range(len(plan.alloc_sizes))]
                self._owned_handle_indices = set(range(len(self._handles)))
                self._pinned_layout = pinned
                return plan.entries, list(range(len(plan.alloc_sizes)))

            def close(self):
                self._handles.clear()

        plan0 = plan_vmm_pack(
            {
                "0": (torch.zeros(32, dtype=torch.uint8), True),
                "1": (torch.zeros(256, dtype=torch.uint8), True),
            },
            device=CPU,
            granularity=4096,
            max_alloc_bytes=4096,
        )
        pinned0 = PinnedVmmLayout.from_plan(plan0)
        errors: list[Exception | None] = [None, None]
        load_cfg = LoadConfig()
        dev_cfg = DeviceConfig(device="cpu")

        def _run_rank(rank: int):
            d = WeightCacheDaemon.__new__(WeightCacheDaemon)
            d.gpu_id = rank
            d.tp_rank = rank
            d.transport_name = VMM_FD_BACKEND
            d.transport_requested = VMM_FD_BACKEND
            d._transport_backends = []
            d._models = []
            d.model = None
            d.daemon_instance_id = f"inst-b-{rank}"
            d.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
            d.registry = DaemonRegistry(
                on_stage=d._on_registry_stage,
                on_withdraw=d._on_registry_withdraw,
            )
            d.registry.set_pinned_layout(tag, pinned0)
            d._reload_ctx_by_role = {
                "target": {
                    "model_config": SimpleNamespace(model_path="/ckpt/v0"),
                    "load_config": load_cfg,
                    "device_config": dev_cfg,
                    "group": SimpleNamespace(world_size=2, rank_in_group=rank),
                    "spec": spec,
                    "tag": tag,
                }
            }
            try:
                with mock.patch.object(d, "_release_model", return_value=None):
                    d._reload_from_path_impl(model_path="/ckpt/v1", op_id="op-bk-fail")
            except Exception as exc:
                errors[rank] = exc

        def _backend_factory(name, gpu_id, requested=None):
            if gpu_id == 0:
                raise RuntimeError("cuMemCreate OOM on rank 0")
            return VMM_FD_BACKEND, _OkBackend()

        with (
            mock.patch(
                "sglang.srt.weight_cache.transport._on_host", return_value=False
            ),
            mock.patch(
                "sglang.srt.model_loader.loader.get_model_loader",
                return_value=_OkLoader(),
            ),
            mock.patch(
                "sglang.srt.weight_cache.daemon.create_daemon_transport_backend",
                side_effect=_backend_factory,
            ),
            mock.patch.object(coordinator, "vote", side_effect=_fake_vote),
            mock.patch(
                "sglang.srt.weight_cache.snapshot_loader.vote", side_effect=_fake_vote
            ),
        ):
            th0 = threading.Thread(target=_run_rank, args=(0,))
            th1 = threading.Thread(target=_run_rank, args=(1,))
            th0.start()
            th1.start()
            th0.join(timeout=10.0)
            th1.join(timeout=10.0)
        self.assertFalse(th0.is_alive())
        self.assertFalse(th1.is_alive())
        self.assertIsNotNone(errors[0])
        self.assertIsNotNone(errors[1])
        self.assertIn("cuMemCreate OOM on rank 0", str(errors[1]))
        _ = CacheDaemonLoader

    def test_per_path_validation_catches_swapped_params_and_detached_plain_attr(self):
        """Verifies swapped parameters and detached MLA plain attrs (w_kc) are caught."""
        class _MlaLikeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.p1 = nn.Parameter(torch.ones(4, 4))
                self.p2 = nn.Parameter(torch.full((4, 4), 2.0))
                self.w_kc = torch.full((4, 4), 3.0)

        m = _MlaLikeModel()
        base = load_diff.record_construction(m)
        with torch.no_grad():
            m.p1.fill_(1.5)
            m.p2.fill_(2.5)
            m.w_kc = torch.full((4, 4), 3.5)
        spec = _make_toy_spec()
        storages, ld = load_diff.export(model=m, constructed=base, spec=spec)
        decoded = decode_manifest(ld)
        metas = {
            str(sid): StorageMeta(
                nbytes=e.nbytes,
                device="cpu",
                sharing="shared_ro",
                digest=f"blake3:{e.digest.hex()}",
            )
            for sid, e in enumerate(decoded.storages)
            if e.nbytes > 0
        }
        manifest = SnapshotManifest(
            version="v1",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages=metas,
            load_diff=ld,
            attestation=b"",
        )
        with torch.device("meta"):
            skel = _MlaLikeModel()
        live = load_diff.install(
            skeleton=skel, manifest=manifest, storages=storages, include_expert_map=False
        )
        # Valid binding passes
        validate_post_hotswap(live, storages, manifest, include_expert_map=False)

        # Swapping p1 and p2 (both in verified storages!) MUST FAIL per-path check
        orig_p1, orig_p2 = live.p1, live.p2
        live._parameters["p1"], live._parameters["p2"] = orig_p2, orig_p1
        with self.assertRaises(HotswapIncompatibleError):
            validate_post_hotswap(live, storages, manifest, include_expert_map=False)
        live._parameters["p1"], live._parameters["p2"] = orig_p1, orig_p2

        # Detaching plain tensor attribute w_kc to an independent tensor MUST FAIL
        live.w_kc = torch.full((4, 4), 3.5)
        with self.assertRaises(HotswapIncompatibleError):
            validate_post_hotswap(live, storages, manifest, include_expert_map=False)

    def test_eagle_v2_inner_worker_and_hicache_linker_gates(self):
        # EAGLE V2 outer wrapper holding inner _draft_worker with hot_token_id
        inner_dw = SimpleNamespace(hot_token_id=torch.tensor([1, 2]))
        outer_dw = SimpleNamespace(_draft_worker=inner_dw)
        err = check_hotswap_derived_caches(_ToyRLModel(), draft_worker=outer_dw)
        self.assertIsNotNone(err)
        self.assertIn("hot_token_id", err)

        # External HiCache L3 linker at tree_cache.linker rejected
        mgr = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
        mgr.scheduler = SimpleNamespace(
            tree_cache=SimpleNamespace(linker=object(), cache_controller=None)
        )
        topo_err = mgr._vmm_topology_rejection()
        self.assertIsNotNone(topo_err)
        self.assertIn("HiCache", topo_err)

    def test_ingest_stream_rpc_over_unix_socket_publishes_with_bucket_ack(self):
        """Verifies live daemon ingest_stream RPC + BUCKET_ACK + expected_keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "daemon.sock")
            ready_path = os.path.join(tmpdir, "daemon.ready")

            daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
            daemon.gpu_id = 0
            daemon.tp_rank = 0
            daemon.socket_path = sock_path
            daemon.ready_path = ready_path
            daemon.config = {}
            daemon.transport_name = VMM_FD_BACKEND
            daemon.registry = DaemonRegistry()
            daemon.packings = {}
            daemon._packings_by_tag = {}
            daemon.preloaded_weights_bytes = 0
            daemon._preloaded_bytes_by_tag = {}
            daemon.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
            daemon._selector = None
            daemon._ingest_worker = None
            daemon._ingest_futures = {}
            daemon._reload_fn = None
            daemon._running = False
            daemon._reload_ctx_by_role = {
                "target": {"expected_keys": ["w0", "w1"]}
            }

            received_snapshots: list[dict] = []

            def _fake_ingest(receiver, *, op_id=None, parent_version=None, role="target"):
                weights = dict(receiver)
                received_snapshots.append(weights)
                return {"version": "v_stream_1", "op_id": op_id}

            daemon.ingest_from_stream = _fake_ingest  # type: ignore[method-assign]

            t = threading.Thread(target=daemon.serve, daemon=True)
            t.start()
            try:
                deadline = time.monotonic() + 5.0
                while not os.path.exists(ready_path) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(os.path.exists(ready_path))

                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(5.0)
                s.connect(sock_path)
                with s:
                    handshake_with_daemon(s)
                    send_msg(
                        s,
                        {
                            "type": "ingest_stream",
                            "op_id": "op-stream-1",
                            "role": "target",
                        },
                    )
                    ready = recv_msg(s)
                    self.assertEqual(ready["status"], "ready")

                    send_msg(
                        s,
                        {
                            "type": "bucket",
                            "bucket_id": 0,
                            "weights": [("w0", torch.full((4,), 7.0))],
                        },
                    )
                    ack0 = recv_msg(s)
                    self.assertEqual(ack0["type"], "bucket_ack")
                    self.assertEqual(ack0["bucket_id"], 0)

                    send_msg(
                        s,
                        {
                            "type": "bucket",
                            "bucket_id": 1,
                            "weights": [("w1", torch.full((4,), 8.0))],
                        },
                    )
                    ack1 = recv_msg(s)
                    self.assertEqual(ack1["type"], "bucket_ack")
                    self.assertEqual(ack1["bucket_id"], 1)

                    send_msg(
                        s,
                        {
                            "type": "end_of_stream",
                            "bucket_id": 2,
                            "expected_keys": ["w0", "w1"],
                        },
                    )
                    ack2 = recv_msg(s)
                    self.assertEqual(ack2["type"], "bucket_ack")
                    self.assertEqual(ack2["bucket_id"], 2)

                    done = recv_msg(s)
                    self.assertEqual(done["status"], "ok")
                    self.assertEqual(done["version"], "v_stream_1")

                self.assertEqual(len(received_snapshots), 1)
                self.assertTrue(
                    torch.allclose(received_snapshots[0]["w0"], torch.full((4,), 7.0))
                )
                self.assertTrue(
                    torch.allclose(received_snapshots[0]["w1"], torch.full((4,), 8.0))
                )
            finally:
                daemon._running = False
                t.join(timeout=5.0)

    def test_vote3_failure_aborts_and_closes_old_lease(self):
        r_fd, w_fd = os.pipe()
        try:
            from sglang.srt.weight_cache.transport import PreparedVmmSwap

            swap = PreparedVmmSwap(
                manifest=SnapshotManifest(
                    version="v1",
                    spec_digest="s",
                    policy_digest="p",
                    source={},
                    storages={},
                    load_diff=b"",
                    attestation=b"",
                ),
                entries={},
                alloc_sizes=[],
                alloc_indices=[],
                alloc_fds=[],
                host_bytes={},
                device=CPU,
                lease_fd=None,
                old_lease_fd=w_fd,
                applied=True,
            )
            res = run_three_phase_hotswap(
                op_id="op-v3-fail",
                target_versions={"target": "v1"},
                need_graph_recapture=True,
                preflight_error=None,
                vote_fn=lambda phase, prop, err: (
                    (err is None, [prop], err or "Success")
                ),
                apply_local_fn=lambda: None,
                post_remap_sync_fn=lambda rec: (_ for _ in ()).throw(
                    RuntimeError("graph recapture failed")
                ),
                commit_local_fn=lambda: None,
                abort_local_fn=swap.abort,
            )
            self.assertFalse(res.success)
            self.assertTrue(res.weights_corrupted)
            self.assertIsNone(swap.old_lease_fd)
            # Read end immediately sees EOF because abort() closed w_fd!
            self.assertEqual(os.read(r_fd, 16), b"")
        finally:
            os.close(r_fd)

    def test_cutedsl_scales_and_dcp_qrep_inplace_refresh_preserve_pointers(self):
        """Verifies CuTe-DSL _cutedsl_scales (with _cutedsl_wrapper) and DCP
        q_b_proj_qrep_weight/w_kc_qrep/w_vc_qrep are admitted by the gate,
        validated cleanly, and refreshed IN PLACE at identical GPU/CPU addresses."""
        from sglang.srt.weight_cache.hotswap import refresh_hotswap_derived_caches

        # 1. CuTe-DSL: half-initialized state (wrapper without scales) MUST be rejected!
        m_half = nn.Module()
        m_half._cutedsl_wrapper = SimpleNamespace(quant_mode="w4a4")
        m_half._cutedsl_scales = None
        m_half._cutedsl_input_scale = None
        half_err = check_hotswap_derived_caches(m_half)
        self.assertIsNotNone(half_err)
        self.assertIn("partially initialized CuTe-DSL", half_err)

        # Fully initialized CuTe-DSL is admitted & refreshed in place
        m_cute = nn.Module()
        s0 = torch.tensor([1.0])
        s1 = torch.tensor([2.0])
        s2 = torch.tensor([3.0])
        sin = torch.tensor([4.0])
        m_cute._cutedsl_wrapper = SimpleNamespace(quant_mode="w4a4")
        m_cute._cutedsl_scales = (s0, s1, s2)
        m_cute._cutedsl_input_scale = sin
        self.assertIsNone(check_hotswap_derived_caches(m_cute))

        def _fake_cutedsl_refresh(mod):
            mod._cutedsl_scales[0].fill_(10.0)
            mod._cutedsl_input_scale.fill_(40.0)

        with mock.patch(
            "sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl.refresh_cutedsl_standard_scales_for_weight_update",
            side_effect=_fake_cutedsl_refresh,
        ):
            counts = refresh_hotswap_derived_caches(m_cute)
        self.assertEqual(counts["cutedsl"], 1)
        self.assertEqual(s0.item(), 10.0)
        self.assertEqual(sin.item(), 40.0)

        # 2. DCP --dcp-replicate-q-proj: validate_post_hotswap allows rebound qp.weight,
        #    and refresh_hotswap_derived_caches updates q_b_proj_qrep_weight/w_kc_qrep/w_vc_qrep IN PLACE!
        class _ToyMla(nn.Module):
            def __init__(self):
                super().__init__()
                self.has_q_b_proj = True
                self.q_b_proj = nn.Linear(4, 2, bias=False)
                self.w_kc = None
                self.w_vc = None
                self.w_scale = 1.0
                self.q_b_proj_qrep_weight = None
                self.w_kc_qrep = None
                self.w_vc_qrep = None

        class _Top(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = _ToyMla()

        spec = _make_toy_spec()
        m_v0 = _Top()
        c0 = load_diff.record_construction(m_v0)
        with torch.no_grad():
            m_v0.attn.q_b_proj.weight.fill_(1.0)
            m_v0.attn.w_kc = torch.full((2, 4), 2.0, dtype=torch.bfloat16)
            m_v0.attn.w_vc = torch.full((2, 4), 3.0, dtype=torch.bfloat16)
        with mock.patch("sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None):
            st_v0, ld_v0 = load_diff.export(model=m_v0, constructed=c0, spec=spec)

        m_v1 = _Top()
        c1 = load_diff.record_construction(m_v1)
        with torch.no_grad():
            m_v1.attn.q_b_proj.weight.fill_(7.0)
            m_v1.attn.w_kc = torch.full((2, 4), 8.0, dtype=torch.bfloat16)
            m_v1.attn.w_vc = torch.full((2, 4), 9.0, dtype=torch.bfloat16)
        with mock.patch("sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None):
            st_v1, ld_v1 = load_diff.export(model=m_v1, constructed=c1, spec=spec)

        def _make_man(ver, ld):
            dec = decode_manifest(ld)
            metas = {
                str(sid): StorageMeta(
                    nbytes=e.nbytes,
                    device="cpu",
                    sharing="shared_ro",
                    digest=f"blake3:{e.digest.hex()}",
                )
                for sid, e in enumerate(dec.storages)
                if e.nbytes > 0
            }
            return SnapshotManifest(
                version=ver,
                spec_digest=spec.digest(),
                policy_digest="pol",
                source={"kind": VMM_FD_BACKEND},
                storages=metas,
                load_diff=ld,
                attestation=b"",
            )

        man0 = _make_man("v0", ld_v0)
        man1 = _make_man("v1", ld_v1)
        # Install v0 onto live model, then simulate ModelRunner._prepare_replicated_q_proj()!
        live = _Top()
        live = load_diff.install(skeleton=live, manifest=man0, storages=st_v0, include_expert_map=False)
        live.attn.q_b_proj_qrep_weight = torch.cat(
            [live.attn.q_b_proj.weight.data, live.attn.q_b_proj.weight.data], dim=0
        ).contiguous()
        live.attn.q_b_proj.weight.data = live.attn.q_b_proj_qrep_weight[:2]
        live.attn.w_kc_qrep = torch.cat([live.attn.w_kc, live.attn.w_kc], dim=0).contiguous()
        live.attn.w_vc_qrep = torch.cat([live.attn.w_vc, live.attn.w_vc], dim=0).contiguous()

        qrep_ptr = live.attn.q_b_proj_qrep_weight.data_ptr()
        wkc_ptr = live.attn.w_kc_qrep.data_ptr()
        wvc_ptr = live.attn.w_vc_qrep.data_ptr()

        # Gate admits unquantized DCP q_rep!
        self.assertIsNone(check_hotswap_derived_caches(live))

        # Simulate VMM remap: overwrite st_v0 storage bytes with st_v1 in place!
        with torch.no_grad():
            for sid, t in st_v1.items():
                st_v0[sid].copy_(t)

        # validate_post_hotswap passes for exact rank-0 slice and REJECTS wrong rank-1 slice!
        validate_post_hotswap(live, st_v0, man1, include_expert_map=False)
        live.attn.q_b_proj.weight.data = live.attn.q_b_proj_qrep_weight[2:4]
        with self.assertRaises(HotswapIncompatibleError):
            validate_post_hotswap(live, st_v0, man1, include_expert_map=False)
        live.attn.q_b_proj.weight.data = live.attn.q_b_proj_qrep_weight[:2]

        fake_dcp_group = SimpleNamespace(
            world_size=2,
            all_gather=lambda t, dim=0: torch.cat([t, t], dim=dim),
        )
        counts_dcp = refresh_hotswap_derived_caches(
            live, storages=st_v0, manifest=man1, dcp_group=fake_dcp_group
        )
        self.assertEqual(counts_dcp["dcp_qrep"], 1)
        # Exact same GPU/CPU pointers preserved (CUDA Graph safe!) & values refreshed to v1!
        self.assertEqual(live.attn.q_b_proj_qrep_weight.data_ptr(), qrep_ptr)
        self.assertEqual(live.attn.w_kc_qrep.data_ptr(), wkc_ptr)
        self.assertEqual(live.attn.w_vc_qrep.data_ptr(), wvc_ptr)
        self.assertTrue(torch.allclose(live.attn.q_b_proj_qrep_weight, torch.full((4, 4), 7.0)))
        self.assertTrue(torch.allclose(live.attn.q_b_proj.weight.data, torch.full((2, 4), 7.0)))
        self.assertTrue(torch.allclose(live.attn.w_kc_qrep, torch.full((4, 4), 8.0, dtype=torch.bfloat16)))
        self.assertTrue(torch.allclose(live.attn.w_vc_qrep, torch.full((4, 4), 9.0, dtype=torch.bfloat16)))

    def test_changed_ops_only_allows_scalar_update_alongside_unchanged_structural_op(
        self,
    ):
        """Regression test for Nemotron-3.5 Mamba+Attention scalar recapture:
        unchanged structural ops in load_diff.ops must not block a pure Python
        scalar update (e.g. k_scale_float), while a CHANGED structural op must
        still be strictly refused."""
        from sglang.srt.weight_cache.hotswap import _ops_contain_tensor_or_module_ref

        class _HybridScalarModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.k_scale_float = 0.0
                self.sub = nn.Linear(4, 4, bias=False)
                self.shared_a = None
                self.shared_b = None

        spec = _make_toy_spec()

        def _export_hybrid(ver: str, k_val: float, change_ref: bool):
            m = _HybridScalarModel()
            base = load_diff.record_construction(m)
            with torch.no_grad():
                m.sub.weight.fill_(1.0)
            m.k_scale_float = k_val
            shared = [1, 2]
            m.shared_a = shared
            m.shared_b = [9, 9] if change_ref else shared
            with mock.patch(
                "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
            ):
                storages, ld = load_diff.export(model=m, constructed=base, spec=spec)
            dec = decode_manifest(ld)
            metas = {
                str(sid): StorageMeta(
                    nbytes=e.nbytes,
                    device="cpu",
                    sharing="shared_ro",
                    digest=f"blake3:{e.digest.hex()}",
                )
                for sid, e in enumerate(dec.storages)
                if e.nbytes > 0
            }
            return (
                SnapshotManifest(
                    version=ver,
                    spec_digest=spec.digest(),
                    policy_digest="pol",
                    source={"kind": VMM_FD_BACKEND},
                    storages=metas,
                    load_diff=ld,
                    attestation=b"",
                ),
                storages,
            )

        man_v0, st_v0 = _export_hybrid("v0", 1.0, change_ref=False)
        man_v1_scalar, _ = _export_hybrid("v1", 1.5, change_ref=False)
        man_v2_struct, _ = _export_hybrid("v2", 1.5, change_ref=True)

        # Confirm man_v0/man_v1 genuinely carry a structural ["ref", ...] op!
        self.assertTrue(
            _ops_contain_tensor_or_module_ref(decode_manifest(man_v0.load_diff).ops)
        )
        self.assertTrue(
            _ops_contain_tensor_or_module_ref(
                decode_manifest(man_v1_scalar.load_diff).ops
            )
        )

        # Pure scalar change alongside unchanged structural op -> ALLOWED + triggers recapture!
        diff = diff_manifest_hotswap(man_v0, man_v1_scalar)
        self.assertTrue(diff.ops_changed)
        self.assertTrue(diff.need_graph_recapture)

        skel = _HybridScalarModel()
        baseline = capture_baseline_plain_values(skel, man_v0)
        live = load_diff.install(
            skeleton=skel, manifest=man_v0, storages=st_v0, include_expert_map=False
        )
        self.assertIs(live.shared_b, live.shared_a)
        self.assertAlmostEqual(live.k_scale_float, 1.0)

        apply_manifest_plain_ops(
            live,
            man_v1_scalar,
            device=CPU,
            old_manifest=man_v0,
            baseline_values=baseline,
        )
        self.assertAlmostEqual(live.k_scale_float, 1.5)
        self.assertIs(live.shared_b, live.shared_a)

        # Actually CHANGED structural op -> STILL STRICTLY REFUSED!
        with self.assertRaises(HotswapIncompatibleError):
            diff_manifest_hotswap(man_v1_scalar, man_v2_struct)
        with self.assertRaises(HotswapIncompatibleError):
            apply_manifest_plain_ops(
                live,
                man_v2_struct,
                device=CPU,
                old_manifest=man_v1_scalar,
                baseline_values=baseline,
            )

        # Index-0 structural tag inside nested container MUST be detected!
        self.assertTrue(
            _ops_contain_tensor_or_module_ref(
                [["set", [["m", ""], ["a", "x"]], ["list", [["tensor", 0], 1]]]]
            )
        )

        # Mutating aliased target (shared_a=[1,2] -> [3,2] while shared_b=ref(shared_a))
        # MUST be refused so aliasing is never silently broken!
        m_alias = _HybridScalarModel()
        base_alias = load_diff.record_construction(m_alias)
        with torch.no_grad():
            m_alias.sub.weight.fill_(1.0)
        m_alias.k_scale_float = 1.5
        s_mut = [3, 2]
        m_alias.shared_a = s_mut
        m_alias.shared_b = s_mut
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            _, ld_alias = load_diff.export(model=m_alias, constructed=base_alias, spec=spec)
        dec_alias = decode_manifest(ld_alias)
        man_alias = SnapshotManifest(
            version="v3",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages={
                str(sid): StorageMeta(
                    nbytes=e.nbytes,
                    device="cpu",
                    sharing="shared_ro",
                    digest=f"blake3:{e.digest.hex()}",
                )
                for sid, e in enumerate(dec_alias.storages)
                if e.nbytes > 0
            },
            load_diff=ld_alias,
            attestation=b"",
        )
        with self.assertRaises(HotswapIncompatibleError):
            diff_manifest_hotswap(man_v1_scalar, man_alias)

        # Dict key-order change alongside value change ([q=1, k=2] -> [k=2, q=3]) MUST be refused,
        # while same-order value update ([q=1, k=2] -> [q=3, k=2]) preserves [q, k]!
        class _DictOrderModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Linear(4, 4, bias=False)
                self.cfg: dict = {}

        def _export_dict(ver: str, pairs: list):
            dm = _DictOrderModel()
            bc = load_diff.record_construction(dm)
            with torch.no_grad():
                dm.w.weight.fill_(1.0)
            for dk, dv in pairs:
                dm.cfg[dk] = dv
            with mock.patch(
                "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
            ):
                st, ld = load_diff.export(model=dm, constructed=bc, spec=spec)
            dec = decode_manifest(ld)
            return (
                SnapshotManifest(
                    version=ver,
                    spec_digest=spec.digest(),
                    policy_digest="pol",
                    source={"kind": VMM_FD_BACKEND},
                    storages={
                        str(sid): StorageMeta(
                            nbytes=e.nbytes,
                            device="cpu",
                            sharing="shared_ro",
                            digest=f"blake3:{e.digest.hex()}",
                        )
                        for sid, e in enumerate(dec.storages)
                        if e.nbytes > 0
                    },
                    load_diff=ld,
                    attestation=b"",
                ),
                st,
            )

        dm0, dst0 = _export_dict("d0", [("q", 1), ("k", 2)])
        dm1_same_order, _ = _export_dict("d1", [("q", 3), ("k", 2)])
        dm2_reordered, _ = _export_dict("d2", [("k", 2), ("q", 3)])

        diff_same = diff_manifest_hotswap(dm0, dm1_same_order)
        self.assertTrue(diff_same.ops_changed)
        dskel = _DictOrderModel()
        dbase = capture_baseline_plain_values(dskel, dm0)
        dlive = load_diff.install(
            skeleton=dskel, manifest=dm0, storages=dst0, include_expert_map=False
        )
        apply_manifest_plain_ops(
            dlive, dm1_same_order, device=CPU, old_manifest=dm0, baseline_values=dbase
        )
        self.assertEqual(list(dlive.cfg.items()), [("q", 3), ("k", 2)])
        with self.assertRaises(HotswapIncompatibleError):
            diff_manifest_hotswap(dm0, dm2_reordered)

    def test_pp_gt_1_and_dp_attn_local_broadcast_admitted_while_unsupported_combos_gated(
        self,
    ):
        """Verifies _vmm_topology_rejection admits standard pp_size > 1 and
        DP-attention local control broadcast, while gating DWDP and combining
        pp_size > 1 with local control broadcast or disaggregated PD."""
        from sglang.srt.disaggregation.utils import DisaggregationMode

        mgr = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
        mgr.scheduler = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.NULL,
            tree_cache=SimpleNamespace(linker=None, cache_controller=None),
        )
        # Standard PP=2 with global control broadcast -> ADMITTED!
        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(pp_size=2, dwdp_size=1, num_dp_ranks=1),
            ),
            mock.patch(
                "sglang.srt.distributed.communication_op.is_control_broadcast_local",
                return_value=False,
            ),
        ):
            self.assertIsNone(mgr._vmm_topology_rejection())

        # Combining PP=2 + DP-attention local control broadcast -> REJECTED!
        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(pp_size=2, dwdp_size=1, num_dp_ranks=2),
            ),
            mock.patch(
                "sglang.srt.distributed.communication_op.is_control_broadcast_local",
                return_value=True,
            ),
        ):
            combo_err = mgr._vmm_topology_rejection()
            self.assertIsNotNone(combo_err)
            self.assertIn("--pp-size > 1", combo_err)

        # PP=2 + disaggregated PD -> REJECTED!
        mgr.scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(pp_size=2, dwdp_size=1, num_dp_ranks=1),
            ),
            mock.patch(
                "sglang.srt.distributed.communication_op.is_control_broadcast_local",
                return_value=False,
            ),
        ):
            pd_err = mgr._vmm_topology_rejection()
            self.assertIsNotNone(pd_err)
            self.assertIn("disaggregated", pd_err)
        mgr.scheduler.disaggregation_mode = DisaggregationMode.NULL

        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(pp_size=1, dwdp_size=2, num_dp_ranks=2),
            ),
            mock.patch(
                "sglang.srt.distributed.communication_op.is_control_broadcast_local",
                return_value=True,
            ),
        ):
            dwdp_err = mgr._vmm_topology_rejection()
            self.assertIsNotNone(dwdp_err)
            self.assertIn("DWDP", dwdp_err)

        # DP-attention local control broadcast with pp=1, dwdp=1, scheduler present -> ADMITTED!
        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(pp_size=1, dwdp_size=1, num_dp_ranks=2),
            ),
            mock.patch(
                "sglang.srt.distributed.communication_op.is_control_broadcast_local",
                return_value=True,
            ),
        ):
            self.assertIsNone(mgr._vmm_topology_rejection())

    def test_pp_world_atomic_vmm_control_and_serving_blocked(self):
        """Verifies PP > 1 defers VMM control requests until _pp_finish_vmm_control,
        blocks micro-batch launch via _pp_may_launch when suspended or pending,
        votes/barriers across world_group.cpu_group, and replies only from PP0."""
        from collections import deque

        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.managers.io_struct import (
            UpdateWeightsFromCacheReqInput,
            UpdateWeightsFromCacheReqOutput,
        )
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin

        class _FakePPSched(SchedulerPPMixin):
            def __init__(self, is_first: bool, is_last: bool):
                self.disaggregation_mode = DisaggregationMode.NULL
                self.pause_state = SimpleNamespace(may_launch=lambda: True, paused=False)
                self.pp_group = SimpleNamespace(
                    is_first_rank=is_first, is_last_rank=is_last
                )
                self.send_req_work = ["WORK_0"] if not is_last else []
                self.committed = []
                self.sent_outputs = []
                self.weight_updater = None

            def _pp_commit_comm_work(self, work):
                self.committed.extend(work)

            def send_control_output(self, output, recv_req):
                self.sent_outputs.append((output, recv_req))

        fake_parallel = SimpleNamespace(
            pp_size=2,
            dwdp_size=1,
            num_dp_ranks=1,
            world_group=SimpleNamespace(world_size=2, cpu_group="FAKE_WORLD_CPU_GROUP"),
        )
        req = UpdateWeightsFromCacheReqInput(op_id="pp-swap-1")
        fake_out = UpdateWeightsFromCacheReqOutput(
            success=True, message="Success", op_id="pp-swap-1"
        )

        for is_first, is_last in [(True, False), (False, True)]:
            sched = _FakePPSched(is_first=is_first, is_last=is_last)
            mgr = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
            mgr.scheduler = sched
            mgr._vmm_weights_suspended = False
            mgr._vmm_weights_corrupted = False
            mgr._vmm_hotswap_in_progress = False
            mgr._pending_dp_vmm_reqs = deque()
            mgr._dp_vmm_ready_to_execute = False
            mgr._pending_pp_vmm_reqs = deque()
            mgr._locally_resumed_tags = set()
            sched.weight_updater = mgr

            self.assertTrue(sched._pp_may_launch())
            mgr._vmm_weights_suspended = True
            self.assertFalse(sched._pp_may_launch())
            mgr._vmm_weights_suspended = False
            mgr.offload_tags = {"kv_cache"}
            self.assertFalse(sched._pp_may_launch())
            mgr.offload_tags = set()

            # Busy output ring delays _pp_finish_vmm_control until drained!
            sched.mbs = [SimpleNamespace(is_empty=lambda: False), None]
            self.assertFalse(sched._pp_pipeline_ring_drained())
            sched.mbs = [None, None]
            sched.pp_outputs = None
            sched.send_output_work = []
            sched.send_proxy_work = []
            self.assertTrue(sched._pp_pipeline_ring_drained())

            # Non-empty last_mbs (e.g. Pause(in_place) unfinished prefill) blocks _is_vmm_idle!
            mgr.is_fully_idle = lambda ignore_waiting=False: True
            sched.last_mbs = [SimpleNamespace(is_empty=lambda: False), None]
            with mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=fake_parallel,
            ):
                self.assertFalse(mgr._is_vmm_idle(ignore_waiting=True))
                sched.last_mbs = [None, None]
                self.assertTrue(mgr._is_vmm_idle(ignore_waiting=True))

            barriers = []
            with (
                mock.patch(
                    "sglang.srt.distributed.communication_op.is_control_broadcast_local",
                    return_value=False,
                ),
                mock.patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                    return_value=fake_parallel,
                ),
                mock.patch.object(
                    SchedulerWeightUpdaterManager,
                    "_update_weights_from_cache_impl",
                    return_value=fake_out,
                ) as mock_impl,
                mock.patch(
                    "torch.distributed.barrier",
                    side_effect=lambda group=None: barriers.append(group),
                ),
            ):
                # In process_input_requests: deferred, no premature reply!
                self.assertIsNone(mgr.update_weights_from_cache(req))
                self.assertTrue(mgr.has_pending_pp_vmm_control)
                self.assertFalse(sched._pp_may_launch())
                self.assertEqual(mock_impl.call_count, 0)

                # At _pp_finish_vmm_control: commits send_req_work, executes, barriers on world_group!
                sched._pp_finish_vmm_control()
                self.assertFalse(mgr.has_pending_pp_vmm_control)
                self.assertEqual(mock_impl.call_count, 1)
                self.assertEqual(barriers, ["FAKE_WORLD_CPU_GROUP"])
                if not is_last:
                    self.assertEqual(sched.committed, ["WORK_0"])
                    self.assertEqual(sched.send_req_work, [])
                # Only PP0 replies to TokenizerManager!
                if is_first:
                    self.assertEqual(len(sched.sent_outputs), 1)
                    self.assertIs(sched.sent_outputs[0][0], fake_out)
                else:
                    self.assertEqual(len(sched.sent_outputs), 0)

    def test_dp_attn_local_control_broadcast_rendezvous_and_full_tp_vote(self):
        """Verifies DPVmmControlVote column 13 in MLPSyncBatchInfo, deferred
        queuing when unpaused under local control broadcast, execution via
        execute_pending_dp_vmm_control() + send_control_output(), and immediate
        execution when paused/suspended."""
        from collections import deque

        from sglang.srt.managers.io_struct import (
            UpdateWeightsFromCacheReqInput,
            UpdateWeightsFromCacheReqOutput,
        )
        from sglang.srt.managers.scheduler_components.dp_attn import (
            DPVmmControlVote,
            MLPSyncBatchInfo,
        )

        # 1. MLPSyncBatchInfo column 13 carries vmm_ctrl_ready cleanly before departure_pending!
        info_ready = MLPSyncBatchInfo(
            num_dp_ranks=1,
            tp_size=1,
            cp_size=1,
            num_tokens=0,
            num_tokens_for_logprob=0,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=False,
            is_extend_in_batch=False,
            local_can_run_tbo=True,
            local_forward_mode=0,
            vmm_ctrl_ready=True,
        )
        row_ready = info_ready._get_local_tensor(device="cpu")
        fallback = info_ready._get_fallback_tensor(device="cpu")
        self.assertEqual(row_ready.numel(), fallback.numel())
        self.assertEqual(int(row_ready[13].item()), 1)
        self.assertEqual(int(fallback[13].item()), 0)
        vote_obj = DPVmmControlVote(local=True)
        self.assertTrue(vote_obj.local)
        self.assertFalse(vote_obj.all_ready)

        # 2. Unpaused DP-attention local broadcast defers request until rendezvous,
        #    then execute_pending_dp_vmm_control() runs and sends output!
        sent_outputs: list = []
        fake_sched = SimpleNamespace(
            pause_state=SimpleNamespace(paused=False),
            require_mlp_sync=True,
            send_control_output=lambda out, req: sent_outputs.append((out, req)),
        )
        mgr = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
        mgr.scheduler = fake_sched
        mgr._vmm_weights_suspended = False
        mgr._vmm_weights_corrupted = False
        mgr._vmm_hotswap_in_progress = False
        mgr._pending_dp_vmm_reqs = deque()
        mgr._dp_vmm_ready_to_execute = False

        req = UpdateWeightsFromCacheReqInput(op_id="dp-swap-1")
        fake_out = UpdateWeightsFromCacheReqOutput(
            success=True, message="Success", op_id="dp-swap-1"
        )
        fake_parallel = SimpleNamespace(
            pp_size=1,
            dwdp_size=1,
            num_dp_ranks=2,
            tp_group=SimpleNamespace(world_size=2, cpu_group="FAKE_TP_CPU_GROUP"),
        )
        with (
            mock.patch(
                "sglang.srt.distributed.communication_op.is_control_broadcast_local",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=fake_parallel,
            ),
            mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_update_weights_from_cache_impl",
                return_value=fake_out,
            ) as mock_impl,
        ):
            def _fake_all_gather(per_rank, obj, group=None):
                self.assertEqual(group, "FAKE_TP_CPU_GROUP")
                per_rank[0] = obj
                per_rank[1] = obj

            # Unpaused -> deferred!
            ret = mgr.update_weights_from_cache(req)
            self.assertIsNone(ret)
            self.assertTrue(mgr.has_pending_dp_vmm_control)
            self.assertEqual(mock_impl.call_count, 0)

            # Rendezvous marks ready -> consume + execute votes identity & sends output!
            mgr.mark_dp_vmm_ready()
            self.assertTrue(mgr.consume_dp_vmm_ready())
            self.assertFalse(mgr.dp_vmm_ready_to_execute)
            with mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_all_gather
            ):
                mgr.execute_pending_dp_vmm_control()
            self.assertFalse(mgr.has_pending_dp_vmm_control)
            self.assertEqual(mock_impl.call_count, 1)
            self.assertEqual(len(sent_outputs), 1)
            self.assertIs(sent_outputs[0][0], fake_out)

            # Mismatched queued op identity (including None vs str version) -> refused cleanly!
            def _fake_mismatch_gather(per_rank, obj, group=None):
                per_rank[0] = obj
                per_rank[1] = ("hotswap", "dp-swap-1", "all", "v1", ())

            with mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_mismatch_gather
            ):
                mismatch_err = mgr._vote_dp_vmm_identity("hotswap", req)
            self.assertIsNotNone(mismatch_err)
            self.assertIn("disagreed on VMM control", mismatch_err)

            # Paused-via-ZMQ STILL defers through DPVmmControlVote (prevents [Pause, Swap] split),
            # while serving-blocked (uniformly set across all DP ranks by Sleep) executes immediately!
            fake_sched.pause_state.paused = True
            ret_paused = mgr.update_weights_from_cache(req)
            self.assertIsNone(ret_paused)
            self.assertTrue(mgr.has_pending_dp_vmm_control)
            mgr._pending_dp_vmm_reqs.clear()

            mgr._vmm_weights_suspended = True
            ret2 = mgr.update_weights_from_cache(req)
            self.assertIs(ret2, fake_out)
            self.assertEqual(mock_impl.call_count, 2)
            mgr._vmm_weights_suspended = False

            with mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_all_gather
            ):
                gathered = mgr._vmm_all_gather_object("ballot")
            self.assertEqual(gathered, ["ballot", "ballot"])

    def test_in_place_paused_eplb_low_jitter_swap_and_non_eplb_refusal(self):
        """Verifies low-jitter in-place paused EPLB hot-swap:
        - When requests remain in running_batch under pause(mode='in_place'),
          _update_weights_from_cache_impl fences wait_for_launched_forward()
          and passes require_eplb_only=True.
        - _execute_vmm_hotswap admits KV-preserving zero-recapture EPLB swaps
          with 0 KV flush, while strictly refusing non-EPLB updates or
          CUDA Graph recapture in Vote 1 before any page is unmapped."""
        from contextlib import nullcontext

        from sglang.srt.managers.io_struct import UpdateWeightsFromCacheReqInput

        fenced = []
        flushed = []
        fake_sched = SimpleNamespace(
            pause_state=SimpleNamespace(paused=True),
            wait_for_launched_forward=lambda: fenced.append(True),
            tree_cache=SimpleNamespace(linker=None, cache_controller=None),
        )
        mgr = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
        mgr.scheduler = fake_sched
        mgr.draft_worker = None
        mgr.offload_tags = set()
        mgr._vmm_weights_suspended = False
        mgr._vmm_weights_corrupted = False
        mgr._vmm_hotswap_in_progress = False
        mgr.is_fully_idle = lambda ignore_waiting=False: False
        mgr.flush_cache = lambda **kw: (flushed.append(True), True)[1]

        def _make_runner(*, is_eplb: bool, need_recapture: bool = False):
            prep = SimpleNamespace(
                manifest=SimpleNamespace(version="v1"),
                need_graph_recapture=need_recapture,
                is_eplb_only_swap=is_eplb,
                version_changed=True,
            )
            loader = SimpleNamespace(
                supports_vmm_hotswap=True,
                prepare_hotswap=lambda **kw: prep,
                apply_hotswap=lambda *a, **kw: None,
                post_remap_sync=lambda *a, **kw: None,
                commit_hotswap=lambda *a, **kw: None,
                abort_hotswap=lambda *a, **kw: None,
            )
            return SimpleNamespace(loader=loader, model=None)

        req = UpdateWeightsFromCacheReqInput(
            op_id="eplb-in-place", allow_delta=True, preserve_kv_on_eplb=True
        )
        with (
            mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_vmm_static_topology_rejection",
                return_value=None,
            ),
            mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_vmm_topology_rejection",
                return_value=None,
            ),
            mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_vote_dp_vmm_identity",
                return_value=None,
            ),
            mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_vmm_all_gather_object",
                side_effect=lambda obj: [obj, obj],
            ),
            mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_observe_weight_load",
                return_value=nullcontext(),
            ),
        ):
            # 1. Busy + in_place paused + EPLB-only -> fences forward & SUCCEEDS with 0 KV flush!
            with mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_select_runners",
                return_value=[("target", _make_runner(is_eplb=True))],
            ):
                out_ok = mgr._update_weights_from_cache_impl(req)
            self.assertTrue(out_ok.success, out_ok.message)
            self.assertEqual(fenced, [True])
            self.assertEqual(flushed, [])

            # 1b. Busy + in_place paused + EPLB target + unchanged draft (version_changed=False)
            #     -> MUST preserve KV (0 flush) and SUCCEED!
            noop_draft = _make_runner(is_eplb=False)
            noop_draft.loader.prepare_hotswap = lambda **kw: SimpleNamespace(
                manifest=SimpleNamespace(version="v0"),
                need_graph_recapture=False,
                is_eplb_only_swap=False,
                version_changed=False,
            )
            with mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_select_runners",
                return_value=[
                    ("target", _make_runner(is_eplb=True)),
                    ("draft", noop_draft),
                ],
            ):
                out_draft = mgr._update_weights_from_cache_impl(req)
            self.assertTrue(out_draft.success, out_draft.message)
            self.assertEqual(flushed, [])

            # 1c. Single-rank forward fence error MUST be caught inside
            #     _execute_vmm_hotswap and enter Vote 1 (not raise & strand peers)!
            vote_calls = []

            def _record_gather(obj):
                vote_calls.append(obj)
                return [obj, obj]

            fake_sched.wait_for_launched_forward = mock.Mock(
                side_effect=RuntimeError("cuda sync boom")
            )
            with (
                mock.patch.object(
                    SchedulerWeightUpdaterManager,
                    "_vmm_all_gather_object",
                    side_effect=_record_gather,
                ),
                mock.patch.object(
                    SchedulerWeightUpdaterManager,
                    "_select_runners",
                    return_value=[("target", _make_runner(is_eplb=True))],
                ),
            ):
                out_fence = mgr._update_weights_from_cache_impl(req)
            self.assertFalse(out_fence.success)
            self.assertIn("forward fence failed", out_fence.message)
            # Both idle/paused gather AND Vote 1 gather ran!
            self.assertGreaterEqual(len(vote_calls), 2)
            fake_sched.wait_for_launched_forward = lambda: fenced.append(True)

            # 2. Busy + in_place paused + non-EPLB RL update -> REFUSED in Vote 1!
            with mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_select_runners",
                return_value=[("target", _make_runner(is_eplb=False))],
            ):
                out_rl = mgr._update_weights_from_cache_impl(req)
            self.assertFalse(out_rl.success)
            self.assertIn("in-place paused hot-swap is only permitted", out_rl.message)

            # 3. Busy + in_place paused + EPLB with graph recapture -> REFUSED in Vote 1!
            with mock.patch.object(
                SchedulerWeightUpdaterManager,
                "_select_runners",
                return_value=[
                    ("target", _make_runner(is_eplb=True, need_recapture=True))
                ],
            ):
                out_cg = mgr._update_weights_from_cache_impl(req)
            self.assertFalse(out_cg.success)
            self.assertIn("in-place paused hot-swap is only permitted", out_cg.message)

            # 4. Busy + NOT paused -> REFUSED before entering _execute_vmm_hotswap!
            fake_sched.pause_state.paused = False
            out_unpaused = mgr._update_weights_from_cache_impl(req)
            self.assertFalse(out_unpaused.success)
            self.assertIn("requests are still running", out_unpaused.message)

    def test_zero_copy_ipc_receiver_and_direct_vmm_manifest_builder(self):
        """Verifies zero-copy IPC StreamingWeightReceiver (defer_ack_until_eos)
        and build_direct_vmm_manifest (in-place BLAKE3 + reallocation guard)."""
        from sglang.srt.weight_cache.hotswap import build_direct_vmm_manifest

        # 1. clone_to_daemon=False without defer_ack_until_eos is still rejected
        with self.assertRaises(ValueError):
            StreamingWeightReceiver([], clone_to_daemon=False, defer_ack_until_eos=False)

        # 2. clone_to_daemon=False WITH defer_ack_until_eos=True yields exact
        #    tensor pointers and holds all ACKs until flush_deferred_acks()
        t0 = torch.full((4, 4), 3.0)
        t1 = torch.full((4,), 2.0)
        acked: list[int] = []
        buckets = [
            StreamBucket(bucket_id=0, weights=[("linear.weight", t0)]),
            StreamBucket(bucket_id=1, weights=[("scale_buf", t1)]),
            StreamBucket(
                bucket_id=2,
                weights=[],
                is_end=True,
                expected_keys=["linear.weight", "scale_buf"],
            ),
        ]
        recv = StreamingWeightReceiver(
            buckets,
            ack_fn=acked.append,
            clone_to_daemon=False,
            defer_ack_until_eos=True,
            expected_keys=["linear.weight", "scale_buf"],
        )
        got = list(recv)
        self.assertTrue(recv.completed)
        self.assertEqual(acked, [])  # ACKs strictly deferred until load_weights returns!
        self.assertEqual(got[0][1].data_ptr(), t0.data_ptr())
        self.assertEqual(got[1][1].data_ptr(), t1.data_ptr())
        recv.flush_deferred_acks()
        self.assertEqual(acked, [0, 1, 2])

        # 3. build_direct_vmm_manifest verifies in-place VMM binding + recomputes BLAKE3
        man0, st0 = _export_toy_manifest(weight_val=1.0, version="v0")
        with torch.device("meta"):
            skel = _ToyRLModel(hidden=8)
        rw_storages = {k: v.clone() for k, v in st0.items()}
        live = load_diff.install(
            skeleton=skel, manifest=man0, storages=rw_storages, include_expert_map=False
        )
        with torch.no_grad():
            live.linear.weight.fill_(7.5)
        man1 = build_direct_vmm_manifest(
            man0, rw_storages, live, new_version="v1-direct"
        )
        self.assertEqual(man1.version, "v1-direct")
        self.assertTrue(man1.source.get("direct_vmm_ingest"))
        self.assertEqual(
            compute_manifest_layout_digest(man0),
            compute_manifest_layout_digest(man1),
        )
        validate_post_hotswap(live, rw_storages, man1, include_expert_map=False)

        # If a loader reallocates a parameter outside the RW VMM VA -> strictly refused!
        live.linear.weight = nn.Parameter(torch.full((8, 8), 7.5))
        with self.assertRaises(HotswapIncompatibleError):
            build_direct_vmm_manifest(
                man0, rw_storages, live, new_version="v2-bad"
            )

    def test_rl_client_pre_bucketed_zero_copy_ipc_over_unix_socket(self):
        """Verifies WeightCacheRLClient.sync_weights() with verl-style
        pre_bucketed=True and zero_copy_ipc=True over a live Unix socket."""
        from sglang.srt.weight_cache.rl_client import WeightCacheRLClient

        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "daemon.sock")
            ready_path = os.path.join(tmpdir, "daemon.ready")

            daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
            daemon.gpu_id = 0
            daemon.tp_rank = 0
            daemon.socket_path = sock_path
            daemon.ready_path = ready_path
            daemon.config = {}
            daemon.transport_name = VMM_FD_BACKEND
            daemon.daemon_instance_id = "inst-rl-client"
            daemon.packings = {}
            daemon._packings_by_tag = {}
            daemon.preloaded_weights_bytes = 0
            daemon._preloaded_bytes_by_tag = {}
            daemon.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
            daemon.registry = DaemonRegistry()
            daemon._selector = None
            daemon._ingest_worker = None
            daemon._ingest_futures = {}
            daemon._reload_fn = None
            daemon._running = False
            daemon._reload_ctx_by_role = {
                "target": {"expected_keys": ["linear.weight", "scale_buf"]}
            }
            seen_flags: dict = {}

            def _fake_ingest(receiver, *, op_id=None, parent_version=None, role="target", direct_vmm=True, zero_copy_ipc=False):
                got = dict(receiver)
                receiver.flush_deferred_acks()
                seen_flags["direct_vmm"] = direct_vmm
                seen_flags["zero_copy_ipc"] = zero_copy_ipc
                seen_flags["keys"] = sorted(got.keys())
                return {
                    "version": "ver-direct-1",
                    "op_id": op_id,
                    "direct_vmm": direct_vmm,
                    "zero_copy_ipc": zero_copy_ipc,
                }

            daemon.ingest_from_stream = _fake_ingest  # type: ignore[method-assign]
            srv = threading.Thread(target=daemon.serve, daemon=True)
            srv.start()
            try:
                deadline = time.monotonic() + 5.0
                while not os.path.exists(ready_path) and time.monotonic() < deadline:
                    time.sleep(0.02)
                client = WeightCacheRLClient(sock_path)
                # verl get_named_tensor_buckets style pre-bucketed batches
                verl_buckets = [
                    [("linear.weight", torch.ones(4, 4))],
                    [("scale_buf", torch.full((4,), 2.0))],
                ]
                res = client.sync_weights(
                    verl_buckets,
                    op_id="rl-step-1",
                    pre_bucketed=True,
                    direct_vmm=True,
                    zero_copy_ipc=True,
                )
                self.assertEqual(res["version"], "ver-direct-1")
                self.assertTrue(res["direct_vmm"])
                self.assertTrue(res["zero_copy_ipc"])
                self.assertEqual(res["buckets"], 2)
                self.assertEqual(seen_flags["keys"], ["linear.weight", "scale_buf"])
            finally:
                daemon._running = False
                srv.join(timeout=5.0)
                if daemon._ingest_worker is not None:
                    daemon._ingest_worker.close()

    def test_direct_vmm_audit_hardening_invariants(self):
        """Regression tests for GPT-6.2 pr-wc-16 audit findings:
        #1 constructor buffer preservation, #2 same-ptr stride drift caught by
        check_install, #4 duplicate stage refusal, #5 uncommitted & leased
        eviction protection, #8 multi-engine explicit version requirement."""
        from sglang.srt.weight_cache.hotswap import build_direct_vmm_manifest
        from sglang.srt.weight_cache.rl_client import WeightCacheRLClient
        from sglang.srt.weight_cache.snapshot_loader import Exported

        # #1: Non-parameter buffer (scale_buf / RoPE cos_sin_cache) snapshotted
        man0, st0 = _export_toy_manifest(weight_val=1.0, version="v0")
        exp0 = Exported(
            storages=st0, spec=_make_toy_spec(), load_diff=man0.load_diff
        )
        preserved = WeightCacheDaemon._snapshot_non_param_storages(exp0)
        self.assertTrue(len(preserved) >= 1)

        # Zero-fill target buffers, restore preserved constructor buffers, write only param
        rw_zero = {k: torch.zeros_like(v) for k, v in st0.items()}
        for s_name, raw_bytes in preserved.items():
            rw_zero[s_name].copy_(torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8))
        with torch.device("meta"):
            skel = _ToyRLModel(hidden=8)
        live = load_diff.install(
            skeleton=skel,
            manifest=man0,
            storages=rw_zero,
            include_expert_map=False,
            verify_digests=False,
        )
        with torch.no_grad():
            live.linear.weight.fill_(3.25)
        # Constructor buffer scale_buf MUST remain 1.0 (NOT zeroed!)
        self.assertTrue(torch.allclose(live.scale_buf, torch.ones(8)))
        man1 = build_direct_vmm_manifest(man0, rw_zero, live, new_version="v1-ok")
        validate_post_hotswap(live, rw_zero, man1, include_expert_map=False)

        # #2: Same-pointer stride/shape drift MUST be caught by check_install!
        live.linear.weight = nn.Parameter(live.linear.weight.data.t())
        with self.assertRaises(HotswapIncompatibleError):
            build_direct_vmm_manifest(man0, rw_zero, live, new_version="v2-drift")

        # #4 & #5: Duplicate stage refused; uncommitted & leased versions protected from evict!
        reg = DaemonRegistry()
        tr0 = _FakeDaemonVmmTransport([4096], {})
        tr1 = _FakeDaemonVmmTransport([4096], {})
        reg.stage("tag0", man0, tr0)
        reg.show("grp0", "v0")
        with self.assertRaises(RuntimeError):
            reg.stage("tag0", man0, tr1)
        # Stage v1 WITHOUT calling show() -> evict(keep_visible=True) MUST NOT evict v1!
        reg.stage("tag0", man1, tr1)
        evicted_uncommitted = reg.evict(keep_visible=True)
        self.assertEqual(evicted_uncommitted, [])
        reg.show("grp0", "v1-ok")
        # Now v0 is non-visible, but passing exclude_keys={("tag0", "v0")} protects active leases!
        evicted_leased = reg.evict(
            keep_visible=True, exclude_keys={("tag0", "v0")}
        )
        self.assertEqual(evicted_leased, [])
        evicted_free = reg.evict(keep_visible=True)
        self.assertEqual([v for _, v, _ in evicted_free], ["v0"])

        # #8: Multi-engine swap/wake require explicit pinned version
        with self.assertRaises(ValueError):
            WeightCacheRLClient.swap_engines(
                ["http://127.0.0.1:1", "http://127.0.0.1:2"], op_id="op1"
            )
        with self.assertRaises(ValueError):
            WeightCacheRLClient.wake_engines(
                ["http://127.0.0.1:1", "http://127.0.0.1:2"]
            )


if __name__ == "__main__":
    unittest.main()
