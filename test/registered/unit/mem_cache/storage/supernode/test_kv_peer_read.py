"""Peer KV page reads and writes: contract tests against a fake CUDA boundary, and
two-process GPU tests over CUDA FABRIC and EGM HOST_NUMA exports, byte-checked."""

import contextlib
import multiprocessing as mp
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from sglang.srt.mem_cache.storage.supernode import kv_peer_read
from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
    KvPeerExporter,
    KvPeerReader,
    PeerBuffer,
    PeerReadBusy,
    PeerReadError,
    PeerRegion,
    PeerRegionDescriptor,
    PeerWriteBuffer,
    ReadGroup,
    ReadState,
    WriteGroup,
    export_region,
)
from sglang.srt.utils.cuda_vmm_utils import (
    VmmReservation,
    align_up,
    create_host_numa_allocation,
    get_allocation_granularity,
    get_device_host_numa_id,
    get_gpu_fabric_clique,
    make_device_allocation_prop,
    release_host_numa_allocation,
    tensor_from_pointer,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=40, stage="base-c", runner_config="2-gpu-gb300")

PAGE = 256
OWNER_DEV, READER_DEV = 0, 1
CLIQUE = (b"c" * 16, 1)
NOT_STICKY, STICKY = False, True


# ===== Contract tests against a fake CUDA boundary =====


def describe(base, size, clique=CLIQUE):
    # The fake's FABRIC handle is the owner's base address.
    return PeerRegionDescriptor(
        version=1,
        size=size,
        fabric_handle=base.to_bytes(8, "little") * 8,
        fabric_clique=clique,
    )


class FakeStream:
    def __init__(self, env, name):
        self.env = env
        self.name = name

    def wait_stream(self, producer):
        self.env.log.append(("wait", producer))

    def wait_event(self, producer):
        self.env.log.append(("wait", producer))

    def synchronize(self):
        self.env.log.append(("sync", self.name))
        if self.env.sticky or self.env.fail_sync:
            raise RuntimeError("CUDA error: stream synchronize failed")
        self.env.synced_upto[self] = self.env.events
        self.env.land(len(self.env.pending))


class FakeEvent:
    def __init__(self, env, number, mark, stream=None):
        self.env, self.number, self.mark, self.stream = env, number, mark, stream

    def query(self):
        sticky = self.env.event_errors.get(self.number)
        if sticky is not None:
            self.env.sticky |= sticky
            raise RuntimeError(f"CUDA error reported on event {self.number}")
        held = self.env.hold or (
            self.env.hold_from is not None and self.number >= self.env.hold_from
        )
        if held and self.number > self.env.synced_upto.get(self.stream, -1):
            return False
        self.env.land(self.mark)
        return True

    def synchronize(self):
        self.env.log.append(("event_sync", self.number))
        if self.env.gate is not None:
            assert self.env.gate.wait(10), "gate never opened"
        sticky = self.env.event_errors.get(self.number)
        if sticky is not None:
            self.env.sticky |= sticky
            raise RuntimeError(f"CUDA error reported on event {self.number}")
        sync_sticky = self.env.sync_only_errors.get(self.number)
        if sync_sticky is not None:
            self.env.sticky |= sync_sticky
            if not sync_sticky:
                self.env.hold = False
            raise RuntimeError(f"CUDA sync error reported on event {self.number}")
        prev = self.env.synced_upto.get(self.stream, -1)
        if self.number > prev:
            self.env.synced_upto[self.stream] = self.number
        self.env.land(self.mark)


class FakeCudaEnv:
    """Byte-addressed fake patched at kv_peer_read's CUDA boundary."""

    def __init__(self, clique=CLIQUE):
        self.allocs = {}  # base -> (bytearray, device)
        self.clique = clique
        self.pending = []  # queued copies, in stream order
        self.landed = 0
        self.log = []
        self.streams = 0
        self.events = 0
        self.launches = 0
        self.copies = 0
        self.fail_launch_at = None
        self.fail_copy = False
        self.fail_record = False
        self.fail_sync = False
        self.event_errors = {}  # event number -> whether its error is sticky
        self.sync_only_errors = {}  # event number -> sticky flag, raised on synchronize() only
        self.sticky = False
        self.hold = False
        self.hold_from = None
        self.synced_upto = {}
        self.gate = None
        self.uploads = []  # list of array counts per _upload_tables call
        self.maps = []  # read_only flag of every map_fabric_import call
        self._next = 1 << 20

    def alloc(self, size, device, fill=0):
        base, self._next = self._next, self._next + (size + (1 << 20))
        self.allocs[base] = (bytearray([fill]) * size, device)
        return base

    def _locate(self, addr):
        for base, (buf, _) in self.allocs.items():
            if base <= addr < base + len(buf):
                return buf, addr - base
        raise AssertionError(f"wild address {addr:#x}")

    def read(self, addr, n):
        buf, off = self._locate(addr)
        return bytes(buf[off : off + n])

    def land(self, upto):
        while self.landed < upto:
            src, dst, n = self.pending[self.landed]
            data = self.read(src, n)
            buf, off = self._locate(dst)
            buf[off : off + n] = data
            self.landed += 1

    def fabric_clique(self, device):
        return self.clique

    def export_handle(self, base):
        return int(base).to_bytes(8, "little") * 8

    def map_import(self, fabric_handle, size, device_id, read_only=True):
        self.log.append("map")
        self.maps.append(read_only)
        return int.from_bytes(fabric_handle[:8], "little")  # alias the owner's bytes

    def unmap_import(self, address, size):
        self.log.append("unmap")

    def pointer_device(self, pointer, device=0):
        for base, (buf, dev) in self.allocs.items():
            if base <= pointer < base + len(buf):
                return dev
        return None

    def new_stream(self, device=None):
        self.streams += 1
        return FakeStream(self, f"stream-{self.streams}")

    def warmup(self, device, stream, num_blocks, load=True):
        self.log.append("warmup" if load else "warmup-write")

    def upload(self, arrays, device):
        self.uploads.append(len(arrays))
        return tuple(torch.from_numpy(array.copy()) for array in arrays)

    def gather(
        self,
        src_ptrs,
        dst_ptrs,
        src_pages,
        dst_pages,
        page_bytes,
        num_blocks,
        src_stride=None,
    ):
        if self.fail_launch_at == self.launches:
            raise RuntimeError("launch failed")
        self.launches += 1
        self.log.append("launch")
        stride = page_bytes if src_stride is None else src_stride
        for s, d in zip(src_ptrs.tolist(), dst_ptrs.tolist()):
            for sp, dp in zip(src_pages.tolist(), dst_pages.tolist()):
                self.pending.append((s + sp * stride, d + dp * page_bytes, page_bytes))

    def scatter(
        self,
        src_ptrs,
        dst_ptrs,
        src_pages,
        dst_pages,
        page_bytes,
        num_blocks,
        dst_stride=None,
    ):
        if self.fail_launch_at == self.launches:
            raise RuntimeError("launch failed")
        self.launches += 1
        self.log.append("launch")
        stride = page_bytes if dst_stride is None else dst_stride
        for s, d in zip(src_ptrs.tolist(), dst_ptrs.tolist()):
            for sp, dp in zip(src_pages.tolist(), dst_pages.tolist()):
                self.pending.append((s + sp * page_bytes, d + dp * stride, page_bytes))

    def copy(self, srcs, dsts, sizes, copy_attrs, stream):
        if self.fail_copy or self.fail_launch_at == self.launches:
            raise RuntimeError("copy failed")
        self.copies += 1
        self.launches += 1
        self.log.append(("copy", len(sizes)))
        self.pending += zip(srcs.tolist(), dsts.tolist(), sizes.tolist())

    def record_event(self, stream):
        if self.fail_record:
            raise RuntimeError("record failed")
        number = self.events
        self.events += 1
        self.log.append(("record", number, stream))
        return FakeEvent(self, number, len(self.pending), stream)

    @contextlib.contextmanager
    def patched(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.multiple(
                    kv_peer_read,
                    _fabric_clique=self.fabric_clique,
                    export_fabric_handle=self.export_handle,
                    map_fabric_import=self.map_import,
                    unmap_fabric_import=self.unmap_import,
                    _pointer_device=self.pointer_device,
                    _make_copy_attrs=lambda: object(),
                    _warmup_kernel=self.warmup,
                    _upload_tables=self.upload,
                    gather_pages=self.gather,
                    scatter_pages=self.scatter,
                    _copy_batch=self.copy,
                    _record_event=self.record_event,
                )
            )
            stack.enter_context(
                mock.patch.object(torch.cuda, "Stream", side_effect=self.new_stream)
            )
            stack.enter_context(
                mock.patch.object(
                    torch.cuda,
                    "stream",
                    side_effect=lambda stream: contextlib.nullcontext(),
                )
            )
            yield self


class PeerReadTestBase(CustomTestCase):
    NUM_PAGES = 8

    def setUp(self):
        self.env = FakeCudaEnv()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(self.env.patched())
        self.layers = 2
        self.region_bytes = self.layers * self.NUM_PAGES * PAGE
        self.src = self.env.alloc(self.region_bytes, OWNER_DEV)
        buf, _ = self.env.allocs[self.src]
        buf[:] = bytes(range(256)) * (self.region_bytes // 256)
        for layer in range(self.layers):
            for page in range(self.NUM_PAGES):
                off = (layer * self.NUM_PAGES + page) * PAGE
                buf[off : off + 2] = bytes([layer, page])
        self.dst = [
            self.env.alloc(self.NUM_PAGES * PAGE, READER_DEV, fill=0xEE)
            for _ in range(self.layers)
        ]
        self.exporter = KvPeerExporter(OWNER_DEV)
        self.reader = KvPeerReader(READER_DEV)
        self.desc = self.exporter.export(self.src, self.region_bytes, region_id="kv")
        self.region = self.reader.import_region(self.desc)

    def group(self, src_pages, dst_pages, layers=None, dst=None, regions=None):
        dst = dst or self.dst
        regions = regions or [self.region] * self.layers
        layers = range(self.layers) if layers is None else layers
        buffers = tuple(
            PeerBuffer(
                src_region=regions[layer],
                src_offset=layer * self.NUM_PAGES * PAGE,
                dst_base=dst[layer],
                page_bytes=PAGE,
                dst_num_pages=self.NUM_PAGES,
            )
            for layer in layers
        )
        return ReadGroup(
            buffers=buffers,
            src_pages=np.array(src_pages),
            dst_pages=np.array(dst_pages),
        )

    def dst_page(self, layer, page):
        return self.env.read(self.dst[layer] + page * PAGE, PAGE)

    def src_page(self, layer, page):
        return self.env.read(self.src + (layer * self.NUM_PAGES + page) * PAGE, PAGE)


class TestPrewarm(PeerReadTestBase):
    def test_prewarm_uploads_tables_once_and_read_reuses_them(self):
        buffers = self.group([0], [0]).buffers
        with self.assertRaises(ValueError):
            self.reader.prewarm_read_buffers(())
        self.assertEqual(self.env.uploads, [])

        self.reader.prewarm_read_buffers(buffers)
        self.assertEqual(self.env.uploads, [2])
        buffer_set = self.reader._buffer_sets[id(buffers)]
        self.assertIsNotNone(buffer_set.tables)
        self.assertEqual(self.env.launches, 0)

        self.reader.prewarm_read_buffers(buffers)
        self.assertEqual(self.env.uploads, [2])

        batch = self.reader.read(
            [
                ReadGroup(
                    buffers=buffers, src_pages=np.array([5]), dst_pages=np.array([0])
                )
            ]
        )
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)
        # Only src_pages and dst_pages are uploaded; base tables were already resident.
        self.assertEqual(self.env.uploads, [2, 2])
        self.assertEqual(self.dst_page(0, 0), self.src_page(0, 5))

    def test_prewarm_sync_failure_leaves_tables_non_resident(self):
        buffers = self.group([0], [0]).buffers
        self.env.fail_sync = True
        with self.assertRaises(PeerReadError):
            self.reader.prewarm_read_buffers(buffers)
        buffer_set = self.reader._buffer_sets[id(buffers)]
        self.assertIsNone(buffer_set.tables)
        self.assertEqual(len(self.env.uploads), 1)

        self.env.fail_sync = False
        self.reader.prewarm_read_buffers(buffers)
        self.assertIsNotNone(buffer_set.tables)
        self.assertEqual(len(self.env.uploads), 2)


class TestReadData(PeerReadTestBase):
    def test_pages_land_and_untouched_pages_keep_sentinel(self):
        self.env.hold = True
        batch = self.reader.read([self.group([5, 1], [0, 3]), self.group([7], [6])])
        status = self.reader.wait(batch)
        self.assertEqual(status.state, ReadState.SUCCESS)
        self.assertEqual(status.groups_done, 2)
        self.assertIn(("event_sync", 1), self.env.log)
        for layer in range(self.layers):
            for sp, dp in ((5, 0), (1, 3), (7, 6)):
                self.assertEqual(self.dst_page(layer, dp), self.src_page(layer, sp))
            for dp in (1, 2, 4, 5, 7):
                self.assertEqual(self.dst_page(layer, dp), b"\xee" * PAGE)
        self.reader.release(batch)
        with self.assertRaises(ValueError):
            self.reader.status(batch)

    def test_kernel_is_warmed_before_the_first_read(self):
        self.assertLess(self.env.log.index("warmup"), self.env.log.index("map"))

    def test_copy_engine_merges_pages_adjacent_on_both_sides(self):
        reader = KvPeerReader(READER_DEV, copy_engine=True)
        region = reader.import_region(describe(self.src, self.region_bytes))
        # Runs: 1-3 -> 4-6; 5 -> 7; 6 -> 0 (the source is adjacent, the destination not).
        pairs = ((1, 4), (2, 5), (3, 6), (5, 7), (6, 0))
        group = self.group(
            [s for s, _ in pairs],
            [d for _, d in pairs],
            regions=[region] * self.layers,
        )
        batch = reader.read([group])
        self.assertEqual(reader.wait(batch).state, ReadState.SUCCESS)
        self.assertIn(("copy", 3 * self.layers), self.env.log)
        self.assertNotIn("launch", self.env.log)
        for layer in range(self.layers):
            for sp, dp in pairs:
                self.assertEqual(self.dst_page(layer, dp), self.src_page(layer, sp))
            for dp in (1, 2, 3):
                self.assertEqual(self.dst_page(layer, dp), b"\xee" * PAGE)

    def test_producer_stream_is_waited_before_any_launch(self):
        batch = self.reader.read([self.group([0], [0])], producer_stream="prod")
        self.assertLess(
            self.env.log.index(("wait", "prod")), self.env.log.index("launch")
        )
        self.reader.wait(batch)
        self.reader.release(batch)

    def test_mutating_caller_page_array_during_read_cannot_bypass_checks(self):
        src_pages = np.array([1], dtype=np.int64)
        dst_pages = np.array([2], dtype=np.int64)
        group = ReadGroup(
            buffers=self.group([1], [2]).buffers,
            src_pages=src_pages,
            dst_pages=dst_pages,
        )
        orig_upload = self.env.upload

        def mutating_upload(arrays, device):
            src_pages[0] = self.NUM_PAGES + 5
            dst_pages[0] = self.NUM_PAGES + 5
            return orig_upload(arrays, device)

        with mock.patch.object(
            kv_peer_read, "_upload_tables", side_effect=mutating_upload
        ):
            batch = self.reader.read([group])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        for layer in range(self.layers):
            self.assertEqual(self.dst_page(layer, 2), self.src_page(layer, 1))
        self.reader.release(batch)


class TestValidation(PeerReadTestBase):
    def test_rejected_batches_touch_nothing(self):
        n = self.NUM_PAGES
        local = self.env.alloc(self.region_bytes, READER_DEV)
        imported = self.reader.import_region(describe(local, self.region_bytes))
        other_reader = KvPeerReader(READER_DEV)
        foreign = other_reader.import_region(describe(self.src, self.region_bytes))
        on_owner = self.env.alloc(n * PAGE, OWNER_DEV)
        short = self.env.alloc(PAGE, READER_DEV)
        shifted = [self.dst[0] + PAGE, self.dst[1]]
        cases = {
            "source page beyond region": [self.group([0], [0]), self.group([n], [1])],
            "destination page beyond buffer": [
                self.group([0], [0]),
                self.group([1], [n]),
            ],
            "duplicate destination page in group": [self.group([0, 1], [2, 2])],
            "same destination page in two groups": [
                self.group([0], [2]),
                self.group([1], [2]),
            ],
            "two buffers share destination": [
                self.group([0], [2], dst=[self.dst[0], self.dst[0]])
            ],
            "partially overlapping destinations": [
                self.group([0], [0]),
                self.group([1], [5], dst=shifted),
            ],
            "destination on another device": [
                self.group([0], [0], dst=[on_owner, self.dst[1]])
            ],
            "destination inside an imported region": [
                self.group([0], [0], dst=[imported.address, self.dst[1]])
            ],
            "destination running past its allocation": [
                self.group([0], [0], dst=[short, self.dst[1]])
            ],
            "misaligned destination": [
                self.group([0], [0], dst=[self.dst[0] + 16, self.dst[1]])
            ],
            "page lists of different lengths": [self.group([0, 1], [0])],
            "negative page id": [self.group([-1], [0])],
            "region of another reader": [
                self.group([0], [0], regions=[foreign] * self.layers)
            ],
            "empty batch": [],
        }
        before = [bytes(self.env.allocs[d][0]) for d in self.dst]
        for name, groups in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.reader.read(groups)
        self.assertEqual(self.env.launches, 0)
        self.assertEqual([bytes(self.env.allocs[d][0]) for d in self.dst], before)


class TestRegionsAndLeases(PeerReadTestBase):
    def test_one_batch_reads_several_regions_and_pins_them(self):
        second = self.reader.import_region(
            self.exporter.export(self.src, self.region_bytes, region_id="kv")
        )
        self.env.hold = True
        batch = self.reader.read([self.group([2], [4], regions=[self.region, second])])
        for region in (self.region, second):
            with self.assertRaises(PeerReadBusy):
                self.reader.unmap(region)
        self.env.hold = False
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        for layer in range(self.layers):
            self.assertEqual(self.dst_page(layer, 4), self.src_page(layer, 2))
        self.reader.release(batch)
        self.reader.unmap(second)
        with self.assertRaises(ValueError):  # its handle is stale now
            self.reader.read([self.group([0], [0], regions=[second] * self.layers)])
        self.reader.unmap(self.region)

    def test_single_use_buffer_iterator_still_pins_regions(self):
        self.env.hold = True
        group = self.group([1], [2])
        iter_group = ReadGroup(
            buffers=iter(group.buffers),
            src_pages=group.src_pages,
            dst_pages=group.dst_pages,
        )
        batch = self.reader.read([iter_group])
        with self.assertRaises(PeerReadBusy):
            self.reader.unmap(self.region)
        self.env.hold = False
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)
        self.reader.unmap(self.region)

    def test_partial_unmap_failure_retires_region(self):
        with mock.patch.object(
            kv_peer_read,
            "unmap_fabric_import",
            side_effect=RuntimeError("cuMemAddressFree failed"),
        ):
            with self.assertRaises(RuntimeError):
                self.reader.unmap(self.region)
        with self.assertRaises(ValueError):
            self.reader.read([self.group([0], [0])])

    def test_unmap_evicts_cached_buffers_that_read_the_region(self):
        group = self.group([0], [0])
        batch = self.reader.read([group])
        self.reader.wait(batch)
        self.reader.release(batch)
        self.reader.unmap(self.region)
        with self.assertRaises(ValueError):
            self.reader.read([group])

    def test_descriptor_round_trip_and_malformed_input(self):
        self.assertEqual(
            PeerRegionDescriptor.from_bytes(self.desc.to_bytes()), self.desc
        )
        for data in (b"", b"\x01garbage", self.desc.to_bytes()[:-3]):
            with self.assertRaises(ValueError):
                PeerRegionDescriptor.from_bytes(data)
        maps = self.env.log.count("map")
        for bad in (
            PeerRegionDescriptor(version=2, size=PAGE, fabric_handle=b"h" * 64),
            PeerRegionDescriptor(version=1, size=PAGE, fabric_handle=b"h" * 63),
            PeerRegionDescriptor(version=1, size=0, fabric_handle=b"h" * 64),
        ):
            with self.assertRaises(ValueError):
                self.reader.import_region(bad)
        self.assertEqual(self.env.log.count("map"), maps)

    def test_lease_maps_once_even_after_unmap(self):
        with self.assertRaises(ValueError):
            self.reader.import_region(self.desc)
        self.reader.unmap(self.region)
        with self.assertRaises(ValueError):
            self.reader.import_region(self.desc)
        fresh = self.exporter.export(self.src, self.region_bytes, region_id="kv")
        self.reader.import_region(fresh)

    def test_active_lease_not_evicted_by_tombstone_limit(self):
        with mock.patch.object(kv_peer_read, "_MAX_LEASE_TOMBSTONES", 4):
            extra = [
                self.exporter.export(self.src, self.region_bytes, region_id="kv")
                for _ in range(6)
            ]
            mapped = [self.reader.import_region(d) for d in extra]
            # The original lease is still actively mapped and must stay rejected.
            with self.assertRaises(ValueError):
                self.reader.import_region(self.desc)
            for region in mapped:
                self.reader.unmap(region)
            # Even after tombstones churn, the still-active original lease remains rejected.
            with self.assertRaises(ValueError):
                self.reader.import_region(self.desc)

    def test_cached_buffer_set_revalidates_local_pointers(self):
        group = self.group([0], [0])
        batch = self.reader.read([group])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)
        # Simulate freeing the local GPU destination buffer while reusing the tuple.
        del self.env.allocs[self.dst[0]]
        with self.assertRaises(ValueError):
            self.reader.read([group])

    def test_other_fabric_clique_rejected_before_mapping(self):
        self.env.clique = (b"x" * 16, 1)
        other = KvPeerReader(READER_DEV)
        maps = self.env.log.count("map")
        with self.assertRaises(PeerReadError):
            other.import_region(describe(self.src, self.region_bytes))
        self.assertEqual(self.env.log.count("map"), maps)

    def test_forged_region_handle(self):
        forged = PeerRegion(
            self.region.region_id, self.region.size, self.region.address
        )
        with self.assertRaises(ValueError):
            self.reader.read([self.group([0], [0], regions=[forged] * self.layers)])
        with self.assertRaises(ValueError):
            KvPeerReader(READER_DEV).unmap(self.region)

    def test_lease_release_is_exact(self):
        second = self.exporter.export(self.src, self.region_bytes, region_id="kv")
        self.assertEqual(self.exporter.outstanding("kv"), 2)
        self.exporter.release_export(self.desc.lease_id)
        with self.assertRaises(ValueError):
            self.exporter.release_export(self.desc.lease_id)
        self.assertEqual(self.exporter.outstanding("kv"), 1)
        self.exporter.release_export(second.lease_id)
        self.assertEqual(self.exporter.outstanding(), 0)


class TestInFlightRanges(PeerReadTestBase):
    def single(self, dst_base, capacity, page):
        buffer = PeerBuffer(
            src_region=self.region,
            src_offset=0,
            dst_base=dst_base,
            page_bytes=PAGE,
            dst_num_pages=capacity,
        )
        return ReadGroup(
            buffers=(buffer,), src_pages=np.array([0]), dst_pages=np.array([page])
        )

    def test_conflict_only_while_in_flight(self):
        self.env.hold = True
        first = self.reader.read([self.group([0, 1], [0, 1])])
        with self.assertRaises(PeerReadBusy):
            self.reader.read([self.group([2], [1])])
        disjoint = self.reader.read([self.group([2], [2])])
        self.env.hold = False
        for batch in (first, disjoint):
            self.reader.wait(batch)
            self.reader.release(batch)
        again = self.reader.read([self.group([3], [1])])
        self.reader.wait(again)
        self.reader.release(again)

    def test_growing_a_destination_over_an_in_flight_one(self):
        self.env.hold = True
        base = self.dst[0]
        self.reader.read([self.single(base, 1, 0)])
        self.reader.read([self.single(base + 2 * PAGE, 1, 0)])
        with self.assertRaises(PeerReadBusy):
            self.reader.read([self.single(base, 4, 2)])

    def test_self_overlap_is_a_caller_error_behind_an_in_flight_batch(self):
        self.env.hold = True
        base = self.dst[0]
        self.reader.read([self.single(base, 4, 0)])
        with self.assertRaises(ValueError):
            self.reader.read(
                [self.single(base, 4, 1), self.single(base + 2 * PAGE, 2, 0)]
            )

    def test_finished_but_unpolled_batch_does_not_block(self):
        first = self.reader.read([self.group([0], [0])])
        second = self.reader.read([self.group([1], [0])])
        for batch in (first, second):
            self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
            self.reader.release(batch)
        self.assertEqual(self.dst_page(0, 0), self.src_page(0, 1))

    def test_timeout_keeps_batch_and_ranges(self):
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])
        with self.assertRaises(TimeoutError):
            self.reader.wait(batch, timeout=0)
        with self.assertRaises(PeerReadBusy):
            self.reader.release(batch)
        with self.assertRaises(PeerReadBusy):
            self.reader.unmap(self.region)
        with self.assertRaises(PeerReadBusy):
            self.reader.read([self.group([1], [0])])
        for bad in (-1, float("inf"), float("nan"), "1"):
            with self.assertRaises(ValueError):
                self.reader.wait(batch, timeout=bad)


class TestGroupWait(PeerReadTestBase):
    def test_returns_once_that_group_landed(self):
        self.env.hold_from = 1
        batch = self.reader.read(
            [self.group([4], [0], layers=[0]), self.group([5], [1], layers=[1])]
        )
        status = self.reader.wait_group(batch, 0)
        self.assertEqual((status.state, status.groups_done), (ReadState.IN_FLIGHT, 1))
        self.assertNotIn(("event_sync", 0), self.env.log)
        self.assertEqual(self.dst_page(0, 0), self.src_page(0, 4))
        self.assertEqual(self.dst_page(1, 1), b"\xee" * PAGE)
        status = self.reader.wait_group(batch, 1)
        self.assertIn(("event_sync", 1), self.env.log)
        self.assertEqual((status.state, status.groups_done), (ReadState.SUCCESS, 2))
        self.assertEqual(self.dst_page(1, 1), self.src_page(1, 5))
        self.reader.release(batch)

    def test_blocked_waiter_holds_no_lock_and_pins_its_batch(self):
        self.env.hold_from = 0
        self.env.gate = threading.Event()
        batch = self.reader.read([self.group([0], [0])])
        results = []
        waiter = threading.Thread(
            target=lambda: results.append(self.reader.wait_group(batch, 0))
        )
        waiter.start()
        deadline = time.monotonic() + 10
        while ("event_sync", 0) not in self.env.log:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(1e-3)
        other = self.reader.read([self.group([1], [1])])
        self.env.hold_from = None
        # Withhold SUCCESS while waiter is still reconciling event.synchronize()
        # so a one-shot sync error cannot be masked.
        self.assertEqual(self.reader.status(batch).state, ReadState.IN_FLIGHT)
        with self.assertRaises(PeerReadBusy):
            self.reader.release(batch)
        self.env.gate.set()
        waiter.join(10)
        self.assertEqual(results[0].state, ReadState.SUCCESS)
        self.assertEqual(self.reader.status(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)
        self.assertEqual(self.reader.wait(other).state, ReadState.SUCCESS)
        self.reader.release(other)

    def test_a_failed_earlier_group_ends_the_wait(self):
        self.env.event_errors[0] = NOT_STICKY
        batch = self.reader.read([self.group([0], [0]), self.group([1], [1])])
        status = self.reader.wait_group(batch, 1)
        self.assertEqual(
            (status.state, status.groups_done), (ReadState.FAILED_DRAINED, 0)
        )
        self.reader.release(batch)

    def test_timeout_polls_and_keeps_everything(self):
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0]), self.group([1], [1])])
        with self.assertRaises(TimeoutError):
            self.reader.wait_group(batch, 0, timeout=0)
        self.assertNotIn(("event_sync", 0), self.env.log)
        with self.assertRaises(IndexError):
            self.reader.wait_group(batch, 2)
        with self.assertRaises(PeerReadBusy):
            self.reader.release(batch)


class TestPerBatchCost(PeerReadTestBase):
    def test_address_tables_go_up_once_per_buffer_tuple(self):
        group = self.group([0], [0])
        for src, dst in ((0, 0), (1, 1)):
            batch = self.reader.read(
                [ReadGroup(group.buffers, np.array([src]), np.array([dst]))]
            )
            self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
            self.reader.release(batch)
        # First read uploads 2 base tables (own storage) + 2 page arrays; second uploads 2 page arrays only.
        self.assertEqual(self.env.uploads, [2, 2, 2])
        self.assertEqual(self.dst_page(1, 1), self.src_page(1, 1))
        # Cached base tables must not retain transient page-id arrays in their storage.
        bs = self.reader._buffer_sets[id(group.buffers)]
        peer_ptrs, local_ptrs = bs.tables[0]
        self.assertLessEqual(
            peer_ptrs.untyped_storage().nbytes(),
            (peer_ptrs.numel() + local_ptrs.numel()) * 8,
        )

    def test_tables_go_up_again_after_a_failed_enqueue(self):
        group = self.group([0], [0])
        self.env.fail_launch_at = 0
        with self.assertRaises(RuntimeError):
            self.reader.read([group])
        self.env.fail_launch_at = None
        batch = self.reader.read(
            [ReadGroup(group.buffers, np.array([2]), np.array([2]))]
        )
        self.assertEqual(self.env.uploads, [2, 2, 2, 2])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.assertEqual(self.dst_page(1, 2), self.src_page(1, 2))


class TestFailures(PeerReadTestBase):
    def test_event_sync_error_fails_batch_even_when_query_succeeds(self):
        # Case 1: synchronize() raises, query() returns True -> must NOT report SUCCESS.
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])
        self.env.sync_only_errors[0] = NOT_STICKY
        status = self.reader.wait(batch)
        self.assertEqual(status.state, ReadState.FAILED_DRAINED)
        self.assertIn("CUDA sync error", status.error)
        self.reader.release(batch)

        # Case 2: synchronize() raises while earlier event is still held (query() == False)
        # -> must NOT return IN_FLIGHT from wait(timeout=None).
        self.env.sync_only_errors.clear()
        self.env.hold = True
        batch2 = self.reader.read([self.group([0], [0]), self.group([1], [1])])
        last_ev = self.env.events - 1
        self.env.sync_only_errors[last_ev] = STICKY
        status2 = self.reader.wait(batch2)
        self.assertEqual(status2.state, ReadState.FAILED_UNCERTAIN)
        self.assertIn("CUDA sync error", status2.error)

    def test_completed_group_survives_later_drained_failure(self):
        self.env.event_errors[1] = NOT_STICKY
        batch = self.reader.read([self.group([4], [0]), self.group([5], [1])])
        status = self.reader.wait(batch)
        self.assertEqual(status.state, ReadState.FAILED_DRAINED)
        self.assertTrue(self.reader.group_done(batch, 0))
        self.assertFalse(self.reader.group_done(batch, 1))
        self.assertEqual(self.dst_page(0, 0), self.src_page(0, 4))
        self.reader.release(batch)
        self.reader.unmap(self.region)

    def test_sticky_error_fail_stops_every_in_flight_batch(self):
        self.env.hold = True
        other = self.reader.read([self.group([1], [1])])
        self.env.event_errors[1] = STICKY
        failing = self.reader.read([self.group([0], [0])])
        self.assertEqual(self.reader.wait(failing).state, ReadState.FAILED_UNCERTAIN)
        self.assertEqual(self.reader.status(other).state, ReadState.FAILED_UNCERTAIN)
        with self.assertRaises(PeerReadBusy):
            self.reader.release(other)
        with self.assertRaises(PeerReadBusy):
            self.reader.unmap(self.region)
        with self.assertRaises(PeerReadError):
            self.reader.read([self.group([2], [2])])
        with self.assertRaises(PeerReadError):
            self.reader.import_region(describe(self.src, self.region_bytes))

    def test_enqueue_failure_that_drains_leaves_nothing_held(self):
        self.env.fail_launch_at = 1
        with self.assertRaises(RuntimeError):
            self.reader.read([self.group([0], [0]), self.group([1], [1])])
        self.assertTrue(
            any(e[0] == "sync" for e in self.env.log if isinstance(e, tuple))
        )
        self.env.fail_launch_at = None
        batch = self.reader.read([self.group([2], [0]), self.group([3], [1])])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)
        self.reader.unmap(self.region)
        self.reader.close()

    def test_enqueue_failure_without_drain_fail_stops(self):
        self.env.fail_launch_at = 1
        self.env.sticky = True
        with self.assertRaises(RuntimeError):
            self.reader.read([self.group([0], [0]), self.group([1], [1])])
        with self.assertRaises(PeerReadError):
            self.reader.read([self.group([2], [2])])
        with self.assertRaises(PeerReadBusy):
            self.reader.unmap(self.region)

    def test_record_failure_without_drain_fail_stops(self):
        self.env.fail_record = True
        self.env.sticky = True
        with self.assertRaises(RuntimeError):
            self.reader.read([self.group([0], [0])])
        with self.assertRaises(PeerReadError):
            self.reader.read([self.group([1], [1])])
        with self.assertRaises(PeerReadBusy):
            self.reader.unmap(self.region)

    def test_wait_none_preserves_one_shot_sync_error_against_concurrent_status(self):
        """A concurrent status() or release() during synchronize() must not mask a one-shot sync error."""
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])
        event = self.reader._batches[batch.batch_id].events[-1]

        def one_shot_sync():
            self.env.hold = False
            self.assertEqual(self.reader.status(batch).state, ReadState.IN_FLIGHT)
            with self.assertRaises(PeerReadBusy):
                self.reader.release(batch)
            raise RuntimeError("one-shot sync failure")

        event.synchronize = one_shot_sync
        status = self.reader.wait(batch)
        self.assertEqual(status.state, ReadState.FAILED_DRAINED)
        self.assertEqual(status.groups_done, 0)
        self.assertIn("one-shot sync failure", status.error)
        self.reader.release(batch)

    def test_wait_timeout_tolerates_concurrent_release(self):
        """A timed wait() pins the batch against concurrent release() and returns SUCCESS."""
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])

        def complete_and_try_release(_delay):
            self.env.hold = False
            self.assertEqual(self.reader.status(batch).state, ReadState.SUCCESS)
            with self.assertRaises(PeerReadBusy):
                self.reader.release(batch)

        with mock.patch.object(
            kv_peer_read.time, "sleep", side_effect=complete_and_try_release
        ):
            status = self.reader.wait(batch, timeout=1.0)
        self.assertEqual(status.state, ReadState.SUCCESS)
        self.reader.release(batch)

    def test_concurrent_status_cannot_mask_one_shot_sync_error(self):
        """status() while waiter is inside event.synchronize() cannot publish SUCCESS."""
        self.env.hold_from = 0
        self.env.gate = threading.Event()
        batch = self.reader.read([self.group([0], [0]), self.group([1], [1])])
        event = self.reader._batches[batch.batch_id].events[-1]
        orig_sync = event.synchronize
        entered = threading.Event()

        def failing_sync():
            entered.set()
            self.env.gate.wait(10)
            orig_sync()
            raise RuntimeError("one-shot sync fault")

        event.synchronize = failing_sync
        results = []
        waiter = threading.Thread(
            target=lambda: results.append(self.reader.wait(batch))
        )
        waiter.start()
        self.assertTrue(entered.wait(10))
        # Events now report query() == True, yet status() must withhold SUCCESS
        # until the waiter reconciles its one-shot synchronize() failure.
        self.env.hold_from = None
        self.assertEqual(self.reader.status(batch).state, ReadState.IN_FLIGHT)
        self.assertEqual(self.reader.status(batch).groups_done, 0)
        self.env.gate.set()
        waiter.join(10)
        self.assertEqual(results[0].state, ReadState.FAILED_DRAINED)
        self.assertEqual(results[0].groups_done, 0)
        self.assertIn("one-shot sync fault", results[0].error)
        self.reader.release(batch)

    def test_enqueue_failure_pins_base_address_tables_before_kernel_launch(self):
        """Base address tables are pinned on batch before kernel launch for fail-stop safety."""
        self.env.fail_record = True
        self.env.sticky = True
        with self.assertRaises(RuntimeError):
            self.reader.read([self.group([0], [0])])
        self.assertTrue(self.reader.fail_stopped)
        # The fail-stopped batch stays in self._batches with both page-id views
        # and base-address tables pinned so in-flight kernels cannot read freed GPU memory.
        self.assertEqual(len(self.reader._batches), 1)
        stuck = next(iter(self.reader._batches.values()))
        self.assertGreaterEqual(len(stuck.tables), 2)
        self.assertIsNotNone(stuck.tables[1])

    def test_multi_region_groups_share_stream_via_connected_components(self):
        """Groups sharing any region via multi-region BufferSets share a read stream."""
        reader = KvPeerReader(READER_DEV, num_read_streams=4)
        src_a = self.env.alloc(self.region_bytes, OWNER_DEV)
        src_b = self.env.alloc(self.region_bytes, OWNER_DEV)
        reg_a = reader.import_region(
            self.exporter.export(src_a, self.region_bytes, region_id="a")
        )
        reg_b = reader.import_region(
            self.exporter.export(src_b, self.region_bytes, region_id="b")
        )
        dst_a = self.env.alloc(self.region_bytes, READER_DEV)
        dst_b = self.env.alloc(self.region_bytes, READER_DEV)
        buf_a = PeerBuffer(
            src_region=reg_a,
            src_offset=0,
            dst_base=dst_a,
            page_bytes=PAGE,
            dst_num_pages=self.NUM_PAGES,
        )
        buf_b = PeerBuffer(
            src_region=reg_b,
            src_offset=0,
            dst_base=dst_b,
            page_bytes=PAGE,
            dst_num_pages=self.NUM_PAGES,
        )
        g0 = ReadGroup((buf_a, buf_b), [0], [0])
        g1 = ReadGroup((buf_b,), [1], [1])
        batch = reader.read([g0, g1])
        item = reader._batches[batch.batch_id]
        # Both groups touch reg_b, so they must share one read stream.
        self.assertEqual(len(item.last_on_stream), 1)
        self.assertEqual(reader.wait(batch).state, ReadState.SUCCESS)
        reader.release(batch)
        reader.unmap(reg_a)
        reader.unmap(reg_b)
        reader.close()

    def test_lazy_buffer_generator_calling_import_region_does_not_deadlock(self):
        """Materializing caller buffer iterables outside the reader lock allows lazy import_region()."""
        second_src = self.env.alloc(self.region_bytes, OWNER_DEV)

        def lazy_buffers():
            second = self.reader.import_region(describe(second_src, self.region_bytes))
            for layer in range(self.layers):
                yield PeerBuffer(
                    src_region=second,
                    src_offset=layer * self.NUM_PAGES * PAGE,
                    dst_base=self.dst[layer],
                    page_bytes=PAGE,
                    dst_num_pages=self.NUM_PAGES,
                )

        batch = self.reader.read(
            [ReadGroup(buffers=lazy_buffers(), src_pages=[0], dst_pages=[0])]
        )
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)

    def test_numpy_int32_offset_with_high_va_does_not_overflow(self):
        """Narrow NumPy integer offsets are promoted to Python int before adding 64-bit VAs."""
        self.env._next = 1 << 40
        high_src = self.env.alloc(self.region_bytes, OWNER_DEV)
        self.assertGreaterEqual(high_src, 1 << 40)
        high_buf, _ = self.env._locate(high_src + PAGE)
        high_buf[PAGE : 2 * PAGE] = bytes([0x5A]) * PAGE
        high_region = self.reader.import_region(describe(high_src, self.region_bytes))
        buf = PeerBuffer(
            src_region=high_region,
            src_offset=np.int32(PAGE),
            dst_base=self.dst[0],
            page_bytes=np.int32(PAGE),
            dst_num_pages=np.int32(self.NUM_PAGES),
        )
        batch = self.reader.read(
            [ReadGroup(buffers=[buf], src_pages=[0], dst_pages=[1])]
        )
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.assertEqual(self.dst_page(0, 1), bytes([0x5A]) * PAGE)
        self.reader.release(batch)
        self.reader.unmap(high_region)

    def test_wait_none_interrupted_sync_releases_syncing_and_allows_takeover(self):
        """Interrupting synchronize() during wait(None) releases the syncing guard so subsequent callers complete."""
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])
        event = self.reader._batches[batch.batch_id].events[-1]
        original_sync = event.synchronize

        def interrupt_once():
            event.synchronize = original_sync
            raise KeyboardInterrupt("simulated interrupt")

        event.synchronize = interrupt_once
        with self.assertRaises(KeyboardInterrupt):
            self.reader.wait(batch)
        self.env.hold = False
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)

    def test_fail_stop_from_other_batch_wakes_condition_waiter(self):
        """Entering fail-stop on batch Y wakes another waiter blocked on batch X before X's sync finishes."""
        import threading

        self.env.hold = True
        batch_x = self.reader.read([self.group([0], [0])])
        self.env.event_errors[1] = STICKY
        batch_y = self.reader.read([self.group([1], [1])])

        sync_entered = threading.Event()
        release_sync = threading.Event()
        event_x = self.reader._batches[batch_x.batch_id].events[-1]

        def blocking_sync():
            sync_entered.set()
            release_sync.wait(timeout=5.0)
            raise RuntimeError("local sync failure on X")

        event_x.synchronize = blocking_sync
        results = {}

        t_a = threading.Thread(
            target=lambda: results.__setitem__("a", self.reader.wait(batch_x))
        )
        t_a.start()
        self.assertTrue(sync_entered.wait(timeout=5.0))

        b_waiting = threading.Event()
        original_cond_wait = self.reader._cond.wait

        def track_wait(*args, **kwargs):
            b_waiting.set()
            return original_cond_wait(*args, **kwargs)

        self.reader._cond.wait = track_wait
        try:
            t_b = threading.Thread(
                target=lambda: results.__setitem__("b", self.reader.wait(batch_x))
            )
            t_b.start()
            self.assertTrue(b_waiting.wait(timeout=5.0))
            # Acquire lock briefly to guarantee t_b has actually released it inside Condition.wait().
            with self.reader._lock:
                pass

            # Trigger fail-stop via batch Y while waiter A is still blocked in synchronize().
            self.assertEqual(
                self.reader.status(batch_y).state, ReadState.FAILED_UNCERTAIN
            )
            t_b.join(timeout=2.0)
            self.assertFalse(t_b.is_alive())
            self.assertEqual(results["b"].state, ReadState.FAILED_UNCERTAIN)
        finally:
            self.reader._cond.wait = original_cond_wait
            release_sync.set()
        t_a.join(timeout=2.0)
        self.assertFalse(t_a.is_alive())
        self.assertEqual(results["a"].state, ReadState.FAILED_UNCERTAIN)
        self.assertIn("local sync failure on X", results["a"].error)
        with self.assertRaises(PeerReadBusy):
            self.reader.release(batch_x)

    def test_interrupted_drain_during_failure_stays_fail_stopped(self):
        """Interrupting stream drain after an observed error fail-stops irreversibly instead of reporting SUCCESS."""
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])
        event = self.reader._batches[batch.batch_id].events[-1]
        original_query = event.query
        failed_once = [False]

        def fail_once_query():
            if not failed_once[0]:
                failed_once[0] = True
                raise RuntimeError("transient query error")
            return original_query()

        event.query = fail_once_query
        original_stream_sync = self.reader._stream.synchronize

        def interrupt_drain():
            self.reader._stream.synchronize = original_stream_sync
            raise KeyboardInterrupt("drain interrupted")

        self.reader._stream.synchronize = interrupt_drain
        with self.assertRaises(KeyboardInterrupt):
            self.reader.status(batch)

        self.env.hold = False
        self.assertEqual(self.reader.status(batch).state, ReadState.FAILED_UNCERTAIN)
        with self.assertRaises(PeerReadBusy):
            self.reader.release(batch)
        with self.assertRaises(PeerReadError):
            self.reader.read([self.group([1], [1])])

    def test_interrupted_drain_after_enqueue_failure_fail_stops_reader(self):
        """Interrupting stream drain after a partial enqueue failure leaves the reader fail-stopped."""
        self.env.fail_launch_at = 1
        original_stream_sync = self.reader._stream.synchronize

        def interrupt_drain():
            self.reader._stream.synchronize = original_stream_sync
            raise KeyboardInterrupt("enqueue drain interrupted")

        self.reader._stream.synchronize = interrupt_drain
        with self.assertRaises(KeyboardInterrupt):
            self.reader.read([self.group([0], [0]), self.group([1], [1])])
        with self.assertRaises(PeerReadError):
            self.reader.read([self.group([2], [2])])
        with self.assertRaises(PeerReadBusy):
            self.reader.unmap(self.region)

    def test_map_imported_handle_uses_minimum_granularity_and_rolls_back(self):
        from sglang.srt.utils import cuda_vmm_utils

        calls = []

        class _FakeDrv:
            class CUresult:
                CUDA_SUCCESS = 0
                CUDA_ERROR_UNKNOWN = 999

            class CUmemAccess_flags:
                CU_MEM_ACCESS_FLAGS_PROT_READ = 1
                CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

            def cuMemGetAllocationPropertiesFromHandle(self, handle):
                return (0, "prop")

            def cuMemGetAllocationGranularity(self, prop, flag):
                if flag == cuda_vmm_utils._MINIMUM_GRANULARITY:
                    return (0, 2 << 20)
                return (0, 32 << 20)

            def cuMemAddressReserve(self, size, alignment, addr, flags):
                calls.append(("reserve", size, alignment))
                return (0, 0x1000000)

            def cuMemMap(self, va, size, offset, handle, flags):
                calls.append(("map", va, size))
                return (0,)

            def cuMemSetAccess(self, va, size, descs, count):
                calls.append(("set_access", va, size))
                return (
                    self.CUresult.CUDA_ERROR_UNKNOWN
                    if self.fail_at == "set_access"
                    else 0,
                )

            def cuMemUnmap(self, va, size):
                calls.append(("unmap", va, size))
                return (self.fail_unmap,)

            def cuMemAddressFree(self, va, size):
                calls.append(("free_va", va, size))
                return (0,)

            def cuMemRelease(self, handle):
                calls.append(("release", handle))
                return (0,)

        fake_drv = _FakeDrv()
        fake_drv.fail_at = None
        fake_drv.fail_unmap = 0
        with (
            mock.patch.object(
                cuda_vmm_utils, "_get_cuda_driver", return_value=fake_drv
            ),
            mock.patch.object(
                cuda_vmm_utils,
                "make_rw_access_desc",
                side_effect=lambda dev: SimpleNamespace(flags=3),
            ),
        ):
            # 6 MiB is a multiple of MINIMUM (2 MiB) even though < RECOMMENDED (32 MiB).
            va = cuda_vmm_utils._map_imported_handle(
                "h1", 6 << 20, 0, read_only=True, check_granularity=True
            )
            self.assertEqual(va, 0x1000000)
            self.assertIn(("reserve", 6 << 20, 2 << 20), calls)

            # When rollback unmap fails, do not free the still-mapped VA, still release handle.
            calls.clear()
            fake_drv.fail_at = "set_access"
            fake_drv.fail_unmap = fake_drv.CUresult.CUDA_ERROR_UNKNOWN
            with self.assertRaises(RuntimeError) as ctx:
                cuda_vmm_utils._map_imported_handle(
                    "h2", 6 << 20, 0, read_only=True, check_granularity=True
                )
            self.assertIn(("unmap", 0x1000000, 6 << 20), calls)
            self.assertNotIn(("free_va", 0x1000000, 6 << 20), calls)
            self.assertIn(("release", "h2"), calls)
            self.assertTrue(ctx.exception.__notes__)

    def test_failed_unmap_retains_lease_and_destination_exclusion(self):
        """A failed driver unmap keeps the lease active and VA excluded from destinations."""
        lease_key = (self.desc.owner_id, self.desc.lease_id)
        self.assertIn(lease_key, self.reader._active_leases)
        with mock.patch.object(
            kv_peer_read,
            "unmap_fabric_import",
            side_effect=RuntimeError("driver unmap failed"),
        ):
            with self.assertRaises(RuntimeError):
                self.reader.unmap(self.region)
        # Lease stays active (not retired) and torn-down VA remains excluded.
        self.assertIn(lease_key, self.reader._active_leases)
        self.assertNotIn(lease_key, self.reader._retired_leases)
        self.assertIn(self.region, self.reader._retired_regions)
        # Trying to target the retired region VA as a local destination is rejected.
        second_src = self.env.alloc(self.region_bytes, OWNER_DEV)
        second = self.reader.import_region(describe(second_src, self.region_bytes))
        bad_buf = PeerBuffer(
            src_region=second,
            src_offset=0,
            dst_base=self.region.address,
            page_bytes=PAGE,
            dst_num_pages=self.NUM_PAGES,
        )
        with self.assertRaises(ValueError):
            self.reader.read([ReadGroup((bad_buf,), [0], [0])])
        self.reader.unmap(second)


# Page objects as an EGM store lays them out: each slot holds one page of every
# buffer, at that buffer's item offset; GAP bytes after each item belong to nobody.
ITEMS = (256, 128)
GAP = 128
ITEM_OFF = (0, ITEMS[0] + GAP)
OBJECT = sum(ITEMS) + GAP * len(ITEMS)
INSIDE = (ITEM_OFF[0], ITEM_OFF[0] + 128)


class PageObjectTestBase(CustomTestCase):
    SLOTS = 6

    def setUp(self):
        self.env = FakeCudaEnv()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(self.env.patched())
        self.slab_bytes = self.SLOTS * OBJECT
        self.slab = self.env.alloc(self.slab_bytes, OWNER_DEV, fill=0x5A)
        buf, _ = self.env.allocs[self.slab]
        for slot in range(self.SLOTS):
            for item, size in enumerate(ITEMS):
                at = slot * OBJECT + ITEM_OFF[item]
                buf[at : at + size] = bytes([slot, item]) * (size // 2)
        self.local = [
            self.env.alloc(self.SLOTS * size, READER_DEV, fill=0xEE) for size in ITEMS
        ]
        self.exporter = KvPeerExporter(OWNER_DEV)
        self.reader = KvPeerReader(READER_DEV)

    def import_slab(self, writable=False, size=None):
        desc = self.exporter.export(
            self.slab, size or self.slab_bytes, region_id="slab", writable=writable
        )
        return self.reader.import_region(desc, writable=writable)

    def local_page(self, item, page):
        size = ITEMS[item]
        return self.env.read(self.local[item] + page * size, size)

    def fill_local(self):
        for item, size in enumerate(ITEMS):
            buf, _ = self.env.allocs[self.local[item]]
            for page in range(self.SLOTS):
                buf[page * size : (page + 1) * size] = bytes([0xA0 + page, item]) * (
                    size // 2
                )

    def read_group(self, region, src_pages, dst_pages, stride=OBJECT):
        buffers = tuple(
            PeerBuffer(
                src_region=region,
                src_offset=ITEM_OFF[item],
                dst_base=self.local[item],
                page_bytes=size,
                dst_num_pages=self.SLOTS,
                src_stride=stride,
            )
            for item, size in enumerate(ITEMS)
        )
        return ReadGroup(buffers, np.array(src_pages), np.array(dst_pages))

    def write_group(self, region, src_pages, dst_pages, items=(0, 1), offsets=ITEM_OFF):
        buffers = tuple(
            PeerWriteBuffer(
                dst_region=region,
                dst_offset=offsets[item],
                src_base=self.local[item],
                page_bytes=ITEMS[item],
                src_num_pages=self.SLOTS,
                dst_stride=OBJECT,
            )
            for item in items
        )
        return WriteGroup(buffers, np.array(src_pages), np.array(dst_pages))


class TestSourceStride(PageObjectTestBase):
    def test_items_of_page_objects_land_in_their_buffers(self):
        region = self.import_slab()
        batch = self.reader.read([self.read_group(region, [4, 0], [1, 5])])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        for item, size in enumerate(ITEMS):
            for slot, page in ((4, 1), (0, 5)):
                self.assertEqual(
                    self.local_page(item, page), bytes([slot, item]) * (size // 2)
                )
            for page in (0, 2, 3, 4):
                self.assertEqual(self.local_page(item, page), b"\xee" * size)

    def test_each_buffer_bounds_the_source_pages(self):
        short = (self.SLOTS - 1) * OBJECT + ITEM_OFF[1]
        region = self.import_slab(size=short)
        batch = self.reader.read([self.read_group(region, [self.SLOTS - 2], [0])])
        self.reader.wait(batch)
        self.reader.release(batch)
        launches = self.env.launches
        with self.assertRaises(ValueError):
            self.reader.read([self.read_group(region, [self.SLOTS - 1], [1])])
        for stride in (ITEMS[0] // 2, OBJECT + 64):
            with self.assertRaises(ValueError):
                self.reader.read([self.read_group(region, [0], [1], stride=stride)])
        self.assertEqual(self.env.launches, launches)


class TestWritesAndMultiStream(PageObjectTestBase):
    def test_pages_land_in_their_slots_and_spare_everything_else(self):
        self.fill_local()
        expected = bytearray(self.env.allocs[self.slab][0])
        region = self.import_slab(writable=True)
        batch = self.reader.write([self.write_group(region, [2, 5], [3, 0])])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        for item, size in enumerate(ITEMS):
            for page, slot in ((2, 3), (5, 0)):
                at = slot * OBJECT + ITEM_OFF[item]
                expected[at : at + size] = bytes([0xA0 + page, item]) * (size // 2)
        self.assertEqual(bytes(self.env.allocs[self.slab][0]), bytes(expected))
        self.reader.release(batch)
        self.reader.unmap(region)

    def test_writing_needs_a_writable_lease_and_import(self):
        read_only = self.exporter.export(self.slab, self.slab_bytes, region_id="slab")
        with self.assertRaises(ValueError):
            self.reader.import_region(read_only, writable=True)
        region = self.reader.import_region(read_only)
        with self.assertRaises(ValueError):
            self.reader.write([self.write_group(region, [0], [0])])
        self.assertNotIn("warmup-write", self.env.log)
        granted = self.exporter.export(
            self.slab, self.slab_bytes, region_id="slab", writable=True
        )
        self.reader.import_region(granted)
        start = len(self.env.log)
        self.import_slab(writable=True)
        self.assertEqual(self.env.log[start:], ["warmup-write", "map"])
        self.import_slab(writable=True)
        self.assertEqual(self.env.maps, [True, True, False, False])
        self.assertEqual(self.env.log.count("warmup-write"), 1)
        forged = PeerRegion(
            region.region_id, region.size, region.address, writable=True
        )
        with self.assertRaises(ValueError):
            self.reader.write([self.write_group(forged, [0], [0])])

    def test_in_flight_writes_conflict_on_the_allocation_not_the_mapping(self):
        self.fill_local()
        first, second = self.import_slab(writable=True), self.import_slab(writable=True)
        self.env.hold = True
        self.reader.write([self.write_group(first, [0], [3])])
        with self.assertRaises(PeerReadBusy):
            self.reader.write([self.write_group(second, [1], [3])])
        self.reader.write([self.write_group(second, [1], [4])])
        self.reader.write([self.write_group(first, [2], [5], items=(0,))])
        self.reader.write([self.write_group(second, [3], [5], items=(1,))])
        with self.assertRaises(PeerReadBusy):
            self.reader.write([self.write_group(second, [4], [5], items=(0,))])
        with self.assertRaises(PeerReadBusy):
            self.reader.write(
                [self.write_group(first, [4], [5], items=(1,), offsets=INSIDE)]
            )

    def test_overlapping_writes_within_a_batch_are_caller_errors(self):
        region = self.import_slab(writable=True)
        with self.assertRaises(ValueError):
            self.reader.write(
                [self.write_group(region, [0], [2]), self.write_group(region, [1], [2])]
            )
        with self.assertRaises(ValueError):
            self.reader.write([self.write_group(region, [0], [1], offsets=INSIDE)])
        with self.assertRaises(ValueError):
            self.reader.write([self.write_group(region, [0], [self.SLOTS])])
        self.assertEqual(self.env.launches, 0)

    def test_copy_engine_writes_land_the_same_bytes_without_the_kernel(self):
        self.fill_local()
        region = self.import_slab(writable=True)
        batch = self.reader.write([self.write_group(region, [2, 5], [3, 0])])
        self.reader.wait(batch)
        expected = bytes(self.env.allocs[self.slab][0])

        self.setUp()
        self.reader = KvPeerReader(READER_DEV, copy_engine_writes=True)
        self.fill_local()
        region = self.import_slab(writable=True)
        self.reader.read([self.read_group(region, [1], [4])])
        launches = self.env.launches
        batch = self.reader.write([self.write_group(region, [2, 5], [3, 0])])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.assertEqual(bytes(self.env.allocs[self.slab][0]), expected)
        self.assertEqual((self.env.launches - launches, self.env.copies), (1, 1))

    def test_a_failed_copy_engine_enqueue_drains_and_keeps_the_reader(self):
        self.reader = KvPeerReader(READER_DEV, copy_engine_writes=True)
        self.fill_local()
        region = self.import_slab(writable=True)
        self.env.fail_copy = True
        with self.assertRaises(RuntimeError):
            self.reader.write([self.write_group(region, [0], [1])])
        self.env.fail_copy = False
        batch = self.reader.write([self.write_group(region, [0], [1])])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)

    def test_reads_and_writes_run_on_separate_streams(self):
        self.fill_local()
        region = self.import_slab(writable=True)
        self.env.hold = True
        self.reader.write([self.write_group(region, [0], [1])])
        self.reader.read([self.read_group(region, [2], [3])])
        streams = [
            e[2] for e in self.env.log if isinstance(e, tuple) and e[0] == "record"
        ]
        self.assertEqual(len(set(streams)), 2)

    def test_single_region_batches_spread_across_read_streams_by_region(self):
        self.reader = KvPeerReader(READER_DEV, num_read_streams=3)
        regions = [self.import_slab(writable=True) for _ in range(12)]
        self.fill_local()
        w = self.reader.write(
            [
                self.write_group(regions[0], [0], [0]),
                self.write_group(regions[1], [1], [1]),
            ]
        )
        self.assertEqual(self.reader.wait(w).state, ReadState.SUCCESS)
        self.reader.release(w)

        def stream_for_region(region, dst_page):
            self.env.log.clear()
            self.env.hold = True
            batch = self.reader.read([self.read_group(region, [0], [dst_page])])
            recorded = [
                e[2] for e in self.env.log if isinstance(e, tuple) and e[0] == "record"
            ]
            self.env.hold = False
            self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
            self.reader.release(batch)
            self.assertEqual(len(recorded), 1)
            return recorded[0]

        # Same region deterministically uses the same stream; multiple regions spread across >1 stream.
        first_stream = stream_for_region(regions[0], 4)
        self.assertEqual(stream_for_region(regions[0], 5), first_stream)
        observed = {stream_for_region(r, 4) for r in regions}
        self.assertGreater(len(observed), 1)

        # Verify byte integrity on distinct-region concurrent batches.
        self.env.hold = True
        b0 = self.reader.read([self.read_group(regions[0], [0], [4])])
        b1 = self.reader.read([self.read_group(regions[1], [1], [5])])
        self.env.hold = False
        for batch, item, page, tag in ((b0, 0, 4, 0xA0), (b1, 1, 5, 0xA1)):
            self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
            self.reader.release(batch)
            size = ITEMS[item]
            self.assertEqual(
                self.env.read(self.local[item] + page * size, 2), bytes([tag, item])
            )

    def test_multi_stream_reads_spread_distinct_regions_across_streams(self):
        self.reader = KvPeerReader(READER_DEV, num_read_streams=3)
        self.fill_local()
        r0 = self.import_slab(writable=True)
        r1 = self.import_slab(writable=True)
        w = self.reader.write(
            [self.write_group(r0, [0], [0]), self.write_group(r1, [1], [1])]
        )
        self.assertEqual(self.reader.wait(w).state, ReadState.SUCCESS)
        self.reader.release(w)

        self.env.log.clear()
        self.env.hold = True
        b = self.reader.read(
            [self.read_group(r0, [0], [4]), self.read_group(r1, [1], [5])]
        )
        streams = [
            e[2] for e in self.env.log if isinstance(e, tuple) and e[0] == "record"
        ]
        self.assertEqual(len(set(streams)), 2)
        self.env.hold = False
        self.assertEqual(self.reader.wait_group(b, 1).state, ReadState.SUCCESS)
        self.reader.release(b)


# ===== Two processes on two GPUs of one NVLink fabric clique =====

LAYERS = 3
PAGE_BYTES = (1024, 384)  # two buffer classes per layer, like MLA + DSA index
CAPACITY = 64
REGION_BYTES = LAYERS * CAPACITY * sum(PAGE_BYTES)
SENTINEL = 0xEE

# EGM page objects, as a store lays them out in host memory.
EGM_ITEMS = [(layer, 1024) for layer in range(LAYERS)] + [(0, 384), (2, 384)]
EGM_GAP = 128
EGM_ITEM_OFF = [
    i * EGM_GAP + sum(size for _, size in EGM_ITEMS[:i]) for i in range(len(EGM_ITEMS))
]
EGM_OBJECT = EGM_ITEM_OFF[-1] + EGM_ITEMS[-1][1] + EGM_GAP
EGM_SLOTS = 96


def _src_offset(layer: int, cls: int) -> int:
    # Class-major, then layer: [cls0 l0 .. l2][cls1 l0 .. l2], CAPACITY pages each.
    return (cls * LAYERS * PAGE_BYTES[0] + layer * PAGE_BYTES[cls]) * CAPACITY


def _pattern(offsets: torch.Tensor) -> torch.Tensor:
    return ((offsets * 7 + offsets // 4096) % 251).to(torch.uint8)


def _egm_local_page(item: int, page: int, device) -> torch.Tensor:
    size = EGM_ITEMS[item][1]
    offsets = torch.arange(size, device=device) + (item * CAPACITY + page) * 4099 + 17
    return _pattern(offsets)


def _owner(conn) -> None:
    from cuda.bindings import driver as drv

    torch.cuda.set_device(0)
    fabric = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    prop = make_device_allocation_prop(0, handle_types=int(fabric))
    size = align_up(REGION_BYTES, get_allocation_granularity(prop))
    reservation = VmmReservation(size, prop, 0)
    try:
        handle = reservation.map(0, size, retain_handle=True)
        view = tensor_from_pointer(reservation.base, size, device_id=0)
        view.copy_(_pattern(torch.arange(size, device="cuda", dtype=torch.int64)))
        torch.cuda.synchronize()
        conn.send([export_region(handle, size, device=0).to_bytes() for _ in range(2)])
        assert conn.recv() == "unmapped"
    finally:
        reservation.close()
    conn.send("ok")


def _egm_owner(conn) -> None:
    torch.cuda.set_device(0)
    numa = get_device_host_numa_id(0)
    if numa < 0:
        conn.send(None)
        return
    slab = create_host_numa_allocation(EGM_SLOTS * EGM_OBJECT, numa, devices=(0,))
    view = tensor_from_pointer(slab.address, slab.size, device_id=0)
    view.copy_(_pattern(torch.arange(slab.size, device="cuda", dtype=torch.int64)))
    torch.cuda.synchronize()
    exporter = KvPeerExporter(0)
    leases = [
        exporter.export(slab.handle, slab.size, region_id="egm"),
        exporter.export(slab.handle, slab.size, region_id="egm", writable=True),
    ]
    conn.send([numa] + [d.to_bytes() for d in leases])
    writes = conn.recv()
    expected = _pattern(torch.arange(slab.size, device="cuda", dtype=torch.int64))
    for page, slot in writes:
        for item, (_, size) in enumerate(EGM_ITEMS):
            at = slot * EGM_OBJECT + EGM_ITEM_OFF[item]
            expected[at : at + size] = _egm_local_page(item, page, "cuda")
    torch.cuda.synchronize()
    intact = bool(torch.equal(view, expected))
    for desc in leases:
        exporter.release_export(desc.lease_id)
    del view
    release_host_numa_allocation(slab)
    conn.send(intact)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestKvPeerReadCuda(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.device_count() >= 2 and get_gpu_fabric_clique(0) is not None:
            return
        reason = "needs two GPUs in an NVLink fabric clique"
        # The registered CUDA runner has them: a skip there hides a broken setup.
        if is_in_ci():
            raise RuntimeError(reason)
        raise unittest.SkipTest(reason)

    def _destinations(self):
        return [
            [
                torch.full((CAPACITY, pb), SENTINEL, dtype=torch.uint8, device="cuda:1")
                for pb in PAGE_BYTES
            ]
            for _ in range(LAYERS)
        ]

    def _group(self, regions, dst, layers, src_pages, dst_pages):
        buffers = tuple(
            PeerBuffer(
                src_region=regions[layer % len(regions)],
                src_offset=_src_offset(layer, cls),
                dst_base=dst[layer][cls].data_ptr(),
                page_bytes=pb,
                dst_num_pages=CAPACITY,
            )
            for layer in layers
            for cls, pb in enumerate(PAGE_BYTES)
        )
        return ReadGroup(buffers=buffers, src_pages=src_pages, dst_pages=dst_pages)

    def _check(self, dst, src_pages, dst_pages, layers):
        copied = set(dst_pages.tolist())
        for layer in layers:
            for cls, pb in enumerate(PAGE_BYTES):
                for sp, dp in zip(src_pages.tolist(), dst_pages.tolist()):
                    base = _src_offset(layer, cls) + sp * pb
                    want = _pattern(torch.arange(base, base + pb, device="cuda:1"))
                    self.assertTrue(
                        torch.equal(dst[layer][cls][dp], want), (layer, cls, sp, dp)
                    )
                untouched = [p for p in range(CAPACITY) if p not in copied]
                self.assertTrue(bool((dst[layer][cls][untouched] == SENTINEL).all()))

    def _read_and_check(self, reader, regions):
        rng = np.random.default_rng(0)

        dst = self._destinations()
        torch.cuda.synchronize(1)
        src_pages = rng.choice(CAPACITY, 20, replace=False)
        dst_pages = rng.choice(CAPACITY, 20, replace=False)
        groups = [
            self._group(regions, dst, [0, 1], src_pages, dst_pages),
            self._group(regions, dst, [2], src_pages, dst_pages),
        ]
        batch = reader.read(groups)
        status = reader.wait(batch, timeout=30)
        self.assertEqual(status.state, ReadState.SUCCESS)
        self.assertEqual(status.groups_done, 2)
        self.assertTrue(reader.group_done(batch, 0))
        self._check(dst, src_pages, dst_pages, range(LAYERS))
        reader.release(batch)

        dst = self._destinations()
        producer = torch.cuda.Stream(device=1)
        with torch.cuda.stream(producer):
            torch.cuda._sleep(10_000_000)
            for layer in dst:
                for buf in layer:
                    buf.fill_(SENTINEL)
        pages = np.arange(CAPACITY)
        batch = reader.read(
            [self._group(regions[:1], dst, range(LAYERS), pages, pages[::-1].copy())],
            producer_stream=producer,
        )
        self.assertEqual(reader.wait(batch, timeout=30).state, ReadState.SUCCESS)
        self._check(dst, pages, pages[::-1].copy(), range(LAYERS))
        reader.release(batch)

    def test_export_import_read_release(self):
        ctx = mp.get_context("spawn")
        conn, child = ctx.Pipe()
        owner = ctx.Process(target=_owner, args=(child,))
        owner.start()
        child.close()
        try:
            torch.cuda.set_device(0)
            self.assertTrue(conn.poll(300), "the owner sent no descriptors")
            descs = [PeerRegionDescriptor.from_bytes(d) for d in conn.recv()]
            for copy_engine in (False, True):
                with self.subTest(copy_engine=copy_engine):
                    reader = KvPeerReader(1, num_blocks=16, copy_engine=copy_engine)
                    regions = [reader.import_region(desc) for desc in descs]
                    self._read_and_check(reader, regions)
                    for region in regions:
                        reader.unmap(region)
                    reader.close()
            conn.send("unmapped")
            self.assertEqual(conn.recv(), "ok")
        finally:
            owner.join(timeout=60)
            if owner.is_alive():
                owner.kill()
        self.assertEqual(owner.exitcode, 0)

    def _egm_page_objects(self, copy_engine_writes: bool):
        ctx = mp.get_context("spawn")
        conn, child = ctx.Pipe()
        owner = ctx.Process(target=_egm_owner, args=(child,))
        owner.start()
        child.close()
        try:
            self.assertTrue(conn.poll(300), "the EGM owner sent no leases")
            hello = conn.recv()
            if hello is None:
                reason = "GPU 0 reports no host NUMA node"
                if is_in_ci():
                    raise RuntimeError(reason)
                self.skipTest(reason)
            numa, read_lease, write_lease = hello
            reader = KvPeerReader(
                1, num_blocks=16, copy_engine_writes=copy_engine_writes
            )
            ro = reader.import_region(PeerRegionDescriptor.from_bytes(read_lease))
            rw = reader.import_region(
                PeerRegionDescriptor.from_bytes(write_lease), writable=True
            )
            local = [
                torch.full(
                    (CAPACITY, size), SENTINEL, dtype=torch.uint8, device="cuda:1"
                )
                for _, size in EGM_ITEMS
            ]
            torch.cuda.synchronize(1)
            layer_buffers = [
                tuple(
                    PeerBuffer(
                        src_region=ro,
                        src_offset=EGM_ITEM_OFF[item],
                        dst_base=local[item].data_ptr(),
                        page_bytes=size,
                        dst_num_pages=CAPACITY,
                        src_stride=EGM_OBJECT,
                    )
                    for item, (layer, size) in enumerate(EGM_ITEMS)
                    if layer == want
                )
                for want in range(LAYERS)
            ]
            rng = np.random.default_rng(1)
            slots = rng.choice(EGM_SLOTS, 24, replace=False)
            pages = rng.choice(CAPACITY, 24, replace=False)
            batch = reader.read([ReadGroup(b, slots, pages) for b in layer_buffers])
            for layer in range(LAYERS):
                status = reader.wait_group(batch, layer)
                self.assertGreater(status.groups_done, layer)
                for item, (owner_layer, size) in enumerate(EGM_ITEMS):
                    if owner_layer != layer:
                        continue
                    for slot, page in zip(slots.tolist(), pages.tolist()):
                        at = slot * EGM_OBJECT + EGM_ITEM_OFF[item]
                        want = _pattern(torch.arange(at, at + size, device="cuda:1"))
                        self.assertTrue(torch.equal(local[item][page], want))
                    untouched = [p for p in range(CAPACITY) if p not in set(pages)]
                    self.assertTrue(bool((local[item][untouched] == SENTINEL).all()))
            self.assertEqual(reader.wait(batch, timeout=30).state, ReadState.SUCCESS)
            reader.release(batch)

            for item in range(len(EGM_ITEMS)):
                for page in range(CAPACITY):
                    local[item][page].copy_(_egm_local_page(item, page, "cuda:1"))
            src_pages = rng.choice(CAPACITY, 16, replace=False)
            dst_slots = rng.choice(EGM_SLOTS, 16, replace=False)
            writes = WriteGroup(
                tuple(
                    PeerWriteBuffer(
                        dst_region=rw,
                        dst_offset=EGM_ITEM_OFF[item],
                        src_base=local[item].data_ptr(),
                        page_bytes=size,
                        src_num_pages=CAPACITY,
                        dst_stride=EGM_OBJECT,
                    )
                    for item, (_, size) in enumerate(EGM_ITEMS)
                ),
                src_pages,
                dst_slots,
            )
            batch = reader.write([writes], producer_stream=torch.cuda.current_stream(1))
            self.assertEqual(reader.wait(batch, timeout=30).state, ReadState.SUCCESS)
            reader.release(batch)
            for region in (ro, rw):
                reader.unmap(region)
            reader.close()
            conn.send(list(zip(src_pages.tolist(), dst_slots.tolist())))
            self.assertTrue(conn.recv(), f"slab on NUMA {numa} differs from the writes")
        finally:
            owner.join(timeout=60)
            if owner.is_alive():
                owner.kill()
        self.assertEqual(owner.exitcode, 0)

    def test_egm_page_objects_read_by_layer_and_written(self):
        self._egm_page_objects(copy_engine_writes=False)

    def test_egm_page_objects_written_by_the_copy_engines(self):
        self._egm_page_objects(copy_engine_writes=True)


if __name__ == "__main__":
    unittest.main()
