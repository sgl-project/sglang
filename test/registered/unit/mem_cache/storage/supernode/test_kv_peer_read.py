"""Peer KV page reads: contract tests against a fake CUDA boundary, and a
two-process GPU test over a CUDA FABRIC export, byte-checked."""

import contextlib
import multiprocessing as mp
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from cuda.bindings import driver as drv

from sglang.srt.mem_cache.storage.supernode import kv_peer_read
from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
    KvPeerReader,
    PeerBuffer,
    PeerReadBusy,
    PeerReadError,
    PeerRegionDescriptor,
    ReadGroup,
    ReadState,
    export_region,
)
from sglang.srt.utils.cuda_vmm_utils import (
    VmmReservation,
    align_up,
    get_allocation_granularity,
    get_gpu_fabric_clique,
    make_device_allocation_prop,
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
    def __init__(self, env):
        self.env = env

    def wait_stream(self, producer):
        self.env.log.append(("wait", producer))

    def synchronize(self):
        self.env.log.append("sync")
        if self.env.sticky:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        self.env.land(len(self.env.pending))


class FakeEvent:
    def __init__(self, env, number, mark):
        self.env, self.number, self.mark = env, number, mark

    def query(self):
        sticky = self.env.event_errors.get(self.number)
        if sticky is not None:
            self.env.sticky |= sticky
            raise RuntimeError(f"CUDA error reported on event {self.number}")
        if self.env.hold and self.number > self.env.synced_up_to:
            return False
        self.env.land(self.mark)
        return True

    def synchronize(self):
        self.env.log.append(("event_sync", self.number))
        self.env.synced_up_to = max(self.env.synced_up_to, self.number)
        sticky = self.env.event_errors.get(self.number)
        if sticky is not None:
            self.env.sticky |= sticky
            raise RuntimeError(f"CUDA error reported on event {self.number}")
        self.env.land(self.mark)


class FakeCudaEnv:
    """Byte-addressed fake patched at kv_peer_read's CUDA boundary."""

    def __init__(self, clique=CLIQUE):
        self.allocs = {}  # base -> (bytearray, device)
        self.clique = clique
        self.pending = []  # queued copies, in stream order
        self.landed = 0
        self.log = []
        self.events = 0
        self.launches = 0
        self.fail_launch_at = None
        self.event_errors = {}  # event number -> whether its error is sticky
        self.sticky = False
        self.hold = False
        self.synced_up_to = -1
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

    def map_import(self, fabric_handle, size, device_id, read_only=True):
        self.log.append("map")
        return int.from_bytes(fabric_handle[:8], "little")  # alias the owner's bytes

    def unmap_import(self, address, size):
        self.log.append("unmap")

    def pointer_device(self, pointer):
        for base, (buf, device) in self.allocs.items():
            if base <= pointer < base + len(buf):
                return device
        return None

    def new_stream(self, device=None):
        return FakeStream(self)

    def upload(self, arrays, device):
        return tuple(torch.from_numpy(array.copy()) for array in arrays)

    def gather(
        self,
        src_ptrs,
        dst_ptrs,
        src_pages,
        dst_pages,
        page_bytes,
        num_blocks,
    ):
        if self.fail_launch_at == self.launches:
            raise RuntimeError("launch failed")
        self.launches += 1
        self.log.append("launch")
        for s, d in zip(src_ptrs.tolist(), dst_ptrs.tolist()):
            for sp, dp in zip(src_pages.tolist(), dst_pages.tolist()):
                self.pending.append(
                    (s + sp * page_bytes, d + dp * page_bytes, page_bytes)
                )

    def copy(self, srcs, dsts, sizes, copy_attrs, stream):
        if self.fail_launch_at == self.launches:
            raise RuntimeError("copy failed")
        self.launches += 1
        self.log.append(("copy", len(sizes)))
        self.pending += zip(srcs.tolist(), dsts.tolist(), sizes.tolist())

    def record_event(self, stream):
        self.events += 1
        return FakeEvent(self, self.events - 1, len(self.pending))

    @contextlib.contextmanager
    def patched(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.multiple(
                    kv_peer_read,
                    _fabric_clique=self.fabric_clique,
                    map_fabric_import=self.map_import,
                    unmap_fabric_import=self.unmap_import,
                    _pointer_device=self.pointer_device,
                    _make_copy_attrs=lambda: object(),
                    _warmup_gather=lambda device, stream, num_blocks: None,
                    _upload_tables=self.upload,
                    gather_pages=self.gather,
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
        self.reader = KvPeerReader(READER_DEV)
        self.region = self.reader.import_region(describe(self.src, self.region_bytes))

    def group(self, src_pages, dst_pages, dst=None, regions=None):
        dst = dst or self.dst
        regions = regions or [self.region] * self.layers
        buffers = [
            PeerBuffer(
                src_region=regions[layer],
                src_offset=layer * self.NUM_PAGES * PAGE,
                dst_base=dst[layer],
                page_bytes=PAGE,
                dst_num_pages=self.NUM_PAGES,
            )
            for layer in range(self.layers)
        ]
        return ReadGroup(
            buffers=buffers,
            src_pages=np.array(src_pages),
            dst_pages=np.array(dst_pages),
        )

    def dst_page(self, layer, page):
        return self.env.read(self.dst[layer] + page * PAGE, PAGE)

    def src_page(self, layer, page):
        return self.env.read(self.src + (layer * self.NUM_PAGES + page) * PAGE, PAGE)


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
        cases = {
            "source page beyond region": [self.group([0], [0]), self.group([n], [1])],
            "destination page beyond buffer": [
                self.group([0], [0]),
                self.group([1], [n]),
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


class TestRegions(PeerReadTestBase):
    def test_one_batch_reads_several_regions_and_pins_them(self):
        second = self.reader.import_region(describe(self.src, self.region_bytes))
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

    def test_timeout_keeps_batch_and_region(self):
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])
        with self.assertRaises(TimeoutError):
            self.reader.wait(batch, timeout=0)
        with self.assertRaises(PeerReadBusy):
            self.reader.release(batch)
        with self.assertRaises(PeerReadBusy):
            self.reader.unmap(self.region)
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.reader.wait(batch, timeout=bad)
        self.env.hold = False
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)


class TestFailures(PeerReadTestBase):
    def test_completed_group_survives_later_drained_failure(self):
        self.env.event_errors[1] = NOT_STICKY
        batch = self.reader.read([self.group([4], [0]), self.group([5], [1])])
        status = self.reader.wait(batch)
        self.assertEqual(status.state, ReadState.FAILED_DRAINED)
        self.assertEqual(status.groups_done, 1)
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
        self.env.fail_launch_at = 1  # group 0 is enqueued, group 1 fails
        with self.assertRaises(RuntimeError):
            self.reader.read([self.group([0], [0]), self.group([1], [1])])
        self.assertIn("sync", self.env.log)
        self.env.fail_launch_at = None
        batch = self.reader.read([self.group([2], [0]), self.group([3], [1])])
        self.assertEqual(self.reader.wait(batch).state, ReadState.SUCCESS)
        self.reader.release(batch)
        self.reader.unmap(self.region)

    def test_enqueue_failure_without_drain_fail_stops(self):
        self.env.fail_launch_at = 1
        self.env.sticky = True
        with self.assertRaises(RuntimeError):
            self.reader.read([self.group([0], [0]), self.group([1], [1])])
        with self.assertRaises(PeerReadError):
            self.reader.read([self.group([2], [2])])
        with self.assertRaises(PeerReadBusy):  # group 0 may still be reading it
            self.reader.unmap(self.region)

    def test_wait_none_preserves_one_shot_sync_error_against_concurrent_status(self):
        """A concurrent status() or release() during synchronize() must not mask a one-shot sync error."""
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])
        event = self.reader._batches[batch].events[-1]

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
        """A timed wait() that started before release() returns the terminal status instead of ValueError."""
        self.env.hold = True
        batch = self.reader.read([self.group([0], [0])])

        def complete_and_release(_delay):
            self.env.hold = False
            self.assertEqual(self.reader.status(batch).state, ReadState.SUCCESS)
            self.reader.release(batch)

        with mock.patch.object(
            kv_peer_read.time, "sleep", side_effect=complete_and_release
        ):
            status = self.reader.wait(batch, timeout=1.0)
        self.assertEqual(status.state, ReadState.SUCCESS)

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
        event = self.reader._batches[batch].events[-1]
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
        event_x = self.reader._batches[batch_x].events[-1]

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
        event = self.reader._batches[batch].events[-1]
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
                return (self.fail_at if self.fail_at == "set_access" else 0,)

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


class TestDescriptors(PeerReadTestBase):
    def test_round_trip_and_malformed_input(self):
        desc = describe(self.src, self.region_bytes)
        self.assertEqual(PeerRegionDescriptor.from_bytes(desc.to_bytes()), desc)
        for data in (b"", b"\x01garbage", desc.to_bytes()[:-3]):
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

    def test_other_fabric_clique_rejected_before_mapping(self):
        self.env.clique = (b"x" * 16, 1)
        other = KvPeerReader(READER_DEV)
        maps = self.env.log.count("map")
        with self.assertRaises(PeerReadError):
            other.import_region(describe(self.src, self.region_bytes))
        self.assertEqual(self.env.log.count("map"), maps)


# ===== Two processes on two GPUs of one NVLink fabric clique =====

LAYERS = 3
PAGE_BYTES = (1024, 384)  # two buffer classes per layer, like MLA + DSA index
CAPACITY = 64
REGION_BYTES = LAYERS * CAPACITY * sum(PAGE_BYTES)
SENTINEL = 0xEE


def _src_offset(layer: int, cls: int) -> int:
    # Class-major, then layer: [cls0 l0 .. l2][cls1 l0 .. l2], CAPACITY pages each.
    return (cls * LAYERS * PAGE_BYTES[0] + layer * PAGE_BYTES[cls]) * CAPACITY


def _pattern(offsets: torch.Tensor) -> torch.Tensor:
    return ((offsets * 7 + offsets // 4096) % 251).to(torch.uint8)


def _owner(conn) -> None:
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

        # Two descriptors of one allocation: the reader maps it twice, as two regions.
        conn.send([export_region(handle, size, device=0).to_bytes() for _ in range(2)])
        assert conn.recv() == "unmapped"  # the reader's ACK: released and unmapped
    finally:
        reservation.close()
    conn.send("ok")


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
        buffers = [
            PeerBuffer(
                src_region=regions[layer % len(regions)],
                src_offset=_src_offset(layer, cls),
                dst_base=dst[layer][cls].data_ptr(),
                page_bytes=pb,
                dst_num_pages=CAPACITY,
            )
            for layer in layers
            for cls, pb in enumerate(PAGE_BYTES)
        ]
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

        # Two groups (layers 0-1, layer 2), random pages, layers alternating between
        # the two regions; the rest keep the sentinel.
        dst = self._destinations()
        # No producer stream: the caller vouches the targets are ready.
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
        self._check(dst, src_pages, dst_pages, range(LAYERS))
        reader.release(batch)

        # Every page, reversed, behind a producer stream that still writes the targets.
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
        child.close()  # so recv() raises EOFError if the owner dies
        try:
            # GPU 0 stays current: the reader must not depend on the caller's device.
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
            conn.send("unmapped")
            self.assertEqual(conn.recv(), "ok")
        finally:
            owner.join(timeout=60)
            if owner.is_alive():
                owner.kill()
        self.assertEqual(owner.exitcode, 0)


if __name__ == "__main__":
    unittest.main()
