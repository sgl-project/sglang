"""Shared HiCache host pool: owner split, sizing, NUMA policy and the attach lifecycle.

The lifecycle test runs real processes on a gloo group: one rank creates the
memfd, the others map it, and the test checks that every rank sees the same
bytes, that each page is written by one owner, and that a failed attach is
reported on every rank instead of hanging.
"""

import multiprocessing as mp
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.pool_host import shared
from sglang.srt.mem_cache.pool_host.common import (
    HostTensorAllocator,
    get_allocator_from_storage,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PAGE = 4
PAGES = 16
ROW = 4096  # bytes per token row; big enough to span several OS pages


class TestOwnerSplit(CustomTestCase):
    def test_each_page_is_written_by_exactly_one_rank(self):
        size = 4
        host = torch.arange(PAGE * PAGES)
        device = host + 1000
        seen = []
        for rank in range(size):
            h, d = shared.split_by_page_owner(
                host, device, page_size=PAGE, rank=rank, size=size
            )
            self.assertTrue(bool((((h // PAGE) % size) == rank).all()))
            self.assertTrue(torch.equal(d, h + 1000))
            seen.append(h)
        merged = torch.cat(seen).sort().values
        self.assertTrue(torch.equal(merged, host))

    def test_single_rank_keeps_everything(self):
        host = torch.arange(PAGE * 3)
        h, d = shared.split_by_page_owner(host, host, page_size=PAGE, rank=0, size=1)
        self.assertTrue(torch.equal(h, host))

    def test_owner_filter_uses_the_group(self):
        group = SimpleNamespace(rank_in_group=1, world_size=2)
        pool = SimpleNamespace(page_size=PAGE)
        host = torch.arange(PAGE * 4)
        with patch.object(shared, "_share_group", return_value=group):
            h, _ = shared.owner_filter(pool, host, host)
        self.assertEqual(
            h.tolist(), list(range(PAGE, 2 * PAGE)) + list(range(3 * PAGE, 4 * PAGE))
        )
        with patch.object(shared, "_share_group", return_value=group):
            empty = torch.empty(0, dtype=torch.int64)
            self.assertEqual(shared.owner_filter(pool, empty, empty)[0].numel(), 0)


class TestSizing(CustomTestCase):
    def test_preflight_books_one_share_per_rank(self):
        allocator = get_allocator_from_storage("shared")
        self.assertTrue(allocator.shared_across_ranks)
        with patch.object(
            shared, "_share_group", return_value=SimpleNamespace(world_size=4)
        ):
            booked = allocator.rank_share_of([1000, 1001, 7])
        self.assertEqual(booked, [250, 251, 2])
        # Summed over the ranks the node is booked for the one copy (rounded up).
        self.assertGreaterEqual(4 * sum(booked), 2008)

    def test_default_allocator_books_everything(self):
        allocator = HostTensorAllocator()
        self.assertFalse(allocator.shared_across_ranks)
        self.assertEqual(allocator.rank_share_of([1000]), [1000])

    def test_shared_allocator_takes_no_hugepages(self):
        self.assertFalse(shared.SharedHostTensorAllocator.supports_hugetlb())


class TestNumaPolicy(CustomTestCase):
    def test_parse_node_list(self):
        self.assertEqual(shared.parse_node_list("0-1,3\n"), [0, 1, 3])
        self.assertEqual(shared.parse_node_list("0"), [0])
        self.assertEqual(shared.parse_node_list(""), [])

    def test_interleaves_over_the_usable_nodes(self):
        self.assertEqual(shared.interleave_nodes([0, 1], [0, 1]), [0, 1])

    def test_restricted_process_only_uses_allowed_nodes(self):
        self.assertEqual(shared.interleave_nodes([0, 1, 2], [0, 2]), [0, 2])
        # A single allowed node leaves placement to the process policy.
        self.assertEqual(shared.interleave_nodes([1], [0, 1]), [])

    def test_memoryless_nodes_are_skipped(self):
        self.assertEqual(shared.interleave_nodes([0, 1, 2, 3], [0, 1]), [0, 1])
        self.assertEqual(shared.interleave_nodes([0, 1], [0]), [])
        self.assertEqual(shared.interleave_nodes([], [0, 1]), [])


def _open_memfds():
    found = 0
    for name in os.listdir("/proc/self/fd"):
        try:
            if "memfd:sglang_host_pool" in os.readlink(f"/proc/self/fd/{name}"):
                found += 1
        except OSError:
            pass
    return found


def _worker(rank, size, store_path, scenario, queue):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=size
    )
    group = SimpleNamespace(
        rank_in_group=rank,
        world_size=size,
        ranks=list(range(size)),
        cpu_group=dist.group.WORLD,
    )
    shared._share_group = lambda: group
    shared._numa_policy = lambda: shared.NUMA_INTERLEAVE
    result = {"rank": rank}
    try:
        allocator = shared.SharedHostTensorAllocator()
        dims = (PAGE * PAGES, ROW)
        if scenario == "mismatch" and rank == 1:
            dims = (PAGE * PAGES * 2, ROW)
        tensor = allocator.allocate(dims, torch.uint8, "cpu")
        result["fds_left"] = _open_memfds()
        # Each rank writes only the pages it owns, as the L2 transfer does.
        tokens = torch.arange(PAGE * PAGES)
        mine, _ = shared.split_by_page_owner(
            tokens, tokens, page_size=PAGE, rank=rank, size=size
        )
        for token in mine.tolist():
            tensor[token].fill_(token % 251 + 1)
        dist.barrier()
        result["all_visible"] = all(
            bool((tensor[t] == t % 251 + 1).all()) for t in range(PAGE * PAGES)
        )
        # A write by one rank is seen by the others through their own mapping.
        dist.barrier()
    except Exception as exc:
        result["error"] = repr(exc)
    queue.put(result)
    dist.destroy_process_group()


@unittest.skipUnless(
    sys.platform.startswith("linux") and os.path.isdir("/proc/self/fd"),
    "needs Linux memfd and /proc",
)
class TestSharedAttachLifecycle(CustomTestCase):
    def _run(self, scenario, size=3):
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        with tempfile.TemporaryDirectory() as tmp:
            store = os.path.join(tmp, "store")
            procs = [
                ctx.Process(target=_worker, args=(r, size, store, scenario, queue))
                for r in range(size)
            ]
            for p in procs:
                p.start()
            results = [queue.get(timeout=120) for _ in procs]
            for p in procs:
                p.join(timeout=60)
                self.assertEqual(p.exitcode, 0)
        return sorted(results, key=lambda r: r["rank"])

    def test_all_ranks_map_one_buffer(self):
        for result in self._run("ok"):
            self.assertNotIn("error", result, result)
            # Every page is visible to every rank, though each wrote only its own.
            self.assertTrue(result["all_visible"], result)
            # The fd is closed once all ranks attached. Before Python 3.13 the mmap
            # object keeps one duplicate, which lives and dies with the mapping.
            self.assertEqual(
                result["fds_left"], 0 if sys.version_info >= (3, 13) else 1, result
            )

    def test_failed_attach_is_reported_on_every_rank(self):
        results = self._run("mismatch")
        for result in results:
            self.assertIn("error", result, result)
            self.assertIn("Shared host pool", result["error"])


if __name__ == "__main__":
    unittest.main()
