import multiprocessing
import os
import sys
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from unittest.mock import patch

from sglang.srt.utils import tokenizer_shm
from sglang.srt.utils.stale_shm_cleanup import make_shm_name
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _allocate_until_killed(pipe, endpoint):
    tokenizer_shm.configure_tokenizer_shm(endpoint)
    kind = tokenizer_shm.tokenizer_shm_kind()
    names = [make_shm_name(kind) for _ in range(3)]
    for name in names[:2]:
        segment = shared_memory.SharedMemory(name=name, create=True, size=4)
        segment.buf[:] = b"data"
        segment.close()
    # A worker can also die between shm_open and registering or sizing the segment.
    fd = shared_memory._posixshmem.shm_open(
        "/" + names[2], os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
    )
    os.close(fd)
    pipe.send(names)
    pipe.recv()


def _read_from_rank(name, pipe):
    handle = shared_memory.SharedMemory(name=name)
    try:
        pipe.send(bytes(handle.buf))
    finally:
        handle.close()
        pipe.close()


def _unlink_if_present(name):
    try:
        shared_memory._posixshmem.shm_unlink("/" + name)
    except FileNotFoundError:
        return
    resource_tracker.register("/" + name, "shared_memory")
    resource_tracker.unregister("/" + name, "shared_memory")


@unittest.skipUnless(sys.platform == "linux", "requires Linux /proc and /dev/shm")
class TestTokenizerWorkerShm(unittest.TestCase):
    def setUp(self):
        self.ctx = multiprocessing.get_context("spawn")
        self.endpoint = "ipc:///tmp/" + uuid.uuid4().hex
        self.reaper = tokenizer_shm.TokenizerShmReaper(self.endpoint)
        resource_tracker.ensure_running()

    def test_worker_kill_reclaims_unadopted_segments_and_preserves_rank_opens(self):
        parent, child = self.ctx.Pipe()
        worker = self.ctx.Process(
            target=_allocate_until_killed, args=(child, self.endpoint)
        )
        worker.start()
        child.close()
        try:
            self.assertTrue(parent.poll(30))
            names = parent.recv()
            for name in names:
                self.addCleanup(_unlink_if_present, name)
            accepted, abandoned, unsized = names
            self.reaper.adopt([accepted])
            self.reaper.sweep()
            self.assertTrue(all((Path("/dev/shm") / name).exists() for name in names))
        finally:
            worker.kill()
            worker.join(15)
            parent.close()

        other = tokenizer_shm.TokenizerShmReaper(self.endpoint + "-other")
        other.sweep()
        self.assertTrue(all((Path("/dev/shm") / name).exists() for name in names))
        self.reaper.sweep()
        for name in (abandoned, unsized):
            self.assertFalse((Path("/dev/shm") / name).exists())
        for _ in range(2):
            reader, writer = self.ctx.Pipe(duplex=False)
            rank = self.ctx.Process(target=_read_from_rank, args=(accepted, writer))
            rank.start()
            writer.close()
            try:
                self.assertTrue(reader.poll(30))
                self.assertEqual(reader.recv(), b"data")
            finally:
                reader.close()
                rank.join(10)
                if rank.is_alive():
                    rank.kill()
                    rank.join(10)
            self.assertEqual(rank.exitcode, 0)
        _unlink_if_present(accepted)
        self.reaper.sweep()
        self.assertFalse(self.reaper._adopted)

    def test_adoption_wins_during_sweep_and_pid_reuse_does_not_hide_orphan(self):
        # The PID is alive, but this name belongs to a previous process lifetime.
        name = self.reaper.prefix + f"0_{os.getpid()}_01234567"
        handle = shared_memory.SharedMemory(name=name, create=True, size=1)
        handle.close()
        self.addCleanup(_unlink_if_present, name)
        checked, resume = threading.Event(), threading.Event()
        read_start = tokenizer_shm._start_time

        def wait_for_adoption(pid):
            checked.set()
            if not resume.wait(5):
                raise TimeoutError("router did not resume the sweep")
            return read_start(pid)

        with (
            patch.object(tokenizer_shm, "_start_time", side_effect=wait_for_adoption),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            pending = pool.submit(self.reaper.sweep)
            try:
                self.assertTrue(checked.wait(5))
                self.reaper.adopt([name])
            finally:
                resume.set()
            pending.result(timeout=5)
        self.assertTrue((Path("/dev/shm") / name).exists())

        unclaimed = self.reaper.prefix + f"0_{os.getpid()}_89abcdef"
        handle = shared_memory.SharedMemory(name=unclaimed, create=True, size=1)
        handle.close()
        self.addCleanup(_unlink_if_present, unclaimed)
        self.reaper.sweep()
        self.assertFalse((Path("/dev/shm") / unclaimed).exists())


if __name__ == "__main__":
    unittest.main()
