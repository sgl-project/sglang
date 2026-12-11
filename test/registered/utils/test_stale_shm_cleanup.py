import os
import pickle
import unittest
from multiprocessing import get_context, shared_memory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.utils.stale_shm_cleanup import (
    _creator_pid,
    make_shm_name,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _run_broadcast_peer(connection, rank, handle_bytes=None):
    from sglang.srt.distributed.device_communicators.shm_broadcast import MessageQueue

    with connection:
        if rank == 0:
            queue = MessageQueue(
                n_reader=2,
                n_local_reader=2,
                local_reader_ranks=[1, 2],
                max_chunk_bytes=64,
                max_chunks=1,
            )
            connection.send(
                (pickle.dumps(queue.export_handle()), queue.buffer.shared_memory.name)
            )
            queue.enqueue(connection.recv())
            connection.send("published")
            connection.recv()
        else:
            queue = MessageQueue.create_from_handle(pickle.loads(handle_bytes), rank)
            connection.send("attached")
            connection.recv()
            connection.send(queue.dequeue())
        queue.close_shared_memory()
        queue.close_shared_memory()


def _reap_broadcast_peer(process):
    if process.is_alive():
        process.terminate()
    process.join(5)
    process.close()


class TestMakeShmName(unittest.TestCase):
    def test_embeds_pid_and_is_unique(self):
        a, b = make_shm_name("mm"), make_shm_name("mm")
        self.assertNotEqual(a, b)
        self.assertEqual(_creator_pid(a), os.getpid())

    def test_creator_pid_parsing(self):
        self.assertEqual(_creator_pid("sgl_shm_mq_1234_abcd1234"), 1234)
        self.assertEqual(_creator_pid("multi_tokenizer_args_5678"), 5678)
        self.assertIsNone(_creator_pid("psm_deadbeef"))
        self.assertIsNone(_creator_pid("sgl_shm_garbage"))
        self.assertIsNone(_creator_pid("multi_tokenizer_args_notanint"))
        # Non-positive pids would make os.kill probe process groups.
        self.assertIsNone(_creator_pid("sgl_shm_mm_-1_abcd1234"))
        self.assertIsNone(_creator_pid("sgl_shm_mm_0_abcd1234"))


@unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
class TestCleanupStaleShm(unittest.TestCase):
    def _make_segment(self, name: str) -> str:
        shm = shared_memory.SharedMemory(create=True, size=4096, name=name)
        shm.close()
        self.addCleanup(self._unlink_quiet, f"/dev/shm/{name}")
        return name

    @staticmethod
    def _unlink_quiet(path: str):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    def test_shm_ring_buffer_uses_reclaimable_name(self):
        """Bind the production call site: ShmRingBuffer must emit a
        pid-stamped name, or the leak this module fixes silently returns."""
        from sglang.srt.distributed.device_communicators.shm_broadcast import (
            ShmRingBuffer,
        )

        buf = ShmRingBuffer(1, 64, 1)
        try:
            self.assertEqual(_creator_pid(buf.shared_memory.name), os.getpid())
        finally:
            buf.shared_memory.close()
            buf.shared_memory.unlink()

    def test_local_abort_removes_owned_broadcast_shm(self):
        from sglang.srt.distributed import parallel_state
        from sglang.srt.distributed.device_communicators.shm_broadcast import (
            MessageQueue,
            ShmRingBuffer,
        )

        queue = MessageQueue(
            n_reader=1, n_local_reader=1, max_chunk_bytes=64, max_chunks=1
        )
        self.addCleanup(queue.close_shared_memory)
        name = queue.buffer.shared_memory.name
        path = f"/dev/shm/{name}"

        reader = ShmRingBuffer(1, 64, 1, name=name)
        self.addCleanup(reader.close)
        reader.close()
        reader.close()
        self.assertTrue(os.path.exists(path))

        group = SimpleNamespace(mq_broadcaster=queue)
        other_broadcaster = Mock()
        other = SimpleNamespace(mq_broadcaster=other_broadcaster)
        with (
            patch.object(parallel_state, "_TP", group),
            patch.object(
                parallel_state,
                "_groups",
                {"tp:test": lambda: group, "dcp:test": lambda: other},
            ),
            patch.object(
                parallel_state.torch.distributed, "is_initialized", return_value=False
            ),
        ):
            parallel_state.abort_distributed_environment()
            parallel_state.abort_distributed_environment()
        self.assertFalse(os.path.exists(path))
        other_broadcaster.close_shared_memory.assert_not_called()

    def test_broadcast_readers_can_exit_on_either_side_of_writer(self):
        ctx = get_context("spawn")

        def start_peer(rank, handle=None):
            parent, child = ctx.Pipe()
            self.addCleanup(parent.close)
            process = ctx.Process(
                target=_run_broadcast_peer, args=(child, rank, handle)
            )
            process.start()
            child.close()
            self.addCleanup(_reap_broadcast_peer, process)
            return process, parent

        def receive(connection):
            self.assertTrue(connection.poll(30), "timed out waiting for broadcast peer")
            return connection.recv()

        def wait_for_exit(process):
            process.join(10)
            self.assertEqual(process.exitcode, 0)

        writer, writer_pipe = start_peer(0)
        handle, name = receive(writer_pipe)
        path = f"/dev/shm/{name}"
        reader_first, first_pipe = start_peer(1, handle)
        reader_last, last_pipe = start_peer(2, handle)
        self.assertEqual(receive(first_pipe), "attached")
        self.assertEqual(receive(last_pipe), "attached")

        writer_pipe.send("final message")
        self.assertEqual(receive(writer_pipe), "published")
        first_pipe.send("read")
        self.assertEqual(receive(first_pipe), "final message")
        wait_for_exit(reader_first)
        self.assertTrue(os.path.exists(path))

        writer_pipe.send("close")
        wait_for_exit(writer)
        self.assertFalse(os.path.exists(path))

        last_pipe.send("read")
        self.assertEqual(receive(last_pipe), "final message")
        wait_for_exit(reader_last)

    def _make_raw_file(self, name: str) -> str:
        """Orphan families are plain files, not shared_memory segments."""
        path = f"/dev/shm/{name}"
        with open(path, "wb") as f:
            f.write(b"\0" * 4096)
        self.addCleanup(self._unlink_quiet, path)
        return path


if __name__ == "__main__":
    unittest.main()
