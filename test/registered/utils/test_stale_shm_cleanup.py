import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sglang.srt.utils import stale_shm_cleanup
from sglang.srt.utils.stale_shm_cleanup import (
    _creator_pid,
    _pid_alive,
    make_shm_name,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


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

    def test_out_of_range_pid_is_not_alive(self):
        # Larger than pid_t on any platform: os.kill raises OverflowError.
        self.assertFalse(_pid_alive(1 << 63))

    def test_out_of_range_creator_pid_does_not_abort_the_sweep(self):
        with tempfile.TemporaryDirectory() as directory:
            shm_dir = Path(directory)
            stale = shm_dir / f"sgl_shm_mm_{1 << 63}_abcd1234"
            live = shm_dir / make_shm_name("mm")
            stale.write_bytes(b"stale")
            live.write_bytes(b"live")
            with (
                mock.patch.object(stale_shm_cleanup, "_SHM_DIR", shm_dir),
                mock.patch.object(stale_shm_cleanup, "_is_in_ci", return_value=True),
            ):
                stale_shm_cleanup.cleanup_stale_shm()
            self.assertFalse(stale.exists())
            self.assertTrue(live.exists())


@unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
class TestCleanupStaleShm(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
