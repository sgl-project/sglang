"""Unit tests for srt/utils/weight_page_cache_prefetch.py -- no GPU, no model loading."""

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.utils import weight_page_cache_prefetch as wp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")

_LOCAL_MOUNTS = [("/", "ext4")]
_REAL_GPU_HAS_DEDICATED_MEMORY = wp._gpu_has_dedicated_memory


def _join_starter(before):
    for t in set(threading.enumerate()) - before:
        if t.name == "weight-prefetch-start":
            t.join(5)


def _readers(before):
    return [
        t
        for t in set(threading.enumerate()) - before
        if t.name.startswith("weight-prefetch-") and t.name[-1].isdigit()
    ]


def _server_args(model_path, **overrides):
    args = dict(
        model_path=model_path,
        load_format="auto",
        weight_loader_prefetch_checkpoints=False,
        startup_weight_load_mode="serial",
        weight_cache_mode="off",
        weight_loader_drop_cache_after_load=False,
        encoder_only=False,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


class TestWeightPageCachePrefetch(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        for name in ("a.safetensors", "b.safetensors"):
            with open(os.path.join(self.dir, name), "wb") as f:
                f.write(b"x" * 1024)
        self._write_index({"w1": "a.safetensors", "w2": "b.safetensors"})
        patches = [
            mock.patch.object(wp, "_mount_table", lambda: _LOCAL_MOUNTS),
            mock.patch(
                "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes",
                lambda: 1 << 40,
            ),
            mock.patch.object(wp, "_gpu_has_dedicated_memory", lambda: True),
            mock.patch.dict(
                os.environ, {"SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH": "1"}
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_index(self, weight_map):
        with open(os.path.join(self.dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": weight_map}, f)

    def _start(self, **overrides):
        return wp.maybe_start_weight_page_cache_prefetch(
            _server_args(self.dir, **overrides)
        )

    def test_opt_in_and_modes_that_own_loading_skip(self):
        """Off unless enabled; once enabled, modes that own the reads, evict them,
        or load part of the checkpoint still skip."""
        with mock.patch.dict(os.environ):
            del os.environ["SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH"]
            self.assertFalse(self._start())
        self.assertTrue(self._start())
        self.assertFalse(self._start(weight_loader_prefetch_checkpoints=True))
        self.assertFalse(self._start(startup_weight_load_mode="overlap"))
        self.assertFalse(self._start(weight_cache_mode="client"))
        self.assertFalse(self._start(weight_cache_mode="daemon"))
        self.assertFalse(self._start(weight_loader_drop_cache_after_load=True))
        self.assertFalse(self._start(encoder_only=True))
        self.assertFalse(self._start(load_format="pt"))

    def test_index_entries_outside_the_shards_are_ignored(self):
        """Only regular *.safetensors files in the directory are read."""
        with open(os.path.join(self.dir, "notes.txt"), "wb") as f:
            f.write(b"x")
        self._write_index(
            {"w1": "a.safetensors", "w2": "notes.txt", "w3": "../outside.safetensors"}
        )
        self.assertEqual(
            wp._checkpoint_shards(self.dir), [os.path.join(self.dir, "a.safetensors")]
        )

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs FIFOs")
    def test_fifo_shard_is_not_read(self):
        """A FIFO named like a shard is neither listed nor able to block a read."""
        fifo = os.path.join(self.dir, "b.safetensors")
        os.unlink(fifo)
        os.mkfifo(fifo)
        self.assertNotIn(fifo, wp._checkpoint_shards(self.dir))
        done = threading.Event()
        threading.Thread(
            target=lambda: (wp._read_through(fifo, threading.Event()), done.set()),
            daemon=True,
        ).start()
        self.assertTrue(done.wait(5), "reading a FIFO shard blocked")

    def test_shard_symlinked_onto_shared_storage_skips(self):
        """The check uses where each shard resolves, not the model directory."""
        target_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, target_dir)
        target = os.path.join(target_dir, "b.safetensors")
        os.replace(os.path.join(self.dir, "b.safetensors"), target)
        os.symlink(target, os.path.join(self.dir, "b.safetensors"))
        mounts = [(os.path.realpath(target_dir), "nfs4"), ("/", "ext4")]
        with mock.patch.object(wp, "_mount_table", lambda: mounts):
            self.assertFalse(self._start())

    def test_shard_vanishing_before_sizing_does_not_raise(self):
        real_getsize = os.path.getsize

        def vanished(path):
            if path.endswith("b.safetensors"):
                raise FileNotFoundError(path)
            return real_getsize(path)

        with mock.patch.object(wp.os.path, "getsize", vanished):
            self.assertFalse(self._start())

    def test_cancel_stops_readers_between_blocks(self):
        """A set cancel flag stops a reader before it reads the next block."""
        reads = []
        cancel = threading.Event()

        class _File:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def readinto(self, buffer):
                reads.append(1)
                cancel.set()
                return len(buffer)

        with (
            mock.patch.object(wp.os, "fdopen", _File),
            mock.patch.object(
                wp.os, "fstat", lambda fd: os.stat(self.dir + "/a.safetensors")
            ),
        ):
            start = time.monotonic()
            wp._read_through(os.path.join(self.dir, "a.safetensors"), cancel)
        self.assertEqual(len(reads), 1)
        self.assertLess(time.monotonic() - start, 5)

    def test_only_gpus_with_dedicated_memory_start_readers(self):
        """An integrated NVIDIA GPU, a non-CUDA backend (e.g. a ROCm APU, which
        is_integrated_gpu reports as False) or an unknown GPU read nothing."""
        platforms = (
            mock.Mock(
                return_value=SimpleNamespace(is_cuda=True, is_integrated_gpu=True)
            ),
            mock.Mock(
                return_value=SimpleNamespace(is_cuda=False, is_integrated_gpu=False)
            ),
            mock.Mock(side_effect=RuntimeError("no GPU")),
        )
        for get_platform in platforms:
            with (
                mock.patch.object(
                    wp, "_gpu_has_dedicated_memory", _REAL_GPU_HAS_DEDICATED_MEMORY
                ),
                mock.patch("sglang.srt.runtime_context.get_platform", get_platform),
            ):
                before = set(threading.enumerate())
                self.assertTrue(self._start())
                _join_starter(before)
                self.assertEqual(_readers(before), [])
        discrete = SimpleNamespace(is_cuda=True, is_integrated_gpu=False)
        with mock.patch("sglang.srt.runtime_context.get_platform", lambda: discrete):
            self.assertTrue(_REAL_GPU_HAS_DEDICATED_MEMORY())

    def test_read_buffers_are_capped_and_budgeted(self):
        """Each reader's buffer is at most its shard's size, and live buffers count in the budget."""
        for name in os.listdir(self.dir):
            os.unlink(os.path.join(self.dir, name))
        shard_bytes = 4096
        for i in range(8):
            with open(os.path.join(self.dir, f"{i}.safetensors"), "wb") as f:
                f.write(b"x" * shard_bytes)
        needed = 2 * 8 * shard_bytes
        headroom = "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes"
        for room, started in ((2 * needed, True), (2 * needed - 1, False)):
            with self.subTest(room=room), mock.patch(headroom, lambda: room):
                self.assertEqual(self._start(), started)

        allocated = []
        real_bytearray = bytearray
        this_thread = threading.current_thread()

        # Readers started above may still be running; count only this thread's buffer.
        def spy(size):
            if threading.current_thread() is this_thread:
                allocated.append(size)
            return real_bytearray(size)

        with mock.patch.object(wp, "bytearray", spy, create=True):
            wp._read_through(os.path.join(self.dir, "0.safetensors"), threading.Event())
        self.assertEqual(allocated, [shard_bytes])

    def test_readers_are_daemon_threads(self):
        """Readers must not hold up interpreter exit after a failed start."""
        gate = threading.Event()
        self.addCleanup(gate.set)
        with mock.patch.object(wp, "_read_through", lambda path, cancel: gate.wait(5)):
            before = set(threading.enumerate())
            self.assertTrue(self._start())
            _join_starter(before)
            started = _readers(before)
            self.assertTrue(started)
            self.assertTrue(all(t.daemon for t in started))
            gate.set()


if __name__ == "__main__":
    unittest.main()
