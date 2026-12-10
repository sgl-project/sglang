"""Shared PLE host table: writer/reader claiming, crash takeover, mapping. CPU only."""

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.memory_hook import handle_offload_compatibility
from sglang.srt.layers.ple_host_table import PLE_OFFLOAD_BACKENDS
from sglang.srt.layers.ple_shared_host_table import (
    SharedTableMeta,
    claim_shared_table,
    default_ple_shared_dir,
    map_shared_file,
    ready_path,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

META = SharedTableMeta(shape=(4, 8), dtype="float8_e4m3fn", nbytes=32, tag="t_rows0-4")

_HOLD_LOCK = """
import sys
from sglang.srt.layers.ple_shared_host_table import SharedTableMeta, claim_shared_table
meta = SharedTableMeta(shape=(4, 8), dtype="float8_e4m3fn", nbytes=32, tag="t_rows0-4")
handle = claim_shared_table(path=sys.argv[1], meta=meta, timeout_s=0)
print("writer" if handle.is_writer else "reader", flush=True)
sys.stdin.read()
"""


class TestPleSharedClaim(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.path = os.path.join(self._dir.name, "ple_table.bin")

    def test_first_claim_writes_later_claims_read(self):
        writer = claim_shared_table(path=self.path, meta=META, timeout_s=0)
        self.assertTrue(writer.is_writer)
        with self.assertRaises(TimeoutError):
            claim_shared_table(path=self.path, meta=META, timeout_s=0.2, poll_s=0.05)
        writer.publish_ready()
        writer.publish_ready()
        self.assertTrue(os.path.exists(ready_path(self.path)))
        reader = claim_shared_table(path=self.path, meta=META, timeout_s=0)
        self.assertFalse(reader.is_writer)
        self.assertTrue(reader.published)

    def test_waiter_becomes_reader_once_published(self):
        writer = claim_shared_table(path=self.path, meta=META, timeout_s=0)
        claimed = []
        waiter = threading.Thread(
            target=lambda: claimed.append(
                claim_shared_table(path=self.path, meta=META, timeout_s=10, poll_s=0.05)
            )
        )
        waiter.start()
        time.sleep(0.2)
        self.assertEqual(claimed, [])
        writer.publish_ready()
        waiter.join(timeout=10)
        self.assertEqual(len(claimed), 1)
        self.assertFalse(claimed[0].is_writer)

    def test_released_writer_is_taken_over(self):
        writer = claim_shared_table(path=self.path, meta=META, timeout_s=0)
        writer.release()
        taken_over = claim_shared_table(path=self.path, meta=META, timeout_s=0)
        self.assertTrue(taken_over.is_writer)
        self.assertFalse(os.path.exists(ready_path(self.path)))

    def test_crashed_writer_is_taken_over(self):
        with subprocess.Popen(
            [sys.executable, "-c", _HOLD_LOCK, self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as holder:
            try:
                self.assertEqual(holder.stdout.readline().strip(), "writer")
                with self.assertRaises(TimeoutError):
                    claim_shared_table(
                        path=self.path, meta=META, timeout_s=0.2, poll_s=0.05
                    )
            finally:
                holder.kill()
                holder.wait(timeout=10)
        handle = claim_shared_table(path=self.path, meta=META, timeout_s=5, poll_s=0.05)
        self.assertTrue(handle.is_writer)

    def test_published_table_of_another_shape_is_rejected(self):
        claim_shared_table(path=self.path, meta=META, timeout_s=0).publish_ready()
        other = SharedTableMeta(
            shape=(4, 16), dtype="float8_e4m3fn", nbytes=64, tag="t_rows0-4"
        )
        with self.assertRaisesRegex(RuntimeError, "was published as"):
            claim_shared_table(path=self.path, meta=other, timeout_s=0)


class TestPleSharedMapping(CustomTestCase):
    def test_reader_sees_the_writers_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ple_table.bin")
            _, written, _ = map_shared_file(path=path, nbytes=4096, create=True)
            written[:5] = b"hello"
            _, read, _ = map_shared_file(path=path, nbytes=4096, create=False)
            self.assertEqual(read[:5], b"hello")
            with self.assertRaisesRegex(RuntimeError, "expected 8192"):
                map_shared_file(path=path, nbytes=8192, create=False)

    def test_reader_needs_an_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                map_shared_file(
                    path=os.path.join(d, "missing.bin"), nbytes=4096, create=False
                )

    def test_directory_follows_the_checkpoint_files(self):
        with (
            tempfile.TemporaryDirectory() as model,
            tempfile.TemporaryDirectory() as root,
        ):
            shard = os.path.join(model, "model-00001.safetensors")
            with open(shard, "wb") as f:
                f.write(b"a")
            first = default_ple_shared_dir(model, root=root)
            self.assertTrue(first.startswith(root + os.sep))
            self.assertEqual(first, default_ple_shared_dir(model, root=root))
            with open(shard, "wb") as f:
                f.write(b"ab")
            self.assertNotEqual(first, default_ple_shared_dir(model, root=root))

    def test_hub_directory_follows_the_resolved_commit(self):
        commits = {"main": "a" * 40, "v2": "b" * 40}
        with (
            tempfile.TemporaryDirectory() as cache,
            tempfile.TemporaryDirectory() as root,
        ):
            repo = os.path.join(cache, "models--org--m")
            for ref, commit in commits.items():
                os.makedirs(os.path.join(repo, "refs"), exist_ok=True)
                with open(os.path.join(repo, "refs", ref), "w") as f:
                    f.write(commit)
                snapshot = os.path.join(repo, "snapshots", commit)
                os.makedirs(snapshot)
                with open(os.path.join(snapshot, "config.json"), "w") as f:
                    f.write("{}")

            def key(revision):
                return default_ple_shared_dir(
                    "org/m", root=root, revision=revision, download_dir=cache
                )

            self.assertNotEqual(key("main"), key("v2"))
            self.assertEqual(key("main"), key(None))
            self.assertEqual(key("main"), key(commits["main"]))
            self.assertNotIn(key("uncached"), (key("main"), key("v2")))


class TestPleSharedArgs(CustomTestCase):
    def test_backend_is_registered(self):
        self.assertIn("shared", PLE_OFFLOAD_BACKENDS)

    def test_shared_backend_requires_offload(self):
        args = SimpleNamespace(
            ple_offload_embedding=False,
            ple_offload_backend="shared",
            cpu_offload_gb=0,
            offload_group_size=0,
        )
        with self.assertRaisesRegex(ValueError, "shared requires"):
            handle_offload_compatibility(args)
        args.ple_offload_embedding = None
        handle_offload_compatibility(args)


if __name__ == "__main__":
    unittest.main()
