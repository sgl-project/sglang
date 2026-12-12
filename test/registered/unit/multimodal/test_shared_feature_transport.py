"""Cached features sent by linking one shared file instead of copying it per request."""

import asyncio
import contextlib
import errno
import fcntl
import gc
import mmap
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import torch

from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.multimodal.cache import MultimodalPreprocessCache
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport import shared_feature
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


# In a child process: the file a first cache hit's dispatch keeps, without the
# server modules a dispatch needs.
_CHILD_SHARE = (
    "import os, torch\n"
    "from sglang.srt.multimodal.transport import shared_feature\n"
    "def share_feature(tensor):\n"
    "    kept = []\n"
    "    shared_feature.share_on_dispatch(\n"
    "        tensor, key=None, on_shared=lambda _k, _t, shared: kept.append(shared)\n"
    "    )\n"
    "    _, offer = shared_feature.shared_dispatch(tensor)\n"
    "    fd = os.open('/dev/shm', os.O_TMPFILE | os.O_RDWR, 0o600)\n"
    "    os.write(fd, tensor.numpy().tobytes())\n"
    "    shared_feature.keep_dispatched_segment(fd, offer)\n"
    "    return kept[0] if kept else None\n"
)


def share_feature(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Share ``tensor`` as a first cache hit does: its dispatch keeps the segment."""
    kept = []
    shared_feature.share_on_dispatch(
        tensor, key=None, on_shared=lambda _key, _tensor, shared: kept.append(shared)
    )
    # No event loop sends this dispatch, so the segment is kept before it returns.
    _receive(ShmPointerMMData(tensor))
    return kept[0] if kept else None


def _segments(kind: str = "mm") -> set[str]:
    prefix = f"sgl_shm_{kind}_{os.getpid()}_"
    return {name for name in os.listdir("/dev/shm") if name.startswith(prefix)}


def _cache_files_of(pid: int) -> list[str]:
    # sgl_shm_mmcache_<inode>_<pid>_<rand>
    return [
        name
        for name in os.listdir("/dev/shm")
        if name.startswith("sgl_shm_mmcache_") and name.split("_")[-2] == str(pid)
    ]


def _with_pid(name: str, pid: int) -> str:
    parts = name.split("_")
    parts[-2] = str(pid)
    return "_".join(parts)


def _shm_room() -> int:
    """Bytes this process may still share: its own limit and what the mount has free."""
    shm = os.statvfs("/dev/shm")
    return min(
        shared_feature._share_limit() - shared_feature._shared_bytes,
        shm.f_bavail * shm.f_frsize,
    )


def _share_and_wait() -> subprocess.Popen:
    """A process that shares one feature, prints its tracker's pid and runs until
    its stdin closes."""
    code = _CHILD_SHARE + (
        "import sys\n"
        "from multiprocessing import resource_tracker\n"
        "kept = share_feature(torch.zeros(1024))\n"
        "print(resource_tracker._resource_tracker._pid, flush=True)\n"
        "sys.stdin.read()\n"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


def _remove(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def _wait_for_exit(pid: int) -> None:
    """Wait for a process this one did not start, such as a child's resource tracker."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/stat") as stat:
                if stat.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return
        except FileNotFoundError:
            return
        time.sleep(0.1)
    raise TimeoutError(f"process {pid} is still running")


def _open_files() -> int:
    return len(os.listdir("/proc/self/fd"))


def _kept_path(shared: torch.Tensor) -> str:
    return os.path.join("/dev/shm", shared_feature._shared_files[id(shared)][1])


def _mapped(inode: int) -> bool:
    # Maps show the name the file was opened under, the dispatched segment's.
    with open("/proc/self/maps") as maps:
        fields = (line.split(maxsplit=5) for line in maps)
        return any(
            len(f) == 6 and int(f[4]) == inode and f[5].startswith("/dev/shm/")
            for f in fields
        )


def _unlinks_off_this_thread_wait_for(released: threading.Event):
    unlink = os.unlink

    def unlink_once_released(*args, **kwargs):
        if threading.current_thread() is not threading.main_thread():
            released.wait(10)
        return unlink(*args, **kwargs)

    return patch.object(shared_feature.os, "unlink", side_effect=unlink_once_released)


def _wait_until_released(shared_bytes: int) -> bool:
    """Wait for the remover to give back the room of the files it removed."""
    deadline = time.monotonic() + 10
    while shared_feature._shared_bytes != shared_bytes and time.monotonic() < deadline:
        time.sleep(0.01)
    return shared_feature._shared_bytes == shared_bytes


def _after_the_cool_down():
    return patch.object(
        shared_feature.time,
        "monotonic",
        return_value=time.monotonic() + shared_feature._PROBE_RETRY_S,
    )


def _receive(pointer: ShmPointerMMData) -> torch.Tensor:
    """What a scheduler rank does with a dispatched pointer."""
    return pickle.loads(pickle.dumps(pointer)).materialize()


def _hit_burst(features: list[torch.Tensor]) -> int:
    """Dispatch a cache hit of each feature without yielding, as one request's
    images are, and return the descriptors held until the event loop runs."""

    async def dispatch():
        for feature in features:
            shared_feature.share_on_dispatch(
                feature, key=None, on_shared=lambda _key, _feature, _shared: None
            )
        opened = _open_files()
        pointers = [ShmPointerMMData(feature) for feature in features]
        held = _open_files() - opened
        await asyncio.sleep(0)
        for pointer in pointers:
            _receive(pointer)
        return held

    return asyncio.run(dispatch())


@dataclass(frozen=True)
class _Artifact:
    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: Optional[torch.Tensor]

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self):
        return self

    def cache_size_items(self):
        return (self.feature,)


class _Processor(MediaArtifactCacheMixin):
    artifact_modality = Modality.IMAGE

    def __init__(self):
        self.processor_fingerprint = "processor"
        self.trust_mm_content_hashes = False
        self.mm_preprocess_cache = MultimodalPreprocessCache(1 << 20)
        self.mm_processor_executor = None
        self.io_executor = ThreadPoolExecutor(max_workers=2)
        self._feature_transport = SimpleNamespace(shares_cached_features=True)

    def decode_media_snapshot(self, snapshot, modality):
        return snapshot.data

    def prepare_artifact_batch(self, entries: list[MediaArtifactInput]):
        return [
            _Artifact(
                entry.content_digest,
                entry.artifact_key,
                0,
                torch.full((256,), entry.media[0], dtype=torch.float32),
            )
            for entry in entries
        ]


@unittest.skipUnless(shared_feature._linking_works(), "needs linkable /dev/shm files")
class TestSharedFeatureTransport(CustomTestCase):
    def test_in_flight_dispatch_survives_the_cache_dropping_its_feature(self):
        """A dispatched name must keep the bytes until its receiver unlinks it."""
        before = _segments()
        source = torch.arange(1024, dtype=torch.float32)
        shared = share_feature(source)
        pointer = ShmPointerMMData(shared)
        del shared
        gc.collect()

        self.assertTrue(torch.equal(_receive(pointer), source))
        self.assertEqual(_segments(), before)

    def test_a_feature_stays_linkable_after_its_dispatches_are_received(self):
        """Every dispatch of a cached feature must link the one shared file.

        Once receivers had unlinked every dispatched name, the file could no
        longer be linked, so each later cache hit copied the feature again.
        """
        source = torch.arange(1024, dtype=torch.float32)
        shared = share_feature(source)
        inodes = []
        for _ in range(2):
            pointer = ShmPointerMMData(shared)
            inodes.append(os.stat(f"/dev/shm/{pointer.shm_name}").st_ino)
            self.assertTrue(torch.equal(_receive(pointer), source))
        self.assertEqual(inodes[0], inodes[1])

    def test_a_killed_process_leaves_no_shared_files(self):
        """Files of features shared by a process killed with SIGKILL must go away."""
        code = _CHILD_SHARE + (
            "import time\n"
            "kept = share_feature(torch.zeros(1024))\n"
            "print(flush=True)\n"
            "time.sleep(60)\n"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
        )
        child.stdout.readline()
        named = lambda: _cache_files_of(child.pid)
        self.assertEqual(len(named()), 1)

        child.kill()
        child.wait()
        deadline = time.monotonic() + 30
        while named() and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(named(), [])

    def test_a_sharing_process_removes_files_of_a_crashed_tree_but_keeps_live_ones(
        self,
    ):
        """A crash kills the server's processes and its resource tracker together,
        which leaves the cache's files in /dev/shm; the next process that shares
        a feature must remove them so they do not fill the mount.

        The pid in a file's name does not tell whether its owner is alive: a
        container restarted in the same pod keeps /dev/shm and numbers its
        processes from 1 again, and a container sharing /dev/shm has pids this
        one cannot see.
        """
        live = _share_and_wait()
        # Runs until the assertions are done and this closes its stdin.
        self.addCleanup(live.wait, 60)
        self.addCleanup(live.stdin.close)
        live.stdout.readline()
        crashed = _share_and_wait()
        # A producer that failed to start its tracker still waits on its stdin.
        self.addCleanup(crashed.wait, 60)
        self.addCleanup(crashed.stdin.close)
        os.kill(int(crashed.stdout.readline()), signal.SIGKILL)
        crashed.kill()
        crashed.wait()
        [crashed_file] = _cache_files_of(crashed.pid)
        [live_file] = _cache_files_of(live.pid)
        # The crashed file now carries a pid alive here, and a second name of
        # the live file carries a dead one.
        dead_looking_live = _with_pid(live_file, crashed.pid)
        os.link(f"/dev/shm/{live_file}", f"/dev/shm/{dead_looking_live}")
        self.addCleanup(os.unlink, f"/dev/shm/{dead_looking_live}")
        alive_looking_crashed = _with_pid(crashed_file, os.getpid())
        os.rename(f"/dev/shm/{crashed_file}", f"/dev/shm/{alive_looking_crashed}")

        subprocess.run(
            [
                sys.executable,
                "-c",
                "from sglang.srt.multimodal.transport import shared_feature\n"
                "shared_feature.prepare_feature_sharing(processes=1)\n",
            ],
            check=True,
            timeout=120,
        )
        remaining = set(os.listdir("/dev/shm"))
        self.assertNotIn(alive_looking_crashed, remaining)
        self.assertIn(live_file, remaining)
        self.assertIn(dead_looking_live, remaining)

    def test_a_name_in_use_is_skipped_without_untracking_its_file(self):
        """Random cache names can repeat. A share that draws a name in use must
        take another without dropping the tracker entry of the file holding it;
        otherwise freeing that file fails, and a kill leaves it behind."""
        code = _CHILD_SHARE + (
            "import fcntl, gc, time, uuid\n"
            "tag = uuid.uuid4().hex[:7]\n"
            "a, b, c = (f'sgl_shm_mmcache_0_{os.getpid()}_{tag}{x}' for x in 'abc')\n"
            "# A file under this pid that the cache did not create, held by its owner.\n"
            "held = os.open(f'/dev/shm/{b}', os.O_CREAT | os.O_RDWR, 0o600)\n"
            "fcntl.flock(held, fcntl.LOCK_SH)\n"
            "names, draw = iter([a, a, b, c]), shared_feature.make_shm_name\n"
            "shared_feature.make_shm_name = (\n"
            "    lambda kind: next(names) if kind.startswith('mmcache_') else draw(kind)\n"
            ")\n"
            "first = share_feature(torch.zeros(16))\n"
            "second = share_feature(torch.ones(16))\n"
            "assert first is not None and second is not None\n"
            "assert shared_feature._shared_files[id(second)][1] == c\n"
            "del first\n"
            "gc.collect()\n"
            "print(b, c, flush=True)\n"
            "time.sleep(60)\n"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        names = child.stdout.readline().split()
        child.kill()
        _, stderr = child.communicate(timeout=60)
        self.assertEqual(len(names), 2, stderr[-2000:])
        other, second = names
        self.addCleanup(os.unlink, f"/dev/shm/{other}")
        deadline = time.monotonic() + 30
        while os.path.exists(f"/dev/shm/{second}") and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(os.path.exists(f"/dev/shm/{second}"))
        self.assertTrue(os.path.exists(f"/dev/shm/{other}"))
        self.assertNotIn("KeyError", stderr)

    def test_a_kill_after_drawing_a_name_in_use_leaves_that_file(self):
        """Another container's tokenizer can have this pid and hold a file under
        the name a share draws. A kill during that share must not let this
        process's resource tracker remove the other file."""
        taken = f"sgl_shm_mmcache_0_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        path = f"/dev/shm/{taken}"
        held = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        self.addCleanup(_remove, path)
        self.addCleanup(os.close, held)
        fcntl.flock(held, fcntl.LOCK_SH)
        code = (
            "import os, sys\n"
            "from multiprocessing import resource_tracker\n"
            "from sglang.srt.multimodal.transport import shared_feature\n"
            "resource_tracker.ensure_running()\n"
            "print(resource_tracker._resource_tracker._pid, flush=True)\n"
            "shared_feature.make_shm_name = lambda kind: sys.argv[1]\n"
            "link = shared_feature._link\n"
            "def link_or_die(fd, name):\n"
            "    try:\n"
            "        link(fd, name)\n"
            "    except FileExistsError:\n"
            "        os._exit(9)\n"
            "shared_feature._link = link_or_die\n"
            "# An empty file, so a full /dev/shm cannot end the share before the link.\n"
            "fd = os.open('/dev/shm', os.O_TMPFILE | os.O_RDWR, 0o600)\n"
            "shared_feature._name_file(fd)\n"
        )
        child = subprocess.run(
            [sys.executable, "-c", code, taken],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(child.returncode, 9, child.stderr[-2000:])
        _wait_for_exit(int(child.stdout))
        self.assertTrue(os.path.exists(path))

    def test_a_sweep_keeps_a_file_that_takes_the_name_it_removes(self):
        """A tokenizer can die while its resource tracker lives on. If the tracker
        removes a leftover cache name just before a sweep does, and a tokenizer
        with the same pid in another container draws that name for its file, the
        sweep must not remove that file."""
        draw = uuid.uuid4().hex[:8]
        unlink = os.unlink
        taken = []

        def tracker_removes_and_another_names(name, *, dir_fd):
            if name == leftover and not taken:
                unlink(name, dir_fd=dir_fd)
                owner = os.open("/dev/shm", os.O_TMPFILE | os.O_RDWR, 0o600)
                self.addCleanup(os.close, owner)
                fcntl.flock(owner, fcntl.LOCK_SH)
                taken.append(shared_feature._name_file(owner))
                self.addCleanup(_remove, f"/dev/shm/{taken[0]}")
            unlink(name, dir_fd=dir_fd)

        with (
            # Outside the cache prefix: another process's first share would sweep
            # the unheld leftover before this test reaches it.
            patch.object(
                shared_feature,
                "make_shm_name",
                lambda kind: f"sgl_shm_test_{kind}_{os.getpid()}_{draw}",
            ),
            patch.object(shared_feature.resource_tracker, "register"),
        ):
            fd = os.open("/dev/shm", os.O_TMPFILE | os.O_RDWR, 0o600)
            leftover = shared_feature._name_file(fd)
            os.close(fd)
            self.addCleanup(_remove, f"/dev/shm/{leftover}")
            # A dead process's name, which the new owner never drew.
            shared_feature._release_cache_name(leftover)
            with patch.object(
                shared_feature.os, "unlink", tracker_removes_and_another_names
            ):
                shared_feature._remove_if_unheld(leftover)
        shared_feature._release_cache_name(taken[0])
        self.assertTrue(os.path.exists(f"/dev/shm/{taken[0]}"))

    def test_a_failed_tracker_registration_leaves_no_name_behind(self):
        """When the resource tracker cannot start, the feature stays in process
        memory, and its cache name is neither kept in /dev/shm nor held back."""
        feature = torch.ones(16)
        if shared_feature._whole_pages(feature.nbytes) > _shm_room():
            self.skipTest("/dev/shm has no room for the feature")
        names = set(shared_feature._cache_names)
        files = _cache_files_of(os.getpid())
        register = shared_feature.resource_tracker.register
        refused = []

        def refuse_cache_names(name, rtype):
            if name.startswith("/sgl_shm_mmcache_"):
                refused.append(name)
                raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
            register(name, rtype)

        with patch.object(
            shared_feature.resource_tracker, "register", refuse_cache_names
        ):
            self.assertIsNone(share_feature(feature))
        self.assertEqual(len(refused), 1)
        self.assertEqual(shared_feature._cache_names, names)
        self.assertEqual(_cache_files_of(os.getpid()), files)

    def test_exiting_after_shutdown_killed_the_tracker_stays_quiet(self):
        """Server shutdown kills the resource tracker before the cache frees its
        features; freeing them must still remove the files without starting a
        new tracker that prints an error for every feature."""
        code = _CHILD_SHARE + (
            "from sglang.srt.utils.process import kill_process_tree\n"
            "kept = [share_feature(torch.zeros(1024)) for _ in range(3)]\n"
            "named = [n for n in os.listdir('/dev/shm')\n"
            "         if n.startswith('sgl_shm_mmcache_')\n"
            "         and n.split('_')[-2] == str(os.getpid())]\n"
            "assert all(k is not None for k in kept) and len(named) == 3, named\n"
            "kill_process_tree(os.getpid(), include_parent=False)\n"
            "print(os.getpid(), flush=True)\n"
        )
        child = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(_cache_files_of(int(child.stdout)), [])
        self.assertNotIn("Traceback", child.stderr)
        self.assertNotIn("relaunching", child.stderr)

    def test_dropped_and_reshared_features_never_cross(self):
        """Evicting a feature and sharing another before a receiver opens the first
        dispatch must not hand that receiver the second feature's bytes.

        The second share can reuse the first one's descriptor number and object id,
        the way a recycled pool slot let a reader see another request's image.
        """
        first = share_feature(torch.zeros(4096))
        first_pointer = ShmPointerMMData(first)
        del first
        gc.collect()
        second = share_feature(torch.ones(4096))
        second_pointer = ShmPointerMMData(second)

        self.assertTrue(torch.equal(_receive(first_pointer), torch.zeros(4096)))
        self.assertTrue(torch.equal(_receive(second_pointer), torch.ones(4096)))

    def test_dispatches_share_one_file_but_receivers_get_private_copies(self):
        """A receiver writing its tensor must not change what other dispatches read."""
        source = torch.arange(1024, dtype=torch.float32)
        shared = share_feature(source)
        first, second = ShmPointerMMData(shared), ShmPointerMMData(shared)
        # Both dispatches name the one shared file; neither copied it.
        self.assertEqual(
            os.stat(f"/dev/shm/{first.shm_name}").st_ino,
            os.stat(f"/dev/shm/{second.shm_name}").st_ino,
        )

        _receive(first).zero_()

        self.assertTrue(torch.equal(_receive(second), source))
        self.assertTrue(torch.equal(_receive(ShmPointerMMData(shared)), source))
        self.assertTrue(torch.equal(shared, source))

    def test_writing_a_shared_feature_faults(self):
        """An in-place write by the tokenizer must not change what dispatches read."""
        code = _CHILD_SHARE + "share_feature(torch.zeros(16)).add_(1)\n"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True)
        self.assertEqual(result.returncode, -signal.SIGSEGV, result.stderr[-2000:])

    def test_a_failed_keep_returns_its_reservation(self):
        """A segment that cannot be kept, such as on a mount out of inodes, leaves
        the feature in process memory and gives its bytes back to later features."""
        before = shared_feature._shared_bytes
        with patch.object(
            shared_feature,
            "_link",
            side_effect=OSError(errno.ENOSPC, "No space left on device"),
        ):
            self.assertIsNone(share_feature(torch.ones(16)))
        self.assertEqual(shared_feature._shared_bytes, before)

    def test_a_miss_sends_as_before_and_the_first_hit_keeps_its_segment(self):
        """A miss must cost what it did without sharing, so it writes no file. The
        first hit's dispatch writes its segment as before; the file is kept once
        the request is sent, and later hits link it instead of copying."""
        processor = _Processor()
        image = b"\x07image"
        files = set(_cache_files_of(os.getpid()))

        async def send(feature):
            pointer = ShmPointerMMData(feature)
            inode = os.stat(f"/dev/shm/{pointer.shm_name}").st_ino
            # The tokenizer sends the request before the loop runs anything else.
            sent = pickle.dumps(pointer)
            await asyncio.sleep(0)
            self.assertTrue(torch.equal(pickle.loads(sent).materialize(), feature))
            return inode

        async def requests():
            missed = (await processor.prepare_media_artifacts([image]))[0]
            await send(missed.feature)
            self.assertEqual(set(_cache_files_of(os.getpid())), files)

            first_hit = (await processor.prepare_media_artifacts([image]))[0]
            self.assertIs(first_hit.feature, missed.feature)
            kept_inode = await send(first_hit.feature)

            later_hit = (await processor.prepare_media_artifacts([image]))[0]
            linked_inode = await send(later_hit.feature)
            return missed, later_hit, kept_inode, linked_inode

        try:
            missed, later_hit, kept_inode, linked_inode = asyncio.run(requests())
        finally:
            processor.io_executor.shutdown()
        self.assertTrue(torch.equal(later_hit.feature, missed.feature))
        cache_name = shared_feature._shared_files[id(later_hit.feature)][1]
        self.assertEqual(os.stat(f"/dev/shm/{cache_name}").st_ino, kept_inode)
        self.assertEqual(linked_inode, kept_inode)

    def test_a_segment_unlinked_before_it_is_kept_is_tried_again(self):
        """A receiver can unlink the first hit's segment before the tokenizer keeps
        it; that file cannot be named again, so a later hit keeps its own."""
        processor = _Processor()
        image = b"\x09image"
        before = shared_feature._shared_bytes

        async def requests():
            await processor.prepare_media_artifacts([image])
            first_hit = (await processor.prepare_media_artifacts([image]))[0]
            # Received and unlinked before the loop keeps the segment.
            _receive(ShmPointerMMData(first_hit.feature))
            await asyncio.sleep(0)
            self.assertEqual(shared_feature._shared_bytes, before)

            second_hit = (await processor.prepare_media_artifacts([image]))[0]
            self.assertIs(second_hit.feature, first_hit.feature)
            pointer = ShmPointerMMData(second_hit.feature)
            await asyncio.sleep(0)
            _receive(pointer)
            return (await processor.prepare_media_artifacts([image]))[0]

        try:
            later_hit = asyncio.run(requests())
        finally:
            processor.io_executor.shutdown()
        self.assertIn(id(later_hit.feature), shared_feature._shared_files)

    def test_small_features_are_charged_whole_pages(self):
        """tmpfs gives each file whole pages, so the byte limit must count pages."""
        gc.collect()
        before = shared_feature._shared_bytes
        with patch.object(
            shared_feature, "_share_limit", return_value=before + mmap.PAGESIZE
        ):
            first = share_feature(torch.zeros(1))
            self.assertIsNotNone(first)
            self.assertIsNone(share_feature(torch.zeros(1)))
        del first
        gc.collect()
        self.assertEqual(shared_feature._shared_bytes, before)

    def test_shared_features_leave_file_descriptors_free(self):
        """Each shared feature holds one descriptor, and sharing stops at its
        share of the descriptor limit rather than starving request handling."""
        # The first share in a process also starts the resource tracker and opens
        # /dev/shm, which hold descriptors of their own.
        share_feature(torch.zeros(16))
        gc.collect()
        opened = _open_files()
        first = share_feature(torch.zeros(16))
        self.assertEqual(_open_files(), opened + 1)
        with patch.object(
            shared_feature, "_file_limit", return_value=shared_feature._shared_count
        ):
            self.assertIsNone(share_feature(torch.zeros(16)))
            del first
            gc.collect()
            self.assertIsNotNone(share_feature(torch.zeros(16)))

    def test_first_hits_waiting_to_be_kept_count_against_the_file_limit(self):
        """Each first hit's segment stays open until the event loop keeps it. A
        burst of first hits must not hold more descriptors than the file limit
        allows, or later segments fail with EMFILE."""
        share_feature(torch.zeros(16))
        gc.collect()
        limit = shared_feature._shared_count + 2
        features = [torch.full((16,), float(i)) for i in range(3)]
        with patch.object(shared_feature, "_file_limit", return_value=limit):
            self.assertEqual(_hit_burst(features), 2)

    def test_a_feature_that_can_never_be_kept_is_sent_as_a_miss(self):
        """A hit of a feature larger than this process's whole share of /dev/shm,
        or of any feature once linking failed for good, must not hold its segment
        open for a keep that is bound to fail."""
        share_feature(torch.zeros(16))
        feature = torch.zeros(2 * mmap.PAGESIZE // 4)
        cases = {
            "larger than the share": (
                "_share_limit",
                lambda: mmap.PAGESIZE,
            ),
            "linking failed for good": ("_linking", False),
        }
        for name, (attribute, value) in cases.items():
            with self.subTest(name), patch.object(shared_feature, attribute, value):
                self.assertEqual(_hit_burst([feature]), 0)

    def test_a_feature_dropped_on_the_event_loop_is_removed_off_it(self):
        """A miss's eviction drops cached features on the event loop, and removing
        a kept file and unmapping it free its pages, which takes up to milliseconds.
        The loop must leave both to another thread, which returns the pages."""
        gc.collect()
        before = shared_feature._shared_bytes
        held = [share_feature(torch.zeros(1024))]
        path = _kept_path(held[0])
        inode = os.stat(path).st_ino
        loop_checked = threading.Event()
        unlink = os.unlink
        threads = []

        def unlink_after_the_loop_checks(*args, **kwargs):
            threads.append(threading.current_thread())
            if threads[-1] is not threading.main_thread():
                loop_checked.wait(10)
            return unlink(*args, **kwargs)

        async def drop():
            held.clear()
            left = os.path.exists(path), _mapped(inode)
            loop_checked.set()
            return left

        with patch.object(
            shared_feature.os, "unlink", side_effect=unlink_after_the_loop_checks
        ):
            self.assertEqual(asyncio.run(drop()), (True, True))
            self.assertTrue(_wait_until_released(before))
        self.assertFalse(_mapped(inode))
        self.assertFalse(os.path.exists(path))
        self.assertIsNot(threads[0], threading.main_thread())

    def test_a_view_outliving_a_dropped_feature_keeps_its_pages(self):
        """The cache can drop a kept feature on the event loop while a view of it is
        still in use. The view's pages must stay mapped until the view is freed."""
        held = [
            share_feature(torch.arange(1024, dtype=torch.float32)),
            share_feature(torch.zeros(1024)),
        ]
        path, later = _kept_path(held[0]), _kept_path(held[1])
        inode = os.stat(path).st_ino
        view = held[0][10:20]

        async def drop():
            del held[0]
            held.clear()

        asyncio.run(drop())
        # One remover thread takes files in order: the second file goes after the first.
        deadline = time.monotonic() + 10
        while os.path.exists(later) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(os.path.exists(later))
        self.assertFalse(os.path.exists(path))
        self.assertTrue(_mapped(inode))
        self.assertEqual(view.tolist(), list(range(10, 20)))
        del view
        self.assertFalse(_mapped(inode))

    def test_files_waiting_for_removal_count_against_the_limits(self):
        """An evicted file fills /dev/shm until the remover unlinks and unmaps it.
        Until then its room must stay taken, or a backlog of removals lets kept
        files exceed this process's share; a hit meanwhile copies as on main."""
        gc.collect()
        before = shared_feature._shared_bytes
        page = mmap.PAGESIZE // 4
        removed = threading.Event()

        async def evict(held: list):
            held.clear()

        with (
            patch.object(
                shared_feature, "_share_limit", return_value=before + mmap.PAGESIZE
            ),
            _unlinks_off_this_thread_wait_for(removed),
        ):
            held = [share_feature(torch.zeros(page))]
            evicted = _kept_path(held[0])
            asyncio.run(evict(held))
            self.assertTrue(os.path.exists(evicted))
            self.assertIsNone(share_feature(torch.ones(page)))
            removed.set()
            self.assertTrue(_wait_until_released(before))
            self.assertFalse(os.path.exists(evicted))
            self.assertIsNotNone(share_feature(torch.ones(page)))

    def test_share_limit_counts_only_live_shared_features(self):
        """Sharing stops at the limit and resumes once a shared feature is freed.

        Only shared files count: segments copied for features that were not
        shared, which also fill /dev/shm, must not keep later ones unshared.
        """
        gc.collect()
        feature_bytes = shared_feature._whole_pages(torch.zeros(1024).nbytes)
        limit = shared_feature._shared_bytes + 2 * feature_bytes
        with patch.object(shared_feature, "_share_limit", return_value=limit):
            first = share_feature(torch.zeros(1024))
            second = share_feature(torch.zeros(1024))
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertIsNone(share_feature(torch.zeros(1)))

            del first
            gc.collect()
            self.assertIsNotNone(share_feature(torch.zeros(1024)))

    def test_only_a_caching_processor_that_sends_segments_shares(self):
        """Sharing for a transport that never links the file only pins /dev/shm,
        and a process that never shares must not sweep /dev/shm at startup."""
        cases = {
            "single-node cpu": ("cpu", True, "cuda_ipc", True),
            "multi-node cpu": ("cpu", False, "default", False),
            "cuda_ipc": ("cuda_ipc", True, "cuda_ipc", False),
            # The Rust server's Python fallback copies features into its own payload.
            "in-process processor": ("cpu", True, "default", False),
        }
        for name, (mode, shm, processor_mode, expected) in cases.items():
            with (
                self.subTest(name),
                patch(
                    "sglang.srt.managers.mm_utils.sends_features_through_shm",
                    return_value=shm,
                ),
                patch(
                    "sglang.srt.multimodal.transport.feature_transport.get_serving",
                    return_value=SimpleNamespace(tokenizer_worker_num=1),
                ),
                patch(
                    "sglang.srt.multimodal.transport.feature_transport."
                    "prepare_feature_sharing"
                ) as prepare,
            ):
                # Processors without a preprocess cache, such as a scheduler
                # rank's, only construct the transport.
                transport = MultimodalFeatureTransport(
                    mode, base_gpu_id=0, skip_mm_pool=True
                )
                prepare.assert_not_called()
                transport.prepare_cached_feature_sharing(transport_mode=processor_mode)
                self.assertEqual(transport.shares_cached_features, expected)
                self.assertEqual(prepare.called, expected)


@unittest.skipUnless(shared_feature._linking_works(), "needs linkable /dev/shm files")
class TestRemoverThread(CustomTestCase):
    def setUp(self):
        state = (shared_feature._removals, shared_feature._remover_again_at)
        self.addCleanup(self._restore, state)
        shared_feature._removals = None
        shared_feature._remover_again_at = 0.0

    @staticmethod
    def _restore(state):
        shared_feature._removals, shared_feature._remover_again_at = state

    @staticmethod
    def _no_thread():
        refused = RuntimeError("can't start new thread")
        return patch.object(
            shared_feature.threading.Thread, "start", side_effect=refused
        )

    @staticmethod
    def _drop_on_the_event_loop(held: list, path: str) -> bool:
        async def drop():
            held.clear()
            return os.path.exists(path)

        return asyncio.run(drop())

    def test_a_processor_is_built_when_no_thread_can_be_started(self):
        """A container can be at its thread limit while a processor is built. Its
        startup must not fail, and kept features are then removed on the event loop."""
        before = shared_feature._shared_bytes
        with self._no_thread():
            shared_feature.prepare_feature_sharing(processes=1)
            held = [share_feature(torch.zeros(1024))]
            path = _kept_path(held[0])
            self.assertFalse(self._drop_on_the_event_loop(held, path))
        self.assertEqual(shared_feature._shared_bytes, before)

    def test_the_first_eviction_removes_its_file_when_no_thread_can_be_started(self):
        """When the remover starts only at the first eviction, as after a deferred
        probe, and cannot, the file must still be removed and its name and room
        returned. The thread is tried again after the cool-down."""
        before = shared_feature._shared_bytes
        held = [share_feature(torch.zeros(1024))]
        path = _kept_path(held[0])
        name = os.path.basename(path)
        with self._no_thread():
            self.assertFalse(self._drop_on_the_event_loop(held, path))
        self.assertNotIn(name, shared_feature._cache_names)
        self.assertEqual(shared_feature._shared_bytes, before)

        held = [share_feature(torch.zeros(1024))]
        path = _kept_path(held[0])
        released = threading.Event()
        with _after_the_cool_down(), _unlinks_off_this_thread_wait_for(released):
            self.assertTrue(self._drop_on_the_event_loop(held, path))
            released.set()
            self.assertTrue(_wait_until_released(before))
        self.assertFalse(os.path.exists(path))


class TestShmSize(CustomTestCase):
    def setUp(self):
        state = (shared_feature._limit, shared_feature._statfs_again_at)
        self.addCleanup(self._restore, state)
        shared_feature._limit = None
        shared_feature._statfs_again_at = 0.0

    @staticmethod
    def _restore(state):
        shared_feature._limit, shared_feature._statfs_again_at = state

    def test_nothing_is_shared_when_statfs_is_denied(self):
        """A sandbox may allow linking but deny statfs. Cache hits must then be
        sent as misses are, without retrying statfs per hit."""
        denied = OSError(errno.EPERM, "Operation not permitted")
        with patch.object(shared_feature.os, "statvfs", side_effect=denied) as statvfs:
            self.assertEqual(shared_feature._share_limit(), 0)
            with _after_the_cool_down():
                self.assertEqual(shared_feature._share_limit(), 0)
        statvfs.assert_called_once()

    def test_sharing_resumes_after_a_transient_statfs_failure(self):
        """statfs can fail just once, for instance with ENOMEM under memory pressure.
        Hits are then sent as misses only until the cool-down ends. Each process
        gets whole pages of its part of half of /dev/shm."""
        failure = OSError(errno.ENOMEM, "Cannot allocate memory")
        page = mmap.PAGESIZE
        stats = SimpleNamespace(f_blocks=9 * page, f_frsize=1)
        with patch.object(shared_feature, "_processes", 2):
            with patch.object(shared_feature.os, "statvfs", side_effect=failure):
                self.assertEqual(shared_feature._share_limit(), 0)
            with patch.object(shared_feature.os, "statvfs", return_value=stats):
                self.assertEqual(shared_feature._share_limit(), 0)
                with _after_the_cool_down():
                    self.assertEqual(shared_feature._share_limit(), 2 * page)


class TestLinkingProbe(CustomTestCase):
    def setUp(self):
        state = (shared_feature._linking, shared_feature._probe_again_at)
        self.addCleanup(self._restore, state)
        shared_feature._linking = None
        shared_feature._probe_again_at = 0.0

    @staticmethod
    def _restore(state):
        shared_feature._linking, shared_feature._probe_again_at = state

    def test_a_transient_probe_failure_is_retried(self):
        """A probe that fails for lack of descriptors or inodes at startup must not
        leave every later hit copying until a restart."""
        failure = OSError(errno.EMFILE, "Too many open files")
        with patch.object(shared_feature, "_probe_linking", side_effect=failure):
            self.assertFalse(shared_feature._linking_works())
        with patch.object(shared_feature, "_probe_linking", return_value=True):
            self.assertFalse(shared_feature._linking_works())
            with patch.object(
                shared_feature.time,
                "monotonic",
                return_value=time.monotonic() + shared_feature._PROBE_RETRY_S,
            ):
                self.assertTrue(shared_feature._linking_works())

    def test_a_permanent_probe_failure_is_not_retried(self):
        failure = OSError(errno.EOPNOTSUPP, "Operation not supported")
        with patch.object(shared_feature, "_probe_linking", side_effect=failure):
            self.assertFalse(shared_feature._linking_works())
        with (
            patch.object(shared_feature, "_probe_linking", return_value=True) as probe,
            patch.object(
                shared_feature.time,
                "monotonic",
                return_value=time.monotonic() + shared_feature._PROBE_RETRY_S,
            ),
        ):
            self.assertFalse(shared_feature._linking_works())
        probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
