"""The expert cache (``--paged-experts-enable-disk``): unit tests on CPU, with temporary
directories for the cache. The loading helpers are test_paged_experts.py's."""

import contextlib
import ctypes
import errno
import gc
import itertools
import mmap
import os
import subprocess
import sys
import tempfile
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_paged_experts import (
    _EXPERT_CACHE,
    CONTRACTS,
    TOP_K,
    E,
    K,
    _copy_row,
    _CpuStore,
    _load,
    _loads,
    _mapped,
    _NoStep,
    _paged_layer,
    _Repacking,
    _same,
    _w13_layer,
)

from sglang.srt.layers.moe.paged_experts import expert_cache, formats
from sglang.srt.layers.moe.paged_experts.expert_cache import (
    ExpertCache,
    _sampler,
    fill_store,
)
from sglang.srt.layers.moe.paged_experts.formats import PostLoad
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _load_through_loader(method, layer, full):
    """Every expert through the layer's host loader, as views of a mapped file."""
    layer._weight_loader_impl = _copy_row
    for name, t in vars(full).items():
        param = getattr(layer, name)
        for e in range(E):
            param.weight_loader(param, _mapped(t[e]), name, None, e)


def _cached_post_load(layer, base_method, loads, cache, repacks=True, width=K):
    """The post-load step through ``fill_store`` with ``cache``, host store on the CPU; the
    entry is on disk when it returns."""
    step = PostLoad(layer, base_method, loads, repacks, ())
    with (
        patch.object(formats, "HostExpertStore", _CpuStore),
        patch(_EXPERT_CACHE + "HostExpertStore", _CpuStore),
    ):
        store = fill_store(step, cache, width)
    step.finish(store)
    expert_cache.wait_for_writes()
    return store


# With E + 1 experts and groups of K, a cached start checks experts 0..K-1, the last K, K
# sampled from the others (here every second of them: 6, 8, 10, 12) and 1..K; it does not
# check UNCHECKED.
CHECKED_CALLS = 4
UNCHECKED = (5, 7, 9, 11)
PATHS = ("repack", "loaded")  # a step that repacks, and one that pages the loaded rows


def _every_second(others, k):
    return list(others)[1::2][:k]


class _CacheCase(CustomTestCase):
    def setUp(self):
        expert_cache._said.clear()  # each kind of message is logged once per process
        expert_cache._write_failed = False  # a failed write stops later ones
        expert_cache._prune_other_keys.cache_clear()
        expert_cache._sweep_staging.cache_clear()
        for k in expert_cache._outcomes:
            expert_cache._outcomes[k] = 0
        expert_cache._directory.clear()
        _Repacking.nan_first = _Repacking.validates = _Repacking.marks = False
        sampling = patch.object(_sampler, "sample", side_effect=_every_second)
        sampling.start()
        self.addCleanup(sampling.stop)
        margin = patch.object(expert_cache, "_FREE_MARGIN_BYTES", 0)  # any test disk
        margin.start()
        self.addCleanup(margin.stop)

    def _start(
        self,
        folder,
        path="repack",
        wait=True,
        replay=True,
        num_slots=K,
        width=None,
        num_experts=E + 1,
        created=0.0,
    ):
        """A start through the cache in ``folder``: ``wait``, the loads wait (replays of the
        unchecked experts are counted in ``self.replayed``; ``replay=False`` drops them)."""
        repacks = path == "repack"
        layer = _w13_layer(num_slots, created)
        self.replayed = 0

        def count(e):
            if e in UNCHECKED:
                self.replayed += 1

        loads, values = _loads(
            layer,
            num_experts,
            wait=wait,
            skip=() if replay else UNCHECKED,
            count=count,
            num_slots=num_slots,
        )
        cache = ExpertCache(os.path.join(folder, "layer-0.experts"), {"key": "k"})
        _Repacking.calls = 0
        base = _Repacking() if repacks else _NoStep()
        store = _cached_post_load(
            layer, base, loads, cache, repacks, width or num_slots
        )
        name = "w13_qweight" if repacks else "w13_weight"
        expected = (values * 10 + 1).reshape(num_experts, 2, 3) if repacks else values
        if _Repacking.nan_first:
            expected[0] = float("nan")
        return store.host[name], expected, cache

    def _corrupt(self, entry, expert, path="repack"):
        rows = {"w13_qweight": ((2, 3), torch.float32)}
        if path != "repack":
            rows = {"w13_weight": ((6,), torch.float32)}
        layout = expert_cache.ObjectLayout.of(rows)
        with open(entry.path, "r+b") as f:
            f.seek(expert_cache._HEADER_BYTES + expert * layout.object_bytes)
            f.write(b"\xff" * 4)


class TestExpertCache(_CacheCase):
    """The expert cache keeps a layer's paged rows (a repack's output, or the loaded rows of
    a format that pages them as they are); a later start checks a few groups of experts
    against it and takes the rest from it."""

    def test_a_later_start_reads_the_cache_after_checking_a_few_groups(self):
        """Also with loads that cannot wait (in a table, e.g. --weight-loader-disable-mmap)."""
        for path, wait in itertools.product(PATHS, (True, False)):
            with (
                self.subTest(path=path, wait=wait),
                tempfile.TemporaryDirectory() as folder,
            ):
                built, expected, cache = self._start(folder, path, wait=wait)
                self.assertTrue(_same(built, expected))
                self.assertEqual(os.listdir(folder), ["layer-0.experts"])  # no staging
                if path == "repack":
                    chunks = -(-(E + 1) // K) + 1  # every chunk, and the mixing check
                    self.assertEqual(_Repacking.calls, chunks)
                read, expected, _ = self._start(folder, path, wait=wait)
                self.assertTrue(_same(read, expected))
                self.assertEqual(self.replayed, 0)  # the unchecked experts never load
                if path == "repack":
                    self.assertEqual(_Repacking.calls, CHECKED_CALLS)

    def test_an_entry_the_step_does_not_reproduce_is_rebuilt(self):
        """Expert 1 is in the first group, expert K only in the mixing group, expert E in the
        last group, expert 8 only in the sampled one: each corrupted copy is caught (the
        warning names the group), every expert loads, and the entry is replaced, so the next
        start reads it again; also with loads that cannot wait."""
        caught_in = {1: [0, 1, 2, 3], K: [1, 2, 3, 4], E: [13, 14, 15, 16]}
        caught_in[8] = [6, 8, 10, 12]
        for path, wait in itertools.product(PATHS, (True, False)):
            for expert, group in caught_in.items():
                with (
                    self.subTest(path=path, wait=wait, expert=expert),
                    tempfile.TemporaryDirectory() as folder,
                ):
                    expert_cache._said.clear()
                    _, _, cache = self._start(folder, path, wait=wait)
                    self._corrupt(cache, expert, path)
                    with self.assertLogs(expert_cache.logger, "WARNING") as logs:
                        rebuilt, expected, _ = self._start(folder, path, wait=wait)
                    self.assertIn(
                        f"differs from the checkpoint for experts {group}; rebuilding it",
                        logs.output[0],
                    )
                    self.assertEqual(self.replayed, len(UNCHECKED) if wait else 0)
                    self.assertTrue(_same(rebuilt, expected))
                    read, expected, _ = self._start(folder, path, wait=wait)
                    self.assertEqual(self.replayed, 0)
                    self.assertTrue(_same(read, expected))

    def test_an_entry_that_does_not_fit_is_replaced(self):
        """A file with a broken header (e.g. a truncated copy) is rebuilt and replaced."""
        with tempfile.TemporaryDirectory() as folder:
            _, _, cache = self._start(folder)
            with open(cache.path, "r+b") as f:
                f.write(b"garbage")
            with self.assertLogs(expert_cache.logger, "WARNING") as logs:
                self._start(folder)
            self.assertIn("does not fit", logs.output[0])
            read, expected, _ = self._start(folder)
            self.assertEqual(_Repacking.calls, CHECKED_CALLS)
            self.assertTrue(_same(read, expected))

    def test_a_read_that_fails_midway_rebuilds_every_expert(self):
        """A read that fails after it wrote rows (EIO, a short read) leaves none of them
        behind: every expert is rebuilt, also those of the first group, which ran before the
        read."""

        def fails_midway(fd, layout, host):
            for rows in host.values():
                rows.fill_(-3.0)  # rows written, then the error
            raise OSError(errno.EIO, "Input/output error")

        for path in PATHS:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as folder:
                expert_cache._said.clear()
                self._start(folder, path)
                with (
                    patch.object(expert_cache, "read_experts", fails_midway),
                    self.assertLogs(expert_cache.logger, "WARNING") as logs,
                ):
                    built, expected, _ = self._start(folder, path)
                self.assertIn("cannot read", logs.output[0])
                self.assertTrue(_same(built, expected))

    def test_a_cache_that_cannot_be_written_does_not_stop_the_start(self):
        with tempfile.TemporaryDirectory() as folder:
            blocked = os.path.join(folder, "file")
            open(blocked, "w").close()  # the cache directory would have to go here
            with self.assertLogs(expert_cache.logger, "WARNING") as logs:
                built, expected, _ = self._start(os.path.join(blocked, "sub"))
            self.assertTrue(any("cannot write" in line for line in logs.output))
            self.assertTrue(_same(built, expected))

    def test_round_trip_keeps_every_tensor(self):
        """Rows of 16 KiB, 6-byte and empty tensors survive a write and a read, also in
        batches smaller than the layer, read straight into page-aligned rows of whole pages
        and through the bounce buffer otherwise; an entry with another key is not read."""
        host = {
            "w13_qweight": torch.randint(0, 1 << 30, (E, 32, 128), dtype=torch.int32),
            "w13_scales": torch.randn(E, 3).bfloat16(),
            "w2_g_idx": torch.empty(E, 0, dtype=torch.int32),
        }
        for aligned in (False, True):
            with (
                self.subTest(aligned=aligned),
                tempfile.TemporaryDirectory() as folder,
                patch.object(expert_cache, "_BATCH_BYTES", 3 * 20480),
            ):
                cache = ExpertCache(
                    os.path.join(folder, "layer-0.experts"), {"key": "k"}
                )
                cache.write(host)
                back = {k: torch.zeros_like(v) for k, v in host.items()}
                if aligned:  # page-aligned tables, as a pinned store's
                    back["w13_qweight"] = _mapped(back["w13_qweight"])
                self.assertTrue(cache.read(back))
                for name in host:
                    self.assertTrue(_same(back[name], host[name]))
                other = ExpertCache(cache.path, {"key": "other"})
                self.assertFalse(other.read(back))


class TestOneSlotTableAtATime(_CacheCase):
    """A repacking step's rows are views of the layer's whole K-slot table (on the GPU when
    serving): when the step runs again, no rows an earlier run returned may still be alive,
    or a second table sits at peak VRAM. Checked for a build, a cached start's check and a
    build without the cache."""

    @contextlib.contextmanager
    def _tracked(self, hold=None):
        """Records, at each run after the first, whether rows an earlier run returned are
        alive; ``hold`` (a list) keeps the first run's rows referenced, as a control."""
        run, earlier, self.alive = PostLoad.run, [], []

        def tracked(step, experts, out=None):
            if earlier:
                gc.collect()
                self.alive.append(any(ref() is not None for ref in earlier))
            rows = run(step, experts, out)
            if out is None:
                if hold is not None and not hold:
                    hold.append(rows)
                earlier.extend(weakref.ref(t) for t in rows.values())
            return rows

        with patch.object(PostLoad, "run", tracked):
            yield

    def _runs_alive(self, folder, width, hold=None):
        with self._tracked(hold):
            self._start(folder, num_slots=K, width=width)
        self.assertTrue(self.alive)  # the step ran more than once
        return any(self.alive)

    def test_no_rows_outlive_their_use(self):
        with tempfile.TemporaryDirectory() as d:
            # No entry, groups narrower than K: built anew, chunk by chunk.
            self.assertFalse(self._runs_alive(d, TOP_K))
            # The entry is read: the check runs its other groups.
            self.assertFalse(self._runs_alive(d, TOP_K))
        with tempfile.TemporaryDirectory() as d:
            # No entry, the first group is chunk 0: copied once, not run again.
            self.assertFalse(self._runs_alive(d, K))


class TestThroughTheMethod(_CacheCase):
    def test_a_start_through_the_method_writes_and_reads_its_entry(self):
        """End to end, for a repacking and a non-repacking runner: the host loader's loads
        wait, the post-load step builds the entry once the checkpoint is loaded, the next
        start reads it and serves the same experts. Negative control: without the flag, no
        entry, and the log line after loading names the flag."""
        for contract in CONTRACTS:
            for enabled in (True, False):
                with (
                    self.subTest(contract=type(contract).__name__, enabled=enabled),
                    tempfile.TemporaryDirectory() as folder,
                    patch.object(expert_cache, "cache_root", return_value=folder),
                    patch.object(
                        expert_cache,
                        "_model",
                        return_value=expert_cache._Model("M", "id"),
                    ),
                ):
                    for start in range(2):
                        method, layer, full = _paged_layer(contract, load=False)
                        layer.layer_name = "model.layers.0.mlp.experts"
                        _load_through_loader(method, layer, full)
                        _load(method, layer, disk=enabled)
                        expert_cache.wait_for_writes()
                        read = expert_cache._outcomes["read"]
                        with self.assertLogs(expert_cache.logger, "INFO") as logs:
                            expert_cache.logger.info("start")  # a log either way
                            expert_cache.loading_done()
                        hinted = any("enable-disk" in line for line in logs.output)
                        self.assertEqual(hinted, not enabled)
                        for name in ("w13_weight", "w2_weight"):
                            self.assertTrue(
                                torch.equal(
                                    method.store.host[name], getattr(full, name)
                                )
                            )
                    files = [f for _, _, fs in os.walk(folder) for f in fs]
                    self.assertEqual(len(files), 1 if enabled else 0)
                    self.assertEqual(read, 1 if enabled else 0)  # the second start's


class TestCheckpointKey(_CacheCase):
    """The model's directory is keyed by the checkpoint files the loader read."""

    def setUp(self):
        super().setUp()
        from sglang.srt.model_loader import loader

        self.loader = loader
        expert_cache._models.clear()
        self.addCleanup(expert_cache._models.clear)
        files = patch.dict(loader._checkpoint_files, clear=True)
        files.start()
        self.addCleanup(files.stop)

    def _model(self, model_path="org/model", revision=None):
        expert_cache._models.clear()
        config = SimpleNamespace(model_path=model_path, revision=revision)
        with patch(
            "sglang.srt.runtime_context.process_model_config", return_value=config
        ):
            return expert_cache._model()

    def _checkpoint(self, folder):
        weights = os.path.join(folder, "model.safetensors")
        config = os.path.join(folder, "config.json")
        for path, data in ((weights, b"w" * 64), (config, b"{}")):
            with open(path, "wb") as f:
                f.write(data)
        return weights, config

    def test_the_key_follows_the_weight_files_and_the_json_files(self):
        """A weight file's or a ``*.json``'s size or modification time changes the key.
        Negative control: another file in the folder (a README) does not."""
        with tempfile.TemporaryDirectory() as folder:
            weights, config = self._checkpoint(folder)
            self.loader._checkpoint_files[("org/model", None)] = (folder, (weights,))
            keys = [self._model().identity]
            with open(os.path.join(folder, "README.md"), "w") as f:
                f.write("about")
            self.assertEqual(self._model().identity, keys[0])
            for path in (weights, config):
                with open(path, "ab") as f:
                    f.write(b"x")  # size
                keys.append(self._model().identity)
                st = os.stat(path)
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # time
                keys.append(self._model().identity)
            self.assertEqual(len(set(keys)), 5)


class TestFailures(_CacheCase):
    """A write or read that fails midway leaves nothing behind and only costs time."""

    def _staging(self, folder):
        return [f for f in os.listdir(folder) if f.startswith(".staging-")]

    def test_a_write_that_fails_midway_leaves_no_staging_file(self):
        """The space reservation (ENOSPC), the write of the experts (ENOSPC or short), and
        the rename failing: no staging file is left, the warning says why, the next start
        writes the entry. Negative control: a write that is interrupted (the process killed:
        no cleanup runs) leaves one."""
        real_pwrite = os.pwrite
        header = expert_cache._HEADER_BYTES

        def nospace(*a, **k):
            raise OSError(errno.ENOSPC, "No space left on device")

        def short_write(fd, data, offset):  # the header is whole, the experts not
            n = real_pwrite(fd, data, offset)
            return n if offset < header else n - 1

        cases = (
            ("fallocate", "posix_fallocate", nospace, "No space left"),
            ("write", "write_experts", nospace, "No space left"),
            ("short write", "pwrite", short_write, "short write"),
            ("rename", "replace", nospace, "No space left"),
        )
        for name, attr, fn, why in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                expert_cache._said.clear()
                expert_cache._write_failed = False
                target = expert_cache if attr == "write_experts" else expert_cache.os
                with (
                    patch.object(target, attr, fn),
                    self.assertLogs(expert_cache.logger, "WARNING") as logs,
                ):
                    built, expected, _ = self._start(folder)
                self.assertTrue(_same(built, expected))
                self.assertIn("cannot write", logs.output[-1])
                self.assertIn(why, logs.output[-1])
                self.assertEqual(self._staging(folder), [])
                expert_cache._write_failed = False
                self._start(folder)
                self.assertEqual(os.listdir(folder), ["layer-0.experts"])
        with tempfile.TemporaryDirectory() as folder:

            def killed(*a, **k):
                raise KeyboardInterrupt  # not an error the write handles

            with (
                patch.object(expert_cache, "write_experts", killed),
                self.assertRaises(KeyboardInterrupt),
            ):
                self._start(folder)
            self.assertEqual(len(self._staging(folder)), 1)

    def test_a_short_read_rebuilds_the_entry(self):
        """A file that ends early (or a read that returns less) is rebuilt and replaced."""
        real_preadv = os.preadv
        with tempfile.TemporaryDirectory() as folder:
            self._start(folder)

            def short(fd, buffers, offset):
                n = real_preadv(fd, buffers, offset)
                return n - 1 if offset >= expert_cache._HEADER_BYTES else n

            with (
                patch.object(expert_cache.os, "preadv", short),
                self.assertLogs(expert_cache.logger, "WARNING") as logs,
            ):
                built, expected, _ = self._start(folder)
            self.assertIn("short read", logs.output[0])
            self.assertTrue(_same(built, expected))
            read, expected, _ = self._start(folder)
            self.assertEqual(self.replayed, 0)
            self.assertTrue(_same(read, expected))

    def test_the_sweep_removes_the_staging_files_of_gone_writers(self):
        """Staging files are named for their writer: those of a process of this PID
        namespace that is gone are removed at once, a live one's stay; of another namespace
        (another container), only those older than an hour are removed."""
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        mine = expert_cache._pid_namespace()
        names = {
            "gone": f".staging-{mine}-{dead.pid}-x-layer.experts",
            "live": f".staging-{mine}-{os.getpid()}-x-layer.experts",
            "other": ".staging-1-1-x-layer.experts",
            "other-old": ".staging-2-1-x-layer.experts",
            "unnamed-old": ".staging-abc-layer.experts",
        }
        with tempfile.TemporaryDirectory() as folder:
            for key, name in names.items():
                path = os.path.join(folder, name)
                open(path, "w").close()
                if key.endswith("-old"):
                    old = time.time() - 2 * expert_cache._STALE_STAGING_S
                    os.utime(path, (old, old))
            expert_cache._sweep_staging(folder)
            left = sorted(os.listdir(folder))
        self.assertEqual(left, sorted([names["live"], names["other"]]))
        self.assertTrue(
            expert_cache._staging_prefix().startswith(f".staging-{mine}-{os.getpid()}-")
        )


class TestPageCacheEviction(_CacheCase):
    """Buffered disk-tier reads and mmap-built cache files drop their page cache so
    cached disk copies do not crowd out pinned host rows."""

    def _write_sample(self, folder):
        host = {
            "w13_weight": torch.randn(E, 1024),
            "w13_scale": torch.randn(E, 4).bfloat16(),
        }
        cache = ExpertCache(os.path.join(folder, "layer-0.experts"), {"key": "k"})
        cache.write(host)
        return cache, host

    @unittest.skipUnless(
        hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"),
        "requires posix_fadvise(POSIX_FADV_DONTNEED)",
    )
    def test_buffered_expert_reader_drops_read_range_only_without_direct_io(self):
        real_open = os.open

        def refuse_direct(path, flags, *args):
            if expert_cache._O_DIRECT and (flags & expert_cache._O_DIRECT):
                raise OSError(errno.EINVAL, "Invalid argument")
            return real_open(path, flags, *args)

        with tempfile.TemporaryDirectory() as folder:
            cache, host = self._write_sample(folder)
            layout = expert_cache.ObjectLayout.of_host(host)
            dests = {k: torch.zeros_like(v[:2]) for k, v in host.items()}
            experts = (3, 11)
            requests = [
                (e, {n: d[i].data_ptr() for n, d in dests.items()})
                for i, e in enumerate(experts)
            ]

            with (
                patch.object(expert_cache.os, "open", side_effect=refuse_direct),
                patch.object(expert_cache.os, "posix_fadvise", create=True) as fadvise,
            ):
                reader = expert_cache.ExpertReader(cache, host)
                try:
                    self.assertFalse(reader.direct)
                    expert_cache.read_many([(reader, requests)])
                    advised = sorted(call.args for call in fadvise.call_args_list)
                    expected_calls = sorted(
                        (
                            reader.fd,
                            expert_cache._HEADER_BYTES + e * layout.object_bytes,
                            layout.object_bytes,
                            os.POSIX_FADV_DONTNEED,
                        )
                        for e in experts
                    )
                    self.assertEqual(advised, expected_calls)
                finally:
                    reader.close()

            for name in host:
                self.assertTrue(_same(dests[name], host[name][list(experts)]))

            # Control: when O_DIRECT is active, preadv does not call posix_fadvise.
            with patch.object(expert_cache.os, "posix_fadvise", create=True) as fadvise:
                reader = expert_cache.ExpertReader(cache, host)
                try:
                    reader.direct = True
                    expert_cache.read_many([(reader, requests)])
                    fadvise.assert_not_called()
                finally:
                    reader.close()

    @unittest.skipUnless(
        hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"),
        "requires posix_fadvise(POSIX_FADV_DONTNEED)",
    )
    def test_publish_drops_page_cache_after_fsync(self):
        rows = {"w13_weight": ((16,), torch.float32)}
        expected = torch.randn(E, 16)
        events = []
        real_fsync = os.fsync
        real_close = os.close
        real_replace = os.replace

        def track_fsync(fd):
            events.append(("fsync", fd))
            return real_fsync(fd)

        def track_fadvise(fd, offset, length, advice):
            events.append(("fadvise", fd, offset, length, advice))

        def track_close(fd):
            events.append(("close", fd))
            return real_close(fd)

        def track_replace(src, dst):
            events.append(("replace",))
            return real_replace(src, dst)

        with tempfile.TemporaryDirectory() as folder:
            cache = ExpertCache(os.path.join(folder, "layer-0.experts"), {"key": "k"})
            views = cache.create(rows, E)
            views["w13_weight"].copy_(expected)
            staging_path, staging_fd, mapped = cache._building

            class _TrackedMmap:
                def flush(self):
                    return mapped.flush()

                def madvise(self, option):
                    events.append(("madvise", option))
                    return mapped.madvise(option)

            cache._building = (staging_path, staging_fd, _TrackedMmap())
            with (
                patch.object(expert_cache.os, "fsync", side_effect=track_fsync),
                patch.object(
                    expert_cache.os,
                    "posix_fadvise",
                    side_effect=track_fadvise,
                    create=True,
                ),
                patch.object(expert_cache.os, "close", side_effect=track_close),
                patch.object(expert_cache.os, "replace", side_effect=track_replace),
            ):
                cache.publish()
            # Live views stay valid and read back bit-exact after MADV_DONTNEED.
            self.assertTrue(_same(views["w13_weight"], expected))
            del views

        before_replace = events[: events.index(("replace",))]
        expected_events = [("fsync", staging_fd)]
        if hasattr(mapped, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
            expected_events.append(("madvise", mmap.MADV_DONTNEED))
        expected_events.extend(
            [
                ("fadvise", staging_fd, 0, 0, os.POSIX_FADV_DONTNEED),
                ("close", staging_fd),
            ]
        )
        self.assertEqual(before_replace, expected_events)

    @staticmethod
    def _mount_fstype(path: str) -> str:
        resolved = os.path.realpath(path)
        best_len, best_fs = -1, ""
        try:
            with open("/proc/self/mountinfo") as f:
                for line in f:
                    before, _, after = line.partition(" - ")
                    mount_point = before.split()[4]
                    fstype = after.split()[0]
                    if (
                        resolved == mount_point
                        or mount_point == "/"
                        or resolved.startswith(mount_point.rstrip("/") + "/")
                    ) and len(mount_point) > best_len:
                        best_len, best_fs = len(mount_point), fstype
        except OSError:
            return ""
        return best_fs

    @staticmethod
    def _resident_pages(path: str) -> tuple[int, int]:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p)
        libc.mincore.restype = ctypes.c_int
        page = mmap.PAGESIZE
        with open(path, "r+b") as f:
            size = os.fstat(f.fileno()).st_size
            pages = (size + page - 1) // page
            with mmap.mmap(f.fileno(), size, access=mmap.ACCESS_WRITE) as m:
                buf = (ctypes.c_char * size).from_buffer(m)
                vec = ctypes.create_string_buffer(pages)
                rc = libc.mincore(ctypes.addressof(buf), size, vec)
                del buf
                if rc != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))
                return sum(b & 1 for b in vec.raw), pages

    @unittest.skipUnless(
        sys.platform == "linux"
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_DONTNEED")
        and hasattr(mmap, "MADV_DONTNEED"),
        "requires Linux mincore + MADV_DONTNEED + POSIX_FADV_DONTNEED",
    )
    def test_publish_evicts_real_page_cache_while_views_stay_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            if self._mount_fstype(folder) in ("tmpfs", "ramfs"):
                self.skipTest("tmpfs/ramfs keeps file pages in memory")
            # 16 experts x 256 KiB = 4 MiB (1024 x 4 KiB pages) plus header.
            rows = {"w13_weight": ((65536,), torch.float32)}
            expected = torch.randn(E, 65536)
            cache = ExpertCache(os.path.join(folder, "layer-0.experts"), {"key": "k"})
            views = cache.create(rows, E)
            views["w13_weight"].copy_(expected)
            staging_path = cache._building[0]

            before_resident, total_pages = self._resident_pages(staging_path)
            self.assertEqual(before_resident, total_pages)

            cache.publish()

            after_resident, _ = self._resident_pages(cache.path)
            self.assertEqual(after_resident, 0)
            # Live views fault pages back cleanly and match byte-for-byte.
            self.assertTrue(_same(views["w13_weight"], expected))
            del views

    def test_drop_page_cache_suppresses_oserror_and_reader_close_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            cache, host = self._write_sample(folder)
            dests = {k: torch.zeros_like(v[:1]) for k, v in host.items()}
            requests = [(5, {n: d[0].data_ptr() for n, d in dests.items()})]

            with patch.object(
                expert_cache.os,
                "posix_fadvise",
                side_effect=OSError(errno.EINVAL, "not supported"),
                create=True,
            ):
                reader = expert_cache.ExpertReader(cache, host)
                reader.direct = False
                expert_cache.read_many([(reader, requests)])
                self.assertIsNotNone(reader._staging)
                reader.close()
                reader.close()  # idempotent
                self.assertIsNone(reader.fd)
                self.assertIsNone(reader._staging)

            for name in host:
                self.assertTrue(_same(dests[name][0], host[name][5]))


class TestFlag(CustomTestCase):
    def test_enable_disk_requires_paged_experts(self):
        """--paged-experts-enable-disk alone is refused when the MoE arguments resolve.
        Control: with --enable-paged-experts the check passes (to the next step, stubbed)."""
        from sglang.srt.arg_groups import moe_hook
        from sglang.srt.server_args import ServerArgs

        class _Next(Exception):
            pass

        with (
            patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
            patch.object(moe_hook, "run_post_process_pass", side_effect=_Next),
        ):
            args = ServerArgs(model_path="dummy", paged_experts_enable_disk=True)
            with self.assertRaisesRegex(
                ValueError, "paged-experts-enable-disk requires --enable-paged-experts"
            ):
                moe_hook.handle_moe_kernel_config(args)
            args = ServerArgs(
                model_path="dummy",
                enable_paged_experts=True,
                paged_experts_enable_disk=True,
            )
            with self.assertRaises(_Next):
                moe_hook.handle_moe_kernel_config(args)


if __name__ == "__main__":
    unittest.main()
