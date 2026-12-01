"""Unit tests for the nixl_utils config parsing and O_DIRECT probe helpers."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import ctypes
import errno
import fcntl
import importlib
import mmap
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.storage.nixl import nixl_utils
from sglang.srt.mem_cache.storage.nixl.nixl_utils import (
    NixlBackendConfig,
    NixlBackendSelection,
    NixlFileManager,
    host_page_align,
)
from sglang.test.test_utils import CustomTestCase

_UTILS_LOGGER = "sglang.srt.mem_cache.storage.nixl.nixl_utils"
_PAGE_BYTES = 4096

# SGLang-only keys and a value that differs from the built-in default, so a
# dropped promotion is visible in the parsed config.
_SGLANG_KEYS = {
    "use_direct_io": False,
    "l3_cleaner_enabled": False,
    "l3_cleaner_high_watermark": 85,
    "l3_cleaner_low_watermark": 75,
}


class TestNixlBackendInitParams(CustomTestCase):
    def test_initparams_keep_lowercase_booleans(self):
        """JSON booleans must reach NIXL lowercase; NIXL < 1.3.0 plugins match
        case-sensitively and silently ignore ``"True"``."""
        cfg = NixlBackendConfig(
            {
                "plugin": {
                    "posix": {
                        "active": True,
                        "use_uring": True,
                        "use_aio": False,
                        "num_threads": 4,
                        "bucket": "Cache",
                    }
                }
            }
        )

        self.assertEqual(
            cfg.get_backend_initparams("POSIX"),
            {
                "use_uring": "true",
                "use_aio": "false",
                "num_threads": "4",
                "bucket": "Cache",
            },
        )

    def test_only_the_bool_repr_of_a_string_value_is_folded(self):
        """An option value is an opaque case-sensitive string to NIXL, so folding
        every casing would corrupt a value that really is ``"TRUE"``.
        """
        cfg = NixlBackendConfig({"plugin": {"posix": {"secret_key": "TRUE"}}})

        self.assertEqual(cfg.get_backend_initparams("POSIX"), {"secret_key": "TRUE"})

    def test_folding_a_stringified_bool_is_reported(self):
        """Folding is a guess about a case-sensitive value, so it cannot be silent."""
        cfg = NixlBackendConfig({"plugin": {"posix": {"use_gds": "True"}}})

        with self.assertLogs(_UTILS_LOGGER, level="WARNING") as logs:
            initparams = cfg.get_backend_initparams("POSIX")

        self.assertEqual(initparams, {"use_gds": "true"})
        self.assertTrue(any("use_gds" in line for line in logs.output))

    def test_plugin_selector_is_not_forwarded_to_the_plugin(self):
        """``active`` picks the plugin for SGLang; no NIXL plugin declares it, so
        forwarding it passes create_backend an unknown option.
        """
        cfg = NixlBackendConfig({"plugin": {"posix": {"active": True}}})

        self.assertEqual(cfg.get_specified_plugin(), "POSIX")
        self.assertEqual(cfg.get_backend_initparams("POSIX"), {})

    def test_flat_form_initparams_are_normalized_too(self):
        """The flat form is the spelling for a single selected plugin and reaches
        the same NIXL create_backend call, so it needs the same normalization.
        """
        cfg = NixlBackendConfig({"use_uring": True, "num_threads": 4})

        self.assertEqual(
            cfg.get_backend_initparams("POSIX"),
            {"use_uring": "true", "num_threads": "4"},
        )

    def test_sglang_keys_nested_under_plugin_are_promoted(self):
        """SGLang-only keys are read from the top level, so nesting them the way
        the fully-qualified form nests plugin options left them at their defaults.
        """
        with self.assertLogs(_UTILS_LOGGER, level="WARNING") as logs:
            cfg = NixlBackendConfig(
                {"plugin": {"posix": {"active": True, **_SGLANG_KEYS}}}
            )

        cleaner = cfg.get_l3_cleaner_config()
        self.assertFalse(cfg.get_use_direct_io())
        self.assertFalse(cleaner["enabled"])
        self.assertEqual(cleaner["high_watermark"], 85.0)
        self.assertEqual(cleaner["low_watermark"], 75.0)
        self.assertEqual(cfg.get_backend_initparams("POSIX"), {})
        for key in _SGLANG_KEYS:
            self.assertTrue(
                any(key in line for line in logs.output),
                f"no warning names the misplaced key {key}",
            )

    def test_host_page_align_derives_the_stride_quietly(self):
        """host_page_align builds a config once per host pool only to derive the
        stride, so it must not repeat the warnings HiCacheNixl reports, while a
        promoted key still takes effect."""
        misplaced = {"plugin": {"posix": {"active": True, **_SGLANG_KEYS}}}
        for config in (misplaced, {"plugin": "posix"}, {"plugin": {"posix": "on"}}):
            with self.subTest(config=config):
                with self.assertNoLogs(_UTILS_LOGGER, level="WARNING"):
                    host_page_align(config)
                with self.assertLogs(_UTILS_LOGGER, level="WARNING"):
                    NixlBackendConfig(config).get_specified_plugin()
        # _SGLANG_KEYS turns O_DIRECT off, so no page padding is needed.
        self.assertEqual(host_page_align(misplaced), 1)

    def test_top_level_sglang_key_wins_over_nested(self):
        """Promotion must not override the supported top-level spelling."""
        with self.assertLogs(_UTILS_LOGGER, level="WARNING"):
            cfg = NixlBackendConfig(
                {
                    "plugin": {"posix": {"active": True, "use_direct_io": True}},
                    "use_direct_io": False,
                }
            )

        self.assertFalse(cfg.get_use_direct_io())

    def test_unselected_plugin_sglang_keys_are_not_promoted(self):
        """SGLang keys under a plugin that is not selected must not change the
        backend that runs; only the selected plugin's section is promoted."""
        with envs.SGLANG_HICACHE_NIXL_USE_DIRECT_IO.override(True):
            with self.assertLogs(_UTILS_LOGGER, level="WARNING") as logs:
                cfg = NixlBackendConfig(
                    {
                        "plugin": {
                            "posix": {"active": True},
                            "gds": {"active": False, "use_direct_io": False},
                        }
                    }
                )

            self.assertTrue(cfg.get_use_direct_io())
        self.assertNotIn("use_direct_io", cfg.config)
        self.assertTrue(any("not the selected one" in line for line in logs.output))

    def test_env_selected_plugin_sglang_keys_are_promoted(self):
        """With no plugin marked active, the section named by the env selector is
        the one that runs, so its SGLang keys are promoted."""
        with envs.SGLANG_HICACHE_NIXL_BACKEND_PLUGIN.override("GDS"):
            with self.assertLogs(_UTILS_LOGGER, level="WARNING"):
                cfg = NixlBackendConfig(
                    {
                        "plugin": {
                            "posix": {"use_direct_io": True},
                            "gds": {"use_direct_io": False},
                        }
                    }
                )

        self.assertFalse(cfg.get_use_direct_io())

    def test_wrongly_typed_nested_sglang_keys_are_not_promoted(self):
        """A mistyped nested SGLang key is ignored with a warning: it neither takes
        effect nor fails startup."""
        with envs.SGLANG_HICACHE_NIXL_USE_DIRECT_IO.override(True):
            with self.assertLogs(_UTILS_LOGGER, level="WARNING") as logs:
                cfg = NixlBackendConfig(
                    {
                        "plugin": {
                            "posix": {
                                "active": True,
                                "use_direct_io": "false",
                                "l3_cleaner_enabled": "true",
                                "l3_cleaner_high_watermark": "high",
                            }
                        }
                    }
                )

            self.assertTrue(cfg.get_use_direct_io())
        self.assertEqual(
            cfg.get_l3_cleaner_config(),
            {"enabled": True, "high_watermark": 80.0, "low_watermark": 70.0},
        )
        self.assertTrue(
            all("wrong type and is ignored" in line for line in logs.output)
        )

    def test_wrongly_typed_top_level_sglang_keys_are_rejected(self):
        """A string ``"false"`` for use_direct_io or a boolean watermark must raise,
        not be coerced into the opposite or a wrong value."""
        cfg = NixlBackendConfig({"use_direct_io": "false"})
        with self.assertRaisesRegex(ValueError, "use_direct_io must be a boolean"):
            cfg.get_use_direct_io()

        cfg = NixlBackendConfig({"l3_cleaner_high_watermark": True})
        with self.assertRaisesRegex(ValueError, "l3_cleaner_high_watermark"):
            cfg.get_l3_cleaner_config()

    def test_integer_booleans_keep_working(self):
        """0/1 already disabled/enabled use_direct_io under the old bool() parse, so
        rejecting them would turn a working config into a startup failure."""
        self.assertFalse(NixlBackendConfig({"use_direct_io": 0}).get_use_direct_io())
        self.assertTrue(NixlBackendConfig({"use_direct_io": 1}).get_use_direct_io())

        # Only 0/1 are unambiguous; 2 was never a boolean the user could mean.
        with self.assertRaisesRegex(ValueError, "use_direct_io must be a boolean"):
            NixlBackendConfig({"use_direct_io": 2}).get_use_direct_io()

    def test_promotion_leaves_the_caller_extra_config_untouched(self):
        """extra_config is shared server-wide; promoting into it would make the
        parse order of two backends observable.
        """
        extra_config = {"plugin": {"posix": {"active": True, "use_direct_io": False}}}

        with self.assertLogs(_UTILS_LOGGER, level="WARNING"):
            NixlBackendConfig(extra_config)

        self.assertEqual(
            extra_config,
            {"plugin": {"posix": {"active": True, "use_direct_io": False}}},
        )

    def test_plugin_section_without_an_active_plugin_uses_the_env_selector(self):
        """A plugin section with no active plugin, or that is not a mapping, must fall
        back to the env selector instead of raising at startup. Only the malformed
        forms warn: a section with no active entry is the documented fallback, and
        startup resolves the plugin several times per rank."""
        for plugin, malformed in (
            ({}, False),
            ({"posix": {}}, False),
            ("posix", True),
            ({"posix": "active"}, True),
            ([{"posix": {}}], True),
        ):
            with self.subTest(plugin=plugin):
                cfg = NixlBackendConfig({"plugin": plugin})
                # The scan for misplaced keys must pass a malformed section through.
                self.assertEqual(cfg.config["plugin"], plugin)

                with envs.SGLANG_HICACHE_NIXL_BACKEND_PLUGIN.override("POSIX"):
                    logs = (
                        self.assertLogs(_UTILS_LOGGER, level="WARNING")
                        if malformed
                        else self.assertNoLogs(_UTILS_LOGGER, level="WARNING")
                    )
                    with logs:
                        self.assertEqual(cfg.get_specified_plugin(), "POSIX")
                # Top-level keys are not init params for a fully-qualified config, so
                # the malformed section leaves the plugin with its own defaults.
                self.assertEqual(cfg.get_backend_initparams("POSIX"), {})


@unittest.skipUnless(hasattr(os, "O_DIRECT"), "O_DIRECT not available on this platform")
class TestNixlDirectIOProbe(CustomTestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_nixl_direct_io_probe_")
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        self._require_direct_io_filesystem()
        self.file_manager = NixlFileManager(self.test_dir, use_direct_io=True)

    def _aligned_buffer(self, size: int = _PAGE_BYTES) -> int:
        """Return the address of an anonymous mapping, which is page-aligned."""
        buf = mmap.mmap(-1, size)
        self.addCleanup(buf.close)
        return ctypes.addressof(ctypes.c_char.from_buffer(buf))

    def _require_direct_io_filesystem(self) -> None:
        """Skip when the temp filesystem rejects O_DIRECT; checked with raw syscalls,
        not the code under test."""
        addr = self._aligned_buffer()
        path = os.path.join(self.test_dir, "fs_support_probe")
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
        except OSError as e:
            self.skipTest(f"{self.test_dir} rejects O_DIRECT opens: {e}")
        try:
            written = os.pwrite(fd, (ctypes.c_char * _PAGE_BYTES).from_address(addr), 0)
        except OSError as e:
            self.skipTest(f"{self.test_dir} rejects O_DIRECT writes: {e}")
        finally:
            os.close(fd)
            os.unlink(path)
        if written != _PAGE_BYTES:
            self.skipTest(f"{self.test_dir} short-wrote an O_DIRECT page")

    def _leftover_files(self, directory: str) -> list:
        return [
            name
            for name in os.listdir(directory)
            if not os.path.isdir(os.path.join(directory, name))
        ]

    def test_probe_reports_source_buffer_o_direct_rejects(self):
        """O_DIRECT pins its source buffer with get_user_pages(), which returns
        EFAULT for some page-aligned allocations; only a write attempt detects it.
        """
        # 0x1000 is page-aligned but below vm.mmap_min_addr (0x10000 by default),
        # so it is unmapped and returns the same EFAULT as an XPU pinned host page.
        error = self.file_manager.direct_io_error(0x1000, _PAGE_BYTES)

        self.assertIsNotNone(error)
        self.assertIn(f"errno {errno.EFAULT}", error)
        self.assertEqual(self._leftover_files(self.test_dir), [])

    def test_probe_keeps_o_direct_on_a_disk_error(self):
        """A full or flaky disk at startup says nothing about the buffer, so it must
        not switch the whole process to buffered I/O for its lifetime.
        """
        for code in (errno.ENOSPC, errno.EIO):
            with self.subTest(errno=errno.errorcode[code]):
                with (
                    mock.patch.object(
                        nixl_utils.os, "pwrite", side_effect=OSError(code, "disk")
                    ),
                    self.assertLogs(_UTILS_LOGGER, level="WARNING"),
                ):
                    error = self.file_manager.direct_io_error(
                        self._aligned_buffer(), _PAGE_BYTES
                    )

                self.assertIsNone(error)
                self.assertEqual(self._leftover_files(self.test_dir), [])

    def test_probe_rejects_on_einval(self):
        """EINVAL is how O_DIRECT rejects a buffer it cannot use, so it must still
        disable O_DIRECT; a filter that only kept EFAULT would miss it.
        """
        with mock.patch.object(
            nixl_utils.os, "pwrite", side_effect=OSError(errno.EINVAL, "invalid")
        ):
            error = self.file_manager.direct_io_error(
                self._aligned_buffer(), _PAGE_BYTES
            )

        self.assertIsNotNone(error)
        self.assertIn(f"errno {errno.EINVAL}", error)

    def test_probe_accepts_page_aligned_host_buffer(self):
        """A probe that always failed would silently disable O_DIRECT everywhere."""
        self.assertIsNone(
            self.file_manager.direct_io_error(self._aligned_buffer(), _PAGE_BYTES)
        )
        # The L3 cleaner only walks bucket directories, so a scratch file left in
        # a base directory is never reclaimed.
        self.assertEqual(self._leftover_files(self.test_dir), [])

    def test_probe_checks_every_base_directory(self):
        """Base directories are separate mounts, so a later one that rejects O_DIRECT
        must be caught even when the first is usable."""
        unsupported = os.path.join(self.test_dir, "unsupported")
        os.mkdir(unsupported)
        self.file_manager.base_dirs.append(unsupported)
        open_probe_file = self.file_manager._open_probe_file

        def reject_unsupported(base):
            if base == unsupported:
                raise OSError(errno.EINVAL, "Invalid argument")
            return open_probe_file(base)

        with mock.patch.object(
            self.file_manager, "_open_probe_file", side_effect=reject_unsupported
        ):
            error = self.file_manager.direct_io_error(
                self._aligned_buffer(), _PAGE_BYTES
            )

        self.assertIsNotNone(error)
        self.assertIn("unsupported", error)
        self.assertIn(f"errno {errno.EINVAL}", error)

    def test_probe_keeps_o_direct_when_the_scratch_open_fails_transiently(self):
        """A full disk or an fd-tight startup says nothing about O_DIRECT, so a
        failed probe open must not switch the process to buffered I/O for good.
        """
        for code in (errno.ENOSPC, errno.EMFILE):
            with self.subTest(errno=errno.errorcode[code]):
                with (
                    mock.patch.object(
                        self.file_manager,
                        "_open_probe_file",
                        side_effect=OSError(code, "transient"),
                    ),
                    self.assertLogs(_UTILS_LOGGER, level="WARNING"),
                ):
                    error = self.file_manager.direct_io_error(
                        self._aligned_buffer(), _PAGE_BYTES
                    )

                self.assertIsNone(error)

    def test_probe_file_has_no_directory_entry_while_open(self):
        """A SIGKILL between open and unlink must not leave a file the L3 cleaner
        never reclaims, so the probe file has no directory entry at any point.
        """
        for tmpfile in (nixl_utils._O_TMPFILE, 0):
            with self.subTest(o_tmpfile=bool(tmpfile)):
                with mock.patch.object(nixl_utils, "_O_TMPFILE", tmpfile):
                    fd = self.file_manager._open_probe_file(self.test_dir)
                    try:
                        self.assertEqual(self._leftover_files(self.test_dir), [])
                    finally:
                        os.close(fd)

    def test_probe_falls_back_to_a_named_file_without_o_tmpfile(self):
        """O_TMPFILE is Linux 3.11+ and not on every filesystem; the probe still
        has to answer, and still has to clean up after itself.
        """
        with mock.patch.object(nixl_utils, "_O_TMPFILE", 0):
            self.assertIsNone(
                self.file_manager.direct_io_error(self._aligned_buffer(), _PAGE_BYTES)
            )
        self.assertEqual(self._leftover_files(self.test_dir), [])

    def test_probe_reports_platforms_without_o_direct(self):
        """On a platform where the flag does not exist the probe cannot open
        anything, so it must report that instead of claiming O_DIRECT works.
        """
        with mock.patch.object(nixl_utils, "_O_DIRECT", 0):
            error = self.file_manager.direct_io_error(
                self._aligned_buffer(), _PAGE_BYTES
            )

        self.assertIsNotNone(error)
        self.assertIn("not available", error)

    def _read_only_buffer(self) -> int:
        """A page-aligned page mapped read-only: a valid O_DIRECT write source that
        cannot receive an O_DIRECT read."""
        addr = self._aligned_buffer()
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        if libc.mprotect(addr, _PAGE_BYTES, mmap.PROT_READ) != 0:
            self.skipTest(f"mprotect failed: errno {ctypes.get_errno()}")
        # Restore before the mapping is closed; addCleanup runs in LIFO order.
        self.addCleanup(
            libc.mprotect, addr, _PAGE_BYTES, mmap.PROT_READ | mmap.PROT_WRITE
        )
        return addr

    def test_read_probe_rejects_a_buffer_that_only_fails_reads(self):
        """A read pins its destination for writing, so a buffer can pass the write
        probe and still fault every tier-3 read; only a read attempt detects it.
        """
        addr = self._read_only_buffer()

        self.assertIsNone(self.file_manager.direct_io_error(addr, _PAGE_BYTES))
        error = self.file_manager.direct_read_error(addr, _PAGE_BYTES)

        self.assertIsNotNone(error)
        self.assertIn("read", error)
        self.assertIn(f"errno {errno.EFAULT}", error)
        self.assertEqual(self._leftover_files(self.test_dir), [])

    def test_read_probe_accepts_page_aligned_host_buffer(self):
        """A read probe that always failed would silently disable O_DIRECT everywhere."""
        self.assertIsNone(
            self.file_manager.direct_read_error(self._aligned_buffer(), _PAGE_BYTES)
        )
        self.assertEqual(self._leftover_files(self.test_dir), [])

    def test_read_probe_classifies_errors_like_the_write_probe(self):
        """EINVAL condemns O_DIRECT for reads too, while a disk error at startup
        says nothing about the buffer and must keep O_DIRECT."""
        cases = {errno.EINVAL: False, errno.EIO: True, errno.ENOSPC: True}
        for code, keeps_direct_io in cases.items():
            with self.subTest(errno=errno.errorcode[code]):
                with mock.patch.object(
                    nixl_utils.os, "preadv", side_effect=OSError(code, "read")
                ):
                    error = self.file_manager.direct_read_error(
                        self._aligned_buffer(), _PAGE_BYTES
                    )

                if keeps_direct_io:
                    self.assertIsNone(error)
                else:
                    self.assertIn(f"errno {code}", error)
                self.assertEqual(self._leftover_files(self.test_dir), [])

    def test_disable_direct_io_applies_to_later_opens(self):
        """The fallback has to reach files opened after the probe, not just the flag."""
        path = self.file_manager.get_file_path("page-123")
        fd = self.file_manager.open_file(path, create=True)
        try:
            # Without this the assertion below also passes on a manager that never
            # sets O_DIRECT in the first place.
            self.assertTrue(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT)
        finally:
            os.close(fd)

        self.file_manager.disable_direct_io("probe failed")

        fd = self.file_manager.open_file(path, create=True)
        try:
            self.assertFalse(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT)
        finally:
            os.close(fd)


class TestNixlBufferedIOProbe(CustomTestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_nixl_buffered_io_probe_")
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        self.file_manager = NixlFileManager(self.test_dir, use_direct_io=False)

    def test_writable_directories_pass_and_leave_nothing_behind(self):
        """A probe that always raised would refuse every storage directory."""
        self.file_manager.check_buffered_io()

        buckets = {
            os.path.basename(d) for d in self.file_manager._bucket_dirs(self.test_dir)
        }
        self.assertEqual(set(os.listdir(self.test_dir)) - buckets, set())

    def test_unwritable_base_directory_fails_startup(self):
        """Buffered I/O is the last fallback, so a permission or read-only error
        must stop startup rather than leave a tier that drops every write."""
        for code in (errno.EACCES, errno.EPERM, errno.EROFS):
            with self.subTest(errno=errno.errorcode[code]):
                with mock.patch.object(
                    self.file_manager,
                    "_open_probe_file",
                    side_effect=OSError(code, os.strerror(code)),
                ):
                    with self.assertRaisesRegex(RuntimeError, re.escape(self.test_dir)):
                        self.file_manager.check_buffered_io()

    def test_transient_write_error_only_warns(self):
        """A full or flaky disk at startup may clear up, so it must not refuse to
        start the way a permission error does."""
        with (
            mock.patch.object(
                nixl_utils.os, "pwrite", side_effect=OSError(errno.ENOSPC, "full")
            ),
            self.assertLogs(_UTILS_LOGGER, level="WARNING"),
        ):
            self.file_manager.check_buffered_io()

    def test_unwritable_bucket_directory_fails_startup(self):
        """Data files live in bucket dirs, which can be left over from another
        user's run, so a writable base dir alone does not make the tier usable."""
        bucket_dir = self.file_manager._bucket_dirs(self.test_dir)[-1]
        access = os.access

        with mock.patch.object(
            nixl_utils.os,
            "access",
            side_effect=lambda path, mode, **kw: (
                path != bucket_dir and access(path, mode, **kw)
            ),
        ) as checked:
            with self.assertRaisesRegex(RuntimeError, re.escape(bucket_dir)):
                self.file_manager.check_buffered_io()
        # Opens run as the effective uid; checking the real uid misjudges setuid and
        # capability-raised processes.
        if os.access in os.supports_effective_ids:
            self.assertTrue(checked.call_args.kwargs["effective_ids"])


_HICACHE_NIXL_MODULE = "sglang.srt.mem_cache.storage.nixl.hicache_nixl"


class _FakeNixlBindAgent:
    def __init__(self, available_plugins):
        self._available_plugins = list(available_plugins)

    def getAvailPlugins(self):
        return list(self._available_plugins)


class _FakeNixlAgent:
    def __init__(self, name, config):
        self.name = name
        self.config = config
        self.agent = None
        self.plugin_list = []
        self.created_backends = []
        self.registered_memories = []

    def get_plugin_list(self):
        return list(self.plugin_list)

    def create_backend(self, backend_name, initparams):
        self.created_backends.append((backend_name, dict(initparams)))

    def get_reg_descs(self, items, mem_type):
        return (list(items), mem_type)

    def register_memory(self, reg_descs):
        self.registered_memories.append(reg_descs)
        return reg_descs

    def deregister_memory(self, reg):
        pass


class TestHiCacheNixlStartupFileProbe(CustomTestCase):
    """CPU unit tests for HiCacheNixl startup file-manager and write-probe gating."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_hicache_nixl_startup_")
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        self.hicache_nixl_mod = self._load_hicache_nixl()

    def _load_hicache_nixl(self):
        existing = sys.modules.get(_HICACHE_NIXL_MODULE)
        if existing is not None:
            return existing
        try:
            return importlib.import_module(_HICACHE_NIXL_MODULE)
        except ImportError:
            pass

        pkg = importlib.import_module("sglang.srt.mem_cache.storage.nixl")
        had_attr = hasattr(pkg, "hicache_nixl")
        old_attr = getattr(pkg, "hicache_nixl", None)
        saved_modules = {
            name: sys.modules.get(name)
            for name in ("nixl", "nixl._api", _HICACHE_NIXL_MODULE)
        }

        nixl_pkg = types.ModuleType("nixl")
        nixl_api = types.ModuleType("nixl._api")
        nixl_api.nixl_agent = object()
        nixl_api.nixl_agent_config = object()
        nixl_api.nixlBind = object()
        nixl_pkg._api = nixl_api
        sys.modules["nixl"] = nixl_pkg
        sys.modules["nixl._api"] = nixl_api

        def _restore():
            for name, mod in saved_modules.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod
            if had_attr:
                setattr(pkg, "hicache_nixl", old_attr)
            elif hasattr(pkg, "hicache_nixl"):
                delattr(pkg, "hicache_nixl")

        self.addCleanup(_restore)
        return importlib.import_module(_HICACHE_NIXL_MODULE)

    def _make_storage_config(self, extra_config=None) -> HiCacheStorageConfig:
        return HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name="test_model",
            extra_config=extra_config,
        )

    def _make_hicache(
        self,
        available_plugins,
        *,
        storage_dir: str,
        plugin_env: str = "auto",
        extra_config=None,
        use_direct_io_env: bool = True,
        aws_bucket: str = "test-bucket",
    ):
        fake_bind = SimpleNamespace(
            NIXL_THREAD_SYNC_RW=1,
            NIXL_THREAD_SYNC_STRICT=2,
            nixlAgentConfig=lambda: SimpleNamespace(),
            nixlAgent=lambda name, cfg: _FakeNixlBindAgent(available_plugins),
        )

        def fake_agent_config(backends=None):
            return SimpleNamespace(
                enable_pthread=False,
                enable_listen=False,
                port=0,
                capture_telemetry=False,
            )

        with (
            envs.SGLANG_HICACHE_NIXL_BACKEND_PLUGIN.override(plugin_env),
            envs.SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR.override(storage_dir),
            envs.SGLANG_HICACHE_NIXL_USE_DIRECT_IO.override(use_direct_io_env),
            mock.patch.dict(os.environ, {"AWS_DEFAULT_BUCKET": aws_bucket}),
            mock.patch.object(self.hicache_nixl_mod, "nixl_agent", _FakeNixlAgent),
            mock.patch.object(
                self.hicache_nixl_mod, "nixl_agent_config", fake_agent_config
            ),
            mock.patch.object(self.hicache_nixl_mod, "nixlBind", fake_bind),
            mock.patch.object(self.hicache_nixl_mod, "pin_aiter_hip_runtime"),
        ):
            hicache = self.hicache_nixl_mod.HiCacheNixl(
                storage_config=self._make_storage_config(extra_config),
                file_path=storage_dir,
            )
        self.addCleanup(hicache.close)
        return hicache

    def _populate_bucket_dirs(self, base_dir: str) -> None:
        os.makedirs(base_dir, exist_ok=True)
        for bucket_dir in NixlFileManager._bucket_dirs(base_dir):
            os.makedirs(bucket_dir, exist_ok=True)

    def test_unwritable_dir_auto_obj_skips_probe_and_auto_file_fails(self):
        """On the same unwritable directory, auto->OBJ starts without probing local
        disk while auto->FILE still probes and raises the buffered-write error."""
        unwritable_dir = os.path.join(self.test_dir, "ro_with_buckets")
        self._populate_bucket_dirs(unwritable_dir)

        for code in (errno.EACCES, errno.EROFS):
            with self.subTest(errno=errno.errorcode[code]):
                with (
                    mock.patch.object(
                        NixlFileManager,
                        "_open_probe_file",
                        side_effect=OSError(code, os.strerror(code)),
                    ),
                    mock.patch.object(
                        NixlFileManager,
                        "check_buffered_io",
                        autospec=True,
                        wraps=NixlFileManager.check_buffered_io,
                    ) as probe_spy,
                ):
                    hicache = self._make_hicache(
                        ["OBJ"], storage_dir=unwritable_dir, plugin_env="auto"
                    )
                    self.assertEqual(hicache.backend_selector.backend_name, "OBJ")
                    self.assertEqual(hicache.backend_selector.mem_type, "OBJ")
                    self.assertIsNone(hicache.file_manager)
                    self.assertIsNone(hicache.registry.file_manager)
                    self.assertFalse(hicache.needs_page_alignment)
                    self.assertIsNone(hicache._l3_cleaner)
                    self.assertEqual(probe_spy.call_count, 0)

                    with self.assertRaisesRegex(
                        RuntimeError,
                        rf"{re.escape(unwritable_dir)}.*cannot take a buffered write",
                    ):
                        self._make_hicache(
                            ["POSIX"], storage_dir=unwritable_dir, plugin_env="auto"
                        )
                    self.assertEqual(probe_spy.call_count, 1)

    def test_unwritable_dir_explicit_obj_and_explicit_file(self):
        """Explicit OBJ skips the file write probe while explicit FILE still fails."""
        unwritable_dir = os.path.join(self.test_dir, "ro_explicit")
        self._populate_bucket_dirs(unwritable_dir)

        with (
            mock.patch.object(
                NixlFileManager,
                "_open_probe_file",
                side_effect=OSError(errno.EROFS, os.strerror(errno.EROFS)),
            ),
            mock.patch.object(
                NixlFileManager,
                "check_buffered_io",
                autospec=True,
                wraps=NixlFileManager.check_buffered_io,
            ) as probe_spy,
        ):
            for mode, extra_config, plugin_env in (
                (
                    "config",
                    {"plugin": {"obj": {"active": True, "bucket": "b"}}},
                    "auto",
                ),
                ("env", None, "OBJ"),
            ):
                with self.subTest(explicit_obj=mode):
                    hicache = self._make_hicache(
                        ["POSIX", "OBJ"],
                        storage_dir=unwritable_dir,
                        plugin_env=plugin_env,
                        extra_config=extra_config,
                    )
                    self.assertEqual(hicache.backend_selector.backend_name, "OBJ")
                    self.assertEqual(hicache.backend_selector.mem_type, "OBJ")
                    self.assertIsNone(hicache.file_manager)
                    self.assertFalse(hicache.needs_page_alignment)
                    self.assertIsNone(hicache._l3_cleaner)
            self.assertEqual(probe_spy.call_count, 0)

            for idx, (mode, extra_config, plugin_env) in enumerate(
                (
                    ("config", {"plugin": {"posix": {"active": True}}}, "auto"),
                    ("env", None, "POSIX"),
                ),
                start=1,
            ):
                with self.subTest(explicit_file=mode):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        rf"{re.escape(unwritable_dir)}.*cannot take a buffered write",
                    ):
                        self._make_hicache(
                            ["POSIX", "OBJ"],
                            storage_dir=unwritable_dir,
                            plugin_env=plugin_env,
                            extra_config=extra_config,
                        )
                    self.assertEqual(probe_spy.call_count, idx)

    def test_empty_unwritable_dir_auto_obj_never_creates_file_manager(self):
        """An empty read-only directory without pre-created buckets must not block
        auto->OBJ or explicit OBJ, because NixlFileManager is never instantiated."""
        ro_dir = os.path.join(self.test_dir, "empty_ro")
        os.makedirs(ro_dir)

        with (
            mock.patch.object(
                nixl_utils.os,
                "makedirs",
                side_effect=PermissionError(errno.EACCES, "Permission denied", ro_dir),
            ) as makedirs_mock,
            mock.patch.object(
                NixlFileManager,
                "check_buffered_io",
                autospec=True,
                wraps=NixlFileManager.check_buffered_io,
            ) as probe_spy,
        ):
            for label, plugins, plugin_env in (
                ("auto->OBJ", ["OBJ"], "auto"),
                ("explicit OBJ", ["POSIX", "OBJ"], "OBJ"),
            ):
                with self.subTest(case=label):
                    hicache = self._make_hicache(
                        plugins, storage_dir=ro_dir, plugin_env=plugin_env
                    )
                    self.assertIsNone(hicache.file_manager)
                    self.assertFalse(hicache.needs_page_alignment)
            self.assertEqual(makedirs_mock.call_count, 0)
            self.assertEqual(probe_spy.call_count, 0)
            self.assertEqual(os.listdir(ro_dir), [])

            for label, plugins, plugin_env in (
                ("auto->FILE", ["POSIX"], "auto"),
                ("explicit FILE", ["POSIX"], "POSIX"),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(PermissionError):
                        self._make_hicache(
                            plugins, storage_dir=ro_dir, plugin_env=plugin_env
                        )

    @unittest.skipIf(os.geteuid() == 0, "root bypasses directory write permissions")
    def test_real_readonly_directory_permissions(self):
        """Real 0o555 filesystem permissions: auto->OBJ starts on both empty and
        bucket-populated read-only dirs, while auto->FILE fails on both."""
        populated_ro = os.path.join(self.test_dir, "real_populated_ro")
        self._populate_bucket_dirs(populated_ro)
        empty_ro = os.path.join(self.test_dir, "real_empty_ro")
        os.makedirs(empty_ro)

        for path in (populated_ro, empty_ro):
            os.chmod(path, 0o555)
            self.addCleanup(os.chmod, path, 0o755)

        with mock.patch.object(
            NixlFileManager,
            "check_buffered_io",
            autospec=True,
            wraps=NixlFileManager.check_buffered_io,
        ) as probe_spy:
            hicache_pop = self._make_hicache(
                ["OBJ"], storage_dir=populated_ro, plugin_env="auto"
            )
            hicache_empty = self._make_hicache(
                ["OBJ"], storage_dir=empty_ro, plugin_env="auto"
            )
            self.assertIsNone(hicache_pop.file_manager)
            self.assertIsNone(hicache_empty.file_manager)
            self.assertEqual(os.listdir(empty_ro), [])
            self.assertEqual(probe_spy.call_count, 0)

            with self.assertRaisesRegex(
                RuntimeError,
                rf"{re.escape(populated_ro)}.*cannot take a buffered write",
            ):
                self._make_hicache(
                    ["POSIX"], storage_dir=populated_ro, plugin_env="auto"
                )
            self.assertEqual(probe_spy.call_count, 1)

            with self.assertRaises(PermissionError):
                self._make_hicache(["POSIX"], storage_dir=empty_ro, plugin_env="auto")

    def test_writable_dir_all_selection_paths_and_file_plugins(self):
        """All four selection paths behave consistently on writable directories,
        including every FILE backend plugin and O_DIRECT flag combination."""
        # OBJ paths never create local bucket dirs or run check_buffered_io.
        for label, plugins, plugin_env, extra_config in (
            ("auto->OBJ", ["OBJ"], "auto", None),
            (
                "explicit OBJ",
                ["POSIX", "OBJ"],
                "auto",
                {"plugin": {"obj": {"active": True, "bucket": "b"}}},
            ),
        ):
            with self.subTest(case=label):
                target_dir = os.path.join(self.test_dir, f"writable_{label}")
                os.makedirs(target_dir)
                with mock.patch.object(
                    NixlFileManager,
                    "check_buffered_io",
                    autospec=True,
                    wraps=NixlFileManager.check_buffered_io,
                ) as probe_spy:
                    hicache = self._make_hicache(
                        plugins,
                        storage_dir=target_dir,
                        plugin_env=plugin_env,
                        extra_config=extra_config,
                        use_direct_io_env=True,
                    )
                self.assertEqual(hicache.backend_selector.mem_type, "OBJ")
                self.assertIsNone(hicache.file_manager)
                self.assertIsNone(hicache.registry.file_manager)
                self.assertFalse(hicache.needs_page_alignment)
                self.assertIsNone(hicache._l3_cleaner)
                self.assertEqual(probe_spy.call_count, 0)
                self.assertEqual(os.listdir(target_dir), [])

        # FILE paths (both auto->FILE and explicit FILE) create file_manager, run
        # check_buffered_io after create_backend, and wire use_direct_io/alignment.
        for plugin_name in NixlBackendSelection.FILE_PLUGINS:
            for mode in ("auto", "explicit"):
                for use_direct_io in (True, False):
                    with self.subTest(
                        plugin=plugin_name, mode=mode, use_direct_io=use_direct_io
                    ):
                        target_dir = os.path.join(
                            self.test_dir,
                            f"writable_{plugin_name}_{mode}_{int(use_direct_io)}",
                        )
                        events = []
                        orig_create = NixlBackendSelection.create_backend
                        orig_probe = NixlFileManager.check_buffered_io

                        def tracked_create(sel, agent):
                            events.append("create_backend")
                            return orig_create(sel, agent)

                        def tracked_probe(fm):
                            events.append("check_buffered_io")
                            return orig_probe(fm)

                        with (
                            mock.patch.object(
                                NixlBackendSelection,
                                "create_backend",
                                autospec=True,
                                side_effect=tracked_create,
                            ),
                            mock.patch.object(
                                NixlFileManager,
                                "check_buffered_io",
                                autospec=True,
                                side_effect=tracked_probe,
                            ),
                        ):
                            hicache = self._make_hicache(
                                [plugin_name, "OBJ"],
                                storage_dir=target_dir,
                                plugin_env="auto" if mode == "auto" else plugin_name,
                                extra_config={
                                    "use_direct_io": use_direct_io,
                                    "l3_cleaner_enabled": False,
                                },
                            )
                        self.assertEqual(
                            events, ["create_backend", "check_buffered_io"]
                        )
                        self.assertEqual(
                            hicache.backend_selector.backend_name, plugin_name
                        )
                        self.assertEqual(hicache.backend_selector.mem_type, "FILE")
                        self.assertIsNotNone(hicache.file_manager)
                        self.assertIs(
                            hicache.registry.file_manager, hicache.file_manager
                        )
                        self.assertEqual(
                            hicache.file_manager.use_direct_io, use_direct_io
                        )
                        self.assertEqual(hicache.needs_page_alignment, use_direct_io)

    def test_failed_backend_creation_does_not_probe_or_create_dirs(self):
        """If create_backend fails, startup raises before touching storage dirs."""
        target_dir = os.path.join(self.test_dir, "unused_on_failure")
        with mock.patch.object(
            NixlFileManager,
            "check_buffered_io",
            autospec=True,
            wraps=NixlFileManager.check_buffered_io,
        ) as probe_spy:
            with self.assertRaisesRegex(RuntimeError, "Failed to create NIXL backend"):
                self._make_hicache([], storage_dir=target_dir, plugin_env="auto")
        self.assertEqual(probe_spy.call_count, 0)
        self.assertFalse(os.path.exists(target_dir))

    def test_auto_obj_registers_host_pool_without_file_manager_or_o_direct(self):
        """auto->OBJ with default use_direct_io=True must leave needs_page_alignment
        False so pool registration never probes a None file_manager."""
        target_dir = os.path.join(self.test_dir, "auto_obj_register")
        hicache = self._make_hicache(
            ["OBJ"],
            storage_dir=target_dir,
            plugin_env="auto",
            use_direct_io_env=True,
        )
        zero_copy_pool = SimpleNamespace(
            layout="page_first",
            pin_memory=False,
            kv_buffer=torch.zeros((2, 4, 2, 2, 4), dtype=torch.float32),
            is_stride_page_aligned=lambda _=4096: False,
        )
        hicache.register_mem_pool_host(zero_copy_pool)
        self.assertTrue(hicache.is_zero_copy)
        self.assertIsNone(hicache.file_manager)
        self.assertFalse(hicache.needs_page_alignment)

        with mock.patch.object(
            self.hicache_nixl_mod,
            "alloc_mmap",
            side_effect=lambda shape, dtype: torch.empty(shape, dtype=dtype),
        ):
            hicache.register_mem_pool_host(LogicalHostPool(size=8, page_size=2))
        self.assertEqual(hicache._bounce_page_bytes, 1)


if __name__ == "__main__":
    unittest.main()
