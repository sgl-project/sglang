"""Unit tests for the nixl_utils config parsing and O_DIRECT probe helpers."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import ctypes
import errno
import fcntl
import mmap
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

from sglang.srt.environ import envs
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


class _FakeNixlAgent:
    """Stands in for a real NIXL agent so backend selection can be tested without
    the NIXL library, MinIO, or an Infinia cluster installed."""

    def __init__(self, plugin_list):
        self.plugin_list = plugin_list
        self.created = None

    def get_plugin_list(self):
        return self.plugin_list

    def create_backend(self, backend_name, initparams):
        self.created = (backend_name, initparams)


class TestNixlBackendSelection(CustomTestCase):
    """OBJ and INFINIA are both object-based plugins, but only OBJ falls back to
    the AWS_DEFAULT_BUCKET env var; INFINIA is configured entirely through its
    own RED_* env vars / TOML section, so it must not require a bucket."""

    def setUp(self):
        os.environ.pop("AWS_DEFAULT_BUCKET", None)
        self.addCleanup(os.environ.pop, "AWS_DEFAULT_BUCKET", None)

    def test_auto_selects_infinia_when_no_file_or_obj_plugin_present(self):
        agent = _FakeNixlAgent(["INFINIA"])
        selection = NixlBackendSelection(plugin="auto")

        self.assertTrue(selection.create_backend(agent))

        self.assertEqual(selection.backend_name, "INFINIA")
        self.assertEqual(selection.mem_type, "OBJ")
        self.assertEqual(agent.created, ("INFINIA", {}))

    def test_auto_prefers_obj_over_infinia(self):
        agent = _FakeNixlAgent(["INFINIA", "OBJ"])
        os.environ["AWS_DEFAULT_BUCKET"] = "auto-bucket"
        selection = NixlBackendSelection(plugin="auto")

        self.assertTrue(selection.create_backend(agent))

        self.assertEqual(selection.backend_name, "OBJ")

    def test_infinia_does_not_require_bucket(self):
        """Unlike OBJ, selecting INFINIA must succeed with no bucket configured
        and must not inject a 'bucket' initparam."""
        agent = _FakeNixlAgent(["INFINIA"])
        selection = NixlBackendSelection(plugin="INFINIA")

        self.assertTrue(selection.create_backend(agent))

        self.assertNotIn("bucket", agent.created[1])

    def test_obj_without_bucket_env_fails(self):
        agent = _FakeNixlAgent(["OBJ"])
        selection = NixlBackendSelection(plugin="OBJ")

        self.assertFalse(selection.create_backend(agent))
        self.assertIsNone(agent.created)

    def test_obj_uses_bucket_env_fallback(self):
        os.environ["AWS_DEFAULT_BUCKET"] = "my-bucket"
        agent = _FakeNixlAgent(["OBJ"])
        selection = NixlBackendSelection(plugin="OBJ")

        self.assertTrue(selection.create_backend(agent))

        self.assertEqual(agent.created, ("OBJ", {"bucket": "my-bucket"}))


if __name__ == "__main__":
    unittest.main()
