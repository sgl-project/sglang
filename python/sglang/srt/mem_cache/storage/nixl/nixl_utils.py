import ctypes
import errno
import logging
import mmap
import os
import uuid
from typing import Optional

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.nixl.nixl_routing import (
    _BUCKET_MASK,
    BUCKET_HEX_CHARS,
    route_key,
)

logger = logging.getLogger(__name__)

# O_DIRECT needs each transfer's address and length in whole blocks. 4 KiB covers
# the logical block size of every filesystem in use (512 B or 4 KiB).
O_DIRECT_ALIGN_BYTES = 4096

# 0 when the platform has no O_DIRECT (macOS); patched in tests.
_O_DIRECT = getattr(os, "O_DIRECT", 0)
# 0 before Linux 3.11 and on non-Linux; patched in tests.
_O_TMPFILE = getattr(os, "O_TMPFILE", 0)
# EINVAL (rejected FS or buffer) and EFAULT (unpinnable buffer) condemn O_DIRECT;
# anything else (ENOSPC, EMFILE, EIO) is transient and must not disable it for good.
_DIRECT_IO_UNUSABLE_ERRNOS = frozenset({errno.EFAULT, errno.EINVAL})
# Buffered I/O is the last fallback, so these fail startup; others (ENOSPC, EIO)
# may clear up and only warn.
_BUFFERED_IO_FATAL_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})
_BUFFERED_PROBE_BYTES = 4096
# False where the platform cannot check against the effective uid (raises otherwise).
_ACCESS_EFFECTIVE_IDS = os.access in os.supports_effective_ids

# "active" is deliberately absent: it selects the plugin, so listing it would make
# promotion flag every valid config.
_SGLANG_NIXL_CONFIG_KEYS = {
    "use_direct_io",
    "l3_cleaner_enabled",
    "l3_cleaner_high_watermark",
    "l3_cleaner_low_watermark",
}
_SGLANG_NIXL_BOOL_KEYS = {"use_direct_io", "l3_cleaner_enabled"}

# No NIXL plugin declares it, so forwarding it to create_backend passes an unknown option.
_PLUGIN_SELECTOR_KEY = "active"


def _parse_sglang_value(key: str, value):
    # Strict because bool("false") is True: a lenient parse inverts what the user asked.
    if key in _SGLANG_NIXL_BOOL_KEYS:
        if isinstance(value, bool):
            return value
        # 0/1 is unambiguous, unlike a string, so rejecting it would only break
        # configs that already work.
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise ValueError(f"{key} must be a boolean, got {value!r}")
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {value!r}") from None


def _normalize_initparam(key: str, value) -> str:
    # NIXL < 1.3.0 matches boolean options case-sensitively and ignores "True"
    # (ai-dynamo/nixl#1595); lowercase is accepted by every version.
    # TODO: remove the "True"/"False" folding once NIXL 1.3.0 is widely installed.
    if isinstance(value, bool):
        return "true" if value else "false"
    # Only Python's bool repr is folded; any other casing is an opaque NIXL value.
    if value in ("True", "False"):
        logger.warning(
            "NIXL extra-config: %s is the string %r, which NIXL < 1.3.0 compares "
            "case-sensitively against its lowercase boolean options; sending %r "
            "instead. Write a JSON boolean to make this unambiguous.",
            key,
            value,
            value.lower(),
        )
        return value.lower()
    return str(value)


class NixlBackendConfig:
    """Handles NIXL backend configurations"""

    def __init__(self, config: Optional[dict[str, str]] = None, quiet: bool = False):
        """Initialize backend configuration.
        Args:
            config: configurations in a dictionary. This config comes from --hicache-storage-backend-extra-config

            config can be in two forms:
            1. fully qualified form (for all plugins, some of them are enabled, others not):
                {'plugin': { 'posix': {...}, 'gds': {...}, ...}}
            2. flat form (for a specific selected plugin), assuming all params apply to a selected plugin
                {'param1': 'value1', 'param2': 'value2', ...}
            quiet: log config problems at debug; for callers that only derive a
                value, so HiCacheNixl reports each problem once per rank.
        """
        self._warn = logger.debug if quiet else logger.warning
        # Copied so promoting a misplaced key cannot mutate the caller's extra_config.
        self.config = dict(config or {})
        self._promote_misplaced_sglang_keys()

    def _promote_misplaced_sglang_keys(self) -> None:
        plugins = self.config.get("plugin")
        if not isinstance(plugins, dict):
            return
        selected = self._selected_plugin_section(plugins)
        for plugin_name, plugin_config in plugins.items():
            if not isinstance(plugin_config, dict):
                continue
            for key in sorted(_SGLANG_NIXL_CONFIG_KEYS & plugin_config.keys()):
                value = plugin_config[key]
                if plugin_name != selected:
                    # An unselected plugin's options must not reach the backend that runs.
                    resolution = "that plugin is not the selected one, so it is ignored"
                elif key in self.config:
                    resolution = "the top-level value is used instead"
                elif not self._is_parseable(key, value):
                    # Unlike a top-level key, a mistyped nested one is ignored, not fatal;
                    # it never took effect, so raising would break configs that start.
                    resolution = (
                        f"its value {value!r} has the wrong type and is ignored"
                    )
                else:
                    resolution = "honoring it as a top-level option"
                    self.config[key] = value
                self._warn(
                    "NIXL extra-config: %s under plugin.%s is consumed by SGLang itself, "
                    "not by the NIXL plugin; %s. Move it to the top level of "
                    "--hicache-storage-backend-extra-config.",
                    key,
                    plugin_name,
                    resolution,
                )

    @staticmethod
    def _active_plugin_section(plugins: dict) -> Optional[str]:
        for name, section in plugins.items():
            if not isinstance(section, dict):
                continue
            if section.get(_PLUGIN_SELECTOR_KEY, False) in (True, "true", "True"):
                return name
        return None

    @classmethod
    def _selected_plugin_section(cls, plugins: dict) -> Optional[str]:
        active = cls._active_plugin_section(plugins)
        if active is not None:
            return active
        # "auto" resolves only at create_backend, so no section is known to be selected.
        env_plugin = envs.SGLANG_HICACHE_NIXL_BACKEND_PLUGIN.get().lower()
        return env_plugin if env_plugin in plugins else None

    def get_use_direct_io(self) -> bool:
        """Return True if O_DIRECT should be requested when opening files.

        Checks the top-level ``use_direct_io`` key in the long-form JSON config first,
        then falls back to the ``SGLANG_HICACHE_NIXL_USE_DIRECT_IO`` environment variable
        (default: enabled).
        """
        if "use_direct_io" in self.config:
            return _parse_sglang_value("use_direct_io", self.config["use_direct_io"])
        return envs.SGLANG_HICACHE_NIXL_USE_DIRECT_IO.get()

    def needs_page_alignment(self) -> bool:
        """Return True if transfers must be whole O_DIRECT blocks: O_DIRECT is on
        and the plugin opens files (OBJ plugins open none)."""
        return (
            self.get_use_direct_io()
            and self.get_specified_plugin() not in NixlBackendSelection.OBJ_PLUGINS
        )

    def get_l3_cleaner_config(self) -> dict:
        """Return typed NIXL FILE L3 cleaner options from top-level config."""
        config = {
            "enabled": True,
            "high_watermark": 80.0,
            "low_watermark": 70.0,
        }
        key_map = {
            "l3_cleaner_enabled": "enabled",
            "l3_cleaner_high_watermark": "high_watermark",
            "l3_cleaner_low_watermark": "low_watermark",
        }
        for raw_key, cleaner_key in key_map.items():
            if raw_key in self.config:
                config[cleaner_key] = _parse_sglang_value(raw_key, self.config[raw_key])
        return config

    @staticmethod
    def _is_parseable(key: str, value) -> bool:
        try:
            _parse_sglang_value(key, value)
        except ValueError:
            return False
        return True

    def get_specified_plugin(self) -> str:
        """decide which plugin to use: either config or SGLANG_HICACHE_NIXL_BACKEND_PLUGIN specifies the plugin, if not, use "auto" """

        plugins = self.config.get("plugin")
        if isinstance(plugins, dict):
            # fully qualified form: {'plugin': { 'posix': {...}, 'gds': {...}, ...}}
            # choose the FIRST active plugin
            active = self._active_plugin_section(plugins)
            if active is not None:
                return active.upper()
            malformed = sorted(k for k, v in plugins.items() if not isinstance(v, dict))
            if malformed:
                self._warn(
                    "NIXL extra-config: plugin section(s) %s are not mappings of "
                    "options; selecting the backend from "
                    "SGLANG_HICACHE_NIXL_BACKEND_PLUGIN instead.",
                    malformed,
                )
            else:
                # Documented fallback, and this runs several times per rank at startup.
                logger.debug(
                    "NIXL extra-config: no plugin under 'plugin' is marked active; "
                    "selecting the backend from SGLANG_HICACHE_NIXL_BACKEND_PLUGIN."
                )
        elif plugins is not None:
            self._warn(
                "NIXL extra-config: 'plugin' is a %s, not a mapping of plugin name "
                "to options; selecting the backend from "
                "SGLANG_HICACHE_NIXL_BACKEND_PLUGIN instead.",
                type(plugins).__name__,
            )

        return envs.SGLANG_HICACHE_NIXL_BACKEND_PLUGIN.get()

    def get_backend_initparams(self, backend_name) -> dict:
        """Get initialization parameters from config of NIXL backend for backend creation.
        Args:
            backend_name: a specific backend's name (already converted "auto" into a specific backend name)

        """

        initparams = {}

        # config can be in two forms:
        plugins = self.config.get("plugin")
        if plugins is not None:
            # fully qualified form: {'plugin': { 'posix': {...}, 'gds': {...}, ...}}
            config_data = {}
            if isinstance(plugins, dict):
                section = plugins.get(backend_name.lower())
                config_data = section if isinstance(section, dict) else {}
            if not config_data:
                logger.debug(
                    f"No specific config found for plugin {backend_name} in extra_config. Use default init params."
                )
        else:
            # flat form {'param1': 'value1', 'param2': 'value2', ...}
            config_data = self.config

        for key, value in config_data.items():
            # These keys are consumed by SGLang itself, not by NIXL plugins.
            if key in _SGLANG_NIXL_CONFIG_KEYS or key == _PLUGIN_SELECTOR_KEY:
                continue
            initparams[key] = _normalize_initparam(key, value)

        return initparams


def host_page_align(extra_config: Optional[dict]) -> int:
    """Bytes a host pool rounds each page's stride up to, so that HiCacheNixl can
    move its pages in place: O_DIRECT_ALIGN_BYTES under O_DIRECT or an explicit
    DOCA_MEMOS selection, otherwise 1."""
    config = NixlBackendConfig(extra_config, quiet=True)
    if (
        config.needs_page_alignment()
        or config.get_specified_plugin().upper() == "DOCA_MEMOS"
    ):
        return O_DIRECT_ALIGN_BYTES
    return 1


class NixlBackendSelection:
    """Handles NIXL backend selection and creation."""

    # Priority order for File-based plugins in case of auto selection
    FILE_PLUGINS = ["3FS", "POSIX", "GDS_MT", "GDS"]
    # Priority order for File-based plugins in case of auto selection (add more as needed)
    OBJ_PLUGINS = ["OBJ", "DOCA_MEMOS"]

    def __init__(
        self, plugin: str = "auto", nixlconfig: Optional[NixlBackendConfig] = None
    ):
        """Initialize backend selection.
        Args:
            plugin: Plugin to use (default "auto" selects best available).
                   Can be a file plugin (3FS, POSIX, GDS, GDS_MT) or
                   an object plugin (OBJ, DOCA_MEMOS).
        """
        self.plugin = plugin
        self.backend_name = None
        self.mem_type = None
        self.nixlconfig = nixlconfig

    def create_backend(self, agent) -> bool:
        """Create the appropriate NIXL backend based on configuration."""
        plugin_list = []
        initparams = {}
        try:
            plugin_list = agent.get_plugin_list()
            logger.debug(f"Available NIXL plugins: {plugin_list}")

            # Handle explicit plugin selection or auto priority
            if self.plugin == "auto":
                # Try all file plugins first
                for plugin in self.FILE_PLUGINS:
                    if plugin in plugin_list:
                        self.backend_name = plugin
                        break
                # If no file plugin found, try object plugins
                if not self.backend_name:
                    for plugin in self.OBJ_PLUGINS:
                        if plugin in plugin_list:
                            self.backend_name = plugin
                            break
            else:
                # Use explicitly requested plugin
                self.backend_name = self.plugin

            if self.backend_name not in plugin_list:
                logger.error(
                    f"Backend {self.backend_name} not available in plugins: {plugin_list}"
                )
                return False

            if self.backend_name == "DOCA_MEMOS":
                from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
                    HUGEPAGE_BYTES_2MB,
                    HUGEPAGE_MODE_REQUIRED,
                    hugepage_mode,
                    hugepage_size_requested,
                )

                hugepage_size = hugepage_size_requested()
                if (
                    hugepage_mode(hugepage_size) != HUGEPAGE_MODE_REQUIRED
                    or hugepage_size != HUGEPAGE_BYTES_2MB
                ):
                    logger.error(
                        "NIXL DOCA_MEMOS requires "
                        "SGLANG_HUGEPAGE_MODE=required, "
                        "SGLANG_HUGEPAGE_SIZE=2MB, and hugetlb-backed host pools."
                    )
                    return False

            # obtain initparams for the backend from the NIXL config
            initparams = (
                self.nixlconfig.get_backend_initparams(self.backend_name)
                if self.nixlconfig
                else {}
            )
            # Create backend and set memory type (S3 OBJ requires a bucket; DOCA_MEMOS does not)
            if self.backend_name == "OBJ" and "bucket" not in initparams:
                bucket = os.environ.get("AWS_DEFAULT_BUCKET")
                if not bucket:
                    logger.error(
                        "AWS_DEFAULT_BUCKET environment variable must be set for OBJ object storage"
                    )
                    return False

                initparams["bucket"] = bucket

            # create backend using initialization parameters
            agent.create_backend(self.backend_name, initparams)

            logger.info(
                f"NixlBackendSelection.create_backend: backend_name {self.backend_name} initparams keys {sorted(initparams)} supported plugins {plugin_list}"
            )

            self.mem_type = "OBJ" if self.backend_name in self.OBJ_PLUGINS else "FILE"
            logger.debug(
                f"Created NIXL backend: {self.backend_name} with memory type: {self.mem_type}"
            )
            return True

        except Exception as e:
            logger.error(
                f"Failed to create NIXL backend: {e}, backend_name {self.backend_name}, supported plugins {plugin_list} initparams keys {sorted(initparams)}"
            )
            return False


def _warn_inconclusive_probe(step: str, base: str, error: OSError) -> None:
    logger.warning(
        "NixlFileManager: O_DIRECT probe %s under %s failed with %s (errno %s), "
        "which does not show O_DIRECT is unusable; keeping O_DIRECT.",
        step,
        base,
        error.strerror,
        error.errno,
    )


def _probe_os_error(error: OSError, step: str, base: str, action: str) -> Optional[str]:
    """Why O_DIRECT is unusable, or None (after a warning) when ``error`` is transient."""
    if error.errno not in _DIRECT_IO_UNUSABLE_ERRNOS:
        _warn_inconclusive_probe(step=step, base=base, error=error)
        return None
    return f"{action} failed: {error.strerror} (errno {error.errno})"


class NixlFileManager:
    """Handles file system operations for NIXL."""

    def __init__(self, base_dir: "list[str] | str", use_direct_io: bool = True):
        """
        Initialize file manager.
        Args:
            base_dir: Base directory or ordered base directories for tensor files.
            use_direct_io: If True, open files with O_DIRECT (bypasses OS page cache).
                Falls back to buffered I/O with a warning when O_DIRECT is unavailable.
        """
        if isinstance(base_dir, str):
            self.base_dirs = [base_dir] if base_dir else []
        else:
            self.base_dirs = [d for d in base_dir if d]
        self.use_direct_io = use_direct_io
        self._created_bucket_dirs: set[str] = set()
        if not self.base_dirs:
            logger.debug(
                f"Initialized file manager without a base directory. Direct I/O: {use_direct_io}"
            )
        else:
            for base in self.base_dirs:
                os.makedirs(base, exist_ok=True)
            self.ensure_all_bucket_dirs()
            logger.debug(
                f"Initialized file manager with base directories: {self.base_dirs}. Direct I/O: {use_direct_io}"
            )

    # ``addr`` must be page-aligned and ``size`` a page multiple; None means usable.
    def direct_io_error(self, addr: int, size: int) -> Optional[str]:
        """Probe an O_DIRECT write sourced from ``addr``."""
        return self._direct_probe_error(self._direct_io_dir_error, addr, size)

    def direct_read_error(self, addr: int, size: int) -> Optional[str]:
        """Probe an O_DIRECT read into ``addr``; it overwrites ``size`` bytes there.

        A read pins the destination for writing, which a buffer can refuse even
        when it pins fine as a write source.
        """
        return self._direct_probe_error(self._direct_read_dir_error, addr, size)

    def _direct_probe_error(self, dir_probe, addr: int, size: int) -> Optional[str]:
        if not self.base_dirs:
            return None
        if not _O_DIRECT:
            return "O_DIRECT is not available on this platform"
        # Each base dir may be a separate mount that accepts or rejects O_DIRECT.
        for base in self.base_dirs:
            error = dir_probe(base, addr, size)
            if error is not None:
                return error
        return None

    def _open_probe_file(
        self, base: str, direct: bool = True, readable: bool = False
    ) -> int:
        direct_flag = _O_DIRECT if direct else 0
        access = os.O_RDWR if readable else os.O_WRONLY
        # The probe must leave nothing behind even on SIGKILL: the L3 cleaner only
        # walks bucket dirs, so a stray probe file in a base dir is never reclaimed.
        if _O_TMPFILE:
            try:
                return os.open(base, access | _O_TMPFILE | direct_flag, 0o644)
            except OSError:
                # Not every filesystem implements O_TMPFILE.
                pass
        path = os.path.join(base, f".io_probe.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        fd = os.open(path, access | os.O_CREAT | os.O_TRUNC | direct_flag, 0o644)
        try:
            # Unlink right away to mirror O_TMPFILE; the fd stays writable.
            os.unlink(path)
        except OSError:
            os.close(fd)
            raise
        return fd

    def check_buffered_io(self) -> None:
        """Raise if a base or bucket directory cannot take a buffered tier-3 write."""
        for base in self.base_dirs:
            self._check_buffered_write(base)
            for bucket_dir in self._bucket_dirs(base):
                # Data files live in bucket dirs, which may predate this process.
                # The opens run with the effective uid, which access() ignores by default.
                if not os.access(
                    bucket_dir, os.W_OK | os.X_OK, effective_ids=_ACCESS_EFFECTIVE_IDS
                ):
                    raise RuntimeError(
                        f"NIXL tier-3 bucket directory {bucket_dir} is not writable "
                        "by this process; fix its ownership or permissions."
                    )

    def _check_buffered_write(self, base: str) -> None:
        fd = None
        try:
            fd = self._open_probe_file(base, direct=False)
            os.pwrite(fd, bytes(_BUFFERED_PROBE_BYTES), 0)
        except OSError as e:
            if e.errno in _BUFFERED_IO_FATAL_ERRNOS:
                raise RuntimeError(
                    f"NIXL tier-3 storage directory {base} cannot take a buffered "
                    f"write: {e.strerror} (errno {e.errno})."
                ) from e
            logger.warning(
                "NixlFileManager: buffered write probe under %s failed with %s "
                "(errno %s); continuing, but tier-3 writes there may fail.",
                base,
                e.strerror,
                e.errno,
            )
        finally:
            if fd is not None:
                os.close(fd)

    def _direct_io_dir_error(self, base: str, addr: int, size: int) -> Optional[str]:
        fd = None
        try:
            try:
                fd = self._open_probe_file(base)
            except OSError as e:
                return _probe_os_error(
                    e,
                    "open",
                    base,
                    f"opening a scratch file under {base} with O_DIRECT",
                )
            action = f"a page-aligned {size}-byte O_DIRECT write under {base}"
            try:
                written = os.pwrite(fd, (ctypes.c_char * size).from_address(addr), 0)
            except OSError as e:
                return _probe_os_error(e, "write", base, action)
            if written != size:
                return f"{action} moved only {written} bytes"
            return None
        finally:
            if fd is not None:
                os.close(fd)

    def _direct_read_dir_error(self, base: str, addr: int, size: int) -> Optional[str]:
        fd = None
        # Anonymous mmap is page-aligned ordinary memory, so seeding the block cannot
        # fail for the destination-buffer reason this probe is looking for.
        seed = mmap.mmap(-1, size)
        try:
            try:
                fd = self._open_probe_file(base, readable=True)
            except OSError as e:
                return _probe_os_error(
                    e,
                    "open",
                    base,
                    f"opening a scratch file under {base} with O_DIRECT",
                )
            try:
                os.pwrite(fd, seed, 0)
            except OSError as e:
                return _probe_os_error(
                    e, "write", base, f"a {size}-byte O_DIRECT write under {base}"
                )
            action = f"a page-aligned {size}-byte O_DIRECT read under {base}"
            try:
                read = os.preadv(fd, [(ctypes.c_char * size).from_address(addr)], 0)
            except OSError as e:
                return _probe_os_error(e, "read", base, action)
            if read != size:
                return f"{action} moved only {read} bytes"
            return None
        finally:
            if fd is not None:
                os.close(fd)
            seed.close()

    def disable_direct_io(self, reason: str) -> None:
        logger.warning(
            "NixlFileManager: disabling O_DIRECT and falling back to buffered "
            "tier-3 I/O: %s",
            reason,
        )
        self.use_direct_io = False

    def clear(self) -> None:
        """Clear all files below every configured base directory."""
        if not self.base_dirs:
            logger.warning("Base directories are empty, skipping clear operation")
            return

        for base in self.base_dirs:
            try:
                for root, _dirs, files in os.walk(base):
                    for file in files:
                        file_path = os.path.join(root, file)
                        try:
                            os.remove(file_path)
                        except OSError as e:
                            logger.warning(f"Failed to remove file {file_path}: {e}")
            except Exception as e:
                logger.error(f"Failed to clear base directory {base}: {e}")
        logger.debug(f"Cleared all files in base directories: {self.base_dirs}")

    def remove_files(self, file_paths: "list[str]") -> None:
        for file_path in file_paths:
            try:
                os.unlink(file_path)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning(f"Failed to remove file {file_path}: {e}")

    def ensure_all_bucket_dirs(self) -> None:
        """Pre-create every possible bucket directory under each base dir.

        Called once when path mode is active so NIXL O_CREAT writes never
        fail due to a missing parent directory.
        """
        for base in self.base_dirs:
            for bucket_dir in self._bucket_dirs(base):
                os.makedirs(bucket_dir, exist_ok=True)

    @staticmethod
    def _bucket_dirs(base: str) -> list[str]:
        return [
            os.path.join(base, f"{i:0{BUCKET_HEX_CHARS}x}")
            for i in range(_BUCKET_MASK + 1)
        ]

    def iter_all_base_dirs(self) -> list[str]:
        """Return base directories that may contain NIXL FILE cache entries."""
        return list(self.base_dirs)

    def get_file_path(self, key: str) -> str:
        """Get full file path for a given key."""
        if not self.base_dirs:
            return key
        disk_idx, bucket = route_key(key, len(self.base_dirs))
        return os.path.join(self.base_dirs[disk_idx], bucket, key)

    def open_file(self, file_path: str, create: bool = False) -> Optional[int]:
        """Open a file and return its file descriptor.

        If ``create`` is True, the file is created if it does not exist
        (mode 0o644, no truncation). When ``self.use_direct_io`` is True,
        the file is opened with ``O_DIRECT`` (bypasses the OS page cache);
        falls back to buffered I/O with a warning if ``O_DIRECT`` is
        unavailable on this platform.
        """
        flags = os.O_RDWR | os.O_CREAT if create else os.O_RDWR
        if self.use_direct_io:
            if _O_DIRECT:
                flags |= _O_DIRECT
            else:
                logger.warning(
                    "use_direct_io is True, but O_DIRECT is not available on "
                    "this system. Falling back to buffered I/O."
                )
        try:
            if create:
                parent = os.path.dirname(file_path)
                if parent and parent not in self._created_bucket_dirs:
                    os.makedirs(parent, exist_ok=True)
                    self._created_bucket_dirs.add(parent)
            return os.open(file_path, flags, 0o644)
        except Exception as e:
            logger.error(f"Failed to open file {file_path}: {e}")
            return None

    def close_file(self, fd: int) -> bool:
        """Close a file descriptor."""
        try:
            os.close(fd)
            return True
        except Exception as e:
            logger.error(f"Failed to close file descriptor {fd}: {e}")
            return False
