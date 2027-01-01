"""Host-memory headroom bounded by the process's visible cgroup hierarchy."""

from __future__ import annotations

import logging
import re
from pathlib import Path, PurePosixPath
from stat import S_ISDIR

import psutil

logger = logging.getLogger(__name__)


def _unescape_mount_path(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)


def _memory_stat(directory: Path) -> dict[str, int]:
    lines = (directory / "memory.stat").read_text().splitlines()
    return {key: int(value) for key, value in map(str.split, lines)}


def _protected_children_bytes(directory: Path) -> int | None:
    """Usage that reclaim at ``directory`` must leave to its children's memory.min.

    The kernel caps a child's protection at its usage, and a deeper cgroup's at
    its ancestors', so only direct children count. A child without memory.min
    has no memory controller and no protection. None when a value is unreadable.
    """
    protected = 0
    try:
        for child in directory.iterdir():
            if not S_ISDIR(child.stat().st_mode):
                continue
            try:
                minimum = (child / "memory.min").read_text().strip()
            except FileNotFoundError:
                continue
            usage = int((child / "memory.current").read_text())
            protected += usage if minimum == "max" else min(int(minimum), usage)
    except (OSError, ValueError):
        return None
    return protected


# An unlimited cgroup v1 hierarchy reports a sentinel near 2**63 rather than
# "max" (PAGE_COUNTER_MAX * PAGE_SIZE).
_CGROUP_V1_UNLIMITED_ABOVE = 1 << 62


def _iter_cgroup_directories(
    controller: str,
    proc_root: Path = Path("/proc"),
) -> list[tuple[str, Path, Path]]:
    """Resolve the process's mounted cgroup directories for ``controller``.

    Returns ``(filesystem, mount, directory)`` tuples for each matching mount
    (``cgroup2`` or v1 ``cgroup`` carrying ``controller``). Returns an empty
    list when procfs is absent (non-Linux) or the process has no membership for
    ``controller``. Raises ``RuntimeError`` when memberships exist but cannot
    be resolved within mounted cgroup filesystems.
    """
    memberships = {}
    try:
        cgroups = (proc_root / "self/cgroup").read_text()
        mounts = (proc_root / "self/mountinfo").read_text()
    except FileNotFoundError:
        # Non-Linux systems need not expose procfs.
        return []
    for line in cgroups.splitlines():
        _, controllers, path = line.split(":", 2)
        if not controllers:
            memberships["cgroup2"] = PurePosixPath(path)
        elif controller in controllers.split(","):
            memberships["cgroup"] = PurePosixPath(path)

    directories: list[tuple[str, Path, Path]] = []
    for line in mounts.splitlines():
        before, after = line.split(" - ", 1)
        filesystem, _, options = after.split()[:3]
        if filesystem not in memberships:
            continue
        if filesystem == "cgroup" and controller not in options.split(","):
            continue
        fields = before.split()
        root = PurePosixPath(_unescape_mount_path(fields[3]))
        mount = Path(_unescape_mount_path(fields[4]))
        membership = memberships[filesystem]
        if membership.is_relative_to(root):
            relative = membership.relative_to(root)
        elif root != PurePosixPath("/"):
            # A cgroup namespace can expose membership relative to its root,
            # while mountinfo still identifies the host-side subtree.
            relative = membership.relative_to("/")
        else:
            continue
        if ".." in relative.parts:
            raise RuntimeError(f"Cannot resolve cgroup {controller} path: {membership}")
        directory = mount / relative
        if not directory.is_dir():
            continue
        directories.append((filesystem, mount, directory))
    if memberships and not directories:
        raise RuntimeError(
            f"Cannot locate the process {controller} cgroup in mounted cgroup "
            "filesystems"
        )
    return directories


def _cgroup_headroom(
    controller: str,
    limits_v2: tuple[str, ...],
    usage_v2: str,
    limits_v1: tuple[str, ...],
    usage_v1: str,
    proc_root: Path = Path("/proc"),
) -> int | None:
    headroom = None
    for filesystem, mount, directory in _iter_cgroup_directories(controller, proc_root):
        limits = limits_v2 if filesystem == "cgroup2" else limits_v1
        usage_name = usage_v2 if filesystem == "cgroup2" else usage_v1
        # File LRU pages, as MemAvailable counts; shmem sits on the anon LRU.
        # v1's unprefixed counters omit descendants, unlike its usage.
        # Only the memory controller charges reclaimable page cache.
        page_cache_keys = (
            (
                ("active_file", "inactive_file")
                if filesystem == "cgroup2"
                else ("total_active_file", "total_inactive_file")
            )
            if controller == "memory"
            else ()
        )
        while True:
            usage = None
            for name in limits:
                try:
                    value = (directory / name).read_text().strip()
                except FileNotFoundError:
                    # The hierarchy root may not have controller files.
                    continue
                if value == "max":
                    continue
                limit = int(value)
                # Do not silently ignore an unreadable usage file for a known
                # limit: falling back to host RAM could overrun the container.
                if usage is None:
                    usage = int((directory / usage_name).read_text())
                    if page_cache_keys:
                        stat = _memory_stat(directory)
                        page_cache = sum(stat[key] for key in page_cache_keys)
                        # Protection is relative to the reclaim target: its own
                        # min does not prevent reclaim, but its children's min
                        # can. Unknown protection only disables cache credit.
                        if filesystem == "cgroup2" and page_cache > 0:
                            protected = _protected_children_bytes(directory)
                            page_cache = (
                                0
                                if protected is None
                                else max(0, page_cache - protected)
                            )
                        # Charged page cache is reclaimed under the limit, not used.
                        usage = max(0, usage - page_cache)
                remaining = max(0, limit - usage)
                headroom = remaining if headroom is None else min(headroom, remaining)
            if directory == mount:
                break
            directory = directory.parent
    return headroom


def cgroup_memory_limit_bytes(proc_root: Path = Path("/proc")) -> int | None:
    """Tightest finite cgroup memory limit (bytes) across visible ancestors.

    Checks cgroup v2 ``memory.max`` and ``memory.high`` and cgroup v1
    ``memory.limit_in_bytes`` (ignoring v1's near-2**63 unlimited sentinel).
    Returns ``None`` when no finite limit applies or procfs is absent.
    """
    tightest: int | None = None
    for filesystem, mount, directory in _iter_cgroup_directories("memory", proc_root):
        limits = (
            ("memory.max", "memory.high")
            if filesystem == "cgroup2"
            else ("memory.limit_in_bytes",)
        )
        while True:
            for name in limits:
                try:
                    value = (directory / name).read_text().strip()
                except FileNotFoundError:
                    continue
                if value == "max":
                    continue
                limit = int(value)
                if limit < 0 or (
                    filesystem == "cgroup" and limit >= _CGROUP_V1_UNLIMITED_ABOVE
                ):
                    continue
                tightest = limit if tightest is None else min(tightest, limit)
            if directory == mount:
                break
            directory = directory.parent
    return tightest


def _cgroup_memory_headroom(proc_root: Path = Path("/proc")) -> int | None:
    return _cgroup_headroom(
        "memory",
        ("memory.max", "memory.high"),
        "memory.current",
        ("memory.limit_in_bytes",),
        "memory.usage_in_bytes",
        proc_root,
    )


def cgroup_hugetlb_headroom_bytes(
    page_size: int, proc_root: Path = Path("/proc")
) -> int | None:
    """Bytes the hugetlb allowed by the cgroup controller.

    None when no limit applies (controller unmounted, or every ancestor unlimited).
    """
    if page_size % 1024**3 == 0:
        label = f"{page_size // 1024**3}GB"
    else:
        label = f"{page_size // 1024**2}MB"
    prefix = f"hugetlb.{label}"
    return _cgroup_headroom(
        "hugetlb",
        (f"{prefix}.max",),
        f"{prefix}.current",
        (f"{prefix}.limit_in_bytes",),
        f"{prefix}.usage_in_bytes",
        proc_root,
    )


def host_memory_headroom_bytes() -> int:
    """Allocatable RAM now, bounded by visible cgroup limits; logs nothing."""
    available = psutil.virtual_memory().available
    cgroup_headroom = _cgroup_memory_headroom()
    return available if cgroup_headroom is None else min(available, cgroup_headroom)


def available_host_memory_bytes(*, allow_cgroup_fallback: bool = False) -> int:
    """Allocatable RAM, counting reclaimable page cache as free."""
    available = psutil.virtual_memory().available
    try:
        cgroup_headroom = _cgroup_memory_headroom()
    except (OSError, RuntimeError) as exc:
        if not allow_cgroup_fallback:
            raise RuntimeError(
                "Cannot automatically size HiCache host memory; "
                "set --hicache-size explicitly (GB per rank), leaving room "
                "for other memory use within the container limit."
            ) from exc
        logger.warning(
            "Cannot determine cgroup memory headroom: %s. Checking explicitly "
            "sized HiCache pools against host available memory; ensure all "
            "local ranks' pools fit within the container memory limit.",
            exc,
        )
        return available
    if cgroup_headroom is not None:
        logger.info(
            "HiCache memory headroom: host %.1f GiB, cgroup %.1f GiB",
            available / 1024**3,
            cgroup_headroom / 1024**3,
        )
        available = min(available, cgroup_headroom)
    return available
