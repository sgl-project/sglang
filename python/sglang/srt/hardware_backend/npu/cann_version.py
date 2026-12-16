"""CANN toolkit version detection for NPU capability guards."""

import functools
import os
import re
from pathlib import Path
from typing import Optional, Tuple

_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def parse_cann_version(version: Optional[str]) -> Optional[Tuple[int, int]]:
    """Return the (major, minor) pair from a CANN version string."""
    if not version:
        return None
    match = _VERSION_RE.search(version)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


@functools.lru_cache(maxsize=1)
def get_cann_version() -> Optional[str]:
    """Read the installed CANN version from the toolkit version metadata."""
    homes = []
    for env_name in (
        "ASCEND_HOME_PATH",
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_INSTALL_PATH",
    ):
        path = os.environ.get(env_name)
        if path:
            homes.append(Path(path))
    homes.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    relative_paths = (
        "version.cfg",
        "aarch64-linux/ascend_toolkit_install.info",
        "x86_64-linux/ascend_toolkit_install.info",
        "version.info",
    )
    for home in homes:
        for relative_path in relative_paths:
            try:
                lines = (home / relative_path).read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            fallback_match = None
            for raw_line in lines:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                match = _VERSION_RE.search(line)
                if match is None:
                    continue
                if "version" in line.lower():
                    return match.group(0)
                if fallback_match is None:
                    fallback_match = match.group(0)
            if fallback_match is not None:
                return fallback_match
    return None


def cann_version_at_least(major: int, minor: int) -> bool:
    """Whether the detected CANN version is >= (major, minor).

    Unknown versions (e.g. tests on non-NPU hosts) pass through so the
    underlying kernel still reports unsupported arguments.
    """
    parsed = parse_cann_version(get_cann_version())
    return parsed is None or parsed >= (major, minor)
