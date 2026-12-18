"""Best-effort Linux CPU snapshots during CI suites. No subprocesses or dependencies."""

import hashlib
import json
import os
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path


def _read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def _group(root, membership, controller=""):
    # A container may have a private cgroup namespace (path /) or see the
    # host-relative path. Never follow parent references outside the mount.
    for line in membership.splitlines():
        _, _, tail = line.partition(":")
        controllers, _, path = tail.partition(":")
        if controller in controllers.split(",") and path.startswith("/"):
            if ".." not in Path(path).parts:
                candidate = root / path.lstrip("/")
                if candidate.is_dir():
                    return candidate
    return root


def _pressure(path):
    match = re.search(r"^some .* total=(\d+)$", _read(path), re.M)
    return int(match[1]) if match else None


def _number(value):
    return int(value) if value.isdecimal() else None


def _snapshot(group, proc, boot):
    stat = dict(
        pair
        for line in _read(group / "cpu.stat").splitlines()
        if len(pair := line.split()) == 2
    )
    maximum = _read(group / "cpu.max").split()
    if len(maximum) != 2:
        maximum = [
            _read(group / "cpu.cfs_quota_us"),
            _read(group / "cpu.cfs_period_us"),
        ]
    quota, period = maximum
    throttled = _number(stat.get("throttled_usec", ""))
    if (
        throttled is None
        and (ns := _number(stat.get("throttled_time", ""))) is not None
    ):
        throttled = ns // 1000
    return {
        "boot": boot,
        "host_some_us": _pressure(proc / "pressure/cpu"),
        "some_us": _pressure(group / "cpu.pressure"),
        "periods": _number(stat.get("nr_periods", "")),
        "throttled": _number(stat.get("nr_throttled", "")),
        "throttled_us": throttled,
        "quota_us": -1 if quota in ("max", "-1") else _number(quota),
        "period_us": _number(period),
        "cpus": _read(group / "cpuset.cpus.effective")
        or _read(group / "cpuset.cpus")
        or None,
    }


def _collect(stop, proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    membership = _read(proc / "self/cgroup")
    group = _group(root, membership)
    if not (group / "cpu.stat").exists() and (root / "cpu").is_dir():
        group = _group(root / "cpu", membership, "cpu")
    # Correlate overlapping suites sharing a kernel boot without publishing
    # the raw boot UUID, machine ID, hostname or any network information.
    raw = _read(proc / "sys/kernel/random/boot_id")
    boot = (
        hashlib.sha256(("sglang-ci:" + raw).encode()).hexdigest()[:24] if raw else None
    )
    while True:
        row = _snapshot(group, proc, boot)
        if not row["cpus"] and (root / "cpuset").is_dir():
            row["cpus"] = (
                _read(_group(root / "cpuset", membership, "cpuset") / "cpuset.cpus")
                or None
            )
        if not row["cpus"]:
            match = re.search(
                r"^Cpus_allowed_list:\s*([0-9,-]+)$", _read(proc / "self/status"), re.M
            )
            row["cpus"] = match[1] if match else None
        try:
            sys.stderr.write(
                "[RUNNER_CPU_V1] " + json.dumps(row, separators=(",", ":")) + "\n"
            )
            sys.stderr.flush()
        except (OSError, ValueError):
            return
        if stop.wait(5):
            return


@contextmanager
def sample_runner():
    # Nested test containers may receive only SGLANG_IS_IN_CI.
    ci = any(
        os.getenv(k, "").lower() in {"1", "true", "yes", "on"}
        for k in ("GITHUB_ACTIONS", "SGLANG_IS_IN_CI")
    )
    if sys.platform != "linux" or not ci:
        yield
        return

    stop = threading.Event()
    thread = threading.Thread(target=_collect, args=(stop,), daemon=True)
    try:
        thread.start()
    except RuntimeError:
        yield
        return
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)
