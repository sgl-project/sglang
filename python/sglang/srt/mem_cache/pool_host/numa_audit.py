# SPDX-License-Identifier: Apache-2.0
"""Read placement of a pinned HiCache buffer or a sibling Store owner.

Set SGLANG_M31_NUMA_AUDIT=1 on prefill to sample registered host buffers.
For an owner, run this file as "python3 numa_audit.py PID OWNER_LOG" in
the shell that started mooncake_client, after the segment is mounted.
Reads mapping metadata only. No affinity changes or page migration.
"""

import ctypes
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


def residency(start, size, maps, numa_maps):
    """Lower bounds on bytes per node. Never prorate a partially shared VMA."""
    if size <= 0:
        raise ValueError("Empty buffer")
    end = start + size
    spans = {}
    for line in maps:
        lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
        overlap = min(end, hi) - max(start, lo)
        if overlap > 0:
            spans[lo] = (hi - lo, overlap)

    counts = Counter()
    for line in numa_maps:
        fields = line.split()
        span = spans.pop(int(fields[0], 16), None)
        if not span:
            continue
        length, overlap = span
        attrs = dict(x.split("=", 1) for x in fields if "=" in x)
        if "kernelpagesize_kB" not in attrs:
            continue
        page = int(attrs["kernelpagesize_kB"]) * 1024
        per_node = {
            int(k[1:]): int(v) * page
            for k, v in attrs.items()
            if re.fullmatch(r"N\d+", k)
        }
        if sum(per_node.values()) > length:
            # Inconsistent snapshots or page units. Keep this region unresolved.
            continue
        for node, amount in per_node.items():
            counts[node] += max(0, amount - (length - overlap))
    return {
        "buffer_bytes": size,
        "node_min_bytes": dict(counts),
        "unresolved_bytes": size - sum(counts.values()),
    }


def _device_node(path):
    try:
        node = int((path / "numa_node").read_text())
        return node if node >= 0 else None
    except (OSError, ValueError):
        return None


def _hip_library():
    # PyTorch may have opened a versioned SONAME in a private loader scope.
    with open("/proc/self/maps") as lines:
        for line in lines:
            path = line.split()[-1]
            if re.fullmatch(r"/.*/libamdhip64\.so(?:\.\d+)*", path):
                return ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
    return ctypes.CDLL("libamdhip64.so", mode=os.RTLD_NOLOAD)


def _gpu_node(device):
    # Use HIP's visible ordinal, not the position of a DRM device in sysfs.
    try:
        hip = _hip_library()
        pci = hip.hipDeviceGetPCIBusId
        pci.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        pci.restype = ctypes.c_int
        name = ctypes.create_string_buffer(64)
        if pci(name, len(name), device) == 0:
            bdf = name.value.decode("ascii").lower()
            if re.fullmatch(
                r"(?:0000)?[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf
            ):
                bdf = bdf[-12:]
                return bdf, _device_node(Path("/sys/bus/pci/devices") / bdf)
    except (AttributeError, OSError, ValueError):
        pass
    return None, None


def _snapshot(proc, start, size):
    status = dict(
        field.split(":", 1)
        for field in (proc / "status").read_text().splitlines()
        if ":" in field
    )
    with (proc / "maps").open() as maps, (proc / "numa_maps").open() as pages:
        result = residency(start, size, maps, pages)
    result.update(
        allowed_mem=status.get("Mems_allowed_list", "").strip(),
        allowed_cpu=status.get("Cpus_allowed_list", "").strip(),
    )
    result["node_kib"] = node_memory()
    return result


def node_memory():
    memory = {}
    for path in Path("/sys/devices/system/node").glob("node[0-9]*/meminfo"):
        fields = re.findall(r"(MemFree|MemTotal):\s+(\d+) kB", path.read_text())
        memory[path.parent.name] = {k: int(v) for k, v in fields}
    return memory


def prefill_snapshot(start, size, device):
    result = _snapshot(Path("/proc/self"), start, size)
    bdf, node = _gpu_node(device)
    result.update(role="prefill", gpu=device, pci=bdf, gpu_node=node)
    if node is not None:
        local = result["node_min_bytes"].get(node, 0)
        result["gpu_local_pct_bounds"] = [
            round(100 * count / size, 3)
            for count in (local, local + result["unresolved_bytes"])
        ]
    return result


def owner_segment(lines):
    """Find a single Store range, excluding the much smaller local buffer."""
    segments = set()
    mounts = []
    reported = set()
    for line in lines:
        if "Starting real client service" in line:
            break
        if match := re.search(r"Mounting segment: (\d+) bytes", line):
            mounts.append(int(match[1]))
        if match := re.search(
            r"Auto-splitting buffer (0x[0-9a-fA-F]+) \((\d+) bytes\)", line
        ):
            segments.add((int(match[1], 16), int(match[2])))
        # Owners no larger than max_mr_size skip automatic splitting. The
        # optional location probe can still log the exact registration range.
        probe = re.search(
            r"Failed to get NUMA node, addr: (0x[0-9a-fA-F]+), len: (\d+)", line
        )
        if probe and mounts and int(probe[2]) == mounts[-1]:
            reported.add((int(probe[1], 16), mounts[-1]))
    segments.update(reported)
    if len(mounts) > 1 or len(segments) != 1:
        raise ValueError("Expected one registered segment")
    address, size = segments.pop()
    if not address or not size or (mounts and size != mounts[0]):
        raise ValueError("Invalid owner segment")
    return address, size


def owner_snapshot(pid, log):
    """Only the launcher's own live Mooncake client may be sampled."""
    proc = Path("/proc") / str(int(pid))
    if (
        proc.stat().st_uid != os.geteuid()
        or (proc / "comm").read_text().strip() != "mooncake_client"
        or not re.search(
            rf"^PPid:\s+{os.getppid()}$", (proc / "status").read_text(), re.M
        )
    ):
        raise ValueError("Expected a sibling mooncake_client")
    if not os.path.samefile(proc / "fd/1", log):
        raise ValueError("Owner log mismatch")
    with Path(log).open(errors="replace") as lines:
        segment = owner_segment(lines)
    result = _snapshot(proc, *segment)
    result.update(
        role="owner",
        rail_nodes={
            dev.name: _device_node(dev / "device")
            for dev in Path("/sys/class/infiniband").glob("ionic_*")
        },
    )
    return result


if __name__ == "__main__":
    try:
        print("M31_NUMA", json.dumps(owner_snapshot(*sys.argv[1:]), sort_keys=True))
    except (OSError, ValueError) as exc:
        print(
            "M31_NUMA owner unavailable",
            type(exc).__name__,
            getattr(exc, "errno", None),
        )
