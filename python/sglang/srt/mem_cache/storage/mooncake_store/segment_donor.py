from __future__ import annotations

import argparse
import logging
import math
import os
import re
import signal
import socket
import threading
from pathlib import Path
from typing import Any, Optional, Tuple

from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
    MOONCAKE_SEGMENT_ALIGN_BYTES,
    align_segment_bytes,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_SAFE_DRAM_FRACTION = 0.90
_UNLIMITED_CGROUP_BYTES = 1 << 60
_PLAIN_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)$")
_NVIDIA_GPU_DEV_RE = re.compile(r"^nvidia\d+$")
_STORAGE_SIZE_UNITS: Tuple[Tuple[str, int], ...] = (
    ("tib", 1024**4),
    ("tb", 1024**4),
    ("ti", 1024**4),
    ("t", 1024**4),
    ("gib", 1024**3),
    ("gb", 1024**3),
    ("gi", 1024**3),
    ("g", 1024**3),
    ("mib", 1024**2),
    ("mb", 1024**2),
    ("mi", 1024**2),
    ("m", 1024**2),
    ("kib", 1024),
    ("kb", 1024),
    ("ki", 1024),
    ("k", 1024),
    ("b", 1),
)


def parse_storage_size(value: Any) -> int:
    """Parse a byte count or binary-unit size string (e.g. ``'512gb'``, ``'16MiB'``, ``1073741824``)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Invalid storage size: {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"Storage size must be non-negative, got {value!r}")
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError(f"Invalid float storage size: {value!r}")
        return int(value)
    s = str(value).strip().lower()
    if not s:
        raise ValueError(f"Invalid empty storage size: {value!r}")
    for suffix, mult in _STORAGE_SIZE_UNITS:
        if s.endswith(suffix):
            num_str = s[: -len(suffix)].strip()
            if not num_str:
                raise ValueError(f"Invalid storage size {value!r}: missing number")
            try:
                num = float(num_str) if "." in num_str else int(num_str)
            except ValueError as exc:
                raise ValueError(f"Invalid storage size: {value!r}") from exc
            if not math.isfinite(float(num)) or num < 0:
                raise ValueError(f"Storage size must be non-negative, got {value!r}")
            return int(num * mult)
    try:
        parsed = int(s)
    except ValueError as exc:
        raise ValueError(f"Invalid storage size: {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"Storage size must be non-negative, got {value!r}")
    return parsed


def _resolve_route_ip(master_addr: Optional[str]) -> Optional[str]:
    if not master_addr or ":" not in master_addr:
        return None
    host, _, port_str = master_addr.rpartition(":")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((host, int(port_str)))
            return sock.getsockname()[0]
    except OSError:
        return None


def count_container_gpus(
    *,
    fallback: Optional[int] = None,
    dev_root: Path = Path("/dev"),
) -> int:
    """Count ``/dev/nvidia[0-9]+`` device nodes mounted in this container, ignoring CUDA_VISIBLE_DEVICES."""
    count = 0
    try:
        for entry in dev_root.iterdir():
            if _NVIDIA_GPU_DEV_RE.match(entry.name):
                count += 1
    except OSError:
        pass
    if count > 0:
        return count
    if fallback is not None:
        return max(int(fallback), 1)
    try:
        import torch

        if torch.cuda.is_available():
            dev_cnt = int(torch.cuda.device_count())
            if dev_cnt > 0:
                return dev_cnt
    except Exception:
        pass
    return 1


def _append_cgroup_hierarchy_candidates(
    candidates: list[Path], leaf_dir: Path, stop_root: Path, filename: str
) -> None:
    cur = leaf_dir
    while True:
        candidates.append(cur / filename)
        if cur == stop_root or cur.parent == cur:
            break
        cur = cur.parent


def detect_effective_container_memory_bytes() -> Tuple[int, int, Optional[int]]:
    """Return (effective_bytes, host_memtotal_bytes, cgroup_limit_bytes)."""
    host_bytes = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    host_bytes = int(parts[1]) * 1024
                    break
    except OSError:
        pass
    if host_bytes <= 0:
        try:
            host_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):
            host_bytes = 0
    if host_bytes <= 0:
        try:
            import psutil

            host_bytes = int(psutil.virtual_memory().total)
        except Exception:
            host_bytes = 0

    cgroup_bytes: Optional[int] = None
    cgroup_v2_root = Path("/sys/fs/cgroup")
    cgroup_v1_root = Path("/sys/fs/cgroup/memory")
    candidates: list[Path] = []
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[2].startswith("/"):
                    rel = parts[2].lstrip("/")
                    if parts[0] == "0" and parts[1] == "":
                        leaf_v2 = cgroup_v2_root / rel if rel else cgroup_v2_root
                        _append_cgroup_hierarchy_candidates(
                            candidates, leaf_v2, cgroup_v2_root, "memory.max"
                        )
                    elif "memory" in parts[1].split(","):
                        leaf_v1 = cgroup_v1_root / rel if rel else cgroup_v1_root
                        _append_cgroup_hierarchy_candidates(
                            candidates,
                            leaf_v1,
                            cgroup_v1_root,
                            "memory.limit_in_bytes",
                        )
                    elif rel:
                        candidates.append(cgroup_v2_root / rel / "memory.max")
                        candidates.append(
                            cgroup_v1_root / rel / "memory.limit_in_bytes"
                        )
    except OSError:
        pass
    candidates.append(cgroup_v2_root / "memory.max")
    candidates.append(cgroup_v1_root / "memory.limit_in_bytes")

    for p in candidates:
        try:
            raw = p.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            val = int(raw)
        except ValueError:
            continue
        if 0 < val < _UNLIMITED_CGROUP_BYTES:
            cgroup_bytes = val if cgroup_bytes is None else min(cgroup_bytes, val)

    eff_bytes = (
        min(host_bytes, cgroup_bytes) if cgroup_bytes is not None else host_bytes
    )
    return eff_bytes, host_bytes, cgroup_bytes


def parse_segment_ratio(spec: Any) -> Optional[float]:
    """Parse a percentage/ratio spec like 85% or 0.85 into [0.0, 1.0], or None if fixed size."""
    if spec is None or isinstance(spec, bool):
        return None
    if isinstance(spec, float):
        if not math.isfinite(spec) or not 0.0 <= spec <= 1.0:
            raise ValueError(f"Segment ratio float must be in [0.0, 1.0], got {spec!r}")
        return float(spec)
    if isinstance(spec, int):
        return None
    text = str(spec).strip()
    if not text:
        return 0.0
    if text.endswith("%"):
        num_str = text[:-1].strip()
        try:
            pct = float(num_str)
        except ValueError as exc:
            raise ValueError(f"Invalid percentage segment spec: {spec!r}") from exc
        if not math.isfinite(pct) or not 0.0 <= pct <= 100.0:
            raise ValueError(
                f"Segment percentage must be between 0% and 100%, got {spec!r}"
            )
        return pct / 100.0
    if _PLAIN_FLOAT_RE.match(text):
        val = float(text)
        if not math.isfinite(val) or not 0.0 <= val <= 1.0:
            raise ValueError(
                f"Decimal segment ratio must be in [0.0, 1.0], got {spec!r}"
            )
        return val
    return None


def is_zero_segment_spec(spec: Any) -> bool:
    if spec is None:
        return True
    if isinstance(spec, bool):
        return not spec
    if isinstance(spec, (int, float)):
        return float(spec) == 0.0
    s = str(spec).strip().lower()
    return s in (
        "",
        "0",
        "0.0",
        "0%",
        "0b",
        "0kb",
        "0kib",
        "0mb",
        "0mib",
        "0gb",
        "0gib",
        "0tb",
        "0tib",
        "false",
        "off",
        "none",
        "null",
    )


def resolve_donor_dram_bytes(
    spec: Any,
    *,
    effective_mem_bytes: Optional[int] = None,
    max_safe_fraction: float = DEFAULT_MAX_SAFE_DRAM_FRACTION,
    align_bytes: int = MOONCAKE_SEGMENT_ALIGN_BYTES,
) -> int:
    """Resolve a role-agnostic Host DRAM segment quota (ratio or fixed size) to aligned bytes."""
    if is_zero_segment_spec(spec):
        return 0

    eff_bytes = (
        int(effective_mem_bytes)
        if effective_mem_bytes is not None
        else detect_effective_container_memory_bytes()[0]
    )
    if eff_bytes <= 0:
        raise ValueError(f"effective_mem_bytes must be positive, got {eff_bytes}")
    if not 0.0 < max_safe_fraction <= 1.0:
        raise ValueError(
            f"max_safe_fraction must be in (0, 1], got {max_safe_fraction}"
        )

    ratio = parse_segment_ratio(spec)
    if ratio is not None:
        if ratio == 0.0:
            return 0
        raw_bytes = int(eff_bytes * ratio)
    else:
        raw_bytes = int(parse_storage_size(spec))

    if raw_bytes <= 0:
        return 0

    max_safe_bytes = int(eff_bytes * max_safe_fraction)
    if raw_bytes > max_safe_bytes:
        raise ValueError(
            f"Requested DRAM segment {spec!r} ({raw_bytes / (1024**3):.2f} GiB) exceeds "
            f"{max_safe_fraction * 100:.0f}% of effective container RAM "
            f"({eff_bytes / (1024**3):.2f} GiB; max safe {max_safe_bytes / (1024**3):.2f} GiB)"
        )

    return align_segment_bytes(raw_bytes, align=align_bytes)


class MooncakeDramSegmentDonor:
    """Lightweight 0-GPU Host DRAM segment donor client for Mooncake Store."""

    def __init__(
        self,
        *,
        master_server_address: str,
        segment_size: Any,
        protocol: str = "rdma",
        metadata_server: str = "P2PHANDSHAKE",
        device_name: str = "",
        local_hostname: Optional[str] = None,
        tenant_id: str = "default",
        effective_mem_bytes: Optional[int] = None,
        max_safe_fraction: float = DEFAULT_MAX_SAFE_DRAM_FRACTION,
        store_cls: Any = None,
    ) -> None:
        if not master_server_address:
            raise ValueError(
                "master_server_address is required for MooncakeDramSegmentDonor"
            )
        self.master_server_address = str(master_server_address).strip()
        self.protocol = str(protocol or "rdma").strip().lower()
        self.metadata_server = str(metadata_server or "P2PHANDSHAKE").strip()
        self.device_name = str(device_name or "")
        self.tenant_id = str(tenant_id or "default").strip() or "default"
        self.local_hostname = (
            local_hostname
            if local_hostname and local_hostname != "localhost"
            else (_resolve_route_ip(self.master_server_address) or "localhost")
        )
        self.segment_bytes = resolve_donor_dram_bytes(
            segment_size,
            effective_mem_bytes=effective_mem_bytes,
            max_safe_fraction=max_safe_fraction,
        )
        if self.segment_bytes <= 0:
            raise ValueError(
                f"Resolved DRAM segment size is 0 bytes for spec={segment_size!r}"
            )

        os.environ.setdefault("MC_RPC_PROTOCOL", "tcp")
        if store_cls is None:
            from mooncake.store import MooncakeDistributedStore

            store_cls = MooncakeDistributedStore

        self.store = store_cls()
        setup_kwargs = {}
        if self.tenant_id != "default":
            setup_kwargs["tenant_id"] = self.tenant_id
        local_buf = 16 * 1024 * 1024
        rc = self.store.setup(
            self.local_hostname,
            self.metadata_server,
            self.segment_bytes,
            local_buf,
            self.protocol,
            self.device_name,
            self.master_server_address,
            **setup_kwargs,
        )
        if rc != 0:
            self.store = None
            raise RuntimeError(
                f"Failed to setup MooncakeDramSegmentDonor on {self.local_hostname} "
                f"(master={self.master_server_address}, bytes={self.segment_bytes}): rc={rc}"
            )
        resolved_seg_name = ""
        if hasattr(self.store, "get_hostname"):
            try:
                raw_hn = self.store.get_hostname()
                if raw_hn:
                    resolved_seg_name = str(raw_hn).strip()
            except Exception:
                resolved_seg_name = ""
        self._segment_name = resolved_seg_name or str(self.local_hostname).strip()
        logger.info(
            "MooncakeDramSegmentDonor mounted %.2f GiB Host DRAM on %s "
            "(segment_name=%s, master=%s, protocol=%s).",
            self.segment_bytes / (1024**3),
            self.local_hostname,
            self._segment_name,
            self.master_server_address,
            self.protocol,
        )

    @property
    def segment_name(self) -> str:
        return self._segment_name

    def is_alive(self) -> bool:
        return self.store is not None

    def close(self) -> None:
        store = self.store
        self.store = None
        if store is not None:
            store.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mount a Host DRAM segment of arbitrary quota into a Mooncake Store master."
    )
    parser.add_argument("--master", required=True, help="Mooncake master host:port")
    parser.add_argument(
        "--segment-size",
        required=True,
        help="DRAM quota to contribute, e.g. 50%% or 512gb",
    )
    parser.add_argument("--protocol", default="rdma", choices=("rdma", "tcp"))
    parser.add_argument("--metadata-server", default="P2PHANDSHAKE")
    parser.add_argument("--device-name", default="")
    parser.add_argument("--local-hostname", default=None)
    parser.add_argument("--tenant-id", default="default")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    donor = MooncakeDramSegmentDonor(
        master_server_address=args.master,
        segment_size=args.segment_size,
        protocol=args.protocol,
        metadata_server=args.metadata_server,
        device_name=args.device_name,
        local_hostname=args.local_hostname,
        tenant_id=args.tenant_id,
    )
    stop_event = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        stop_event.wait()
    finally:
        donor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
