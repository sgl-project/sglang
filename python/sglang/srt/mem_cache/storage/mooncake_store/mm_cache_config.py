from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import sys
import warnings
from pathlib import Path
from typing import Any, List, Optional, Tuple

import msgspec

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
    MOONCAKE_SEGMENT_ALIGN_BYTES,
    align_segment_bytes,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_SAFE_DRAM_FRACTION = 0.90
ALLOWED_MM_GLOBAL_CACHE_EXTRA_KEYS = frozenset(
    {"protocol", "metadata_server", "ib_device", "device_name", "tenant_id"}
)
_UNLIMITED_CGROUP_BYTES = 1 << 60
_PLAIN_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)$")
_NON_ROUTABLE_HOSTS = frozenset({"", "0.0.0.0", "::", "localhost", "127.0.0.1", "::1"})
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


def _reject_percentage_dram_spec(spec: Any) -> None:
    if isinstance(spec, str) and "%" in spec:
        raise ValueError(
            f"Percentage DRAM spec {spec!r} is not supported for "
            "--mm-global-cache-dram-size / SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE; "
            "specify an explicit per-local-GPU byte size (e.g. '25gb', '192gb', "
            "'16mb', or '0' to disable) to avoid ambiguity on multi-GPU nodes."
        )
    if isinstance(spec, float) and spec != 0.0:
        raise ValueError(
            f"Float ratio DRAM spec {spec!r} is not supported for "
            "--mm-global-cache-dram-size / SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE; "
            "specify an explicit per-local-GPU byte size (e.g. '25gb', '192gb', '0')."
        )
    if isinstance(spec, str) and _PLAIN_FLOAT_RE.match(spec.strip()):
        if float(spec.strip()) != 0.0:
            raise ValueError(
                f"Decimal ratio DRAM spec {spec!r} is not supported for "
                "--mm-global-cache-dram-size / SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE; "
                "specify an explicit per-local-GPU byte size (e.g. '25gb', '192gb', '0')."
            )


def resolve_donor_dram_bytes(
    spec: Any,
    *,
    effective_mem_bytes: Optional[int] = None,
    max_safe_fraction: float = DEFAULT_MAX_SAFE_DRAM_FRACTION,
    align_bytes: int = MOONCAKE_SEGMENT_ALIGN_BYTES,
    num_local_gpus: int = 1,
) -> int:
    """Resolve a per-local-GPU Host DRAM byte quota into total node-aligned bytes."""
    _reject_percentage_dram_spec(spec)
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

    per_gpu_bytes = int(parse_storage_size(spec))
    if per_gpu_bytes <= 0:
        return 0

    local_gpus = max(1, int(num_local_gpus))
    raw_bytes = per_gpu_bytes * local_gpus

    max_safe_bytes = int(eff_bytes * max_safe_fraction)
    if raw_bytes > max_safe_bytes:
        raise ValueError(
            f"Requested DRAM segment {spec!r} per local GPU "
            f"({per_gpu_bytes / (1024**3):.2f} GiB) x {local_gpus} local GPU(s) = "
            f"{raw_bytes / (1024**3):.2f} GiB exceeds {max_safe_fraction * 100:.0f}% "
            f"of effective container RAM ({eff_bytes / (1024**3):.2f} GiB; "
            f"max safe {max_safe_bytes / (1024**3):.2f} GiB)"
        )

    return align_segment_bytes(raw_bytes, align=align_bytes)


class ResolvedDramDonorConfig(msgspec.Struct, frozen=True):
    """Resolved node-level configuration for the managed 0-GPU DRAM donor subprocess."""

    master_server_address: str
    segment_bytes: int
    protocol: str
    metadata_server: str
    device_name: str
    local_hostname: Optional[str]
    tenant_id: str
    numa_cpus: Tuple[int, ...] = ()


def _cfg_view(server_args: Any) -> Any:
    if getattr(server_args, "_resolved_overrides", None):
        from sglang.srt.arg_groups.model_override_base import resolving_view

        return resolving_view(server_args)
    return server_args


def _resolve_local_gpu_ids(server_args: Any) -> List[int]:
    cfg = _cfg_view(server_args)
    base = int(getattr(cfg, "base_gpu_id", 0) or 0)
    step = max(1, int(getattr(cfg, "gpu_id_step", 1) or 1))
    nnodes = max(1, int(getattr(cfg, "nnodes", 1) or 1))
    tp = max(1, int(getattr(cfg, "tp_size", 1) or 1))
    dp = max(1, int(getattr(cfg, "dp_size", 1) or 1))
    if getattr(cfg, "encoder_only", False):
        local_gpus = max(1, tp * dp)
    else:
        pp = max(1, int(getattr(cfg, "pp_size", 1) or 1))
        attn_dp = max(1, int(getattr(cfg, "attn_dp_size", 1) or 1))
        enable_dp_attn = bool(getattr(cfg, "enable_dp_attention", False)) or (
            attn_dp > 1
        )
        total_gpus = tp * pp if enable_dp_attn else tp * pp * dp
        local_gpus = max(1, total_gpus // nnodes)
    return [base + i * step for i in range(local_gpus)]


def _resolve_donor_ib_device(raw_ib: Optional[str], local_gpu_ids: List[int]) -> str:
    """Resolve an IB device string or per-GPU JSON mapping into a comma-separated device list."""
    if not raw_ib or not str(raw_ib).strip():
        return ""
    from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
        parse_ib_device_config,
    )

    parsed = parse_ib_device_config(str(raw_ib).strip())
    if parsed is None:
        return ""
    if isinstance(parsed, str):
        return ",".join(
            dict.fromkeys(d.strip() for d in parsed.split(",") if d.strip())
        )
    matched = [parsed[gid] for gid in local_gpu_ids if gid in parsed]
    if not matched:
        raise ValueError(
            f"No IB devices configured for local GPUs {local_gpu_ids}. "
            f"Available GPUs: {list(parsed.keys())}"
        )
    devs = list(
        dict.fromkeys(
            d.strip() for entry in matched for d in entry.split(",") if d.strip()
        )
    )
    return ",".join(devs)


def _parse_cpulist(raw: str) -> set[int]:
    cpus: set[int] = set()
    for part in raw.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.update(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _resolve_numa_cpus_for_gpus(
    server_args: Any, local_gpu_ids: List[int]
) -> Tuple[int, ...]:
    """Best-effort NUMA CPU set when all local GPUs belong to a single NUMA node."""
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_getaffinity"):
        return ()
    try:
        from sglang.srt.utils.numa_utils import get_numa_node_if_available

        nodes: set[int] = set()
        for gid in local_gpu_ids:
            node = get_numa_node_if_available(server_args, gid)
            if node is not None and node >= 0:
                nodes.add(int(node))
        if len(nodes) != 1:
            return ()
        numa_node = next(iter(nodes))
        cpulist_path = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
        if not cpulist_path.is_file():
            return ()
        node_cpus = _parse_cpulist(cpulist_path.read_text(encoding="utf-8"))
        allowed = set(os.sched_getaffinity(0))
        target = sorted(node_cpus & allowed)
        return tuple(target)
    except Exception:
        return ()


def _load_extra_config_dict(raw: str) -> dict[str, Any]:
    """Load an inline JSON string or ``@filepath`` (JSON, YAML, or TOML) into a dict."""
    if raw.startswith("@"):
        path_str = raw[1:].strip()
        if not path_str:
            raise ValueError(
                "--mm-global-cache-backend-extra-config '@' requires a file path"
            )
        cfg_path = Path(path_str).expanduser()
        if not cfg_path.is_file():
            raise ValueError(
                f"--mm-global-cache-backend-extra-config file not found: {cfg_path}"
            )
        content = cfg_path.read_text(encoding="utf-8")
        suffix = cfg_path.suffix.lower()
        try:
            if suffix in (".yaml", ".yml"):
                import yaml

                parsed = yaml.safe_load(content)
            elif suffix == ".toml":
                import tomllib

                parsed = tomllib.loads(content)
            else:
                parsed = json.loads(content)
        except Exception as exc:
            raise ValueError(
                f"Failed to parse --mm-global-cache-backend-extra-config file "
                f"{cfg_path}: {exc}"
            ) from exc
    else:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in --mm-global-cache-backend-extra-config: {exc}"
            ) from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            "--mm-global-cache-backend-extra-config must decode to a JSON object / "
            f"mapping, got {type(parsed).__name__}"
        )
    return parsed


def _normalize_extra_ib_device_value(key: str, val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        norm_map: dict[str, str] = {}
        for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, (str, int)) or isinstance(k, bool):
                raise ValueError(
                    f"--mm-global-cache-backend-extra-config[{key!r}] mapping keys "
                    f"must be GPU ids (str/int), got {type(k).__name__}"
                )
            if not isinstance(v, str):
                raise ValueError(
                    f"--mm-global-cache-backend-extra-config[{key!r}][{k!r}] "
                    f"must be a string, got {type(v).__name__}"
                )
            norm_map[str(k).strip()] = v.strip()
        return json.dumps(norm_map, sort_keys=True, separators=(",", ":"))
    raise ValueError(
        f"--mm-global-cache-backend-extra-config[{key!r}] must be a string or "
        f"per-GPU mapping, got {type(val).__name__}"
    )


def parse_mm_global_cache_extra_config(raw: Optional[str]) -> dict[str, str]:
    """Parse and validate --mm-global-cache-backend-extra-config (JSON or @file)."""
    if raw is None or not str(raw).strip():
        return {}
    if not isinstance(raw, str):
        raise ValueError(
            f"--mm-global-cache-backend-extra-config must be a JSON string or @file, "
            f"got {type(raw).__name__}"
        )
    parsed = _load_extra_config_dict(raw.strip())
    unknown = set(parsed.keys()) - ALLOWED_MM_GLOBAL_CACHE_EXTRA_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in --mm-global-cache-backend-extra-config: "
            f"{sorted(unknown)}; allowed keys: {sorted(ALLOWED_MM_GLOBAL_CACHE_EXTRA_KEYS)}"
        )

    out: dict[str, str] = {}
    if "protocol" in parsed and parsed["protocol"] is not None:
        val = parsed["protocol"]
        if not isinstance(val, str):
            raise ValueError(
                "--mm-global-cache-backend-extra-config['protocol'] must be a string, "
                f"got {type(val).__name__}"
            )
        proto = val.strip().lower()
        if proto not in ("rdma", "tcp"):
            raise ValueError(
                f"Unsupported protocol={val!r} in --mm-global-cache-backend-extra-config; "
                "expected 'rdma' or 'tcp'."
            )
        out["protocol"] = proto

    for key in ("metadata_server", "tenant_id"):
        if key in parsed and parsed[key] is not None:
            val = parsed[key]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"--mm-global-cache-backend-extra-config[{key!r}] must be a "
                    f"non-empty string, got {val!r}"
                )
            out[key] = val.strip()

    has_ib = "ib_device" in parsed and parsed["ib_device"] is not None
    has_dev = "device_name" in parsed and parsed["device_name"] is not None
    if has_ib or has_dev:
        ib_norm = (
            _normalize_extra_ib_device_value("ib_device", parsed["ib_device"])
            if has_ib
            else None
        )
        dev_norm = (
            _normalize_extra_ib_device_value("device_name", parsed["device_name"])
            if has_dev
            else None
        )
        if has_ib and has_dev and ib_norm != dev_norm:
            raise ValueError(
                "Conflicting 'ib_device' and 'device_name' in "
                f"--mm-global-cache-backend-extra-config: {parsed['ib_device']!r} vs "
                f"{parsed['device_name']!r}"
            )
        resolved_ib = ib_norm if has_ib else dev_norm
        if resolved_ib is not None:
            out["ib_device"] = resolved_ib

    return out


def _resolve_single_gpu_ib_device(raw_ib: Optional[str], gpu_id: int) -> str:
    if not raw_ib or not str(raw_ib).strip():
        return ""
    from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
        get_ib_devices_for_gpu,
    )

    try:
        return get_ib_devices_for_gpu(str(raw_ib).strip(), gpu_id) or ""
    except ValueError:
        return ""


def _read_raw_extra_config(server_args: Any) -> Optional[str]:
    cfg = _cfg_view(server_args)
    raw_extra = getattr(cfg, "mm_global_cache_backend_extra_config", None)
    if raw_extra is not None and str(raw_extra).strip():
        return str(raw_extra).strip()
    env_extra = envs.SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG.get().strip()
    return env_extra or None


def _read_explicit_mm_master(server_args: Any) -> str:
    cfg = _cfg_view(server_args)
    master = str(getattr(cfg, "mm_global_cache_mooncake_master", None) or "").strip()
    if not master:
        master = envs.SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER.get().strip()
    return master


def has_explicit_mm_mooncake_master(server_args: Any) -> bool:
    """Return True iff --mm-global-cache-mooncake-master or its env var is explicitly set."""
    return bool(_read_explicit_mm_master(server_args))


def _read_raw_dram_size(server_args: Any) -> Any:
    cfg = _cfg_view(server_args)
    raw_size = getattr(cfg, "mm_global_cache_dram_size", None)
    if raw_size is None:
        raw_size = envs.SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE.get()
    return raw_size


def _select_raw_ib_source(cfg: Any, extra: dict[str, str]) -> str:
    protocol = (extra.get("protocol") or "rdma").lower()
    if protocol != "rdma":
        return ""
    if "ib_device" in extra:
        return extra["ib_device"]
    disagg_ib = getattr(cfg, "disaggregation_ib_device", None)
    return str(disagg_ib).strip() if disagg_ib else ""


def _resolve_common_connection_fields(
    server_args: Any,
) -> tuple[dict[str, str], str, str, str, str, Optional[str]]:
    """Resolve extra config, explicit master, protocol, metadata_server, tenant_id, and routable host."""
    cfg = _cfg_view(server_args)
    extra = parse_mm_global_cache_extra_config(_read_raw_extra_config(cfg))
    master = _read_explicit_mm_master(cfg)
    protocol = (extra.get("protocol") or "rdma").lower()
    metadata_server = extra.get("metadata_server") or "P2PHANDSHAKE"
    tenant_id = extra.get("tenant_id") or "default"
    raw_host = str(getattr(cfg, "host", None) or "").strip()
    routable_host = (
        raw_host if raw_host and raw_host.lower() not in _NON_ROUTABLE_HOSTS else None
    )
    return extra, master, protocol, metadata_server, tenant_id, routable_host


def has_conflicting_kv_mooncake_consumer(server_args: Any) -> bool:
    """Return True when KV HiCache or unified external linker uses Mooncake."""
    cfg = _cfg_view(server_args)
    if bool(getattr(cfg, "enable_hierarchical_cache", False)) and (
        getattr(cfg, "hicache_storage_backend", None) == "mooncake"
    ):
        return True
    if bool(getattr(cfg, "enable_unified_cache_external_linker", False)) and (
        getattr(cfg, "unified_cache_external_linker_backend", None) == "mooncake"
    ):
        return True
    return False


def is_mm_dram_donor_enabled(server_args: Any) -> bool:
    """Return True iff a non-zero effective per-GPU DRAM donor quota is configured."""
    cfg = _cfg_view(server_args)
    raw_size = _read_raw_dram_size(cfg)
    _reject_percentage_dram_spec(raw_size)
    if is_zero_segment_spec(raw_size):
        return False
    per_gpu_bytes = int(parse_storage_size(raw_size))
    if per_gpu_bytes <= 0:
        return False
    local_gpus = max(1, len(_resolve_local_gpu_ids(cfg)))
    return align_segment_bytes(per_gpu_bytes * local_gpus) > 0


def resolve_mm_global_cache_reader_ib_device(
    server_args: Any,
    *,
    gpu_id: int = 0,
) -> str:
    """Resolve per-GPU IB device for a multimodal Mooncake global-cache reader.

    Strictly isolated from KV HiCache's ``MOONCAKE_DEVICE``.
    """
    if server_args is None:
        extra = parse_mm_global_cache_extra_config(
            envs.SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG.get().strip() or None
        )
        if (extra.get("protocol") or "rdma").lower() != "rdma":
            return ""
        raw_ib = extra.get("ib_device", "")
        return _resolve_single_gpu_ib_device(raw_ib, gpu_id) if raw_ib else ""

    cfg = _cfg_view(server_args)
    extra = parse_mm_global_cache_extra_config(_read_raw_extra_config(cfg))
    raw_ib = _select_raw_ib_source(cfg, extra)
    return _resolve_single_gpu_ib_device(raw_ib, gpu_id) if raw_ib else ""


def _resolve_legacy_mm_mooncake_config(
    cfg: Any,
    *,
    gpu_id: int = 0,
    zero_global_segment: bool = False,
    emit_warning: bool = True,
) -> dict[str, Any]:
    """Warned legacy fallback via SGLANG_HICACHE_MOONCAKE_CONFIG_PATH or MOONCAKE_MASTER/CLIENT.

    Permitted ONLY when:
    - no enabled DRAM donor (mm_global_cache_dram_size unset or 0),
    - no explicit --mm-global-cache-mooncake-master / SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER,
    - no explicit --mm-global-cache-backend-extra-config / SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG,
    - no conflicting KV HiCache or external-linker Mooncake consumer.
    """
    if is_mm_dram_donor_enabled(cfg):
        raise ValueError(
            "Multimodal DRAM donor is enabled (--mm-global-cache-dram-size / "
            "SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE), which requires an explicit "
            "--mm-global-cache-mooncake-master or SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER "
            "(legacy MOONCAKE_* / SGLANG_HICACHE_MOONCAKE_CONFIG_PATH fallback is "
            "disabled when DRAM donor is active)."
        )

    if has_conflicting_kv_mooncake_consumer(cfg):
        raise ValueError(
            "--enable-mm-global-cache cannot fall back to legacy MOONCAKE_* / "
            "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH when KV Mooncake storage "
            "(--enable-hierarchical-cache --hicache-storage-backend mooncake or "
            "--enable-unified-cache-external-linker "
            "--unified-cache-external-linker-backend mooncake) is also enabled. "
            "Set --mm-global-cache-mooncake-master or "
            "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER to isolate the multimodal "
            "cache from KV HiCache."
        )

    raw_extra = _read_raw_extra_config(cfg)
    if raw_extra is not None:
        parse_mm_global_cache_extra_config(raw_extra)
        raise ValueError(
            "--mm-global-cache-backend-extra-config / "
            "SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG requires an explicit "
            "--mm-global-cache-mooncake-master or "
            "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER and cannot be combined with "
            "legacy MOONCAKE_* / SGLANG_HICACHE_MOONCAKE_CONFIG_PATH fallback."
        )

    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
        MooncakeStoreConfig,
    )

    if envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.is_set():
        try:
            legacy_cfg = MooncakeStoreConfig.from_file()
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        legacy_source = (
            f"{envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.name}="
            f"{envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.get()!r}"
        )
    elif envs.MOONCAKE_MASTER.is_set() or envs.MOONCAKE_CLIENT.is_set():
        legacy_cfg = MooncakeStoreConfig.load_from_env()
        legacy_source = (
            "MOONCAKE_MASTER" if envs.MOONCAKE_MASTER.is_set() else "MOONCAKE_CLIENT"
        )
    else:
        raise ValueError(
            "--enable-mm-global-cache with --mm-global-cache-backend mooncake "
            "requires --mm-global-cache-mooncake-master or "
            "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER."
        )

    if legacy_cfg.enable_egm_store_pool:
        raise ValueError(
            "enable_egm_store_pool is supported only by the HiCache Mooncake "
            "store. Unset MOONCAKE_ENABLE_EGM_STORE_POOL (or the key in the "
            "Mooncake config file) for the multimodal embedding cache."
        )

    if str(legacy_cfg.protocol or "").strip().lower() != "rdma":
        legacy_cfg.device_name = ""
    elif legacy_cfg.device_name:
        legacy_cfg.device_name = legacy_cfg.device_name_for_rank(gpu_id)
    else:
        disagg_ib = getattr(cfg, "disaggregation_ib_device", None)
        if disagg_ib:
            legacy_cfg.device_name = _resolve_single_gpu_ib_device(disagg_ib, gpu_id)

    if zero_global_segment:
        legacy_cfg.global_segment_size = 0

    if emit_warning:
        msg = (
            f"Legacy Mooncake configuration fallback via {legacy_source} for "
            "--enable-mm-global-cache is deprecated and will be removed in a "
            "future release. Configure --mm-global-cache-mooncake-master "
            "(or SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER) and "
            "--mm-global-cache-backend-extra-config explicitly."
        )
        warnings.warn(msg, DeprecationWarning, stacklevel=3)
        logger.warning("%s", msg)

    return {"storage_config": legacy_cfg}


def resolve_mm_global_cache_store_kwargs(
    server_args: Any,
    *,
    gpu_id: int = 0,
    zero_global_segment: bool = False,
) -> dict[str, Any]:
    """Resolve kwargs for Encoder's MooncakeEmbeddingStore.

    Prefers explicit ``--mm-global-cache-*`` / ``SGLANG_MM_GLOBAL_CACHE_*``
    configuration (strictly isolated from KV HiCache ``MOONCAKE_*`` /
    ``SGLANG_HICACHE_MOONCAKE_CONFIG_PATH``). When no explicit MM master is set,
    allows a warned legacy fallback through ``MooncakeStoreConfig`` ONLY when no
    DRAM donor is enabled, no MM extra_config is set, and no conflicting KV
    Mooncake consumer is active.
    """
    cfg = _cfg_view(server_args)
    extra, master, protocol, metadata_server, tenant_id, routable_host = (
        _resolve_common_connection_fields(cfg)
    )
    if not master:
        return _resolve_legacy_mm_mooncake_config(
            cfg,
            gpu_id=gpu_id,
            zero_global_segment=zero_global_segment,
            emit_warning=True,
        )

    raw_ib = _select_raw_ib_source(cfg, extra)
    device_name = _resolve_single_gpu_ib_device(raw_ib, gpu_id) if raw_ib else ""

    storage_config: dict[str, Any] = {
        "master_server_address": master,
        "protocol": protocol,
        "metadata_server": metadata_server,
        "device_name": device_name,
        "tenant_id": tenant_id,
    }
    if zero_global_segment:
        storage_config["global_segment_size"] = 0
    if routable_host is not None:
        storage_config["local_hostname"] = routable_host
    return {"storage_config": storage_config}


def resolve_mm_dram_donor_config(
    server_args: Any,
    *,
    effective_mem_bytes: Optional[int] = None,
) -> Optional[ResolvedDramDonorConfig]:
    """Resolve node-level multimodal DRAM donor settings from unified --mm-global-cache-* args."""
    cfg = _cfg_view(server_args)
    raw_size = _read_raw_dram_size(cfg)
    _reject_percentage_dram_spec(raw_size)
    if is_zero_segment_spec(raw_size):
        return None

    per_gpu_bytes = int(parse_storage_size(raw_size))
    if per_gpu_bytes <= 0:
        return None

    local_gpu_ids = _resolve_local_gpu_ids(cfg)
    num_local_gpus = max(1, len(local_gpu_ids))
    if align_segment_bytes(per_gpu_bytes * num_local_gpus) <= 0:
        return None

    extra, master, protocol, metadata_server, tenant_id, routable_host = (
        _resolve_common_connection_fields(cfg)
    )
    if not master:
        raise ValueError(
            "Multimodal DRAM donor is enabled (--mm-global-cache-dram-size / "
            f"SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE={raw_size!r}), but no master address was "
            "provided. Set --mm-global-cache-mooncake-master or "
            "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER (MOONCAKE_MASTER and "
            "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH are intentionally ignored on all roles "
            "to isolate the multimodal cache from KV HiCache)."
        )

    segment_bytes = resolve_donor_dram_bytes(
        raw_size,
        effective_mem_bytes=effective_mem_bytes,
        num_local_gpus=num_local_gpus,
    )
    if segment_bytes <= 0:
        return None

    raw_ib = _select_raw_ib_source(cfg, extra)
    device_name = _resolve_donor_ib_device(raw_ib, local_gpu_ids) if raw_ib else ""
    numa_cpus = _resolve_numa_cpus_for_gpus(server_args, local_gpu_ids)
    return ResolvedDramDonorConfig(
        master_server_address=master,
        segment_bytes=segment_bytes,
        protocol=protocol,
        metadata_server=metadata_server,
        device_name=device_name,
        local_hostname=routable_host,
        tenant_id=tenant_id,
        numa_cpus=numa_cpus,
    )


def validate_mm_global_cache_args(
    server_args: Any,
    *,
    can_mount_gpu_hbm: bool = False,
) -> None:
    """Validate multimodal Mooncake global-cache and node DRAM donor CLI/env arguments."""
    from sglang.srt.arg_groups.validation_hook import validate_ib_devices

    cfg = _cfg_view(server_args)
    raw_extra = _read_raw_extra_config(cfg)
    has_raw_extra = bool(raw_extra and str(raw_extra).strip())
    extra, explicit_master, protocol, _, _, _ = _resolve_common_connection_fields(cfg)
    local_gpu_ids = _resolve_local_gpu_ids(cfg)
    model_path = str(getattr(cfg, "model_path", "") or "").lower()
    check_real_ib = model_path not in ("", "none", "dummy")

    if protocol == "rdma" and extra.get("ib_device"):
        donor_devs = _resolve_donor_ib_device(extra["ib_device"], local_gpu_ids)
        if check_real_ib and donor_devs:
            validate_ib_devices(donor_devs)

    if getattr(cfg, "enable_mm_global_cache", False) and (
        getattr(cfg, "mm_global_cache_backend", "mooncake") == "mooncake"
    ):
        if getattr(cfg, "language_only", False):
            if not explicit_master and has_conflicting_kv_mooncake_consumer(cfg):
                raise ValueError(
                    "--enable-mm-global-cache cannot fall back to legacy MOONCAKE_* / "
                    "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH when KV Mooncake storage "
                    "(--enable-hierarchical-cache --hicache-storage-backend mooncake "
                    "or --enable-unified-cache-external-linker "
                    "--unified-cache-external-linker-backend mooncake) is also enabled. "
                    "Set --mm-global-cache-mooncake-master or "
                    "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER to isolate the multimodal "
                    "cache from KV HiCache."
                )
            if not explicit_master and has_raw_extra:
                raise ValueError(
                    "--mm-global-cache-backend-extra-config / "
                    "SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG requires an explicit "
                    "--mm-global-cache-mooncake-master or "
                    "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER."
                )
        else:
            resolve_mm_global_cache_store_kwargs(
                cfg,
                gpu_id=int(getattr(cfg, "base_gpu_id", 0) or 0),
                zero_global_segment=bool(explicit_master),
            )
            if (
                explicit_master
                and not can_mount_gpu_hbm
                and not is_mm_dram_donor_enabled(cfg)
            ):
                raise ValueError(
                    "Multimodal Mooncake global cache has 0 mounted segment capacity: "
                    "GPU HBM segment mounting is disabled/unavailable, and "
                    "--mm-global-cache-dram-size / SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE is "
                    "unset or 0. Configure --mm-global-cache-dram-size to provide Host "
                    "DRAM cache capacity."
                )

    donor_cfg = resolve_mm_dram_donor_config(cfg)
    if (
        donor_cfg is not None
        and donor_cfg.protocol == "rdma"
        and donor_cfg.device_name
        and check_real_ib
    ):
        validate_ib_devices(donor_cfg.device_name)


__all__ = [
    "ALLOWED_MM_GLOBAL_CACHE_EXTRA_KEYS",
    "DEFAULT_MAX_SAFE_DRAM_FRACTION",
    "ResolvedDramDonorConfig",
    "_resolve_route_ip",
    "detect_effective_container_memory_bytes",
    "has_conflicting_kv_mooncake_consumer",
    "has_explicit_mm_mooncake_master",
    "is_mm_dram_donor_enabled",
    "is_zero_segment_spec",
    "parse_mm_global_cache_extra_config",
    "parse_segment_ratio",
    "parse_storage_size",
    "resolve_donor_dram_bytes",
    "resolve_mm_dram_donor_config",
    "resolve_mm_global_cache_reader_ib_device",
    "resolve_mm_global_cache_store_kwargs",
    "validate_mm_global_cache_args",
]
