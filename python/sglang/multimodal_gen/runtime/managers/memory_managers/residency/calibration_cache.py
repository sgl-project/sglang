# SPDX-License-Identifier: Apache-2.0
"""Disk cache for startup auto-residency warmup measurements.

Stores raw per-rank warmup measurements only -- never residency plans. On
restart, Probe A always runs live to warm kernels and validate cached records
against live layerwise use counts and bounded per-phase allocated memory drift;
planning always re-runs against the current GPU VRAM budget and H2D bandwidth.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from enum import Enum
from pathlib import Path
from typing import Any

import msgspec
import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.version import __version__ as SGLANG_VERSION

logger = init_logger(__name__)

CACHE_SCHEMA_VERSION = 1
CACHE_KEY_HEX_LEN = 32
PROBE_A_PHASE_DRIFT_MIN_BYTES = 256 * 1024**2
PROBE_A_PHASE_DRIFT_FRACTION = 0.03
SOFT_DURATION_DRIFT_LOG_FRACTION = 0.15

_CACHE_KEY_RE = re.compile(rf"^[0-9a-f]{{{CACHE_KEY_HEX_LEN}}}$")
_SKIP = object()

# Exclusion list for ServerArgs fields that never affect compute or memory
# measurements. Every other serializable ServerArgs field enters the key so
# newly added execution flags conservatively invalidate stale cache entries.
SERVER_ARGS_CACHE_KEY_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "host",
        "port",
        "broker_port",
        "scheduler_port",
        "scheduler_ports",
        "master_port",
        "nccl_port",
        "api_key",
        "admin_api_key",
        "served_model_name",
        "log_level",
        "log_requests",
        "log_requests_level",
        "enable_metrics",
        "output_path",
        "input_save_path",
        "perf_dump_path",
        "enable_torch_profiler",
        "warmup_timeout",
        "disable_warmup",
        # Mutated in-place by apply_residency_changes; excluding it keeps the
        # key identical between check_cache (before apply) and post-commit save.
        "_auto_residency_modes",
    }
)


class ProbeASignature(msgspec.Struct, frozen=True):
    """Shape and step count identifying Probe A in a cached record sequence."""

    height: int
    width: int
    num_frames: int
    num_inference_steps: int


class RuntimeHardwareInfo(msgspec.Struct, frozen=True):
    """Hardware and runtime stack identity captured in the cache key."""

    torch_version: str
    cuda_version: str | None
    cudnn_version: int | None
    driver_version: str | None
    gpu_name: str | None
    total_vram_bytes: int
    compute_capability: tuple[int, int] | None


class CacheKeyResolution(msgspec.Struct, frozen=True):
    """Resolved cache key, or ``None`` with a reason when caching is bypassed."""

    cache_key: str | None
    bypass_reason: str | None = None


class CalibrationCacheEntry(msgspec.Struct, frozen=True):
    """JSON-serialized per-rank calibration measurements (never plans)."""

    schema_version: int
    cache_key: str
    created_at_unix: int
    rank: int
    world_size: int
    probe_a_signature: ProbeASignature
    records: list[WarmupMemoryRecord]
    h2d_bandwidth_hint_bytes_per_s: float | None = None


class ProbeAValidationResult(msgspec.Struct, frozen=True):
    """Outcome of validating a live Probe A record against a cached entry."""

    valid: bool
    reason: str | None = None
    soft_drift_notes: tuple[str, ...] = ()


def probe_a_signature_of(record: WarmupMemoryRecord) -> ProbeASignature:
    return ProbeASignature(
        height=record.height,
        width=record.width,
        num_frames=record.num_frames,
        num_inference_steps=record.num_inference_steps,
    )


def _validate_cache_key_and_rank(cache_key: str, rank: int) -> None:
    if not isinstance(cache_key, str) or not _CACHE_KEY_RE.match(cache_key):
        raise ValueError(f"Invalid calibration cache key: {cache_key!r}")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ValueError(f"Invalid calibration cache rank: {rank!r}")


def _resolve_cache_root(cache_root: str | os.PathLike[str] | None) -> Path:
    if cache_root is not None:
        return Path(cache_root).expanduser()
    return Path(envs.SGLANG_DIFFUSION_CACHE_ROOT).expanduser()


def calibration_cache_entry_path(
    cache_key: str,
    *,
    rank: int,
    cache_root: str | os.PathLike[str] | None = None,
) -> Path:
    _validate_cache_key_and_rank(cache_key, rank)
    return (
        _resolve_cache_root(cache_root) / "residency" / cache_key / f"rank{rank}.json"
    )


def _detect_cuda_driver_version() -> str | None:
    if not torch.cuda.is_available():
        return None
    try:
        from sglang.multimodal_gen.third_party import pynvml

        pynvml.nvmlInit()
        try:
            raw = pynvml.nvmlSystemGetDriverVersion()
            return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    try:
        driver_int = torch._C._cuda_getDriverVersion()
        if isinstance(driver_int, int) and driver_int > 0:
            return str(driver_int)
    except Exception:
        pass
    return None


def collect_runtime_hardware_info(
    device_index: int | None = None,
) -> RuntimeHardwareInfo:
    cudnn_version = (
        int(torch.backends.cudnn.version())
        if torch.backends.cudnn.is_available()
        and torch.backends.cudnn.version() is not None
        else None
    )
    gpu_name: str | None = None
    total_vram_bytes = 0
    compute_capability: tuple[int, int] | None = None
    if torch.cuda.is_available():
        index = (
            torch.cuda.current_device() if device_index is None else int(device_index)
        )
        props = torch.cuda.get_device_properties(index)
        gpu_name = str(props.name)
        total_vram_bytes = int(props.total_memory)
        compute_capability = (int(props.major), int(props.minor))
    return RuntimeHardwareInfo(
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        cudnn_version=cudnn_version,
        driver_version=_detect_cuda_driver_version(),
        gpu_name=gpu_name,
        total_vram_bytes=total_vram_bytes,
        compute_capability=compute_capability,
    )


def _find_git_repo_root(start: Path) -> Path | None:
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _run_git(git_root: Path, *args: str) -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(
            ["git", "-C", str(git_root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"git {args[0]} failed: {error}"
    if result.returncode != 0:
        return None, f"git {args[0]} returned {result.returncode}"
    return result.stdout, None


def _resolve_code_fingerprint(
    *, repo_root: str | os.PathLike[str] | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    if repo_root is not None:
        git_root = Path(repo_root).resolve()
        if not (git_root / ".git").exists():
            git_root = None
    else:
        git_root = _find_git_repo_root(Path(__file__))

    if git_root is None:
        return {"sglang_version": SGLANG_VERSION, "git_head": None}, None

    status_out, status_err = _run_git(git_root, "status", "--porcelain")
    if status_err is not None:
        return None, status_err
    assert status_out is not None
    if status_out.strip():
        return None, "dirty git working tree"

    head_out, head_err = _run_git(git_root, "rev-parse", "HEAD")
    if head_err is not None:
        return None, head_err
    assert head_out is not None
    git_head = head_out.strip()
    if not git_head:
        return None, "git HEAD unavailable"
    return {"sglang_version": SGLANG_VERSION, "git_head": git_head}, None


def _stat_file(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return int(st.st_size), int(st.st_mtime_ns)


def _collect_dir_metadata_stats(
    root: Path,
    *,
    prefix: str,
    out: dict[str, tuple[int, int]],
    scan_children: bool,
) -> None:
    def record(file_path: Path, rel_label: str) -> None:
        stat_pair = _stat_file(file_path)
        if stat_pair is not None:
            out[rel_label] = stat_pair

    try:
        entries = sorted(os.scandir(root), key=lambda entry: entry.name)
    except OSError:
        return

    for entry in entries:
        name = entry.name
        if entry.is_file() and (
            name in ("model_index.json", "config.json")
            or name.endswith(".safetensors.index.json")
        ):
            rel = f"{prefix}/{name}" if prefix else name
            record(Path(entry.path), rel)
        elif scan_children and entry.is_dir():
            child_prefix = f"{prefix}/{name}" if prefix else name
            _collect_dir_metadata_stats(
                Path(entry.path),
                prefix=child_prefix,
                out=out,
                scan_children=False,
            )


def _collect_extra_model_paths(server_args: Any) -> list[tuple[str, str]]:
    extra_paths: list[tuple[str, str]] = []
    for map_label, mapping in (
        ("model_paths", server_args.model_paths),
        ("component_paths", server_args.component_paths),
        ("component_weights_paths", server_args.component_weights_paths),
    ):
        for comp_name, path_val in sorted(mapping.items()):
            if isinstance(path_val, str) and path_val:
                extra_paths.append((f"{map_label}:{comp_name}", path_val))
    if isinstance(server_args.transformer_weights_path, str):
        extra_paths.append(
            ("transformer_weights_path", server_args.transformer_weights_path)
        )
    if isinstance(server_args.lora_path, str):
        extra_paths.append(("lora_path", server_args.lora_path))
    return extra_paths


def _record_extra_path_stats(
    extra_paths: Sequence[tuple[str, str]],
    *,
    root_dir: Path | None,
    scanned_dirs: set[str],
    out: dict[str, tuple[int, int]],
) -> None:
    real_root = Path(os.path.realpath(root_dir)) if root_dir is not None else None
    for label, raw_path in extra_paths:
        if not os.path.exists(raw_path):
            continue
        real_path = os.path.realpath(raw_path)
        if os.path.isfile(real_path):
            stat_pair = _stat_file(Path(real_path))
            if stat_pair is not None:
                out[f"{label}:{real_path}"] = stat_pair
        elif os.path.isdir(real_path) and real_path not in scanned_dirs:
            if real_root is not None:
                try:
                    Path(real_path).relative_to(real_root)
                    continue
                except ValueError:
                    pass
            scanned_dirs.add(real_path)
            _collect_dir_metadata_stats(
                Path(real_path),
                prefix=f"{label}:{real_path}",
                out=out,
                scan_children=False,
            )


def _collect_model_fingerprint(server_args: Any) -> dict[str, Any]:
    raw_model_path = server_args.model_path
    resolved_model_path = (
        os.path.realpath(raw_model_path)
        if isinstance(raw_model_path, str) and os.path.exists(raw_model_path)
        else raw_model_path
    )
    metadata_stats: dict[str, tuple[int, int]] = {}
    scanned_dirs: set[str] = set()

    root_dir: Path | None = None
    if isinstance(resolved_model_path, str) and os.path.isdir(resolved_model_path):
        root_dir = Path(resolved_model_path)
    else:
        for comp_path in server_args.model_paths.values():
            if not isinstance(comp_path, str) or not os.path.isdir(comp_path):
                continue
            parent = Path(os.path.realpath(comp_path)).parent
            if (parent / "model_index.json").is_file():
                root_dir = parent
                break

    if root_dir is not None:
        real_root = os.path.realpath(root_dir)
        scanned_dirs.add(real_root)
        _collect_dir_metadata_stats(
            Path(real_root), prefix="", out=metadata_stats, scan_children=True
        )

    _record_extra_path_stats(
        _collect_extra_model_paths(server_args),
        root_dir=root_dir,
        scanned_dirs=scanned_dirs,
        out=metadata_stats,
    )

    sorted_files = [
        [relpath, size, mtime_ns]
        for relpath, (size, mtime_ns) in sorted(metadata_stats.items())
    ]

    return {
        "model_path": resolved_model_path,
        "revision": server_args.revision,
        "model_subfolder": server_args.model_subfolder,
        "model_variant": server_args.model_variant,
        "files": sorted_files,
        "lora": {
            "lora_path": server_args.lora_path,
            "lora_nickname": server_args.lora_nickname,
            "lora_scale": server_args.lora_scale,
            "lora_alpha": server_args.lora_alpha,
            "lora_merge_mode": server_args.lora_merge_mode,
            "lora_weight_name": server_args.lora_weight_name,
            "lora_target_modules": _canonicalize_for_key(
                server_args.lora_target_modules
            ),
            "lora_paths": _canonicalize_for_key(server_args.lora_paths),
        },
        "quantization": {
            "quantization": server_args.quantization,
            "quantization_ignored_layers": _canonicalize_for_key(
                server_args.quantization_ignored_layers
            ),
            "quantization_overrides": _canonicalize_for_key(
                server_args.quantization_overrides
            ),
            "component_quantizations": _canonicalize_for_key(
                server_args.component_quantizations
            ),
            "component_quantization_ignored_layers": _canonicalize_for_key(
                server_args.component_quantization_ignored_layers
            ),
            "component_precisions": _canonicalize_for_key(
                server_args.component_precisions
            ),
            "nunchaku_config": _canonicalize_for_key(server_args.nunchaku_config),
            "kv_cache_quant_config": _canonicalize_for_key(
                server_args.kv_cache_quant_config
            ),
        },
    }


def _canonicalize_for_key(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, Enum):
        return _canonicalize_for_key(value.value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            canon = _canonicalize_for_key(item)
            if canon is not _SKIP:
                result[str(key)] = canon
        return result
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            canon = _canonicalize_for_key(item)
            if canon is not _SKIP:
                items.append(canon)
        return items
    if isinstance(value, (set, frozenset)):
        items = []
        for item in value:
            canon = _canonicalize_for_key(item)
            if canon is not _SKIP:
                items.append(canon)
        items.sort(key=lambda elem: msgspec.json.encode(elem, order="deterministic"))
        return items
    if isinstance(value, msgspec.Struct):
        struct_dict: dict[str, Any] = {"__type__": type(value).__qualname__}
        for field_name in value.__struct_fields__:
            canon = _canonicalize_for_key(getattr(value, field_name))
            if canon is not _SKIP:
                struct_dict[field_name] = canon
        return struct_dict
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        dc_dict: dict[str, Any] = {"__type__": type(value).__qualname__}
        for dc_field in dataclasses.fields(value):
            canon = _canonicalize_for_key(getattr(value, dc_field.name))
            if canon is not _SKIP:
                dc_dict[dc_field.name] = canon
        return dc_dict
    return _SKIP


def _serialize_server_args_for_key(server_args: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(server_args) and not isinstance(server_args, type):
        field_items = [
            (dc_field.name, getattr(server_args, dc_field.name))
            for dc_field in dataclasses.fields(server_args)
        ]
    else:
        field_items = sorted(vars(server_args).items())

    serialized: dict[str, Any] = {}
    for name, value in field_items:
        if name in SERVER_ARGS_CACHE_KEY_EXCLUSIONS:
            continue
        if name == "_explicit_arg_names" and isinstance(value, (set, frozenset)):
            filtered = sorted(
                arg_name
                for arg_name in value
                if arg_name not in SERVER_ARGS_CACHE_KEY_EXCLUSIONS
            )
            serialized[name] = filtered
            continue
        canon = _canonicalize_for_key(value)
        if canon is not _SKIP:
            serialized[name] = canon
    return serialized


def compute_calibration_cache_key(
    server_args: Any,
    *,
    device_index: int | None = None,
    runtime_hw: RuntimeHardwareInfo | None = None,
    repo_root: str | os.PathLike[str] | None = None,
) -> CacheKeyResolution:
    """Compute the exclusion-list SHA-256 cache key (32 hex chars).

    Returns ``CacheKeyResolution(cache_key=None, bypass_reason=...)`` when the
    source repository is a dirty git tree so unversioned local edits cannot
    read or pollute cached measurements.
    """
    code_section, bypass_reason = _resolve_code_fingerprint(repo_root=repo_root)
    if code_section is None:
        return CacheKeyResolution(cache_key=None, bypass_reason=bypass_reason)

    hw = (
        runtime_hw
        if runtime_hw is not None
        else collect_runtime_hardware_info(device_index=device_index)
    )
    runtime_hw_section = {
        "torch_version": hw.torch_version,
        "cuda_version": hw.cuda_version,
        "cudnn_version": hw.cudnn_version,
        "driver_version": hw.driver_version,
        "gpu_name": hw.gpu_name,
        "total_vram_bytes": hw.total_vram_bytes,
        "compute_capability": (
            list(hw.compute_capability) if hw.compute_capability is not None else None
        ),
        "world_size": server_args.num_gpus,
        "tp_size": server_args.tp_size,
        "sp_size": server_args.sp_degree,
        "ulysses_degree": server_args.ulysses_degree,
        "ring_degree": server_args.ring_degree,
        "kv_gather_degree": server_args.kv_gather_degree,
        "dp_size": server_args.dp_size,
        "pp_size": server_args.pp_size,
        "cfg_parallel": server_args.enable_cfg_parallel,
        "cfg_parallel_degree": server_args.cfg_parallel_degree,
    }
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "model": _collect_model_fingerprint(server_args),
        "code": code_section,
        "runtime_hw": runtime_hw_section,
        "server_args": _serialize_server_args_for_key(server_args),
    }
    canonical = msgspec.json.encode(payload, order="deterministic")
    digest = hashlib.sha256(canonical).hexdigest()[:CACHE_KEY_HEX_LEN]
    return CacheKeyResolution(cache_key=digest)


def save_calibration_cache_entry(
    entry: CalibrationCacheEntry,
    *,
    cache_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Atomically persist one rank's calibration measurements as JSON."""
    if entry.schema_version != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported calibration cache schema_version={entry.schema_version}"
        )
    if not entry.records or not all(record.succeeded for record in entry.records):
        raise ValueError(
            "Calibration cache entries must contain only succeeded warmup records"
        )
    target_path = calibration_cache_entry_path(
        entry.cache_key, rank=entry.rank, cache_root=cache_root
    )
    residency_dir = target_path.parent.parent
    entry_dir = target_path.parent
    os.makedirs(residency_dir, mode=0o700, exist_ok=True)
    os.chmod(residency_dir, 0o700)
    os.makedirs(entry_dir, mode=0o700, exist_ok=True)
    os.chmod(entry_dir, 0o700)

    encoded = msgspec.json.format(msgspec.json.encode(entry), indent=2) + b"\n"
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".rank{entry.rank}.",
        suffix=".tmp",
        dir=str(entry_dir),
    )
    try:
        try:
            os.fchmod(fd, 0o600)
            view = memoryview(encoded)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, target_path)
    except Exception:
        with suppress(OSError):
            os.unlink(tmp_path)
        raise
    return target_path


def load_calibration_cache_entry(
    cache_key: str,
    *,
    rank: int,
    expected_world_size: int | None = None,
    cache_root: str | os.PathLike[str] | None = None,
) -> CalibrationCacheEntry | None:
    """Load and sanity-check a cached rank entry; fail closed to ``None``."""
    try:
        target_path = calibration_cache_entry_path(
            cache_key, rank=rank, cache_root=cache_root
        )
    except ValueError as error:
        logger.warning("Calibration cache path rejected: %s", error)
        return None
    if not target_path.is_file():
        return None
    try:
        raw = target_path.read_bytes()
        entry = msgspec.json.decode(raw, type=CalibrationCacheEntry)
    except (OSError, msgspec.DecodeError, msgspec.ValidationError, ValueError) as error:
        logger.warning(
            "Calibration cache entry %s is unreadable/corrupt (%s); treating as miss",
            target_path,
            error,
        )
        return None

    if entry.schema_version != CACHE_SCHEMA_VERSION:
        return None
    if entry.cache_key != cache_key or entry.rank != rank:
        return None
    if expected_world_size is not None and entry.world_size != expected_world_size:
        return None
    if not entry.records or not all(record.succeeded for record in entry.records):
        return None
    return entry


def invalidate_calibration_cache(
    cache_key: str | None,
    *,
    rank: int,
    cache_root: str | os.PathLike[str] | None = None,
) -> bool:
    """Delete one rank's cached JSON file. Missing files are a no-op."""
    if cache_key is None:
        return False
    target_path = calibration_cache_entry_path(
        cache_key, rank=rank, cache_root=cache_root
    )
    try:
        os.unlink(target_path)
    except FileNotFoundError:
        return False
    except OSError as error:
        logger.warning(
            "Failed to invalidate calibration cache entry %s: %s",
            target_path,
            error,
        )
        return False
    with suppress(OSError):
        target_path.parent.rmdir()
    return True


def _find_cached_probe_a(
    records: Sequence[WarmupMemoryRecord], signature: ProbeASignature
) -> WarmupMemoryRecord | None:
    for record in records:
        if probe_a_signature_of(record) == signature:
            return record
    return None


def _within_phase_drift_tolerance(live_bytes: int, cached_bytes: int) -> bool:
    tolerance = max(
        float(PROBE_A_PHASE_DRIFT_MIN_BYTES),
        PROBE_A_PHASE_DRIFT_FRACTION * cached_bytes,
    )
    return abs(live_bytes - cached_bytes) <= tolerance


def _collect_soft_duration_notes(
    live: WarmupMemoryRecord, cached: WarmupMemoryRecord
) -> tuple[str, ...]:
    notes: list[str] = []
    if cached.total_duration_ms > 0 and live.total_duration_ms > 0:
        ratio = (live.total_duration_ms - cached.total_duration_ms) / (
            cached.total_duration_ms
        )
        if abs(ratio) > SOFT_DURATION_DRIFT_LOG_FRACTION:
            notes.append(
                f"total_duration_ms {cached.total_duration_ms:.1f} -> "
                f"{live.total_duration_ms:.1f} ({ratio:+.1%})"
            )
    for stage_name in sorted(
        set(live.stage_duration_ms) & set(cached.stage_duration_ms)
    ):
        cached_ms = cached.stage_duration_ms[stage_name]
        live_ms = live.stage_duration_ms[stage_name]
        if cached_ms > 0 and live_ms > 0:
            ratio = (live_ms - cached_ms) / cached_ms
            if abs(ratio) > SOFT_DURATION_DRIFT_LOG_FRACTION:
                notes.append(
                    f"stage {stage_name}: {cached_ms:.1f}ms -> "
                    f"{live_ms:.1f}ms ({ratio:+.1%})"
                )
    return tuple(notes)


def validate_probe_a(
    live_probe_a: WarmupMemoryRecord,
    entry: CalibrationCacheEntry,
) -> ProbeAValidationResult:
    """Validate a live Probe A record against a cached entry.

    Hard invariants (any mismatch invalidates):
    - Probe A succeeded and matches ``entry.probe_a_signature``.
    - ``layerwise_layer_uses`` and ``layerwise_layer_uses_by_stage`` key sets
      and per-layer counts match identically.
    - ``phase_peak_allocated_bytes`` key sets match identically and each
      phase's allocated peak drift is within ``max(256 MiB, 3% * cached)``.

    Soft signals (logged only, never invalidate):
    - ``total_duration_ms`` and ``stage_duration_ms``.
    """
    if not live_probe_a.succeeded:
        return ProbeAValidationResult(valid=False, reason="live Probe A failed")

    live_sig = probe_a_signature_of(live_probe_a)
    if live_sig != entry.probe_a_signature:
        return ProbeAValidationResult(
            valid=False,
            reason=f"Probe A signature mismatch: live={live_sig}, cached={entry.probe_a_signature}",
        )

    cached_probe_a = _find_cached_probe_a(entry.records, entry.probe_a_signature)
    if cached_probe_a is None or not cached_probe_a.succeeded:
        return ProbeAValidationResult(
            valid=False, reason="cached entry missing succeeded Probe A record"
        )

    if live_probe_a.layerwise_layer_uses != cached_probe_a.layerwise_layer_uses:
        return ProbeAValidationResult(
            valid=False, reason="layerwise_layer_uses mismatch"
        )

    if (
        live_probe_a.layerwise_layer_uses_by_stage
        != cached_probe_a.layerwise_layer_uses_by_stage
    ):
        return ProbeAValidationResult(
            valid=False, reason="layerwise_layer_uses_by_stage mismatch"
        )

    live_phases = set(live_probe_a.phase_peak_allocated_bytes)
    cached_phases = set(cached_probe_a.phase_peak_allocated_bytes)
    if live_phases != cached_phases:
        return ProbeAValidationResult(
            valid=False,
            reason=(
                "phase key set mismatch: "
                f"missing={sorted(cached_phases - live_phases)}, "
                f"extra={sorted(live_phases - cached_phases)}"
            ),
        )

    if cached_phases:
        for phase in sorted(cached_phases):
            live_bytes = live_probe_a.phase_peak_allocated_bytes[phase]
            cached_bytes = cached_probe_a.phase_peak_allocated_bytes[phase]
            if not _within_phase_drift_tolerance(live_bytes, cached_bytes):
                return ProbeAValidationResult(
                    valid=False,
                    reason=(
                        f"phase {phase!r} allocated drift exceeded tolerance: "
                        f"live={live_bytes}, cached={cached_bytes}"
                    ),
                )
    elif not _within_phase_drift_tolerance(
        live_probe_a.peak_allocated_bytes, cached_probe_a.peak_allocated_bytes
    ):
        return ProbeAValidationResult(
            valid=False,
            reason=(
                "peak allocated drift exceeded tolerance: "
                f"live={live_probe_a.peak_allocated_bytes}, "
                f"cached={cached_probe_a.peak_allocated_bytes}"
            ),
        )

    return ProbeAValidationResult(
        valid=True,
        soft_drift_notes=_collect_soft_duration_notes(live_probe_a, cached_probe_a),
    )


def merge_cached_records_with_live_probe_a(
    cached_records: Sequence[WarmupMemoryRecord],
    live_probe_a: WarmupMemoryRecord,
    *,
    probe_a_signature: ProbeASignature,
) -> list[WarmupMemoryRecord]:
    """Return cached records with the Probe A entry replaced by ``live_probe_a``."""
    merged: list[WarmupMemoryRecord] = []
    replaced = False
    for record in cached_records:
        if not replaced and probe_a_signature_of(record) == probe_a_signature:
            merged.append(live_probe_a)
            replaced = True
        else:
            merged.append(record)
    if not replaced:
        merged.insert(0, live_probe_a)
    return merged
