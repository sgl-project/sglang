from __future__ import annotations

import asyncio
import atexit
import contextlib
import ctypes
import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import traceback
from typing import Any, AsyncIterator, Iterator, Optional

from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
    ALLOWED_MM_GLOBAL_CACHE_EXTRA_KEYS,
    DEFAULT_MAX_SAFE_DRAM_FRACTION,
    ResolvedDramDonorConfig,
    _resolve_route_ip,
    detect_effective_container_memory_bytes,
    has_conflicting_kv_mooncake_consumer,
    has_explicit_mm_mooncake_master,
    is_mm_dram_donor_enabled,
    is_zero_segment_spec,
    parse_mm_global_cache_extra_config,
    parse_segment_ratio,
    parse_storage_size,
    resolve_donor_dram_bytes,
    resolve_mm_dram_donor_config,
    resolve_mm_global_cache_reader_ib_device,
    resolve_mm_global_cache_store_kwargs,
    validate_mm_global_cache_args,
)

logger = logging.getLogger(__name__)

_PR_SET_PDEATHSIG = 1
_DONOR_SPAWN_ENV_LOCK = threading.Lock()


def _import_mooncake_store_cls() -> Any:
    from mooncake.store import MooncakeDistributedStore

    return MooncakeDistributedStore


class MooncakeDramSegmentDonor:
    """Lightweight 0-GPU Host DRAM segment donor client for Mooncake Store."""

    def __init__(
        self,
        *,
        master_server_address: str,
        segment_bytes: Optional[int] = None,
        segment_size: Any = None,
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
        if segment_bytes is not None:
            self.segment_bytes = int(segment_bytes)
        else:
            self.segment_bytes = resolve_donor_dram_bytes(
                segment_size,
                effective_mem_bytes=effective_mem_bytes,
                max_safe_fraction=max_safe_fraction,
                num_local_gpus=1,
            )
        if self.segment_bytes <= 0:
            raise ValueError(
                f"Resolved DRAM segment size must be positive, got {self.segment_bytes}"
            )
        self.protocol = str(protocol or "rdma").strip().lower()
        self.metadata_server = str(metadata_server or "P2PHANDSHAKE").strip()
        self.device_name = str(device_name or "")
        self.tenant_id = str(tenant_id or "default").strip() or "default"
        self.local_hostname = (
            local_hostname
            if local_hostname and local_hostname != "localhost"
            else (_resolve_route_ip(self.master_server_address) or "localhost")
        )

        os.environ.setdefault("MC_RPC_PROTOCOL", "tcp")
        if store_cls is None:
            store_cls = _import_mooncake_store_cls()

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
                f"MooncakeDramSegmentDonor setup failed with rc={rc} "
                f"(master={self.master_server_address}, host={self.local_hostname}, "
                f"bytes={self.segment_bytes}, protocol={self.protocol}, "
                f"device={self.device_name!r})"
            )
        resolved_seg_name = ""
        if hasattr(self.store, "get_hostname"):
            try:
                raw_hn = self.store.get_hostname()
                if raw_hn:
                    resolved_seg_name = str(raw_hn).strip()
            except Exception:
                resolved_seg_name = ""
        self.segment_name = resolved_seg_name or str(self.local_hostname).strip()
        logger.info(
            "MooncakeDramSegmentDonor mounted %.2f GiB Host DRAM segment %s into master %s "
            "(protocol=%s, device=%r).",
            self.segment_bytes / (1024**3),
            self.segment_name,
            self.master_server_address,
            self.protocol,
            self.device_name,
        )

    def is_alive(self) -> bool:
        return self.store is not None

    def close(self) -> None:
        store = self.store
        self.store = None
        if store is not None:
            store.close()


def _set_parent_death_signal(expected_parent_pid: int) -> bool:
    """Arm Linux PR_SET_PDEATHSIG(SIGTERM) and guard against parent-exit race."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        except Exception:
            pass
    return os.getppid() == expected_parent_pid


def _run_donor_child(
    cfg: ResolvedDramDonorConfig,
    parent_pid: int,
    ready_conn: Any,
) -> None:
    """Entry point for the spawned 0-GPU DRAM donor subprocess."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if not _set_parent_death_signal(parent_pid):
        with contextlib.suppress(Exception):
            ready_conn.close()
        return

    if (
        cfg.numa_cpus
        and sys.platform.startswith("linux")
        and hasattr(os, "sched_setaffinity")
    ):
        with contextlib.suppress(Exception):
            os.sched_setaffinity(0, set(cfg.numa_cpus))

    stop_event = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    donor: Optional[MooncakeDramSegmentDonor] = None
    try:
        donor = MooncakeDramSegmentDonor(
            master_server_address=cfg.master_server_address,
            segment_bytes=cfg.segment_bytes,
            protocol=cfg.protocol,
            metadata_server=cfg.metadata_server,
            device_name=cfg.device_name,
            local_hostname=cfg.local_hostname,
            tenant_id=cfg.tenant_id,
        )
        ready_conn.send(
            {
                "ok": True,
                "segment_name": donor.segment_name,
                "segment_bytes": donor.segment_bytes,
                "pid": os.getpid(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            }
        )
    except BaseException as exc:
        with contextlib.suppress(Exception):
            ready_conn.send(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
        if donor is not None:
            with contextlib.suppress(Exception):
                donor.close()
        return
    finally:
        with contextlib.suppress(Exception):
            ready_conn.close()

    try:
        stop_event.wait()
    finally:
        if donor is not None:
            with contextlib.suppress(Exception):
                donor.close()


class MmDramDonorHandle:
    """Parent-side lifecycle handle for the spawned 0-GPU DRAM donor subprocess."""

    def __init__(
        self,
        *,
        process: Any,
        segment_name: str,
        segment_bytes: int,
        pid: int,
        cuda_visible_devices: str = "",
        config: Optional[ResolvedDramDonorConfig] = None,
    ) -> None:
        self.process = process
        self.config = config
        self.segment_name = segment_name
        self.segment_bytes = segment_bytes
        self.pid = pid
        self.cuda_visible_devices = cuda_visible_devices
        self._closed = False
        self._lock = threading.Lock()

    def is_alive(self) -> bool:
        return (
            not self._closed
            and self.process is not None
            and bool(self.process.is_alive())
        )

    def close(self, timeout: float = 10.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self.process
            self.process = None

        atexit.unregister(self.close)
        if proc is None:
            return
        try:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=timeout)
            if proc.is_alive():
                logger.warning(
                    "MooncakeDramSegmentDonor child pid=%s did not exit within %.1fs "
                    "after SIGTERM; sending SIGKILL.",
                    self.pid,
                    timeout,
                )
                proc.kill()
                proc.join(timeout=2.0)
        except Exception:
            logger.warning(
                "Error shutting down MooncakeDramSegmentDonor child pid=%s",
                self.pid,
                exc_info=True,
            )


def _start_mm_dram_donor_subprocess(
    cfg: ResolvedDramDonorConfig,
    *,
    startup_timeout_s: float = 60.0,
    worker_target: Any = None,
) -> MmDramDonorHandle:
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    parent_pid = os.getpid()
    proc = ctx.Process(
        target=worker_target or _run_donor_child,
        args=(cfg, parent_pid, child_conn),
        name="sglang-mm-dram-donor",
        daemon=False,
    )
    # Clear CUDA_VISIBLE_DEVICES in the parent environment across fork+exec so the
    # spawned child receives CUDA_VISIBLE_DEVICES="" in execve() envp[] before any
    # sitecustomize/.pth hooks or sglang/torch module imports run.
    with _DONOR_SPAWN_ENV_LOCK:
        prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            proc.start()
        finally:
            if prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd
    child_conn.close()

    msg: Optional[dict[str, Any]] = None
    deadline = time.monotonic() + max(0.5, float(startup_timeout_s))
    try:
        while time.monotonic() < deadline:
            if parent_conn.poll(0.1):
                try:
                    msg = parent_conn.recv()
                except EOFError:
                    msg = None
                break
            if not proc.is_alive():
                if parent_conn.poll(0.0):
                    try:
                        msg = parent_conn.recv()
                    except EOFError:
                        msg = None
                break
    finally:
        with contextlib.suppress(Exception):
            parent_conn.close()

    if not msg or not msg.get("ok"):
        if proc.is_alive():
            with contextlib.suppress(Exception):
                proc.terminate()
                proc.join(timeout=5.0)
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.join(timeout=2.0)
        else:
            with contextlib.suppress(Exception):
                proc.join(timeout=1.0)
        if msg and msg.get("error"):
            tb = msg.get("traceback", "")
            raise RuntimeError(
                f"Failed to start MooncakeDramSegmentDonor subprocess: {msg['error']}"
                + (f"\n{tb}" if tb else "")
            )
        raise RuntimeError(
            "MooncakeDramSegmentDonor subprocess failed to report readiness "
            f"(exitcode={proc.exitcode}, timeout={startup_timeout_s}s)."
        )

    handle = MmDramDonorHandle(
        process=proc,
        config=cfg,
        segment_name=str(msg["segment_name"]),
        segment_bytes=int(msg["segment_bytes"]),
        pid=int(msg["pid"]),
        cuda_visible_devices=str(msg.get("cuda_visible_devices", "")),
    )
    logger.info(
        "Started 0-GPU MooncakeDramSegmentDonor subprocess pid=%d "
        "(segment_name=%s, size=%.2f GiB, master=%s, protocol=%s, ib_device=%r).",
        handle.pid,
        handle.segment_name,
        handle.segment_bytes / (1024**3),
        cfg.master_server_address,
        cfg.protocol,
        cfg.device_name,
    )
    return handle


def start_mm_dram_donor_if_enabled(
    server_args: Any,
    *,
    startup_timeout_s: float = 60.0,
    worker_target: Any = None,
) -> Optional[MmDramDonorHandle]:
    """Start the node-level 0-GPU DRAM donor subprocess when configured, else return None."""
    cfg = resolve_mm_dram_donor_config(server_args)
    if cfg is None:
        return None
    handle = _start_mm_dram_donor_subprocess(
        cfg, startup_timeout_s=startup_timeout_s, worker_target=worker_target
    )
    atexit.register(handle.close)
    return handle


@contextlib.contextmanager
def maybe_launch_mm_dram_donor(
    server_args: Any,
    *,
    startup_timeout_s: float = 60.0,
    worker_target: Any = None,
) -> Iterator[Optional[MmDramDonorHandle]]:
    """Host a 0-GPU MooncakeDramSegmentDonor child for the duration of a sync server scope."""
    handle = start_mm_dram_donor_if_enabled(
        server_args,
        startup_timeout_s=startup_timeout_s,
        worker_target=worker_target,
    )
    try:
        yield handle
    finally:
        if handle is not None:
            handle.close()


@contextlib.asynccontextmanager
async def maybe_launch_mm_dram_donor_async(
    server_args: Any,
    *,
    startup_timeout_s: float = 60.0,
    worker_target: Any = None,
) -> AsyncIterator[Optional[MmDramDonorHandle]]:
    """Async counterpart to maybe_launch_mm_dram_donor for gRPC server entrypoints."""
    handle = await asyncio.to_thread(
        start_mm_dram_donor_if_enabled,
        server_args,
        startup_timeout_s=startup_timeout_s,
        worker_target=worker_target,
    )
    try:
        yield handle
    finally:
        if handle is not None:
            await asyncio.to_thread(handle.close)


__all__ = [
    "ALLOWED_MM_GLOBAL_CACHE_EXTRA_KEYS",
    "DEFAULT_MAX_SAFE_DRAM_FRACTION",
    "MmDramDonorHandle",
    "MooncakeDramSegmentDonor",
    "ResolvedDramDonorConfig",
    "detect_effective_container_memory_bytes",
    "has_conflicting_kv_mooncake_consumer",
    "has_explicit_mm_mooncake_master",
    "is_mm_dram_donor_enabled",
    "is_zero_segment_spec",
    "maybe_launch_mm_dram_donor",
    "maybe_launch_mm_dram_donor_async",
    "parse_mm_global_cache_extra_config",
    "parse_segment_ratio",
    "parse_storage_size",
    "resolve_donor_dram_bytes",
    "resolve_mm_dram_donor_config",
    "resolve_mm_global_cache_reader_ib_device",
    "resolve_mm_global_cache_store_kwargs",
    "start_mm_dram_donor_if_enabled",
    "validate_mm_global_cache_args",
]
