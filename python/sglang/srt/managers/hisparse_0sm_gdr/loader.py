from __future__ import annotations

import fcntl
import hashlib
import importlib
import logging
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_MODULE_NAME = "hisparse_rdma_0sm_v11"
_SOURCE_PATH = Path(__file__).resolve().parent / "hisparse_rdma_0sm_v11.cu"


def _parse_cpu_list(spec: str) -> List[int]:
    cpus: List[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _get_physical_gpu_id(dev_id: int) -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if dev_id < len(parts) and parts[dev_id].isdigit():
            return int(parts[dev_id])
    return dev_id


def _get_gpu_pci_bus_id(dev_id: int) -> Optional[str]:
    try:
        props = torch.cuda.get_device_properties(dev_id)
        domain = getattr(props, "pci_domain_id", 0)
        bus = getattr(props, "pci_bus_id", None)
        device = getattr(props, "pci_device_id", None)
        if bus is not None and device is not None:
            return f"{domain:04x}:{bus:02x}:{device:02x}.0"
    except Exception:
        pass
    return None


def _read_sysfs_text(path: Path) -> Optional[str]:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _is_ib_device_active(ib_dir: Path) -> bool:
    state = _read_sysfs_text(ib_dir / "ports" / "1" / "state")
    if state is None:
        return True
    return "ACTIVE" in state.upper()


def _natural_sort_key(name: str):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def _discover_rdma_nic(dev_id: int, phys_dev_id: int, gpu_numa: Optional[int]) -> str:
    # 1. Explicit comma-separated NIC list (highest priority).
    explicit_list = os.environ.get("SGLANG_HISPARSE_RDMA_NICS", "").strip()
    if explicit_list:
        nics = [x.strip() for x in explicit_list.split(",") if x.strip()]
        if not nics:
            raise ValueError("SGLANG_HISPARSE_RDMA_NICS is empty")
        return nics[dev_id % len(nics)]

    # 2. Explicit prefix / offset / div override.
    if any(
        k in os.environ
        for k in (
            "SGLANG_HISPARSE_RDMA_NIC_PREFIX",
            "SGLANG_HISPARSE_RDMA_NIC_OFFSET",
            "SGLANG_HISPARSE_RDMA_NIC_DIV",
        )
    ):
        prefix = os.environ.get("SGLANG_HISPARSE_RDMA_NIC_PREFIX", "mlx5_bond_")
        div = max(1, int(os.environ.get("SGLANG_HISPARSE_RDMA_NIC_DIV", "1")))
        if "SGLANG_HISPARSE_RDMA_NIC_OFFSET" in os.environ:
            offset = int(os.environ["SGLANG_HISPARSE_RDMA_NIC_OFFSET"])
            return f"{prefix}{offset + (dev_id // div)}"
        return f"{prefix}{phys_dev_id // div}"

    # 3. Auto-discovery from /sys/class/infiniband.
    ib_root = Path("/sys/class/infiniband")
    if not ib_root.is_dir():
        raise RuntimeError(
            "No /sys/class/infiniband found; set SGLANG_HISPARSE_RDMA_NICS explicitly "
            "or unset SGLANG_HISPARSE_0SM_MODE to use standard HiSparse."
        )

    all_devs = sorted(
        (p for p in ib_root.iterdir() if p.is_dir()),
        key=lambda p: _natural_sort_key(p.name),
    )
    active_devs = [p for p in all_devs if _is_ib_device_active(p)] or all_devs
    active_names = {p.name for p in active_devs}

    for candidate in (f"mlx5_bond_{phys_dev_id}", f"mlx5_{phys_dev_id}"):
        if candidate in active_names:
            return candidate

    if gpu_numa is not None and gpu_numa >= 0:
        same_numa = []
        for p in active_devs:
            numa_txt = _read_sysfs_text(p / "device" / "numa_node")
            if numa_txt is not None:
                try:
                    if int(numa_txt) == gpu_numa:
                        same_numa.append(p.name)
                except ValueError:
                    pass
        if same_numa:
            return same_numa[dev_id % len(same_numa)]

    if active_devs:
        return active_devs[phys_dev_id % len(active_devs)].name

    raise RuntimeError(
        "No RDMA devices detected under /sys/class/infiniband; "
        "set SGLANG_HISPARSE_RDMA_NICS explicitly."
    )


def _discover_base_cpu(
    dev_id: int, pci_bus_id: Optional[str], num_threads: int
) -> int:
    stride = max(
        num_threads, int(os.environ.get("SGLANG_HISPARSE_RDMA_CPU_STRIDE", "8"))
    )
    if "SGLANG_HISPARSE_RDMA_BASE_CPU" in os.environ:
        raw = int(os.environ["SGLANG_HISPARSE_RDMA_BASE_CPU"])
        if raw < 0:
            return -1
        return raw + dev_id * stride

    allowed: Optional[set[int]] = None
    try:
        allowed = set(os.sched_getaffinity(0))
    except Exception:
        allowed = None

    local_cpus: List[int] = []
    if pci_bus_id is not None:
        cpulist = _read_sysfs_text(
            Path("/sys/bus/pci/devices") / pci_bus_id / "local_cpulist"
        )
        if cpulist:
            local_cpus = _parse_cpu_list(cpulist)

    if allowed is not None:
        if local_cpus:
            local_cpus = [c for c in local_cpus if c in allowed]
        else:
            local_cpus = sorted(allowed)

    if len(local_cpus) < num_threads:
        return -1

    # Collect starting indices that have a contiguous run of at least num_threads CPUs
    # (worker_loop_mt pins thread tid to cpu_core + tid).
    cpu_set = set(local_cpus)
    contiguous_bases = [
        c for c in local_cpus if all((c + t) in cpu_set for t in range(num_threads))
    ]
    if not contiguous_bases:
        return -1

    # Pick non-overlapping disjoint blocks per local GPU rank.
    picked: List[int] = []
    next_min = -1
    for c in contiguous_bases:
        if c >= next_min:
            picked.append(c)
            next_min = c + stride
    if len(picked) <= dev_id:
        picked = []
        next_min = -1
        for c in contiguous_bases:
            if c >= next_min:
                picked.append(c)
                next_min = c + num_threads
    if not picked:
        return -1
    return picked[dev_id % len(picked)]


def resolve_rdma_nic_and_cpu(
    dev_id: int, num_threads: int = 4
) -> Tuple[str, int]:
    """Resolve the RDMA NIC and worker base CPU core for a local CUDA device."""
    phys_dev_id = _get_physical_gpu_id(dev_id)
    pci_bus_id = _get_gpu_pci_bus_id(dev_id)
    gpu_numa: Optional[int] = None
    if pci_bus_id is not None:
        numa_txt = _read_sysfs_text(
            Path("/sys/bus/pci/devices") / pci_bus_id / "numa_node"
        )
        if numa_txt is not None:
            try:
                gpu_numa = int(numa_txt)
            except ValueError:
                gpu_numa = None

    nic_name = _discover_rdma_nic(dev_id, phys_dev_id, gpu_numa)
    base_cpu = _discover_base_cpu(dev_id, pci_bus_id, num_threads)
    return nic_name, base_cpu


def _detect_cuda_arch_flag() -> Optional[str]:
    override = os.environ.get("SGLANG_HISPARSE_0SM_CUDA_ARCH", "").strip()
    if override:
        return f"-gencode=arch=compute_{override},code=sm_{override}"
    try:
        maj, minor = torch.cuda.get_device_capability()
        suffix = "a" if maj >= 9 else ""
        arch = f"{maj}{minor}{suffix}"
        return f"-gencode=arch=compute_{arch},code=sm_{arch}"
    except Exception:
        return None


def load_hisparse_rdma_0sm_v11():
    """Load (or JIT-compile once with cross-rank locking) the 0-SM GDR v11 extension."""
    prebuilt_dir = os.environ.get("SGLANG_HISPARSE_0SM_SO_DIR", "").strip()
    if prebuilt_dir:
        if prebuilt_dir not in sys.path:
            sys.path.insert(0, prebuilt_dir)
        return importlib.import_module(_MODULE_NAME)

    if not _SOURCE_PATH.is_file():
        raise FileNotFoundError(
            f"HiSparse 0-SM GDR CUDA source not found at {_SOURCE_PATH}"
        )

    src_hash = hashlib.sha256(_SOURCE_PATH.read_bytes()).hexdigest()[:12]
    arch_flag = _detect_cuda_arch_flag()
    arch_tag = (
        arch_flag.split("sm_")[-1]
        if arch_flag and "sm_" in arch_flag
        else "default"
    )
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    torch_tag = torch.__version__.split("+")[0].replace(".", "_")

    cache_root = Path(
        os.environ.get(
            "SGLANG_HISPARSE_0SM_CACHE_DIR",
            os.path.join(
                os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
                "sglang",
                "hisparse_0sm_v11",
            ),
        )
    )
    build_dir = cache_root / f"{arch_tag}_{py_tag}_pt{torch_tag}_{src_hash}"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / "build.lock"

    extra_cuda_cflags = ["-O3", "-std=c++20", "--use_fast_math"]
    if arch_flag:
        extra_cuda_cflags.append(arch_flag)

    from torch.utils.cpp_extension import load

    with open(lock_path, "w") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        try:
            logger.info(
                "[HiSparse 0-SM GDR v11] Loading JIT extension from %s (arch=%s)",
                build_dir,
                arch_tag,
            )
            return load(
                name=_MODULE_NAME,
                sources=[str(_SOURCE_PATH)],
                build_directory=str(build_dir),
                extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=extra_cuda_cflags,
                extra_ldflags=["-libverbs", "-lcuda", "-lpthread"],
                verbose=os.environ.get("SGLANG_HISPARSE_0SM_BUILD_VERBOSE", "0") == "1",
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to JIT-compile HiSparse 0-SM GDR extension "
                f"({_SOURCE_PATH}). Ensure CUDA nvcc and libibverbs headers "
                "(<infiniband/verbs.h>, libibverbs-dev) are installed, or "
                "point SGLANG_HISPARSE_0SM_SO_DIR to a prebuilt directory."
            ) from exc
        finally:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
