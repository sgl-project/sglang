"""Multi-level hardware topology detection and topology-aware rank ordering.

Aligns SGLang's logical rank space with the physical interconnect hierarchy
from outermost to innermost:

    1. ToR / Leaf Switch / IB SU   (explicitly declared via ``--tor-id``,
       ``--node-tor-ids``, ``SGLANG_TOR_ID``, or ``SLURM_TOPOLOGY_ADDR``)
    2. NVLink / MNNVL Domain       (``--nvlink-domain-id``,
       ``SGLANG_NVLINK_DOMAIN_ID``, or NVML ``nvmlDeviceGetGpuFabricInfoV``)
    3. Physical Host / Node        (``socket.gethostname()``)
    4. Intra-Node NUMA Domain      (``/sys/bus/pci/devices/<bdf>/numa_node``)
    5. Intra-Node PCIe RDMA Rail   (longest PCIe ancestor match with compute HCA)

Why ToR / Leaf Switch / IB SU is intentionally NOT auto-detected:
    External network switches live outside the host OS. Unlike intra-host and
    NVLink hardware (probed generically from Linux sysfs and NVML), Linux
    exposes no generic ``/proc`` or ``/sys`` interface for external switch
    topology:
      - Privileged fabric protocols (Ethernet LLDP 802.1AB, InfiniBand SA/SMP
        MADs) are typically blocked inside unprivileged containers and SR-IOV
        VFs.
      - RoCEv2/IB GID bit layouts are cloud/vendor-specific and non-portable.
      - Active pairwise latency probing adds startup overhead and is fragile
        under background fabric congestion.
    Therefore, ToR/SU structure must be supplied explicitly by the user or
    cluster scheduler via CLI options (``--tor-id`` / ``--node-tor-ids``) or
    orchestrator environment metadata (``SGLANG_TOR_ID`` /
    ``SLURM_TOPOLOGY_ADDR``). When omitted, all nodes share a single ToR/SU
    domain while NVLink / Node / NUMA / Rail alignment still runs automatically.

Sorting physical GPUs lexicographically by
``(tor_id, nvlink_domain_id, node_id, numa_id, rail_id)`` (while pinning
physical rank 0 at logical rank 0 and keeping every node's GPUs in the same
canonical ``rail_id`` order) delivers two properties simultaneously:

  1. Every contiguous parallel group (``Attn-TP``, ``MoE-TP``,
     ``Shared-Experts-TP``, ``TP``, ``EP``, ``CP``, ``DCP``) stays inside the
     tightest possible hardware domain (NUMA -> Node -> NVLink -> ToR/SU).
  2. Every strided cross-node group (``PP``, ``MoE-DP``, and rail-aligned RDMA
     exchanges) pairs identical ``rail_id`` slots across nodes, keeping traffic
     on 1-hop same-rail leaf switches instead of 3-hop spine detours.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import socket
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import msgspec
import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_SYSFS_IB_ROOT = Path("/sys/class/infiniband")
_SYSFS_PCI_ROOT = Path("/sys/bus/pci/devices")
_TOR_TOPOLOGY: Optional[TorTopology] = None
_RAIL_NUM_RE = re.compile(r"(\d+)$")
_RATE_GBPS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*Gb/sec", re.IGNORECASE)


# =============================================================================
# 1. Data structures & process-wide topology registry
# =============================================================================


class GpuTopoCoord(msgspec.Struct, frozen=True):
    """Per-rank physical hardware coordinates across all interconnect levels."""

    tor_id: str
    nvlink_domain_id: str
    node_id: str
    numa_id: int
    rail_id: int
    local_rank: int
    physical_rank: int


class TorTopology(msgspec.Struct, frozen=True):
    """Immutable snapshot of the cluster's multi-level hardware hierarchy."""

    world_size: int
    num_nodes: int
    gpus_per_node: int
    node_tor_ids: tuple[str, ...]
    tor_index_per_node: tuple[int, ...]
    num_tors: int
    nodes_per_tor: tuple[int, ...]
    is_uniform_tors: bool
    logical_to_physical_node: tuple[int, ...]
    physical_to_logical_node: tuple[int, ...]
    logical_to_physical_rank: tuple[int, ...]
    physical_to_logical_rank: tuple[int, ...]
    logical_rank_tor_ids: tuple[int, ...]
    physical_rank_tor_ids: tuple[int, ...] = ()
    num_nvlink_domains: int = 1
    logical_rank_nvlink_domain_ids: tuple[int, ...] = ()
    logical_rank_numa_ids: tuple[int, ...] = ()
    logical_rank_rail_ids: tuple[int, ...] = ()
    hierarchy_fanouts: tuple[int, ...] = ()

    @property
    def needs_remap(self) -> bool:
        """Whether logical-to-physical rank order differs from identity."""
        return self.logical_to_physical_rank != tuple(range(self.world_size))


def get_tor_topology() -> Optional[TorTopology]:
    """Return the active process-wide hardware topology, if discovered."""
    return _TOR_TOPOLOGY


def set_tor_topology(topology: Optional[TorTopology]) -> None:
    """Publish or clear the active process-wide hardware topology."""
    global _TOR_TOPOLOGY
    _TOR_TOPOLOGY = topology


def reset_tor_topology() -> None:
    """Clear cached topology (called by ``destroy_model_parallel``)."""
    set_tor_topology(None)


# =============================================================================
# 2. External fabric domain (ToR / Leaf Switch / IB SU) — explicit only
# =============================================================================


def parse_node_tor_ids(
    node_tor_ids: str | Sequence[str],
    *,
    nnodes: int,
) -> tuple[str, ...]:
    """Parse and validate an explicit per-node ToR/SU list (``--node-tor-ids``)."""
    if isinstance(node_tor_ids, str):
        parsed = tuple(tok.strip() for tok in node_tor_ids.split(",") if tok.strip())
    else:
        parsed = tuple(str(tok).strip() for tok in node_tor_ids if str(tok).strip())
    if len(parsed) != nnodes:
        raise ValueError(
            f"--node-tor-ids must specify exactly nnodes={nnodes} non-empty entries, "
            f"got {len(parsed)}: {parsed!r}"
        )
    return parsed


def _parse_slurm_topology_tor_id(raw_addr: str) -> Optional[str]:
    """Extract the leaf-switch prefix from Slurm's ``SLURM_TOPOLOGY_ADDR``.

    Slurm populates ``SLURM_TOPOLOGY_ADDR`` from ``topology.conf`` as a
    dot-separated switch hierarchy ending with the host name, e.g.
    ``spine0.leaf3.node12`` -> ``slurm:spine0.leaf3``.
    """
    addr = raw_addr.strip()
    if not addr:
        return None
    parts = [p.strip() for p in addr.split(".") if p.strip()]
    if len(parts) < 2:
        return None
    return "slurm:" + ".".join(parts[:-1])


def resolve_local_tor_id(
    *,
    tor_id: Optional[str] = None,
    node_tor_ids: Optional[str | Sequence[str]] = None,
    node_rank: int = 0,
    nnodes: int = 1,
) -> Optional[str]:
    """Resolve the local node's explicit ToR / Leaf Switch / IB SU ID.

    ToR/SU switch topology is intentionally NOT auto-detected from NIC GIDs or
    active latency probes (see module docstring). Resolution order:
      1. ``--tor-id`` CLI flag (per-node explicit label).
      2. ``--node-tor-ids`` CLI flag (cluster-wide list indexed by ``node_rank``).
         If both ``--tor-id`` and ``--node-tor-ids`` are supplied, they must
         agree for ``node_rank``.
      3. ``SGLANG_TOR_ID`` environment variable (e.g., K8s Downward API).
      4. ``SLURM_TOPOLOGY_ADDR`` scheduler environment variable.
      5. ``None`` (all nodes placed in a single default ToR/SU domain).
    """
    explicit_tor = tor_id.strip() if tor_id else ""
    map_tor = ""
    if node_tor_ids is not None and (
        not isinstance(node_tor_ids, str) or node_tor_ids.strip()
    ):
        parsed = parse_node_tor_ids(node_tor_ids, nnodes=nnodes)
        if not (0 <= node_rank < nnodes):
            raise ValueError(
                f"node_rank={node_rank} is out of range for nnodes={nnodes}"
            )
        map_tor = parsed[node_rank]

    if explicit_tor and map_tor and explicit_tor != map_tor:
        raise ValueError(
            f"Conflicting ToR/SU topology arguments for node_rank={node_rank}: "
            f"--tor-id={explicit_tor!r} vs --node-tor-ids[{node_rank}]={map_tor!r}"
        )
    if explicit_tor:
        return explicit_tor
    if map_tor:
        return map_tor

    env_tor = envs.SGLANG_TOR_ID.get().strip()
    if env_tor:
        return env_tor

    return _parse_slurm_topology_tor_id(os.environ.get("SLURM_TOPOLOGY_ADDR", ""))


# =============================================================================
# 3. NVML GPU helpers (PCIe BDF & NVLink / MNNVL fabric domain)
# =============================================================================


def _normalize_pci_bdf(raw_bdf: str) -> str:
    bdf = raw_bdf.strip().lower()
    # NVML formats PCI domains as 8 hex digits (e.g. "00000001:1A:00.0"), while
    # Linux sysfs uses 4 hex digits ("0001:1a:00.0") for domains <= 0xffff.
    if len(bdf) == 16 and bdf.startswith("0000") and bdf[8] == ":":
        return bdf[4:]
    return bdf


def _visible_gpu_selector(local_rank: int) -> int | str:
    """Resolve ``local_rank`` through ``CUDA_VISIBLE_DEVICES`` (index or UUID)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible.lower() not in ("all", "void", "none"):
        tokens = [t.strip() for t in visible.split(",") if t.strip()]
        if 0 <= local_rank < len(tokens):
            tok = tokens[local_rank]
            if tok.isdigit():
                return int(tok)
            if tok.startswith(("GPU-", "MIG-")):
                return tok
    return local_rank


def _get_nvml_handle(local_rank: int) -> tuple[Any, Any]:
    """Return ``(pynvml, handle)`` for ``local_rank``, supporting GPU UUIDs."""
    import pynvml

    pynvml.nvmlInit()
    selector = _visible_gpu_selector(local_rank)
    if isinstance(selector, str):
        return pynvml, pynvml.nvmlDeviceGetHandleByUUID(selector)
    return pynvml, pynvml.nvmlDeviceGetHandleByIndex(selector)


def detect_gpu_pci_bdf(*, local_rank: int) -> Optional[str]:
    """Return the normalized PCIe BDF (``0000:bb:dd.f``) for ``local_rank``."""
    try:
        pynvml, handle = _get_nvml_handle(local_rank)
        pci = pynvml.nvmlDeviceGetPciInfo(handle)
        bus_id = (
            pci.busId.decode("ascii")
            if isinstance(pci.busId, bytes)
            else str(pci.busId)
        )
        return _normalize_pci_bdf(bus_id)
    except Exception as exc:
        logger.debug(
            "Unable to probe GPU PCIe BDF via NVML for local_rank=%d: %s",
            local_rank,
            exc,
        )
        return None


def detect_local_nvlink_domain_id(
    *,
    local_rank: int,
    node_id: str,
    explicit_nvlink_domain_id: Optional[str] = None,
) -> str:
    """Detect the MNNVL / NVLink fabric domain ID (e.g., NVL72 clique).

    Resolution order:
      1. ``--nvlink-domain-id`` CLI flag.
      2. ``SGLANG_NVLINK_DOMAIN_ID`` environment override.
      3. NVML ``nvmlDeviceGetGpuFabricInfoV`` ``clusterUuid:cliqueId`` when
         fabric registration has completed with a non-zero cluster UUID.
      4. Per-node fallback ``node:<node_id>`` (single-node NVSwitch domain).
    """
    if explicit_nvlink_domain_id and explicit_nvlink_domain_id.strip():
        return explicit_nvlink_domain_id.strip()
    explicit_env = envs.SGLANG_NVLINK_DOMAIN_ID.get().strip()
    if explicit_env:
        return explicit_env

    try:
        pynvml, handle = _get_nvml_handle(local_rank)
        info = pynvml.c_nvmlGpuFabricInfoV_t()
        info.version = pynvml.nvmlGpuFabricInfo_v2
        pynvml.nvmlDeviceGetGpuFabricInfoV(handle, ctypes.byref(info))
        uuid_hex = bytes(info.clusterUuid).hex()
        completed = pynvml.NVML_GPU_FABRIC_STATE_COMPLETED
        if info.state == completed and uuid_hex != "0" * len(uuid_hex):
            return f"nvl:{uuid_hex}:{info.cliqueId}"
    except Exception as exc:
        logger.debug(
            "Falling back to per-node NVLink domain for local_rank=%d (%s): %s",
            local_rank,
            node_id,
            exc,
        )
    return f"node:{node_id}"


# =============================================================================
# 4. Intra-node NUMA detection (Linux sysfs)
# =============================================================================


def detect_gpu_numa_id(
    *,
    pci_bdf: Optional[str],
    sysfs_pci_root: Path = _SYSFS_PCI_ROOT,
) -> int:
    """Read the NUMA node for a GPU PCIe BDF from sysfs (defaults to ``0``)."""
    if not pci_bdf:
        return 0
    numa_file = sysfs_pci_root / pci_bdf / "numa_node"
    if not numa_file.is_file():
        return 0
    try:
        val = int(numa_file.read_text(encoding="ascii", errors="ignore").strip())
        return val if val >= 0 else 0
    except (OSError, ValueError):
        return 0


# =============================================================================
# 5. Intra-node compute RDMA HCA discovery & PCIe rail matching (Linux sysfs)
# =============================================================================


def _common_prefix_len(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    n = min(len(a), len(b))
    for idx in range(n):
        if a[idx] != b[idx]:
            return idx
    return n


def _extract_rail_number(dev_name: str, fallback: int) -> int:
    m = _RAIL_NUM_RE.search(dev_name)
    return int(m.group(1)) if m else fallback


def _natural_dev_sort_key(dev_name: str) -> tuple[str, int, str]:
    m = _RAIL_NUM_RE.search(dev_name)
    if m:
        return (dev_name[: m.start()], int(m.group(1)), dev_name)
    return (dev_name, -1, dev_name)


def _parse_nccl_ib_hca(raw: Optional[str]) -> tuple[Optional[list[str]], set[str]]:
    """Parse ``NCCL_IB_HCA`` into ``(positive_list, excluded_set)``.

    Follows NCCL's syntax: leading ``^`` excludes listed devices; optional
    leading ``=`` selects exact matches; optional trailing ``:<port>`` is
    stripped to yield RDMA device names.
    """
    if not raw or not raw.strip():
        return None, set()
    s = raw.strip()
    negated = s.startswith("^")
    if negated:
        s = s[1:].strip()
    if s.startswith("="):
        s = s[1:].strip()
    names = [
        tok.strip().lstrip("=").split(":", 1)[0].strip()
        for tok in s.split(",")
        if tok.strip()
    ]
    names = [n for n in names if n]
    if not names:
        return None, set()
    if negated:
        return None, set(names)
    return names, set()


def _iter_active_port_dirs(dev_dir: Path) -> list[Path]:
    """Return all ACTIVE port sysfs directories under ``<dev_dir>/ports/*``."""
    ports_dir = dev_dir / "ports"
    if not ports_dir.is_dir():
        return []
    active_ports: list[Path] = []
    for port_dir in sorted(
        ports_dir.iterdir(), key=lambda p: _natural_dev_sort_key(p.name)
    ):
        state_path = port_dir / "state"
        if not state_path.is_file():
            continue
        try:
            state_txt = state_path.read_text(encoding="ascii", errors="ignore")
        except OSError:
            continue
        if "ACTIVE" in state_txt:
            active_ports.append(port_dir)
    return active_ports


def _read_ib_dev_peak_rate_gbps(dev_dir: Path) -> Optional[float]:
    """Return the highest active port link rate (Gb/s) across all active ports."""
    rates: list[float] = []
    for port_dir in _iter_active_port_dirs(dev_dir):
        rate_path = port_dir / "rate"
        if not rate_path.is_file():
            continue
        try:
            txt = rate_path.read_text(encoding="ascii", errors="ignore")
        except OSError:
            continue
        m = _RATE_GBPS_RE.search(txt)
        if m:
            rates.append(float(m.group(1)))
    return max(rates) if rates else None


def _iter_active_ib_devices(sysfs_ib_root: Path) -> list[Path]:
    if not sysfs_ib_root.is_dir():
        return []
    return [
        dev_dir
        for dev_dir in sorted(sysfs_ib_root.iterdir())
        if _iter_active_port_dirs(dev_dir)
    ]


def _iter_compute_ib_devices(
    sysfs_ib_root: Path,
    *,
    nccl_ib_hca: Optional[str] = None,
) -> tuple[list[Path], Optional[list[str]]]:
    """Return ``(active_compute_devices, canonical_rail_order)``.

    When ``NCCL_IB_HCA`` provides a positive device list (e.g.,
    ``mlx5_0,mlx5_1,mlx5_7,...``), that list defines the canonical rail index
    table so a single DOWN port on one node never shifts rail IDs relative to
    healthy peer nodes. Otherwise, active devices within ``>= 50%`` of the
    node's peak active link rate are kept (filtering slower storage/mgmt HCAs).
    """
    raw_hca = (
        nccl_ib_hca if nccl_ib_hca is not None else os.environ.get("NCCL_IB_HCA", "")
    )
    allow_list, deny_set = _parse_nccl_ib_hca(raw_hca)
    active = _iter_active_ib_devices(sysfs_ib_root)
    if not active:
        return [], allow_list

    if allow_list is not None:
        allow_set = set(allow_list)
        matched = [d for d in active if d.name in allow_set]
        if matched:
            return matched, allow_list

    if deny_set:
        active = [d for d in active if d.name not in deny_set]
        if not active:
            return [], None

    rated = [(d, _read_ib_dev_peak_rate_gbps(d)) for d in active]
    known_rates = [r for _, r in rated if r is not None]
    if not known_rates:
        return active, None
    threshold = 0.5 * max(known_rates)
    filtered = [d for d, r in rated if r is None or r >= threshold]
    return (filtered or active), None


def match_gpu_rail_id(
    *,
    gpu_sysfs_path: Optional[Path],
    ib_device_paths: Sequence[tuple[str, Path]],
    fallback_rail_id: int,
    canonical_rail_names: Optional[Sequence[str]] = None,
) -> int:
    """Match a GPU's sysfs PCIe path to its nearest active compute RDMA rail NIC.

    Uses longest common PCIe ancestor path depth (identifying PXB / PIX
    same-switch NICs on rail-optimized InfiniBand and RoCEv2 nodes).
    Returns a dense 0-based rail index when compute devices carry sparse
    ``mlx5_<N>`` numbering (e.g., ``mlx5_0, 1, 7, 8, 9, 10, 12, 13`` -> ``0..7``),
    while preserving explicit rail numbers like ``rdma_vf_rail4`` -> ``4`` and
    honoring ``canonical_rail_names`` (e.g. from ``NCCL_IB_HCA``) when supplied.
    """
    if gpu_sysfs_path is None or not ib_device_paths:
        return fallback_rail_id
    gpu_parts = gpu_sysfs_path.parts
    best_depth = -1
    best_name: Optional[str] = None
    best_key: Optional[tuple[str, int, str]] = None
    for dev_name, nic_path in ib_device_paths:
        depth = _common_prefix_len(gpu_parts, nic_path.parts)
        key = _natural_dev_sort_key(dev_name)
        if depth > best_depth or (
            depth == best_depth and (best_key is None or key < best_key)
        ):
            best_depth = depth
            best_name = dev_name
            best_key = key
    # Require sharing at least the PCI root bridge (/sys/devices/pciXXXX:YY).
    if best_name is None or best_depth < 4:
        return fallback_rail_id
    # Explicit canonical order (e.g. NCCL_IB_HCA) keeps rail indices stable
    # across nodes even if one port is DOWN on a single host.
    if canonical_rail_names is not None and best_name in canonical_rail_names:
        return list(canonical_rail_names).index(best_name)
    # Honor explicit rail<N> names; otherwise normalize sparse mlx5_* to 0..K-1.
    if "rail" in best_name.lower():
        return _extract_rail_number(best_name, fallback_rail_id)
    ordered_names = sorted(
        (name for name, _ in ib_device_paths), key=_natural_dev_sort_key
    )
    return ordered_names.index(best_name)


def detect_gpu_rail_id(
    *,
    pci_bdf: Optional[str],
    local_rank: int,
    sysfs_ib_root: Path = _SYSFS_IB_ROOT,
    sysfs_pci_root: Path = _SYSFS_PCI_ROOT,
    nccl_ib_hca: Optional[str] = None,
) -> int:
    """Detect the local GPU's PCIe-adjacent compute RDMA rail index."""
    if not pci_bdf:
        return local_rank
    gpu_dir = sysfs_pci_root / pci_bdf
    if not gpu_dir.exists():
        logger.debug("GPU sysfs path %s not found; rail_id=%d", gpu_dir, local_rank)
        return local_rank
    try:
        gpu_resolved = gpu_dir.resolve()
    except OSError as exc:
        logger.debug("Failed to resolve GPU sysfs path %s: %s", gpu_dir, exc)
        return local_rank

    compute_devs, canonical_order = _iter_compute_ib_devices(
        sysfs_ib_root, nccl_ib_hca=nccl_ib_hca
    )
    ib_paths: list[tuple[str, Path]] = []
    for dev_dir in compute_devs:
        dev_link = dev_dir / "device"
        if not dev_link.exists():
            continue
        try:
            ib_paths.append((dev_dir.name, dev_link.resolve()))
        except OSError:
            continue
    if not ib_paths:
        logger.debug(
            "No active compute RDMA devices under %s; rail_id=%d",
            sysfs_ib_root,
            local_rank,
        )
    return match_gpu_rail_id(
        gpu_sysfs_path=gpu_resolved,
        ib_device_paths=ib_paths,
        fallback_rail_id=local_rank,
        canonical_rail_names=canonical_order,
    )


def detect_local_gpu_coord(
    *,
    physical_rank: int,
    local_rank: int,
    local_tor_id: Optional[str] = None,
    node_tor_ids: Optional[str | Sequence[str]] = None,
    node_rank: int = 0,
    nnodes: int = 1,
    nvlink_domain_id: Optional[str] = None,
    sysfs_ib_root: Path = _SYSFS_IB_ROOT,
    sysfs_pci_root: Path = _SYSFS_PCI_ROOT,
) -> GpuTopoCoord:
    """Build the complete hardware coordinate tuple for this GPU process.

    ToR/SU (``tor_id``) comes exclusively from explicit CLI / orchestrator
    declarations (never auto-probed from NIC GIDs). NVLink domain, NUMA, and
    PCIe RDMA rail coordinates are probed from NVML and Linux sysfs.
    """
    node_id = socket.gethostname()
    resolved_tor = (
        resolve_local_tor_id(
            tor_id=local_tor_id,
            node_tor_ids=node_tor_ids,
            node_rank=node_rank,
            nnodes=nnodes,
        )
        or "default"
    )
    resolved_nvl = detect_local_nvlink_domain_id(
        local_rank=local_rank,
        node_id=node_id,
        explicit_nvlink_domain_id=nvlink_domain_id,
    )
    pci_bdf = detect_gpu_pci_bdf(local_rank=local_rank)
    numa_id = detect_gpu_numa_id(pci_bdf=pci_bdf, sysfs_pci_root=sysfs_pci_root)
    rail_id = detect_gpu_rail_id(
        pci_bdf=pci_bdf,
        local_rank=local_rank,
        sysfs_ib_root=sysfs_ib_root,
        sysfs_pci_root=sysfs_pci_root,
    )
    return GpuTopoCoord(
        tor_id=resolved_tor,
        nvlink_domain_id=resolved_nvl,
        node_id=node_id,
        numa_id=numa_id,
        rail_id=rail_id,
        local_rank=local_rank,
        physical_rank=physical_rank,
    )


# =============================================================================
# 6. Multi-level topology builder & rank remapping
# =============================================================================


def _compute_hierarchy_fanouts(
    *,
    num_tors: int,
    num_nvlink_domains: int,
    num_nodes: int,
    gpus_per_node: int,
    is_uniform_tors: bool,
    is_uniform_cliques: bool,
) -> tuple[int, ...]:
    """Compute uniform tree fanouts whose product equals ``world_size``."""
    fanouts: list[int] = []
    outer = 1
    if is_uniform_tors and num_tors > 1 and num_nodes % num_tors == 0:
        fanouts.append(num_tors)
        outer = num_tors
    if (
        is_uniform_cliques
        and num_nvlink_domains > outer
        and num_nvlink_domains < num_nodes
        and num_nvlink_domains % outer == 0
        and num_nodes % num_nvlink_domains == 0
    ):
        fanouts.append(num_nvlink_domains // outer)
        outer = num_nvlink_domains
    if num_nodes > outer and num_nodes % outer == 0:
        fanouts.append(num_nodes // outer)
    if gpus_per_node > 1:
        fanouts.append(gpus_per_node)
    return tuple(fanouts)


def build_hierarchy_topology(*, coords: Sequence[GpuTopoCoord]) -> TorTopology:
    """Build a multi-level topology-aligned rank permutation from per-GPU coords.

    Ordering hierarchy (outermost -> innermost):
      1. ``tor_id`` (physical rank 0's ToR first, then first-seen order)
      2. ``nvlink_domain_id`` (rank 0's domain first, then first-seen order)
      3. ``node_id`` (rank 0's node first, then first-seen order)
      4. Intra-node ``(numa_id, rail_id)`` in the same canonical cyclic order
         anchored at physical rank 0's ``(numa_id, rail_id)`` on EVERY node.

    This guarantees:
      - Physical rank 0 is always mapped to logical rank 0.
      - Contiguous parallel groups stay inside NUMA -> Node -> NVLink -> ToR.
      - Strided cross-node groups align identical ``rail_id`` slots across nodes.
    """
    if not coords:
        raise ValueError("coords must be non-empty")

    by_phys = sorted(coords, key=lambda c: c.physical_rank)
    world_size = len(by_phys)
    if [c.physical_rank for c in by_phys] != list(range(world_size)):
        raise ValueError(
            "coords must cover physical ranks 0..world_size-1 exactly once"
        )

    # Group GPUs by physical node in first-seen physical rank order.
    node_order_phys: list[str] = []
    node_to_gpus: dict[str, list[GpuTopoCoord]] = {}
    for c in by_phys:
        if c.node_id not in node_to_gpus:
            node_order_phys.append(c.node_id)
            node_to_gpus[c.node_id] = []
        node_to_gpus[c.node_id].append(c)

    num_nodes = len(node_order_phys)
    gpus_per_node = len(node_to_gpus[node_order_phys[0]])
    if any(len(node_to_gpus[nid]) != gpus_per_node for nid in node_order_phys):
        raise ValueError("all nodes must have the same number of GPUs")

    # First-seen ordering for ToRs and NVLink domains (rank 0 is always index 0).
    tor_order: list[str] = []
    clique_order: list[str] = []
    node_tor_raw: list[str] = []
    node_clique_raw: list[str] = []
    for nid in node_order_phys:
        c0 = node_to_gpus[nid][0]
        node_tor_raw.append(c0.tor_id)
        node_clique_raw.append(c0.nvlink_domain_id)
        if c0.tor_id not in tor_order:
            tor_order.append(c0.tor_id)
        if c0.nvlink_domain_id not in clique_order:
            clique_order.append(c0.nvlink_domain_id)

    tor_to_idx = {tid: idx for idx, tid in enumerate(tor_order)}
    clique_to_idx = {cid: idx for idx, cid in enumerate(clique_order)}

    # Sort physical nodes lexicographically by (tor_idx, clique_idx, phys_node).
    phys_nodes_sorted = sorted(
        range(num_nodes),
        key=lambda pn: (
            tor_to_idx[node_tor_raw[pn]],
            clique_to_idx[node_clique_raw[pn]],
            pn,
        ),
    )
    logical_to_physical_node = tuple(phys_nodes_sorted)
    phys_to_log_node = [0] * num_nodes
    for log_n, phys_n in enumerate(logical_to_physical_node):
        phys_to_log_node[phys_n] = log_n

    tor_counts = Counter(node_tor_raw)
    nodes_per_tor = tuple(tor_counts[tid] for tid in tor_order)
    is_uniform_tors = len(set(nodes_per_tor)) == 1
    clique_counts = Counter(node_clique_raw)
    is_uniform_cliques = len(set(clique_counts.values())) == 1

    # Anchor intra-node canonical ordering at physical rank 0's (numa, rail).
    r0 = by_phys[0]
    r0_numa = r0.numa_id
    r0_rail = r0.rail_id
    max_rail_span = max((c.rail_id for c in by_phys), default=0) + 1
    rail_mod = max(gpus_per_node, max_rail_span, 1)

    logical_to_physical_rank_list: list[int] = []
    logical_rank_tor_list: list[int] = []
    logical_rank_clique_list: list[int] = []
    logical_rank_numa_list: list[int] = []
    logical_rank_rail_list: list[int] = []

    for phys_n in logical_to_physical_node:
        nid = node_order_phys[phys_n]
        t_idx = tor_to_idx[node_tor_raw[phys_n]]
        c_idx = clique_to_idx[node_clique_raw[phys_n]]
        sorted_gpus = sorted(
            node_to_gpus[nid],
            key=lambda g: (
                0 if g.numa_id == r0_numa else 1,
                g.numa_id,
                (g.rail_id - r0_rail) % rail_mod,
                g.rail_id,
                g.local_rank,
            ),
        )
        for g in sorted_gpus:
            logical_to_physical_rank_list.append(g.physical_rank)
            logical_rank_tor_list.append(t_idx)
            logical_rank_clique_list.append(c_idx)
            logical_rank_numa_list.append(g.numa_id)
            logical_rank_rail_list.append(g.rail_id)

    logical_to_physical_rank = tuple(logical_to_physical_rank_list)
    phys_to_log_rank = [0] * world_size
    for log_r, phys_r in enumerate(logical_to_physical_rank):
        phys_to_log_rank[phys_r] = log_r
    physical_rank_tor_ids = tuple(
        logical_rank_tor_list[phys_to_log_rank[phys_r]] for phys_r in range(world_size)
    )

    fanouts = _compute_hierarchy_fanouts(
        num_tors=len(tor_order),
        num_nvlink_domains=len(clique_order),
        num_nodes=num_nodes,
        gpus_per_node=gpus_per_node,
        is_uniform_tors=is_uniform_tors,
        is_uniform_cliques=is_uniform_cliques,
    )

    return TorTopology(
        world_size=world_size,
        num_nodes=num_nodes,
        gpus_per_node=gpus_per_node,
        node_tor_ids=tuple(node_tor_raw),
        tor_index_per_node=tuple(tor_to_idx[tid] for tid in node_tor_raw),
        num_tors=len(tor_order),
        nodes_per_tor=nodes_per_tor,
        is_uniform_tors=is_uniform_tors,
        logical_to_physical_node=logical_to_physical_node,
        physical_to_logical_node=tuple(phys_to_log_node),
        logical_to_physical_rank=logical_to_physical_rank,
        physical_to_logical_rank=tuple(phys_to_log_rank),
        logical_rank_tor_ids=tuple(logical_rank_tor_list),
        physical_rank_tor_ids=physical_rank_tor_ids,
        num_nvlink_domains=len(clique_order),
        logical_rank_nvlink_domain_ids=tuple(logical_rank_clique_list),
        logical_rank_numa_ids=tuple(logical_rank_numa_list),
        logical_rank_rail_ids=tuple(logical_rank_rail_list),
        hierarchy_fanouts=fanouts,
    )


def build_tor_topology(
    *,
    node_tor_ids: Sequence[str],
    gpus_per_node: int,
) -> TorTopology:
    """Convenience wrapper building a ``TorTopology`` from per-node ToR IDs."""
    num_nodes = len(node_tor_ids)
    if num_nodes < 1:
        raise ValueError("node_tor_ids must be non-empty")
    if gpus_per_node < 1:
        raise ValueError(f"gpus_per_node must be >= 1, got {gpus_per_node}")

    coords = [
        GpuTopoCoord(
            tor_id=node_tor_ids[node_idx],
            nvlink_domain_id=f"node:{node_idx}",
            node_id=f"node-{node_idx}",
            numa_id=0,
            rail_id=local_gpu,
            local_rank=local_gpu,
            physical_rank=node_idx * gpus_per_node + local_gpu,
        )
        for node_idx in range(num_nodes)
        for local_gpu in range(gpus_per_node)
    ]
    return build_hierarchy_topology(coords=coords)


def remap_group_ranks(
    *,
    group_ranks: Sequence[Sequence[int]],
    topology: Optional[TorTopology],
    sort_ranks: bool = True,
) -> list[list[int]]:
    """Map logical rank lists through ``topology.logical_to_physical_rank``.

    When ``sort_ranks=True`` (default, required for collective groups that use
    ``all_to_all_single`` / ``all_gather``), each group's member list is sorted
    ascending to match PyTorch ``c10d.new_group()``'s internal rank ordering.
    Pass ``sort_ranks=False`` for ``_PP`` so pipeline stage order is preserved.
    """
    if topology is None or not topology.needs_remap:
        return [list(group) for group in group_ranks]
    l2p = topology.logical_to_physical_rank
    if sort_ranks:
        return [sorted(l2p[r] for r in group) for group in group_ranks]
    return [[l2p[r] for r in group] for group in group_ranks]


def gather_cluster_tor_topology(
    *,
    cpu_group,
    world_size: int,
    gpus_per_node: int,
    local_rank: Optional[int] = None,
    physical_rank: Optional[int] = None,
    local_tor_id: Optional[str] = None,
    node_tor_ids: Optional[str | Sequence[str]] = None,
    node_rank: int = 0,
    nnodes: int = 1,
    nvlink_domain_id: Optional[str] = None,
) -> Optional[TorTopology]:
    """Gather per-GPU hardware coordinates across ``cpu_group`` and build ``TorTopology``."""
    if gpus_per_node < 1 or world_size < 1 or world_size % gpus_per_node != 0:
        return None

    phys_r = (
        physical_rank
        if physical_rank is not None
        else torch.distributed.get_rank(group=cpu_group)
    )
    loc_r = local_rank if local_rank is not None else (phys_r % gpus_per_node)
    coord = detect_local_gpu_coord(
        physical_rank=phys_r,
        local_rank=loc_r,
        local_tor_id=local_tor_id,
        node_tor_ids=node_tor_ids,
        node_rank=node_rank,
        nnodes=nnodes,
        nvlink_domain_id=nvlink_domain_id,
    )
    gathered: list[Optional[GpuTopoCoord]] = [None] * world_size
    torch.distributed.all_gather_object(gathered, coord, group=cpu_group)
    if any(c is None for c in gathered):
        return None
    valid_coords = [c for c in gathered if c is not None]
    return build_hierarchy_topology(coords=valid_coords)
