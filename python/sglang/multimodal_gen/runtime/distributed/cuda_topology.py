# SPDX-License-Identifier: Apache-2.0
"""GPU links and peer access for visible CUDA devices."""

import uuid
from collections import Counter
from collections.abc import Sequence
from itertools import combinations

from sglang.multimodal_gen.runtime.platforms import cuda
from sglang.multimodal_gen.third_party import pynvml as nvml

_PCIE_PATH = {
    nvml.NVML_TOPOLOGY_SINGLE: "PIX",
    nvml.NVML_TOPOLOGY_MULTIPLE: "PXB",
    nvml.NVML_TOPOLOGY_HOSTBRIDGE: "PHB",
    nvml.NVML_TOPOLOGY_NODE: "NODE",
    nvml.NVML_TOPOLOGY_SYSTEM: "SYS",
}


def _nvlinks(handle):
    """Count active links to each direct peer and to the switch fabric."""
    direct = Counter()
    switched = 0
    for link in range(nvml.NVML_NVLINK_MAX_LINKS):
        try:
            active = nvml.nvmlDeviceGetNvLinkState(handle, link)
        except (nvml.NVMLError_InvalidArgument, nvml.NVMLError_NotSupported):
            # The GPU has fewer links than NVML's upper bound, possibly none.
            break
        if not active:
            continue
        remote = nvml.nvmlDeviceGetNvLinkRemoteDeviceType(handle, link)
        if remote == nvml.NVML_NVLINK_DEVICE_TYPE_SWITCH:
            switched += 1
        elif remote == nvml.NVML_NVLINK_DEVICE_TYPE_GPU:
            direct[nvml.nvmlDeviceGetNvLinkRemotePciInfo(handle, link).busId] += 1
        elif remote == nvml.NVML_NVLINK_DEVICE_TYPE_UNKNOWN:
            raise ValueError(f"Unknown NVLink endpoint on link {link}")
    return direct, switched


@cuda.with_nvml_context
def _link_matrix(uuids: list[uuid.UUID]) -> list[list[int | str]]:
    """Each pair has an active NVLink count or a PCIe path name."""
    handles = [nvml.nvmlDeviceGetHandleByUUID(f"GPU-{u}") for u in uuids]
    paths: list[list[int | str]] = [["X"] * len(handles) for _ in handles]
    buses = [nvml.nvmlDeviceGetPciInfo(h).busId for h in handles]
    links = [_nvlinks(h) for h in handles]
    affinity = None
    for i, j in combinations(range(len(handles)), 2):
        a, b = handles[i], handles[j]
        direct_a, switches_a = links[i]
        direct_b, switches_b = links[j]
        count = min(direct_a[buses[j]], direct_b[buses[i]])
        if switches_a and switches_b:
            # Two GPUs can attach to different, disconnected NVSwitch fabrics.
            status = nvml.nvmlDeviceGetP2PStatus(a, b, nvml.NVML_P2P_CAPS_INDEX_NVLINK)
            if status == nvml.NVML_P2P_STATUS_UNKNOWN:
                raise ValueError(f"Unknown NVLink connectivity for GPUs {i} and {j}")
            if status == nvml.NVML_P2P_STATUS_OK:
                count = min(switches_a, switches_b)
        if count:
            path = count
        else:
            level = nvml.nvmlDeviceGetTopologyCommonAncestor(a, b)
            if level not in _PCIE_PATH:
                raise ValueError(f"Unknown PCIe path {level} for GPUs {i} and {j}")
            path = _PCIE_PATH[level]
            # With a restricted CPU set NVML can report NODE across sockets.
            # GPU memory affinity still distinguishes the NUMA domains.
            if path == "NODE":
                if affinity is None:
                    affinity = [_memory_affinity(h) for h in handles]
                left, right = affinity[i], affinity[j]
                if left and right and not (left & right):
                    path = "SYS"
        paths[i][j] = paths[j][i] = path
    return paths


def _memory_affinity(handle) -> int:
    try:
        return nvml.nvmlDeviceGetMemoryAffinity(
            handle, 1, nvml.NVML_AFFINITY_SCOPE_NODE
        )[0]
    except (nvml.NVMLError_NotSupported, nvml.NVMLError_FunctionNotFound):
        return 0


def query_gpu_topology(
    ordinals: Sequence[int],
) -> tuple[list[list[int | str]], list[list[bool]]]:
    """Probe links and bidirectional peer access in the supplied CUDA ordinal order."""
    if not cuda.nvml_available:
        raise ValueError(
            "GPU topology discovery requires NVIDIA GPUs with NVML support"
        )

    from cuda.bindings import driver

    def checked(fn, *args):
        status, *result = fn(*args)
        if status != driver.CUresult.CUDA_SUCCESS:
            raise ValueError(f"{fn.__name__} failed during GPU discovery: {status}")
        return result[0] if result else None

    # CUDA ordinals can differ from NVML indices under Slurm or device masking.
    checked(driver.cuInit, 0)
    devices = [checked(driver.cuDeviceGet, i) for i in ordinals]
    num_gpus = len(devices)
    uuids = [uuid.UUID(bytes=checked(driver.cuDeviceGetUuid, d).bytes) for d in devices]
    if len(set(uuids)) != num_gpus:
        raise ValueError("GPU topology discovery requires distinct physical GPUs")
    try:
        paths = _link_matrix(uuids)
    except nvml.NVMLError as exc:
        raise ValueError(f"Cannot query GPU topology with NVML: {exc}") from exc

    peers = [[False] * num_gpus for _ in devices]
    for i, j in combinations(range(num_gpus), 2):
        a, b = devices[i], devices[j]
        peers[i][j] = peers[j][i] = bool(
            checked(driver.cuDeviceCanAccessPeer, a, b)
            and checked(driver.cuDeviceCanAccessPeer, b, a)
        )
    return paths, peers
