# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/custom_all_reduce_utils.py

import ctypes
import json
import logging
import os
import pickle
import re
import socket
import subprocess
import sys
import tempfile
import threading
from functools import wraps
from hashlib import sha256
from itertools import product
from typing import Callable, Dict, List, Optional, Sequence, TypeVar

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from typing_extensions import ParamSpec

from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs as sglang_envs
from sglang.srt.utils import is_cuda, is_hip, is_musa
from sglang.srt.utils.cuda_vmm_utils import (
    _gpu_fabric_clique,
    get_physical_device_id,
)

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_musa = is_musa()

if _is_cuda:
    try:
        import pynvml
    except ImportError as e:
        logger.warning("Failed to import pynvml with %r", e)

if _is_musa:
    try:
        import pymtml as pynvml
    except ImportError as e:
        logger.warning("Failed to import pymtml with %r", e)

if _is_hip:
    try:
        from amdsmi import (
            AmdSmiException,
            amdsmi_get_processor_handles,
            amdsmi_init,
            amdsmi_shut_down,
            amdsmi_topo_get_link_type,
        )
    except ImportError as e:
        logger.warning("Failed to import amdsmi with %r", e)

_P = ParamSpec("_P")
_R = TypeVar("_R")


def update_environment_variables(envs: Dict[str, str]):
    for k, v in envs.items():
        if k in os.environ and os.environ[k] != v:
            logger.warning(
                "Overwriting environment variable %s from '%s' to '%s'",
                k,
                os.environ[k],
                v,
            )
        os.environ[k] = v


def producer(
    batch_src: Sequence[int],
    producer_queue,
    consumer_queue,
    result_queue,
    cuda_visible_devices: Optional[str] = None,
):
    if cuda_visible_devices is not None:
        update_environment_variables({"CUDA_VISIBLE_DEVICES": cuda_visible_devices})

    lib = CudaRTLibrary()
    for i in batch_src:
        lib.cudaSetDevice(i)
        pointer = lib.cudaMalloc(1024)
        lib.cudaMemset(pointer, 1, 1024)
        lib.cudaDeviceSynchronize()
        handle = lib.cudaIpcGetMemHandle(pointer)
        producer_queue.put(handle)
        open_success = consumer_queue.get()
        if open_success:
            # use two queues to simulate barrier
            producer_queue.put(0)
            consumer_queue.get()
            # check if the memory is modified
            host_data = (ctypes.c_char * 1024)()
            lib.cudaMemcpy(host_data, pointer, 1024)  # type: ignore
            for i in range(1024):
                if ord(host_data[i]) != 2:
                    open_success = False
                    break
        result_queue.put(open_success)
        lib.cudaDeviceReset()


def consumer(
    batch_tgt: Sequence[int],
    producer_queue,
    consumer_queue,
    result_queue,
    cuda_visible_devices: Optional[str] = None,
):
    if cuda_visible_devices is not None:
        update_environment_variables({"CUDA_VISIBLE_DEVICES": cuda_visible_devices})

    lib = CudaRTLibrary()
    for j in batch_tgt:
        lib.cudaSetDevice(j)
        handle = producer_queue.get()
        open_success = False
        try:
            pointer = lib.cudaIpcOpenMemHandle(handle)  # type: ignore
            open_success = True
        except RuntimeError:
            # cannot error out here, because the producer process
            # is still waiting for the response.
            pass
        consumer_queue.put(open_success)
        if open_success:
            # modify the memory
            lib.cudaMemset(pointer, 2, 1024)
            lib.cudaDeviceSynchronize()
            # use two queues to simulate barrier
            producer_queue.get()
            consumer_queue.put(0)
            # check if the memory is modified
            host_data = (ctypes.c_char * 1024)()
            lib.cudaMemcpy(host_data, pointer, 1024)  # type: ignore
            for i in range(1024):
                if ord(host_data[i]) != 2:
                    open_success = False
                    break
        result_queue.put(open_success)
        lib.cudaDeviceReset()


def can_actually_p2p(
    batch_src: Sequence[int],
    batch_tgt: Sequence[int],
) -> Sequence[bool]:
    """
    Usually, checking if P2P access is enabled can be done by
    `torch.cuda.can_device_access_peer(src, tgt)`. However, sometimes
    the driver might be broken, and `torch.cuda.can_device_access_peer(src, tgt)`
    returns `True` even if P2P access is not actually possible.
    See https://github.com/vllm-project/vllm/issues/2728 and
    https://forums.developer.nvidia.com/t/direct-gpu-gpu-communication-does-not-seem-to-work-properly/283264/10
    Therefore, we have to perform a real P2P access to check if it is actually
    possible.

    Note on p2p and cuda IPC:
    Usually, one process uses one GPU:
    GPU src --> cuda context src --> tensor src --> process src

    We need to combine p2p and cuda IPC, so that:
    GPU src --> cuda context src --> tensor src --> process src
                                      |shared|
    GPU tgt --> cuda context tgt --> tensor tgt --> process tgt
    That is to say, process src creates a tensor in GPU src, passes IPC handle to
    process tgt, and process tgt accesses the tensor in GPU tgt. Any operation on the
    tensor in process tgt will be reflected in the tensor in process src, because
    they are the same memory segment.
    It is important to note that process tgt accesses the tensor in GPU tgt, not
    GPU src. That's why we need p2p access.

    The most time-consuming part is the process creation. To avoid creating
    processes for every pair of GPUs, we use batched testing. We create two
    processes for testing all pairs of GPUs in batch. The trick is to reset
    the device after each test (which is not available in PyTorch).
    """  # noqa
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    # pass the CUDA_VISIBLE_DEVICES to the child process
    # to make sure they see the same set of GPUs

    # make sure the processes are spawned
    smp = mp.get_context("spawn")
    producer_queue = smp.Queue()
    consumer_queue = smp.Queue()
    result_queue = smp.Queue()
    p_src = smp.Process(
        target=producer,
        args=(
            batch_src,
            producer_queue,
            consumer_queue,
            result_queue,
            cuda_visible_devices,
        ),
    )
    p_tgt = smp.Process(
        target=consumer,
        args=(
            batch_tgt,
            producer_queue,
            consumer_queue,
            result_queue,
            cuda_visible_devices,
        ),
    )
    p_src.start()
    p_tgt.start()
    p_src.join()
    p_tgt.join()
    assert p_src.exitcode == 0 and p_tgt.exitcode == 0
    result: List[bool] = []
    for src, tgt in zip(batch_src, batch_tgt):
        a = result_queue.get()
        b = result_queue.get()
        if a != b:
            logger.warning(
                "Two processes do not agree on the P2P access"
                " status on %d -> %d, treat as disabled.",
                src,
                tgt,
            )
            result.append(False)
        else:
            result.append(a)
    return result


# why do we need this cache?
# we are testing peer-to-peer (p2p) access between GPUs,across processes.
# if we test it every time, it will be very slow, because we need to create
#  N * N * 2 processes, where N is the world size. This is very slow.
# to reduce the time, we use a cache file to store the p2p access status.
# the cache file is generated by the master process if it does not exist.
# then all the processes can read the cache file to check the p2p access status.
# Key the cache by the ordered CUDA_VISIBLE_DEVICES mask because it stores P2P
# results for pairs of local device indices.
_gpu_p2p_access_cache: Optional[Dict[str, bool]] = None
_gpu_p2p_access_cache_path: Optional[str] = None
_gpu_p2p_access_cache_by_path: Dict[str, Dict[str, bool]] = {}
_UMASK_LOCK = threading.Lock()


def _current_umask() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, IndexError, ValueError):
        pass
    with _UMASK_LOCK:
        mask = os.umask(0o077)
        os.umask(mask)
        return mask


def _gpu_p2p_cache_filename(visible_devices: str) -> str:
    prefix = "gpu_p2p_access_cache_for_"
    filename = f"{prefix}{visible_devices}.json"
    # Keep existing cache names for ordinal masks that fit in one path component.
    if re.fullmatch(r"[0-9,]*", visible_devices) and len(filename) <= 255:
        return filename
    # The probe subprocess inherits this exact mask. Include the hostname so
    # identical short UUID prefixes on different nodes cannot collide in a
    # shared cache directory, without requiring another NVML lookup.
    key = f"{socket.gethostname()}\0{visible_devices}"
    digest = sha256(os.fsencode(key)).hexdigest()[:16]
    return f"{prefix}sha256-{digest}.json"


def gpu_p2p_access_check(
    src: int,
    tgt: int,
    group: Optional[torch.distributed.ProcessGroup] = None,
) -> bool:
    """Check if GPU src can access GPU tgt."""

    global _gpu_p2p_access_cache, _gpu_p2p_access_cache_path
    valid_pair = src >= 0 and tgt >= 0 and src != tgt
    if _gpu_p2p_access_cache is None:
        _gpu_p2p_access_cache_by_path.clear()
    elif _gpu_p2p_access_cache_path is None:
        return (
            _gpu_p2p_access_cache.get(f"{src}->{tgt}", False) if valid_pair else False
        )

    num_dev = torch.cuda.device_count()
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if cuda_visible_devices is None:
        cuda_visible_devices = ",".join(str(i) for i in range(num_dev))

    # VLLM_CACHE_ROOT -> SGLANG_CACHE_ROOT
    # "~/.cache/vllm" -> envs.SGLANG_CACHE_DIR
    SGLANG_CACHE_ROOT = os.path.expanduser(sglang_envs.SGLANG_CACHE_DIR.get())
    path = os.path.join(
        SGLANG_CACHE_ROOT, _gpu_p2p_cache_filename(cuda_visible_devices)
    )
    cached_for_path = _gpu_p2p_access_cache_by_path.get(path)
    if cached_for_path is None and (
        _gpu_p2p_access_cache is not None and _gpu_p2p_access_cache_path == path
    ):
        cached_for_path = _gpu_p2p_access_cache
    if group is None and cached_for_path is not None:
        return cached_for_path.get(f"{src}->{tgt}", False) if valid_pair else False

    # Scope cache creation and the barrier to `group` when provided so other
    # groups on the node that skipped P2P cannot block or leave it unwritten.
    # Elect the lowest rank per distinct cache path so permuted per-worker masks
    # (e.g. 7,2 vs 2,7) each populate their own cache file before the barrier.
    is_distributed = dist.is_initialized()
    if group is not None:
        gathered_paths: List[Optional[str]] = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(gathered_paths, path, group=group)
        is_cache_writer = gathered_paths.index(path) == dist.get_rank(group=group)
    elif is_distributed:
        from sglang.srt.distributed.parallel_state import get_world_group

        is_cache_writer = get_world_group().local_rank == 0
    else:
        is_cache_writer = True

    if is_cache_writer and not os.path.exists(path):
        tmp_path = None
        try:
            cache_dir = os.path.dirname(path)
            try:
                os.makedirs(cache_dir, exist_ok=True)
            except (FileExistsError, NotADirectoryError):
                if not os.path.isdir(cache_dir):
                    # Path exists as a file (stale cache/lock). Remove and retry.
                    try:
                        os.remove(cache_dir)
                    except OSError:
                        pass
                    os.makedirs(cache_dir, exist_ok=True)

            logger.info("generating GPU P2P access cache in %s", path)
            cache: Dict[str, bool] = {}
            ids = list(range(num_dev))
            if ids:
                batch_src, batch_tgt = zip(*list(product(ids, ids)))
                # NOTE: we use `subprocess` rather than `multiprocessing` here
                # because the caller might not have `if __name__ == "__main__":`,
                # in that case we cannot use spawn method in multiprocessing.
                # However, `can_actually_p2p` requires spawn method.
                # The fix is, we use `subprocess` to call the function,
                # where we have `if __name__ == "__main__":` in this file.
                with tempfile.NamedTemporaryFile() as output_file:
                    input_bytes = pickle.dumps((batch_src, batch_tgt, output_file.name))
                    returned = subprocess.run(
                        [sys.executable, __file__],
                        input=input_bytes,
                        capture_output=True,
                    )
                    try:
                        returned.check_returncode()
                    except Exception as e:
                        raise RuntimeError(
                            f"Error happened when batch testing "
                            f"peer-to-peer access from {batch_src} to {batch_tgt}:\n"
                            f"{returned.stderr.decode()}"
                        ) from e
                    with open(output_file.name, "rb") as f:
                        result = pickle.load(f)
                for _i, _j, r in zip(batch_src, batch_tgt, result):
                    cache[f"{_i}->{_j}"] = r
            # Publish atomically with umask-derived permissions so concurrent TP
            # groups never observe a partial file and shared cache dirs stay
            # readable across accounts instead of keeping NamedTemporaryFile's 0600.
            with tempfile.NamedTemporaryFile(
                "w",
                dir=cache_dir,
                prefix=".gpu_p2p_access_cache_",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = f.name
                json.dump(cache, f, indent=4)
            os.chmod(tmp_path, 0o666 & ~_current_umask())
            os.replace(tmp_path, path)
            tmp_path = None
        except Exception as e:
            if group is None and not is_distributed:
                raise
            logger.warning("Failed to generate GPU P2P access cache in %s: %s", path, e)
        finally:
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    if group is not None:
        dist.barrier(group=group)
    elif is_distributed:
        from sglang.srt.distributed.parallel_state import get_world_group

        get_world_group().barrier()

    if cached_for_path is not None and os.path.exists(path):
        cache = cached_for_path
    else:
        try:
            if not os.path.exists(path):
                return False
            logger.info("reading GPU P2P access cache from %s", path)
            with open(path) as f:
                cache = json.load(f)
        except Exception as e:
            if group is None and not is_distributed:
                raise
            logger.warning("Failed to read GPU P2P access cache from %s: %s", path, e)
            return False
        _gpu_p2p_access_cache = cache
        _gpu_p2p_access_cache_path = path
        _gpu_p2p_access_cache_by_path[path] = cache

    if not valid_pair:
        return False
    return cache.get(f"{src}->{tgt}", False)


def with_nvml_context(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    @wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if _is_hip:
            try:
                amdsmi_init()
                return fn(*args, **kwargs)
            finally:
                amdsmi_shut_down()
        else:
            pynvml.nvmlInit()
            try:
                return fn(*args, **kwargs)
            finally:
                pynvml.nvmlShutdown()

    return wrapper


@with_nvml_context
def is_full_nvlink(physical_device_ids: List[int], world_size: int) -> bool:
    if _is_hip:
        """
        query if the set of gpus are fully connected by xgmi (1 hop)
        """
        handles = [amdsmi_get_processor_handles()[i] for i in physical_device_ids]
        for i, handle in enumerate(handles):
            for j, peer_handle in enumerate(handles):
                if i < j:
                    try:
                        link_type = amdsmi_topo_get_link_type(handle, peer_handle)
                        # type is 2 for XGMI
                        if link_type["hops"] != 1 or link_type["type"] != 2:
                            return False
                    except AmdSmiException as error:
                        logger.error("AMD 1 hop XGMI detection failed.", exc_info=error)
                        return False
        return True
    else:
        """
        query if the set of gpus are fully connected by nvlink (1 hop)
        """
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in physical_device_ids]
        for i, handle in enumerate(handles):
            for j, peer_handle in enumerate(handles):
                if i < j:
                    try:
                        p2p_status = pynvml.nvmlDeviceGetP2PStatus(
                            handle, peer_handle, pynvml.NVML_P2P_CAPS_INDEX_NVLINK
                        )
                        if p2p_status != pynvml.NVML_P2P_STATUS_OK:
                            return False
                    except pynvml.NVMLError:
                        logger.exception(
                            "NVLink detection failed. This is normal if your"
                            " machine has no NVLink equipped."
                        )
                        return False
        return True


def is_one_nvlink_clique(
    group: torch.distributed.ProcessGroup, device: torch.device
) -> bool:
    """True iff every rank's GPU is in the same NVLink fabric clique (one NVL72 /
    MNNVL domain). Such a clique shares a single NVLink address space even across
    nodes, so custom-AR v2's symm-mem storage + fabric peer VAs are valid group-wide."""
    if _is_hip:
        return False
    try:
        clique = _gpu_fabric_clique(device)
    except Exception as e:
        logger.warning(
            "GPU fabric clique query failed (%r); custom-AR stays intra-node.", e
        )
        clique = None
    if clique is not None and not any(clique[0]):
        # A zero cluster UUID marks a fabric that ends at its node (an HGX
        # NVSwitch baseboard), whose clique id repeats on every node.
        clique = (*clique, socket.gethostname())
    # Always all-gather (every rank calls it once) so a failed query on any rank
    # resolves to a clean False rather than a collective mismatch.
    world_size = dist.get_world_size(group=group)
    gathered: List[object] = [None] * world_size
    dist.all_gather_object(gathered, clique, group=group)
    if any(c is None for c in gathered):
        return False
    return len(set(gathered)) == 1


def is_weak_contiguous(inp: torch.Tensor):
    return inp.is_contiguous() or (
        inp.storage().nbytes() - inp.storage_offset() * inp.element_size()
        == inp.numel() * inp.element_size()
    )


def _local_device_by_physical_id() -> Dict[int, int]:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is None:
        num_visible = torch.cuda.device_count()
    elif not visible_devices:
        num_visible = 0
    else:
        num_visible = len(visible_devices.split(","))

    mapping: Dict[int, int] = {}
    for local_idx in range(num_visible):
        try:
            phys_id = get_physical_device_id(torch.device("cuda", local_idx))
        except Exception:
            continue
        mapping.setdefault(phys_id, local_idx)
    return mapping


def can_p2p(group: torch.distributed.ProcessGroup, device: torch.device) -> bool:
    physical_device_ids = gather_physical_device_ids(group, device)
    if physical_device_ids is None:
        return False

    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)
    try:
        src_dev: Optional[int] = (
            torch.cuda.current_device() if device.index is None else device.index
        )
    except Exception as error:
        logger.warning("Failed to resolve local CUDA device for %s: %s", device, error)
        src_dev = None
    physical_to_local = _local_device_by_physical_id()

    skip_p2p_check = sglang_envs.SGLANG_SKIP_P2P_CHECK.get()
    if skip_p2p_check:
        logger.info("Skipping P2P check and trusting the driver's P2P report.")

    own_phys_id = physical_device_ids[rank]
    local_p2p_ok = src_dev is not None
    synced_cache = False
    for i, peer_phys_id in enumerate(physical_device_ids):
        if i == rank:
            continue
        tgt_dev = physical_to_local.get(peer_phys_id)
        same_device = peer_phys_id == own_phys_id or (
            src_dev is not None and tgt_dev == src_dev
        )
        if skip_p2p_check:
            if not local_p2p_ok or tgt_dev is None or same_device:
                local_p2p_ok = False
                break
            try:
                can_access = torch.cuda.can_device_access_peer(src_dev, tgt_dev)
            except Exception as error:
                logger.warning(
                    "Failed to query CUDA peer access from %d to %d: %s",
                    src_dev,
                    tgt_dev,
                    error,
                )
                can_access = False
            if not can_access:
                local_p2p_ok = False
                break
        else:
            # Synchronize cache creation once across `group`; later peers read
            # the in-memory cache so an early exit on one rank never hangs peers.
            sync_group = None if synced_cache else group
            synced_cache = True
            p2p_ok = gpu_p2p_access_check(
                -1 if src_dev is None else src_dev,
                -1 if tgt_dev is None else tgt_dev,
                group=sync_group,
            )
            if not local_p2p_ok or same_device or not p2p_ok:
                local_p2p_ok = False
                break

    # Agree across the whole group so a single failing pair cannot split ranks
    # between CustomAllReduceV2 and the legacy fallback.
    p2p_tensor = torch.tensor([1 if local_p2p_ok else 0], dtype=torch.int, device="cpu")
    p2p_gathered = [
        torch.tensor([0], dtype=torch.int, device="cpu") for _ in range(world_size)
    ]
    dist.all_gather(p2p_gathered, p2p_tensor, group=group)
    return all(int(t) == 1 for t in p2p_gathered)


def gather_physical_device_ids(
    group: torch.distributed.ProcessGroup, device: torch.device
) -> Optional[List[int]]:
    """Gather physical GPU indices over a CPU group, or return None on failure."""
    world_size = dist.get_world_size(group=group)
    failure_reason = None
    try:
        physical_device_id = get_physical_device_id(device)
    except Exception as error:
        failure_reason = str(error)
        physical_device_id = -1

    # All ranks must enter the gather even if one rank's local lookup failed.
    tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
    gather_list = [
        torch.tensor([0], dtype=torch.int, device="cpu") for _ in range(world_size)
    ]
    dist.all_gather(gather_list, tensor, group=group)
    physical_device_ids = [int(t) for t in gather_list]
    if -1 not in physical_device_ids:
        return physical_device_ids

    # Let the first failing rank report its local error for the whole group.
    if dist.get_rank(group=group) == physical_device_ids.index(-1):
        logger.warning_once(
            "Failed to resolve physical GPU index for %s: %s",
            device,
            failure_reason or "invalid physical GPU index -1",
        )
    return None


def _query_group_full_nvlink(
    group: torch.distributed.ProcessGroup, device: torch.device
) -> Optional[bool]:
    """Return group-agreed NVLink status, or None if any rank's probe fails."""
    physical_device_ids = gather_physical_device_ids(group, device)
    if physical_device_ids is None:
        return None

    world_size = dist.get_world_size(group=group)
    nvlink_failure_reason = None
    try:
        local_full_nvlink = 1 if is_full_nvlink(physical_device_ids, world_size) else 0
    except Exception as error:
        nvlink_failure_reason = str(error)
        local_full_nvlink = -1

    # Agree on NVLink topology across the group before any collective rendezvous.
    nvlink_tensor = torch.tensor([local_full_nvlink], dtype=torch.int, device="cpu")
    nvlink_gathered = [
        torch.tensor([0], dtype=torch.int, device="cpu") for _ in range(world_size)
    ]
    dist.all_gather(nvlink_gathered, nvlink_tensor, group=group)
    nvlink_results = [int(t) for t in nvlink_gathered]
    if -1 in nvlink_results:
        if dist.get_rank(group=group) == nvlink_results.index(-1):
            logger.warning_once(
                "Failed to query NVLink topology on %s: %s",
                device,
                nvlink_failure_reason or "NVLink topology query failed",
            )
        return None
    return all(result == 1 for result in nvlink_results)


def in_one_nvlink_domain(
    group: torch.distributed.ProcessGroup, device: torch.device
) -> bool:
    """True iff every rank's GPU reaches every other's memory over NVLink: one
    node with full NVLink, or one multi-node NVLink fabric clique."""
    if not all(in_the_same_node_as(group, source_rank=0)):
        return is_one_nvlink_clique(group, device)
    return _query_group_full_nvlink(group, device) is True


def can_use_custom_all_reduce_with_nvlink(
    group: torch.distributed.ProcessGroup,
    device: torch.device,
    supported_world_size: List[int],
    cls_name: str,
) -> Optional[bool]:  # None if fail; otherwise return whether NVLink is available
    assert dist.get_backend(group) != dist.Backend.NCCL, (
        f"{cls_name} should be attached to a non-NCCL group."
    )

    world_size = dist.get_world_size(group=group)

    # No need to initialize custom allreduce for single GPU case.
    if world_size == 1:
        return

    # No need to initialize custom allreduce for multi-node case.
    if not all(in_the_same_node_as(group, source_rank=0)):
        logger.warning(
            f"{cls_name} is disabled because this process group spans across nodes."
        )
        return

    # For not supported world size, we disable custom allreduce.
    if world_size not in supported_world_size:
        logger.warning(
            f"{cls_name} is disabled due to an unsupported world"
            f" size: {world_size}. Supported world sizes: {supported_world_size}. "
            "To silence this warning, specify disable_custom_all_reduce=True explicitly.",
        )
        return

    full_nvlink = _query_group_full_nvlink(group, device)
    if full_nvlink is None:
        return None

    # test nvlink first, this will filter out most of the cases
    # where custom allreduce is not supported
    # this checks hardware and driver support for NVLink
    if world_size > 2 and not full_nvlink:
        logger.warning(
            f"{cls_name} is disabled because it's not supported on"
            " more than two PCIe-only GPUs. To silence this warning, "
            "specify disable_custom_all_reduce=True explicitly."
        )
        return

    # test P2P capability, this checks software/cudaruntime support
    # this is expensive to compute at the first time
    # then we cache the result
    # On AMD GPU, p2p is always enabled between XGMI connected GPUs
    if not _is_hip and not can_p2p(group, device):
        logger.warning(
            f"{cls_name} is disabled because your platform lacks "
            "GPU P2P capability or P2P test failed. To silence this "
            "warning, specify disable_custom_all_reduce=True explicitly."
        )
        return

    return full_nvlink


if __name__ == "__main__":
    batch_src, batch_tgt, output_file = pickle.loads(sys.stdin.buffer.read())
    result = can_actually_p2p(batch_src, batch_tgt)
    with open(output_file, "wb") as f:
        f.write(pickle.dumps(result))
