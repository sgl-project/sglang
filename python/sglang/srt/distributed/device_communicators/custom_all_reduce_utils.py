# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/custom_all_reduce_utils.py

import ctypes
import errno
import hashlib
import json
import logging
import os
import pickle
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from functools import lru_cache, wraps
from itertools import permutations, product
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import filelock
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
    _logical_device_index,
    resolve_physical_device_index,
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


# The probe covers every ordered pair of visible devices, including devices
# outside this process group. Matrix indices are local CUDA ordinals.
def _read_p2p_cache(path: str, num_dev: int) -> Optional[Dict[str, bool]]:
    try:
        with open(path) as f:
            cache = json.load(f)
    except PermissionError as e:
        raise PermissionError(
            f"Cannot read GPU P2P access cache {path}: {e}. "
            "Set SGLANG_CACHE_DIR to a writable directory."
        ) from e
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(cache, dict) or len(cache) != num_dev * num_dev:
        return None
    for i in range(num_dev):
        for j in range(num_dev):
            if not isinstance(cache.get(f"{i}->{j}"), bool):
                return None
    return cache


def _atomic_write_json(path: str, cache: Dict[str, bool]) -> None:
    cache_dir = os.path.dirname(path) or "."
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=cache_dir, prefix=".gpu_p2p_access_cache_", suffix=".tmp"
    )
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(cache, f, indent=4)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


@contextmanager
def _p2p_cache_lock(lock_path: str):
    """Serialize writers and tell the caller whether it can publish the result."""
    lock = filelock.FileLock(lock_path, mode=0o666)
    try:
        os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
        lock.acquire()
    except PermissionError as e:
        raise PermissionError(
            f"Cannot acquire GPU P2P cache lock {lock_path}: {e}. "
            "Set SGLANG_CACHE_DIR to a writable directory."
        ) from e
    except (NotImplementedError, OSError) as e:
        if isinstance(e, OSError) and e.errno not in (
            errno.ENOSYS,
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.EROFS,
        ):
            raise
        logger.warning("GPU P2P cache lock unavailable at %s: %s", lock_path, e)
        yield not (isinstance(e, OSError) and e.errno == errno.EROFS)
    else:
        try:
            yield True
        finally:
            lock.release()


def _probe_p2p(num_dev: int) -> Dict[str, bool]:
    batch_src, batch_tgt = zip(*product(range(num_dev), repeat=2))
    # can_actually_p2p needs spawn and a guarded __main__, which the caller
    # may lack. Keep the probe result separate from subprocess log output.
    with tempfile.NamedTemporaryFile() as output_file:
        returned = subprocess.run(
            [sys.executable, __file__],
            input=pickle.dumps((batch_src, batch_tgt, output_file.name)),
            capture_output=True,
        )
        if returned.returncode:
            raise RuntimeError(
                f"Error testing peer-to-peer access for {num_dev} GPUs:\n"
                f"{returned.stderr.decode(errors='replace')}"
            )
        result = pickle.load(output_file)
    if len(result) != len(batch_src) or not all(isinstance(v, bool) for v in result):
        raise ValueError("Invalid GPU P2P probe result")
    return {f"{i}->{j}": value for i, j, value in zip(batch_src, batch_tgt, result)}


@lru_cache(maxsize=1)
def _get_p2p_cache(path: str, num_dev: int) -> Dict[str, bool]:
    cache = _read_p2p_cache(path, num_dev)
    if cache is not None:
        return cache

    # Any rank can populate the cache, including replicas without local rank 0.
    # Check again under the lock in case another process just published it.
    with _p2p_cache_lock(f"{path}.lock") as writable:
        cache = _read_p2p_cache(path, num_dev)
        if cache is None:
            logger.info("generating GPU P2P access cache in %s", path)
            cache = _probe_p2p(num_dev)
            if writable:
                _atomic_write_json(path, cache)
        return cache


def gpu_p2p_access_check(src: int, tgt: int) -> bool:
    """Check peer access using ordinals in this process's visible device list."""
    num_dev = torch.cuda.device_count()
    if not (0 <= src < num_dev and 0 <= tgt < num_dev):
        return False

    signature = os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(
        map(str, range(num_dev))
    )
    # Keep short cache names compatible. Leave room for the .json.lock suffix
    # on filesystems with NAME_MAX=255 and avoid path separators in MIG IDs.
    if len(os.fsencode(signature)) > 128 or os.sep in signature:
        signature = "sha256-" + hashlib.sha256(os.fsencode(signature)).hexdigest()
    path = os.path.join(
        os.path.expanduser(sglang_envs.SGLANG_CACHE_DIR.get()),
        f"gpu_p2p_access_cache_for_{signature}.json",
    )
    return _get_p2p_cache(path, num_dev)[f"{src}->{tgt}"]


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


@with_nvml_context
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


def can_p2p(
    rank: int,
    world_size: int,
    device_ids: Optional[Sequence[int]] = None,
) -> bool:
    """Check local CUDA ordinals, or rank-numbered devices for legacy callers."""
    if not 0 <= rank < world_size:
        return False
    num_dev = torch.cuda.device_count()
    if sglang_envs.SGLANG_SKIP_P2P_CHECK.get():
        if world_size > num_dev:
            return False
        logger.info("Skipping P2P check and trusting the driver's P2P report.")
        check = torch.cuda.can_device_access_peer
    else:
        check = gpu_p2p_access_check

    if device_ids is None:
        return all(check(rank, i) for i in range(world_size) if i != rank)

    if len(device_ids) != world_size or len(set(device_ids)) != world_size:
        return False
    if any(not 0 <= d < num_dev for d in device_ids):
        return False
    # Access can be asymmetric. Check both directions of every pair.
    return all(check(src, tgt) for src, tgt in permutations(device_ids, 2))


def _can_p2p_in_group(
    rank: int, device: torch.device, physical_ids: List[int], local_id: int
) -> bool:
    world_size = len(physical_ids)
    if len(set(physical_ids)) != world_size:
        return False
    num_dev = torch.cuda.device_count()
    if num_dev == 1:
        # Only the default monkey_patch_p2p_access_check can opt in here.
        # Both real checks reject out-of-range pairs before calling CUDA.
        return can_p2p(rank, world_size)

    # Only our own gathered ordinal has meaning here. Other ranks may see
    # the same GPUs in a different order, or a different set altogether.
    visible = {physical_ids[rank]: local_id}
    for i in range(num_dev):
        if i != local_id:
            physical_id = resolve_physical_device_index(torch.device(device.type, i))
            if physical_id in visible:
                return False
            visible[physical_id] = i
    if any(p not in visible for p in physical_ids):
        return False
    return can_p2p(rank, world_size, device_ids=[visible[p] for p in physical_ids])


def gather_device_ids(
    group: torch.distributed.ProcessGroup, device: torch.device
) -> Tuple[List[int], List[int]]:
    """Every rank's (physical, local) accelerator index, in one CPU collective."""
    world_size = dist.get_world_size(group=group)
    local_device_id = _logical_device_index(device)
    physical_device_id = resolve_physical_device_index(device)
    tensor = torch.tensor(
        [physical_device_id, local_device_id], dtype=torch.int, device="cpu"
    )
    gather_list = [
        torch.zeros(2, dtype=torch.int, device="cpu") for _ in range(world_size)
    ]
    dist.all_gather(gather_list, tensor, group=group)
    physical_device_ids = [int(t[0]) for t in gather_list]
    local_device_ids = [int(t[1]) for t in gather_list]
    return physical_device_ids, local_device_ids


def gather_physical_device_ids(
    group: torch.distributed.ProcessGroup, device: torch.device
) -> List[int]:
    """Every rank's physical GPU index (before CUDA_VISIBLE_DEVICES), gathered
    over a CPU group."""
    physical_device_ids, _ = gather_device_ids(group, device)
    return physical_device_ids


def in_one_nvlink_domain(
    group: torch.distributed.ProcessGroup, device: torch.device
) -> bool:
    """True iff every rank's GPU reaches every other's memory over NVLink: one
    node with full NVLink, or one multi-node NVLink fabric clique."""
    world_size = dist.get_world_size(group=group)
    if not all(in_the_same_node_as(group, source_rank=0)):
        return is_one_nvlink_clique(group, device)
    return is_full_nvlink(gather_physical_device_ids(group, device), world_size)


def can_use_custom_all_reduce_with_nvlink(
    group: torch.distributed.ProcessGroup,
    device: torch.device,
    supported_world_size: List[int],
    cls_name: str,
) -> Optional[bool]:  # None if fail; otherwise return whether NVLink is available
    assert dist.get_backend(group) != dist.Backend.NCCL, (
        f"{cls_name} should be attached to a non-NCCL group."
    )

    rank = dist.get_rank(group=group)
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

    physical_device_ids, local_device_ids = gather_device_ids(group, device)
    full_nvlink = is_full_nvlink(physical_device_ids, world_size)

    # XGMI-connected AMD GPUs always support P2P. Elsewhere, skip the
    # expensive probe if the local NVLink check already rules out custom AR.
    p2p_ok = True
    if not _is_hip:
        p2p_ok = (world_size <= 2 or full_nvlink) and _can_p2p_in_group(
            rank, device, physical_device_ids, local_device_ids[rank]
        )
        # A peer can be invisible on just one rank. Agree on both checks
        # before returning so every rank chooses the same communicator.
        agreed = torch.tensor([full_nvlink, p2p_ok], dtype=torch.int32, device="cpu")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        full_nvlink, p2p_ok = map(bool, agreed.tolist())

    if world_size > 2 and not full_nvlink:
        logger.warning(
            f"{cls_name} is disabled because it's not supported on"
            " more than two PCIe-only GPUs. To silence this warning, "
            "specify disable_custom_all_reduce=True explicitly."
        )
        return

    if not p2p_ok:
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
