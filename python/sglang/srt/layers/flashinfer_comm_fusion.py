import contextlib
import inspect
import logging
import math
import os
import tempfile
import threading
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
    is_one_nvlink_clique,
)
from sglang.srt.distributed.parallel_state import (
    SameNodeProbeError,
    in_the_same_node_as,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_platform,
    get_resources,
)
from sglang.srt.utils import (
    ceil_align,
    get_cuda_driver_bindings,
    is_confidential_compute,
    is_flashinfer_available,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

# FlashInfer allreduce fusion: set when flashinfer is available (see block below)
_flashinfer_comm = None
_TorchDistBackend = None
_mnnvl_comm_backend = None
_create_allreduce_fusion_workspace = None
_flashinfer_allreduce_unavailable = False
_flashinfer_create_workspace_supports_group = False
_flashinfer_create_workspace_supports_comm_backend = False
_flashinfer_allreduce_supports_trigger_completion = False


def _mnnvl_supported(is_multi_node: bool) -> bool:
    """Whether the mnnvl backend is usable on the current system."""
    if get_platform().is_sm100:
        return True
    return get_platform().is_sm90 and not is_multi_node


def _resolve_backend(backend: str, is_multi_node: bool = False) -> str:
    """Resolve the requested FlashInfer allreduce fusion backend."""
    if not (get_platform().is_sm90 or get_platform().is_sm100):
        raise ValueError(
            "FlashInfer allreduce fusion requires SM90 or SM10X NVIDIA GPUs."
        )

    if is_confidential_compute():
        if backend in ("mnnvl", "cutedsl"):
            raise ValueError(
                "FlashInfer allreduce fusion mnnvl/cutedsl backend requires NVLink "
                "multicast, unavailable under NVIDIA Confidential Computing. "
                "Use --flashinfer-allreduce-fusion-backend=trtllm instead."
            )
        if is_multi_node:
            raise ValueError(
                "FlashInfer allreduce fusion under NVIDIA Confidential Computing "
                "is single-node only (multi-node needs the mnnvl backend, which "
                "requires NVLink multicast)."
            )
        return "trtllm"

    if backend == "cutedsl":
        if not get_platform().is_sm100:
            raise ValueError(
                "FlashInfer allreduce fusion cutedsl backend requires a "
                "Blackwell system."
            )
        return backend

    if backend == "auto":
        if is_multi_node:
            if get_platform().is_sm100:
                return "mnnvl"
            raise ValueError(
                "FlashInfer allreduce fusion does not support multi-node on "
                "non-Blackwell systems."
            )
        if get_platform().is_sm100:
            return "mnnvl"
        return "trtllm"

    if backend == "trtllm" and is_multi_node:
        raise ValueError(
            "FlashInfer allreduce fusion trtllm backend supports single-node only."
        )

    if backend == "mnnvl" and not _mnnvl_supported(is_multi_node):
        raise ValueError(
            "FlashInfer allreduce fusion mnnvl backend requires a Blackwell "
            "system, or SM90 single-node."
        )
    return backend


def uses_cutedsl_ar_fusion() -> bool:
    """Selected CuTe DSL owns both patterns, so the legacy workspace stands down."""
    return get_exec().comm.flashinfer_allreduce_fusion_backend == "cutedsl"


def resolve_flashinfer_allreduce_fusion_backend() -> Optional[str]:
    """The fusion backend for this process, or None when fusion is off.

    Reads the published leaves (`exec.comm`, `parallel`): the backend is a
    resolution decision, and the node count is launch topology.
    """
    backend = get_exec().comm.flashinfer_allreduce_fusion_backend
    if backend is None:
        return None
    return _resolve_backend(backend, get_parallel().nnodes > 1)


if is_flashinfer_available():
    try:
        import flashinfer.comm as comm

        if hasattr(comm, "allreduce_fusion") and hasattr(
            comm, "create_allreduce_fusion_workspace"
        ):
            _flashinfer_comm = comm
            _create_allreduce_fusion_workspace = comm.create_allreduce_fusion_workspace
            workspace_params = inspect.signature(
                comm.create_allreduce_fusion_workspace
            ).parameters
            allreduce_params = inspect.signature(comm.allreduce_fusion).parameters
            _flashinfer_create_workspace_supports_group = "group" in workspace_params
            _flashinfer_create_workspace_supports_comm_backend = (
                "comm_backend" in workspace_params
            )
            _flashinfer_allreduce_supports_trigger_completion = (
                "trigger_completion_at_end" in allreduce_params
            )
        else:
            _flashinfer_allreduce_unavailable = True
            logger.warning(
                "flashinfer.comm unified allreduce_fusion API is not available, "
                "falling back to standard implementation"
            )
    except (ImportError, AttributeError) as e:
        _flashinfer_allreduce_unavailable = True
        logger.warning(
            "flashinfer.comm allreduce_fusion API is not available (%s), "
            "falling back to standard implementation",
            e,
        )

    try:
        from flashinfer.comm.mnnvl import TorchDistBackend

        class _FixedTorchDistBackend(TorchDistBackend):
            """Workaround for FlashInfer TorchDistBackend issues.

            1. bcast fix: TorchDistBackend.bcast passes the in-group rank
               directly as `src` to broadcast_object_list, which expects a
               global rank.
            2. Graph-capture fix: initialize with NCCL device_group (so
               the backend derives correct device_idx / GPU mapping), but
               broadcast via GLOO cpu_group (to avoid NCCL collectives
               that interfere with CUDA graph capture).
            """

            def __init__(self, device_group, cpu_group):
                super().__init__(group=device_group)
                self._cpu_group = cpu_group

            def bcast(self, data, root):
                import torch.distributed as dist

                group_ranks = dist.get_process_group_ranks(self._cpu_group)
                global_root = group_ranks[root]
                object_list = [data]
                dist.broadcast_object_list(
                    object_list, src=global_root, group=self._cpu_group
                )
                return object_list[0]

        _TorchDistBackend = _FixedTorchDistBackend
    except ImportError:
        logger.debug(
            "flashinfer.comm.mnnvl.TorchDistBackend is not available, "
            "allreduce fusion will use the default process group"
        )

    try:
        from flashinfer.comm.mnnvl import CommBackend

        class TorchDistributedCommBackend(CommBackend):
            """
            Use torch distributed instead of MPI to set up flashinfer MNNVL
            workspaces during initialization.
            """

            def __init__(self, group: ProcessGroup):
                self._group = group

            def Get_rank(self) -> int:
                return self._group.rank()

            def Get_size(self) -> int:
                return self._group.size()

            def allgather(self, data: int):
                gathered = [None] * self.Get_size()
                dist.all_gather_object(gathered, data, group=self._group)
                return gathered

            def bcast(self, data, root: int = 0):
                """Broadcast a picklable Python object from root to all ranks."""
                obj_list = [data]
                dist.broadcast_object_list(obj_list, src=root, group=self._group)
                return obj_list[0]

            def barrier(self):
                dist.barrier(group=self._group)

            def Split(self, color: int, key: int):
                # No need to split; we already use the proper group.
                return self._group

        _mnnvl_comm_backend = TorchDistributedCommBackend
    except ImportError:
        _mnnvl_comm_backend = None


# FlashInfer allreduce fusion backend support matrix for
# --flashinfer-allreduce-fusion-backend:
#
#   Backend   | SM103 | SM100 | SM90        | Single-Node | Multi-Node |
#   --------- | ----- | ----- | ----------- | ----------- | ---------- |
#   trtllm    | Yes   | Yes   | Yes         | Yes         | No         |
#   mnnvl     | Yes   | Yes   | Single-node | Yes         | Blackwell  |
#
# FlashInfer allreduce fusion requires SM90 or SM10X. auto resolves to mnnvl
# on Blackwell (SM100/SM103) systems (single- and multi-node) and to trtllm on
# SM90 single-node systems. SM90 multi-node and non-SM90/SM10X configurations
# are rejected. Either mnnvl or trtllm can be requested explicitly on
# single-node systems, and mnnvl additionally on Blackwell multi-node.

# Inclusive per-rank input payload limit (MiB) for Blackwell MNNVL 2-shot
# all-reduce workspaces, keyed by (compute_capability_int, world_size, nnodes).
# On 4xB300 (SM103 TP4), MNNVL 2-shot beats NCCL Ring LL across both decode
# and 16k prefill (84 MiB covers 16,640 tokens at hidden_dim=2560 bf16 with
# ~488 MiB per-rank symmetric workspace).
_MNNVL_ALLREDUCE_MAX_SIZE_MB: dict[tuple[int, int, int], float] = {
    (100, 4, 1): 84,
    (100, 8, 1): 128,
    (100, 8, 2): 128,
    (103, 4, 1): 84,
    (103, 8, 1): 128,
    (103, 8, 2): 128,
    (103, 16, 4): 8,
}

# FlashInfer MNNVL oneshot heuristic threshold (bytes) from
# flashinfer.comm.allreduce.MNNVL_ONE_SHOT_THRESHOLD (1 MiB).
_MNNVL_ONE_SHOT_THRESHOLD_BYTES = 1 * 1024 * 1024
_MNNVL_NUM_LAMPORT_BUFFERS = 3

# Linux AF_UNIX sun_path is capped at 107 NUL-terminated bytes. FlashInfer's
# fd_exchange creates `<tempdir>/cuda_fd_bcast_<pid>_<rank>_XXXXXXXX/fd.sock`.
_AF_UNIX_SAFE_PATH_LIMIT = 100
_TEMPDIR_LOCK = threading.Lock()


@contextlib.contextmanager
def _short_af_unix_tempdir(world_size: int):
    """Temporarily point tempfile.tempdir to /tmp when TMPDIR is too deep for AF_UNIX.

    FlashInfer SymmDeviceMemory workspace creation exchanges CUDA memory file
    descriptors over local AF_UNIX sockets in ``tempfile.TemporaryDirectory()``.
    When ``TMPDIR`` is a long directory path (> ~60 chars), ``socket.bind()``
    fails with ``AF_UNIX path too long`` and permanently disables allreduce
    fusion.
    """
    with _TEMPDIR_LOCK:
        saved_tempdir = tempfile.tempdir
        try:
            current_tempdir = tempfile.gettempdir()
            probe_path = os.path.join(
                current_tempdir,
                f"cuda_fd_bcast_{os.getpid()}_{world_size}_00000000",
                "fd.sock",
            )
            probe_len = len(probe_path.encode("utf-8"))
            if probe_len > _AF_UNIX_SAFE_PATH_LIMIT:
                if os.path.isdir("/tmp") and os.access("/tmp", os.W_OK):
                    tempfile.tempdir = "/tmp"
                else:
                    logger.warning(
                        "Temporary directory %r yields an AF_UNIX socket path "
                        "of %d bytes (limit %d) for FlashInfer fd_exchange and "
                        "/tmp is unavailable or not writable; workspace "
                        "creation may fail.",
                        current_tempdir,
                        probe_len,
                        _AF_UNIX_SAFE_PATH_LIMIT,
                    )
            yield
        finally:
            tempfile.tempdir = saved_tempdir


def _dtype_itemsize(dtype: Optional[torch.dtype]) -> int:
    if dtype is None:
        return torch.bfloat16.itemsize
    return dtype.itemsize


def _normalize_fusion_backend(backend: str, *, is_multi_node: bool = False) -> str:
    """Resolve ``"auto"`` to a concrete backend before preflight/tempdir gating."""
    if backend != "auto":
        return backend
    try:
        configured = get_exec().comm.flashinfer_allreduce_fusion_backend
    except ValueError:
        configured = None
    if configured is not None:
        resolved = resolve_flashinfer_allreduce_fusion_backend()
        if resolved is not None:
            return resolved
    return _resolve_backend("auto", is_multi_node)


def resolve_flashinfer_allreduce_max_token_num(
    base_max_token_num: int,
    hidden_dim: int,
    dtype: Optional[torch.dtype],
    *,
    backend: Optional[str] = None,
    world_size: Optional[int] = None,
    nnodes: Optional[int] = None,
    prefill_token_budget: Optional[int] = None,
) -> int:
    """Resolve workspace max_token_num for pre-initialization.

    For Blackwell MNNVL workspaces, size up to the tuned per-rank byte cap
    (bounded by ``prefill_token_budget`` when provided) so both decode and
    prefill batches run through MNNVL 2-shot all-reduce instead of falling back
    to NCCL above ``FUSE_ALLREDUCE_MAX_BATCH_SIZE``.
    """
    if backend is None:
        resolved_backend = resolve_flashinfer_allreduce_fusion_backend()
    elif backend == "auto":
        resolved_backend = _normalize_fusion_backend(
            backend, is_multi_node=(nnodes is not None and nnodes > 1)
        )
    else:
        resolved_backend = backend
    if resolved_backend != "mnnvl" or hidden_dim <= 0:
        return base_max_token_num

    device_sm = get_platform().device_sm
    if not device_sm:
        return base_max_token_num

    ws = world_size if world_size is not None else get_parallel().tp_size
    nodes = nnodes if nnodes is not None else get_parallel().nnodes
    max_size_mb = _MNNVL_ALLREDUCE_MAX_SIZE_MB.get((int(device_sm), ws, nodes))
    if max_size_mb is None:
        return base_max_token_num

    elem_size = _dtype_itemsize(dtype)
    cap_tokens = int(max_size_mb * (1 << 20)) // (hidden_dim * elem_size)
    if prefill_token_budget is not None and prefill_token_budget > 0:
        cap_tokens = min(cap_tokens, prefill_token_budget)
    return max(base_max_token_num, cap_tokens)


def is_flashinfer_allreduce_unavailable() -> bool:
    return _flashinfer_allreduce_unavailable


def _make_flashinfer_workspace_allocation_prop(cuda_driver):
    from flashinfer.comm.mnnvl import is_mnnvl_fabric_supported

    handle_types = cuda_driver.CUmemAllocationHandleType
    if is_mnnvl_fabric_supported(torch.cuda.current_device()):
        handle_type = handle_types.CU_MEM_HANDLE_TYPE_FABRIC
    else:
        handle_type = handle_types.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

    prop = cuda_driver.CUmemAllocationProp()
    prop.requestedHandleTypes = handle_type
    prop.type = cuda_driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location = cuda_driver.CUmemLocation()
    prop.location.type = cuda_driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = torch.cuda.current_device()
    prop.allocFlags.gpuDirectRDMACapable = 1
    return prop


def _align_symm_device_alloc_sizes(
    cuda_driver,
    prop,
    world_size: int,
    buffer_sizes,
    signal_pad_size: int = 2048,
) -> list[int]:
    err, alloc_granularity = cuda_driver.cuMemGetAllocationGranularity(
        prop,
        cuda_driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
    )
    if err != cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            "cuMemGetAllocationGranularity failed for FlashInfer "
            f"workspace preflight: {err}"
        )

    allocation_sizes = []
    for buffer_size in buffer_sizes:
        allocation_size = ceil_align(buffer_size + signal_pad_size, alloc_granularity)

        mc_prop = cuda_driver.CUmulticastObjectProp()
        mc_prop.numDevices = world_size
        mc_prop.size = allocation_size
        mc_prop.handleTypes = prop.requestedHandleTypes

        err, mc_granularity = cuda_driver.cuMulticastGetGranularity(
            mc_prop,
            cuda_driver.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED,
        )
        if err != cuda_driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                "cuMulticastGetGranularity failed for FlashInfer "
                f"workspace preflight: {err}"
            )

        allocation_size = ceil_align(allocation_size, mc_granularity)
        allocation_sizes.append(allocation_size)
    return allocation_sizes


def _flashinfer_trtllm_workspace_allocation_sizes(
    cuda_driver,
    prop,
    world_size: int,
    max_token_num: int,
    hidden_dim: int,
    dtype: torch.dtype,
    use_symm_device_memory: bool = True,
) -> list[int]:
    """Mirror FlashInfer TRTLLM workspace local allocation sizes.

    Without SymmDeviceMemory (under Confidential Computing) FlashInfer uses torch
    symmetric memory, so no VMM or multicast granularity applies and
    ``cuda_driver`` and ``prop`` are unused.
    """
    elem_size = _dtype_itemsize(dtype)
    buffer_size = world_size * max_token_num * hidden_dim * elem_size
    flag_size = world_size * 256 * 4

    max_comm_size = 2147483647 & ~((1 << 21) - 1)
    lamport_comm_size = min(
        world_size * max_token_num * hidden_dim * elem_size,
        max_comm_size,
    )
    lamport_buffer_size = lamport_comm_size * 3

    # trtllm_create_ipc_workspace_for_all_reduce_fusion rounds each logical
    # buffer to 2 MiB before passing it to SymmDeviceMemory.
    buffer_sizes = [
        ceil_align(size, 1 << 21)
        for size in (buffer_size, flag_size, lamport_buffer_size)
    ]
    if not use_symm_device_memory:
        # Symmetric memory adds a signal pad and rounds each buffer up to its
        # allocation granularity; a 2 MiB margin per buffer covers both.
        return [size + (1 << 21) for size in buffer_sizes]

    return _align_symm_device_alloc_sizes(
        cuda_driver, prop, world_size, buffer_sizes, signal_pad_size=2048
    )


def _flashinfer_mnnvl_workspace_allocation_sizes(
    cuda_driver,
    prop,
    world_size: int,
    max_token_num: int,
    hidden_dim: int,
    dtype: torch.dtype,
    use_symm_device_memory: bool = True,
    use_oneshot: Optional[bool] = None,
) -> list[int]:
    """Mirror FlashInfer MNNVL workspace local allocation size.

    MNNVL 2-shot allocates ``NUM_LAMPORT_BUFFERS`` (3) buffers each sized to
    ``2 * ceil(max_token_num / world_size) * world_size * hidden_dim * elem_size``
    (or the oneshot buffer size up to the 1 MiB threshold, or full oneshot when
    ``use_oneshot=True``). Unlike TRTLLM, 2-shot memory does not scale with
    ``world_size``.
    """
    elem_size = _dtype_itemsize(dtype)
    if use_oneshot:
        oneshot_bytes = max_token_num * hidden_dim * world_size * elem_size
        per_lamport_bytes = ceil_align(oneshot_bytes, 32)
    else:
        denom = max(world_size * elem_size * hidden_dim, 1)
        oneshot_tokens = min(_MNNVL_ONE_SHOT_THRESHOLD_BYTES // denom, max_token_num)
        oneshot_bytes = oneshot_tokens * hidden_dim * world_size * elem_size
        twoshot_bytes = (
            2
            * math.ceil(max_token_num / max(world_size, 1))
            * world_size
            * hidden_dim
            * elem_size
        )
        per_lamport_bytes = ceil_align(max(oneshot_bytes, twoshot_bytes), 32)
    total_bytes = _MNNVL_NUM_LAMPORT_BUFFERS * per_lamport_bytes

    if not use_symm_device_memory:
        return [total_bytes + (1 << 21)]

    return _align_symm_device_alloc_sizes(
        cuda_driver, prop, world_size, [total_bytes], signal_pad_size=2048
    )


def _probe_cumem_create_sequence(cuda_driver, allocation_sizes, prop) -> bool:
    handles = []
    try:
        for allocation_size in allocation_sizes:
            err, handle = cuda_driver.cuMemCreate(allocation_size, prop, 0)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                return False
            handles.append(handle)
        return True
    finally:
        for handle in reversed(handles):
            cuda_driver.cuMemRelease(handle)


def _compute_workspace_allocation_sizes(
    *,
    cuda_driver,
    prop,
    world_size: int,
    max_token_num: int,
    hidden_dim: int,
    dtype: torch.dtype,
    backend: str,
    use_symm_device_memory: bool = True,
    use_oneshot: Optional[bool] = None,
) -> list[int]:
    resolved_backend = _normalize_fusion_backend(backend)
    if resolved_backend == "mnnvl":
        return _flashinfer_mnnvl_workspace_allocation_sizes(
            cuda_driver,
            prop,
            world_size,
            max_token_num,
            hidden_dim,
            dtype,
            use_symm_device_memory=use_symm_device_memory,
            use_oneshot=use_oneshot,
        )
    return _flashinfer_trtllm_workspace_allocation_sizes(
        cuda_driver,
        prop,
        world_size,
        max_token_num,
        hidden_dim,
        dtype,
        use_symm_device_memory=use_symm_device_memory,
    )


def _preflight_check_workspace_memory(
    world_size: int,
    max_token_num: int,
    hidden_dim: int,
    dtype: torch.dtype,
    cpu_group: Optional["torch.distributed.ProcessGroup"] = None,
    use_symm_device_memory: bool = True,
    backend: str = "trtllm",
    use_oneshot: Optional[bool] = None,
    extra_specs: Optional[
        list[tuple[int, int, int, torch.dtype, str, Optional[bool]]]
    ] = None,
    extra_cpu_groups: Optional[list[Optional["torch.distributed.ProcessGroup"]]] = None,
) -> bool:
    """Collectively decide whether to enter FlashInfer workspace creation.

    FlashInfer workspaces allocate SymmDeviceMemory buffers and then exchange
    handles across ranks. If one rank fails local cuMemCreate and exits while
    peers enter handle exchange, peers can hang until the watchdog aborts.
    Probe the same handle type and allocation sequence first, then vote on a
    CPU group so all ranks proceed or skip together.

    When ``extra_specs`` is provided (e.g. distinct MoE and attention fusion
    groups), all workspaces' allocations are probed simultaneously before any
    workspace is committed, and the vote runs across all participating CPU
    groups.

    Under Confidential Computing FlashInfer allocates torch symmetric memory
    instead and CC blocks the cuMemCreate probe, so the probe checks free device
    memory; the vote still runs.
    """
    import torch.distributed as dist

    vote_groups = []
    if cpu_group is not None:
        vote_groups.append(cpu_group)
    if extra_cpu_groups:
        for extra_group in extra_cpu_groups:
            if extra_group is not None and all(
                extra_group is not existing for existing in vote_groups
            ):
                vote_groups.append(extra_group)
    if not vote_groups:
        tp_group = get_parallel().tp_group
        if tp_group.world_size <= 1:
            return True
        vote_groups.append(tp_group.cpu_group)

    allocation_sizes = []
    try:
        specs = [
            spec
            for spec in (
                (world_size, max_token_num, hidden_dim, dtype, backend, use_oneshot),
                *(extra_specs or ()),
            )
            if spec[0] > 0 and spec[1] > 0
        ]
        if not specs:
            local_ok = True
        else:
            cuda_driver = prop = None
            if use_symm_device_memory:
                cuda_driver = get_cuda_driver_bindings()
                prop = _make_flashinfer_workspace_allocation_prop(cuda_driver)
            for (
                spec_ws,
                spec_tokens,
                spec_hidden,
                spec_dtype,
                spec_backend,
                spec_oneshot,
            ) in specs:
                allocation_sizes.extend(
                    _compute_workspace_allocation_sizes(
                        cuda_driver=cuda_driver,
                        prop=prop,
                        world_size=spec_ws,
                        max_token_num=spec_tokens,
                        hidden_dim=spec_hidden,
                        dtype=spec_dtype,
                        backend=spec_backend,
                        use_symm_device_memory=use_symm_device_memory,
                        use_oneshot=spec_oneshot,
                    )
                )
            if use_symm_device_memory:
                local_ok = _probe_cumem_create_sequence(
                    cuda_driver, allocation_sizes, prop
                )
            else:
                local_ok = torch.cuda.mem_get_info()[0] >= sum(allocation_sizes)
    except Exception as e:
        logger.warning(
            "FlashInfer workspace preflight probe failed (%s). "
            "Skipping allreduce fusion.",
            e,
        )
        local_ok = False

    flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32)
    for vote_group in vote_groups:
        dist.all_reduce(flag, op=dist.ReduceOp.BAND, group=vote_group)

    logger.debug(
        "FlashInfer workspace preflight [rank %s]: probe=%.2f GB, "
        "local_probe=%s, vote=%s",
        dist.get_rank(group=vote_groups[0]),
        sum(allocation_sizes) / 1e9,
        "OK" if local_ok else "FAIL",
        "PROCEED" if flag.item() == 1 else "SKIP",
    )
    if flag.item() == 0:
        logger.warning(
            "FlashInfer workspace preflight: the memory probe failed on at "
            "least one rank. Skipping allreduce fusion to avoid cross-rank "
            "desync inside the flashinfer collective."
        )
        return False
    return True


class FlashInferWorkspaceManager:
    """
    Manages FlashInfer's unified allreduce workspace.
    Supports trtllm and mnnvl backends via create_allreduce_fusion_workspace().
    """

    def __init__(self):
        self.workspace = None
        self.world_size = None
        self.rank = None
        self.group = None
        self.max_token_num = None
        self.hidden_dim = None
        self.dtype = None
        self.backend = None
        self.use_fp32_lamport = None
        self.initialized = False
        # Track max sizes ever requested so the workspace only grows (fewer recreates)
        self._max_token_num_seen: Optional[int] = None
        self._max_hidden_dim_seen: Optional[int] = None
        self._logged_init = False
        self._workspace_size_check_kwarg = None
        self._workspace_size_check_strategy_type = None

    def _configure_workspace_size_check(self):
        """Cache the backend-specific size-check API for this workspace."""
        size_check_params = inspect.signature(
            self.workspace.is_buffer_size_sufficient
        ).parameters
        if "use_oneshot" in size_check_params:
            self._workspace_size_check_kwarg = "use_oneshot"
            self._workspace_size_check_strategy_type = None
        elif "strategy" in size_check_params:
            strategy_default = size_check_params["strategy"].default
            self._workspace_size_check_kwarg = "strategy"
            self._workspace_size_check_strategy_type = type(strategy_default)
        else:
            self._workspace_size_check_kwarg = None
            self._workspace_size_check_strategy_type = None

    def initialize(
        self,
        world_size: int,
        rank: int,
        max_token_num: int,
        hidden_dim: int,
        backend: str = "auto",
        group: Optional[ProcessGroup] = None,
        use_fp32_lamport: bool = False,
        dtype: Optional[torch.dtype] = None,
        use_oneshot: Optional[bool] = None,
        device_group: Optional["torch.distributed.ProcessGroup"] = None,
        cpu_group: Optional["torch.distributed.ProcessGroup"] = None,
        fallback_max_token_num: Optional[int] = None,
    ):
        """Initialize workspace using FlashInfer's unified API."""
        global _flashinfer_allreduce_unavailable

        effective_dtype = dtype or torch.bfloat16
        group_key = (device_group, cpu_group)

        # Reuse existing workspace if it already covers this problem size
        if (
            self.initialized
            and self.world_size == world_size
            and self.rank == rank
            and self.group == group_key
            and self.is_buffer_size_sufficient(
                token_num=max_token_num,
                hidden_dim=hidden_dim,
                dtype=effective_dtype,
                use_oneshot=use_oneshot,
            )
        ):
            return

        if _flashinfer_comm is None or _create_allreduce_fusion_workspace is None:
            logger.warning(
                "FlashInfer comm not available, skipping workspace initialization"
            )
            return

        self.cleanup()

        # Determine GPUs per node for MNNVL topology detection
        gpus_per_node = None
        node_pg = cpu_group if cpu_group is not None else group
        if node_pg is not None:
            try:
                gpus_per_node = sum(in_the_same_node_as(node_pg, source_rank=0))
            except SameNodeProbeError as e:
                _flashinfer_allreduce_unavailable = True
                logger.warning(
                    "FlashInfer AllReduce fusion disabled: node topology probe "
                    "failed (%s).",
                    e,
                )
                self.workspace = None
                self.initialized = False
                return

        is_multi_node = gpus_per_node is not None and gpus_per_node < world_size
        backend = _normalize_fusion_backend(backend, is_multi_node=is_multi_node)

        # Fabric handles are only importable within one NVLink clique, and
        # is_mnnvl_fabric_supported() is per-GPU, so gate cross-node groups here.
        if (
            backend == "mnnvl"
            and is_multi_node
            and not is_one_nvlink_clique(
                group=node_pg,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
        ):
            _flashinfer_allreduce_unavailable = True
            logger.warning(
                "FlashInfer AllReduce fusion disabled: the %d ranks of this group are "
                "not confirmed to share one NVLink clique (they span cliques, or the "
                "NVML fabric query failed), which the MNNVL backend requires. On SLURM "
                "this usually means the job was placed across topology blocks; set "
                "--segment equal to --nodes.",
                world_size,
            )
            self.workspace = None
            self.initialized = False
            return

        # Compute high-water dimensions before preflight so the probe checks
        # the exact allocation size, but commit the high-water marks only after
        # creation succeeds (so an enlarged OOM fallback stays at the smaller
        # token cap).
        alloc_token_num = max(max_token_num, self._max_token_num_seen or 0)
        alloc_hidden_dim = max(hidden_dim, self._max_hidden_dim_seen or 0)
        use_symm_device_memory = not is_confidential_compute()

        preflight_ok = _preflight_check_workspace_memory(
            world_size=world_size,
            max_token_num=alloc_token_num,
            hidden_dim=alloc_hidden_dim,
            dtype=effective_dtype,
            cpu_group=cpu_group,
            use_symm_device_memory=use_symm_device_memory,
            backend=backend,
            use_oneshot=use_oneshot,
        )
        if (
            not preflight_ok
            and fallback_max_token_num is not None
            and fallback_max_token_num > 0
        ):
            fallback_alloc_token_num = max(
                fallback_max_token_num, self._max_token_num_seen or 0
            )
            if fallback_alloc_token_num < alloc_token_num:
                logger.warning(
                    "FlashInfer workspace preflight failed for enlarged "
                    "max_token_num=%d; retrying with fallback_max_token_num=%d "
                    "so decode allreduce fusion remains available.",
                    alloc_token_num,
                    fallback_alloc_token_num,
                )
                alloc_token_num = fallback_alloc_token_num
                preflight_ok = _preflight_check_workspace_memory(
                    world_size=world_size,
                    max_token_num=alloc_token_num,
                    hidden_dim=alloc_hidden_dim,
                    dtype=effective_dtype,
                    cpu_group=cpu_group,
                    use_symm_device_memory=use_symm_device_memory,
                    backend=backend,
                    use_oneshot=use_oneshot,
                )
        if not preflight_ok:
            _flashinfer_allreduce_unavailable = True
            self.workspace = None
            self.initialized = False
            return

        comm_backend = None
        if (
            _TorchDistBackend is not None
            and device_group is not None
            and cpu_group is not None
        ):
            comm_backend = _TorchDistBackend(
                device_group=device_group, cpu_group=cpu_group
            )
        elif _mnnvl_comm_backend is not None and group is not None:
            comm_backend = _mnnvl_comm_backend(group)

        try:
            create_kw = dict(
                backend=backend,
                world_size=world_size,
                rank=rank,
                max_token_num=alloc_token_num,
                hidden_dim=alloc_hidden_dim,
                dtype=effective_dtype,
                gpus_per_node=gpus_per_node,
            )
            if (
                _flashinfer_create_workspace_supports_comm_backend
                and comm_backend is not None
            ):
                create_kw["comm_backend"] = comm_backend
            if _flashinfer_create_workspace_supports_group:
                # Pin the symmetric-memory rendezvous to the actual
                # subgroup. Without this, flashinfer >=0.6.10 falls back
                # to WORLD and TP/EP/CP subgroup peers get addressed
                # incorrectly (kernel hangs in cuda-graph warmup).
                create_kw["group"] = device_group
            if use_oneshot is not None:
                create_kw["force_oneshot_support"] = bool(use_oneshot)
            if use_fp32_lamport:
                create_kw["use_fp32_lamport"] = True
            tempdir_ctx = (
                _short_af_unix_tempdir(world_size)
                if use_symm_device_memory
                else contextlib.nullcontext()
            )
            with tempdir_ctx:
                self.workspace = _create_allreduce_fusion_workspace(**create_kw)
            self._configure_workspace_size_check()
            self._max_token_num_seen = alloc_token_num
            self._max_hidden_dim_seen = alloc_hidden_dim
            self.world_size = world_size
            self.rank = rank
            self.group = group_key
            self.max_token_num = alloc_token_num
            self.hidden_dim = alloc_hidden_dim
            self.dtype = effective_dtype
            self.backend = self.workspace.backend
            self.use_fp32_lamport = (
                self.workspace.metadata["use_fp32_lamport"]
                if self.backend == "trtllm"
                else None
            )
            self.initialized = True

            if not self._logged_init:
                logger.info(
                    f"FlashInfer AllReduce Fusion enabled and workspace initialized: "
                    f"backend={self.backend}, rank={rank}, world_size={world_size}, "
                    f"max_token_num={self.max_token_num}, hidden_dim={self.hidden_dim}"
                )
                self._logged_init = True
            else:
                logger.debug(
                    f"FlashInfer workspace re-initialized: backend={self.backend}, "
                    f"rank={rank}, world_size={world_size}"
                )
        except Exception as e:
            _flashinfer_allreduce_unavailable = True
            logger.warning(
                f"Failed to initialize FlashInfer workspace (backend={backend}): {e}. "
                "Disabling flashinfer allreduce fusion permanently."
            )
            self.workspace = None
            self._workspace_size_check_kwarg = None
            self._workspace_size_check_strategy_type = None
            self.initialized = False
            return

    def is_buffer_size_sufficient(
        self,
        token_num: int,
        hidden_dim: int,
        dtype: torch.dtype,
        use_oneshot: Optional[bool] = None,
    ) -> bool:
        if not self.initialized or self.workspace is None:
            return False
        try:
            check_kw = dict(
                tp_size=self.world_size,
                num_tokens=token_num,
                hidden_dim=hidden_dim,
                dtype=dtype,
            )
            if self._workspace_size_check_kwarg == "use_oneshot":
                check_kw["use_oneshot"] = use_oneshot
            elif (
                self._workspace_size_check_kwarg == "strategy"
                and use_oneshot is not None
            ):
                # FlashInfer's MNNVL workspace expresses the same choice with
                # an enum-valued `strategy` argument rather than `use_oneshot`.
                check_kw["strategy"] = getattr(
                    self._workspace_size_check_strategy_type,
                    "ONESHOT" if use_oneshot else "TWOSHOT",
                )
            return self.workspace.is_buffer_size_sufficient(**check_kw)
        except Exception as e:
            logger.debug(f"FlashInfer workspace size check failed: {e}")
            # Fallback: some backends may not implement is_buffer_size_sufficient;
            # reuse if within our allocated dimensions.
            if (
                self.max_token_num is not None
                and self.hidden_dim is not None
                and token_num <= self.max_token_num
                and hidden_dim <= self.hidden_dim
            ):
                return True
            return False

    def cleanup(self):
        """Clean up workspace."""
        if self.workspace is not None:
            try:
                if hasattr(self.workspace, "destroy"):
                    self.workspace.destroy()
            except Exception as e:
                logger.warning(f"Failed to cleanup FlashInfer workspace: {e}")
            finally:
                self.workspace = None
                self._workspace_size_check_kwarg = None
                self._workspace_size_check_strategy_type = None
                self.initialized = False
                self.world_size = None
                self.rank = None
                self.group = None
                self.max_token_num = None
                self.hidden_dim = None
                self.dtype = None
                self.backend = None
                self.use_fp32_lamport = None
                self._logged_init = False


class _SharedWorkspaceView:
    """Non-owning read-only view of a group-keyed FlashInferWorkspaceManager.

    Role slots (attn_tp / moe) hold distinct views rather than aliasing the
    same mutable manager object, so rebinding or cleaning up one role never
    mutates or destroys another role's live CUDA-graph workspace.
    """

    __slots__ = ("_owner",)

    def __init__(self, owner: FlashInferWorkspaceManager):
        self._owner = owner

    @property
    def workspace(self):
        return self._owner.workspace

    @property
    def world_size(self):
        return self._owner.world_size

    @property
    def rank(self):
        return self._owner.rank

    @property
    def group(self):
        return self._owner.group

    @property
    def max_token_num(self):
        return self._owner.max_token_num

    @property
    def hidden_dim(self):
        return self._owner.hidden_dim

    @property
    def dtype(self):
        return self._owner.dtype

    @property
    def backend(self):
        return self._owner.backend

    @property
    def use_fp32_lamport(self):
        return self._owner.use_fp32_lamport

    @property
    def initialized(self):
        return self._owner.initialized

    def is_buffer_size_sufficient(
        self,
        token_num: int,
        hidden_dim: int,
        dtype: torch.dtype,
        use_oneshot: Optional[bool] = None,
    ) -> bool:
        return self._owner.is_buffer_size_sufficient(
            token_num=token_num,
            hidden_dim=hidden_dim,
            dtype=dtype,
            use_oneshot=use_oneshot,
        )

    def cleanup(self):
        """Non-owning view: never destroy the underlying workspace owner."""
        return


_ATTN_WORKSPACE_BUFFER_KEY = "flashinfer_fusion_attn_tp_workspace"
_MOE_WORKSPACE_BUFFER_KEY = "flashinfer_fusion_moe_tp_workspace"
_GROUP_WORKSPACES_BUFFER_KEY = "flashinfer_fusion_workspaces_by_group"


def _workspace_buffer_key(use_attn_tp_group: bool) -> str:
    return (
        _ATTN_WORKSPACE_BUFFER_KEY if use_attn_tp_group else _MOE_WORKSPACE_BUFFER_KEY
    )


def _group_registry_key(
    group_key: Tuple[Optional[ProcessGroup], Optional[ProcessGroup]],
):
    try:
        hash(group_key)
        return group_key
    except TypeError:
        return (id(group_key[0]), id(group_key[1]))


def _get_workspace_manager(use_attn_tp_group: bool) -> FlashInferWorkspaceManager:
    """The per-role fusion workspace manager (or read-only view of a shared
    group owner); instances live on ``ctx.resources.buffers``."""
    buffers = get_resources().buffers
    name = _workspace_buffer_key(use_attn_tp_group)
    manager = buffers.get(name)
    if manager is None:
        manager = FlashInferWorkspaceManager()
        buffers[name] = manager
    return manager


def _bind_shared_role_slot(
    *,
    use_attn_tp_group: bool,
    group_key: Tuple[Optional[ProcessGroup], Optional[ProcessGroup]],
) -> None:
    """Bind a role slot to a distinct non-owning view of the group's owner."""
    buffers = get_resources().buffers
    group_registry = buffers.get(_GROUP_WORKSPACES_BUFFER_KEY)
    owner = None
    if isinstance(group_registry, dict):
        candidate = group_registry.get(_group_registry_key(group_key))
        if (
            candidate is not None
            and candidate.initialized
            and candidate.group == group_key
        ):
            owner = candidate
    if owner is None:
        other = buffers.get(_workspace_buffer_key(not use_attn_tp_group))
        if isinstance(other, _SharedWorkspaceView):
            other = other._owner
        if (
            isinstance(other, FlashInferWorkspaceManager)
            and other.initialized
            and other.group == group_key
        ):
            owner = other
    if owner is not None:
        buffers[_workspace_buffer_key(use_attn_tp_group)] = _SharedWorkspaceView(owner)


def _resolve_group_nnodes(
    world_size: int,
    cpu_group: Optional[ProcessGroup],
) -> int:
    """Infer how many distinct nodes a fusion group spans."""
    parallel_nnodes = max(int(get_parallel().nnodes or 1), 1)
    if parallel_nnodes == 1:
        return 1
    if world_size <= 1 or cpu_group is None:
        return parallel_nnodes
    try:
        unassigned = set(range(world_size))
        nnodes = 0
        while unassigned:
            source_rank = min(unassigned)
            same_node = in_the_same_node_as(cpu_group, source_rank=source_rank)
            if len(same_node) != world_size:
                return parallel_nnodes
            members = {r for r, same in enumerate(same_node) if same}
            if source_rank not in members:
                return parallel_nnodes
            unassigned -= members
            nnodes += 1
        return max(1, nnodes)
    except SameNodeProbeError as e:
        logger.debug(
            "Failed to probe per-group node count (%s); "
            "falling back to parallel.nnodes=%d",
            e,
            parallel_nnodes,
        )
        return parallel_nnodes


def _sync_max_token_num_across_group(
    max_token_num: int,
    cpu_group: Optional[ProcessGroup],
) -> int:
    """Take the cross-rank MIN of max_token_num on cpu_group so every rank in
    the fusion group probes and allocates the exact same workspace size."""
    if cpu_group is None or not dist.is_initialized():
        return max_token_num
    val = torch.tensor([int(max_token_num)], dtype=torch.int64)
    dist.all_reduce(val, op=dist.ReduceOp.MIN, group=cpu_group)
    return int(val.item())


def _dedup_cpu_groups(
    *cpu_groups: Optional[ProcessGroup],
) -> list[ProcessGroup]:
    unique: list[ProcessGroup] = []
    for group in cpu_groups:
        if group is not None and all(group is not existing for existing in unique):
            unique.append(group)
    return unique


def _get_tp_cpu_group() -> Optional[ProcessGroup]:
    try:
        tp_group = get_parallel().tp_group
        if tp_group is not None and tp_group.world_size > 1:
            return tp_group.cpu_group
    except Exception:
        pass
    return None


def _sync_flag_across_groups(
    flag: bool,
    cpu_groups: list[ProcessGroup],
    *,
    op,
) -> bool:
    """Synchronize a boolean decision across all participating CPU groups so
    every rank takes the exact same branch before issuing further collectives."""
    if not cpu_groups or not dist.is_initialized():
        return bool(flag)
    val = torch.tensor([1 if flag else 0], dtype=torch.int32)
    for group in cpu_groups:
        dist.all_reduce(val, op=op, group=group)
    return bool(val.item())


def resolve_fusion_world_size(*, use_attn_tp_group: bool) -> int:
    """Peer count of the fusion group. Reads sizes only -- deliberately does not
    reach for a group coordinator, which some callers hit before one exists."""
    from sglang.srt.layers.moe.utils import can_merge_post_experts_all_reduce

    parallel = get_parallel()
    if use_attn_tp_group:
        return parallel.attn_tp_size
    if can_merge_post_experts_all_reduce():
        return parallel.tp_size
    return parallel.moe_ep_size if parallel.moe_ep_size > 1 else parallel.moe_tp_size


def resolve_fusion_group(*, use_attn_tp_group: bool):
    """Return (world_size, rank, coordinator) for the fusion workspace.

    Must match the group the fused residual+LN kernel reduces over; a mismatch
    silently reduces across the wrong peers.
    """
    from sglang.srt.layers.moe.utils import post_experts_reduction_group

    parallel = get_parallel()
    if use_attn_tp_group:
        return parallel.attn_tp_size, parallel.attn_tp_rank, parallel.attn_tp_group
    group = post_experts_reduction_group()
    return group.world_size, group.rank_in_group, group


def _sync_allreduce_unavailable_across_tp():
    """Synchronize _flashinfer_allreduce_unavailable across all TP ranks.

    If workspace initialization fails on any rank, all ranks must agree to
    disable fusion. Otherwise ranks diverge during CUDA graph capture: some
    use FlashInfer fusion (skipping custom allreduce), others fall back to
    standard allreduce (calling register_buffer collectives), causing a hang
    in register_graph_buffers.
    """
    global _flashinfer_allreduce_unavailable
    try:
        import torch.distributed as dist

        tp_group = get_parallel().tp_group
        if tp_group.world_size <= 1:
            return
        flag = torch.tensor(
            [1 if _flashinfer_allreduce_unavailable else 0],
            dtype=torch.int32,
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=tp_group.cpu_group)
        if flag.item() > 0 and not _flashinfer_allreduce_unavailable:
            _flashinfer_allreduce_unavailable = True
            logger.warning(
                "FlashInfer allreduce fusion disabled globally because "
                "workspace initialization failed on at least one rank."
            )
    except Exception as e:
        logger.debug(f"Failed to sync flashinfer unavailable flag: {e}")


def ensure_workspace_initialized(
    max_token_num: int = 2048,
    hidden_dim: int = 4096,
    use_fp32_lamport: bool = False,
    dtype: Optional[torch.dtype] = None,
    token_num: Optional[int] = None,
    use_oneshot: Optional[bool] = None,
    use_attn_tp_group: bool = True,
    fallback_max_token_num: Optional[int] = None,
    allow_resize: bool = True,
    sync_unavailable: bool = True,
):
    """Ensure workspace is initialized."""
    if _flashinfer_allreduce_unavailable or uses_cutedsl_ar_fusion():
        return False

    if not is_flashinfer_available() or _flashinfer_comm is None:
        return False

    world_size, rank, coordinator = resolve_fusion_group(
        use_attn_tp_group=use_attn_tp_group
    )

    # Always pass the coordinator's groups: flashinfer >=0.6.10 reads the
    # rendezvous group from `group=...` (falling back to WORLD when None),
    # so leaving it None silently rendezvouses on WORLD and the kernel ends
    # up addressing the wrong peers in TP/EP/CP subgroup setups.
    device_group = coordinator.device_group
    cpu_group = coordinator.cpu_group

    if world_size <= 1:
        return False

    token_num = token_num or max_token_num
    group_key = (device_group, cpu_group)
    effective_dtype = dtype or torch.bfloat16
    backend = resolve_flashinfer_allreduce_fusion_backend()
    if backend is None:
        return False

    buffers = get_resources().buffers
    group_registry = buffers.setdefault(_GROUP_WORKSPACES_BUFFER_KEY, {})
    reg_key = _group_registry_key(group_key)
    role_key = _workspace_buffer_key(use_attn_tp_group)

    owner = group_registry.get(reg_key)
    if owner is not None and owner.group != group_key:
        owner = None

    if owner is None:
        role_mgr = buffers.get(role_key)
        other_mgr = buffers.get(_workspace_buffer_key(not use_attn_tp_group))
        if (
            isinstance(role_mgr, FlashInferWorkspaceManager)
            and role_mgr is not other_mgr
            and (not role_mgr.initialized or role_mgr.group == group_key)
            and all(v is not role_mgr for v in group_registry.values())
        ):
            owner = role_mgr
        else:
            if (
                not allow_resize
                and role_mgr is not None
                and role_mgr.initialized
                and role_mgr.group != group_key
            ):
                # Do not allocate a new workspace or rebind the role slot from
                # a runtime fused op when another group's workspace is already
                # live (e.g. a draft worker under a narrowed draft_tp_context).
                return False
            # Create a fresh owner for this group so an already-initialized
            # manager belonging to another group or shared with the other role
            # is never mutated or destroyed (protecting captured CUDA graphs).
            owner = FlashInferWorkspaceManager()

    same_binding = (
        owner.initialized
        and owner.world_size == world_size
        and owner.rank == rank
        and owner.group == group_key
    )
    if not same_binding or not owner.is_buffer_size_sufficient(
        token_num=token_num,
        hidden_dim=hidden_dim,
        dtype=effective_dtype,
        use_oneshot=use_oneshot,
    ):
        if same_binding and not allow_resize:
            # Never destroy and reallocate an already-initialized workspace
            # from a runtime fused op (e.g. a standalone draft with a wider
            # hidden state after target CUDA graphs were captured): graph
            # replay holds raw pointers to the live workspace. Fall back for
            # this shape instead.
            logger.debug(
                "Skipping FlashInfer workspace resize for already-initialized "
                "group (requested token_num=%d, hidden_dim=%d, dtype=%s; "
                "live max_token_num=%s, hidden_dim=%s, dtype=%s).",
                token_num,
                hidden_dim,
                effective_dtype,
                owner.max_token_num,
                owner.hidden_dim,
                owner.dtype,
            )
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            logger.debug(
                "Skipping FlashInfer workspace initialization during CUDA "
                "graph capture."
            )
            return False
        owner.initialize(
            world_size=world_size,
            rank=rank,
            max_token_num=max_token_num,
            hidden_dim=hidden_dim,
            backend=backend,
            group=cpu_group,
            use_fp32_lamport=use_fp32_lamport,
            dtype=dtype,
            use_oneshot=use_oneshot,
            device_group=device_group,
            cpu_group=cpu_group,
            fallback_max_token_num=fallback_max_token_num,
        )

        if sync_unavailable:
            _sync_allreduce_unavailable_across_tp()
            if _flashinfer_allreduce_unavailable and owner.initialized:
                owner.cleanup()
                return False

    if not owner.initialized or _flashinfer_allreduce_unavailable:
        return False

    group_registry[reg_key] = owner
    existing_role = buffers.get(role_key)
    if not (
        existing_role is owner
        or (
            isinstance(existing_role, _SharedWorkspaceView)
            and existing_role._owner is owner
        )
    ):
        buffers[role_key] = _SharedWorkspaceView(owner)
    return True


def fake_flashinfer_allreduce_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    max_token_num: int = 16384,
    use_oneshot: Optional[bool] = None,
    trigger_completion_at_end: bool = False,
    fp32_acc: bool = True,
    use_attn_tp_group: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    residual_out = torch.empty_like(residual)
    norm_out = torch.empty_like(input_tensor)
    return norm_out, residual_out


@register_custom_op(
    mutates_args=["input_tensor", "residual", "weight"],
    fake_impl=fake_flashinfer_allreduce_residual_rmsnorm,
)
def flashinfer_allreduce_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    max_token_num: int = 2048,
    use_oneshot: Optional[bool] = None,
    trigger_completion_at_end: bool = False,
    fp32_acc: bool = True,
    use_attn_tp_group: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Use FlashInfer's unified fused allreduce + residual + RMS norm operation.
    Automatically selects between trtllm and mnnvl backends based on topology
    and hardware (controlled by --flashinfer-allreduce-fusion-backend).

    Args:
        input_tensor: Input tensor that needs allreduce
        residual: Residual tensor
        weight: RMS norm weight
        eps: RMS norm epsilon
        max_token_num: Maximum token number
        use_oneshot: Whether to use oneshot mode
        trigger_completion_at_end: Whether to trigger completion at end
        fp32_acc: Accumulate the allreduce in fp32 (trtllm backend only; the
            mnnvl backends always accumulate in fp32)
        use_attn_tp_group: If True, use attention TP group; otherwise use MoE TP group

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: (norm_output, residual_output)
    """
    if not is_flashinfer_available() or _flashinfer_comm is None:
        logger.debug(
            "FlashInfer not available, falling back to standard implementation"
        )
        return None, None

    world_size = resolve_fusion_world_size(use_attn_tp_group=use_attn_tp_group)

    if world_size <= 1:
        logger.debug("Single GPU, no need for allreduce fusion")
        return None, None

    assert input_tensor.shape[0] <= max_token_num
    if (
        not input_tensor.is_contiguous()
        or not residual.is_contiguous()
        or not weight.is_contiguous()
    ):
        logger.debug("Non-contiguous tensors, skipping FlashInfer allreduce fusion")
        return None, None

    if not ensure_workspace_initialized(
        max_token_num=max_token_num,
        hidden_dim=input_tensor.shape[-1],
        use_fp32_lamport=(input_tensor.dtype == torch.float32),
        dtype=input_tensor.dtype,
        token_num=input_tensor.shape[0],
        use_oneshot=use_oneshot,
        use_attn_tp_group=use_attn_tp_group,
        allow_resize=False,
    ):
        logger.debug("FlashInfer workspace not available")
        return None, None

    workspace_manager = _get_workspace_manager(use_attn_tp_group)
    if workspace_manager.workspace is None:
        logger.debug("FlashInfer workspace is None")
        return None, None

    residual_out = torch.empty_like(residual)
    norm_out = torch.empty_like(input_tensor)

    kwargs = dict(
        input=input_tensor,
        workspace=workspace_manager.workspace,
        pattern=_flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
        launch_with_pdl=True,
        residual_out=residual_out,
        norm_out=norm_out,
        residual_in=residual,
        rms_gamma=weight,
        rms_eps=eps,
        use_oneshot=use_oneshot,
    )
    if workspace_manager.backend == "trtllm":
        kwargs["fp32_acc"] = fp32_acc
    if _flashinfer_allreduce_supports_trigger_completion:
        kwargs["trigger_completion_at_end"] = trigger_completion_at_end
    _flashinfer_comm.allreduce_fusion(**kwargs)

    return norm_out, residual_out


def can_use_flashinfer_allreduce(
    input_: torch.Tensor,
    *,
    use_attn_tp_group: bool,
    expected_world_size: int,
    expected_group_key: Tuple[Optional[ProcessGroup], Optional[ProcessGroup]],
) -> bool:
    """Whether ``flashinfer_allreduce`` can service this all-reduce.

    Split out from the kernel call so the decision happens in plain Python,
    outside the custom op: the op is opaque to Dynamo and has to return a
    tensor, so it cannot carry a data-dependent fallback of its own.

    ``expected_world_size`` / ``expected_group_key`` describe the calling group;
    the workspace is only usable when it was rendezvoused on exactly those peers.

    Every check here is rank-invariant by construction, and must stay that way:
    a rank that quietly falls back to NCCL while its peers enter the kernel
    mismatches and hangs. The unavailable flag and workspace initialization are
    cross-rank synced at init time (``_sync_allreduce_unavailable_across_tp``);
    the rest are pure functions of the group identity and of tensor metadata,
    which is identical on every rank of the group.
    """
    if _flashinfer_allreduce_unavailable or _flashinfer_comm is None:
        return False

    if input_.ndim != 2 or not input_.is_contiguous():
        return False

    workspace_manager = _get_workspace_manager(use_attn_tp_group)
    if not workspace_manager.initialized or workspace_manager.workspace is None:
        return False

    # The two workspaces are keyed by attention-TP vs MoE, but the MoE one
    # rendezvouses on either the EP or the MoE-TP group depending on topology.
    # Under hybrid EP+TP those groups have equal world size but pair different
    # ranks, so a mismatch here reduces across the wrong peers and silently
    # produces garbage rather than failing. Require an exact match.
    if (
        workspace_manager.world_size != expected_world_size
        or workspace_manager.group != expected_group_key
    ):
        return False

    # Size checks stay last: they read the token dim, which is symbolic under
    # Dynamo, so statically-off configs must short-circuit before reaching them
    # (same ordering rule as flashinfer_ar_fusion_applies).
    token_num, hidden_dim = input_.shape

    # MNNVL hard-fails instead of falling back when the width is not float4-aligned
    # (FlashInfer csrc/trtllm_mnnvl_allreduce.cu).
    if (
        workspace_manager.backend == "mnnvl"
        and hidden_dim % (16 // input_.element_size()) != 0
    ):
        return False

    if torch.compiler.is_compiling():
        # Don't call into the flashinfer workspace object while tracing. The
        # workspace was allocated for (max_token_num, hidden_dim, dtype) and
        # vetted by is_buffer_size_sufficient() at init; the requirement is
        # monotone in token_num/hidden_dim, so staying within the allocation
        # (including dtype) is a conservative stand-in here.
        return (
            workspace_manager.max_token_num is not None
            and workspace_manager.hidden_dim is not None
            and workspace_manager.dtype is not None
            and token_num <= workspace_manager.max_token_num
            and hidden_dim <= workspace_manager.hidden_dim
            and workspace_manager.dtype == input_.dtype
        )

    # TRT-LLM logs a warning when its validator rejects an expected fallback.
    # Mirror only the conditions that prove its workspace is insufficient:
    # total element capacity and FP32-Lamport compatibility. MNNVL has a
    # byte/strategy-based contract and does not emit that warning, so its
    # authoritative validator remains the source of truth below.
    if workspace_manager.backend == "trtllm" and (
        token_num * hidden_dim
        > workspace_manager.max_token_num * workspace_manager.hidden_dim
        or workspace_manager.use_fp32_lamport != (input_.dtype == torch.float32)
    ):
        return False

    return workspace_manager.is_buffer_size_sufficient(
        token_num=token_num,
        hidden_dim=hidden_dim,
        dtype=input_.dtype,
    )


def flashinfer_allreduce(
    input_: torch.Tensor,
    *,
    use_attn_tp_group: bool,
) -> torch.Tensor:
    """Allreduce-only FlashInfer kAllReduce.

    Assumes ``can_use_flashinfer_allreduce`` returned True for this call; there
    is no fallback here. Kernel errors are deliberately not caught -- swallowing
    one would put this rank on NCCL while its peers stay in the kernel, which
    mismatch-hangs instead of failing.
    """
    workspace_manager = _get_workspace_manager(use_attn_tp_group)

    output = torch.empty_like(input_)
    kwargs = dict(
        input=input_,
        workspace=workspace_manager.workspace,
        pattern=_flashinfer_comm.AllReduceFusionPattern.kAllReduce,
        launch_with_pdl=True,
        output=output,
    )
    if workspace_manager.backend == "trtllm":
        kwargs["fp32_acc"] = True
    if _flashinfer_allreduce_supports_trigger_completion:
        kwargs["trigger_completion_at_end"] = False
    _flashinfer_comm.allreduce_fusion(**kwargs)
    return output


def pre_initialize_workspaces(
    max_token_num: int,
    hidden_dim: int,
    dtype: torch.dtype,
    use_oneshot: Optional[bool] = None,
    prefill_token_budget: Optional[int] = None,
    moe_prefill_token_budget: Optional[int] = None,
):
    """Pre-initialize flashinfer workspaces before CUDA graph capture.

    This must be called before graph capture to avoid collective operations
    (broadcasts, barriers) inside the graph capture context, which can
    deadlock with custom_all_reduce.register_graph_buffers.
    """
    global _flashinfer_allreduce_unavailable
    if _flashinfer_allreduce_unavailable or _flashinfer_comm is None:
        return

    backend = resolve_flashinfer_allreduce_fusion_backend()
    if backend is None:
        return

    attn_ws, attn_rank, attn_coord = resolve_fusion_group(use_attn_tp_group=True)
    moe_ws, moe_rank, moe_coord = resolve_fusion_group(use_attn_tp_group=False)
    same_group = (
        attn_ws == moe_ws
        and attn_rank == moe_rank
        and attn_coord.device_group is moe_coord.device_group
        and attn_coord.cpu_group is moe_coord.cpu_group
    )
    effective_dtype = dtype or torch.bfloat16

    def _plan_group(ws: int, coord, token_budget: Optional[int]) -> tuple[int, str]:
        group_nnodes = _resolve_group_nnodes(ws, coord.cpu_group)
        group_backend = _normalize_fusion_backend(
            backend, is_multi_node=(group_nnodes > 1)
        )
        group_max_token_num = max_token_num
        if token_budget is not None:
            group_max_token_num = resolve_flashinfer_allreduce_max_token_num(
                base_max_token_num=max_token_num,
                hidden_dim=hidden_dim,
                dtype=dtype,
                backend=group_backend,
                world_size=ws,
                nnodes=group_nnodes,
                prefill_token_budget=token_budget,
            )
        group_max_token_num = _sync_max_token_num_across_group(
            group_max_token_num, coord.cpu_group
        )
        return group_max_token_num, group_backend

    def _group_needs_alloc(ws: int, rank: int, coord, target_tokens: int) -> bool:
        if ws <= 1:
            return False
        group_key = (coord.device_group, coord.cpu_group)
        group_registry = get_resources().buffers.get(_GROUP_WORKSPACES_BUFFER_KEY)
        owner = (
            group_registry.get(_group_registry_key(group_key))
            if isinstance(group_registry, dict)
            else None
        )
        return not (
            owner is not None
            and owner.initialized
            and owner.world_size == ws
            and owner.rank == rank
            and owner.group == group_key
            and owner.is_buffer_size_sufficient(
                token_num=target_tokens,
                hidden_dim=hidden_dim,
                dtype=effective_dtype,
                use_oneshot=use_oneshot,
            )
        )

    def _init_group(
        use_attn_tp_group: bool, ws: int, coord, group_max_token_num: int
    ) -> bool:
        if ws <= 1:
            return False
        fallback = max_token_num if group_max_token_num > max_token_num else None
        ok = ensure_workspace_initialized(
            max_token_num=group_max_token_num,
            hidden_dim=hidden_dim,
            dtype=dtype,
            use_oneshot=use_oneshot,
            use_attn_tp_group=use_attn_tp_group,
            fallback_max_token_num=fallback,
            sync_unavailable=False,
        )
        # Always synchronize availability across the full TP group even when a
        # subgroup reuses its existing owner (e.g. repeated warmup after an OOM
        # fallback where only some heterogeneous subgroups retry enlarging), so
        # reusing ranks never skip the collective while resizing peers wait.
        _sync_allreduce_unavailable_across_tp()
        if _flashinfer_allreduce_unavailable:
            cleanup_flashinfer_workspace()
            return False
        return ok

    if same_group:
        # When attention-TP and MoE share the exact same communicator group,
        # allocate one group-keyed workspace and expose a distinct non-owning
        # view on the MoE slot to halve MNNVL symmetric-memory overhead without
        # mutable aliasing between role slots.
        if attn_ws <= 1:
            return
        shared_budget = prefill_token_budget
        if moe_prefill_token_budget is not None:
            shared_budget = (
                moe_prefill_token_budget
                if shared_budget is None
                else max(shared_budget, moe_prefill_token_budget)
            )
        attn_target, _ = _plan_group(attn_ws, attn_coord, shared_budget)
        if not _init_group(True, attn_ws, attn_coord, attn_target):
            return
        _bind_shared_role_slot(
            use_attn_tp_group=False,
            group_key=(attn_coord.device_group, attn_coord.cpu_group),
        )
        return

    effective_moe_budget = (
        moe_prefill_token_budget
        if moe_prefill_token_budget is not None
        else prefill_token_budget
    )
    moe_target, moe_backend = (
        _plan_group(moe_ws, moe_coord, effective_moe_budget)
        if moe_ws > 1
        else (max_token_num, backend)
    )
    attn_target, attn_backend = (
        _plan_group(attn_ws, attn_coord, prefill_token_budget)
        if attn_ws > 1
        else (max_token_num, backend)
    )

    moe_needs_alloc = _group_needs_alloc(moe_ws, moe_rank, moe_coord, moe_target)
    attn_needs_alloc = _group_needs_alloc(attn_ws, attn_rank, attn_coord, attn_target)
    if moe_ws > 1 and attn_ws > 1:
        extra_vote_groups = _dedup_cpu_groups(attn_coord.cpu_group, _get_tp_cpu_group())
        joint_vote_groups = _dedup_cpu_groups(moe_coord.cpu_group, *extra_vote_groups)
        if _sync_flag_across_groups(
            moe_needs_alloc and attn_needs_alloc,
            joint_vote_groups,
            op=dist.ReduceOp.BAND,
        ):
            # Budget both distinct groups simultaneously before committing
            # either workspace so an enlarged MoE allocation cannot starve the
            # base attention decode workspace (which would disable fusion
            # globally while leaving the MoE workspace resident).
            # Agree across all participating groups on which probe stages run
            # so heterogeneous attention subgroups (e.g. TP12 + DP3 across two
            # 6-GPU nodes where outer TP4 groups enlarge while middle ranks
            # stay at base) never diverge into mismatched collectives.
            use_symm_device_memory = not is_confidential_compute()
            moe_base_needs_alloc = _group_needs_alloc(
                moe_ws, moe_rank, moe_coord, max_token_num
            )
            attn_base_needs_alloc = _group_needs_alloc(
                attn_ws, attn_rank, attn_coord, max_token_num
            )
            any_moe_enlarged = _sync_flag_across_groups(
                moe_target > max_token_num,
                joint_vote_groups,
                op=dist.ReduceOp.BOR,
            )
            any_attn_enlarged = _sync_flag_across_groups(
                attn_target > max_token_num,
                joint_vote_groups,
                op=dist.ReduceOp.BOR,
            )

            def _joint_probe(probe_moe: int, probe_attn: int) -> bool:
                return _preflight_check_workspace_memory(
                    world_size=moe_ws if probe_moe > 0 else 0,
                    max_token_num=probe_moe,
                    hidden_dim=hidden_dim,
                    dtype=effective_dtype,
                    cpu_group=moe_coord.cpu_group,
                    use_symm_device_memory=use_symm_device_memory,
                    backend=moe_backend,
                    use_oneshot=use_oneshot,
                    extra_specs=[
                        (
                            attn_ws if probe_attn > 0 else 0,
                            probe_attn,
                            hidden_dim,
                            effective_dtype,
                            attn_backend,
                            use_oneshot,
                        )
                    ],
                    extra_cpu_groups=extra_vote_groups,
                )

            preflight_ok = False
            if any_moe_enlarged or any_attn_enlarged:
                preflight_ok = _joint_probe(
                    moe_target
                    if (moe_target > max_token_num or moe_base_needs_alloc)
                    else 0,
                    attn_target
                    if (attn_target > max_token_num or attn_base_needs_alloc)
                    else 0,
                )
            if not preflight_ok and any_moe_enlarged and any_attn_enlarged:
                # Try preserving MoE prefill fusion with a base attention
                # workspace before shrinking both groups to base.
                if _joint_probe(
                    moe_target
                    if (moe_target > max_token_num or moe_base_needs_alloc)
                    else 0,
                    max_token_num if attn_base_needs_alloc else 0,
                ):
                    logger.warning(
                        "FlashInfer joint workspace preflight failed for "
                        "enlarged MoE (ws=%d, max_token_num=%d) + Attention "
                        "(ws=%d, max_token_num=%d); falling back Attention to "
                        "base max_token_num=%d while keeping MoE enlarged.",
                        moe_ws,
                        moe_target,
                        attn_ws,
                        attn_target,
                        max_token_num,
                    )
                    attn_target = max_token_num
                    preflight_ok = True
            if not preflight_ok and any_moe_enlarged and any_attn_enlarged:
                # If enlarged MoE alone exceeds the budget, still try preserving
                # enlarged attention with a base MoE workspace before shrinking
                # both groups to base.
                if _joint_probe(
                    max_token_num if moe_base_needs_alloc else 0,
                    attn_target
                    if (attn_target > max_token_num or attn_base_needs_alloc)
                    else 0,
                ):
                    logger.warning(
                        "FlashInfer joint workspace preflight failed for "
                        "enlarged MoE (ws=%d, max_token_num=%d) + Attention "
                        "(ws=%d, max_token_num=%d); falling back MoE to "
                        "base max_token_num=%d while keeping Attention enlarged.",
                        moe_ws,
                        moe_target,
                        attn_ws,
                        attn_target,
                        max_token_num,
                    )
                    moe_target = max_token_num
                    preflight_ok = True
            if not preflight_ok:
                if any_moe_enlarged or any_attn_enlarged:
                    logger.warning(
                        "FlashInfer joint workspace preflight failed for "
                        "enlarged MoE (ws=%d, max_token_num=%d) + Attention "
                        "(ws=%d, max_token_num=%d); falling back both groups "
                        "to base max_token_num=%d so decode allreduce fusion "
                        "remains available.",
                        moe_ws,
                        moe_target,
                        attn_ws,
                        attn_target,
                        max_token_num,
                    )
                    moe_target = max_token_num
                    attn_target = max_token_num
                # On repeated warmup after a prior base fallback, live base
                # owners may already cover max_token_num; do not require memory
                # for a duplicate pair before falling back to reusing them.
                any_base_needs_alloc = _sync_flag_across_groups(
                    moe_base_needs_alloc or attn_base_needs_alloc,
                    joint_vote_groups,
                    op=dist.ReduceOp.BOR,
                )
                if any_base_needs_alloc and not _joint_probe(
                    max_token_num if moe_base_needs_alloc else 0,
                    max_token_num if attn_base_needs_alloc else 0,
                ):
                    _flashinfer_allreduce_unavailable = True
                    _sync_allreduce_unavailable_across_tp()
                    cleanup_flashinfer_workspace()
                    return

    # Initialize MoE workspace
    _init_group(False, moe_ws, moe_coord, moe_target)
    if _flashinfer_allreduce_unavailable:
        return

    # Initialize attention workspace
    _init_group(True, attn_ws, attn_coord, attn_target)


def cleanup_flashinfer_workspace():
    buffers = get_resources().buffers
    seen: set[int] = set()
    group_registry = buffers.pop(_GROUP_WORKSPACES_BUFFER_KEY, None)
    if isinstance(group_registry, dict):
        for manager in group_registry.values():
            if manager is not None and id(manager) not in seen:
                seen.add(id(manager))
                manager.cleanup()
    for name in (_ATTN_WORKSPACE_BUFFER_KEY, _MOE_WORKSPACE_BUFFER_KEY):
        manager = buffers.pop(name, None)
        if manager is not None and id(manager) not in seen:
            seen.add(id(manager))
            manager.cleanup()
