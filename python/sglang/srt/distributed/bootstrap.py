import logging
import os
import time
from typing import List, Optional

import torch
import torch.distributed as dist

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    maybe_init_shared_mooncake_transfer_engine,
)
from sglang.srt.distributed.gated_launch import maybe_wait_for_gated_launch
from sglang.srt.distributed.parallel_state import (
    _tag_groups_for_flashinfer_allreduce_only,
    get_default_distributed_backend,
    get_tp_group,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_custom_all_reduce,
    set_flashinfer_allreduce_only,
    set_mscclpp,
    set_torch_symm_mem_all_reduce,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attn_tp_push_comm import initialize_attn_tp_push_comm
from sglang.srt.layers.dp_attention import (
    init_dp_gathered_buffer,
    initialize_dp_attention,
    lm_head_vp_spans_replicas,
)
from sglang.srt.layers.layernorm_sp import initialize_layernorm_sp
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_parallel,
    get_serving,
    should_use_elastic_mooncake_ep,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_available_gpu_memory,
    is_gfx95_supported,
    is_host_cpu_arm64,
    is_npu,
    monkey_patch_p2p_access_check,
)
from sglang.srt.utils.foundry_adapter import get_foundry_adapter
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.patch_torch import register_sgl_tp_rank

logger = logging.getLogger(__name__)

_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu_arm64 = is_host_cpu_arm64()

# A representative per-peer payload for materializing the PyNCCL P2P
# connections used by the LM-head all-to-all. The input/output tensors are
# temporary; NCCL owns the transport resources retained after the warmup.
# In dsv4-pro, assume bs per dp is 120 and the vocab_size is 129280.
# Therefore, the chunk size that each peer sends is 120*129280/8=1.849MB.
# The total warmup bytes per peer should be 1.849*2 = 4MB
_LM_HEAD_ALL_TO_ALL_WARMUP_BYTES_PER_PEER = 4 << 20


#: Cleared by `destroy_model_parallel`.
_PARALLEL_INITIALISED = False


def reset_parallel_initialised() -> None:
    """Reset the initialization guard when model-parallel groups are destroyed."""
    global _PARALLEL_INITIALISED
    _PARALLEL_INITIALISED = False


def _bind_threads_if_cpu(*, device: str) -> "Optional[List[int]]":
    """Bind OpenMP threads to the NUMA node before CPU group initialization."""
    if device != "cpu":
        return None
    from sglang.srt.utils import numa_utils

    parallel = get_parallel()
    # Attention DP partitions the existing TP group rather than spawning
    # additional processes, so only the replicas multiply the process count.
    return numa_utils.init_threads_binding(
        numa_index=get_device().gpu_id,
        world_size=parallel.dp_size * parallel.tp_size * parallel.pp_size,
    )


def init_parallel_runtime(
    *,
    server_args: ServerArgs,
    device: str,
    dist_port: int,
) -> None:
    """Initialize the parallel runtime once, after publishing configuration.

    Set up CPU thread binding, the current device, and the shared Mooncake
    engine before creating process groups. Draft workers reuse their target's
    groups and must not call this function.
    """
    global _PARALLEL_INITIALISED
    if _PARALLEL_INITIALISED:
        raise RuntimeError(
            "init_parallel_runtime() ran twice in this process. The groups are built "
            "once, before anything that reads one exists; a second build is "
            "either a lost race between two entries or a runner trying to "
            "bring up its own. An elastic scale-up joins an existing WORLD "
            "through initialize_model_parallel directly and does not come "
            "through here."
        )
    _PARALLEL_INITIALISED = True
    # Foundry binds this rank's allocation region before any communicator.
    get_foundry_adapter().before_parallel_init(device)

    tic = time.perf_counter()
    logger.info("Init parallel begin.")

    # NPU: install transfer_to_npu to route torch.cuda.* to torch.npu.*
    if is_npu():
        from sglang.srt.hardware_backend.npu.utils import init_npu_backend

        init_npu_backend()

    backend = _resolve_backend(device=device)
    if not get_parallel().enable_p2p_check:
        monkey_patch_p2p_access_check()

    dist_init_method = _resolve_dist_init_method(dist_port=dist_port)
    _set_all_reduce_flags()

    local_omp_cpuid = _bind_threads_if_cpu(device=device)
    # Select the local device before communicator allocation and warmup.
    try:
        torch.get_device_module(device).set_device(get_device().gpu_id)
    except Exception:
        logger.warning(
            "Context: device=%s gpu_id=%s CUDA_VISIBLE_DEVICES=%s tp_rank=%s",
            device,
            get_device().gpu_id,
            os.environ.get("CUDA_VISIBLE_DEVICES"),
            get_parallel().tp_rank,
        )
        raise
    if current_platform.is_rocm() and is_gfx95_supported():
        from sglang.srt.distributed.bootstrap_rocm import reserve_runtime_memory

        reserve_runtime_memory(device=device, gpu_id=get_device().gpu_id)
    maybe_init_shared_mooncake_transfer_engine(gpu_id=get_device().gpu_id)
    if device == "xpu":
        _set_xpu_ccl_defaults()

    parallel = get_parallel()
    if device == "cpu":
        _init_cpu_threads_env(
            local_omp_cpuid=local_omp_cpuid,
            dist_init_method=dist_init_method,
        )

    _init_parallel_groups(
        backend=backend,
        dist_init_method=dist_init_method,
        server_args=server_args,
        gpu_id=get_device().gpu_id,
    )

    # Pre-warm NCCL/RCCL/HCCL to eliminate cold-start latency in first request
    # Controlled by --pre-warm-nccl flag (default: enabled on AMD GPUs)
    if get_exec().comm.pre_warm_nccl and (
        parallel.tp_size > 1 or parallel.pp_size > 1 or parallel.moe_ep_size > 1
    ):
        _prewarm_nccl()

    # CUDA graph capture enables the PyNCCL communicator for TP LM-head
    # all-to-all. Exercise that exact send/recv path before measuring
    # pre_model_load_memory so its persistent transport allocations are
    # included in later KV-cache sizing instead of appearing during capture.
    if (
        device == "cuda"
        and parallel.enable_tp_lm_head_all_to_all
        and parallel.tp_size > 1
    ):
        _prewarm_lm_head_all_to_all(
            get_tp_group(), flag="--enable-tp-lm-head-all-to-all"
        )
    if device == "cuda" and lm_head_vp_spans_replicas():
        _prewarm_lm_head_all_to_all(parallel.lm_head_vp_group, flag="--lm-head-vp-size")

    # CUDA EPLB uses the default process group, not the TP/EP coordinators.
    # Limit warmup to static full-EP layouts for now.
    if (
        device == "cuda"
        and backend == "nccl"
        and get_exec().moe.enable_eplb
        and get_exec().moe.elastic_ep_backend is None
        and parallel.pp_size == 1
        and parallel.moe_ep_size == parallel.tp_size > 1
    ):
        _prewarm_eplb_p2p()

    # Account for NPU EPLB's TP transports before sizing the KV cache.
    if (
        device == "npu"
        and get_exec().moe.enable_eplb
        and get_exec().moe.elastic_ep_backend is None
    ):
        from sglang.srt.hardware_backend.npu.eplb import prewarm_eplb_communication

        prewarm_eplb_communication()

    logger.info(f"Init parallel ends. elapsed={time.perf_counter() - tic:.2f} s")


def measure_pre_model_load_memory(*, device: str, is_draft_worker: bool) -> float:
    """Measure available memory for KV-cache sizing before this runner loads.

    Call after parallel initialization and before allocating model weights.
    """
    before_avail_memory = get_available_gpu_memory(device, get_device().gpu_id)

    maybe_wait_for_gated_launch(
        host=get_serving().host, port=get_parallel().gated_launch_port
    )

    # Draft workers reuse the target pool config and may exist on only one PP
    # stage; including them in this WORLD reduction would deadlock on absent
    # peers.
    solo = get_exec().moe.is_ep_offset_joiner  # Solo boot: no WORLD peers yet.
    pre_model_load_memory = get_available_gpu_memory(
        device,
        get_device().gpu_id,
        distributed=get_world_group().world_size > 1 and not (is_draft_worker or solo),
        cpu_group=get_world_group().cpu_group,
    )
    local_gpu_memory = get_available_gpu_memory(device, get_device().gpu_id)
    if get_parallel().tp_size > 1 and not is_draft_worker:
        _check_tp_memory_balance(
            pre_model_load_memory=pre_model_load_memory,
            local_gpu_memory=local_gpu_memory,
        )
    logger.info(
        f"Memory baseline taken. mem usage="
        f"{(before_avail_memory - local_gpu_memory):.2f} GB"
    )
    return pre_model_load_memory


def _resolve_backend(*, device: str) -> str:
    backend = get_default_distributed_backend(device)
    if device == "cuda" and get_exec().moe.elastic_ep_backend == "mooncake":
        backend = "mooncake"
    return backend


def _resolve_dist_init_method(*, dist_port: int) -> str:
    # Allow external orchestrators to override the distributed
    # init method.  When set to "env://", torch uses MASTER_ADDR/MASTER_PORT
    # env-vars and an externally-created TCPStore, completely avoiding port
    # conflicts with intra-host collocation.
    dist_init_method_override = envs.SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.get()
    if dist_init_method_override:
        dist_init_method = dist_init_method_override
    elif get_parallel().dist_init_addr:
        na = NetworkAddress.parse(get_parallel().dist_init_addr)
        dist_init_method = na.to_tcp()
    else:
        dist_init_method = NetworkAddress(
            get_serving().host or "127.0.0.1", dist_port
        ).to_tcp()
    return dist_init_method


def _set_all_reduce_flags() -> None:
    set_custom_all_reduce(not get_exec().comm.disable_custom_all_reduce)
    set_mscclpp(get_exec().comm.enable_mscclpp)
    set_torch_symm_mem_all_reduce(get_exec().comm.enable_torch_symm_mem)
    from sglang.srt.layers.flashinfer_comm_fusion import uses_cutedsl_ar_fusion

    set_flashinfer_allreduce_only(
        get_exec().comm.flashinfer_allreduce_fusion_backend is not None
        # cutedsl has no legacy workspace for tagged groups to reduce over.
        and not uses_cutedsl_ar_fusion()
    )


def _set_xpu_ccl_defaults() -> None:
    # oneCCL reads this when the first communicator is created. On Arc Pro B70 (TP4,
    # PCIe) it cuts graph-mode decode-size all-reduces from 17-26 us to 15-16 us
    # and leaves prefill-size ones unchanged; a user-set value wins.
    # With the XPU monokernels the path stays off: their decode graphs give wrong
    # tokens (a repeated token) when the all-reduces around the monokernel use it;
    # eager steps and the default path are fine.
    if getattr(get_exec().kernel, "enable_xpu_monokernel", False):
        os.environ.setdefault("CCL_SYCL_ALLREDUCE_ARC", "0")
        return
    # The path hangs once ranks of one communicator have run different numbers of
    # all-reduces on others. Attention DP does that: a rank with tokens reduces its
    # embeddings over its attention-TP group, an idle rank does not.
    if get_parallel().attn_dp_size > 1:
        os.environ.setdefault("CCL_SYCL_ALLREDUCE_ARC", "0")
        return
    if "Arc" in torch.xpu.get_device_name():
        os.environ.setdefault("CCL_SYCL_ALLREDUCE_ARC", "1")


def _set_shm_master_env(dist_init_method: Optional[str]) -> None:
    # setdefault so an explicit user-provided MASTER_ADDR/MASTER_PORT wins.
    prefix = "tcp://"
    if (
        dist_init_method
        and dist_init_method.startswith(prefix)
        and ":" in dist_init_method[len(prefix) :]
    ):
        host, port = dist_init_method[len(prefix) :].rsplit(":", 1)
        os.environ.setdefault("MASTER_ADDR", host)
        os.environ.setdefault("MASTER_PORT", port)


def _init_cpu_threads_env(
    *,
    local_omp_cpuid: Optional[List[int]],
    dist_init_method: Optional[str] = None,
) -> None:
    if _is_cpu_amx_available or _is_cpu_arm64:
        parallel = get_parallel()
        gpu_id = get_device().gpu_id
        mem_bind_env = os.environ.get("SGLANG_CPU_MEM_BIND", None)
        node_mem_bind = -1

        if mem_bind_env and (
            parallel.dp_size > 1 or parallel.pp_size > 1 or parallel.nnodes > 1
        ):
            raise ValueError(
                "SGLANG_CPU_MEM_BIND only supports TP on a single machine "
                "(dp_size=1, pp_size=1, nnodes=1)."
            )

        elif mem_bind_env:
            node_strings = [n.strip() for n in mem_bind_env.split(",")]
            if any(not n.isdecimal() for n in node_strings):
                raise ValueError(
                    "SGLANG_CPU_MEM_BIND must be a comma-separated list of "
                    "non-negative memory-node IDs; ranges are not supported."
                )
            nodes = [int(n) for n in node_strings]
            if len(nodes) != parallel.tp_size or len(set(nodes)) != len(nodes):
                raise ValueError(
                    f"SGLANG_CPU_MEM_BIND requires exactly {parallel.tp_size} "
                    f"distinct memory-node IDs (one per TP worker); got {nodes}."
                )
            if gpu_id != parallel.tp_rank:
                raise ValueError(
                    "SGLANG_CPU_MEM_BIND requires gpu_id == tp_rank; "
                    f"got gpu_id={gpu_id}, tp_rank={parallel.tp_rank}. "
                    "Offset or strided worker IDs are not supported."
                )
            node_mem_bind = nodes[gpu_id]

        # Bind OpenMP threads to CPU cores and bind memory to the target NUMA node
        if node_mem_bind < 0:
            torch.ops.sgl_kernel.init_cpu_threads_env(local_omp_cpuid)
        else:
            torch.ops.sgl_kernel.init_cpu_threads_env(local_omp_cpuid, node_mem_bind)

        # Set local size to hint SGLang to use shared memory based AllReduce
        os.environ["LOCAL_SIZE"] = str(parallel.tp_size)

        # shm.cpp names its /dev/shm segments from MASTER_ADDR/MASTER_PORT.
        # Feed each engine's unique dist_init_method (tcp://host:port) into
        # these env vars so co-located engines get distinct segment names and
        # don't collide.
        _set_shm_master_env(dist_init_method)

        # Scope the default TP shm segment per PP stage so distinct PP stages
        # with identical tp_rank don't collide on the same /dev/shm buffer.
        orig_master_port = os.environ.get("MASTER_PORT")
        if parallel.pp_size > 1:
            os.environ["MASTER_PORT"] = f"{orig_master_port or ''}_pp{parallel.pp_rank}"
        try:
            torch.ops.sgl_kernel.initialize(parallel.tp_size, parallel.tp_rank)
        finally:
            if parallel.pp_size > 1:
                if orig_master_port is None:
                    os.environ.pop("MASTER_PORT", None)
                else:
                    os.environ["MASTER_PORT"] = orig_master_port

    else:
        logger.warning(
            "init_cpu_threads_env and shared memory based AllReduce is disabled, only intel amx backend and arm64 are supported"
        )


def _init_parallel_groups(
    *,
    backend: str,
    dist_init_method: str,
    server_args: ServerArgs,
    gpu_id: int,
) -> None:
    parallel = get_parallel()
    tp_size, pp_size = parallel.tp_size, parallel.pp_size
    tp_rank, pp_rank = parallel.tp_rank, parallel.pp_rank
    is_ep_joiner = get_exec().moe.is_ep_joiner
    is_scale_joiner = get_exec().moe.is_ep_scale_joiner
    is_offset_joiner = get_exec().moe.is_ep_offset_joiner
    rank_offset = parallel.ep_join_rank_offset if is_offset_joiner else 0
    world_size = (
        rank_offset + tp_size * pp_size if is_scale_joiner else tp_size * pp_size
    )
    # Recover-into-retired-slot: WORLD is the launch cohort, not tp*pp.
    if is_offset_joiner and not is_scale_joiner:
        world_size = (server_args.elastic_ep_initial_size or tp_size) * pp_size
    rank = rank_offset + tp_size * pp_rank + tp_rank
    elastic_mooncake_ep_enabled = should_use_elastic_mooncake_ep(
        max_ep_size=parallel.max_ep_size,
        elastic_ep_initial_size=parallel.elastic_ep_initial_size,
        tp_size=tp_size,
    )

    init_distributed_environment(
        backend=backend,
        world_size=world_size,
        rank=rank,
        local_rank=gpu_id,
        distributed_init_method=dist_init_method,
        timeout=get_parallel().dist_timeout,
        moe_a2a_backend=get_exec().moe.moe_a2a_backend,
        recovered_rank=is_ep_joiner,
        max_world_size=get_parallel().max_ep_size,
        elastic_mooncake_ep_enabled=elastic_mooncake_ep_enabled,
    )
    initialize_model_parallel(
        enable_symm_mem=get_exec().comm.enable_symm_mem,
        # Only WORLD is extended during scale-up. The joiner's model-parallel
        # groups are fixed groups local to its launch cohort.
        recovered_rank=is_ep_joiner and not is_scale_joiner,
        rank_offset=rank_offset,
        max_world_size=None if is_scale_joiner else get_parallel().max_ep_size,
    )
    _tag_groups_for_flashinfer_allreduce_only()
    initialize_dp_attention(server_args=server_args)
    if is_npu():
        register_sgl_tp_rank(gpu_id)


def init_layer_runtime(*, model_config: ModelConfig) -> None:
    """Size the DP gathered buffer and resolve layernorm SP from the model."""
    init_dp_gathered_buffer(model_config)
    initialize_layernorm_sp(model_config=model_config)
    initialize_attn_tp_push_comm(
        hidden_size=model_config.hidden_size,
        uses_megamoe=get_exec().moe.moe_a2a_backend == "megamoe",
    )


def _prewarm_nccl() -> None:
    parallel = get_parallel()
    warmup_start = time.perf_counter()
    tp_group_handle = get_tp_group().device_group

    # Single warmup all_reduce to initialize NCCL/RCCL/HCCL communicator
    warmup_tensor = torch.zeros(1, device=torch.cuda.current_device())
    dist.all_reduce(warmup_tensor, group=tp_group_handle)
    current_platform.synchronize()

    warmup_elapsed = time.perf_counter() - warmup_start
    logger.info(
        f"NCCL/RCCL/HCCL warmup completed in {warmup_elapsed:.3f}s "
        f"(tp_size={parallel.tp_size}, pp_size={parallel.pp_size}, "
        f"ep_size={parallel.moe_ep_size})"
    )


def _prewarm_eplb_p2p() -> None:
    """Materialize EPLB's default-group NCCL transports before KV sizing."""
    warmup_start = time.perf_counter()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    free_before, _ = torch.cuda.mem_get_info()
    # Exercise bulk transfers as well as communicator creation.
    bytes_per_peer = 4 << 20
    send = torch.empty(bytes_per_peer, dtype=torch.uint8, device="cuda")
    recv = torch.empty(
        (world_size - 1, bytes_per_peer), dtype=torch.uint8, device="cuda"
    )
    ops = []
    for slot, peer in enumerate(p for p in range(world_size) if p != rank):
        ops.extend(
            [
                dist.P2POp(dist.isend, send, peer),
                dist.P2POp(dist.irecv, recv[slot], peer),
            ]
        )
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    # The rebalance also all-reduces the recorded expert counts on this group.
    dist.all_reduce(send.view(torch.int32))
    current_platform.synchronize()
    del ops, send, recv
    current_platform.empty_cache()
    free_after, _ = torch.cuda.mem_get_info()
    logger.info(
        "EPLB default-group P2P and all-reduce warmup completed in %.3fs "
        "(world_size=%d, free memory delta=%.2f MiB)",
        time.perf_counter() - warmup_start,
        world_size,
        (free_before - free_after) / (1 << 20),
    )


def _prewarm_lm_head_all_to_all(group, *, flag: str) -> None:
    """Materialize PyNCCL P2P resources before model-memory accounting."""
    warmup_start = time.perf_counter()
    pynccl_comm = group.get_available_pynccl_comm()
    if pynccl_comm is None:
        raise RuntimeError(
            f"{flag} requires an available PyNCCL communicator for CUDA graph capture."
        )

    numel = group.world_size * _LM_HEAD_ALL_TO_ALL_WARMUP_BYTES_PER_PEER
    warmup_input = torch.empty(numel, dtype=torch.uint8, device=group.device)
    warmup_output = torch.empty_like(warmup_input)

    # PyNCCL is disabled outside graph-capture contexts by default. Enable it
    # explicitly so eager startup does not fall back to ProcessGroupNCCL and
    # miss the P2P resources required by the captured all-to-all.
    with pynccl_comm.change_state(enable=True):
        pynccl_comm.all_to_all_single(warmup_output, warmup_input)
    current_platform.synchronize()

    del warmup_input, warmup_output
    current_platform.empty_cache()
    warmup_elapsed = time.perf_counter() - warmup_start
    logger.info(
        "LM-head PyNCCL all-to-all warmup on %s completed in %.3fs "
        "(world_size=%d, bytes_per_peer=%d)",
        group.unique_name,
        warmup_elapsed,
        group.world_size,
        _LM_HEAD_ALL_TO_ALL_WARMUP_BYTES_PER_PEER,
    )


def _check_tp_memory_balance(
    *, pre_model_load_memory: float, local_gpu_memory: float
) -> None:
    if pre_model_load_memory < local_gpu_memory * 0.9:
        msg = "The memory capacity is unbalanced. Some GPUs may be occupied by other processes. "
        msg += (
            f"{pre_model_load_memory=}, {local_gpu_memory=}, {local_gpu_memory * 0.9=}"
        )
        if envs.SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK.get():
            raise RuntimeError(msg)
        else:
            logger.warning(msg)
