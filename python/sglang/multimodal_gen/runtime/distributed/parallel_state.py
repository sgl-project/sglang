# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/parallel_state.py
# Copyright 2023 The vLLM team.
# Adapted from
# https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
# Adapted from
# Copyright 2024 xDiT team.
# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py
# Copyright 2023 The vLLM team.
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

"""sglang-diffusion distributed state.

It takes over the control of the distributed environment from PyTorch.
The typical workflow is:

- call `init_distributed_environment` to initialize the distributed environment.
- call `initialize_model_parallel` or
 `maybe_init_distributed_environment_and_model_parallel` to initialize the
 model parallel groups.

- any code dealing with the distributed stuff

- call `destroy_model_parallel` to destroy the model parallel groups.
- call `destroy_distributed_environment` to destroy the distributed environment.

If you only need to use the distributed environment without model parallelism,
 you can skip the model parallel initialization and destruction steps.
"""

import contextlib
import datetime
import os
from contextlib import contextmanager
from typing import List, Optional

import torch
import torch.distributed
from torch.distributed import DeviceMesh, ProcessGroup

import sglang.multimodal_gen.envs as envs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .group_coordinator import (
    GroupCoordinator,
    SequenceParallelGroupCoordinator,
    get_local_torch_device,
    new_device_group,
)
from .utils import RankGenerator

logger = init_logger(__name__)

_WORLD: GroupCoordinator | None = None
_TP: GroupCoordinator | None = None
_SP: SequenceParallelGroupCoordinator | None = None
# Per-branch TP x SP slice (excludes PP, CFG, and DP) for collectives that must
# stay consistent across TP and SP shards without crossing CFG/DP/PP boundaries.
_TP_SP: GroupCoordinator | None = None
_PP: GroupCoordinator | None = None
_CFG: GroupCoordinator | None = None
_DP: GroupCoordinator | None = None
# all ranks serving one pipeline replica (every dim except dp); with
# dp_size == 1 it coincides with the world group
_REPLICA: GroupCoordinator | None = None
# Corresponding TP lanes across the replicated encoder copies in one pipeline
# replica. None means the encoder has only one TP copy, so batch DP cannot run.
_ENCODER_DP: GroupCoordinator | None = None
_SRT_MOE_EP = None
_VAE_DECODE: GroupCoordinator | None = None
# Same-(dp, pp, tp) ranks inside one replica (sp x cfg): the maximal legal
# orthogonal FSDP domain and the combined group for CFG->SP folding.
_SP_CFG: GroupCoordinator | None = None
_SP_CFG_GROUP_RANKS: list[list[int]] | None = None
# Folded SP view spanning sp x cfg ranks for stages that run without CFG.
_CFG_SP: SequenceParallelGroupCoordinator | None = None
_CFG_SP_OUTER_PG: ProcessGroup | None = None
_FSDP_MESH_CACHE: dict[tuple[int, int, str], DeviceMesh] = {}
_FSDP_EXTRA_PGS: list[ProcessGroup] = []
_DIT: ProcessGroup | None = None
_VAE: ProcessGroup | None = None
_TP_SP_PARALLEL_AXES = "tp-sp"
_SP_CFG_PARALLEL_AXES = "sp-cfg"
_VAE_DECODE_PARALLEL_AXES = "tp-sp-pp-cfg"
_REPLICA_PARALLEL_AXES = "tp-sp-pp-cfg"
_ENCODER_DP_PARALLEL_AXES = "sp-pp-cfg"


def get_world_group() -> GroupCoordinator:
    assert _WORLD is not None, "world group is not initialized"
    return _WORLD


def world_group_is_initialized() -> bool:
    return _WORLD is not None


def init_world_group(
    ranks: list[int], local_rank: int, backend: str
) -> GroupCoordinator:
    return GroupCoordinator(
        group_ranks=[ranks],
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=True,
        group_name="world",
    )


def _sync_srt_world_group() -> None:
    import sglang.srt.distributed.parallel_state as srt_parallel_state
    from sglang.srt.runtime_context import get_parallel

    if srt_parallel_state._WORLD is None:
        srt_parallel_state._WORLD = _WORLD
    if srt_parallel_state._WORLD is _WORLD:
        get_parallel().override_permanently(world_group=_WORLD)


def _clear_srt_world_group() -> None:
    import sglang.srt.distributed.parallel_state as srt_parallel_state

    if srt_parallel_state._WORLD is _WORLD:
        srt_parallel_state._WORLD = None


def _init_srt_moe_ep_group():
    """SRT's MOE EP group for FusedMoE layers.

    multimodal_gen has no expert parallelism: every rank keeps all experts
    and TP shards the weights inside each expert (``_MOE_TP = _TP``). The EP
    group must therefore be single-rank (``moe_ep_size=1``); aliasing
    ``_MOE_EP`` to ``_TP`` would partition experts across ranks and break
    FusedMoE dispatch.
    """
    import sglang.srt.distributed.parallel_state as srt_parallel_state

    world_size = torch.distributed.get_world_size()
    return srt_parallel_state.init_model_parallel_group(
        group_ranks=[[r] for r in range(world_size)],
        local_rank=get_world_group().local_rank,
        backend=torch.distributed.get_backend(get_world_group().device_group),
        use_pynccl=False,
        use_custom_allreduce=False,
        group_name="moe_ep",
    )


def _sync_srt_tp_group() -> None:
    """Expose this package's TP group, widths, and ranks to shared SRT layers.

    Use the group's actual width: sequence parallelism can make it wider than
    the TP size in the dummy SRT configuration. Other parallel dimensions are
    one. Overrides also work before SRT configuration is published.
    """
    global _SRT_MOE_EP
    import sglang.srt.distributed.parallel_state as srt_parallel_state
    from sglang.srt.runtime_context import derive_parallel_widths, get_parallel

    if srt_parallel_state._TP is None:
        srt_parallel_state._TP = _TP
    if srt_parallel_state._ATTN_TP is None:
        srt_parallel_state._ATTN_TP = _TP
    if srt_parallel_state._PP is None and _PP is not None:
        srt_parallel_state._PP = _PP
    if srt_parallel_state._TP is _TP and srt_parallel_state._MOE_TP is None:
        srt_parallel_state._MOE_TP = _TP
    if (
        _TP is not None
        and srt_parallel_state._TP is _TP
        and srt_parallel_state._MOE_TP is _TP
        and srt_parallel_state._MOE_EP is None
    ):
        _SRT_MOE_EP = _WORLD if _TP is _WORLD else _init_srt_moe_ep_group()
        srt_parallel_state._MOE_EP = _SRT_MOE_EP
    if srt_parallel_state._ATTN_TP is _TP:
        get_parallel().override_permanently(
            tp_group=_TP,
            attn_tp_group=_TP,
            tp_size=_TP.world_size,
            tp_rank=_TP.rank_in_group,
            attn_tp_rank=_TP.rank_in_group,
            moe_tp_rank=_TP.rank_in_group,
            attn_cp_rank=0,
            pp_rank=0,
            moe_ep_rank=0,
            **({"pp_group": _PP, "pp_size": _PP.world_size} if _PP is not None else {}),
            **derive_parallel_widths(
                tp_size=_TP.world_size,
                attn_cp_size=1,
                attn_dp_size=1,
                moe_ep_size=1,
                moe_dp_size=1,
                dcp_size=1,
                dcp_enabled=False,
            ),
        )


def _clear_srt_tp_group() -> None:
    global _SRT_MOE_EP
    import sglang.srt.distributed.parallel_state as srt_parallel_state
    from sglang.srt.runtime_context import get_parallel

    if srt_parallel_state._ATTN_TP is _TP:
        srt_parallel_state._ATTN_TP = None
        get_parallel().clear_stamp()
        if srt_parallel_state._WORLD is not None:
            # Restore the still-active WORLD handle after clearing TP overrides.
            get_parallel().override_permanently(world_group=srt_parallel_state._WORLD)
    if srt_parallel_state._TP is _TP:
        srt_parallel_state._TP = None
    if srt_parallel_state._PP is _PP:
        srt_parallel_state._PP = None
    if srt_parallel_state._MOE_TP is _TP:
        srt_parallel_state._MOE_TP = None
    if _SRT_MOE_EP is not None:
        if _SRT_MOE_EP is not _WORLD:
            _SRT_MOE_EP.destroy()
        if srt_parallel_state._MOE_EP is _SRT_MOE_EP:
            srt_parallel_state._MOE_EP = None
        _SRT_MOE_EP = None


def init_parallel_group_coordinator(
    group_ranks: List[List[int]],
    local_rank: int,
    backend: str,
    parallel_mode: str,
    **kwargs,
) -> GroupCoordinator:
    """Return a group coordinator for the given parallel mode."""
    assert parallel_mode in [
        "data",
        "pipeline",
        "tensor",
        "sequence",
        "tp_sp",
        "sp_cfg",
        "classifier_free_guidance",
        "vae_decode",
        "replica",
        "encoder_data",
    ], f"parallel_mode {parallel_mode} is not supported"
    if parallel_mode == "sequence":
        return SequenceParallelGroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
            group_name="sp_group",
            **kwargs,
        )
    else:
        group_name = {
            "pipeline": "pp_group",
            "tensor": "tp_group",
            "tp_sp": "tp_sp_group",
            "sp_cfg": "sp_cfg_group",
            "vae_decode": "vae_decode_group",
            "replica": "replica_group",
            "encoder_data": "encoder_dp_group",
        }.get(parallel_mode, "cfg_group")
        return GroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
            use_device_communicator=parallel_mode not in ("tensor", "tp_sp"),
            use_srt_custom_allreduce=parallel_mode == "tensor",
            group_name=group_name,
        )


def _get_vae_decode_group_ranks(
    rank_generator: RankGenerator,
) -> list[list[int]]:
    # VAE decode happens after each DP replica owns a different request result.
    # Decode can shard one request across TP/SP/PP/CFG ranks, but must not cross DP.
    return rank_generator.get_ranks(_VAE_DECODE_PARALLEL_AXES)


def _find_reusable_group_coordinator(
    *,
    group_ranks: list[list[int]],
    rank: int,
    local_rank: int,
    backend: str,
    candidates: tuple[GroupCoordinator | None, ...],
) -> GroupCoordinator | None:
    if not group_ranks:
        return None
    subgroup_sizes = {len(ranks) for ranks in group_ranks}
    if len(subgroup_sizes) != 1 or 0 in subgroup_sizes:
        return None
    target_ranks = next((ranks for ranks in group_ranks if rank in ranks), None)
    if target_ranks is None:
        return None

    expected_backend = "gloo" if len(target_ranks) == 1 else str(backend).lower()
    for candidate in candidates:
        if candidate is None or candidate.device_group is None:
            continue
        if (
            list(candidate.ranks) == list(target_ranks)
            and candidate.world_size == len(target_ranks)
            and candidate.local_rank == local_rank
            and str(torch.distributed.get_backend(candidate.device_group)).lower()
            == expected_backend
        ):
            return candidate
    return None


def _get_encoder_data_parallel_group_ranks(
    rank_generator: RankGenerator,
) -> list[list[int]]:
    return rank_generator.get_ranks(_ENCODER_DP_PARALLEL_AXES)


def get_tp_group() -> GroupCoordinator:
    assert _TP is not None, "tensor model parallel group is not initialized"
    return _TP


def get_tp_sp_group() -> GroupCoordinator:
    assert _TP_SP is not None, "tp-sp model parallel group is not initialized"
    return _TP_SP


def init_distributed_environment(
    world_size: int = 1,
    rank: int = 0,
    distributed_init_method: str | None = "env://",
    local_rank: int = 0,
    backend: str | None = None,
    device_id: torch.device | None = None,
    timeout: int | None = None,
):
    # Determine the appropriate backend based on the platform
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if backend is None:
        backend = current_platform.get_torch_distributed_backend_str()
        logger.info(
            "Using %s backend for %s platform", backend, current_platform.device_name
        )

    logger.debug(
        "world_size=%d rank=%d local_rank=%d "
        "distributed_init_method=%s backend=%s timeout=%s",
        world_size,
        rank,
        local_rank,
        distributed_init_method,
        backend,
        timeout,
    )
    if not torch.distributed.is_initialized():
        extra_args = {}
        if distributed_init_method is None:
            if world_size != 1 or rank != 0:
                raise ValueError(
                    "A multi-rank process group requires a rendezvous method"
                )
            # a standalone worker needs a process group, but has no peers to discover
            extra_args["store"] = torch.distributed.HashStore()

        # Binding a CUDA device here eagerly creates the NCCL communicator. Let
        # standalone workers initialize it on their first explicit CUDA collective.
        if current_platform.supports_distributed_device_id() and (
            distributed_init_method is not None or backend != "nccl"
        ):
            extra_args["device_id"] = device_id

        if timeout is not None:
            extra_args["timeout"] = datetime.timedelta(seconds=timeout)
            logger.info(f"Setting distributed timeout to {timeout} seconds")

        torch.distributed.init_process_group(
            backend=backend,
            init_method=distributed_init_method,
            world_size=world_size,
            rank=rank,
            **extra_args,
        )

    # set the local rank
    # local_rank is not available in torch ProcessGroup,
    # see https://github.com/pytorch/pytorch/issues/122816
    if local_rank == -1:
        # local rank not set, this usually happens in single-node
        # setting, where we can use rank as local rank
        if distributed_init_method == "env://":
            local_rank = envs.LOCAL_RANK
        else:
            local_rank = rank
    global _WORLD
    if _WORLD is None:
        ranks = list(range(torch.distributed.get_world_size()))
        _WORLD = init_world_group(ranks, local_rank, backend)
    else:
        assert _WORLD.world_size == torch.distributed.get_world_size(), (
            "world group already initialized with a different world size"
        )
    _sync_srt_world_group()


def get_sp_group() -> SequenceParallelGroupCoordinator:
    assert _SP is not None, "sequence parallel group is not initialized"
    return _SP


def get_dp_group() -> GroupCoordinator:
    assert _DP is not None, "data parallel group is not initialized"
    return _DP


def get_replica_group() -> GroupCoordinator:
    """The ranks that share this rank's request batch — its pipeline replica.

    Replica-wide encoder folding uses this group rather than the world group,
    which spans replicas when dp_size > 1. The encoder batch-DP group is the
    orthogonal non-TP subset of this replica. A process that only initialized
    the world group has exactly one replica by construction, so the world group
    doubles as it."""
    if _REPLICA is not None:
        return _REPLICA
    return get_world_group()


def get_encoder_data_parallel_group() -> GroupCoordinator | None:
    """Encoder copies that may split a batch inside one pipeline replica.

    Native encoders use the DiT TP group when they are not folded. The batch-DP
    group is therefore the orthogonal non-TP part of the replica: ranks with the
    same TP coordinate receive different batch slices, while every rank in one
    TP group receives the same slice. A pure-TP replica has only one encoder
    copy and returns None.
    """
    if _ENCODER_DP is not None:
        return _ENCODER_DP
    if not model_parallel_is_initialized():
        return get_world_group()
    return None


def _init_single_rank_model_parallel() -> None:
    """Every parallel axis spans the same worker and borrows the world's groups."""
    global _DP, _CFG, _PP, _SP, _TP, _TP_SP, _REPLICA, _ENCODER_DP, _VAE_DECODE, _DIT
    global _SP_CFG, _SP_CFG_GROUP_RANKS
    from .parallel_groups import PROCESS_GROUP

    world = get_world_group()
    assert _DP is None, "data parallel group is already initialized"
    _DP = _CFG = _PP = _TP = _TP_SP = _REPLICA = _ENCODER_DP = _VAE_DECODE = world
    _SP_CFG = world
    _SP_CFG_GROUP_RANKS = [[0]]
    _DIT = PROCESS_GROUP.ULYSSES_PG = PROCESS_GROUP.RING_PG = (
        PROCESS_GROUP.KV_GATHER_PG
    ) = world.device_group
    _SP = SequenceParallelGroupCoordinator.over_group(
        world, world.device_group, world.device_group
    )
    _sync_srt_tp_group()


# xDiT
def initialize_model_parallel(
    data_parallel_size: int = 1,
    classifier_free_guidance_degree: int = 1,
    sequence_parallel_degree: Optional[int] = None,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    kv_gather_degree: int = 1,
    tensor_parallel_degree: int = 1,
    pipeline_parallel_degree: int = 1,
    vae_parallel_size: int = 0,
    backend: Optional[str] = None,
) -> None:
    """
    Initialize model parallel groups.

    Arguments:
        data_parallel_size: number of data parallelism groups.
        classifier_free_guidance_degree: number of GPUs used for Classifier Free Guidance (CFG)
        sequence_parallel_degree: number of GPUs used for sequence parallelism. sequence_parallel_degree = ulysses_degree * ring_degree
        ulysses_degree: number of GPUs used for ulysses sequence parallelism.
        ring_degree: number of GPUs used for ring sequence parallelism.
        tensor_parallel_degree: number of GPUs used for tensor parallelism.
        pipeline_parallel_degree: number of GPUs used for pipeline parallelism.
        backend: distributed backend of pytorch collective comm.

    Let's say we have a total of 16 GPUs denoted by g0 ... g15 and we
    use 2 groups to parallelize the batch dim(dp), 2 groups to parallelize
    split batch caused by CFG, and 2 GPUs to parallelize sequence.

    dp_degree (2) * cfg_degree (2) * sp_degree (2) * pp_degree (2) = 16.

    The present function will create 8 data-parallel groups,
    8 CFG group, 8 pipeline-parallel group, and
    8 sequence-parallel groups:
        8 data-parallel groups:
            [g0, g8], [g1, g9], [g2, g10], [g3, g11],
            [g4, g12], [g5, g13], [g6, g14], [g7, g15]
        8 CFG-parallel groups:
            [g0, g4], [g1, g5], [g2, g6], [g3, g7],
            [g8, g12], [g9, g13], [g10, g14], [g11, g15]
        8 sequence-parallel groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7],
            [g8, g9], [g10, g11], [g12, g13], [g14, g15]
        8 pipeline-parallel groups:
            [g0, g2], [g4, g6], [g8, g10], [g12, g14],
            [g1, g3], [g5, g7], [g9, g11], [g13, g15]
    Note that for efficiency, the caller should make sure adjacent ranks
    are on the same DGX box. For example if we are using 2 DGX-1 boxes
    with a total of 16 GPUs, rank 0 to 7 belong to the first box and
    ranks 8 to 15 belong to the second box.
    """

    if backend is None:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        backend = current_platform.get_torch_distributed_backend_str()
    # Get world size and rank. Ensure some consistencies.
    assert torch.distributed.is_initialized()
    world_size: int = torch.distributed.get_world_size()
    backend = backend or torch.distributed.get_backend(get_world_group().device_group)

    dit_parallel_size = (
        data_parallel_size
        * classifier_free_guidance_degree
        * sequence_parallel_degree
        * pipeline_parallel_degree
        * tensor_parallel_degree
    )

    if world_size < dit_parallel_size:
        raise RuntimeError(
            f"world_size ({world_size}) is less than "
            f"tensor_parallel_degree ({tensor_parallel_degree}) x "
            f"pipeline_parallel_degree ({pipeline_parallel_degree}) x"
            f"sequence_parallel_degree ({sequence_parallel_degree}) x"
            f"classifier_free_guidance_degree "
            f"({classifier_free_guidance_degree}) x"
            f"data_parallel_degree ({data_parallel_size})"
        )

    if (
        world_size == dit_parallel_size == 1
        and ulysses_degree == ring_degree == kv_gather_degree == 1
        and vae_parallel_size == 0
    ):
        _init_single_rank_model_parallel()
        return

    rank_generator: RankGenerator = RankGenerator(
        tensor_parallel_degree,
        sequence_parallel_degree,
        pipeline_parallel_degree,
        classifier_free_guidance_degree,
        data_parallel_size,
        "tp-sp-pp-cfg-dp",
    )
    global _DP
    assert _DP is None, "data parallel group is already initialized"
    _DP = init_parallel_group_coordinator(
        group_ranks=rank_generator.get_ranks("dp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="data",
    )

    global _CFG
    assert _CFG is None, "classifier_free_guidance group is already initialized"
    _CFG = init_parallel_group_coordinator(
        group_ranks=rank_generator.get_ranks("cfg"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="classifier_free_guidance",
    )
    global _PP
    assert _PP is None, "pipeline model parallel group is already initialized"
    _PP = init_parallel_group_coordinator(
        group_ranks=rank_generator.get_ranks("pp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="pipeline",
    )

    global _SP
    assert _SP is None, "sequence parallel group is already initialized"

    from .parallel_groups import PROCESS_GROUP, set_seq_parallel_pg_by_sp_groups

    # Build SGLang Diffusion SP sub-groups based on the true SP groups. This is
    # critical when TP>1, because SP groups may be strided in global ranks
    # (e.g., tp-sp order).
    sp_groups = rank_generator.get_ranks("sp")
    set_seq_parallel_pg_by_sp_groups(
        sp_ulysses_degree=ulysses_degree,
        sp_ring_degree=ring_degree,
        rank=get_world_group().rank,
        sp_groups=sp_groups,
        sp_kv_gather_degree=kv_gather_degree,
    )

    _SP = init_parallel_group_coordinator(
        group_ranks=rank_generator.get_ranks("sp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="sequence",
        ulysses_group=PROCESS_GROUP.ULYSSES_PG,
        ring_group=PROCESS_GROUP.RING_PG,
        kv_gather_group=PROCESS_GROUP.KV_GATHER_PG,
    )

    global _TP
    assert _TP is None, "Tensor parallel group is already initialized"
    _TP = init_parallel_group_coordinator(
        group_ranks=rank_generator.get_ranks("tp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="tensor",
    )
    _sync_srt_tp_group()

    global _REPLICA
    assert _REPLICA is None, "replica group is already initialized"
    if data_parallel_size == 1:
        _REPLICA = get_world_group()
    else:
        replica_axis_groups = [
            group
            for degree, group in (
                (tensor_parallel_degree, _TP),
                (sequence_parallel_degree, _SP),
                (pipeline_parallel_degree, _PP),
                (classifier_free_guidance_degree, _CFG),
            )
            if degree > 1
        ]
        if len(replica_axis_groups) <= 1:
            # One nontrivial axis already is the replica group. If every axis
            # is size one, any singleton axis group represents the replica.
            _REPLICA = replica_axis_groups[0] if replica_axis_groups else _TP
        else:
            _REPLICA = init_parallel_group_coordinator(
                group_ranks=rank_generator.get_ranks(_REPLICA_PARALLEL_AXES),
                local_rank=get_world_group().local_rank,
                backend=backend,
                parallel_mode="replica",
            )

    global _TP_SP
    assert _TP_SP is None, "tp-sp model parallel group is already initialized"
    if tensor_parallel_degree > 1 and sequence_parallel_degree > 1:
        if (
            pipeline_parallel_degree == 1
            and classifier_free_guidance_degree == 1
            and vae_parallel_size == 0
        ):
            _TP_SP = _REPLICA
        else:
            _TP_SP = init_parallel_group_coordinator(
                group_ranks=rank_generator.get_ranks(_TP_SP_PARALLEL_AXES),
                local_rank=get_world_group().local_rank,
                backend=backend,
                parallel_mode="tp_sp",
            )
    elif sequence_parallel_degree > 1:
        _TP_SP = _SP
    else:
        _TP_SP = _TP

    global _ENCODER_DP
    assert _ENCODER_DP is None, "encoder data parallel group is already initialized"
    encoder_dp_degree = (
        sequence_parallel_degree
        * pipeline_parallel_degree
        * classifier_free_guidance_degree
    )
    if tensor_parallel_degree == 1:
        # With no encoder TP sharding, every replica rank owns a full encoder.
        _ENCODER_DP = _REPLICA
    elif encoder_dp_degree > 1:
        nontrivial_groups = [
            group
            for degree, group in (
                (sequence_parallel_degree, _SP),
                (pipeline_parallel_degree, _PP),
                (classifier_free_guidance_degree, _CFG),
            )
            if degree > 1
        ]
        if len(nontrivial_groups) == 1:
            # Reuse the existing axis group in the common TP x SP case.
            _ENCODER_DP = nontrivial_groups[0]
        else:
            _ENCODER_DP = init_parallel_group_coordinator(
                group_ranks=_get_encoder_data_parallel_group_ranks(rank_generator),
                local_rank=get_world_group().local_rank,
                backend=backend,
                parallel_mode="encoder_data",
            )

    global _SP_CFG, _SP_CFG_GROUP_RANKS
    assert _SP_CFG is None, "sp-cfg parallel group is already initialized"
    _SP_CFG_GROUP_RANKS = rank_generator.get_ranks(_SP_CFG_PARALLEL_AXES)
    sp_cfg_degree = sequence_parallel_degree * classifier_free_guidance_degree
    if pipeline_parallel_degree == 1:
        if tensor_parallel_degree == 1 or sp_cfg_degree > 1:
            _SP_CFG = _ENCODER_DP
        else:
            _SP_CFG = _SP
    elif sp_cfg_degree == 1 or classifier_free_guidance_degree == 1:
        _SP_CFG = _SP
    elif sequence_parallel_degree == 1:
        _SP_CFG = _CFG
    else:
        _SP_CFG = init_parallel_group_coordinator(
            group_ranks=_SP_CFG_GROUP_RANKS,
            local_rank=get_world_group().local_rank,
            backend=backend,
            parallel_mode="sp_cfg",
        )

    global _CFG_SP, _CFG_SP_OUTER_PG
    assert _CFG_SP is None, "CFG sequence parallel group is already initialized"
    if classifier_free_guidance_degree > 1:
        is_1d_kv_gather_alias = (
            kv_gather_degree > 1
            and ring_degree == 1
            and ulysses_degree == kv_gather_degree == sequence_parallel_degree
        )
        if sequence_parallel_degree == 1:
            _CFG_SP = SequenceParallelGroupCoordinator.over_group(
                _CFG, _SP.ring_group, _SP.kv_gather_group
            )
        elif ring_degree == 1 and kv_gather_degree == 1:
            _CFG_SP = SequenceParallelGroupCoordinator.over_group(
                _SP_CFG, _SP.ring_group, _SP.kv_gather_group
            )
        elif is_1d_kv_gather_alias:
            _CFG_SP = SequenceParallelGroupCoordinator.over_group(
                _SP_CFG, _SP.ring_group, _SP_CFG.device_group
            )
        elif ulysses_degree == 1:
            _CFG_SP = SequenceParallelGroupCoordinator.over_group(
                _SP_CFG,
                _SP_CFG.device_group if ring_degree > 1 else _SP.ring_group,
                _SP_CFG.device_group if kv_gather_degree > 1 else _SP.kv_gather_group,
                ulysses_group=_SP.ulysses_group,
            )
        else:
            # Inside each sp-cfg group (ulysses inner, ring or kv_gather middle,
            # cfg outer), fold cfg onto the outer slot while keeping ulysses fixed.
            my_rank = get_world_group().rank
            outer_cfg_pg = None
            for sp_cfg_ranks in _SP_CFG_GROUP_RANKS:
                for ulysses_idx in range(ulysses_degree):
                    outer_cfg_ranks = sp_cfg_ranks[ulysses_idx::ulysses_degree]
                    pg = new_device_group(outer_cfg_ranks, backend)
                    if my_rank in outer_cfg_ranks:
                        outer_cfg_pg = pg
            assert outer_cfg_pg is not None
            _CFG_SP_OUTER_PG = outer_cfg_pg
            _CFG_SP = SequenceParallelGroupCoordinator.over_group(
                _SP_CFG,
                outer_cfg_pg if ring_degree > 1 else _SP.ring_group,
                outer_cfg_pg if kv_gather_degree > 1 else _SP.kv_gather_group,
                ulysses_group=_SP.ulysses_group,
            )

    global _VAE_DECODE
    assert _VAE_DECODE is None, "VAE decode parallel group is already initialized"
    vae_decode_group_ranks = _get_vae_decode_group_ranks(rank_generator)
    # Prefer active DiT axis groups over _REPLICA/_WORLD so decode reuses a
    # communicator already initialized during denoising instead of a cold one.
    _VAE_DECODE = _find_reusable_group_coordinator(
        group_ranks=vae_decode_group_ranks,
        rank=get_world_group().rank,
        local_rank=get_world_group().local_rank,
        backend=backend,
        candidates=(_SP, _TP, _PP, _CFG, _TP_SP, _REPLICA, _WORLD),
    )
    if _VAE_DECODE is None:
        _VAE_DECODE = init_parallel_group_coordinator(
            group_ranks=vae_decode_group_ranks,
            local_rank=get_world_group().local_rank,
            backend=backend,
            parallel_mode="vae_decode",
        )

    if vae_parallel_size > 0:
        init_vae_group(dit_parallel_size, vae_parallel_size, backend)
    init_dit_group(dit_parallel_size, backend)


def get_cfg_sequence_parallel_group() -> SequenceParallelGroupCoordinator | None:
    return _CFG_SP


def _resolve_2d_fsdp_subgroups(
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
) -> tuple[ProcessGroup, ProcessGroup, list[list[int]]]:
    assert (
        _SP_CFG is not None
        and _SP_CFG_GROUP_RANKS is not None
        and _CFG is not None
        and _SP is not None
    )
    if hsdp_replicate_dim == _CFG.world_size and hsdp_shard_dim == _SP.world_size:
        my_grid = [
            _SP_CFG.ranks[r * hsdp_shard_dim : (r + 1) * hsdp_shard_dim]
            for r in range(hsdp_replicate_dim)
        ]
        return _CFG.device_group, _SP.device_group, my_grid

    my_rank = get_world_group().rank
    backend = torch.distributed.get_backend(get_world_group().device_group)
    rep_pg = None
    shard_pg = None
    my_grid = None
    for domain_ranks in _SP_CFG_GROUP_RANKS:
        grid = [
            domain_ranks[r * hsdp_shard_dim : (r + 1) * hsdp_shard_dim]
            for r in range(hsdp_replicate_dim)
        ]
        for s in range(hsdp_shard_dim):
            rep_ranks = [grid[r][s] for r in range(hsdp_replicate_dim)]
            pg = new_device_group(rep_ranks, backend)
            if my_rank in rep_ranks:
                rep_pg = pg
                _FSDP_EXTRA_PGS.append(pg)
        for r in range(hsdp_replicate_dim):
            shard_ranks = grid[r]
            pg = new_device_group(shard_ranks, backend)
            if my_rank in shard_ranks:
                shard_pg = pg
                _FSDP_EXTRA_PGS.append(pg)
        if my_rank in domain_ranks:
            my_grid = grid
    assert rep_pg is not None and shard_pg is not None and my_grid is not None
    return rep_pg, shard_pg, my_grid


def get_fsdp_device_mesh(
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
    device_type: str | None = None,
) -> DeviceMesh:
    """Return an FSDP/HSDP DeviceMesh scoped strictly to same-(dp, pp, tp) ranks.

    FSDP shards only across the orthogonal sp x cfg domain inside one replica,
    never crossing TP weight partitions, PP stages, or DP replicas.
    """
    assert _SP_CFG is not None and _SP_CFG_GROUP_RANKS is not None, (
        "model parallel group is not initialized"
    )
    if device_type is None:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        device_type = current_platform.device_type

    domain_size = _SP_CFG.world_size
    if hsdp_replicate_dim < 1 or hsdp_shard_dim < 1:
        raise ValueError(
            f"hsdp_replicate_dim ({hsdp_replicate_dim}) and hsdp_shard_dim "
            f"({hsdp_shard_dim}) must be positive"
        )
    if hsdp_replicate_dim * hsdp_shard_dim != domain_size:
        raise ValueError(
            f"hsdp_replicate_dim ({hsdp_replicate_dim}) * hsdp_shard_dim "
            f"({hsdp_shard_dim}) must equal the non-TP intra-replica FSDP "
            f"domain size sp_degree * cfg_parallel_degree ({domain_size})"
        )

    cache_key = (hsdp_replicate_dim, hsdp_shard_dim, device_type)
    cached = _FSDP_MESH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if hsdp_replicate_dim == 1:
        mesh = DeviceMesh.from_group(
            _SP_CFG.device_group,
            device_type,
            mesh_dim_names=("shard",),
        )
    else:
        rep_pg, shard_pg, my_grid = _resolve_2d_fsdp_subgroups(
            hsdp_replicate_dim, hsdp_shard_dim
        )
        mesh = DeviceMesh.from_group(
            [rep_pg, shard_pg],
            device_type,
            mesh=my_grid,
            mesh_dim_names=("replicate", "shard"),
        )

    _FSDP_MESH_CACHE[cache_key] = mesh
    return mesh


@contextmanager
def use_sequence_parallel_group(sp_group: SequenceParallelGroupCoordinator):
    """Route every SP accessor in the scope to ``sp_group``.

    Latent shards, RoPE offsets and the Ulysses all-to-alls all read the group
    through these accessors, so a stage runs entirely on one topology.
    """
    global _SP
    old_sp_group = _SP
    _SP = sp_group
    try:
        yield
    finally:
        _SP = old_sp_group


def get_sp_world_size() -> int:
    """Return world size for the sequence model parallel group."""
    return get_sp_group().world_size


def get_sp_parallel_rank() -> int:
    """Return my rank for the sequence model parallel group."""
    return get_sp_group().rank_in_group


def get_world_size() -> int:
    """Return world size for the world group."""
    return get_world_group().world_size


def get_world_rank() -> int:
    """Return my rank for the world group."""
    return get_world_group().rank


def get_dp_world_size() -> int:
    """Return world size for the data parallel group."""
    return get_dp_group().world_size


def get_dp_rank() -> int:
    """Return my rank for the data parallel group."""
    return get_dp_group().rank_in_group


def maybe_init_distributed_environment_and_model_parallel(
    tp_size: int,
    sp_size: int,
    cfg_degree: int = 1,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    kv_gather_degree: int = 1,
    dp_size: int = 1,
    distributed_init_method: str | None = "env://",
    dist_timeout: int | None = None,
    pp_size: int = 1,
):
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if _WORLD is not None and model_parallel_is_initialized():
        # make sure the tp and sp sizes are correct
        assert get_tp_world_size() == tp_size, (
            f"You are trying to initialize model parallel groups with size {tp_size}, but they are already initialized with size {get_tp_world_size()}"
        )
        assert get_sp_world_size() == sp_size, (
            f"You are trying to initialize model parallel groups with size {sp_size}, but they are already initialized with size {get_sp_world_size()}"
        )
        return
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = get_local_torch_device()
    logger.info(
        "Initializing distributed environment with world_size=%d, device=%s, timeout=%s",
        world_size,
        device,
        dist_timeout,
        main_process_only=False,
    )

    current_platform.set_device(device)
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method=distributed_init_method,
        device_id=device,
        backend=current_platform.get_torch_distributed_backend_str(),
        timeout=dist_timeout,
    )
    initialize_model_parallel(
        data_parallel_size=dp_size,
        classifier_free_guidance_degree=cfg_degree,
        tensor_parallel_degree=tp_size,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        kv_gather_degree=kv_gather_degree,
        sequence_parallel_degree=sp_size,
        pipeline_parallel_degree=pp_size,
    )


def model_parallel_is_initialized() -> bool:
    """Check if model parallel groups are initialized."""
    return (
        _DP is not None
        and _CFG is not None
        and _SP is not None
        and _PP is not None
        and _TP is not None
        and _VAE_DECODE is not None
    )


@contextmanager
def use_tensor_parallel_group(tp_group: GroupCoordinator):
    """Use one TP group consistently across diffusion and reused SRT modules.

    The scope replaces the module globals that ``get_tp_group()`` and srt's
    ``get_tp_group()`` / ``get_attention_tp_group()`` read, and — like srt's
    ``patch_tensor_parallel_group`` — the members the runtime context answers
    with, so that a size read from the published bag cannot disagree with a rank
    read from the swapped group.

    The parallel quotients are part of that set: the published config describes
    the launch (`tp=1` for a sequence-parallel run), not the group folded in
    here. Left out, an encoder built in this scope keeps its heads whole on
    `attn_tp_size == 1` while the `QKVParallelLinear` beside it shards on
    `tp_size == 2`, and the weight loader narrows past the end of the tensor.
    """
    from sglang.srt.runtime_context import derive_parallel_widths, get_parallel

    old_tp_group = get_tp_group()
    import sglang.srt.distributed.parallel_state as srt_parallel_state

    old_srt_tp_group = srt_parallel_state._TP
    old_srt_attention_tp_group = srt_parallel_state._ATTN_TP
    global _TP
    _TP = tp_group
    srt_parallel_state._TP = tp_group
    srt_parallel_state._ATTN_TP = tp_group
    try:
        with get_parallel().override(
            tp_size=tp_group.world_size,
            tp_rank=tp_group.rank_in_group,
            tp_group=tp_group,
            attn_tp_group=tp_group,
            attn_tp_rank=tp_group.rank_in_group,
            # a dense FFN's layer boundary reduces over the MoE-TP group
            moe_tp_group=tp_group,
            moe_tp_rank=tp_group.rank_in_group,
            # Only tensor parallelism folds here, so every other dimension is
            # one and the quotients come out of the shared derivation.
            **derive_parallel_widths(
                tp_size=tp_group.world_size,
                attn_cp_size=1,
                attn_dp_size=1,
                moe_ep_size=1,
                moe_dp_size=1,
                dcp_size=1,
                dcp_enabled=False,
            ),
        ):
            yield
    finally:
        _TP = old_tp_group
        srt_parallel_state._TP = old_srt_tp_group
        srt_parallel_state._ATTN_TP = old_srt_attention_tp_group


def get_tp_world_size() -> int:
    """Return world size for the tensor model parallel group."""
    return get_tp_group().world_size


def get_tp_rank() -> int:
    """Return my rank for the tensor model parallel group."""
    return get_tp_group().rank_in_group


def destroy_distributed_environment() -> None:
    global _WORLD
    _clear_srt_world_group()
    if _WORLD:
        _WORLD.destroy()
    _WORLD = None
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def cleanup_dist_env_and_memory(shutdown_ray: bool = False):
    destroy_model_parallel()
    destroy_distributed_environment()
    with contextlib.suppress(AssertionError):
        torch.distributed.destroy_process_group()
    if shutdown_ray:
        import ray  # Lazy import Ray

        ray.shutdown()


def get_tensor_model_parallel_world_size() -> int:
    """Return world size for the tensor model parallel group."""
    return get_tp_world_size()


def get_tensor_model_parallel_rank() -> int:
    """Return my rank for the tensor model parallel group."""
    return get_tp_rank()


def get_sequence_parallel_world_size() -> int:
    """Return world size for the sequence parallel group."""
    return get_sp_world_size()


def get_ulysses_parallel_world_size() -> int:
    return get_sp_group().ulysses_world_size


def get_ulysses_parallel_rank() -> int:
    return get_sp_group().ulysses_rank


def get_ring_parallel_world_size() -> int:
    return get_sp_group().ring_world_size


def get_ring_parallel_rank() -> int:
    return get_sp_group().ring_rank


def get_kv_gather_parallel_world_size() -> int:
    return get_sp_group().kv_gather_world_size


def get_kv_gather_parallel_rank() -> int:
    return get_sp_group().kv_gather_rank


def get_ulysses_ctx() -> tuple[int, int]:
    """(world_size, rank) of the Ulysses group; (1, 0) when uninitialized
    (unit tests / single-process debug paths)."""
    if not model_parallel_is_initialized():
        return 1, 0
    return get_ulysses_parallel_world_size(), get_ulysses_parallel_rank()


def get_ring_ctx() -> tuple[int, int]:
    """(world_size, rank) of the Ring group; (1, 0) when uninitialized."""
    if not model_parallel_is_initialized():
        return 1, 0
    return get_ring_parallel_world_size(), get_ring_parallel_rank()


def get_kv_gather_ctx() -> tuple[int, int]:
    """(world_size, rank) of the K/V-gather group; (1, 0) when uninitialized."""
    if not model_parallel_is_initialized():
        return 1, 0
    return get_kv_gather_parallel_world_size(), get_kv_gather_parallel_rank()


def get_pp_group() -> GroupCoordinator:
    assert _PP is not None, "pipeline model parallel group is not initialized"
    return _PP


# CFG
def get_cfg_group() -> GroupCoordinator:
    assert _CFG is not None, (
        "classifier_free_guidance parallel group is not initialized"
    )
    return _CFG


def get_classifier_free_guidance_world_size() -> int:
    """Return world size for the classifier_free_guidance parallel group."""
    return get_cfg_group().world_size


def get_classifier_free_guidance_rank() -> int:
    """Return my rank for the classifier_free_guidance parallel group."""
    return get_cfg_group().rank_in_group


def get_data_parallel_world_size() -> int:
    """Return world size for the data parallel group."""
    return get_dp_world_size()


def get_decode_parallel_group_coordinator() -> GroupCoordinator:
    assert _VAE_DECODE is not None, "VAE decode parallel group is not initialized"
    return _VAE_DECODE


def get_decode_parallel_world_size() -> int:
    return get_decode_parallel_group_coordinator().world_size


def get_decode_parallel_rank() -> int:
    return get_decode_parallel_group_coordinator().rank_in_group


def init_dit_group(
    dit_parallel_size: int,
    backend: str,
) -> None:
    global _DIT
    assert _DIT is None, "DIT group is already initialized"
    _DIT = new_device_group(list(range(dit_parallel_size)), backend)


def get_dit_group() -> ProcessGroup:
    assert _DIT is not None, "DIT group is not initialized"
    return _DIT


def init_vae_group(
    dit_parallel_size: int,
    vae_parallel_size: int,
    backend: str,
):
    # Initialize VAE group first
    global _VAE
    assert _VAE is None, "VAE parallel group is already initialized"
    vae_ranks = list(range(dit_parallel_size, dit_parallel_size + vae_parallel_size))
    _VAE = new_device_group(vae_ranks, backend)


def destroy_model_parallel() -> None:
    """Set the groups to none and destroy them."""
    global _TP, _SP, _TP_SP, _DP, _CFG, _PP, _VAE_DECODE, _DIT, _VAE
    global _REPLICA, _ENCODER_DP, _SP_CFG, _SP_CFG_GROUP_RANKS
    global _CFG_SP, _CFG_SP_OUTER_PG

    _clear_srt_tp_group()
    # The IPC transport keeps CUDA mappings associated with the current
    # Ulysses group. Drop them before tearing down the process groups.
    from .device_communicators.flashinfer_ulysses import close_all
    from .device_communicators.ipc_a2a import IPC_A2A
    from .device_communicators.ipc_a2a_multi import IPC_A2A_MULTI
    from .parallel_groups import PROCESS_GROUP

    close_all()
    IPC_A2A.reset()
    IPC_A2A_MULTI.reset()
    import sys

    sdma_mod = sys.modules.get(
        "sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a"
    )
    if sdma_mod is not None:
        sdma_mod.SDMA_A2A.reset()

    ipc_kv_mod = sys.modules.get(
        "sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_kv_gather"
    )
    if ipc_kv_mod is not None:
        ipc_kv_mod.IPC_KV_GATHER.reset()

    prepared_sage = sys.modules.get(
        "sglang.multimodal_gen.runtime.distributed.device_communicators.sage_ulysses"
    )
    if prepared_sage is not None:
        prepared_sage.shutdown_prepared_sage_ulysses()

    if _WORLD is not None and _TP is _WORLD:
        # The standalone topology owns no model-parallel process groups.
        _SP = _DIT = PROCESS_GROUP.ULYSSES_PG = PROCESS_GROUP.RING_PG = (
            PROCESS_GROUP.KV_GATHER_PG
        ) = None

    destroyed_groups = []
    for group in (
        _TP,
        _SP,
        _TP_SP,
        _DP,
        _CFG,
        _PP,
        _REPLICA,
        _ENCODER_DP,
        _SP_CFG,
        _VAE_DECODE,
    ):
        # Replica-derived groups may alias each other or the world group.
        if (
            group is not None
            and group is not _WORLD
            and all(group is not destroyed for destroyed in destroyed_groups)
        ):
            group.destroy()
            destroyed_groups.append(group)

    # Ulysses, Ring, and K/V-gather groups are created separately from the SP
    # coordinator, so GroupCoordinator.destroy() does not own or release them.
    # Explicitly destroy them here; otherwise repeated SP topology switches
    # leak NCCL communicators and their CUDA memory.
    destroyed_sequence_groups = []
    for group in (
        PROCESS_GROUP.ULYSSES_PG,
        PROCESS_GROUP.RING_PG,
        PROCESS_GROUP.KV_GATHER_PG,
        _CFG_SP_OUTER_PG,
        *_FSDP_EXTRA_PGS,
    ):
        if (
            group is not None
            and group is not torch.distributed.group.WORLD
            and all(group is not destroyed for destroyed in destroyed_sequence_groups)
        ):
            torch.distributed.destroy_process_group(group)
            destroyed_sequence_groups.append(group)
    PROCESS_GROUP.ULYSSES_PG = None
    PROCESS_GROUP.RING_PG = None
    PROCESS_GROUP.KV_GATHER_PG = None
    _FSDP_EXTRA_PGS.clear()
    _FSDP_MESH_CACHE.clear()

    for group in (_DIT, _VAE):
        if group is not None:
            torch.distributed.destroy_process_group(group)

    (
        _TP,
        _SP,
        _TP_SP,
        _DP,
        _CFG,
        _PP,
        _VAE_DECODE,
        _DIT,
        _VAE,
        _REPLICA,
        _ENCODER_DP,
        _SP_CFG,
        _SP_CFG_GROUP_RANKS,
        _CFG_SP,
        _CFG_SP_OUTER_PG,
    ) = (None,) * 15
