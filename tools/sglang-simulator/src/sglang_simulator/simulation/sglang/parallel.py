"""Use the deployment intra-stage TP/EP layout while preserving native PP stages."""

import sys
from contextlib import ExitStack, contextmanager
from copy import copy
from inspect import signature
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from msgspec.structs import asdict, replace
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.utils import get_logger


def get_pp_rank_and_size() -> tuple[int, int]:
    """Return the active (pp_rank, pp_size) from SGLang's parallel context."""
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        return int(parallel.pp_rank), int(parallel.pp_size)
    except Exception:
        return 0, 1


def is_pp_rank_zero() -> bool:
    """Return True for single-stage runs or the first pipeline stage."""
    pp_rank, _ = get_pp_rank_and_size()
    return pp_rank == 0


def repair_tensor_metadata_module() -> None:
    """Repair ``TensorMetadata.__module__`` when import hooks shift namedtuple frames."""
    mod_name = "sglang.srt.distributed.parallel_state"
    mod = sys.modules.get(mod_name)
    tensor_metadata = getattr(mod, "TensorMetadata", None)
    if (
        tensor_metadata is not None
        and getattr(tensor_metadata, "__module__", None) != mod_name
    ):
        tensor_metadata.__module__ = mod_name


class C_CPUGroupCoordinatorHook(BaseHook):
    HOOK_CLASS_NAME = "GroupCoordinator"
    HOOK_MODULE_NAME = "sglang.srt.distributed.parallel_state"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        repair_tensor_metadata_module()
        if getattr(target, "_sim_cpu_group_patched", False):
            return
        original = target.__init__
        parameters = signature(original)
        gpu_only_flags = [
            name
            for name in (
                "use_pynccl",
                "use_mscclpp",
                "use_custom_allreduce",
                "use_quick_allreduce",
                "use_torch_symm_mem_all_reduce",
            )
            if name in parameters.parameters
        ]

        def init(self, *args, **kwargs):
            call = parameters.bind(self, *args, **kwargs)
            if call.arguments.get("torch_distributed_backend") == "gloo":
                call.arguments.update({flag: False for flag in gpu_only_flags})
            return original(*call.args, **call.kwargs)

        target.__init__ = init
        target._sim_cpu_group_patched = True


if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = get_logger()


def _check_parallelism(fields: dict[str, Any]) -> None:
    unsupported = [
        f"--{name.replace('_', '-')}={fields[name]}"
        for name in (
            "moe_dp_size",
            "dwdp_size",
        )
        if fields[name] != 1
    ]
    nnodes = fields.get("nnodes", 1)
    pp_size = fields.get("pp_size", 1)
    attn_dp_size = fields.get("attn_dp_size", 1)
    if nnodes != 1 and attn_dp_size <= 1 and (pp_size <= 1 or pp_size % nnodes != 0):
        unsupported.append(
            f"--nnodes={nnodes} requires Attention DP or PP with pp_size % nnodes == 0"
        )
    if unsupported:
        raise NotImplementedError(
            f"Unsupported parallel options: {', '.join(unsupported)}"
        )


def simulation_server_args(server_args: "ServerArgs") -> "ServerArgs":
    from sglang_simulator.simulation.manager import ConfigManager

    distribution = ConfigManager.get_correct_drafts_distribution(0)
    if distribution.enabled:
        algorithm = (server_args.speculative_algorithm or "NEXTN").upper()
        if algorithm not in ("NEXTN", "EAGLE", "DFLASH") or (
            algorithm != "DFLASH"
            and server_args.speculative_eagle_topk not in (None, 1)
        ):
            raise ValueError(
                "spec_correct_drafts_histogram models a linear NEXTN/EAGLE/DFLASH draft chain"
            )
        steps = server_args.speculative_num_steps
        width = server_args.speculative_num_draft_tokens
        if width is None:
            width = (
                steps + 1 if steps is not None else distribution.max_correct_drafts + 1
            )
        if width <= distribution.max_correct_drafts or (
            algorithm != "DFLASH" and steps is not None and width != steps + 1
        ):
            raise ValueError(
                "Speculative verify width must cover spec_correct_drafts_histogram and equal speculative_num_steps + 1 when steps are set"
            )
        # The mock target worker performs verification and native KV allocation.
        server_args.speculative_algorithm = None
        server_args.speculative_draft_model_path = None
        server_args.speculative_num_draft_tokens = None
        server_args.speculative_num_steps = None
        server_args.enable_mixed_chunk = False

    resolved = _simulation_parallel_args(server_args)
    if distribution.enabled:
        resolved._simulator_verify_width = width
    return resolved


def _simulation_parallel_args(server_args: "ServerArgs") -> "ServerArgs":
    from sglang_simulator.compat import (
        attach_target_execution_config,
        capture_target_execution_config,
    )

    from sglang.srt.arg_groups.fields.parallel import Parallel

    target_execution = capture_target_execution_config(server_args)
    override_kwargs: dict[str, Any] = asdict(server_args)
    server_args.resolve_once()
    resolved_server_args: dict[str, Any] = server_args.resolved_dict()
    _check_parallelism(resolved_server_args)
    dp_size = resolved_server_args["dp_size"]
    attn_dp_size = resolved_server_args["attn_dp_size"]
    attn_cp_size = resolved_server_args["attn_cp_size"]
    dcp_size = resolved_server_args["dcp_size"]
    ep_size = resolved_server_args["ep_size"]
    enable_prefill_cp = bool(resolved_server_args["enable_prefill_cp"])
    # DP replicas need native workers and IPC; collapse intra-replica TP/CP/DCP.
    if dp_size != 1 or attn_dp_size != 1:
        if Envs.simulation_mode() != "BLOCKING":
            raise ValueError(
                "Multiple replicas (--dp-size or --attn-dp-size > 1) require BLOCKING mode"
            )
    sim_tp_size = attn_dp_size
    # The native launcher partitions PP x TP over the original hosts. Keep
    # the TP workers if folded stages cannot be split evenly across hosts.
    if (sim_tp_size * server_args.pp_size) % server_args.nnodes:
        sim_tp_size = server_args.tp_size
    needs_folding = (
        server_args.tp_size != sim_tp_size
        or ep_size != 1
        or attn_cp_size != 1
        or dcp_size != 1
        or enable_prefill_cp
    )
    if not needs_folding:
        if dp_size != 1 or attn_dp_size != 1:
            server_args.check_server_args()
        attach_target_execution_config(server_args, target_execution)
        return server_args
    server_args.check_server_args()
    override_kwargs.update(
        tp_size=sim_tp_size,
        ep_size=1,
        attn_cp_size=1,
        dcp_size=1,
        dcp_comm_backend=None,
        dcp_replicate_q_proj=None,
        enable_prefill_cp=False,
        cp_strategy=None,
        cp_kv_layout=None,
        enable_cp_tp_group_sharing=False,
        cp_decode_attn_mode=None,
        enable_kv_cache_sharding=False,
        enable_dsa_cache_layer_split=False,
    )
    # These defaults depend on the deployment width and device memory.
    for field_name in (
        "mem_fraction_static",
        "chunked_prefill_size",
        "page_size",
        "ple_offload_embedding",
        "disable_overlap_schedule",
    ):
        if field_name not in resolved_server_args:
            continue
        value = resolved_server_args[field_name]
        # handle_data_parallelism divides chunked_prefill_size by attn_dp_size
        # when override_server_args resolves again; restore the pre-division size.
        if (
            field_name == "chunked_prefill_size"
            and attn_dp_size > 1
            and value is not None
        ):
            value = value * attn_dp_size
        override_kwargs[field_name] = value
    override_server_args = type(server_args)(**override_kwargs)
    deployment_parallel = Parallel(
        **{name: resolved_server_args[name] for name in Parallel.__struct_fields__}
    )
    override_server_args._simulator_parallel = deployment_parallel
    if hasattr(server_args, "_launch_command"):
        override_server_args._launch_command = server_args._launch_command
    attach_target_execution_config(override_server_args, target_execution)
    logger.info(
        "Simulating deployment TP=%d EP=%d PP=%d ADP=%d CP=%d DCP=%d with %d scheduler process(es)",
        deployment_parallel.tp_size,
        deployment_parallel.ep_size,
        deployment_parallel.pp_size,
        deployment_parallel.attn_dp_size,
        deployment_parallel.attn_cp_size,
        deployment_parallel.dcp_size,
        sim_tp_size * deployment_parallel.pp_size * deployment_parallel.dp_size,
    )
    return override_server_args


@contextmanager
def _meta_moe_overrides(server_args):
    execution = getattr(server_args, "_simulator_execution", None)
    if execution is None:
        yield
        return
    redundant = int(execution.ep_num_redundant_experts or 0)
    target_a2a = execution.moe_a2a_backend
    restore_a2a = target_a2a not in (None, "none")
    if redundant <= 0 and not restore_a2a:
        yield
        return

    with ExitStack() as stack:
        if redundant > 0:
            from sglang.srt.runtime_context import get_exec

            exec_moe = getattr(get_exec(), "moe", None)
            if exec_moe is not None and callable(getattr(exec_moe, "override", None)):
                stack.enter_context(
                    exec_moe.override(ep_num_redundant_experts=redundant)
                )
        if restore_a2a:
            from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
            from sglang.srt.layers.moe.fused_moe_triton import layer as moe_layer
            from sglang.srt.layers.moe.utils import MoeA2ABackend
            from sglang.srt.runtime_context import get_context, get_flags, get_model

            try:
                a2a_enum = MoeA2ABackend(target_a2a)
            except ValueError:
                a2a_enum = None
            if a2a_enum is not None:
                ctx = get_context()
                is_pub = getattr(ctx, "is_config_namespace_published", None)
                model_ns = get_model()
                bound = (
                    getattr(model_ns, "moe_backends", None)
                    if callable(is_pub) and is_pub("model")
                    else None
                )
                if bound is not None and callable(getattr(model_ns, "override", None)):
                    stack.enter_context(
                        model_ns.override(
                            moe_backends=replace(bound, a2a_backend=a2a_enum)
                        )
                    )
                else:
                    moe_flags = get_flags().moe
                    prev_a2a = moe_flags.a2a_backend
                    moe_flags.a2a_backend = a2a_enum
                    stack.callback(setattr, moe_flags, "a2a_backend", prev_a2a)
                if hasattr(moe_layer, "create_moe_dispatcher"):
                    stack.enter_context(
                        patch.object(
                            moe_layer,
                            "create_moe_dispatcher",
                            lambda cfg, *_args, **_kwargs: moe_layer.StandardDispatcher(
                                cfg
                            ),
                        )
                    )
                stack.enter_context(
                    patch.object(DeepEPMoE, "__init__", moe_layer.FusedMoE.__init__)
                )
        yield


@contextmanager
def model_parallel_layout(
    server_args,
    *,
    tp_rank: int | None = None,
    include_dcp: bool = False,
):
    topology = getattr(server_args, "_simulator_parallel", None)
    if topology is None:
        with _meta_moe_overrides(server_args):
            yield
        return

    from sglang.srt.runtime_context import derive_spawn_ranks, get_parallel

    parallel = get_parallel()
    tp, ep = topology.tp_size, topology.ep_size
    attn_dp, attn_cp = topology.attn_dp_size, topology.attn_cp_size
    attn_tp = tp // (attn_dp * attn_cp)
    # A folded replica represents its first TP lane by default. With an unfolded
    # multi-host TP layout the CPU lane already includes the CP offset.
    if tp_rank is None:
        tp_rank = parallel.attn_dp_rank * (tp // attn_dp) + parallel.attn_tp_rank
    offset = topology.ep_join_rank_offset
    world_rank = offset + parallel.pp_rank * tp + tp_rank
    ranks = derive_spawn_ranks(
        world_rank=world_rank,
        tp_size=tp,
        ep_join_rank_offset=offset,
        attn_cp_size=attn_cp,
        attn_tp_size=attn_tp,
        moe_dp_size=1,
        moe_ep_size=ep,
    )
    attn_tp_rank = tp_rank % attn_tp
    fields = dict(
        tp_size=tp,
        tp_rank=tp_rank,
        ep_size=ep,
        moe_ep_size=ep,
        moe_ep_rank=ranks["moe_ep_rank"],
        moe_tp_rank=ranks["moe_tp_rank"],
        attn_tp_size=attn_tp,
        attn_tp_rank=attn_tp_rank,
        attn_dp_size=attn_dp,
        attn_cp_size=attn_cp,
        attn_cp_rank=ranks["attn_cp_rank"],
        enable_cp_tp_group_sharing=topology.enable_cp_tp_group_sharing,
        moe_tp_size=tp // ep,
    )
    if include_dcp and topology.dcp_size > 1:
        dcp = topology.dcp_size
        dcp_rank = attn_tp_rank % dcp
        fields.update(
            dcp_size=dcp,
            dcp_enabled=True,
            attn_dcp_size=dcp,
            dcp_rank=dcp_rank,
            attn_dcp_rank=dcp_rank,
        )
    for name, width, rank, stride in (
        ("tp_group", tp, tp_rank, 1),
        ("attn_tp_group", attn_tp, attn_tp_rank, 1),
        ("attn_cp_group", attn_cp, ranks["attn_cp_rank"], attn_tp),
        ("moe_ep_group", ep, ranks["moe_ep_rank"], tp // ep),
        ("moe_tp_group", tp // ep, ranks["moe_tp_rank"], 1),
    ):
        group = copy(getattr(parallel, name))
        group.world_size = width
        group.rank = world_rank
        group.rank_in_group = rank
        start = world_rank - rank * stride
        group.ranks = list(range(start, start + width * stride, stride))
        fields[name] = group
    with parallel.override(**fields), _meta_moe_overrides(server_args):
        yield



def iter_folded_parallel_layouts(server_args):
    """Yield parallel layouts for each deployment lane folded into this worker."""
    topology = getattr(server_args, "_simulator_parallel", None)
    if topology is None:
        yield model_parallel_layout(server_args)
        return

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    replica_width = topology.tp_size // topology.attn_dp_size
    if parallel.attn_tp_size * parallel.attn_cp_size >= replica_width:
        tp_rank = parallel.attn_dp_rank * replica_width + parallel.attn_tp_rank
        yield model_parallel_layout(server_args, tp_rank=tp_rank, include_dcp=True)
        return

    base_tp_rank = parallel.attn_dp_rank * replica_width
    for lane in range(replica_width):
        yield model_parallel_layout(
            server_args, tp_rank=base_tp_rank + lane, include_dcp=True
        )
