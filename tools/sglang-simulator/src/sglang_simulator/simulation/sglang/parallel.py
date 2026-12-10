"""Use the deployment TP layout while running a single scheduler replica."""

from contextlib import contextmanager
from copy import copy
from inspect import signature
from typing import TYPE_CHECKING, Any

from msgspec.structs import asdict
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.utils import get_logger


class C_CPUGroupCoordinatorHook(BaseHook):
    HOOK_CLASS_NAME = "GroupCoordinator"
    HOOK_MODULE_NAME = "sglang.srt.distributed.parallel_state"

    @classmethod
    def hook(cls, target):
        original = target.__init__
        parameters = signature(original)

        def init(self, *args, **kwargs):
            call = parameters.bind(self, *args, **kwargs)
            if call.arguments["torch_distributed_backend"] == "gloo":
                call.arguments.update(use_pynccl=False, use_custom_allreduce=False)
            return original(*call.args, **call.kwargs)

        target.__init__ = init


if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = get_logger()


def _check_parallelism(fields: dict[str, Any]) -> None:
    unsupported = [
        f"--{name.replace('_', '-')}={fields[name]}"
        for name in (
            "pp_size",
            "attn_cp_size",
            "dcp_size",
            "moe_dp_size",
            "dwdp_size",
        )
        if fields[name] != 1
    ]
    if fields["nnodes"] != 1 and fields["attn_dp_size"] <= 1:
        unsupported.append(f"--nnodes={fields['nnodes']} requires Attention DP")
    if fields["enable_prefill_cp"]:
        unsupported.append("--enable-prefill-cp")
    if unsupported:
        raise NotImplementedError(
            f"Unsupported parallel options: {', '.join(unsupported)}"
        )


def simulation_server_args(server_args: "ServerArgs") -> "ServerArgs":
    from sglang_simulator.simulation.manager import ConfigManager

    distribution = ConfigManager.get_correct_drafts_distribution(0)
    if distribution.enabled:
        algorithm = (server_args.speculative_algorithm or "NEXTN").upper()
        if algorithm not in (
            "NEXTN",
            "EAGLE",
        ) or server_args.speculative_eagle_topk not in (None, 1):
            raise ValueError(
                "spec_correct_drafts_histogram models a linear NEXTN/EAGLE draft chain"
            )
        steps = server_args.speculative_num_steps
        width = server_args.speculative_num_draft_tokens
        if width is None:
            width = (
                steps + 1 if steps is not None else distribution.max_correct_drafts + 1
            )
        if width <= distribution.max_correct_drafts or (
            steps is not None and width != steps + 1
        ):
            raise ValueError(
                "Speculative verify width must cover spec_correct_drafts_histogram and equal speculative_num_steps + 1 when steps are set"
            )
        # The mock target worker performs verification and native KV allocation.
        server_args.speculative_algorithm = None
        server_args.speculative_num_draft_tokens = None
        server_args.speculative_num_steps = None
        server_args.enable_mixed_chunk = False

    resolved = _simulation_parallel_args(server_args)
    if distribution.enabled:
        resolved._simulator_verify_width = width
    return resolved


def _simulation_parallel_args(server_args: "ServerArgs") -> "ServerArgs":
    from sglang.srt.arg_groups.fields.parallel import Parallel

    override_kwargs: dict[str, Any] = asdict(server_args)
    server_args.resolve_once()
    resolved_server_args: dict[str, Any] = server_args.resolved_dict()
    _check_parallelism(resolved_server_args)
    # DP replicas need native workers and IPC; only collapse a single replica.
    if (
        resolved_server_args["dp_size"] != 1
        or resolved_server_args["attn_dp_size"] != 1
    ):
        if Envs.simulation_mode() != "BLOCKING":
            raise ValueError(
                "Multiple replicas (--dp-size or --attn-dp-size > 1) require BLOCKING mode"
            )
        server_args.check_server_args()
        return server_args
    if server_args.tp_size == 1:
        return server_args
    server_args.check_server_args()
    override_kwargs.update(tp_size=1, ep_size=1)
    # These defaults depend on the deployment width and device memory.
    for field_name in (
        "mem_fraction_static",
        "chunked_prefill_size",
        "page_size",
        "ple_offload_embedding",
    ):
        override_kwargs[field_name] = resolved_server_args[field_name]
    override_server_args = type(server_args)(**override_kwargs)
    deployment_parallel = Parallel(
        **{name: resolved_server_args[name] for name in Parallel.__struct_fields__}
    )
    override_server_args._simulator_parallel = deployment_parallel
    logger.info(
        "Simulating deployment TP=%d EP=%d with one scheduler process",
        deployment_parallel.tp_size,
        deployment_parallel.ep_size,
    )
    return override_server_args


@contextmanager
def model_parallel_layout(server_args):
    topology = getattr(server_args, "_simulator_parallel", None)
    if topology is None:
        yield
        return

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp, ep = topology.tp_size, topology.ep_size
    fields = dict(
        tp_size=tp, ep_size=ep, moe_ep_size=ep, attn_tp_size=tp, moe_tp_size=tp // ep
    )
    for name, width in (
        ("tp_group", tp),
        ("attn_tp_group", tp),
        ("moe_ep_group", ep),
        ("moe_tp_group", tp // ep),
    ):
        group = copy(getattr(parallel, name))
        group.world_size = width
        group.ranks = list(range(width))
        fields[name] = group
    with parallel.override(**fields):
        yield
