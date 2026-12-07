"""Use the deployment TP layout while running a single scheduler replica."""

from contextlib import contextmanager
from copy import copy
from typing import TYPE_CHECKING, Any

from msgspec.structs import asdict

from sglang_simulator.utils import get_logger

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = get_logger()


def _check_parallelism(fields: dict[str, Any]) -> None:
    unsupported = [
        f"--{name.replace('_', '-')}={fields[name]}"
        for name in (
            "pp_size",
            "dp_size",
            "attn_dp_size",
            "attn_cp_size",
            "dcp_size",
            "moe_dp_size",
            "dwdp_size",
            "nnodes",
        )
        if fields[name] != 1
    ]
    if fields["enable_prefill_cp"]:
        unsupported.append("--enable-prefill-cp")
    if unsupported:
        raise NotImplementedError(
            "SGLang Simulator supports single-node, single-replica TP/EP only. "
            f"Unsupported parallel options: {', '.join(unsupported)}"
        )


def simulation_server_args(server_args: "ServerArgs") -> "ServerArgs":
    from sglang.srt.arg_groups.fields.parallel import Parallel

    override_kwargs: dict[str, Any] = asdict(server_args)
    _check_parallelism(override_kwargs)
    server_args.resolve_once()
    if server_args.tp_size == 1:
        return server_args
    server_args.check_server_args()
    resolved_server_args: dict[str, Any] = server_args.resolved_dict()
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
