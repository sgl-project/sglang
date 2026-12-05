"""Use the deployment TP layout while running a single scheduler replica."""

from contextlib import contextmanager
from copy import copy

from msgspec.structs import asdict


def simulation_server_args(deployment):
    # DP replicas and pipeline stages have distinct scheduling and IPC behavior.
    # Keep those deployments native. A single replica can model TP ranks locally.
    if deployment.tp_size == 1:
        return deployment
    deployment.resolve_once()
    deployment.check_server_args()
    resolved = deployment.resolved_dict()
    if any(
        resolved.get(field, 1) != 1
        for field in (
            "pp_size",
            "dp_size",
            "attn_dp_size",
            "attn_cp_size",
            "dcp_size",
            "moe_dp_size",
            "nnodes",
        )
    ):
        return deployment
    fields = asdict(deployment)
    fields.update(tp_size=1, ep_size=1)
    # These defaults depend on the deployment width and device memory.
    for key in (
        "mem_fraction_static",
        "chunked_prefill_size",
        "page_size",
        "ple_offload_embedding",
    ):
        fields[key] = resolved[key]
    runner = type(deployment)(**fields)
    runner._simulator_tp_ep = (resolved["tp_size"], resolved["ep_size"])
    return runner


@contextmanager
def model_parallel_layout(server_args):
    topology = getattr(server_args, "_simulator_tp_ep", None)
    if topology is None:
        yield
        return

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp, ep = topology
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
