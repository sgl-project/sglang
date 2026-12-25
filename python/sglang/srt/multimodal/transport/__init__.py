"""GPU transports for multimodal feature tensors."""

from typing import Literal

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_device, get_parallel

TensorTransportMode = Literal["cuda_ipc", "auto", "default"]


def determine_tensor_transport_mode() -> TensorTransportMode:
    """Select tensor transport from node topology, not rendezvous configuration.

    A rendezvous address may be present for single-node TP. Conversely, Ray can
    inject the address only into scheduler actors for a multi-node deployment,
    and external launchers may use an environment-based rendezvous instead.
    """
    if not _tokenizer_consumers_share_its_node():
        # CUDA IPC and POSIX shared memory are local to one node.
        return "default"
    return "cuda_ipc"


def _tokenizer_consumers_share_its_node() -> bool:
    """Whether every scheduler that reads tokenizer output is on that tokenizer's node.

    The Python tokenizer runs on node 0, and only the first pipeline stage's TP
    group reads its output; that group stays on node 0 unless a TP group spans
    nodes, and later stages receive requests from it, never from the tokenizer.
    With SGLANG_RUST_SERVER under attention DP, each DP group's first rank hosts
    its own listener, which tokenizes for that group alone.
    """
    parallel = get_parallel()
    if parallel.nnodes == 1:
        return True
    # Ray placement groups can put any rank on any node, and data-parallel
    # replicas spread across nodes.
    if get_device().use_ray or parallel.dp_size != 1:
        return False
    if parallel.nnodes <= parallel.pp_size:
        return True
    return (
        envs.SGLANG_RUST_SERVER.get()
        and parallel.attn_dp_enabled
        and _attn_dp_groups_fit_on_nodes()
    )


def _attn_dp_groups_fit_on_nodes() -> bool:
    """Whether no attention-DP group spans nodes. A group is a contiguous block of
    attn_tp_size * attn_cp_size TP ranks, and each node holds a contiguous block of
    a TP group's ranks (engine._calculate_rank_ranges)."""
    parallel = get_parallel()
    tp_size_per_node, remainder = divmod(
        parallel.tp_size, parallel.nnodes // parallel.pp_size
    )
    group_width = parallel.attn_tp_size * parallel.attn_cp_size
    return remainder == 0 and tp_size_per_node % group_width == 0
