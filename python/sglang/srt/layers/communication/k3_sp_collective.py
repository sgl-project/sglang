"""K3 SP-MoE MNNVL reduce-scatter/all-gather dispatch.

The reduce-scatter folds the pending attention residual into its reduction
epilogue.  The matching all-gather reassembles the token shards after MoE.
Both reuse the group's symmetric workspace and fall back as a pair outside
the checked-in GB200/GB300 tuning envelope.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceLease,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

_HIDDEN_SIZE = 7168
_SUPPORTED_WORLD_SIZES = (2, 4, 8, 16)

# Named persistent symmetric buffers, one per NVLS-aliased tensor. Every rank
# must resolve the same (buffer, offset) for these, which a per-forward
# allocation does not give -- see k3_ar_fusion.symm_buffer.
_O_PROJ = "sp_o_proj"  # TP-partial o_proj output, read by the pull RS
_ALL_GATHER = "sp_all_gather"  # full-batch output of the direct AG
_ATTN_RES_AG = "sp_attn_res_ag"  # ... and of its attention-residual fusion


class _State:
    def __init__(self, group: GroupCoordinator, lease: WorkspaceLease):
        self.group = group
        self.lease = lease

    @property
    def push_slot_bytes(self) -> int:
        return self.lease.request.push_slot_bytes


_STATE: Optional[_State] = None
_INITIALIZED = False
_O_PROJ_RESULT_BUFFERS: dict[int, torch.Tensor] = {}


def _init_state() -> Optional[_State]:
    global _STATE, _INITIALIZED
    if _INITIALIZED:
        return _STATE
    _INITIALIZED = True

    explicit = envs.SGLANG_K3_SP_COLLECTIVE.is_set()
    if explicit and not envs.SGLANG_K3_SP_COLLECTIVE.get():
        return None

    from sglang.srt.distributed.device_communicators.symm_workspace import (
        V2_PUSH_SLOT,
        WorkspaceRequest,
        request_group_workspace,
    )
    from sglang.srt.utils.device import get_device_sm

    a2a = get_exec().moe.moe_a2a_backend
    group = get_parallel().attn_tp_group
    device_sm = get_device_sm()
    lease = None
    if (
        device_sm in (100, 103)
        and group.world_size in _SUPPORTED_WORLD_SIZES
        and a2a in ("megamoe", "deepep")
    ):
        # pull barriers only; any request gets at least one semaphore per SM
        lease = request_group_workspace(
            group,
            WorkspaceRequest(
                owner="k3_sp_collective", push_slot_bytes=V2_PUSH_SLOT, semaphores=1
            ),
        )
    has_multicast = lease is not None and lease.has_multicast
    if not has_multicast:
        message = (
            "K3 SP collective requires SM100/SM103, TP2/TP4/TP8/TP16, "
            "MegaMoE/DeepEP, and a multicast symmetric workspace; using NCCL "
            "(sm=%s, world_size=%s, a2a=%s, workspace=%s, has_multicast=%s)."
            % (
                device_sm,
                group.world_size,
                a2a,
                lease is not None,
                has_multicast,
            )
        )
        (logger.warning if explicit else logger.info)(message)
        return None

    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    # Refuse to enable without a checked-in table for this exact device.
    if (
        sp_collective.get_dispatch(
            "reduce_scatter",
            group.world_size,
            _HIDDEN_SIZE,
            1,
            torch.device("cuda"),
        )
        is None
    ):
        (logger.warning if explicit else logger.info)(
            "K3 SP collective has no tuning table for %s; using NCCL.",
            torch.cuda.get_device_name(),
        )
        return None

    sp_collective.register_comm(lease.get_communicator, world_size=lease.world_size)
    attn_res_collective.register_comm(
        lease.get_communicator, world_size=lease.world_size
    )
    _STATE = _State(group, lease)
    logger.info(
        "K3 SP collective enabled (TP%d, fused RS residual + AG)",
        group.world_size,
    )
    if envs.SGLANG_K3_SP_ATTN_RES.get():
        logger.info(
            "K3 SP attention-residual carry enabled "
            "(local agg/bank write + normalized AG)"
        )
    _create_sp_symm_buffers(_STATE)
    return _STATE


def _create_sp_symm_buffers(state: _State) -> None:
    # Rendezvous (a collective) runs here on every rank, not on a buffer's first
    # use inside a forward or CUDA graph capture.
    names = [_O_PROJ, _ALL_GATHER]
    if envs.SGLANG_K3_SP_ATTN_RES.get():
        names.append(_ATTN_RES_AG)
    for name in names:
        _symm_buffer(state, name, 1, _HIDDEN_SIZE, torch.bfloat16)


def enabled() -> bool:
    return _init_state() is not None


def _symm_buffer(
    state: _State, name: str, rows: int, width: int, dtype: torch.dtype
) -> torch.Tensor:
    """Named persistent symmetric buffer over the group this module reduces on."""
    return k3_ar_fusion.symm_buffer(
        name, rows, width, dtype, group_name=state.group.cpu_group.group_name
    )


def push_covers(num_tokens: int, device: torch.device, group=None) -> bool:
    """Whether both the K3 all-gather to ``num_tokens`` rows and the K3
    reduce-scatter from ``num_tokens`` rows run the push strategy on ``group``
    (the attention-TP group the collective is bound to).

    Push output lives in regular (stream-ordered) memory, so a caller may run
    either collective outside the SP stage boundary -- e.g. on a side stream --
    without aliasing the persistent direct-AG / pull-RS symmetric buffers the
    boundary itself uses."""
    state = _init_state()
    if state is None or (group is not None and group is not state.group):
        return False
    if num_tokens <= 0 or num_tokens % state.group.world_size != 0:
        return False
    from sglang.kernels.ops.communication import sp_collective

    for kind in ("all_gather", "reduce_scatter"):
        dispatch = sp_collective.get_dispatch(
            kind,
            state.group.world_size,
            _HIDDEN_SIZE,
            num_tokens,
            device,
            element_size=2,
            max_push_size=state.push_slot_bytes,
        )
        if dispatch is None or dispatch.strategy != "push":
            return False
    return True


def requires_symmetric_rs(
    num_tokens: int, device: torch.device, element_size: int
) -> bool:
    """Whether standalone or fused RS reads o_proj through its NVLS alias."""
    state = _init_state()
    if state is None:
        return False
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "reduce_scatter",
        state.group.world_size,
        _HIDDEN_SIZE,
        num_tokens,
        device,
        element_size=element_size,
        max_push_size=state.push_slot_bytes,
    )
    if dispatch is not None and dispatch.strategy == "pull":
        return True
    if not envs.SGLANG_K3_SP_ATTN_RES.get():
        return False
    fusion = sp_collective.get_fusion_dispatch(
        "reduce_scatter_attn_res",
        state.group.world_size,
        _HIDDEN_SIZE,
        num_tokens,
        device,
    )
    return fusion is not None and fusion.strategy == "fused_pull"


def get_o_proj_output_buffer(
    num_tokens: int, dtype: torch.dtype, hidden_size: int = _HIDDEN_SIZE
) -> torch.Tensor:
    """Persistent symmetric storage for a TP-partial o_proj output."""
    state = _init_state()
    assert state is not None, "K3 SP collective is not initialized"
    return _symm_buffer(state, _O_PROJ, num_tokens, hidden_size, dtype)


def register_o_proj_output(result: torch.Tensor, output: torch.Tensor) -> None:
    """Associate a model-visible o_proj result/view with its symmetric backing."""
    if (
        result.ndim != output.ndim
        or result.shape[1:] != output.shape[1:]
        or result.shape[0] > output.shape[0]
        or result.dtype != output.dtype
    ):
        raise RuntimeError(
            "K3 o_proj result does not match its persistent symmetric output"
        )
    _O_PROJ_RESULT_BUFFERS[result.data_ptr()] = output


def _resolve_symmetric_o_proj_input(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Recover the persistent o_proj buffer if a model wrapper rebound its view.

    The second element is 0 when neither is symmetric, and the caller falls back.
    """
    input_mc_ptr = k3_ar_fusion.find_mc_ptr(tensor)
    if input_mc_ptr is not None:
        return tensor, input_mc_ptr
    output = _O_PROJ_RESULT_BUFFERS.get(tensor.data_ptr())
    if output is None:
        return tensor, 0
    return output, k3_ar_fusion.find_mc_ptr(output) or 0


def _eligible(
    state: _State,
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> bool:
    if (
        tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        or tensor.ndim != 2
        or tensor.shape[1] != _HIDDEN_SIZE
        or tensor.shape[0] <= 0
        or tensor.shape[0] % state.group.world_size != 0
    ):
        return False
    if residual is not None:
        local_shape = (tensor.shape[0] // state.group.world_size, tensor.shape[1])
        if (
            residual.shape not in (tensor.shape, local_shape)
            or residual.dtype != tensor.dtype
            or not residual.is_contiguous()
        ):
            return False
    # Note(ajit283): Push capacity participates in dispatch selection so an
    # oversized push can advance to a tuned pull/direct configuration.
    return True


def reduce_scatter_res(
    tensor: torch.Tensor, residual: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Return a fused local shard, or None when the NCCL fallback should run."""
    state = _init_state()
    if state is None or not _eligible(state, tensor, residual):
        return None
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "reduce_scatter",
        state.group.world_size,
        tensor.shape[1],
        tensor.shape[0],
        tensor.device,
        element_size=tensor.element_size(),
        max_push_size=state.push_slot_bytes,
    )
    if dispatch is None:
        return None
    output = torch.empty(
        (tensor.shape[0] // state.group.world_size, tensor.shape[1]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    if dispatch.strategy == "push":
        return sp_collective.reduce_scatter_res(
            state.group.world_size,
            tensor,
            output,
            residual,
            tuning=dispatch.tuning,
        )
    if dispatch.strategy == "pull":
        tensor, input_mc_ptr = _resolve_symmetric_o_proj_input(tensor)
        if input_mc_ptr == 0:
            logger.warning("K3 pull RS input is not symmetric; using NCCL.")
            return None
        return sp_collective.reduce_scatter_pull(
            state.group.world_size,
            tensor,
            output,
            residual,
            input_mc_ptr=input_mc_ptr,
            tuning=dispatch.tuning,
        )
    raise AssertionError(f"unknown K3 reduce-scatter strategy: {dispatch.strategy}")


def reduce_scatter_attn_res(
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor],
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    nvb: int,
    eps: float,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused NVLS pull RS + local residual + attention-residual aggregation."""
    state = _init_state()
    if (
        state is None
        or not envs.SGLANG_K3_SP_ATTN_RES.get()
        or not _eligible(state, tensor, residual)
    ):
        return None
    local_tokens = tensor.shape[0] // state.group.world_size
    if (
        bank.shape[0] != local_tokens
        or bank.ndim != 3
        or bank.shape[2] != _HIDDEN_SIZE
        or not bank.is_contiguous()
        or cw.shape != (_HIDDEN_SIZE,)
        or ow.shape != (_HIDDEN_SIZE,)
    ):
        return None
    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    dispatch = sp_collective.get_fusion_dispatch(
        "reduce_scatter_attn_res",
        state.group.world_size,
        tensor.shape[1],
        tensor.shape[0],
        tensor.device,
    )
    if dispatch is None or dispatch.strategy != "fused_pull":
        return None
    tensor, input_mc_ptr = _resolve_symmetric_o_proj_input(tensor)
    if input_mc_ptr == 0:
        logger.warning("K3 fused pull RS input is not symmetric; using separate path.")
        return None
    normed = torch.empty(
        (local_tokens, tensor.shape[1]), dtype=tensor.dtype, device=tensor.device
    )
    prefix = torch.empty_like(normed)
    attn_res_collective.attn_res_fused_pull_rs(
        state.group.world_size,
        tensor,
        residual,
        bank,
        cw,
        ow,
        normed,
        prefix,
        nvb,
        eps,
        input_mc_ptr=input_mc_ptr,
        max_blocks=dispatch.max_blocks,
    )
    return normed, prefix


def all_gather(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Return the reassembled full batch, or None for the NCCL fallback."""
    state = _init_state()
    if state is None:
        return None
    global_tokens = tensor.shape[0] * state.group.world_size
    if (
        tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        or tensor.ndim != 2
        or tensor.shape[1] != _HIDDEN_SIZE
        or tensor.shape[0] <= 0
    ):
        return None
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "all_gather",
        state.group.world_size,
        tensor.shape[1],
        global_tokens,
        tensor.device,
        element_size=tensor.element_size(),
        max_push_size=state.push_slot_bytes,
    )
    if dispatch is None:
        return None
    output_shape = (global_tokens, tensor.shape[1])
    if dispatch.strategy == "push":
        output = torch.empty(output_shape, dtype=tensor.dtype, device=tensor.device)
        return sp_collective.all_gather(
            state.group.world_size,
            tensor,
            output,
            tuning=dispatch.tuning,
        )
    if dispatch.strategy == "direct":
        output = _symm_buffer(
            state, _ALL_GATHER, global_tokens, tensor.shape[1], tensor.dtype
        )
        return sp_collective.all_gather_direct(
            state.group.world_size,
            tensor,
            output,
            output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
            tuning=dispatch.tuning,
        )
    raise AssertionError(f"unknown K3 all-gather strategy: {dispatch.strategy}")


def attn_res_all_gather(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    write_prefix: bool = False,
) -> Optional[torch.Tensor]:
    """Fused local attention-residual aggregation + direct multicast AG."""
    state = _init_state()
    if (
        state is None
        or not envs.SGLANG_K3_SP_ATTN_RES.get()
        or prefix.dtype != torch.bfloat16
        or not prefix.is_contiguous()
        or prefix.ndim != 2
        or prefix.shape[1] != _HIDDEN_SIZE
        or prefix.shape[0] <= 0
        or bank.ndim != 3
        or bank.shape[0] != prefix.shape[0]
        or bank.shape[2] != _HIDDEN_SIZE
        or not bank.is_contiguous()
        or cw.shape != (_HIDDEN_SIZE,)
        or ow.shape != (_HIDDEN_SIZE,)
    ):
        return None
    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    global_tokens = prefix.shape[0] * state.group.world_size
    dispatch = sp_collective.get_fusion_dispatch(
        "attn_res_all_gather",
        state.group.world_size,
        prefix.shape[1],
        global_tokens,
        prefix.device,
    )
    if dispatch is None or dispatch.strategy != "fused_direct":
        return None
    output = _symm_buffer(
        state, _ATTN_RES_AG, global_tokens, prefix.shape[1], prefix.dtype
    )
    attn_res_collective.attn_res_fused_direct_ag(
        state.group.world_size,
        prefix,
        bank,
        cw,
        ow,
        output,
        nvb,
        eps,
        output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
        max_blocks=dispatch.max_blocks,
        write_prefix=write_prefix,
    )
    return output


# --- LayerNorm SP collectives over the TP group -------------------------------
# Multicast kernels on k3_ar_fusion's plane when it is up and the shard is whole
# 16 B vectors; layernorm_sp's NCCL collectives otherwise.

# Measured on GB300 TP8 at 16K rows; re-tune when the kernels change.
_SP_RS_BLOCKS = 96
# A low-SM launch for a reduce-scatter that overlaps GEMMs on another stream. At
# most 8 blocks: the routed experts' cooperative routing kernel takes all but 8
# SMs and cannot start beside a kernel that holds more.
SP_RS_OVERLAP_BLOCKS = 8
_SP_AG_BLOCKS = 32
_SP_BLOCK_SIZE = 1024


def _sp_moe_plane_is_tp_plane() -> bool:
    """Whether the SP-MoE collective's plane can carry the LN-SP collectives.

    Under an EP a2a MoE backend (MegaMoE / DeepEP) k3_ar_fusion stays off (its
    auto-probe skips EP a2a), so its TP plane never registers sp_collective's
    communicator; the SP-MoE collective (_init_state) has registered one over the
    attention-TP group instead. When that group is the TP group (attention TP ==
    TP, as on a TP8 LN-SP prefill), it is the same peers and the same shared
    group workspace (request_group_workspace), so the LN-SP pull reduce-scatter
    and direct all-gather launch over it unchanged; their buffers are
    k3_ar_fusion.symm_buffer slices over the TP group, which do not need the
    fusion's state. Opt-in: SGLANG_OPT_K3_LNSP_ON_SPMOE_PLANE=1 (unset keeps
    the stock NCCL fallback)."""
    if not envs.SGLANG_OPT_K3_LNSP_ON_SPMOE_PLANE.get() or k3_ar_fusion.enabled():
        return False
    state = _init_state()
    if state is None:
        return False
    tp_group = get_parallel().tp_group
    return (
        tp_group.world_size in _SUPPORTED_WORLD_SIZES
        and state.group.world_size == tp_group.world_size
        and state.group.cpu_group.group_name == tp_group.cpu_group.group_name
    )


@cache
def _sp_multicast() -> bool:
    ready = (
        k3_ar_fusion.enabled()
        and get_parallel().tp_group.world_size in _SUPPORTED_WORLD_SIZES
        and k3_ar_fusion.register_sp_collective_comm()
    )
    shared = not ready and _sp_moe_plane_is_tp_plane()
    logger.info(
        "K3 LayerNorm SP collectives: %s%s",
        "pull reduce-scatter / direct all-gather on the TP multicast plane"
        if ready or shared
        else "NCCL",
        " (the SP-MoE collective's plane over the same TP group; K3 AR "
        "fusion is off under EP a2a)"
        if shared
        else "",
    )
    return ready or shared


def _sp_tuning(num_blocks: int):
    from sglang.kernels.ops.communication import sp_collective
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    comm = get_parallel().tp_group.ca_comm
    if isinstance(comm, CustomAllReduceV2):
        num_blocks = max(1, min(num_blocks, comm.config.num_pull_blocks))
    return sp_collective.Tuning(num_blocks, _SP_BLOCK_SIZE)


def _sp_kernel_takes(x: torch.Tensor, shard_rows: int) -> bool:
    return (
        x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and shard_rows > 0
        # The kernels move whole 16 B vectors.
        and shard_rows * x.shape[1] * x.element_size() % 16 == 0
        and _sp_multicast()
    )


def _sp_gather_name(width: int) -> str:
    return f"sp_gather_{width}"


def _sp_partial_name(name: str) -> str:
    return f"sp_partial_{name}"


def reserve_sp_buffers(
    gather_width: int,
    partial_widths: dict[str, int],
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Rendezvous the buffers :func:`sp_all_gather` (``gather_width``) and
    :func:`sp_partial_rows` (name -> width) read, at their full reserved rows.

    Call before the KV cache is sized, so its budget charges them like the weights:
    created lazily, they first appear at the first SP pass, after the KV and HiCache
    pools have taken the memory, where a refused multicast binding used to kill the
    scheduler. Collective: every TP rank, same arguments.
    """
    if not _sp_multicast():
        return
    names = {_sp_gather_name(gather_width): gather_width}
    names.update((_sp_partial_name(n), w) for n, w in partial_widths.items())
    # one row requested; each buffer reserves k3_ar_fusion's full row count
    reserved = [
        name
        for name, width in names.items()
        if k3_ar_fusion.try_symm_buffer(name, 1, width, dtype) is not None
    ]
    logger.info(
        "K3 LayerNorm SP multicast buffers reserved before KV cache sizing: %s%s",
        reserved,
        "" if len(reserved) == len(names) else
        f" (no multicast for {sorted(set(names) - set(reserved))}: NCCL there)",
    )


def sp_all_gather(local_rows: torch.Tensor, total_rows: int) -> torch.Tensor:
    """Gather every rank's token-row shard and trim the padding. The result is
    overwritten by the next gather of that width."""
    world_size = get_parallel().tp_group.world_size
    rows, width = local_rows.shape[0] * world_size, local_rows.shape[1]
    output = (
        k3_ar_fusion.try_symm_buffer(
            _sp_gather_name(width), rows, width, local_rows.dtype
        )
        if _sp_kernel_takes(local_rows, local_rows.shape[0])
        else None
    )
    if output is None:
        return layernorm_sp.all_gather_token_rows(local_rows, total_rows=total_rows)
    from sglang.kernels.ops.communication import sp_collective

    sp_collective.all_gather_direct(
        world_size,
        local_rows,
        output,
        output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
        tuning=_sp_tuning(_SP_AG_BLOCKS),
    )
    return output[:total_rows]


def sp_partial_rows(
    name: str, like: torch.Tensor, width: int, rows: Optional[int] = None
) -> torch.Tensor:
    """``[rows, width]`` storage (``rows`` defaults to ``like.shape[0]``) for a
    TP-partial output that sp_reduce_scatter can read in place."""
    if rows is None:
        rows = like.shape[0]
    if _sp_multicast():
        padded = ceil_align(rows, get_parallel().tp_group.world_size)
        buffer = k3_ar_fusion.try_symm_buffer(
            _sp_partial_name(name), padded, width, like.dtype
        )
        if buffer is not None:
            return buffer[:rows]
    return like.new_empty((rows, width))


def sp_reduce_scatter(
    partial: torch.Tensor, num_blocks: int = _SP_RS_BLOCKS
) -> torch.Tensor:
    """Sum a TP-partial ``[rows, width]`` output onto this rank's token-row
    shard, padding the rows to whole shards."""
    world_size = get_parallel().tp_group.world_size
    rows = partial.shape[0]
    padded = ceil_align(rows, world_size)
    full = (
        k3_ar_fusion.extend_rows(partial, padded)
        if _sp_kernel_takes(partial, padded // world_size)
        else None
    )
    if full is None:
        return layernorm_sp.reduce_scatter_token_rows(partial)
    from sglang.kernels.ops.communication import sp_collective

    full[rows:].zero_()
    return sp_collective.reduce_scatter_pull(
        world_size,
        full,
        partial.new_empty((padded // world_size, partial.shape[1])),
        None,
        input_mc_ptr=k3_ar_fusion.get_mc_ptr(full),
        tuning=_sp_tuning(num_blocks),
    )


def sp_can_gather_routed() -> bool:
    return get_parallel().tp_group.get_available_pynccl_comm() is not None


def sp_gather_routed(segments: list[torch.Tensor]) -> list[torch.Tensor]:
    """Every rank's rows of each routed MoE input, in one grouped all-gather."""
    return get_parallel().tp_group.all_gatherv(segments)
# --- LN-SP collective / GEMM overlap -------------------------------------
# SGLANG_OPT_K3_SP_COLLECTIVE_OVERLAP. An attention block on a LayerNorm-SP pass
# runs sp_all_gather -> full-row projection GEMMs ... o_proj GEMM ->
# sp_reduce_scatter, each collective exposed on the critical path. Both get the
# image's Blackwell SP collective GEMMs (sglang.kernels.ops.communication.
# sp_collective_gemm, as Muse Spark's layernorm_sp participants use them):
#
#   gather:  every rank stages its shard in symmetric memory; the copy engines
#            pull the peers' shards while each landed shard's projection GEMMs
#            run (the AG GEMM's cuBLAS path, here for several weights at once);
#   scatter: one CUTLASS GEMM with a multicast reduce-scatter epilogue
#            (matmul_reduce_scatter) for o_proj.
#
# Both keep their host-side launch work small (cached peer views, events and
# CuTe arguments): the prefill is launch bound in places and the extra host time
# would otherwise eat into the hidden collective time.
#
# Both run on the TP group's NCCL process group through the shared
# sp_collective_gemm_workspace buffers; the GEMMs stay BF16 (fp32 accumulate)
# and the reduction stays a BF16 multicast reduce, as in the serial path.

_overlap_logged = False


def sp_overlap_enabled() -> bool:
    """SGLANG_OPT_K3_SP_COLLECTIVE_OVERLAP on a TP group the SP collective GEMMs
    take (2/4/8 Blackwell ranks with the K3 multicast plane up)."""
    if not envs.SGLANG_OPT_K3_SP_COLLECTIVE_OVERLAP.get():
        return False
    from sglang.srt.utils.device import get_device_sm

    return (
        get_device_sm() in (100, 103)
        and get_parallel().tp_group.world_size in (2, 4, 8)
        and _sp_multicast()
    )


def log_sp_overlap(active: bool, detail: str) -> None:
    """One activation line per process (the proxy counts it on TP0-7)."""
    global _overlap_logged
    if _overlap_logged:
        return
    _overlap_logged = True
    if active:
        logger.info("K3 SP collective overlap active: %s", detail)
    else:
        logger.warning(
            "K3 SP collective overlap requested but inactive: %s", detail
        )


def _overlap_takes(padded_tokens: int) -> bool:
    """Whether an LN-SP pass of ``padded_tokens`` rows takes the overlap
    (SGLANG_OPT_K3_SP_OVERLAP_MIN_TOKENS); identical on every TP rank."""
    return padded_tokens >= envs.SGLANG_OPT_K3_SP_OVERLAP_MIN_TOKENS.get()


def _overlap_weight_ok(w: torch.Tensor, width: int) -> bool:
    return (
        w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.shape[1] == width
        and w.is_contiguous()
    )


# Per-workspace host-side state of the overlap gather (peer staging views and
# readiness events), built once: the K3 prefill is host-launch bound in places,
# so every call avoids re-wrapping symmetric buffers.
_AG_STATE: dict = {}
# The gather runs a weight per landed shard when it is this wide or wider, and
# narrower ones once over all gathered rows (a GEMV-like N gains nothing from
# the pipeline but pays a launch per shard).
_AG_PER_SHARD_MIN_N = 1024


def _ag_state(ws, world: int, dtype: torch.dtype):
    state = _AG_STATE.get(id(ws))
    if state is None:
        peers = [
            ws.handle.get_buffer(peer, tuple(ws.storage.shape), dtype)
            for peer in range(world)
        ]
        events = [torch.cuda.Event() for _ in range(world)]
        state = _AG_STATE[id(ws)] = (peers, events)
    return state


def all_gather_matmuls(
    local_rows: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    group,
    total_rows: int,
) -> list[torch.Tensor]:
    """``all_gather(local_rows)[:total_rows] @ w.T`` in token order for each
    ``[N, K]`` weight over the NCCL process group ``group``: every rank stages
    its shard in the AG workspace's symmetric memory, the copy engines pull the
    peer shards on the workspace copy stream, and each landed shard's GEMMs run
    on the current stream as soon as its event fires (sp_collective_gemm's
    cuBLAS AG path, for several weights sharing one gather). Weights narrower
    than _AG_PER_SHARD_MIN_N run once over every gathered row instead."""
    from sglang.kernels.ops.communication.sp_collective_gemm import _TILE_M
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )

    world = torch.distributed.get_world_size(group)
    rank = torch.distributed.get_rank(group)
    rows, k = local_rows.shape
    ws = sp_collective_gemm_workspace("ag", group, rows, k, local_rows, _TILE_M)
    peers, events = _ag_state(ws, world, local_rows.dtype)
    gathered = ws.gathered[: rows * world]
    main = torch.cuda.current_stream()
    # The first barrier protects the previous invocation's peer reads of this
    # rank's staging buffer; the second publishes the new shard.
    ws.handle.barrier(channel=0)
    ws.storage[:rows].copy_(local_rows)
    ws.handle.barrier(channel=0)
    ws.copy_stream.wait_stream(main)
    with torch.cuda.stream(ws.copy_stream):
        for step in range(1, world):
            peer = (rank + step) % world
            gathered[peer * rows : (peer + 1) * rows].copy_(
                peers[peer][:rows], non_blocking=True
            )
            events[peer].record(ws.copy_stream)
    wide = [w.shape[0] >= _AG_PER_SHARD_MIN_N for w in weights]
    outs = [local_rows.new_empty((rows * world, w.shape[0])) for w in weights]
    for step in range(world):
        peer = (rank + step) % world
        if step:
            main.wait_event(events[peer])
        shard = local_rows if step == 0 else gathered[peer * rows : (peer + 1) * rows]
        for w, out, per_shard in zip(weights, outs, wide):
            if per_shard:
                torch.mm(shard, w.t(), out=out[peer * rows : (peer + 1) * rows])
    if not all(wide):
        # every peer shard has landed (waited above); add the local one
        gathered[rank * rows : (rank + 1) * rows].copy_(local_rows)
        for w, out, per_shard in zip(weights, outs, wide):
            if not per_shard:
                torch.mm(gathered[:total_rows], w.t(), out=out[:total_rows])
    main.wait_stream(ws.copy_stream)
    return [out[:total_rows] for out in outs]


# Host-side CuTe arguments of the GEMM-RS that do not change between calls
# (workspace views, flags, weights), converted once.
_RS_FIXED_ARGS: dict = {}
_RS_WEIGHT_ARGS: dict = {}


def matmul_reduce_scatter_cached(x: torch.Tensor, weight: torch.Tensor, group):
    """sp_collective_gemm.matmul_reduce_scatter (same kernel, tiles, workspace
    and barrier) with its per-call CuTe tensor conversions of the persistent
    workspace and weight cached: reduce_scatter(x @ weight.T, SUM, dim=0)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.communication import sp_collective_gemm as scg
    from sglang.kernels.ops.communication.cutlass_gemm_reduce_scatter import (
        Sm100PersistentDenseGemmReduceScatterLDMCKernel,
    )
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )

    world, rank = scg._check_inputs(x, weight, group)
    if x.shape[0] % world:
        raise ValueError("GEMM-RS input rows must be padded to the TP world size")
    rows = x.shape[0] // world
    n, k = weight.shape
    mma_m, mma_n, use_2cta, cluster = scg._rs_tile(n)
    cta_m = mma_m // (2 if use_2cta else 1)
    padded_input = scg._pad_shards(x.contiguous(), world, cta_m)
    m = padded_input.shape[0]
    ws = sp_collective_gemm_workspace("rs", group, m, n, x, cta_m, (cta_m, mma_n))
    out = x.new_empty((m // world, n))
    fixed = _RS_FIXED_ARGS.get((id(ws), m))
    if fixed is None:
        fixed = _RS_FIXED_ARGS[(id(ws), m)] = dict(
            c=scg._tensor(ws.storage[:m]),
            comm_in_multicast_tensor=scg._tensor(ws.multicast[:m]),
            barrier_flag_unicast=scg._tensor(ws.flags),
            barrier_flag_multicast=scg._tensor(ws.flag_multicast),
            barrier_flag_unicast_per_peer=tuple(scg._tensor(t) for t in ws.peer_flags),
        )
    wkey = (weight.data_ptr(), tuple(weight.shape))
    b = _RS_WEIGHT_ARGS.get(wkey)
    if b is None:
        b = _RS_WEIGHT_ARGS[wkey] = (scg._tensor(weight), weight)
    args = dict(
        a=scg._tensor(padded_input),
        b=b[0],
        comm_out_unicast_tensor=scg._tensor(out),
        stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        **fixed,
    )
    key = ("rs", x.device, x.dtype, k, n, world, rank)
    if key not in scg._compiled:
        dtype = cutlass.BFloat16 if x.dtype == torch.bfloat16 else cutlass.Float16
        gemm = Sm100PersistentDenseGemmReduceScatterLDMCKernel(
            cutlass.Float32, dtype, use_2cta, (mma_m, mma_n), cluster, True, rank, world
        )
        gemm.can_implement((m, n, k, 1), dtype, dtype, "k", "k", "n")
        scg._compiled[key] = cute.compile(
            gemm, **args, max_active_clusters=ws.sms // (cluster[0] * cluster[1])
        )
    # The kernel's exit-flag offsets depend on M: fence every peer before reuse.
    ws.handle.barrier(channel=0)
    scg._compiled[key](**args)
    return out[:rows]


def sp_all_gather_matmuls(
    local_rows: torch.Tensor,
    total_rows: int,
    weights: tuple[torch.Tensor, ...],
) -> Optional[list[torch.Tensor]]:
    """LN-SP: ``all_gather(local_rows)[:total_rows] @ w.T`` for each ``[N, K]``
    BF16 weight with the gather hidden behind the GEMMs (all_gather_matmuls);
    None when the inputs do not fit it (the caller runs the serial gather)."""
    rows, width = local_rows.shape
    if (
        local_rows.dtype != torch.bfloat16
        or local_rows.ndim != 2
        or not local_rows.is_contiguous()
        or rows <= 0
        or width % 8
        or not _overlap_takes(rows * get_parallel().tp_group.world_size)
        or torch.cuda.is_current_stream_capturing()
        or not all(_overlap_weight_ok(w, width) for w in weights)
    ):
        return None
    return all_gather_matmuls(
        local_rows, weights, get_parallel().tp_group.device_group, total_rows
    )


def sp_matmul_reduce_scatter(
    x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """LN-SP: this rank's token-row shard of ``reduce_scatter(x @ weight.T)``
    for the full-row TP-partial input ``x`` of a row-parallel BF16 linear (rows
    padded to whole shards), as one CUTLASS GEMM with a multicast
    reduce-scatter epilogue (sp_collective_gemm.matmul_reduce_scatter); None
    when the inputs do not fit it (the caller runs the serial path)."""
    rows, k = x.shape if x.ndim == 2 else (0, 0)
    if (
        x.dtype != torch.bfloat16
        or x.ndim != 2
        or rows <= 0
        or k % 8
        or weight.shape[0] % 128
        or not _overlap_weight_ok(weight, k)
        or not _overlap_takes(ceil_align(rows, get_parallel().tp_group.world_size))
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    world_size = get_parallel().tp_group.world_size
    padded = ceil_align(rows, world_size)
    if padded != rows:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - rows))
    return matmul_reduce_scatter_cached(
        x.contiguous(), weight, get_parallel().tp_group.device_group
    )
