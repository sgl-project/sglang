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

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.layers.dp_attention import is_allocation_symmetric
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
# allocation does not give -- see k3_ar_fusion.SymmBuffer.
_O_PROJ = "sp_o_proj"  # TP-partial o_proj output, read by the pull RS
_ALL_GATHER = "sp_all_gather"  # full-batch output of the direct AG
_ATTN_RES_AG = "sp_attn_res_ag"  # ... and of its attention-residual fusion


class _State:
    def __init__(self, group: GroupCoordinator, lease: WorkspaceLease):
        self.group = group
        self.lease = lease
        self.buffers: dict[str, k3_ar_fusion.SymmBuffer] = {}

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
        state.buffers[name] = k3_ar_fusion.request_buffer(
            name, _HIDDEN_SIZE, group_name=state.group.cpu_group.group_name
        )
        state.buffers[name].bind()


def enabled() -> bool:
    return _init_state() is not None


def _symm_buffer(
    state: _State, name: str, rows: int, width: int, dtype: torch.dtype
) -> torch.Tensor:
    """Named persistent symmetric buffer over the group this module reduces on."""
    buffer = state.buffers[name]
    assert (width, dtype) == (buffer.width, torch.bfloat16), (name, width, dtype)
    return buffer.rows(rows)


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


@cache
def _sp_multicast() -> bool:
    ready = (
        k3_ar_fusion.enabled()
        and get_parallel().tp_group.world_size in _SUPPORTED_WORLD_SIZES
        and k3_ar_fusion.register_sp_collective_comm()
    )
    logger.info(
        "K3 LayerNorm SP collectives: %s",
        "pull reduce-scatter / direct all-gather on the TP multicast plane"
        if ready
        else "NCCL",
    )
    return ready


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


def request_all_gather(width: int) -> k3_ar_fusion.SymmBuffer:
    """Output buffer of :func:`sp_all_gather` for rows of ``width``."""
    return k3_ar_fusion.request_buffer(f"sp_gather_{width}", width, fallback=True)


def finalize_buffers() -> None:
    """Under LayerNorm SP, bind the requested K3 buffers before the KV cache is
    sized; the SP ones only when they would be read."""
    if not layernorm_sp.layernorm_sp_enabled():
        return
    k3_ar_fusion.finalize_buffers()
    if _sp_multicast():
        k3_ar_fusion.bind_fallback_buffers()


def sp_all_gather(
    local_rows: torch.Tensor, total_rows: int, *, buffer: k3_ar_fusion.SymmBuffer
) -> torch.Tensor:
    """Gather every rank's token-row shard into ``buffer`` and trim the padding.
    The result is overwritten by the next gather into ``buffer``."""
    world_size = get_parallel().tp_group.world_size
    rows = local_rows.shape[0] * world_size
    assert local_rows.shape[1] == buffer.width, (local_rows.shape, buffer.name)
    if not (_sp_kernel_takes(local_rows, local_rows.shape[0]) and buffer.fits(rows)):
        return layernorm_sp.all_gather_token_rows(local_rows, total_rows=total_rows)
    output = buffer.rows(rows)
    from sglang.kernels.ops.communication import sp_collective

    sp_collective.all_gather_direct(
        world_size,
        local_rows,
        output,
        output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
        tuning=_sp_tuning(_SP_AG_BLOCKS),
    )
    return output[:total_rows]


class MoeFrontPartials:
    """Storage for the fused MoE front's TP-partial latent and shared-expert sums,
    laid out for the collective that reduces them."""

    def __init__(self, *, latent_size: int, hidden_size: int):
        self.latent_size = latent_size
        self.hidden_size = hidden_size
        width = latent_size + hidden_size
        self._all_reduce_buffer = (
            k3_ar_fusion.request_buffer("moe_latent_shared", width)
            if k3_ar_fusion.enabled()
            else None
        )
        self._latent_buffer = k3_ar_fusion.request_buffer(
            "sp_partial_moe_latent", latent_size, fallback=True
        )
        self._shared_buffer = k3_ar_fusion.request_buffer(
            "sp_partial_moe_shared", hidden_size, fallback=True
        )

    def flat(self, like: torch.Tensor) -> torch.Tensor:
        """``[latent | shared]`` flattened for one all-reduce over the pair."""
        rows = like.shape[0]
        if self._all_reduce_buffer is not None:
            # The fused AR is pull-only: every rank must resolve the same offset.
            return self._all_reduce_buffer.rows(rows).view(-1)
        group = get_parallel().tp_group
        with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
            return like.new_empty(rows * (self.latent_size + self.hidden_size))

    def split(self, flat: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``(latent, shared)`` views of a :meth:`flat` buffer."""
        latent_numel = rows * self.latent_size
        return (
            flat[:latent_numel].view(rows, self.latent_size),
            flat[latent_numel:].view(rows, self.hidden_size),
        )

    def scattered(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(latent, shared)`` that sp_reduce_scatter can read in place."""
        latent = _partial_rows(self._latent_buffer, like)
        return latent, _partial_rows(self._shared_buffer, like)


def _partial_rows(buffer: k3_ar_fusion.SymmBuffer, like: torch.Tensor) -> torch.Tensor:
    rows = like.shape[0]
    padded = ceil_align(rows, get_parallel().tp_group.world_size)
    if _sp_multicast() and buffer.fits(padded):
        return buffer.rows(padded)[:rows]
    return like.new_empty((rows, buffer.width))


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
