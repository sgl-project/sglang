from __future__ import annotations

import functools
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum, auto
from typing import TYPE_CHECKING, Callable, List, NamedTuple, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.arg_groups.model_override_base import (
    ep_offset_joiner_of,
    resolving_view,
)
from sglang.srt.distributed import (
    GroupCoordinator,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_rank_to_dp_rank,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attn_tp_push_comm import (
    push_all_gather_into_tensor,
    push_reduce_scatter_tensor,
)
from sglang.srt.runtime_context import (
    derive_attention_ranks,
    derive_attn_tp_size,
    get_device,
    get_disagg,
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
    get_resources,
    get_schedule,
    get_spec,
    get_stream,
)
from sglang.srt.utils import get_bool_env_var, is_cpu, is_hip, is_xpu
from sglang.srt.utils.common import ceil_align

if is_xpu():
    # custom_all_reduce_v2 imports tvm_ffi, absent on XPU; isinstance(x, ()) is False.
    CustomAllReduceV2 = ()
else:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def deployment_attn_dp_size() -> int:
    """Return the deployment's attention-DP replica count.

    Draft scopes retain this count because their metadata gathers include
    the target's replicas.
    """
    parallel = get_parallel()
    return parallel.num_dp_ranks if parallel.attn_dp_enabled else 1


def dp_gather_width() -> int:
    """Return the DP gather width.

    After elastic scale-up, the gather spans the expanded WORLD; otherwise
    it spans the attention-DP replicas. Inside a draft scope that owns its
    attention, it is still the target's gather (see patch_tensor_parallel_group).
    """
    parallel = get_parallel()
    if world_dp_gather_enabled():
        return parallel.num_dp_ranks
    if get_flags().dp.scoped_gather_slot is not None:
        return deployment_attn_dp_size()
    return parallel.attn_dp_size


def dp_slot_in(per_rank) -> int:
    """Return this process's slot in a per-DP-replica sequence.

    The sequence carries one entry per replica of the gather this process
    takes part in, so its length is the gather width. Length one is the
    all-gather-skipped batch, which carries this process's entry alone.

    Under elastic EP it may be wider (dp_capacity_for); retirees are the tail.
    """
    if len(per_rank) == 1:
        return 0
    width = dp_gather_width()
    if len(per_rank) != width and not (
        len(per_rank) > width and get_exec().moe.elastic_ep_backend is not None
    ):
        raise ValueError(
            f"a per-replica sequence of {len(per_rank)} entries does not "
            f"belong to a DP gather of width {width}"
        )
    slot = dp_gather_slot()
    if slot >= len(per_rank):
        raise ValueError(
            f"DP slot {slot} is outside a per-replica sequence of "
            f"{len(per_rank)} entries"
        )
    return slot


def dp_gather_slot() -> int:
    """Return this process's index in the DP gather.

    After elastic scale-up, convert the physical EP rank (the TP rank plus the
    join offset) to its logical attention-DP replica; otherwise use the local
    attention-DP rank. Inside a draft scope that owns its attention, it is still
    the slot in the target's gather (see patch_tensor_parallel_group).
    """
    scoped = get_flags().dp.scoped_gather_slot
    if scoped is not None:
        return scoped
    parallel = get_parallel()
    if world_dp_gather_enabled():
        return physical_ep_rank_to_dp_rank(
            parallel.tp_rank + parallel.ep_join_rank_offset,
            attn_replica_size(),
        )
    return parallel.attn_dp_rank


def world_dp_gather_enabled() -> bool:
    """Whether DP gathers should use expanded WORLD after joiner admission."""
    dp = get_flags().dp
    return dp.use_world_group_for_gather and not dp.joiner_skip_all_gather


def enable_joiner_all_gather():
    get_flags().dp.joiner_skip_all_gather = False


def update_dp_attention_post_scale(new_dp_size: int, new_dp_rank: int):
    """Switch DP gathers to the expanded WORLD.

    The caller updates the configured widths; these arguments identify the
    scale-up in the log.
    """
    get_flags().dp.use_world_group_for_gather = True
    logger.debug(
        "[Elastic EP] dp_attention switched to WORLD: num_dp_ranks=%d dp_rank=%d",
        new_dp_size,
        new_dp_rank,
    )


_is_hip = is_hip()
_USE_ROCM700A_WA = _is_hip and get_bool_env_var("SGLANG_USE_ROCM700A")
_is_cpu = is_cpu()


class DpPaddingMode(IntEnum):
    # Padding tokens to max length and then gather tokens using `all_gather_into_tensor`
    MAX_LEN = auto()
    # Padding tokens to sum length and then gather tokens using `all_reduce`
    SUM_LEN = auto()

    def is_max_len(self):
        return self == DpPaddingMode.MAX_LEN

    def is_sum_len(self):
        return self == DpPaddingMode.SUM_LEN

    @classmethod
    def get_dp_padding_mode(
        cls, is_extend_in_batch, global_num_tokens: List[int]
    ) -> DpPaddingMode:
        gather_width = dp_gather_width()

        # (trangdough) pplx-kernels a2a is a symmetric collective: every EP rank
        # must dispatch the same number of tokens or the device-side handshake
        # deadlocks (idle DP ranks with 0 tokens never signal their peers).
        # Force MAX_LEN so all ranks are padded to equal token counts.
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        moe_a2a_backend = get_moe_a2a_backend()
        if moe_a2a_backend.is_pplx():
            return DpPaddingMode.MAX_LEN

        if moe_a2a_backend.is_deepep_v2() and envs.SGLANG_DEEPEP_V2_FORCE_MAX_LEN.get():
            return DpPaddingMode.MAX_LEN

        # When is_extend_in_batch and the gather spans several DP ranks, use
        # SUM_LEN to avoid padding overhead from uneven token distribution.
        # Over one rank, max_len equals sum_len, so prefer MAX_LEN mode
        # to enable symmetric memory optimization (needed for DSA CP, etc.).
        if is_extend_in_batch and gather_width > 1:
            # Hybrid-SSM models materialize idle ranks via the MAX_LEN
            # fabricated-row conversion; other models keep mainline SUM_LEN.
            if get_flags().dp.max_len_with_idle and min(global_num_tokens) == 0:
                return DpPaddingMode.MAX_LEN
            return DpPaddingMode.SUM_LEN

        if _decode_sum_len_fits_custom_all_reduce(global_num_tokens):
            return cls.SUM_LEN

        # we choose the mode that minimizes the communication cost
        # prefer MAX_LEN when communication cost is equal to enable symmetric memory
        max_len = max(global_num_tokens)
        sum_len = sum(global_num_tokens)
        if sum_len * 2 >= max_len * gather_width:
            return cls.MAX_LEN
        else:
            return cls.SUM_LEN

    @classmethod
    def get_default_mode_in_cuda_graph(
        cls, global_num_tokens: Optional[List[int]] = None
    ) -> DpPaddingMode:
        """``global_num_tokens``: a decode capture's per-rank token counts."""
        # TODO(kkhuang-amd): noqa, temporary work-around for rocm 7.0.0 alpha
        # it can be safely removed later, once RCCL fixed
        if _USE_ROCM700A_WA or (
            global_num_tokens is not None
            and _decode_sum_len_fits_custom_all_reduce(global_num_tokens)
        ):
            return cls.SUM_LEN
        else:
            return cls.MAX_LEN


def _decode_sum_len_fits_custom_all_reduce(global_num_tokens: List[int]) -> bool:
    """SUM_LEN gathers and combines DP decode rows with one TP all-reduce of the
    summed buffer; take it while the custom all-reduce can hold that buffer.
    A one-rank gather or a batch with an idle rank keeps the cost-based choice."""
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    if (
        dp_gather_width() <= 1
        or len(global_num_tokens) <= 1
        or min(global_num_tokens) == 0
        or not get_moe_a2a_backend().is_none()
        or get_spec().speculative_algorithm is not None
    ):
        return False
    comm = get_parallel().tp_group.ca_comm
    dp = get_flags().dp
    nbytes = sum(global_num_tokens) * dp.buffer_hidden_size * dp.buffer_dtype.itemsize
    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and nbytes <= comm.max_size
    )


class _DpGatheredBufferWrapper:
    """Facade for the DP gathered-buffer state: allocation metadata lives on
    ``flags.dp`` (set once at initialize_dp_attention). The per-forward
    sizing quartet stays as class attributes: the values are read inside
    torch.compile-traced model code, and attribute-source ints get dynamo's
    automatic-dynamic treatment, while contextvars are untraceable and dict
    slots value-guard into the recompile limit (one recompile per distinct
    size)."""

    # Real defaults (not bare annotations): the sizing quartet is overwritten
    # per-forward by set_dp_buffer_len, but callers that run before the first
    # forward — notably the load-time mhc_pre prewarm, which has no ForwardBatch
    # yet — read _dp_max_padding via is_allocation_symmetric(). A bare
    # annotation creates no class attribute, so those reads raised
    # AttributeError. Defaulting _dp_max_padding to False (non-symmetric) is
    # safe for prewarm: it only JIT-compiles kernels and never enters a real
    # all-reduce, so the symmetric pool is not needed there.
    _global_dp_buffer_len: int = 0
    _local_dp_buffer_len: int = 0
    _dp_max_padding: bool = False
    _global_num_tokens: Optional[List[int]] = None
    _global_num_tokens_gpu: Optional[torch.Tensor] = None

    @classmethod
    def set_metadata(cls, hidden_size: int, dtype: torch.dtype, device: torch.device):
        dp = get_flags().dp
        dp.buffer_hidden_size = hidden_size
        dp.buffer_dtype = dtype
        dp.buffer_device = device

    @classmethod
    def set_dp_buffer_len(
        cls,
        global_dp_buffer_len: int,
        local_dp_buffer_len: int,
        dp_max_padding: bool,
        global_num_tokens: Optional[List[int]] = None,
        global_num_tokens_gpu: Optional[torch.Tensor] = None,
    ):
        cls._global_dp_buffer_len = global_dp_buffer_len
        cls._local_dp_buffer_len = local_dp_buffer_len
        cls._dp_max_padding = dp_max_padding
        cls._global_num_tokens = global_num_tokens
        cls._global_num_tokens_gpu = global_num_tokens_gpu

    @classmethod
    def get_global_dp_buffer(cls, group: GroupCoordinator) -> torch.Tensor:
        """MAX_LEN multicast scratch is borrowed until the next gather."""
        dp = get_flags().dp
        if cls._dp_max_padding and not torch.compiler.is_compiling():
            buf0 = _dp_multimem_buffer(group.ca_comm, "ag")
            if (
                buf0 is not None
                and 0 < cls._global_dp_buffer_len <= buf0.tensor.shape[0]
                and dp.buffer_hidden_size == buf0.tensor.shape[1]
                and dp.buffer_dtype == buf0.tensor.dtype
                and _nvlink_dp_comm() is group.ca_comm
            ):
                buf = _next_dp_ag_multimem_buffer(group.ca_comm)
                assert buf is not None
                return buf.tensor[: cls._global_dp_buffer_len]
        with use_symmetric_memory(group, disabled=not cls._dp_max_padding):
            buffer = torch.empty(
                (cls._global_dp_buffer_len, dp.buffer_hidden_size),
                dtype=dp.buffer_dtype,
                device=dp.buffer_device,
            )
        return buffer

    @classmethod
    def get_local_dp_buffer(
        cls, group: GroupCoordinator, hidden_size: Optional[int] = None
    ) -> torch.Tensor:

        dp = get_flags().dp
        with use_symmetric_memory(group, disabled=not cls._dp_max_padding):
            buffer = torch.empty(
                (cls._local_dp_buffer_len, hidden_size or dp.buffer_hidden_size),
                dtype=dp.buffer_dtype,
                device=dp.buffer_device,
            )
        return buffer

    @classmethod
    def get_global_dp_buffer_len(cls) -> int:
        return cls._global_dp_buffer_len

    @classmethod
    def get_local_dp_buffer_len(cls) -> int:
        return cls._local_dp_buffer_len

    @classmethod
    def set_local_dp_buffer_len(cls, local_dp_buffer_len: int) -> None:
        cls._local_dp_buffer_len = local_dp_buffer_len

    @classmethod
    def get_dp_global_num_tokens(cls) -> List[int]:
        return cls._global_num_tokens

    @classmethod
    def get_dp_global_num_tokens_gpu(cls) -> Optional[torch.Tensor]:
        return cls._global_num_tokens_gpu

    @classmethod
    def get_dp_hidden_size(cls) -> int:
        return get_flags().dp.buffer_hidden_size

    @classmethod
    def get_dp_dtype(cls) -> torch.dtype:
        return get_flags().dp.buffer_dtype

    @classmethod
    def get_dp_device(cls) -> torch.device:
        return get_flags().dp.buffer_device

    @classmethod
    def is_dp_max_padding(cls) -> bool:
        return cls._dp_max_padding


def set_dp_buffer_len(
    global_dp_buffer_len: int,
    local_dp_buffer_len: int,
    dp_max_padding: bool,
    global_num_tokens: Optional[List[int]] = None,
    global_num_tokens_gpu: Optional[torch.Tensor] = None,
):
    _DpGatheredBufferWrapper.set_dp_buffer_len(
        global_dp_buffer_len,
        local_dp_buffer_len,
        dp_max_padding,
        global_num_tokens,
        global_num_tokens_gpu,
    )


def get_global_dp_buffer(group: GroupCoordinator) -> torch.Tensor:
    return _DpGatheredBufferWrapper.get_global_dp_buffer(group=group)


def get_local_dp_buffer(
    group: GroupCoordinator, hidden_size: Optional[int] = None
) -> torch.Tensor:
    """A buffer for this rank's local DP rows, ``hidden_size`` wide (the model's
    hidden size by default)."""
    return _DpGatheredBufferWrapper.get_local_dp_buffer(
        group=group, hidden_size=hidden_size
    )


def get_global_dp_buffer_len() -> int:
    return _DpGatheredBufferWrapper.get_global_dp_buffer_len()


def get_local_dp_buffer_len() -> int:
    return _DpGatheredBufferWrapper.get_local_dp_buffer_len()


def set_local_dp_buffer_len(local_dp_buffer_len: int) -> None:
    _DpGatheredBufferWrapper.set_local_dp_buffer_len(local_dp_buffer_len)


def set_dp_buffer_len_from_batch(forward_batch: ForwardBatch) -> None:
    """Publish the DP gather sizes ``forward_batch`` carries: the buffer
    length, the per-rank token counts as padded for the gather, this rank's
    entry, and the padding mode. Capture batches carry no separately padded
    list, so the raw counts stand in for it."""
    global_num_tokens = forward_batch.global_num_tokens_padded_cpu
    if global_num_tokens is None:
        global_num_tokens = forward_batch.global_num_tokens_cpu
    dp_rank = dp_slot_in(global_num_tokens)
    set_dp_buffer_len(
        forward_batch.global_dp_buffer_len,
        global_num_tokens[dp_rank],
        forward_batch.dp_padding_mode.is_max_len(),
        global_num_tokens,
        forward_batch.global_num_tokens_gpu,
    )


def get_dp_global_num_tokens() -> List[int]:
    return _DpGatheredBufferWrapper.get_dp_global_num_tokens()


def ascend_allgather_row_sizes_for_batch(
    forward_batch,
    *,
    use_cp: bool,
    use_tp_attn_a2a_scatter: Optional[bool],
) -> Optional[List[int]]:
    """Per-TP-rank row counts for the ascend_ops prefill allgather path.

    ``use_tp_attn_a2a_scatter`` describes the MoE input layout when
    ``attn_tp_size > 1``: True means each attention-TP rank holds a contiguous
    slice of the DP shard, False means the full shard is gathered on every
    rank, and None means the layout is unknown. ``None`` is also returned when
    the counts cannot be derived from the batch alone, so the dispatcher must
    exchange row counts on the fly.
    """
    parallel = get_parallel()
    if use_cp:
        if parallel.attn_cp_size == parallel.tp_size:
            metadata = forward_batch.attn_cp_metadata
            return getattr(metadata, "per_rank_actual_token", None)
        return None

    if parallel.attn_cp_size != 1 or parallel.attn_dp_size == 1:
        return None
    dp_rows = forward_batch.global_num_tokens_padded_cpu
    if dp_rows is None or len(dp_rows) != parallel.attn_dp_size:
        return None
    attn_tp_size = parallel.attn_tp_size
    if attn_tp_size == 1:
        return dp_rows
    if use_tp_attn_a2a_scatter is None:
        return None
    if use_tp_attn_a2a_scatter:
        # Match tensor_split(attn_tp_size)[attn_tp_rank]: the first
        # ``rows % attn_tp_size`` ranks take one extra row.
        row_sizes = []
        for rows in dp_rows:
            base, extra = divmod(rows, attn_tp_size)
            row_sizes.extend(base + (rank < extra) for rank in range(attn_tp_size))
        return row_sizes
    # Gathered: every attention-TP rank holds the whole DP shard.
    return [rows for rows in dp_rows for _ in range(attn_tp_size)]


def get_dp_hidden_size() -> int:
    return _DpGatheredBufferWrapper.get_dp_hidden_size()


def get_dp_dtype() -> torch.dtype:
    return _DpGatheredBufferWrapper.get_dp_dtype()


def get_dp_device() -> torch.device:
    return _DpGatheredBufferWrapper.get_dp_device()


def set_is_extend_in_batch(is_extend_in_batch: bool):
    # Sticky within the thread: every ForwardBatch construction writes it,
    # graph runners force False around capture; readers are the EP
    # dispatchers on the same (single) forward thread.

    get_forward().set("is_extend_in_batch", is_extend_in_batch)


def get_is_extend_in_batch() -> bool:
    return get_forward().is_extend_in_batch


def is_dp_max_padding() -> bool:
    return _DpGatheredBufferWrapper.is_dp_max_padding()


def compute_dp_attention_world_info(
    tp_rank, tp_size, attn_dp_size, attn_cp_size: int = 1
):
    """This rank's place in the attention topology, plus the widths it sits in.

    The attention-TP width comes from `derive_attn_tp_size`; what this adds is
    the two ranks, which are per-process and so are not among the widths
    `override_permanently` records.
    """
    attn_tp_size = derive_attn_tp_size(
        tp_size=tp_size, attn_cp_size=attn_cp_size, attn_dp_size=attn_dp_size
    )
    attn_tp_rank, attn_dp_rank = derive_attention_ranks(
        tp_rank=tp_rank, attn_tp_size=attn_tp_size, attn_cp_size=attn_cp_size
    )
    return attn_tp_rank, attn_tp_size, attn_dp_rank, attn_dp_size


def initialize_dp_attention_flags(server_args: ServerArgs):
    """Initialize DP runtime flags without changing the worker's placement."""
    dp = get_flags().dp
    dp.enabled = get_parallel().attn_dp_enabled

    if get_exec().moe.elastic_ep_backend is not None and get_parallel().max_ep_size:
        # Resolved, since this process's publish may not have happened yet.
        if ep_offset_joiner_of(resolving_view(server_args)):
            dp.joiner_skip_all_gather = True


def initialize_dp_attention(server_args: ServerArgs):
    """Initialize DP flags and state placement from the published topology."""
    initialize_dp_attention_flags(server_args)
    parallel = get_parallel()
    _, _, attn_dp_rank, attn_dp_size = compute_dp_attention_world_info(
        parallel.tp_rank,
        parallel.tp_size,
        parallel.attn_dp_size,
        parallel.attn_cp_size,
    )
    parallel.override_permanently(attn_dp_size=attn_dp_size, attn_dp_rank=attn_dp_rank)


def init_dp_gathered_buffer(model_config: ModelConfig):
    """Size the gathered buffer from the model this worker is about to run."""
    get_flags().dp.max_len_with_idle = (
        getattr(model_config.hf_config, "hybrid_override_pattern", None) is not None
    )
    _DpGatheredBufferWrapper.set_metadata(
        hidden_size=model_config.hidden_size,
        dtype=model_config.dtype,
        device=torch.device(get_device().device),
    )
    _init_dp_multimem(model_config)


def is_dp_attention_enabled() -> bool:
    return get_flags().dp.enabled


def get_dp_tp_group() -> GroupCoordinator:
    """The TP ranks that run one DP rank's batch: the attention-TP group with
    attention DP, otherwise the whole TP group.

    Attention-CP peers of a DP rank are members only in the second case.
    """
    parallel = get_parallel()
    return parallel.attn_tp_group if parallel.attn_dp_enabled else parallel.tp_group


def multimodal_encoder_runs_here() -> bool:
    """Whether a multimodal tower built on this worker is also forwarded here.

    A tower is built unconditionally by most models, but an encoder-disaggregated
    language instance forwards it on the encoder instance, a language-model-only
    instance rejects multimodal requests, and a PD decode instance embeds nothing
    (`general_mm_embed_routine` skips decode and target-verify forwards).

    Adaptive dispatch is the exception on the first of those: it keeps the
    requests it does not send to the encoder, and forwards the tower for them.
    """
    from sglang.srt.runtime_context import get_disagg

    disagg = get_disagg()
    offloaded_to_an_encoder_instance = (
        disagg.language_only and not disagg.enable_adaptive_dispatch_to_encoder
    )
    return not (
        offloaded_to_an_encoder_instance
        or disagg.language_model_only
        or disagg.disaggregation_mode == "decode"
    )


def reject_attn_tp_shard_with_tp_reduce(
    layer: str,
    *,
    shard_tp_size: int,
    reduces_over_attn_tp: bool,
    multimodal_encoder: bool = False,
    hint: str = "",
) -> None:
    """Reject a layer that shards over attention TP but all-reduces over the TP group.

    The two groups differ only when attention DP or attention CP makes attention
    TP narrower than TP. There the all-reduce mixes ranks that hold other
    requests or replicated inputs, so the output is wrong; a one-rank shard does
    not reduce at all.
    """
    tp_size = get_parallel().tp_size
    if reduces_over_attn_tp or not 1 < shard_tp_size < tp_size:
        return
    if multimodal_encoder and not multimodal_encoder_runs_here():
        return
    # Name only the widths that are actually narrowing the group here, so the
    # remedy is one the operator can apply.
    parallel = get_parallel()
    narrowed_by = []
    if parallel.attn_dp_size > 1:
        narrowed_by.append(f"--attn-dp-size {parallel.attn_dp_size}")
    if parallel.attn_cp_size > 1:
        narrowed_by.append(f"--attn-cp-size {parallel.attn_cp_size}")
    remedy = " and ".join(f"drop {flag}" for flag in narrowed_by) or (
        "widen the attention TP group"
    )
    raise ValueError(
        f"{layer} shards over the attention TP group ({shard_tp_size} ranks) "
        f"but all-reduces over the full TP group ({tp_size} ranks), so it does "
        f"not support {' with '.join(narrowed_by) or 'this layout'} yet. "
        f"Use --attn-dp-size equal to --tp-size, or {remedy}{hint}."
    )


def is_allocation_symmetric() -> bool:
    return not is_dp_attention_enabled() or is_dp_max_padding()


def dp_capacity_for(dp_size: int) -> int:
    """Graph-facing DP buffer width: the max_ep_size pool ceiling, not the live width.

    Same in every process, joiners included; callable before DP attention is set up."""
    max_ep_size = get_parallel().max_ep_size
    if not max_ep_size or get_exec().moe.elastic_ep_backend is None:
        return dp_size
    return max(dp_size, max_ep_size)


def get_dp_local_info(forward_batch: ForwardBatch) -> Tuple[torch.Tensor, torch.Tensor]:
    # `get_dp_local_info` is only called in global DP gather and scatter. We use global DP rank here.
    if forward_batch.dp_local_start_pos is None:
        dp_rank = dp_slot_in(forward_batch.global_num_tokens_gpu)
        cumtokens = torch.cumsum(forward_batch.global_num_tokens_gpu, dim=0)
        if dp_rank == 0:
            local_start_pos = torch.zeros_like(cumtokens[0])
        else:
            local_start_pos = cumtokens[dp_rank - 1]
        local_num_tokens = forward_batch.global_num_tokens_gpu[dp_rank]

        forward_batch.dp_local_start_pos = local_start_pos
        forward_batch.dp_local_num_tokens = local_num_tokens

    return forward_batch.dp_local_start_pos, forward_batch.dp_local_num_tokens


def get_dp_local_slice_cpu(
    forward_batch: ForwardBatch,
    can_run_graph: bool,
    cuda_graph_batch: Optional[int],
) -> Tuple[int, int]:
    # CPU (start, length) slice for DP-local data in a rank-padded buffer.
    # Returns Python ints (no D2H sync) and handles the cuda-graph-padded layout.
    global_num_tokens = forward_batch.global_num_tokens_cpu
    dp_rank = dp_slot_in(global_num_tokens)
    local_num_tokens = global_num_tokens[dp_rank]
    if can_run_graph:
        local_start_pos = dp_rank * cuda_graph_batch
    else:
        local_start_pos = sum(global_num_tokens[:dp_rank])
    return local_start_pos, local_num_tokens


from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton
from sglang.srt.distributed.utils import all_gather_single


# TODO: write c++ kernel for cpu
def memcpy_cpu(dst, src, dim, offset, sz, offset_src):
    assert dim == 0, "Only dim=0 supported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same trailing shape"

    total_rows_dst, total_rows_src = dst.shape[0], src.shape[0]
    dst_start, src_start = 0, 0

    if offset_src:
        # src[offset:] → dst[0:]
        src_start = offset
        dst_start = 0
    else:
        # src[0:] → dst[offset:]
        src_start = 0
        dst_start = offset

    dst_end = min(dst_start + sz, total_rows_dst)
    src_end = min(src_start + sz, total_rows_src)
    actual_sz = min(dst_end - dst_start, src_end - src_start)

    if actual_sz <= 0:
        return

    dst[dst_start : dst_start + actual_sz].copy_(src[src_start : src_start + actual_sz])


memcpy_func = memcpy_cpu if _is_cpu else memcpy_triton


def memcpy(dst, src, dim, offset, sz, offset_src):
    memcpy_func(dst, src, dim, offset, sz, offset_src)


def _cp_shard_rows(
    forward_batch: ForwardBatch, cp_shard_counts: Sequence[int]
) -> Tuple[int, int]:
    """(start, length) of this rank's CP shard in the gathered buffer: the CP ranks'
    shards lie back to back, in CP rank order, at the start of their DP slot."""
    cp_rank = get_parallel().attn_cp_rank
    dp_start = sum(forward_batch.global_num_tokens_cpu[: dp_gather_slot()])
    return dp_start + sum(cp_shard_counts[:cp_rank]), cp_shard_counts[cp_rank]


def _dp_gather_via_all_reduce(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    is_partial: bool,
    cp_shard_counts: Optional[Sequence[int]] = None,
):
    local_start_pos, local_num_tokens = get_dp_local_info(forward_batch)

    global_tokens.fill_(0)
    assert local_tokens.is_contiguous()
    assert global_tokens.is_contiguous()

    # CP ranks hold the same rows of their DP group, and CP rank 0 writes them,
    # unless they pass the counts of their shards; then each writes its own.
    writes = (is_partial or get_parallel().attn_tp_rank == 0) and (
        cp_shard_counts is not None or get_parallel().attn_cp_rank == 0
    )

    if local_tokens.shape[0] > 0 and writes:
        assert local_tokens.untyped_storage() is not global_tokens.untyped_storage(), (
            "aliasing between global_tokens and local_tokens not allowed"
        )

        if cp_shard_counts is None:
            memcpy(
                global_tokens, local_tokens, 0, local_start_pos, local_num_tokens, False
            )
        else:
            start, length = _cp_shard_rows(forward_batch, cp_shard_counts)
            global_tokens[start : start + length].copy_(local_tokens[:length])

    if world_dp_gather_enabled():
        torch.distributed.all_reduce(
            global_tokens,
            op=torch.distributed.ReduceOp.SUM,
            group=torch.distributed.group.WORLD,
        )
    elif not local_tokens.dtype.is_floating_point:
        # Integer rows (input ids, Engram hash ids) take the in-place NCCL path:
        # the custom all-reduce kernels sum floating-point dtypes only.
        from sglang.srt.distributed.parallel_state import inplace_all_reduce

        inplace_all_reduce(
            global_tokens, group_name=get_parallel().tp_group.unique_name
        )
    else:
        global_tokens[:] = tensor_model_parallel_all_reduce(global_tokens)


class _MultimemBuffer(NamedTuple):
    tensor: torch.Tensor
    base_ptr: int
    mc_ptr: int
    num_unroll: int
    num_blocks_hint: int
    handle: object = None  # Own the rendezvous mapping for every captured graph.
    use_1bar: bool = True
    live_prefix: bool = False

    def overlaps(self, t: torch.Tensor) -> bool:
        ptr = t.data_ptr()
        return (
            ptr < self.base_ptr + self.tensor.nbytes and self.base_ptr < ptr + t.nbytes
        )


def _dp_multimem_ag_enabled() -> bool:
    return os.environ.get("SGLANG_OPT_DSV41_NVLINK_MULTIMEM_AG", "1") != "0"


def _alloc_dp_multimem(
    group: GroupCoordinator,
    shape: tuple[int, int],
    dtype: torch.dtype,
    unroll: int,
    blocks: int,
    use_1bar: bool = True,
    live_prefix: bool = False,
) -> _MultimemBuffer | None:
    from sglang.srt.distributed.device_communicators.symm_workspace import _on_all_ranks

    # Allocation is local. Vote before entering rendezvous so a local OOM or
    # missing allocator cannot strand the other ranks in that collective.
    tensor = None
    try:
        from torch._C._distributed_c10d import _SymmetricMemory

        with torch.inference_mode(False):
            tensor = _SymmetricMemory.empty_strided_p2p(
                shape, [shape[1], 1], dtype, group.device, group.cpu_group.group_name
            )
            if live_prefix:
                # Dense gate/quant kernels can read inactive rows. Initialize
                # the persistent slot before any peer can publish into it.
                tensor.zero_()
                torch.cuda.current_stream(tensor.device).synchronize()
    except (ImportError, RuntimeError, AttributeError, TypeError) as exc:
        tensor = None
        logger.warning("DP multicast allocation unavailable: %s", exc)
    if not _on_all_ranks(group.cpu_group, tensor is not None):
        return None
    mc_ptr = 0
    try:
        handle = _SymmetricMemory.rendezvous(tensor)
        mc_ptr = int(handle.multicast_ptr or 0)
    except (RuntimeError, AttributeError, TypeError) as exc:
        logger.warning("DP multicast mapping unavailable: %s", exc)
    if not _on_all_ranks(
        group.cpu_group,
        mc_ptr != 0 and mc_ptr % 16 == 0 and tensor.data_ptr() % 16 == 0,
    ):
        return None
    return _MultimemBuffer(
        tensor, tensor.data_ptr(), mc_ptr, unroll, blocks, handle, use_1bar, live_prefix
    )


def _init_dp_multimem(model_config: ModelConfig) -> None:
    parallel = get_parallel()
    if not (1 < parallel.tp_size == parallel.attn_dp_size):
        return
    # init_layer_runtime publishes the SM90 flags just *after* this hook.
    from sglang.srt.layers.dsv41_sm90 import resolve_dsv41_sm90_from_env

    disagg = get_disagg()
    selection = resolve_dsv41_sm90_from_env(
        model_config=model_config,
        disaggregation_mode=disagg.disaggregation_mode,
        encoder_only=disagg.encoder_only,
        attn_dp_size=parallel.attn_dp_size,
    )
    if selection.role not in ("decode", "mix") or "decode" not in selection.subsystems:
        return
    group = parallel.tp_group
    ca_comm = group.ca_comm
    from sglang.srt.distributed.device_communicators.symm_workspace import _on_all_ranks

    if not _on_all_ranks(
        group.cpu_group,
        isinstance(ca_comm, CustomAllReduceV2) and ca_comm.has_pull_multicast,
    ):
        return
    from sglang.kernels.ops.communication import nvlink_comm

    graph = get_exec().graph.cuda_graph_config
    # max_running_requests is global, decode graph buckets are per DP rank.
    max_local_bs = max(
        1, (get_schedule().max_running_requests or 0) // group.world_size
    )
    if graph is not None:
        max_local_bs = max(
            max_local_bs, graph.decode.max_bs or 0, max(graph.decode.bs or [0])
        )
    rows = (
        max_local_bs * group.world_size * (get_spec().speculative_num_draft_tokens or 1)
    )
    shape = (rows, model_config.hidden_size)
    dtype = model_config.dtype
    ag_1bar_raw = os.environ.get("SGLANG_OPT_DSV41_NVLINK_AG_1BAR", "1")
    plans = (
        [
            (
                "ag",
                os.environ.get("SGLANG_NVLINK_AG_UNROLL", "2"),
                os.environ.get("SGLANG_NVLINK_AG_BLOCKS", "8"),
            )
        ]
        if _dp_multimem_ag_enabled()
        else []
    )
    # A different grid width or barrier count would leave McBarrier mismatched.
    # Check all flags and raw overrides before branching or parsing on any rank.
    topk_2plane_ag_flag = bool(envs.SGLANG_OPT_DSV41_DP_TOPK_2PLANE_AG.get())
    topk_3plane_ag_flag = (
        os.environ.get("SGLANG_OPT_DSV41_DP_TOPK_3PLANE_AG", "").strip().lower()
        in ("1", "true", "yes", "on")
    )
    topk_3plane_live_prefix_flag = (
        os.environ.get("SGLANG_OPT_DSV41_DP_TOPK_3PLANE_LIVE_PREFIX_AG", "")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    )
    hf_cfg = getattr(model_config, "hf_config", None)
    hf_text = getattr(model_config, "hf_text_config", None)
    num_experts_per_tok = int(
        getattr(hf_text, "num_experts_per_tok", 0)
        or getattr(model_config, "num_experts_per_tok", 0)
        or 8
    )
    dspark_experts_per_tok = int(
        getattr(hf_cfg, "dspark_num_experts_per_tok", 0)
        or getattr(hf_text, "dspark_num_experts_per_tok", 0)
        or 0
    )
    n_shared = int(
        getattr(hf_text, "n_shared_experts", 0)
        or getattr(model_config, "n_shared_experts", 0)
        or 0
    )
    topk_plane_cols = max(num_experts_per_tok + n_shared, dspark_experts_per_tok, 8)
    # Two 16B-aligned contiguous planes per slot (ids + weights); size for up to
    # 8B ids + 4B weights so int32/int64 ids and fp32/bf16 weights always fit.
    topk_slot_bytes = ceil_align(rows * topk_plane_cols * 8, 16) + ceil_align(
        rows * topk_plane_cols * 4, 16
    )
    fused_scatter = bool(envs.SGLANG_OPT_DSV41_DECODE_FUSED_MOE_SCATTER_MHC.get())
    shared_tp1_flag = bool(envs.SGLANG_SHARED_EXPERT_TP1.get())
    shared_local_flag = get_bool_env_var("SGLANG_DP_SHARED_EXPERT_LOCAL")
    # The scatter's per-forward gate reads these through the MoE output's type
    # (HummingDeferredMulSum or a tensor) and the local shared expert; a rank
    # disagreeing would skip the scatter its peers wait on.
    scatter_moe_modes = (
        envs.SGLANG_HUMMING_MOE_GEMM_TYPE.get().lower() == "grouped",
        shared_tp1_flag,
        shared_local_flag,
        "dp_local_router" in selection.lossy,
        "moe" in selection.subsystems,
    )
    pad_rows_enabled = bool(dp_moe_pad_rows_enabled())
    live_prefix_ag = (
        envs.SGLANG_OPT_DSV41_NVLINK_LIVE_PREFIX_AG.get()
        and dtype == torch.bfloat16
        and pad_rows_enabled
        and (not topk_3plane_ag_flag or topk_3plane_live_prefix_flag)
    )
    exec_cfg = get_exec()
    if (
        getattr(exec_cfg, "moe", None) is not None
        and getattr(exec_cfg, "features", None) is not None
    ):
        from sglang.srt.layers.moe.topk import dp_route_observes_pad_rows

        route_observes_pad_rows = bool(dp_route_observes_pad_rows())
    else:
        route_observes_pad_rows = False
    fuse_pad_sentinels_flag = bool(envs.SGLANG_OPT_DSV41_FUSE_PAD_SENTINELS.get())
    fused_hash_topk_flag = bool(envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.get())
    fuse_pad_sentinels_modes = (
        fuse_pad_sentinels_flag,
        pad_rows_enabled,
        fused_hash_topk_flag,
        route_observes_pad_rows,
    )
    # A rank routing the draft MoE locally gathers different planes from its
    # peers; disagreeing here would deadlock in the first mismatched collective.
    # It sits before the trailing plane flags, which callers index from the end.
    draft_dp_local_router_flag = bool(envs.SGLANG_OPT_DSV41_DRAFT_DP_LOCAL_ROUTER.get())
    config = (
        shape,
        dtype,
        plans,
        ca_comm.config.num_pull_blocks,
        ag_1bar_raw,
        fused_scatter,
        scatter_moe_modes,
        draft_dp_local_router_flag,
        live_prefix_ag,
        topk_3plane_live_prefix_flag,
        topk_3plane_ag_flag,
        topk_2plane_ag_flag,
        topk_slot_bytes,
        fuse_pad_sentinels_modes,
    )
    configs = [None] * group.world_size
    torch.distributed.all_gather_object(configs, config, group=group.cpu_group)
    if any(peer != config for peer in configs):
        raise ValueError(
            "DP multicast shape, dtype and launch settings must match across TP ranks"
        )
    get_resources().buffers[("dp_fuse_pad_sentinels_agreed", ca_comm)] = (
        fuse_pad_sentinels_flag and pad_rows_enabled and not route_observes_pad_rows
    )
    if (
        dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or shape[1] * dtype.itemsize % 16
    ):
        return
    ag_use_1bar = ag_1bar_raw != "0"
    for op, unroll, blocks in plans:
        unroll, blocks = int(unroll), int(blocks)
        if unroll not in (1, 2, 4) or not 0 <= blocks <= 0xFFFFFFFF:
            raise ValueError(
                f"Invalid DP multicast {op} unroll={unroll}, blocks={blocks}"
            )
        use_1bar = ag_use_1bar if op == "ag" else False
        live_prefix = op == "ag" and live_prefix_ag
        buf = _alloc_dp_multimem(group, shape, dtype, unroll, blocks, use_1bar, live_prefix)
        if buf is not None:
            # Compile JIT outside capture; workspace finalization happens at
            # base_runner._finalize_symm_workspaces() after all leases register.
            nvlink_comm.prepare_pull(dtype, unroll)
            if live_prefix:
                nvlink_comm.prepare_live_prefix_pull(unroll)
            get_resources().buffers[(f"dp_multimem_{op}", ca_comm)] = buf
            if op == "ag":
                alt = _alloc_dp_multimem(
                    group, shape, dtype, unroll, blocks, use_1bar, live_prefix
                )
                if alt is not None:
                    get_resources().buffers[("dp_multimem_ag_alt", ca_comm)] = alt
                topk_2plane_ready = False
                topk_3plane_ready = False
                if (
                    (topk_2plane_ag_flag or topk_3plane_ag_flag)
                    and use_1bar
                    and alt is not None
                    and topk_slot_bytes > 0
                ):
                    topk_shape = (topk_slot_bytes // 16, 16)
                    topk_buf = _alloc_dp_multimem(
                        group, topk_shape, torch.uint8, unroll, blocks, use_1bar=True
                    )
                    if topk_buf is not None:
                        topk_alt = _alloc_dp_multimem(
                            group,
                            topk_shape,
                            torch.uint8,
                            unroll,
                            blocks,
                            use_1bar=True,
                        )
                        if topk_alt is not None:
                            nvlink_comm.prepare_planes_pull(unroll)
                            get_resources().buffers[("dp_multimem_topk", ca_comm)] = (
                                topk_buf
                            )
                            get_resources().buffers[
                                ("dp_multimem_topk_alt", ca_comm)
                            ] = topk_alt
                            topk_2plane_ready = topk_2plane_ag_flag
                            topk_3plane_ready = topk_3plane_ag_flag
                get_resources().buffers[("dp_topk_2plane_ag_agreed", ca_comm)] = (
                    topk_2plane_ready
                )
                get_resources().buffers[("dp_topk_3plane_ag_agreed", ca_comm)] = (
                    topk_3plane_ready
                )
                get_resources().buffers[
                    ("dp_topk_3plane_live_prefix_ag_agreed", ca_comm)
                ] = bool(
                    topk_3plane_ready
                    and live_prefix_ag
                    and topk_3plane_live_prefix_flag
                )
    if fused_scatter:
        from sglang.srt.layers.communication.dp_moe_scatter_mhc import (
            init_dp_moe_scatter,
        )

        init_dp_moe_scatter(
            group,
            ca_comm,
            max_rows=rows // group.world_size,
            hidden=shape[1],
            dtype=dtype,
        )


def _dp_multimem_buffer(ca_comm, op: str) -> _MultimemBuffer | None:
    if ca_comm is None:
        return None
    buf = get_resources().buffers.get((f"dp_multimem_{op}", ca_comm))
    # Protocol enablement was agreed across all ranks during _init_dp_multimem;
    # do not re-read os.environ on the hot path so ranks cannot diverge later.
    if buf is not None and buf.mc_ptr and ca_comm.has_pull_multicast:
        return buf
    return None


def _next_dp_ag_multimem_buffer(ca_comm) -> _MultimemBuffer | None:
    buf0 = _dp_multimem_buffer(ca_comm, "ag")
    if buf0 is None:
        return None
    buf1 = _dp_multimem_buffer(ca_comm, "ag_alt")
    if buf1 is None:
        return buf0
    buffers = get_resources().buffers
    parity_key = ("dp_multimem_ag_parity", ca_comm)
    parity = int(buffers.get(parity_key, 0))
    buffers[parity_key] = parity ^ 1
    return buf1 if parity else buf0


def _match_dp_ag_multimem_buffer(
    ca_comm, global_tokens: torch.Tensor
) -> tuple[_MultimemBuffer | None, bool]:
    ptr = global_tokens.data_ptr()
    buf0 = _dp_multimem_buffer(ca_comm, "ag")
    buf1 = _dp_multimem_buffer(ca_comm, "ag_alt")
    has_pingpong = buf0 is not None and buf1 is not None
    if buf0 is not None and ptr == buf0.base_ptr:
        return buf0, has_pingpong
    if buf1 is not None and ptr == buf1.base_ptr:
        return buf1, has_pingpong
    return None, False


def _fits_dp_multimem(
    buf: _MultimemBuffer, full: torch.Tensor, shard: torch.Tensor, world_size: int
) -> bool:
    #Strictly rank-uniform predicates only (never local shard pointer alignment).
    return (
        full.ndim == shard.ndim == 2
        and full.is_contiguous()
        and shard.is_contiguous()
        and full.device == shard.device == buf.tensor.device
        and full.dtype == shard.dtype == buf.tensor.dtype
        and full.shape[1] == shard.shape[1] == buf.tensor.shape[1]
        and full.shape[1] * full.element_size() % 16 == 0
        and 0 < shard.shape[0] * world_size == full.shape[0] <= buf.tensor.shape[0]
    )


def _nvlink_dp_comm():
    """The TP group's custom all-reduce v2 when the DeepSeek-V4.1 decode role
    carries the DP MoE gather / combine over its NVLink pull plane (one NVLink
    clique, tp_size == attn_dp_size), else None. Rank-uniform."""
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
    from sglang.srt.layers.moe.utils import is_tbo_enabled

    if not (dsv41_sm90_on("decode") and dsv41_sm90_role() in ("decode", "mix")):
        return None
    # TBO issues these collectives on its own comm stream, concurrently with the
    # compute stream's all-reduces on the same pull-plane semaphores.
    if torch.compiler.is_compiling() or world_dp_gather_enabled() or is_tbo_enabled():
        return None
    parallel = get_parallel()
    if not (1 < parallel.tp_size == parallel.attn_dp_size):
        return None
    ca_comm = parallel.tp_group.ca_comm
    if not isinstance(ca_comm, CustomAllReduceV2) or ca_comm.disabled:
        return None
    return ca_comm


def use_nvlink_dp_reduce_scatter() -> bool:
    """Whether ``dp_reduce_scatter_tensor`` reduce-scatters a combine input shaped
    like this forward's global DP buffer over NVLink. Rank-uniform (shape, dtype
    and capture state only), so callers may skip the MoE all-reduce on it."""
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return False
    return ca_comm.can_reduce_scatter_input(
        numel=get_global_dp_buffer_len() * get_dp_hidden_size(), dtype=get_dp_dtype()
    )


def _try_nvlink_dp_all_gather(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    *,
    release_guarded: bool = False,
    moe_live_rows: torch.Tensor | None = None,
) -> bool:
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return False
    buf, has_pingpong = _match_dp_ag_multimem_buffer(ca_comm, global_tokens)
    if buf is not None and _fits_dp_multimem(
        buf, global_tokens, local_tokens, ca_comm.world_size
    ):
        from sglang.kernels.ops.communication import nvlink_comm

        # Peers never dereference local_tokens. Only the persistent destination
        # needs a multicast alias, including during capture and replay.
        buf0 = _dp_multimem_buffer(ca_comm, "ag")
        buf1 = _dp_multimem_buffer(ca_comm, "ag_alt")
        if (
            local_tokens.data_ptr() % 16 != 0
            or (buf0 is not None and buf0.overlaps(local_tokens))
            or (buf1 is not None and buf1.overlaps(local_tokens))
        ):
            # Clone to 16B-aligned storage or preserve slice before peers overwrite.
            local_tokens = local_tokens.clone()
        use_1bar = release_guarded and has_pingpong and buf.use_1bar
        if (
            buf.live_prefix
            and moe_live_rows is not None
            and moe_live_rows.shape == (ca_comm.world_size,)
            and moe_live_rows.is_contiguous()
            and moe_live_rows.dtype == torch.int32
            and moe_live_rows.device == local_tokens.device
        ):
            nvlink_comm.all_gather_live_prefix(
                ca_comm.obj,
                local_tokens,
                global_tokens,
                moe_live_rows,
                out_mc_ptr=buf.mc_ptr,
                num_unroll=buf.num_unroll,
                num_blocks_hint=buf.num_blocks_hint,
                skip_entry_barrier=use_1bar,
            )
            return True
        fn = (
            nvlink_comm.all_gather_pull_1bar
            if use_1bar
            else nvlink_comm.all_gather_pull
        )
        fn(
            ca_comm.obj,
            local_tokens,
            global_tokens,
            out_mc_ptr=buf.mc_ptr,
            num_unroll=buf.num_unroll,
            num_blocks_hint=buf.num_blocks_hint,
        )
        return True
    if not ca_comm.can_all_gather(local_tokens, global_tokens):
        return False
    ca_comm.all_gather(local_tokens, global_tokens)
    return True


_RAW_BYTE_PULL_DTYPES = (
    torch.int64,
    torch.int32,
    torch.int16,
    torch.uint8,
    torch.int8,
)
_NVLINK_RAW_PAD_BUFS: dict[tuple[int, int], torch.Tensor] = {}


def _nvlink_raw_pad_buffer(
    ca_comm: CustomAllReduceV2, device: torch.device, pad_shard_bytes: int
) -> torch.Tensor:
    """Persistent 16B-aligned staging buffer for odd-M raw-byte NVLink pull.
    Keeps a stable data_ptr across CUDA Graph capture/replay instead of
    registering ephemeral graph-pool allocations in ``ca_comm._peer_ptr_table``."""
    key = (id(ca_comm), pad_shard_bytes)
    buf = _NVLINK_RAW_PAD_BUFS.get(key)
    if buf is None or buf.device != device or buf.numel() < pad_shard_bytes:
        buf = torch.empty((pad_shard_bytes,), dtype=torch.uint8, device=device)
        _NVLINK_RAW_PAD_BUFS[key] = buf
    return buf


def _try_nvlink_dp_all_gather_raw_bytes(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
) -> bool:
    """Route contiguous integer/byte DP all-gather (e.g. int64 ``input_ids_global``)
    over the NVLink pull plane as raw 16-byte bf16 vectors instead of falling back
    to NCCL Ring. Pads non-16B-multiple shards (e.g. odd ``M_local``) rank-uniformly
    to a 16B boundary before gathering and copies each rank's exact prefix back.
    Bitwise exact for arbitrary bit patterns; rank-uniform decision; graph-safe.
    """
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return False
    if (
        local_tokens.dtype not in _RAW_BYTE_PULL_DTYPES
        or local_tokens.dtype != global_tokens.dtype
        or not _cp_pull_devices_match(ca_comm, global_tokens, local_tokens)
        or not (local_tokens.is_contiguous() and global_tokens.is_contiguous())
    ):
        return False
    world = ca_comm.world_size
    shard_elems = local_tokens.numel()
    if shard_elems <= 0 or shard_elems * world != global_tokens.numel():
        return False
    elem_bytes = local_tokens.element_size()
    shard_bytes = shard_elems * elem_bytes

    if shard_bytes % 16 == 0:
        # Decide on meta shapes so rank-local pointer alignment never diverges ranks.
        if not ca_comm.can_all_gather(
            _bf16_meta(local_tokens), _bf16_meta(global_tokens)
        ):
            return False
        with _cp_pull_order(ca_comm, local_tokens.is_cuda):
            stage_in = local_tokens.data_ptr() % 16 != 0 or _overlaps(
                local_tokens, global_tokens
            )
            if stage_in:
                src = _nvlink_raw_pad_buffer(
                    ca_comm, local_tokens.device, shard_bytes
                ).view(local_tokens.dtype)[:shard_elems]
                src.copy_(local_tokens.reshape(-1))
            else:
                src = local_tokens
            stage_out = global_tokens.data_ptr() % 16 != 0
            dst = torch.empty_like(global_tokens) if stage_out else global_tokens
            ca_comm.all_gather(
                src.reshape(-1).view(torch.bfloat16),
                dst.reshape(-1).view(torch.bfloat16),
            )
            if stage_out:
                global_tokens.copy_(dst)
        return True

    pad_shard_bytes = ceil_align(shard_bytes, 16)
    pad_bf16_elems = pad_shard_bytes // 2
    if not ca_comm.can_all_gather(
        torch.empty(pad_bf16_elems, dtype=torch.bfloat16, device="meta"),
        torch.empty(pad_bf16_elems * world, dtype=torch.bfloat16, device="meta"),
    ):
        return False
    pad_elems = pad_shard_bytes // elem_bytes
    with _cp_pull_order(ca_comm, local_tokens.is_cuda):
        local_pad = _nvlink_raw_pad_buffer(
            ca_comm, local_tokens.device, pad_shard_bytes
        ).view(local_tokens.dtype)[:pad_elems]
        local_pad[:shard_elems].copy_(local_tokens.reshape(-1))
        global_pad = torch.empty(
            (world, pad_elems), dtype=global_tokens.dtype, device=global_tokens.device
        )
        ca_comm.all_gather(
            local_pad.view(torch.bfloat16),
            global_pad.reshape(-1).view(torch.bfloat16),
        )
        global_tokens.reshape(world, shard_elems).copy_(global_pad[:, :shard_elems])
    return True


def dp_all_gather_rows(
    global_rows: torch.Tensor,
    local_rows: torch.Tensor,
    *,
    release_guarded: bool = False,
) -> None:
    """All-gather ``local_rows`` over the TP group, rank-major."""
    # The NVLink pull path inspects storage addresses. Dynamo traces the group
    # collective directly, before either input or output alignment is inspected.
    if torch.compiler.is_compiling():
        get_parallel().tp_group.all_gather_into_tensor(global_rows, local_rows)
        return

    # PullCollectiveKernel::all_gather copies raw 16B vectors without arithmetic;
    # viewing int32 packed top-k rows as bf16 uses NVLink pull instead of NCCL.
    # Predicate is strictly rank-uniform; unaligned views are staged rank-locally.
    if (
        local_rows.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        and local_rows.dtype == global_rows.dtype
        and local_rows.element_size() % 2 == 0
        and local_rows.is_contiguous()
        and global_rows.is_contiguous()
    ):
        local_bf16 = (
            local_rows.clone() if local_rows.data_ptr() % 16 != 0 else local_rows
        ).reshape(-1).view(torch.bfloat16)
        unaligned_out = global_rows.data_ptr() % 16 != 0
        global_buf = torch.empty_like(global_rows) if unaligned_out else global_rows
        if _try_nvlink_dp_all_gather(
            global_buf.reshape(-1).view(torch.bfloat16),
            local_bf16,
            release_guarded=release_guarded,
        ):
            if unaligned_out:
                global_rows.copy_(global_buf)
            return
    if not _try_nvlink_dp_all_gather(
        global_rows, local_rows, release_guarded=release_guarded
    ) and not (
        envs.SGLANG_OPT_DSV41_FAST_INPUT_IDS_AG.get()
        and _try_nvlink_dp_all_gather_raw_bytes(global_rows, local_rows)
    ):
        get_parallel().tp_group.all_gather_into_tensor(global_rows, local_rows)


class Topk2PlaneLayout(NamedTuple):
    """Byte layout of the two contiguous top-k planes inside a multicast slot."""

    ids_offset: int
    ids_nbytes: int
    weights_offset: int
    weights_nbytes: int
    nbytes: int


def topk_2plane_layout(
    *,
    gathered_rows: int,
    cols: int,
    ids_elem_bytes: int,
    weights_elem_bytes: int,
) -> Topk2PlaneLayout:
    """Plane offsets for ``gathered_rows`` rows of ``cols`` ids and weights, each
    plane contiguous and 16B aligned inside the symmetric multicast slot."""
    ids_nbytes = gathered_rows * cols * ids_elem_bytes
    weights_offset = ceil_align(ids_nbytes, 16)
    weights_nbytes = gathered_rows * cols * weights_elem_bytes
    return Topk2PlaneLayout(
        ids_offset=0,
        ids_nbytes=ids_nbytes,
        weights_offset=weights_offset,
        weights_nbytes=weights_nbytes,
        nbytes=weights_offset + weights_nbytes,
    )


def dp_fuse_pad_sentinels_agreed() -> bool:
    """Whether TP ranks agreed at ``_init_dp_multimem`` that local fused pad
    sentinels are active on all ranks.

    Fails closed when ``dp_multimem_ag`` was initialized without consensus or
    consensus recorded False. Returns True when ``_init_dp_multimem`` was not
    active for this rank/comm (e.g. non-multimem path or isolated unit tests).
    """
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return True
    agreed = get_resources().buffers.get(("dp_fuse_pad_sentinels_agreed", ca_comm))
    if agreed is None:
        return _dp_multimem_buffer(ca_comm, "ag") is None
    return bool(agreed)


def _match_dp_topk_multimem_buffer(
    ca_comm, ag_global_tokens: torch.Tensor | None
) -> tuple[_MultimemBuffer, _MultimemBuffer, _MultimemBuffer] | None:
    """Deterministically couple the top-k multicast slot to this layer's hidden
    AG slot (``ag`` -> ``topk``, ``ag_alt`` -> ``topk_alt``), eliminating any
    mutable parity counter that could desync on capture retries.

    Returns ``(selected_buf, topk0, topk1)`` or ``None``.
    """
    if ag_global_tokens is None:
        return None
    ag_buf, has_pingpong = _match_dp_ag_multimem_buffer(ca_comm, ag_global_tokens)
    if ag_buf is None or not has_pingpong:
        return None
    ag0 = _dp_multimem_buffer(ca_comm, "ag")
    ag1 = _dp_multimem_buffer(ca_comm, "ag_alt")
    topk0 = _dp_multimem_buffer(ca_comm, "topk")
    topk1 = _dp_multimem_buffer(ca_comm, "topk_alt")
    if ag0 is None or ag1 is None or topk0 is None or topk1 is None:
        return None
    if ag_buf is ag0:
        return topk0, topk0, topk1
    if ag_buf is ag1:
        return topk1, topk0, topk1
    return None


def _stage_plane_input(
    t: torch.Tensor, *bufs: _MultimemBuffer
) -> torch.Tensor:
    """Return a contiguous 16B-aligned input disjoint from all destination slots."""
    if (
        t.is_contiguous()
        and t.data_ptr() % 16 == 0
        and not any(buf.overlaps(t) for buf in bufs)
    ):
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _stage_topk_plane_input(
    t: torch.Tensor, buf0: _MultimemBuffer, buf1: _MultimemBuffer
) -> torch.Tensor:
    """Return a contiguous 16B-aligned input disjoint from both ping-pong slots."""
    return _stage_plane_input(t, buf0, buf1)


_DP_3PLANE_LIVE_ROWS: ContextVar[Optional[torch.Tensor]] = ContextVar(
    "dp_3plane_live_rows", default=None
)
_DP_3PLANE_LIVE_ROWS_UNSET = object()


@contextmanager
def scoped_dp_3plane_live_rows(live_rows: Optional[torch.Tensor]):
    """Bind per-rank live row counts for a nested 3-plane NVLink gather call."""
    token = _DP_3PLANE_LIVE_ROWS.set(live_rows)
    try:
        yield
    finally:
        _DP_3PLANE_LIVE_ROWS.reset(token)


def dp_topk_3plane_ag_agreed() -> bool:
    """Whether TP ranks agreed at ``_init_dp_multimem`` to fuse hidden states
    and (topk_ids, topk_weights) into a single 3-plane 1-barrier NVLink pull."""
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return False
    return get_resources().buffers.get(("dp_topk_3plane_ag_agreed", ca_comm)) is True


def dp_topk_3plane_live_prefix_ag_agreed() -> bool:
    """Whether TP ranks agreed at ``_init_dp_multimem`` to truncate plane 0
    (hidden states) by ``moe_live_rows`` inside the 3-plane 1-barrier pull."""
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return False
    return (
        get_resources().buffers.get(
            ("dp_topk_3plane_live_prefix_ag_agreed", ca_comm)
        )
        is True
    )


def try_dp_all_gather_hidden_topk_3plane(
    global_hidden: torch.Tensor,
    local_hidden: torch.Tensor,
    local_ids: torch.Tensor,
    local_weights: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    release_guarded: bool = False,
    before_launch: Callable[[], None] | None = None,
    moe_live_rows: torch.Tensor | None | object = _DP_3PLANE_LIVE_ROWS_UNSET,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """All-gather hidden states + (topk_ids, topk_weights) as 3 contiguous
    planes in a single 1-barrier NVLink multicast pull launch, or return None
    to fall back to the two-step gather path.

    Gated strictly on the init-time TP consensus flag (no hot-path env reads)
    and coupled deterministically to ``global_hidden``'s ping-pong AG slot
    (``ag`` -> ``topk``, ``ag_alt`` -> ``topk_alt``). Every condition that
    returns ``None`` is rank-uniform; rank-local input alignment, contiguity,
    or slot overlap is resolved locally via cloning.
    """
    if not release_guarded or torch.compiler.is_compiling():
        return None
    if (
        forward_batch.dp_padding_mode is None
        or not forward_batch.dp_padding_mode.is_max_len()
    ):
        return None
    parallel = get_parallel()
    if parallel.attn_cp_size != 1 or parallel.attn_tp_size != 1:
        return None
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return None
    if get_resources().buffers.get(("dp_topk_3plane_ag_agreed", ca_comm)) is not True:
        return None
    ag0 = _dp_multimem_buffer(ca_comm, "ag")
    ag1 = _dp_multimem_buffer(ca_comm, "ag_alt")
    topk0 = _dp_multimem_buffer(ca_comm, "topk")
    topk1 = _dp_multimem_buffer(ca_comm, "topk_alt")
    if ag0 is None or ag1 is None or topk0 is None or topk1 is None:
        return None
    if not (ag0.use_1bar and ag1.use_1bar and topk0.use_1bar and topk1.use_1bar):
        return None
    if (
        global_hidden.ndim != 2
        or local_hidden.ndim != 2
        or not global_hidden.is_contiguous()
        or global_hidden.device != local_hidden.device
        or global_hidden.device != ag0.tensor.device
        or global_hidden.device != ag1.tensor.device
        or global_hidden.dtype != local_hidden.dtype
        or global_hidden.dtype != ag0.tensor.dtype
        or global_hidden.dtype != ag1.tensor.dtype
        or global_hidden.shape[1] != local_hidden.shape[1]
        or global_hidden.shape[1] != ag0.tensor.shape[1]
        or global_hidden.shape[1] != ag1.tensor.shape[1]
    ):
        return None
    local_rows, hidden = local_hidden.shape
    gathered_rows = global_hidden.shape[0]
    world = ca_comm.world_size
    if (
        local_rows <= 0
        or hidden <= 0
        or local_rows * world != gathered_rows
        or hidden * global_hidden.element_size() % 16 != 0
    ):
        return None
    ptr = global_hidden.data_ptr()
    hidden_nbytes = global_hidden.nbytes
    if (
        ag0.base_ptr <= ptr
        and ptr + hidden_nbytes <= ag0.base_ptr + ag0.tensor.nbytes
    ):
        ag_buf, topk_buf = ag0, topk0
    elif (
        ag1.base_ptr <= ptr
        and ptr + hidden_nbytes <= ag1.base_ptr + ag1.tensor.nbytes
    ):
        ag_buf, topk_buf = ag1, topk1
    else:
        return None
    ag_offset = ptr - ag_buf.base_ptr
    if (
        ag_offset % 16 != 0
        or ag_offset + hidden_nbytes > ag0.tensor.nbytes
        or ag_offset + hidden_nbytes > ag1.tensor.nbytes
    ):
        return None
    if (
        local_ids.ndim != 2
        or local_weights.ndim != 2
        or local_ids.shape != local_weights.shape
        or local_ids.shape[0] != local_rows
        or local_ids.device != local_weights.device
        or local_ids.device != global_hidden.device
        or local_ids.device != topk0.tensor.device
        or local_ids.device != topk1.tensor.device
    ):
        return None
    topk = local_ids.shape[1]
    if topk <= 0:
        return None
    if local_ids.dtype not in (
        torch.int32,
        torch.int64,
    ) or local_weights.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return None
    ids_slice_bytes = local_rows * topk * local_ids.element_size()
    weights_slice_bytes = local_rows * topk * local_weights.element_size()
    if ids_slice_bytes % 4 != 0 or weights_slice_bytes % 4 != 0:
        return None
    layout = topk_2plane_layout(
        gathered_rows=gathered_rows,
        cols=topk,
        ids_elem_bytes=local_ids.element_size(),
        weights_elem_bytes=local_weights.element_size(),
    )
    if layout.nbytes > topk0.tensor.nbytes or layout.nbytes > topk1.tensor.nbytes:
        return None

    from sglang.kernels.ops.communication import nvlink_comm

    # Synchronize producer stream (e.g. alt_stream local router) before staging
    # or launching the pull so any clone or kernel read observes completed routes.
    if before_launch is not None:
        before_launch()
    _note_dp_gather_in_prefill_graph()
    hidden_in = _stage_plane_input(local_hidden, ag0, ag1, topk0, topk1)
    ids_in = _stage_plane_input(local_ids, ag0, ag1, topk0, topk1)
    weights_in = _stage_plane_input(local_weights, ag0, ag1, topk0, topk1)
    storage = topk_buf.tensor.view(-1).view(torch.uint8)
    out_ids = (
        storage[layout.ids_offset : layout.ids_offset + layout.ids_nbytes]
        .view(local_ids.dtype)
        .view(gathered_rows, topk)
    )
    out_weights = (
        storage[layout.weights_offset : layout.weights_offset + layout.weights_nbytes]
        .view(local_weights.dtype)
        .view(gathered_rows, topk)
    )
    live_rows = (
        _DP_3PLANE_LIVE_ROWS.get()
        if moe_live_rows is _DP_3PLANE_LIVE_ROWS_UNSET
        else moe_live_rows
    )
    use_plane0_live_prefix = (
        get_resources().buffers.get(
            ("dp_topk_3plane_live_prefix_ag_agreed", ca_comm)
        )
        is True
        and ag_buf.live_prefix
        and live_rows is not None
        and live_rows.shape == (world,)
        and live_rows.is_contiguous()
        and live_rows.dtype == torch.int32
        and live_rows.device == global_hidden.device
        and (global_hidden.shape[1] * global_hidden.element_size()) % 16 == 0
    )
    pull_kwargs: dict[str, object] = {
        "num_unroll": ag_buf.num_unroll,
        "num_blocks_hint": ag_buf.num_blocks_hint,
    }
    if use_plane0_live_prefix:
        pull_kwargs["plane0_live_rows"] = live_rows
    nvlink_comm.all_gather_planes_pull_1bar(
        ca_comm.obj,
        [hidden_in, ids_in, weights_in],
        [global_hidden, out_ids, out_weights],
        [
            ag_buf.mc_ptr + ag_offset,
            topk_buf.mc_ptr + layout.ids_offset,
            topk_buf.mc_ptr + layout.weights_offset,
        ],
        **pull_kwargs,
    )
    return out_ids, out_weights


def try_dp_all_gather_topk_2plane(
    local_ids: torch.Tensor,
    local_weights: torch.Tensor,
    *,
    gathered_rows: int,
    release_guarded: bool = False,
    ag_global_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """All-gather (topk_ids, topk_weights) as two contiguous planes in one
    1-barrier NVLink multicast pull launch, or None to use the packed fallback.

    Gated strictly on the init-time TP consensus flag (no hot-path env reads)
    and coupled deterministically to ``ag_global_tokens``'s ping-pong AG slot.
    Rank-local input alignment, contiguity, or slot overlap is resolved locally
    via cloning.
    """
    if not release_guarded or torch.compiler.is_compiling():
        return None
    parallel = get_parallel()
    if parallel.attn_cp_size != 1 or parallel.attn_tp_size != 1:
        return None
    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return None
    if get_resources().buffers.get(("dp_topk_2plane_ag_agreed", ca_comm)) is not True:
        return None
    matched = _match_dp_topk_multimem_buffer(ca_comm, ag_global_tokens)
    if matched is None:
        return None
    buf, buf0, buf1 = matched
    if not (buf0.use_1bar and buf1.use_1bar):
        return None
    if (
        local_ids.ndim != 2
        or local_weights.ndim != 2
        or local_ids.shape != local_weights.shape
        or local_ids.device != local_weights.device
        or local_ids.device != buf0.tensor.device
        or local_ids.device != buf1.tensor.device
    ):
        return None
    local_rows, topk = local_ids.shape
    world = ca_comm.world_size
    if local_rows <= 0 or topk <= 0 or local_rows * world != gathered_rows:
        return None
    if local_ids.dtype not in (
        torch.int32,
        torch.int64,
    ) or local_weights.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return None
    ids_slice_bytes = local_rows * topk * local_ids.element_size()
    weights_slice_bytes = local_rows * topk * local_weights.element_size()
    if ids_slice_bytes % 4 != 0 or weights_slice_bytes % 4 != 0:
        return None
    layout = topk_2plane_layout(
        gathered_rows=gathered_rows,
        cols=topk,
        ids_elem_bytes=local_ids.element_size(),
        weights_elem_bytes=local_weights.element_size(),
    )
    if layout.nbytes > buf0.tensor.nbytes or layout.nbytes > buf1.tensor.nbytes:
        return None

    from sglang.kernels.ops.communication import nvlink_comm

    _note_dp_gather_in_prefill_graph()
    ids_in = _stage_topk_plane_input(local_ids, buf0, buf1)
    weights_in = _stage_topk_plane_input(local_weights, buf0, buf1)
    storage = buf.tensor.view(-1).view(torch.uint8)
    out_ids = (
        storage[layout.ids_offset : layout.ids_offset + layout.ids_nbytes]
        .view(local_ids.dtype)
        .view(gathered_rows, topk)
    )
    out_weights = (
        storage[layout.weights_offset : layout.weights_offset + layout.weights_nbytes]
        .view(local_weights.dtype)
        .view(gathered_rows, topk)
    )
    nvlink_comm.all_gather_planes_pull_1bar(
        ca_comm.obj,
        [ids_in, weights_in],
        [out_ids, out_weights],
        [buf.mc_ptr + layout.ids_offset, buf.mc_ptr + layout.weights_offset],
        num_unroll=buf.num_unroll,
        num_blocks_hint=buf.num_blocks_hint,
    )
    return out_ids, out_weights


def _dp_gather_via_all_gather(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    is_partial: bool,
    *,
    release_guarded: bool = False,
    moe_live_rows: torch.Tensor | None = None,
):
    use_world = world_dp_gather_enabled()

    if get_parallel().attn_tp_size == 1:
        if use_world:
            all_gather_single(
                global_tokens,
                local_tokens,
                group=torch.distributed.group.WORLD,
            )
        elif not _try_nvlink_dp_all_gather(
            global_tokens,
            local_tokens,
            release_guarded=release_guarded,
            moe_live_rows=moe_live_rows,
        ) and not (
            envs.SGLANG_OPT_DSV41_FAST_INPUT_IDS_AG.get()
            and _try_nvlink_dp_all_gather_raw_bytes(global_tokens, local_tokens)
        ):
            get_parallel().tp_group.all_gather_into_tensor(global_tokens, local_tokens)
        return

    if not is_partial:
        if get_parallel().attn_tp_rank != 0:
            local_tokens.fill_(0)
    scattered_local_tokens = local_tokens.tensor_split(get_parallel().attn_tp_size)[
        get_parallel().attn_tp_rank
    ]
    attn_tp_reduce_scatter_tensor(scattered_local_tokens, local_tokens)
    if use_world:
        all_gather_single(
            global_tokens,
            scattered_local_tokens,
            group=torch.distributed.group.WORLD,
        )
    else:
        get_parallel().tp_group.all_gather_into_tensor(
            global_tokens, scattered_local_tokens
        )


# Variable-length DP-MoE gather (reference https://github.com/ROCm/ATOM/pull/930): instead of padding every
# rank to max_len (all_gather) or all-reducing a sum_len zero-buffer (all_reduce),
# gather exactly sum(per-rank tokens) via all_gatherv. Env-gated; only the simple
# tp_size==attn_dp_size (attn_tp_size==1) case is supported for now (e.g. tp8, attn_dp8).
_USE_DP_GATHERV = get_bool_env_var("SGLANG_DP_USE_GATHERV")

_DP_GATHER_FP8_GROUP = 128
# Grow-only gathered fp8 payload / scales buffers, keyed by device.
_dp_gather_fp8_bufs: dict = {}


@functools.lru_cache(maxsize=1)
def _use_dp_gather_fp8() -> bool:
    return envs.SGLANG_ENABLE_DP_GATHER_FP8.get()


def _get_dp_gather_fp8_bufs(rows: int, hidden: int, device: torch.device):
    key = str(device)
    bufs = _dp_gather_fp8_bufs.get(key)
    if bufs is None or bufs[0].shape[0] < rows:
        bufs = (
            torch.empty((rows, hidden), dtype=torch.uint8, device=device),
            torch.empty(
                (rows, hidden // _DP_GATHER_FP8_GROUP),
                dtype=torch.float32,
                device=device,
            ),
        )
        _dp_gather_fp8_bufs[key] = bufs
    return bufs[0][:rows], bufs[1][:rows]


@triton.jit
def _dequant_per_token_group_fp8_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    HIDDEN: tl.constexpr,
    NGROUPS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # HIDDEN may not be a multiple of BLOCK (e.g. DeepSeek 7168 vs BLOCK
    # 2048): the tail iteration must be masked or it reads/writes up to
    # BLOCK-1 elements past the row (cross-row corruption + OOB on the last
    # row).  HIDDEN is constexpr, so the mask folds away when it divides.
    for start in tl.static_range(0, HIDDEN, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HIDDEN
        qv = tl.load(q_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + row * NGROUPS + offs // GROUP, mask=mask, other=0.0)
        tl.store(out_ptr + row * HIDDEN + offs, (qv * sv).to(tl.bfloat16), mask=mask)


@triton.jit
def _mask_dp_pad_topk_ids_kernel(
    topk_ids_ptr,
    counts_ptr,
    max_len,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rank = row // max_len
    pos = row % max_len
    valid = pos < tl.load(counts_ptr + rank)
    if valid == 0:
        offs = tl.arange(0, BLOCK)
        tl.store(topk_ids_ptr + row * TOPK + offs, -1, mask=offs < TOPK)


@triton.jit
def _mask_zero_rows_topk_ids_kernel(
    hidden_ptr,
    topk_ids_ptr,
    stride_h,
    fill_id,
    PREFIX: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x = tl.load(hidden_ptr + row * stride_h + tl.arange(0, PREFIX)).to(tl.float32)
    if tl.max(tl.abs(x), axis=0) == 0.0:
        offs = tl.arange(0, BLOCK)
        tl.store(topk_ids_ptr + row * TOPK + offs, fill_id, mask=offs < TOPK)


def mask_zero_hidden_moe_topk_ids(
    hidden_states: torch.Tensor, topk_ids: torch.Tensor, fill_id: int
) -> None:
    """Route rows whose hidden prefix is all zero to ``fill_id`` in place.

    The HIP MAX_LEN DP gather zero-fills every rank's pad rows before the gather
    (``dp_gather_replicate_zero_pad`` / ``_mask_dp_pad_rows``), while the decode
    graph's per-rank counts are the bucket size, so a zero row is the only pad mark
    that survives replay; a normalized real row is never zero.
    """
    rows, topk = topk_ids.shape
    prefix = 512
    if (
        rows == 0
        or hidden_states.shape[0] != rows
        or hidden_states.shape[-1] < prefix
        or hidden_states.stride(-1) != 1
        or not topk_ids.is_contiguous()
    ):
        return
    _mask_zero_rows_topk_ids_kernel[(rows,)](
        hidden_states,
        topk_ids,
        hidden_states.stride(0),
        fill_id,
        PREFIX=prefix,
        TOPK=topk,
        BLOCK=triton.next_power_of_2(topk),
        num_warps=2,
    )


def dp_moe_pad_rows_enabled() -> bool:
    # This switch also controls replay refresh of dp_moe_live_rows.
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on

    return (
        dsv41_sm90_on("moe")
        and os.environ.get("SGLANG_OPT_DSV41_DP_MOE_MASK_PAD_ROWS", "1") != "0"
    )
def mask_dp_pad_moe_topk_ids(topk_ids: torch.Tensor) -> None:
    """Set MAX_LEN pad rows' (post-translation, local) topk_ids to -1 in place.

    Under dp-attention MAX_LEN padding the gathered MoE buffer is
    [num_dp_ranks * max_len, hidden] with rank r's real rows at
    [r*max_len, r*max_len + global_num_tokens[r]); the pad rows carry stale
    hidden values, run the router, and get dispatched into experts whose
    outputs are then discarded by the post-reorder scatter — pure wasted
    compute, and a masked-grouped-GEMM workspace blow-up when they collide
    on the same top-k.  -1 is the drop sentinel both the triton fused_moe
    (filter_expert) and the DeepGEMM EP preprocess honor.  Capture-safe:
    per-batch state is read only from the replay-updated
    global_num_tokens_gpu tensor.
    """
    counts = _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu()
    if counts is None:
        return
    max_len = _DpGatheredBufferWrapper.get_local_dp_buffer_len()
    rows, topk = topk_ids.shape
    if max_len <= 0 or rows != counts.shape[0] * max_len:
        # Layout mismatch (e.g. non-DP or logits-path caller): do nothing.
        return
    _mask_dp_pad_topk_ids_kernel[(rows,)](
        topk_ids,
        counts,
        max_len,
        TOPK=topk,
        BLOCK=triton.next_power_of_2(topk),
    )


def _dp_gather_via_all_gatherv_fp8(
    global_tokens: torch.Tensor,
    local_real: torch.Tensor,
    sizes: List[int],
):
    """fp8 wire format for the variable-length DP gather: quantize the local
    rows per-token-group (the SAME group-128 quantization the MoE expert GEMMs
    apply to their input downstream), gather payload (as uint8 — NCCL has no
    fp8 dtype; the gatherv leg is broadcast-only so a byte view is safe) and
    scales in two output-buffered gatherv calls, then dequantize into the
    bf16 global buffer.  Zero pad rows quantize to (q=0, s=eps) and so
    dequantize back to exact zeros — the MoE-tail invariant is preserved.
    The combine leg (reduce_scatterv) stays bf16: NCCL SUM cannot run on fp8."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        _per_token_group_quant_8bit_raw,
        sglang_per_token_group_quant_fp8,
    )

    rows = global_tokens.shape[0]
    hidden = global_tokens.shape[-1]
    # sglang_per_token_group_quant_fp8 ends in a CUDA-only JIT kernel; the triton
    # one keeps the same row-major fp32 group-128 scales the dequant below reads.
    quant = (
        _per_token_group_quant_8bit_raw if _is_hip else sglang_per_token_group_quant_fp8
    )
    q, s = quant(local_real.contiguous(), _DP_GATHER_FP8_GROUP)
    gq, gs = _get_dp_gather_fp8_bufs(rows, hidden, global_tokens.device)
    tp_group = get_parallel().tp_group
    tp_group.all_gatherv(q.view(torch.uint8), sizes=sizes, output=gq)
    tp_group.all_gatherv(s, sizes=sizes, output=gs)
    _dequant_per_token_group_fp8_kernel[(rows,)](
        gq.view(torch.float8_e4m3fn),
        gs,
        global_tokens,
        HIDDEN=hidden,
        NGROUPS=hidden // _DP_GATHER_FP8_GROUP,
        GROUP=_DP_GATHER_FP8_GROUP,
        BLOCK=2048,
    )


def is_dp_gatherv_active() -> bool:
    """Variable-length DP-MoE gather/scatter (all_gatherv + reduce_scatterv) is
    enabled and applicable to the CURRENT forward. Requires:
      - env SGLANG_DP_USE_GATHERV (default off),
      - supported layout (attn_tp_size==1, tp_size==attn_dp_size),
      - SUM_LEN padding mode. The gatherv pair (all_gatherv + reduce_scatterv) is
        only valid under SUM_LEN; under MAX_LEN the buffer is equal-padded and the
        gather/combine use all_gather / (aiter) reduce_scatter instead. Reading the
        per-forward padding via _DpGatheredBufferWrapper.is_dp_max_padding() (set by
        set_dp_buffer_len) keeps callers that lack a ForwardBatch (e.g.
        dp_reduce_scatter_tensor) consistent."""
    return (
        _USE_DP_GATHERV
        and not world_dp_gather_enabled()
        and get_parallel().attn_tp_size == 1
        and get_parallel().tp_size == get_parallel().attn_dp_size
        and not _DpGatheredBufferWrapper.is_dp_max_padding()
    )


def dp_gather_is_variable(forward_batch: ForwardBatch) -> bool:
    """Whether this batch's DP gather is the variable-length all_gatherv, which
    a reduce_scatterv over the same per-rank sizes inverts."""
    return (
        is_dp_gatherv_active()
        and forward_batch.dp_padding_mode is not None
        and not forward_batch.dp_padding_mode.is_max_len()
    )


def _dp_gatherv_sizes(forward_batch) -> Optional[List[int]]:
    """Per-rank CPU token counts for the buffer being gathered. The MoE gather
    passes a ForwardBatch (global_num_tokens_cpu); the logits gather passes a
    LogitsMetadata (global_num_tokens_for_logprob_cpu). Return the sizes that
    match the LOCAL tensor for this context, or None to fall back."""
    sizes = getattr(forward_batch, "global_num_tokens_for_logprob_cpu", None)
    if sizes is None:
        sizes = getattr(forward_batch, "global_num_tokens_cpu", None)
    if sizes is None:
        return None
    try:
        return [int(x) for x in sizes]
    except (TypeError, ValueError):
        return None


def _dp_gather_via_all_gatherv(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    is_partial: bool,
    sizes: List[int],
):
    # attn_tp_size == 1: each DP rank contributes exactly `sizes[rank]` rows.
    # CRITICAL: the MoE downstream runs on the WHOLE `global_tokens` buffer
    # (M = global_tokens.shape[0]), so the gather MUST fill every row. We pad
    # each rank's local tensor up to sizes[rank] with zeros (matching the
    # buffer's reserved per-rank slot) so sum(sizes) == buffer rows and there
    # is no uninitialized tail for the MoE to read.
    rank = dp_slot_in(sizes)
    local_rows = sizes[rank]
    if local_tokens.shape[0] == local_rows:
        local_real = local_tokens
    elif local_tokens.shape[0] > local_rows:
        local_real = local_tokens[:local_rows]
    else:
        local_real = local_tokens.new_zeros((local_rows, *local_tokens.shape[1:]))
        local_real[: local_tokens.shape[0]].copy_(local_tokens)
    # sum(sizes) == global_tokens.shape[0] is guaranteed by the caller (else it
    # falls back to all_reduce). Pass global_tokens as the NCCL output buffer so
    # the gather writes directly into it -- avoids the previous extra full-buffer
    # torch.cat + copy_ (two ~sum(sizes)*hidden DtoD copies, ~700us/layer at c512).
    # NOTE: the fp8 branch condition must be identical on EVERY DP rank (all
    # ranks must issue the same NCCL op sequence) — env/dtype/hidden are
    # rank-uniform; never gate on per-rank state like forward_mode (ranks can
    # be extend/idle-mixed within one global forward).  Prefill-only is
    # already structural: the gatherv path runs only under SUM_LEN padding,
    # which decode-only steps and CUDA-graph capture never select.
    if (
        _use_dp_gather_fp8()
        and global_tokens.dtype == torch.bfloat16
        and global_tokens.shape[-1] % _DP_GATHER_FP8_GROUP == 0
    ):
        _dp_gather_via_all_gatherv_fp8(global_tokens, local_real, sizes)
        return
    get_parallel().tp_group.all_gatherv(local_real, sizes=sizes, output=global_tokens)


def _note_dp_gather_in_prefill_graph() -> None:
    dp = get_flags().dp
    if dp.capturing_prefill_graph:
        dp.prefill_graph_has_dp_gather = True


def note_dp_exchange_in_prefill_graph() -> None:
    """For collectives outside _dp_gather that exchange rows across DP ranks.

    A prefill graph holding one must not replay on a step where a DP rank is
    idle: that rank runs eagerly and issues the exchange with its own per-rank
    sizes, which do not match the fixed sizes the graph captured.
    """
    _note_dp_gather_in_prefill_graph()


def note_rank_barrier_in_prefill_graph() -> None:
    """For breaks that capture graphs of their own behind TP-group barriers."""
    dp = get_flags().dp
    if dp.capturing_prefill_graph:
        dp.prefill_graph_shape_has_rank_barrier = True


def _dp_gather(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    is_partial: bool,
    cp_shard_counts: Optional[Sequence[int]] = None,
    *,
    release_guarded: bool = False,
    moe_live_rows: torch.Tensor | None = None,
):
    """Gather each DP group's rows into its slot of the global buffer.

    Under attention CP, without ``cp_shard_counts`` the CP ranks of a DP group
    must hold the same rows, and only CP rank 0's copy is gathered. With it,
    each CP rank holds a different shard of the group's tokens and places its
    own (see dp_gather_partial). A caller whose CP ranks hold different rows
    passes the counts, or restores the full rows on every CP rank first.
    """
    _note_dp_gather_in_prefill_graph()
    if get_parallel().attn_cp_size > 1:
        # Under CP the rows are placed before a sum: an all-gather takes a block
        # from every rank of the TP group, CP ranks included.
        _dp_gather_via_all_reduce(
            global_tokens, local_tokens, forward_batch, is_partial, cp_shard_counts
        )
        return
    if dp_gather_is_variable(forward_batch):
        # The gatherv per-rank sizes MUST sum to the pre-allocated global buffer
        # (the MoE runs on the whole buffer, so any unfilled tail = garbage).
        # The buffer was sized from the ceil_align'd global_num_tokens stored via
        # set_dp_buffer_len (forward_batch_info), so the authoritative sizes are
        # get_dp_global_num_tokens() — the SAME source the reduce_scatterv combine
        # uses (symmetric). _dp_gatherv_sizes() reads the raw (un-aligned, and for
        # the MoE-gather context the logprob-token) counts, which do NOT match the
        # buffer for prefill steps -> would force an all_reduce fallback.
        # Prefer the buffer-aligned sizes; fall back to the per-batch sizes only
        # if they happen to match (e.g. the logits gather path).
        _gatherv_sizes = get_dp_global_num_tokens()
        if _gatherv_sizes is None or sum(_gatherv_sizes) != global_tokens.shape[0]:
            _gatherv_sizes = _dp_gatherv_sizes(forward_batch)
        if _gatherv_sizes is not None and sum(_gatherv_sizes) == global_tokens.shape[0]:
            _dp_gather_via_all_gatherv(
                global_tokens, local_tokens, forward_batch, is_partial, _gatherv_sizes
            )
            return
    if (
        forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
    ):
        _dp_gather_via_all_gather(
            global_tokens,
            local_tokens,
            forward_batch,
            is_partial,
            release_guarded=release_guarded,
            moe_live_rows=moe_live_rows,
        )
    else:
        _dp_gather_via_all_reduce(
            global_tokens, local_tokens, forward_batch, is_partial
        )


@triton.jit
def _copy_rows_zero_pad_kernel(
    src_ptr,
    dst_ptr,
    n_real_ptr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    if row < tl.load(n_real_ptr):
        v = tl.load(src_ptr + row * HIDDEN + offs, mask=mask)
    else:
        v = tl.zeros([BLOCK], dtype=dst_ptr.dtype.element_ty)
    tl.store(dst_ptr + row * HIDDEN + offs, v, mask=mask)


def dp_gather_replicate_zero_pad(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
) -> bool:
    """dp_gather_replicate of MAX_LEN rows whose pad rows (from
    forward_batch.num_token_non_padded on) go out as zeros, the masking done by the
    kernel that stages the rows into the aiter all-gather's registered pool. False
    (nothing gathered) where that path does not apply."""
    n_real = forward_batch.num_token_non_padded
    if (
        not envs.SGLANG_HIP_DP_FUSED_PAD_GATHER.get()
        or n_real is None
        or not isinstance(n_real, torch.Tensor)
        or forward_batch.dp_padding_mode is None
        or not forward_batch.dp_padding_mode.is_max_len()
        or get_parallel().attn_cp_size > 1
        or get_parallel().attn_tp_size != 1
        or world_dp_gather_enabled()
        or local_tokens.dim() != 2
        or local_tokens.shape[0] == 0
    ):
        return False
    hidden = local_tokens.shape[1]
    block = min(1024, triton.next_power_of_2(hidden))

    def stage(dst: torch.Tensor, src: torch.Tensor) -> None:
        _copy_rows_zero_pad_kernel[(src.shape[0], triton.cdiv(hidden, block))](
            src, dst, n_real, HIDDEN=hidden, BLOCK=block
        )

    _note_dp_gather_in_prefill_graph()
    return get_parallel().tp_group.aiter_all_gather_staged(
        global_tokens, local_tokens, stage
    )


def dp_gather_partial(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    cp_shard_counts: Optional[Sequence[int]] = None,
):
    """``cp_shard_counts``: when the CP ranks of a DP group hold different shards
    of its tokens, the rows of each shard that hold tokens; None when every CP
    rank holds all of them. A shard padded past its tokens has the padding
    skipped here and zeroed by ``dp_scatter``."""
    _dp_gather(
        global_tokens,
        local_tokens,
        forward_batch,
        is_partial=True,
        cp_shard_counts=cp_shard_counts,
    )


def dp_gather_replicate(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    cp_shard_counts: Optional[Sequence[int]] = None,
    *,
    release_guarded: bool = False,
    moe_live_rows: torch.Tensor | None = None,
):
    _dp_gather(
        global_tokens,
        local_tokens,
        forward_batch,
        is_partial=False,
        cp_shard_counts=cp_shard_counts,
        release_guarded=release_guarded,
        moe_live_rows=moe_live_rows,
    )


def dp_scatter(
    local_tokens: torch.Tensor,  # output
    global_tokens: torch.Tensor,  # input
    forward_batch: ForwardBatch,
    cp_shard_counts: Optional[Sequence[int]] = None,
):
    """Copy this DP group's slot of the global buffer back to the rank. With
    ``cp_shard_counts`` (as in dp_gather_partial) the rank takes back only its
    own CP shard, and the rest of ``local_tokens`` is zero."""
    _note_dp_gather_in_prefill_graph()
    # local_num_tokens is not necessarily the same as local_tokens.shape[0],
    # since local_tokens may be padded for cuda graph
    local_start_pos, local_num_tokens = get_dp_local_info(forward_batch)

    local_tokens.fill_(0)
    assert local_tokens.is_contiguous()
    assert global_tokens.is_contiguous()
    if local_tokens.shape[0] > 0:
        assert local_tokens.untyped_storage() is not global_tokens.untyped_storage(), (
            "aliasing between local_tokens and global_tokens not allowed"
        )

        if cp_shard_counts is None:
            memcpy(
                local_tokens, global_tokens, 0, local_start_pos, local_num_tokens, True
            )
        else:
            start, length = _cp_shard_rows(forward_batch, cp_shard_counts)
            local_tokens[:length].copy_(global_tokens[start : start + length])


def can_use_dp_reduce_scatter() -> bool:
    """Whether the fixed TP group tiles the current attention DP x TP layout."""
    if not world_dp_gather_enabled():
        return True

    parallel = get_parallel()
    return parallel.tp_size == parallel.num_dp_ranks * parallel.attn_tp_size


def dp_reduce_scatter_tensor(output: torch.Tensor, input: torch.Tensor):
    _note_dp_gather_in_prefill_graph()
    parallel = get_parallel()
    if parallel.attn_cp_size > 1 and input.shape[0] % parallel.tp_size:
        # MAX_LEN padding aligns each DP slot to attention TP, not CP x TP.
        # Small decode batches cannot be equally split over the full TP group.
        reduced = parallel.tp_group.all_reduce(input)
        output.copy_(
            reduced.narrow(0, parallel.attn_dp_rank * output.shape[0], output.shape[0])
        )
        return
    if is_dp_gatherv_active():
        # Variable-length combine matching all_gatherv dispatch: scatter the
        # global (sum_len) tensor back to per-rank token counts. Fall through to
        # the default reduce-scatter path if per-rank sizes are unavailable.
        sizes = get_dp_global_num_tokens()
        if sizes is not None:
            get_parallel().tp_group.reduce_scatterv(input, output=output, sizes=sizes)
            return
    if get_parallel().tp_size == get_parallel().attn_dp_size:
        ca_comm = _nvlink_dp_comm()
        # Default NVLink combine uses the rank-ordered fp32 pull sum.
        if ca_comm is not None and ca_comm.can_reduce_scatter(input, output):
            ca_comm.reduce_scatter(input, output)
        else:
            get_parallel().tp_group.reduce_scatter_tensor(output, input)
    else:
        scattered_local_tokens = input.tensor_split(get_parallel().tp_size)[
            get_parallel().tp_rank
        ]
        get_parallel().tp_group.reduce_scatter_tensor(scattered_local_tokens, input)
        if parallel.attn_cp_size > 1:
            # TP reduce-scatter splits each DP slot over CP x attention TP.
            # Restore both axes: decode (and warmup) holds the full DP slot on
            # every CP rank, even though prefill uses context-sharded rows.
            cp_local_tokens = scattered_local_tokens
            if parallel.attn_tp_size > 1:
                cp_local_tokens = output.new_empty(
                    (output.shape[0] // parallel.attn_cp_size, *output.shape[1:])
                )
                parallel.attn_tp_group.all_gather_into_tensor(
                    cp_local_tokens, scattered_local_tokens
                )
            parallel.attn_cp_group.all_gather_into_tensor(output, cp_local_tokens)
        else:
            attn_tp_all_gather_into_tensor(output, scattered_local_tokens)


# ---------------------------------------------------------------------------
# Two-batch-overlap (non-EP / DP TP-MoE) async gather + combine.
#
# The DP TP-MoE path (deepseek_v4) gathers local hidden -> a global buffer
# before the experts and reduce-scatters back after. For TBO we run those two
# collectives on a single shared comm stream (mirroring the mori dispatcher's
# _comm_stream) and return a CUDA event, so the op engine can yield and let the
# OTHER ubatch's attn+MoE compute run on the compute stream while this ubatch's
# gather/combine proceeds on the comm stream. Both ubatches share ONE comm
# stream -> their collectives serialize in-order (no concurrent-collective
# deadlock on the RCCL communicator), each overlapping the other's compute.
# ---------------------------------------------------------------------------
def get_dp_tbo_comm_stream() -> torch.cuda.Stream:
    return get_stream("dp_tbo_comm")


# Persistent reusable CUDA events for non-EP DP TBO, keyed by (kind, subbatch).
# CRITICAL: do NOT create a fresh event per gather/combine -- that is ~244 new
# torch.cuda.Event per forward (61 layers x 2 ubatches x 2), and the HSA signal
# pool is exhausted after a few hundred forwards -> HSA_STATUS_ERROR_OUT_OF_RESOURCES
# ("...create internal OS-specific events"). Reuse one event per (kind, subbatch)
# and just re-record it (mirrors the mori CommStreamPool event reuse).
def _tbo_event(key) -> torch.cuda.Event:
    pool = get_resources().tbo_event_pool
    ev = pool.get(key)
    if ev is None:
        ev = torch.cuda.Event()
        pool[key] = ev
    return ev


def dp_shard_sizes(
    rank_sizes: List[int], attn_tp_size: int
) -> Tuple[List[int], List[int]]:
    """Split per-TP-rank row counts of a value replicated over attention TP into
    one count per DP rank and one shard per TP rank: the layout that
    ``dp_gather_async`` gathers into and ``dp_reduce_scatterv_async`` returns
    from."""
    if attn_tp_size < 1 or len(rank_sizes) % attn_tp_size != 0:
        raise ValueError(f"Invalid TBO topology: {len(rank_sizes)=}, {attn_tp_size=}")

    dp_sizes = []
    shard_sizes = []
    for start in range(0, len(rank_sizes), attn_tp_size):
        replicas = rank_sizes[start : start + attn_tp_size]
        if any(size != replicas[0] for size in replicas):
            raise ValueError(f"TBO token counts differ within attention TP: {replicas}")
        if replicas[0] % attn_tp_size != 0:
            raise ValueError(
                f"TBO token count {replicas[0]} is not divisible by "
                f"attention TP size {attn_tp_size}"
            )
        dp_sizes.append(replicas[0])
        shard_sizes.extend([replicas[0] // attn_tp_size] * attn_tp_size)
    return dp_sizes, shard_sizes


def dp_attn_tp_shard(local_tokens: torch.Tensor, shard_sizes: List[int]):
    """This rank's attention-TP shard of DP-local rows replicated over attention
    TP, the rows it contributes to a gather over ``shard_sizes``."""
    parallel = get_parallel()
    shard = local_tokens
    if parallel.attn_tp_size > 1:
        shard = local_tokens.tensor_split(parallel.attn_tp_size)[
            parallel.attn_tp_rank
        ].contiguous()
    assert shard.shape[0] == shard_sizes[parallel.tp_group.rank_in_group]
    return shard


def dp_gather_async(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    shard_sizes: List[int],
    event_key=("gather", 0),
) -> Tuple[torch.cuda.Event, torch.Tensor]:
    """Launch the TBO DP gather on the shared comm stream, the inverse of
    ``dp_reduce_scatterv_async`` over the same ``shard_sizes``. Returns the
    event and the tensor the gather reads, to keep alive until the event."""
    parallel = get_parallel()
    sent = dp_attn_tp_shard(local_tokens, shard_sizes)
    comm = get_dp_tbo_comm_stream()
    compute = torch.cuda.current_stream()
    ev = _tbo_event(event_key)
    with torch.cuda.stream(comm):
        comm.wait_stream(compute)
        if parallel.attn_tp_size == 1:
            # Keeps the DP gather's optional FP8 wire format.
            dp_gather_replicate(global_tokens, local_tokens, forward_batch)
        else:
            parallel.tp_group.all_gatherv(sent, sizes=shard_sizes, output=global_tokens)
        ev.record(comm)
    return ev, sent


# Persistent grow-only buffers for non-EP DP TBO, keyed by (kind, tbo_subbatch).
# Reused across ALL layers (and forwards) so the caching allocator does not churn
# a fresh per-layer `torch.empty` for the 8x DP-gather / combine buffers. That
# churn (different sizes per forward x 2 ubatches x 61 layers, kept alive by the
# comm-stream record_stream) ballooned `reserved` to ~270GB and tripped
# HSA_STATUS_ERROR_OUT_OF_RESOURCES at large prefill chunks, even though the live
# (allocated) working set was only ~10GB.
_TBO_PERSIST_BUF: dict = {}


def get_tbo_persistent_buffer(
    key, rows: int, hidden: int, dtype: torch.dtype, device
) -> torch.Tensor:
    """Return a [rows, hidden] view of a grow-only persistent buffer for `key`.
    Reallocates only when the request exceeds the cached capacity / changes
    dtype|hidden. Caller must treat the returned view as scratch (overwritten)."""
    buf = _TBO_PERSIST_BUF.get(key)
    cap = 0 if buf is None else buf.shape[0]
    if buf is None or rows > cap or buf.shape[1] != hidden or buf.dtype != dtype:
        new_rows = max(rows, cap)
        buf = torch.empty((new_rows, hidden), dtype=dtype, device=device)
        _TBO_PERSIST_BUF[key] = buf
    return buf[:rows]


def dp_reduce_scatterv_async(
    output_local: torch.Tensor,
    global_tokens: torch.Tensor,
    sizes: List[int],
    event_key=("combine", 0),
) -> torch.cuda.Event:
    """Launch the TBO variable-length combine on the shared comm stream.
    ``sizes`` has one entry per full-TP rank: a shard of its DP-local rows."""
    comm = get_dp_tbo_comm_stream()
    compute = torch.cuda.current_stream()
    ev = _tbo_event(event_key)
    parallel = get_parallel()
    attn_tp_size = parallel.attn_tp_size
    if attn_tp_size == 1:
        output_shard = output_local
    else:
        shard_rows = sizes[parallel.tp_group.rank_in_group]
        assert output_local.shape[0] == shard_rows * attn_tp_size
        output_shard = get_tbo_persistent_buffer(
            ("combine_shard", event_key),
            shard_rows,
            output_local.shape[1],
            output_local.dtype,
            output_local.device,
        )
    with torch.cuda.stream(comm):
        comm.wait_stream(compute)
        parallel.tp_group.reduce_scatterv(
            global_tokens, output=output_shard, sizes=sizes
        )
        if attn_tp_size > 1:
            # Not the group's custom all-gather: the other micro-batch's
            # attention uses its buffers on the compute stream meanwhile.
            all_gather_single(
                output_local, output_shard, group=parallel.attn_tp_group.device_group
            )
        ev.record(comm)
    return ev


_CP_PULL_NATIVE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _cp_pull_comm_enabled() -> bool:
    return os.environ.get("SGLANG_OPT_DSV41_CP_PULL_COMM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _cp_pull_comm(group: GroupCoordinator, *, enabled: bool):
    """The group's usable NVLink pull communicator, if requested."""
    from sglang.srt.layers.moe.utils import is_tbo_enabled

    if (
        not enabled
        or _is_hip
        or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        or torch.compiler.is_compiling()
        # TBO overlaps two micro-batches' collectives on separate streams.
        or is_tbo_enabled()
    ):
        return None
    ca_comm = group.ca_comm
    if (
        not isinstance(ca_comm, CustomAllReduceV2)
        or ca_comm.disabled
        or not ca_comm.pull_enabled
        or ca_comm.world_size <= 1
        or ca_comm.world_size != group.world_size
    ):
        return None
    return ca_comm


def resolve_cp_tail_pull_max_bytes(group: GroupCoordinator) -> int:
    """Agree once on the tail KV gather's eager staging capacity across CP ranks.

    An absent communicator, disabled option or unsupported runtime on any peer
    gives a zero limit on every peer. The metadata carries this limit into the
    forward, so each layer can choose by its equal physical shard size.
    """
    comm = _cp_pull_comm(group, enabled=envs.SGLANG_OPT_DSV41_CP_TAIL_PULL_COMM.get())
    capacity = torch.tensor(
        comm.max_pull_size if comm is not None else 0, dtype=torch.int64, device="cpu"
    )
    torch.distributed.all_reduce(
        capacity, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    limit = int(capacity.item())
    if limit and comm._pull_order_last is None:
        # Enable the communicator's cross-stream fence before the first model
        # collective can use the same staging buffer on another stream.
        stream = torch.cuda.current_stream(comm.device)
        comm._pull_order_last = (stream, stream.record_event())
    return limit


def _cp_pull_devices_match(
    ca_comm, output: torch.Tensor, input: torch.Tensor
) -> bool:
    return input.device == output.device and input.device.type == ca_comm.device.type


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    a_start, b_start = a.data_ptr(), b.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def _stream_is_capturing(stream: torch.cuda.Stream) -> bool:
    with torch.cuda.stream(stream):
        return torch.cuda.is_current_stream_capturing()


@contextmanager
def _cp_pull_order(ca_comm, is_cuda: bool):
    """Order every pull-plane staging read, kernel launch, and copy-back across
    streams on ``ca_comm`` in host-issue order, matching NCCL per-communicator
    semantics and serializing against pull-selected ``ca_comm.custom_all_reduce``."""
    if not is_cuda:
        yield
        return
    stream = torch.cuda.current_stream()
    capturing = torch.cuda.is_current_stream_capturing()
    last = getattr(ca_comm, "_pull_order_last", None)
    if last is not None and last[0] != stream:
        last_stream, last_event = last
        if capturing:
            # Only a stream of this capture can be waited on; a finished
            # capture's streams joined its origin before it ended.
            if _stream_is_capturing(last_stream):
                stream.wait_stream(last_stream)
        elif last_event is not None:
            stream.wait_event(last_event)
    try:
        yield
    finally:
        ca_comm._pull_order_last = (stream, None if capturing else stream.record_event())


def try_nvlink_reduce_scatter_tensor(
    group: GroupCoordinator, output: torch.Tensor, input: torch.Tensor
) -> bool:
    """``output`` = this rank's flat shard of the sum of ``input`` over ``group``,
    on its NVLink pull plane (opt-in: SGLANG_OPT_DSV41_CP_PULL_COMM); False, with
    nothing issued, leaves it to the caller. One fp32 rounding, not NCCL's ring."""
    ca_comm = _cp_pull_comm(group, enabled=_cp_pull_comm_enabled())
    if ca_comm is None or not _cp_pull_devices_match(ca_comm, output, input):
        return False
    # Shapes, dtype and capture state only, so every rank takes the same branch.
    if not ca_comm.can_reduce_scatter(input, output):
        return False
    # The kernel needs 16B-aligned pointers. Under capture peers read ``input``
    # in place, so ``output`` must not alias it. Rank-local copies only.
    with _cp_pull_order(ca_comm, input.is_cuda):
        src = input.clone() if input.data_ptr() % 16 else input
        stage_out = output.data_ptr() % 16 != 0 or _overlaps(src, output)
        dst = torch.empty_like(output) if stage_out else output
        ca_comm.reduce_scatter(src, dst)
        if stage_out:
            output.copy_(dst)
    return True


def _bf16_meta(t: torch.Tensor) -> torch.Tensor:
    return torch.empty(
        t.numel() * t.element_size() // 2, dtype=torch.bfloat16, device="meta"
    )


def try_nvlink_all_gather_into_tensor(
    group: GroupCoordinator,
    output: torch.Tensor,
    input: torch.Tensor,
    *,
    tail_pull_max_bytes: int = 0,
) -> bool:
    """``output`` = every rank's ``input`` over ``group``, rank-major, on its NVLink
    pull plane (opt-in: SGLANG_OPT_DSV41_CP_PULL_COMM); False, with nothing
    issued, leaves it to the caller. Bitwise the NCCL all-gather."""
    # A graph-captured collective registers per-input peer pointers, which
    # outlive evicted prefill graphs. Tail-only pulls use the fixed eager
    # workspace, also in eager attention breaks during graph replay.
    tail_pull = (
        tail_pull_max_bytes > 0
        and input.numel() * input.element_size() <= tail_pull_max_bytes
        and (not input.is_cuda or not torch.cuda.is_current_stream_capturing())
    )
    ca_comm = _cp_pull_comm(group, enabled=tail_pull or _cp_pull_comm_enabled())
    if (
        ca_comm is None
        or not _cp_pull_devices_match(ca_comm, output, input)
        or input.dtype != output.dtype
        or not (input.is_contiguous() and output.is_contiguous())
        or output.numel() != input.numel() * ca_comm.world_size
    ):
        return False
    # The pull all-gather copies 16B vectors without arithmetic, so other dtypes
    # ride it as bf16 bytes. Decide on shapes (meta views): a rank-local odd
    # storage offset must not change which ranks take the pull path.
    raw = input.dtype not in _CP_PULL_NATIVE_DTYPES
    if raw:
        if (input.numel() * input.element_size()) % 2:
            return False
        fits = ca_comm.can_all_gather(_bf16_meta(input), _bf16_meta(output))
    else:
        fits = ca_comm.can_all_gather(input, output)
    if not fits:
        return False
    # The kernel needs 16B-aligned pointers. Under capture peers read ``input``
    # in place, so it must not alias ``output``. Rank-local copies only.
    with _cp_pull_order(ca_comm, input.is_cuda):
        stage_in = input.data_ptr() % 16 != 0 or _overlaps(input, output)
        src = input.clone() if stage_in else input
        stage_out = output.data_ptr() % 16 != 0
        dst = torch.empty_like(output) if stage_out else output
        if raw:
            # 16B-aligned now, so the byte views are legal for 1-byte dtypes too.
            ca_comm.all_gather(
                src.reshape(-1).view(torch.bfloat16),
                dst.reshape(-1).view(torch.bfloat16),
            )
        else:
            ca_comm.all_gather(src, dst)
        if stage_out:
            output.copy_(dst)
    return True


def attn_tp_reduce_scatter_tensor(output: torch.Tensor, input: torch.Tensor):
    if push_reduce_scatter_tensor(output, input):
        return output
    return get_parallel().attn_tp_group.reduce_scatter_tensor(output, input)


def attn_cp_reduce_scatter_tensor(output: torch.Tensor, input: torch.Tensor):
    group = get_parallel().attn_cp_group
    if try_nvlink_reduce_scatter_tensor(group, output, input):
        return None
    return group.reduce_scatter_tensor(output, input)


def attn_tp_all_reduce(input: torch.Tensor):
    return get_parallel().attn_tp_group.all_reduce(input)


def attn_tp_all_gather_into_tensor(output: torch.Tensor, input: torch.Tensor):
    if push_all_gather_into_tensor(output, input):
        return output
    return get_parallel().attn_tp_group.all_gather_into_tensor(output, input)


def attn_cp_all_gather_into_tensor(
    output: torch.Tensor, input: torch.Tensor, *, tail_pull_max_bytes: int = 0
):
    group = get_parallel().attn_cp_group
    if try_nvlink_all_gather_into_tensor(
        group, output, input, tail_pull_max_bytes=tail_pull_max_bytes
    ):
        return None
    return group.all_gather_into_tensor(output, input)


def get_moe_cp_rank() -> int:
    return get_parallel().moe_dp_group.rank_in_group


def get_moe_cp_size() -> int:
    return get_parallel().moe_dp_group.world_size


def is_enable_moe_cp_allgather() -> bool:
    """True when moe_dp_size < attn_cp_size, requiring allgather across CP ranks before MoE.

    In that configuration ``initialize_model_parallel`` aliases ``_MOE_DP`` to
    ``_ATTN_CP``, so the two groups report equal widths.
    """
    return get_parallel().attn_cp_size > get_parallel().moe_dp_size


def moe_cp_all_gather_into_tensor(output: torch.Tensor, input: torch.Tensor):
    return get_parallel().moe_dp_group.all_gather_into_tensor(output, input)


def attn_tp_all_gather(output_list: List[torch.Tensor], input: torch.Tensor):
    return get_parallel().attn_tp_group.all_gather(
        input, output_tensor_list=output_list
    )


def require_mlp_tp_gather(*, moe_a2a_backend=None):
    """
    Check if the input of MLP is obtained by all-gather rather than all-reduce. This only happens when each MLP TP group contains multiple attention DP groups.
    """
    from sglang.srt.layers.moe.utils import MoeA2ABackend, get_moe_a2a_backend

    if moe_a2a_backend is None:
        moe_a2a_backend = get_moe_a2a_backend()
    elif not isinstance(moe_a2a_backend, MoeA2ABackend):
        moe_a2a_backend = MoeA2ABackend(moe_a2a_backend)

    # elastic-EP scale-up widens num_dp_ranks on the published config
    if get_parallel().attn_dp_enabled:
        assert get_parallel().num_dp_ranks > 1, (
            "attention DP needs more than one DP rank"
        )
        if get_exec().moe.elastic_ep_backend is not None:
            from sglang.srt.elastic_ep.elastic_ep import (
                elastic_expanded_world_enabled,
            )

            if elastic_expanded_world_enabled():
                return True
        if (
            get_parallel().moe_dense_tp_size is None
        ):  # TODO(ch-wan): some MoE models do not have dense layers
            return True
        elif not get_parallel().enable_dp_lm_head:
            return True
        elif moe_a2a_backend.is_none():
            return True
        elif moe_a2a_backend.is_flashinfer() or moe_a2a_backend.is_mori_epv2():
            # FlashInfer/MORI EPv2 A2A need a rank-invariant, DP-synchronized per-rank
            # token count: MoeAlltoAll uses fixed-geometry buffers and the decode
            # cuda-graph bucket must be identical across EP ranks, otherwise ranks
            # replay different-sized graphs -> geometry mismatch -> illegal memory
            # access (issue #30242). No literal MLP TP-gather happens here -- the
            # MoE stays SCATTERED and the a2a op owns dispatch/combine -- but we
            # reuse this flag's DP-sync bookkeeping (uniform global_num_tokens +
            # max-based graph bucket). See #30432 re: the misleading flag name.
            return True
        elif moe_a2a_backend.is_flashinfer_megamoe():
            # MegaMoE's capacity profiles require the same decode graph
            # bucket on every EP rank. As for FlashInfer A2A above, this only
            # enables DP-count bookkeeping; expert inputs remain local.
            return True
        elif moe_a2a_backend.is_mori() and envs.SGLANG_MORI_RECV_BOUND.get():
            # Same bookkeeping, for the same reason. Bounding mori's receive
            # buffer means baking a fan-in size into a captured graph, and the
            # fan-in depends on what the *peers* send. Without a DP-synchronized
            # bucket every rank buckets its own batch, so a rank on a narrow tier
            # can be handed rows by a peer on a wider one; the only bound valid
            # under that is the widest tier's, which is 4-16x looser than the
            # batch actually being run and costs more in expert-GEMM tiles than
            # the trim saves. With uniform buckets the per-tier fan-in is exact.
            # Scoped to the opt-in gate so the default path is untouched.
            return True
        else:
            return (
                get_parallel().moe_dense_tp_size
                > get_parallel().tp_size // get_parallel().num_dp_ranks
            )
    else:
        return False


def require_attn_tp_gather():
    """
    Check if the input of attention is scattered.
    """
    # Opt-out for models that manage SP scatter/gather at the model level
    # and do not consume the upstream gathered_buffer. Without this, the
    # cuda graph runner pads num_tokens to attn_tp_size, which can cause
    # autotuners to pick suboptimal kernel variants at small batches.

    if get_parallel().disable_attn_tp_gather:
        return False

    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    if (
        not get_moe_a2a_backend().is_none()
        or get_parallel().moe_dense_tp_size is not None
    ):
        if get_parallel().attn_dp_enabled:
            return get_parallel().num_dp_ranks < get_parallel().tp_size
        else:
            return True
    else:
        return False


def require_gathered_buffer():
    return require_mlp_tp_gather() or require_attn_tp_gather()


def require_mlp_sync():

    return get_parallel().attn_dp_enabled or require_gathered_buffer()


def get_cuda_graph_batch_size_alignment(
    *,
    gathered_buffer_required: Optional[bool] = None,
    include_cp_alignment: bool = True,
) -> int:
    """Decode may waive CP alignment only when no gathered buffer needs it."""
    if gathered_buffer_required is None:
        gathered_buffer_required = require_gathered_buffer()
    alignment = 1
    if get_exec().overlap.enable_two_batch_overlap:
        alignment *= 2
    if gathered_buffer_required:
        alignment *= get_parallel().attn_tp_size
    # TODO: unverified on NVIDIA; drop the gate once validated on CUDA.
    if (
        (include_cp_alignment or gathered_buffer_required)
        and not is_hip()
        and alignment % get_parallel().attn_cp_size != 0
    ):
        alignment *= get_parallel().attn_cp_size
    return alignment


def get_cuda_graph_max_batch_size(max_batch_size: int) -> int:
    return ceil_align(max_batch_size, get_cuda_graph_batch_size_alignment())


def get_eager_max_batch_size(max_batch_size: int) -> int:
    if not require_mlp_sync():
        return max_batch_size

    from sglang.srt.layers.cp.padding import get_cp_padding_align_size

    max_batch_size = ceil_align(max_batch_size, get_parallel().attn_tp_size)
    return ceil_align(max_batch_size, get_cp_padding_align_size())
