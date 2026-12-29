from __future__ import annotations

import functools
import logging
from enum import IntEnum, auto
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.arg_groups.model_override_base import (
    ep_offset_joiner_of,
    resolving_view,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    derive_attention_ranks,
    derive_attn_tp_size,
    get_device,
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
    get_resources,
    get_spec,
    get_stream,
)
from sglang.srt.utils import (
    get_bool_env_var,
    is_cpu,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_xpu,
)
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
_is_gfx1250 = is_gfx1250_supported()
_is_npu = is_npu()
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
        dp = get_flags().dp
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

    if parallel.attn_cp_size != 1:
        return None
    if parallel.attn_dp_size == 1 and (
        # Without a TP split, each rank may hold the full MoE input.
        not use_tp_attn_a2a_scatter
        # EXTEND is regular prefill. We know the padded row count before the TP split.
        or forward_batch.forward_mode != ForwardMode.EXTEND
    ):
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
    from sglang.srt.runtime_context import get_disagg, is_pure_pd_decode

    disagg = get_disagg()
    offloaded_to_an_encoder_instance = (
        disagg.language_only and not disagg.enable_adaptive_dispatch_to_encoder
    )
    return not (
        offloaded_to_an_encoder_instance
        or disagg.language_model_only
        or is_pure_pd_decode()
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


def _dp_gather_max_len_via_all_reduce(
    group: GroupCoordinator,
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    is_partial: bool,
) -> None:
    global_tokens.zero_()
    if is_partial or get_parallel().attn_tp_rank == 0:
        rows = local_tokens.shape[0]
        global_tokens.narrow(0, dp_gather_slot() * rows, rows).copy_(local_tokens)
    global_tokens.copy_(group.all_reduce(global_tokens))


def _dp_gather_via_all_gather(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    is_partial: bool,
    *,
    attn_tp_replicated: bool = False,
):
    use_world = world_dp_gather_enabled()
    # Only fixed-layout, already replicated rows may use independent lanes.
    # The partial, CP, elastic and variable-length paths are unchanged.
    if (
        attn_tp_replicated
        and not is_partial
        and not use_world
        and get_flags().dp.scoped_gather_slot is None
        and get_parallel().attn_cp_size == 1
        and global_tokens.dtype == torch.bfloat16
        and global_tokens.ndim == 2
        and global_tokens.shape[0] > 0
        and (lane := get_parallel().dp_lane_group) is not None
        and get_parallel().attn_dp_size == lane.world_size
        and get_parallel().attn_tp_size * lane.world_size == get_parallel().tp_size
    ):
        assert local_tokens.shape[0] * lane.world_size == global_tokens.shape[0]
        assert local_tokens.shape[1:] == global_tokens.shape[1:]
        lane.all_gather_into_tensor(global_tokens, local_tokens.contiguous())
        return

    if (
        not use_world
        and not _is_hip
        and local_tokens.is_cuda
        and envs.SGLANG_OPT_DP_COLLECTIVES.get()
    ):
        group = get_parallel().tp_group
        if get_parallel().attn_tp_size == 1:
            from sglang.srt.layers.communication.dp_collective import try_dp_all_gather

            if try_dp_all_gather(group, global_tokens, local_tokens):
                return
        comm = group.ca_comm
        if (
            group.world_size == 8
            and isinstance(comm, CustomAllReduceV2)
            and local_tokens.is_cuda
            and local_tokens.device == global_tokens.device
            and local_tokens.ndim == global_tokens.ndim == 2
            and local_tokens.shape[1] == global_tokens.shape[1] == 6144
            and local_tokens.dtype == global_tokens.dtype == torch.bfloat16
            and local_tokens.is_contiguous()
            and global_tokens.is_contiguous()
            and local_tokens.untyped_storage().data_ptr()
            != global_tokens.untyped_storage().data_ptr()
            and get_parallel().attn_cp_size == 1
            and global_tokens.numel() * global_tokens.element_size() <= 2 * 1024 * 1024
            and current_arch().is_sm(10)
            and comm.should_custom_ar(global_tokens)
        ):
            _dp_gather_max_len_via_all_reduce(
                group, global_tokens, local_tokens, is_partial
            )
            return

    if get_parallel().attn_tp_size == 1:
        if use_world:
            all_gather_single(
                global_tokens,
                local_tokens,
                group=torch.distributed.group.WORLD,
            )
        else:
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
    fill_value,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rank = row // max_len
    pos = row % max_len
    valid = pos < tl.load(counts_ptr + rank)
    if valid == 0:
        offs = tl.arange(0, BLOCK)
        tl.store(topk_ids_ptr + row * TOPK + offs, fill_value, mask=offs < TOPK)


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


def mask_dp_pad_moe_topk_ids(topk_ids: torch.Tensor, fill_value: int = -1) -> None:
    """Set MAX_LEN pad rows' (post-translation, local) topk_ids to -1 in place.

    ``fill_value`` overrides the sentinel for runners without a -1 drop
    convention: the aiter runner keeps global ids and drops whatever its
    expert_mask zeroes, so it passes a global id owned by another EP rank.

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
    layout = dp_pad_layout(topk_ids.shape[0])
    if layout is None:
        return
    counts, max_len = layout
    rows, topk = topk_ids.shape
    _mask_dp_pad_topk_ids_kernel[(rows,)](
        topk_ids,
        counts,
        max_len,
        fill_value,
        TOPK=topk,
        BLOCK=triton.next_power_of_2(topk),
    )


def dp_pad_layout(rows: int) -> Optional[Tuple[torch.Tensor, int]]:
    """``(counts, max_len)`` of a MAX_LEN-padded gathered MoE buffer of ``rows`` rows
    (rank r's real rows are ``[r * max_len, r * max_len + counts[r])``), or None for
    any other layout. ``counts`` is the replay-updated device tensor, so capture-safe."""
    counts = _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu()
    if counts is None:
        return None
    max_len = _DpGatheredBufferWrapper.get_local_dp_buffer_len()
    if max_len <= 0 or rows != counts.shape[0] * max_len:
        return None
    return counts, max_len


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
    attn_tp_replicated: bool = False,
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
            _dp_gather_via_all_gatherv(global_tokens, local_tokens, _gatherv_sizes)
            return
    if (
        forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
    ):
        _dp_gather_via_all_gather(
            global_tokens,
            local_tokens,
            is_partial,
            attn_tp_replicated=attn_tp_replicated,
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
    attn_tp_replicated: bool = False,
):
    _dp_gather(
        global_tokens,
        local_tokens,
        forward_batch,
        is_partial=False,
        cp_shard_counts=cp_shard_counts,
        attn_tp_replicated=attn_tp_replicated,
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


def dp_reduce_scatter_rank_invariant(
    group: GroupCoordinator,
    output: torch.Tensor,
    input: torch.Tensor,
    sizes: Optional[Sequence[int]] = None,
    *,
    use_scatterv: bool = False,
) -> None:
    """Reduce-scatter across ``group``, falling back to native ``group.reduce_scatter*``
    outside deterministic/batch-invariant mode when ``try_dp_reduce_scatter`` declines.
    """
    world_size = getattr(group, "world_size", None)
    if world_size == 1:
        output.copy_(input)
        return
    deterministic = (
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        or is_batch_invariant_mode_enabled()
    )
    if (
        not deterministic
        and input.is_cuda
        and not _is_hip
        and envs.SGLANG_OPT_DP_COLLECTIVES.get()
    ):
        from sglang.srt.layers.communication.dp_collective import (
            try_dp_reduce_scatter,
        )

        # sp_collective reduces producer ranks in fixed 0..W-1 FP32 order.
        if try_dp_reduce_scatter(group, output, input, sizes):
            return
    if not deterministic or _is_npu:
        if use_scatterv or sizes is not None:
            group.reduce_scatterv(
                input,
                output=output,
                sizes=None if sizes is None else list(sizes),
            )
        else:
            group.reduce_scatter_tensor(output, input)
        return
    world_size = group.world_size
    src = input.contiguous()
    if sizes is not None:
        if len(sizes) != world_size:
            raise ValueError(
                f"dp_reduce_scatter_rank_invariant: len(sizes) ({len(sizes)}) != "
                f"world_size ({world_size})"
            )
        total_rows = sum(sizes)
        if src.shape[0] != total_rows:
            raise ValueError(
                f"dp_reduce_scatter_rank_invariant: input rows ({src.shape[0]}) != "
                f"sum(sizes) ({total_rows})"
            )
        local_rows = output.shape[0]
        if local_rows != sizes[group.rank_in_group]:
            raise ValueError(
                f"dp_reduce_scatter_rank_invariant: output rows ({local_rows}) != "
                f"sizes[{group.rank_in_group}] ({sizes[group.rank_in_group]})"
            )
    if sizes is not None and len(set(sizes)) > 1:
        local_rows = output.shape[0]
        recv = torch.empty(
            (world_size * local_rows, *src.shape[1:]),
            dtype=src.dtype,
            device=src.device,
        )
        torch.distributed.all_to_all_single(
            recv,
            src,
            output_split_sizes=[local_rows] * world_size,
            input_split_sizes=list(sizes),
            group=group.device_group,
        )
        if local_rows == 0:
            return
        recv_view = recv.view(world_size, *output.shape)
    else:
        if output.numel() == 0:
            return
        if src.numel() != output.numel() * world_size:
            raise ValueError(
                f"dp_reduce_scatter_rank_invariant: input numel ({src.numel()}) != "
                f"output numel ({output.numel()}) * world_size ({world_size})"
            )
        recv = torch.empty(
            (world_size, *output.shape), dtype=src.dtype, device=src.device
        )
        group.all_to_all_single(recv.view(-1), src.view(-1))
        recv_view = recv
    # Producer-ordered [0..W-1] shards: identical local reduction order per rank.
    if output.dtype == src.dtype:
        torch.sum(recv_view, dim=0, out=output)
    else:
        output.copy_(torch.sum(recv_view, dim=0))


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
            dp_reduce_scatter_rank_invariant(
                parallel.tp_group, output, input, sizes=sizes
            )
            return
    if parallel.tp_size == parallel.attn_dp_size:
        dp_reduce_scatter_rank_invariant(parallel.tp_group, output, input)
    else:
        scattered_local_tokens = input.tensor_split(parallel.tp_size)[parallel.tp_rank]
        dp_reduce_scatter_rank_invariant(
            parallel.tp_group, scattered_local_tokens, input
        )
        if parallel.attn_cp_size > 1:
            # TP reduce-scatter splits each DP slot over CP x attention TP.
            # Restore both axes: decode (and warmup) holds the full DP slot on
            # every CP rank, even though prefill uses context-sharded rows.
            cp_local_tokens = scattered_local_tokens
            if parallel.attn_tp_size > 1:
                cp_local_tokens = output.new_empty(
                    (output.shape[0] // parallel.attn_cp_size, *output.shape[1:])
                )
                attn_tp_all_gather_into_tensor(cp_local_tokens, scattered_local_tokens)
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


def attn_tp_reduce_scatter_tensor(output: torch.Tensor, input: torch.Tensor):
    if push_reduce_scatter_tensor(output, input):
        return output
    return get_parallel().attn_tp_group.reduce_scatter_tensor(output, input)


def attn_cp_reduce_scatter_tensor(output: torch.Tensor, input: torch.Tensor):
    return get_parallel().attn_cp_group.reduce_scatter_tensor(output, input)


def attn_tp_all_reduce(input: torch.Tensor):
    return get_parallel().attn_tp_group.all_reduce(input)


def attn_tp_all_gather_into_tensor(output: torch.Tensor, input: torch.Tensor):
    """Gather attention-TP rows in rank-major order."""
    if push_all_gather_into_tensor(output, input):
        return output

    if _is_npu:
        from sglang.srt.hardware_backend.npu.collectives import attn_tp_all_gather

        return attn_tp_all_gather(output, input)
    return get_parallel().attn_tp_group.all_gather_into_tensor(output, input)


def attn_cp_all_gather_into_tensor(output: torch.Tensor, input: torch.Tensor):
    return get_parallel().attn_cp_group.all_gather_into_tensor(output, input)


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


def aiter_megamoe_routes_by_dp_rows(moe_a2a_backend) -> bool:
    """Whether MegaMoE is aiter MegaMoEv2 (ROCm, not gfx1250), whose ranks pick the
    route of a call from the widest DP rank's rows. MegaMoEGfx1250 plans no route."""
    return _is_hip and not _is_gfx1250 and moe_a2a_backend.is_megamoe()


def lm_head_vp_spans_replicas() -> bool:
    """Whether a --lm-head-vp-size group holds ranks of more than one attention replica."""
    parallel = get_parallel()
    replica_size = parallel.attn_tp_size * parallel.attn_cp_size
    return parallel.attn_dp_size > 1 and parallel.lm_head_vp_size > replica_size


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
            or not get_parallel().enable_dp_lm_head
            or moe_a2a_backend.is_none()
        ):
            return True

        # These paths use DP token counts for a uniform decode graph bucket,
        # even when expert inputs stay local (#30242, #30432). FlashInfer,
        # MORI EPv2 and MSCCL++ require fixed buffer geometry, MegaMoE shares
        # capacity profiles, and bounded MORI sizes its receive buffer for peer
        # fan-in. The LM head's captured row exchange also needs matching buckets.
        # Aiter MegaMoEv2 ranks pick their route from the widest rank's rows, so
        # each needs every DP count; MegaMoEGfx1250 plans no route.
        if (
            moe_a2a_backend.is_flashinfer()
            or moe_a2a_backend.is_mori_epv2()
            or moe_a2a_backend.is_mscclpp()
            or moe_a2a_backend.is_flashinfer_megamoe()
            or (moe_a2a_backend.is_mori() and envs.SGLANG_MORI_RECV_BOUND.get())
            or aiter_megamoe_routes_by_dp_rows(moe_a2a_backend)
            or lm_head_vp_spans_replicas()
        ):
            return True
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


def require_uniform_dp_decode_graph(*, moe_a2a_backend=None) -> bool:
    """Whether DP ranks must agree on decode CUDA graph vs eager execution.

    DeepGEMM MegaMoE persistent collectives bind ``kNumSMs`` differently
    between decode CUDA graph replay (``reserved_num_sms > 0``) and eager
    execution (``reserved_num_sms == 0``), so all DP ranks must take the same
    path even when ``require_mlp_tp_gather`` is False. Other A2A backends
    (DeepEP, Mooncake, MoRI, etc.) do not share this constraint.
    """
    from sglang.srt.layers.moe.utils import MoeA2ABackend, get_moe_a2a_backend

    if moe_a2a_backend is None:
        moe_a2a_backend = get_moe_a2a_backend()
    elif not isinstance(moe_a2a_backend, MoeA2ABackend):
        moe_a2a_backend = MoeA2ABackend(moe_a2a_backend)
    return moe_a2a_backend.is_megamoe()


def dp_ranks_can_run_decode_graph(
    *,
    require_mlp_sync: bool,
    require_mlp_tp_gather: bool,
    require_uniform_dp_decode_graph: bool,
    max_bs: int,
    capture_bs: list[int],
    disable_padding: bool,
    dp_num_tokens_cpu: Optional[list[int]],
) -> bool:
    """Return whether every DP rank's decode batch fits this runner's graphs.

    Only active when ``require_uniform_dp_decode_graph`` is True (DeepGEMM
    MegaMoE) alongside ``require_mlp_sync and not require_mlp_tp_gather``.
    If one rank overflows ``max_bs`` (or misses an unpadded bucket) into eager
    execution while another replays a decode CUDA graph, DeepGEMM MegaMoE
    persistent collectives launch with mismatched ``kNumSMs`` across EP ranks
    and deadlock. Non-MegaMoE backends (DeepEP, Mooncake, MoRI, etc.) keep
    their independent per-rank graph eligibility.
    """
    if not (
        require_mlp_sync
        and not require_mlp_tp_gather
        and require_uniform_dp_decode_graph
    ):
        return True
    if not dp_num_tokens_cpu:
        # DP-local draft forwards (e.g. DFlash, dense DSpark) run without
        # cross-DP token counts and key their graphs solely by local batch size.
        return True
    max_dp_bs = max(dp_num_tokens_cpu)
    if max_dp_bs > max_bs:
        return False
    if disable_padding:
        captured = set(capture_bs)
        return all(bs in captured for bs in dp_num_tokens_cpu)
    return any(b >= max_dp_bs for b in capture_bs)
