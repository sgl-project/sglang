"""Multicast all-gather fused with the FFN norm-residual boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    norm_residual_launch_config,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceLease,
    )

_VEC = 8
# Row range of the wide C=1 launch below: the target-verify rows of a TP8
# decode (up to 64 requests x 8 draft tokens). Measured on GB300 only.
_WIDE_MIN_TOKENS = 96
_WIDE_MAX_TOKENS = 512
_WIDE_THREADS = 1024


# Template values of kLocalSlice (muse_ag_norm::kLocal* in the kernel).
_LOCAL_PUSH = 0
_LOCAL_PUBLISHED = 1
_LOCAL_PUBLISHED_EARLY = 2


class PublishPlane(msgspec.Struct, frozen=True, kw_only=True):
    """Where a producer stores this rank's slice for ``all_gather_norm_residual_published``.

    Row ``t``, feature ``f`` of the ``[M, hidden / world]`` slice goes, as bf16 with
    every all-zero 32-bit word replaced by 0x00008000, to
    ``multicast_ptr + phase * half_bytes + ((rank * M + t) * hidden / world + f) * 2``,
    where ``phase`` is bit 0 of the 32-bit word at ``phase_word_ptr``.
    """

    multicast_ptr: int
    phase_word_ptr: int
    half_bytes: int
    slot_bytes: int
    rank: int
    world_size: int


def publish_plane(comm: WorkspaceLease) -> Optional[PublishPlane]:
    """The multicast push plane of ``comm``, or None without multicast.

    Finalizes the workspace on first use, which is collective over the group.
    """
    data = comm.data
    if data.push_mc is None:
        return None
    slot_bytes = data.push_slots[comm.rank].shape[1]
    return PublishPlane(
        multicast_ptr=data.push_mc,
        # EpochCounter (communicator.cuh): the phase is bit 0 of the high half
        # of the little-endian int64 word.
        phase_word_ptr=comm.control.epoch.data_ptr() + 4,
        half_bytes=slot_bytes * comm.world_size,
        slot_bytes=slot_bytes,
        rank=comm.rank,
        world_size=comm.world_size,
    )


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    config: tuple[int, int, bool],
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
    local_slice: int = _LOCAL_PUSH,
) -> Module:
    cluster_size, num_threads, prefetch_weights = config
    template_values = [
        hidden_size,
        world_size,
        num_threads,
        cluster_size,
        is_arch_support_pdl(),
        post_norm_is_input_scale,
        prefetch_weights,
        has_post_weight,
        has_gate,
    ]
    if local_slice != _LOCAL_PUSH:
        template_values.append(local_slice)
    args = make_cpp_args(*template_values)
    return load_jit(
        "muse_spark_all_gather_norm_residual",
        *args,
        cuda_files=["muse_spark/all_gather_norm_residual.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherNormResidual<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def all_gather_norm_residual_launch_config(
    hidden_size: int, num_tokens: int
) -> tuple[int, int, bool]:
    """Return (cluster size, threads, prefetch) for the all-gather boundary.

    Same as ``norm_residual_launch_config`` except on SM103 for
    96 <= num_tokens <= 512 rows on the C=1 row kernel: one 1024-thread CTA
    per row with weight prefetch. The grid stays min(rows, SMs) and the
    multicast push / poll pattern is unchanged; only the CTA width and the
    up-front weight load move. The wider CTA changes the reduction tree of the
    two FP32 sums of squares, so the result is not bitwise equal to the
    256 / 512-thread launch.
    """
    config = norm_residual_launch_config(hidden_size=hidden_size, num_tokens=num_tokens)
    if (
        config[0] == 1
        and _WIDE_MIN_TOKENS <= num_tokens <= _WIDE_MAX_TOKENS
        and hidden_size % (_WIDE_THREADS * _VEC) == 0
        and current_arch().is_sm(10, 3)
    ):
        return 1, _WIDE_THREADS, True
    return config


def all_gather_norm_residual_supported(
    comm: Optional[WorkspaceLease], num_tokens: int, hidden_size: int
) -> bool:
    if (
        comm is None
        or not comm.has_multicast
        or comm.world_size < 2
        or num_tokens <= 0
        or hidden_size % (comm.world_size * _VEC)
        or num_tokens * hidden_size * 2 > comm.request.push_slot_bytes
    ):
        return False
    # SM90 runs the one-CTA row kernel (no clusters), SM100+ the cluster kernel too.
    if not current_arch().is_sm_at_least(9):
        return False
    try:
        all_gather_norm_residual_launch_config(
            hidden_size=hidden_size, num_tokens=num_tokens
        )
    except RuntimeError:
        return False
    return True


def all_gather_norm_residual(
    comm: WorkspaceLease,
    local: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 normalized output and FP32 residual for the gathered branch."""
    num_tokens, hidden_size = stream.shape
    config = all_gather_norm_residual_launch_config(
        hidden_size=hidden_size, num_tokens=num_tokens
    )
    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device
    )
    new_stream = torch.empty_like(stream)

    module = _jit_module(
        hidden_size,
        comm.world_size,
        config,
        post_norm_is_input_scale,
        post_weight is not None,
        alpha is not None,
    )
    module.run(
        comm.get_communicator(),
        local.contiguous(),
        stream,
        output,
        new_stream,
        post_weight,
        pre_weight,
        alpha,
        beta,
        post_eps,
        pre_eps,
    )
    return output, new_stream


def _published_module(
    *,
    world_size: int,
    num_tokens: int,
    hidden_size: int,
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
    early: bool,
) -> Module:
    config = all_gather_norm_residual_launch_config(
        hidden_size=hidden_size, num_tokens=num_tokens
    )
    if config[0] != 1:
        raise ValueError(
            f"a published local slice needs cluster size 1; {num_tokens} rows "
            f"launch clusters of {config[0]}"
        )
    return _jit_module(
        hidden_size,
        world_size,
        config,
        post_norm_is_input_scale,
        has_post_weight,
        has_gate,
        _LOCAL_PUBLISHED_EARLY if early else _LOCAL_PUBLISHED,
    )


def prepare_all_gather_norm_residual_published(
    comm: WorkspaceLease,
    num_tokens: int,
    hidden_size: int,
    *,
    early: bool = False,
    post_norm_is_input_scale: bool = False,
    has_post_weight: bool = False,
    has_gate: bool = False,
) -> None:
    """Compile what ``all_gather_norm_residual_published`` launches, without launching.

    ``has_post_weight`` / ``has_gate``: whether ``post_weight`` / ``alpha`` will be given.
    Raises ValueError when these rows launch clusters.
    """
    _published_module(
        world_size=comm.world_size,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        post_norm_is_input_scale=post_norm_is_input_scale,
        has_post_weight=has_post_weight,
        has_gate=has_gate,
        early=early,
    )


def all_gather_norm_residual_published(
    comm: WorkspaceLease,
    local: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    early: bool = False,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``all_gather_norm_residual`` for a slice its producer already stored.

    ``local`` only gives the row count: its bytes must already be at the
    ``publish_plane`` addresses. ``early``: the producer triggers PDL only after
    its own PDL wait, so this kernel may poll before it waits.
    """
    num_tokens, hidden_size = stream.shape
    module = _published_module(
        world_size=comm.world_size,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        post_norm_is_input_scale=post_norm_is_input_scale,
        has_post_weight=post_weight is not None,
        has_gate=alpha is not None,
        early=early,
    )
    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device
    )
    new_stream = torch.empty_like(stream)
    module.run(
        comm.get_communicator(),
        local.contiguous(),
        stream,
        output,
        new_stream,
        post_weight,
        pre_weight,
        alpha,
        beta,
        post_eps,
        pre_eps,
    )
    return output, new_stream
