"""Multicast all-gather fused with the FFN norm-residual boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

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


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    config: tuple[int, int, bool],
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
) -> Module:
    cluster_size, num_threads, prefetch_weights = config
    args = make_cpp_args(
        hidden_size,
        world_size,
        num_threads,
        cluster_size,
        is_arch_support_pdl(),
        post_norm_is_input_scale,
        prefetch_weights,
        has_post_weight,
        has_gate,
    )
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
