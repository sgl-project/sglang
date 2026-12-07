"""Kimi-K3's gfx950 TP8 column tail into the attention-residual bank: the
column-parallel latent tail's all-gather of the next stream computes the next
attention read too, and stages it on the bank for that read's ``forward()``."""

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.attention import k3_attn_res_read_hip
from sglang.srt.layers.attn_residual import AttnResidual, get_cw
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.utils.common import bind_or_assign

if TYPE_CHECKING:
    from sglang.kernels.ops.communication.k3_ll_comm_hip import LLComm


class StagedRead(msgspec.Struct, frozen=True):
    """An attention read computed ahead of its stage (by the kernel that
    gathered its input), waiting for the read it stands in for."""

    prefix: torch.Tensor
    score_proj: ReplicatedLinear
    normed: torch.Tensor
    wrote_bank: bool

    def take(
        self,
        bank: AttnResidual,
        hidden_states: torch.Tensor,
        prefix_sum: Optional[torch.Tensor],
        score_proj: ReplicatedLinear,
        rows: Optional[slice],
        write: bool,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """bank.forward()'s result when this read stands in for that call, else
        None. Either way the bank no longer holds it."""
        bank.staged = None
        if (
            prefix_sum is None
            and rows is None
            and self.score_proj is score_proj
            and self.wrote_bank == write
            and self.prefix.data_ptr() == hidden_states.data_ptr()
            and self.prefix.shape == hidden_states.shape
        ):
            if write:
                bank._count_write(rows)  # row nvb written in-kernel
            return self.normed, hidden_states
        return None


def get_fp32_norm_weight(norm: RMSNorm, *, refresh: bool = False) -> torch.Tensor:
    """Cached fp32 copy of an output RMSNorm weight, the dtype the fused gfx950
    collective reads consume."""
    weight = getattr(norm, "_attn_res_fp32_weight", None)
    if weight is None or refresh:
        # Refresh in place: captured graphs retain the original cache storage.
        weight = norm._attn_res_fp32_weight = bind_or_assign(
            weight, norm.weight.float().contiguous()
        )
    return weight


def gather_covers(
    bank: AttnResidual, num_tokens: int, slice_width: int, write: bool
) -> bool:
    """Whether gather_tail_read takes [num_tokens, slice_width] column slices."""
    return not bank.written_on_slice and k3_attn_res_read_hip.gather_shape_covered(
        num_tokens, slice_width, bank.block_residual, bank.num_valid_blocks, write
    )


def gather_tail_read(
    bank: AttnResidual,
    part: torch.Tensor,
    sq: Optional[torch.Tensor],
    shared: torch.Tensor,
    prefix: Optional[torch.Tensor],
    tail_eps: float,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    out_norm: RMSNorm,
    write: bool,
    comm: "LLComm",
) -> torch.Tensor:
    """Finish this rank's TP8 column slice of the next stream from the
    column-parallel latent tail's partials, all-gather the stream and
    stage the attention read of it (the next forward() with these scoring
    parameters); returns the stream. The caller checked gather_covers()
    and k3_attn_res_read_hip.tail_covered()."""
    normed, stream = k3_attn_res_read_hip.gather_tail_attn_res_read(
        part,
        sq,
        shared,
        prefix,
        tail_eps,
        bank.block_residual,
        bank.num_valid_blocks,
        get_cw(score_proj, score_norm),
        get_fp32_norm_weight(out_norm),
        score_norm.variance_epsilon,
        out_norm.variance_epsilon,
        comm,
        write_bank=write,
    )
    bank.staged = StagedRead(stream, score_proj, normed, write)
    return stream
