"""gfx950 glue of kimi_k3: the branches the model takes under ``_is_gfx95``. Its dense BF16
GEMMs that bypass UnquantizedLinearMethod go through AITER's tuned table (or hipBLASLt
where it is faster) and AITER's tuned FlyDSL kernel into caller storage; the gfx950 MoE
layer lives in ``moe``."""

from typing import Optional

import torch

from sglang.srt.layers.attn_residual import AttnResidual, aggregate_stream
from sglang.srt.layers.layer_boundary.residual.attn_bank import _bank_rows
from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import gather_row_shards
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear, RowParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.unquant_hip import (
    a16w16_into,
    a16w16_linear,
    a16w16_tgemm,
    a16w16_tuned,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import cdiv


def k3_bf16_gemm_hip(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """_k3_bf16_gemm's ROCm routing: the shapes AITER's bf16 table tunes (and
    hipBLASLt does not run faster) through AITER, and an out= GEMM through AITER's
    tuned FlyDSL kernel; None leaves the GEMM to torch (hipBLASLt)."""
    if out is None:
        return a16w16_tgemm(x, weight)
    return out if a16w16_into(x, weight, out) else None


def kda_f_b_gemm_hip(f_a: torch.Tensor, f_b_weight: torch.Tensor) -> torch.Tensor:
    """KDA's f_b GEMM on f_a, a row slice of the fused in-proj output: AITER's tuned
    kernel reads it in place, fastest at M=8..128 on MI350X."""
    forget_gate = a16w16_tuned(f_a, f_b_weight)
    if forget_gate is None:
        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

        forget_gate = kimi_k3_tiny_gemm(f_a, f_b_weight)
    return forget_gate


def mono_output_gate_hip(pre: dict, alt: Optional[torch.cuda.Stream]) -> torch.Tensor:
    """g_proj(x) from a monokernel plugin's projection front (``_mono_pre``),
    once the gate stream the layer left pending has finished."""
    if alt is not None:
        torch.cuda.current_stream().wait_stream(alt)
    return pre["gate"]


def aggregate_stream_hip(
    bank: AttnResidual,
    hidden_states: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
) -> torch.Tensor:
    """aggregate_stream of ``bank``'s stream on every row. Off a stream the row-sharded
    MoE tail left on this rank's rows, it aggregates those bank rows and gathers the
    mixture, keeping the bank sharded."""
    rows = _bank_rows(bank, hidden_states)
    mixed = aggregate_stream(
        hidden_states,
        bank.block_residual if rows is None else bank.block_residual[rows],
        nvb,
        score_proj,
        score_norm,
    )
    if rows is None:
        return mixed
    # the draft reads every row
    return gather_row_shards(mixed, bank.block_residual.shape[0])


def gather_stream_rows_hip(
    bank: AttnResidual, hidden_states: torch.Tensor
) -> torch.Tensor:
    # A row-sharded stream leaves short or empty shards; gather_row_shards pads them.
    if _bank_rows(bank, hidden_states) is None:
        return hidden_states
    return gather_row_shards(hidden_states, bank.block_residual.shape[0])


def sp_o_proj_full_weight_hip(o_proj: RowParallelLinear) -> Optional[torch.Tensor]:
    """Every rank's o_proj columns in rank order, or None for a quantized o_proj."""
    if not isinstance(o_proj.quant_method, UnquantizedLinearMethod):
        return None
    return get_parallel().tp_group.all_gather(o_proj.weight.data, dim=1)


def sp_o_proj_rows_hip(
    *, heads: torch.Tensor, full_weight: torch.Tensor
) -> torch.Tensor:
    """o_proj's full output on this rank's padded rows, by an all-to-all of the heads."""
    group = get_parallel().tp_group
    world = group.world_size
    rows = cdiv(heads.shape[0], world)
    if heads.shape[0] < rows * world:
        heads = torch.nn.functional.pad(heads, (0, 0, 0, rows * world - heads.shape[0]))
    heads = heads.contiguous()
    received = torch.empty_like(heads)
    # flat: under graph capture PyNccl splits dim 0 by element count
    group.all_to_all_single(received.view(-1), heads.view(-1))
    # [rank, row, width] -> [row, rank * width]
    heads = received.view(world, rows, -1).transpose(0, 1).reshape(rows, -1)
    return a16w16_linear(heads, full_weight)
