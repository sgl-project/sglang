"""gfx950 glue of kimi_k3: the branches the model takes under ``_is_gfx95``. Its dense BF16
GEMMs that bypass UnquantizedLinearMethod go through AITER's tuned table (or hipBLASLt
where it is faster) and AITER's tuned FlyDSL kernel into caller storage; the gfx950 MoE
layer lives in ``moe``."""

from typing import Optional

import torch

from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
    _is_in_piecewise_or_breakable_cuda_graph,
)
from sglang.srt.layers.attn_residual import AttnResidual, aggregate_stream
from sglang.srt.layers.layer_boundary.residual.attn_bank import _bank_rows
from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import gather_row_shards
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.unquant_hip import (
    a16w16_into,
    a16w16_tgemm,
    a16w16_tuned,
)
from sglang.srt.runtime_context import get_exec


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


def prepare_merged_stage1_weights_hip(attn) -> None:
    """Give a wide AMD monokernel one weight for the four input projections.

    Install the views after loading and before the plugin records pointers.
    Ordinary forwards continue to use the four projections separately.
    """
    if not (
        get_exec().kernel.enable_amd_monokernel
        and attn.use_output_gate
        and attn.use_dsa
        and attn.has_fused_proj
        and not attn.indexer.use_gfx950_fused_indexer
        and attn.indexer.rocm_nope_prologue is not None
        and attn.indexer.rocm_nope_prologue.k_gate_weight is not None
        and attn.indexer.ssmax_scaling_s is None
    ):
        return

    projections = (
        attn.fused_qkv_a_proj_with_mqa,
        attn.g_proj,
        attn.indexer.wk,
        attn.indexer.weights_proj,
    )
    if not all(
        isinstance(proj.quant_method, UnquantizedLinearMethod)
        and proj.bias is None
        and proj.weight.dtype == torch.bfloat16
        and proj.weight.ndim == 2
        and proj.weight.shape[1] == projections[0].weight.shape[1]
        for proj in projections
    ):
        return
    dims = tuple(proj.weight.shape[0] for proj in projections)
    merged = torch.cat([proj.weight.detach() for proj in projections])
    for proj, view in zip(projections, merged.split(dims)):
        proj.weight.data = view
    attn.indexer.rocm_nope_prologue.k_gate_weight = merged[sum(dims[:2]) :]
    attn._merged_stage1_w = merged
    attn._merged_stage1_dims = dims


def use_stage1_hip(attn, stage1, hidden_states, forward_batch):
    # The wide launch supplies [qkv_a | output gate | index key | head gates].
    # Its output cannot be used as the original hidden states on a fallback.
    dims = attn._merged_stage1_dims
    if (
        dims is None
        or stage1.shape != (hidden_states.shape[0], sum(dims))
        or stage1.stride(-1) != 1
        or stage1.dtype != torch.bfloat16
        or stage1.device != attn._merged_stage1_w.device
        or not forward_batch.forward_mode.is_target_verify()
        or not attn.indexer.rocm_nope_prologue.applies(
            hidden_states,
            forward_batch,
            _is_in_piecewise_or_breakable_cuda_graph(),
            False,
        )
    ):
        raise ValueError("incompatible Kimi monokernel Stage 1 input")
    if "_mono_pre" in attn.__dict__ or "_mono_pre" in attn.indexer.__dict__:
        raise RuntimeError("conflicting monokernel projection inputs")
    # All four consumers read the producer's row stride, including on partial buckets.
    qkv, gate, key, weights = stage1.split(dims, -1)
    attn.indexer.__dict__["_mono_pre"] = {"k": key, "w": weights}
    return qkv, gate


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
