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
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.unquant_hip import (
    a16w16_into,
    a16w16_tgemm,
    a16w16_tuned,
)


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


def _mono_output_gate_or_none_hip(attn) -> Optional[torch.Tensor]:
    pre = attn.__dict__.get("_mono_pre")
    return pre["gate"] if pre is not None and "gate" in pre else None


def mono_output_gate_hip(
    attn, alt: Optional[torch.cuda.Stream]
) -> Optional[torch.Tensor]:
    """g_proj(x) from a monokernel plugin's projection front (``_mono_pre``),
    once the gate stream the layer left pending has finished, or None if absent."""
    gate = _mono_output_gate_or_none_hip(attn)
    if gate is None:
        return None
    if alt is not None:
        torch.cuda.current_stream().wait_stream(alt)
    return gate


def has_mono_output_gate_hip(attn) -> bool:
    """Whether a monokernel plugin already populated ``_mono_pre['gate']``."""
    return _mono_output_gate_or_none_hip(attn) is not None


def consume_mla_output_gate_hip(
    attn, *, tokens: int, heads: int, v_dim: int
) -> Optional[torch.Tensor]:
    """Return and consume a K3 MLA layer's BF16 output gate for fused ``mla_v_absorb``."""
    from sglang.kernels.ops.attention.dsa import mla_v_absorb as _vab
    from sglang.srt.models.kimi_k3 import KimiK3MLAAttention

    if not isinstance(attn, KimiK3MLAAttention) or not attn.use_output_gate:
        return None
    gate_input = attn._gate_hidden_states
    if gate_input is None or gate_input.shape[0] != tokens:
        return None
    if attn.o_proj.weight.dtype != torch.bfloat16:
        return None
    mono_gate = _mono_output_gate_or_none_hip(attn)
    if mono_gate is not None:
        if not _vab.gate_covered(mono_gate, tokens, heads, v_dim):
            return None
    elif (
        gate_input.dtype != torch.bfloat16
        or attn.g_proj.weight.dtype != torch.bfloat16
        or attn.g_proj.weight.shape[0] != heads * v_dim
    ):
        return None
    gate = attn._compute_output_gate(gate_input)
    if gate.stride(-1) != 1:
        gate = gate.contiguous()
    attn._gate_hidden_states = None
    if not _vab.gate_covered(gate, tokens, heads, v_dim):
        # Avoid recomputing g_proj on the fallback _gated_o_proj_forward path.
        attn._cached_output_gate = gate
        return None
    return gate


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
