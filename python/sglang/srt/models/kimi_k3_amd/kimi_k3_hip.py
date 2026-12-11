"""gfx950 glue of kimi_k3: the branches the model takes under ``_is_gfx95``. Its dense BF16
GEMMs that bypass UnquantizedLinearMethod go through AITER's tuned table (or hipBLASLt
where it is faster) and AITER's tuned FlyDSL kernel into caller storage; the gfx950 MoE
layer lives in ``moe``."""

from functools import lru_cache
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
    prefer_hipblaslt,
)
from sglang.srt.utils.aiter import use_aiter

_use_aiter = use_aiter()


@lru_cache(maxsize=4096)
def _a16w16_tuned_libtype(
    m: int, n: int, k: int, out_dtype_str: str
) -> Optional[str]:
    from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

    cfg = get_GEMM_A16W16_tuned_config(
        m, n, k, False, str(torch.bfloat16), out_dtype_str
    )
    if cfg is None:
        return None
    lib = str(cfg["libtype"])
    if lib == "hipblaslt":
        # Reject legacy AITER rows whose kernelName is NaN/empty (e.g. stale ROCm
        # solidx=443xxx for (6016,7168) fp32 that abort hipblaslt_ext::getAlgosFromIndex
        # with HIPBLAS_STATUS_INVALID_VALUE on current ROCm).
        kn = cfg.get("kernelName")
        if not isinstance(kn, str) or not kn.strip() or kn.strip().lower() == "nan":
            return None
    return lib


def k3_bf16_gemm_hip(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """_k3_bf16_gemm's ROCm routing: the shapes AITER's bf16 table tunes (and
    hipBLASLt does not run faster) through AITER, and an out= GEMM through AITER's
    tuned table (or FlyDSL for untuned out_dtype/strided decode shapes); None leaves
    the GEMM to torch (hipBLASLt)."""
    if out is None:
        return a16w16_tgemm(x, weight)
    if (
        _use_aiter
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and out.dtype in (torch.bfloat16, torch.float32)
        and out.is_contiguous()
        and out.shape == (x.shape[0], weight.shape[0])
        and x.shape[1] == weight.shape[1]
        and x.shape[0] > 0
        and not prefer_hipblaslt(x.shape[0], weight.shape[0], weight.shape[1])
    ):
        lib = _a16w16_tuned_libtype(
            x.shape[0], weight.shape[0], weight.shape[1], str(out.dtype)
        )
        if lib == "torch":
            if out.dtype == torch.float32 or x.shape[0] > 512:
                return None
        elif lib in ("hipblaslt", "opus", "asm", "triton"):
            if x.is_contiguous() and weight.is_contiguous():
                from aiter.tuned_gemm import tgemm

                return tgemm.mm(x, weight, otype=out.dtype, out=out)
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
    aux_keep_indices: Optional[torch.Tensor] = None,
    aux_keep_cpu: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """aggregate_stream of ``bank``'s stream on every row. Off a stream the row-sharded
    MoE tail left on this rank's rows, it aggregates those bank rows and gathers the
    mixture, keeping the bank sharded. When ``aux_keep_indices``/``aux_keep_cpu`` are
    provided (DFlash ring-window trim), aggregates and communicates only those rows."""
    rows = _bank_rows(bank, hidden_states)
    if (
        rows is not None
        and aux_keep_cpu is not None
        and 0 < aux_keep_cpu.numel() < bank.block_residual.shape[0]
    ):
        from sglang.srt.runtime_context import get_parallel

        start, stop = rows.start, rows.stop
        sel_pos = torch.nonzero(
            (aux_keep_cpu >= start) & (aux_keep_cpu < stop), as_tuple=False
        ).squeeze(-1)
        out = hidden_states.new_zeros(
            (int(aux_keep_cpu.numel()), hidden_states.shape[1])
        )
        if sel_pos.numel() > 0:
            local_idx = (aux_keep_cpu[sel_pos] - start).to(
                device=hidden_states.device, non_blocking=True
            )
            dst_idx = sel_pos.to(device=hidden_states.device, non_blocking=True)
            mixed_sub = aggregate_stream(
                hidden_states.index_select(0, local_idx),
                bank.block_residual[rows].index_select(0, local_idx),
                nvb,
                score_proj,
                score_norm,
            )
            out.index_copy_(0, dst_idx, mixed_sub)
        return get_parallel().attn_tp_group.all_reduce(out)
    if (
        rows is None
        and aux_keep_indices is not None
        and 0 < aux_keep_indices.numel() < hidden_states.shape[0]
    ):
        return aggregate_stream(
            hidden_states.index_select(0, aux_keep_indices),
            bank.block_residual.index_select(0, aux_keep_indices),
            nvb,
            score_proj,
            score_norm,
        )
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
