"""Fail-closed adapter for AITER's gfx950 fused GDN decode, ``fused_gdn_decode_qkvz``.

One AITER Gluon launch runs a Qwen3.5-family GDN decode step from the packed
projections: the QKVZ/BA unpack, the Conv1D update, the gated delta-rule
recurrence and the gated RMSNorm. SGLang authors no kernel here. AITER's own
predicate decides every call's shapes, dtypes, strides and architecture, so the
two cannot drift; this module adds what that predicate cannot see: the Conv1D
activation the kernel hard-codes, the output gates this AITER build offers, and
its API.
"""

from __future__ import annotations

import functools
import inspect
from typing import Callable, NamedTuple, Optional, Tuple

import torch

from sglang.srt.utils import is_hip

# The kernel applies SiLU after the Conv1D, and to the output gate unless it
# takes the epilogue options below.
_SILU = ("silu", "swish")
# ROCm/aiter#6488 added the flat [q_all | k_all | v_all | z_all] layout that
# Qwen3.5 projects, head ratios other than 2, and the ``out`` buffer. An older
# AITER ships the op without them.
_FLAT_LAYOUT_PARAMS = ("qkvz_layout", "out")
# A newer AITER adds, in one change, a sigmoid output gate (Qwen4-Exp
# checkpoints such as Qwen3.8-Flash-Next and Qwen4-35B-A3B set
# ``output_gate_type: sigmoid``) and an option for the kernel to write zeros
# to the padded rows of ``out``.
_EPILOGUE_PARAMS = ("gate_activation", "zero_padded_rows")


class _Op(NamedTuple):
    run: Callable[..., tuple]
    supported: Callable[..., Tuple[bool, str]]
    # Whether both take ``gate_activation`` and ``zero_padded_rows``.
    has_epilogue_options: bool


@functools.cache
def _load() -> Tuple[Optional[_Op], str]:
    """AITER's op and its predicate, or None and the reason."""
    try:
        from aiter.ops.triton.gated_delta_net.fused_gdn_decode_qkvz import (
            fused_gdn_decode_qkvz,
            fused_gdn_decode_qkvz_supported,
        )
    except Exception as exc:  # noqa: BLE001 - ImportError, or a driver error at import
        return None, f"AITER's fused GDN decode does not import ({exc})"
    params = inspect.signature(fused_gdn_decode_qkvz).parameters
    missing = [name for name in _FLAT_LAYOUT_PARAMS if name not in params]
    if missing:
        return None, (
            f"AITER's fused_gdn_decode_qkvz lacks {', '.join(missing)} "
            "(needs ROCm/aiter#6488)"
        )
    has_epilogue_options = all(
        name in inspect.signature(fn).parameters
        for fn in (fused_gdn_decode_qkvz, fused_gdn_decode_qkvz_supported)
        for name in _EPILOGUE_PARAMS
    )
    return (
        _Op(
            fused_gdn_decode_qkvz,
            fused_gdn_decode_qkvz_supported,
            has_epilogue_options,
        ),
        "",
    )


def _epilogue_options(op: _Op, gate_activation: str) -> dict:
    """The keyword options of a call: none for an AITER without them, which
    serves only layers with a SiLU gate (`unsupported_reason`)."""
    if not op.has_epilogue_options:
        return {}
    return {"gate_activation": gate_activation, "zero_padded_rows": True}


def unsupported_reason(*, conv_activation: str, gate_activation: str) -> Optional[str]:
    """Why a layer with these activations cannot take the fused decode, or None."""
    if not is_hip():
        return "ROCm only"
    if conv_activation not in _SILU:
        return f"the kernel's Conv1D activation is SiLU, not {conv_activation!r}"
    op, reason = _load()
    if op is None:
        return reason
    gates = _SILU + (("sigmoid",) if op.has_epilogue_options else ())
    if gate_activation not in gates:
        return (
            f"this AITER's kernel takes a {' or '.join(gates)} output gate, "
            f"not {gate_activation!r}"
        )
    return None


def covered(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    gate_activation: str,
) -> Tuple[bool, str]:
    """AITER's verdict on one call of a layer that `unsupported_reason` accepted."""
    if projected_qkvz.shape[0] == 0:
        return False, "empty decode batch"
    op, reason = _load()
    if op is None:
        return False, reason
    return op.supported(
        projected_qkvz,
        projected_ba,
        conv_state,
        ssm_state,
        state_indices,
        conv_weight,
        conv_bias,
        A_log,
        dt_bias,
        norm_weight,
        qkvz_layout="flat",
        **_epilogue_options(op, gate_activation),
    )


def run(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    gate_activation: str,
    scale: float,
    norm_eps: float,
    pad_slot_id: int,
) -> torch.Tensor:
    """The gated-RMSNorm output [T, VH, VD] of a `covered` call.

    Updates ``conv_state`` and ``ssm_state`` in place. Rows whose slot is
    ``pad_slot_id`` are 0, as the unfused chain leaves them: an out_proj that
    quantizes activations per tensor takes its scale over every row.
    """
    op, reason = _load()
    if op is None:
        raise RuntimeError(reason)
    options = _epilogue_options(op, gate_activation)
    _, num_v_heads, head_v_dim, _ = ssm_state.shape
    shape = (projected_qkvz.shape[0], num_v_heads, head_v_dim)
    # With zero_padded_rows the kernel writes the zeros; an older kernel skips
    # padded rows, so the buffer starts zeroed.
    if options:
        out = projected_qkvz.new_empty(shape)
    else:
        out = projected_qkvz.new_zeros(shape)
    op.run(
        projected_qkvz,
        projected_ba,
        conv_state,
        ssm_state,
        state_indices,
        conv_weight,
        conv_bias,
        A_log,
        dt_bias,
        norm_weight,
        scale=scale,
        norm_eps=norm_eps,
        pad_slot_id=pad_slot_id,
        qkvz_layout="flat",
        out=out,
        **options,
    )
    return out
