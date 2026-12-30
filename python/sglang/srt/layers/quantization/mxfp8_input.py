"""Explicit input layout for a linear consuming prequantized MXFP8 activations."""

from typing import NamedTuple, Tuple, Union

import torch

from sglang.kernels.ops.quantization.mxfp8_input import (
    Mxfp8SwizzledInput as Mxfp8SwizzledInput,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.runtime_context import get_context, get_exec


class Mxfp8Block128Input(NamedTuple):
    """E4M3 activations [M, K] and per-128 UE8M0 scales whose (M, K // 128) view
    holds column-major (K // 128, M) bytes: the gfx1250 mx128 GEMM A operand."""

    data: torch.Tensor
    scales: torch.Tensor

    def head_rows(self, n: int) -> "Mxfp8Block128Input":
        m = self.data.shape[0]
        if n == m:
            return self
        scales = self.scales.view(-1, m)[:, :n].contiguous()
        return Mxfp8Block128Input(self.data[:n], scales.view(n, -1))


def accepts_mxfp8_swizzled_input(linear, qm=None) -> bool:
    """Whether a linear can consume the explicit 128x4 producer contract."""
    if qm is None:
        qm = getattr(linear, "quant_method", None)
    backend = getattr(qm, "mxfp8_dense_backend", None)
    return bool(
        backend is not None
        and not getattr(qm, "use_marlin", False)
        and (
            getattr(qm, "use_mxfp8", False)
            or (
                getattr(qm, "block_fp8_as_mxfp8", False)
                and getattr(linear, "block_fp8_mxfp8_ready", False)
            )
        )
        and (backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl())
    )


def accepts_mxfp8_deepgemm_input(linear, qm=None) -> bool:
    """Whether a linear takes a ``(q, scale)`` pair with DeepGEMM's packed UE8M0 scales."""
    from sglang.srt.layers import deep_gemm_wrapper

    if qm is None:
        qm = getattr(linear, "quant_method", None)
    backend = getattr(qm, "mxfp8_dense_backend", None)
    weight = getattr(linear, "weight", None)
    return bool(
        backend is not None
        and backend.is_deep_gemm()
        and getattr(qm, "use_mxfp8", False)
        and not getattr(qm, "use_marlin", False)
        and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        and weight is not None
        and weight.shape[0] % 64 == 0
        and weight.shape[1] % 128 == 0
    )


def batch_invariant_or_deterministic() -> bool:
    """The batch-invariant mode or ``--enable-deterministic-inference``."""
    if is_batch_invariant_mode_enabled():
        return True
    # Kernel tests and offline tools run without a published exec config.
    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().deterministic.enable_deterministic_inference


def deepgemm_pair_takes_flashinfer() -> bool:
    """Whether a DeepGEMM producer feeding a FlashInfer linear writes FlashInfer's
    128x4 scales; batch-invariant and deterministic modes keep the DeepGEMM GEMM."""
    return not batch_invariant_or_deterministic()


def deepgemm_mxfp8_linear_input(
    data: torch.Tensor, scale: torch.Tensor
) -> Union[Tuple[torch.Tensor, torch.Tensor], Mxfp8SwizzledInput]:
    """A filled producer pair as a linear's input."""
    if scale.dim() == 4:
        return Mxfp8SwizzledInput(data, scale.view(torch.uint8).view(-1))
    return data, scale


def zero_deepgemm_mxfp8_scale_rows(scale: torch.Tensor, start: int) -> None:
    """Zero the scales of rows ``start:`` in either producer scale layout."""
    if scale.dim() != 4:
        scale[start:].zero_()
        return
    tile, row = divmod(start, 128)
    if row:
        quarter, lane = divmod(row, 32)
        scale[tile, :, lane:, quarter].zero_()
        scale[tile, :, :, quarter + 1 :].zero_()
        tile += 1
    scale[tile:].zero_()
