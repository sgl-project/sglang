# SPDX-License-Identifier: Apache-2.0
"""Ascend MXFP8 direct write from Mega-mHC into the next sublayer.

The Mega-mHC boundary kernel already materializes the next hyper-connection's
normed rows. DeepGEMM-Ascend's ``mega_mhc`` can write those same rows a second
time as MXFP8 -- ``y_fp8`` plus exactly one scale destination -- while they are
still in UB, which removes the standalone ``npu_dynamic_mx_quant`` the next
sublayer would otherwise run and, for the MegaMoE flavour, the two ``copy_``s
into the EP symmetric buffer as well.

Two destinations exist and differ only in the scale layout:

``routed``
    Row-major ``[rows, hidden // 64]`` int16 UE8M0 words, two block-32 exponent
    bytes packed per word. This is ``x``/``x_sf`` of the DeepGEMM-Ascend
    ``SymmBuffer`` that MegaMoE reads, so the producer writes the buffer the
    consumer loads from and no staging copy is left.
``gemm``
    Column-major ``[rows, hidden // 64]`` int16 (``stride(0) == 1``), which is
    what ``deep_gemm.experimental.v41f_qkv_lora`` takes for its activation SF.

The producer tags the rows tensor it filled; each consumer verifies the tag and
the exact view it is about to read. A missed tag, a re-viewed activation, a
different buffer or a changed row count all fall back to the ordinary dynamic
quantization, so the handoff can only ever skip work it actually did.
"""

from __future__ import annotations

from functools import lru_cache
from inspect import signature
from typing import Any, NamedTuple, Optional

import torch

from sglang.srt.environ import envs

# Set on the normed rows the producer filled, mirroring the CUDA MegaMoE
# ``MEGA_MOE_INPUT_TAG`` handoff in ``layers/moe/mega_moe.py``. A tensor
# attribute is bound to one Python object, so a re-viewed or copied activation
# reads no tag and takes the fallback.
MXFP8_HANDOFF_TAG = "_npu_mhc_mxfp8_handoff"

# ``aclnnDynamicMxQuant`` scale_algorithm: 0 derives the E8M0 exponent straight
# from the block maximum, 1 rounds it up to the destination FP8 range. The
# Mega-mHC epilogue quantizes with 1, so the fallback has to ask for the same
# exponent or the same rows would quantize differently depending on which path
# produced them.
SCALE_ALG_CEIL = 1

# Row bound for the scratch ``gemm`` flavour only. That consumer is the fused
# DSv4.1 QKV kernel, which runs for decode and target verify, so the pair is a
# per-graph temporary. Native attention also uses a scratch pair, while MegaMoE
# borrows the EP registration, which is already sized for prefill.
MAX_HANDOFF_ROWS = 4096
MAX_NATIVE_ATTN_HANDOFF_ROWS = 32768

# The producer is the same kernel in both flavours, and it requires the hidden
# size it normalizes to be a positive multiple of 1024.
HIDDEN_MULTIPLE = 1024


class Mxfp8Handoff(NamedTuple):
    """MXFP8 rows the Mega-mHC kernel wrote for one sublayer's input."""

    rows: int
    x_fp8: torch.Tensor
    sf: torch.Tensor
    routed: bool
    # The ``SymmBuffer`` these views belong to; None for a scratch pair.
    buffer: Any = None

    def covers(self, rows: int, hidden: int) -> bool:
        return (
            self.rows == rows
            and self.x_fp8.shape == (rows, hidden)
            and self.sf.shape == (rows, hidden // 64)
            and self.x_fp8.dtype == torch.float8_e4m3fn
            and self.sf.dtype == torch.int16
        )


@lru_cache(maxsize=1)
def has_mega_mhc_fp8_output() -> bool:
    """Whether the installed DeepGEMM-Ascend can write the MXFP8 epilogue."""
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return False
    mega_mhc = getattr(deep_gemm, "mega_mhc", None)
    if not callable(mega_mhc):
        return False
    try:
        params = set(signature(mega_mhc).parameters)
    except (TypeError, ValueError):
        params = set()
    # The Python wrapper can be newer than its loaded pybind extension; pybind
    # also exposes the accepted keywords in the function docstring.
    doc = getattr(mega_mhc, "__doc__", None) or ""
    return all(
        name in params or name in doc for name in ("y_fp8", "y_gemm_sf", "y_routed_sf")
    )


def handoff_enabled() -> bool:
    return envs.SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF.get() and has_mega_mhc_fp8_output()


def fallback_scale_alg() -> Optional[int]:
    """The ``npu_dynamic_mx_quant`` algorithm every fallback must ask for.

    Pinned for the whole model, not per call: the handoff and the fallback then
    agree on the E8M0 exponent for identical input rows.
    """
    return SCALE_ALG_CEIL if handoff_enabled() else None


def stage(rows: torch.Tensor, handoff: Mxfp8Handoff) -> None:
    """Publish ``handoff`` for the consumer of these exact activation rows."""
    setattr(rows, MXFP8_HANDOFF_TAG, handoff)


def take(
    rows: torch.Tensor,
    *,
    buffer: Any = None,
    routed: Optional[bool] = None,
) -> Optional[Mxfp8Handoff]:
    """The handoff staged for these rows, if it is the one a caller can use."""
    handoff = getattr(rows, MXFP8_HANDOFF_TAG, None)
    if not isinstance(handoff, Mxfp8Handoff):
        return None
    if not handoff.covers(rows.shape[0], rows.shape[-1]):
        return None
    if routed is not None and handoff.routed != routed:
        return None
    if buffer is not None and handoff.buffer is not buffer:
        return None
    return handoff


def _symm_buffer_of(moe) -> Any:
    """The DeepGEMM-Ascend EP symmetric buffer behind this MoE module."""
    candidates = (
        moe,
        getattr(moe, "experts", None),
        getattr(getattr(moe, "experts", None), "dispatcher", None),
    )
    for candidate in candidates:
        buffer = getattr(candidate, "_mega_moe_symm_buffer", None)
        if buffer is not None:
            return buffer
    return None


def _stages_through_the_buffer(moe) -> bool:
    """Whether this layer's MoE is the DeepGEMM provider, i.e. `_stage_tile`.

    The provider owns that staging for both phases: ``dispatch`` routes every
    DeepGEMM fused op through it regardless of the phase mode, while the CANN
    provider and the MC2 low-latency path take their activations as arguments and
    never read the symmetric buffer.
    """
    dispatcher = getattr(getattr(moe, "experts", None), "dispatcher", None)
    config = getattr(dispatcher, "moe_ascend_ops_config", None)
    return getattr(config, "fused_op_provider", None) == "deepgemm"


def mega_moe_destination(moe, rows: int) -> Optional[Mxfp8Handoff]:
    """The symmetric-buffer rows the next MegaMoE will load, if writable.

    The DeepGEMM provider registers the buffer on the layer's first MoE call, so
    the first forward of the process -- and every layer before its own first
    call in that forward -- gets None and quantizes as before. Both capture
    warmups and the captured graph itself already see it.

    All local rows must fit in this registration. The first prefill tile then
    preserves the tagged tensor, even if peers need more tiles; later calls
    keep serving peers with zero local rows.
    """
    if not handoff_enabled():
        return None
    if not _stages_through_the_buffer(moe):
        return None
    buffer = _symm_buffer_of(moe)
    if buffer is None:
        return None
    x, sf = getattr(buffer, "x", None), getattr(buffer, "x_sf", None)
    if x is None or sf is None or x.dim() != 2 or sf.dim() != 2:
        return None
    # The kernel writes fp8 bytes and int16 scale words; a differently typed
    # registration would make either side a numeric cast instead of a copy.
    if x.dtype != torch.float8_e4m3fn or sf.dtype != torch.int16:
        return None
    hidden = x.shape[1]
    if hidden <= 0 or hidden % HIDDEN_MULTIPLE or sf.shape[1] * 64 != hidden:
        return None
    if rows <= 0 or rows > min(x.shape[0], sf.shape[0]):
        return None
    # A borrowed view over the registration, not a copy: the kernel writes the
    # exact rows MegaMoE pulls from.
    dst_x, dst_sf = x[:rows], sf[:rows]
    if not dst_x.is_contiguous() or not dst_sf.is_contiguous():
        return None
    return Mxfp8Handoff(rows, dst_x, dst_sf, True, buffer)


def attention_destination(
    rows: int, hidden: int, device, *, enabled_checked: bool = False
) -> Optional[Mxfp8Handoff]:
    """A per-forward MXFP8 pair for the fused QKV kernel's activation input."""
    if not enabled_checked and not handoff_enabled():
        return None
    if (
        rows <= 0
        or rows > MAX_HANDOFF_ROWS
        or rows % 4
        or hidden <= 0
        or hidden % HIDDEN_MULTIPLE
    ):
        return None
    x_fp8 = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    # Column-major: the kernel wants the SF MN-major, and the row stride must be
    # at least the token count and a multiple of four.
    sf = torch.empty_strided(
        (rows, hidden // 64), (1, rows), dtype=torch.int16, device=device
    )
    return Mxfp8Handoff(rows, x_fp8, sf, False)


def native_attention_destination(
    rows: int, hidden: int, device, *, enabled_checked: bool = False
) -> Optional[Mxfp8Handoff]:
    """A per-forward row-major MXFP8 pair for native NPU ``wq_a``/``wkv`` projections."""
    if not enabled_checked and not handoff_enabled():
        return None
    if (
        rows <= 0
        or rows > MAX_NATIVE_ATTN_HANDOFF_ROWS
        or hidden <= 0
        or hidden % HIDDEN_MULTIPLE
    ):
        return None
    x_fp8 = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    sf = torch.empty((rows, hidden // 64), dtype=torch.int16, device=device)
    return Mxfp8Handoff(rows, x_fp8, sf, True)


def handoff_sf_bytes(handoff: Mxfp8Handoff) -> torch.Tensor:
    """The row-major E8M0 bytes of a ``routed`` handoff.

    ``npu_dynamic_mx_quant`` returns the scale as ``[rows, hidden / 32]``
    one-byte exponents; the packed int16 words view straight back to them.
    """
    return handoff.sf.view(torch.uint8)
