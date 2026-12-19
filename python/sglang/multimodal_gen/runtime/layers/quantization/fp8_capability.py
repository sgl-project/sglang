# SPDX-License-Identifier: Apache-2.0
"""Device probes for the FP8 GEMM the quantization methods dispatch to."""

from __future__ import annotations

import functools

import torch

# Smallest square the probe needs; torch._scaled_mm requires 16-element rows.
_PROBE_EXTENT = 16

# ROCm architectures that feed FP8 operands straight into a block GEMM.
_BLOCK_FP8_ARCHES = ("gfx94", "gfx95", "gfx1250")


@functools.lru_cache(maxsize=1)
def scaled_mm_fp8_supported() -> bool:
    """Whether ``torch._scaled_mm`` runs an e4m3 GEMM on the current device.

    RDNA parts such as gfx1151 expose no FP8 matrix core, so the operator that
    the serialized FP8 linear methods apply raises on first use - after the
    whole checkpoint is already resident. Probing once at load time keeps that
    failure out of the denoising loop and lets the checkpoint be decoded
    instead.
    """
    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    dtypes = [torch.float8_e4m3fn]
    fnuz = getattr(torch, "float8_e4m3fnuz", None)
    if fnuz is not None and torch.version.hip is not None:
        # CDNA parts normalize weights to the fnuz encoding; a torch build that
        # predates e4m3fn support there only accepts that dtype.
        dtypes.append(fnuz)
    for dtype in dtypes:
        try:
            a = torch.zeros(_PROBE_EXTENT, _PROBE_EXTENT, dtype=dtype, device=device)
            b = torch.zeros(_PROBE_EXTENT, _PROBE_EXTENT, dtype=dtype, device=device)
            one = torch.ones(1, dtype=torch.float32, device=device)
            torch._scaled_mm(
                a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16
            )
        except Exception:
            continue
        return True
    return False


def fp8_linear_gemm_supported() -> bool:
    """Whether the serialized FP8 linear methods can run their FP8 GEMM here.

    Only ROCm is probed: NVIDIA keeps its existing dispatch (CUTLASS or Marlin)
    and XPU has its own weight-only FP8 kernels. On ROCm every serialized scale
    layout ends in ``torch._scaled_mm``, so a failed probe means the weights
    must be decoded to the compute dtype before the first forward.
    """
    if torch.version.hip is None:
        return True
    return scaled_mm_fp8_supported()


@functools.lru_cache(maxsize=1)
def block_fp8_gemm_supported() -> bool:
    """Whether the serialized 128x128 block FP8 GEMM runs on this device.

    Non-ROCm keeps its existing dispatch (SM89+ Triton/CUTLASS, AMX on CPU) and
    its own capability checks. On ROCm the shared Triton block kernel feeds FP8
    operands into ``tl.dot``, which only the CDNA3/CDNA4 parts execute; RDNA
    parts either lack the matrix core (gfx11xx) or miscompile it and carry a
    separate upcasting tile (gfx1250). The gate is the architecture rather than
    a trial launch because the failure mode there is a GPU fault, not a Python
    exception, and a probe would take the loading process down with it.
    """
    if torch.version.hip is None:
        return True
    if not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    return arch.split(":")[0].startswith(_BLOCK_FP8_ARCHES)
