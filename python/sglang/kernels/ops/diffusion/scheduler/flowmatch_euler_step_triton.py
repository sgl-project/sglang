# SPDX-License-Identifier: Apache-2.0
"""One-pass FlowMatch Euler scheduler update: ``sample + dt * model_output``.

``FlowMatchEulerDiscreteScheduler.step`` spends five launches on the update of
every denoising step: the fp32 upcast of the latents, ``sigma_next - sigma``,
the scalar multiply, the add and the downcast back to the model dtype.
``flowmatch_euler_step`` replays the same IEEE operations in one pass over the
latents, reproducing the eager rounding boundaries exactly:

* ``dt`` is a 0-dim fp32 tensor multiplied by a model-dtype tensor, so torch
  casts the scalar to the result dtype before the multiply (one RNE rounding);
* the product is computed in fp32 opmath and RNE-rounded to the model dtype;
* the add is fp32 and the result is RNE-rounded to the model dtype.

Callers verify the first call per (dtype, shape) with ``BitExactFusionGate``
and keep the eager chain as the fallback.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import round_bf16_to_fp32

_BLOCK = 2048
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Loads use 32-bit offsets, so the element count must stay below 2**31 bytes.
_MAX_NUMEL = 128 * 1024 * 1024


@triton.jit
def _add_rn_f32(x, y):
    """Opaque correctly-rounded fp32 add that blocks FMA contraction."""
    return tl.inline_asm_elementwise(
        asm="add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _mul_rn_f32(x, y):
    """Opaque correctly-rounded fp32 multiply that blocks FMA contraction."""
    return tl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _round_f16_to_f32(x):
    """RNE-round fp32 to fp16 precision while keeping an fp32 register."""
    half = tl.inline_asm_elementwise(
        asm="cvt.rn.f16.f32 $0, $1;",
        constraints="=h,f",
        args=[x],
        dtype=tl.float16,
        is_pure=True,
        pack=1,
    )
    return half.to(tl.float32)


@triton.jit
def _flowmatch_euler_step_kernel(
    sample_ptr,
    model_ptr,
    out_ptr,
    sigmas_ptr,
    sigma_idx,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # bf16/fp16 -> fp32 is exact; this is eager's ``sample.to(float32)``.
    s = tl.load(sample_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(model_ptr + offs, mask=mask).to(tl.float32)
    sig0 = tl.load(sigmas_ptr + sigma_idx)
    sig1 = tl.load(sigmas_ptr + sigma_idx + 1)
    if model_ptr.dtype.element_ty == tl.bfloat16:
        dt = round_bf16_to_fp32(sig1 - sig0)
        r = round_bf16_to_fp32(_mul_rn_f32(dt, m))
        acc = round_bf16_to_fp32(_add_rn_f32(s, r))
    else:
        dt = _round_f16_to_f32(sig1 - sig0)
        r = _round_f16_to_f32(_mul_rn_f32(dt, m))
        acc = _round_f16_to_f32(_add_rn_f32(s, r))
    # ``acc`` is already representable in the model dtype, so this store cast
    # is exact (Triton's default downcast is not RNE - round explicitly above).
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_flowmatch_euler_step(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    sigmas: torch.Tensor,
    sigma_idx: int | None,
) -> bool:
    """True when :func:`flowmatch_euler_step` reproduces the eager update."""
    return (
        isinstance(sample, torch.Tensor)
        and isinstance(model_output, torch.Tensor)
        and isinstance(sigmas, torch.Tensor)
        and isinstance(sigma_idx, int)
        and not isinstance(sigma_idx, bool)
        and sample.is_cuda
        and model_output.is_cuda
        and sigmas.is_cuda
        and sample.device == model_output.device == sigmas.device
        and torch.version.hip is None
        and model_output.dtype in _SUPPORTED_DTYPES
        and sample.dtype == model_output.dtype
        and sigmas.dtype is torch.float32
        and sample.shape == model_output.shape
        and sample.is_contiguous()
        and model_output.is_contiguous()
        and sigmas.dim() == 1
        and 0 <= sigma_idx + 1 < sigmas.numel()
        and 0 < model_output.numel() <= _MAX_NUMEL
    )


def flowmatch_euler_step(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    sigmas: torch.Tensor,
    sigma_idx: int,
) -> torch.Tensor:
    """``(sample.float() + (sigmas[i+1] - sigmas[i]) * model_output).to(dtype)``.

    Bit-exact vs the eager chain. Guard with :func:`can_use_flowmatch_euler_step`.
    """
    if not can_use_flowmatch_euler_step(sample, model_output, sigmas, sigma_idx):
        raise ValueError(
            "unsupported input for flowmatch_euler_step: "
            f"sample {tuple(sample.shape)}/{sample.dtype}, model_output "
            f"{tuple(model_output.shape)}/{model_output.dtype}, sigmas "
            f"{tuple(sigmas.shape)}/{sigmas.dtype}, sigma_idx={sigma_idx}"
        )
    out = torch.empty_like(model_output)
    n_elements = model_output.numel()
    with torch.get_device_module(model_output.device).device(model_output.device):
        _flowmatch_euler_step_kernel[(triton.cdiv(n_elements, _BLOCK),)](
            sample,
            model_output,
            out,
            sigmas,
            sigma_idx,
            n_elements,
            BLOCK=_BLOCK,
        )
    return out


__all__ = ["can_use_flowmatch_euler_step", "flowmatch_euler_step"]
